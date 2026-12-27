#include "RlfnRuntime.h"
#include "Common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <new>
#include <system_error>
#include <limits>
#include <memory>
#include <cstring>
#include <sstream>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#include <stdexcept>
#if defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
#include <emmintrin.h>
#endif

#ifdef ARS1_HAS_ONNXRUNTIME
#include <dml_provider_factory.h>
#include <dxgi1_2.h>
#endif

namespace ars1 {

#if defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__SSE2__)
#define ARS1_RLFN_HAS_SSE2 1
#else
#define ARS1_RLFN_HAS_SSE2 0
#endif

// Convert the RGBA8 model-input image into the model's planar NCHW RGB float
// tensor. The SIMD path is bit-exact with the scalar byte-to-float conversion.
bool ConvertRlfnRgba8ToNchwFloat(
    const uint8_t* rgba,
    uint32_t width,
    uint32_t height,
    uint32_t rowPitch,
    std::vector<float>& output,
    std::string& error) {
    error.clear();
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t rowBytes = static_cast<uint64_t>(width) * 4u;
    if (!rgba || width == 0u || height == 0u || rowPitch < rowBytes ||
        pixels > output.max_size() / 3u) {
        error = "RLFN RGBA-to-NCHW conversion received invalid dimensions, stride, or input.";
        return false;
    }
    try {
        output.resize(static_cast<std::size_t>(pixels) * 3u);
    } catch (const std::bad_alloc&) {
        error = "Not enough system memory for the RLFN input tensor.";
        return false;
    }

    const std::size_t planeSize = static_cast<std::size_t>(pixels);
#if ARS1_RLFN_HAS_SSE2
    const __m128i channelMask = _mm_set1_epi32(0xff);
#endif
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* row = rgba + static_cast<std::size_t>(y) * rowPitch;
        const std::size_t rowBase = static_cast<std::size_t>(y) * width;
        uint32_t x = 0u;
#if ARS1_RLFN_HAS_SSE2
        for (; x + 4u <= width; x += 4u) {
            // Four RGBA pixels are four packed 32-bit lanes. Shift/mask each
            // channel, convert four bytes to float, and write three planar runs.
            const __m128i packed = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(row + static_cast<std::size_t>(x) * 4u));
            const __m128 r = _mm_cvtepi32_ps(_mm_and_si128(
                _mm_srli_epi32(packed, 0), channelMask));
            const __m128 g = _mm_cvtepi32_ps(_mm_and_si128(
                _mm_srli_epi32(packed, 8), channelMask));
            const __m128 b = _mm_cvtepi32_ps(_mm_and_si128(
                _mm_srli_epi32(packed, 16), channelMask));
            const std::size_t index = rowBase + x;
            _mm_storeu_ps(output.data() + index, r);
            _mm_storeu_ps(output.data() + planeSize + index, g);
            _mm_storeu_ps(output.data() + planeSize * 2u + index, b);
        }
#endif
        for (; x < width; ++x) {
            const uint8_t* pixel = row + static_cast<std::size_t>(x) * 4u;
            const std::size_t index = rowBase + x;
            output[index] = static_cast<float>(pixel[0]);
            output[planeSize + index] = static_cast<float>(pixel[1]);
            output[planeSize * 2u + index] = static_cast<float>(pixel[2]);
        }
    }
    return true;
}

// Convert planar NCHW float RGB into RGBA8 for the D3D11 upload. SSE2 handles
// four pixels at once; rounding, clamping, alpha, and invalid-value rejection
// are identical to the scalar reference path.
bool ConvertRlfnNchwToRgba8(
    const std::vector<float>& input,
    std::size_t pixelCount,
    std::vector<uint8_t>& output,
    std::string& error) {
    error.clear();
    if (pixelCount == 0u || pixelCount > input.max_size() / 3u ||
        input.size() != pixelCount * 3u ||
        pixelCount > output.max_size() / 4u) {
        error = "RLFN NCHW-to-RGBA conversion received an invalid tensor size.";
        return false;
    }
    try {
        output.resize(pixelCount * 4u);
    } catch (const std::bad_alloc&) {
        error = "Not enough system memory for the RLFN RGBA output frame.";
        return false;
    }

    const float* red = input.data();
    const float* green = input.data() + pixelCount;
    const float* blue = input.data() + pixelCount * 2u;
    std::size_t i = 0u;
#if ARS1_RLFN_HAS_SSE2
    const __m128 zero = _mm_setzero_ps();
    const __m128 half = _mm_set1_ps(0.5f);
    const __m128 maxByte = _mm_set1_ps(255.0f);
    const __m128 finiteMax = _mm_set1_ps(std::numeric_limits<float>::max());
    const __m128 signMask = _mm_set1_ps(-0.0f);
    const __m128i zeroI = _mm_setzero_si128();
    const __m128i alpha = _mm_set1_epi8(static_cast<char>(0xff));
    for (; i + 4u <= pixelCount; i += 4u) {
        const __m128 r = _mm_loadu_ps(red + i);
        const __m128 g = _mm_loadu_ps(green + i);
        const __m128 b = _mm_loadu_ps(blue + i);
        const auto finiteMask = [&](const __m128 value) {
            const __m128 ordered = _mm_cmpord_ps(value, value);
            const __m128 absolute = _mm_andnot_ps(signMask, value);
            return _mm_and_ps(ordered, _mm_cmple_ps(absolute, finiteMax));
        };
        const __m128 valid = _mm_and_ps(
            _mm_and_ps(finiteMask(r), finiteMask(g)), finiteMask(b));
        if (_mm_movemask_ps(valid) != 0x0f) {
            error = "RLFN produced NaN or infinite pixel values; frame rejected.";
            output.clear();
            return false;
        }

        const __m128i r32 = _mm_cvttps_epi32(
            _mm_add_ps(_mm_min_ps(_mm_max_ps(r, zero), maxByte), half));
        const __m128i g32 = _mm_cvttps_epi32(
            _mm_add_ps(_mm_min_ps(_mm_max_ps(g, zero), maxByte), half));
        const __m128i b32 = _mm_cvttps_epi32(
            _mm_add_ps(_mm_min_ps(_mm_max_ps(b, zero), maxByte), half));
        const __m128i r8 = _mm_packus_epi16(_mm_packs_epi32(r32, zeroI), zeroI);
        const __m128i g8 = _mm_packus_epi16(_mm_packs_epi32(g32, zeroI), zeroI);
        const __m128i b8 = _mm_packus_epi16(_mm_packs_epi32(b32, zeroI), zeroI);
        const __m128i rg = _mm_unpacklo_epi8(r8, g8);
        const __m128i ba = _mm_unpacklo_epi8(b8, alpha);
        // The low four 16-bit lanes of each packed channel already contain
        // all four pixels. One unpack interleaves RG and BA into RGBA0..3.
        const __m128i rgba = _mm_unpacklo_epi16(rg, ba);
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(output.data() + i * 4u), rgba);
    }
#endif
    for (; i < pixelCount; ++i) {
        const float r = red[i];
        const float g = green[i];
        const float b = blue[i];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
            error = "RLFN produced NaN or infinite pixel values; frame rejected.";
            output.clear();
            return false;
        }
        const std::size_t dst = i * 4u;
        output[dst] = static_cast<uint8_t>(std::clamp(r, 0.0f, 255.0f) + 0.5f);
        output[dst + 1u] = static_cast<uint8_t>(std::clamp(g, 0.0f, 255.0f) + 0.5f);
        output[dst + 2u] = static_cast<uint8_t>(std::clamp(b, 0.0f, 255.0f) + 0.5f);
        output[dst + 3u] = 255u;
    }
    return true;
}


RlfnRuntime::RlfnRuntime()
#ifdef ARS1_HAS_ONNXRUNTIME
    : m_env(ORT_LOGGING_LEVEL_WARNING, "FAS1-RLFN")
#endif
{}

RlfnRuntime::~RlfnRuntime() {
    Shutdown();
}

void RlfnRuntime::ReleaseGpuDmlAllocations() noexcept {
#ifdef ARS1_HAS_ONNXRUNTIME
    if (m_dmlApi) {
        const auto* dmlApi = static_cast<const OrtDmlApi*>(m_dmlApi);
        if (m_gpuInputDmlAllocation) {
            OrtStatus* status = dmlApi->FreeGPUAllocation(m_gpuInputDmlAllocation);
            if (status) Ort::GetApi().ReleaseStatus(status);
            m_gpuInputDmlAllocation = nullptr;
        }
        if (m_gpuOutputDmlAllocation) {
            OrtStatus* status = dmlApi->FreeGPUAllocation(m_gpuOutputDmlAllocation);
            if (status) Ort::GetApi().ReleaseStatus(status);
            m_gpuOutputDmlAllocation = nullptr;
        }
    } else {
        m_gpuInputDmlAllocation = nullptr;
        m_gpuOutputDmlAllocation = nullptr;
    }
#endif
}

void RlfnRuntime::Shutdown() {
    m_scale = 4;
#ifdef ARS1_HAS_ONNXRUNTIME
    ReleaseGpuDmlAllocations();
    m_session.reset();
    m_dmlDevice = nullptr;
    m_d3d12Queue = nullptr;
    m_d3d12Device = nullptr;
    m_gpuInteropConfigured = false;
    m_gpuSharedInputTexture = nullptr;
    m_gpuSharedOutputTexture = nullptr;
    m_gpuInputTensor = nullptr;
    m_gpuOutputTensor = nullptr;
    m_gpuSharedFence = nullptr;
    m_gpuRootSignature = nullptr;
    m_gpuRgbaToTensorPso = nullptr;
    m_gpuTensorToRgbaPso = nullptr;
    m_gpuDescriptorHeap = nullptr;
    m_gpuDescriptorIncrement = 0;
    m_gpuInteropWidth = 0;
    m_gpuInteropHeight = 0;
    m_dmlApi = nullptr;
    if (m_dmlModule) {
        ::FreeLibrary(m_dmlModule);
        m_dmlModule = nullptr;
    }
    m_inputName.clear();
    m_outputName.clear();
#endif
}

bool RlfnRuntime::IsInitialized() const noexcept {
#ifdef ARS1_HAS_ONNXRUNTIME
    return static_cast<bool>(m_session);
#else
    return false;
#endif
}

const char* RlfnRuntime::GetProviderName() const noexcept {
    return m_provider == RlfnExecutionProvider::DirectML ? "DirectML" : "CPU";
}

bool RlfnRuntime::Initialize(
    const std::wstring& modelPath,
    RlfnExecutionProvider provider,
    ID3D11Device* d3d11Device) {
    Shutdown();
#ifndef ARS1_HAS_ONNXRUNTIME
    (void)modelPath;
    (void)provider;
    (void)d3d11Device;
    LogError("This build does not include ONNX Runtime. Rebuild with ARS1_ENABLE_ONNXRUNTIME=ON.");
    return false;
#else
    if (modelPath.empty() ||
        (provider == RlfnExecutionProvider::DirectML && !d3d11Device)) {
        LogError("RLFN requires a model path and, for DirectML, the active D3D11 device.");
        return false;
    }

    try {
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.DisableMemPattern();

        if (provider == RlfnExecutionProvider::DirectML) {
            // DirectML owns GPU execution. Keep ONNX Runtime's CPU-side
            // scheduling deliberately small so preprocessing/driver work does
            // not spawn a large worker pool that competes with the game.
            // DirectML requires sequential graph execution and disabled memory
            // patterns; retain those provider constraints.
            options.SetIntraOpNumThreads(1);
            options.SetInterOpNumThreads(1);

            const OrtDmlApi* dmlApi = nullptr;
            Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi(
                "DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dmlApi)));
            if (!dmlApi) {
                throw std::runtime_error("ONNX Runtime did not expose the DirectML provider API.");
            }
            m_dmlApi = dmlApi;
            // Build the D3D12 device from the exact adapter used by FAS1's
            // D3D11 renderer. The DML1 provider and the live GPU-resident
            // texture/tensor bridge share this device and compute queue.
            winrt::com_ptr<IDXGIDevice> dxgiDevice;
            HRESULT hr = d3d11Device->QueryInterface(IID_PPV_ARGS(dxgiDevice.put()));
            if (FAILED(hr)) {
                throw std::runtime_error("Could not query IDXGIDevice from the active D3D11 device.");
            }

            winrt::com_ptr<IDXGIAdapter> adapter;
            hr = dxgiDevice->GetAdapter(adapter.put());
            if (FAILED(hr)) {
                throw std::runtime_error("Could not obtain the DXGI adapter for the active D3D11 device.");
            }

            hr = ::D3D12CreateDevice(
                adapter.get(), D3D_FEATURE_LEVEL_11_0,
                IID_PPV_ARGS(m_d3d12Device.put()));
            if (FAILED(hr)) {
                throw std::runtime_error("Could not create a matching D3D12 device for DirectML.");
            }

            D3D12_COMMAND_QUEUE_DESC queueDesc{};
            queueDesc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            hr = m_d3d12Device->CreateCommandQueue(
                &queueDesc, IID_PPV_ARGS(m_d3d12Queue.put()));
            if (FAILED(hr)) {
                throw std::runtime_error("Could not create the DirectML D3D12 compute queue.");
            }

            // Load the redistributable from the application directory. This
            // avoids requiring a DirectML import library at link time while
            // keeping the exact runtime DLL packaged beside ARS1.exe.
            m_dmlModule = ::LoadLibraryW(L"DirectML.dll");
            if (!m_dmlModule) {
                throw std::runtime_error("Could not load DirectML.dll beside ARS1.exe.");
            }
            using DMLCreateDevice1Fn = decltype(&::DMLCreateDevice1);
            const auto createDmlDevice1 = reinterpret_cast<DMLCreateDevice1Fn>(
                ::GetProcAddress(m_dmlModule, "DMLCreateDevice1"));
            if (!createDmlDevice1) {
                throw std::runtime_error("DirectML.dll does not export DMLCreateDevice1.");
            }
            hr = createDmlDevice1(
                m_d3d12Device.get(),
                DML_CREATE_DEVICE_FLAG_NONE,
                DML_FEATURE_LEVEL_1_0,
                IID_PPV_ARGS(m_dmlDevice.put()));
            if (FAILED(hr)) {
                throw std::runtime_error("Could not create an IDMLDevice on the FAS1 D3D12 adapter.");
            }

            Ort::ThrowOnError(dmlApi->SessionOptionsAppendExecutionProvider_DML1(
                options, m_dmlDevice.get(), m_d3d12Queue.get()));
        }

        auto session = std::make_unique<Ort::Session>(m_env, modelPath.c_str(), options);
        if (session->GetInputCount() != 1 || session->GetOutputCount() != 1) {
            throw std::runtime_error("RLFN model must expose exactly one input and one output.");
        }

        Ort::AllocatorWithDefaultOptions allocator;
        const auto modelMetadata = session->GetModelMetadata();
        auto scaleMetadata = modelMetadata.LookupCustomMetadataMapAllocated(
            "ars1.scale", allocator);
        if (!scaleMetadata) {
            throw std::runtime_error("RLFN ONNX model is missing required ars1.scale metadata.");
        }
        const unsigned long parsedScale = std::stoul(scaleMetadata.get());
        if (parsedScale != 2ul && parsedScale != 4ul) {
            throw std::runtime_error("RLFN ONNX ars1.scale must be 2 or 4.");
        }
        const uint32_t modelScale = static_cast<uint32_t>(parsedScale);

        // The official ByteDance test helper converts RGB uint8 pixels to
        // float32 and divides by 255 before the network. FAS1's exported ONNX
        // wrapper keeps the native 0..255 interface, normalizes internally,
        // and rescales its output back to 0..255. Reject older exports that
        // accidentally fed byte-scale values directly into the raw network.
        const auto inputRange = modelMetadata.LookupCustomMetadataMapAllocated(
            "ars1.input_range", allocator);
        const auto networkInputRange = modelMetadata.LookupCustomMetadataMapAllocated(
            "ars1.network_input_range", allocator);
        const auto outputRange = modelMetadata.LookupCustomMetadataMapAllocated(
            "ars1.output_range", allocator);
        if (!inputRange || !networkInputRange || !outputRange ||
            std::string(inputRange.get()) != "0..255" ||
            std::string(networkInputRange.get()) != "0..1" ||
            std::string(outputRange.get()) != "0..255") {
            throw std::runtime_error(
                "RLFN ONNX preprocessing contract is missing or incompatible; "
                "expected external input/output 0..255 with network input normalized to 0..1.");
        }

        auto inputName = session->GetInputNameAllocated(0, allocator);
        auto outputName = session->GetOutputNameAllocated(0, allocator);
        if (!inputName || !outputName) {
            throw std::runtime_error("Could not read RLFN ONNX input/output names.");
        }

        auto inputInfo = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        auto outputInfo = session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
        if (inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("RLFN ONNX input and output must be float32 tensors.");
        }

        const auto inputShape = inputInfo.GetShape();
        const auto outputShape = outputInfo.GetShape();
        if (inputShape.size() != 4 || outputShape.size() != 4 ||
            (inputShape[1] > 0 && inputShape[1] != 3) ||
            (outputShape[1] > 0 && outputShape[1] != 3)) {
            throw std::runtime_error("RLFN ONNX contract must be NCHW RGB.");
        }

        m_inputName = inputName.get();
        m_outputName = outputName.get();
        m_session = std::move(session);
        m_provider = provider;
        m_scale = modelScale;
        LogInfo(std::string("RLFN ONNX session ready (") + GetProviderName() +
            ", scale x" + std::to_string(m_scale) + ").");
        return true;
    } catch (const Ort::Exception& ex) {
        LogError(std::string("RLFN ONNX Runtime initialization failed: ") + ex.what());
    } catch (const std::exception& ex) {
        LogError(std::string("RLFN initialization failed: ") + ex.what());
    }
    Shutdown();
    return false;
#endif
}

bool RlfnRuntime::Run(
    const float* input,
    uint32_t width,
    uint32_t height,
    std::vector<float>& output,
    std::string& error) {
    output.clear();
    error.clear();
#ifndef ARS1_HAS_ONNXRUNTIME
    (void)input;
    (void)width;
    (void)height;
    error = "ONNX Runtime is not enabled in this build.";
    return false;
#else
    if (!m_session) {
        error = "RLFN session is not initialized.";
        return false;
    }
    if (!input || width == 0 || height == 0 ||
        width > static_cast<uint32_t>(std::numeric_limits<int64_t>::max() / m_scale) ||
        height > static_cast<uint32_t>(std::numeric_limits<int64_t>::max() / m_scale)) {
        error = "Invalid RLFN input pointer or dimensions.";
        return false;
    }

    constexpr uint64_t kMaxInputPixels = 1024ull * 1024ull;
    const uint64_t inputPixels = static_cast<uint64_t>(width) * height;
    if (inputPixels > kMaxInputPixels) {
        error = "RLFN full-frame inference is currently limited to 1 megapixel; tiled inference is still being developed.";
        return false;
    }
    const uint64_t inputCount64 = inputPixels * 3u;
    const uint64_t outputWidth = static_cast<uint64_t>(width) * m_scale;
    const uint64_t outputHeight = static_cast<uint64_t>(height) * m_scale;
    const uint64_t outputCount64 = outputWidth * outputHeight * 3u;
    if (inputCount64 > std::numeric_limits<std::size_t>::max() ||
        outputCount64 > std::numeric_limits<std::size_t>::max() ||
        outputCount64 > output.max_size()) {
        error = "RLFN tensor dimensions exceed the addressable memory range.";
        return false;
    }

    try {
        const std::array<int64_t, 4> inputShape{
            1, 3, static_cast<int64_t>(height), static_cast<int64_t>(width)};
        auto memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inputTensor = Ort::Value::CreateTensor<float>(
            memoryInfo, const_cast<float*>(input),
            static_cast<std::size_t>(inputCount64),
            inputShape.data(), inputShape.size());

        // Bind the model output directly to the worker-owned vector. The previous
        // Run() overload allocated an ORT output tensor and then copied the entire
        // NCHW frame into this vector, adding another full-frame CPU memory pass.
        output.resize(static_cast<std::size_t>(outputCount64));
        const std::array<int64_t, 4> outputShape{
            1, 3, static_cast<int64_t>(outputHeight), static_cast<int64_t>(outputWidth)};
        auto outputTensor = Ort::Value::CreateTensor<float>(
            memoryInfo, output.data(), output.size(),
            outputShape.data(), outputShape.size());

        const char* inputNames[] = { m_inputName.c_str() };
        const char* outputNames[] = { m_outputName.c_str() };
        m_session->Run(
            Ort::RunOptions{ nullptr },
            inputNames, &inputTensor, 1,
            outputNames, &outputTensor, 1);

        if (!outputTensor.IsTensor()) {
            throw std::runtime_error("RLFN returned an invalid output value.");
        }
        const auto outputInfo = outputTensor.GetTensorTypeAndShapeInfo();
        const std::array<int64_t, 4> expectedShape{
            1, 3, static_cast<int64_t>(outputHeight), static_cast<int64_t>(outputWidth)};
        const auto actualShape = outputInfo.GetShape();
        if (actualShape.size() != expectedShape.size() ||
            !std::equal(actualShape.begin(), actualShape.end(), expectedShape.begin())) {
            std::ostringstream message;
            message << "RLFN output shape mismatch; expected [1,3,"
                    << outputHeight << "," << outputWidth << "].";
            throw std::runtime_error(message.str());
        }
        return true;
    } catch (const Ort::Exception& ex) {
        error = std::string("RLFN inference failed: ") + ex.what();
    } catch (const std::exception& ex) {
        error = std::string("RLFN inference failed: ") + ex.what();
    }
    output.clear();
    return false;
#endif
}




bool RlfnRuntime::RunD3D12Resources(
    ID3D12Resource* inputResource,
    ID3D12Resource* outputResource,
    uint32_t width,
    uint32_t height,
    std::string& error) {
    error.clear();
#ifndef ARS1_HAS_ONNXRUNTIME
    (void)inputResource;
    (void)outputResource;
    (void)width;
    (void)height;
    error = "FAS1 was built without ONNX Runtime support.";
    return false;
#else
    if (!IsInitialized() || m_provider != RlfnExecutionProvider::DirectML ||
        !m_dmlApi || !m_d3d12Device || !m_d3d12Queue ||
        !inputResource || !outputResource) {
        error = "Direct D3D12 inference requires an initialized DirectML runtime and two resources.";
        return false;
    }
    if (width == 0 || height == 0 ||
        static_cast<uint64_t>(width) * height > 1024ull * 1024ull) {
        error = "D3D12 tensor dimensions are invalid or exceed the 1 MP guard.";
        return false;
    }

    const uint64_t inputCount = static_cast<uint64_t>(width) * height * 3ull;
    const uint64_t outputWidth = static_cast<uint64_t>(width) * m_scale;
    const uint64_t outputHeight = static_cast<uint64_t>(height) * m_scale;
    const uint64_t outputCount = outputWidth * outputHeight * 3ull;
    if (inputCount > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        outputCount > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        error = "D3D12 tensor byte count overflow.";
        return false;
    }

    const uint64_t inputBytes = inputCount * sizeof(float);
    const uint64_t outputBytes = outputCount * sizeof(float);
    const D3D12_RESOURCE_DESC inputDesc = inputResource->GetDesc();
    const D3D12_RESOURCE_DESC outputDesc = outputResource->GetDesc();
    if (inputDesc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
        outputDesc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
        inputDesc.Width < inputBytes || outputDesc.Width < outputBytes ||
        (inputDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0 ||
        (outputDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0) {
        error = "D3D12 tensor resources must be sufficiently large UAV-capable buffers.";
        return false;
    }

    winrt::com_ptr<ID3D12Device> inputOwner;
    HRESULT hr = inputResource->GetDevice(IID_PPV_ARGS(inputOwner.put()));
    if (FAILED(hr) || inputOwner.get() != m_d3d12Device.get()) {
        error = "D3D12 input tensor was not created on the runtime's DirectML device.";
        return false;
    }
    winrt::com_ptr<ID3D12Device> outputOwner;
    hr = outputResource->GetDevice(IID_PPV_ARGS(outputOwner.put()));
    if (FAILED(hr) || outputOwner.get() != m_d3d12Device.get()) {
        error = "D3D12 output tensor was not created on the runtime's DirectML device.";
        return false;
    }

    const auto* dmlApi = static_cast<const OrtDmlApi*>(m_dmlApi);
    auto freeDmlAllocation = [dmlApi](void* allocation) {
        if (allocation) {
            OrtStatus* status = dmlApi->FreeGPUAllocation(allocation);
            if (status) {
                Ort::GetApi().ReleaseStatus(status);
            }
        }
    };

    const bool reuseConfiguredAllocations =
        inputResource == m_gpuInputTensor.get() &&
        outputResource == m_gpuOutputTensor.get() &&
        m_gpuInputDmlAllocation && m_gpuOutputDmlAllocation;
    void* inputDmlRaw = nullptr;
    void* outputDmlRaw = nullptr;
    if (!reuseConfiguredAllocations) {
        try {
            Ort::ThrowOnError(dmlApi->CreateGPUAllocationFromD3DResource(
                inputResource, &inputDmlRaw));
            Ort::ThrowOnError(dmlApi->CreateGPUAllocationFromD3DResource(
                outputResource, &outputDmlRaw));
        } catch (const Ort::Exception& ex) {
            if (inputDmlRaw) {
                OrtStatus* status = dmlApi->FreeGPUAllocation(inputDmlRaw);
                if (status) Ort::GetApi().ReleaseStatus(status);
            }
            if (outputDmlRaw) {
                OrtStatus* status = dmlApi->FreeGPUAllocation(outputDmlRaw);
                if (status) Ort::GetApi().ReleaseStatus(status);
            }
            error = std::string("Could not wrap D3D12 tensors for DirectML: ") + ex.what();
            return false;
        }
    }
    std::unique_ptr<void, decltype(freeDmlAllocation)> inputDml(
        inputDmlRaw, freeDmlAllocation);
    std::unique_ptr<void, decltype(freeDmlAllocation)> outputDml(
        outputDmlRaw, freeDmlAllocation);
    void* inputAllocation = reuseConfiguredAllocations
        ? m_gpuInputDmlAllocation : inputDml.get();
    void* outputAllocation = reuseConfiguredAllocations
        ? m_gpuOutputDmlAllocation : outputDml.get();

    const std::array<int64_t, 4> inputShape{
        1, 3, static_cast<int64_t>(height), static_cast<int64_t>(width) };
    const std::array<int64_t, 4> outputShape{
        1, 3, static_cast<int64_t>(outputHeight), static_cast<int64_t>(outputWidth) };
    Ort::MemoryInfo dmlMemoryInfo(
        "DML", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);

    try {
        Ort::Value inputTensor = Ort::Value::CreateTensor(
            dmlMemoryInfo, inputAllocation, static_cast<std::size_t>(inputBytes),
            inputShape.data(), inputShape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        Ort::Value outputTensor = Ort::Value::CreateTensor(
            dmlMemoryInfo, outputAllocation, static_cast<std::size_t>(outputBytes),
            outputShape.data(), outputShape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

        const char* inputNames[] = { m_inputName.c_str() };
        const char* outputNames[] = { m_outputName.c_str() };
        m_session->Run(
            Ort::RunOptions{ nullptr },
            inputNames, &inputTensor, 1,
            outputNames, &outputTensor, 1);
    } catch (const Ort::Exception& ex) {
        error = std::string("DML external-resource inference failed: ") + ex.what();
        return false;
    }

    return true;
#endif
}

bool RlfnRuntime::RunD3D12Buffers(
    const std::vector<float>& inputNchw,
    uint32_t width,
    uint32_t height,
    std::vector<float>& outputNchw,
    std::string& error) {
    error.clear();
    outputNchw.clear();
#ifndef ARS1_HAS_ONNXRUNTIME
    (void)inputNchw;
    (void)width;
    (void)height;
    error = "FAS1 was built without ONNX Runtime support.";
    return false;
#else
    if (!IsInitialized() || m_provider != RlfnExecutionProvider::DirectML ||
        !m_dmlApi || !m_d3d12Device || !m_d3d12Queue) {
        error = "D3D12 tensor binding requires an initialized DirectML runtime.";
        return false;
    }
    if (width == 0 || height == 0 ||
        static_cast<uint64_t>(width) * height > 1024ull * 1024ull) {
        error = "D3D12 tensor input dimensions are invalid or exceed the 1 MP guard.";
        return false;
    }

    const uint64_t inputCount64 = static_cast<uint64_t>(width) * height * 3ull;
    const uint64_t outputWidth64 = static_cast<uint64_t>(width) * m_scale;
    const uint64_t outputHeight64 = static_cast<uint64_t>(height) * m_scale;
    const uint64_t outputCount64 = outputWidth64 * outputHeight64 * 3ull;
    if (inputCount64 > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        outputCount64 > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        inputNchw.size() != static_cast<std::size_t>(inputCount64)) {
        error = "D3D12 tensor input/output byte count overflow or input shape mismatch.";
        return false;
    }

    const std::size_t inputBytes =
        static_cast<std::size_t>(inputCount64) * sizeof(float);
    const std::size_t outputBytes =
        static_cast<std::size_t>(outputCount64) * sizeof(float);
    auto createBuffer = [&](D3D12_HEAP_TYPE heapType,
                            uint64_t byteWidth,
                            D3D12_RESOURCE_FLAGS flags,
                            D3D12_RESOURCE_STATES initialState,
                            winrt::com_ptr<ID3D12Resource>& resource) -> HRESULT {
        D3D12_HEAP_PROPERTIES heapProperties{};
        heapProperties.Type = heapType;
        heapProperties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        heapProperties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        heapProperties.CreationNodeMask = 1;
        heapProperties.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Alignment = 0;
        desc.Width = byteWidth;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = flags;

        return m_d3d12Device->CreateCommittedResource(
            &heapProperties,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initialState,
            nullptr,
            IID_PPV_ARGS(resource.put()));
    };

    auto createCommandList = [&](winrt::com_ptr<ID3D12CommandAllocator>& allocator,
                                 winrt::com_ptr<ID3D12GraphicsCommandList>& list) -> HRESULT {
        HRESULT hr = m_d3d12Device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(allocator.put()));
        if (FAILED(hr)) {
            return hr;
        }
        return m_d3d12Device->CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            allocator.get(),
            nullptr,
            IID_PPV_ARGS(list.put()));
    };

    auto execute = [&](ID3D12GraphicsCommandList* list) -> HRESULT {
        HRESULT hr = list->Close();
        if (FAILED(hr)) {
            return hr;
        }
        ID3D12CommandList* lists[] = { list };
        m_d3d12Queue->ExecuteCommandLists(1, lists);
        return S_OK;
    };

    auto waitForQueue = [&]() -> HRESULT {
        winrt::com_ptr<ID3D12Fence> fence;
        HRESULT hr = m_d3d12Device->CreateFence(
            0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence.put()));
        if (FAILED(hr)) {
            return hr;
        }
        HANDLE eventHandle = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!eventHandle) {
            return HRESULT_FROM_WIN32(::GetLastError());
        }
        const UINT64 fenceValue = 1;
        hr = m_d3d12Queue->Signal(fence.get(), fenceValue);
        if (SUCCEEDED(hr)) {
            hr = fence->SetEventOnCompletion(fenceValue, eventHandle);
        }
        if (SUCCEEDED(hr)) {
            const DWORD waitResult = ::WaitForSingleObject(eventHandle, 30000);
            if (waitResult != WAIT_OBJECT_0) {
                hr = waitResult == WAIT_TIMEOUT
                    ? HRESULT_FROM_WIN32(ERROR_TIMEOUT)
                    : HRESULT_FROM_WIN32(::GetLastError());
            }
        }
        ::CloseHandle(eventHandle);
        return hr;
    };

    winrt::com_ptr<ID3D12Resource> inputUpload;
    winrt::com_ptr<ID3D12Resource> inputGpu;
    winrt::com_ptr<ID3D12Resource> outputGpu;
    winrt::com_ptr<ID3D12Resource> outputReadback;
    HRESULT hr = createBuffer(
        D3D12_HEAP_TYPE_UPLOAD, inputBytes, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ, inputUpload);
    if (FAILED(hr)) {
        error = "Could not create D3D12 input upload buffer: " + FormatHResult(hr);
        return false;
    }
    hr = createBuffer(
        D3D12_HEAP_TYPE_DEFAULT, inputBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON, inputGpu);
    if (FAILED(hr)) {
        error = "Could not create D3D12 input tensor buffer: " + FormatHResult(hr);
        return false;
    }
    hr = createBuffer(
        D3D12_HEAP_TYPE_DEFAULT, outputBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON, outputGpu);
    if (FAILED(hr)) {
        error = "Could not create D3D12 output tensor buffer: " + FormatHResult(hr);
        return false;
    }
    hr = createBuffer(
        D3D12_HEAP_TYPE_READBACK, outputBytes, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST, outputReadback);
    if (FAILED(hr)) {
        error = "Could not create D3D12 output readback buffer: " + FormatHResult(hr);
        return false;
    }

    void* uploadData = nullptr;
    D3D12_RANGE noRead{ 0, 0 };
    hr = inputUpload->Map(0, &noRead, &uploadData);
    if (FAILED(hr) || !uploadData) {
        error = "Could not map D3D12 input upload buffer: " + FormatHResult(hr);
        return false;
    }
    std::memcpy(uploadData, inputNchw.data(), inputBytes);
    D3D12_RANGE writtenRange{ 0, inputBytes };
    inputUpload->Unmap(0, &writtenRange);

    winrt::com_ptr<ID3D12CommandAllocator> uploadAllocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> uploadList;
    hr = createCommandList(uploadAllocator, uploadList);
    if (FAILED(hr)) {
        error = "Could not create D3D12 upload command list: " + FormatHResult(hr);
        return false;
    }

    D3D12_RESOURCE_BARRIER inputToCopy{};
    inputToCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    inputToCopy.Transition.pResource = inputGpu.get();
    inputToCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    inputToCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    inputToCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    uploadList->ResourceBarrier(1, &inputToCopy);
    uploadList->CopyBufferRegion(inputGpu.get(), 0, inputUpload.get(), 0, inputBytes);

    D3D12_RESOURCE_BARRIER inputToCommon{};
    inputToCommon.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    inputToCommon.Transition.pResource = inputGpu.get();
    inputToCommon.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    inputToCommon.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    inputToCommon.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    uploadList->ResourceBarrier(1, &inputToCommon);
    hr = execute(uploadList.get());
    if (FAILED(hr)) {
        error = "Could not submit D3D12 input upload: " + FormatHResult(hr);
        return false;
    }

    if (!RunD3D12Resources(inputGpu.get(), outputGpu.get(), width, height, error)) {
        return false;
    }

    winrt::com_ptr<ID3D12CommandAllocator> readbackAllocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> readbackList;
    hr = createCommandList(readbackAllocator, readbackList);
    if (FAILED(hr)) {
        error = "Could not create D3D12 readback command list: " + FormatHResult(hr);
        return false;
    }

    D3D12_RESOURCE_BARRIER outputToCopy{};
    outputToCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    outputToCopy.Transition.pResource = outputGpu.get();
    outputToCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    outputToCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    outputToCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    readbackList->ResourceBarrier(1, &outputToCopy);
    readbackList->CopyBufferRegion(
        outputReadback.get(), 0, outputGpu.get(), 0, outputBytes);
    hr = execute(readbackList.get());
    if (FAILED(hr)) {
        error = "Could not submit D3D12 output readback: " + FormatHResult(hr);
        return false;
    }
    hr = waitForQueue();
    if (FAILED(hr)) {
        error = "D3D12 output readback fence wait failed: " + FormatHResult(hr);
        return false;
    }

    void* readbackData = nullptr;
    D3D12_RANGE readRange{ 0, outputBytes };
    hr = outputReadback->Map(0, &readRange, &readbackData);
    if (FAILED(hr) || !readbackData) {
        error = "Could not map D3D12 output readback buffer: " + FormatHResult(hr);
        return false;
    }
    outputNchw.resize(static_cast<std::size_t>(outputCount64));
    std::memcpy(outputNchw.data(), readbackData, outputBytes);
    D3D12_RANGE noWrites{ 0, 0 };
    outputReadback->Unmap(0, &noWrites);

    if (!std::all_of(outputNchw.begin(), outputNchw.end(),
        [](float value) { return std::isfinite(value); })) {
        outputNchw.clear();
        error = "DML external-buffer inference returned non-finite output values.";
        return false;
    }
    return true;
#endif
}

bool RlfnRuntime::ConfigureGpuInterop(
    ID3D11Texture2D* inputTexture,
    ID3D11Texture2D* outputTexture,
    ID3D11Fence* sharedFence,
    uint32_t width,
    uint32_t height,
    std::string& error) {
    error.clear();
#ifndef ARS1_HAS_ONNXRUNTIME
    (void)inputTexture;
    (void)outputTexture;
    (void)sharedFence;
    (void)width;
    (void)height;
    error = "GPU interop requires an ONNX Runtime DirectML build.";
    return false;
#else
    ReleaseGpuDmlAllocations();
    m_gpuInteropConfigured = false;
    m_gpuSharedInputTexture = nullptr;
    m_gpuSharedOutputTexture = nullptr;
    m_gpuInputTensor = nullptr;
    m_gpuOutputTensor = nullptr;
    m_gpuSharedFence = nullptr;
    m_gpuRootSignature = nullptr;
    m_gpuRgbaToTensorPso = nullptr;
    m_gpuTensorToRgbaPso = nullptr;
    m_gpuDescriptorHeap = nullptr;
    m_gpuDescriptorIncrement = 0;
    m_gpuInteropWidth = 0;
    m_gpuInteropHeight = 0;

    if (!IsInitialized() || m_provider != RlfnExecutionProvider::DirectML ||
        !m_d3d12Device || !m_d3d12Queue || !m_dmlApi ||
        !inputTexture || !outputTexture || !sharedFence ||
        width == 0 || height == 0 ||
        static_cast<uint64_t>(width) * height > 1024ull * 1024ull) {
        error = "GPU interop requires a valid DirectML runtime and bounded shared textures.";
        return false;
    }

    const uint64_t outputWidth64 = static_cast<uint64_t>(width) * m_scale;
    const uint64_t outputHeight64 = static_cast<uint64_t>(height) * m_scale;
    const uint64_t inputPixels = static_cast<uint64_t>(width) * height;
    const uint64_t outputPixels = outputWidth64 * outputHeight64;
    const uint64_t inputFloats = inputPixels * 3ull;
    const uint64_t outputFloats = outputPixels * 3ull;
    if (outputWidth64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        outputHeight64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        inputFloats > std::numeric_limits<uint64_t>::max() / sizeof(float) ||
        outputFloats > std::numeric_limits<uint64_t>::max() / sizeof(float) ||
        inputFloats > std::numeric_limits<UINT>::max() ||
        outputFloats > std::numeric_limits<UINT>::max()) {
        error = "GPU interop tensor dimensions exceed D3D12 descriptor limits.";
        return false;
    }

    D3D11_TEXTURE2D_DESC inputDesc{};
    inputTexture->GetDesc(&inputDesc);
    D3D11_TEXTURE2D_DESC outputDesc{};
    outputTexture->GetDesc(&outputDesc);
    if (inputDesc.Width != width || inputDesc.Height != height ||
        inputDesc.Format != DXGI_FORMAT_R8G8B8A8_UNORM ||
        inputDesc.SampleDesc.Count != 1 ||
        (inputDesc.MiscFlags &
            (D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE)) !=
            (D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE) ||
        outputDesc.Width != outputWidth64 || outputDesc.Height != outputHeight64 ||
        outputDesc.Format != DXGI_FORMAT_R8G8B8A8_UNORM ||
        outputDesc.SampleDesc.Count != 1 ||
        (outputDesc.MiscFlags &
            (D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE)) !=
            (D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE)) {
        error = "GPU interop textures must use shared NT handles and exact RGBA8 model dimensions.";
        return false;
    }

    const auto openSharedTexture = [this, &error](
        ID3D11Texture2D* texture,
        winrt::com_ptr<ID3D12Resource>& resource,
        const char* label) -> bool {
        winrt::com_ptr<IDXGIResource1> dxgiResource;
        HRESULT localHr = texture->QueryInterface(IID_PPV_ARGS(dxgiResource.put()));
        if (FAILED(localHr)) {
            error = std::string("Could not query IDXGIResource1 for ") + label + ": " +
                FormatHResult(localHr);
            return false;
        }
        HANDLE handle = nullptr;
        localHr = dxgiResource->CreateSharedHandle(
            nullptr,
            DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
            nullptr,
            &handle);
        if (FAILED(localHr) || !handle) {
            error = std::string("Could not create shared handle for ") + label + ": " +
                FormatHResult(localHr);
            return false;
        }
        localHr = m_d3d12Device->OpenSharedHandle(
            handle, IID_PPV_ARGS(resource.put()));
        ::CloseHandle(handle);
        if (FAILED(localHr) || !resource) {
            error = std::string("D3D12 could not open shared ") + label + ": " +
                FormatHResult(localHr);
            return false;
        }
        return true;
    };

    if (!openSharedTexture(inputTexture, m_gpuSharedInputTexture, "RLFN input texture") ||
        !openSharedTexture(outputTexture, m_gpuSharedOutputTexture, "RLFN output texture")) {
        return false;
    }

    HANDLE fenceHandle = nullptr;
    HRESULT hr = sharedFence->CreateSharedHandle(
        nullptr, GENERIC_ALL, nullptr, &fenceHandle);
    if (FAILED(hr) || !fenceHandle) {
        error = "Could not create the shared D3D11/D3D12 fence handle: " + FormatHResult(hr);
        return false;
    }
    hr = m_d3d12Device->OpenSharedHandle(
        fenceHandle, IID_PPV_ARGS(m_gpuSharedFence.put()));
    ::CloseHandle(fenceHandle);
    if (FAILED(hr) || !m_gpuSharedFence) {
        error = "D3D12 could not open the shared D3D11 fence: " + FormatHResult(hr);
        return false;
    }

    const auto createTensorBuffer = [this](
        uint64_t byteWidth,
        winrt::com_ptr<ID3D12Resource>& resource) -> HRESULT {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        heap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = byteWidth;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        return m_d3d12Device->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr,
            IID_PPV_ARGS(resource.put()));
    };

    hr = createTensorBuffer(inputFloats * sizeof(float), m_gpuInputTensor);
    if (FAILED(hr)) {
        error = "Could not allocate the GPU RLFN input tensor: " + FormatHResult(hr);
        return false;
    }
    hr = createTensorBuffer(outputFloats * sizeof(float), m_gpuOutputTensor);
    if (FAILED(hr)) {
        error = "Could not allocate the GPU RLFN output tensor: " + FormatHResult(hr);
        return false;
    }

    // These D3D12 tensor buffers are reused for every GPU-resident inference.
    // Wrap them once; recreating/freeing ONNX Runtime external allocations on
    // every image adds avoidable CPU/driver work to the AI path.
    const auto* dmlApi = static_cast<const OrtDmlApi*>(m_dmlApi);
    try {
        Ort::ThrowOnError(dmlApi->CreateGPUAllocationFromD3DResource(
            m_gpuInputTensor.get(), &m_gpuInputDmlAllocation));
        Ort::ThrowOnError(dmlApi->CreateGPUAllocationFromD3DResource(
            m_gpuOutputTensor.get(), &m_gpuOutputDmlAllocation));
    } catch (const Ort::Exception& ex) {
        ReleaseGpuDmlAllocations();
        error = std::string("Could not cache DirectML external tensor allocations: ") + ex.what();
        return false;
    }

    static constexpr char rgbaToTensorShader[] = R"(
        Texture2D<float4> SourceImage : register(t0);
        RWStructuredBuffer<float> InputTensor : register(u0);
        cbuffer Params : register(b0) {
            uint Width;
            uint Height;
            uint Pad0;
            uint Pad1;
        };
        [numthreads(8, 8, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            if (tid.x >= Width || tid.y >= Height) return;
            float4 pixel = SourceImage.Load(int3(tid.xy, 0));
            uint plane = Width * Height;
            uint index = tid.y * Width + tid.x;
            InputTensor[index] = pixel.r * 255.0;
            InputTensor[plane + index] = pixel.g * 255.0;
            InputTensor[plane * 2 + index] = pixel.b * 255.0;
        })";

    static constexpr char tensorToRgbaShader[] = R"(
        StructuredBuffer<float> OutputTensor : register(t0);
        RWTexture2D<float4> OutputImage : register(u0);
        cbuffer Params : register(b0) {
            uint Width;
            uint Height;
            uint PlaneSize;
            uint Pad0;
        };
        [numthreads(8, 8, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            if (tid.x >= Width || tid.y >= Height) return;
            uint index = tid.y * Width + tid.x;
            float r = saturate(OutputTensor[index] / 255.0);
            float g = saturate(OutputTensor[PlaneSize + index] / 255.0);
            float b = saturate(OutputTensor[PlaneSize * 2 + index] / 255.0);
            OutputImage[tid.xy] = float4(r, g, b, 1.0);
        })";

    const auto compileCompute = [](const char* source, SIZE_T length,
                                   winrt::com_ptr<ID3DBlob>& blob,
                                   std::string& compileError) -> bool {
        winrt::com_ptr<ID3DBlob> errors;
        const HRESULT compileHr = ::D3DCompile(
            source, length, "FAS1_RLFN_GPU.hlsl", nullptr, nullptr,
            "CSMain", "cs_5_1",
            D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0, blob.put(), errors.put());
        if (FAILED(compileHr) || !blob) {
            compileError = errors && errors->GetBufferSize()
                ? std::string(static_cast<const char*>(errors->GetBufferPointer()),
                              errors->GetBufferSize())
                : FormatHResult(compileHr);
            return false;
        }
        return true;
    };

    winrt::com_ptr<ID3DBlob> inputShaderBlob;
    winrt::com_ptr<ID3DBlob> outputShaderBlob;
    if (!compileCompute(rgbaToTensorShader, sizeof(rgbaToTensorShader) - 1,
                        inputShaderBlob, error) ||
        !compileCompute(tensorToRgbaShader, sizeof(tensorToRgbaShader) - 1,
                        outputShaderBlob, error)) {
        error = "Could not compile GPU RLFN conversion shaders: " + error;
        return false;
    }

    D3D12_DESCRIPTOR_RANGE ranges[2]{};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 1;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 1;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    D3D12_ROOT_PARAMETER rootParameters[3]{};
    rootParameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rootParameters[0].DescriptorTable.NumDescriptorRanges = 1;
    rootParameters[0].DescriptorTable.pDescriptorRanges = &ranges[0];
    rootParameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rootParameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rootParameters[1].DescriptorTable.NumDescriptorRanges = 1;
    rootParameters[1].DescriptorTable.pDescriptorRanges = &ranges[1];
    rootParameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rootParameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rootParameters[2].Constants.ShaderRegister = 0;
    rootParameters[2].Constants.RegisterSpace = 0;
    rootParameters[2].Constants.Num32BitValues = 4;
    rootParameters[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rootDesc{};
    rootDesc.NumParameters = static_cast<UINT>(std::size(rootParameters));
    rootDesc.pParameters = rootParameters;
    rootDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    winrt::com_ptr<ID3DBlob> rootBlob;
    winrt::com_ptr<ID3DBlob> rootErrors;
    hr = ::D3D12SerializeRootSignature(
        &rootDesc, D3D_ROOT_SIGNATURE_VERSION_1, rootBlob.put(), rootErrors.put());
    if (FAILED(hr) || !rootBlob) {
        error = "Could not serialize the GPU RLFN root signature: " + FormatHResult(hr);
        return false;
    }
    hr = m_d3d12Device->CreateRootSignature(
        0, rootBlob->GetBufferPointer(), rootBlob->GetBufferSize(),
        IID_PPV_ARGS(m_gpuRootSignature.put()));
    if (FAILED(hr)) {
        error = "Could not create the GPU RLFN root signature: " + FormatHResult(hr);
        return false;
    }

    const auto createComputePso = [this](
        ID3DBlob* shader, winrt::com_ptr<ID3D12PipelineState>& pso) -> HRESULT {
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = m_gpuRootSignature.get();
        desc.CS.pShaderBytecode = shader->GetBufferPointer();
        desc.CS.BytecodeLength = shader->GetBufferSize();
        return m_d3d12Device->CreateComputePipelineState(
            &desc, IID_PPV_ARGS(pso.put()));
    };
    hr = createComputePso(inputShaderBlob.get(), m_gpuRgbaToTensorPso);
    if (FAILED(hr)) {
        error = "Could not create the RGBA-to-NCHW compute pipeline: " + FormatHResult(hr);
        return false;
    }
    hr = createComputePso(outputShaderBlob.get(), m_gpuTensorToRgbaPso);
    if (FAILED(hr)) {
        error = "Could not create the NCHW-to-RGBA compute pipeline: " + FormatHResult(hr);
        return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.NumDescriptors = 4;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    hr = m_d3d12Device->CreateDescriptorHeap(
        &heapDesc, IID_PPV_ARGS(m_gpuDescriptorHeap.put()));
    if (FAILED(hr)) {
        error = "Could not create GPU RLFN descriptor heap: " + FormatHResult(hr);
        return false;
    }
    m_gpuDescriptorIncrement = m_d3d12Device->GetDescriptorHandleIncrementSize(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle =
        m_gpuDescriptorHeap->GetCPUDescriptorHandleForHeapStart();
    const auto cpuAt = [&](UINT index) {
        D3D12_CPU_DESCRIPTOR_HANDLE handle = cpuHandle;
        handle.ptr += static_cast<SIZE_T>(index) * m_gpuDescriptorIncrement;
        return handle;
    };

    D3D12_SHADER_RESOURCE_VIEW_DESC textureSrv{};
    textureSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    textureSrv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    textureSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    textureSrv.Texture2D.MipLevels = 1;
    m_d3d12Device->CreateShaderResourceView(
        m_gpuSharedInputTexture.get(), &textureSrv, cpuAt(0));

    D3D12_UNORDERED_ACCESS_VIEW_DESC inputTensorUav{};
    inputTensorUav.Format = DXGI_FORMAT_UNKNOWN;
    inputTensorUav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    inputTensorUav.Buffer.NumElements = static_cast<UINT>(inputFloats);
    inputTensorUav.Buffer.StructureByteStride = sizeof(float);
    m_d3d12Device->CreateUnorderedAccessView(
        m_gpuInputTensor.get(), nullptr, &inputTensorUav, cpuAt(1));

    D3D12_SHADER_RESOURCE_VIEW_DESC outputTensorSrv{};
    outputTensorSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    outputTensorSrv.Format = DXGI_FORMAT_UNKNOWN;
    outputTensorSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    outputTensorSrv.Buffer.NumElements = static_cast<UINT>(outputFloats);
    outputTensorSrv.Buffer.StructureByteStride = sizeof(float);
    m_d3d12Device->CreateShaderResourceView(
        m_gpuOutputTensor.get(), &outputTensorSrv, cpuAt(2));

    D3D12_UNORDERED_ACCESS_VIEW_DESC outputTextureUav{};
    outputTextureUav.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    outputTextureUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_d3d12Device->CreateUnorderedAccessView(
        m_gpuSharedOutputTexture.get(), nullptr, &outputTextureUav, cpuAt(3));

    m_gpuInteropWidth = width;
    m_gpuInteropHeight = height;
    m_gpuInteropConfigured = true;
    LogInfo("RLFN GPU-resident bridge configured: D3D11 shared RGBA8 -> D3D12 NCHW tensors -> DirectML -> shared RGBA8.");
    return true;
#endif
}

bool RlfnRuntime::IsGpuInteropConfigured() const noexcept {
#ifdef ARS1_HAS_ONNXRUNTIME
    return m_gpuInteropConfigured;
#else
    return false;
#endif
}

bool RlfnRuntime::RunGpuInterop(
    uint32_t width,
    uint32_t height,
    uint64_t producerFenceValue,
    uint64_t completionFenceValue,
    std::string& error) {
    error.clear();
#ifndef ARS1_HAS_ONNXRUNTIME
    (void)width;
    (void)height;
    (void)producerFenceValue;
    (void)completionFenceValue;
    error = "GPU interop requires an ONNX Runtime DirectML build.";
    return false;
#else
    if (!m_gpuInteropConfigured || !m_gpuSharedInputTexture ||
        !m_gpuSharedOutputTexture || !m_gpuInputTensor || !m_gpuOutputTensor ||
        !m_gpuSharedFence || !m_gpuDescriptorHeap ||
        width != m_gpuInteropWidth || height != m_gpuInteropHeight ||
        producerFenceValue == 0 || completionFenceValue != producerFenceValue + 1u) {
        error = "GPU RLFN bridge is not configured for the requested frame dimensions or fence values.";
        return false;
    }

    HRESULT hr = m_d3d12Queue->Wait(m_gpuSharedFence.get(), producerFenceValue);
    if (FAILED(hr)) {
        error = "D3D12 queue could not wait for the D3D11 input texture: " + FormatHResult(hr);
        return false;
    }

    std::vector<winrt::com_ptr<ID3D12CommandAllocator>> inFlightAllocators;
    std::vector<winrt::com_ptr<ID3D12GraphicsCommandList>> inFlightLists;

    // If any stage fails after command lists were submitted, drain the queue
    // before the command allocators/lists below are released. This also keeps
    // the shared textures and tensor buffers from being retired too early.
    struct PendingQueueDrain {
        ID3D12Device* device = nullptr;
        ID3D12CommandQueue* queue = nullptr;
        bool active = false;
        ~PendingQueueDrain() noexcept {
            if (!active || !device || !queue) return;
            winrt::com_ptr<ID3D12Fence> fence;
            if (FAILED(device->CreateFence(
                    0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence.put())))) {
                return;
            }
            HANDLE eventHandle = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (!eventHandle) return;
            HRESULT hr = queue->Signal(fence.get(), 1);
            if (SUCCEEDED(hr)) {
                hr = fence->SetEventOnCompletion(1, eventHandle);
            }
            if (SUCCEEDED(hr)) {
                (void)::WaitForSingleObject(eventHandle, 30000);
            }
            ::CloseHandle(eventHandle);
        }
    } pendingQueueDrain{ m_d3d12Device.get(), m_d3d12Queue.get(), false };

    const auto submitBarriers = [this, &inFlightAllocators, &inFlightLists, &pendingQueueDrain](
        const std::vector<D3D12_RESOURCE_BARRIER>& barriers,
        std::string& submitError) -> bool {
        winrt::com_ptr<ID3D12CommandAllocator> allocator;
        HRESULT localHr = m_d3d12Device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(allocator.put()));
        if (FAILED(localHr)) {
            submitError = "Could not create a GPU RLFN barrier allocator: " + FormatHResult(localHr);
            return false;
        }
        winrt::com_ptr<ID3D12GraphicsCommandList> list;
        localHr = m_d3d12Device->CreateCommandList(
            0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.get(), nullptr,
            IID_PPV_ARGS(list.put()));
        if (FAILED(localHr)) {
            submitError = "Could not create a GPU RLFN barrier command list: " + FormatHResult(localHr);
            return false;
        }
        if (!barriers.empty()) {
            list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
        }
        localHr = list->Close();
        if (FAILED(localHr)) {
            submitError = "Could not close a GPU RLFN barrier list: " + FormatHResult(localHr);
            return false;
        }
        ID3D12CommandList* lists[] = { list.get() };
        m_d3d12Queue->ExecuteCommandLists(1, lists);
        pendingQueueDrain.active = true;
        inFlightAllocators.push_back(std::move(allocator));
        inFlightLists.push_back(std::move(list));
        return true;
    };

    const auto createAndSubmit = [this, &inFlightAllocators, &inFlightLists, &pendingQueueDrain](
        ID3D12PipelineState* pso,
        const D3D12_GPU_DESCRIPTOR_HANDLE& srvHandle,
        const D3D12_GPU_DESCRIPTOR_HANDLE& uavHandle,
        const std::array<UINT, 4>& constants,
        uint32_t dispatchWidth,
        uint32_t dispatchHeight,
        const std::vector<D3D12_RESOURCE_BARRIER>& barriers,
        std::string& submitError) -> bool {
        winrt::com_ptr<ID3D12CommandAllocator> allocator;
        HRESULT localHr = m_d3d12Device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(allocator.put()));
        if (FAILED(localHr)) {
            submitError = "Could not create a GPU RLFN command allocator: " + FormatHResult(localHr);
            return false;
        }
        winrt::com_ptr<ID3D12GraphicsCommandList> list;
        localHr = m_d3d12Device->CreateCommandList(
            0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.get(), pso,
            IID_PPV_ARGS(list.put()));
        if (FAILED(localHr)) {
            submitError = "Could not create a GPU RLFN command list: " + FormatHResult(localHr);
            return false;
        }
        if (!barriers.empty()) {
            list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
        }
        ID3D12DescriptorHeap* heaps[] = { m_gpuDescriptorHeap.get() };
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(m_gpuRootSignature.get());
        list->SetPipelineState(pso);
        list->SetComputeRootDescriptorTable(0, srvHandle);
        list->SetComputeRootDescriptorTable(1, uavHandle);
        list->SetComputeRoot32BitConstants(
            2, static_cast<UINT>(constants.size()), constants.data(), 0);
        list->Dispatch((dispatchWidth + 7u) / 8u, (dispatchHeight + 7u) / 8u, 1u);
        localHr = list->Close();
        if (FAILED(localHr)) {
            submitError = "Could not close a GPU RLFN command list: " + FormatHResult(localHr);
            return false;
        }
        ID3D12CommandList* lists[] = { list.get() };
        m_d3d12Queue->ExecuteCommandLists(1, lists);
        pendingQueueDrain.active = true;
        inFlightAllocators.push_back(std::move(allocator));
        inFlightLists.push_back(std::move(list));
        return true;
    };

    const D3D12_GPU_DESCRIPTOR_HANDLE gpuStart =
        m_gpuDescriptorHeap->GetGPUDescriptorHandleForHeapStart();
    const auto gpuAt = [&](UINT index) {
        D3D12_GPU_DESCRIPTOR_HANDLE handle = gpuStart;
        handle.ptr += static_cast<UINT64>(index) * m_gpuDescriptorIncrement;
        return handle;
    };

    D3D12_RESOURCE_BARRIER inputBarriers[2]{};
    inputBarriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    inputBarriers[0].Transition.pResource = m_gpuSharedInputTexture.get();
    inputBarriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    inputBarriers[0].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    inputBarriers[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    inputBarriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    inputBarriers[1].Transition.pResource = m_gpuInputTensor.get();
    inputBarriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    inputBarriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    inputBarriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    const std::array<UINT, 4> inputConstants{ width, height, 0u, 0u };
    if (!createAndSubmit(
            m_gpuRgbaToTensorPso.get(), gpuAt(0), gpuAt(1), inputConstants,
            width, height, { inputBarriers[0], inputBarriers[1] }, error)) {
        return false;
    }

    D3D12_RESOURCE_BARRIER inputToCommon[2]{};
    inputToCommon[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    inputToCommon[0].Transition.pResource = m_gpuSharedInputTexture.get();
    inputToCommon[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    inputToCommon[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    inputToCommon[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    inputToCommon[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    inputToCommon[1].Transition.pResource = m_gpuInputTensor.get();
    inputToCommon[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    inputToCommon[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    inputToCommon[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    if (!submitBarriers({ inputToCommon[0], inputToCommon[1] }, error)) {
        return false;
    }

    if (!RunD3D12Resources(
            m_gpuInputTensor.get(), m_gpuOutputTensor.get(), width, height, error)) {
        return false;
    }

    const uint32_t outputWidth = width * m_scale;
    const uint32_t outputHeight = height * m_scale;
    const uint32_t planeSize = outputWidth * outputHeight;
    D3D12_RESOURCE_BARRIER outputBarriers[2]{};
    outputBarriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    outputBarriers[0].Transition.pResource = m_gpuOutputTensor.get();
    outputBarriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    outputBarriers[0].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    outputBarriers[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    outputBarriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    outputBarriers[1].Transition.pResource = m_gpuSharedOutputTexture.get();
    outputBarriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    outputBarriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    outputBarriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    const std::array<UINT, 4> outputConstants{ outputWidth, outputHeight, planeSize, 0u };
    if (!createAndSubmit(
            m_gpuTensorToRgbaPso.get(), gpuAt(2), gpuAt(3), outputConstants,
            outputWidth, outputHeight, { outputBarriers[0], outputBarriers[1] }, error)) {
        return false;
    }

    D3D12_RESOURCE_BARRIER outputToCommon[2]{};
    outputToCommon[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    outputToCommon[0].Transition.pResource = m_gpuOutputTensor.get();
    outputToCommon[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    outputToCommon[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    outputToCommon[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    outputToCommon[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    outputToCommon[1].Transition.pResource = m_gpuSharedOutputTexture.get();
    outputToCommon[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    outputToCommon[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    outputToCommon[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    if (!submitBarriers({ outputToCommon[0], outputToCommon[1] }, error)) {
        return false;
    }

    hr = m_d3d12Queue->Signal(m_gpuSharedFence.get(), completionFenceValue);
    if (FAILED(hr)) {
        error = "D3D12 queue could not signal shared RLFN completion: " + FormatHResult(hr);
        return false;
    }

    HANDLE eventHandle = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!eventHandle) {
        error = "Could not create the GPU RLFN completion event: " +
            FormatHResult(HRESULT_FROM_WIN32(::GetLastError()));
        return false;
    }
    hr = m_gpuSharedFence->SetEventOnCompletion(completionFenceValue, eventHandle);
    if (FAILED(hr)) {
        ::CloseHandle(eventHandle);
        error = "Could not register GPU RLFN completion fence: " + FormatHResult(hr);
        return false;
    }
    const DWORD waitResult = ::WaitForSingleObject(eventHandle, 30000);
    ::CloseHandle(eventHandle);
    if (waitResult != WAIT_OBJECT_0) {
        error = waitResult == WAIT_TIMEOUT
            ? "Timed out waiting for GPU-resident RLFN inference and conversion."
            : "GPU-resident RLFN completion wait failed: " +
                FormatHResult(HRESULT_FROM_WIN32(::GetLastError()));
        return false;
    }
    pendingQueueDrain.active = false;

    // Keep allocators and command lists alive until the queue has completed all work.
    inFlightLists.clear();
    inFlightAllocators.clear();
    return true;
#endif
}

RlfnWorker::~RlfnWorker() {
    Stop();
}

bool RlfnWorker::Start(RlfnRuntime* runtime) {
    if (!runtime || !runtime->IsInitialized()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_thread.joinable()) {
        return false;
    }
    m_runtime = runtime;
    m_stop = false;
    m_hasInput = false;
    m_busy = false;
    m_hasOutput = false;
    m_inputIsGpu = false;
    m_completedIsGpu = false;
    m_inputFenceValue = 0;
    m_completedFenceValue = 0;
    m_completedOutput.clear();
    m_completedRgba.clear();
    m_completedError.clear();
    m_completedMs = 0.0;
    m_completedInferenceMs = 0.0;
    m_completedOutputConvertMs = 0.0;
    m_inputCapturedAt = {};
    m_completedCapturedAt = {};
    try {
        m_thread = std::thread(&RlfnWorker::ThreadMain, this);
    } catch (const std::system_error& ex) {
        m_runtime = nullptr;
        LogError(std::string("Could not start RLFN inference worker: ") + ex.what());
        return false;
    }
    return true;
}

void RlfnWorker::Stop() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_cv.notify_all();
    if (m_thread.joinable()) {
        m_thread.join();
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    m_runtime = nullptr;
    m_hasInput = false;
    m_busy = false;
    m_hasOutput = false;
    m_inputIsGpu = false;
    m_completedIsGpu = false;
    m_inputFenceValue = 0;
    m_completedFenceValue = 0;
    m_input.clear();
    m_completedOutput.clear();
    m_completedRgba.clear();
    m_completedError.clear();
    m_inputWidth = 0;
    m_inputHeight = 0;
    m_inputCapturedAt = {};
    m_completedCapturedAt = {};
    m_completedMs = 0.0;
    m_completedInferenceMs = 0.0;
    m_completedOutputConvertMs = 0.0;
}

bool RlfnWorker::HasOutput() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_hasOutput;
}

bool RlfnWorker::CanAcceptInput() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return !m_stop && !m_busy && !m_hasInput && !m_hasOutput && m_runtime;
}

bool RlfnWorker::Submit(
    const std::vector<float>& input,
    uint32_t width,
    uint32_t height,
    std::chrono::steady_clock::time_point capturedAt) {
    if (input.empty() || width == 0 || height == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_stop || m_busy || m_hasInput || m_hasOutput || !m_runtime) {
        return false;
    }
    try {
        // Keep a single pending frame only. If inference is busy, callers drop
        // newer captures rather than building an unbounded latency queue.
        m_input.assign(input.begin(), input.end());
    } catch (const std::bad_alloc&) {
        return false;
    }
    m_inputWidth = width;
    m_inputHeight = height;
    m_inputIsGpu = false;
    m_inputFenceValue = 0;
    m_inputCapturedAt = capturedAt.time_since_epoch().count() != 0
        ? capturedAt : std::chrono::steady_clock::now();
    m_hasInput = true;
    m_busy = true;
    m_cv.notify_one();
    return true;
}

bool RlfnWorker::Submit(
    std::vector<float>&& input,
    uint32_t width,
    uint32_t height,
    std::chrono::steady_clock::time_point capturedAt) {
    if (input.empty() || width == 0 || height == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_stop || m_busy || m_hasInput || m_hasOutput || !m_runtime) {
        return false;
    }
    // Move the caller's allocation into the worker. The caller can receive
    // this same allocation back through TryTakeCompleted after inference.
    m_input = std::move(input);
    m_inputWidth = width;
    m_inputHeight = height;
    m_inputIsGpu = false;
    m_inputFenceValue = 0;
    m_inputCapturedAt = capturedAt.time_since_epoch().count() != 0
        ? capturedAt : std::chrono::steady_clock::now();
    m_hasInput = true;
    m_busy = true;
    m_cv.notify_one();
    return true;
}

bool RlfnWorker::SubmitGpu(
    uint32_t width,
    uint32_t height,
    uint64_t producerFenceValue,
    std::chrono::steady_clock::time_point capturedAt) {
    if (width == 0 || height == 0 || producerFenceValue == 0 ||
        !m_runtime || !m_runtime->IsGpuInteropConfigured()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_stop || m_busy || m_hasInput || m_hasOutput || !m_runtime) {
        return false;
    }
    m_input.clear();
    m_inputWidth = width;
    m_inputHeight = height;
    m_inputIsGpu = true;
    m_inputFenceValue = producerFenceValue;
    m_inputCapturedAt = capturedAt.time_since_epoch().count() != 0
        ? capturedAt : std::chrono::steady_clock::now();
    m_hasInput = true;
    m_busy = true;
    m_cv.notify_one();
    return true;
}

bool RlfnWorker::TryTakeCompleted(
    std::vector<uint8_t>& outputRgba,
    uint32_t& inputWidth,
    uint32_t& inputHeight,
    std::string& error,
    double& workerMs,
    double& inferenceMs,
    double& outputConvertMs,
    std::chrono::steady_clock::time_point& capturedAt,
    std::vector<float>* recycledInputBuffer) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_hasOutput || m_completedIsGpu) {
        return false;
    }
    outputRgba.swap(m_completedRgba);
    inputWidth = m_inputWidth;
    inputHeight = m_inputHeight;
    capturedAt = m_completedCapturedAt;
    m_completedCapturedAt = {};
    if (recycledInputBuffer) {
        recycledInputBuffer->swap(m_input);
    }
    error = std::move(m_completedError);
    workerMs = m_completedMs;
    inferenceMs = m_completedInferenceMs;
    outputConvertMs = m_completedOutputConvertMs;
    m_completedError.clear();
    m_completedMs = 0.0;
    m_completedInferenceMs = 0.0;
    m_completedOutputConvertMs = 0.0;
    m_hasOutput = false;
    return true;
}

bool RlfnWorker::TryTakeCompletedGpu(
    uint32_t& inputWidth,
    uint32_t& inputHeight,
    std::string& error,
    double& workerMs,
    double& inferenceMs,
    std::chrono::steady_clock::time_point& capturedAt,
    uint64_t& completionFenceValue) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_hasOutput || !m_completedIsGpu) {
        return false;
    }
    inputWidth = m_inputWidth;
    inputHeight = m_inputHeight;
    capturedAt = m_completedCapturedAt;
    completionFenceValue = m_completedFenceValue;
    error = std::move(m_completedError);
    workerMs = m_completedMs;
    inferenceMs = m_completedInferenceMs;
    m_completedError.clear();
    m_completedMs = 0.0;
    m_completedInferenceMs = 0.0;
    m_completedOutputConvertMs = 0.0;
    m_completedCapturedAt = {};
    m_completedFenceValue = 0;
    m_completedIsGpu = false;
    m_hasOutput = false;
    return true;
}

void RlfnWorker::ThreadMain() {
    // Keep inference and CPU-side tensor conversion from pre-empting the
    // game's capture/render loop when both are runnable on the same CPU.
    // This affects CPU scheduling only; DirectML GPU execution remains
    // asynchronous and is still measured separately by worker time.
    if (!::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL)) {
        LogInfo("RLFN worker could not lower its CPU scheduling priority: " +
            std::to_string(::GetLastError()));
    }

    for (;;) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] { return m_stop || m_hasInput; });
        if (m_stop) {
            break;
        }

        const float* inputData = m_input.data();
        const uint32_t width = m_inputWidth;
        const uint32_t height = m_inputHeight;
        const auto capturedAt = m_inputCapturedAt;
        const bool gpuInput = m_inputIsGpu;
        const uint64_t producerFenceValue = m_inputFenceValue;
        RlfnRuntime* runtime = m_runtime;
        lock.unlock();

        const auto start = std::chrono::steady_clock::now();
        std::string error;
        bool ok = false;
        if (runtime && gpuInput) {
            ok = runtime->RunGpuInterop(
                width, height, producerFenceValue, producerFenceValue + 1u, error);
        } else if (runtime) {
            ok = runtime->Run(inputData, width, height, m_completedOutput, error);
        }
        const auto inferenceFinished = std::chrono::steady_clock::now();
        const double inferenceMs = std::chrono::duration<double, std::milli>(
            inferenceFinished - start).count();

        const auto conversionStart = std::chrono::steady_clock::now();
        // Move the full NCHW-to-RGBA conversion off the render thread. The
        // renderer now only swaps this completed buffer and uploads it.
        if (ok && !gpuInput) {
            const uint32_t scale = runtime->GetScale();
            const uint64_t outputWidth = static_cast<uint64_t>(width) * scale;
            const uint64_t outputHeight = static_cast<uint64_t>(height) * scale;
            const uint64_t outputPixels = outputWidth * outputHeight;
            const uint64_t expectedFloatCount = outputPixels * 3ull;
            const uint64_t expectedRgbaBytes = outputPixels * 4ull;

            if (scale == 0u ||
                expectedFloatCount != m_completedOutput.size() ||
                expectedRgbaBytes > m_completedRgba.max_size()) {
                error = "RLFN worker output dimensions or tensor size are invalid.";
                ok = false;
            } else {
                if (!ConvertRlfnNchwToRgba8(
                        m_completedOutput, static_cast<std::size_t>(outputPixels),
                        m_completedRgba, error)) {
                    ok = false;
                }
            }
        }

        const double outputConvertMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - conversionStart).count();

        if (!ok) {
            m_completedRgba.clear();
            if (error.empty()) {
                error = "RLFN worker failed without a runtime diagnostic.";
            }
        }
        const double elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        lock.lock();
        m_completedError = std::move(error);
        m_completedMs = elapsedMs;
        m_completedInferenceMs = inferenceMs;
        m_completedOutputConvertMs = gpuInput ? 0.0 : outputConvertMs;
        m_completedCapturedAt = capturedAt;
        m_completedIsGpu = gpuInput;
        m_completedFenceValue = gpuInput ? producerFenceValue + 1u : 0u;
        m_inputIsGpu = false;
        m_inputFenceValue = 0;
        m_hasInput = false;
        m_busy = false;
        m_hasOutput = true;
        m_cv.notify_all();
    }
}

} // namespace ars1
