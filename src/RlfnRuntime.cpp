#include "RlfnRuntime.h"
#include "Common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <new>
#include <system_error>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifdef ARS1_HAS_ONNXRUNTIME
#include <dml_provider_factory.h>
#include <dxgi1_2.h>
#endif

namespace ars1 {

RlfnRuntime::RlfnRuntime()
#ifdef ARS1_HAS_ONNXRUNTIME
    : m_env(ORT_LOGGING_LEVEL_WARNING, "FAS1-RLFN")
#endif
{}

RlfnRuntime::~RlfnRuntime() {
    Shutdown();
}

void RlfnRuntime::Shutdown() {
#ifdef ARS1_HAS_ONNXRUNTIME
    m_session.reset();
    m_dmlDevice = nullptr;
    m_d3d12Queue = nullptr;
    m_d3d12Device = nullptr;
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
            const OrtDmlApi* dmlApi = nullptr;
            Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi(
                "DML", ORT_API_VERSION, reinterpret_cast<const void**>(&dmlApi)));
            if (!dmlApi) {
                throw std::runtime_error("ONNX Runtime did not expose the DirectML provider API.");
            }
            // Build the D3D12 device from the exact adapter used by FAS1's
            // D3D11 renderer. The DML1 provider then shares this device/queue,
            // which is required for a future zero-copy texture/tensor bridge.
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
        LogInfo(std::string("RLFN ONNX session ready (") + GetProviderName() + ").");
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
        width > static_cast<uint32_t>(std::numeric_limits<int64_t>::max() / 4) ||
        height > static_cast<uint32_t>(std::numeric_limits<int64_t>::max() / 4)) {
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
    const uint64_t outputWidth = static_cast<uint64_t>(width) * 4u;
    const uint64_t outputHeight = static_cast<uint64_t>(height) * 4u;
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

        const char* inputNames[] = { m_inputName.c_str() };
        const char* outputNames[] = { m_outputName.c_str() };
        auto outputs = m_session->Run(
            Ort::RunOptions{ nullptr }, inputNames, &inputTensor, 1, outputNames, 1);
        if (outputs.size() != 1 || !outputs[0].IsTensor()) {
            throw std::runtime_error("RLFN returned an invalid output value.");
        }

        auto outputInfo = outputs[0].GetTensorTypeAndShapeInfo();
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

        const float* values = outputs[0].GetTensorData<float>();
        output.assign(values, values + static_cast<std::size_t>(outputCount64));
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
    m_completedError.clear();
    m_completedMs = 0.0;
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
    m_input.clear();
    m_completedOutput.clear();
    m_completedError.clear();
    m_inputWidth = 0;
    m_inputHeight = 0;
    m_completedMs = 0.0;
}

bool RlfnWorker::CanAcceptInput() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return !m_stop && !m_busy && !m_hasInput && !m_hasOutput && m_runtime;
}

bool RlfnWorker::Submit(
    const std::vector<float>& input,
    uint32_t width,
    uint32_t height) {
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
    m_hasInput = true;
    m_busy = true;
    m_cv.notify_one();
    return true;
}

bool RlfnWorker::TryTakeCompleted(
    std::vector<float>& output,
    uint32_t& inputWidth,
    uint32_t& inputHeight,
    std::string& error,
    double& inferenceMs) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_hasOutput) {
        return false;
    }
    output.swap(m_completedOutput);
    inputWidth = m_inputWidth;
    inputHeight = m_inputHeight;
    error = std::move(m_completedError);
    inferenceMs = m_completedMs;
    m_completedError.clear();
    m_completedMs = 0.0;
    m_hasOutput = false;
    return true;
}

void RlfnWorker::ThreadMain() {
    for (;;) {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_cv.wait(lock, [this] { return m_stop || m_hasInput; });
        if (m_stop) {
            break;
        }

        const float* inputData = m_input.data();
        const uint32_t width = m_inputWidth;
        const uint32_t height = m_inputHeight;
        RlfnRuntime* runtime = m_runtime;
        lock.unlock();

        const auto start = std::chrono::steady_clock::now();
        std::string error;
        const bool ok = runtime && runtime->Run(
            inputData, width, height, m_completedOutput, error);
        const double elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        lock.lock();
        if (!ok && error.empty()) {
            error = "RLFN worker failed without a runtime diagnostic.";
        }
        m_completedError = std::move(error);
        m_completedMs = elapsedMs;
        m_hasInput = false;
        m_busy = false;
        m_hasOutput = true;
        m_cv.notify_all();
    }
}

} // namespace ars1
