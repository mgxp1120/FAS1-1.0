#include "UpscalerPipeline.h"
#include "ShaderLibrary.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <limits>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <utility>

// Official AMD FSR 1 CPU constant setup (FsrEasuCon / FsrRcasCon) without modifying headers.
#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define A_CPU 1
#include "ffx_a.h"
#include "ffx_fsr1.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace ars1 {

namespace {

struct alignas(16) EasuConstants {
    AU1 const0[4];
    AU1 const1[4];
    AU1 const2[4];
    AU1 const3[4];
    AU1 outputSize[4];
};

struct alignas(16) RcasConstants {
    AU1 const0[4];
    AU1 outputSize[4];
    AU1 viewport[4];
};

struct alignas(16) BilinearConstants {
    float invOutputSize[2];
    uint32_t outputSize[2];
};

uint32_t DivRoundUp(uint32_t value, uint32_t divisor) {
    return (value + divisor - 1u) / divisor;
}

template <typename T>
bool CreateDynamicConstantBuffer(ID3D11Device* device, winrt::com_ptr<ID3D11Buffer>& outBuffer) {
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = static_cast<UINT>(sizeof(T));
    desc.Usage = D3D11_USAGE_DYNAMIC;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    const HRESULT hr = device->CreateBuffer(&desc, nullptr, outBuffer.put());
    if (FAILED(hr)) {
        LogError("CreateBuffer(constant buffer) failed: " + FormatHResult(hr));
        return false;
    }
    return true;
}

template <typename T>
bool UpdateDynamicBuffer(ID3D11DeviceContext* context, ID3D11Buffer* buffer, const T& data) {
    D3D11_MAPPED_SUBRESOURCE mapped{};
    const HRESULT hr = context->Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped);
    if (FAILED(hr) || !mapped.pData) {
        return false;
    }
    *static_cast<T*>(mapped.pData) = data;
    context->Unmap(buffer, 0);
    return true;
}

} // namespace

UpscalerPipeline::~UpscalerPipeline() {
    Shutdown();
}

bool UpscalerPipeline::Initialize(ID3D11Device* device, ID3D11SamplerState* linearClampSampler) {
    Shutdown();

    if (!device || !linearClampSampler) {
        LogError("UpscalerPipeline::Initialize called with null device or sampler.");
        return false;
    }

    m_device = device;
    m_linearClampSampler = linearClampSampler;

    // Present shaders
    winrt::com_ptr<ID3DBlob> vsBlob;
    winrt::com_ptr<ID3DBlob> psBlob;
    if (!ShaderLibrary::CompileShader(ShaderLibrary::GetPresentHlsl(), "VSMain", "vs_5_0", nullptr, vsBlob) ||
        !ShaderLibrary::CompileShader(ShaderLibrary::GetPresentHlsl(), "PSMain", "ps_5_0", nullptr, psBlob)) {
        return false;
    }
    winrt::com_ptr<ID3DBlob> fusedRcasBlob;
    if (!ShaderLibrary::CompileShader(
            ShaderLibrary::GetPresentHlsl(), "PSMainRcas", "ps_5_0", nullptr, fusedRcasBlob)) {
        LogInfo("Fused RCAS pixel shader unavailable; retaining the compute RCAS path.");
    }

    HRESULT hr = m_device->CreateVertexShader(
        vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, m_presentVs.put());
    if (FAILED(hr)) {
        LogError("CreateVertexShader(Present) failed: " + FormatHResult(hr));
        return false;
    }

    hr = m_device->CreatePixelShader(
        psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, m_presentPs.put());
    if (FAILED(hr)) {
        LogError("CreatePixelShader(Present) failed: " + FormatHResult(hr));
        return false;
    }
    if (fusedRcasBlob) {
        hr = m_device->CreatePixelShader(
            fusedRcasBlob->GetBufferPointer(), fusedRcasBlob->GetBufferSize(), nullptr,
            m_presentRcasPs.put());
        if (FAILED(hr)) {
            m_presentRcasPs = nullptr;
            LogInfo("Fused RCAS pixel shader creation failed; using compute RCAS fallback.");
        }
    }

    // Compute shaders (cs_5_0, no FP16)
    winrt::com_ptr<ID3DBlob> easuBlob;
    winrt::com_ptr<ID3DBlob> rcasBlob;
    winrt::com_ptr<ID3DBlob> bilinearBlob;

    if (!ShaderLibrary::CompileShader(ShaderLibrary::GetFsrEasuHlsl(), "CSMain", "cs_5_0", nullptr, easuBlob) ||
        !ShaderLibrary::CompileShader(ShaderLibrary::GetFsrRcasHlsl(), "CSMain", "cs_5_0", nullptr, rcasBlob) ||
        !ShaderLibrary::CompileShader(ShaderLibrary::GetBilinearHlsl(), "CSMain", "cs_5_0", nullptr, bilinearBlob)) {
        return false;
    }

    hr = m_device->CreateComputeShader(
        easuBlob->GetBufferPointer(), easuBlob->GetBufferSize(), nullptr, m_easuCs.put());
    if (FAILED(hr)) {
        LogError("CreateComputeShader(FSR EASU) failed: " + FormatHResult(hr));
        return false;
    }

    hr = m_device->CreateComputeShader(
        rcasBlob->GetBufferPointer(), rcasBlob->GetBufferSize(), nullptr, m_rcasCs.put());
    if (FAILED(hr)) {
        LogError("CreateComputeShader(FSR RCAS) failed: " + FormatHResult(hr));
        return false;
    }

    hr = m_device->CreateComputeShader(
        bilinearBlob->GetBufferPointer(), bilinearBlob->GetBufferSize(), nullptr, m_bilinearCs.put());
    if (FAILED(hr)) {
        LogError("CreateComputeShader(Bilinear) failed: " + FormatHResult(hr));
        return false;
    }

    if (!EnsureConstantBuffers()) {
        return false;
    }

    // GPU timer failure is non-fatal (timings will stay at 0.0 ms).
    if (!m_gpuTimer.Initialize(m_device)) {
        LogInfo("Warning: GPU timestamp timer unavailable; timings will display 0.0 ms.");
    }

    LogInfo("UpscalerPipeline initialized (FSR 1 EASU + RCAS & Bilinear + RCAS, cs_5_0 FP32).");
    return true;
}

RlfnInputDimensions ComputeRlfnInputDimensions(
    uint32_t targetWidth,
    uint32_t targetHeight,
    uint32_t modelScale,
    uint32_t scalePermille) noexcept {
    if (targetWidth == 0 || targetHeight == 0 ||
        (modelScale != 2u && modelScale != 4u) ||
        scalePermille == 0u || scalePermille > 1500u) {
        return {};
    }

    const uint64_t baseWidth =
        (static_cast<uint64_t>(targetWidth) + modelScale - 1u) / modelScale;
    const uint64_t baseHeight =
        (static_cast<uint64_t>(targetHeight) + modelScale - 1u) / modelScale;
    const auto scaleEvenDimension = [scalePermille](uint64_t baseDimension) {
        uint64_t scaled = (baseDimension * scalePermille + 500u) / 1000u;
        scaled = std::max<uint64_t>(scaled, 16u);
        // Keep dimensions even for predictable model tensor shapes and stride.
        if (scaled > 16u) {
            scaled &= ~uint64_t{ 1u };
        }
        return static_cast<uint32_t>(std::min<uint64_t>(
            std::max<uint64_t>(scaled, 16u),
            std::numeric_limits<uint32_t>::max()));
    };

    uint32_t width = scaleEvenDimension(baseWidth);
    uint32_t height = scaleEvenDimension(baseHeight);

    // Keep the native RLFN worker within its 1-megapixel input allocation guard.
    // This matters when the output monitor is 1440p/4K and a quality profile is selected.
    constexpr uint64_t kMaxModelInputPixels = 1024ull * 1024ull;
    const uint64_t requestedPixels = static_cast<uint64_t>(width) * height;
    if (requestedPixels > kMaxModelInputPixels) {
        const double correction = std::sqrt(
            static_cast<double>(kMaxModelInputPixels) /
            static_cast<double>(requestedPixels));
        width = std::max<uint32_t>(16u,
            static_cast<uint32_t>(static_cast<double>(width) * correction) & ~1u);
        height = std::max<uint32_t>(16u,
            static_cast<uint32_t>(static_cast<double>(height) * correction) & ~1u);
    }
    return { width, height };
}

uint32_t ComputeRlfnSourceMatchedScalePermille(
    uint32_t sourceWidth,
    uint32_t sourceHeight,
    uint32_t targetWidth,
    uint32_t targetHeight,
    uint32_t modelScale,
    uint32_t requestedScalePermille) noexcept {
    if (sourceWidth == 0u || sourceHeight == 0u ||
        targetWidth == 0u || targetHeight == 0u ||
        (modelScale != 2u && modelScale != 4u)) {
        return 0u;
    }

    const uint64_t sourceMatchedWidth =
        static_cast<uint64_t>(sourceWidth) * modelScale * 1000ull / targetWidth;
    const uint64_t sourceMatchedHeight =
        static_cast<uint64_t>(sourceHeight) * modelScale * 1000ull / targetHeight;
    const uint64_t sourceMatchedScale =
        std::min(sourceMatchedWidth, sourceMatchedHeight);
    const uint32_t requested = std::clamp(requestedScalePermille, 500u, 1500u);
    const uint32_t sourceLimit = static_cast<uint32_t>(
        std::clamp<uint64_t>(sourceMatchedScale, 500ull, 1500ull));
    return std::min(requested, sourceLimit);
}

bool UpscalerPipeline::IsSourceFrameFresh(
    std::chrono::steady_clock::time_point capturedAt,
    std::chrono::steady_clock::time_point now,
    std::chrono::milliseconds maxAge) noexcept {
    if (capturedAt.time_since_epoch().count() == 0 ||
        maxAge.count() <= 0 || now < capturedAt) {
        return false;
    }
    return (now - capturedAt) <= maxAge;
}

bool UpscalerPipeline::InitializeRlfn(
    const std::wstring& modelPath,
    RlfnExecutionProvider provider,
    std::chrono::milliseconds maxSourceFrameAge) {
    if (!m_device) {
        LogError("RLFN initialization requires an initialized D3D11 pipeline.");
        return false;
    }
    if (maxSourceFrameAge.count() <= 0) {
        LogError("RLFN source-frame freshness limit must be positive.");
        return false;
    }
    m_rlfnMaxSourceFrameAge = maxSourceFrameAge;
    m_rlfnConsecutiveFailures = 0;
    m_rlfnQueuedSource = UINT64_MAX;
    m_rlfnDisabledForSession = false;
    m_rlfnGpuInteropUnavailable = false;
    m_rlfnGpuOutputNeedsRelease = false;
    m_rlfnOutputCompletionFenceValue = 0;
    m_rlfnNextInteropFenceValue = 1;
    if (!m_rlfnRuntime.Initialize(modelPath, provider, m_device)) {
        return false;
    }
    if (!m_rlfnWorker.Start(&m_rlfnRuntime)) {
        LogError("Could not start the bounded RLFN inference worker.");
        m_rlfnRuntime.Shutdown();
        return false;
    }
    return true;
}

bool UpscalerPipeline::EnsureConstantBuffers() {
    if (!CreateDynamicConstantBuffer<EasuConstants>(m_device, m_easuCb)) {
        return false;
    }
    if (!CreateDynamicConstantBuffer<RcasConstants>(m_device, m_rcasCb)) {
        return false;
    }
    if (!CreateDynamicConstantBuffer<BilinearConstants>(m_device, m_bilinearCb)) {
        return false;
    }
    return true;
}

bool UpscalerPipeline::EnsureWorkingTextures(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        return false;
    }
    if (m_workingWidth == width && m_workingHeight == height &&
        m_intermediateTex && m_intermediateSrv && m_intermediateUav &&
        m_outputTex && m_outputSrv && m_outputUav) {
        return true;
    }

    m_intermediateUav = nullptr;
    m_intermediateSrv = nullptr;
    m_intermediateTex = nullptr;
    m_outputUav = nullptr;
    m_outputSrv = nullptr;
    m_outputTex = nullptr;

    // R8G8B8A8_UNORM is guaranteed to support typed UAV load/store on all D3D11.0+ GPUs.
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = width;
    desc.Height = height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

    auto createTexPair = [&](
        winrt::com_ptr<ID3D11Texture2D>& tex,
        winrt::com_ptr<ID3D11ShaderResourceView>& srv,
        winrt::com_ptr<ID3D11UnorderedAccessView>& uav,
        const char* label) -> bool {
        HRESULT hr = m_device->CreateTexture2D(&desc, nullptr, tex.put());
        if (FAILED(hr)) {
            LogError(std::string("CreateTexture2D(") + label + ") failed: " + FormatHResult(hr));
            return false;
        }
        hr = m_device->CreateShaderResourceView(tex.get(), nullptr, srv.put());
        if (FAILED(hr)) {
            LogError(std::string("CreateSRV(") + label + ") failed: " + FormatHResult(hr));
            return false;
        }
        hr = m_device->CreateUnorderedAccessView(tex.get(), nullptr, uav.put());
        if (FAILED(hr)) {
            LogError(std::string("CreateUAV(") + label + ") failed: " + FormatHResult(hr));
            return false;
        }
        return true;
    };

    if (!createTexPair(m_intermediateTex, m_intermediateSrv, m_intermediateUav, "intermediate") ||
        !createTexPair(m_outputTex, m_outputSrv, m_outputUav, "output")) {
        return false;
    }

    m_workingWidth = width;
    m_workingHeight = height;
    return true;
}

void UpscalerPipeline::NotifyNewSourceFrame(
    std::chrono::steady_clock::time_point capturedAt) noexcept {
    ++m_sourceSequence;
    if (capturedAt.time_since_epoch().count() == 0) {
        capturedAt = std::chrono::steady_clock::now();
    }
    m_sourceCapturedAt = capturedAt;
    m_sourceChangedAt = capturedAt;
}

bool UpscalerPipeline::IsSourceStill() const noexcept {
    return std::chrono::steady_clock::now() - m_sourceChangedAt >= kRlfnStillDelay;
}

bool UpscalerPipeline::NeedsRlfnPump() const {
    if (!m_rlfnRuntime.IsInitialized() || m_rlfnDisabledForSession) {
        return false;
    }
    if (m_rlfnWorker.HasOutput()) {
        return true;
    }
    if (!m_rlfnWorker.CanAcceptInput()) {
        return false;
    }
    for (const auto& slot : m_rlfnReadbackSlots) {
        if (slot.pending) {
            return true;
        }
    }
    return IsSourceStill() && m_rlfnQueuedSource != m_sourceSequence;
}

double UpscalerPipeline::GetRlfnOutputAgeMs() const noexcept {
    if (m_rlfnOutputTimestamp.time_since_epoch().count() == 0) {
        return -1.0;
    }
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - m_rlfnOutputTimestamp).count();
}

bool UpscalerPipeline::IsGpuResidentRlfnActive() const noexcept {
    return !m_rlfnGpuInteropUnavailable && m_rlfnRuntime.IsGpuInteropConfigured();
}

void UpscalerPipeline::Shutdown() {
    m_gpuTimer.Shutdown();
    m_rlfnWorker.Stop();
    m_rlfnRuntime.Shutdown();
    m_rlfnInteropFence11 = nullptr;
    m_rlfnInteropContext4 = nullptr;
    m_rlfnNextInteropFenceValue = 1;
    m_rlfnOutputCompletionFenceValue = 0;
    m_rlfnGpuOutputNeedsRelease = false;
    m_rlfnGpuInteropUnavailable = false;
    m_rlfnInputUav = nullptr;
    m_rlfnInputSrv = nullptr;
    m_rlfnInputTex = nullptr;
    for (auto& slot : m_rlfnReadbackSlots) {
        slot.stagingTexture = nullptr;
        slot.completionQuery = nullptr;
        slot.pending = false;
        slot.capturedAt = {};
    }
    m_rlfnOutputSrv = nullptr;
    m_rlfnOutputTex = nullptr;
    m_rlfnInput.clear();
    m_rlfnRgba.clear();
    m_rlfnInputWidth = m_rlfnInputHeight = 0;
    m_rlfnReadbackSequence = 0;
    m_rlfnOutputWidth = m_rlfnOutputHeight = 0;
    m_hasRlfnOutput = false;
    m_rlfnOutputTimestamp = {};
    m_rlfnConsecutiveFailures = 0;
    m_rlfnQueuedSource = UINT64_MAX;
    m_rlfnMaxSourceFrameAge = std::chrono::milliseconds(2500);
    m_rlfnDisabledForSession = false;
    m_rlfnGpuInteropUnavailable = false;
    m_rlfnGpuOutputNeedsRelease = false;
    m_sourceChangedAt = {};
    m_sourceCapturedAt = {};

    m_outputUav = nullptr;
    m_outputSrv = nullptr;
    m_outputTex = nullptr;
    m_intermediateUav = nullptr;
    m_intermediateSrv = nullptr;
    m_intermediateTex = nullptr;

    m_bilinearCb = nullptr;
    m_rcasCb = nullptr;
    m_easuCb = nullptr;

    m_bilinearCs = nullptr;
    m_rcasCs = nullptr;
    m_easuCs = nullptr;

    m_presentRcasPs = nullptr;
    m_presentPs = nullptr;
    m_presentVs = nullptr;

    m_device = nullptr;
    m_linearClampSampler = nullptr;

    m_workingWidth = 0;
    m_workingHeight = 0;
    m_lastEasuSrcW = m_lastEasuSrcH = m_lastEasuDstW = m_lastEasuDstH = 0;
    m_lastBilinearW = m_lastBilinearH = 0;
    m_lastRcasW = m_lastRcasH = 0;
    m_lastRcasViewportX = m_lastRcasViewportY = UINT32_MAX;
    m_lastRcasSharpness = -1.0f;
}

bool UpscalerPipeline::RunFsrEasuPass(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* inputSrv,
    uint32_t srcWidth,
    uint32_t srcHeight,
    ID3D11UnorderedAccessView* outputUav,
    uint32_t dstWidth,
    uint32_t dstHeight) {
    if (srcWidth != m_lastEasuSrcW || srcHeight != m_lastEasuSrcH ||
        dstWidth != m_lastEasuDstW || dstHeight != m_lastEasuDstH) {
        EasuConstants cb{};
        FsrEasuCon(
            cb.const0, cb.const1, cb.const2, cb.const3,
            static_cast<AF1>(srcWidth), static_cast<AF1>(srcHeight),
            static_cast<AF1>(srcWidth), static_cast<AF1>(srcHeight),
            static_cast<AF1>(dstWidth), static_cast<AF1>(dstHeight));
        cb.outputSize[0] = dstWidth;
        cb.outputSize[1] = dstHeight;
        cb.outputSize[2] = 0;
        cb.outputSize[3] = 0;

        if (!UpdateDynamicBuffer(context, m_easuCb.get(), cb)) {
            return false;
        }
        m_lastEasuSrcW = srcWidth;
        m_lastEasuSrcH = srcHeight;
        m_lastEasuDstW = dstWidth;
        m_lastEasuDstH = dstHeight;
    }

    ID3D11Buffer* cbs[1] = { m_easuCb.get() };
    ID3D11ShaderResourceView* srvs[1] = { inputSrv };
    ID3D11UnorderedAccessView* uavs[1] = { outputUav };

    context->CSSetShader(m_easuCs.get(), nullptr, 0);
    context->CSSetConstantBuffers(0, 1, cbs);
    context->CSSetShaderResources(0, 1, srvs);
    context->CSSetSamplers(0, 1, &m_linearClampSampler);
    context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);

    context->Dispatch(DivRoundUp(dstWidth, 16u), DivRoundUp(dstHeight, 16u), 1u);

    ID3D11ShaderResourceView* nullSrvs[1] = { nullptr };
    ID3D11UnorderedAccessView* nullUavs[1] = { nullptr };
    context->CSSetShaderResources(0, 1, nullSrvs);
    context->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
    return true;
}

bool UpscalerPipeline::RunBilinearPass(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* inputSrv,
    ID3D11UnorderedAccessView* outputUav,
    uint32_t dstWidth,
    uint32_t dstHeight) {
    if (dstWidth != m_lastBilinearW || dstHeight != m_lastBilinearH) {
        BilinearConstants cb{};
        cb.invOutputSize[0] = 1.0f / static_cast<float>(dstWidth);
        cb.invOutputSize[1] = 1.0f / static_cast<float>(dstHeight);
        cb.outputSize[0] = dstWidth;
        cb.outputSize[1] = dstHeight;

        if (!UpdateDynamicBuffer(context, m_bilinearCb.get(), cb)) {
            return false;
        }
        m_lastBilinearW = dstWidth;
        m_lastBilinearH = dstHeight;
    }

    ID3D11Buffer* cbs[1] = { m_bilinearCb.get() };
    ID3D11ShaderResourceView* srvs[1] = { inputSrv };
    ID3D11UnorderedAccessView* uavs[1] = { outputUav };

    context->CSSetShader(m_bilinearCs.get(), nullptr, 0);
    context->CSSetConstantBuffers(0, 1, cbs);
    context->CSSetShaderResources(0, 1, srvs);
    context->CSSetSamplers(0, 1, &m_linearClampSampler);
    context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);

    context->Dispatch(DivRoundUp(dstWidth, 8u), DivRoundUp(dstHeight, 8u), 1u);

    ID3D11ShaderResourceView* nullSrvs[1] = { nullptr };
    ID3D11UnorderedAccessView* nullUavs[1] = { nullptr };
    context->CSSetShaderResources(0, 1, nullSrvs);
    context->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
    return true;
}

bool UpscalerPipeline::TryRunRlfnGpuInference(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* inputSrv,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t targetWidth,
    uint32_t targetHeight,
    uint32_t profileScalePermille,
    double& workerMs,
    double& inferenceMs,
    double& convertMs,
    double& readbackMs,
    double& uploadMs,
    bool& outputUpdated,
    bool& handled,
    std::string& error) {
    handled = false;
    if (m_rlfnGpuInteropUnavailable ||
        std::string(m_rlfnRuntime.GetProviderName()) != "DirectML") {
        return false;
    }

    handled = true;
    workerMs = 0.0;
    inferenceMs = 0.0;
    convertMs = 0.0;
    readbackMs = 0.0;
    uploadMs = 0.0;
    outputUpdated = false;
    error.clear();

    if (!context || !inputSrv || srcWidth == 0 || srcHeight == 0 ||
        targetWidth == 0 || targetHeight == 0) {
        error = "GPU-resident RLFN received an invalid frame or D3D11 context.";
        return m_hasRlfnOutput;
    }

    // A shared output texture remains owned by the display side while it is
    // being sampled. Release it only after the source changes (or becomes
    // stale), so the D3D12 worker cannot overwrite a frame still on screen.
    if (m_rlfnGpuOutputNeedsRelease &&
        m_rlfnOutputSource != m_sourceSequence) {
        if (!m_rlfnInteropContext4 || !m_rlfnInteropFence11 ||
            m_rlfnOutputCompletionFenceValue == 0) {
            error = "GPU RLFN output ownership fence was lost.";
            m_rlfnDisabledForSession = true;
            m_hasRlfnOutput = false;
            return false;
        }
        const HRESULT releaseHr = m_rlfnInteropContext4->Signal(
            m_rlfnInteropFence11.get(), m_rlfnOutputCompletionFenceValue + 1u);
        if (FAILED(releaseHr)) {
            error = "Could not release the previous RLFN output texture to D3D12: " +
                FormatHResult(releaseHr);
            m_rlfnDisabledForSession = true;
            m_hasRlfnOutput = false;
            return false;
        }
        m_rlfnGpuOutputNeedsRelease = false;
        m_rlfnOutputCompletionFenceValue = 0;
        m_hasRlfnOutput = false;
        m_rlfnOutputTimestamp = {};
    }

    uint32_t completedInputWidth = 0;
    uint32_t completedInputHeight = 0;
    std::chrono::steady_clock::time_point completedCapturedAt{};
    uint64_t completedFenceValue = 0;
    std::string workerError;
    double completedWorkerMs = 0.0;
    double completedInferenceMs = 0.0;
    bool completedGpuThisCall = false;
    if (m_rlfnWorker.TryTakeCompletedGpu(
            completedInputWidth, completedInputHeight, workerError,
            completedWorkerMs, completedInferenceMs,
            completedCapturedAt, completedFenceValue)) {
        workerMs = completedWorkerMs;
        inferenceMs = completedInferenceMs;
        completedGpuThisCall = true;
        if (!workerError.empty()) {
            ++m_rlfnConsecutiveFailures;
            LogInfo("GPU-resident RLFN failed; switching to the retained CPU staging bridge: " +
                workerError);
            m_rlfnGpuInteropUnavailable = true;
            m_rlfnGpuOutputNeedsRelease = false;
            m_rlfnOutputCompletionFenceValue = 0;
            m_rlfnQueuedSource = UINT64_MAX;
            m_hasRlfnOutput = false;
            m_rlfnOutputTimestamp = {};
            m_rlfnInputUav = nullptr;
            m_rlfnInputSrv = nullptr;
            m_rlfnInputTex = nullptr;
            m_rlfnOutputSrv = nullptr;
            m_rlfnOutputTex = nullptr;
            m_rlfnInteropFence11 = nullptr;
            m_rlfnInteropContext4 = nullptr;
            m_rlfnInputWidth = m_rlfnInputHeight = 0;
            m_rlfnOutputWidth = m_rlfnOutputHeight = 0;
            error.clear();
            handled = false;
            return false;
        }
        m_rlfnConsecutiveFailures = 0;

        if (completedFenceValue == 0 || !m_rlfnInteropContext4 ||
            !m_rlfnInteropFence11) {
            error = "GPU RLFN worker completed without a valid D3D11/D3D12 fence.";
            m_rlfnDisabledForSession = true;
            m_hasRlfnOutput = false;
            return false;
        }

        if (m_rlfnInflightSource != m_sourceSequence ||
            !IsSourceFrameFresh(
                completedCapturedAt, std::chrono::steady_clock::now(),
                m_rlfnMaxSourceFrameAge)) {
            LogInfo("RLFN discarded an out-of-date GPU-resident result (source sequence " +
                std::to_string(m_rlfnInflightSource) + ", latest sequence " +
                std::to_string(m_sourceSequence) + ").");
            m_hasRlfnOutput = false;
            m_rlfnOutputTimestamp = {};
            m_rlfnGpuOutputNeedsRelease = false;
            m_rlfnOutputCompletionFenceValue = 0;
        } else if (completedInputWidth == 0 || completedInputHeight == 0 ||
                   completedInputWidth != m_rlfnInputWidth ||
                   completedInputHeight != m_rlfnInputHeight) {
            error = "GPU RLFN worker returned dimensions that do not match its shared tensor allocation.";
            m_hasRlfnOutput = false;
            m_rlfnGpuInteropUnavailable = true;
            return false;
        } else {
            const HRESULT waitHr = m_rlfnInteropContext4->Wait(
                m_rlfnInteropFence11.get(), completedFenceValue);
            if (FAILED(waitHr)) {
                error = "D3D11 could not wait for the GPU RLFN output texture: " +
                    FormatHResult(waitHr);
                m_rlfnDisabledForSession = true;
                m_hasRlfnOutput = false;
                return false;
            }
            m_hasRlfnOutput = true;
            m_rlfnOutputTimestamp = completedCapturedAt;
            m_rlfnOutputSource = m_rlfnInflightSource;
            m_rlfnOutputCompletionFenceValue = completedFenceValue;
            m_rlfnGpuOutputNeedsRelease = true;
            outputUpdated = true;
        }
    }

    // If a valid AI image is still the current source, keep displaying it.
    // Do not resize/rebind its shared texture until a newer frame replaces it.
    if (m_rlfnGpuOutputNeedsRelease &&
        m_rlfnOutputSource == m_sourceSequence) {
        return m_hasRlfnOutput;
    }

    if (!m_rlfnWorker.CanAcceptInput()) {
        return m_hasRlfnOutput;
    }

    const uint32_t modelScale = m_rlfnRuntime.GetScale();
    const uint32_t effectiveProfileScale = ComputeRlfnSourceMatchedScalePermille(
        srcWidth, srcHeight, targetWidth, targetHeight,
        modelScale, profileScalePermille);
    const RlfnInputDimensions aiDimensions = ComputeRlfnInputDimensions(
        targetWidth, targetHeight, modelScale, effectiveProfileScale);
    const uint32_t aiWidth = aiDimensions.width;
    const uint32_t aiHeight = aiDimensions.height;
    if (aiWidth == 0 || aiHeight == 0) {
        error = "GPU RLFN adaptive input sizing returned invalid dimensions.";
        return m_hasRlfnOutput;
    }

    winrt::com_ptr<ID3D11Resource> sourceResource;
    inputSrv->GetResource(sourceResource.put());
    winrt::com_ptr<ID3D11Texture2D> sourceTexture;
    if (!sourceResource ||
        FAILED(sourceResource->QueryInterface(IID_PPV_ARGS(sourceTexture.put()))) ||
        !sourceTexture) {
        error = "GPU RLFN could not retrieve the captured D3D11 texture.";
        return m_hasRlfnOutput;
    }
    D3D11_TEXTURE2D_DESC sourceDesc{};
    sourceTexture->GetDesc(&sourceDesc);
    if (sourceDesc.Format != DXGI_FORMAT_B8G8R8A8_UNORM ||
        sourceDesc.Width < srcWidth || sourceDesc.Height < srcHeight ||
        sourceDesc.SampleDesc.Count != 1) {
        error = "GPU RLFN currently requires a single-sample BGRA8 capture texture.";
        return m_hasRlfnOutput;
    }

    const uint64_t outputWidth64 = static_cast<uint64_t>(aiWidth) * modelScale;
    const uint64_t outputHeight64 = static_cast<uint64_t>(aiHeight) * modelScale;
    if (outputWidth64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        outputHeight64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) {
        error = "GPU RLFN shared output exceeds the D3D11 texture dimension limit.";
        return m_hasRlfnOutput;
    }
    const uint32_t outputWidth = static_cast<uint32_t>(outputWidth64);
    const uint32_t outputHeight = static_cast<uint32_t>(outputHeight64);

    const auto fallbackToCpu = [this, &handled, &error](const std::string& reason) {
        LogInfo("GPU-resident RLFN unavailable; using the CPU staging bridge: " + reason);
        m_rlfnGpuInteropUnavailable = true;
        m_rlfnInputUav = nullptr;
        m_rlfnInputSrv = nullptr;
        m_rlfnInputTex = nullptr;
        m_rlfnOutputSrv = nullptr;
        m_rlfnOutputTex = nullptr;
        m_rlfnInteropFence11 = nullptr;
        m_rlfnInteropContext4 = nullptr;
        m_rlfnInputWidth = m_rlfnInputHeight = 0;
        m_rlfnOutputWidth = m_rlfnOutputHeight = 0;
        m_rlfnOutputCompletionFenceValue = 0;
        m_rlfnGpuOutputNeedsRelease = false;
        m_hasRlfnOutput = false;
        m_rlfnOutputTimestamp = {};
        error.clear();
        handled = false;
        return false;
    };

    const bool dimensionsChanged =
        m_rlfnInputWidth != aiWidth || m_rlfnInputHeight != aiHeight ||
        m_rlfnOutputWidth != outputWidth || m_rlfnOutputHeight != outputHeight;
    if (!m_rlfnRuntime.IsGpuInteropConfigured() || dimensionsChanged ||
        !m_rlfnInputTex || !m_rlfnInputUav || !m_rlfnOutputTex ||
        !m_rlfnOutputSrv || !m_rlfnInteropFence11 || !m_rlfnInteropContext4) {
        if (m_rlfnGpuOutputNeedsRelease) {
            // The old output is still current and visible. Reconfiguration is
            // deferred until the source changes and its release fence is sent.
            return m_hasRlfnOutput;
        }

        D3D11_FEATURE_DATA_D3D11_OPTIONS d3d11Options{};
        const HRESULT featureSupportHr = m_device->CheckFeatureSupport(
            D3D11_FEATURE_D3D11_OPTIONS, &d3d11Options, sizeof(d3d11Options));
        if (FAILED(featureSupportHr) || !d3d11Options.ExtendedResourceSharing) {
            std::string reason =
                "D3D11 adapter does not support ExtendedResourceSharing for shared UAV textures";
            if (FAILED(featureSupportHr)) {
                reason += " (" + FormatHResult(featureSupportHr) + ")";
            }
            return fallbackToCpu(reason + ".");
        }

        m_rlfnInputUav = nullptr;
        m_rlfnInputSrv = nullptr;
        m_rlfnInputTex = nullptr;
        m_rlfnOutputSrv = nullptr;
        m_rlfnOutputTex = nullptr;
        m_rlfnInteropFence11 = nullptr;
        m_rlfnInteropContext4 = nullptr;

        D3D11_TEXTURE2D_DESC sharedInputDesc{};
        sharedInputDesc.Width = aiWidth;
        sharedInputDesc.Height = aiHeight;
        sharedInputDesc.MipLevels = 1;
        sharedInputDesc.ArraySize = 1;
        sharedInputDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        sharedInputDesc.SampleDesc.Count = 1;
        sharedInputDesc.Usage = D3D11_USAGE_DEFAULT;
        sharedInputDesc.BindFlags =
            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        // Use NT handles for cross-API sharing. The legacy SHARED bit marks
        // the resource as shareable; synchronization is provided only by the
        // shared ID3D11Fence below, not by a keyed mutex.
        sharedInputDesc.MiscFlags =
            D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

        HRESULT hr = m_device->CreateTexture2D(
            &sharedInputDesc, nullptr, m_rlfnInputTex.put());
        if (FAILED(hr)) {
            error = "Could not create the shared RLFN input texture: " + FormatHResult(hr);
            return fallbackToCpu(error);
        }
        hr = m_device->CreateShaderResourceView(
            m_rlfnInputTex.get(), nullptr, m_rlfnInputSrv.put());
        if (FAILED(hr)) {
            error = "Could not create the shared RLFN input SRV: " + FormatHResult(hr);
            return fallbackToCpu(error);
        }
        hr = m_device->CreateUnorderedAccessView(
            m_rlfnInputTex.get(), nullptr, m_rlfnInputUav.put());
        if (FAILED(hr)) {
            error = "Could not create the shared RLFN input UAV: " + FormatHResult(hr);
            return fallbackToCpu(error);
        }

        D3D11_TEXTURE2D_DESC sharedOutputDesc = sharedInputDesc;
        sharedOutputDesc.Width = outputWidth;
        sharedOutputDesc.Height = outputHeight;
        hr = m_device->CreateTexture2D(
            &sharedOutputDesc, nullptr, m_rlfnOutputTex.put());
        if (FAILED(hr)) {
            error = "Could not create the shared RLFN output texture: " + FormatHResult(hr);
            return fallbackToCpu(error);
        }
        hr = m_device->CreateShaderResourceView(
            m_rlfnOutputTex.get(), nullptr, m_rlfnOutputSrv.put());
        if (FAILED(hr)) {
            error = "Could not create the shared RLFN output SRV: " + FormatHResult(hr);
            return fallbackToCpu(error);
        }

        winrt::com_ptr<ID3D11Device5> device11_5;
        hr = m_device->QueryInterface(IID_PPV_ARGS(device11_5.put()));
        if (FAILED(hr) || !device11_5) {
            error = "The active D3D11 device does not expose shared fence support: " +
                FormatHResult(hr);
            return fallbackToCpu(error);
        }
        hr = context->QueryInterface(IID_PPV_ARGS(m_rlfnInteropContext4.put()));
        if (FAILED(hr) || !m_rlfnInteropContext4) {
            error = "The active D3D11 context does not expose fence synchronization: " +
                FormatHResult(hr);
            return fallbackToCpu(error);
        }
        hr = device11_5->CreateFence(
            0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(m_rlfnInteropFence11.put()));
        if (FAILED(hr) || !m_rlfnInteropFence11) {
            error = "Could not create the shared RLFN synchronization fence: " +
                FormatHResult(hr);
            return fallbackToCpu(error);
        }

        if (!m_rlfnRuntime.ConfigureGpuInterop(
                m_rlfnInputTex.get(), m_rlfnOutputTex.get(),
                m_rlfnInteropFence11.get(), aiWidth, aiHeight, error)) {
            return fallbackToCpu(error);
        }

        m_rlfnInputWidth = aiWidth;
        m_rlfnInputHeight = aiHeight;
        m_rlfnOutputWidth = outputWidth;
        m_rlfnOutputHeight = outputHeight;
        m_rlfnNextInteropFenceValue = 1;
        m_rlfnOutputCompletionFenceValue = 0;
        m_rlfnGpuOutputNeedsRelease = false;
        m_hasRlfnOutput = false;
        LogInfo("RLFN GPU-resident path enabled: D3D11 pre-downscale -> shared texture -> "
            "D3D12 NCHW tensor conversion -> DirectML -> shared RGBA8 output.");
    }

    if (completedGpuThisCall) {
        // Do not enqueue another producer signal until the freshly completed
        // output has either been consumed or proven stale on a later source.
        return m_hasRlfnOutput;
    }
    if (!m_rlfnWorker.CanAcceptInput() || !IsSourceStill() ||
        m_rlfnQueuedSource == m_sourceSequence) {
        return m_hasRlfnOutput;
    }

    if (m_sourceCapturedAt.time_since_epoch().count() == 0) {
        m_sourceCapturedAt = std::chrono::steady_clock::now();
        m_sourceChangedAt = m_sourceCapturedAt;
    }
    if (!IsSourceFrameFresh(
            m_sourceCapturedAt, std::chrono::steady_clock::now(),
            m_rlfnMaxSourceFrameAge)) {
        m_rlfnQueuedSource = m_sourceSequence;
        return m_hasRlfnOutput;
    }
    if (m_rlfnNextInteropFenceValue > std::numeric_limits<uint64_t>::max() - 3u) {
        error = "GPU RLFN shared-fence timeline exhausted; disabling the GPU path for this session.";
        m_rlfnGpuInteropUnavailable = true;
        return m_hasRlfnOutput;
    }

    if (!RunBilinearPass(
            context, inputSrv, m_rlfnInputUav.get(), aiWidth, aiHeight)) {
        return fallbackToCpu("D3D11 pre-downscale pass failed.");
    }

    const uint64_t producerFenceValue = m_rlfnNextInteropFenceValue;
    const HRESULT signalHr = m_rlfnInteropContext4->Signal(
        m_rlfnInteropFence11.get(), producerFenceValue);
    if (FAILED(signalHr)) {
        return fallbackToCpu(
            "D3D11 could not signal the input texture to D3D12: " + FormatHResult(signalHr));
    }
    context->Flush();

    if (!m_rlfnWorker.SubmitGpu(
            aiWidth, aiHeight, producerFenceValue, m_sourceCapturedAt)) {
        return fallbackToCpu(
            "worker rejected a frame after its producer fence was signaled.");
    }

    m_rlfnNextInteropFenceValue = producerFenceValue + 3u;
    m_rlfnInflightSource = m_sourceSequence;
    m_rlfnQueuedSource = m_sourceSequence;
    return m_hasRlfnOutput;
}

bool UpscalerPipeline::RunRlfnInference(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* inputSrv,
    uint32_t srcWidth,
    uint32_t srcHeight,
    uint32_t targetWidth,
    uint32_t targetHeight,
    uint32_t profileScalePermille,
    double& workerMs,
    double& inferenceMs,
    double& convertMs,
    double& readbackMs,
    double& uploadMs,
    bool& outputUpdated,
    std::string& error) {
    error.clear();
    workerMs = 0.0;
    inferenceMs = 0.0;
    convertMs = 0.0;
    readbackMs = 0.0;
    uploadMs = 0.0;
    outputUpdated = false;
    if (!context || !inputSrv || !m_rlfnRuntime.IsInitialized() ||
        srcWidth == 0 || srcHeight == 0 || targetWidth == 0 || targetHeight == 0) {
        error = "RLFN backend is not initialized or received an invalid frame.";
        return false;
    }
    if (m_rlfnDisabledForSession) {
        return false;
    }

    bool gpuHandled = false;
    const bool gpuOutput = TryRunRlfnGpuInference(
        context, inputSrv, srcWidth, srcHeight, targetWidth, targetHeight,
        profileScalePermille, workerMs, inferenceMs, convertMs, readbackMs,
        uploadMs, outputUpdated, gpuHandled, error);
    if (gpuHandled) {
        return gpuOutput;
    }

    uint32_t completedInputWidth = 0;
    uint32_t completedInputHeight = 0;
    std::chrono::steady_clock::time_point completedCapturedAt{};
    double completedInferenceMs = 0.0;
    double completedConvertMs = 0.0;
    std::string workerError;
    if (m_rlfnWorker.TryTakeCompleted(
            m_rlfnRgba, completedInputWidth, completedInputHeight,
            workerError, workerMs, completedInferenceMs, completedConvertMs,
            completedCapturedAt, &m_rlfnInput)) {
        inferenceMs = completedInferenceMs;
        convertMs = completedConvertMs;
        if (!workerError.empty()) {
            ++m_rlfnConsecutiveFailures;
            if (m_rlfnConsecutiveFailures >= 3u) {
                m_rlfnDisabledForSession = true;
                m_rlfnOutputTimestamp = {};
                error = "RLFN disabled for this session after three consecutive inference failures: " +
                    workerError;
            } else {
                error = workerError;
            }
            return m_hasRlfnOutput;
        }
        m_rlfnConsecutiveFailures = 0;

        // Preserve the selected model-input quality. If the GPU cannot keep
        // up, AI refreshes become less frequent; the live source still flows
        // through FSR1 between AI results. Never silently reduce detail.
        // The picture changed while the model was running: drop the result
        // without paying for the upload.
        if (m_rlfnInflightSource != m_sourceSequence) {
            LogInfo(
                "RLFN dropped an out-of-date inference result (source sequence " +
                std::to_string(m_rlfnInflightSource) + ", latest sequence " +
                std::to_string(m_sourceSequence) + ").");
            return m_hasRlfnOutput;
        }
        // A completed inference is only useful while its source capture is
        // still recent. Source-sequence equality alone cannot detect a stalled
        // WGC stream, because no newer sequence arrives while capture is stuck.
        const auto completionNow = std::chrono::steady_clock::now();
        if (!IsSourceFrameFresh(
                completedCapturedAt, completionNow, m_rlfnMaxSourceFrameAge)) {
            const double sourceAgeMs =
                completedCapturedAt.time_since_epoch().count() == 0
                ? -1.0
                : std::chrono::duration<double, std::milli>(
                    completionNow - completedCapturedAt).count();
            LogInfo(
                "RLFN discarded an inference result older than the capture-age limit (" +
                std::to_string(sourceAgeMs) + " ms).");
            return m_hasRlfnOutput;
        }
        if (completedInputWidth == 0 || completedInputHeight == 0) {
            error = "RLFN worker returned invalid output dimensions.";
            return m_hasRlfnOutput;
        }

        const uint32_t modelScale = m_rlfnRuntime.GetScale();
        const uint64_t outputWidth64 = static_cast<uint64_t>(completedInputWidth) * modelScale;
        const uint64_t outputHeight64 = static_cast<uint64_t>(completedInputHeight) * modelScale;
        if (outputWidth64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
            outputHeight64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) {
            error = "RLFN worker output exceeds the D3D11 texture dimension limit.";
            return m_hasRlfnOutput;
        }
        const uint32_t outputWidth = static_cast<uint32_t>(outputWidth64);
        const uint32_t outputHeight = static_cast<uint32_t>(outputHeight64);
        const std::size_t outputPlaneSize =
            static_cast<std::size_t>(outputWidth) * outputHeight;
        const uint64_t expectedRgbaBytes =
            static_cast<uint64_t>(outputPlaneSize) * 4ull;
        if (expectedRgbaBytes != m_rlfnRgba.size()) {
            error = "RLFN worker RGBA8 output size does not match its model scale.";
            return m_hasRlfnOutput;
        }

        if (!m_rlfnOutputTex ||
            m_rlfnOutputWidth != outputWidth ||
            m_rlfnOutputHeight != outputHeight) {
            D3D11_TEXTURE2D_DESC outputDesc{};
            outputDesc.Width = outputWidth;
            outputDesc.Height = outputHeight;
            outputDesc.MipLevels = 1;
            outputDesc.ArraySize = 1;
            outputDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            outputDesc.SampleDesc.Count = 1;
            outputDesc.Usage = D3D11_USAGE_DEFAULT;
            outputDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

            winrt::com_ptr<ID3D11Texture2D> newOutputTex;
            HRESULT hr = m_device->CreateTexture2D(
                &outputDesc, nullptr, newOutputTex.put());
            if (FAILED(hr)) {
                error = "Could not create RLFN output texture: " + FormatHResult(hr);
                return m_hasRlfnOutput;
            }

            winrt::com_ptr<ID3D11ShaderResourceView> newOutputSrv;
            hr = m_device->CreateShaderResourceView(
                newOutputTex.get(), nullptr, newOutputSrv.put());
            if (FAILED(hr)) {
                error = "Could not create RLFN output SRV: " + FormatHResult(hr);
                return m_hasRlfnOutput;
            }

            m_rlfnOutputTex = std::move(newOutputTex);
            m_rlfnOutputSrv = std::move(newOutputSrv);
            m_rlfnOutputWidth = outputWidth;
            m_rlfnOutputHeight = outputHeight;
            m_hasRlfnOutput = false;
        }

        const auto uploadStart = std::chrono::steady_clock::now();
        context->UpdateSubresource(
            m_rlfnOutputTex.get(), 0, nullptr, m_rlfnRgba.data(), outputWidth * 4u, 0);
        uploadMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - uploadStart).count();
        m_hasRlfnOutput = true;
        // Age the output from its source capture, not from inference completion.
        m_rlfnOutputTimestamp = completedCapturedAt;
        m_rlfnOutputSource = m_rlfnInflightSource;
        outputUpdated = true;
        static bool loggedFirstInference = false;
        if (!loggedFirstInference) {
            LogInfo("RLFN first live worker result: " +
                std::to_string(completedInputWidth) + "x" +
                std::to_string(completedInputHeight) + " input, " +
                std::to_string(workerMs) + " ms worker time (" +
                std::to_string(workerMs > 0.0 ? 1000.0 / workerMs : 0.0) +
                " output FPS). This includes inference and CPU output conversion, but excludes capture readback and D3D11 upload/presentation.");
            loggedFirstInference = true;
        }
    }

    // Keep at most one inference in flight. Drop new captures while busy
    // rather than building an unbounded queue of stale frames.
    if (!m_rlfnWorker.CanAcceptInput()) {
        return m_hasRlfnOutput;
    }

    const uint32_t modelScale = m_rlfnRuntime.GetScale();
    const uint32_t effectiveProfileScale = ComputeRlfnSourceMatchedScalePermille(
        srcWidth, srcHeight, targetWidth, targetHeight,
        modelScale, profileScalePermille);
    const RlfnInputDimensions aiDimensions = ComputeRlfnInputDimensions(
        targetWidth, targetHeight, modelScale, effectiveProfileScale);
    const uint32_t aiWidth = aiDimensions.width;
    const uint32_t aiHeight = aiDimensions.height;
    if (aiWidth == 0 || aiHeight == 0) {
        error = "RLFN adaptive input sizing returned invalid dimensions.";
        return m_hasRlfnOutput;
    }
    const uint64_t inputPixels = static_cast<uint64_t>(aiWidth) * aiHeight;
    const uint64_t outputWidth64 = static_cast<uint64_t>(aiWidth) * modelScale;
    const uint64_t outputHeight64 = static_cast<uint64_t>(aiHeight) * modelScale;
    if (inputPixels > 1024ull * 1024ull ||
        outputWidth64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        outputHeight64 > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION) {
        m_rlfnDisabledForSession = true; // fixed size limit: report once, use FSR1
        error = "RLFN target is too large for the current full-frame diagnostic path.";
        return m_hasRlfnOutput;
    }

    winrt::com_ptr<ID3D11Resource> sourceResource;
    inputSrv->GetResource(sourceResource.put());
    if (!sourceResource) {
        error = "Could not retrieve the captured D3D11 resource for RLFN.";
        return m_hasRlfnOutput;
    }

    winrt::com_ptr<ID3D11Texture2D> sourceTexture;
    HRESULT hr = sourceResource->QueryInterface(IID_PPV_ARGS(sourceTexture.put()));
    if (FAILED(hr) || !sourceTexture) {
        error = "RLFN capture resource is not a D3D11 texture.";
        return m_hasRlfnOutput;
    }

    D3D11_TEXTURE2D_DESC sourceDesc{};
    sourceTexture->GetDesc(&sourceDesc);
    if (sourceDesc.Format != DXGI_FORMAT_B8G8R8A8_UNORM ||
        sourceDesc.Width < srcWidth || sourceDesc.Height < srcHeight ||
        sourceDesc.SampleDesc.Count != 1) {
        error = "RLFN currently expects a single-sample BGRA8 capture texture.";
        return m_hasRlfnOutput;
    }

    if (!m_rlfnInputTex ||
        m_rlfnInputWidth != aiWidth ||
        m_rlfnInputHeight != aiHeight) {
        m_rlfnInputUav = nullptr;
        m_rlfnInputSrv = nullptr;
        m_rlfnInputTex = nullptr;

        D3D11_TEXTURE2D_DESC inputDesc{};
        inputDesc.Width = aiWidth;
        inputDesc.Height = aiHeight;
        inputDesc.MipLevels = 1;
        inputDesc.ArraySize = 1;
        inputDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        inputDesc.SampleDesc.Count = 1;
        inputDesc.Usage = D3D11_USAGE_DEFAULT;
        inputDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        hr = m_device->CreateTexture2D(&inputDesc, nullptr, m_rlfnInputTex.put());
        if (FAILED(hr)) {
            error = "Could not create RLFN pre-downscale texture: " + FormatHResult(hr);
            return m_hasRlfnOutput;
        }
        hr = m_device->CreateShaderResourceView(
            m_rlfnInputTex.get(), nullptr, m_rlfnInputSrv.put());
        if (FAILED(hr)) {
            error = "Could not create RLFN pre-downscale SRV: " + FormatHResult(hr);
            return m_hasRlfnOutput;
        }
        hr = m_device->CreateUnorderedAccessView(
            m_rlfnInputTex.get(), nullptr, m_rlfnInputUav.put());
        if (FAILED(hr)) {
            error = "Could not create RLFN pre-downscale UAV: " + FormatHResult(hr);
            return m_hasRlfnOutput;
        }

        D3D11_TEXTURE2D_DESC stagingDesc{};
        stagingDesc.Width = aiWidth;
        stagingDesc.Height = aiHeight;
        stagingDesc.MipLevels = 1;
        stagingDesc.ArraySize = 1;
        stagingDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        stagingDesc.SampleDesc.Count = 1;
        stagingDesc.Usage = D3D11_USAGE_STAGING;
        stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

        D3D11_QUERY_DESC queryDesc{};
        queryDesc.Query = D3D11_QUERY_EVENT;
        for (auto& slot : m_rlfnReadbackSlots) {
            slot.stagingTexture = nullptr;
            slot.completionQuery = nullptr;
            slot.pending = false;
            slot.capturedAt = {};
            hr = m_device->CreateTexture2D(
                &stagingDesc, nullptr, slot.stagingTexture.put());
            if (FAILED(hr)) {
                error = "Could not create RLFN asynchronous staging texture: " + FormatHResult(hr);
                return m_hasRlfnOutput;
            }
            hr = m_device->CreateQuery(&queryDesc, slot.completionQuery.put());
            if (FAILED(hr)) {
                error = "Could not create RLFN asynchronous completion query: " + FormatHResult(hr);
                return m_hasRlfnOutput;
            }
        }

        m_rlfnInputWidth = aiWidth;
        m_rlfnInputHeight = aiHeight;
        LogInfo("RLFN resolution mapping: capture " +
            std::to_string(sourceDesc.Width) + "x" + std::to_string(sourceDesc.Height) +
            ", active frame " + std::to_string(srcWidth) + "x" + std::to_string(srcHeight) +
            " -> model input " + std::to_string(aiWidth) + "x" + std::to_string(aiHeight) +
            " -> model output " + std::to_string(aiWidth * modelScale) + "x" +
            std::to_string(aiHeight * modelScale) + " -> viewport " +
            std::to_string(targetWidth) + "x" + std::to_string(targetHeight) + ".");
    }

    // Poll event queries without waiting. If multiple readbacks completed
    // while the inference worker was busy, keep the newest one and discard
    // older captures instead of feeding stale frames into the model.
    const auto readbackStart = std::chrono::steady_clock::now();
    if (m_rlfnWorker.CanAcceptInput()) {
        RlfnReadbackSlot* newestReady = nullptr;
        for (auto& slot : m_rlfnReadbackSlots) {
            if (!slot.pending || !slot.completionQuery || !slot.stagingTexture) {
                continue;
            }

            BOOL completed = FALSE;
            const HRESULT queryHr = context->GetData(
                slot.completionQuery.get(), &completed, sizeof(completed),
                D3D11_ASYNC_GETDATA_DONOTFLUSH);
            if (queryHr == S_FALSE || (SUCCEEDED(queryHr) && !completed)) {
                continue;
            }
            if (FAILED(queryHr)) {
                LogError("RLFN asynchronous readback query failed: " + FormatHResult(queryHr));
                slot.pending = false;
                slot.capturedAt = {};
                continue;
            }
            if (!newestReady || slot.sequence > newestReady->sequence) {
                newestReady = &slot;
            }
        }

        // Never spend an inference on a picture that is already gone.
        if (newestReady && newestReady->sourceSequence != m_sourceSequence) {
            for (auto& slot : m_rlfnReadbackSlots) {
                if (slot.pending && slot.sequence <= newestReady->sequence) {
                    slot.pending = false;
                }
            }
            newestReady = nullptr;
        }

        if (newestReady) {
            const uint64_t consumedSequence = newestReady->sequence;
            const auto capturedAt = newestReady->capturedAt;
            const uint64_t consumedSource = newestReady->sourceSequence;

            D3D11_MAPPED_SUBRESOURCE mapped{};
            const HRESULT mapHr = context->Map(
                newestReady->stagingTexture.get(), 0, D3D11_MAP_READ, 0, &mapped);
            if (FAILED(mapHr) || !mapped.pData) {
                error = "Could not map completed RLFN readback texture: " + FormatHResult(mapHr);
                for (auto& slot : m_rlfnReadbackSlots) {
                    if (slot.pending && slot.sequence <= consumedSequence) {
                        slot.pending = false;
                        slot.capturedAt = {};
                    }
                }
                return m_hasRlfnOutput;
            }

            std::string conversionError;
            const bool converted = ConvertRlfnRgba8ToNchwFloat(
                static_cast<const uint8_t*>(mapped.pData),
                aiWidth, aiHeight, mapped.RowPitch,
                m_rlfnInput, conversionError);
            context->Unmap(newestReady->stagingTexture.get(), 0);
            if (!converted) {
                error = conversionError;
                for (auto& slot : m_rlfnReadbackSlots) {
                    if (slot.pending && slot.sequence <= consumedSequence) {
                        slot.pending = false;
                        slot.capturedAt = {};
                    }
                }
                return m_hasRlfnOutput;
            }
            for (auto& slot : m_rlfnReadbackSlots) {
                if (slot.pending && slot.sequence <= consumedSequence) {
                    slot.pending = false;
                    slot.capturedAt = {};
                }
            }
            if (capturedAt.time_since_epoch().count() == 0) {
                error = "RLFN readback slot lost its source-frame timestamp.";
                return m_hasRlfnOutput;
            }

            if (!m_rlfnWorker.Submit(
                    std::move(m_rlfnInput), aiWidth, aiHeight, capturedAt)) {
                error = "RLFN worker did not accept the newest completed asynchronous readback.";
            } else {
                m_rlfnInflightSource = consumedSource;
            }
        }
    }

    readbackMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - readbackStart).count();

    // Avoid running the pre-downscale shader when no readback slot is free or
    // while the AI worker is busy. This saves GPU work on frames we will drop.
    if (m_rlfnWorker.CanAcceptInput() && IsSourceStill() &&
        m_rlfnQueuedSource != m_sourceSequence) {
        // A capture may sit idle for a long time, but the source timestamp
        // must not be refreshed just because we are now scheduling inference.
        // Otherwise an old paused/menu frame could be treated as a fresh frame.
        if (m_sourceCapturedAt.time_since_epoch().count() == 0) {
            // Diagnostic/selftest callers can submit a source without going
            // through CaptureSession; stamp that first synthetic frame once.
            m_sourceCapturedAt = std::chrono::steady_clock::now();
            m_sourceChangedAt = m_sourceCapturedAt;
        }
        const auto scheduleNow = std::chrono::steady_clock::now();
        if (!IsSourceFrameFresh(
                m_sourceCapturedAt, scheduleNow, m_rlfnMaxSourceFrameAge)) {
            m_rlfnQueuedSource = m_sourceSequence;
            return m_hasRlfnOutput;
        }
        auto freeSlot = std::find_if(
            m_rlfnReadbackSlots.begin(), m_rlfnReadbackSlots.end(),
            [](const RlfnReadbackSlot& slot) { return !slot.pending; });
        if (freeSlot != m_rlfnReadbackSlots.end()) {
            if (!RunBilinearPass(context, inputSrv, m_rlfnInputUav.get(), aiWidth, aiHeight)) {
                error = "D3D11 pre-downscale pass for RLFN failed.";
                return m_hasRlfnOutput;
            }
            context->CopyResource(freeSlot->stagingTexture.get(), m_rlfnInputTex.get());
            context->End(freeSlot->completionQuery.get());
            freeSlot->sequence = ++m_rlfnReadbackSequence;
            freeSlot->capturedAt = m_sourceCapturedAt;
            freeSlot->pending = true;
            freeSlot->sourceSequence = m_sourceSequence;
            m_rlfnQueuedSource = m_sourceSequence;
        }
    }
    return m_hasRlfnOutput;
}

bool UpscalerPipeline::UpdateRcasConstants(
    ID3D11DeviceContext* context,
    uint32_t dstWidth,
    uint32_t dstHeight,
    float sharpnessStops,
    uint32_t viewportX,
    uint32_t viewportY) {
    if (!context || !m_rcasCb || dstWidth == 0u || dstHeight == 0u) return false;
    const float clampedStops = std::clamp(sharpnessStops, 0.0f, 2.0f);
    if (dstWidth == m_lastRcasW && dstHeight == m_lastRcasH &&
        viewportX == m_lastRcasViewportX && viewportY == m_lastRcasViewportY &&
        std::fabs(clampedStops - m_lastRcasSharpness) <= 1e-4f) {
        return true;
    }
    RcasConstants cb{};
    FsrRcasCon(cb.const0, clampedStops);
    cb.outputSize[0] = dstWidth;
    cb.outputSize[1] = dstHeight;
    cb.viewport[0] = viewportX;
    cb.viewport[1] = viewportY;
    if (!UpdateDynamicBuffer(context, m_rcasCb.get(), cb)) return false;
    m_lastRcasW = dstWidth;
    m_lastRcasH = dstHeight;
    m_lastRcasSharpness = clampedStops;
    m_lastRcasViewportX = viewportX;
    m_lastRcasViewportY = viewportY;
    return true;
}

bool UpscalerPipeline::RunRcasPass(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* inputSrv,
    ID3D11UnorderedAccessView* outputUav,
    uint32_t dstWidth,
    uint32_t dstHeight,
    float sharpnessStops) {
    if (!UpdateRcasConstants(context, dstWidth, dstHeight, sharpnessStops, 0u, 0u)) {
        return false;
    }
    ID3D11Buffer* cbs[1] = { m_rcasCb.get() };
    ID3D11ShaderResourceView* srvs[1] = { inputSrv };
    ID3D11UnorderedAccessView* uavs[1] = { outputUav };
    context->CSSetShader(m_rcasCs.get(), nullptr, 0);
    context->CSSetConstantBuffers(0, 1, cbs);
    context->CSSetShaderResources(0, 1, srvs);
    context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    context->Dispatch(DivRoundUp(dstWidth, 16u), DivRoundUp(dstHeight, 16u), 1u);
    ID3D11ShaderResourceView* nullSrvs[1] = { nullptr };
    ID3D11UnorderedAccessView* nullUavs[1] = { nullptr };
    context->CSSetShaderResources(0, 1, nullSrvs);
    context->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);
    return true;
}

bool UpscalerPipeline::RenderFrame(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* captureSrv,
    uint32_t srcWidth,
    uint32_t srcHeight,
    ID3D11RenderTargetView* backBufferRtv,
    uint32_t backBufferWidth,
    uint32_t backBufferHeight,
    const ViewportRect& dstViewport,
    const AppConfig& config,
    FrameTimings& timings) {
    timings.aiFrameProduced = false;
    timings.aiInferenceMs = 0.0;
    timings.aiConvertMs = 0.0;
    timings.aiReadbackMs = 0.0;
    timings.aiUploadMs = 0.0;
    const auto reportRenderFailure = [&](const char* stage) {
        static uint64_t failureCount = 0;
        ++failureCount;
        if (failureCount == 1u || (failureCount % 120u) == 0u) {
            std::string message = "RenderFrame failed at ";
            message += stage;
            message += " (source=" + std::to_string(srcWidth) + "x" +
                std::to_string(srcHeight) + ", viewport=" +
                std::to_string(dstViewport.width) + "x" +
                std::to_string(dstViewport.height) + ", failure #" +
                std::to_string(failureCount) + ").";
            LogError(message);
        }
        return false;
    };
    if (!context || !captureSrv || !backBufferRtv || !m_presentVs || !m_presentPs) {
        return reportRenderFailure("invalid D3D11/render input");
    }
    if (dstViewport.width <= 0 || dstViewport.height <= 0) {
        return reportRenderFailure("empty destination viewport");
    }
    if (IsRlfnMode(config.mode) && !m_rlfnRuntime.IsInitialized()) {
        return reportRenderFailure("RLFN runtime is not initialized");
    }

    const uint32_t dstW = static_cast<uint32_t>(dstViewport.width);
    const uint32_t dstH = static_cast<uint32_t>(dstViewport.height);
    if (!EnsureWorkingTextures(dstW, dstH)) {
        return reportRenderFailure("working texture allocation");
    }

    m_gpuTimer.BeginFrame(context);

    // RLFN prefers the GPU-resident D3D11/D3D12/DirectML path and retains
    // the asynchronous CPU staging bridge as a compatibility fallback. The
    // model output is fitted to the fixed presentation viewport; FSR1 remains
    // visible until a fresh AI result arrives or whenever inference falls back.
    m_gpuTimer.BeginPass(context, GpuTimer::Pass::Easu);
    bool upscaleOk = false;
    if (IsRlfnMode(config.mode)) {
        std::string aiError;
        double workerMs = 0.0;
        double inferenceMs = 0.0;
        double convertMs = 0.0;
        double readbackMs = 0.0;
        double uploadMs = 0.0;
        bool aiFrameProduced = false;
        const bool hasUsableOutput = RunRlfnInference(
            context, captureSrv, srcWidth, srcHeight, dstW, dstH,
            config.rlfnProfileInputScalePermille,
            workerMs, inferenceMs, convertMs, readbackMs, uploadMs,
            aiFrameProduced, aiError);
        timings.aiMs = workerMs;
        timings.aiInferenceMs = inferenceMs;
        timings.aiConvertMs = convertMs;
        timings.aiReadbackMs = readbackMs;
        timings.aiUploadMs = uploadMs;
        timings.aiFrameProduced = aiFrameProduced;
        if (!aiError.empty()) {
            LogError(aiError);
        }
        // Show AI only if it matches the latest captured frame; otherwise
        // present that frame live through FSR1.
        if (!hasUsableOutput || m_rlfnDisabledForSession ||
            m_rlfnOutputSource != m_sourceSequence) {
            upscaleOk = RunFsrEasuPass(
                context, captureSrv, srcWidth, srcHeight,
                m_intermediateUav.get(), dstW, dstH);
        } else if (m_rlfnOutputWidth == dstW && m_rlfnOutputHeight == dstH) {
            // The selected model already produced the exact viewport dimensions.
            // Copy into the shared intermediate texture so RCAS/present can
            // reuse the normal pipeline without an unnecessary resample pass.
            context->CopyResource(m_intermediateTex.get(), m_rlfnOutputTex.get());
            upscaleOk = true;
        } else {
            upscaleOk = RunBilinearPass(
                context, m_rlfnOutputSrv.get(), m_intermediateUav.get(), dstW, dstH);
        }
    } else if (config.mode == UpscaleMode::Quality) {
        timings.aiMs = 0.0;
        upscaleOk = RunFsrEasuPass(
            context, captureSrv, srcWidth, srcHeight, m_intermediateUav.get(), dstW, dstH);
    } else {
        timings.aiMs = 0.0;
        upscaleOk = RunBilinearPass(
            context, captureSrv, m_intermediateUav.get(), dstW, dstH);
    }
    m_gpuTimer.EndPass(context, GpuTimer::Pass::Easu);

    if (!upscaleOk) {
        m_gpuTimer.EndFrame(context, timings);
        return reportRenderFailure("upscale/EASU fallback pass");
    }

    const bool useFusedRcas = config.enableSharpen && m_presentRcasPs;
    m_gpuTimer.BeginPass(context, GpuTimer::Pass::Rcas);
    const bool rcasOk = !config.enableSharpen || useFusedRcas ||
        RunRcasPass(
            context, m_intermediateSrv.get(), m_outputUav.get(), dstW, dstH,
            config.sharpnessStops);
    if (useFusedRcas &&
        !UpdateRcasConstants(
            context, dstW, dstH, config.sharpnessStops,
            static_cast<uint32_t>(std::max(dstViewport.x, 0)),
            static_cast<uint32_t>(std::max(dstViewport.y, 0)))) {
        m_gpuTimer.EndPass(context, GpuTimer::Pass::Rcas);
        m_gpuTimer.EndFrame(context, timings);
        return reportRenderFailure("fused RCAS constant update");
    }

    if (!rcasOk) {
        m_gpuTimer.EndPass(context, GpuTimer::Pass::Rcas);
        m_gpuTimer.EndFrame(context, timings);
        return reportRenderFailure("RCAS sharpening pass");
    }

    // Clear full backbuffer only when letterboxing/pillarboxing is active.
    if (dstViewport.x != 0 || dstViewport.y != 0 ||
        dstW != backBufferWidth || dstH != backBufferHeight) {
        constexpr float kClearColor[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        context->ClearRenderTargetView(backBufferRtv, kClearColor);
    }

    D3D11_VIEWPORT vp{};
    vp.TopLeftX = static_cast<float>(dstViewport.x);
    vp.TopLeftY = static_cast<float>(dstViewport.y);
    vp.Width = static_cast<float>(dstViewport.width);
    vp.Height = static_cast<float>(dstViewport.height);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;

    context->OMSetRenderTargets(1, &backBufferRtv, nullptr);
    context->RSSetViewports(1, &vp);
    context->IASetInputLayout(nullptr);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    context->VSSetShader(m_presentVs.get(), nullptr, 0);
    context->PSSetShader(
        useFusedRcas ? m_presentRcasPs.get() : m_presentPs.get(), nullptr, 0);
    ID3D11ShaderResourceView* presentSrvs[1] = {
        config.enableSharpen && !useFusedRcas ? m_outputSrv.get() : m_intermediateSrv.get() };
    context->PSSetShaderResources(0, 1, presentSrvs);
    context->PSSetSamplers(0, 1, &m_linearClampSampler);
    if (useFusedRcas) {
        ID3D11Buffer* rcasCb[1] = { m_rcasCb.get() };
        context->PSSetConstantBuffers(0, 1, rcasCb);
    }
    context->Draw(3, 0);
    if (useFusedRcas) {
        ID3D11Buffer* nullCb[1] = { nullptr };
        context->PSSetConstantBuffers(0, 1, nullCb);
    }
    m_gpuTimer.EndPass(context, GpuTimer::Pass::Rcas);

    // Unbind SRV after present.
    ID3D11ShaderResourceView* nullSrvs[1] = { nullptr };
    context->PSSetShaderResources(0, 1, nullSrvs);

    m_gpuTimer.EndFrame(context, timings);
    return true;
}

} // namespace ars1
