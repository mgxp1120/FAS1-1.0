#include "UpscalerPipeline.h"
#include "ShaderLibrary.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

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

void UpscalerPipeline::Shutdown() {
    m_gpuTimer.Shutdown();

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

    m_presentPs = nullptr;
    m_presentVs = nullptr;

    m_device = nullptr;
    m_linearClampSampler = nullptr;

    m_workingWidth = 0;
    m_workingHeight = 0;
    m_lastEasuSrcW = m_lastEasuSrcH = m_lastEasuDstW = m_lastEasuDstH = 0;
    m_lastBilinearW = m_lastBilinearH = 0;
    m_lastRcasW = m_lastRcasH = 0;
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

bool UpscalerPipeline::RunRcasPass(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* inputSrv,
    ID3D11UnorderedAccessView* outputUav,
    uint32_t dstWidth,
    uint32_t dstHeight,
    float sharpnessStops) {
    const float clampedStops = std::clamp(sharpnessStops, 0.0f, 2.0f);
    if (dstWidth != m_lastRcasW || dstHeight != m_lastRcasH ||
        std::fabs(clampedStops - m_lastRcasSharpness) > 1e-4f) {
        RcasConstants cb{};
        FsrRcasCon(cb.const0, clampedStops);
        cb.outputSize[0] = dstWidth;
        cb.outputSize[1] = dstHeight;
        cb.outputSize[2] = 0;
        cb.outputSize[3] = 0;

        if (!UpdateDynamicBuffer(context, m_rcasCb.get(), cb)) {
            return false;
        }
        m_lastRcasW = dstWidth;
        m_lastRcasH = dstHeight;
        m_lastRcasSharpness = clampedStops;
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
    if (!context || !captureSrv || !backBufferRtv || !m_presentVs || !m_presentPs) {
        return false;
    }
    if (dstViewport.width <= 0 || dstViewport.height <= 0) {
        return false;
    }
    // Never silently route an AI request through FSR or bilinear.
    // The RLFN runtime remains gated until its ONNX/GPU backend is ready.
    if (config.mode == UpscaleMode::Rlfn) {
        LogError("RLFN mode reached the render pipeline without an initialized AI backend.");
        return false;
    }

    const uint32_t dstW = static_cast<uint32_t>(dstViewport.width);
    const uint32_t dstH = static_cast<uint32_t>(dstViewport.height);
    if (!EnsureWorkingTextures(dstW, dstH)) {
        return false;
    }

    m_gpuTimer.BeginFrame(context);

    // Stage 2 pipeline: capture -> (EASU | Bilinear) -> RCAS -> Present
    // (SMAA will be inserted before EASU/Bilinear in Stage 3.)
    m_gpuTimer.BeginPass(context, GpuTimer::Pass::Easu);
    bool upscaleOk = false;
    if (config.mode == UpscaleMode::Quality) {
        upscaleOk = RunFsrEasuPass(
            context, captureSrv, srcWidth, srcHeight, m_intermediateUav.get(), dstW, dstH);
    } else {
        upscaleOk = RunBilinearPass(
            context, captureSrv, m_intermediateUav.get(), dstW, dstH);
    }
    m_gpuTimer.EndPass(context, GpuTimer::Pass::Easu);

    if (!upscaleOk) {
        m_gpuTimer.EndFrame(context, timings);
        return false;
    }

    m_gpuTimer.BeginPass(context, GpuTimer::Pass::Rcas);
    const bool rcasOk = !config.enableSharpen || RunRcasPass(
        context, m_intermediateSrv.get(), m_outputUav.get(), dstW, dstH, config.sharpnessStops);
    m_gpuTimer.EndPass(context, GpuTimer::Pass::Rcas);

    if (!rcasOk) {
        m_gpuTimer.EndFrame(context, timings);
        return false;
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
    context->PSSetShader(m_presentPs.get(), nullptr, 0);

    ID3D11ShaderResourceView* presentSrvs[1] = {
        config.enableSharpen ? m_outputSrv.get() : m_intermediateSrv.get() };
    context->PSSetShaderResources(0, 1, presentSrvs);
    context->PSSetSamplers(0, 1, &m_linearClampSampler);

    context->Draw(3, 0);

    // Unbind SRV after present.
    ID3D11ShaderResourceView* nullSrvs[1] = { nullptr };
    context->PSSetShaderResources(0, 1, nullSrvs);

    m_gpuTimer.EndFrame(context, timings);
    return true;
}

} // namespace ars1
