#include "UpscalerPipeline.h"
#include "ShaderLibrary.h"

namespace ars1 {

UpscalerPipeline::~UpscalerPipeline() {
    Shutdown();
}

bool UpscalerPipeline::Initialize(ID3D11Device* device, ID3D11SamplerState* linearClampSampler) {
    Shutdown();

    if (!device || !linearClampSampler) {
        LogError("UpscalerPipeline::Initialize called with null device or sampler.");
        return false;
    }

    m_linearClampSampler = linearClampSampler;

    winrt::com_ptr<ID3DBlob> vsBlob;
    winrt::com_ptr<ID3DBlob> psBlob;

    if (!ShaderLibrary::CompileShader(ShaderLibrary::GetPresentHlsl(), "VSMain", "vs_5_0", nullptr, vsBlob)) {
        return false;
    }
    if (!ShaderLibrary::CompileShader(ShaderLibrary::GetPresentHlsl(), "PSMain", "ps_5_0", nullptr, psBlob)) {
        return false;
    }

    HRESULT hr = device->CreateVertexShader(
        vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, m_presentVs.put());
    if (FAILED(hr)) {
        LogError("CreateVertexShader(Present) failed: " + FormatHResult(hr));
        return false;
    }

    hr = device->CreatePixelShader(
        psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, m_presentPs.put());
    if (FAILED(hr)) {
        LogError("CreatePixelShader(Present) failed: " + FormatHResult(hr));
        return false;
    }

    return true;
}

void UpscalerPipeline::Shutdown() {
    m_presentVs = nullptr;
    m_presentPs = nullptr;
    m_linearClampSampler = nullptr;
}

bool UpscalerPipeline::RenderFrame(
    ID3D11DeviceContext* context,
    ID3D11ShaderResourceView* captureSrv,
    uint32_t /*srcWidth*/,
    uint32_t /*srcHeight*/,
    ID3D11RenderTargetView* backBufferRtv,
    uint32_t backBufferWidth,
    uint32_t backBufferHeight,
    const ViewportRect& dstViewport,
    const AppConfig& /*config*/,
    FrameTimings& timings) {
    if (!context || !captureSrv || !backBufferRtv || !m_presentVs || !m_presentPs) {
        return false;
    }

    // Clear full backbuffer only when letterboxing/pillarboxing is active.
    if (dstViewport.x != 0 || dstViewport.y != 0 ||
        static_cast<uint32_t>(dstViewport.width) != backBufferWidth ||
        static_cast<uint32_t>(dstViewport.height) != backBufferHeight) {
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

    ID3D11ShaderResourceView* srvs[1] = { captureSrv };
    context->PSSetShaderResources(0, 1, srvs);
    context->PSSetSamplers(0, 1, &m_linearClampSampler);

    context->Draw(3, 0);

    // Unbind SRV so WGC surface texture is never left bound as input.
    ID3D11ShaderResourceView* nullSrvs[1] = { nullptr };
    context->PSSetShaderResources(0, 1, nullSrvs);

    // Stage 1 has no SMAA/EASU/RCAS passes yet.
    timings.smaaMs = 0.0;
    timings.easuMs = 0.0;
    timings.rcasMs = 0.0;
    timings.totalGpuMs = 0.0;
    return true;
}

} // namespace ars1
