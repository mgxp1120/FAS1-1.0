#pragma once

#include "Common.h"
#include <d3d11.h>
#include <winrt/base.h>
#include <cstdint>

namespace ars1 {

// Extension point prepared for future upscaling backends (Stage 2: FSR 1 & Bilinear+RCAS;
// future: AI upscaler backend) without changing CaptureSession, OutputWindow, or main loop.
class IUpscalerBackend {
public:
    virtual ~IUpscalerBackend() = default;
    virtual const char* GetName() const = 0;
    virtual bool Initialize(ID3D11Device* device) = 0;
    virtual void Shutdown() = 0;
    virtual bool Process(
        ID3D11DeviceContext* context,
        ID3D11ShaderResourceView* inputSrv,
        uint32_t srcWidth,
        uint32_t srcHeight,
        ID3D11RenderTargetView* targetRtv,
        const ViewportRect& dstViewport,
        const AppConfig& config,
        FrameTimings& timings) = 0;
};

class UpscalerPipeline {
public:
    UpscalerPipeline() = default;
    ~UpscalerPipeline();

    UpscalerPipeline(const UpscalerPipeline&) = delete;
    UpscalerPipeline& operator=(const UpscalerPipeline&) = delete;

    bool Initialize(ID3D11Device* device, ID3D11SamplerState* linearClampSampler);
    void Shutdown();

    bool RenderFrame(
        ID3D11DeviceContext* context,
        ID3D11ShaderResourceView* captureSrv,
        uint32_t srcWidth,
        uint32_t srcHeight,
        ID3D11RenderTargetView* backBufferRtv,
        uint32_t backBufferWidth,
        uint32_t backBufferHeight,
        const ViewportRect& dstViewport,
        const AppConfig& config,
        FrameTimings& timings);

private:
    winrt::com_ptr<ID3D11VertexShader> m_presentVs;
    winrt::com_ptr<ID3D11PixelShader> m_presentPs;
    ID3D11SamplerState* m_linearClampSampler = nullptr;
};

} // namespace ars1
