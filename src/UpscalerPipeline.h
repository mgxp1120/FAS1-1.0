#pragma once

#include "Common.h"
#include "GpuTimer.h"
#include "RlfnRuntime.h"
#include <d3d11.h>
#include <d3d11_4.h>
#include <winrt/base.h>
#include <cstdint>
#include <array>
#include <chrono>
#include <string>
#include <vector>

namespace ars1 {

struct RlfnInputDimensions {
    uint32_t width = 0;
    uint32_t height = 0;
};

// Computes even, bounded model input dimensions from the final presentation
// size, model scale and input-quality ratio (1000 = 100%, 1500 = 150%).
RlfnInputDimensions ComputeRlfnInputDimensions(
    uint32_t targetWidth,
    uint32_t targetHeight,
    uint32_t modelScale,
    uint32_t scalePermille) noexcept;

// Caps the selected model-input profile to the actual capture dimensions.
// This avoids spending DirectML work upscaling a smaller source before inference.
uint32_t ComputeRlfnSourceMatchedScalePermille(
    uint32_t sourceWidth,
    uint32_t sourceHeight,
    uint32_t targetWidth,
    uint32_t targetHeight,
    uint32_t modelScale,
    uint32_t requestedScalePermille) noexcept;

// Extension point prepared for future upscaling backends (Stage 2: FSR 1 & Bilinear+RCAS;
// future: AI upscaler backend) without changing CaptureSession, OutputWindow, or main loop.
class IUpscalerBackend {
public:
    virtual ~IUpscalerBackend() = default;
    virtual const char* GetName() const = 0;
    virtual bool Initialize(ID3D11Device* device, ID3D11SamplerState* linearClampSampler) = 0;
    virtual void Shutdown() = 0;
    virtual bool Process(
        ID3D11DeviceContext* context,
        ID3D11ShaderResourceView* inputSrv,
        uint32_t srcWidth,
        uint32_t srcHeight,
        ID3D11UnorderedAccessView* intermediateUav,
        ID3D11ShaderResourceView* intermediateSrv,
        ID3D11UnorderedAccessView* outputUav,
        uint32_t dstWidth,
        uint32_t dstHeight,
        const AppConfig& config,
        GpuTimer& timer) = 0;
};

class UpscalerPipeline {
public:
    static bool IsSourceFrameFresh(
        std::chrono::steady_clock::time_point capturedAt,
        std::chrono::steady_clock::time_point now,
        std::chrono::milliseconds maxAge) noexcept;

    UpscalerPipeline() = default;
    ~UpscalerPipeline();

    UpscalerPipeline(const UpscalerPipeline&) = delete;
    UpscalerPipeline& operator=(const UpscalerPipeline&) = delete;

    bool Initialize(ID3D11Device* device, ID3D11SamplerState* linearClampSampler);
    bool InitializeRlfn(
        const std::wstring& modelPath,
        RlfnExecutionProvider provider,
        std::chrono::milliseconds maxSourceFrameAge = std::chrono::milliseconds(2500));
    double GetRlfnOutputAgeMs() const noexcept;
    bool IsGpuResidentRlfnActive() const noexcept;
    // Call once for every new captured frame. AI output is only presented when
    // it was computed from the latest one, so an old image is never shown.
    void NotifyNewSourceFrame(
        std::chrono::steady_clock::time_point capturedAt = std::chrono::steady_clock::now()) noexcept;
    // True when RenderFrame must run again to advance the AI work on a still image.
    bool NeedsRlfnPump() const;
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
    bool EnsureWorkingTextures(uint32_t width, uint32_t height);
    bool EnsureConstantBuffers();
    bool RunFsrEasuPass(
        ID3D11DeviceContext* context,
        ID3D11ShaderResourceView* inputSrv,
        uint32_t srcWidth,
        uint32_t srcHeight,
        ID3D11UnorderedAccessView* outputUav,
        uint32_t dstWidth,
        uint32_t dstHeight);
    bool RunBilinearPass(
        ID3D11DeviceContext* context,
        ID3D11ShaderResourceView* inputSrv,
        ID3D11UnorderedAccessView* outputUav,
        uint32_t dstWidth,
        uint32_t dstHeight);
    bool TryRunRlfnGpuInference(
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
        std::string& error);
    bool RunRlfnInference(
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
        std::string& error);
    bool UpdateRcasConstants(
        ID3D11DeviceContext* context,
        uint32_t dstWidth,
        uint32_t dstHeight,
        float sharpnessStops,
        uint32_t viewportX,
        uint32_t viewportY);
    bool RunRcasPass(
        ID3D11DeviceContext* context,
        ID3D11ShaderResourceView* inputSrv,
        ID3D11UnorderedAccessView* outputUav,
        uint32_t dstWidth,
        uint32_t dstHeight,
        float sharpnessStops);

    ID3D11Device* m_device = nullptr;
    ID3D11SamplerState* m_linearClampSampler = nullptr;

    // Present pass
    winrt::com_ptr<ID3D11VertexShader> m_presentVs;
    winrt::com_ptr<ID3D11PixelShader> m_presentPs;
    winrt::com_ptr<ID3D11PixelShader> m_presentRcasPs;

    // Compute passes (cs_5_0, no FP16)
    winrt::com_ptr<ID3D11ComputeShader> m_easuCs;
    winrt::com_ptr<ID3D11ComputeShader> m_rcasCs;
    winrt::com_ptr<ID3D11ComputeShader> m_bilinearCs;

    // Dynamic constant buffers
    winrt::com_ptr<ID3D11Buffer> m_easuCb;
    winrt::com_ptr<ID3D11Buffer> m_rcasCb;
    winrt::com_ptr<ID3D11Buffer> m_bilinearCb;

    // Reusable intermediate & output textures (recreated only on output resize)
    winrt::com_ptr<ID3D11Texture2D> m_intermediateTex;
    winrt::com_ptr<ID3D11ShaderResourceView> m_intermediateSrv;
    winrt::com_ptr<ID3D11UnorderedAccessView> m_intermediateUav;

    winrt::com_ptr<ID3D11Texture2D> m_outputTex;
    winrt::com_ptr<ID3D11ShaderResourceView> m_outputSrv;
    winrt::com_ptr<ID3D11UnorderedAccessView> m_outputUav;

    uint32_t m_workingWidth = 0;
    uint32_t m_workingHeight = 0;

    struct RlfnReadbackSlot {
        winrt::com_ptr<ID3D11Texture2D> stagingTexture;
        winrt::com_ptr<ID3D11Query> completionQuery;
        bool pending = false;
        uint64_t sequence = 0;
        uint64_t sourceSequence = 0;
        std::chrono::steady_clock::time_point capturedAt{};
    };

    // RLFN uses a small asynchronous readback ring. Event queries prevent the
    // render thread from blocking on Map while the GPU is still producing data.
    RlfnRuntime m_rlfnRuntime;
    RlfnWorker m_rlfnWorker;
    winrt::com_ptr<ID3D11Texture2D> m_rlfnInputTex;
    winrt::com_ptr<ID3D11ShaderResourceView> m_rlfnInputSrv;
    winrt::com_ptr<ID3D11UnorderedAccessView> m_rlfnInputUav;
    std::array<RlfnReadbackSlot, 2> m_rlfnReadbackSlots;
    uint64_t m_rlfnReadbackSequence = 0;

    // Shared D3D11/D3D12 fence timeline: producer, DirectML completion,
    // then D3D11-consumed release. The next producer value follows release.
    winrt::com_ptr<ID3D11Fence> m_rlfnInteropFence11;
    winrt::com_ptr<ID3D11DeviceContext4> m_rlfnInteropContext4;
    uint64_t m_rlfnNextInteropFenceValue = 1;
    uint64_t m_rlfnOutputCompletionFenceValue = 0;
    bool m_rlfnGpuOutputNeedsRelease = false;
    bool m_rlfnGpuInteropUnavailable = false;

    // Inference only starts after the image stays unchanged this long, so it
    // never competes with the game for the GPU while the picture is moving.
    static constexpr std::chrono::milliseconds kRlfnStillDelay{ 250 };
    bool IsSourceStill() const noexcept;
    uint64_t m_sourceSequence = 0;
    std::chrono::steady_clock::time_point m_sourceChangedAt{};
    std::chrono::steady_clock::time_point m_sourceCapturedAt{};
    uint64_t m_rlfnQueuedSource = UINT64_MAX;
    uint64_t m_rlfnInflightSource = 0;
    uint64_t m_rlfnOutputSource = 0;
    winrt::com_ptr<ID3D11Texture2D> m_rlfnOutputTex;
    winrt::com_ptr<ID3D11ShaderResourceView> m_rlfnOutputSrv;
    uint32_t m_rlfnInputWidth = 0;
    uint32_t m_rlfnInputHeight = 0;
    uint32_t m_rlfnOutputWidth = 0;
    uint32_t m_rlfnOutputHeight = 0;
    bool m_hasRlfnOutput = false;
    std::chrono::steady_clock::time_point m_rlfnOutputTimestamp{};
    std::chrono::milliseconds m_rlfnMaxSourceFrameAge{ 2500 };
    uint32_t m_rlfnConsecutiveFailures = 0;
    bool m_rlfnDisabledForSession = false;
    std::vector<float> m_rlfnInput;
    std::vector<uint8_t> m_rlfnRgba;

    // GPU timestamp timer (non-blocking 3-frame ring)
    GpuTimer m_gpuTimer;

    // Cached parameters to avoid unnecessary CB updates
    uint32_t m_lastEasuSrcW = 0;
    uint32_t m_lastEasuSrcH = 0;
    uint32_t m_lastEasuDstW = 0;
    uint32_t m_lastEasuDstH = 0;
    uint32_t m_lastBilinearW = 0;
    uint32_t m_lastBilinearH = 0;
    uint32_t m_lastRcasW = 0;
    uint32_t m_lastRcasH = 0;
    uint32_t m_lastRcasViewportX = UINT32_MAX;
    uint32_t m_lastRcasViewportY = UINT32_MAX;
    float m_lastRcasSharpness = -1.0f;
};

} // namespace ars1
