#pragma once

#include <unknwn.h>
#include <d3d11.h>
#include <winrt/base.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <atomic>
#include <chrono>
#include <cstdint>

namespace ars1 {

constexpr bool IsCaptureFrameStalled(
    int64_t lastFrameNs,
    int64_t nowNs,
    int64_t timeoutNs) noexcept {
    return lastFrameNs > 0 && nowNs >= lastFrameNs && timeoutNs > 0 &&
        nowNs - lastFrameNs >= timeoutNs;
}

// Validate a full-size WGC copy rectangle without unsigned overflow. A
// partial source rectangle would leave the remainder of the destination with
// undefined or previously copied pixels.
constexpr bool IsCaptureCopyRegionValid(
    uint32_t sourceWidth,
    uint32_t sourceHeight,
    uint32_t left,
    uint32_t top,
    uint32_t copyWidth,
    uint32_t copyHeight) noexcept {
    return sourceWidth > 0u && sourceHeight > 0u &&
        copyWidth > 0u && copyHeight > 0u &&
        left <= sourceWidth && top <= sourceHeight &&
        copyWidth <= sourceWidth - left &&
        copyHeight <= sourceHeight - top;
}

struct CapturedFrame {
    // Valid until ReleaseFrame() is called (or object goes out of scope).
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame frame{ nullptr };
    ID3D11ShaderResourceView* srv = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    // Monotonic timestamp taken immediately after WGC frame acquisition.
    // It remains attached to this image through async inference/presentation.
    std::chrono::steady_clock::time_point capturedAt{};

    explicit operator bool() const { return srv != nullptr && width > 0 && height > 0; }
};

class CaptureSession {
public:
    CaptureSession() = default;
    ~CaptureSession();

    CaptureSession(const CaptureSession&) = delete;
    CaptureSession& operator=(const CaptureSession&) = delete;

    bool Start(
        HWND targetHwnd,
        ID3D11Device* d3dDevice,
        ID3D11DeviceContext* d3dContext,
        winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice const& winrtDevice,
        bool captureCursor);

    void Stop();

    // Auto-reset Win32 event signaled by FrameArrived (no D3D work runs on callback thread).
    HANDLE GetFrameEvent() const { return m_frameEvent; }

    // Non-blocking acquire of the next queued WGC frame.
    // The main loop drains this small queue and keeps only the newest capture.
    bool HasImage() const { return m_fallbackCopySrv != nullptr; }
    bool TryAcquireFrame(CapturedFrame& outFrame);
    void ReleaseFrame(CapturedFrame& frame);

    bool RecoverIfStalled(std::chrono::steady_clock::duration silenceLimit);

    bool IsRunning() const { return m_running.load(std::memory_order_acquire); }
    bool IsTargetClosed() const { return m_targetClosed.load(std::memory_order_acquire); }
    HWND GetTargetHwnd() const { return m_targetHwnd; }

private:
    ID3D11ShaderResourceView* GetOrCreateSrvForTexture(
        ID3D11Texture2D* captureTex,
        uint32_t w,
        uint32_t h,
        uint32_t contentWidth,
        uint32_t contentHeight);
    void ResetTextureCache();

    ID3D11Device* m_d3dDevice = nullptr;
    ID3D11DeviceContext* m_d3dContext = nullptr;
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice m_winrtDevice{ nullptr };

    winrt::Windows::Graphics::Capture::GraphicsCaptureItem m_item{ nullptr };
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool m_framePool{ nullptr };
    winrt::Windows::Graphics::Capture::GraphicsCaptureSession m_session{ nullptr };

    winrt::event_token m_frameArrivedToken{};
    winrt::event_token m_closedToken{};
    bool m_hasFrameArrivedToken = false;
    bool m_hasClosedToken = false;

    // GPU-only fallback copy texture (used only if driver omits D3D11_BIND_SHADER_RESOURCE).
    winrt::com_ptr<ID3D11Texture2D> m_fallbackCopyTex;
    winrt::com_ptr<ID3D11ShaderResourceView> m_fallbackCopySrv;
    uint32_t m_fallbackWidth = 0;
    uint32_t m_fallbackHeight = 0;
    DXGI_FORMAT m_fallbackFormat = DXGI_FORMAT_UNKNOWN;

    winrt::Windows::Graphics::SizeInt32 m_lastContentSize{ 0, 0 };
    HWND m_targetHwnd = nullptr;
    HANDLE m_frameEvent = nullptr;

    std::atomic<bool> m_running{ false };
    std::atomic<bool> m_targetClosed{ false };
    std::atomic<int64_t> m_lastFrameArrivedNs{ 0 };
    int64_t m_lastRecoveryNs = 0;
};

} // namespace ars1
