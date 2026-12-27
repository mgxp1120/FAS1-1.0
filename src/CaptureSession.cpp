#include "CaptureSession.h"
#include "Common.h"

#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.Metadata.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <algorithm>
#include <dwmapi.h>

namespace ars1 {

namespace {
constexpr int32_t kCaptureBufferCount = 2;
} // namespace

CaptureSession::~CaptureSession() {
    Stop();
}

void CaptureSession::ResetTextureCache() {
    m_cachedSourcePtrs.fill(nullptr);
    for (auto& directSrv : m_cachedDirectSrvs) {
        directSrv = nullptr;
    }
    m_nextDirectSrvSlot = 0;
    m_fallbackCopySrv = nullptr;
    m_fallbackCopyTex = nullptr;
    m_fallbackWidth = 0;
    m_fallbackHeight = 0;
    m_fallbackFormat = DXGI_FORMAT_UNKNOWN;
}

bool CaptureSession::Start(
    HWND targetHwnd,
    ID3D11Device* d3dDevice,
    ID3D11DeviceContext* d3dContext,
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice const& winrtDevice,
    bool captureCursor) {
    Stop();

    if (!targetHwnd || !::IsWindow(targetHwnd) || !d3dDevice || !d3dContext || !winrtDevice) {
        LogError("CaptureSession::Start received invalid arguments.");
        return false;
    }

    if (!winrt::Windows::Graphics::Capture::GraphicsCaptureSession::IsSupported()) {
        LogError("Windows.Graphics.Capture is not supported on this system.");
        return false;
    }

    m_targetHwnd = targetHwnd;
    m_d3dDevice = d3dDevice;
    m_d3dContext = d3dContext;
    m_winrtDevice = winrtDevice;
    m_targetClosed.store(false, std::memory_order_release);

    if (!m_frameEvent) {
        m_frameEvent = ::CreateEventW(nullptr, FALSE, FALSE, nullptr); // auto-reset
        if (!m_frameEvent) {
            LogError("CreateEventW(frameEvent) failed.");
            return false;
        }
    }

    try {
        auto interop = winrt::get_activation_factory<
            winrt::Windows::Graphics::Capture::GraphicsCaptureItem,
            ::IGraphicsCaptureItemInterop>();

        winrt::Windows::Graphics::Capture::GraphicsCaptureItem item{ nullptr };
        const HRESULT hr = interop->CreateForWindow(
            targetHwnd,
            winrt::guid_of<winrt::Windows::Graphics::Capture::IGraphicsCaptureItem>(),
            winrt::put_abi(item));
        if (FAILED(hr) || !item) {
            LogError("IGraphicsCaptureItemInterop::CreateForWindow failed: " + FormatHResult(hr));
            Stop();
            return false;
        }

        m_item = std::move(item);
        m_lastContentSize = m_item.Size();
        if (m_lastContentSize.Width <= 0 || m_lastContentSize.Height <= 0) {
            m_lastContentSize = { 1, 1 };
        }

        m_framePool = winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::CreateFreeThreaded(
            m_winrtDevice,
            winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
            kCaptureBufferCount,
            m_lastContentSize);

        m_closedToken = m_item.Closed([this](auto&&, auto&&) {
            m_targetClosed.store(true, std::memory_order_release);
            if (m_frameEvent) {
                ::SetEvent(m_frameEvent);
            }
        });
        m_hasClosedToken = true;

        m_frameArrivedToken = m_framePool.FrameArrived([this](auto&&, auto&&) {
            const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
            m_lastFrameArrivedNs.store(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
                std::memory_order_relaxed);
            if (m_frameEvent) {
                ::SetEvent(m_frameEvent);
            }
        });
        m_hasFrameArrivedToken = true;

        m_session = m_framePool.CreateCaptureSession(m_item);

        // Cursor alignment: capture cursor inside the frame so it scales 1:1 with the game image.
        if (winrt::Windows::Foundation::Metadata::ApiInformation::IsPropertyPresent(
                L"Windows.Graphics.Capture.GraphicsCaptureSession", L"IsCursorCaptureEnabled")) {
            m_session.IsCursorCaptureEnabled(captureCursor);
        }

        // Disable yellow capture border on Windows 10 21H2+ / Windows 11 when permitted.
#if defined(WDK_NTDDI_VERSION) && defined(NTDDI_WIN10_CO) && (WDK_NTDDI_VERSION >= NTDDI_WIN10_CO)
        if (winrt::Windows::Foundation::Metadata::ApiInformation::IsPropertyPresent(
                L"Windows.Graphics.Capture.GraphicsCaptureSession", L"IsBorderRequired")) {
            if (auto session3 = m_session.try_as<winrt::Windows::Graphics::Capture::IGraphicsCaptureSession3>()) {
                session3.IsBorderRequired(false);
            }
        }
#endif

        const auto startElapsed = std::chrono::steady_clock::now().time_since_epoch();
        m_lastFrameArrivedNs.store(
            std::chrono::duration_cast<std::chrono::nanoseconds>(startElapsed).count(),
            std::memory_order_relaxed);
        m_lastRecoveryNs = 0;
        m_session.StartCapture();
        m_running.store(true, std::memory_order_release);

        LogInfo("Capture started: " + ToUtf8(m_item.DisplayName()) +
                " (" + std::to_string(m_lastContentSize.Width) + "x" +
                std::to_string(m_lastContentSize.Height) + ")");
        return true;
    } catch (const winrt::hresult_error& ex) {
        LogError("WinRT exception in CaptureSession::Start: " +
                 FormatHResult(ex.code().value) + " - " + ToUtf8(ex.message()));
        Stop();
        return false;
    }
}

void CaptureSession::Stop() {
    m_running.store(false, std::memory_order_release);
    m_lastFrameArrivedNs.store(0, std::memory_order_relaxed);
    m_lastRecoveryNs = 0;

    if (m_framePool && m_hasFrameArrivedToken) {
        try {
            m_framePool.FrameArrived(m_frameArrivedToken);
        } catch (...) {
        }
        m_hasFrameArrivedToken = false;
    }

    if (m_item && m_hasClosedToken) {
        try {
            m_item.Closed(m_closedToken);
        } catch (...) {
        }
        m_hasClosedToken = false;
    }

    if (m_session) {
        try {
            m_session.Close();
        } catch (...) {
        }
        m_session = nullptr;
    }

    if (m_framePool) {
        try {
            m_framePool.Close();
        } catch (...) {
        }
        m_framePool = nullptr;
    }

    m_item = nullptr;
    ResetTextureCache();

    if (m_frameEvent) {
        ::CloseHandle(m_frameEvent);
        m_frameEvent = nullptr;
    }

    m_winrtDevice = nullptr;
    m_d3dContext = nullptr;
    m_d3dDevice = nullptr;
    m_targetHwnd = nullptr;
    m_lastContentSize = { 0, 0 };
}

bool CaptureSession::RecoverIfStalled(
    std::chrono::steady_clock::duration silenceLimit) {
    if (!IsRunning() || !m_framePool || !m_winrtDevice ||
        m_lastContentSize.Width <= 0 || m_lastContentSize.Height <= 0) {
        return false;
    }

    const auto timeoutNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(silenceLimit).count();
    if (timeoutNs <= 0) {
        return false;
    }

    constexpr int64_t kMinimumRecoveryCooldownNs = 30'000'000'000ll;
    const int64_t cooldownNs = std::max(timeoutNs, kMinimumRecoveryCooldownNs);
    const auto nowElapsed = std::chrono::steady_clock::now().time_since_epoch();
    const int64_t nowNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(nowElapsed).count();
    const int64_t lastFrameNs =
        m_lastFrameArrivedNs.load(std::memory_order_relaxed);
    if (!IsCaptureFrameStalled(lastFrameNs, nowNs, timeoutNs)) {
        return false;
    }
    if (m_lastRecoveryNs > 0 && nowNs >= m_lastRecoveryNs &&
        nowNs - m_lastRecoveryNs < cooldownNs) {
        return false;
    }

    // Recheck immediately before touching the WinRT frame pool: a new frame
    // may have arrived between the first timestamp read and this recovery.
    const auto recheckElapsed = std::chrono::steady_clock::now().time_since_epoch();
    const int64_t recheckNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(recheckElapsed).count();
    if (!IsCaptureFrameStalled(
            m_lastFrameArrivedNs.load(std::memory_order_relaxed),
            recheckNs,
            timeoutNs)) {
        return false;
    }

    m_lastRecoveryNs = recheckNs;
    try {
        m_framePool.Recreate(
            m_winrtDevice,
            winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
            kCaptureBufferCount,
            m_lastContentSize);
        m_lastFrameArrivedNs.store(recheckNs, std::memory_order_relaxed);
        if (m_frameEvent) {
            ::SetEvent(m_frameEvent);
        }
        LogInfo("WGC capture watchdog recreated the frame pool after a prolonged frame-arrival gap.");
        return true;
    } catch (const winrt::hresult_error& ex) {
        LogError("WGC capture watchdog could not recreate the frame pool: " +
                 FormatHResult(ex.code().value) + " - " + ToUtf8(ex.message()));
        return false;
    }
}

ID3D11ShaderResourceView* CaptureSession::GetOrCreateSrvForTexture(
    ID3D11Texture2D* captureTex,
    uint32_t w,
    uint32_t h,
    uint32_t contentWidth,
    uint32_t contentHeight) {
    if (!captureTex || !m_d3dDevice || !m_d3dContext || w == 0u || h == 0u) {
        return nullptr;
    }

    D3D11_TEXTURE2D_DESC desc{};
    captureTex->GetDesc(&desc);
    if (desc.SampleDesc.Count != 1u ||
        desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM) {
        LogError("CaptureSession received an unsupported WGC texture format or sample count.");
        return nullptr;
    }

    // WGC surfaces may have a backing size that differs from ContentSize. Never
    // copy undefined padding or a clipped region into the reusable destination.
    RECT bounds{}, client{};
    POINT origin{};
    UINT left = 0u, top = 0u;
    if (SUCCEEDED(::DwmGetWindowAttribute(
            m_targetHwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &bounds, sizeof(bounds))) &&
        ::ClientToScreen(m_targetHwnd, &origin) &&
        ::GetClientRect(m_targetHwnd, &client)) {
        left = static_cast<UINT>(std::max<LONG>(origin.x - bounds.left, 0));
        top = static_cast<UINT>(std::max<LONG>(origin.y - bounds.top, 0));
    }

    // Depending on the window/compositor path, ContentSize can already describe
    // the client area. If the DWM-derived offset does not fit, retry at (0,0)
    // rather than silently copying a smaller rectangle and retaining stale pixels.
    if (!IsCaptureCopyRegionValid(contentWidth, contentHeight, left, top, w, h)) {
        if (left == 0u && top == 0u) {
            LogError("CaptureSession copy rectangle exceeds WGC ContentSize.");
            return nullptr;
        }
        left = 0u;
        top = 0u;
        static bool loggedClientOriginFallback = false;
        if (!loggedClientOriginFallback) {
            LogInfo("WGC ContentSize does not include the DWM client offset; using the frame origin for capture copy.");
            loggedClientOriginFallback = true;
        }
    }

    if (!IsCaptureCopyRegionValid(contentWidth, contentHeight, left, top, w, h) ||
        !IsCaptureCopyRegionValid(desc.Width, desc.Height, left, top, w, h)) {
        LogError("CaptureSession rejected a partial or out-of-bounds WGC copy rectangle.");
        return nullptr;
    }

    // Most borderless games already provide a client-sized WGC surface. When
    // the entire frame is needed and the driver marks it shader-readable, keep
    // an SRV to the capture texture itself instead of issuing a GPU copy.
    if ((desc.BindFlags & D3D11_BIND_SHADER_RESOURCE) != 0u &&
        left == 0u && top == 0u && w == contentWidth && h == contentHeight) {
        for (std::size_t i = 0; i < m_cachedSourcePtrs.size(); ++i) {
            if (m_cachedSourcePtrs[i] == captureTex && m_cachedDirectSrvs[i]) {
                return m_cachedDirectSrvs[i].get();
            }
        }

        winrt::com_ptr<ID3D11ShaderResourceView> directSrv;
        const HRESULT directHr = m_d3dDevice->CreateShaderResourceView(
            captureTex, nullptr, directSrv.put());
        if (SUCCEEDED(directHr) && directSrv) {
            const std::size_t slot =
                m_nextDirectSrvSlot++ % m_cachedDirectSrvs.size();
            m_cachedSourcePtrs[slot] = captureTex;
            m_cachedDirectSrvs[slot] = std::move(directSrv);
            static bool loggedDirectCapture = false;
            if (!loggedDirectCapture) {
                LogInfo("CaptureSession is using cached direct WGC shader resources (no per-frame capture copy).");
                loggedDirectCapture = true;
            }
            return m_cachedDirectSrvs[slot].get();
        }
    }

    // The capture texture is not directly shader-readable or needs cropping.
    // Release direct views before using the existing exact-size copy path.
    m_cachedSourcePtrs.fill(nullptr);
    for (auto& directSrv : m_cachedDirectSrvs) {
        directSrv = nullptr;
    }
    m_nextDirectSrvSlot = 0;

    // Fallback GPU-only copy path (no CPU readback, no per-frame allocation).
    if (!m_fallbackCopyTex || !m_fallbackCopySrv ||
        m_fallbackWidth != w || m_fallbackHeight != h || m_fallbackFormat != desc.Format) {
        m_fallbackCopySrv = nullptr;
        m_fallbackCopyTex = nullptr;

        D3D11_TEXTURE2D_DESC copyDesc{};
        copyDesc.Width = w;
        copyDesc.Height = h;
        copyDesc.MipLevels = 1;
        copyDesc.ArraySize = 1;
        copyDesc.Format = desc.Format;
        copyDesc.SampleDesc.Count = 1;
        copyDesc.Usage = D3D11_USAGE_DEFAULT;
        copyDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

        HRESULT hr = m_d3dDevice->CreateTexture2D(&copyDesc, nullptr, m_fallbackCopyTex.put());
        if (FAILED(hr)) {
            LogError("CaptureSession fallback CreateTexture2D failed: " + FormatHResult(hr));
            return nullptr;
        }

        hr = m_d3dDevice->CreateShaderResourceView(
            m_fallbackCopyTex.get(), nullptr, m_fallbackCopySrv.put());
        if (FAILED(hr)) {
            LogError("CaptureSession fallback CreateSRV failed: " + FormatHResult(hr));
            m_fallbackCopyTex = nullptr;
            return nullptr;
        }

        m_fallbackWidth = w;
        m_fallbackHeight = h;
        m_fallbackFormat = desc.Format;
    }

    const D3D11_BOX srcBox{
        left, top, 0u, left + w, top + h, 1u
    };
    m_d3dContext->CopySubresourceRegion(
        m_fallbackCopyTex.get(), 0, 0, 0, 0, captureTex, 0, &srcBox);
    return m_fallbackCopySrv.get();
}

bool CaptureSession::TryAcquireFrame(CapturedFrame& outFrame) {
    outFrame = {};
    if (!m_running.load(std::memory_order_acquire) || !m_framePool) {
        return false;
    }

    try {
        auto frame = m_framePool.TryGetNextFrame();
        if (!frame) {
            return false;
        }

        const auto contentSize = frame.ContentSize();
        if (contentSize.Width <= 0 || contentSize.Height <= 0) {
            frame.Close();
            return false;
        }

        // Handle target window resize by recreating the 1-buffer frame pool and waiting
        // for the next cleanly sized frame.
        if (contentSize.Width != m_lastContentSize.Width ||
            contentSize.Height != m_lastContentSize.Height) {
            m_lastContentSize = contentSize;
            frame.Close();
            ResetTextureCache();
            m_framePool.Recreate(
                m_winrtDevice,
                winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
                kCaptureBufferCount,
                m_lastContentSize);
            LogInfo("Capture resized to " + std::to_string(m_lastContentSize.Width) + "x" +
                    std::to_string(m_lastContentSize.Height));
            return false;
        }

        auto surface = frame.Surface();
        if (!surface) {
            frame.Close();
            return false;
        }

        auto access = surface.as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
        winrt::com_ptr<ID3D11Texture2D> captureTex;
        const HRESULT hr = access->GetInterface(
            winrt::guid_of<ID3D11Texture2D>(), captureTex.put_void());
        if (FAILED(hr) || !captureTex) {
            frame.Close();
            return false;
        }

        RECT client{};
        if (!::GetClientRect(m_targetHwnd, &client) || client.right <= 0 || client.bottom <= 0) {
            frame.Close();
            return false;
        }
        const uint32_t w = static_cast<uint32_t>(std::min<LONG>(client.right, contentSize.Width));
        const uint32_t h = static_cast<uint32_t>(std::min<LONG>(client.bottom, contentSize.Height));
        ID3D11ShaderResourceView* srv = GetOrCreateSrvForTexture(
            captureTex.get(), w, h,
            static_cast<uint32_t>(contentSize.Width),
            static_cast<uint32_t>(contentSize.Height));
        if (!srv) {
            frame.Close();
            return false;
        }

        outFrame.frame = std::move(frame);
        outFrame.srv = srv;
        outFrame.width = w;
        outFrame.height = h;
        return true;
    } catch (const winrt::hresult_error& ex) {
        LogError("WinRT exception in TryAcquireFrame: " +
                 FormatHResult(ex.code().value) + " - " + ToUtf8(ex.message()));
        return false;
    }
}

void CaptureSession::ReleaseFrame(CapturedFrame& frame) {
    if (frame.frame) {
        try {
            frame.frame.Close();
        } catch (...) {
        }
        frame.frame = nullptr;
    }
    frame.srv = nullptr;
    frame.width = 0;
    frame.height = 0;
}

} // namespace ars1
