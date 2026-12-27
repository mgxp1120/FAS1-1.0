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
    m_cachedSourcePtr = nullptr;
    m_cachedDirectSrv = nullptr;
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
    m_lastFrameAcquired = std::chrono::steady_clock::now();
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
    m_lastFrameAcquired = {};
}

ID3D11ShaderResourceView* CaptureSession::GetOrCreateSrvForTexture(
    ID3D11Texture2D* captureTex, uint32_t w, uint32_t h) {
    D3D11_TEXTURE2D_DESC desc{};
    captureTex->GetDesc(&desc);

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

    // Copy subresource region matching content size (handles pooled textures larger than content).
    // Recorta barra de titulo e bordas: copia so a area do jogo.
    RECT bounds{}, client{};
    POINT origin{};
    UINT left = 0, top = 0;
    if (SUCCEEDED(::DwmGetWindowAttribute(m_targetHwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &bounds, sizeof(bounds))) &&
        ::ClientToScreen(m_targetHwnd, &origin) && ::GetClientRect(m_targetHwnd, &client)) {
        left = static_cast<UINT>(std::max<LONG>(origin.x - bounds.left, 0));
        top = static_cast<UINT>(std::max<LONG>(origin.y - bounds.top, 0));
    }
    D3D11_BOX srcBox{ left, top, 0, std::min(left + w, desc.Width), std::min(top + h, desc.Height), 1 };
    if (srcBox.right <= left || srcBox.bottom <= top) return nullptr;
    m_d3dContext->CopySubresourceRegion(m_fallbackCopyTex.get(), 0, 0, 0, 0, captureTex, 0, &srcBox);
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
            m_lastFrameAcquired = std::chrono::steady_clock::now();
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
        ID3D11ShaderResourceView* srv = GetOrCreateSrvForTexture(captureTex.get(), w, h);
        if (!srv) {
            frame.Close();
            return false;
        }

        outFrame.frame = std::move(frame);
        outFrame.srv = srv;
        outFrame.width = w;
        outFrame.height = h;
        m_lastFrameAcquired = std::chrono::steady_clock::now();
        return true;
    } catch (const winrt::hresult_error& ex) {
        LogError("WinRT exception in TryAcquireFrame: " +
                 FormatHResult(ex.code().value) + " - " + ToUtf8(ex.message()));
        return false;
    }
}

bool CaptureSession::RecoverIfStalled(std::chrono::milliseconds timeout) {
    if (!m_running.load(std::memory_order_acquire) || !m_framePool ||
        !m_targetHwnd || !::IsWindow(m_targetHwnd) || ::IsIconic(m_targetHwnd)) {
        return false;
    }

    const auto now = std::chrono::steady_clock::now();
    if (m_lastFrameAcquired.time_since_epoch().count() == 0 ||
        now - m_lastFrameAcquired < timeout) {
        return false;
    }

    try {
        // A frame-pool recreation resets queued frames and asks WGC to resume
        // delivery without tearing down the output window or D3D11 device.
        m_framePool.Recreate(
            m_winrtDevice,
            winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
            kCaptureBufferCount,
            m_lastContentSize);
        m_lastFrameAcquired = now; // throttle recovery attempts if the driver remains stalled
        LogInfo("Capture watchdog: no fresh game frame; recreated the Windows Graphics Capture frame pool.");
        return true;
    } catch (const winrt::hresult_error& ex) {
        m_lastFrameAcquired = now;
        LogError("Capture watchdog could not recreate the frame pool: " +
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
