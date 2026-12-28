#include "OutputWindow.h"

#include <algorithm>
#include <cmath>

namespace ars1 {

namespace {
constexpr const wchar_t* kOutputWindowClass = L"ARS1_OutputWindowClass";
} // namespace

OutputWindow::~OutputWindow() {
    Destroy();
}

LRESULT CALLBACK OutputWindow::WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_NCHITTEST:
        // Always click-through so mouse events pass straight to the game window.
        return HTTRANSPARENT;
    case WM_MOUSEACTIVATE:
        return MA_NOACTIVATE;
    case WM_ERASEBKGND:
        return 1;
    case WM_DESTROY:
        return 0;
    default:
        return ::DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

bool OutputWindow::Create(HINSTANCE instance, HWND targetWindow) {
    Destroy();
    m_instance = instance;

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = &OutputWindow::WindowProc;
    wc.hInstance = m_instance;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = static_cast<HBRUSH>(::GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = kOutputWindowClass;

    if (!::RegisterClassExW(&wc)) {
        const DWORD err = ::GetLastError();
        if (err != ERROR_CLASS_ALREADY_EXISTS) {
            LogError("RegisterClassExW(OutputWindow) failed: " + std::to_string(err));
            return false;
        }
    } else {
        m_classRegistered = true;
    }

    // Place output window over the monitor that holds the target game window.
    HMONITOR monitor = ::MonitorFromWindow(
        targetWindow ? targetWindow : ::GetDesktopWindow(),
        MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    if (!::GetMonitorInfoW(monitor, &mi)) {
        LogError("GetMonitorInfoW failed.");
        return false;
    }

    m_monitorRect = mi.rcMonitor;
    m_width = static_cast<uint32_t>(std::max<LONG>(m_monitorRect.right - m_monitorRect.left, 1));
    m_height = static_cast<uint32_t>(std::max<LONG>(m_monitorRect.bottom - m_monitorRect.top, 1));

    // Borderless topmost click-through layered window.
    // Using SetLayeredWindowAttributes(LWA_ALPHA, 255) preserves flip-model swapchain support.
    const DWORD exStyle =
        WS_EX_TOPMOST |
        WS_EX_LAYERED |
        WS_EX_TRANSPARENT |
        WS_EX_TOOLWINDOW |
        WS_EX_NOACTIVATE;
    const DWORD style = WS_POPUP;

    m_hwnd = ::CreateWindowExW(
        exStyle,
        kOutputWindowClass,
        L"ARS1 Output",
        style,
        m_monitorRect.left,
        m_monitorRect.top,
        static_cast<int>(m_width),
        static_cast<int>(m_height),
        nullptr,
        nullptr,
        m_instance,
        this);

    if (!m_hwnd) {
        LogError("CreateWindowExW(OutputWindow) failed: " + std::to_string(::GetLastError()));
        return false;
    }

    ::SetLayeredWindowAttributes(m_hwnd, 0, 255, LWA_ALPHA);

    // Exclude our output window from Windows.Graphics.Capture to prevent infinite feedback loops.
    // WDA_EXCLUDEFROMCAPTURE (0x00000011) requires Windows 10 2004+; fail softly on older builds.
#ifndef WDA_EXCLUDEFROMCAPTURE
#define WDA_EXCLUDEFROMCAPTURE 0x00000011
#endif
    if (!::SetWindowDisplayAffinity(m_hwnd, WDA_EXCLUDEFROMCAPTURE)) {
        LogInfo("Note: SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) unavailable on this OS build.");
    }

    return true;
}

void OutputWindow::Show() {
    if (m_hwnd) {
        ::ShowWindow(m_hwnd, SW_SHOWNOACTIVATE);
        ::SetWindowPos(
            m_hwnd,
            HWND_TOPMOST,
            m_monitorRect.left,
            m_monitorRect.top,
            static_cast<int>(m_width),
            static_cast<int>(m_height),
            SWP_NOACTIVATE | SWP_SHOWWINDOW);
    }
}

void OutputWindow::Hide() {
    if (m_hwnd) {
        ::ShowWindow(m_hwnd, SW_HIDE);
    }
}

void OutputWindow::Destroy() {
    if (m_hwnd) {
        ::DestroyWindow(m_hwnd);
        m_hwnd = nullptr;
    }
    if (m_classRegistered && m_instance) {
        ::UnregisterClassW(kOutputWindowClass, m_instance);
        m_classRegistered = false;
    }
    m_width = 0;
    m_height = 0;
    m_monitorRect = {};
}

ViewportRect OutputWindow::ComputeViewportRect(uint32_t srcWidth, uint32_t srcHeight, bool keepAspect) const {
    ViewportRect rect{};
    if (m_width == 0 || m_height == 0) {
        return rect;
    }
    if (!keepAspect || srcWidth == 0 || srcHeight == 0) {
        rect.x = 0;
        rect.y = 0;
        rect.width = static_cast<int>(m_width);
        rect.height = static_cast<int>(m_height);
        return rect;
    }

    const double srcAspect = static_cast<double>(srcWidth) / static_cast<double>(srcHeight);
    const double dstAspect = static_cast<double>(m_width) / static_cast<double>(m_height);

    if (srcAspect > dstAspect) {
        rect.width = static_cast<int>(m_width);
        rect.height = std::max(1, static_cast<int>(std::lround(static_cast<double>(m_width) / srcAspect)));
        rect.x = 0;
        rect.y = (static_cast<int>(m_height) - rect.height) / 2;
    } else {
        rect.height = static_cast<int>(m_height);
        rect.width = std::max(1, static_cast<int>(std::lround(static_cast<double>(m_height) * srcAspect)));
        rect.x = (static_cast<int>(m_width) - rect.width) / 2;
        rect.y = 0;
    }
    return rect;
}

POINT OutputWindow::MapCapturePointToOutput(
    POINT capturePt,
    uint32_t srcWidth,
    uint32_t srcHeight,
    const ViewportRect& dst) {
    POINT out{ dst.x, dst.y };
    if (srcWidth == 0 || srcHeight == 0 || dst.width <= 0 || dst.height <= 0) {
        return out;
    }

    // Map pixel centers/endpoints, not the exclusive width/height boundary.
    const double srcMaxX = static_cast<double>(srcWidth - 1u);
    const double srcMaxY = static_cast<double>(srcHeight - 1u);
    const double dstMaxX = static_cast<double>(std::max(dst.width - 1, 0));
    const double dstMaxY = static_cast<double>(std::max(dst.height - 1, 0));
    const double x = std::clamp(static_cast<double>(capturePt.x), 0.0, srcMaxX);
    const double y = std::clamp(static_cast<double>(capturePt.y), 0.0, srcMaxY);

    out.x = dst.x + static_cast<LONG>(std::lround(srcMaxX > 0.0 ? (x / srcMaxX) * dstMaxX : 0.0));
    out.y = dst.y + static_cast<LONG>(std::lround(srcMaxY > 0.0 ? (y / srcMaxY) * dstMaxY : 0.0));
    return out;
}

POINT OutputWindow::MapOutputPointToCapture(
    POINT outputPt,
    uint32_t srcWidth,
    uint32_t srcHeight,
    const ViewportRect& dst) {
    POINT out{ 0, 0 };
    (void)TryMapOutputPointToCapture(outputPt, srcWidth, srcHeight, dst, out);
    return out;
}

bool OutputWindow::TryMapOutputPointToCapture(
    POINT outputPt,
    uint32_t srcWidth,
    uint32_t srcHeight,
    const ViewportRect& dst,
    POINT& capturePt) {
    capturePt = {};
    if (srcWidth == 0 || srcHeight == 0 || dst.width <= 0 || dst.height <= 0) {
        return false;
    }

    const int relX = outputPt.x - dst.x;
    const int relY = outputPt.y - dst.y;
    // The destination rectangle is half-open: [x, x + width), [y, y + height).
    // Reject letterbox/pillarbox areas so callers never redirect a click to an edge pixel.
    if (relX < 0 || relY < 0 || relX >= dst.width || relY >= dst.height) {
        return false;
    }

    const double dstMaxX = static_cast<double>(std::max(dst.width - 1, 0));
    const double dstMaxY = static_cast<double>(std::max(dst.height - 1, 0));
    const double srcMaxX = static_cast<double>(srcWidth - 1u);
    const double srcMaxY = static_cast<double>(srcHeight - 1u);

    capturePt.x = static_cast<LONG>(std::lround(
        dstMaxX > 0.0 ? (static_cast<double>(relX) / dstMaxX) * srcMaxX : 0.0));
    capturePt.y = static_cast<LONG>(std::lround(
        dstMaxY > 0.0 ? (static_cast<double>(relY) / dstMaxY) * srcMaxY : 0.0));
    return true;
}

} // namespace ars1
