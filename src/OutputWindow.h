#pragma once

#include "Common.h"
#include <windows.h>
#include <cstdint>

namespace ars1 {

// Manages the borderless fullscreen click-through output window on the monitor
// hosting the captured game window. Excluded from capture to prevent feedback loops.
class OutputWindow {
public:
    OutputWindow() = default;
    ~OutputWindow();

    OutputWindow(const OutputWindow&) = delete;
    OutputWindow& operator=(const OutputWindow&) = delete;

    bool Create(HINSTANCE instance, HWND targetWindow);
    void Destroy();
    void Show();
    void Hide();

    HWND GetHwnd() const { return m_hwnd; }
    uint32_t GetWidth() const { return m_width; }
    uint32_t GetHeight() const { return m_height; }
    const RECT& GetMonitorRect() const { return m_monitorRect; }

    // Computes destination viewport rect inside the output window (letterbox/pillarbox or stretch).
    ViewportRect ComputeViewportRect(uint32_t srcWidth, uint32_t srcHeight, bool keepAspect) const;

    // Coordinate helpers for cursor alignment between game coordinates and output monitor coordinates.
    static POINT MapCapturePointToOutput(POINT capturePt, uint32_t srcWidth, uint32_t srcHeight, const ViewportRect& dst);
    static POINT MapOutputPointToCapture(POINT outputPt, uint32_t srcWidth, uint32_t srcHeight, const ViewportRect& dst);
    // Returns false for letterbox bars/outside points instead of clamping clicks to an image edge.
    static bool TryMapOutputPointToCapture(POINT outputPt, uint32_t srcWidth, uint32_t srcHeight, const ViewportRect& dst, POINT& capturePt);

private:
    static LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    HWND m_hwnd = nullptr;
    HINSTANCE m_instance = nullptr;
    RECT m_monitorRect{};
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_classRegistered = false;
};

} // namespace ars1
