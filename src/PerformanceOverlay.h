#pragma once

#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <winrt/base.h>

#include <cstdint>
#include <string>
#include <vector>

namespace ars1 {

struct PerformanceOverlayStats {
    double outputFps = 0.0;
    double frameTimeMs = 0.0;
    double frameTimeP95Ms = 0.0;
    double frameTimeMaxMs = 0.0;
    double captureFps = 0.0;
    uint64_t captureQueueDrops = 0;
    double aiFps = 0.0;
    double aiAgeMs = -1.0;
    double gpuPipelineMs = 0.0;
    bool dynamicResolutionActive = false;
    uint32_t gameWidth = 0;
    uint32_t gameHeight = 0;
    uint32_t dynamicTargetFps = 0;
    uint32_t dynamicScalePermille = 0;
};

// Lightweight, click-through Win32 overlay. System counters are sampled once
// per second; no GPU readback or per-frame WMI polling is performed.
class PerformanceOverlay {
public:
    PerformanceOverlay() = default;
    ~PerformanceOverlay();

    PerformanceOverlay(const PerformanceOverlay&) = delete;
    PerformanceOverlay& operator=(const PerformanceOverlay&) = delete;

    bool Initialize(HINSTANCE instance, const RECT& monitorRect,
                    DWORD targetProcessId, uint32_t detailLevel);
    void Update(const PerformanceOverlayStats& stats);
    void Show();
    void Hide();
    void Destroy();

private:
    static LRESULT CALLBACK WindowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);
    LRESULT HandleMessage(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);
    void Paint(HWND hwnd);
    void SampleSystemMetrics();
    void InitializeGpuCounters();
    std::vector<std::wstring> BuildLines() const;
    void UpdateWindowSize();

    HWND m_hwnd = nullptr;
    HINSTANCE m_instance = nullptr;
    RECT m_monitorRect{};
    uint32_t m_detailLevel = 0;
    int m_width = 480;
    int m_height = 112;
    bool m_classRegistered = false;
    bool m_visible = false;
    HFONT m_titleFont = nullptr;
    HFONT m_bodyFont = nullptr;
    HBRUSH m_colorKeyBrush = nullptr;

    HANDLE m_targetProcess = nullptr;
    DWORD m_targetProcessId = 0;
    PDH_HQUERY m_pdhQuery = nullptr;
    std::vector<PDH_HCOUNTER> m_gpu3dCounters;
    std::vector<PDH_HCOUNTER> m_vramCounters;

    PerformanceOverlayStats m_stats{};
    double m_cpuPercent = -1.0;
    double m_gpu3dPercent = -1.0;
    uint64_t m_ramMb = 0;
    uint64_t m_vramUsedMb = 0;
    bool m_ramValid = false;
    bool m_vramValid = false;

    uint64_t m_lastCpu100ns = 0;
    ULONGLONG m_lastSampleTick = 0;
};

} // namespace ars1
