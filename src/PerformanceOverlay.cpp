#include "PerformanceOverlay.h"

#include "Common.h"

#include <psapi.h>
#include <pdhmsg.h>
#include <algorithm>
#include <cmath>
#include <cwchar>
#include <iterator>
#include <string>
#include <vector>

namespace ars1 {
namespace {
constexpr wchar_t kOverlayClassName[] = L"ARS1_PerformanceOverlayClass";
constexpr COLORREF kColorKey = RGB(255, 0, 255);
constexpr int kOverlayWidth = 480;
constexpr int kRowHeight = 23;
constexpr int kHeaderHeight = 43;
constexpr int kBottomPadding = 12;

uint64_t FileTimeToUint64(const FILETIME& value) noexcept {
    ULARGE_INTEGER result{};
    result.LowPart = value.dwLowDateTime;
    result.HighPart = value.dwHighDateTime;
    return result.QuadPart;
}

std::wstring FormatOneDecimal(double value, const wchar_t* suffix) {
    if (!std::isfinite(value) || value < 0.0) return L"n/d";
    wchar_t text[80]{};
    std::swprintf(text, std::size(text), L"%.1f%ls", value, suffix);
    return text;
}
} // namespace

PerformanceOverlay::~PerformanceOverlay() {
    Destroy();
}

bool PerformanceOverlay::Initialize(
    HINSTANCE instance, const RECT& monitorRect, DWORD targetProcessId,
    uint32_t detailLevel) {
    Destroy();
    if (!instance || detailLevel == 0 || detailLevel > 3) return false;

    m_instance = instance;
    m_monitorRect = monitorRect;
    m_detailLevel = detailLevel;
    m_width = kOverlayWidth;
    m_targetProcessId = targetProcessId;
    m_targetProcess = ::OpenProcess(
        PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, FALSE, targetProcessId);
    if (!m_targetProcess && targetProcessId != 0) {
        // Keep CPU/process-time metrics when a game's memory query is restricted.
        m_targetProcess = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, targetProcessId);
    }

    m_colorKeyBrush = ::CreateSolidBrush(kColorKey);
    m_titleFont = ::CreateFontW(
        -19, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
        DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    m_bodyFont = ::CreateFontW(
        -16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
        DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    if (!m_colorKeyBrush || !m_titleFont || !m_bodyFont) {
        Destroy();
        return false;
    }

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = &PerformanceOverlay::WindowProc;
    wc.hInstance = m_instance;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = m_colorKeyBrush;
    wc.lpszClassName = kOverlayClassName;
    if (!::RegisterClassExW(&wc)) {
        if (::GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
            Destroy();
            return false;
        }
    } else {
        m_classRegistered = true;
    }

    UpdateWindowSize();
    const int x = m_monitorRect.left + 16;
    const int y = m_monitorRect.top + 16;
    const DWORD exStyle = WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT |
        WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
    m_hwnd = ::CreateWindowExW(
        exStyle, kOverlayClassName, L"FAS1 Performance",
        WS_POPUP, x, y, m_width, m_height,
        nullptr, nullptr, m_instance, this);
    if (!m_hwnd) {
        Destroy();
        return false;
    }

    ::SetLayeredWindowAttributes(m_hwnd, kColorKey, 238, LWA_COLORKEY | LWA_ALPHA);
#ifndef WDA_EXCLUDEFROMCAPTURE
#define WDA_EXCLUDEFROMCAPTURE 0x00000011
#endif
    (void)::SetWindowDisplayAffinity(m_hwnd, WDA_EXCLUDEFROMCAPTURE);
    InitializeGpuCounters();
    SampleSystemMetrics();
    return true;
}

LRESULT CALLBACK PerformanceOverlay::WindowProc(
    HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    PerformanceOverlay* self = reinterpret_cast<PerformanceOverlay*>(
        ::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        self = static_cast<PerformanceOverlay*>(create->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    }
    if (self) return self->HandleMessage(hwnd, message, wParam, lParam);
    return ::DefWindowProcW(hwnd, message, wParam, lParam);
}

LRESULT PerformanceOverlay::HandleMessage(
    HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_NCHITTEST:
        return HTTRANSPARENT;
    case WM_MOUSEACTIVATE:
        return MA_NOACTIVATE;
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT:
        Paint(hwnd);
        return 0;
    case WM_NCDESTROY:
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        if (m_hwnd == hwnd) m_hwnd = nullptr;
        return ::DefWindowProcW(hwnd, message, wParam, lParam);
    default:
        return ::DefWindowProcW(hwnd, message, wParam, lParam);
    }
}

void PerformanceOverlay::Paint(HWND hwnd) {
    PAINTSTRUCT ps{};
    HDC dc = ::BeginPaint(hwnd, &ps);
    if (!dc) return;

    RECT client{};
    ::GetClientRect(hwnd, &client);
    ::FillRect(dc, &client, m_colorKeyBrush);

    HPEN borderPen = ::CreatePen(PS_SOLID, 1, RGB(66, 81, 104));
    HBRUSH panelBrush = ::CreateSolidBrush(RGB(17, 23, 34));
    HGDIOBJ oldPen = ::SelectObject(dc, borderPen);
    HGDIOBJ oldBrush = ::SelectObject(dc, panelBrush);
    ::RoundRect(dc, 0, 0, m_width - 1, m_height - 1, 14, 14);
    ::SelectObject(dc, oldBrush);
    ::SelectObject(dc, oldPen);
    ::DeleteObject(panelBrush);
    ::DeleteObject(borderPen);

    ::SetBkMode(dc, TRANSPARENT);
    ::SetTextColor(dc, RGB(141, 184, 255));
    HGDIOBJ oldFont = ::SelectObject(dc, m_titleFont);
    constexpr wchar_t title[] = L"FAS1  |  DESEMPENHO";
    ::TextOutW(dc, 16, 10, title, static_cast<int>(std::size(title) - 1));

    ::SelectObject(dc, m_bodyFont);
    ::SetTextColor(dc, RGB(240, 244, 250));
    const auto lines = BuildLines();
    int y = kHeaderHeight;
    for (const auto& line : lines) {
        ::TextOutW(dc, 16, y, line.c_str(), static_cast<int>(line.size()));
        y += kRowHeight;
    }

    ::SelectObject(dc, oldFont);
    ::EndPaint(hwnd, &ps);
}

void PerformanceOverlay::InitializeGpuCounters() {
    if (PdhOpenQueryW(nullptr, 0, &m_pdhQuery) != ERROR_SUCCESS) {
        m_pdhQuery = nullptr;
        return;
    }

    const std::wstring processTag =
        L"pid_" + std::to_wstring(m_targetProcessId) + L"_";

    const auto addMatchingCounters = [&](const wchar_t* wildcard,
                                         std::vector<PDH_HCOUNTER>& destination,
                                         bool require3D) {
        DWORD requiredChars = 0;
        PDH_STATUS status = PdhExpandWildCardPathW(
            nullptr, wildcard, nullptr, &requiredChars, 0);
        if (status != PDH_MORE_DATA || requiredChars == 0) return;

        std::vector<wchar_t> paths(requiredChars + 2u, L'\0');
        status = PdhExpandWildCardPathW(
            nullptr, wildcard, paths.data(), &requiredChars, 0);
        if (status != ERROR_SUCCESS) return;

        for (const wchar_t* path = paths.data();
             *path; path += std::wcslen(path) + 1u) {
            const std::wstring counterPath(path);
            if (counterPath.find(processTag) == std::wstring::npos) continue;
            if (require3D && counterPath.find(L"_engtype_3D)") == std::wstring::npos) continue;

            PDH_HCOUNTER counter = nullptr;
            if (PdhAddEnglishCounterW(m_pdhQuery, path, 0, &counter) == ERROR_SUCCESS && counter) {
                destination.push_back(counter);
            }
        }
    };

    // GPU Engine reports utilization per process/engine; use the busiest 3D
    // engine belonging to the selected game rather than FAS1's own process.
    addMatchingCounters(
        L"\\GPU Engine(*)\\Utilization Percentage", m_gpu3dCounters, true);

    // GPU Process Memory reports the selected game's dedicated allocation.
    // Sum matching instances because drivers may expose more than one segment.
    addMatchingCounters(
        L"\\GPU Process Memory(*)\\Dedicated Usage", m_vramCounters, false);

    if (m_gpu3dCounters.empty() && m_vramCounters.empty()) {
        PdhCloseQuery(m_pdhQuery);
        m_pdhQuery = nullptr;
        return;
    }
    (void)PdhCollectQueryData(m_pdhQuery); // first sample establishes the baseline
}

void PerformanceOverlay::SampleSystemMetrics() {
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (m_targetProcess && ::GetProcessTimes(m_targetProcess, &creation, &exit, &kernel, &user)) {
        const uint64_t cpuTime = FileTimeToUint64(kernel) + FileTimeToUint64(user);
        const ULONGLONG nowTick = ::GetTickCount64();
        if (m_lastSampleTick != 0 && nowTick > m_lastSampleTick && cpuTime >= m_lastCpu100ns) {
            const double elapsed100ns = static_cast<double>(nowTick - m_lastSampleTick) * 10000.0;
            const DWORD logicalProcessors = std::max<DWORD>(
                ::GetActiveProcessorCount(ALL_PROCESSOR_GROUPS), 1u);
            const double cpuDelta = static_cast<double>(cpuTime - m_lastCpu100ns);
            m_cpuPercent = std::clamp(
                cpuDelta / (elapsed100ns * static_cast<double>(logicalProcessors)) * 100.0,
                0.0, 100.0);
        }
        m_lastCpu100ns = cpuTime;
        m_lastSampleTick = nowTick;
    }

    PROCESS_MEMORY_COUNTERS_EX memory{};
    memory.cb = sizeof(memory);
    if (m_targetProcess && ::GetProcessMemoryInfo(
            m_targetProcess,
            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),
            sizeof(memory))) {
        m_ramMb = static_cast<uint64_t>(memory.WorkingSetSize / (1024ull * 1024ull));
        m_ramValid = true;
    }


    m_gpu3dPercent = -1.0;
    if (m_pdhQuery && PdhCollectQueryData(m_pdhQuery) == ERROR_SUCCESS) {
        double busiestEngine = -1.0;
        for (PDH_HCOUNTER counter : m_gpu3dCounters) {
            PDH_FMT_COUNTERVALUE value{};
            if (PdhGetFormattedCounterValue(
                    counter, PDH_FMT_DOUBLE, nullptr, &value) == ERROR_SUCCESS &&
                (value.CStatus == PDH_CSTATUS_VALID_DATA ||
                 value.CStatus == PDH_CSTATUS_NEW_DATA) &&
                std::isfinite(value.doubleValue)) {
                busiestEngine = std::max(busiestEngine, value.doubleValue);
            }
        }
        if (busiestEngine >= 0.0) m_gpu3dPercent = std::clamp(busiestEngine, 0.0, 100.0);

        uint64_t dedicatedBytes = 0;
        bool hasDedicatedCounter = false;
        for (PDH_HCOUNTER counter : m_vramCounters) {
            PDH_FMT_COUNTERVALUE value{};
            if (PdhGetFormattedCounterValue(
                    counter, PDH_FMT_LARGE, nullptr, &value) == ERROR_SUCCESS &&
                (value.CStatus == PDH_CSTATUS_VALID_DATA ||
                 value.CStatus == PDH_CSTATUS_NEW_DATA) && value.largeValue >= 0) {
                dedicatedBytes += static_cast<uint64_t>(value.largeValue);
                hasDedicatedCounter = true;
            }
        }
        if (hasDedicatedCounter) {
            m_vramUsedMb = dedicatedBytes / (1024ull * 1024ull);
            m_vramValid = true;
        }
    }
}

std::vector<std::wstring> PerformanceOverlay::BuildLines() const {
    std::vector<std::wstring> lines;
    wchar_t text[192]{};

    if (m_stats.outputFps > 0.0) {
        std::swprintf(text, std::size(text), L"Apresentados FAS1: %.1f FPS    Captura WGC: %.1f FPS",
                      m_stats.outputFps, m_stats.captureFps);
    } else {
        std::swprintf(text, std::size(text), L"Apresentados FAS1: -- FPS    Captura WGC: %.1f FPS",
                      m_stats.captureFps);
    }
    lines.emplace_back(text);
    lines.emplace_back(L"FPS interno do jogo: nao medido pelo FAS1");

    if (m_stats.frameTimeMs > 0.0) {
        std::swprintf(text, std::size(text),
                      L"Frame time: %.2f ms medio | P95: %.2f ms | pico: %.2f ms",
                      m_stats.frameTimeMs, m_stats.frameTimeP95Ms, m_stats.frameTimeMaxMs);
    } else {
        std::swprintf(text, std::size(text), L"Frame time: aguardando amostras...");
    }
    lines.emplace_back(text);

    if (m_stats.dynamicResolutionActive) {
        std::swprintf(text, std::size(text),
            L"Resolucao do jogo: %ux%u | meta: %u FPS | escala: %.1f%%",
            m_stats.gameWidth, m_stats.gameHeight, m_stats.dynamicTargetFps,
            static_cast<double>(m_stats.dynamicScalePermille) / 10.0);
        lines.emplace_back(text);
    }

    if (m_detailLevel >= 2) {
        const std::wstring cpu = FormatOneDecimal(m_cpuPercent, L"%");
        const std::wstring gpu = FormatOneDecimal(m_gpu3dPercent, L"%");
        lines.emplace_back(L"CPU do jogo: " + cpu + L"    GPU 3D do jogo: " + gpu);
    }

    if (m_detailLevel >= 3) {
        if (m_ramValid) {
            std::swprintf(text, std::size(text), L"RAM do jogo: %llu MB",
                          static_cast<unsigned long long>(m_ramMb));
        } else {
            std::swprintf(text, std::size(text), L"RAM do jogo: n/d");
        }
        lines.emplace_back(text);

        if (m_vramValid) {
            std::swprintf(text, std::size(text), L"VRAM dedicada do jogo: %llu MB",
                          static_cast<unsigned long long>(m_vramUsedMb));
        } else {
            std::swprintf(text, std::size(text), L"VRAM dedicada do jogo: n/d");
        }
        lines.emplace_back(text);

        if (m_stats.gpuPipelineMs > 0.0) {
            std::swprintf(text, std::size(text), L"Etapas GPU do FAS1: %.2f ms",
                          m_stats.gpuPipelineMs);
        } else {
            std::swprintf(text, std::size(text), L"Etapas GPU do FAS1: -- ms");
        }
        lines.emplace_back(text);

        std::swprintf(text, std::size(text), L"Capturas coalescidas pelo FAS1: %llu",
                      static_cast<unsigned long long>(m_stats.captureQueueDrops));
        lines.emplace_back(text);

        if (m_stats.aiFps > 0.0 || m_stats.aiAgeMs >= 0.0) {
            if (m_stats.aiAgeMs >= 0.0) {
                std::swprintf(text, std::size(text), L"IA: %.2f FPS    idade do resultado: %.0f ms",
                              m_stats.aiFps, m_stats.aiAgeMs);
            } else {
                std::swprintf(text, std::size(text), L"IA: %.2f FPS    nao ativa", m_stats.aiFps);
            }
            lines.emplace_back(text);
        }
    }
    return lines;
}

void PerformanceOverlay::UpdateWindowSize() {
    const auto lines = BuildLines();
    const int desiredHeight = kHeaderHeight +
        static_cast<int>(lines.size()) * kRowHeight + kBottomPadding;
    if (desiredHeight == m_height) return;
    m_height = desiredHeight;
    if (m_hwnd) {
        ::SetWindowPos(m_hwnd, HWND_TOPMOST, m_monitorRect.left + 16,
                       m_monitorRect.top + 16, m_width, m_height,
                       SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_NOMOVE);
    }
}

void PerformanceOverlay::Update(const PerformanceOverlayStats& stats) {
    m_stats = stats;
    SampleSystemMetrics();
    UpdateWindowSize();
    if (m_hwnd) ::InvalidateRect(m_hwnd, nullptr, FALSE);
}

void PerformanceOverlay::Show() {
    if (!m_hwnd || m_visible) return;
    m_visible = true;
    ::SetWindowPos(m_hwnd, HWND_TOPMOST, m_monitorRect.left + 16,
                   m_monitorRect.top + 16, m_width, m_height,
                   SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW);
    ::ShowWindow(m_hwnd, SW_SHOWNOACTIVATE);
    ::InvalidateRect(m_hwnd, nullptr, FALSE);
}

void PerformanceOverlay::Hide() {
    if (!m_hwnd || !m_visible) return;
    m_visible = false;
    ::ShowWindow(m_hwnd, SW_HIDE);
}

void PerformanceOverlay::Destroy() {
    Hide();
    if (m_hwnd) {
        ::DestroyWindow(m_hwnd);
        m_hwnd = nullptr;
    }
    if (m_pdhQuery) {
        PdhCloseQuery(m_pdhQuery);
        m_pdhQuery = nullptr;
    }
    m_gpu3dCounters.clear();
    m_vramCounters.clear();
    if (m_targetProcess) {
        ::CloseHandle(m_targetProcess);
        m_targetProcess = nullptr;
    }
    m_targetProcessId = 0;

    if (m_classRegistered && m_instance) {
        ::UnregisterClassW(kOverlayClassName, m_instance);
        m_classRegistered = false;
    }
    if (m_titleFont) { ::DeleteObject(m_titleFont); m_titleFont = nullptr; }
    if (m_bodyFont) { ::DeleteObject(m_bodyFont); m_bodyFont = nullptr; }
    if (m_colorKeyBrush) { ::DeleteObject(m_colorKeyBrush); m_colorKeyBrush = nullptr; }

    m_instance = nullptr;
    m_monitorRect = {};
    m_detailLevel = 0;
    m_width = kOverlayWidth;
    m_height = 112;
    m_stats = {};
    m_cpuPercent = -1.0;
    m_gpu3dPercent = -1.0;
    m_ramMb = 0;
    m_vramUsedMb = 0;
    m_ramValid = false;
    m_vramValid = false;
    m_lastCpu100ns = 0;
    m_lastSampleTick = 0;
}

} // namespace ars1
