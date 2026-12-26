#include "Common.h"
#include "WindowEnumerator.h"
#include "D3D11Context.h"
#include "OutputWindow.h"
#include "CaptureSession.h"
#include "ShaderLibrary.h"
#include "UpscalerPipeline.h"

#include <winrt/base.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <memory>

namespace {

std::atomic<bool> g_stopRequested{ false };
HANDLE g_externalStopEvent = nullptr;

BOOL WINAPI ConsoleCtrlHandler(DWORD ctrlType) {
    if (ctrlType == CTRL_C_EVENT || ctrlType == CTRL_BREAK_EVENT || ctrlType == CTRL_CLOSE_EVENT) {
        g_stopRequested.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}

void PrintUsage() {
    std::cout
        << "ARS1 — AI Resolution 1 (Stage 2: Capture + FSR 1 / Bilinear+RCAS)\n"
        << "Usage:\n"
        << "  ARS1.exe --selftest                  Compile and verify all embedded shaders\n"
        << "  ARS1.exe --list-windows              List capturable windows\n"
        << "  ARS1.exe --window <index|text>       Capture window by index or title substring\n"
        << "  ARS1.exe --mode quality|performance  quality = FSR 1 (default), performance = Bilinear+RCAS\n"
        << "  ARS1.exe --sharpness <0.0..2.0>      RCAS sharpness in stops (0.0 = max, default 0.25)\n"
        << "  ARS1.exe --keep-aspect               Keep aspect ratio (black bars) instead of filling screen\n"
        << "  ARS1.exe --vsync                     Enable VSync presentation\n"
        << "  ARS1.exe --capture-cursor            Embed and scale the cursor with the captured image (may look offset)\n"
        << "  ARS1.exe --no-cursor                 Keep the native desktop cursor (default)\n"
        << "  ARS1.exe --stop-event <name>         Named event used by the FAS1 launcher\n"
        << "Hotkeys while running:\n"
        << "  Ctrl+Shift+S                         Stop upscaling and exit\n"
        << "  Ctrl+Shift+O                         Toggle overlay flag (UI arrives in Stage 4)\n";
}

void PrintWindowList(const std::vector<ars1::WindowInfo>& windows) {
    if (windows.empty()) {
        std::cout << "No capturable windows found.\n";
        return;
    }
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const auto& w = windows[i];
        std::cout << "[" << i << "] "
                  << ars1::ToUtf8(w.title)
                  << " (" << ars1::ToUtf8(w.processName)
                  << ", " << w.clientWidth << "x" << w.clientHeight
                  << ", PID " << w.pid << ")\n";
    }
}

bool SelectWindowInteractive(const std::vector<ars1::WindowInfo>& windows, std::size_t& outIndex) {
    if (windows.empty()) {
        return false;
    }
    PrintWindowList(windows);
    std::cout << "Select window index (or empty to cancel): " << std::flush;

    std::string line;
    if (!std::getline(std::cin, line) || line.empty()) {
        return false;
    }

    char* endPtr = nullptr;
    const unsigned long idx = std::strtoul(line.c_str(), &endPtr, 10);
    if (endPtr == line.c_str() || idx >= windows.size()) {
        ars1::LogError("Invalid window index.");
        return false;
    }
    outIndex = static_cast<std::size_t>(idx);
    return true;
}

bool FindWindowByArg(
    const std::vector<ars1::WindowInfo>& windows,
    const std::string& arg,
    std::size_t& outIndex) {
    char* endPtr = nullptr;
    const unsigned long idx = std::strtoul(arg.c_str(), &endPtr, 10);
    if (endPtr && *endPtr == '\0' && idx < windows.size()) {
        outIndex = static_cast<std::size_t>(idx);
        return true;
    }

    const std::wstring needle = ars1::ToWide(arg);
    for (std::size_t i = 0; i < windows.size(); ++i) {
        if (ars1::EqualsOrContainsCaseInsensitive(windows[i].title, needle) ||
            ars1::EqualsOrContainsCaseInsensitive(windows[i].processName, needle)) {
            outIndex = i;
            return true;
        }
    }
    return false;
}

// Temporarily convert a normal windowed game into a borderless window that
// exactly covers its monitor. This keeps the game's client coordinates aligned
// with the fullscreen upscaler output and native desktop cursor.
class BorderlessWindowGuard {
public:
    ~BorderlessWindowGuard() { Restore(); }
    BorderlessWindowGuard() = default;
    BorderlessWindowGuard(const BorderlessWindowGuard&) = delete;
    BorderlessWindowGuard& operator=(const BorderlessWindowGuard&) = delete;

    bool Apply(HWND hwnd) {
        if (!hwnd || !::IsWindow(hwnd) || m_applied) return false;
        m_hwnd = hwnd;
        ::SetLastError(ERROR_SUCCESS);
        m_originalStyle = ::GetWindowLongPtrW(hwnd, GWL_STYLE);
        DWORD err = ::GetLastError();
        if (err != ERROR_SUCCESS) { ars1::LogError("GetWindowLongPtrW(style) failed: " + std::to_string(err)); m_hwnd = nullptr; return false; }
        ::SetLastError(ERROR_SUCCESS);
        m_originalExStyle = ::GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        err = ::GetLastError();
        if (err != ERROR_SUCCESS) { ars1::LogError("GetWindowLongPtrW(exstyle) failed: " + std::to_string(err)); m_hwnd = nullptr; return false; }
        if (!::GetWindowRect(hwnd, &m_originalRect)) {
            ars1::LogError("GetWindowRect(game) failed: " + std::to_string(::GetLastError()));
            m_hwnd = nullptr; return false;
        }

        const HMONITOR monitor = ::MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        MONITORINFO mi{}; mi.cbSize = sizeof(mi);
        if (!::GetMonitorInfoW(monitor, &mi)) {
            ars1::LogError("GetMonitorInfoW(game monitor) failed: " + std::to_string(::GetLastError()));
            m_hwnd = nullptr; return false;
        }

        const LONG_PTR borderlessStyle =
            (m_originalStyle & ~(WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX |
                                 WS_MAXIMIZEBOX | WS_SYSMENU)) | WS_POPUP;
        ::SetLastError(ERROR_SUCCESS);
        ::SetWindowLongPtrW(hwnd, GWL_STYLE, borderlessStyle);
        err = ::GetLastError();
        if (err != ERROR_SUCCESS) {
            ars1::LogError("Could not set borderless game window style: " + std::to_string(err));
            m_hwnd = nullptr; return false;
        }

        if (!::SetWindowPos(hwnd, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top,
                mi.rcMonitor.right - mi.rcMonitor.left,
                mi.rcMonitor.bottom - mi.rcMonitor.top,
                SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
            ars1::LogError("SetWindowPos(borderless game) failed: " + std::to_string(::GetLastError()));
            ::SetWindowLongPtrW(hwnd, GWL_STYLE, m_originalStyle);
            ::SetWindowLongPtrW(hwnd, GWL_EXSTYLE, m_originalExStyle);
            ::SetWindowPos(hwnd, nullptr, m_originalRect.left, m_originalRect.top,
                m_originalRect.right - m_originalRect.left,
                m_originalRect.bottom - m_originalRect.top,
                SWP_FRAMECHANGED | SWP_NOZORDER | SWP_NOACTIVATE);
            m_hwnd = nullptr; return false;
        }
        m_applied = true;
        ars1::LogInfo("Game window temporarily changed to borderless monitor-sized mode.");
        return true;
    }

    void Restore() {
        if (!m_applied || !m_hwnd || !::IsWindow(m_hwnd)) {
            m_applied = false; m_hwnd = nullptr; return;
        }
        ::SetWindowLongPtrW(m_hwnd, GWL_STYLE, m_originalStyle);
        ::SetWindowLongPtrW(m_hwnd, GWL_EXSTYLE, m_originalExStyle);
        if (!::SetWindowPos(m_hwnd, nullptr, m_originalRect.left, m_originalRect.top,
                m_originalRect.right - m_originalRect.left,
                m_originalRect.bottom - m_originalRect.top,
                SWP_FRAMECHANGED | SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
            ars1::LogError("Warning: failed to restore original game window bounds: " +
                           std::to_string(::GetLastError()));
        } else {
            ars1::LogInfo("Original game window settings restored.");
        }
        m_applied = false; m_hwnd = nullptr;
    }

private:
    HWND m_hwnd = nullptr;
    LONG_PTR m_originalStyle = 0;
    LONG_PTR m_originalExStyle = 0;
    RECT m_originalRect{};
    bool m_applied = false;
};

void EnableDpiAwareness() {
    using SetDpiCtxFn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    HMODULE user32 = ::GetModuleHandleW(L"user32.dll");
    if (user32) {
        auto fn = reinterpret_cast<SetDpiCtxFn>(
            ::GetProcAddress(user32, "SetProcessDpiAwarenessContext"));
        if (fn) {
            fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    EnableDpiAwareness();
    ::SetConsoleCtrlHandler(&ConsoleCtrlHandler, TRUE);

    try {
        winrt::init_apartment(winrt::apartment_type::single_threaded);
    } catch (const winrt::hresult_error& ex) {
        ars1::LogError("winrt::init_apartment failed: " + ars1::FormatHResult(ex.code().value));
        return 1;
    }

    bool selfTest = false;
    bool listWindowsOnly = false;
    bool hasWindowArg = false;
    std::string windowArg;
    std::string stopEventName;
    ars1::AppConfig config;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--selftest") == 0) {
            selfTest = true;
        } else if (std::strcmp(arg, "--list-windows") == 0) {
            listWindowsOnly = true;
        } else if (std::strcmp(arg, "--keep-aspect") == 0) {
            config.keepAspectRatio = true;
        } else if (std::strcmp(arg, "--stretch") == 0) {
            config.keepAspectRatio = false;
        } else if (std::strcmp(arg, "--vsync") == 0) {
            config.useVSync = true;
        } else if (std::strcmp(arg, "--capture-cursor") == 0) {
            config.captureCursor = true;
        } else if (std::strcmp(arg, "--no-cursor") == 0) {
            config.captureCursor = false;
        } else if (std::strcmp(arg, "--mode") == 0 && i + 1 < argc) {
            const char* modeStr = argv[++i];
            if (::_stricmp(modeStr, "quality") == 0 || ::_stricmp(modeStr, "fsr1") == 0) {
                config.mode = ars1::UpscaleMode::Quality;
            } else if (::_stricmp(modeStr, "performance") == 0 || ::_stricmp(modeStr, "bilinear") == 0) {
                config.mode = ars1::UpscaleMode::Performance;
            } else {
                ars1::LogError(std::string("Unknown --mode value: ") + modeStr);
                PrintUsage();
                return 1;
            }
        } else if (std::strcmp(arg, "--sharpness") == 0 && i + 1 < argc) {
            char* endPtr = nullptr;
            const float val = std::strtof(argv[++i], &endPtr);
            if (!endPtr || *endPtr != '\0') {
                ars1::LogError("Invalid --sharpness value (expected float 0.0..2.0).");
                return 1;
            }
            config.sharpnessStops = std::clamp(val, 0.0f, 2.0f);
        } else if (std::strcmp(arg, "--window") == 0 && i + 1 < argc) {
            hasWindowArg = true;
            windowArg = argv[++i];
        } else if (std::strcmp(arg, "--stop-event") == 0 && i + 1 < argc) {
            stopEventName = argv[++i];
        } else if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            PrintUsage();
            return 0;
        } else {
            ars1::LogError(std::string("Unknown argument: ") + arg);
            PrintUsage();
            return 1;
        }
    }

    if (selfTest) {
        const bool passed = ars1::ShaderLibrary::RunSelfTest();
        return passed ? 0 : 1;
    }

    const auto windows = ars1::WindowEnumerator::Enumerate();
    if (listWindowsOnly) {
        PrintWindowList(windows);
        return 0;
    }

    std::size_t selectedIndex = 0;
    if (hasWindowArg) {
        if (!FindWindowByArg(windows, windowArg, selectedIndex)) {
            ars1::LogError("No matching window found for: " + windowArg);
            PrintWindowList(windows);
            return 1;
        }
    } else {
        if (!SelectWindowInteractive(windows, selectedIndex)) {
            return 0;
        }
    }

    if (!stopEventName.empty()) {
        const std::wstring wideName = ars1::ToWide(stopEventName);
        g_externalStopEvent = ::OpenEventW(SYNCHRONIZE, FALSE, wideName.c_str());
        if (!g_externalStopEvent) {
            ars1::LogError("Could not open launcher stop event: " + std::to_string(::GetLastError()));
            return 1;
        }
    }

    const ars1::WindowInfo target = windows[selectedIndex];
    ars1::LogInfo("Target: " + ars1::ToUtf8(target.title) +
                  " [" + std::to_string(target.clientWidth) + "x" +
                  std::to_string(target.clientHeight) + "]");

    // Remove window chrome and match the game client area to the monitor before capture.
    // This aligns native pointer coordinates with the fullscreen upscaler output.
    BorderlessWindowGuard gameWindowMode;
    if (!gameWindowMode.Apply(target.hwnd)) {
        ars1::LogError("Could not switch the selected game window to temporary borderless mode.");
        return 1;
    }

    ars1::OutputWindow outputWindow;
    if (!outputWindow.Create(::GetModuleHandleW(nullptr), target.hwnd)) {
        return 1;
    }

    ars1::D3D11Context d3d;
    if (!d3d.Initialize(outputWindow.GetHwnd(), outputWindow.GetWidth(), outputWindow.GetHeight())) {
        return 1;
    }

    ars1::UpscalerPipeline pipeline;
    if (!pipeline.Initialize(d3d.GetDevice(), d3d.GetLinearClampSampler())) {
        return 1;
    }

    ars1::CaptureSession capture;
    if (!capture.Start(
            target.hwnd,
            d3d.GetDevice(),
            d3d.GetContext(),
            d3d.GetWinRTDevice(),
            config.captureCursor)) {
        return 1;
    }

    const bool stopHotkeyOk = ::RegisterHotKey(
        nullptr, ars1::kHotkeyStopId, ars1::kHotkeyStopMods, ars1::kHotkeyStopKey) != FALSE;
    const bool overlayHotkeyOk = ::RegisterHotKey(
        nullptr, ars1::kHotkeyOverlayId, ars1::kHotkeyOverlayMods, ars1::kHotkeyOverlayKey) != FALSE;

    if (!stopHotkeyOk) {
        ars1::LogInfo("Warning: Could not register hotkey Ctrl+Shift+S (already in use). Use Ctrl+C.");
    }
    if (!overlayHotkeyOk) {
        ars1::LogInfo("Warning: Could not register hotkey Ctrl+Shift+O (already in use).");
    }

    outputWindow.Show();
    ars1::LogInfo(
        std::string("Running fullscreen (") +
        std::to_string(outputWindow.GetWidth()) + "x" +
        std::to_string(outputWindow.GetHeight()) +
        ", mode=" + (config.mode == ars1::UpscaleMode::Quality ? "Quality (FSR 1)" : "Performance (Bilinear+RCAS)") +
        ", aspect=" + (config.keepAspectRatio ? "keep" : "fill") +
        ", sharpness=" + std::to_string(config.sharpnessStops) +
        ", cursor=" + (config.captureCursor ? "embedded" : "native") +
        ", tearing=" + (d3d.IsTearingSupported() ? "yes" : "no") +
        ").");
    ars1::LogInfo(">>> Press Ctrl+Shift+S at any time to STOP upscaling and exit. <<<");

    HANDLE waitHandles[1] = { capture.GetFrameEvent() };
    auto fpsWindowStart = std::chrono::steady_clock::now();
    uint64_t framesInWindow = 0;
    ars1::FrameTimings timings{};

    while (!g_stopRequested.load(std::memory_order_acquire) && !capture.IsTargetClosed() &&
           (!g_externalStopEvent || ::WaitForSingleObject(g_externalStopEvent, 0) != WAIT_OBJECT_0)) {
        const DWORD waitResult = ::MsgWaitForMultipleObjects(
            1, waitHandles, FALSE, 100, QS_ALLINPUT);

        MSG msg{};
        while (::PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                g_stopRequested.store(true, std::memory_order_release);
                break;
            }
            if (msg.message == WM_HOTKEY) {
                if (msg.wParam == ars1::kHotkeyStopId) {
                    ars1::LogInfo("Stop hotkey pressed (Ctrl+Shift+S).");
                    g_stopRequested.store(true, std::memory_order_release);
                    break;
                }
                if (msg.wParam == ars1::kHotkeyOverlayId) {
                    config.showOverlay = !config.showOverlay;
                    ars1::LogInfo(std::string("Overlay toggled: ") + (config.showOverlay ? "ON" : "OFF"));
                }
            }
            ::TranslateMessage(&msg);
            ::DispatchMessageW(&msg);
        }

        if (g_stopRequested.load(std::memory_order_acquire) || capture.IsTargetClosed()) {
            break;
        }

        if (waitResult == WAIT_OBJECT_0 || waitResult == WAIT_TIMEOUT) {
            ars1::CapturedFrame frame;
            if (capture.TryAcquireFrame(frame)) {
                const ars1::ViewportRect dstVp = outputWindow.ComputeViewportRect(
                    frame.width, frame.height, config.keepAspectRatio);

                const bool rendered = pipeline.RenderFrame(
                    d3d.GetContext(),
                    frame.srv,
                    frame.width,
                    frame.height,
                    d3d.GetBackBufferRtv(),
                    d3d.GetSwapChainWidth(),
                    d3d.GetSwapChainHeight(),
                    dstVp,
                    config,
                    timings);

                if (rendered) {
                    const HRESULT hr = d3d.Present(config.useVSync);
                    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
                        ars1::LogError("D3D11 device lost during Present: " + ars1::FormatHResult(hr));
                        capture.ReleaseFrame(frame);
                        break;
                    }
                    ++framesInWindow;
                }

                capture.ReleaseFrame(frame);
            }
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsedSec = std::chrono::duration<double>(now - fpsWindowStart).count();
        if (elapsedSec >= 1.0) {
            timings.outputFps = static_cast<double>(framesInWindow) / elapsedSec;
            const char* upscaleLabel = (config.mode == ars1::UpscaleMode::Quality) ? "EASU" : "Bilinear";
            char statsBuf[160]{};
            std::snprintf(
                statsBuf,
                sizeof(statsBuf),
                "FPS: %.1f | %s: %.2f ms | RCAS: %.2f ms | GPU total: %.2f ms",
                timings.outputFps,
                upscaleLabel,
                timings.easuMs,
                timings.rcasMs,
                timings.totalGpuMs);
            ars1::LogInfo(statsBuf);
            framesInWindow = 0;
            fpsWindowStart = now;
        }
    }

    if (stopHotkeyOk) {
        ::UnregisterHotKey(nullptr, ars1::kHotkeyStopId);
    }
    if (overlayHotkeyOk) {
        ::UnregisterHotKey(nullptr, ars1::kHotkeyOverlayId);
    }

    capture.Stop();
    pipeline.Shutdown();
    outputWindow.Hide();
    d3d.Shutdown();
    outputWindow.Destroy();
    gameWindowMode.Restore();

    if (g_externalStopEvent) {
        ::CloseHandle(g_externalStopEvent);
        g_externalStopEvent = nullptr;
    }

    ars1::LogInfo("Stopped cleanly.");
    return 0;
}
