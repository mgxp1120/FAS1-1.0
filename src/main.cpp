#include "Common.h"
#include "DynamicResolution.h"
#include "WindowEnumerator.h"
#include "D3D11Context.h"
#include "OutputWindow.h"
#include "CaptureSession.h"
#include "ShaderLibrary.h"
#include "UpscalerPipeline.h"
#include "RlfnRuntime.h"
#include "D3DInteropSelfTest.h"
#include "PerformanceOverlay.h"
#include "CursorOverlay.h"
#include <mmsystem.h>

#include <winrt/base.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <memory>

namespace {

std::atomic<bool> g_stopRequested{ false };
HANDLE g_externalStopEvent = nullptr;

DWORD GetWindowProcessIdSafe(HWND hwnd) {
    if (!hwnd) return 0;
    DWORD processId = 0;
    ::GetWindowThreadProcessId(hwnd, &processId);
    return processId;
}

// Games can promote an in-process pause/menu popup to the foreground. Treat
// any foreground window owned by the selected game's process as game focus;
// otherwise the upscaler can hide its output while WGC is still delivering frames.
bool IsTargetProcessForeground(HWND foreground, HWND target) {
    if (!foreground || !target || !::IsWindow(target) || ::IsIconic(target)) {
        return false;
    }

    const DWORD targetPid = GetWindowProcessIdSafe(target);
    const DWORD foregroundPid = GetWindowProcessIdSafe(foreground);
    if (targetPid != 0 && foregroundPid == targetPid) {
        return true;
    }

    return ::GetAncestor(foreground, GA_ROOTOWNER) == target;
}

std::string DescribeWindowForLog(HWND hwnd) {
    if (!hwnd) return "none";
    wchar_t title[256]{};
    wchar_t className[128]{};
    const int titleLength = ::GetWindowTextW(hwnd, title, static_cast<int>(std::size(title)));
    const int classLength = ::GetClassNameW(hwnd, className, static_cast<int>(std::size(className)));
    std::wstring description = L"hwnd=" +
        std::to_wstring(reinterpret_cast<uintptr_t>(hwnd)) +
        L" pid=" + std::to_wstring(GetWindowProcessIdSafe(hwnd)) +
        L" class=" + (classLength > 0 ? std::wstring(className, classLength) : L"?") +
        L" title=" + (titleLength > 0 ? std::wstring(title, titleLength) : L"?");
    return ars1::ToUtf8(description);
}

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
        << "  ARS1.exe --rlfn-selftest <model.onnx> Run a native RLFN tensor smoke test\n"
        << "  ARS1.exe --rlfn-benchmark <model.onnx> Measure DirectML inference at several input sizes\n"
        << "  ARS1.exe --rlfn-provider cpu|dml     Select provider for RLFN selftest/benchmark (default cpu)\n"
        << "  ARS1.exe --list-windows              List capturable windows\n"
        << "  ARS1.exe --window <index|text>       Capture window by index or title substring\n"
        << "  ARS1.exe --mode quality|performance|rlfn|rlfn-x4  RLFN requires --experimental-rlfn\n"
        << "  ARS1.exe --profile-scale <500..1500> RLFN profile input scale in permille\n"
        << "  ARS1.exe --dynamic-resolution       Adapt game window resolution to captured FPS\n"
        << "  ARS1.exe --target-fps <20..240>     Dynamic-resolution FPS target (default 60)\n"
        << "  ARS1.exe --min-scale <300..900>     Minimum game resolution scale (default 835)\n"
        << "  ARS1.exe --sharpness <0.0..2.0>      RCAS sharpness in stops (0.0 = max, default 0.25)\n"
        << "  ARS1.exe --stretch                   Fill the screen (default keeps aspect ratio)\n"
        << "  ARS1.exe --resize <WxH>              Resize the game window before upscaling\n"
        << "  ARS1.exe --no-sharpen                Disable RCAS\n"
        << "  ARS1.exe --vsync                     Enable VSync presentation (default)\n"
        << "  ARS1.exe --no-vsync                  Disable VSync presentation\n"
        << "  ARS1.exe --overlay-level <0..3>      Overlay: off/basic/performance/full\n"
        << "  ARS1.exe --no-cursor                 Disable cursor capture\n"
        << "  ARS1.exe --stop-event <name>         Named event used by the FAS1 launcher\n"
        << "Hotkeys while running:\n"
        << "  Ctrl+Alt+S                           Stop upscaling and return to launcher\n"
        << "  Ctrl+Shift+O                         Show/hide the performance overlay\n";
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

std::wstring GetRlfnModelPath(bool x4) {
    std::wstring executablePath(32768, L'\0');
    const DWORD length = ::GetModuleFileNameW(
        nullptr, executablePath.data(), static_cast<DWORD>(executablePath.size()));
    if (length == 0 || length >= executablePath.size()) {
        return {};
    }
    executablePath.resize(length);
    const auto slash = executablePath.find_last_of(L"\\/");
    if (slash == std::wstring::npos) {
        return {};
    }
    executablePath.resize(slash + 1);
    executablePath += x4 ? L"models\\rlfn_ntire_x4.onnx" : L"models\\rlfn_s_x2.onnx";
    return executablePath;
}

bool CheckRlfnTensorParity(
    const std::vector<float>& reference,
    const std::vector<float>& actual,
    const char* stage) {
    if (reference.empty() || reference.size() != actual.size()) {
        ars1::LogError(std::string(stage) + " parity check failed: tensor sizes differ.");
        return false;
    }

    double maxAbsError = 0.0;
    double totalAbsError = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (!std::isfinite(reference[i]) || !std::isfinite(actual[i])) {
            ars1::LogError(std::string(stage) + " parity check failed: non-finite tensor value.");
            return false;
        }
        const double delta = std::fabs(
            static_cast<double>(reference[i]) - static_cast<double>(actual[i]));
        maxAbsError = std::max(maxAbsError, delta);
        totalAbsError += delta;
    }

    const double meanAbsError =
        totalAbsError / static_cast<double>(reference.size());
    char report[192]{};
    std::snprintf(
        report, sizeof(report),
        "%s parity: max abs error %.6f, mean abs error %.6f (0..255 scale).",
        stage, maxAbsError, meanAbsError);

    // DirectML may use different fused kernels, but large deviations indicate
    // a layout, synchronization, or external-buffer binding error.
    constexpr double kMaxAbsTolerance = 2.0;
    constexpr double kMeanAbsTolerance = 0.10;
    if (maxAbsError > kMaxAbsTolerance || meanAbsError > kMeanAbsTolerance) {
        ars1::LogError(report);
        return false;
    }
    ars1::LogInfo(report);
    return true;
}

bool CheckRlfnRgbaParity(
    const std::vector<float>& referenceNchw,
    const std::vector<uint8_t>& actualRgba,
    uint32_t width,
    uint32_t height,
    const char* stage) {
    const std::size_t planeSize = static_cast<std::size_t>(width) * height;
    if (width == 0 || height == 0 ||
        referenceNchw.size() != planeSize * 3u ||
        actualRgba.size() != planeSize * 4u) {
        ars1::LogError(std::string(stage) + " RGBA parity failed: tensor sizes differ.");
        return false;
    }

    double totalAbsError = 0.0;
    unsigned maxAbsError = 0;
    for (std::size_t i = 0; i < planeSize; ++i) {
        const float sourceChannels[3] = {
            referenceNchw[i],
            referenceNchw[planeSize + i],
            referenceNchw[planeSize * 2u + i]
        };
        if (!std::isfinite(sourceChannels[0]) ||
            !std::isfinite(sourceChannels[1]) ||
            !std::isfinite(sourceChannels[2])) {
            ars1::LogError(std::string(stage) + " RGBA parity failed: reference contains non-finite values.");
            return false;
        }
        const uint8_t expected[3] = {
            static_cast<uint8_t>(std::clamp(sourceChannels[0], 0.0f, 255.0f) + 0.5f),
            static_cast<uint8_t>(std::clamp(sourceChannels[1], 0.0f, 255.0f) + 0.5f),
            static_cast<uint8_t>(std::clamp(sourceChannels[2], 0.0f, 255.0f) + 0.5f)
        };
        const std::size_t offset = i * 4u;
        if (actualRgba[offset + 3u] != 255u) {
            ars1::LogError(std::string(stage) + " RGBA parity failed: alpha channel is not opaque.");
            return false;
        }
        for (std::size_t channel = 0; channel < 3u; ++channel) {
            const unsigned delta = static_cast<unsigned>(std::abs(
                static_cast<int>(actualRgba[offset + channel]) -
                static_cast<int>(expected[channel])));
            maxAbsError = std::max(maxAbsError, delta);
            totalAbsError += delta;
        }
    }

    const double meanAbsError = totalAbsError / static_cast<double>(planeSize * 3u);
    char report[192]{};
    std::snprintf(report, sizeof(report),
        "%s RGBA conversion parity: max error %u, mean error %.6f (0..255 scale).",
        stage, maxAbsError, meanAbsError);
    if (maxAbsError > 2u || meanAbsError > 0.10) {
        ars1::LogError(report);
        return false;
    }
    ars1::LogInfo(report);
    return true;
}

bool RunRlfnPixelConversionSelfTest() {
    constexpr uint32_t width = 5u;
    constexpr uint32_t height = 2u;
    constexpr uint32_t rowPitch = width * 4u + 8u;
    std::vector<uint8_t> rgba(static_cast<std::size_t>(rowPitch) * height, 0xCDu);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const std::size_t offset =
                static_cast<std::size_t>(y) * rowPitch + static_cast<std::size_t>(x) * 4u;
            rgba[offset + 0u] = static_cast<uint8_t>(x * 37u + y * 11u);
            rgba[offset + 1u] = static_cast<uint8_t>(255u - x * 29u - y * 13u);
            rgba[offset + 2u] = static_cast<uint8_t>(x * 17u + y * 61u);
            rgba[offset + 3u] = 255u;
        }
    }

    std::vector<float> nchw;
    std::string error;
    if (!ars1::ConvertRlfnRgba8ToNchwFloat(
            rgba.data(), width, height, rowPitch, nchw, error)) {
        ars1::LogError("RLFN SIMD input conversion selftest failed: " + error);
        return false;
    }
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    bool inputMatches = nchw.size() == plane * 3u;
    for (uint32_t y = 0; y < height && inputMatches; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const std::size_t offset =
                static_cast<std::size_t>(y) * rowPitch + static_cast<std::size_t>(x) * 4u;
            inputMatches = inputMatches &&
                nchw[pixel] == static_cast<float>(rgba[offset + 0u]) &&
                nchw[plane + pixel] == static_cast<float>(rgba[offset + 1u]) &&
                nchw[plane * 2u + pixel] == static_cast<float>(rgba[offset + 2u]);
        }
    }
    if (!inputMatches) {
        ars1::LogError("RLFN SIMD input conversion did not preserve RGB values or row pitch.");
        return false;
    }

    constexpr std::size_t outputPixels = 7u;
    const std::vector<float> testTensor{
        0.0f, 1.49f, 1.50f, 127.49f, 127.50f, -4.0f, 300.0f,
        255.0f, 99.99f, 2.3f, 128.5f, 254.7f, 16.0f, 240.0f,
        12.0f, 42.4f, 200.6f, 3.5f, 255.0f, 100.0f, 0.0f
    };
    std::vector<uint8_t> actual;
    if (!ars1::ConvertRlfnNchwToRgba8(testTensor, outputPixels, actual, error)) {
        ars1::LogError("RLFN SIMD output conversion selftest failed: " + error);
        return false;
    }
    std::vector<uint8_t> expected(outputPixels * 4u);
    for (std::size_t i = 0; i < outputPixels; ++i) {
        expected[i * 4u + 0u] = static_cast<uint8_t>(
            std::clamp(testTensor[i], 0.0f, 255.0f) + 0.5f);
        expected[i * 4u + 1u] = static_cast<uint8_t>(
            std::clamp(testTensor[outputPixels + i], 0.0f, 255.0f) + 0.5f);
        expected[i * 4u + 2u] = static_cast<uint8_t>(
            std::clamp(testTensor[outputPixels * 2u + i], 0.0f, 255.0f) + 0.5f);
        expected[i * 4u + 3u] = 255u;
    }
    if (actual != expected) {
        ars1::LogError("RLFN SIMD output conversion differs from the scalar rounding/clamping reference.");
        return false;
    }

    std::vector<float> invalidTensor = testTensor;
    invalidTensor[2] = std::numeric_limits<float>::quiet_NaN();
    if (ars1::ConvertRlfnNchwToRgba8(invalidTensor, outputPixels, actual, error)) {
        ars1::LogError("RLFN output conversion accepted a NaN tensor value.");
        return false;
    }

    ars1::LogInfo("RLFN SIMD input/output pixel conversion, padded row pitch, exact rounding, alpha and non-finite rejection selftests: PASS.");
    return true;
}

bool RunRlfnFreshnessSelfTest() {
    const auto now = std::chrono::steady_clock::now();
    const auto limit = std::chrono::milliseconds(1000);
    const bool freshFrameAccepted =
        ars1::UpscalerPipeline::IsSourceFrameFresh(now - std::chrono::milliseconds(999), now, limit);
    const bool expiredFrameRejected =
        !ars1::UpscalerPipeline::IsSourceFrameFresh(now - std::chrono::milliseconds(1001), now, limit);
    const bool missingTimestampRejected =
        !ars1::UpscalerPipeline::IsSourceFrameFresh({}, now, limit);
    const bool futureTimestampRejected =
        !ars1::UpscalerPipeline::IsSourceFrameFresh(now + std::chrono::milliseconds(1), now, limit);

    const bool fullCaptureRegionAccepted =
        ars1::IsCaptureCopyRegionValid(1920u, 1080u, 0u, 0u, 1920u, 1080u);
    const bool offsetClientRegionAccepted =
        ars1::IsCaptureCopyRegionValid(1920u, 1080u, 8u, 30u, 1912u, 1050u);
    const bool clippedCaptureRegionRejected =
        !ars1::IsCaptureCopyRegionValid(1920u, 1080u, 8u, 30u, 1913u, 1050u);
    const bool invalidCaptureRegionRejected =
        !ars1::IsCaptureCopyRegionValid(1920u, 1080u, UINT32_MAX, 0u, 1u, 1u) &&
        !ars1::IsCaptureCopyRegionValid(1920u, 1080u, 0u, 0u, 0u, 10u);

    constexpr int64_t kSecondNs = 1'000'000'000ll;
    const bool recentCaptureNotStalled =
        !ars1::IsCaptureFrameStalled(kSecondNs, 11 * kSecondNs - 1, 10 * kSecondNs);
    const bool overdueCaptureDetected =
        ars1::IsCaptureFrameStalled(kSecondNs, 11 * kSecondNs, 10 * kSecondNs);
    const bool missingCaptureTimestampIgnored =
        !ars1::IsCaptureFrameStalled(0, 11 * kSecondNs, 10 * kSecondNs);
    const bool futureCaptureTimestampIgnored =
        !ars1::IsCaptureFrameStalled(12 * kSecondNs, 11 * kSecondNs, 10 * kSecondNs);
    const bool zeroWatchdogLimitIgnored =
        !ars1::IsCaptureFrameStalled(kSecondNs, 11 * kSecondNs, 0);

    const auto x2Full = ars1::ComputeRlfnInputDimensions(1920, 1080, 2, 1000);
    const auto x2Quality = ars1::ComputeRlfnInputDimensions(1920, 1080, 2, 1333);
    const auto x2Balanced = ars1::ComputeRlfnInputDimensions(1920, 1080, 2, 1167);
    const auto x2TwoThirds = ars1::ComputeRlfnInputDimensions(1920, 1080, 2, 667);
    const auto x2Half = ars1::ComputeRlfnInputDimensions(1920, 1080, 2, 500);
    const auto x4Quality = ars1::ComputeRlfnInputDimensions(1920, 1080, 4, 1333);
    const auto x4TwoThirds = ars1::ComputeRlfnInputDimensions(1920, 1080, 4, 667);
    const auto x2UltraHdQuality = ars1::ComputeRlfnInputDimensions(3840, 2160, 2, 1333);
    const uint32_t x2Source720pScale = ars1::ComputeRlfnSourceMatchedScalePermille(
        1280u, 720u, 1920u, 1080u, 2u, 1333u);
    const uint32_t x2Source400Scale = ars1::ComputeRlfnSourceMatchedScalePermille(
        768u, 432u, 1920u, 1080u, 2u, 1333u);
    const uint32_t x4Source400Scale = ars1::ComputeRlfnSourceMatchedScalePermille(
        768u, 432u, 1920u, 1080u, 4u, 1333u);
    const uint32_t invalidSourceMatchedScale =
        ars1::ComputeRlfnSourceMatchedScalePermille(
            0u, 432u, 1920u, 1080u, 2u, 1333u);
    const auto invalidScale = ars1::ComputeRlfnInputDimensions(1920, 1080, 0, 667);
    const auto invalidModelScale = ars1::ComputeRlfnInputDimensions(1920, 1080, 3, 667);
    const auto invalidRatio = ars1::ComputeRlfnInputDimensions(1920, 1080, 2, 1501);
    const bool adaptiveSizesCorrect =
        x2Full.width == 960u && x2Full.height == 540u &&
        x2Quality.width == 1280u && x2Quality.height == 720u &&
        x2Balanced.width == 1120u && x2Balanced.height == 630u &&
        x4Quality.width == 640u && x4Quality.height == 360u &&
        static_cast<uint64_t>(x2UltraHdQuality.width) * x2UltraHdQuality.height <= 1024ull * 1024ull &&
        x2UltraHdQuality.width >= 16u && x2UltraHdQuality.height >= 16u &&
        x2TwoThirds.width == 640u && x2TwoThirds.height == 360u &&
        x2Half.width == 480u && x2Half.height == 270u &&
        x4TwoThirds.width == 320u && x4TwoThirds.height == 180u &&
        x2Source720pScale == 1333u && x2Source400Scale == 800u &&
        x4Source400Scale == 1333u && invalidSourceMatchedScale == 0u &&
        invalidScale.width == 0u && invalidScale.height == 0u &&
        invalidModelScale.width == 0u && invalidModelScale.height == 0u &&
        invalidRatio.width == 0u && invalidRatio.height == 0u;

    const bool pixelConversionCorrect = RunRlfnPixelConversionSelfTest();

    ars1::DynamicResolutionConfig dynamicConfig{};
    ars1::DynamicResolutionController dynamicController;
    const auto controlStart = std::chrono::steady_clock::now();
    const bool dynamicControllerConfigured = dynamicController.Configure(
        dynamicConfig, 700u, controlStart);
    const uint32_t firstLowSample = dynamicController.Observe(
        50.0, controlStart + std::chrono::seconds(1));
    const uint32_t confirmedLowSample = dynamicController.Observe(
        50.0, controlStart + std::chrono::seconds(2));
    const bool downscaleHysteresisCorrect =
        dynamicControllerConfigured && firstLowSample == 700u &&
        confirmedLowSample == 650u;
    dynamicController.Commit(650u, controlStart + std::chrono::seconds(2));
    uint32_t upscaleCandidate = dynamicController.GetCurrentScalePermille();
    for (uint32_t sample = 1; sample <= 5u; ++sample) {
        // Exact-target capture rate must still permit slow resolution
        // exploration on monitors that cap WGC updates at the display refresh.
        upscaleCandidate = dynamicController.Observe(
            60.0, controlStart + std::chrono::seconds(2u + sample));
    }
    const bool upscaleHysteresisCorrect = upscaleCandidate == 700u;
    uint32_t scaledWidth = 0;
    uint32_t scaledHeight = 0;
    const bool dynamicSizeCorrect =
        ars1::ComputeDynamicResolutionSize(1920u, 1080u, 400u, scaledWidth, scaledHeight) &&
        scaledWidth == 768u && scaledHeight == 432u;

    if (!pixelConversionCorrect || !downscaleHysteresisCorrect ||
        !upscaleHysteresisCorrect || !dynamicSizeCorrect ||
        !freshFrameAccepted || !expiredFrameRejected ||
        !missingTimestampRejected || !futureTimestampRejected ||
        !fullCaptureRegionAccepted || !offsetClientRegionAccepted ||
        !clippedCaptureRegionRejected || !invalidCaptureRegionRejected ||
        !recentCaptureNotStalled || !overdueCaptureDetected ||
        !missingCaptureTimestampIgnored || !futureCaptureTimestampIgnored ||
        !zeroWatchdogLimitIgnored ||
        !adaptiveSizesCorrect) {
        ars1::LogError(
            "RLFN/dynamic-resolution selftest failed: pixels=" +
            std::to_string(pixelConversionCorrect) +
            ", downscale=" + std::to_string(downscaleHysteresisCorrect) +
            ", upscale=" + std::to_string(upscaleHysteresisCorrect) +
            ", size=" + std::to_string(dynamicSizeCorrect) +
            ", AI-sizing=" + std::to_string(adaptiveSizesCorrect) + ".");
        return false;
    }
    ars1::LogInfo("RLFN freshness, WGC watchdog/copy-bounds, adaptive sizing and dynamic-resolution hysteresis selftests: PASS.");
    return true;
}

bool RunRlfnPipelineSmokeTest(const std::wstring& modelPath) {
    if (!RunRlfnFreshnessSelfTest()) {
        return false;
    }
    ars1::RlfnRuntime cpuReference;
    if (!cpuReference.Initialize(modelPath, ars1::RlfnExecutionProvider::Cpu)) {
        ars1::LogError("RLFN pipeline smoke test could not initialize the CPU reference session.");
        return false;
    }
    const uint32_t modelScale = cpuReference.GetScale();
    // Keep the end-to-end pipeline test bounded on software/virtual CI
    // adapters while still exercising each model's exact scale, shared
    // texture path, full-frame parity, cache reuse and RCAS. The separate
    // benchmark covers production-sized inputs on the target GPU.
    const uint32_t kOutputWidth = modelScale == 2u ? 640u : 960u;
    // RLFN input dimensions are even. For x4, use 134 source rows
    // (536 output rows) so the CPU reference and adaptive model input match.
    const uint32_t kOutputHeight = modelScale == 2u ? 360u : 536u;
    if (kOutputWidth % modelScale != 0 || kOutputHeight % modelScale != 0) {
        ars1::LogError("RLFN model scale does not divide the 1080p pipeline test output.");
        return false;
    }
    const uint32_t kSourceWidth = kOutputWidth / modelScale;
    const uint32_t kSourceHeight = kOutputHeight / modelScale;

    ars1::D3D11Context d3d;
    if (!d3d.InitializeDeviceOnly()) {
        ars1::LogError("RLFN pipeline smoke test could not initialize D3D11.");
        return false;
    }

    ars1::UpscalerPipeline pipeline;
    if (!pipeline.Initialize(d3d.GetDevice(), d3d.GetLinearClampSampler())) {
        ars1::LogError("RLFN pipeline smoke test could not initialize shaders.");
        return false;
    }

    D3D11_TEXTURE2D_DESC sourceDesc{};
    sourceDesc.Width = kSourceWidth;
    sourceDesc.Height = kSourceHeight;
    sourceDesc.MipLevels = 1;
    sourceDesc.ArraySize = 1;
    sourceDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sourceDesc.SampleDesc.Count = 1;
    sourceDesc.Usage = D3D11_USAGE_DEFAULT;
    sourceDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    std::vector<uint8_t> sourcePixels(
        static_cast<std::size_t>(kSourceWidth) * kSourceHeight * 4u);
    for (uint32_t y = 0; y < kSourceHeight; ++y) {
        for (uint32_t x = 0; x < kSourceWidth; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * kSourceWidth + x) * 4u;
            // Deliberately distinct B/G/R gradients catch channel-order errors.
            sourcePixels[offset + 0u] = static_cast<uint8_t>(32u + x * 5u);
            sourcePixels[offset + 1u] = static_cast<uint8_t>(48u + y * 4u);
            sourcePixels[offset + 2u] = static_cast<uint8_t>(80u + ((x + y) % 24u) * 5u);
            sourcePixels[offset + 3u] = 255u;
        }
    }

    // Build the exact RGB tensor represented by the BGRA source texture.
    // The source and model-input dimensions match for this 1080p test, so the
    // D3D11 bilinear prepass samples texel centers without changing the image.
    const std::size_t inputPlane =
        static_cast<std::size_t>(kSourceWidth) * kSourceHeight;
    std::vector<float> cpuInput(inputPlane * 3u);
    for (uint32_t y = 0; y < kSourceHeight; ++y) {
        for (uint32_t x = 0; x < kSourceWidth; ++x) {
            const std::size_t pixel =
                static_cast<std::size_t>(y) * kSourceWidth + x;
            const std::size_t offset = pixel * 4u;
            cpuInput[pixel] = static_cast<float>(sourcePixels[offset + 2u]);
            cpuInput[inputPlane + pixel] = static_cast<float>(sourcePixels[offset + 1u]);
            cpuInput[inputPlane * 2u + pixel] = static_cast<float>(sourcePixels[offset + 0u]);
        }
    }

    std::vector<float> expectedCpuOutput;
    std::string cpuError;
    if (!cpuReference.Run(
            cpuInput.data(), kSourceWidth, kSourceHeight,
            expectedCpuOutput, cpuError)) {
        ars1::LogError("RLFN pipeline CPU reference inference failed: " + cpuError);
        return false;
    }
    cpuReference.Shutdown();
    const std::size_t expectedOutputPlane =
        static_cast<std::size_t>(kOutputWidth) * kOutputHeight;
    if (expectedCpuOutput.size() != expectedOutputPlane * 3u ||
        !std::all_of(expectedCpuOutput.begin(), expectedCpuOutput.end(),
            [](float value) { return std::isfinite(value); })) {
        ars1::LogError("RLFN CPU reference produced an invalid or non-finite output tensor.");
        return false;
    }

    // The CI software adapter can take tens of seconds per inference. This
    // synthetic smoke test validates DML/CPU image parity, not live freshness;
    // the production game path keeps the default one-second source-frame limit.
    if (!pipeline.InitializeRlfn(
            modelPath, ars1::RlfnExecutionProvider::DirectML,
            std::chrono::minutes(3))) {
        ars1::LogError("RLFN pipeline smoke test could not initialize DirectML.");
        return false;
    }

    D3D11_SUBRESOURCE_DATA sourceData{};
    sourceData.pSysMem = sourcePixels.data();
    sourceData.SysMemPitch = kSourceWidth * 4u;
    winrt::com_ptr<ID3D11Texture2D> sourceTexture;
    HRESULT hr = d3d.GetDevice()->CreateTexture2D(
        &sourceDesc, &sourceData, sourceTexture.put());
    if (FAILED(hr)) {
        ars1::LogError("RLFN pipeline smoke test could not create the synthetic input texture: " +
                       ars1::FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D11ShaderResourceView> sourceSrv;
    hr = d3d.GetDevice()->CreateShaderResourceView(
        sourceTexture.get(), nullptr, sourceSrv.put());
    if (FAILED(hr)) {
        ars1::LogError("RLFN pipeline smoke test could not create the input SRV: " +
                       ars1::FormatHResult(hr));
        return false;
    }

    D3D11_TEXTURE2D_DESC outputDesc{};
    outputDesc.Width = kOutputWidth;
    outputDesc.Height = kOutputHeight;
    outputDesc.MipLevels = 1;
    outputDesc.ArraySize = 1;
    outputDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    outputDesc.SampleDesc.Count = 1;
    outputDesc.Usage = D3D11_USAGE_DEFAULT;
    outputDesc.BindFlags = D3D11_BIND_RENDER_TARGET;

    winrt::com_ptr<ID3D11Texture2D> outputTexture;
    hr = d3d.GetDevice()->CreateTexture2D(
        &outputDesc, nullptr, outputTexture.put());
    if (FAILED(hr)) {
        ars1::LogError("RLFN pipeline smoke test could not create the output texture: " +
                       ars1::FormatHResult(hr));
        return false;
    }

    winrt::com_ptr<ID3D11RenderTargetView> outputRtv;
    hr = d3d.GetDevice()->CreateRenderTargetView(
        outputTexture.get(), nullptr, outputRtv.put());
    if (FAILED(hr)) {
        ars1::LogError("RLFN pipeline smoke test could not create the output RTV: " +
                       ars1::FormatHResult(hr));
        return false;
    }

    D3D11_TEXTURE2D_DESC stagingDesc = outputDesc;
    stagingDesc.Usage = D3D11_USAGE_STAGING;
    stagingDesc.BindFlags = 0;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    winrt::com_ptr<ID3D11Texture2D> stagingTexture;
    hr = d3d.GetDevice()->CreateTexture2D(
        &stagingDesc, nullptr, stagingTexture.put());
    if (FAILED(hr)) {
        ars1::LogError("RLFN pipeline smoke test could not create readback texture: " +
                       ars1::FormatHResult(hr));
        return false;
    }

    constexpr FLOAT clearColor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    d3d.GetContext()->ClearRenderTargetView(outputRtv.get(), clearColor);

    ars1::AppConfig config{};
    config.mode = modelScale == 2u ? ars1::UpscaleMode::Rlfn : ars1::UpscaleMode::RlfnX4;
    config.enableSharpen = false; // Compare raw DML output against the CPU reference first.
    config.sharpnessStops = 0.25f;
    config.keepAspectRatio = false;
    const ars1::ViewportRect viewport{
        0, 0, static_cast<int>(kOutputWidth), static_cast<int>(kOutputHeight) };

    bool rendered = false;
    bool fallbackPresented = false;
    ars1::FrameTimings timings{};
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::minutes(3);
    while (std::chrono::steady_clock::now() < deadline) {
        timings = {};
        const bool framePresented = pipeline.RenderFrame(
            d3d.GetContext(),
            sourceSrv.get(),
            kSourceWidth,
            kSourceHeight,
            outputRtv.get(),
            kOutputWidth,
            kOutputHeight,
            viewport,
            config,
            timings);
        if (!framePresented) {
            ars1::LogError("RLFN pipeline did not present its FSR fallback while warming up.");
            return false;
        }
        if (timings.aiMs > 0.0) {
            rendered = true;
            break;
        }
        fallbackPresented = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    if (!fallbackPresented) {
        ars1::LogError("RLFN pipeline did not present the temporary FSR fallback before the first AI frame.");
        return false;
    }
    ars1::LogInfo("RLFN pre-inference FSR fallback: PASS.");
    if (!rendered) {
        ars1::LogError("RLFN end-to-end pipeline smoke test timed out before presenting an AI frame.");
        return false;
    }
    if (pipeline.IsGpuResidentRlfnActive()) {
        ars1::LogInfo("RLFN GPU-resident D3D11/D3D12/DirectML route activated during the live pipeline smoke test.");
    } else {
        ars1::LogInfo("RLFN live pipeline smoke test used the CPU staging compatibility fallback; GPU-resident interop was unavailable on this adapter.");
    }
    const double completedInferenceMs = timings.aiMs;

    // The worker has already accepted the next capture after presenting the
    // first result. While that inference is busy, the renderer must keep
    // presenting the last valid output instead of blanking the target.
    bool reusedCachedFrame = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        ars1::FrameTimings followupTimings{};
        if (!pipeline.RenderFrame(
                d3d.GetContext(),
                sourceSrv.get(),
                kSourceWidth,
                kSourceHeight,
                outputRtv.get(),
                kOutputWidth,
                kOutputHeight,
                viewport,
                config,
                followupTimings)) {
            ars1::LogError("RLFN pipeline stopped presenting while the next inference was in flight.");
            return false;
        }
        if (followupTimings.aiMs <= 0.0) {
            reusedCachedFrame = true;
            break;
        }
    }
    if (!reusedCachedFrame) {
        ars1::LogInfo("RLFN cache-reuse interval was shorter than the smoke-test polling window.");
    }

    // Unbind the render target before using it as a copy source.
    d3d.GetContext()->OMSetRenderTargets(0, nullptr, nullptr);
    d3d.GetContext()->Flush();
    d3d.GetContext()->CopyResource(stagingTexture.get(), outputTexture.get());
    D3D11_MAPPED_SUBRESOURCE mapped{};
    hr = d3d.GetContext()->Map(
        stagingTexture.get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) {
        ars1::LogError("RLFN pipeline smoke test could not map the presented frame: " +
                       ars1::FormatHResult(hr));
        return false;
    }
    if (!mapped.pData) {
        d3d.GetContext()->Unmap(stagingTexture.get(), 0);
        ars1::LogError("RLFN pipeline smoke test mapped the presented frame with a null data pointer.");
        return false;
    }

    const auto* pixels = static_cast<const uint8_t*>(mapped.pData);
    const std::size_t outputPlane =
        static_cast<std::size_t>(kOutputWidth) * kOutputHeight;
    double totalAbsError = 0.0;
    unsigned maxAbsError = 0;
    for (uint32_t y = 0; y < kOutputHeight; ++y) {
        const auto* row = pixels + static_cast<std::size_t>(y) * mapped.RowPitch;
        for (uint32_t x = 0; x < kOutputWidth; ++x) {
            const std::size_t pixel = static_cast<std::size_t>(y) * kOutputWidth + x;
            const std::size_t actualOffset = static_cast<std::size_t>(x) * 4u;
            const auto expectedByte = [&](std::size_t channelOffset) -> unsigned {
                const float value = expectedCpuOutput[channelOffset + pixel];
                return static_cast<unsigned>(std::lround(
                    std::clamp(value, 0.0f, 255.0f)));
            };
            const unsigned expectedR = expectedByte(0);
            const unsigned expectedG = expectedByte(outputPlane);
            const unsigned expectedB = expectedByte(outputPlane * 2u);
            const unsigned actualR = row[actualOffset + 0u];
            const unsigned actualG = row[actualOffset + 1u];
            const unsigned actualB = row[actualOffset + 2u];
            if (row[actualOffset + 3u] != 255u) {
                d3d.GetContext()->Unmap(stagingTexture.get(), 0);
                ars1::LogError("RLFN pipeline parity failed: non-opaque output alpha.");
                return false;
            }
            const unsigned errors[3] = {
                static_cast<unsigned>(std::abs(
                    static_cast<int>(actualR) - static_cast<int>(expectedR))),
                static_cast<unsigned>(std::abs(
                    static_cast<int>(actualG) - static_cast<int>(expectedG))),
                static_cast<unsigned>(std::abs(
                    static_cast<int>(actualB) - static_cast<int>(expectedB)))
            };
            for (const unsigned error : errors) {
                maxAbsError = std::max(maxAbsError, error);
                totalAbsError += error;
            }
        }
    }
    d3d.GetContext()->Unmap(stagingTexture.get(), 0);

    const double meanAbsError =
        totalAbsError / static_cast<double>(outputPlane * 3u);
    char parityReport[192]{};
    std::snprintf(
        parityReport, sizeof(parityReport),
        "RLFN full-frame DML-vs-CPU parity: max pixel error %u, mean %.6f.",
        maxAbsError, meanAbsError);
    if (maxAbsError > 2u || meanAbsError > 0.05) {
        ars1::LogError(parityReport);
        return false;
    }
    ars1::LogInfo(parityReport);

    // Exercise the default RCAS path using the latest valid AI output.
    config.enableSharpen = true;
    ars1::FrameTimings sharpenTimings{};
    if (!pipeline.RenderFrame(
            d3d.GetContext(),
            sourceSrv.get(),
            kSourceWidth,
            kSourceHeight,
            outputRtv.get(),
            kOutputWidth,
            kOutputHeight,
            viewport,
            config,
            sharpenTimings)) {
        ars1::LogError("RLFN pipeline failed to present the cached output with RCAS enabled.");
        return false;
    }

    d3d.GetContext()->OMSetRenderTargets(0, nullptr, nullptr);
    d3d.GetContext()->Flush();
    d3d.GetContext()->CopyResource(stagingTexture.get(), outputTexture.get());
    hr = d3d.GetContext()->Map(
        stagingTexture.get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr) || !mapped.pData) {
        ars1::LogError("RLFN RCAS smoke test could not read the sharpened output: " +
                       ars1::FormatHResult(hr));
        return false;
    }
    const auto* sharpenedPixels = static_cast<const uint8_t*>(mapped.pData);
    const std::size_t centerOffset =
        static_cast<std::size_t>(kOutputHeight / 2u) * mapped.RowPitch +
        static_cast<std::size_t>(kOutputWidth / 2u) * 4u;
    const uint8_t centerR = sharpenedPixels[centerOffset + 0u];
    const uint8_t centerG = sharpenedPixels[centerOffset + 1u];
    const uint8_t centerB = sharpenedPixels[centerOffset + 2u];
    const uint8_t centerA = sharpenedPixels[centerOffset + 3u];
    d3d.GetContext()->Unmap(stagingTexture.get(), 0);

    if (centerA != 255u ||
        static_cast<unsigned>(centerR) +
        static_cast<unsigned>(centerG) +
        static_cast<unsigned>(centerB) < 12u) {
        ars1::LogError("RLFN RCAS smoke test produced an invalid sharpened frame.");
        return false;
    }
    ars1::LogInfo("RLFN RCAS post-processing smoke test: PASS.");

    char report[192]{};
    std::snprintf(
        report, sizeof(report),
        "RLFN end-to-end pipeline PASS (%ux%u -> %ux%u, AI %.2f ms, RCAS center RGBA=%u,%u,%u,%u).",
        kSourceWidth, kSourceHeight, kOutputWidth, kOutputHeight, completedInferenceMs,
        centerR, centerG, centerB, centerA);
    ars1::LogInfo(report);
    if (reusedCachedFrame) {
        ars1::LogInfo("RLFN cached-frame presentation while inference was busy: PASS.");
    }
    return true;
}

bool RunRlfnBenchmark(
    const std::wstring& modelPath,
    ars1::RlfnExecutionProvider provider) {
    ars1::D3D11Context d3d;
    ID3D11Device* device = nullptr;
    if (provider == ars1::RlfnExecutionProvider::DirectML) {
        if (!d3d.InitializeDeviceOnly()) {
            ars1::LogError("Could not initialize D3D11 for the RLFN benchmark.");
            return false;
        }
        device = d3d.GetDevice();
    }

    ars1::RlfnRuntime runtime;
    if (!runtime.Initialize(modelPath, provider, device)) {
        return false;
    }

    ars1::LogInfo(std::string("RLFN benchmark provider: ") + runtime.GetProviderName() +
        ". Timings cover ONNX inference only; capture, staging readback, upload and presentation are excluded.");

    constexpr uint32_t x2Sizes[][2] = {
        { 240, 135 },
        { 320, 180 },
        { 480, 270 },
        { 960, 540 }, // 1080p target half-resolution
    };
    constexpr uint32_t x4Sizes[][2] = {
        { 160, 90 },
        { 240, 135 },
        { 320, 180 },
        { 480, 270 }, // 1080p target quarter-resolution
    };
    const auto& sizes = runtime.GetScale() == 2u ? x2Sizes : x4Sizes;
    for (const auto& size : sizes) {
        const uint32_t width = size[0];
        const uint32_t height = size[1];
        std::vector<float> input(static_cast<std::size_t>(width) * height * 3u);
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>((i * 37u + i / 7u) % 256u);
        }

        std::vector<float> output;
        std::string error;
        if (!runtime.Run(input.data(), width, height, output, error)) {
            ars1::LogError("RLFN benchmark warm-up failed at " +
                std::to_string(width) + "x" + std::to_string(height) + ": " + error);
            return false;
        }

        std::vector<double> samplesMs;
        samplesMs.reserve(3);
        for (int sample = 0; sample < 3; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            if (!runtime.Run(input.data(), width, height, output, error)) {
                ars1::LogError("RLFN benchmark failed at " +
                    std::to_string(width) + "x" + std::to_string(height) + ": " + error);
                return false;
            }
            const auto stop = std::chrono::steady_clock::now();
            samplesMs.push_back(
                std::chrono::duration<double, std::milli>(stop - start).count());
        }
        std::sort(samplesMs.begin(), samplesMs.end());
        const double medianMs = samplesMs[samplesMs.size() / 2u];
        char line[256]{};
        std::snprintf(line, sizeof(line),
            "RLFN benchmark %ux%u -> %ux%u: median %.2f ms, %.2f inference FPS (3 measured runs).",
            width, height, width * runtime.GetScale(), height * runtime.GetScale(), medianMs,
            medianMs > 0.0 ? 1000.0 / medianMs : 0.0);
        ars1::LogInfo(line);
    }

    ars1::LogInfo("RLFN benchmark complete. These are model-only measurements, not game FPS.");
    return true;
}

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

void ResizeClient(HWND hwnd, int width, int height) {
    if (::IsZoomed(hwnd)) ::ShowWindow(hwnd, SW_RESTORE);
    RECT wr{}, cr{};
    if (!::GetWindowRect(hwnd, &wr) || !::GetClientRect(hwnd, &cr)) return;
    ::SetWindowPos(hwnd, nullptr, 0, 0,
        width + (wr.right - wr.left - cr.right), height + (wr.bottom - wr.top - cr.bottom),
        SWP_NOMOVE | SWP_NOZORDER);
    ::Sleep(500);
}

bool ResizeTargetClientWindow(
    HWND hwnd,
    uint32_t clientWidth,
    uint32_t clientHeight,
    std::string& error) {
    error.clear();
    if (!hwnd || !::IsWindow(hwnd) || clientWidth < 320u || clientHeight < 200u) {
        error = "Dynamic resolution received an invalid game window or client size.";
        return false;
    }
    if (::IsIconic(hwnd)) {
        error = "Dynamic resolution is paused while the game window is minimized.";
        return false;
    }
    if (::IsZoomed(hwnd)) {
        error = "Dynamic resolution requires a normal resizable window, not a maximized window.";
        return false;
    }

    RECT client{};
    RECT windowRect{};
    if (!::GetClientRect(hwnd, &client) || !::GetWindowRect(hwnd, &windowRect)) {
        error = "Could not query the game window before resizing.";
        return false;
    }
    if (client.right - client.left == static_cast<LONG>(clientWidth) &&
        client.bottom - client.top == static_cast<LONG>(clientHeight)) {
        return true;
    }

    const DWORD style = static_cast<DWORD>(::GetWindowLongPtrW(hwnd, GWL_STYLE));
    const DWORD exStyle = static_cast<DWORD>(::GetWindowLongPtrW(hwnd, GWL_EXSTYLE));
    RECT frame{ 0, 0, static_cast<LONG>(clientWidth), static_cast<LONG>(clientHeight) };
    const BOOL hasMenu = ::GetMenu(hwnd) != nullptr;

    HMODULE user32 = ::GetModuleHandleW(L"user32.dll");
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    using AdjustWindowRectExForDpiFn = BOOL(WINAPI*)(LPRECT, DWORD, BOOL, DWORD, UINT);
    const auto getDpi = user32
        ? reinterpret_cast<GetDpiForWindowFn>(::GetProcAddress(user32, "GetDpiForWindow"))
        : nullptr;
    const auto adjustForDpi = user32
        ? reinterpret_cast<AdjustWindowRectExForDpiFn>(
            ::GetProcAddress(user32, "AdjustWindowRectExForDpi"))
        : nullptr;
    BOOL adjusted = FALSE;
    if (getDpi && adjustForDpi) {
        const UINT dpi = getDpi(hwnd);
        if (dpi != 0) adjusted = adjustForDpi(&frame, style, hasMenu, exStyle, dpi);
    }
    if (!adjusted) adjusted = ::AdjustWindowRectEx(&frame, style, hasMenu, exStyle);
    if (!adjusted) {
        error = "Could not calculate the game window frame for the requested client size.";
        return false;
    }

    const LONG outerWidth = frame.right - frame.left;
    const LONG outerHeight = frame.bottom - frame.top;
    HMONITOR monitor = ::MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    MONITORINFO monitorInfo{};
    monitorInfo.cbSize = sizeof(monitorInfo);
    if (!monitor || !::GetMonitorInfoW(monitor, &monitorInfo)) {
        error = "Could not identify the monitor for dynamic game resizing.";
        return false;
    }
    const RECT work = monitorInfo.rcWork;
    const LONG maxX = std::max<LONG>(work.left, work.right - outerWidth);
    const LONG maxY = std::max<LONG>(work.top, work.bottom - outerHeight);
    const LONG x = std::clamp<LONG>(windowRect.left, work.left, maxX);
    const LONG y = std::clamp<LONG>(windowRect.top, work.top, maxY);

    if (!::SetWindowPos(
            hwnd, nullptr, static_cast<int>(x), static_cast<int>(y),
            static_cast<int>(outerWidth), static_cast<int>(outerHeight),
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_ASYNCWINDOWPOS)) {
        error = "Could not queue the asynchronous game-window resize: " +
            ars1::FormatHResult(HRESULT_FROM_WIN32(::GetLastError()));
        return false;
    }
    // The request is posted to the game-owned window thread. Never synchronously
    // query for its completion from the render thread.
    return true;
}

bool HasTargetClientWindowSize(HWND hwnd, uint32_t width, uint32_t height) {
    if (!hwnd || !::IsWindow(hwnd)) return false;
    RECT client{};
    return ::GetClientRect(hwnd, &client) &&
        client.right - client.left == static_cast<LONG>(width) &&
        client.bottom - client.top == static_cast<LONG>(height);
}

bool WaitForTargetClientWindowSize(
    HWND hwnd, uint32_t width, uint32_t height,
    std::chrono::milliseconds timeout, std::string& error) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        if (!::IsWindow(hwnd)) {
            error = "The game window closed while applying the initial resolution.";
            return false;
        }
        if (HasTargetClientWindowSize(hwnd, width, height)) return true;
        ::Sleep(10);
    } while (std::chrono::steady_clock::now() < deadline);
    error = "The game did not confirm the requested client resolution before the startup timeout.";
    return false;
}

struct PendingDynamicResolutionResize {
    bool active = false;
    bool windowSizeConfirmed = false;
    bool captureSizeConfirmed = false;
    uint32_t scalePermille = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    std::chrono::steady_clock::time_point requestedAt{};
};

int Ask(const char* question, int max, int def) {
    std::cout << question << " [Enter = " << def << "]: " << std::flush;
    std::string line;
    std::getline(std::cin, line);
    const int v = std::atoi(line.c_str());
    return (v >= 1 && v <= max) ? v : def;
}

void AskOptions(ars1::AppConfig& config, int& resizeW, int& resizeH) {
    if (Ask("\nModo: 1) Quality (FSR 1)  2) Performance", 2, 1) == 2) {
        config.mode = ars1::UpscaleMode::Performance;
    }
    const int sharp = Ask("Nitidez: 1) suave  2) normal  3) forte  4) desligada", 4, 2);
    config.sharpnessStops = sharp == 1 ? 0.9f : sharp == 3 ? 0.0f : 0.4f;
    config.enableSharpen = sharp != 4;
    const int res = Ask("Tamanho do jogo: 1) manter  2) 1280x720  3) 1600x900  4) 960x540", 4, 1);
    if (res == 2) { resizeW = 1280; resizeH = 720; }
    if (res == 3) { resizeW = 1600; resizeH = 900; }
    if (res == 4) { resizeW = 960; resizeH = 540; }
    config.keepAspectRatio = Ask("Tela: 1) manter proporcao  2) esticar", 2, 1) == 1;
    config.useVSync = Ask("VSync: 1) desligado  2) ligado", 2, 2) == 2;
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
    bool d3dInteropSelfTest = false;
    bool allowExperimentalRlfn = false;
    std::wstring rlfnSelfTestModel;
    std::wstring rlfnBenchmarkModel;
    ars1::RlfnExecutionProvider rlfnSelfTestProvider = ars1::RlfnExecutionProvider::Cpu;
    bool listWindowsOnly = false;
    bool hasWindowArg = false;
    std::string windowArg;
    std::string stopEventName;
    ars1::AppConfig config;
    HWND hwndArg = nullptr;
    int resizeW = 0, resizeH = 0;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--selftest") == 0) {
            selfTest = true;
        } else if (std::strcmp(arg, "--d3dinterop-selftest") == 0) {
            d3dInteropSelfTest = true;
        } else if (std::strcmp(arg, "--experimental-rlfn") == 0) {
            allowExperimentalRlfn = true;
        } else if (std::strcmp(arg, "--dynamic-resolution") == 0) {
            config.dynamicResolutionEnabled = true;
        } else if (std::strcmp(arg, "--target-fps") == 0 && i + 1 < argc) {
            char* endPtr = nullptr;
            const unsigned long value = std::strtoul(argv[++i], &endPtr, 10);
            if (!endPtr || *endPtr != '\0' || value < 20ul || value > 240ul) {
                ars1::LogError("Invalid --target-fps value (expected 20..240).");
                return 1;
            }
            config.dynamicResolutionTargetFps = static_cast<uint32_t>(value);
        } else if (std::strcmp(arg, "--min-scale") == 0 && i + 1 < argc) {
            char* endPtr = nullptr;
            const unsigned long value = std::strtoul(argv[++i], &endPtr, 10);
            if (!endPtr || *endPtr != '\0' || value < 300ul || value > 900ul) {
                ars1::LogError("Invalid --min-scale value (expected 300..900 permille).");
                return 1;
            }
            config.dynamicResolutionMinScalePermille = static_cast<uint32_t>(value);
        } else if (std::strcmp(arg, "--rlfn-selftest") == 0 && i + 1 < argc) {
            rlfnSelfTestModel = ars1::ToWide(argv[++i]);
        } else if (std::strcmp(arg, "--rlfn-benchmark") == 0 && i + 1 < argc) {
            rlfnBenchmarkModel = ars1::ToWide(argv[++i]);
        } else if (std::strcmp(arg, "--rlfn-provider") == 0 && i + 1 < argc) {
            const char* provider = argv[++i];
            if (::_stricmp(provider, "cpu") == 0) {
                rlfnSelfTestProvider = ars1::RlfnExecutionProvider::Cpu;
            } else if (::_stricmp(provider, "dml") == 0 || ::_stricmp(provider, "directml") == 0) {
                rlfnSelfTestProvider = ars1::RlfnExecutionProvider::DirectML;
            } else {
                ars1::LogError("Unknown --rlfn-provider value; use cpu or dml.");
                return 1;
            }
        } else if (std::strcmp(arg, "--list-windows") == 0) {
            listWindowsOnly = true;
        } else if (std::strcmp(arg, "--keep-aspect") == 0) {
            config.keepAspectRatio = true;
        } else if (std::strcmp(arg, "--stretch") == 0) {
            config.keepAspectRatio = false;
        } else if (std::strcmp(arg, "--vsync") == 0) {
            config.useVSync = true;
        } else if (std::strcmp(arg, "--no-vsync") == 0) {
            config.useVSync = false;
        } else if (std::strcmp(arg, "--overlay-level") == 0 && i + 1 < argc) {
            char* endPtr = nullptr;
            const unsigned long value = std::strtoul(argv[++i], &endPtr, 10);
            if (!endPtr || *endPtr != '\0' || value > 3ul) {
                ars1::LogError("Invalid --overlay-level value (expected 0..3).");
                return 1;
            }
            config.overlayLevel = static_cast<uint32_t>(value);
            config.showOverlay = value != 0ul;
        } else if (std::strcmp(arg, "--no-cursor") == 0) {
            config.captureCursor = false;
        } else if (std::strcmp(arg, "--mode") == 0 && i + 1 < argc) {
            const char* modeStr = argv[++i];
            if (::_stricmp(modeStr, "quality") == 0 || ::_stricmp(modeStr, "fsr1") == 0) {
                config.mode = ars1::UpscaleMode::Quality;
            } else if (::_stricmp(modeStr, "performance") == 0 || ::_stricmp(modeStr, "bilinear") == 0) {
                config.mode = ars1::UpscaleMode::Performance;
            } else if (::_stricmp(modeStr, "rlfn") == 0 || ::_stricmp(modeStr, "ai") == 0 || ::_stricmp(modeStr, "rlfn-x2") == 0) {
                config.mode = ars1::UpscaleMode::Rlfn;
            } else if (::_stricmp(modeStr, "rlfn-x4") == 0) {
                config.mode = ars1::UpscaleMode::RlfnX4;
            } else {
                ars1::LogError(std::string("Unknown --mode value: ") + modeStr);
                PrintUsage();
                return 1;
            }
        } else if (std::strcmp(arg, "--profile-scale") == 0 && i + 1 < argc) {
            char* endPtr = nullptr;
            const unsigned long value = std::strtoul(argv[++i], &endPtr, 10);
            if (!endPtr || *endPtr != '\0' || value < 500ul || value > 1500ul) {
                ars1::LogError("Invalid --profile-scale value (expected 500..1500 permille).");
                return 1;
            }
            config.rlfnProfileInputScalePermille = static_cast<uint32_t>(value);
        } else if (std::strcmp(arg, "--sharpness") == 0 && i + 1 < argc) {
            char* endPtr = nullptr;
            const float val = std::strtof(argv[++i], &endPtr);
            if (!endPtr || *endPtr != '\0') {
                ars1::LogError("Invalid --sharpness value (expected float 0.0..2.0).");
                return 1;
            }
            config.sharpnessStops = std::clamp(val, 0.0f, 2.0f);
        } else if (std::strcmp(arg, "--hwnd") == 0 && i + 1 < argc) {
            hwndArg = reinterpret_cast<HWND>(static_cast<uintptr_t>(std::strtoull(argv[++i], nullptr, 10)));
        } else if (std::strcmp(arg, "--no-sharpen") == 0) {
            config.enableSharpen = false;
        } else if (std::strcmp(arg, "--resize") == 0 && i + 1 < argc) {
            if (sscanf_s(argv[++i], "%dx%d", &resizeW, &resizeH) != 2 || resizeW < 320 || resizeH < 200) {
                ars1::LogError("Use --resize LARGURAxALTURA, ex.: 1280x720");
                return 1;
            }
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

    if (!rlfnBenchmarkModel.empty()) {
        return RunRlfnBenchmark(rlfnBenchmarkModel, rlfnSelfTestProvider) ? 0 : 1;
    }

    if (!rlfnSelfTestModel.empty()) {
        ars1::D3D11Context selfTestD3d;
        ID3D11Device* d3d11Device = nullptr;
        if (rlfnSelfTestProvider == ars1::RlfnExecutionProvider::DirectML) {
            if (!selfTestD3d.InitializeDeviceOnly()) {
                ars1::LogError("Could not initialize D3D11 for the DirectML RLFN selftest.");
                return 1;
            }
            d3d11Device = selfTestD3d.GetDevice();
        }

        ars1::RlfnRuntime runtime;
        if (!runtime.Initialize(rlfnSelfTestModel, rlfnSelfTestProvider, d3d11Device)) {
            return 1;
        }

        std::vector<float> dmlCpuReference;
        ars1::RlfnRuntime cpuReference;
        if (rlfnSelfTestProvider == ars1::RlfnExecutionProvider::DirectML) {
            constexpr uint32_t dmlWidth = 32;
            constexpr uint32_t dmlHeight = 48;
            std::vector<float> dmlInput(
                static_cast<std::size_t>(dmlWidth) * dmlHeight * 3u);
            for (std::size_t i = 0; i < dmlInput.size(); ++i) {
                dmlInput[i] = static_cast<float>((i * 37u) % 256u);
            }

            // Produce a CPU reference from the exact same input so the
            // external D3D12 OrtValue path is checked for numerical parity,
            // not just tensor dimensions and finite values.
            if (!cpuReference.Initialize(
                    rlfnSelfTestModel, ars1::RlfnExecutionProvider::Cpu)) {
                ars1::LogError("Could not initialize CPU reference session for DirectML parity.");
                return 1;
            }
            std::string referenceError;
            if (!cpuReference.Run(
                    dmlInput.data(), dmlWidth, dmlHeight,
                    dmlCpuReference, referenceError)) {
                ars1::LogError("CPU reference inference failed: " + referenceError);
                return 1;
            }

            std::vector<float> dmlOutput;
            std::string dmlError;
            if (!runtime.RunD3D12Buffers(
                    dmlInput, dmlWidth, dmlHeight, dmlOutput, dmlError)) {
                ars1::LogError(dmlError);
                return 1;
            }
            const std::size_t expectedDmlOutput =
                static_cast<std::size_t>(dmlWidth) * runtime.GetScale() *
                static_cast<std::size_t>(dmlHeight) * runtime.GetScale() * 3u;
            if (dmlOutput.size() != expectedDmlOutput ||
                !std::all_of(dmlOutput.begin(), dmlOutput.end(),
                    [](float value) { return std::isfinite(value); })) {
                ars1::LogError("DML external D3D12 tensor-buffer test returned invalid output.");
                return 1;
            }
            if (!CheckRlfnTensorParity(
                    dmlCpuReference, dmlOutput, "DML external D3D12 tensor-buffer")) {
                return 1;
            }
            ars1::LogInfo("DML external D3D12 tensor-buffer test PASS.");
        }
        ars1::RlfnWorker worker;
        if (!worker.Start(&runtime)) {
            ars1::LogError("Could not start RLFN worker for native smoke test.");
            return 1;
        }

        constexpr uint32_t testSizes[][2] = {
            { 32, 48 },
            { 64, 64 },
            { 48, 80 },
            { 160, 90 },  // bounded representative inference for the DML software runner
            { 480, 270 }, // retained for CPU tests; native benchmark covers larger DML inputs
        };
        const std::size_t testSizeCount =
            rlfnSelfTestProvider == ars1::RlfnExecutionProvider::DirectML ? 4u : 5u;
        for (std::size_t testIndex = 0; testIndex < testSizeCount; ++testIndex) {
            const auto& size = testSizes[testIndex];
            const uint32_t testWidth = size[0];
            const uint32_t testHeight = size[1];
            std::vector<float> input(static_cast<std::size_t>(testWidth) * testHeight * 3u);
            for (std::size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<float>((i * 37u) % 256u);
            }
            std::vector<float> submission = input;
            const auto testCapturedAt = std::chrono::steady_clock::now() -
                std::chrono::milliseconds(250);
            if (!worker.Submit(
                    std::move(submission), testWidth, testHeight, testCapturedAt)) {
                ars1::LogError("RLFN worker refused a frame while idle.");
                worker.Stop();
                return 1;
            }
            if (worker.Submit(input, testWidth, testHeight)) {
                ars1::LogError("RLFN worker accepted a second frame while one was pending.");
                worker.Stop();
                return 1;
            }

            std::vector<uint8_t> outputRgba;
            uint32_t completedWidth = 0, completedHeight = 0;
            std::string error;
            double elapsedMs = 0.0;
            double inferenceMs = 0.0;
            double outputConvertMs = 0.0;
            std::chrono::steady_clock::time_point completedCapturedAt{};
            std::vector<float> recycledInput;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(3);
            bool completed = false;
            while (std::chrono::steady_clock::now() < deadline) {
                if (worker.TryTakeCompleted(
                        outputRgba, completedWidth, completedHeight, error, elapsedMs,
                        inferenceMs, outputConvertMs, completedCapturedAt, &recycledInput)) {
                    completed = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!completed || !error.empty()) {
                ars1::LogError(error.empty() ? "RLFN worker smoke test timed out." : error);
                worker.Stop();
                return 1;
            }
            if (!std::isfinite(elapsedMs) || !std::isfinite(inferenceMs) ||
                !std::isfinite(outputConvertMs) || inferenceMs < 0.0 ||
                outputConvertMs < 0.0 ||
                inferenceMs + outputConvertMs > elapsedMs + 1.0) {
                ars1::LogError("RLFN worker returned invalid or inconsistent stage timings.");
                worker.Stop();
                return 1;
            }
            ars1::LogInfo(
                "RLFN worker stage timing: inference=" + std::to_string(inferenceMs) +
                " ms, output conversion=" + std::to_string(outputConvertMs) +
                " ms, total worker=" + std::to_string(elapsedMs) + " ms.");

            const uint32_t outputWidth = testWidth * runtime.GetScale();
            const uint32_t outputHeight = testHeight * runtime.GetScale();
            const std::size_t expectedRgbaBytes =
                static_cast<std::size_t>(outputWidth) * outputHeight * 4u;
            bool alphaValid = outputRgba.size() == expectedRgbaBytes;
            for (std::size_t i = 3u; alphaValid && i < outputRgba.size(); i += 4u) {
                alphaValid = outputRgba[i] == 255u;
            }
            if (completedWidth != testWidth || completedHeight != testHeight ||
                outputRgba.size() != expectedRgbaBytes || !alphaValid ||
                recycledInput != input || completedCapturedAt != testCapturedAt) {
                ars1::LogError("RLFN worker returned an invalid RGBA8 model-scale output.");
                worker.Stop();
                return 1;
            }
            if (rlfnSelfTestProvider == ars1::RlfnExecutionProvider::DirectML) {
                std::vector<float> cpuExpected;
                if (testIndex == 0) {
                    cpuExpected = dmlCpuReference;
                } else {
                    std::string cpuError;
                    if (!cpuReference.Run(
                            input.data(), testWidth, testHeight,
                            cpuExpected, cpuError)) {
                        ars1::LogError("CPU reference inference failed: " + cpuError);
                        worker.Stop();
                        return 1;
                    }
                }
                if (!CheckRlfnRgbaParity(
                        cpuExpected, outputRgba, outputWidth, outputHeight,
                        "DirectML worker")) {
                    worker.Stop();
                    return 1;
                }
            }
            char result[160]{};
            std::snprintf(result, sizeof(result),
                "RLFN worker smoke test PASS (%ux%u -> %ux%u, %.2f ms).",
                testWidth, testHeight, testWidth * runtime.GetScale(),
                testHeight * runtime.GetScale(), elapsedMs);
            ars1::LogInfo(result);
        }
        worker.Stop();
        ars1::LogInfo(std::string("RLFN native worker tests passed using ") +
                      runtime.GetProviderName() + ".");
        if (rlfnSelfTestProvider == ars1::RlfnExecutionProvider::DirectML &&
            !RunRlfnPipelineSmokeTest(rlfnSelfTestModel)) {
            return 1;
        }
        return 0;
    }

    if (selfTest) {
        const bool shadersPassed = ars1::ShaderLibrary::RunSelfTest();
        const bool pipelineHelpersPassed =
            shadersPassed && RunRlfnFreshnessSelfTest();
        return pipelineHelpersPassed ? 0 : 1;
    }

    if (d3dInteropSelfTest) {
        return ars1::RunD3DInteropSelfTest() ? 0 : 1;
    }

    if (ars1::IsRlfnMode(config.mode) && !allowExperimentalRlfn) {
        ars1::LogError("RLFN is experimental. Start it from the launcher confirmation or pass --experimental-rlfn explicitly.");
        return 2;
    }

    const auto windows = ars1::WindowEnumerator::Enumerate();
    if (listWindowsOnly) {
        PrintWindowList(windows);
        return 0;
    }

    std::size_t selectedIndex = 0;
    if (hwndArg) {
        while (selectedIndex < windows.size() && windows[selectedIndex].hwnd != hwndArg) ++selectedIndex;
        if (selectedIndex == windows.size()) {
            ars1::LogError("A janela escolhida nao existe mais.");
            return 1;
        }
    } else if (hasWindowArg) {
        if (!FindWindowByArg(windows, windowArg, selectedIndex)) {
            ars1::LogError("No matching window found for: " + windowArg);
            PrintWindowList(windows);
            return 1;
        }
    } else {
        if (!SelectWindowInteractive(windows, selectedIndex)) {
            return 0;
        }
        AskOptions(config, resizeW, resizeH);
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

    if (resizeW > 0) ResizeClient(target.hwnd, resizeW, resizeH);

    ars1::OutputWindow outputWindow;
    if (!outputWindow.Create(::GetModuleHandleW(nullptr), target.hwnd)) {
        return 1;
    }

    ars1::D3D11Context d3d;
    if (!d3d.Initialize(outputWindow.GetHwnd(), outputWindow.GetWidth(), outputWindow.GetHeight())) {
        return 1;
    }

    ars1::PerformanceOverlay performanceOverlay;
    if (config.overlayLevel > 0 && !performanceOverlay.Initialize(
            ::GetModuleHandleW(nullptr), outputWindow.GetMonitorRect(),
            GetWindowProcessIdSafe(target.hwnd), config.overlayLevel)) {
        ars1::LogInfo("Performance overlay could not initialize; upscaling will continue without it.");
    }

    ars1::UpscalerPipeline pipeline;
    if (!pipeline.Initialize(d3d.GetDevice(), d3d.GetLinearClampSampler())) {
        return 1;
    }
    if (ars1::IsRlfnMode(config.mode)) {
        const bool useX4Model = config.mode == ars1::UpscaleMode::RlfnX4;
        const std::wstring modelPath = GetRlfnModelPath(useX4Model);
        bool rlfnReady = !modelPath.empty() &&
            ::GetFileAttributesW(modelPath.c_str()) != INVALID_FILE_ATTRIBUTES;
        if (!rlfnReady) {
            ars1::LogError(useX4Model
                ? "RLFN x4 model not found. Expected models\\rlfn_ntire_x4.onnx beside ARS1.exe."
                : "RLFN-S x2 model not found. Expected models\\rlfn_s_x2.onnx beside ARS1.exe.");
        } else {
            rlfnReady = pipeline.InitializeRlfn(
                modelPath, ars1::RlfnExecutionProvider::DirectML);
            if (!rlfnReady) {
                ars1::LogError("Could not initialize the RLFN DirectML backend on the default GPU.");
            }
        }

        // Missing model, unsupported adapter, or DirectML initialization
        // failure must not leave the selected game without an image.
        if (!rlfnReady) {
            config.mode = ars1::UpscaleMode::Quality;
            ars1::LogInfo("RLFN unavailable; continuing with the FSR1 quality path.");
        }
    }

    // Dynamic resolution changes only the game's window client size. FAS1
    // keeps presenting into the fixed-size output window, so the player sees a
    // stable fullscreen image while the game's render workload is adjusted.
    ars1::DynamicResolutionController dynamicResolution;
    uint32_t dynamicResolutionClientWidth = 0;
    uint32_t dynamicResolutionClientHeight = 0;
    PendingDynamicResolutionResize pendingDynamicResize{};
    const uint32_t dynamicResolutionOutputWidth = outputWindow.GetWidth();
    const uint32_t dynamicResolutionOutputHeight = outputWindow.GetHeight();
    if (config.dynamicResolutionEnabled) {
        RECT gameClient{};
        if (!::GetClientRect(target.hwnd, &gameClient) ||
            gameClient.right <= 0 || gameClient.bottom <= 0 ||
            dynamicResolutionOutputWidth == 0u || dynamicResolutionOutputHeight == 0u) {
            config.dynamicResolutionEnabled = false;
            ars1::LogInfo("Dynamic resolution disabled: could not determine the current game/output dimensions.");
        } else {
            dynamicResolutionClientWidth = static_cast<uint32_t>(gameClient.right - gameClient.left);
            dynamicResolutionClientHeight = static_cast<uint32_t>(gameClient.bottom - gameClient.top);
            // Round upward so common 2/3 and 7/12 window profiles map back
            // to the exact even client dimensions they started with.
            const uint64_t scaleX =
                (static_cast<uint64_t>(dynamicResolutionClientWidth) * 1000ull +
                 dynamicResolutionOutputWidth - 1u) / dynamicResolutionOutputWidth;
            const uint64_t scaleY =
                (static_cast<uint64_t>(dynamicResolutionClientHeight) * 1000ull +
                 dynamicResolutionOutputHeight - 1u) / dynamicResolutionOutputHeight;
            const uint32_t initialScale = static_cast<uint32_t>(
                std::min<uint64_t>(std::min(scaleX, scaleY), 1000ull));

            ars1::DynamicResolutionConfig dynamicConfig{};
            dynamicConfig.targetFps = config.dynamicResolutionTargetFps;
            dynamicConfig.minScalePermille = config.dynamicResolutionMinScalePermille;
            dynamicConfig.maxScalePermille = 1000u;
            dynamicConfig.stepPermille = 50u;
            dynamicConfig.downscaleThresholdPermille = 920u;
            dynamicConfig.upscaleThresholdPermille = 980u;
            dynamicConfig.downscaleConfirmSamples = 3u;
            dynamicConfig.upscaleConfirmSamples = 6u;
            dynamicConfig.changeCooldown = std::chrono::milliseconds(3500);

            // Never enlarge a game that already starts below the quality-first
            // floor. In that case, its current size becomes the session floor.
            dynamicConfig.minScalePermille = std::min(
                dynamicConfig.minScalePermille, initialScale);
            const uint32_t clampedInitialScale = std::clamp(
                initialScale, dynamicConfig.minScalePermille, dynamicConfig.maxScalePermille);
            uint32_t normalizedWidth = 0;
            uint32_t normalizedHeight = 0;
            std::string resizeError;
            bool initialSizeReady = ars1::ComputeDynamicResolutionSize(
                dynamicResolutionOutputWidth, dynamicResolutionOutputHeight,
                clampedInitialScale, normalizedWidth, normalizedHeight);
            if (initialSizeReady &&
                (normalizedWidth != dynamicResolutionClientWidth ||
                 normalizedHeight != dynamicResolutionClientHeight)) {
                initialSizeReady = ResizeTargetClientWindow(
                    target.hwnd, normalizedWidth, normalizedHeight, resizeError) &&
                    WaitForTargetClientWindowSize(
                        target.hwnd, normalizedWidth, normalizedHeight,
                        std::chrono::milliseconds(2000), resizeError);
            }

            if (!initialSizeReady || !dynamicResolution.Configure(
                    dynamicConfig, clampedInitialScale)) {
                config.dynamicResolutionEnabled = false;
                ars1::LogInfo(
                    "Dynamic resolution disabled during initialization: " +
                    (resizeError.empty()
                        ? std::string("invalid initial window scale or configuration.")
                        : resizeError));
            } else {
                dynamicResolutionClientWidth = normalizedWidth;
                dynamicResolutionClientHeight = normalizedHeight;
                ars1::LogInfo(
                    "Dynamic resolution enabled: target " +
                    std::to_string(dynamicResolution.GetTargetFps()) +
                    " captured FPS, game window " +
                    std::to_string(dynamicResolutionClientWidth) + "x" +
                    std::to_string(dynamicResolutionClientHeight) +
                    ", starting scale " +
                    std::to_string(dynamicResolution.GetCurrentScalePermille() / 10.0) +
                    "%, minimum scale " +
                    std::to_string(dynamicResolution.GetMinimumScalePermille() / 10.0) +
                    "%. Resize steps are 5%, with hysteresis and a 2.5 s cooldown.");
            }
        }
    }

    ars1::CaptureSession capture;
    if (!capture.Start(
            target.hwnd,
            d3d.GetDevice(),
            d3d.GetContext(),
            d3d.GetWinRTDevice(),
            false)) { // o cursor e desenhado por nos
        return 1;
    }

    ars1::CursorOverlay cursor;
    if (config.captureCursor && !cursor.Initialize(d3d.GetDevice())) {
        ars1::LogError("Nao foi possivel iniciar o cursor alinhado.");
        return 1;
    }

    // The GUI launcher owns Ctrl+Alt+S when it provides a named stop event.
    // Standalone ARS1 sessions register the hotkey themselves.
    const bool stopHotkeyOwnedByLauncher = !stopEventName.empty();
    const bool stopHotkeyOk = stopHotkeyOwnedByLauncher || ::RegisterHotKey(
        nullptr, ars1::kHotkeyStopId, ars1::kHotkeyStopMods, ars1::kHotkeyStopKey) != FALSE;
    const bool overlayHotkeyOk = ::RegisterHotKey(
        nullptr, ars1::kHotkeyOverlayId, ars1::kHotkeyOverlayMods, ars1::kHotkeyOverlayKey) != FALSE;

    if (!stopHotkeyOk) {
        ars1::LogInfo("Warning: Could not register hotkey Ctrl+Alt+S (already in use). Use Ctrl+C.");
    }
    if (!overlayHotkeyOk) {
        ars1::LogInfo("Warning: Could not register hotkey Ctrl+Shift+O (already in use).");
    }

    ars1::LogInfo(
        std::string("Running fullscreen (") +
        std::to_string(outputWindow.GetWidth()) + "x" +
        std::to_string(outputWindow.GetHeight()) +
        ", mode=" + (config.mode == ars1::UpscaleMode::Quality ? "Quality (FSR 1)" :
         config.mode == ars1::UpscaleMode::Rlfn ? "RLFN-S x2 (DirectML)" :
         config.mode == ars1::UpscaleMode::RlfnX4 ? "RLFN NTIRE x4 (DirectML)" : "Performance (Bilinear+RCAS)") +
        ", aspect=" + (config.keepAspectRatio ? "keep" : "fill") +
        ", sharpness=" + std::to_string(config.sharpnessStops) +
        ", tearing=" + (d3d.IsTearingSupported() ? "yes" : "no") +
        ").");
    ars1::LogInfo(">>> Press Ctrl+Alt+S at any time to STOP upscaling and return to the launcher. <<<");

    HANDLE frameLatencyHandle = config.useVSync ? d3d.GetFrameLatencyWaitableObject() : nullptr;
    auto fpsWindowStart = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point lastSuccessfulPresent{};
    std::vector<double> presentIntervalsMs;
    presentIntervalsMs.reserve(256u);
    uint64_t framesInWindow = 0;
    uint64_t captureFramesInWindow = 0;
    uint64_t captureQueueDroppedFramesInWindow = 0;
    uint64_t aiFramesInWindow = 0;
    uint64_t renderAttemptsInWindow = 0;
    uint64_t renderFailuresInWindow = 0;
    uint64_t focusSkipLoopsInWindow = 0;
    uint64_t noImageSkipLoopsInWindow = 0;
    uint64_t presentFailuresInWindow = 0;
    uint64_t occludedPresentsInWindow = 0;
    uint64_t totalPresentFailures = 0;
    bool focusStateKnown = false;
    bool previousTargetForeground = false;
    double workerMsTotal = 0.0;
    double inferenceMsTotal = 0.0;
    double outputConvertMsTotal = 0.0;
    double readbackMsTotal = 0.0;
    double uploadMsTotal = 0.0;
    uint64_t workerSamples = 0;
    uint64_t inferenceSamples = 0;
    uint64_t outputConvertSamples = 0;
    uint64_t readbackSamples = 0;
    uint64_t uploadSamples = 0;
    ars1::FrameTimings timings{};
    winrt::com_ptr<ID3D11ShaderResourceView> lastSrv;
    uint32_t lastW = 0, lastH = 0;
    bool shown = false;
    bool pendingRedraw = false;
    bool warned = false;
    ::timeBeginPeriod(1);
    ::SetForegroundWindow(target.hwnd);

    while (!g_stopRequested.load(std::memory_order_acquire) && !capture.IsTargetClosed()) {
        // Wait on capture, optional DXGI latency and launcher-stop events instead
        // of polling every 4 ms. RLFN keeps a short timeout because its worker and
        // D3D11 readback queries do not expose a shared wake event yet.
        const bool waitForFrameSlot = frameLatencyHandle && pendingRedraw;
        HANDLE waitHandles[3]{};
        DWORD waitHandleCount = 0;
        waitHandles[waitHandleCount++] = capture.GetFrameEvent();

        DWORD frameLatencyIndex = MAXDWORD;
        if (waitForFrameSlot) {
            frameLatencyIndex = waitHandleCount;
            waitHandles[waitHandleCount++] = frameLatencyHandle;
        }

        DWORD stopEventIndex = MAXDWORD;
        if (g_externalStopEvent) {
            stopEventIndex = waitHandleCount;
            waitHandles[waitHandleCount++] = g_externalStopEvent;
        }

        const DWORD waitTimeoutMs = ars1::IsRlfnMode(config.mode) ? 8u : 50u;
        const DWORD waitResult = ::MsgWaitForMultipleObjects(
            waitHandleCount, waitHandles, FALSE, waitTimeoutMs, QS_ALLINPUT);
        if (stopEventIndex != MAXDWORD &&
            waitResult == WAIT_OBJECT_0 + stopEventIndex) {
            break;
        }
        if (waitForFrameSlot && waitResult == WAIT_FAILED) {
            ars1::LogInfo("DXGI frame-latency wait failed; falling back to standard VSync pacing.");
            frameLatencyHandle = nullptr;
        }
        bool frameSlotReady = !frameLatencyHandle;
        if (frameLatencyHandle && waitForFrameSlot) {
            frameSlotReady = waitResult == WAIT_OBJECT_0 + frameLatencyIndex ||
                ::WaitForSingleObject(frameLatencyHandle, 0) == WAIT_OBJECT_0;
        }

        MSG msg{};
        while (::PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                g_stopRequested.store(true, std::memory_order_release);
                break;
            }
            if (msg.message == WM_HOTKEY) {
                if (msg.wParam == ars1::kHotkeyStopId) {
                    ars1::LogInfo("Stop hotkey pressed (Ctrl+Alt+S).");
                    g_stopRequested.store(true, std::memory_order_release);
                    break;
                }
                if (msg.wParam == ars1::kHotkeyOverlayId) {
                    config.showOverlay = !config.showOverlay;
                    if (config.showOverlay && shown) performanceOverlay.Show();
                    else performanceOverlay.Hide();
                    ars1::LogInfo(std::string("Overlay toggled: ") + (config.showOverlay ? "ON" : "OFF"));
                }
            }
            ::TranslateMessage(&msg);
            ::DispatchMessageW(&msg);
        }

        if (g_stopRequested.load(std::memory_order_acquire) || capture.IsTargetClosed()) {
            break;
        }

        if (pendingDynamicResize.active) {
            const auto resizePollNow = std::chrono::steady_clock::now();
            pendingDynamicResize.windowSizeConfirmed = HasTargetClientWindowSize(
                target.hwnd, pendingDynamicResize.width, pendingDynamicResize.height);

            // Do not commit on GetClientRect alone. Wait for a fresh WGC frame at
            // the requested dimensions so only one resize can be in flight while
            // the game's swapchain and the capture frame pool are rebuilding.
            if (resizePollNow - pendingDynamicResize.requestedAt >=
                std::chrono::seconds(12)) {
                RECT actualClient{};
                if (::GetClientRect(target.hwnd, &actualClient) &&
                    actualClient.right > actualClient.left &&
                    actualClient.bottom > actualClient.top) {
                    dynamicResolutionClientWidth =
                        static_cast<uint32_t>(actualClient.right - actualClient.left);
                    dynamicResolutionClientHeight =
                        static_cast<uint32_t>(actualClient.bottom - actualClient.top);
                }
                pendingDynamicResize = {};
                dynamicResolution.Disable();
                config.dynamicResolutionEnabled = false;
                ars1::LogInfo(
                    "Dynamic resolution disabled safely: the game did not produce a "
                    "confirmed capture at the requested size within 12 seconds. "
                    "The last displayed capture was kept.");
            }
        }

        // Drain the small WGC frame queue and keep only its newest image. The
        // capture path copies each acquired surface into an FAS1-owned texture,
        // so releasing intermediate frames is safe and prevents stale-frame lag.
        ars1::CapturedFrame frame;
        uint64_t acquiredFramesThisPoll = 0;
        while (capture.TryAcquireFrame(frame)) {
            if (acquiredFramesThisPoll > 0) {
                ++captureQueueDroppedFramesInWindow;
            }
            lastSrv.copy_from(frame.srv);
            lastW = frame.width;
            lastH = frame.height;
            if (pendingDynamicResize.active &&
                frame.width == pendingDynamicResize.width &&
                frame.height == pendingDynamicResize.height) {
                pendingDynamicResize.captureSizeConfirmed = true;
            }
            pendingRedraw = true;
            pipeline.NotifyNewSourceFrame(frame.capturedAt);
            ++captureFramesInWindow;
            ++acquiredFramesThisPoll;
            capture.ReleaseFrame(frame);
        }
        if (pendingDynamicResize.active &&
            pendingDynamicResize.windowSizeConfirmed &&
            pendingDynamicResize.captureSizeConfirmed) {
            dynamicResolution.Commit(
                pendingDynamicResize.scalePermille, std::chrono::steady_clock::now());
            dynamicResolutionClientWidth = pendingDynamicResize.width;
            dynamicResolutionClientHeight = pendingDynamicResize.height;
            pendingDynamicResize = {};
            lastSuccessfulPresent = {};
            ars1::LogInfo(
                "Dynamic resolution fully confirmed: game window and fresh capture are " +
                std::to_string(dynamicResolutionClientWidth) + "x" +
                std::to_string(dynamicResolutionClientHeight) + ".");
        }

        // A capture can arrive while we were waiting without the DXGI handle
        // in the wait set. Consume its signal only now that a redraw is pending.
        if (frameLatencyHandle && !waitForFrameSlot && pendingRedraw) {
            frameSlotReady =
                ::WaitForSingleObject(frameLatencyHandle, 0) == WAIT_OBJECT_0;
        }

        // Fora do jogo (Alt+Tab): esconde a imagem e devolve o mouse.
        const HWND fg = ::GetForegroundWindow();
        const bool targetForeground = IsTargetProcessForeground(fg, target.hwnd);
        if (!focusStateKnown || targetForeground != previousTargetForeground) {
            ars1::LogInfo(
                std::string("Focus gate: target process ") +
                (targetForeground ? "foreground/accepted; " : "background/rejected; ") +
                "target=" + DescribeWindowForLog(target.hwnd) +
                " foreground=" + DescribeWindowForLog(fg));
            focusStateKnown = true;
            previousTargetForeground = targetForeground;
        }
        if (!targetForeground) {
            ++focusSkipLoopsInWindow;
            pendingRedraw = false;
            lastSuccessfulPresent = {};
            if (shown) {
                outputWindow.Hide();
                performanceOverlay.Hide();
                cursor.Release();
                shown = false;
            }
        } else {
            // A quiet scene can legitimately stop producing WGC callbacks.
            // Silence alone is not evidence that the capture frame pool is broken.
            if (lastSrv) {
                if (!shown) {
                    outputWindow.Show();
                    shown = true;
                    pendingRedraw = true;
                    if (config.showOverlay && config.overlayLevel > 0) performanceOverlay.Show();
                }
                if (config.captureCursor && cursor.Update(target.hwnd)) pendingRedraw = true;
                if (ars1::IsRlfnMode(config.mode) && pipeline.NeedsRlfnPump()) pendingRedraw = true;
                if (pendingRedraw && frameSlotReady) {
                    pendingRedraw = false;
                    ++renderAttemptsInWindow;
                    const ars1::ViewportRect dstVp = outputWindow.ComputeViewportRect(
                        lastW, lastH, config.keepAspectRatio);
                    if (!warned && lastW >= static_cast<uint32_t>(dstVp.width)) {
                        ars1::LogInfo("AVISO: o jogo ja esta no tamanho da tela, nao ha upscaling. "
                                      "Use modo janela em resolucao menor.");
                        warned = true;
                    }
                    const bool renderOk = pipeline.RenderFrame(
                        d3d.GetContext(), lastSrv.get(), lastW, lastH,
                        d3d.GetBackBufferRtv(), d3d.GetSwapChainWidth(), d3d.GetSwapChainHeight(),
                        dstVp, config, timings);
                    if (renderOk) {
                        if (timings.aiFrameProduced) {
                            ++aiFramesInWindow;
                        }
                        // These timings are sparse: worker/upload values exist
                        // only when an AI result completes, while readback is
                        // reported when a staging slot is actually mapped.
                        if (timings.aiMs > 0.0) {
                            workerMsTotal += timings.aiMs;
                            ++workerSamples;
                        }
                        if (timings.aiInferenceMs > 0.0) {
                            inferenceMsTotal += timings.aiInferenceMs;
                            ++inferenceSamples;
                        }
                        if (timings.aiConvertMs > 0.0) {
                            outputConvertMsTotal += timings.aiConvertMs;
                            ++outputConvertSamples;
                        }
                        if (timings.aiReadbackMs > 0.0) {
                            readbackMsTotal += timings.aiReadbackMs;
                            ++readbackSamples;
                        }
                        if (timings.aiUploadMs > 0.0) {
                            uploadMsTotal += timings.aiUploadMs;
                            ++uploadSamples;
                        }
                        cursor.Draw(d3d.GetContext(), d3d.GetBackBufferRtv(), d3d.GetLinearClampSampler(), dstVp);
                        const HRESULT hr = d3d.Present(config.useVSync);
                        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
                            const HRESULT removedReason = d3d.GetDevice()
                                ? d3d.GetDevice()->GetDeviceRemovedReason() : E_FAIL;
                            ars1::LogError(
                                "D3D11 device lost during Present: " + ars1::FormatHResult(hr) +
                                ", device reason: " + ars1::FormatHResult(removedReason));
                            break;
                        }
                        if (hr == DXGI_STATUS_OCCLUDED) {
                            ++occludedPresentsInWindow;
                        } else if (FAILED(hr)) {
                            ++presentFailuresInWindow;
                            ++totalPresentFailures;
                            if (totalPresentFailures == 1 || (totalPresentFailures % 120u) == 0u) {
                                ars1::LogError("D3D11 Present failed: " + ars1::FormatHResult(hr));
                            }
                        } else {
                            const auto presentAt = std::chrono::steady_clock::now();
                            if (lastSuccessfulPresent.time_since_epoch().count() != 0) {
                                const double intervalMs = std::chrono::duration<double, std::milli>(
                                    presentAt - lastSuccessfulPresent).count();
                                if (std::isfinite(intervalMs) && intervalMs > 0.0 &&
                                    intervalMs <= 5000.0) {
                                    presentIntervalsMs.push_back(intervalMs);
                                }
                            }
                            lastSuccessfulPresent = presentAt;
                            ++framesInWindow;
                        }
                    } else {
                        ++renderFailuresInWindow;
                    }
                }
            } else {
                ++noImageSkipLoopsInWindow;
            }
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsedSec = std::chrono::duration<double>(now - fpsWindowStart).count();
        if (elapsedSec >= 1.0) {
            timings.outputFps = static_cast<double>(framesInWindow) / elapsedSec;
            const double captureFps = static_cast<double>(captureFramesInWindow) / elapsedSec;
            const double aiFps = static_cast<double>(aiFramesInWindow) / elapsedSec;

            if (dynamicResolution.IsEnabled() &&
                (pendingDynamicResize.active || !targetForeground)) {
                // Reset hysteresis while a resize is pending or the game is in
                // the background. Apply only one confirmed transition at a time.
                (void)dynamicResolution.Observe(0.0, now);
            } else if (dynamicResolution.IsEnabled()) {
                RECT actualClient{};
                if (!::GetClientRect(target.hwnd, &actualClient) ||
                    actualClient.right - actualClient.left !=
                        static_cast<LONG>(dynamicResolutionClientWidth) ||
                    actualClient.bottom - actualClient.top !=
                        static_cast<LONG>(dynamicResolutionClientHeight)) {
                    dynamicResolution.Disable();
                    config.dynamicResolutionEnabled = false;
                    ars1::LogInfo(
                        "Dynamic resolution disabled: the game changed its client size "
                        "externally or did not retain the last requested size.");
                } else {
                    const uint32_t nextScale = dynamicResolution.Observe(captureFps, now);
                    if (nextScale != dynamicResolution.GetCurrentScalePermille()) {
                        uint32_t nextWidth = 0;
                        uint32_t nextHeight = 0;
                        std::string resizeError;
                        const bool dimensionsValid = ars1::ComputeDynamicResolutionSize(
                            dynamicResolutionOutputWidth, dynamicResolutionOutputHeight,
                            nextScale, nextWidth, nextHeight);
                        const bool resizeQueued = dimensionsValid &&
                            ResizeTargetClientWindow(
                                target.hwnd, nextWidth, nextHeight, resizeError);
                        if (!resizeQueued) {
                            dynamicResolution.Disable();
                            config.dynamicResolutionEnabled = false;
                            ars1::LogInfo(
                                "Dynamic resolution disabled: could not queue the next window size" +
                                (resizeError.empty() ? std::string(".") : ": " + resizeError));
                        } else if (nextWidth == dynamicResolutionClientWidth &&
                                   nextHeight == dynamicResolutionClientHeight) {
                            dynamicResolution.Commit(nextScale, now);
                        } else {
                            pendingDynamicResize.active = true;
                            pendingDynamicResize.scalePermille = nextScale;
                            pendingDynamicResize.width = nextWidth;
                            pendingDynamicResize.height = nextHeight;
                            pendingDynamicResize.requestedAt = now;
                            ars1::LogInfo(
                                "Dynamic resolution resize queued asynchronously: " +
                                std::to_string(nextWidth) + "x" +
                                std::to_string(nextHeight) + " (" +
                                std::to_string(nextScale / 10.0) +
                                "%); waiting for the game to confirm it.");
                        }
                    }
                }
            }

            double frameTimeAverageMs = 0.0;
            double frameTimeP95Ms = 0.0;
            double frameTimeMaxMs = 0.0;
            if (!presentIntervalsMs.empty()) {
                std::sort(presentIntervalsMs.begin(), presentIntervalsMs.end());
                double intervalTotalMs = 0.0;
                for (const double intervalMs : presentIntervalsMs) {
                    intervalTotalMs += intervalMs;
                }
                frameTimeAverageMs =
                    intervalTotalMs / static_cast<double>(presentIntervalsMs.size());
                const std::size_t p95Index = std::min(
                    presentIntervalsMs.size() - 1u,
                    static_cast<std::size_t>(std::ceil(
                        static_cast<double>(presentIntervalsMs.size()) * 0.95)) - 1u);
                frameTimeP95Ms = presentIntervalsMs[p95Index];
                frameTimeMaxMs = presentIntervalsMs.back();
            }
            const double aiOutputAgeMs = ars1::IsRlfnMode(config.mode)
                ? pipeline.GetRlfnOutputAgeMs() : -1.0;
            char aiAgeLabel[32]{};
            if (aiOutputAgeMs >= 0.0) {
                std::snprintf(aiAgeLabel, sizeof(aiAgeLabel), "%.0f ms", aiOutputAgeMs);
            } else {
                std::snprintf(aiAgeLabel, sizeof(aiAgeLabel), "n/a");
            }
            const auto formatAverageMs = [](char* destination, size_t capacity,
                                              double total, uint64_t samples) {
                if (samples == 0) {
                    std::snprintf(destination, capacity, "n/a");
                } else {
                    std::snprintf(destination, capacity, "%.1f", total / static_cast<double>(samples));
                }
            };
            char workerLabel[24]{};
            char inferenceLabel[24]{};
            char convertLabel[24]{};
            char readbackLabel[24]{};
            char uploadLabel[24]{};
            formatAverageMs(workerLabel, sizeof(workerLabel), workerMsTotal, workerSamples);
            formatAverageMs(inferenceLabel, sizeof(inferenceLabel), inferenceMsTotal, inferenceSamples);
            formatAverageMs(convertLabel, sizeof(convertLabel), outputConvertMsTotal, outputConvertSamples);
            formatAverageMs(readbackLabel, sizeof(readbackLabel), readbackMsTotal, readbackSamples);
            formatAverageMs(uploadLabel, sizeof(uploadLabel), uploadMsTotal, uploadSamples);

            char statsBuf[800]{};
            std::snprintf(
                statsBuf,
                sizeof(statsBuf),
                "Present FPS: %.1f | Capture FPS: %.1f | AI FPS: %.2f | AI age: %s | Frame time avg/P95/max: %.2f/%.2f/%.2f ms | Capture queue drops: %llu | Render: %llu/%llu fail | focus-skip loops: %llu | no-image loops: %llu | Present fail: %llu | occluded: %llu | worker avg: %s ms (%llu) | infer avg: %s ms (%llu) | convert avg: %s ms (%llu) | readback avg: %s ms (%llu) | upload-call avg: %s ms (%llu) | GPU: %.2f ms",
                timings.outputFps,
                captureFps,
                aiFps,
                aiAgeLabel,
                frameTimeAverageMs,
                frameTimeP95Ms,
                frameTimeMaxMs,
                static_cast<unsigned long long>(captureQueueDroppedFramesInWindow),
                static_cast<unsigned long long>(renderAttemptsInWindow),
                static_cast<unsigned long long>(renderFailuresInWindow),
                static_cast<unsigned long long>(focusSkipLoopsInWindow),
                static_cast<unsigned long long>(noImageSkipLoopsInWindow),
                static_cast<unsigned long long>(presentFailuresInWindow),
                static_cast<unsigned long long>(occludedPresentsInWindow),
                workerLabel, static_cast<unsigned long long>(workerSamples),
                inferenceLabel, static_cast<unsigned long long>(inferenceSamples),
                convertLabel, static_cast<unsigned long long>(outputConvertSamples),
                readbackLabel, static_cast<unsigned long long>(readbackSamples),
                uploadLabel, static_cast<unsigned long long>(uploadSamples),
                timings.totalGpuMs);
            ars1::LogInfo(statsBuf);
            if (config.overlayLevel > 0) {
                ars1::PerformanceOverlayStats overlayStats{};
                overlayStats.outputFps = timings.outputFps;
                overlayStats.frameTimeMs = frameTimeAverageMs;
                overlayStats.frameTimeP95Ms = frameTimeP95Ms;
                overlayStats.frameTimeMaxMs = frameTimeMaxMs;
                overlayStats.captureFps = captureFps;
                overlayStats.captureQueueDrops = captureQueueDroppedFramesInWindow;
                overlayStats.aiFps = aiFps;
                overlayStats.aiAgeMs = aiOutputAgeMs;
                overlayStats.gpuPipelineMs = timings.totalGpuMs;
                overlayStats.dynamicResolutionActive = dynamicResolution.IsEnabled();
                overlayStats.gameWidth = dynamicResolutionClientWidth;
                overlayStats.gameHeight = dynamicResolutionClientHeight;
                overlayStats.dynamicTargetFps = dynamicResolution.GetTargetFps();
                overlayStats.dynamicScalePermille = dynamicResolution.GetCurrentScalePermille();
                performanceOverlay.Update(overlayStats);
                if (config.showOverlay && shown) performanceOverlay.Show();
                else performanceOverlay.Hide();
            }
            framesInWindow = 0;
            captureFramesInWindow = 0;
            captureQueueDroppedFramesInWindow = 0;
            presentIntervalsMs.clear();
            aiFramesInWindow = 0;
            renderAttemptsInWindow = 0;
            renderFailuresInWindow = 0;
            focusSkipLoopsInWindow = 0;
            noImageSkipLoopsInWindow = 0;
            presentFailuresInWindow = 0;
            occludedPresentsInWindow = 0;
            workerMsTotal = 0.0;
            inferenceMsTotal = 0.0;
            outputConvertMsTotal = 0.0;
            readbackMsTotal = 0.0;
            uploadMsTotal = 0.0;
            workerSamples = 0;
            inferenceSamples = 0;
            outputConvertSamples = 0;
            readbackSamples = 0;
            uploadSamples = 0;
            fpsWindowStart = now;
        }
    }

    if (stopHotkeyOk && !stopHotkeyOwnedByLauncher) {
        ::UnregisterHotKey(nullptr, ars1::kHotkeyStopId);
    }
    if (overlayHotkeyOk) {
        ::UnregisterHotKey(nullptr, ars1::kHotkeyOverlayId);
    }

    cursor.Release();
    performanceOverlay.Hide();
    performanceOverlay.Destroy();
    ::timeEndPeriod(1);
    capture.Stop();
    pipeline.Shutdown();
    outputWindow.Hide();
    d3d.Shutdown();
    outputWindow.Destroy();

    if (g_externalStopEvent) {
        ::CloseHandle(g_externalStopEvent);
        g_externalStopEvent = nullptr;
    }

    ars1::LogInfo("Stopped cleanly.");
    return 0;
}
