#pragma once

#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <mutex>
#include <iterator>

namespace ars1 {

// Hotkey defaults (non-conflicting with most games)
inline constexpr int kHotkeyStopId    = 1;
inline constexpr int kHotkeyOverlayId = 2;
inline constexpr UINT kHotkeyStopMods    = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT;
inline constexpr UINT kHotkeyStopKey     = 'S';
inline constexpr UINT kHotkeyOverlayMods = MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT;
inline constexpr UINT kHotkeyOverlayKey  = 'O';

// Upscaling modes.
// Note: A future AI mode can be added as an enum value and implemented as a new
// IUpscalerBackend subclass without modifying capture, output, or present code.
enum class UpscaleMode : uint32_t {
    Quality = 0,     // FSR 1 (EASU + RCAS) - default
    Performance = 1, // Bilinear + RCAS
    Rlfn = 2,        // RLFN-S x2 AI super-resolution
    RlfnX4 = 3,      // RLFN NTIRE x4 AI super-resolution
};

inline bool IsRlfnMode(UpscaleMode mode) noexcept {
    return mode == UpscaleMode::Rlfn || mode == UpscaleMode::RlfnX4;
}

struct AppConfig {
    UpscaleMode mode = UpscaleMode::Quality;
    bool enableSmaa = false;        // Wired in Stage 3
    float sharpnessStops = 0.25f;   // RCAS stops (0.0 = max documented sharpness)
    uint32_t rlfnProfileInputScalePermille = 1000; // 1000=100%, profile quality can request up to 1333
    bool keepAspectRatio = true;
    bool enableSharpen = true;
    bool captureCursor = true;      // Embed game cursor inside WGC captured frame
    bool useVSync = true;           // synchronized presentation with a one-frame DXGI latency queue
    uint32_t overlayLevel = 3;      // 0=off, 1=basic, 2=performance, 3=full
    bool showOverlay = true;        // Toggled by Ctrl+Shift+O while the engine is running
    bool dynamicResolutionEnabled = false;
    uint32_t dynamicResolutionTargetFps = 60;
    uint32_t dynamicResolutionMinScalePermille = 400;
};

struct FrameTimings {
    double smaaMs = 0.0;
    double easuMs = 0.0;
    double aiMs = 0.0;
    double aiInferenceMs = 0.0;
    double aiConvertMs = 0.0;
    double aiReadbackMs = 0.0;
    double aiUploadMs = 0.0;
    double rcasMs = 0.0;
    double totalGpuMs = 0.0;
    double outputFps = 0.0;
    bool aiFrameProduced = false;
};

struct ViewportRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

inline std::string ToUtf8(std::wstring_view wide) {
    if (wide.empty()) {
        return {};
    }
    const int sizeNeeded = ::WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
        nullptr, 0, nullptr, nullptr);
    if (sizeNeeded <= 0) {
        return {};
    }
    std::string result(static_cast<std::size_t>(sizeNeeded), '\0');
    ::WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
        result.data(), sizeNeeded, nullptr, nullptr);
    return result;
}

inline std::wstring ToWide(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int sizeNeeded = ::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()),
        nullptr, 0);
    if (sizeNeeded <= 0) {
        return {};
    }
    std::wstring result(static_cast<std::size_t>(sizeNeeded), L'\0');
    ::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()),
        result.data(), sizeNeeded);
    return result;
}

inline const std::wstring& GetLogFilePath() {
    static const std::wstring path = [] {
        wchar_t executablePath[32768]{};
        const DWORD length = ::GetModuleFileNameW(
            nullptr, executablePath, static_cast<DWORD>(std::size(executablePath)));
        if (length == 0 || length >= std::size(executablePath)) {
            return std::wstring(L"ARS1.log");
        }

        std::wstring result(executablePath, length);
        const auto slash = result.find_last_of(L"\\/");
        if (slash == std::wstring::npos) {
            return std::wstring(L"ARS1.log");
        }
        result.resize(slash + 1);
        result += L"ARS1.log";
        return result;
    }();
    return path;
}

inline void AppendLogLine(std::string_view level, std::string_view msg) {
    static std::mutex logMutex;
    std::lock_guard<std::mutex> lock(logMutex);

    FILE* file = nullptr;
    if (::_wfopen_s(&file, GetLogFilePath().c_str(), L"ab") != 0 || !file) {
        return;
    }

    SYSTEMTIME now{};
    ::GetLocalTime(&now);
    std::fprintf(
        file,
        "[%04u-%02u-%02u %02u:%02u:%02u.%03u] [%.*s] %.*s\r\n",
        now.wYear, now.wMonth, now.wDay,
        now.wHour, now.wMinute, now.wSecond, now.wMilliseconds,
        static_cast<int>(level.size()), level.data(),
        static_cast<int>(msg.size()), msg.data());
    std::fclose(file);
}

inline void LogInfo(std::string_view msg) {
    std::fwrite("[ARS1] ", 1, 7, stdout);
    std::fwrite(msg.data(), 1, msg.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
    AppendLogLine("INFO", msg);
}

inline void LogError(std::string_view msg) {
    std::fwrite("[ARS1 ERROR] ", 1, 13, stderr);
    std::fwrite(msg.data(), 1, msg.size(), stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    AppendLogLine("ERROR", msg);
}

inline std::string FormatHResult(HRESULT hr) {
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned int>(hr));
    return std::string(buf);
}

inline bool EqualsOrContainsCaseInsensitive(std::wstring_view haystack, std::wstring_view needle) {
    if (needle.empty()) {
        return true;
    }
    if (haystack.size() < needle.size()) {
        return false;
    }
    for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        if (::CompareStringOrdinal(
                haystack.data() + i, static_cast<int>(needle.size()),
                needle.data(), static_cast<int>(needle.size()),
                TRUE) == CSTR_EQUAL) {
            return true;
        }
    }
    return false;
}

} // namespace ars1
