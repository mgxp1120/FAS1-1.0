#include "WindowEnumerator.h"

#include <dwmapi.h>
#include <string_view>

namespace ars1 {

namespace {

std::wstring GetProcessBaseName(DWORD pid) {
    HANDLE process = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!process) {
        return {};
    }

    wchar_t fullPath[MAX_PATH * 2]{};
    DWORD size = static_cast<DWORD>(sizeof(fullPath) / sizeof(fullPath[0]));
    std::wstring name;
    if (::QueryFullProcessImageNameW(process, 0, fullPath, &size) && size > 0) {
        std::wstring_view pathView(fullPath, size);
        const std::size_t slashPos = pathView.find_last_of(L"\\/");
        if (slashPos != std::wstring_view::npos) {
            name.assign(pathView.substr(slashPos + 1));
        } else {
            name.assign(pathView);
        }
    }
    ::CloseHandle(process);
    return name;
}

BOOL CALLBACK EnumWindowsProc(HWND hwnd, LPARAM lParam) {
    if (!WindowEnumerator::IsWindowCapturable(hwnd)) {
        return TRUE;
    }

    DWORD pid = 0;
    ::GetWindowThreadProcessId(hwnd, &pid);
    if (pid == ::GetCurrentProcessId()) {
        return TRUE;
    }

    const int titleLen = ::GetWindowTextLengthW(hwnd);
    if (titleLen <= 0) {
        return TRUE;
    }

    std::wstring title(static_cast<std::size_t>(titleLen), L'\0');
    const int copied = ::GetWindowTextW(hwnd, title.data(), titleLen + 1);
    if (copied <= 0) {
        return TRUE;
    }
    title.resize(static_cast<std::size_t>(copied));

    RECT clientRect{};
    if (!::GetClientRect(hwnd, &clientRect)) {
        return TRUE;
    }

    const int width = clientRect.right - clientRect.left;
    const int height = clientRect.bottom - clientRect.top;
    if (width <= 0 || height <= 0) {
        return TRUE;
    }

    auto* outList = reinterpret_cast<std::vector<WindowInfo>*>(lParam);
    WindowInfo info;
    info.hwnd = hwnd;
    info.pid = pid;
    info.title = std::move(title);
    info.processName = GetProcessBaseName(pid);
    info.clientWidth = width;
    info.clientHeight = height;
    outList->push_back(std::move(info));
    return TRUE;
}

} // namespace

bool WindowEnumerator::IsWindowCapturable(HWND hwnd) {
    if (!hwnd || !::IsWindow(hwnd)) {
        return false;
    }
    if (!::IsWindowVisible(hwnd)) {
        return false;
    }
    if (::IsIconic(hwnd)) {
        return false;
    }

    const LONG_PTR exStyle = ::GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
    if ((exStyle & WS_EX_TOOLWINDOW) != 0) {
        return false;
    }

    // Skip shell/cloaked UWP windows.
    DWORD cloaked = 0;
    if (SUCCEEDED(::DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &cloaked, sizeof(cloaked)))) {
        if (cloaked != 0) {
            return false;
        }
    }

    if (::GetWindowTextLengthW(hwnd) <= 0) {
        return false;
    }

    return true;
}

std::vector<WindowInfo> WindowEnumerator::Enumerate() {
    std::vector<WindowInfo> windows;
    ::EnumWindows(EnumWindowsProc, reinterpret_cast<LPARAM>(&windows));
    return windows;
}

} // namespace ars1
