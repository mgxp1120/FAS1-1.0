#pragma once

#include <windows.h>
#include <cstdint>
#include <string>
#include <vector>

namespace ars1 {

struct WindowInfo {
    HWND hwnd = nullptr;
    DWORD pid = 0;
    std::wstring title;
    std::wstring processName;
    int clientWidth = 0;
    int clientHeight = 0;
};

class WindowEnumerator {
public:
    static std::vector<WindowInfo> Enumerate();
    static bool IsWindowCapturable(HWND hwnd);
};

} // namespace ars1
