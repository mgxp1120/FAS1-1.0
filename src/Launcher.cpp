#include "WindowEnumerator.h"
#include "Common.h"

#include <windows.h>
#include <commctrl.h>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>
#include <iterator>
#include <cwchar>
#include <algorithm>

#pragma comment(lib, "comctl32.lib")

namespace {
constexpr int ID_WINDOW = 1001;
constexpr int ID_REFRESH = 1002;
constexpr int ID_PROFILE = 1003;
constexpr int ID_BACKEND = 1004;
constexpr int ID_SHARPNESS = 1005;
constexpr int ID_SHARPNESS_VALUE = 1006;
constexpr int ID_START = 1007;
constexpr int ID_STOP = 1008;
constexpr int ID_STATUS = 1009;
constexpr int ID_ASPECT = 1010;
constexpr int ID_VSYNC = 1011;
constexpr int ID_HOTKEY_HINT = 1012;
constexpr int ID_OVERLAY_LEVEL = 1013;
constexpr int ID_DYNAMIC_RESOLUTION = 1014;
constexpr int ID_DYNAMIC_TARGET_FPS = 1015;

struct ResolutionProfile {
    const wchar_t* name;
    uint32_t numerator;
    uint32_t denominator;
    uint32_t rlfnScalePermille;
};

constexpr ResolutionProfile kProfiles[] = {
    { L"Qualidade - 66,7% (1280x720 em 1080p)", 2, 3, 1333 },
    { L"Balanceado - 58,3% (1120x630 em 1080p)", 7, 12, 1167 },
    { L"Desempenho - 50% (960x540 em 1080p)", 1, 2, 1000 }
};

struct OriginalWindowState {
    HWND hwnd = nullptr;
    WINDOWPLACEMENT placement{ sizeof(WINDOWPLACEMENT) };
    bool valid = false;
};

HWND g_window = nullptr;
HWND g_windowCombo = nullptr;
HWND g_profileCombo = nullptr;
HWND g_backendCombo = nullptr;
HWND g_sharpnessSlider = nullptr;
HWND g_sharpnessValue = nullptr;
HWND g_status = nullptr;
HWND g_aspectCheck = nullptr;
HWND g_vsyncCheck = nullptr;
HWND g_overlayCombo = nullptr;
HWND g_dynamicResolutionCheck = nullptr;
HWND g_dynamicTargetFpsCombo = nullptr;
HWND g_startButton = nullptr;
HWND g_stopButton = nullptr;
HWND g_refreshButton = nullptr;
std::vector<ars1::WindowInfo> g_windows;
PROCESS_INFORMATION g_process{};
HANDLE g_stopEvent = nullptr;
std::wstring g_stopEventName;
OriginalWindowState g_originalWindow;
HFONT g_uiFont = nullptr;
HFONT g_titleFont = nullptr;
bool g_stopHotkeyRegistered = false;
bool g_shuttingDown = false;

std::wstring Quote(const std::wstring& value) {
    std::wstring out = L"\"";
    for (wchar_t ch : value) {
        if (ch == L'"') out += L'\\';
        out += ch;
    }
    out += L'"';
    return out;
}

std::wstring ExeDirectory() {
    wchar_t path[32768]{};
    DWORD n = ::GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
    if (!n || n >= std::size(path)) return {};
    std::wstring result(path, n);
    const auto slash = result.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return {};
    result.resize(slash);
    return result;
}

void SetStatus(const wchar_t* text) {
    if (g_status) ::SetWindowTextW(g_status, text);
}

bool IsRunning() {
    if (!g_process.hProcess) return false;
    return ::WaitForSingleObject(g_process.hProcess, 0) == WAIT_TIMEOUT;
}

void UpdateButtons() {
    const bool running = IsRunning();
    if (g_startButton) ::EnableWindow(g_startButton, !running && !g_windows.empty());
    if (g_stopButton) ::EnableWindow(g_stopButton, running);
    if (g_windowCombo) ::EnableWindow(g_windowCombo, !running);
    if (g_profileCombo) ::EnableWindow(g_profileCombo, !running);
    if (g_backendCombo) ::EnableWindow(g_backendCombo, !running);
    if (g_overlayCombo) ::EnableWindow(g_overlayCombo, !running);
    if (g_sharpnessSlider) ::EnableWindow(g_sharpnessSlider, !running);
    if (g_refreshButton) ::EnableWindow(g_refreshButton, !running);
    if (g_dynamicResolutionCheck) ::EnableWindow(g_dynamicResolutionCheck, !running);
    if (g_dynamicTargetFpsCombo) {
        const bool dynamicEnabled = g_dynamicResolutionCheck &&
            ::SendMessageW(g_dynamicResolutionCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
        ::EnableWindow(g_dynamicTargetFpsCombo, !running && dynamicEnabled);
    }
}

uint32_t ScaleToEven(uint32_t value, uint32_t numerator, uint32_t denominator) {
    if (denominator == 0) return 0;
    uint32_t scaled = static_cast<uint32_t>(
        (static_cast<uint64_t>(value) * numerator + denominator / 2u) / denominator);
    scaled = std::max<uint32_t>(scaled, 320u);
    if ((scaled & 1u) != 0u) --scaled;
    return scaled;
}

bool GetProfileClientSize(HWND target, int profileIndex, int& width, int& height, RECT& workArea) {
    if (!target || profileIndex < 0 ||
        profileIndex >= static_cast<int>(std::size(kProfiles))) {
        return false;
    }

    HMONITOR monitor = ::MonitorFromWindow(target, MONITOR_DEFAULTTONEAREST);
    MONITORINFO monitorInfo{};
    monitorInfo.cbSize = sizeof(monitorInfo);
    if (!::GetMonitorInfoW(monitor, &monitorInfo)) return false;

    const uint32_t monitorWidth = static_cast<uint32_t>(
        std::max<LONG>(monitorInfo.rcMonitor.right - monitorInfo.rcMonitor.left, 1));
    const uint32_t monitorHeight = static_cast<uint32_t>(
        std::max<LONG>(monitorInfo.rcMonitor.bottom - monitorInfo.rcMonitor.top, 1));
    const auto& profile = kProfiles[profileIndex];

    width = static_cast<int>(ScaleToEven(monitorWidth, profile.numerator, profile.denominator));
    height = static_cast<int>(ScaleToEven(monitorHeight, profile.numerator, profile.denominator));
    workArea = monitorInfo.rcWork;
    return width >= 320 && height >= 200;
}

bool AdjustClientRectForWindowDpi(HWND hwnd, RECT& rect, DWORD style, DWORD exStyle) {
    const BOOL hasMenu = ::GetMenu(hwnd) != nullptr;
    HMODULE user32 = ::GetModuleHandleW(L"user32.dll");
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    using AdjustWindowRectExForDpiFn = BOOL(WINAPI*)(LPRECT, DWORD, BOOL, DWORD, UINT);
    auto getDpi = user32
        ? reinterpret_cast<GetDpiForWindowFn>(::GetProcAddress(user32, "GetDpiForWindow"))
        : nullptr;
    auto adjustForDpi = user32
        ? reinterpret_cast<AdjustWindowRectExForDpiFn>(
            ::GetProcAddress(user32, "AdjustWindowRectExForDpi"))
        : nullptr;

    if (getDpi && adjustForDpi) {
        const UINT dpi = getDpi(hwnd);
        if (dpi != 0) return adjustForDpi(&rect, style, hasMenu, exStyle, dpi) != FALSE;
    }
    return ::AdjustWindowRectEx(&rect, style, hasMenu, exStyle) != FALSE;
}

void RestoreTargetWindow() {
    if (g_originalWindow.valid && g_originalWindow.hwnd &&
        ::IsWindow(g_originalWindow.hwnd)) {
        ::SetWindowPlacement(g_originalWindow.hwnd, &g_originalWindow.placement);
    }
    g_originalWindow = {};
}

bool ResizeTargetWindow(HWND hwnd, int clientWidth, int clientHeight, const RECT& workArea) {
    if (!hwnd || !::IsWindow(hwnd) || clientWidth < 320 || clientHeight < 200) return false;

    WINDOWPLACEMENT original{};
    original.length = sizeof(original);
    if (!::GetWindowPlacement(hwnd, &original)) return false;

    const LONG_PTR styleValue = ::GetWindowLongPtrW(hwnd, GWL_STYLE);
    const LONG_PTR exStyleValue = ::GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
    RECT frame{ 0, 0, clientWidth, clientHeight };
    if (!AdjustClientRectForWindowDpi(
            hwnd, frame, static_cast<DWORD>(styleValue), static_cast<DWORD>(exStyleValue))) {
        return false;
    }

    const int outerWidth = frame.right - frame.left;
    const int outerHeight = frame.bottom - frame.top;
    const int workWidth = workArea.right - workArea.left;
    const int workHeight = workArea.bottom - workArea.top;
    const int x = workArea.left + std::max(0, (workWidth - outerWidth) / 2);
    const int y = workArea.top + std::max(0, (workHeight - outerHeight) / 2);

    g_originalWindow.hwnd = hwnd;
    g_originalWindow.placement = original;
    g_originalWindow.valid = true;

    if (::IsIconic(hwnd) || ::IsZoomed(hwnd)) ::ShowWindow(hwnd, SW_RESTORE);
    if (!::SetWindowPos(
            hwnd, nullptr, x, y, outerWidth, outerHeight,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)) {
        RestoreTargetWindow();
        return false;
    }

    // Give the game a chance to process WM_SIZE before Windows.Graphics.Capture starts.
    ::Sleep(120);
    RECT client{};
    if (!::GetClientRect(hwnd, &client) ||
        client.right - client.left != clientWidth ||
        client.bottom - client.top != clientHeight) {
        RestoreTargetWindow();
        return false;
    }
    return true;
}

void RefreshWindows() {
    HWND previous = nullptr;
    const LRESULT oldSelection = g_windowCombo
        ? ::SendMessageW(g_windowCombo, CB_GETCURSEL, 0, 0) : CB_ERR;
    if (oldSelection != CB_ERR) {
        const LRESULT oldIndex = ::SendMessageW(g_windowCombo, CB_GETITEMDATA, oldSelection, 0);
        if (oldIndex >= 0 && static_cast<std::size_t>(oldIndex) < g_windows.size())
            previous = g_windows[static_cast<std::size_t>(oldIndex)].hwnd;
    }

    g_windows = ars1::WindowEnumerator::Enumerate();
    ::SendMessageW(g_windowCombo, CB_RESETCONTENT, 0, 0);
    LRESULT preferredRow = CB_ERR;
    for (std::size_t i = 0; i < g_windows.size(); ++i) {
        const auto& w = g_windows[i];
        std::wstring label = w.title + L"  [" + w.processName + L" | " +
            std::to_wstring(w.clientWidth) + L"x" + std::to_wstring(w.clientHeight) + L"]";
        const LRESULT row = ::SendMessageW(
            g_windowCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
        ::SendMessageW(g_windowCombo, CB_SETITEMDATA, row, static_cast<LPARAM>(i));
        if (w.hwnd == previous) preferredRow = row;
    }
    if (!g_windows.empty()) {
        ::SendMessageW(g_windowCombo, CB_SETCURSEL, preferredRow != CB_ERR ? preferredRow : 0, 0);
    }
    SetStatus(g_windows.empty()
        ? L"Nenhuma janela compativel encontrada."
        : L"Pronto. Escolha o perfil e o algoritmo.");
    UpdateButtons();
}

void StopEngine(bool showLauncher = true) {
    const bool hadProcess = g_process.hProcess != nullptr;
    if (hadProcess) {
        if (g_stopEvent) ::SetEvent(g_stopEvent);
        const DWORD wait = ::WaitForSingleObject(g_process.hProcess, 2500);
        if (wait == WAIT_TIMEOUT) {
            // Last-resort cleanup only if the engine did not honor its stop event.
            ::TerminateProcess(g_process.hProcess, 2);
            ::WaitForSingleObject(g_process.hProcess, 1000);
        }
        if (g_process.hThread) ::CloseHandle(g_process.hThread);
        ::CloseHandle(g_process.hProcess);
        g_process = {};
    }

    if (g_stopEvent) {
        ::CloseHandle(g_stopEvent);
        g_stopEvent = nullptr;
    }
    RestoreTargetWindow();

    if (showLauncher && !g_shuttingDown && g_window && ::IsWindow(g_window)) {
        ::ShowWindow(g_window, SW_SHOW);
        ::SetForegroundWindow(g_window);
    }
    SetStatus(hadProcess ? L"Upscaling encerrado. Janela original restaurada."
                         : L"Pronto para iniciar.");
    UpdateButtons();
    if (showLauncher && g_window) ::SetForegroundWindow(g_window);
}

void UpdateSharpnessLabel() {
    if (!g_sharpnessSlider || !g_sharpnessValue) return;
    const int percent = static_cast<int>(::SendMessageW(g_sharpnessSlider, TBM_GETPOS, 0, 0));
    wchar_t text[48]{};
    std::swprintf(text, std::size(text), L"%d%%", percent);
    ::SetWindowTextW(g_sharpnessValue, text);
}

void StartEngine() {
    if (IsRunning()) return;
    const LRESULT selected = ::SendMessageW(g_windowCombo, CB_GETCURSEL, 0, 0);
    if (selected == CB_ERR) {
        SetStatus(L"Selecione uma janela primeiro.");
        return;
    }
    const auto index = static_cast<std::size_t>(
        ::SendMessageW(g_windowCombo, CB_GETITEMDATA, selected, 0));
    if (index >= g_windows.size()) return;
    const HWND target = g_windows[index].hwnd;
    if (!ars1::WindowEnumerator::IsWindowCapturable(target)) {
        SetStatus(L"A janela selecionada nao esta mais disponivel. Atualize a lista.");
        RefreshWindows();
        return;
    }

    const LRESULT profileSelection = ::SendMessageW(g_profileCombo, CB_GETCURSEL, 0, 0);
    if (profileSelection == CB_ERR ||
        profileSelection >= static_cast<LRESULT>(std::size(kProfiles))) {
        SetStatus(L"Selecione um perfil de resolucao.");
        return;
    }
    const int profile = static_cast<int>(profileSelection);

    const LRESULT backend = ::SendMessageW(g_backendCombo, CB_GETCURSEL, 0, 0);
    const wchar_t* modeArg = nullptr;
    const wchar_t* modelFile = nullptr;
    const wchar_t* backendLabel = nullptr;
    bool experimentalRlfn = false;
    switch (backend) {
    case 0: modeArg = L"quality"; backendLabel = L"FSR 1"; break;
    case 1: modeArg = L"performance"; backendLabel = L"Bilinear + RCAS"; break;
    case 2:
        modeArg = L"rlfn"; modelFile = L"rlfn_s_x2.onnx";
        backendLabel = L"RLFN-S x2 (IA)"; experimentalRlfn = true; break;
    case 3:
        modeArg = L"rlfn-x4"; modelFile = L"rlfn_ntire_x4.onnx";
        backendLabel = L"RLFN NTIRE x4 (IA)"; experimentalRlfn = true; break;
    default:
        SetStatus(L"Selecione um algoritmo de upscaling valido.");
        return;
    }

    const std::wstring dir = ExeDirectory();
    if (dir.empty()) {
        SetStatus(L"Nao foi possivel localizar a pasta do FAS1.");
        return;
    }
    const std::wstring engine = dir + L"\\ARS1.exe";
    if (::GetFileAttributesW(engine.c_str()) == INVALID_FILE_ATTRIBUTES) {
        SetStatus(L"ARS1.exe nao encontrado na pasta do FAS1.");
        return;
    }

    if (experimentalRlfn) {
        const std::wstring modelPath = dir + L"\\models\\" + modelFile;
        if (::GetFileAttributesW(modelPath.c_str()) == INVALID_FILE_ATTRIBUTES) {
            SetStatus(backend == 2
                ? L"Modelo RLFN-S x2 nao encontrado em models\\rlfn_s_x2.onnx."
                : L"Modelo RLFN NTIRE x4 nao encontrado em models\\rlfn_ntire_x4.onnx.");
            return;
        }
        const int answer = ::MessageBoxW(
            g_window,
            L"RLFN usa super-resolucao por IA e ainda e experimental. "
            L"Na sua RX 560, a inferencia pode demorar mais que um frame e a imagem de IA "
            L"pode atualizar apenas em cenas paradas. O FSR continua como fallback.\n\nDeseja continuar?",
            L"FAS1 - IA experimental",
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2);
        if (answer != IDYES) {
            SetStatus(L"Inicializacao da IA cancelada.");
            return;
        }
    }

    int clientWidth = 0, clientHeight = 0;
    RECT workArea{};
    if (!GetProfileClientSize(target, profile, clientWidth, clientHeight, workArea)) {
        SetStatus(L"Nao foi possivel calcular a resolucao para este monitor.");
        return;
    }

    const DWORD launcherPid = ::GetCurrentProcessId();
    g_stopEventName = L"Local\\FAS1_Stop_" + std::to_wstring(launcherPid);
    g_stopEvent = ::CreateEventW(nullptr, TRUE, FALSE, g_stopEventName.c_str());
    if (!g_stopEvent) {
        SetStatus(L"Falha ao criar evento de parada.");
        return;
    }

    if (!ResizeTargetWindow(target, clientWidth, clientHeight, workArea)) {
        ::CloseHandle(g_stopEvent);
        g_stopEvent = nullptr;
        SetStatus(L"Nao foi possivel redimensionar o jogo. Use modo janela ou janela sem bordas.");
        return;
    }

    const int sharpnessPercent = static_cast<int>(
        ::SendMessageW(g_sharpnessSlider, TBM_GETPOS, 0, 0));
    // RCAS uses sharpness stops: 0.0 is the strongest documented setting, 2.0 is softer.
    // Map the user-facing strength slider (0..100%) onto that safe 2.0..0.0 range.
    const double sharpnessStops = 2.0 * (1.0 - static_cast<double>(sharpnessPercent) / 100.0);
    std::wostringstream sharpnessArg;
    sharpnessArg << std::fixed << std::setprecision(2) << sharpnessStops;

    std::wstring command = Quote(engine) + L" --hwnd " +
        std::to_wstring(reinterpret_cast<uintptr_t>(target)) + L" --mode " + modeArg +
        L" --sharpness " + sharpnessArg.str() +
        L" --profile-scale " + std::to_wstring(kProfiles[profile].rlfnScalePermille) +
        L" --stop-event " + Quote(g_stopEventName);
    if (experimentalRlfn) command += L" --experimental-rlfn";
    if (::SendMessageW(g_aspectCheck, BM_GETCHECK, 0, 0) == BST_CHECKED)
        command += L" --keep-aspect";
    else
        command += L" --stretch";
    if (::SendMessageW(g_vsyncCheck, BM_GETCHECK, 0, 0) == BST_CHECKED)
        command += L" --vsync";
    else
        command += L" --no-vsync";
    const LRESULT overlayLevel = ::SendMessageW(g_overlayCombo, CB_GETCURSEL, 0, 0);
    command += L" --overlay-level " + std::to_wstring(overlayLevel == CB_ERR ? 3 : overlayLevel);

    const bool dynamicResolution = g_dynamicResolutionCheck &&
        ::SendMessageW(g_dynamicResolutionCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
    if (dynamicResolution) {
        static constexpr uint32_t kTargetFpsOptions[] = { 30u, 45u, 60u, 72u, 90u };
        const LRESULT targetSelection =
            ::SendMessageW(g_dynamicTargetFpsCombo, CB_GETCURSEL, 0, 0);
        const std::size_t targetIndex = targetSelection >= 0 &&
            targetSelection < static_cast<LRESULT>(std::size(kTargetFpsOptions))
            ? static_cast<std::size_t>(targetSelection) : 2u;
        command += L" --dynamic-resolution --target-fps " +
            std::to_wstring(kTargetFpsOptions[targetIndex]) + L" --min-scale 400";
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    std::wstring mutableCommand = command;
    ::ShowWindow(g_window, SW_HIDE);
    if (!::CreateProcessW(engine.c_str(), mutableCommand.data(), nullptr, nullptr, FALSE,
                          CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &g_process)) {
        RestoreTargetWindow();
        ::ShowWindow(g_window, SW_SHOW);
        ::CloseHandle(g_stopEvent);
        g_stopEvent = nullptr;
        SetStatus(L"Falha ao iniciar o motor. A janela original foi restaurada.");
        UpdateButtons();
        return;
    }

    wchar_t status[256]{};
    if (dynamicResolution) {
        const LRESULT targetSelection =
            ::SendMessageW(g_dynamicTargetFpsCombo, CB_GETCURSEL, 0, 0);
        static constexpr uint32_t kTargetFpsOptions[] = { 30u, 45u, 60u, 72u, 90u };
        const std::size_t targetIndex = targetSelection >= 0 &&
            targetSelection < static_cast<LRESULT>(std::size(kTargetFpsOptions))
            ? static_cast<std::size_t>(targetSelection) : 2u;
        std::swprintf(status, std::size(status),
            L"Ativo: %ls | %dx%d | meta %u FPS | escala dinamica 40-100%%.",
            backendLabel, clientWidth, clientHeight, kTargetFpsOptions[targetIndex]);
    } else {
        std::swprintf(status, std::size(status),
            L"Ativo: %ls | %dx%d | saida em tela cheia. Ctrl+Alt+S para voltar.",
            backendLabel, clientWidth, clientHeight);
    }
    SetStatus(status);
    UpdateButtons();
}

HWND AddLabel(HWND parent, int x, int y, int width, int height, const wchar_t* text,
              HFONT font = nullptr) {
    HWND h = ::CreateWindowW(L"STATIC", text, WS_CHILD | WS_VISIBLE,
        x, y, width, height, parent, nullptr, nullptr, nullptr);
    ::SendMessageW(h, WM_SETFONT,
        reinterpret_cast<WPARAM>(font ? font : g_uiFont), TRUE);
    return h;
}

HWND AddButton(HWND parent, int id, int x, int y, int width, int height,
               const wchar_t* text) {
    HWND h = ::CreateWindowW(L"BUTTON", text,
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        x, y, width, height, parent,
        reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), nullptr, nullptr);
    ::SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);
    return h;
}

LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        g_uiFont = ::CreateFontW(
            -18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
            DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g_titleFont = ::CreateFontW(
            -27, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
            DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");

        AddLabel(hwnd, 28, 18, 520, 38, L"FAS1  |  Upscaling inteligente", g_titleFont);
        AddLabel(hwnd, 30, 54, 610, 25,
            L"Jogue em janela; o FAS1 ajusta a resolucao e amplia para a tela cheia.");

        AddLabel(hwnd, 30, 91, 300, 24, L"1. Janela do jogo");
        g_windowCombo = ::CreateWindowW(L"COMBOBOX", L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST | WS_VSCROLL,
            30, 116, 620, 220, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_WINDOW)), nullptr, nullptr);
        ::SendMessageW(g_windowCombo, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);
        g_refreshButton = AddButton(hwnd, ID_REFRESH, 520, 85, 130, 28, L"Atualizar lista");

        AddLabel(hwnd, 30, 166, 295, 24, L"2. Perfil de resolucao");
        g_profileCombo = ::CreateWindowW(L"COMBOBOX", L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
            30, 191, 295, 180, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_PROFILE)), nullptr, nullptr);
        for (const auto& profile : kProfiles)
            ::SendMessageW(g_profileCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(profile.name));
        ::SendMessageW(g_profileCombo, CB_SETCURSEL, 0, 0);
        ::SendMessageW(g_profileCombo, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);

        AddLabel(hwnd, 350, 166, 300, 24, L"3. Algoritmo de upscaling");
        g_backendCombo = ::CreateWindowW(L"COMBOBOX", L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
            350, 191, 300, 180, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_BACKEND)), nullptr, nullptr);
        ::SendMessageW(g_backendCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"FSR 1 - recomendado"));
        ::SendMessageW(g_backendCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Bilinear + RCAS - leve"));
        ::SendMessageW(g_backendCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"RLFN-S x2 - IA experimental"));
        ::SendMessageW(g_backendCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"RLFN NTIRE x4 - IA experimental"));
        ::SendMessageW(g_backendCombo, CB_SETCURSEL, 0, 0);
        ::SendMessageW(g_backendCombo, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);

        AddLabel(hwnd, 30, 246, 360, 24, L"4. Nitidez RCAS");
        AddLabel(hwnd, 30, 270, 500, 22,
            L"100% = nitidez maxima segura do RCAS; reduza se notar halos.");
        g_sharpnessSlider = ::CreateWindowW(TRACKBAR_CLASSW, L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | TBS_AUTOTICKS,
            30, 294, 500, 42, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_SHARPNESS)), nullptr, nullptr);
        ::SendMessageW(g_sharpnessSlider, TBM_SETRANGE, TRUE, MAKELPARAM(0, 100));
        ::SendMessageW(g_sharpnessSlider, TBM_SETTICFREQ, 10, 0);
        ::SendMessageW(g_sharpnessSlider, TBM_SETPOS, TRUE, 80);
        ::SendMessageW(g_sharpnessSlider, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);
        g_sharpnessValue = AddLabel(hwnd, 550, 300, 90, 28, L"80%");

        g_aspectCheck = ::CreateWindowW(L"BUTTON", L"Preservar proporcao (evitar imagem esticada)",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX,
            30, 348, 360, 26, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_ASPECT)), nullptr, nullptr);
        ::SendMessageW(g_aspectCheck, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);
        ::SendMessageW(g_aspectCheck, BM_SETCHECK, BST_CHECKED, 0);

        g_vsyncCheck = ::CreateWindowW(L"BUTTON", L"VSync ligado (apresentacao mais uniforme)",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX,
            30, 378, 380, 26, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_VSYNC)), nullptr, nullptr);
        ::SendMessageW(g_vsyncCheck, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);
        ::SendMessageW(g_vsyncCheck, BM_SETCHECK, BST_CHECKED, 0);

        AddLabel(hwnd, 30, 411, 620, 22, L"Overlay de desempenho");
        g_overlayCombo = ::CreateWindowW(L"COMBOBOX", L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST | WS_VSCROLL,
            30, 435, 620, 150, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_OVERLAY_LEVEL)), nullptr, nullptr);
        ::SendMessageW(g_overlayCombo, WM_SETFONT, reinterpret_cast<WPARAM>(g_uiFont), TRUE);
        ::SendMessageW(g_overlayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Desligado"));
        ::SendMessageW(g_overlayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Basico - FPS e tempo de quadro"));
        ::SendMessageW(g_overlayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Desempenho - FPS, CPU e uso de GPU 3D"));
        ::SendMessageW(g_overlayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Completo - CPU, GPU, RAM, VRAM e telemetria"));
        ::SendMessageW(g_overlayCombo, CB_SETCURSEL, 3, 0);

        AddLabel(hwnd, 30, 472, 620, 34,
            L"Perfis sao relativos ao monitor. Em 1080p: Qualidade 720p, Balanceado 630p, Desempenho 540p. "
            L"Use modo janela redimensionavel; fullscreen exclusivo nao e suportado.");

        g_dynamicResolutionCheck = ::CreateWindowW(
            L"BUTTON", L"Resolução dinâmica (ajustar a janela para manter a meta de FPS)",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX,
            30, 510, 405, 26, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_DYNAMIC_RESOLUTION)),
            nullptr, nullptr);
        ::SendMessageW(g_dynamicResolutionCheck, WM_SETFONT,
            reinterpret_cast<WPARAM>(g_uiFont), TRUE);

        AddLabel(hwnd, 450, 510, 92, 26, L"Meta FPS:");
        g_dynamicTargetFpsCombo = ::CreateWindowW(
            L"COMBOBOX", L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
            540, 507, 110, 150, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_DYNAMIC_TARGET_FPS)),
            nullptr, nullptr);
        ::SendMessageW(g_dynamicTargetFpsCombo, WM_SETFONT,
            reinterpret_cast<WPARAM>(g_uiFont), TRUE);
        static constexpr const wchar_t* kTargetLabels[] = {
            L"30 FPS", L"45 FPS", L"60 FPS", L"72 FPS", L"90 FPS"
        };
        for (const auto* label : kTargetLabels)
            ::SendMessageW(g_dynamicTargetFpsCombo, CB_ADDSTRING, 0,
                reinterpret_cast<LPARAM>(label));
        ::SendMessageW(g_dynamicTargetFpsCombo, CB_SETCURSEL, 2, 0);
        ::EnableWindow(g_dynamicTargetFpsCombo, FALSE);

        g_startButton = AddButton(hwnd, ID_START, 30, 550, 210, 38, L"Iniciar upscaling");
        g_stopButton = AddButton(hwnd, ID_STOP, 252, 550, 150, 38, L"Parar e restaurar");
        g_status = AddLabel(hwnd, 30, 598, 620, 30, L"Carregando janelas...");
        AddLabel(hwnd, 30, 631, 620, 24,
            L"Atalhos: Ctrl + Alt + S para parar  |  Ctrl + Shift + O para mostrar/ocultar o overlay.");
        RefreshWindows();
        UpdateButtons();
        return 0;
    }
    case WM_COMMAND:
        switch (LOWORD(wp)) {
        case ID_REFRESH:
            RefreshWindows();
            return 0;
        case ID_START:
            StartEngine();
            return 0;
        case ID_STOP:
            StopEngine();
            return 0;
        case ID_DYNAMIC_RESOLUTION:
            UpdateButtons();
            return 0;
        }
        break;
    case WM_HSCROLL:
        if (reinterpret_cast<HWND>(lp) == g_sharpnessSlider) {
            UpdateSharpnessLabel();
            return 0;
        }
        break;
    case WM_HOTKEY:
        if (wp == ars1::kHotkeyStopId) {
            if (g_process.hProcess) StopEngine();
            else {
                ::ShowWindow(g_window, SW_SHOW);
                ::SetForegroundWindow(g_window);
                SetStatus(L"Nenhum upscaling ativo.");
            }
            return 0;
        }
        break;
    case WM_TIMER:
        if (IsRunning()) {
            SetStatus(L"Upscaling ativo. Ctrl+Alt+S para parar e voltar ao FAS1.");
        } else if (g_process.hProcess) {
            StopEngine();
        }
        UpdateButtons();
        return 0;
    case WM_DESTROY:
        g_shuttingDown = true;
        if (g_process.hProcess || g_originalWindow.valid) StopEngine(false);
        if (g_stopHotkeyRegistered) {
            ::UnregisterHotKey(hwnd, ars1::kHotkeyStopId);
            g_stopHotkeyRegistered = false;
        }
        if (g_titleFont) ::DeleteObject(g_titleFont);
        if (g_uiFont) ::DeleteObject(g_uiFont);
        ::PostQuitMessage(0);
        return 0;
    }
    return ::DefWindowProcW(hwnd, msg, wp, lp);
}
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    using SetDpiCtxFn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    HMODULE user32 = ::GetModuleHandleW(L"user32.dll");
    auto setDpiContext = user32
        ? reinterpret_cast<SetDpiCtxFn>(
            ::GetProcAddress(user32, "SetProcessDpiAwarenessContext"))
        : nullptr;
    if (!setDpiContext || !setDpiContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2))
        ::SetProcessDPIAware();

    INITCOMMONCONTROLSEX controls{ sizeof(controls), ICC_STANDARD_CLASSES | ICC_BAR_CLASSES };
    ::InitCommonControlsEx(&controls);

    WNDCLASSEXW wc{ sizeof(wc) };
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = instance;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = L"FAS1_Launcher";
    if (!::RegisterClassExW(&wc)) return 1;

    g_window = ::CreateWindowExW(0, wc.lpszClassName, L"FAS1 - Upscaling",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, 700, 730, nullptr, nullptr, instance, nullptr);
    if (!g_window) return 1;

    g_stopHotkeyRegistered = ::RegisterHotKey(
        g_window, ars1::kHotkeyStopId,
        ars1::kHotkeyStopMods, ars1::kHotkeyStopKey) != FALSE;

    ::SetTimer(g_window, 1, 750, nullptr);
    ::ShowWindow(g_window, show);
    ::UpdateWindow(g_window);

    if (!g_stopHotkeyRegistered) {
        SetStatus(L"Atalho Ctrl+Alt+S ocupado por outro programa. Use o botao Parar.");
    }

    MSG msg{};
    while (::GetMessageW(&msg, nullptr, 0, 0) > 0) {
        ::TranslateMessage(&msg);
        ::DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}
