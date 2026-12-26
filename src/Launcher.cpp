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

#pragma comment(lib, "comctl32.lib")

namespace {
constexpr int ID_WINDOW = 1001;
constexpr int ID_REFRESH = 1002;
constexpr int ID_MODE = 1003;
constexpr int ID_SHARPNESS = 1004;
constexpr int ID_START = 1005;
constexpr int ID_STOP = 1006;
constexpr int ID_STATUS = 1007;
constexpr int ID_ASPECT = 1008;

HWND g_window = nullptr;
HWND g_windowCombo = nullptr;
HWND g_modeCombo = nullptr;
HWND g_sharpnessEdit = nullptr;
HWND g_status = nullptr;
HWND g_aspectCheck = nullptr;
HWND g_startButton = nullptr;
HWND g_stopButton = nullptr;
std::vector<ars1::WindowInfo> g_windows;
PROCESS_INFORMATION g_process{};
HANDLE g_stopEvent = nullptr;
std::wstring g_stopEventName;
bool g_requestedRlfn = false;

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
    ::SetWindowTextW(g_status, text);
}

void RefreshWindows() {
    g_windows = ars1::WindowEnumerator::Enumerate();
    ::SendMessageW(g_windowCombo, CB_RESETCONTENT, 0, 0);
    for (std::size_t i = 0; i < g_windows.size(); ++i) {
        const auto& w = g_windows[i];
        std::wstring label = w.title + L"  [" + w.processName + L" | " +
            std::to_wstring(w.clientWidth) + L"x" + std::to_wstring(w.clientHeight) + L"]";
        const LRESULT row = ::SendMessageW(g_windowCombo, CB_ADDSTRING, 0,
                                            reinterpret_cast<LPARAM>(label.c_str()));
        ::SendMessageW(g_windowCombo, CB_SETITEMDATA, row, static_cast<LPARAM>(i));
    }
    if (!g_windows.empty()) ::SendMessageW(g_windowCombo, CB_SETCURSEL, 0, 0);
    SetStatus(g_windows.empty() ? L"Nenhuma janela compatível encontrada." : L"Pronto para iniciar.");
}

bool IsRunning() {
    if (!g_process.hProcess) return false;
    return ::WaitForSingleObject(g_process.hProcess, 0) == WAIT_TIMEOUT;
}

void UpdateButtons() {
    const bool running = IsRunning();
    ::EnableWindow(g_startButton, !running && !g_windows.empty());
    ::EnableWindow(g_stopButton, running);
}

void StopEngine(bool userRequested = true) {
    if (!g_process.hProcess) return;
    if (g_stopEvent) ::SetEvent(g_stopEvent);
    const DWORD wait = ::WaitForSingleObject(g_process.hProcess, 2500);
    if (wait == WAIT_TIMEOUT) {
        // Fallback only if the engine failed to process its cooperative stop event.
        ::TerminateProcess(g_process.hProcess, 2);
        ::WaitForSingleObject(g_process.hProcess, 1000);
    }
    ::CloseHandle(g_process.hThread);
    ::CloseHandle(g_process.hProcess);
    g_process = {};
    g_requestedRlfn = false;
    if (g_stopEvent) {
        ::CloseHandle(g_stopEvent);
        g_stopEvent = nullptr;
    }
    ::ShowWindow(g_window, SW_SHOW);
    ::SetForegroundWindow(g_window);
    SetStatus(userRequested
        ? L"Upscaling encerrado."
        : L"Motor finalizado. Consulte ARS1.log se isso foi inesperado.");
    UpdateButtons();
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

    wchar_t sharpnessText[64]{};
    ::GetWindowTextW(g_sharpnessEdit, sharpnessText, static_cast<int>(std::size(sharpnessText)));
    wchar_t* end = nullptr;
    const double sharpness = std::wcstod(sharpnessText, &end);
    if (end == sharpnessText || *end != L'\0' || sharpness < 0.0 || sharpness > 2.0) {
        SetStatus(L"Nitidez inválida. Use um valor entre 0 e 2 (ex.: 0.25).");
        return;
    }

    const std::wstring dir = ExeDirectory();
    if (dir.empty()) {
        SetStatus(L"Não foi possível localizar a pasta do FAS1.");
        return;
    }
    const std::wstring engine = dir + L"\\ARS1.exe";
    if (::GetFileAttributesW(engine.c_str()) == INVALID_FILE_ATTRIBUTES) {
        SetStatus(L"ARS1.exe não encontrado. Coloque-o na mesma pasta do FAS1.exe.");
        return;
    }

    const LRESULT mode = ::SendMessageW(g_modeCombo, CB_GETCURSEL, 0, 0);
    if (mode == 2 || mode == 3) {
        const wchar_t* modelName = mode == 2
            ? L"rlfn_s_x2.onnx"
            : L"rlfn_ntire_x4.onnx";
        const std::wstring modelPath = dir + L"\\models\\" + modelName;
        const std::wstring runtimePath = dir + L"\\onnxruntime.dll";
        const std::wstring directMlPath = dir + L"\\DirectML.dll";
        const auto isRegularFile = [](const std::wstring& path) {
            const DWORD attributes = ::GetFileAttributesW(path.c_str());
            return attributes != INVALID_FILE_ATTRIBUTES &&
                (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
        };
        if (!isRegularFile(modelPath)) {
            SetStatus(L"Modelo RLFN não encontrado. Verifique a pasta models.");
            return;
        }
        if (!isRegularFile(runtimePath) || !isRegularFile(directMlPath)) {
            SetStatus(L"Dependências ONNX Runtime/DirectML ausentes. Reextraia o pacote completo do FAS1.");
            return;
        }
    }
    if (mode == 2 || mode == 3) {
        const wchar_t* warning = mode == 2
            ? L"RLFN-S x2 é experimental e usa DirectML. Foi escolhido para preservar mais detalhes em escalas como 720p para 1080p; o desempenho ainda precisa ser medido na GPU física.\n\nDeseja iniciar o teste?"
            : L"RLFN NTIRE x4 é experimental e usa DirectML. Ele é mais adequado a escalas de ampliação maiores e pode ser pesado.\n\nDeseja iniciar o teste?";
        const int answer = ::MessageBoxW(
            g_window, warning, L"FAS1 - RLFN experimental",
            MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2);
        if (answer != IDYES) {
            SetStatus(L"Teste RLFN cancelado.");
            return;
        }
    }

    const DWORD launcherPid = ::GetCurrentProcessId();
    g_stopEventName = L"Local\\FAS1_Stop_" + std::to_wstring(launcherPid);
    g_stopEvent = ::CreateEventW(nullptr, TRUE, FALSE, g_stopEventName.c_str());
    if (!g_stopEvent) {
        SetStatus(L"Falha ao criar evento de parada.");
        return;
    }

    const wchar_t* modeArg = (mode == 2) ? L"rlfn" : (mode == 3) ? L"rlfn-x4" :
        (mode == 1) ? L"performance" : L"quality";
    std::wostringstream sharpnessArg;
    sharpnessArg << std::fixed << std::setprecision(2) << sharpness;

    std::wstring command = Quote(engine) + L" --hwnd " +
        std::to_wstring(reinterpret_cast<uintptr_t>(g_windows[index].hwnd)) + L" --mode " + modeArg +
        L" --sharpness " + sharpnessArg.str() +
        L" --stop-event " + Quote(g_stopEventName);
    if (mode == 2 || mode == 3) {
        command += L" --experimental-rlfn";
    }
    if (::SendMessageW(g_aspectCheck, BM_GETCHECK, 0, 0) == BST_CHECKED)
        command += L" --keep-aspect";
    else
        command += L" --stretch";

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    std::wstring mutableCommand = command;
    // Hide the launcher before the engine enumerates windows, so both processes see
    // the same window list and the selected index remains stable.
    ::ShowWindow(g_window, SW_HIDE);
    if (!::CreateProcessW(engine.c_str(), mutableCommand.data(), nullptr, nullptr, FALSE,
                          CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &g_process)) {
        ::ShowWindow(g_window, SW_SHOW);
        ::CloseHandle(g_stopEvent);
        g_stopEvent = nullptr;
        SetStatus(L"Falha ao iniciar o motor ARS1. Verifique os arquivos e permissões.");
        return;
    }

    g_requestedRlfn = (mode == 2 || mode == 3);
    SetStatus(mode == 2
        ? L"Inicializando RLFN-S x2 experimental (DirectML)..."
        : mode == 3 ? L"Inicializando RLFN x4 experimental (DirectML)..."
        : L"Inicializando captura e upscaling...");
    UpdateButtons();
}

LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        HFONT font = static_cast<HFONT>(::GetStockObject(DEFAULT_GUI_FONT));
        auto addLabel = [&](int x, int y, int w, const wchar_t* text) {
            HWND h = ::CreateWindowW(L"STATIC", text, WS_CHILD | WS_VISIBLE,
                x, y, w, 22, hwnd, nullptr, nullptr, nullptr);
            ::SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
            return h;
        };
        auto addButton = [&](int id, int x, int y, int w, const wchar_t* text) {
            HWND h = ::CreateWindowW(L"BUTTON", text, WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
                x, y, w, 30, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), nullptr, nullptr);
            ::SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
            return h;
        };

        addLabel(24, 18, 400, L"FAS1  |  External Upscaling");
        addLabel(24, 58, 420, L"Janela do jogo");
        g_windowCombo = ::CreateWindowW(L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP |
            CBS_DROPDOWNLIST | WS_VSCROLL, 24, 82, 472, 220, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_WINDOW)), nullptr, nullptr);
        ::SendMessageW(g_windowCombo, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        addButton(ID_REFRESH, 384, 48, 112, L"Atualizar lista");

        addLabel(24, 126, 210, L"Modo de upscaling");
        g_modeCombo = ::CreateWindowW(L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP |
            CBS_DROPDOWNLIST, 24, 150, 220, 120, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_MODE)), nullptr, nullptr);
        ::SendMessageW(g_modeCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Quality (FSR 1)"));
        ::SendMessageW(g_modeCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Performance (Bilinear)"));
        ::SendMessageW(g_modeCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"AI Super Resolution (RLFN-S x2) - experimental"));
        ::SendMessageW(g_modeCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"AI Super Resolution (RLFN x4) - experimental"));
        ::SendMessageW(g_modeCombo, CB_SETCURSEL, 0, 0);
        ::SendMessageW(g_modeCombo, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);

        addLabel(270, 126, 210, L"Nitidez RCAS (0 a 2)");
        addLabel(24, 226, 472, L"RLFN x2 preserva mais detalhes em 720p -> 1080p; ambos são experimentais.");
        g_sharpnessEdit = ::CreateWindowW(L"EDIT", L"0.40", WS_CHILD | WS_VISIBLE | WS_TABSTOP |
            WS_BORDER | ES_AUTOHSCROLL, 270, 150, 100, 26, hwnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_SHARPNESS)), nullptr, nullptr);
        ::SendMessageW(g_sharpnessEdit, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);

        g_aspectCheck = ::CreateWindowW(L"BUTTON", L"Preservar proporção (barras pretas)",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX, 24, 194, 300, 24,
            hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_ASPECT)), nullptr, nullptr);
        ::SendMessageW(g_aspectCheck, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);

        g_startButton = addButton(ID_START, 24, 264, 150, L"Iniciar upscaling");
        g_stopButton = addButton(ID_STOP, 184, 264, 110, L"Parar");
        g_status = ::CreateWindowW(L"STATIC", L"Carregando janelas...",
            WS_CHILD | WS_VISIBLE, 24, 314, 472, 42, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_STATUS)), nullptr, nullptr);
        ::SendMessageW(g_status, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        ::SendMessageW(g_aspectCheck, BM_SETCHECK, BST_CHECKED, 0);
        RefreshWindows();
        UpdateButtons();
        return 0;
    }
    case WM_COMMAND:
        switch (LOWORD(wp)) {
        case ID_REFRESH: RefreshWindows(); UpdateButtons(); return 0;
        case ID_START: StartEngine(); return 0;
        case ID_STOP: StopEngine(); return 0;
        }
        break;
    case WM_TIMER:
        if (IsRunning()) {
            SetStatus(g_requestedRlfn
                ? L"RLFN experimental ativo. Se houver fallback, consulte ARS1.log."
                : L"Upscaling ativo. Use Parar para encerrar.");
        }
        else if (g_process.hProcess) {
            StopEngine(false);
        }
        UpdateButtons();
        return 0;
    case WM_DESTROY:
        if (g_process.hProcess) StopEngine();
        ::PostQuitMessage(0);
        return 0;
    }
    return ::DefWindowProcW(hwnd, msg, wp, lp);
}
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    ::SetProcessDPIAware();
    INITCOMMONCONTROLSEX controls{ sizeof(controls), ICC_STANDARD_CLASSES };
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
        CW_USEDEFAULT, CW_USEDEFAULT, 540, 430, nullptr, nullptr, instance, nullptr);
    if (!g_window) return 1;
    ::SetTimer(g_window, 1, 750, nullptr);
    ::ShowWindow(g_window, show);
    ::UpdateWindow(g_window);

    MSG msg{};
    while (::GetMessageW(&msg, nullptr, 0, 0) > 0) {
        ::TranslateMessage(&msg);
        ::DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}
