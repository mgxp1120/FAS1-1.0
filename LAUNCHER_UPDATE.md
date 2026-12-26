# FAS1 launcher update (Stage 2 stabilization)

## What changed

- Added `FAS1.exe`, a native Win32 GUI launcher with a selectable target window.
- Added Quality (FSR 1) and Performance (Bilinear) mode selection.
- Added RCAS sharpness input (0.00–2.00) and keep-aspect option.
- The launcher starts `ARS1.exe` with `CREATE_NO_WINDOW`, so normal use no longer requires opening CMD.
- Added a named stop-event option to the engine. The launcher's Stop button requests a cooperative shutdown; it only force-terminates the process as a fallback if it does not exit.
- Kept `ARS1.exe --selftest`, `--list-windows`, and the existing CLI workflow intact.

## Build and run

Build on Windows 10/11 with Visual Studio 2022 (C++ desktop workload), CMake 3.22+, and a Windows SDK:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
```

Run `build/Release/FAS1.exe`. Keep `FAS1.exe` and `ARS1.exe` in the same directory. The launcher expects `ARS1.exe` beside itself.

For diagnostics, run `ARS1.exe --selftest` from a terminal.

## Important validation note

This update was source-edited in the provided archive, but it was not compiled or runtime-tested on Windows in this environment. Validate the Release build and test start/stop, window refresh, both upscaling modes, and `--selftest` on the target Windows machine before moving to SMAA.
