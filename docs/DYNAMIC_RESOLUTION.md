# Dynamic Resolution

FAS1 can optionally change the selected game's **window client resolution** while keeping its own fullscreen output window fixed to the monitor.

## User-facing behavior

- Enable **Resolução dinâmica** in the launcher and select a target of 30, 45, 60, 72, or 90 captured FPS.
- The default minimum scale is 40%; the maximum is 100%.
- FAS1 measures new frames received from Windows Graphics Capture for the game window. This is a practical frame-rate proxy, not an in-game engine counter.
- When the capture rate remains below 92% of the target for two one-second samples, FAS1 decreases the game window by one 5% scale step.
- When the capture rate remains at or above 98% of the target for five samples, FAS1 increases by one 5% step.
- A 2.5-second cooldown separates successful size changes. This hysteresis avoids rapid toggling around the target.
- The output window stays topmost and at monitor resolution. The game window is resized behind it without being activated.
- On a rejected resize, a minimized/maximized window, or an externally changed client size, dynamic resolution disables itself and keeps the last usable size. The user can continue with the fixed profile.

Dynamic resolution requires a windowed or resizable borderless game window. Exclusive fullscreen modes that do not accept client-size changes are not supported.

## RLFN workload matching

The selected RLFN input-quality profile remains the upper quality preference, but FAS1 caps it to the actual captured source dimensions. This avoids running the neural network on an input larger than the game frame it received. When the game window is reduced, x2 model input can shrink with it; the resulting model output is fitted to the fixed fullscreen output.

## Runtime flags

```text
ARS1.exe --dynamic-resolution --target-fps 60 --min-scale 400
```

The target range accepted by the engine is 20–240 FPS; the launcher exposes common monitor targets. The minimum scale range accepted by the engine is 30–90%.

## Measurement caveat

A target is a control objective, not a guarantee. If the game is CPU-bound, capture cadence is limited by the display/capture path, or the game ignores window-size changes, reducing resolution may not reach the target. The performance overlay shows both FAS1 presentation FPS and WGC game-capture FPS so they are not confused.
