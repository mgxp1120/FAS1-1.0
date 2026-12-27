# Dynamic Resolution

FAS1 can optionally change the selected game's **window client resolution** while keeping its own fullscreen output window fixed to the monitor.

## User-facing behavior

- Enable **Resolução dinâmica** in the launcher and select a target of 30, 45, 60, 72, or 90 captured FPS.
- The quality-first default minimum scale is 83.5%; at a 1080p output this keeps the game at approximately 900p or higher. The maximum is 100%. Use `--min-scale` to choose a lower floor when chasing FPS matters more than image quality. If the game starts below the configured floor, FAS1 preserves that starting size and uses it as the session floor instead of forcing an upscale.
- FAS1 measures new frames received from Windows Graphics Capture for the game window. This is a practical frame-rate proxy, not an in-game engine counter.
- When the capture rate remains below 92% of the target for three one-second samples, FAS1 decreases the game window by one 5% scale step.
- When the capture rate remains at or above 98% of the target for six samples, FAS1 increases by one 5% step.
- A 3.5-second cooldown separates successful size changes. This hysteresis avoids rapid toggling around the target.
- The output window stays topmost and at monitor resolution. The game window is resized behind it without being activated.
- On a rejected resize, a minimized/maximized window, or an externally changed client size, dynamic resolution disables itself and keeps the last usable size. The user can continue with the fixed profile.

Dynamic resolution requires a windowed or resizable borderless game window. Exclusive fullscreen modes that do not accept client-size changes are not supported.

## RLFN workload matching

The selected RLFN input-quality profile remains the upper quality preference, but FAS1 caps it to the actual captured source dimensions. This avoids running the neural network on an input larger than the game frame it received. When the game window is reduced, x2 model input can shrink with it; the resulting model output is fitted to the fixed fullscreen output.

## Runtime flags

```text
ARS1.exe --dynamic-resolution --target-fps 60 --min-scale 835
```

The target range accepted by the engine is 20–240 FPS; the launcher exposes common monitor targets. The minimum scale range accepted by the engine is 30–90%.

## Measurement caveat

A target is a control objective, not a guarantee. If the game is CPU-bound, capture cadence is limited by the display/capture path, or the game ignores window-size changes, reducing resolution may not reach the target. The performance overlay shows both FAS1 presentation FPS and WGC game-capture FPS so they are not confused.


## Resize safety and frame continuity (December 2026)

Window-size changes are queued with asynchronous window positioning, rather than synchronously waiting for the game-owned window procedure from the render thread. FAS1 commits the new scale only after both the client window size and a fresh WGC frame confirm the requested dimensions. If the resized capture does not arrive within 12 seconds, dynamic resolution disables itself without blocking the renderer.

The renderer retains a COM reference to the last valid copied capture texture while Windows Graphics Capture rebuilds its frame pool for the new size. The old frame remains available until a new correctly sized capture replaces it. A quiet/static scene no longer triggers automatic frame-pool recreation: a lack of frame-arrival callbacks alone cannot distinguish a broken capture from an unchanged image.

## Fused RCAS presentation

When the optional fused pixel shader compiles, FAS1 applies the official FSR1 RCAS filter while drawing the final fullscreen triangle. This removes the standalone RCAS compute dispatch and avoids writing and re-reading a second full-resolution sharpening texture on the normal path. The previous compute path remains as a fallback. The change reduces dispatch and memory traffic; its actual FPS impact still depends on the GPU and must be measured on the target hardware.
