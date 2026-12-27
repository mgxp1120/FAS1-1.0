# RLFN real-time backend: integration design

Status: an experimental GPU-resident DirectML route is now wired into the live
pipeline, with the CPU staging path retained as a compatibility fallback.
Compilation, pixel parity, resize/device-loss recovery, and physical AMD
validation remain acceptance gates. Release readiness and real-time performance
have not been demonstrated.

## Current FAS1 path

The capture path supplies an ID3D11ShaderResourceView from
Windows.Graphics.Capture. UpscalerPipeline::RenderFrame runs FSR EASU or Bilinear,
optionally runs RCAS, then presents a D3D11 texture. For DirectML, FAS1 now
attempts the GPU-resident route: D3D11 downsamples into an NT-shared RGBA8
texture, D3D12 converts it into an NCHW float buffer, DirectML runs on that
external buffer, and D3D12 converts the result into a second shared RGBA8
texture for D3D11 presentation. Shared fences transfer ownership between the
two APIs. If shared-resource or fence setup is unsupported, the retained CPU
staging bridge is used instead. The CPU execution provider continues to use
the CPU bridge. Both RLFN models remain experimental and have no performance
validation on the target RX 560.

RLFN cannot be dropped into an HLSL compute-shader slot. It is a convolutional
neural network exported as an ONNX graph and needs an inference runtime.

## Model contract

The pinned ByteDance release supplies both RLFN_S with a 2x PixelShuffle
output and RLFN_Prune with a 4x PixelShuffle output. FAS1 uses RLFN_S x2 as
the preferred first test for 720p-to-1080p because the scale better matches
that output ratio. The x4 NTIRE model remains available for comparison and
larger scaling ratios. Both official test paths use RGB tensors multiplied by
255; FAS1 therefore uses NCHW RGB float32 in the 0..255 range. The exporter
stores the model scale in ONNX metadata, and the native runtime validates and
uses that value for tensor dimensions.
The official ByteDance test helper converts RGB pixels to NCHW float32
and divides by 255 before inference, so the network itself expects values in
0..1. FAS1's ONNX export wraps this official network with a 0..255 external
input/output contract: input is divided by 255 before the network and the
network output is multiplied by 255 for the native renderer. Runtime metadata
checks enforce this preprocessing contract. The model repository reports
0.317 million parameters and 19.70 GFLOPs for its published 256x256 input
benchmark; that published measurement is not a prediction of FAS1 performance
on an RX 560.

Sources:
- https://github.com/bytedance/RLFN
- https://raw.githubusercontent.com/bytedance/RLFN/main/model/rlfn_ntire.py
- https://raw.githubusercontent.com/bytedance/RLFN/main/test_demo.py

## First RX 560 feedback and follow-up changes

The first physical test showed very low output cadence and poor visual detail.
The x4-only 1080p route reduced the 720p capture to 480x270 before inference.
This was a poor scale match for 720p-to-1080p, so the native runtime now also
supports the official RLFN-S x2 checkpoint, which uses a 960x540 model input
for a 1920x1080 output.

The D3D11 readback path was also changed from an immediate copy-and-Map to a
two-slot staging ring with D3D11 event queries. The render thread polls queries
with DONOTFLUSH, maps only completed readbacks, prefers the newest completed
frame, and drops older queued frames. It skips pre-downscale work while the
inference worker is busy. This reduces avoidable CPU/GPU synchronization stalls
but does not remove CPU tensor conversion, DirectML inference, or output upload.

## RX 560 first in-game log and capture recovery

The first Subnautica log on an RX 560 showed the actual limitation more clearly
than the software-adapter CI:

- RLFN-S x2 processed a 960x540 input in about 1.5 seconds (roughly 0.66
  inference FPS). This is far below real-time frame cadence.
- RLFN NTIRE x4 processed a 480x270 input in about 274 ms (roughly 3.65
  inference FPS). It is faster because it receives one quarter of the target
  width and height, but it still cannot generate a new AI frame at 40-60 FPS.
- The FAS1 counter was previously labelled simply FPS. It counted successful
  output presentations, not neural-network inference throughput. It now logs
  Present FPS and Capture FPS separately.
- The log also showed multi-second gaps with zero new captured/presented frames
  in both RLFN and FSR modes. That points to a Windows.Graphics.Capture delivery
  stall independent of the AI model.

A foreground capture watchdog now recreates the Windows.Graphics.Capture frame
pool after 1.5 seconds without a newly acquired frame. It does not restart the
game or D3D device. The next hardware run must confirm whether this recovers
the observed capture stalls; CI can compile this path but cannot validate the
actual WGC/AMD driver behavior.

RLFN is a spatial, single-frame super-resolution model, not a temporal model.
It does not use motion vectors, previous frames, or temporal accumulation.
Therefore the current freezes are not evidence of a temporal-AI bug. The
stale-output fallback handles delayed AI results; the capture watchdog addresses
the separate case where the game continues rendering but WGC stops delivering
new frames. These two problems must be measured independently.

## Optimization pass 1: DirectML CPU scheduling

The DirectML session keeps ONNX Runtime's CPU-side intra-op and inter-op
thread counts at one. The neural network's heavy operators execute through
DirectML on the selected GPU; a large ORT CPU worker pool can otherwise add
thread scheduling and CPU contention alongside the game and capture threads.
This is a conservative scheduling choice, not a guaranteed GPU speedup.
The DirectML-required sequential execution mode and disabled memory pattern
remain unchanged.

This setting must be compared on target hardware using the same model,
resolution, scene and driver. Record worker time, readback/preparation time,
upload-call time, AI output age and game Present FPS before and after. Keep the
change only if it improves frame-time consistency or reduces CPU contention
without regressing inference throughput.

## GPU-resident tensor path: live experimental implementation

The DirectML path now has a live shared-resource route rather than only an
interop diagnostic. It does not wrap the WGC surface directly; it downsamples
that capture into dedicated, single-mip D3D11 NT-shared RGBA8 resources.

1. D3D11 pre-downscales the current capture into a dedicated shared input
   texture and signals the shared fence.
2. The DirectML worker's D3D12 compute queue waits for that producer value and
   converts RGBA8 into planar NCHW RGB float32 values in a persistent default-
   heap tensor buffer.
3. The existing DirectML external-resource binding runs inference on that
   D3D12 buffer and writes the model output into a second GPU tensor buffer.
4. D3D12 compute converts the output tensor into a shared RGBA8 texture.
5. A completion fence lets D3D11 consume the output. A display-side release
   value prevents D3D12 from overwriting the texture while the renderer is
   still presenting that source image.
6. The worker is single-flight and carries the original capture timestamp and
   source sequence. Old results are discarded. The CPU staging route remains
   available when shared resource/fence setup is unsupported.

The active route avoids per-frame staging Map, CPU RGBA-to-NCHW packing, CPU
NCHW-to-RGBA conversion, and D3D11 output upload. It is GPU-resident, but not
fully asynchronous: Ort::Session::Run and the worker completion wait may still
synchronize the CPU. The route is not release-ready until CI compilation,
shared-texture runtime behavior, numerical parity, repeated-frame ownership,
resize/device-loss recovery, and physical RX 560 tests pass. Keep the CPU
fallback until those acceptance gates are complete.

## Runtime design decision

Use ONNX Runtime with a DirectML execution provider for the first native
Windows prototype, behind a backend abstraction. Do not start Python for
each frame. Load the ONNX model once, keep the session alive, and serialize
calls to a DirectML session.

DirectML's ONNX Runtime provider runs on Direct3D 12. The FAS1 renderer is
currently Direct3D 11. A production-quality path should therefore use a
GPU-to-GPU resource bridge rather than downloading every captured frame to
system memory:

1. Create dedicated, single-mip D3D11 shared textures for the preprocessed
   input and output. For NT-handle sharing, set both
   `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` and
   `D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`; Microsoft documents this flag
   combination for `IDXGIResource1::CreateSharedHandle`, and AMD's DirectML
   interop guide uses the same texture flags. FAS1 uses the separate shared
   D3D11/D3D12 fence as its ownership timeline; it does not call
   `IDXGIKeyedMutex::AcquireSync`/`ReleaseSync`. Do not assume the WGC capture
   surface itself is shareable.
2. Create or obtain the D3D12 device for the same DXGI adapter as the D3D11
   device. Create the DML device and compute queue from that D3D12 device, then
   initialize ONNX Runtime through its DML1 provider API.
3. Open the D3D11 shared texture and shared fence on the D3D12 device. Use
   explicit fence handoff between the D3D11 and D3D12 queues; validate ordering
   and resource states on the target Windows and AMD driver versions.
4. Convert the shared image into the model's NCHW float tensor layout on GPU,
   map the D3D12 tensor resource to an ONNX Runtime DML allocation, and bind
   input/output OrtValues to the session.
5. Convert the model output tensor into a shared D3D12 texture that the D3D11
   device can open and sample for presentation.
6. Keep shared-resource allocation, fence creation, and model initialization
   out of the per-frame hot path. Recreate only when dimensions change.

AMD GPUOpen documents both parts of this path: creating a DML device and queue
from an existing D3D12 device, mapping D3D12 resources to ONNX Runtime tensors,
and sharing D3D11/D3D12 textures with fences. Its guide notes that D3D11-to-
D3D12 sharing is texture-based, uses single-mip resources, and requires explicit
synchronization:
- https://gpuopen.com/learn/onnx-directlml-execution-provider-guide-part1/
- https://gpuopen.com/learn/onnx-directlml-execution-provider-guide-part2/

ONNX Runtime documents the DirectML provider and its D3D12 requirements:
https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html

## Important implementation constraints

- **Model scale and working resolution:** for a 1920x1080 target, RLFN-S x2
  receives approximately 960x540 while RLFN NTIRE x4 receives approximately
  480x270. The x2 route retains more source detail when scaling a 720p game to
  1080p, but it also processes more input pixels and may cost more inference
  time. A direct 1280x720 x4 input would produce 5120x2880 and about 169 MiB
  of FP32 RGB output; the x4 route therefore remains capped to a smaller input.
  A 4K output still produces about 95 MiB of FP32 RGB output before activations.
  These allocations remain a memory-pressure risk on a 4 GB GPU.
- **Tiling is likely necessary but is not automatically equivalent:** each
  RLFB contains ESA (Enhanced Spatial Attention). The official ESA block uses
  strided convolution, max-pooling, bilinear interpolation back to the feature
  map size, and attention multiplication. Running ESA independently on crops
  changes its spatial context and interpolation grid. A simple overlap/halo
  does not guarantee pixel-identical output to full-frame inference. Before
  enabling tiles, compare full-frame output with stitched tiled output over
  several image sizes and patterns, then measure seam error and temporal
  changes in moving sequences. Treat tile size and overlap as measured model
  parameters, not guessed constants.
- **Spatial-only behavior:** RLFN processes each frame independently. It has
  no motion vectors or temporal history, so temporal stability and flicker
  must be tested on moving game scenes.
- **Threading/latency:** do not build an unbounded frame queue. A prototype
  should prefer the newest available frame and report dropped/late frames.
- **Fallback:** if model loading, adapter selection, inference, or resource
  synchronization fails, keep the existing FSR path usable. Never leave a
  half-initialized AI mode selected.
- **Compatibility:** the DirectML EP requires a DirectX 12-capable device.
  Current ONNX Runtime documentation notes that DirectML is in sustained
  engineering and points Windows deployments toward Windows ML for newer
  provider-management capabilities. Keep the runtime provider behind an
  interface so that this choice can evolve.

## Implemented RLFN frame path and validation status

## Live render path and CPU compatibility fallback

When DirectML shared-resource setup succeeds, the live path follows the
GPU-resident sequence described above. No frame-sized CPU tensor or RGBA
buffer is produced on that route. The shared output flows into the existing
viewport fit, optional RCAS, and D3D11 presentation stages.

The CPU staging bridge remains the compatibility route for the CPU execution
provider and for DirectML devices whose shared texture/fence setup fails:

1. D3D11 bilinear prepass downsamples the captured frame to approximately one
   quarter of the output viewport (480x270 for a 1920x1080 target).
2. A D3D11 staging texture is mapped on the CPU and converted from BGRA/RGBA
   into NCHW RGB float32 values.
3. A bounded single-flight worker runs the resident ONNX Runtime DirectML
   session. New captures are dropped while inference is busy.
4. The worker validates the model tensor and converts NCHW float32 output
   into interleaved RGBA8 on its background thread. The render thread only swaps
   the completed byte buffer and uploads it into a D3D11 texture, avoiding a
   full-frame per-pixel conversion on the render thread.
5. The output is fitted to the viewport if needed, optionally sharpened by
   RCAS, and presented.
6. The last valid AI output remains cached while its source sequence remains the
   latest captured game frame. A newly captured frame invalidates the older AI
   sequence immediately, so the renderer uses the new live source through FSR1
   while RLFN works on a stable image. Completed inference is accepted only if
   its source timestamp is within the configured 2500 ms freshness window.
   This allows the measured ~1.5 s RX 560 x2 run to complete without silently
   lowering model-input quality. FSR1 remains active before the first AI result
   and whenever model initialization or frame processing fails.

The path still reads the reduced frame back to CPU and uploads the inference
result back to D3D11. It is not GPU-resident or zero-copy. Both CPU image-layout
conversions now have SSE2 paths that process four pixels per iteration, with
scalar tails for arbitrary widths and non-SSE2 builds. Input conversion
respects the staging row pitch; output conversion preserves the existing
clamping, round-to-nearest (+0.5), opaque alpha, and non-finite rejection.
Selftests compare SIMD output byte-for-byte against the scalar reference,
including padded rows and edge values. This reduces CPU packing/unpacking
overhead without changing model tensors or pixels. The D3D11 texture upload
itself remains on the render thread and is still a measured optimization
target. The model input has a 1-megapixel guard, and inference throughput
determines how often a new AI frame can be presented. The launcher now exposes RLFN as **experimental**, after a
warning/confirmation prompt; this does not mean performance or physical-GPU
compatibility has been established.

The native DirectML runtime obtains the DXGI adapter from FAS1's active D3D11
device, creates a matching D3D12 device and compute queue, creates the
`IDMLDevice` from that D3D12 device, and initializes ONNX Runtime through the
DML1 API. The DML external-resource test wraps caller-owned D3D12 input/output
buffers with `CreateGPUAllocationFromD3DResource` and binds them as DML OrtValues.
This separate diagnostic path currently uses CPU upload/readback; it is not
the game renderer's resource path.


### Quality-locked CPU conversion optimization

The automatic inference-time quality reduction (100% → 66.7% → 50% model
input) has been removed. FAS1 now honors the selected RLFN input-quality
profile rather than silently reducing input detail when inference is slow.
On hardware that cannot execute the model in real time, AI updates remain
infrequent; new game frames continue through the live FSR1 path. This is an
explicit quality-versus-refresh-rate choice, not a claim that RLFN is
real-time on the RX 560.

The default source-frame freshness limit is 2500 ms instead of 1000 ms. The
first RX 560 log measured about 1500 ms for RLFN-S x2 at 960x540; the previous
one-second threshold would reject that completed result even when the scene
had remained unchanged. A result is still dropped immediately when its source
sequence no longer matches the latest captured frame. Static scenes may keep
their matching cached AI output, because age alone does not mean that a
paused/menu image is stale. WGC capture recovery remains a separate watchdog.

### Render-thread hitch reduction and frame-cadence telemetry

The first hardware test showed that the render thread consumed the complete
NCHW output tensor and converted every pixel to RGBA8 after the worker finished.
That loop touched millions of output values and could cause a short presentation
hitch even though ONNX inference ran in the background. The worker now validates
and converts its completed result to RGBA8 before publishing it. The render
thread takes the completed byte buffer and performs the D3D11 texture upload.

The renderer also reports three independent rates: successful presentations,
new Windows.Graphics.Capture frames, and completed RLFN output frames per
second. It reports the live age of the most recently uploaded AI output, the
worker time (inference plus CPU output conversion), CPU readback/preparation
time, and the D3D11 output-upload call time. This avoids treating the
presentation loop as AI throughput. Worker smoke tests compare the converted
RGBA8 pixels to a CPU reference and verify opaque alpha.

The runtime log now reports one-second-window averages for worker inference plus
CPU output conversion, staging readback/input preparation, and the CPU duration
of the D3D11 output-upload call. Each value includes its sample count and shows
`n/a` when that stage produced no sample in the window. This avoids presenting
a zero from an idle frame as though it were a zero-millisecond inference. The
GPU value remains the timer's non-blocking smoothed estimate, not a measurement
of the complete frame's CPU or presentation latency.

The worker timing is now split into three values: total worker time, ONNX
Runtime inference-call time, and CPU NCHW-to-RGBA8 output-conversion time.
The render log reports separate one-second averages for inference and output
conversion, while preserving total worker time for adaptive input-quality
decisions. This makes the next optimization decision evidence-based: a large
inference value points toward the model/provider/GPU path; a large conversion
value points toward CPU memory traffic and pixel packing. The inference-call
measurement includes provider synchronization performed inside
`Ort::Session::Run`; it is not a pure GPU kernel timestamp.
The RLFN worker thread also runs at below-normal Windows thread priority so
CPU-side inference submission and output conversion yield to the game's
normal-priority render/capture work. This is a CPU scheduling safeguard only;
it does not lower DirectML GPU queue priority or guarantee a GPU-frame-time
improvement.

The foreground gate is process-aware: a popup or secondary top-level window
belonging to the selected game's process is still treated as game focus. This
avoids hiding the output when a game changes the foreground HWND for an
in-process pause/menu dialog. Focus transitions log both the target and
foreground HWND, PID, class and title.

The one-second runtime line also reports render attempts/failures, foreground
skip-loop count, no-image skip-loop count, failed Present calls and occluded
Present statuses. These distinguish common freeze signatures:
- Capture FPS continues while focus-skip loops increase: the selected game
  process is not the foreground application.
- Capture FPS continues while no-image loops increase: the capture SRV/cache
  is unavailable after acquisition or resize.
- Render attempts increase with render failures: the pipeline failed before
  Present.
- Render attempts increase with Present failures or occluded statuses: inspect
  the swapchain/window presentation path.

Only successful non-occluded Present calls contribute to Present FPS.

RLFN freshness is measured from the source frame's capture/readback submission
timestamp, carried through the worker with the inference result. It is not reset
when inference completes. Results older than 1000 ms are discarded before
upload, and the live FSR1 fallback keeps using the newest captured game frame.
The log reports `RLFN stale inference result discarded` with source-frame age.
This prevents a slow inference that began on a pause/menu frame from replacing
the live game image seconds later. The worker selftest verifies exact timestamp
round-trip together with input-buffer recycling. A separate freshness unit test
covers the live one-second boundary, missing timestamps and future timestamps.
Only the synthetic full-frame parity test overrides the limit to three minutes,
because Microsoft Basic Render Driver can take tens of seconds per DirectML
inference; the launcher/game path always uses the default one-second limit.

When measured worker time reaches 1200 ms, the pipeline reduces model input
resolution for subsequent inferences in controlled steps: 100% -> 66.7% -> 50%
of the normal input dimensions. For a 1920x1080 x2 target this yields 960x540,
then 640x360, then 480x270. The same relative steps apply to x4. The scale
decision is covered by native tests for slow, fast, minimum-size and invalid
timing cases. If the source image is still available, the pipeline re-queues
that same source at the lower input size rather than waiting for another
capture event. The model output is fitted to the full presentation viewport
with the existing GPU resampler, so a reduced input can visibly soften detail.
Freshness checks remain unchanged and stale results are still discarded.
The pipeline only disables RLFN after three exceptionally slow (>2 s) results
at the minimum input size; it falls back to live FSR1 instead of blocking the
game indefinitely. This adaptive policy is a measured quality/performance
trade-off, not a zero-copy path or a guarantee of real-time inference.

Pipeline failures emit a rate-limited `RenderFrame failed at ...` diagnostic
with source and viewport dimensions. This distinguishes resource allocation,
invalid inputs, the upscale/fallback pass, and RCAS failures without filling
the log with one error per captured frame.

### Runtime profiling added after the first RX 560 test

The native executable supports a model-only DirectML resolution sweep for
both official models:

```powershell
.\ARS1.exe --rlfn-benchmark .\models\rlfn_s_x2.onnx --rlfn-provider dml
.\ARS1.exe --rlfn-benchmark .\models\rlfn_ntire_x4.onnx --rlfn-provider dml
```

The x2 sweep tests 240x135, 320x180, 480x270 and 960x540 inputs. The x4
sweep tests 160x90, 240x135, 320x180 and 480x270 inputs. Each size gets one
warm-up and three measured runs; the median and model-only inference
throughput are reported. These figures exclude capture, GPU readback, tensor
conversion, output upload, RCAS and presentation, so they are not end-to-end
game FPS.

For a live run, start `FAS1.exe`, select a windowed or borderless game, choose
RLFN-S x2 or RLFN x4 and start the engine. Check `ARS1.log` beside the
executables. Confirm the logged GPU adapter is the intended AMD device, then
compare Present FPS, Capture FPS, AI FPS, AI output age, worker average,
readback average and upload-call average. Present FPS is not AI throughput.
The target-GPU results must be recorded separately from Windows CI results.

### Windows CI evidence

The Windows CI build passes shader compilation, native CPU inference, DirectML
worker inference, external D3D12 tensor-buffer inference, and a synthetic
end-to-end 1920x1080 render test. The end-to-end test compares the entire
DirectML-presented image to a CPU reference. The latest validated run measured
a maximum per-channel pixel error of 1 and a mean error of 0.000092 on the
0..255 scale. Initial FSR fallback, RCAS post-processing, and cached-frame
presentation also passed.

The Windows-hosted runner selected **Microsoft Basic Render Driver**, a
software adapter. Therefore the shared D3D11/D3D12 texture pixel test explicitly
skipped its physical-GPU portion. These results verify the build and software
adapter execution path; they do not measure AMD GPU performance or prove
shared-texture interoperability on the RX 560.

### Remaining acceptance gates on physical hardware

1. Run the packaged build on the RX 560 with a current AMD driver and confirm
   DirectML is using the intended AMD adapter.
2. Verify the actual D3D11/D3D12 shared-texture, tensor conversion, and shared-
   fence path on that physical adapter. The live DirectML route now depends on
   this interop, so failure must trigger the retained CPU staging fallback.
3. Test Windows.Graphics.Capture against several real games in windowed and
   borderless modes, with resize/minimize/restore. Protected windows, exclusive
   fullscreen, anti-cheat restrictions, and unsupported HDR formats can limit
   capture; universal compatibility cannot be guaranteed.
4. Measure capture, preprocessing, inference, output conversion, RCAS, and
   presentation latency separately; record frame cadence, dropped frames, and
   memory use.
5. Test static and moving 3D scenes for visual artifacts, flicker, and stability.
6. The GPU-resident bridge is now implemented. Consider tiling or a different
   provider only after measuring it and validating numerical quality.
7. Do not advertise 60 FPS or comparable performance to dedicated upscalers
   until the target GPU demonstrates it in end-to-end testing.

### GPU-resident interop validation milestone

The D3D11/D3D12 interop selftest compiles and dispatches a D3D12 compute
shader against a D3D11-created NT-shared RGBA8 texture with UAV capability.
It verifies producer and completion fence handoff and checks the resulting
pixel values on D3D11. The live DirectML pipeline now uses the same class of
shared-texture/fence bridge for RGBA-to-NCHW conversion, DirectML external-
resource inference, and NCHW-to-RGBA conversion. This moves CPU staging to
compatibility-fallback status; it does not yet establish the live path's
correctness on AMD hardware.

The next live-path stages are: (1) D3D11 downscale into a shared texture,
(2) D3D12 compute conversion from RGBA texture to planar NCHW float buffer,
(3) DirectML external-resource inference on that buffer,
(4) D3D12 compute conversion from NCHW output to shared RGBA texture, and
(5) D3D11 presentation after a completion-fence wait. The CPU readback route
remains the production fallback until the full chain passes pixel parity,
resize/device-loss, lifetime, and AMD hardware tests.

### Capture-frame identity and freshness synchronization

The WGC acquisition path now stamps every `CapturedFrame` with a
`steady_clock` timestamp immediately after `TryGetNextFrame()` succeeds.
The main loop passes that timestamp to `UpscalerPipeline::NotifyNewSourceFrame`.
The pipeline keeps the timestamp attached to the current source sequence and
copies it into the asynchronous RLFN readback slot. It is not refreshed when
the render loop later schedules inference.

RLFN checks the original capture age both before submitting work and after the
worker finishes. It also compares the inference's source sequence with the
latest captured sequence before uploading or presenting the result. A result
from an earlier game frame is discarded, with the old and current sequence
numbers logged. This prevents a slow AI result from replacing a newer game
frame and makes the freshness limit measure capture-to-output age rather than
inference-scheduling-to-output age.

This is a synchronization/correctness improvement, not the GPU-resident
conversion itself. The live pipeline still uses D3D11 staging readback,
CPU RGBA-to-NCHW conversion, and a CPU output upload. The existing
`RunD3D12Resources` DirectML binding and D3D11/D3D12 shared-fence selftest
remain groundwork; the full shared-texture → GPU tensor conversion → DML →
shared output texture route is not enabled until its resource-state, lifetime,
resize, device-loss, pixel-parity, and physical AMD-GPU tests are complete.

## Runtime provider constraints

The current FAS1 renderer is D3D11, while ONNX Runtime's DirectML provider is D3D12-backed. The DML1 interface accepts a DirectML device and D3D12 command queue created from the same parent D3D12 device. A D3D11 texture can be shared to that device through a DXGI shared handle, but it must be created with the required sharing flags and coordinated with a shared fence. The model's NCHW float tensor still needs a GPU preprocessing/postprocessing layout conversion; merely opening the D3D11 texture as an ID3D12Resource does not make it a ready-to-use tensor.

DirectML session constraints: disable memory-pattern optimization, use sequential execution, and serialize calls to a session. AMD also notes that `Ort::Session::Run` can introduce CPU synchronization even when tensors stay on GPU, so GPU sharing reduces data movement but does not guarantee zero CPU wait. The provider is in sustained engineering; Microsoft's current Windows guidance recommends evaluating WinML for new Windows deployments. Keep the inference backend abstracted so provider choice can be revisited.

References:
- https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
- https://onnxruntime.ai/docs/get-started/with-windows.html
