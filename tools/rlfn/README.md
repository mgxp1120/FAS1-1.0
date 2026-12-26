# RLFN x4 experiment for FAS1

This folder prepares and validates the official ByteDance RLFN NTIRE x4 model.
FAS1 contains a native ONNX Runtime C++ session, a bounded DirectML worker, and
an end-to-end D3D11 render path. The launcher exposes RLFN as an explicitly
experimental mode with a confirmation prompt. The current game-renderer bridge
still uses CPU staging readback and CPU-to-D3D11 upload; it is a correctness
implementation, not the intended high-performance GPU-resident design.

## 1. Obtain the upstream model

Clone https://github.com/bytedance/RLFN and check out the pinned upstream
commit `bccfde91bf8b2de80789ec033a029e6f2a932330` to obtain the matching
model source. The model provenance and tensor contract are recorded in
`tools/rlfn/model_manifest.json`.
The official NTIRE x4 checkpoint can be fetched directly into FAS1 with an
integrity-checked downloader:

~~~powershell
python tools/rlfn/fetch_checkpoint.py --output assets\\models\\rlfn_ntire_x4.pth
~~~

The downloader fetches from the pinned upstream commit and checks the Git blob
SHA-1 and expected file size, and
writes the checkpoint only after both checks pass. Expected upstream source:
- model/rlfn_ntire.py

Expected local checkpoint:
- assets/models/rlfn_ntire_x4.pth

Keep upstream license notices with redistributed source or weights. Check
the license and terms of every dependency and model asset before packaging.

## 2. Install dependencies

~~~powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch onnx onnxruntime opencv-python numpy
~~~

To try DirectML for offline image inference, use a compatible ONNX Runtime
installation that exposes DmlExecutionProvider. Verify available providers:

~~~powershell
python -c "import onnxruntime as o; print(o.get_available_providers())"
~~~

The image and benchmark tools share a session helper that configures sequential
execution and disables memory-pattern optimization, as required by DirectML.
DirectML image inference does not mean the FAS1 D3D11 frame pipeline is already
connected to DirectML.

## 3. Export and validate the checkpoint

~~~powershell
python tools/rlfn/export_onnx.py --rlfn-root C:\src\RLFN --weights C:\src\RLFN\model_zoo\rlfn_ntire_x4.pth --output assets\models\rlfn_ntire_x4.onnx --verify-runtime
~~~

The exporter uses a weights-only checkpoint load, checks the ONNX graph, and
when --verify-runtime is selected compares ONNX Runtime CPU output against
the PyTorch model on a deterministic test tensor. It fails on output-shape
mismatches and numerical differences beyond the explicit defaults
`rtol=1e-4` and `atol=0.02` in the model's 0..255 pixel scale. These tolerances
account for small floating-point kernel differences without accepting large
image-value deviations; override them only when justified by measured results.

The graph accepts NCHW RGB float32 tensors in the 0..255 range and produces
a 4x spatial output. Dynamic height/width axes are enabled. The 0..255 range
matches the official RLFN NTIRE test code.

## 4. Validate the exported ONNX model

Run the contract validator before image tests:

~~~powershell
python tools/rlfn/validate_model.py --model assets\\models\\rlfn_ntire_x4.onnx --provider CPUExecutionProvider
~~~

It checks the ONNX graph, one-input/one-output NCHW float32 RGB contract, and exact 4x output dimensions on multiple small synthetic sizes. Use `--provider DmlExecutionProvider` only when DirectML is listed by ONNX Runtime. These small tests validate graph compatibility, not full-frame performance or game integration.

## 5. Test a game screenshot

~~~powershell
python tools/rlfn/infer_image.py --model assets\models\rlfn_ntire_x4.onnx --input C:\captures\subnautica_960x540.png --output rlfn_result.png
~~~

Add --provider DmlExecutionProvider only if that provider is listed by
ONNX Runtime on the machine.

## 6. Benchmark inference

~~~powershell
python tools/rlfn/benchmark.py --model assets\models\rlfn_ntire_x4.onnx --input C:\captures\subnautica_960x540.png --provider DmlExecutionProvider --warmup 5 --iterations 30
~~~

Use CPUExecutionProvider if DirectML is not available. The reported FPS is
model-inference-only throughput. The tools also verify that image inference
returns finite values with the expected exact 4x output dimensions. It excludes capture, GPU resource transfers,
post-processing and presentation, so it is not the game's final FPS.

## Integration constraints

- The upstream checkpoint is x4. The current diagnostic bridge first downsamples
  the captured frame on the D3D11 GPU to approximately one quarter of the target
  viewport dimensions, then runs RLFN x4. For a 1920x1080 target, the network
  receives about 480x270 and returns 1920x1080. This reduces compute and memory,
  but discards some captured source detail before reconstruction.
- The 1080p FP32 RGB model output is about 23.7 MiB; 4K output is about 94.9 MiB,
  before model activations and runtime allocations. The 1 MP model-input guard
  remains in place. Tiling or lower target sizes may still be needed.
- Offline ONNX testing does not prove 60 FPS, low latency, D3D11/D3D12
  interoperability, or stable behavior on moving 3D scenes.
- FAS1 currently captures and processes frames on D3D11. A real DirectML
  backend needs explicit shared GPU resources and synchronization.
- Do not launch a Python subprocess once per frame. The final backend must
  keep the model session alive and process frames in-process.
- The current launcher exposes RLFN only after an experimental-mode warning.
  The engine keeps an FSR fallback before the first AI result and on inference
  errors, and it continues presenting the last valid AI frame while the worker
  is busy. See docs/RLFN_RUNTIME_ARCHITECTURE.md for the current architecture
  and remaining hardware validation gates.


## Native runtime and current validation status

The Windows engine links the pinned ONNX Runtime DirectML package and matching
DirectML redistributable. It creates a D3D12 device and compute queue on the
same DXGI adapter as the D3D11 renderer, creates the DirectML device, and
initializes the resident ONNX Runtime session through the DML1 API.

Before changing the model input size or selecting a lighter network, measure the
actual DirectML inference cost on the target GPU. The native engine now includes
a model-only resolution sweep:

~~~powershell
.\ARS1.exe --rlfn-benchmark .\models\rlfn_ntire_x4.onnx --rlfn-provider dml
~~~

It warms up each size, then reports the median of three runs at 160x90,
240x135, 320x180, and 480x270, including the x4 output size and theoretical
inference FPS. These numbers deliberately exclude capture, staging readback,
CPU tensor conversion, output upload, sharpening, and presentation. Do not
interpret them as game FPS; use them to separate model compute cost from the
rest of the pipeline. The engine also logs the actual capture-to-model-to-
viewport dimension mapping and the first live inference time in ARS1.log.

The current frame path is:

1. Capture a selected window through Windows.Graphics.Capture.
2. Downscale on the D3D11 GPU to approximately one quarter of the target
   viewport dimensions (480x270 for a 1920x1080 target).
3. Read the reduced texture back through a D3D11 staging texture and convert
   BGRA/RGBA pixels into the model's NCHW RGB float tensor.
4. Submit at most one frame to the background DirectML worker. New captures
   are dropped while inference is busy rather than queued indefinitely.
5. Convert the x4 output tensor to RGBA, upload it to a D3D11 texture, apply
   the optional RCAS pass, and present it.
6. Keep the most recent valid AI output visible while the next inference runs.
   Before the first valid AI result, after an inference error, or when the
   model/DirectML backend cannot initialize, use FSR1 as a temporary fallback
   instead of showing a blank frame or closing the capture session.

The current path is a correctness bridge. CPU staging readback and CPU-to-D3D11
upload still occur each inference, and the model input is capped at 1 megapixel.
It is not a zero-copy GPU pipeline and the output cadence is limited by model
throughput. It may be too slow for real-time game use on some GPUs.

### What Windows CI currently validates

The GitHub Actions Windows job builds the Release binaries, checks embedded
shaders, runs native CPU and DirectML inference against the official checkpoint,
tests D3D12 external tensor buffers, and runs an end-to-end 1920x1080 frame
pipeline test. The end-to-end test compares the complete DirectML output with a
CPU reference. The latest validated run reported maximum per-channel pixel
error of 1 and mean error of 0.000092 on the 0..255 scale. It also passed the
initial FSR fallback, RCAS post-processing, and cached-frame presentation tests.

Important limitation: the Windows-hosted CI runner used **Microsoft Basic
Render Driver**, not a physical AMD GPU. The D3D11/D3D12 shared-texture pixel
test therefore logs a skip on that software adapter. CI proves the model and
software execution path build and pass its synthetic tests, but it does not
prove RX 560 performance, physical-driver interoperability, capture behavior
in every game, or stability in moving scenes.

### Remaining hardware validation

- Run the packaged app on a physical AMD GPU, beginning with the RX 560.
- Verify DirectML selects the intended AMD adapter and that the first inference
  completes without device removal, driver errors, or excessive memory use.
- Test windowed and borderless games, resize handling, HDR/SDR formats, and
  supported capture paths. Protected content, exclusive fullscreen, and
  anti-cheat restrictions can still prevent capture; compatibility with every
  game cannot be guaranteed.
- Measure end-to-end latency, output cadence, dropped frames, and memory use.
  Do not advertise 60 FPS until measurements on the target hardware demonstrate
  it.
- Test static and moving scenes for flicker, artifacts, and visual stability.
- The current model-input downscale sacrifices captured source detail to keep
  the x4 output near the display resolution. Tiling or GPU-resident sharing may
  improve performance later, but must be measured against the full-frame model.

The launcher labels RLFN as **experimental** and asks for confirmation before
starting it. It is available for controlled testing, not presented as a
performance-validated replacement for FSR or Lossless Scaling.


## Runtime integration notes (December 2026)

The current renderer is D3D11. ONNX Runtime's DirectML execution provider uses Direct3D 12 internally. Its DML1 API can accept a DirectML device and D3D12 command queue, but both must belong to the same D3D12 device. This does not automatically make the existing D3D11 capture texture shareable: an explicit D3D11/D3D12 resource-sharing and synchronization design is still required.

DirectML also requires sequential session execution, disabled memory-pattern optimization, and serialized calls to a given session. DirectML is currently in sustained engineering; Microsoft's current Windows guidance points new Windows deployments toward WinML. FAS1 will keep the runtime boundary isolated so the provider can be changed without rewriting capture/presentation.

The next runtime milestone after real-checkpoint export/parity is to design and benchmark a resident inference path and the full capture-to-present pipeline. References: [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) and [ONNX Runtime on Windows](https://onnxruntime.ai/docs/get-started/with-windows.html).
