# RLFN x4 experiment for FAS1

This folder prepares and validates the official ByteDance RLFN NTIRE x4 model.
FAS1 now contains a native ONNX Runtime C++ session and a diagnostic D3D11 frame
bridge. The game-renderer bridge deliberately still uses CPU staging readback/upload;
the external-buffer test currently uses CPU upload/readback too. These tests
validate DML resource binding and cross-API sharing separately, but the actual
GPU preprocessing -> DML tensor -> shared output texture path is not integrated
yet. It is not the final high-performance game path and is not released
through the launcher yet.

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
- The C++ backend, interactive settings UI, performance telemetry and
  fallback behavior are subsequent stages. See
  docs/RLFN_RUNTIME_ARCHITECTURE.md for the integration design.


## Native runtime and current release gate

The C++ engine now links the pinned ONNX Runtime DirectML package, creates a
D3D12 device and compute queue on the same DXGI adapter as the existing D3D11
renderer, and initializes ONNX Runtime through the DML1 API. The required
DirectML smoke test also wraps caller-owned D3D12 input/output buffers as DML
OrtValues using `CreateGPUAllocationFromD3DResource`. A separate selftest opens
a D3D11 shared texture in D3D12 and verifies cross-API fence handoff. The diagnostic frame
path uses a D3D11 bilinear pass to reduce the captured frame to roughly one
quarter of the target viewport, reads that smaller texture into a staging
texture, and converts RGBA to NCHW RGB. A bounded single-flight worker runs the
resident ONNX session off the render thread; when a result is ready, the render
thread uploads the x4 output to a D3D11 texture and uses the existing GPU
bilinear pass only if the output dimensions need a final fit. New captures are
dropped while inference is busy instead of accumulating stale frames.

This is an explicit correctness bridge, not the intended real-time architecture:
it still performs synchronous CPU readback and CPU-to-D3D11 upload, and currently
limits model input to 1 megapixel. Inference itself runs on a bounded worker, but
output cadence is still limited by model throughput. It may be too slow for game use. The launcher therefore
keeps RLFN marked **em integração** and refuses to start it; the engine also
requires an explicit diagnostic-only command-line flag before the game path can
run. Do not ask users to benchmark it as a playable upscaler yet.

CI now builds the Windows C++ runtime, packages ONNX Runtime and its matching
DirectML redistributable, and runs a native CPU smoke test against the actual
official ONNX model at multiple dynamic sizes. The official checkpoint and
PyTorch/ONNX parity checks remain in CI. The next work is mapping D3D12 tensor buffers into ONNX Runtime DML allocations,
GPU preprocessing/postprocessing through shared D3D11 textures, tiling/memory
validation, and end-to-end measurements on the RX 560 before RLFN is enabled in
the launcher.


## Runtime integration notes (December 2026)

The current renderer is D3D11. ONNX Runtime's DirectML execution provider uses Direct3D 12 internally. Its DML1 API can accept a DirectML device and D3D12 command queue, but both must belong to the same D3D12 device. This does not automatically make the existing D3D11 capture texture shareable: an explicit D3D11/D3D12 resource-sharing and synchronization design is still required.

DirectML also requires sequential session execution, disabled memory-pattern optimization, and serialized calls to a given session. DirectML is currently in sustained engineering; Microsoft's current Windows guidance points new Windows deployments toward WinML. FAS1 will keep the runtime boundary isolated so the provider can be changed without rewriting capture/presentation.

The next runtime milestone after real-checkpoint export/parity is to design and benchmark a resident inference path and the full capture-to-present pipeline. References: [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) and [ONNX Runtime on Windows](https://onnxruntime.ai/docs/get-started/with-windows.html).
