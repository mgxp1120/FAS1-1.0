# RLFN x4 experiment for FAS1

This folder prepares and validates the official ByteDance RLFN NTIRE x4 model.
It is a standalone model-conversion and image-validation stage, not yet a
real-time game backend. The current FAS1 renderer remains unchanged.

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

- The upstream checkpoint is x4: 960x540 becomes 3840x2160. Presenting at
  1080p needs an additional downscale pass. 1280x720 becomes 5120x2880.
- A full-frame FP32 RGB output at 1280x720 input is about 169 MiB, before
  model activations and runtime allocations. Tiled inference may be required.
- Offline ONNX testing does not prove 60 FPS, low latency, D3D11/D3D12
  interoperability, or stable behavior on moving 3D scenes.
- FAS1 currently captures and processes frames on D3D11. A real DirectML
  backend needs explicit shared GPU resources and synchronization.
- Do not launch a Python subprocess once per frame. The final backend must
  keep the model session alive and process frames in-process.
- The C++ backend, interactive settings UI, performance telemetry and
  fallback behavior are subsequent stages. See
  docs/RLFN_RUNTIME_ARCHITECTURE.md for the integration design.


## Current FAS1 integration status

The launcher now exposes **AI Super Resolution (RLFN x4) - em integração** as a visible mode, but deliberately blocks startup for that selection. The command-line engine also accepts `--mode rlfn` only to return a clear "not runtime-enabled" diagnostic. It will never silently substitute FSR or bilinear for an AI request.

This is an honest UI/configuration milestone, not a working game upscaler yet. A dedicated CI job now downloads and verifies the pinned official checkpoint, exports it using the pinned upstream architecture, compares PyTorch and ONNX Runtime outputs, and validates the real exported graph. The first full run passed: the official checkpoint loaded strictly, ONNX graph checking passed, numerical parity passed (max absolute error 0.0111694; mean absolute error 0.00127957), and three dynamic input sizes produced exact 4x output shapes. A resident C++ inference backend with a viable GPU resource-sharing path remains a separate blocker. FSR Quality and Bilinear Performance remain available.


## Runtime integration notes (December 2026)

The current renderer is D3D11. ONNX Runtime's DirectML execution provider uses Direct3D 12 internally. Its DML1 API can accept a DirectML device and D3D12 command queue, but both must belong to the same D3D12 device. This does not automatically make the existing D3D11 capture texture shareable: an explicit D3D11/D3D12 resource-sharing and synchronization design is still required.

DirectML also requires sequential session execution, disabled memory-pattern optimization, and serialized calls to a given session. DirectML is currently in sustained engineering; Microsoft's current Windows guidance points new Windows deployments toward WinML. FAS1 will keep the runtime boundary isolated so the provider can be changed without rewriting capture/presentation.

The next runtime milestone after real-checkpoint export/parity is to design and benchmark a resident inference path and the full capture-to-present pipeline. References: [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) and [ONNX Runtime on Windows](https://onnxruntime.ai/docs/get-started/with-windows.html).
