# ByteDance RLFN x2/x4 experiment for FAS1

FAS1 now packages two official ByteDance RLFN variants:

- **RLFN-S x2** (rlfn_s_x2.pth / rlfn_s_x2.onnx) — preferred first candidate for 720p-to-1080p because its scale is a better match.
- **RLFN NTIRE x4** (rlfn_ntire_x4.pth / rlfn_ntire_x4.onnx) — retained for larger scaling ratios and comparison.

Both checkpoints are pinned to upstream commit
bccfde91bf8b2de80789ec033a029e6f2a932330. Their exact byte sizes and Git
blob hashes are recorded in model_manifest.json and checked before export.
The exported ONNX models include ars1.scale metadata; the native runtime
reads this value instead of guessing the scale from a filename.

## Why x2 matters for 720p -> 1080p

The first FAS1 prototype used an x4 model. To produce a 1920x1080 output it
reduced a 1280x720 capture to roughly 480x270, then reconstructed 1920x1080.
That discarded too much source detail before the network even ran.

The x2 model needs roughly 960x540 input for a 1920x1080 output. This still
resizes the captured 720p frame, but it preserves substantially more spatial
information than the x4 route. It is a better scale match, not a guarantee of
high FPS: the actual RX 560 inference time still needs to be measured.

## 1. Obtain the upstream source and checkpoints

Clone https://github.com/bytedance/RLFN and check out the pinned commit above.
Fetch either checkpoint with the integrity-checked downloader:

~~~powershell
python tools/rlfn/fetch_checkpoint.py --variant rlfn-s-x2 --output assets\models\rlfn_s_x2.pth
python tools/rlfn/fetch_checkpoint.py --variant ntire-x4 --output assets\models\rlfn_ntire_x4.pth
~~~

The downloader checks the exact file size and Git blob SHA-1 before writing
the checkpoint. The matching upstream model definitions are:

- x2: model/rlfn_s.py (RLFN_S)
- x4: model/rlfn_ntire.py (RLFN_Prune)

Keep upstream license notices with redistributed source or weights. Check
the license and terms of every dependency and model asset before packaging.

## 2. Install dependencies

~~~powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch onnx onnxruntime numpy
~~~

To check DirectML availability in an ONNX Runtime installation:

~~~powershell
python -c "import onnxruntime as o; print(o.get_available_providers())"
~~~

## 3. Export and validate

Export RLFN-S x2:

~~~powershell
python tools/rlfn/export_onnx.py --variant rlfn-s-x2 --rlfn-root C:\src\RLFN --weights assets\models\rlfn_s_x2.pth --output assets\models\rlfn_s_x2.onnx --verify-runtime
~~~

Export RLFN NTIRE x4:

~~~powershell
python tools/rlfn/export_onnx.py --variant ntire-x4 --rlfn-root C:\src\RLFN --weights assets\models\rlfn_ntire_x4.pth --output assets\models\rlfn_ntire_x4.onnx --verify-runtime
~~~

The exporter uses torch.load(weights_only=True), checks the ONNX graph,
and compares ONNX Runtime CPU output against PyTorch on a deterministic
input. Default tolerances are rtol=1e-4 and atol=0.02 in the model's
0..255 pixel scale.

The official ByteDance test path converts RGB images to NCHW float32 and
divides pixel values by 255 before the network. FAS1 keeps its existing native
0..255 tensor interface: the exported ONNX wrapper divides by 255 before the
official network and multiplies the result by 255 afterward. The exporter
stores the external input range, internal network input range, output range,
scale, architecture, and publisher in ONNX metadata; the native runtime
rejects models with a missing or incompatible preprocessing contract.
Dynamic height/width axes are enabled.

Run the contract validator for either model:

~~~powershell
python tools/rlfn/validate_model.py --model assets\models\rlfn_s_x2.onnx --provider CPUExecutionProvider
python tools/rlfn/validate_model.py --model assets\models\rlfn_ntire_x4.onnx --provider CPUExecutionProvider
~~~

The validator checks the declared scale and exact output dimensions on
multiple small synthetic inputs. These tests establish model/graph
compatibility, not real-time game performance.

## 4. Native FAS1 usage

The launcher offers two experimental modes:

- AI Super Resolution (RLFN-S x2)
- AI Super Resolution (RLFN x4)

For a 1920x1080 viewport, the current native path derives the model input
size from the selected model scale. x2 uses approximately 960x540; x4 uses
approximately 480x270. The launcher asks for confirmation because neither
mode has been proven production-ready on every GPU or game.

The runtime keeps the ONNX session alive and uses a single-flight DirectML
worker. It retains the last valid AI frame while inference is running, but
never presents that cached frame indefinitely: after 1000 ms without a fresh
AI result, it switches to the live FSR path until a new result is available.
The D3D11 capture readback uses a bounded two-slot staging ring and event
queries, so the render thread does not immediately block on a GPU-to-CPU Map.
It drops older frames rather than building a stale queue.

**Important limitation:** the current frame path is still not zero-copy. It
uses GPU downscale, asynchronous staging readback, CPU NCHW conversion,
DirectML inference, CPU output conversion, and D3D11 upload. The async ring
reduces avoidable render-thread waiting, but it does not remove the model's
compute cost or the CPU/GPU transfers.

## 5. Benchmark model inference

The native executable includes a resolution sweep:

~~~powershell
.\ARS1.exe --rlfn-benchmark .\models\rlfn_s_x2.onnx --rlfn-provider dml
.\ARS1.exe --rlfn-benchmark .\models\rlfn_ntire_x4.onnx --rlfn-provider dml
~~~

It warms up each model and reports the median of three inference runs. The x2
sweep includes 240x135, 320x180, 480x270, and 960x540 (the 1080p target input);
the x4 sweep includes 160x90, 240x135, 320x180, and 480x270. Each result
includes model output dimensions and theoretical inference FPS. These timings exclude capture, staging
readback, CPU tensor conversion, upload, sharpening, and presentation. They
are not game FPS.

The engine also records the live capture/model/viewport dimension mapping
and the first completed inference time in ARS1.log.

## Integration constraints and next work

- The 1 MP input guard remains in place. Large targets can still create
  substantial output tensors and model activations.
- DirectML inference time varies by adapter and driver. Windows CI uses a
  software render adapter, so CI correctness results do not predict RX 560
  performance.
- The current model is spatial, not temporal. It does not consume motion
  vectors or depth from the game.
- The capture path sees the composed game window, not the game's internal
  render buffers. It cannot reliably recover depth, motion vectors, or
  engine-specific anti-aliasing data from every game.
- Do not launch a Python subprocess once per frame. The model session must
  remain resident and execute in-process.
- The next major performance step is a real GPU-resident D3D11/D3D12 tensor
  bridge. The current external D3D12 OrtValue path is a diagnostic path, not
  yet the production capture-to-model path.

See docs/RLFN_RUNTIME_ARCHITECTURE.md for the interop design and remaining
hardware validation gates.
