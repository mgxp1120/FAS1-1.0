# RLFN x4 experiment for FAS1

This folder prepares and validates the official ByteDance RLFN NTIRE x4 model.
It is a standalone model-conversion and image-validation stage, not yet a
real-time game backend. The current FAS1 renderer remains unchanged.

## 1. Obtain the upstream model

Clone https://github.com/bytedance/RLFN and follow its README to obtain the
pretrained checkpoint. Expected files:
- model/rlfn_ntire.py
- model_zoo/rlfn_ntire_x4.pth

Keep upstream license notices with redistributed source or weights. Check
the license and terms of every dependency and model asset before packaging.

## 2. Install dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch onnx onnxruntime opencv-python numpy
```

To try DirectML for offline image inference, use a compatible ONNX Runtime
installation that exposes DmlExecutionProvider. Verify available providers:

```powershell
python -c "import onnxruntime as o; print(o.get_available_providers())"
```

DirectML image inference does not mean the FAS1 D3D11 frame pipeline is
already connected to DirectML.

## 3. Export the checkpoint

```powershell
python tools/rlfn/export_onnx.py --rlfn-root C:\src\RLFN --weights C:\src\RLFN\model_zoo\rlfn_ntire_x4.pth --output assets\models\rlfn_ntire_x4.onnx
```

The graph accepts NCHW RGB float32 tensors in the 0..255 range and produces
a 4x spatial output. Dynamic height/width axes are enabled.

## 4. Test a game screenshot

```powershell
python tools/rlfn/infer_image.py --model assets\models\rlfn_ntire_x4.onnx --input C:\captures\subnautica_960x540.png --output rlfn_result.png
```

Add --provider DmlExecutionProvider only if that provider is listed by
ONNX Runtime on the machine.

## 5. Benchmark inference

```powershell
python tools/rlfn/benchmark.py --model assets\models\rlfn_ntire_x4.onnx --input C:\captures\subnautica_960x540.png --provider DmlExecutionProvider --warmup 5 --iterations 30
```

Use CPUExecutionProvider if DirectML is not available. The reported FPS is
model-inference-only throughput. It excludes capture, GPU resource transfers,
post-processing and presentation, so it is not the game's final FPS.

## Integration constraints

- The upstream checkpoint is x4: 960x540 becomes 3840x2160. Presenting at
  1080p needs an additional downscale pass. 720p to 1080p is not a native
  RLFN scale.
- Offline ONNX testing does not prove 60 FPS, low latency, D3D11 zero-copy
  interoperability, or stable behavior on moving 3D scenes.
- FAS1 currently captures and processes frames on D3D11. A real DirectML
  backend needs an explicit GPU interop design.
- Do not launch a Python subprocess once per frame. The final backend must
  keep the model session alive and process frames in-process.
- The real-time C++ backend, interactive settings UI, performance telemetry
  and fallback behavior are a subsequent stage after model export and AMD
  GPU benchmarking are validated.