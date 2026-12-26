# RLFN real-time backend: integration design

Status: design decision for the next implementation stage. This document does
not claim that the RLFN backend is integrated or that real-time performance
has been demonstrated.

## Current FAS1 path

The current capture path supplies an ID3D11ShaderResourceView from
Windows.Graphics.Capture. UpscalerPipeline::RenderFrame runs the FSR EASU or
Bilinear compute shader, optionally runs RCAS, then presents a D3D11 texture.
The IUpscalerBackend interface exists, but the render path still selects the
built-in shaders directly. The launcher currently exposes only FSR Quality
and Bilinear Performance.

RLFN cannot be dropped into an HLSL compute-shader slot. It is a convolutional
neural network exported as an ONNX graph and needs an inference runtime.

## Model contract

The upstream ByteDance implementation defines RLFN_Prune with a 4x
PixelShuffle output. Its official test code converts images to RGB tensors,
multiplies the tensor by 255, runs the network, then divides the result by
255. The FAS1 exporter therefore uses NCHW RGB float32 in the 0..255 range.
The model repository reports 0.317 million parameters and 19.70 GFLOPs for
its published 256x256 input benchmark; that published measurement is not a
prediction of FAS1 performance on an RX 560.

Sources:
- https://github.com/bytedance/RLFN
- https://raw.githubusercontent.com/bytedance/RLFN/main/model/rlfn_ntire.py
- https://raw.githubusercontent.com/bytedance/RLFN/main/test_demo.py

## Runtime design decision

Use ONNX Runtime with a DirectML execution provider for the first native
Windows prototype, behind a backend abstraction. Do not start Python for
each frame. Load the ONNX model once, keep the session alive, and serialize
calls to a DirectML session.

DirectML's ONNX Runtime provider runs on Direct3D 12. The FAS1 renderer is
currently Direct3D 11. A production-quality path should therefore use a
GPU-to-GPU resource bridge rather than downloading every captured frame to
system memory:

1. Copy the captured frame into a dedicated, single-mip D3D11 shared texture.
   The texture needs the sharing flags and format/layout expected by the
   D3D12 side. The captured WGC surface itself must not be assumed shareable.
2. Open the shared texture on the matching D3D12 device.
3. Use explicit synchronization between D3D11 and D3D12 before reading and
   after inference. A keyed mutex/fence design must be validated on the target
   Windows and AMD driver versions.
4. Convert the shared image into the model's NCHW float tensor layout and
   bind input/output resources to ONNX Runtime/DirectML.
5. Convert/downsample the 4x model output into the existing D3D11 output
   texture for presentation.
6. Keep resource allocation and model initialization out of the per-frame
   hot path. Recreate only when the input/output dimensions change.

AMD GPUOpen documents a D3D11/D3D12 shared-texture and fence approach for
ONNX Runtime + DirectML interoperability:
https://gpuopen.com/learn/onnx-directlml-execution-provider-guide-part2/

ONNX Runtime documents the DirectML provider and its D3D12 requirements:
https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html

## Important implementation constraints

- **4x output size:** 1280x720 becomes 5120x2880. A single FP32 RGB output
  tensor at that size is about 169 MiB, before intermediate activations and
  other runtime allocations. 960x540 becomes 3840x2160 (about 95 MiB).
  These numbers make full-frame inference a memory-pressure risk on a 4 GB GPU.
- **Tiling is likely necessary:** process bounded low-resolution tiles with
  a verified overlap/halo, crop tile borders, and downsample each valid 4x
  tile into its destination region. Derive the overlap from the model's
  receptive field and test for seams; do not guess it.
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

## Deliberately not used for the final real-time path

A CPU staging implementation (D3D11 readback -> CPU tensor -> DirectML -> CPU
output -> D3D11 upload) can prove correctness, but it introduces a readback,
upload, format conversion, and synchronization round-trip on every frame.
It may be useful as a temporary diagnostic mode, not as the target architecture
for game upscaling.

## Acceptance gates before exposing RLFN in the launcher

1. Export the official checkpoint and pass ONNX graph validation.
2. Compare PyTorch and ONNX Runtime outputs on multiple dimensions and image
   patterns.
3. Validate the shared-resource path with a small synthetic tensor/image
   before connecting it to WGC capture.
4. Verify adapter identity: the D3D11 and D3D12 resources must refer to the
   intended GPU, not silently route inference to another adapter.
5. Measure inference, transfer, preprocessing, postprocessing, and end-to-end
   frame latency separately on the RX 560.
6. Test static and moving scenes for seams, sharpening artifacts, and
   frame-to-frame instability.
7. Enable the RLFN launcher option only after initialization, fallback, and
   failure handling work in a release build.

The feature must not be advertised as 60 FPS until end-to-end tests on the
target hardware demonstrate it.
