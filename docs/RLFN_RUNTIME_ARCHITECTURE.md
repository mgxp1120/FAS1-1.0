# RLFN real-time backend: integration design

Status: partial native integration exists for diagnostics. This document does
not claim that the RLFN path is release-ready or that real-time performance
has been demonstrated.

## Current FAS1 path

The current capture path supplies an ID3D11ShaderResourceView from
Windows.Graphics.Capture. UpscalerPipeline::RenderFrame runs FSR EASU or Bilinear, optionally runs RCAS,
then presents a D3D11 texture. A diagnostic RLFN branch now exists: it downsamples the capture to the target
quarter-resolution on D3D11, reads back the smaller tensor input, submits it to
a resident ONNX Runtime worker, uploads completed x4 output, and presents it
through the existing D3D11 pipeline. The launcher
still blocks RLFN game launch until the high-performance path is validated.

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

1. Create a dedicated, single-mip D3D11 shared texture for the preprocessed
   input. For the fence-only D3D11/D3D12 handoff used by FAS1, use an NT shared
   handle and do not set `D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`. That flag
   requires every participating device to call `IDXGIKeyedMutex::AcquireSync`
   before access and `ReleaseSync` afterward; D3D12 does not expose keyed
   mutex operations directly. Do not mix keyed-mutex ownership with the
   fence-only protocol. The captured WGC surface itself must not be assumed
   shareable.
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

- **4x output size and working resolution:** a direct 1280x720 model input would
  produce 5120x2880 and about 169 MiB of FP32 RGB output. The diagnostic path
  instead feeds approximately one quarter of the target viewport (480x270 for
  1080p, 320x180 for 720p), so the model output is close to the display size.
  A 4K target still produces about 95 MiB of FP32 RGB output before activations.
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

## Implemented diagnostic bridge (not the final real-time path)

The current diagnostic implementation first downsamples the capture on the
D3D11 GPU to approximately one quarter of the target viewport dimensions, then
uses D3D11 readback -> CPU NCHW tensor -> a bounded single-flight ONNX Runtime
DirectML worker -> CPU output tensor -> RGBA conversion -> D3D11 upload. For a
1080p target, RLFN receives about 480x270 and returns 1920x1080. This lowers
inference work and memory, but also discards some captured source detail before
reconstruction. Inference runs off the render thread and new frames are dropped
while it is busy; readback and upload still synchronize through system memory.
Model input is capped at 1 megapixel.
The command-line engine requires an explicit `--experimental-rlfn` flag and the
launcher refuses to start this path. It must not be treated as a playable or
performance-validated upscaler. The worker keeps at most one inference in flight
and drops captures rather than accumulating a latency queue.

The native DirectML runtime now obtains the DXGI adapter from FAS1's active
D3D11 device, creates a matching D3D12 device and compute queue, creates the
`IDMLDevice` from that D3D12 device, and initializes ONNX Runtime with the DML1
API. This satisfies the same-parent-device requirement. An optional diagnostic
method also wraps caller-owned D3D12 input/output buffers with
`CreateGPUAllocationFromD3DResource` and binds them as DML OrtValues; it still
uses CPU upload/readback and is not yet part of the renderer. The game path
continues to use CPU tensors and does not yet share the final output texture.

## Acceptance gates before exposing RLFN in the launcher

1. Export the official checkpoint and pass ONNX graph validation. (Done in CI.)
2. Compare PyTorch and ONNX Runtime outputs on multiple dimensions. (Done for
   CPU ONNX Runtime; DirectML parity still needs a target-GPU check.)
3. Pass native C++ ONNX Runtime worker smoke tests against the official model
   at multiple dynamic input sizes, including 320x180 and 480x270. (Passed in
   Windows CI for the validated commit.)
4. Replace the diagnostic CPU staging bridge with validated GPU-resident
   D3D11/D3D12 sharing and explicit synchronization.
5. Verify adapter identity: the D3D11 and D3D12 resources must refer to the
   intended GPU, not silently route inference to another adapter.
6. Validate tiling, activation/output memory, and seams against full-frame
   inference before enabling larger game resolutions.
7. Measure inference, transfer, preprocessing, postprocessing, and end-to-end
   frame latency separately on the RX 560.
8. Test static and moving scenes for seams, sharpening artifacts, and
   frame-to-frame instability.
9. Enable the RLFN launcher option only after initialization, fallback, and
   failure handling work in a release build.

The feature must not be advertised as 60 FPS until end-to-end tests on the
target hardware demonstrate it.


## Runtime provider constraints

The current FAS1 renderer is D3D11, while ONNX Runtime's DirectML provider is D3D12-backed. The DML1 interface accepts a DirectML device and D3D12 command queue created from the same parent D3D12 device. A D3D11 texture can be shared to that device through a DXGI shared handle, but it must be created with the required sharing flags and coordinated with a shared fence. The model's NCHW float tensor still needs a GPU preprocessing/postprocessing layout conversion; merely opening the D3D11 texture as an ID3D12Resource does not make it a ready-to-use tensor.

DirectML session constraints: disable memory-pattern optimization, use sequential execution, and serialize calls to a session. AMD also notes that `Ort::Session::Run` can introduce CPU synchronization even when tensors stay on GPU, so GPU sharing reduces data movement but does not guarantee zero CPU wait. The provider is in sustained engineering; Microsoft's current Windows guidance recommends evaluating WinML for new Windows deployments. Keep the inference backend abstracted so provider choice can be revisited.

References:
- https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
- https://onnxruntime.ai/docs/get-started/with-windows.html
