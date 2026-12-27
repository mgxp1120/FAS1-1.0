#!/usr/bin/env python3
"""Export ByteDance RLFN NTIRE x4 checkpoint to ONNX for FAS1 experiments."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

class FAS1RangeAdapter(torch.nn.Module):
    """Expose FAS1's byte-scale tensor contract around ByteDance's normalized model."""

    def __init__(self, network: torch.nn.Module, scale: int) -> None:
        super().__init__()
        self.network = network
        self.scale_factor = int(scale)

    def forward(self, image_255: torch.Tensor) -> torch.Tensor:
        # ByteDance's official test helper uint2tensor4() divides RGB pixels
        # by 255 before inference. Keep FAS1's existing 0..255 host contract,
        # but reproduce that normalization inside the exported ONNX graph.
        image_01 = image_255 / 255.0
        output_01 = self.network(image_01)
        return output_01 * 255.0



def load_checkpoint(path: Path):
    """Load a weights-only checkpoint; never unpickle arbitrary Python objects."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This exporter requires a PyTorch version that supports "
            "torch.load(weights_only=True). Upgrade PyTorch before exporting."
        ) from exc

    if isinstance(checkpoint, dict):
        for key in ("params_ema", "state_dict", "params"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                checkpoint = candidate
                break

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint does not contain a state dictionary.")

    # Some training wrappers prefix every parameter with "module.".
    if checkpoint and all(key.startswith("module.") for key in checkpoint):
        checkpoint = {key[len("module."):]: value for key, value in checkpoint.items()}
    return checkpoint


def verify_onnx(
    model, onnx_path: Path, dummy: torch.Tensor, required: bool,
    rtol: float, atol: float,
) -> None:
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("Install the 'onnx' package to validate the exported graph.") from exc

    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    print("ONNX graph checker: PASS")

    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        if required:
            raise RuntimeError(
                "Runtime verification was requested, but onnxruntime/numpy is not installed."
            )
        print("ONNX Runtime not installed; numerical parity check skipped.")
        return

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    with torch.inference_mode():
        torch_output = model(dummy).cpu().numpy()
    ort_output = session.run(
        [output_name], {input_name: dummy.cpu().numpy()}
    )[0]

    scale = int(model.scale_factor)
    expected_shape = (
        dummy.shape[0], 3, dummy.shape[2] * scale, dummy.shape[3] * scale
    )
    if tuple(torch_output.shape) != expected_shape:
        raise RuntimeError(
            f"PyTorch model returned {tuple(torch_output.shape)}, "
            f"expected {expected_shape}."
        )
    if tuple(ort_output.shape) != expected_shape:
        raise RuntimeError(
            f"ONNX Runtime returned {tuple(ort_output.shape)}, "
            f"expected {expected_shape}."
        )

    max_abs_error = float(np.max(np.abs(torch_output - ort_output)))
    mean_abs_error = float(np.mean(np.abs(torch_output - ort_output)))
    if not np.allclose(torch_output, ort_output, rtol=rtol, atol=atol):
        raise RuntimeError(
            "PyTorch/ONNX output mismatch: "
            f"max_abs={max_abs_error:.6g}, mean_abs={mean_abs_error:.6g}, "
            f"rtol={rtol:g}, atol={atol:g}"
        )
    print(
        "PyTorch vs ONNX Runtime: PASS "
        f"(max_abs={max_abs_error:.6g}, mean_abs={mean_abs_error:.6g})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and validate a pretrained ByteDance RLFN model to ONNX")
    parser.add_argument("--variant", choices=("ntire-x4", "rlfn-s-x2"), default="ntire-x4")
    parser.add_argument("--rlfn-root", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("rlfn_ntire_x4.onnx"))
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--rtol", type=float, default=1e-4,
                        help="Relative tolerance for PyTorch/ONNX parity (default: 1e-4).")
    parser.add_argument("--atol", type=float, default=2e-2,
                        help="Absolute tolerance for PyTorch/ONNX parity in 0..255 units (default: 0.02).")
    parser.add_argument(
        "--verify-runtime",
        action="store_true",
        help="Require ONNX Runtime and compare its output against PyTorch.",
    )
    args = parser.parse_args()

    root, weights = args.rlfn_root.resolve(), args.weights.resolve()
    model_file = "rlfn_ntire.py" if args.variant == "ntire-x4" else "rlfn_s.py"
    if not (root / "model" / model_file).is_file():
        parser.error(f"RLFN source file model/{model_file} not found under {root}")
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")
    if args.height < 16 or args.width < 16:
        parser.error("Input dimensions must be at least 16 pixels")
    if args.rtol < 0 or args.atol < 0:
        parser.error("Parity tolerances must be non-negative")

    sys.path.insert(0, str(root))
    if args.variant == "ntire-x4":
        from model.rlfn_ntire import RLFN_Prune
        model = RLFN_Prune(in_channels=3, out_channels=3, upscale=4)
        scale = 4
        architecture = "RLFN_Prune"
    else:
        from model.rlfn_s import RLFN_S
        model = RLFN_S(in_channels=3, out_channels=3, upscale=2)
        scale = 2
        architecture = "RLFN_S"
    model.scale_factor = scale
    state = load_checkpoint(weights)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint parameters do not match the official {architecture} architecture. "
            "Check that the source code and weights come from the same RLFN release."
        ) from exc

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # FAS1 supplies float RGB tensors in the 0..255 range. The adapter
    # reproduces the official ByteDance preprocessing (divide by 255) and
    # rescales the model output to 0..255 for the native renderer.
    export_model = FAS1RangeAdapter(model, scale).eval()
    generator = torch.Generator(device="cpu").manual_seed(2026)
    dummy = torch.rand(
        1, 3, args.height, args.width, generator=generator, dtype=torch.float32
    ) * 255.0

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            export_model,
            dummy,
            str(output),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "output_height", 3: "output_width"},
            },
            dynamo=False,
        )

    # Store the spatial scale and architecture in ONNX metadata so the native
    # runtime never has to infer scale from a filename.
    import onnx
    graph = onnx.load(str(output))
    onnx.helper.set_model_props(graph, {
        "ars1.scale": str(scale),
        "ars1.architecture": architecture,
        "ars1.publisher": "ByteDance",
        "ars1.input_range": "0..255",
        "ars1.network_input_range": "0..1",
        "ars1.output_range": "0..255",
        "ars1.preprocessing": "RGB / 255 before the official network",
    })
    onnx.save(graph, str(output))

    verify_onnx(export_model, output, dummy, args.verify_runtime, args.rtol, args.atol)
    print(f"Exported: {output}")
    print(
        f"Contract: NCHW float32 RGB; external input/output 0..255; "
        f"network input normalized to 0..1; spatial scale {scale}x."
    )
    if args.verify_runtime:
        print(f"Parity tolerances: rtol={args.rtol:g}, atol={args.atol:g} (0..255 pixel units).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
