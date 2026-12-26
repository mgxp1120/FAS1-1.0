#!/usr/bin/env python3
"""Export ByteDance RLFN NTIRE x4 checkpoint to ONNX for FAS1 experiments."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch

def load_checkpoint(path: Path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("params_ema", "state_dict", "params"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                return candidate
    return checkpoint

def main() -> int:
    parser = argparse.ArgumentParser(description="Export pretrained RLFN x4 to ONNX")
    parser.add_argument("--rlfn-root", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("rlfn_ntire_x4.onnx"))
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    args = parser.parse_args()
    root, weights = args.rlfn_root.resolve(), args.weights.resolve()
    if not (root / "model" / "rlfn_ntire.py").is_file():
        parser.error(f"RLFN source not found under {root}")
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")
    if args.height < 16 or args.width < 16:
        parser.error("Input dimensions must be at least 16 pixels")
    sys.path.insert(0, str(root))
    from model.rlfn_ntire import RLFN_Prune
    model = RLFN_Prune(in_channels=3, out_channels=3, upscale=4)
    state = load_checkpoint(weights)
    if not isinstance(state, dict):
        parser.error("Checkpoint does not contain a state dictionary")
    model.load_state_dict(state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dummy = torch.zeros(1, 3, args.height, args.width, dtype=torch.float32)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model, dummy, str(output), export_params=True, opset_version=17,
            do_constant_folding=True, input_names=["input"], output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "output_height", 3: "output_width"},
            },
            dynamo=False,
        )
    try:
        import onnx
        onnx.checker.check_model(onnx.load(str(output)))
    except ImportError:
        print("ONNX package not installed; export completed without checker validation.")
    print(f"Exported: {output}")
    print("Contract: NCHW float32 RGB, input range 0..255, spatial scale 4x.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
