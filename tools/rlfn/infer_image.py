#!/usr/bin/env python3
"""Run one image through an exported RLFN x4 ONNX model."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from runtime_utils import create_session, get_model_scale

def main() -> int:
    parser = argparse.ArgumentParser(description="RLFN x2/x4 ONNX image test")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("rlfn_output.png"))
    parser.add_argument("--provider", choices=("CPUExecutionProvider", "DmlExecutionProvider"),
                        default="CPUExecutionProvider")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")
    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not read image: {args.input}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    try:
        session = create_session(args.model, args.provider)
    except RuntimeError as exc:
        parser.error(str(exc))
    input_name = session.get_inputs()[0].name
    scale = get_model_scale(session)
    output = session.run(None, {input_name: tensor})[0]
    expected = (1, 3, image.shape[0] * scale, image.shape[1] * scale)
    if output.shape != expected:
        raise RuntimeError(f"RLFN output shape {output.shape}; expected {expected}")
    if not np.isfinite(output).all():
        raise RuntimeError("RLFN output contains NaN or infinite values")
    result = np.clip(output[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result_bgr):
        raise RuntimeError(f"Could not write output image: {args.output}")
    print(f"Saved: {args.output.resolve()}")
    print(f"Input: {image.shape[1]}x{image.shape[0]} -> output: {result.shape[1]}x{result.shape[0]}")
    print(f"Scale: x{scale}")
    print(f"Provider: {session.get_providers()}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
