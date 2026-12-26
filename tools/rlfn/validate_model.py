#!/usr/bin/env python3
"""Validate exported RLFN x2/x4 ONNX contracts on small synthetic inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from runtime_utils import create_session


def check_tensor_type(info, expected: str) -> None:
    if info.type != expected:
        raise RuntimeError(f"{info.name}: expected {expected}, got {info.type}")


def check_rank4(info) -> None:
    if len(info.shape) != 4:
        raise RuntimeError(f"{info.name}: expected rank-4 NCHW tensor, got {info.shape}")
    if isinstance(info.shape[1], int) and info.shape[1] != 3:
        raise RuntimeError(f"{info.name}: expected 3 RGB channels, got {info.shape[1]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate RLFN x2/x4 ONNX metadata and runtime outputs")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--provider", choices=("CPUExecutionProvider", "DmlExecutionProvider"),
                        default="CPUExecutionProvider")
    parser.add_argument("--sizes", nargs="*", default=("32x48", "64x64", "48x80"),
                        help="Small input sizes written WIDTHxHEIGHT (default: 32x48 64x64 48x80)")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")
    graph = onnx.load(str(args.model))
    onnx.checker.check_model(graph)

    available = ort.get_available_providers()
    if args.provider not in available:
        parser.error(f"Provider unavailable: {args.provider}. Available: {available}")

    try:
        session = create_session(args.model, args.provider)
    except RuntimeError as exc:
        parser.error(str(exc))
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(f"Expected one input and one output; got {len(inputs)} and {len(outputs)}")
    inp, out = inputs[0], outputs[0]
    check_tensor_type(inp, "tensor(float)")
    check_tensor_type(out, "tensor(float)")
    check_rank4(inp)
    check_rank4(out)

    if isinstance(inp.shape[1], int) and inp.shape[1] != 3:
        raise RuntimeError("Input must use NCHW RGB with three channels.")
    if isinstance(out.shape[1], int) and out.shape[1] != 3:
        raise RuntimeError("Output must use NCHW RGB with three channels.")

    metadata = session.get_modelmeta().custom_metadata_map
    try:
        scale = int(metadata["ars1.scale"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("ONNX model must declare integer ars1.scale metadata.") from exc
    if scale not in (2, 4):
        raise RuntimeError(f"Unsupported RLFN spatial scale: {scale}.")

    expected_ranges = {
        "ars1.input_range": "0..255",
        "ars1.network_input_range": "0..1",
        "ars1.output_range": "0..255",
    }
    for key, expected_value in expected_ranges.items():
        actual_value = metadata.get(key)
        if actual_value != expected_value:
            raise RuntimeError(
                f"ONNX preprocessing metadata {key!r} must be "
                f"{expected_value!r}, got {actual_value!r}."
            )

    print(
        f"ONNX checker: PASS | scale: x{scale} | "
        f"external range: 0..255 -> network: 0..1 -> output: 0..255 | "
        f"provider: {session.get_providers()}"
    )
    print(f"Input: {inp.name} {inp.shape} {inp.type}")
    print(f"Output: {out.name} {out.shape} {out.type}")

    rng = np.random.default_rng(2026)
    for value in args.sizes:
        try:
            width_text, height_text = value.lower().split("x", 1)
            width, height = int(width_text), int(height_text)
        except ValueError as exc:
            parser.error(f"Invalid size {value!r}; expected WIDTHxHEIGHT")
        if width < 16 or height < 16:
            parser.error(f"Test dimensions must be >= 16 pixels: {value}")

        sample = rng.uniform(0.0, 255.0, (1, 3, height, width)).astype(np.float32)
        result = session.run([out.name], {inp.name: sample})[0]
        expected = (1, 3, height * scale, width * scale)
        if result.shape != expected:
            raise RuntimeError(f"{value}: got output {result.shape}, expected {expected}")
        if result.dtype != np.float32:
            raise RuntimeError(f"{value}: expected float32 output, got {result.dtype}")
        if not np.isfinite(result).all():
            raise RuntimeError(f"{value}: output contains NaN or infinity")
        print(f"{value} -> {result.shape[3]}x{result.shape[2]}: PASS")

    print(f"RLFN x{scale} model contract: PASS (small synthetic tests only; not a game-performance test).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
