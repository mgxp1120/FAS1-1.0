#!/usr/bin/env python3
"""Benchmark one RLFN ONNX image repeatedly; reports inference-only latency."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from runtime_utils import create_session, get_model_scale

def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark RLFN ONNX inference")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--provider", choices=("CPUExecutionProvider", "DmlExecutionProvider"),
                        default="CPUExecutionProvider")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be >= 0 and iterations must be >= 1")
    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not read image: {args.input}")
    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    try:
        session = create_session(args.model, args.provider)
    except RuntimeError as exc:
        parser.error(str(exc))
    input_name = session.get_inputs()[0].name
    scale = get_model_scale(session)
    for _ in range(args.warmup):
        session.run(None, {input_name: tensor})
    samples = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        session.run(None, {input_name: tensor})
        samples.append((time.perf_counter() - start) * 1000.0)
    avg = sum(samples) / len(samples)
    p95 = percentile(samples, 0.95)
    print(f"Provider: {session.get_providers()}")
    print(f"Scale: x{scale}")
    print(f"Input: {image.shape[1]}x{image.shape[0]} -> output: {image.shape[1]*scale}x{image.shape[0]*scale}")
    print(f"Iterations: {args.iterations} (warm-up: {args.warmup})")
    print(f"Inference avg: {avg:.2f} ms | p95: {p95:.2f} ms")
    print(f"Inference-only throughput: {1000.0 / avg:.2f} FPS")
    print("Note: excludes capture, D3D11/DirectML transfers, post-processing and presentation.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
