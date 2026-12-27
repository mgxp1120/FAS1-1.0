#!/usr/bin/env python3
"""Shared ONNX Runtime session configuration for FAS1 RLFN tools."""
from __future__ import annotations

import onnxruntime as ort


def create_session(model_path, provider: str):
    """Create a serialized session with DirectML-compatible memory settings."""
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(
            f"Provider {provider!r} is unavailable. Available providers: {available}"
        )

    options = ort.SessionOptions()
    # DirectML EP requires sequential execution and memory-pattern optimization off.
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=[provider]
    )


def get_model_scale(session) -> int:
    """Read the scale contract exported into ONNX metadata."""
    metadata = session.get_modelmeta().custom_metadata_map
    try:
        scale = int(metadata["ars1.scale"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("ONNX model must declare integer ars1.scale metadata.") from exc
    if scale not in (2, 4):
        raise RuntimeError(f"Unsupported RLFN scale: {scale}.")
    return scale
