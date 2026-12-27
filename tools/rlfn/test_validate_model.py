#!/usr/bin/env python3
"""Exercise validate_model.py with synthetic ONNX Resize graphs at x2 and x4."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_synthetic_model(path: Path, scale: int, *, valid_ranges: bool = True) -> None:
    graph_input = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, "height", "width"]
    )
    graph_output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 3, "output_height", "output_width"]
    )
    roi = numpy_helper.from_array(np.array([], dtype=np.float32), name="roi")
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, float(scale), float(scale)], dtype=np.float32),
        name="scales",
    )
    resize = helper.make_node(
        "Resize",
        inputs=["input", "roi", "scales"],
        outputs=["output"],
        mode="linear",
        coordinate_transformation_mode="half_pixel",
    )
    graph = helper.make_graph(
        [resize], f"synthetic_rlfn_x{scale}_contract",
        [graph_input], [graph_output], initializer=[roi, scales],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)],
        producer_name="FAS1 RLFN validator test",
    )
    metadata = {"ars1.scale": str(scale)}
    if valid_ranges:
        metadata.update({
            "ars1.input_range": "0..255",
            "ars1.network_input_range": "0..1",
            "ars1.output_range": "0..255",
        })
    else:
        metadata.update({
            "ars1.input_range": "0..255",
            "ars1.network_input_range": "0..255",
            "ars1.output_range": "0..255",
        })
    helper.set_model_props(model, metadata)
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> int:
    validator = Path(__file__).with_name("validate_model.py")
    with tempfile.TemporaryDirectory(prefix="fas1-rlfn-test-") as temp:
        for scale in (2, 4):
            model_path = Path(temp) / f"synthetic_x{scale}.onnx"
            build_synthetic_model(model_path, scale)
            command = [
                sys.executable, str(validator), "--model", str(model_path),
                "--provider", "CPUExecutionProvider",
                "--sizes", "16x16", "24x32", "48x64",
            ]
            subprocess.run(command, check=True)

        bad_model_path = Path(temp) / "synthetic_bad_range.onnx"
        build_synthetic_model(bad_model_path, 2, valid_ranges=False)
        bad_command = [
            sys.executable, str(validator), "--model", str(bad_model_path),
            "--provider", "CPUExecutionProvider", "--sizes", "16x16",
        ]
        bad_result = subprocess.run(
            bad_command, capture_output=True, text=True, check=False
        )
        if bad_result.returncode == 0:
            raise AssertionError("Validator accepted a model with the wrong network input range.")
        if "ars1.network_input_range" not in (bad_result.stderr + bad_result.stdout):
            raise AssertionError(
                "Validator rejected the bad range for an unexpected reason: "
                + bad_result.stderr + bad_result.stdout
            )
    print("Synthetic ONNX x2/x4 and preprocessing-contract tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
