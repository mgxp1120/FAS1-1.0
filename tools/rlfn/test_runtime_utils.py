#!/usr/bin/env python3
"""Exercise shared ONNX Runtime session configuration on a tiny CPU graph."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from runtime_utils import create_session


def main() -> int:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "fas1_runtime_utils_test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 10
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "identity.onnx"
        onnx.save(model, path)
        session = create_session(path, "CPUExecutionProvider")
        sample = np.ones((1, 3, 8, 8), dtype=np.float32)
        result = session.run(["output"], {"input": sample})[0]
        if not np.array_equal(result, sample):
            raise AssertionError("Runtime helper returned an unexpected result")
        if "CPUExecutionProvider" not in session.get_providers():
            raise AssertionError("Requested CPU provider is not active")

    print("ONNX Runtime session configuration test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
