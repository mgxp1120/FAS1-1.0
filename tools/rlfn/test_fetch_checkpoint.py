#!/usr/bin/env python3
"""Offline integrity tests for the pinned RLFN checkpoint downloader."""
from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("fetch_checkpoint.py")
spec = importlib.util.spec_from_file_location("fetch_checkpoint", MODULE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError("Could not load fetch_checkpoint.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main() -> int:
    # Known Git object ID for "blob 4\\0test"; catches a malformed NUL separator.
    if module.git_blob_sha1(b"test") != "30d74d258442c7c65512eafab474568dd706c430":
        raise AssertionError("Git blob SHA-1 framing is incorrect")

    sample = b"test"
    module.EXPECTED_SIZE = len(sample)
    module.EXPECTED_GIT_BLOB_SHA1 = module.git_blob_sha1(sample)
    module.verify_checkpoint(sample)

    try:
        module.verify_checkpoint(b"nope")
    except ValueError:
        pass
    else:
        raise AssertionError("Tampered checkpoint data was not rejected")

    try:
        module.verify_checkpoint(b"short")
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected checkpoint size was not rejected")

    print("Checkpoint downloader integrity tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
