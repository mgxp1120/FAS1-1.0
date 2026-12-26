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
    original_info = module.CHECKPOINTS["ntire-x4"].copy()
    module.CHECKPOINTS["ntire-x4"] = {
        **original_info,
        "size": len(sample),
        "git_blob_sha1": module.git_blob_sha1(sample),
    }
    module.verify_checkpoint(sample, "ntire-x4")

    try:
        module.verify_checkpoint(b"nope", "ntire-x4")
    except ValueError:
        pass
    else:
        raise AssertionError("Tampered checkpoint data was not rejected")

    try:
        module.verify_checkpoint(b"short", "ntire-x4")
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected checkpoint size was not rejected")

    module.CHECKPOINTS["ntire-x4"] = original_info

    x2 = module.checkpoint_info("rlfn-s-x2")
    if x2["scale"] != 2 or x2["filename"] != "rlfn_s_x2.pth":
        raise AssertionError("RLFN-S x2 checkpoint metadata is incorrect.")
    if not module.checkpoint_url("rlfn-s-x2").endswith("/model_zoo/rlfn_s_x2.pth"):
        raise AssertionError("RLFN-S x2 checkpoint URL is incorrect.")

    # Retry a transient upstream HTTP 503, then accept the verified payload.
    class FakeResponse:
        status = 200

        def __init__(self, payload: bytes):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit: int) -> bytes:
            return self.payload

    original_urlopen = module.urllib.request.urlopen
    original_sleep = module.time.sleep
    calls = 0
    sleeps = []

    def flaky_urlopen(_request, timeout=0):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise module.urllib.error.HTTPError(
                "https://example.invalid/checkpoint", 503, "temporary", None, None
            )
        return FakeResponse(sample)

    try:
        module.urllib.request.urlopen = flaky_urlopen
        module.time.sleep = lambda seconds: sleeps.append(seconds)
        fetched = module.fetch_checkpoint_bytes(
            "https://example.invalid/checkpoint", attempts=3, timeout=1
        )
        if fetched != sample or calls != 2 or sleeps != [1.0]:
            raise AssertionError("Transient HTTP 503 was not retried with backoff.")

        # Permanent client errors must fail immediately rather than being retried.
        calls = 0

        def missing_urlopen(_request, timeout=0):
            nonlocal calls
            calls += 1
            raise module.urllib.error.HTTPError(
                "https://example.invalid/checkpoint", 404, "missing", None, None
            )

        module.urllib.request.urlopen = missing_urlopen
        try:
            module.fetch_checkpoint_bytes(
                "https://example.invalid/checkpoint", attempts=3, timeout=1
            )
        except RuntimeError as exc:
            if "non-retryable HTTP 404" not in str(exc):
                raise
        else:
            raise AssertionError("Permanent HTTP 404 was not rejected.")
        if calls != 1:
            raise AssertionError("Permanent HTTP 404 was unexpectedly retried.")
    finally:
        module.urllib.request.urlopen = original_urlopen
        module.time.sleep = original_sleep

    print("Checkpoint downloader integrity and retry tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
