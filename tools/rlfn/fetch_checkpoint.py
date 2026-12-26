#!/usr/bin/env python3
"""Download pinned official ByteDance RLFN checkpoints with integrity checks."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

UPSTREAM_COMMIT = "bccfde91bf8b2de80789ec033a029e6f2a932330"
CHECKPOINTS = {
    "ntire-x4": {
        "filename": "rlfn_ntire_x4.pth",
        "path": "model_zoo/rlfn_ntire_x4.pth",
        "size": 1_294_011,
        "git_blob_sha1": "ca41d817d30da14e9da7f537a0783205be0a46c2",
        "architecture": "RLFN_Prune",
        "scale": 4,
    },
    "rlfn-s-x2": {
        "filename": "rlfn_s_x2.pth",
        "path": "model_zoo/rlfn_s_x2.pth",
        "size": 1_855_005,
        "git_blob_sha1": "613df59008a69e9c9522943a1d50d3cc55481db8",
        "architecture": "RLFN_S",
        "scale": 2,
    },
}
DEFAULT_VARIANT = "ntire-x4"
# Backwards-compatible aliases used by existing tests and external scripts.
CHECKPOINT_URL = (
    f"https://raw.githubusercontent.com/bytedance/RLFN/{UPSTREAM_COMMIT}/"
    f"{CHECKPOINTS[DEFAULT_VARIANT]['path']}"
)
EXPECTED_GIT_BLOB_SHA1 = CHECKPOINTS[DEFAULT_VARIANT]["git_blob_sha1"]
EXPECTED_SIZE = CHECKPOINTS[DEFAULT_VARIANT]["size"]


def checkpoint_info(variant: str) -> dict:
    try:
        return CHECKPOINTS[variant]
    except KeyError as exc:
        raise ValueError(f"Unknown RLFN checkpoint variant: {variant}") from exc


def checkpoint_url(variant: str) -> str:
    info = checkpoint_info(variant)
    return (
        f"https://raw.githubusercontent.com/bytedance/RLFN/{UPSTREAM_COMMIT}/"
        f"{info['path']}"
    )


def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def verify_checkpoint(data: bytes, variant: str = DEFAULT_VARIANT) -> None:
    info = checkpoint_info(variant)
    if len(data) != info["size"]:
        raise ValueError(
            f"Unexpected {variant} checkpoint size: {len(data)} bytes; "
            f"expected {info['size']}."
        )
    actual = git_blob_sha1(data)
    if actual != info["git_blob_sha1"]:
        raise ValueError(
            f"{variant} checkpoint integrity check failed: official Git blob "
            f"SHA-1 mismatch (got {actual})."
        )


def fetch_checkpoint_bytes(
    url: str | None = None,
    *,
    variant: str = DEFAULT_VARIANT,
    attempts: int = 4,
    timeout: int = 60,
) -> bytes:
    """Fetch a pinned checkpoint, retrying transient upstream/network errors."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    request = urllib.request.Request(
        url or checkpoint_url(variant),
        headers={"User-Agent": "FAS1-RLFN-checkpoint-fetcher/1.0"},
    )
    retryable_http_statuses = {408, 429, 500, 502, 503, 504}
    last_error: Exception | None = None

    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Checkpoint download failed with HTTP {response.status}."
                    )
                return response.read(checkpoint_info(variant)["size"] + 1)
        except urllib.error.HTTPError as exc:
            if exc.code not in retryable_http_statuses:
                raise RuntimeError(
                    f"Checkpoint download failed with non-retryable HTTP {exc.code}."
                ) from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc

        if attempt + 1 < attempts:
            time.sleep(1.0 * (2 ** attempt))

    raise RuntimeError(
        f"Could not download the official {variant} checkpoint after {attempts} "
        f"attempts: {last_error}"
    ) from last_error


def download(destination: Path, variant: str = DEFAULT_VARIANT) -> None:
    data = fetch_checkpoint_bytes(variant=variant)
    verify_checkpoint(data, variant)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".part", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch a pinned official ByteDance RLFN checkpoint."
    )
    parser.add_argument(
        "--variant", choices=tuple(CHECKPOINTS), default=DEFAULT_VARIANT,
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    info = checkpoint_info(args.variant)
    output = args.output or Path("assets/models") / info["filename"]
    try:
        download(output, args.variant)
    except Exception as exc:
        parser.error(str(exc))
    print(f"Verified official ByteDance {args.variant} checkpoint: {output.resolve()}")
    print(
        f"Size: {info['size']} bytes | Git blob SHA-1: {info['git_blob_sha1']} "
        f"| scale: x{info['scale']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
