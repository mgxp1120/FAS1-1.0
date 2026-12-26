#!/usr/bin/env python3
"""Download the official ByteDance RLFN NTIRE x4 checkpoint with integrity checks."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

# GitHub's Git blob object ID and file size from the official upstream repository.
CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/bytedance/RLFN/bccfde91bf8b2de80789ec033a029e6f2a932330/"
    "model_zoo/rlfn_ntire_x4.pth"
)
EXPECTED_GIT_BLOB_SHA1 = "ca41d817d30da14e9da7f537a0783205be0a46c2"
EXPECTED_SIZE = 1_294_011


def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def verify_checkpoint(data: bytes) -> None:
    if len(data) != EXPECTED_SIZE:
        raise ValueError(
            f"Unexpected checkpoint size: {len(data)} bytes; expected {EXPECTED_SIZE}."
        )
    actual = git_blob_sha1(data)
    if actual != EXPECTED_GIT_BLOB_SHA1:
        raise ValueError(
            "Checkpoint integrity check failed: official Git blob SHA-1 mismatch "
            f"(got {actual})."
        )


def fetch_checkpoint_bytes(
    url: str = CHECKPOINT_URL,
    *,
    attempts: int = 4,
    timeout: int = 60,
) -> bytes:
    """Fetch the pinned checkpoint, retrying transient upstream/network errors."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    request = urllib.request.Request(
        url,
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
                return response.read(EXPECTED_SIZE + 1)
        except urllib.error.HTTPError as exc:
            if exc.code not in retryable_http_statuses:
                raise RuntimeError(
                    f"Checkpoint download failed with non-retryable HTTP {exc.code}."
                ) from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc

        if attempt + 1 < attempts:
            # Exponential backoff: 1s, 2s, then 4s. Avoid busy-looping when
            # GitHub's raw-content backend is temporarily overloaded.
            time.sleep(1.0 * (2 ** attempt))

    raise RuntimeError(
        f"Could not download the official checkpoint after {attempts} attempts: "
        f"{last_error}"
    ) from last_error


def download(destination: Path) -> None:
    data = fetch_checkpoint_bytes()
    verify_checkpoint(data)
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
        description="Fetch the pinned official ByteDance RLFN NTIRE x4 checkpoint."
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("assets/models/rlfn_ntire_x4.pth"),
    )
    args = parser.parse_args()
    try:
        download(args.output)
    except Exception as exc:
        parser.error(str(exc))
    print(f"Verified official RLFN NTIRE x4 checkpoint: {args.output.resolve()}")
    print(f"Size: {EXPECTED_SIZE} bytes | Git blob SHA-1: {EXPECTED_GIT_BLOB_SHA1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
