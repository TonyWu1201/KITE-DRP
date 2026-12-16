"""Shared I/O and device helpers for the Stage 3 teacher assets."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any

import torch


@contextmanager
def atomic_output(path: Path) -> Iterator[IO[bytes]]:
    """Publish only a completed, closed file, including on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(tmp, path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def write_summary(path: Path, summary: Mapping[str, Any]) -> None:
    """Atomically publish strict JSON as the final marker of a completed export."""
    with atomic_output(path) as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False).encode("utf-8"))


def resolve_device(device: str | torch.device) -> torch.device:
    """Select CUDA when available unless a specific device is requested."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def bf16_enabled(device: torch.device) -> bool:
    """Use native CUDA BF16 only on compatible hardware."""
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported(including_emulation=False)
