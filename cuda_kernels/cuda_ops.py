"""Build/load the optional CUDA extension.

The extension is compiled on first use with torch.utils.cpp_extension.load.
Compilation needs the CUDA toolkit (nvcc) and a visible NVIDIA GPU; when
either is missing, `get_extension()` returns None and callers fall back to
the pure-torch reference in cuda_kernels.reference.
"""

from __future__ import annotations

import os
import torch

_EXT = None
_ERROR: str | None = None
_TRIED = False


def _try_load():
    global _EXT, _ERROR, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True

    if not torch.cuda.is_available():
        _ERROR = "torch.cuda.is_available() is False (no NVIDIA GPU/driver)"
        return None

    try:
        from pathlib import Path

        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "src"
        _EXT = load(
            name="floorset_cuda_ops",
            sources=[str(src / "binding.cpp"), str(src / "pairwise_ops.cu")],
            extra_cuda_cflags=["-O3"],
            verbose=os.environ.get("FLOORSET_CUDA_VERBOSE") == "1",
        )
    except Exception as exc:  # nvcc missing, arch mismatch, etc.
        _ERROR = f"{type(exc).__name__}: {exc}"
        _EXT = None
    return _EXT


def get_extension():
    """Return the compiled extension module, or None if unavailable."""
    return _try_load()


def backend_status() -> dict:
    ext = _try_load()
    return {
        "backend": "cuda" if ext is not None else "reference",
        "cuda_available": torch.cuda.is_available(),
        "error": _ERROR,
    }
