"""FloorSet CUDA ops: fused pair geometry + official b2b HPWL.

Public API
----------
pair_features(cx, cy, w, h, pair_mask=None) -> [B, N, N, 12]
    Same semantics as dit_flow/model.py::_compute_dynamic_geometry's pair_dyn.
hpwl_b2b(x, y, w, h, edges) -> scalar
    Same semantics as iccad2026_evaluate.py::calculate_hpwl_b2b.
backend_status() -> dict
    Which backend (cuda/reference) is active and why.

Inputs on CUDA tensors use the compiled kernel when available; otherwise the
pure-torch reference runs on any device. See cuda_kernels/README.md.
"""

from __future__ import annotations

import torch

from . import reference
from .cuda_ops import backend_status, get_extension

__all__ = [
    "PAIR_FEATURE_NAMES",
    "backend_status",
    "hpwl_b2b",
    "pair_features",
]

PAIR_FEATURE_NAMES = reference.PAIR_FEATURE_NAMES


def _prep_2d(t, name: str) -> torch.Tensor:
    t = torch.as_tensor(t, dtype=torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.dim() != 2:
        raise ValueError(f"{name} must be [B, N], got {tuple(t.shape)}")
    return t


def pair_features(cx, cy, w, h, pair_mask=None) -> torch.Tensor:
    cx2 = _prep_2d(cx, "cx")
    cy2 = _prep_2d(cy, "cy")
    w2 = _prep_2d(w, "w")
    h2 = _prep_2d(h, "h")
    if not (cx2.shape == cy2.shape == w2.shape == h2.shape):
        raise ValueError("cx/cy/w/h must share shape [B, N]")

    mask = None
    if pair_mask is not None:
        mask = torch.as_tensor(pair_mask, dtype=torch.float32,
                               device=cx2.device)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.shape != (cx2.size(0), cx2.size(1), cx2.size(1)):
            raise ValueError("pair_mask must be [B, N, N]")

    ext = get_extension()
    if ext is not None and cx2.is_cuda:
        try:
            return ext.pair_features(
                cx2.contiguous(), cy2.contiguous(), w2.contiguous(),
                h2.contiguous(), None if mask is None else mask.contiguous(),
            )[0]
        except Exception:
            pass  # fall through to the reference implementation

    return reference.pair_features(cx2, cy2, w2, h2, mask)


def hpwl_b2b(x, y, w, h, edges) -> torch.Tensor:
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    y = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    w = torch.as_tensor(w, dtype=torch.float64).reshape(-1)
    h = torch.as_tensor(h, dtype=torch.float64).reshape(-1)
    edges = torch.as_tensor(edges)

    ext = get_extension()
    if ext is not None and x.is_cuda:
        try:
            return ext.hpwl_b2b(
                x.contiguous(), y.contiguous(), w.contiguous(), h.contiguous(),
                edges.to(device=x.device).contiguous(),
            )
        except Exception:
            pass

    return reference.hpwl_b2b(x, y, w, h, edges)
