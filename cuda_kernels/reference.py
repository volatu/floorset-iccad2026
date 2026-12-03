"""Pure-PyTorch CPU/GPU reference implementations of the CUDA ops.

These mirror, op-for-op, the semantics of src/pairwise_ops.cu and are used
as (a) the fallback when no CUDA build is available and (b) the ground truth
in tests.
"""

from __future__ import annotations

import torch

PAIR_FEATURE_NAMES = (
    "dx",
    "dy",
    "dist",
    "gap_x",
    "gap_y",
    "ov_x",
    "ov_y",
    "ov_area",
    "is_ov",
    "abut_score",
    "repulse_x",
    "repulse_y",
)


def _as_2d(t: torch.Tensor, name: str) -> torch.Tensor:
    t = torch.as_tensor(t, dtype=torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.dim() != 2:
        raise ValueError(f"{name} must be [B, N], got {tuple(t.shape)}")
    return t


def pair_features(
    cx: torch.Tensor,
    cy: torch.Tensor,
    w: torch.Tensor,
    h: torch.Tensor,
    pair_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """[B, N, N, 12] pair geometry, matching dit_flow/model.py."""
    cx = _as_2d(cx, "cx")
    cy = _as_2d(cy, "cy")
    w = _as_2d(w, "w")
    h = _as_2d(h, "h")
    if not (cx.shape == cy.shape == w.shape == h.shape):
        raise ValueError("cx/cy/w/h must share shape [B, N]")

    device = cx.device
    dx = (cx.unsqueeze(1) - cx.unsqueeze(2)).clamp(-20.0, 20.0)
    dy = (cy.unsqueeze(1) - cy.unsqueeze(2)).clamp(-20.0, 20.0)
    dist = torch.sqrt(dx.square() + dy.square() + 1e-8).clamp_max(28.0)

    hw_sum = 0.5 * (w.unsqueeze(2) + w.unsqueeze(1))
    hh_sum = 0.5 * (h.unsqueeze(2) + h.unsqueeze(1))
    sep_x = dx.abs() - hw_sum
    sep_y = dy.abs() - hh_sum

    gap_x = sep_x.relu().clamp_max(20.0)
    gap_y = sep_y.relu().clamp_max(20.0)
    ov_x = (-sep_x).relu().clamp_max(20.0)
    ov_y = (-sep_y).relu().clamp_max(20.0)

    raw_ov_area = ov_x * ov_y
    ov_area = torch.log1p(10.0 * raw_ov_area)
    is_ov = ((ov_x > 1e-6) & (ov_y > 1e-6)).to(dtype=cx.dtype)

    h_avg = (0.5 * (h.unsqueeze(2) + h.unsqueeze(1))).clamp_min(1e-4)
    w_avg = (0.5 * (w.unsqueeze(2) + w.unsqueeze(1))).clamp_min(1e-4)
    x_abut = torch.exp(-15.0 * (gap_x + ov_x)) * (ov_y / h_avg).clamp(0.0, 1.0)
    y_abut = torch.exp(-15.0 * (gap_y + ov_y)) * (ov_x / w_avg).clamp(0.0, 1.0)
    abut_score = torch.maximum(x_abut, y_abut)

    push_x = torch.where(dx >= 0.0, -ov_x, ov_x)
    push_y = torch.where(dy >= 0.0, -ov_y, ov_y)
    use_x = (ov_x <= ov_y).to(dtype=cx.dtype)
    repulse_x = is_ov * use_x * push_x
    repulse_y = is_ov * (1.0 - use_x) * push_y

    pair = torch.stack(
        [
            dx,
            dy,
            dist,
            gap_x,
            gap_y,
            ov_x,
            ov_y,
            ov_area,
            is_ov,
            abut_score,
            repulse_x,
            repulse_y,
        ],
        dim=-1,
    )
    if pair_mask is not None:
        pair_mask = torch.as_tensor(pair_mask, dtype=pair.dtype, device=device)
        if pair_mask.dim() == 2:
            pair_mask = pair_mask.unsqueeze(0)
        pair = pair * pair_mask.unsqueeze(-1)
    return pair


def hpwl_b2b(
    x: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    h: torch.Tensor,
    edges: torch.Tensor,
) -> torch.Tensor:
    """Official b2b HPWL: sum_e weight_e * (|dx| + |dy|) over block centers."""
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    y = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    w = torch.as_tensor(w, dtype=torch.float64).reshape(-1)
    h = torch.as_tensor(h, dtype=torch.float64).reshape(-1)
    n = x.numel()

    edges = torch.as_tensor(edges)
    if edges.dim() != 2 or edges.shape[1] not in (2, 3):
        raise ValueError("edges must be [M, 2] or [M, 3]")
    i = edges[:, 0].to(torch.long)
    j = edges[:, 1].to(torch.long)
    if edges.shape[1] >= 3:
        weight = edges[:, 2].to(torch.float64)
    else:
        weight = torch.ones(i.shape[0], dtype=torch.float64)

    valid = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    ic = i.clamp(0, max(n - 1, 0))
    jc = j.clamp(0, max(n - 1, 0))
    cxi = x[ic] + 0.5 * w[ic]
    cyi = y[ic] + 0.5 * h[ic]
    cxj = x[jc] + 0.5 * w[jc]
    cyj = y[jc] + 0.5 * h[jc]
    per_edge = weight * ((cxj - cxi).abs() + (cyj - cyi).abs())
    per_edge = torch.where(valid, per_edge, torch.zeros_like(per_edge))
    return per_edge.sum()
