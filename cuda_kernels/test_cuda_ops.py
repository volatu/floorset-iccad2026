#!/usr/bin/env python3
"""Self-tests for cuda_kernels.

Run from the repo root:
    .venv/bin/python cuda_kernels/test_cuda_ops.py

Without a GPU/CUDA toolkit the tests exercise the pure-torch reference only;
with a GPU they additionally check the compiled kernel against the reference
and against the official Python scorer.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from cuda_kernels import backend_status, hpwl_b2b, pair_features  # noqa: E402
from cuda_kernels import reference  # noqa: E402
from cuda_kernels.cuda_ops import get_extension  # noqa: E402


def _feat(out, name):
    return out[..., reference.PAIR_FEATURE_NAMES.index(name)]


def test_touching_pair() -> None:
    cx = torch.tensor([[1.0, 3.0]])
    cy = torch.tensor([[1.0, 1.0]])
    w = torch.tensor([[2.0, 2.0]])
    h = torch.tensor([[2.0, 2.0]])
    out = pair_features(cx, cy, w, h)
    assert out.shape == (1, 2, 2, 12)

    abut = _feat(out, "abut_score")
    assert abs(float(abut[0, 0, 1]) - 1.0) < 1e-6, abut
    assert float(_feat(out, "is_ov")[0, 0, 1]) == 0.0
    assert abs(float(_feat(out, "dx")[0, 0, 1]) - 2.0) < 1e-6
    assert abs(float(_feat(out, "dist")[0, 0, 1]) - 2.0) < 1e-6


def test_overlapping_pair() -> None:
    cx = torch.tensor([[1.0, 2.0]])
    cy = torch.tensor([[1.0, 2.0]])
    w = torch.tensor([[2.0, 2.0]])
    h = torch.tensor([[2.0, 2.0]])
    out = pair_features(cx, cy, w, h)

    assert abs(float(_feat(out, "ov_x")[0, 0, 1]) - 1.0) < 1e-6
    assert abs(float(_feat(out, "ov_y")[0, 0, 1]) - 1.0) < 1e-6
    assert abs(float(_feat(out, "ov_area")[0, 0, 1]) - math.log1p(10.0)) < 1e-6
    assert float(_feat(out, "is_ov")[0, 0, 1]) == 1.0
    assert abs(float(_feat(out, "repulse_x")[0, 0, 1]) + 1.0) < 1e-6
    assert abs(float(_feat(out, "repulse_y")[0, 0, 1])) < 1e-6


def test_symmetry_and_mask() -> None:
    torch.manual_seed(0)
    n = 16
    cx = torch.rand(n) * 20.0
    cy = torch.rand(n) * 20.0
    w = torch.rand(n) * 3.0 + 0.5
    h = torch.rand(n) * 3.0 + 0.5
    out = pair_features(cx, cy, w, h)

    for name in ("dist", "abut_score", "ov_area", "gap_x", "gap_y"):
        f = _feat(out, name)
        assert torch.allclose(f, f.transpose(1, 2), atol=1e-6), name
    dx = _feat(out, "dx")
    assert torch.allclose(dx, -dx.transpose(1, 2), atol=1e-6)

    mask = 1.0 - torch.eye(n)
    masked = pair_features(cx, cy, w, h, pair_mask=mask)
    assert torch.allclose(masked * (1.0 - mask).unsqueeze(-1),
                          torch.zeros_like(masked), atol=0)


def test_translation_invariance() -> None:
    torch.manual_seed(1)
    n = 12
    cx = torch.rand(n) * 10.0
    cy = torch.rand(n) * 10.0
    w = torch.rand(n) * 2.0 + 0.5
    h = torch.rand(n) * 2.0 + 0.5
    a = pair_features(cx, cy, w, h)
    b = pair_features(cx + 7.5, cy - 3.25, w, h)
    for name in ("dist", "abut_score", "ov_area", "is_ov", "gap_x", "gap_y"):
        assert torch.allclose(_feat(a, name), _feat(b, name), atol=1e-5), name


def test_hpwl_matches_official() -> None:
    sys.path.insert(0, str(_ROOT / "iccad2026contest"))
    from iccad2026_evaluate import calculate_hpwl_b2b  # noqa: E402

    torch.manual_seed(2)
    n = 25
    x = torch.rand(n).double() * 30.0
    y = torch.rand(n).double() * 30.0
    w = torch.rand(n).double() * 2.0 + 0.4
    h = torch.rand(n).double() * 2.0 + 0.4
    # Real connectivity uses -1 sentinels on both endpoints; the scorer only
    # checks edge[0] == -1, so build sentinel rows as (-1, -1).
    i = torch.randint(0, n, (60,))
    j = torch.randint(0, n, (60,))
    sentinel = torch.rand(60) < 0.1
    i[sentinel] = -1
    j[sentinel] = -1
    edges = torch.stack([i, j, torch.rand(60) * 2.0], dim=1).double()

    ours = float(hpwl_b2b(x, y, w, h, edges))
    positions = [(float(x[i]), float(y[i]), float(w[i]), float(h[i]))
                 for i in range(n)]
    official = calculate_hpwl_b2b(positions, edges)
    assert abs(ours - official) < 1e-9, (ours, official)


def test_cuda_kernel_matches_reference() -> None:
    if get_extension() is None:
        return  # no GPU/toolkit: reference path only
    torch.manual_seed(3)
    b, n = 2, 40
    cx = torch.rand(b, n, device="cuda") * 20.0
    cy = torch.rand(b, n, device="cuda") * 20.0
    w = torch.rand(b, n, device="cuda") * 3.0 + 0.5
    h = torch.rand(b, n, device="cuda") * 3.0 + 0.5
    mask = 1.0 - torch.eye(n, device="cuda")

    got = pair_features(cx, cy, w, h, pair_mask=mask)
    want = reference.pair_features(cx, cy, w, h, mask)
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), (
        (got - want).abs().max())

    edges = torch.randint(0, n, (50, 3), device="cuda").to(torch.float64)
    edges[:, 2] = torch.rand(50, device="cuda", dtype=torch.float64)
    got_wl = hpwl_b2b(cx[0].double(), cy[0].double(), w[0].double(),
                      h[0].double(), edges)
    want_wl = reference.hpwl_b2b(cx[0].double(), cy[0].double(),
                                 w[0].double(), h[0].double(), edges)
    assert abs(float(got_wl) - float(want_wl)) < 1e-6


def test_parity_with_dit_model() -> None:
    """Our reference must reproduce dit_flow/model.py's pair_dyn exactly."""
    try:
        from dit_flow.geometry import LOG_R_MAX, state_to_norm_boxes
        from dit_flow.model import _compute_dynamic_geometry
    except ImportError:
        print("skip test_parity_with_dit_model (dit_flow not on this branch)")
        return

    torch.manual_seed(4)
    b, n, m = 2, 12, 7
    x_state = torch.randn(b, n, 3) * 2.0
    mask = torch.ones(b, n, dtype=torch.bool)
    pair_mask = (~torch.eye(n, dtype=torch.bool)).unsqueeze(0).expand(b, n, n)
    batch = {
        "eff_area_norm": torch.rand(b, n) * 0.05 + 1e-4,
        "is_fixed_shape": torch.zeros(b, n, dtype=torch.bool),
        "fixed_wh_norm": torch.zeros(b, n, 2),
        "fixed_log_r": torch.zeros(b, n),
        "pin_box_norm": torch.zeros(b, 4),
        "p2b_block_idx": torch.randint(0, n, (b, m)),
        "p2b_weight": torch.rand(b, m),
        "p2b_mask": torch.ones(b, m, dtype=torch.bool),
        "p2b_pin_xy_norm": torch.randn(b, m, 2),
        "b2b_w_mat": torch.rand(b, n, n) * 0.1,
    }
    _, pair_model = _compute_dynamic_geometry(x_state, batch, mask, pair_mask)

    safe = torch.stack(
        [
            x_state[..., 0].clamp(-20.0, 20.0),
            x_state[..., 1].clamp(-20.0, 20.0),
            x_state[..., 2].clamp(-LOG_R_MAX, LOG_R_MAX),
        ],
        dim=-1,
    )
    boxes = state_to_norm_boxes(safe, batch["eff_area_norm"],
                                batch["is_fixed_shape"],
                                batch["fixed_wh_norm"], mask)
    pair_ref = reference.pair_features(
        boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3],
        pair_mask.float())

    assert pair_model.shape == pair_ref.shape
    assert torch.allclose(pair_model, pair_ref, atol=1e-5, rtol=1e-5), (
        (pair_model - pair_ref).abs().max())


def main() -> None:
    print("backend:", backend_status())
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"all {len(tests)} tests passed")


if __name__ == "__main__":
    main()
