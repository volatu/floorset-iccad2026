"""Dataset loading, feature extraction, D4 augmentation, and batch collation for FloorSet DiT+FM."""

from __future__ import annotations

import glob
import math
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from dit_flow.geometry import (
    EPS,
    Frame,
    apply_d4_to_sample,
    compute_frame,
    project_state,
    sanitize_and_build_constraints,
)

NODE_STATIC_DIM: int = 40
PAIR_STATIC_DIM: int = 10
GLOBAL_COND_DIM: int = 13

LAYOUTS_PER_SHARD: int = 112


def split_shards(
    data_root: str = "LiteTensorDataSubset/floorset_lite",
    val_shards: int = 40,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Deterministic split of `worker_*/layouts*.th` shards into `(train_shards, local_val_shards)`."""
    all_shards = sorted(glob.glob(os.path.join(data_root, "worker_*", "layouts*.th")))
    if not all_shards:
        raise FileNotFoundError(f"No shard files found under {data_root}/worker_*/layouts*.th")
    shuffled = list(all_shards)
    random.Random(seed).shuffle(shuffled)
    local_val = sorted(shuffled[:val_shards])
    train = sorted(shuffled[val_shards:])
    return train, local_val


def _weighted_median_np(vals: np.ndarray, weights: np.ndarray) -> float:
    """Compute D4-symmetric weighted median of 1D NumPy values with positive weights."""
    n = vals.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(vals[0])
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = np.maximum(weights[order], EPS)
    total_w = float(w_s.sum())
    half_w = 0.5 * total_w
    cum = np.cumsum(w_s)
    idx_ge = int(np.searchsorted(cum, half_w))
    if idx_ge >= n:
        idx_ge = n - 1
    if abs(float(cum[idx_ge]) - half_w) <= 1e-7 * total_w and idx_ge + 1 < n:
        return 0.5 * (float(v_s[idx_ge]) + float(v_s[idx_ge + 1]))
    return float(v_s[idx_ge])


def _extract_target_pos_from_fp(con_f: torch.Tensor, fp_f: torch.Tensor) -> torch.Tensor:
    """Vectorized extraction of [x, y, w, h] target_pos from [w, h, x, y] fp_sol."""
    N = int(fp_f.shape[0])
    tpos = torch.full((N, 4), -1.0, dtype=torch.float32)
    ncols = con_f.shape[1] if con_f.ndim == 2 else 0
    if ncols > 0:
        is_fix = con_f[:, 0] != 0
        if is_fix.any():
            tpos[is_fix, 2] = fp_f[is_fix, 0]
            tpos[is_fix, 3] = fp_f[is_fix, 1]
    if ncols > 1:
        is_prep = con_f[:, 1] != 0
        if is_prep.any():
            tpos[is_prep, 0] = fp_f[is_prep, 2]
            tpos[is_prep, 1] = fp_f[is_prep, 3]
            tpos[is_prep, 2] = fp_f[is_prep, 0]
            tpos[is_prep, 3] = fp_f[is_prep, 1]
    return tpos


def _popcount_4bit(x: torch.Tensor) -> torch.Tensor:
    """Popcount for integer tensor whose values are in `[0..15]`."""
    return (
        ((x & 1) != 0).to(torch.float32)
        + ((x & 2) != 0).to(torch.float32)
        + ((x & 4) != 0).to(torch.float32)
        + ((x & 8) != 0).to(torch.float32)
    )


def build_problem_item(
    area: torch.Tensor,
    con: torch.Tensor,
    b2b: torch.Tensor,
    p2b: torch.Tensor,
    pins: torch.Tensor,
    target_pos: Optional[torch.Tensor],
    fp_sol_whxy: Optional[torch.Tensor] = None,
    baseline_metrics: Optional[Dict[str, float]] = None,
    d4_op: int = 0,
    synth_mib_prob: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Build one canonical FloorSet DiT+FM item dictionary from raw tensors.

    Note:
        `fp_sol_whxy` (when provided) has `[w, h, x, y]` column order (training shards).
        `target_pos` (when provided) has `[x, y, w, h]` column order (`iccad2026_evaluate.py`).
    """
    area_f = area.detach().float()
    N = int(area_f.shape[0])
    con_f = con.detach().float() if con is not None else torch.zeros((N, 5), dtype=torch.float32)
    pins_f = pins.detach().float() if pins is not None else torch.empty((0, 2), dtype=torch.float32)

    # Fallback: if target_pos is omitted during training with fp_sol_whxy, extract fixed/preplaced target_pos.
    eff_target_pos = target_pos
    gt_wh: Optional[torch.Tensor] = None
    if fp_sol_whxy is not None:
        fp_f = fp_sol_whxy.detach().float()
        gt_wh = fp_f[:, :2]
        if eff_target_pos is None:
            eff_target_pos = _extract_target_pos_from_fp(con_f, fp_f)

    frame: Frame = compute_frame(area_f, pins_f)
    cinfo = sanitize_and_build_constraints(
        area=area_f,
        con=con_f,
        target_pos=eff_target_pos,
        gt_wh=gt_wh,
        synth_mib_prob=synth_mib_prob,
        rng=rng,
    )

    is_fixed: torch.Tensor = cinfo["is_fixed"]
    is_preplaced: torch.Tensor = cinfo["is_preplaced"]
    is_fixed_shape: torch.Tensor = cinfo["is_fixed_shape"]
    fixed_xy_real: torch.Tensor = cinfo["fixed_xy_real"]
    fixed_wh_real: torch.Tensor = cinfo["fixed_wh_real"]
    fixed_log_r: torch.Tensor = cinfo["fixed_log_r"]
    mib_free_id: torch.Tensor = cinfo["mib_free_id"]
    mib_eff_id: torch.Tensor = cinfo["mib_eff_id"]
    cluster_id: torch.Tensor = cinfo["cluster_id"]
    boundary_code: torch.Tensor = cinfo["boundary_code"]
    eff_area: torch.Tensor = cinfo["eff_area"]

    L = max(frame.L, EPS)
    S = max(frame.S, EPS)
    eff_area_norm = eff_area / (L * L)

    fixed_xy_norm = torch.zeros((N, 2), dtype=torch.float32)
    if is_preplaced.any():
        fixed_xy_norm[is_preplaced, 0] = (fixed_xy_real[is_preplaced, 0] - frame.ox) / L
        fixed_xy_norm[is_preplaced, 1] = (fixed_xy_real[is_preplaced, 1] - frame.oy) / L

    fixed_wh_norm = torch.zeros((N, 2), dtype=torch.float32)
    if is_fixed_shape.any():
        fixed_wh_norm[is_fixed_shape] = fixed_wh_real[is_fixed_shape] / L
    fixed_log_r = torch.where(is_fixed_shape, fixed_log_r, torch.zeros_like(fixed_log_r))

    # Symmetrized b2b weight matrix (zero diagonal, duplicate edges summed).
    b2b_w_mat = torch.zeros((N, N), dtype=torch.float32)
    if b2b is not None and b2b.numel() > 0 and b2b.ndim == 2 and b2b.shape[1] >= 2:
        b2b_f = b2b.detach().float()
        w_col = b2b_f[:, 2] if b2b_f.shape[1] > 2 else torch.ones(b2b_f.shape[0], dtype=torch.float32)
        bi = b2b_f[:, 0].round().long()
        bj = b2b_f[:, 1].round().long()
        valid_b2b = (
            (b2b_f[:, 0] >= 0)
            & (b2b_f[:, 1] >= 0)
            & (bi >= 0)
            & (bi < N)
            & (bj >= 0)
            & (bj < N)
            & (bi != bj)
            & torch.isfinite(w_col)
            & (w_col >= 0.0)
        )
        if valid_b2b.any():
            vi = bi[valid_b2b]
            vj = bj[valid_b2b]
            vw = w_col[valid_b2b]
            b2b_w_mat.index_put_((vi, vj), vw, accumulate=True)
            b2b_w_mat.index_put_((vj, vi), vw, accumulate=True)
            b2b_w_mat.fill_diagonal_(0.0)

    # Valid p2b edges.
    if p2b is not None and p2b.numel() > 0 and p2b.ndim == 2 and p2b.shape[1] >= 2 and pins_f.shape[0] > 0:
        p2b_f = p2b.detach().float()
        pw_col = p2b_f[:, 2] if p2b_f.shape[1] > 2 else torch.ones(p2b_f.shape[0], dtype=torch.float32)
        pi = p2b_f[:, 0].round().long()
        bk = p2b_f[:, 1].round().long()
        n_pins_total = int(pins_f.shape[0])
        in_range = (
            (p2b_f[:, 0] >= 0)
            & (p2b_f[:, 1] >= 0)
            & (pi >= 0)
            & (pi < n_pins_total)
            & (bk >= 0)
            & (bk < N)
            & torch.isfinite(pw_col)
            & (pw_col >= 0.0)
        )
        if in_range.any():
            pi_cand = pi[in_range]
            pin_xy_cand = pins_f[pi_cand]
            pin_ok = (
                (pin_xy_cand[:, 0] != -1.0)
                & (pin_xy_cand[:, 1] != -1.0)
                & torch.isfinite(pin_xy_cand[:, 0])
                & torch.isfinite(pin_xy_cand[:, 1])
            )
            p2b_block_idx = bk[in_range][pin_ok].long()
            raw_pin_xy = pin_xy_cand[pin_ok]
            p2b_pin_xy_norm = torch.stack(
                [
                    (raw_pin_xy[:, 0] - frame.ox) / L,
                    (raw_pin_xy[:, 1] - frame.oy) / L,
                ],
                dim=-1,
            )
            p2b_weight = pw_col[in_range][pin_ok].float()
        else:
            p2b_block_idx = torch.empty(0, dtype=torch.long)
            p2b_pin_xy_norm = torch.empty((0, 2), dtype=torch.float32)
            p2b_weight = torch.empty(0, dtype=torch.float32)
    else:
        p2b_block_idx = torch.empty(0, dtype=torch.long)
        p2b_pin_xy_norm = torch.empty((0, 2), dtype=torch.float32)
        p2b_weight = torch.empty(0, dtype=torch.float32)

    # Group sizes per node.
    mib_group_size = torch.zeros(N, dtype=torch.float32)
    if (mib_eff_id > 0).any():
        max_m = int(mib_eff_id.max().item())
        counts_m = torch.bincount(mib_eff_id.clamp_min(0), minlength=max_m + 1).float()
        counts_m[0] = 0.0
        mib_group_size = counts_m[mib_eff_id] / max(float(N), 1.0)

    cluster_group_size = torch.zeros(N, dtype=torch.float32)
    if (cluster_id > 0).any():
        max_c = int(cluster_id.max().item())
        counts_c = torch.bincount(cluster_id.clamp_min(0), minlength=max_c + 1).float()
        counts_c[0] = 0.0
        cluster_group_size = counts_c[cluster_id] / max(float(N), 1.0)

    # Node static features [N, 40].
    node_static = torch.zeros((N, NODE_STATIC_DIM), dtype=torch.float32)
    # [0:3] area / log-area / sqrt-area
    node_static[:, 0] = eff_area_norm
    node_static[:, 1] = torch.log(eff_area_norm.clamp_min(1e-8))
    node_static[:, 2] = torch.sqrt(eff_area_norm.clamp_min(0.0))
    # [3:9] constraint flags [6]
    node_static[:, 3] = is_fixed.float()
    node_static[:, 4] = is_preplaced.float()
    node_static[:, 5] = is_fixed_shape.float()
    node_static[:, 6] = (mib_eff_id > 0).float()
    node_static[:, 7] = (cluster_id > 0).float()
    node_static[:, 8] = (boundary_code > 0).float()
    # [9:13] boundary 4-bit [L, R, T, B]
    node_static[:, 9] = ((boundary_code & 1) != 0).float()
    node_static[:, 10] = ((boundary_code & 2) != 0).float()
    node_static[:, 11] = ((boundary_code & 4) != 0).float()
    node_static[:, 12] = ((boundary_code & 8) != 0).float()
    # [13:15] group sizes [2]
    node_static[:, 13] = mib_group_size
    node_static[:, 14] = cluster_group_size
    # [15:20] fixed wh/logr/xy hints [5]
    node_static[:, 15] = fixed_wh_norm[:, 0]
    node_static[:, 16] = fixed_wh_norm[:, 1]
    node_static[:, 17] = fixed_log_r
    node_static[:, 18] = fixed_xy_norm[:, 0]
    node_static[:, 19] = fixed_xy_norm[:, 1]
    # [20:23] b2b degree/weight stats [3]
    b2b_deg = (b2b_w_mat > 0).float().sum(dim=-1)
    b2b_w_sum = b2b_w_mat.sum(dim=-1)
    tot_b2b_w = max(0.5 * float(b2b_w_sum.sum().item()), 0.0)
    node_static[:, 20] = torch.log1p(b2b_deg) / math.log(121.0)
    node_static[:, 21] = b2b_w_sum / max(tot_b2b_w, EPS)
    node_static[:, 22] = torch.log1p(b2b_w_sum)

    # [23:40] p2b pin stats [17] — single-pass sorted NumPy slices (10-20x faster on 2-vCPU Colab)
    tot_p2b_w = max(float(p2b_weight.sum().item()), 0.0)
    if p2b_block_idx.numel() > 0:
        b_np = p2b_block_idx.numpy()
        pxy_np = p2b_pin_xy_norm.numpy()
        pw_np = p2b_weight.numpy()
        order = np.argsort(b_np, kind="mergesort")
        b_s = b_np[order]
        px_s = pxy_np[order, 0]
        py_s = pxy_np[order, 1]
        pw_s = pw_np[order]
        counts = np.bincount(b_s, minlength=N)
        ends = np.cumsum(counts)
        starts = ends - counts
        inv_log121 = 1.0 / math.log(121.0)
        tot_p2b_safe = max(tot_p2b_w, EPS)
        p2b_feats = np.zeros((N, 17), dtype=np.float32)
        for i in np.flatnonzero(counts > 0).tolist():
            lo = int(starts[i])
            hi = int(ends[i])
            deg = hi - lo
            px = px_s[lo:hi]
            py = py_s[lo:hi]
            pw = pw_s[lo:hi]
            pw_safe = np.maximum(pw, EPS)
            w_sum = float(pw.sum())
            w_safe_sum = float(pw_safe.sum())
            mx = float(np.dot(px, pw_safe) / w_safe_sum)
            my = float(np.dot(py, pw_safe) / w_safe_sum)
            p2b_feats[i, 0] = 1.0
            p2b_feats[i, 1] = math.log1p(deg) * inv_log121
            p2b_feats[i, 2] = w_sum / tot_p2b_safe
            p2b_feats[i, 3] = mx
            p2b_feats[i, 4] = my
            p2b_feats[i, 5] = _weighted_median_np(px, pw_safe)
            p2b_feats[i, 6] = _weighted_median_np(py, pw_safe)
            if deg > 1:
                dx_p = px - mx
                dy_p = py - my
                vx = float(np.dot(dx_p * dx_p, pw_safe) / w_safe_sum)
                vy = float(np.dot(dy_p * dy_p, pw_safe) / w_safe_sum)
                p2b_feats[i, 7] = math.sqrt(max(vx, 0.0))
                p2b_feats[i, 8] = math.sqrt(max(vy, 0.0))
            p2b_feats[i, 9] = float(px.min())
            p2b_feats[i, 10] = float(px.max())
            p2b_feats[i, 11] = float(py.min())
            p2b_feats[i, 12] = float(py.max())
            eq_x = float(pw_safe[px == 0.0].sum()) * 0.5
            eq_y = float(pw_safe[py == 0.0].sum()) * 0.5
            p2b_feats[i, 13] = (float(pw_safe[px < 0.0].sum()) + eq_x) / w_safe_sum
            p2b_feats[i, 14] = (float(pw_safe[px > 0.0].sum()) + eq_x) / w_safe_sum
            p2b_feats[i, 15] = (float(pw_safe[py > 0.0].sum()) + eq_y) / w_safe_sum
            p2b_feats[i, 16] = (float(pw_safe[py < 0.0].sum()) + eq_y) / w_safe_sum
        node_static[:, 23:40] = torch.from_numpy(p2b_feats)

    # Pair static features [N, N, 10].
    pair_static = torch.zeros((N, N, PAIR_STATIC_DIM), dtype=torch.float32)
    eye_bool = torch.eye(N, dtype=torch.bool)
    row_sum = b2b_w_mat.sum(dim=-1, keepdim=True).clamp_min(EPS)
    col_sum = b2b_w_mat.sum(dim=-2, keepdim=True).clamp_min(EPS)
    same_cluster = (cluster_id[:, None] > 0) & (cluster_id[:, None] == cluster_id[None, :]) & (~eye_bool)
    same_mib = (mib_eff_id[:, None] > 0) & (mib_eff_id[:, None] == mib_eff_id[None, :]) & (~eye_bool)
    shared_b = _popcount_4bit(boundary_code[:, None] & boundary_code[None, :]) / 2.0
    shared_b = torch.where(eye_bool, torch.zeros_like(shared_b), shared_b)
    log_area_ratio = torch.log(eff_area[:, None].clamp_min(EPS) / eff_area[None, :].clamp_min(EPS))

    pair_static[:, :, 0] = b2b_w_mat
    pair_static[:, :, 1] = torch.log1p(1000.0 * b2b_w_mat.clamp_min(0.0))
    pair_static[:, :, 2] = b2b_w_mat / row_sum
    pair_static[:, :, 3] = b2b_w_mat / col_sum
    pair_static[:, :, 4] = (b2b_w_mat > 0).float()
    pair_static[:, :, 5] = same_cluster.float()
    pair_static[:, :, 6] = same_mib.float()
    pair_static[:, :, 7] = shared_b
    pair_static[:, :, 8] = log_area_ratio
    pair_static[:, :, 9] = eye_bool.float()

    # Global conditioning [13].
    global_cond = torch.tensor(
        [
            math.log(max(N, 1) / 60.0),
            float(N) / 120.0,
            frame.W_pin / S,
            frame.H_pin / S,
            math.log(max(frame.W_pin, EPS) / max(frame.H_pin, EPS)),
            1.0 if frame.has_pin_box else 0.0,
            float(is_fixed.float().mean().item()),
            float(is_preplaced.float().mean().item()),
            float((mib_eff_id > 0).float().mean().item()),
            float((cluster_id > 0).float().mean().item()),
            float((boundary_code > 0).float().mean().item()),
            math.log1p(tot_b2b_w),
            math.log1p(tot_p2b_w),
        ],
        dtype=torch.float32,
    )

    pin_box_norm = torch.tensor(
        [
            (frame.px_min - frame.ox) / L,
            (frame.px_max - frame.ox) / L,
            (frame.py_min - frame.oy) / L,
            (frame.py_max - frame.oy) / L,
        ],
        dtype=torch.float32,
    )

    # Ground-truth state x1_target [N, 3] (from [w, h, x, y]).
    if fp_sol_whxy is not None:
        fp_f = fp_sol_whxy.detach().float()
        w_gt = fp_f[:, 0]
        h_gt = fp_f[:, 1]
        x_gt = fp_f[:, 2]
        y_gt = fp_f[:, 3]
        cx_norm = ((x_gt + 0.5 * w_gt) - frame.ox) / L
        cy_norm = ((y_gt + 0.5 * h_gt) - frame.oy) / L
        lr_gt = torch.log(w_gt.clamp_min(EPS) / h_gt.clamp_min(EPS))
        x1_raw = torch.stack([cx_norm, cy_norm, lr_gt], dim=-1)
        valid_mask = torch.ones(N, dtype=torch.bool)
        x1_target = project_state(
            x1_raw.unsqueeze(0),
            valid_mask.unsqueeze(0),
            is_preplaced.unsqueeze(0),
            is_fixed_shape.unsqueeze(0),
            fixed_xy_norm.unsqueeze(0),
            fixed_log_r.unsqueeze(0),
            mib_free_id.unsqueeze(0),
        ).squeeze(0)
    else:
        x1_target = torch.zeros((N, 3), dtype=torch.float32)

    if baseline_metrics is not None:
        hpwl_bl = float(baseline_metrics.get("hpwl_baseline", 0.0))
        area_bl = float(baseline_metrics.get("area_baseline", 0.0))
        hpwl_baseline_norm = hpwl_bl / L if hpwl_bl > 0.0 else 1.0
        area_baseline_norm = area_bl / (L * L) if area_bl > 0.0 else 4.0
    else:
        hpwl_baseline_norm = 1.0
        area_baseline_norm = 4.0

    # Replace any unexpected non-finite floats defensively.
    node_static = torch.nan_to_num(node_static, nan=0.0, posinf=0.0, neginf=0.0)
    pair_static = torch.nan_to_num(pair_static, nan=0.0, posinf=0.0, neginf=0.0)
    global_cond = torch.nan_to_num(global_cond, nan=0.0, posinf=0.0, neginf=0.0)

    item: Dict[str, Any] = {
        "node_static": node_static,
        "pair_static": pair_static,
        "global_cond": global_cond,
        "b2b_w_mat": b2b_w_mat,
        "p2b_block_idx": p2b_block_idx,
        "p2b_pin_xy_norm": p2b_pin_xy_norm,
        "p2b_weight": p2b_weight,
        "eff_area_norm": eff_area_norm,
        "area_real": area_f,
        "is_preplaced": is_preplaced,
        "is_fixed_shape": is_fixed_shape,
        "fixed_xy_norm": fixed_xy_norm,
        "fixed_log_r": fixed_log_r,
        "fixed_wh_norm": fixed_wh_norm,
        "mib_free_id": mib_free_id,
        "mib_eff_id": mib_eff_id,
        "cluster_id": cluster_id,
        "boundary_code": boundary_code,
        "pin_box_norm": pin_box_norm,
        "frame_params": frame.to_tensor(),
        "x1_target": x1_target,
        "hpwl_baseline_norm": float(hpwl_baseline_norm),
        "area_baseline_norm": float(area_baseline_norm),
        "num_blocks": int(N),
    }

    if (int(d4_op) & 7) != 0:
        item = apply_d4_to_sample(item, int(d4_op))

    return item


def collate_floorplan_batch(items: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Pad variable-`N` and variable-`P` item dicts into a batched tensor dict."""
    B = len(items)
    max_n = max(int(it["num_blocks"]) for it in items)
    max_p = max([int(it["p2b_block_idx"].numel()) for it in items] + [1])

    node_static = torch.zeros((B, max_n, NODE_STATIC_DIM), dtype=torch.float32)
    pair_static = torch.zeros((B, max_n, max_n, PAIR_STATIC_DIM), dtype=torch.float32)
    global_cond = torch.stack([it["global_cond"].float() for it in items], dim=0)
    b2b_w_mat = torch.zeros((B, max_n, max_n), dtype=torch.float32)

    p2b_block_idx = torch.zeros((B, max_p), dtype=torch.long)
    p2b_pin_xy_norm = torch.zeros((B, max_p, 2), dtype=torch.float32)
    p2b_weight = torch.zeros((B, max_p), dtype=torch.float32)
    p2b_mask = torch.zeros((B, max_p), dtype=torch.bool)

    eff_area_norm = torch.zeros((B, max_n), dtype=torch.float32)
    area_real = torch.zeros((B, max_n), dtype=torch.float32)
    is_preplaced = torch.zeros((B, max_n), dtype=torch.bool)
    is_fixed_shape = torch.zeros((B, max_n), dtype=torch.bool)
    fixed_xy_norm = torch.zeros((B, max_n, 2), dtype=torch.float32)
    fixed_log_r = torch.zeros((B, max_n), dtype=torch.float32)
    fixed_wh_norm = torch.zeros((B, max_n, 2), dtype=torch.float32)

    mib_free_id = torch.zeros((B, max_n), dtype=torch.long)
    mib_eff_id = torch.zeros((B, max_n), dtype=torch.long)
    cluster_id = torch.zeros((B, max_n), dtype=torch.long)
    boundary_code = torch.zeros((B, max_n), dtype=torch.long)

    pin_box_norm = torch.stack([it["pin_box_norm"].float() for it in items], dim=0)
    frame_params = torch.stack([it["frame_params"].float() for it in items], dim=0)
    x1_target = torch.zeros((B, max_n, 3), dtype=torch.float32)
    hpwl_baseline_norm = torch.tensor(
        [float(it["hpwl_baseline_norm"]) for it in items], dtype=torch.float32
    )
    area_baseline_norm = torch.tensor(
        [float(it["area_baseline_norm"]) for it in items], dtype=torch.float32
    )
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    num_blocks = torch.tensor([int(it["num_blocks"]) for it in items], dtype=torch.long)

    for b, it in enumerate(items):
        n = int(it["num_blocks"])
        mask[b, :n] = True
        node_static[b, :n] = it["node_static"]
        pair_static[b, :n, :n] = it["pair_static"]
        b2b_w_mat[b, :n, :n] = it["b2b_w_mat"]

        eff_area_norm[b, :n] = it["eff_area_norm"]
        area_real[b, :n] = it["area_real"]
        is_preplaced[b, :n] = it["is_preplaced"]
        is_fixed_shape[b, :n] = it["is_fixed_shape"]
        fixed_xy_norm[b, :n] = it["fixed_xy_norm"]
        fixed_log_r[b, :n] = it["fixed_log_r"]
        fixed_wh_norm[b, :n] = it["fixed_wh_norm"]

        mib_free_id[b, :n] = it["mib_free_id"]
        mib_eff_id[b, :n] = it["mib_eff_id"]
        cluster_id[b, :n] = it["cluster_id"]
        boundary_code[b, :n] = it["boundary_code"]
        x1_target[b, :n] = it["x1_target"]

        p = int(it["p2b_block_idx"].numel())
        if p > 0:
            p2b_block_idx[b, :p] = it["p2b_block_idx"]
            p2b_pin_xy_norm[b, :p] = it["p2b_pin_xy_norm"]
            p2b_weight[b, :p] = it["p2b_weight"]
            p2b_mask[b, :p] = True

    return {
        "node_static": node_static,
        "pair_static": pair_static,
        "global_cond": global_cond,
        "b2b_w_mat": b2b_w_mat,
        "p2b_block_idx": p2b_block_idx,
        "p2b_pin_xy_norm": p2b_pin_xy_norm,
        "p2b_weight": p2b_weight,
        "p2b_mask": p2b_mask,
        "eff_area_norm": eff_area_norm,
        "area_real": area_real,
        "is_preplaced": is_preplaced,
        "is_fixed_shape": is_fixed_shape,
        "fixed_xy_norm": fixed_xy_norm,
        "fixed_log_r": fixed_log_r,
        "fixed_wh_norm": fixed_wh_norm,
        "mib_free_id": mib_free_id,
        "mib_eff_id": mib_eff_id,
        "cluster_id": cluster_id,
        "boundary_code": boundary_code,
        "pin_box_norm": pin_box_norm,
        "frame_params": frame_params,
        "x1_target": x1_target,
        "hpwl_baseline_norm": hpwl_baseline_norm,
        "area_baseline_norm": area_baseline_norm,
        "mask": mask,
        "num_blocks": num_blocks,
    }


class FloorSetShardDataset(Dataset):
    """Streaming/LRU-cached dataset over FloorSet `.th` training shards."""

    def __init__(
        self,
        shard_paths: List[str],
        d4_augment: bool = True,
        synth_mib_prob: float = 0.5,
        max_cached_shards: int = 12,
        max_samples: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        self.shard_paths = list(shard_paths)
        self.d4_augment = bool(d4_augment)
        self.synth_mib_prob = float(synth_mib_prob)
        self.max_cached_shards = max(1, int(max_cached_shards))
        self.seed = int(seed)
        self.layouts_per_shard = LAYOUTS_PER_SHARD

        total = len(self.shard_paths) * self.layouts_per_shard
        self.length = min(int(max_samples), total) if max_samples is not None else total

        self._cache: OrderedDict[int, Tuple[torch.Tensor, ...]] = OrderedDict()
        self._rng: Optional[random.Random] = None

    def _get_rng(self) -> random.Random:
        if self._rng is None:
            worker_info = torch.utils.data.get_worker_info()
            wid = worker_info.id if worker_info is not None else 0
            self._rng = random.Random(self.seed + wid * 1_000_003)
        return self._rng

    def _load_shard(self, shard_idx: int) -> Tuple[torch.Tensor, ...]:
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]

        shard = torch.load(self.shard_paths[shard_idx], map_location="cpu", weights_only=False)
        self._cache[shard_idx] = shard
        self._cache.move_to_end(shard_idx)
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return shard

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= self.length:
            raise IndexError(idx)
        shard_idx, layout_idx = divmod(idx, self.layouts_per_shard)
        shard = self._load_shard(shard_idx)

        area_con = shard[0][layout_idx]
        area = area_con[:, 0].float()
        con = area_con[:, 1:].float()
        b2b = shard[1][layout_idx].float()
        p2b = shard[2][layout_idx].float()
        pins = shard[3][layout_idx].float()
        fp_sol = shard[5][layout_idx].float()  # [N, 4] = [w, h, x, y]
        metrics = shard[6][layout_idx].float()

        target_pos = _extract_target_pos_from_fp(con, fp_sol)

        baseline_metrics = {
            "area_baseline": float(metrics[0].item()),
            "hpwl_baseline": float(metrics[6].item()) + float(metrics[7].item()),
        }

        rng = self._get_rng()
        d4_op = rng.randint(0, 7) if self.d4_augment else 0

        return build_problem_item(
            area=area,
            con=con,
            b2b=b2b,
            p2b=p2b,
            pins=pins,
            target_pos=target_pos,
            fp_sol_whxy=fp_sol,
            baseline_metrics=baseline_metrics,
            d4_op=d4_op,
            synth_mib_prob=self.synth_mib_prob,
            rng=rng,
        )


class ShardGroupedSampler(Sampler[int]):
    """Shuffles shards into windows so LRU shard cache hits ~100% while keeping cross-shard batch diversity."""

    def __init__(
        self,
        num_samples: int,
        layouts_per_shard: int = LAYOUTS_PER_SHARD,
        window_shards: int = 16,
        seed: int = 0,
    ) -> None:
        self.num_samples = int(num_samples)
        self.layouts_per_shard = max(1, int(layouts_per_shard))
        self.window_shards = max(1, int(window_shards))
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch * 9973)
        self._epoch += 1
        n_shards = (self.num_samples + self.layouts_per_shard - 1) // self.layouts_per_shard
        shard_order = list(range(n_shards))
        rng.shuffle(shard_order)
        for start in range(0, n_shards, self.window_shards):
            win = shard_order[start : start + self.window_shards]
            idxs: List[int] = []
            for s in win:
                lo = s * self.layouts_per_shard
                hi = min(lo + self.layouts_per_shard, self.num_samples)
                idxs.extend(range(lo, hi))
            rng.shuffle(idxs)
            yield from idxs


def load_val_test_items(data_root: str = ".") -> List[Dict[str, Any]]:
    """Load official `LiteTensorDataTest` validation cases into raw dicts for `eval_harness.py`."""
    root_path = str(Path(data_root).resolve())
    if root_path not in sys.path:
        sys.path.insert(0, root_path)

    from litetestLoader import FloorplanDatasetLiteTest  # noqa: E402

    dataset = FloorplanDatasetLiteTest(root_path)
    items: List[Dict[str, Any]] = []

    for idx in range(len(dataset)):
        sample = dataset[idx]
        area_target, b2b_conn, p2b_conn, pins_pos, constraints = sample["input"]
        polygons, metrics = sample["label"]

        block_count = int((area_target != -1).sum().item())
        area = area_target[:block_count].float()
        con = constraints[:block_count].float()

        gt_positions: List[Tuple[float, float, float, float]] = []
        for i in range(block_count):
            poly = polygons[i]
            valid = poly[poly[:, 0] != -1]
            if len(valid) > 0:
                mn = valid.min(dim=0).values
                mx = valid.max(dim=0).values
                gt_positions.append(
                    (
                        float(mn[0].item()),
                        float(mn[1].item()),
                        float((mx[0] - mn[0]).item()),
                        float((mx[1] - mn[1]).item()),
                    )
                )
            else:
                gt_positions.append((0.0, 0.0, 1.0, 1.0))

        target_pos = torch.full((block_count, 4), -1.0, dtype=torch.float32)
        ncols = con.shape[1] if con.ndim == 2 else 0
        for i in range(block_count):
            is_fixed = ncols > 0 and con[i, 0] != 0
            is_prep = ncols > 1 and con[i, 1] != 0
            if is_prep:
                tx, ty, tw, th = gt_positions[i]
                target_pos[i] = torch.tensor([tx, ty, tw, th], dtype=torch.float32)
            elif is_fixed:
                _, _, tw, th = gt_positions[i]
                target_pos[i, 2] = tw
                target_pos[i, 3] = th

        # Compute baseline identically to iccad2026_evaluate._extract_baseline.
        hpwl_b2b = 0.0
        if b2b_conn is not None and b2b_conn.numel() > 0:
            for edge in b2b_conn:
                if edge[0] == -1:
                    continue
                bi, bj, w = int(edge[0]), int(edge[1]), float(edge[2])
                if bi < block_count and bj < block_count:
                    cx1 = gt_positions[bi][0] + 0.5 * gt_positions[bi][2]
                    cy1 = gt_positions[bi][1] + 0.5 * gt_positions[bi][3]
                    cx2 = gt_positions[bj][0] + 0.5 * gt_positions[bj][2]
                    cy2 = gt_positions[bj][1] + 0.5 * gt_positions[bj][3]
                    hpwl_b2b += w * (abs(cx2 - cx1) + abs(cy2 - cy1))

        hpwl_p2b = 0.0
        if p2b_conn is not None and p2b_conn.numel() > 0:
            for edge in p2b_conn:
                if edge[0] == -1:
                    continue
                pi, bi, w = int(edge[0]), int(edge[1]), float(edge[2])
                if bi < block_count and pi < len(pins_pos):
                    px, py = float(pins_pos[pi][0]), float(pins_pos[pi][1])
                    bx = gt_positions[bi][0] + 0.5 * gt_positions[bi][2]
                    by = gt_positions[bi][1] + 0.5 * gt_positions[bi][3]
                    hpwl_p2b += w * (abs(px - bx) + abs(py - by))

        x_min = min(p[0] for p in gt_positions)
        y_min = min(p[1] for p in gt_positions)
        x_max = max(p[0] + p[2] for p in gt_positions)
        y_max = max(p[1] + p[3] for p in gt_positions)
        bbox_area = (x_max - x_min) * (y_max - y_min)

        if metrics is not None and len(metrics) >= 8:
            if metrics[0] > 0:
                bbox_area = float(metrics[0].item())
            if metrics[-2] > 0:
                hpwl_b2b = float(metrics[-2].item())
            if metrics[-1] >= 0:
                hpwl_p2b = float(metrics[-1].item())

        items.append(
            {
                "area": area,
                "con": con,
                "b2b": b2b_conn.float(),
                "p2b": p2b_conn.float(),
                "pins": pins_pos.float(),
                "target_pos": target_pos,
                "gt_positions": gt_positions,
                "baseline": {
                    "hpwl_baseline": hpwl_b2b + hpwl_p2b,
                    "area_baseline": bbox_area,
                },
                "block_count": block_count,
                "test_id": idx,
            }
        )

    return items
