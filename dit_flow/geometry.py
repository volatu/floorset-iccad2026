"""Geometry normalization, hard-constraint projection, and D4 symmetries for FloorSet DiT+FM."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

LOG_R_MAX: float = 1.15
EPS: float = 1e-6


@dataclass
class Frame:
    """Coordinate normalization frame anchored on pin bounding box or sqrt(total area)."""

    ox: float
    oy: float
    L: float
    S: float
    px_min: float
    px_max: float
    py_min: float
    py_max: float
    W_pin: float
    H_pin: float
    has_pin_box: bool

    def to_tensor(self) -> torch.Tensor:
        """Pack `[ox, oy, L, S, W_pin, H_pin]` into a float32 Tensor[6]."""
        return torch.tensor(
            [self.ox, self.oy, self.L, self.S, self.W_pin, self.H_pin],
            dtype=torch.float32,
        )

    @classmethod
    def from_tensor(cls, t: torch.Tensor) -> "Frame":
        """Reconstruct a Frame from `[ox, oy, L, S, W_pin, H_pin]` Tensor[6]."""
        vals = [float(v) for v in t.detach().cpu().reshape(-1)[:6].tolist()]
        ox, oy, L, S, W_pin, H_pin = vals
        px_min = ox - 0.5 * W_pin
        px_max = ox + 0.5 * W_pin
        py_min = oy - 0.5 * H_pin
        py_max = oy + 0.5 * H_pin
        is_fallback = (
            abs(ox - 0.5 * S) < 1e-5
            and abs(oy - 0.5 * S) < 1e-5
            and abs(W_pin - S) < 1e-5
            and abs(H_pin - S) < 1e-5
        )
        return cls(
            ox=ox,
            oy=oy,
            L=L,
            S=S,
            px_min=px_min,
            px_max=px_max,
            py_min=py_min,
            py_max=py_max,
            W_pin=W_pin,
            H_pin=H_pin,
            has_pin_box=not is_fallback,
        )


def compute_frame(area: torch.Tensor, pins: torch.Tensor) -> Frame:
    """Compute normalization frame from block areas `[N]` and pin coordinates `[M, 2]`."""
    area_f = area.detach().float()
    S = float(torch.sqrt(area_f.clamp_min(EPS).sum()).item())
    L = 0.5 * S

    if pins is not None and pins.numel() > 0 and pins.ndim == 2 and pins.shape[1] >= 2:
        pins_f = pins.detach().float()
        valid_mask = (
            (pins_f[:, 0] != -1.0)
            & (pins_f[:, 1] != -1.0)
            & torch.isfinite(pins_f[:, 0])
            & torch.isfinite(pins_f[:, 1])
        )
        valid_pins = pins_f[valid_mask]
        if valid_pins.shape[0] > 0:
            px_min = float(valid_pins[:, 0].min().item())
            px_max = float(valid_pins[:, 0].max().item())
            py_min = float(valid_pins[:, 1].min().item())
            py_max = float(valid_pins[:, 1].max().item())
            if (px_max - px_min) > 1e-3 and (py_max - py_min) > 1e-3:
                W_pin = px_max - px_min
                H_pin = py_max - py_min
                ox = 0.5 * (px_min + px_max)
                oy = 0.5 * (py_min + py_max)
                return Frame(
                    ox=ox,
                    oy=oy,
                    L=L,
                    S=S,
                    px_min=px_min,
                    px_max=px_max,
                    py_min=py_min,
                    py_max=py_max,
                    W_pin=W_pin,
                    H_pin=H_pin,
                    has_pin_box=True,
                )

    return Frame(
        ox=0.5 * S,
        oy=0.5 * S,
        L=L,
        S=S,
        px_min=0.0,
        px_max=S,
        py_min=0.0,
        py_max=S,
        W_pin=S,
        H_pin=S,
        has_pin_box=False,
    )


def _cluster_indices_by_wh(
    indices: List[int],
    wh: torch.Tensor,
    tol: float = 1e-2,
) -> List[List[int]]:
    """Cluster block indices whose `(w, h)` match within `tol`."""
    clusters: List[Tuple[float, float, List[int]]] = []
    for idx in indices:
        wi = float(wh[idx, 0].item())
        hi = float(wh[idx, 1].item())
        placed = False
        for cw, ch, members in clusters:
            if abs(wi - cw) <= tol and abs(hi - ch) <= tol:
                members.append(idx)
                placed = True
                break
        if not placed:
            clusters.append((wi, hi, [idx]))
    return [members for _, _, members in clusters if len(members) >= 2]


def sanitize_and_build_constraints(
    area: torch.Tensor,
    con: torch.Tensor,
    target_pos: Optional[torch.Tensor],
    gt_wh: Optional[torch.Tensor] = None,
    synth_mib_prob: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Dict[str, torch.Tensor]:
    """Sanitize raw FloorSet constraints, fix training MIB shard corruption, and propagate fixed/preplaced MIB shapes."""
    area_f = area.detach().float()
    N = int(area_f.shape[0])
    con_f = con.detach().float() if con is not None else torch.zeros((N, 5), dtype=torch.float32)

    ncols = con_f.shape[1] if con_f.ndim == 2 else 0
    is_fixed = (con_f[:, 0] != 0) if ncols > 0 else torch.zeros(N, dtype=torch.bool)
    is_preplaced = (con_f[:, 1] != 0) if ncols > 1 else torch.zeros(N, dtype=torch.bool)
    is_fixed_shape = is_fixed | is_preplaced

    raw_mib = (
        torch.where(
            torch.isfinite(con_f[:, 2]) & (con_f[:, 2] >= 1.0),
            con_f[:, 2].round().long(),
            torch.zeros(N, dtype=torch.long),
        )
        if ncols > 2
        else torch.zeros(N, dtype=torch.long)
    )
    raw_cluster = (
        torch.where(
            torch.isfinite(con_f[:, 3]) & (con_f[:, 3] >= 1.0),
            con_f[:, 3].round().long(),
            torch.zeros(N, dtype=torch.long),
        )
        if ncols > 3
        else torch.zeros(N, dtype=torch.long)
    )
    boundary_code = (
        torch.where(
            torch.isfinite(con_f[:, 4]) & (con_f[:, 4] >= 0.0),
            con_f[:, 4].round().long(),
            torch.zeros(N, dtype=torch.long),
        ).clamp(0, 15)
        if ncols > 4
        else torch.zeros(N, dtype=torch.long)
    )

    # Clean cluster_id to contiguous 0..C for groups of size >= 2.
    cluster_id = torch.zeros(N, dtype=torch.long)
    next_cid = 1
    for cid_val in sorted(set(raw_cluster.tolist())):
        if cid_val <= 0:
            continue
        members = torch.where(raw_cluster == cid_val)[0]
        if members.numel() >= 2:
            cluster_id[members] = next_cid
            next_cid += 1

    # Fixed/preplaced target dimensions and coordinates (target_pos is [x, y, w, h]).
    fixed_xy_real = torch.zeros((N, 2), dtype=torch.float32)
    fixed_wh_real = torch.zeros((N, 2), dtype=torch.float32)
    fixed_log_r = torch.zeros(N, dtype=torch.float32)
    has_valid_wh = torch.zeros(N, dtype=torch.bool)

    if target_pos is not None:
        tp_f = target_pos.detach().float()
        for i in range(min(N, int(tp_f.shape[0]))):
            if not is_fixed_shape[i]:
                continue
            tx, ty, tw, th = [float(v) for v in tp_f[i, :4].tolist()]
            if math.isfinite(tw) and math.isfinite(th) and tw > 0.0 and th > 0.0:
                fixed_wh_real[i, 0] = tw
                fixed_wh_real[i, 1] = th
                fixed_log_r[i] = math.log(max(tw, EPS) / max(th, EPS))
                has_valid_wh[i] = True
                if is_preplaced[i] and math.isfinite(tx) and math.isfinite(ty):
                    fixed_xy_real[i, 0] = tx + 0.5 * tw
                    fixed_xy_real[i, 1] = ty + 0.5 * th

    # Step 1: Collect valid MIB groups.
    valid_groups: List[List[int]] = []
    if gt_wh is not None:
        gt_wh_f = gt_wh.detach().float()
        for g_val in sorted(set(raw_mib.tolist())):
            if g_val <= 0:
                continue
            members = torch.where(raw_mib == g_val)[0].tolist()
            if len(members) < 2:
                continue
            valid_groups.extend(_cluster_indices_by_wh(members, gt_wh_f, tol=1e-2))

        if len(valid_groups) == 0 and synth_mib_prob > 0.0:
            rand_val = rng.random() if rng is not None else random.random()
            if rand_val < synth_mib_prob:
                nat_groups = _cluster_indices_by_wh(list(range(N)), gt_wh_f, tol=1e-2)
                cand_groups: List[List[int]] = []
                for grp in nat_groups:
                    mean_a = float(area_f[grp].clamp_min(EPS).mean().item())
                    if all(
                        abs(mean_a - float(area_f[m].item())) / max(float(area_f[m].item()), EPS) <= 0.01
                        for m in grp
                    ):
                        cand_groups.append(grp)
                if cand_groups:
                    k_pick = min(
                        len(cand_groups),
                        rng.randint(1, 2) if rng is not None else random.randint(1, 2),
                    )
                    picked = (
                        rng.sample(cand_groups, k_pick)
                        if rng is not None
                        else random.sample(cand_groups, k_pick)
                    )
                    valid_groups.extend(picked)
    else:
        for g_val in sorted(set(raw_mib.tolist())):
            if g_val <= 0:
                continue
            members = torch.where(raw_mib == g_val)[0].tolist()
            if len(members) >= 2:
                valid_groups.append(members)

    # Step 2: Propagate fixed/preplaced shapes within valid MIB groups and assign free MIB groups.
    eff_area = area_f.clone().clamp_min(EPS)
    mib_free_id = torch.zeros(N, dtype=torch.long)
    mib_eff_id = torch.zeros(N, dtype=torch.long)
    next_free_id = 1
    next_eff_id = 1

    for members in valid_groups:
        # Prefer preplaced anchor, then fixed-shape anchor with valid target (w, h).
        anchor: Optional[int] = None
        for m in members:
            if is_preplaced[m] and has_valid_wh[m]:
                anchor = m
                break
        if anchor is None:
            for m in members:
                if is_fixed_shape[m] and has_valid_wh[m]:
                    anchor = m
                    break

        if anchor is not None:
            tw = float(fixed_wh_real[anchor, 0].item())
            th = float(fixed_wh_real[anchor, 1].item())
            anchor_area = tw * th
            anchor_log_r = float(fixed_log_r[anchor].item())
            compat: List[int] = []
            for m in members:
                if is_fixed_shape[m] and has_valid_wh[m]:
                    compat.append(m)
                else:
                    am = float(area_f[m].item())
                    if am > 0.0 and abs(anchor_area - am) / am <= 0.01:
                        is_fixed_shape[m] = True
                        fixed_wh_real[m, 0] = tw
                        fixed_wh_real[m, 1] = th
                        fixed_log_r[m] = anchor_log_r
                        has_valid_wh[m] = True
                        compat.append(m)
            if len(compat) >= 2:
                for m in compat:
                    mib_eff_id[m] = next_eff_id
                    mib_free_id[m] = 0
                next_eff_id += 1
        else:
            mean_area = float(eff_area[members].mean().item())
            if all(
                abs(mean_area - float(eff_area[m].item())) / max(float(eff_area[m].item()), EPS) <= 0.01
                for m in members
            ):
                eff_area[members] = mean_area
                for m in members:
                    mib_free_id[m] = next_free_id
                    mib_eff_id[m] = next_eff_id
                next_free_id += 1
                next_eff_id += 1

    return {
        "is_fixed": is_fixed,
        "is_preplaced": is_preplaced,
        "is_fixed_shape": is_fixed_shape,
        "fixed_xy_real": fixed_xy_real,
        "fixed_wh_real": fixed_wh_real,
        "fixed_log_r": fixed_log_r,
        "mib_free_id": mib_free_id,
        "mib_eff_id": mib_eff_id,
        "cluster_id": cluster_id,
        "boundary_code": boundary_code,
        "eff_area": eff_area,
    }


def project_state(
    x_state: torch.Tensor,
    mask: torch.Tensor,
    is_preplaced: torch.Tensor,
    is_fixed_shape: torch.Tensor,
    fixed_xy_norm: torch.Tensor,
    fixed_log_r: torch.Tensor,
    mib_free_id: torch.Tensor,
) -> torch.Tensor:
    """Differentiable hard-constraint projection onto valid state manifold `[B, N, 3]`."""
    squeeze_batch = x_state.ndim == 2
    if squeeze_batch:
        x_state = x_state.unsqueeze(0)
        mask = mask.unsqueeze(0)
        is_preplaced = is_preplaced.unsqueeze(0)
        is_fixed_shape = is_fixed_shape.unsqueeze(0)
        fixed_xy_norm = fixed_xy_norm.unsqueeze(0)
        fixed_log_r = fixed_log_r.unsqueeze(0)
        mib_free_id = mib_free_id.unsqueeze(0)

    B, N, _ = x_state.shape
    cx = x_state[..., 0]
    cy = x_state[..., 1]
    log_r = x_state[..., 2].clamp(-LOG_R_MAX, LOG_R_MAX)

    mib_active = (mib_free_id > 0) & mask
    if mib_active.any():
        g_idx = mib_free_id.clamp_min(0).long()
        num_g = int(g_idx.max().item()) + 1
        sum_lr = torch.zeros((B, num_g), device=log_r.device, dtype=log_r.dtype)
        cnt_lr = torch.zeros((B, num_g), device=log_r.device, dtype=log_r.dtype)
        valid_lr = torch.where(mib_active, log_r, torch.zeros_like(log_r))
        sum_lr = sum_lr.scatter_add(1, g_idx, valid_lr)
        cnt_lr = cnt_lr.scatter_add(1, g_idx, mib_active.to(log_r.dtype))
        mean_lr = sum_lr / cnt_lr.clamp_min(1.0)
        gathered_lr = torch.gather(mean_lr, 1, g_idx)
        log_r = torch.where(mib_active, gathered_lr, log_r)

    log_r = torch.where(is_fixed_shape, fixed_log_r.to(log_r.dtype), log_r)
    cx = torch.where(is_preplaced, fixed_xy_norm[..., 0].to(cx.dtype), cx)
    cy = torch.where(is_preplaced, fixed_xy_norm[..., 1].to(cy.dtype), cy)

    out = torch.stack([cx, cy, log_r], dim=-1)
    out = out * mask.unsqueeze(-1).to(out.dtype)
    return out.squeeze(0) if squeeze_batch else out


def state_to_norm_boxes(
    x_state: torch.Tensor,
    eff_area_norm: torch.Tensor,
    is_fixed_shape: torch.Tensor,
    fixed_wh_norm: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Convert `[cx_norm, cy_norm, log_r]` into normalized boxes `[cx_norm, cy_norm, w_norm, h_norm]`."""
    cx = x_state[..., 0]
    cy = x_state[..., 1]
    log_r = x_state[..., 2].clamp(-5.0, 5.0)

    safe_area = torch.where(mask, eff_area_norm.clamp_min(1e-12), torch.ones_like(eff_area_norm))
    w_soft = torch.sqrt(safe_area * torch.exp(log_r))
    h_soft = torch.sqrt(safe_area * torch.exp(-log_r))

    w = torch.where(is_fixed_shape, fixed_wh_norm[..., 0].to(x_state.dtype), w_soft)
    h = torch.where(is_fixed_shape, fixed_wh_norm[..., 1].to(x_state.dtype), h_soft)

    boxes = torch.stack([cx, cy, w, h], dim=-1)
    return boxes * mask.unsqueeze(-1).to(boxes.dtype)


def norm_boxes_to_real_xywh(norm_boxes: torch.Tensor, frame: Frame) -> torch.Tensor:
    """Convert normalized `[cx_norm, cy_norm, w_norm, h_norm]` to real bottom-left `[x, y, w, h]`."""
    cx = norm_boxes[..., 0] * frame.L + frame.ox
    cy = norm_boxes[..., 1] * frame.L + frame.oy
    w = norm_boxes[..., 2] * frame.L
    h = norm_boxes[..., 3] * frame.L
    x = cx - 0.5 * w
    y = cy - 0.5 * h
    return torch.stack([x, y, w, h], dim=-1)


def apply_d4_boundary(boundary_code: torch.Tensor, op_id: int) -> torch.Tensor:
    """Transform boundary bitmask `{1:L, 2:R, 4:T, 8:B}` under D4 operation `op_id in 0..7`."""
    op = int(op_id) & 7
    if op == 0:
        return boundary_code.clone()

    b = boundary_code.long()
    b_l = (b & 1) != 0
    b_r = (b & 2) != 0
    b_t = (b & 4) != 0
    b_b = (b & 8) != 0

    if op & 1:  # flip_x: L <-> R
        b_l, b_r = b_r, b_l
    if (op >> 1) & 1:  # flip_y: T <-> B
        b_t, b_b = b_b, b_t
    if (op >> 2) & 1:  # transpose: L <-> B, R <-> T
        b_l, b_b = b_b, b_l
        b_r, b_t = b_t, b_r

    out = (
        b_l.long() * 1
        + b_r.long() * 2
        + b_t.long() * 4
        + b_b.long() * 8
    )
    return out.to(dtype=boundary_code.dtype)


def _transform_4side_tensor(vals: torch.Tensor, op_id: int) -> torch.Tensor:
    """Transform `[..., 4]` ordered as `[L, R, T, B]` under D4 operation `op_id`."""
    op = int(op_id) & 7
    if op == 0:
        return vals.clone()
    l_v = vals[..., 0]
    r_v = vals[..., 1]
    t_v = vals[..., 2]
    b_v = vals[..., 3]
    if op & 1:
        l_v, r_v = r_v, l_v
    if (op >> 1) & 1:
        t_v, b_v = b_v, t_v
    if (op >> 2) & 1:
        l_v, b_v = b_v, l_v
        r_v, t_v = t_v, r_v
    return torch.stack([l_v, r_v, t_v, b_v], dim=-1)


def _transform_xy_norm(xy: torch.Tensor, op_id: int) -> torch.Tensor:
    """Transform normalized `(x, y)` coordinates `[..., 2]` under D4 operation `op_id`."""
    op = int(op_id) & 7
    if op == 0:
        return xy.clone()
    x = xy[..., 0]
    y = xy[..., 1]
    if op & 1:
        x = -x
    if (op >> 1) & 1:
        y = -y
    if (op >> 2) & 1:
        x, y = y, x
    return torch.stack([x, y], dim=-1)


def _transform_minmax_xy(minmax: torch.Tensor, op_id: int) -> torch.Tensor:
    """Transform `[..., 4]` ordered `[x_min, x_max, y_min, y_max]` under D4 operation `op_id`."""
    op = int(op_id) & 7
    if op == 0:
        return minmax.clone()
    x_min = minmax[..., 0]
    x_max = minmax[..., 1]
    y_min = minmax[..., 2]
    y_max = minmax[..., 3]
    if op & 1:
        x_min, x_max = -x_max, -x_min
    if (op >> 1) & 1:
        y_min, y_max = -y_max, -y_min
    if (op >> 2) & 1:
        x_min, x_max, y_min, y_max = y_min, y_max, x_min, x_max
    return torch.stack([x_min, x_max, y_min, y_max], dim=-1)


def apply_d4_to_sample(sample_dict: Dict[str, Any], op_id: int) -> Dict[str, Any]:
    """Apply exact D4 symmetry (`op_id in 0..7`) consistently across all fields of a problem item dict."""
    op = int(op_id) & 7
    out = copy.copy(sample_dict)
    if op == 0:
        for k, v in sample_dict.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.clone()
        return out

    flip_x = bool(op & 1)
    flip_y = bool((op >> 1) & 1)
    transpose = bool((op >> 2) & 1)

    if "boundary_code" in out:
        out["boundary_code"] = apply_d4_boundary(out["boundary_code"], op)

    if "p2b_pin_xy_norm" in out:
        out["p2b_pin_xy_norm"] = _transform_xy_norm(out["p2b_pin_xy_norm"], op)

    if "fixed_xy_norm" in out:
        xy = _transform_xy_norm(out["fixed_xy_norm"], op)
        if "is_preplaced" in out:
            xy = xy * out["is_preplaced"].unsqueeze(-1).to(xy.dtype)
        out["fixed_xy_norm"] = xy

    if "fixed_wh_norm" in out:
        wh = out["fixed_wh_norm"].clone()
        if transpose:
            wh = wh[..., [1, 0]]
        if "is_fixed_shape" in out:
            wh = wh * out["is_fixed_shape"].unsqueeze(-1).to(wh.dtype)
        out["fixed_wh_norm"] = wh

    if "fixed_log_r" in out:
        lr = out["fixed_log_r"].clone()
        if transpose:
            lr = -lr
        if "is_fixed_shape" in out:
            lr = lr * out["is_fixed_shape"].to(lr.dtype)
        out["fixed_log_r"] = lr

    if "pin_box_norm" in out:
        # [x_pin_L, x_pin_R, y_pin_B, y_pin_T] has exact [x_min, x_max, y_min, y_max] layout.
        out["pin_box_norm"] = _transform_minmax_xy(out["pin_box_norm"], op)

    if "frame_params" in out:
        fp = out["frame_params"].clone()
        if transpose:
            ox, oy, L, S, W_pin, H_pin = fp.unbind(-1)
            fp = torch.stack([oy, ox, L, S, H_pin, W_pin], dim=-1)
        out["frame_params"] = fp

    if "global_cond" in out:
        gc = out["global_cond"].clone()
        if transpose:
            w_rel = gc[..., 2].clone()
            h_rel = gc[..., 3].clone()
            gc[..., 2] = h_rel
            gc[..., 3] = w_rel
            gc[..., 4] = -gc[..., 4]
        out["global_cond"] = gc

    if "x1_target" in out:
        x1 = out["x1_target"].clone()
        nz = x1.abs().sum(dim=-1) > 0
        if nz.any():
            xy = _transform_xy_norm(x1[..., :2], op)
            lr = -x1[..., 2] if transpose else x1[..., 2]
            x1 = torch.cat([xy, lr.unsqueeze(-1)], dim=-1)
        out["x1_target"] = x1

    if "node_static" in out:
        ns = out["node_static"].clone()
        # [9:13] boundary 4-bit [L, R, T, B]
        ns[..., 9:13] = _transform_4side_tensor(ns[..., 9:13], op)
        # [15:20] fixed_w, fixed_h, fixed_log_r, fixed_cx, fixed_cy
        if transpose:
            fw = ns[..., 15].clone()
            fh = ns[..., 16].clone()
            ns[..., 15] = fh
            ns[..., 16] = fw
            ns[..., 17] = -ns[..., 17]
        ns[..., 18:20] = _transform_xy_norm(ns[..., 18:20], op)
        if "is_preplaced" in out:
            ns[..., 18:20] = ns[..., 18:20] * out["is_preplaced"].unsqueeze(-1).to(ns.dtype)

        # p2b pin stats:
        # 23: has_pins, 24: log1p_deg, 25: w_sum_rel
        # 26:28 w_mean_xy, 28:30 w_med_xy, 30:32 w_std_xy
        # 32:36 pin_min_max_xy, 36:40 4-side edge weight fracs [L, R, T, B]
        has_pins = ns[..., 23] > 0.5
        if has_pins.any():
            ns[..., 26:28] = _transform_xy_norm(ns[..., 26:28], op)
            ns[..., 28:30] = _transform_xy_norm(ns[..., 28:30], op)
            if transpose:
                sx = ns[..., 30].clone()
                sy = ns[..., 31].clone()
                ns[..., 30] = sy
                ns[..., 31] = sx
            ns[..., 32:36] = _transform_minmax_xy(ns[..., 32:36], op)
            ns[..., 36:40] = _transform_4side_tensor(ns[..., 36:40], op)
            # Keep masked to has_pins so zero rows stay exact zero (avoid -0.0).
            ns[..., 26:40] = ns[..., 26:40] * has_pins.unsqueeze(-1).to(ns.dtype)

        out["node_static"] = ns

    # Keep remaining tensors untouched (cloned if op != 0 above? Wait: copy.copy kept refs for invariant tensors).
    # Note: flip_x/flip_y/transpose don't mutate b2b_w_mat, pair_static, eff_area_norm, etc.
    return out
