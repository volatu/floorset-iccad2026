"""Pure NumPy fast evaluation proxy and topology-preserving legalizer for FloorSet.

This module implements:
1. ``fast_eval_proxy``: exact-semantics scorer matching ``iccad2026_evaluate.py``,
   with an ``unclamped=True`` internal optimization mode.
2. ``legalize_layout``: Iterative Sparse Constraint-Graph Legalization (ISCG) +
   exact candidate-grid fallback + inward topological compaction + Stage D
   boundary/cluster refinement + optional Stage E local SA.
3. ``refine_layout_sa``: standalone Stage E local SA refinement (unclamped mode).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ALPHA = 0.5
BETA = 2.0
M_PENALTY = 10.0
AREA_TOLERANCE = 0.01
LOG_R_MAX = 1.15


def _to_numpy(arr, dtype=np.float64) -> np.ndarray:
    """Convert Tensor, list, or ndarray safely to a NumPy array."""
    if arr is None:
        return np.empty((0,), dtype=dtype)
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype)


def _extract_valid_b2b(b2b: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (idx_i, idx_j, weights) for valid b2b edges."""
    arr = _to_numpy(b2b, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3 or n == 0:
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_i, empty_f
    i = arr[:, 0].astype(np.int64)
    j = arr[:, 1].astype(np.int64)
    w = arr[:, 2]
    valid = (arr[:, 0] != -1) & (i >= 0) & (i < n) & (j >= 0) & (j < n) & (w != 0)
    return i[valid], j[valid], w[valid]


def _extract_valid_p2b(
    p2b: np.ndarray, pins: np.ndarray, n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (block_idx, pin_x, pin_y, weights) for valid p2b edges."""
    arr = _to_numpy(p2b, dtype=np.float64)
    pins_arr = _to_numpy(pins, dtype=np.float64)
    if (
        arr.ndim != 2
        or arr.shape[0] == 0
        or arr.shape[1] < 3
        or pins_arr.ndim != 2
        or pins_arr.shape[0] == 0
        or n == 0
    ):
        empty_i = np.empty((0,), dtype=np.int64)
        empty_f = np.empty((0,), dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f
    p_idx = arr[:, 0].astype(np.int64)
    b_idx = arr[:, 1].astype(np.int64)
    w = arr[:, 2]
    m_pins = pins_arr.shape[0]
    valid = (
        (arr[:, 0] != -1)
        & (p_idx >= 0)
        & (p_idx < m_pins)
        & (b_idx >= 0)
        & (b_idx < n)
        & (w != 0)
    )
    p_valid = p_idx[valid]
    return b_idx[valid], pins_arr[p_valid, 0], pins_arr[p_valid, 1], w[valid]


def _count_group_components(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, h: np.ndarray, indices: np.ndarray
) -> List[List[int]]:
    """Return connected components (lists of global indices) using Shapely unary_union edge-touch semantics."""
    m = len(indices)
    if m == 0:
        return []
    if m == 1:
        return [[int(indices[0])]]

    gx = x[indices]
    gy = y[indices]
    gw = w[indices]
    gh = h[indices]

    dx = np.maximum(gx[:, None], gx[None, :]) - np.minimum(
        (gx + gw)[:, None], (gx + gw)[None, :]
    )
    dy = np.maximum(gy[:, None], gy[None, :]) - np.minimum(
        (gy + gh)[:, None], (gy + gh)[None, :]
    )

    adj = (
        ((dx <= 1e-12) & (dy < -1e-7))
        | ((dy <= 1e-12) & (dx < -1e-7))
        | ((dx < -1e-12) & (dy < -1e-12))
    )
    np.fill_diagonal(adj, False)

    visited = np.zeros(m, dtype=bool)
    components: List[List[int]] = []
    for start in range(m):
        if visited[start]:
            continue
        comp: List[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            u = queue.pop()
            comp.append(int(indices[u]))
            neighbors = np.flatnonzero(adj[u] & ~visited)
            for v in neighbors:
                visited[v] = True
                queue.append(int(v))
        components.append(comp)
    return components


class _PreparedEvaluator:
    """Precomputed static indices for fast repeated evaluation during Stages D & E."""

    def __init__(
        self,
        n: int,
        area_arr: np.ndarray,
        con_n: np.ndarray,
        b2b: np.ndarray,
        p2b: np.ndarray,
        pins: np.ndarray,
        tpos: Optional[np.ndarray],
        hpwl_ref: float,
        area_ref: float,
        unclamped: bool = False,
    ) -> None:
        self.n = n
        self.area_arr = area_arr
        self.tpos = tpos
        self.hpwl_ref = max(float(hpwl_ref), 1e-6)
        self.area_ref = max(float(area_ref), 1e-6)
        self.unclamped = bool(unclamped)

        self.b_i, self.b_j, self.b_w = _extract_valid_b2b(b2b, n)
        self.p_b, self.px, self.py, self.p_w = _extract_valid_p2b(p2b, pins, n)

        if n > 1:
            self.iu, self.ju = np.triu_indices(n, k=1)
        else:
            self.iu = np.empty((0,), dtype=np.int64)
            self.ju = np.empty((0,), dtype=np.int64)

        ncols = con_n.shape[1] if con_n.ndim == 2 else 0
        self.fixed_col = con_n[:, 0] if ncols > 0 else np.zeros(n)
        self.prep_col = con_n[:, 1] if ncols > 1 else np.zeros(n)
        mib_col = con_n[:, 2].astype(np.int64) if ncols > 2 else np.zeros(n, dtype=np.int64)
        clust_col = con_n[:, 3].astype(np.int64) if ncols > 3 else np.zeros(n, dtype=np.int64)
        bound_col = con_n[:, 4].astype(np.int64) if ncols > 4 else np.zeros(n, dtype=np.int64)

        self.fixed_or_prep = (self.fixed_col != 0) | (self.prep_col != 0)
        self.hc_indices = np.flatnonzero(self.fixed_or_prep)
        self.soft_mask = (~self.fixed_or_prep) & (area_arr > 0) & (area_arr != -1)

        self.bound_indices = np.flatnonzero(bound_col != 0)
        self.bound_codes = bound_col[self.bound_indices]

        self.mib_groups: List[np.ndarray] = []
        n_mib = int(np.max(mib_col)) if mib_col.size > 0 else 0
        n_soft = int(self.bound_indices.size)
        for g in range(1, n_mib + 1):
            idx = np.flatnonzero(mib_col == g)
            if idx.size > 0:
                self.mib_groups.append(idx)
                n_soft += max(0, int(idx.size) - 1)

        self.clust_groups: List[np.ndarray] = []
        n_clust = int(np.max(clust_col)) if clust_col.size > 0 else 0
        for g in range(1, n_clust + 1):
            idx = np.flatnonzero(clust_col == g)
            if idx.size > 0:
                self.clust_groups.append(idx)
                n_soft += max(0, int(idx.size) - 1)

        self.n_soft = n_soft

    def eval(self, pos: np.ndarray, check_ov: bool = True, check_dims: bool = True) -> Dict[str, float]:
        """Evaluate layout; returns ``cost`` (capped unless ``unclamped=True``) and ``raw_cost``."""
        n = self.n
        if n == 0:
            return {
                "cost": 1.0,
                "raw_cost": 1.0,
                "is_feasible": True,
                "hpwl": 0.0,
                "bbox_area": 0.0,
                "v_rel": 0.0,
                "overlap_count": 0,
                "area_viol": 0,
                "dim_viol": 0,
                "boundary_viol": 0,
                "grouping_viol": 0,
                "mib_viol": 0,
                "hpwl_gap": 0.0,
                "area_gap": 0.0,
                "n_soft": 0,
            }

        x = pos[:, 0]
        y = pos[:, 1]
        w = pos[:, 2]
        h = pos[:, 3]
        finite_ok = bool(np.all(np.isfinite(pos)))

        cx = x + 0.5 * w
        cy = y + 0.5 * h

        hpwl_b2b = (
            float(np.sum(self.b_w * (np.abs(cx[self.b_j] - cx[self.b_i]) + np.abs(cy[self.b_j] - cy[self.b_i]))))
            if self.b_i.size > 0
            else 0.0
        )
        hpwl_p2b = (
            float(np.sum(self.p_w * (np.abs(self.px - cx[self.p_b]) + np.abs(self.py - cy[self.p_b]))))
            if self.p_b.size > 0
            else 0.0
        )
        hpwl = hpwl_b2b + hpwl_p2b

        x_min_bb = float(np.min(x))
        y_min_bb = float(np.min(y))
        x_max_bb = float(np.max(x + w))
        y_max_bb = float(np.max(y + h))
        bbox_area = max(0.0, x_max_bb - x_min_bb) * max(0.0, y_max_bb - y_min_bb)

        overlap_count = 0
        if check_ov and n > 1:
            ov_x = np.minimum(x[self.iu] + w[self.iu], x[self.ju] + w[self.ju]) - np.maximum(
                x[self.iu], x[self.ju]
            )
            ov_y = np.minimum(y[self.iu] + h[self.iu], y[self.ju] + h[self.ju]) - np.maximum(
                y[self.iu], y[self.ju]
            )
            overlap_count = int(np.sum((ov_x > 1e-6) & (ov_y > 1e-6)))

        area_viol = 0
        if check_dims and np.any(self.soft_mask):
            actual_a = w[self.soft_mask] * h[self.soft_mask]
            target_a = self.area_arr[self.soft_mask]
            rel_err = np.abs(actual_a - target_a) / target_a
            area_viol = int(np.sum((~np.isfinite(rel_err)) | (rel_err > AREA_TOLERANCE)))

        dim_viol = 0
        if check_dims and self.tpos is not None and self.hc_indices.size > 0:
            for idx in self.hc_indices:
                pw, ph = w[idx], h[idx]
                tx, ty, tw, th = self.tpos[idx]
                if abs(pw - tw) > 1e-4 or abs(ph - th) > 1e-4:
                    dim_viol += 1
                    continue
                if self.prep_col[idx] != 0:
                    if abs(x[idx] - tx) > 1e-4 or abs(y[idx] - ty) > 1e-4:
                        dim_viol += 1

        is_feasible = finite_ok and (overlap_count == 0) and (area_viol == 0) and (dim_viol == 0)

        mib_viol = 0
        for grp_idx in self.mib_groups:
            distinct_shapes = {(round(float(w[i]), 4), round(float(h[i]), 4)) for i in grp_idx}
            mib_viol += len(distinct_shapes) - 1

        grouping_viol = 0
        for grp_idx in self.clust_groups:
            comps = _count_group_components(x, y, w, h, grp_idx)
            if len(comps) > 1:
                grouping_viol += len(comps) - 1

        boundary_viol = 0
        if self.bound_indices.size > 0:
            eps = 1e-6
            for i, code in zip(self.bound_indices, self.bound_codes):
                c = int(code)
                if (c & 1) and not (abs(x[i] - x_min_bb) < eps):
                    boundary_viol += 1
                elif (c & 2) and not (abs(x[i] + w[i] - x_max_bb) < eps):
                    boundary_viol += 1
                elif (c & 4) and not (abs(y[i] + h[i] - y_max_bb) < eps):
                    boundary_viol += 1
                elif (c & 8) and not (abs(y[i] - y_min_bb) < eps):
                    boundary_viol += 1

        total_soft = boundary_viol + grouping_viol + mib_viol
        v_rel = float(total_soft) / max(self.n_soft, 1)

        hpwl_gap = (hpwl - self.hpwl_ref) / self.hpwl_ref
        area_gap = (bbox_area - self.area_ref) / self.area_ref

        if not is_feasible:
            raw_cost = M_PENALTY
            cost = M_PENALTY
        elif self.unclamped:
            quality_factor = 1.0 + ALPHA * (hpwl / self.hpwl_ref + bbox_area / self.area_ref)
            raw_cost = quality_factor * math.exp(BETA * v_rel)
            cost = raw_cost
        else:
            quality_factor = 1.0 + ALPHA * (max(0.0, hpwl_gap) + max(0.0, area_gap))
            violation_factor = math.exp(BETA * v_rel)
            raw_cost = quality_factor * violation_factor
            cost = min(raw_cost, M_PENALTY - 1e-6)

        return {
            "cost": float(cost),
            "raw_cost": float(raw_cost),
            "is_feasible": bool(is_feasible),
            "hpwl": float(hpwl),
            "bbox_area": float(bbox_area),
            "v_rel": float(v_rel),
            "overlap_count": int(overlap_count),
            "area_viol": int(area_viol),
            "dim_viol": int(dim_viol),
            "boundary_viol": int(boundary_viol),
            "grouping_viol": int(grouping_viol),
            "mib_viol": int(mib_viol),
            "hpwl_gap": float(hpwl_gap),
            "area_gap": float(area_gap),
            "n_soft": int(self.n_soft),
        }


def fast_eval_proxy(
    positions_xywh: np.ndarray,
    area: np.ndarray,
    con: np.ndarray,
    b2b: np.ndarray,
    p2b: np.ndarray,
    pins: np.ndarray,
    target_pos: Optional[np.ndarray] = None,
    hpwl_ref: Optional[float] = None,
    area_ref: Optional[float] = None,
    unclamped: bool = False,
) -> Dict[str, float]:
    """Pure NumPy exact-semantics scorer matching ``iccad2026_evaluate.py``.

    When ``unclamped=True``, uses ``1 + ALPHA*(hpwl/hpwl_ref + bbox_area/area_ref)``
    and does not clamp at ``M - eps`` so every HPWL or bbox reduction is strictly rewarded.
    """
    pos = _to_numpy(positions_xywh, dtype=np.float64)
    if pos.ndim == 1:
        pos = pos.reshape(-1, 4)
    n = pos.shape[0]
    area_arr = _to_numpy(area, dtype=np.float64)[:n]
    con_arr = _to_numpy(con, dtype=np.float64)
    if con_arr.ndim == 2 and con_arr.shape[0] >= n:
        con_n = con_arr[:n]
    else:
        con_n = np.zeros((n, 5), dtype=np.float64)

    tpos = None
    if target_pos is not None:
        tpos_raw = _to_numpy(target_pos, dtype=np.float64)
        if tpos_raw.ndim == 2 and tpos_raw.shape[0] >= n and tpos_raw.shape[1] >= 4:
            tpos = tpos_raw[:n, :4]

    if hpwl_ref is not None and hpwl_ref > 0:
        h_ref = float(hpwl_ref)
    else:
        b_i, b_j, b_w = _extract_valid_b2b(b2b, n)
        p_b, px, py, p_w = _extract_valid_p2b(p2b, pins, n)
        if n > 0:
            cx = pos[:, 0] + 0.5 * pos[:, 2]
            cy = pos[:, 1] + 0.5 * pos[:, 3]
            hb = float(np.sum(b_w * (np.abs(cx[b_j] - cx[b_i]) + np.abs(cy[b_j] - cy[b_i])))) if b_i.size > 0 else 0.0
            hp = float(np.sum(p_w * (np.abs(px - cx[p_b]) + np.abs(py - cy[p_b])))) if p_b.size > 0 else 0.0
            h_ref = max(hb + hp, 1e-6)
        else:
            h_ref = 1e-6

    if area_ref is not None and area_ref > 0:
        a_ref = float(area_ref)
    else:
        pos_area = area_arr[area_arr > 0]
        a_ref = max(float(np.sum(pos_area)) if pos_area.size > 0 else 1.0, 1e-6)

    ev = _PreparedEvaluator(
        n, area_arr, con_n, b2b, p2b, pins, tpos, h_ref, a_ref, unclamped=unclamped
    )
    return ev.eval(pos, check_ov=True, check_dims=True)


def _block_overlaps_any(
    bx: float,
    by: float,
    bw: float,
    bh: float,
    ox: np.ndarray,
    oy: np.ndarray,
    ow: np.ndarray,
    oh: np.ndarray,
    tol: float = 1e-6,
) -> bool:
    """Return True if candidate box (bx, by, bw, bh) overlaps any box in (ox, oy, ow, oh)."""
    if ox.size == 0:
        return False
    ov_x = np.minimum(bx + bw, ox + ow) - np.maximum(bx, ox)
    ov_y = np.minimum(by + bh, oy + oh) - np.maximum(by, oy)
    return bool(np.any((ov_x > tol) & (ov_y > tol)))


def _iscg_resolve_overlaps(
    pos: np.ndarray,
    orig_cx: np.ndarray,
    orig_cy: np.ndarray,
    is_preplaced: np.ndarray,
) -> None:
    """Stage B: Fast vectorized push-apart followed by sparse ISCG for any residual overlaps."""
    n = pos.shape[0]
    if n <= 1:
        return

    w = pos[:, 2].copy()
    h = pos[:, 3].copy()
    hw = 0.5 * w
    hh = 0.5 * h
    cx = pos[:, 0] + hw
    cy = pos[:, 1] + hh
    mov_f = (~is_preplaced).astype(np.float64)
    ig = np.arange(n)[:, None]
    jg = np.arange(n)[None, :]
    share = np.where(is_preplaced[None, :], 1.0, 0.5) * mov_f[:, None]

    # Phase B1: Fast vectorized min-axis push-apart (preserves dense near-GT topology)
    for p in range(100):
        dx = cx[:, None] - cx[None, :]
        dy = cy[:, None] - cy[None, :]
        ov_x = (hw[:, None] + hw[None, :]) - np.abs(dx)
        ov_y = (hh[:, None] + hh[None, :]) - np.abs(dy)
        ov_mask = (ov_x > 1e-6) & (ov_y > 1e-6)
        np.fill_diagonal(ov_mask, False)
        if not np.any(ov_mask):
            pos[:, 0] = cx - hw
            pos[:, 1] = cy - hh
            return
        px = ov_mask & (ov_x <= ov_y)
        py = ov_mask & (~px)
        sx = np.where(np.abs(dx) > 1e-12, np.sign(dx), np.where(ig > jg, 1.0, -1.0))
        sy = np.where(np.abs(dy) > 1e-12, np.sign(dy), np.where(ig > jg, 1.0, -1.0))
        cntx = np.sum(px, axis=1).astype(np.float64)
        cnty = np.sum(py, axis=1).astype(np.float64)
        step = 0.9 if p < 70 else 0.65
        cx += (
            np.where(
                cntx > 0,
                step * np.sum(np.where(px, (ov_x + 1e-5) * sx * share, 0.0), axis=1)
                / np.maximum(cntx ** 0.75, 1.0),
                0.0,
            )
            * mov_f
        )
        cy += (
            np.where(
                cnty > 0,
                step * np.sum(np.where(py, (ov_y + 1e-5) * sy * share, 0.0), axis=1)
                / np.maximum(cnty ** 0.75, 1.0),
                0.0,
            )
            * mov_f
        )

    # Phase B2: Sparse ISCG on residual overlaps (with Python lists & inactive-edge pruning)
    x = cx - hw
    y = cy - hh
    x_order = np.lexsort((np.arange(n), cx))
    y_order = np.lexsort((np.arange(n), cy))
    x_rank = np.empty(n, dtype=np.int64)
    y_rank = np.empty(n, dtype=np.int64)
    x_rank[x_order] = np.arange(n)
    y_rank[y_order] = np.arange(n)

    iu, ju = np.triu_indices(n, k=1)
    xl = x.tolist()
    yl = y.tolist()
    wl = w.tolist()
    hl = h.tolist()
    prepl = is_preplaced.tolist()

    h_edges: Set[Tuple[int, int]] = set()
    v_edges: Set[Tuple[int, int]] = set()
    flipped_pairs: Set[Tuple[int, int]] = set()

    for _outer in range(15):
        if h_edges:
            h_edges = {
                (u, v)
                for (u, v) in h_edges
                if min(yl[u] + hl[u], yl[v] + hl[v]) - max(yl[u], yl[v]) > 1e-6
            }
        if v_edges:
            v_edges = {
                (u, v)
                for (u, v) in v_edges
                if min(xl[u] + wl[u], xl[v] + wl[v]) - max(xl[u], xl[v]) > 1e-6
            }

        xa = np.asarray(xl, dtype=np.float64)
        ya = np.asarray(yl, dtype=np.float64)
        ov_x = np.minimum(xa[iu] + w[iu], xa[ju] + w[ju]) - np.maximum(xa[iu], xa[ju])
        ov_y = np.minimum(ya[iu] + h[iu], ya[ju] + h[ju]) - np.maximum(ya[iu], ya[ju])
        ov_mask = (ov_x > 1e-6) & (ov_y > 1e-6)
        if not np.any(ov_mask):
            break

        for p_k in np.flatnonzero(ov_mask):
            i = int(iu[p_k])
            j = int(ju[p_k])
            if prepl[i] and prepl[j]:
                continue
            uh, vh = (i, j) if x_rank[i] < x_rank[j] else (j, i)
            uv, vv = (i, j) if y_rank[i] < y_rank[j] else (j, i)
            pair_key = (i, j)

            if (uh, vh) in h_edges:
                if pair_key not in flipped_pairs:
                    h_edges.remove((uh, vh))
                    v_edges.add((uv, vv))
                    flipped_pairs.add(pair_key)
            elif (uv, vv) in v_edges:
                if pair_key not in flipped_pairs:
                    v_edges.remove((uv, vv))
                    h_edges.add((uh, vh))
                    flipped_pairs.add(pair_key)
            else:
                if ov_x[p_k] <= ov_y[p_k]:
                    h_edges.add((uh, vh))
                else:
                    v_edges.add((uv, vv))

        h_sorted = sorted(h_edges, key=lambda e: (int(x_rank[e[0]]), int(x_rank[e[1]])))
        v_sorted = sorted(v_edges, key=lambda e: (int(y_rank[e[0]]), int(y_rank[e[1]])))

        for sweep in range(30):
            max_def = 0.0
            h_iter = h_sorted if (sweep & 1) == 0 else reversed(h_sorted)
            for u, v in h_iter:
                deficit = (xl[u] + wl[u] + 1e-5) - xl[v]
                if deficit > 0.0:
                    if deficit > max_def:
                        max_def = deficit
                    pu, pv = prepl[u], prepl[v]
                    if not pu and not pv:
                        half = 0.5 * deficit
                        xl[u] -= half
                        xl[v] += half
                    elif pu and not pv:
                        xl[v] += deficit
                    elif not pu and pv:
                        xl[u] -= deficit

            v_iter = v_sorted if (sweep & 1) == 0 else reversed(v_sorted)
            for u, v in v_iter:
                deficit = (yl[u] + hl[u] + 1e-5) - yl[v]
                if deficit > 0.0:
                    if deficit > max_def:
                        max_def = deficit
                    pu, pv = prepl[u], prepl[v]
                    if not pu and not pv:
                        half = 0.5 * deficit
                        yl[u] -= half
                        yl[v] += half
                    elif pu and not pv:
                        yl[v] += deficit
                    elif not pu and pv:
                        yl[u] -= deficit

            if max_def <= 1e-7:
                break

    pos[:, 0] = xl
    pos[:, 1] = yl


def _reinsert_overlapping_blocks(
    pos: np.ndarray,
    orig_cx: np.ndarray,
    orig_cy: np.ndarray,
    is_preplaced: np.ndarray,
    clust_col: np.ndarray,
    b_i: np.ndarray,
    b_j: np.ndarray,
    b_w: np.ndarray,
    p_b: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    p_w: np.ndarray,
) -> None:
    """Stage C: Remove only residual overlapping movable blocks and re-insert onto valid candidates."""
    n = pos.shape[0]
    if n <= 1:
        return

    x = pos[:, 0]
    y = pos[:, 1]
    w = pos[:, 2]
    h = pos[:, 3]

    b2b_nbrs: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, wt in zip(b_i.tolist(), b_j.tolist(), b_w.tolist()):
        if u != v:
            b2b_nbrs[u].append((v, wt))
            b2b_nbrs[v].append((u, wt))

    p2b_nbrs: List[List[Tuple[float, float, float]]] = [[] for _ in range(n)]
    for blk, xpin, ypin, wt in zip(p_b.tolist(), px.tolist(), py.tolist(), p_w.tolist()):
        p2b_nbrs[blk].append((xpin, ypin, wt))

    active = np.ones(n, dtype=bool)
    iu, ju = np.triu_indices(n, k=1)

    while True:
        ov_x = np.minimum(x[iu] + w[iu], x[ju] + w[ju]) - np.maximum(x[iu], x[ju])
        ov_y = np.minimum(y[iu] + h[iu], y[ju] + h[ju]) - np.maximum(y[iu], y[ju])
        ov_pairs = active[iu] & active[ju] & (ov_x > 1e-7) & (ov_y > 1e-7)
        if not np.any(ov_pairs):
            break

        counts = np.zeros(n, dtype=np.int64)
        p_idx = np.flatnonzero(ov_pairs)
        np.add.at(counts, iu[p_idx], 1)
        np.add.at(counts, ju[p_idx], 1)
        counts[is_preplaced] = -1

        worst = int(np.argmax(counts))
        if counts[worst] <= 0:
            break
        active[worst] = False

    removed = np.flatnonzero(~active)
    if removed.size == 0:
        return

    scores_order = np.array(
        [w[idx] * h[idx] * (1.0 + 0.1 * len(b2b_nbrs[idx])) for idx in removed]
    )
    removed = removed[np.argsort(-scores_order)]

    for idx in removed:
        wi, hi = float(w[idx]), float(h[idx])
        xi_orig = float(orig_cx[idx] - 0.5 * wi)
        yi_orig = float(orig_cy[idx] - 0.5 * hi)

        placed_idx = np.flatnonzero(active)
        if placed_idx.size == 0:
            pos[idx, 0] = xi_orig
            pos[idx, 1] = yi_orig
            active[idx] = True
            continue

        ox = pos[placed_idx, 0]
        oy = pos[placed_idx, 1]
        ow = pos[placed_idx, 2]
        oh = pos[placed_idx, 3]

        bb_xmin = float(np.min(ox))
        bb_ymin = float(np.min(oy))
        bb_xmax = float(np.max(ox + ow))
        bb_ymax = float(np.max(oy + oh))

        cand_x = np.unique(
            np.concatenate(
                [
                    np.array([xi_orig, bb_xmin, bb_xmax - wi, bb_xmax, bb_xmin - wi]),
                    ox - wi,
                    ox,
                    ox + ow - wi,
                    ox + ow,
                ]
            )
        )
        cand_y = np.unique(
            np.concatenate(
                [
                    np.array([yi_orig, bb_ymin, bb_ymax - hi, bb_ymax, bb_ymin - hi]),
                    oy - hi,
                    oy,
                    oy + oh - hi,
                    oy + oh,
                ]
            )
        )

        if cand_x.size > 60:
            cand_x = cand_x[np.argsort(np.abs(cand_x - xi_orig))[:60]]
        if cand_y.size > 60:
            cand_y = cand_y[np.argsort(np.abs(cand_y - yi_orig))[:60]]

        gx, gy = np.meshgrid(cand_x, cand_y, indexing="ij")
        cx_flat = gx.ravel()
        cy_flat = gy.ravel()

        ring_x = np.array([bb_xmax + 1e-4, bb_xmin - wi - 1e-4, xi_orig, xi_orig])
        ring_y = np.array([yi_orig, yi_orig, bb_ymax + 1e-4, bb_ymin - hi - 1e-4])
        cx_flat = np.concatenate([cx_flat, ring_x])
        cy_flat = np.concatenate([cy_flat, ring_y])

        ov_x_mat = np.minimum(cx_flat[:, None] + wi, (ox + ow)[None, :]) - np.maximum(
            cx_flat[:, None], ox[None, :]
        )
        ov_y_mat = np.minimum(cy_flat[:, None] + hi, (oy + oh)[None, :]) - np.maximum(
            cy_flat[:, None], oy[None, :]
        )
        has_ov = np.any((ov_x_mat > 1e-7) & (ov_y_mat > 1e-7), axis=1)
        valid_mask = ~has_ov

        if not np.any(valid_mask):
            best_x = bb_xmax + 1e-3
            best_y = yi_orig
        else:
            vx = cx_flat[valid_mask]
            vy = cy_flat[valid_mask]
            vcx = vx + 0.5 * wi
            vcy = vy + 0.5 * hi

            scale = max(math.sqrt(max(wi * hi, 1.0)), 1.0)
            score = ((vcx - orig_cx[idx]) ** 2 + (vcy - orig_cy[idx]) ** 2) / (scale * scale)

            wl_cost = np.zeros_like(vx)
            for nbr, wt in b2b_nbrs[idx]:
                if active[nbr]:
                    ncx = pos[nbr, 0] + 0.5 * pos[nbr, 2]
                    ncy = pos[nbr, 1] + 0.5 * pos[nbr, 3]
                    wl_cost += wt * (np.abs(vcx - ncx) + np.abs(vcy - ncy))
            for xpin, ypin, wt in p2b_nbrs[idx]:
                wl_cost += wt * (np.abs(vcx - xpin) + np.abs(vcy - ypin))
            score += 0.1 * wl_cost / scale

            cid = clust_col[idx]
            if cid > 0:
                peers = placed_idx[clust_col[placed_idx] == cid]
                if peers.size > 0:
                    pcx = np.mean(pos[peers, 0] + 0.5 * pos[peers, 2])
                    pcy = np.mean(pos[peers, 1] + 0.5 * pos[peers, 3])
                    score += 0.5 * (np.abs(vcx - pcx) + np.abs(vcy - pcy)) / scale

            new_xmin = np.minimum(bb_xmin, vx)
            new_ymin = np.minimum(bb_ymin, vy)
            new_xmax = np.maximum(bb_xmax, vx + wi)
            new_ymax = np.maximum(bb_ymax, vy + hi)
            new_bb = (new_xmax - new_xmin) * (new_ymax - new_ymin)
            old_bb = max((bb_xmax - bb_xmin) * (bb_ymax - bb_ymin), 1e-6)
            score += 2.0 * (new_bb - old_bb) / old_bb

            best_k = int(np.argmin(score))
            best_x = float(vx[best_k])
            best_y = float(vy[best_k])

        pos[idx, 0] = best_x
        pos[idx, 1] = best_y
        active[idx] = True


def _inward_topological_compaction(
    pos: np.ndarray,
    ev: _PreparedEvaluator,
    is_preplaced: np.ndarray,
) -> None:
    """Fast inward topological compaction along X then Y, keeping strictly lower unclamped cost."""
    n = pos.shape[0]
    if n <= 1:
        return

    before_eval = ev.eval(pos, check_ov=False, check_dims=False)
    pos_before = pos.copy()

    cx_all = pos[:, 0] + 0.5 * pos[:, 2]
    cy_all = pos[:, 1] + 0.5 * pos[:, 3]
    cent_x = float(np.mean(cx_all))
    cent_y = float(np.mean(cy_all))

    # X inward pass (inner-to-outer)
    order_x = np.argsort(np.abs(cx_all - cent_x))
    for idx in order_x:
        if is_preplaced[idx]:
            continue
        xi, yi, wi, hi = pos[idx]
        tx = cent_x - 0.5 * wi
        if abs(tx - xi) <= 1e-5:
            continue
        other = np.ones(n, dtype=bool)
        other[idx] = False
        ox, oy, ow, oh = pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3]
        y_overlap = (np.minimum(yi + hi, oy + oh) - np.maximum(yi, oy)) > 1e-7
        if tx < xi:
            blockers = y_overlap & (ox + ow <= xi + 1e-7)
            stop_x = float(np.max(ox[blockers] + ow[blockers])) if np.any(blockers) else tx
            nx = max(tx, stop_x)
        else:
            blockers = y_overlap & (ox >= xi + wi - 1e-7)
            stop_x = float(np.min(ox[blockers]) - wi) if np.any(blockers) else tx
            nx = min(tx, stop_x)
        if not _block_overlaps_any(nx, yi, wi, hi, ox, oy, ow, oh, tol=1e-7):
            pos[idx, 0] = nx

    # Y inward pass (inner-to-outer)
    order_y = np.argsort(np.abs(cy_all - cent_y))
    for idx in order_y:
        if is_preplaced[idx]:
            continue
        xi, yi, wi, hi = pos[idx]
        ty = cent_y - 0.5 * hi
        if abs(ty - yi) <= 1e-5:
            continue
        other = np.ones(n, dtype=bool)
        other[idx] = False
        ox, oy, ow, oh = pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3]
        x_overlap = (np.minimum(xi + wi, ox + ow) - np.maximum(xi, ox)) > 1e-7
        if ty < yi:
            blockers = x_overlap & (oy + oh <= yi + 1e-7)
            stop_y = float(np.max(oy[blockers] + oh[blockers])) if np.any(blockers) else ty
            ny = max(ty, stop_y)
        else:
            blockers = x_overlap & (oy >= yi + hi - 1e-7)
            stop_y = float(np.min(oy[blockers]) - hi) if np.any(blockers) else ty
            ny = min(ty, stop_y)
        if not _block_overlaps_any(xi, ny, wi, hi, ox, oy, ow, oh, tol=1e-7):
            pos[idx, 1] = ny

    after_eval = ev.eval(pos, check_ov=True, check_dims=False)
    if after_eval["overlap_count"] != 0 or after_eval["raw_cost"] >= before_eval["raw_cost"]:
        pos[:] = pos_before


def _slide_inward_axis(
    pos: np.ndarray,
    idx: int,
    target_cx: float,
    target_cy: float,
    axis: int,
) -> float:
    """Return max inward non-overlapping coordinate along ``axis`` (0=X, 1=Y) toward target."""
    n = pos.shape[0]
    xi, yi, wi, hi = pos[idx]
    other = np.ones(n, dtype=bool)
    other[idx] = False
    ox, oy, ow, oh = pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3]

    if axis == 0:
        tx = target_cx - 0.5 * wi
        y_overlap = (np.minimum(yi + hi, oy + oh) - np.maximum(yi, oy)) > 1e-7
        if tx < xi:
            blockers = y_overlap & (ox + ow <= xi + 1e-7)
            stop_x = float(np.max(ox[blockers] + ow[blockers])) if np.any(blockers) else tx
            return max(tx, stop_x)
        blockers = y_overlap & (ox >= xi + wi - 1e-7)
        stop_x = float(np.min(ox[blockers]) - wi) if np.any(blockers) else tx
        return min(tx, stop_x)

    ty = target_cy - 0.5 * hi
    x_overlap = (np.minimum(xi + wi, ox + ow) - np.maximum(xi, ox)) > 1e-7
    if ty < yi:
        blockers = x_overlap & (oy + oh <= yi + 1e-7)
        stop_y = float(np.max(oy[blockers] + oh[blockers])) if np.any(blockers) else ty
        return max(ty, stop_y)
    blockers = x_overlap & (oy >= yi + hi - 1e-7)
    stop_y = float(np.min(oy[blockers]) - hi) if np.any(blockers) else ty
    return min(ty, stop_y)


def _stage_d_refine(
    pos: np.ndarray,
    ev: _PreparedEvaluator,
    con_n: np.ndarray,
    is_preplaced: np.ndarray,
    preserve_bbox: bool = False,
) -> None:
    """Stage D: Cluster abutment snap, outer-bbox + inward compaction, and boundary flush snap."""
    n = pos.shape[0]
    if n <= 1:
        return

    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)
    cur_eval = ev.eval(pos, check_ov=False, check_dims=False)
    cur_raw = cur_eval["raw_cost"]
    bb0_xmin = float(np.min(pos[:, 0]))
    bb0_ymin = float(np.min(pos[:, 1]))
    bb0_xmax = float(np.max(pos[:, 0] + pos[:, 2]))
    bb0_ymax = float(np.max(pos[:, 1] + pos[:, 3]))

    def _try_move(idx: int, nx: float, ny: float, require_strict: bool = False) -> bool:
        nonlocal cur_raw, cur_eval
        if is_preplaced[idx]:
            return False
        if abs(nx - pos[idx, 0]) <= 1e-9 and abs(ny - pos[idx, 1]) <= 1e-9:
            return False
        other = np.ones(n, dtype=bool)
        other[idx] = False
        if _block_overlaps_any(
            nx, ny, pos[idx, 2], pos[idx, 3],
            pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7,
        ):
            return False
        old_x, old_y = pos[idx, 0], pos[idx, 1]
        pos[idx, 0] = nx
        pos[idx, 1] = ny
        new_eval = ev.eval(pos, check_ov=False, check_dims=False)
        better = (new_eval["raw_cost"] < cur_raw - 1e-12) if require_strict else (new_eval["raw_cost"] <= cur_raw + 1e-12)
        if better:
            cur_raw = new_eval["raw_cost"]
            cur_eval = new_eval
            return True
        pos[idx, 0] = old_x
        pos[idx, 1] = old_y
        return False

    # D.1: Cluster abutment snap
    bound_u_col = bound_col
    n_clust = int(np.max(clust_col)) if clust_col.size > 0 else 0
    for g in range(1, n_clust + 1):
        grp_idx = np.flatnonzero(clust_col == g)
        if grp_idx.size <= 1:
            continue
        for _ in range(2):
            comps = _count_group_components(pos[:, 0], pos[:, 1], pos[:, 2], pos[:, 3], grp_idx)
            if len(comps) <= 1:
                break
            comps.sort(key=len, reverse=True)
            anchor_set = comps[0]
            moved_any = False
            for comp in comps[1:]:
                for u in comp:
                    if is_preplaced[u]:
                        continue
                    wu, hu = pos[u, 2], pos[u, 3]
                    xu, yu = pos[u, 0], pos[u, 1]
                    cu = int(bound_u_col[u])
                    pin_l = bool(preserve_bbox and (cu & 1) and abs(xu - bb0_xmin) < 1e-6)
                    pin_r = bool(preserve_bbox and (cu & 2) and abs(xu + wu - bb0_xmax) < 1e-6)
                    pin_t = bool(preserve_bbox and (cu & 4) and abs(yu + hu - bb0_ymax) < 1e-6)
                    pin_b = bool(preserve_bbox and (cu & 8) and abs(yu - bb0_ymin) < 1e-6)
                    peers = sorted(
                        anchor_set,
                        key=lambda v: abs((pos[v, 0] + 0.5 * pos[v, 2]) - (xu + 0.5 * wu))
                        + abs((pos[v, 1] + 0.5 * pos[v, 3]) - (yu + 0.5 * hu)),
                    )
                    snapped = False
                    for v in peers[:6]:
                        xv, yv, wv, hv = pos[v]
                        min_ey = min(1e-3, 0.25 * min(hu, hv))
                        min_ex = min(1e-3, 0.25 * min(wu, wv))
                        y_lo, y_hi = yv - hu + min_ey, yv + hv - min_ey
                        x_lo, x_hi = xv - wu + min_ex, xv + wv - min_ex
                        y_clamp = float(np.clip(yu, y_lo, y_hi)) if y_lo <= y_hi else yv
                        x_clamp = float(np.clip(xu, x_lo, x_hi)) if x_lo <= x_hi else xv
                        cands = [
                            (xv - wu, y_clamp),
                            (xv + wv, y_clamp),
                            (x_clamp, yv - hu),
                            (x_clamp, yv + hv),
                            (xv - wu, yv),
                            (xv + wv, yv),
                            (xv, yv - hu),
                            (xv, yv + hv),
                        ]
                        for cx_cand, cy_cand in cands:
                            if preserve_bbox and (
                                cx_cand < bb0_xmin - 1e-7
                                or cx_cand + wu > bb0_xmax + 1e-7
                                or cy_cand < bb0_ymin - 1e-7
                                or cy_cand + hu > bb0_ymax + 1e-7
                                or (pin_l and abs(cx_cand - bb0_xmin) >= 1e-6)
                                or (pin_r and abs(cx_cand + wu - bb0_xmax) >= 1e-6)
                                or (pin_t and abs(cy_cand + hu - bb0_ymax) >= 1e-6)
                                or (pin_b and abs(cy_cand - bb0_ymin) >= 1e-6)
                            ):
                                continue
                            if _try_move(u, cx_cand, cy_cand, require_strict=True):
                                anchor_set.append(u)
                                snapped = True
                                moved_any = True
                                break
                        if snapped:
                            break
            if not moved_any:
                break

    # D.2a: Pull non-boundary-constrained outer-bbox movable blocks inward to shrink area_gap
    cx_all = pos[:, 0] + 0.5 * pos[:, 2]
    cy_all = pos[:, 1] + 0.5 * pos[:, 3]
    med_x = float(np.median(cx_all))
    med_y = float(np.median(cy_all))

    for _ in range(2):
        x_min_bb = float(np.min(pos[:, 0]))
        y_min_bb = float(np.min(pos[:, 1]))
        x_max_bb = float(np.max(pos[:, 0] + pos[:, 2]))
        y_max_bb = float(np.max(pos[:, 1] + pos[:, 3]))
        on_l = (np.abs(pos[:, 0] - x_min_bb) < 1e-6) & ((bound_col & 1) == 0)
        on_r = (np.abs(pos[:, 0] + pos[:, 2] - x_max_bb) < 1e-6) & ((bound_col & 2) == 0)
        on_t = (np.abs(pos[:, 1] + pos[:, 3] - y_max_bb) < 1e-6) & ((bound_col & 4) == 0)
        on_b = (np.abs(pos[:, 1] - y_min_bb) < 1e-6) & ((bound_col & 8) == 0)
        outer_cands = np.flatnonzero((~is_preplaced) & (on_l | on_r | on_t | on_b))
        if outer_cands.size == 0:
            break
        shrunk = False
        for idx in outer_cands:
            if on_l[idx] or on_r[idx]:
                nx = _slide_inward_axis(pos, int(idx), med_x, med_y, axis=0)
                if _try_move(int(idx), nx, pos[idx, 1], require_strict=True):
                    shrunk = True
            if on_t[idx] or on_b[idx]:
                ny = _slide_inward_axis(pos, int(idx), med_x, med_y, axis=1)
                if _try_move(int(idx), pos[idx, 0], ny, require_strict=True):
                    shrunk = True
        if not shrunk:
            break

    # D.2b: One fast inward sweep
    dists = np.abs(pos[:, 0] + 0.5 * pos[:, 2] - med_x) + np.abs(pos[:, 1] + 0.5 * pos[:, 3] - med_y)
    for idx in np.argsort(-dists):
        if is_preplaced[idx]:
            continue
        nx = _slide_inward_axis(pos, int(idx), med_x, med_y, axis=0)
        if abs(nx - pos[idx, 0]) > 1e-4:
            _try_move(int(idx), nx, pos[idx, 1], require_strict=True)
        ny = _slide_inward_axis(pos, int(idx), med_x, med_y, axis=1)
        if abs(ny - pos[idx, 1]) > 1e-4:
            _try_move(int(idx), pos[idx, 0], ny, require_strict=True)

    # D.3: Boundary flush snap (skip already-satisfied blocks; cap slots ~20-30; overlap-check first)
    b_indices = np.flatnonzero(bound_col != 0)
    if b_indices.size > 0:
        eps = 1e-6
        for _ in range(2):
            changed = False
            x_min_bb = float(np.min(pos[:, 0]))
            y_min_bb = float(np.min(pos[:, 1]))
            x_max_bb = float(np.max(pos[:, 0] + pos[:, 2]))
            y_max_bb = float(np.max(pos[:, 1] + pos[:, 3]))

            for idx in b_indices:
                if is_preplaced[idx]:
                    continue
                code = int(bound_col[idx])
                xi, yi, wi, hi = pos[idx]

                # Skip immediately if all required edges are already satisfied
                ok_l = not (code & 1) or abs(xi - x_min_bb) < eps
                ok_r = not (code & 2) or abs(xi + wi - x_max_bb) < eps
                ok_t = not (code & 4) or abs(yi + hi - y_max_bb) < eps
                ok_b = not (code & 8) or abs(yi - y_min_bb) < eps
                if ok_l and ok_r and ok_t and ok_b:
                    continue

                other = np.ones(n, dtype=bool)
                other[idx] = False
                ox, oy = pos[other, 0], pos[other, 1]
                ow, oh = pos[other, 2], pos[other, 3]
                obb_xmin = float(np.min(ox))
                obb_ymin = float(np.min(oy))
                obb_xmax = float(np.max(ox + ow))
                obb_ymax = float(np.max(oy + oh))

                # Build <= 25 smart (cand_x, cand_y) pairs
                if (code & 1) and not (code & 2):
                    pin_xs = [obb_xmin]
                elif (code & 2) and not (code & 1):
                    pin_xs = [obb_xmax - wi]
                else:
                    pin_xs = [xi]

                if (code & 4) and not (code & 8):
                    pin_ys = [obb_ymax - hi]
                elif (code & 8) and not (code & 4):
                    pin_ys = [obb_ymin]
                else:
                    pin_ys = [yi]

                if not ((code & 1) or (code & 2)):
                    # Unconstrained X: current + nearest 16 neighbor-aligned slots + bbox corners
                    nbr_xs = np.concatenate([ox - wi, ox + ow])
                    if nbr_xs.size > 16:
                        nbr_xs = nbr_xs[np.argsort(np.abs(nbr_xs - xi))[:16]]
                    pin_xs.extend([obb_xmin, obb_xmax - wi])
                    pin_xs.extend(nbr_xs.tolist())
                elif not ((code & 4) or (code & 8)):
                    # Unconstrained Y: current + nearest 16 neighbor-aligned slots + bbox corners
                    nbr_ys = np.concatenate([oy - hi, oy + oh])
                    if nbr_ys.size > 16:
                        nbr_ys = nbr_ys[np.argsort(np.abs(nbr_ys - yi))[:16]]
                    pin_ys.extend([obb_ymin, obb_ymax - hi])
                    pin_ys.extend(nbr_ys.tolist())

                # Evaluate valid non-overlapping slots (overlap check BEFORE ev.eval)
                cand_pairs: List[Tuple[float, float]] = []
                for cx_c in pin_xs:
                    fx = float(cx_c)
                    if preserve_bbox and (fx < x_min_bb - 1e-9 or fx + wi > x_max_bb + 1e-9):
                        continue
                    for cy_c in pin_ys:
                        fy = float(cy_c)
                        if preserve_bbox and (fy < y_min_bb - 1e-9 or fy + hi > y_max_bb + 1e-9):
                            continue
                        if not _block_overlaps_any(fx, fy, wi, hi, ox, oy, ow, oh, tol=1e-7):
                            cand_pairs.append((fx, fy))
                        if len(cand_pairs) >= 28:
                            break
                    if len(cand_pairs) >= 28:
                        break

                best_pair = None
                best_pair_raw = cur_raw
                for cx_c, cy_c in cand_pairs:
                    pos[idx, 0] = cx_c
                    pos[idx, 1] = cy_c
                    ev_cand = ev.eval(pos, check_ov=False, check_dims=False)
                    if ev_cand["raw_cost"] < best_pair_raw - 1e-12:
                        best_pair_raw = ev_cand["raw_cost"]
                        best_pair = (cx_c, cy_c)

                if best_pair is not None:
                    pos[idx, 0], pos[idx, 1] = best_pair
                    cur_raw = best_pair_raw
                    cur_eval = ev.eval(pos, check_ov=False, check_dims=False)
                    x_min_bb = float(np.min(pos[:, 0]))
                    y_min_bb = float(np.min(pos[:, 1]))
                    x_max_bb = float(np.max(pos[:, 0] + pos[:, 2]))
                    y_max_bb = float(np.max(pos[:, 1] + pos[:, 3]))
                    changed = True
                else:
                    pos[idx, 0] = xi
                    pos[idx, 1] = yi
            if not changed:
                break


def _extract_mib_free_groups(
    pos: np.ndarray,
    area_arr: np.ndarray,
    mib_col: np.ndarray,
    is_fixed_shape: np.ndarray,
) -> List[Tuple[np.ndarray, float]]:
    """Identify pure-soft MIB groups whose members share uniform area within 1%."""
    mib_free_groups: List[Tuple[np.ndarray, float]] = []
    n_mib = int(np.max(mib_col)) if mib_col.size > 0 else 0
    for g in range(1, n_mib + 1):
        grp_idx = np.flatnonzero(mib_col == g)
        if grp_idx.size < 2 or np.any(is_fixed_shape[grp_idx]):
            continue
        a_grp = area_arr[grp_idx]
        if np.all(a_grp > 0):
            mean_a = float(np.mean(a_grp))
            if np.all(np.abs(mean_a - a_grp) / a_grp <= AREA_TOLERANCE):
                mib_free_groups.append((grp_idx, mean_a))
    return mib_free_groups


def _filter_non_overlapping(
    cand_x: np.ndarray,
    cand_y: np.ndarray,
    wi: float,
    hi: float,
    ox: np.ndarray,
    oy: np.ndarray,
    ow: np.ndarray,
    oh: np.ndarray,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized filter returning only `(cand_x, cand_y)` pairs with zero overlap against `o*`."""
    if cand_x.size == 0:
        return cand_x, cand_y
    if ox.size == 0:
        return cand_x, cand_y
    ovx = np.minimum(cand_x[:, None] + wi, (ox + ow)[None, :]) - np.maximum(
        cand_x[:, None], ox[None, :]
    )
    ovy = np.minimum(cand_y[:, None] + hi, (oy + oh)[None, :]) - np.maximum(
        cand_y[:, None], oy[None, :]
    )
    valid = ~np.any((ovx > tol) & (ovy > tol), axis=1)
    return cand_x[valid], cand_y[valid]


def _find_swap_partner_slot(
    vw: float,
    vh: float,
    ux: float,
    uy: float,
    uw: float,
    uh: float,
    ox: np.ndarray,
    oy: np.ndarray,
    ow: np.ndarray,
    oh: np.ndarray,
    tol: float = 1e-7,
) -> Optional[Tuple[float, float]]:
    """Find a non-overlapping placement for block `v (vw, vh)` near `u`'s vacated slot."""
    ucx = ux + 0.5 * uw
    ucy = uy + 0.5 * uh
    cxs = [
        ucx - 0.5 * vw,
        ux,
        ux + uw - vw,
        ux,
        ux + uw - vw,
    ]
    cys = [
        ucy - 0.5 * vh,
        uy,
        uy + uh - vh,
        uy + uh - vh,
        uy,
    ]

    if ox.size > 0:
        dists = np.abs((ox + 0.5 * ow) - ucx) + np.abs((oy + 0.5 * oh) - ucy)
        k_nbr = min(4, ox.size)
        nbr_idx = np.argpartition(dists, k_nbr - 1)[:k_nbr] if ox.size > k_nbr else np.arange(ox.size)
        for ni in nbr_idx:
            nx_o, ny_o, nw_o, nh_o = float(ox[ni]), float(oy[ni]), float(ow[ni]), float(oh[ni])
            cxs.extend([nx_o + nw_o, nx_o - vw, nx_o, nx_o])
            cys.extend([uy, uy, ny_o + nh_o, ny_o - vh])

    cx_arr = np.asarray(cxs, dtype=np.float64)
    cy_arr = np.asarray(cys, dtype=np.float64)
    vx, vy = _filter_non_overlapping(cx_arr, cy_arr, vw, vh, ox, oy, ow, oh, tol=tol)
    if vx.size == 0:
        return None
    d = np.abs(vx + 0.5 * vw - ucx) + np.abs(vy + 0.5 * vh - ucy)
    best = int(np.argmin(d))
    return float(vx[best]), float(vy[best])


def _stage_e_sa(
    pos: np.ndarray,
    ev: _PreparedEvaluator,
    area_arr: np.ndarray,
    con_n: np.ndarray,
    is_preplaced: np.ndarray,
    is_fixed_shape: np.ndarray,
    mib_free_groups: List[Tuple[np.ndarray, float]],
    mib_col: np.ndarray,
    sa_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stage E: Targeted repair + local SA refinement on unclamped proxy preserving feasibility.

    Combines:
      1. Targeted Cluster Repair (zero-gap positive-edge-touch pockets + 1-swap with touching block)
      2. Targeted Boundary Repair (edge-block 1-swap + outer-bbox outlier slide/relocate + flush snap)
      3. Targeted BBox-Shrink (relocate outer-edge outliers into tight interior pockets, optional 90-deg flip)
      4. Smart local pocket shift, size-matched swap, and soft/MIB aspect-ratio tweak.
    """
    n = pos.shape[0]
    movable = np.flatnonzero(~is_preplaced)
    if sa_steps <= 0 or n == 0 or movable.size == 0:
        return pos

    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)
    soft_movable = np.flatnonzero((~is_preplaced) & (~is_fixed_shape) & (mib_col == 0))
    has_clusters = len(ev.clust_groups) > 0
    has_boundaries = ev.bound_indices.size > 0

    # Precompute b2b/p2b adjacency for fast wirelength-guided shifts
    b2b_nbrs: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, wt in zip(ev.b_i.tolist(), ev.b_j.tolist(), ev.b_w.tolist()):
        if u != v:
            b2b_nbrs[u].append((v, wt))
            b2b_nbrs[v].append((u, wt))
    p2b_nbrs: List[List[Tuple[float, float, float]]] = [[] for _ in range(n)]
    for blk, xpin, ypin, wt in zip(ev.p_b.tolist(), ev.px.tolist(), ev.py.tolist(), ev.p_w.tolist()):
        p2b_nbrs[blk].append((xpin, ypin, wt))

    cur_eval = ev.eval(pos, check_ov=False, check_dims=False)
    cur_raw = cur_eval["raw_cost"]
    best_pos = pos.copy()
    best_raw = cur_raw

    t_start = 0.03
    t_end = 1e-4

    def _accept_or_revert(new_eval: Dict[str, float], temp: float) -> bool:
        nonlocal cur_raw, cur_eval, best_raw, best_pos
        delta = new_eval["raw_cost"] - cur_raw
        if delta <= 0.0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
            cur_raw = new_eval["raw_cost"]
            cur_eval = new_eval
            if cur_raw < best_raw:
                best_raw = cur_raw
                best_pos = pos.copy()
            return True
        return False

    def _try_cluster_repair(temp: float) -> bool:
        # Find disconnected clusters
        disconn: List[Tuple[np.ndarray, List[List[int]]]] = []
        for grp_idx in ev.clust_groups:
            comps = _count_group_components(pos[:, 0], pos[:, 1], pos[:, 2], pos[:, 3], grp_idx)
            if len(comps) > 1:
                disconn.append((grp_idx, comps))
        if not disconn:
            return False

        _, comps = disconn[int(rng.integers(0, len(disconn)))]
        comps.sort(key=len, reverse=True)
        anchor = comps[0]
        mov_sat = [u for comp in comps[1:] for u in comp if not is_preplaced[u]]
        if not mov_sat:
            return False

        u = mov_sat[int(rng.integers(0, len(mov_sat)))]
        ux, uy, wu, hu = float(pos[u, 0]), float(pos[u, 1]), float(pos[u, 2]), float(pos[u, 3])
        cid_u = int(clust_col[u])

        other_u = np.ones(n, dtype=bool)
        other_u[u] = False
        ox, oy, ow, oh = pos[other_u, 0], pos[other_u, 1], pos[other_u, 2], pos[other_u, 3]

        # (a) Exact zero-gap positive-edge-touch pockets around anchor component
        anchor_sorted = sorted(
            anchor,
            key=lambda a: abs((pos[a, 0] + 0.5 * pos[a, 2]) - (ux + 0.5 * wu))
            + abs((pos[a, 1] + 0.5 * pos[a, 3]) - (uy + 0.5 * hu)),
        )
        picked_anchors = anchor_sorted[:4]
        if len(anchor_sorted) > 4:
            extra = anchor_sorted[4:]
            picked_anchors.append(extra[int(rng.integers(0, len(extra)))])

        cxs: List[float] = []
        cys: List[float] = []
        for a in picked_anchors:
            xa, ya, wa, ha = float(pos[a, 0]), float(pos[a, 1]), float(pos[a, 2]), float(pos[a, 3])
            min_ey = min(1e-2, 0.25 * min(hu, ha))
            min_ex = min(1e-2, 0.25 * min(wu, wa))
            y_lo, y_hi = ya - hu + min_ey, ya + ha - min_ey
            x_lo, x_hi = xa - wu + min_ex, xa + wa - min_ex
            y_cl = float(np.clip(uy, y_lo, y_hi)) if y_lo <= y_hi else ya
            x_cl = float(np.clip(ux, x_lo, x_hi)) if x_lo <= x_hi else xa
            # Flush-aligned abutments first so ties never pick 0.01-overhangs
            cxs.extend([xa - wu, xa - wu, xa - wu, xa + wa, xa + wa, xa + wa,
                        xa, xa + wa - wu, x_cl, xa, xa + wa - wu, x_cl])
            cys.extend([ya, ya + ha - hu, y_cl, ya, ya + ha - hu, y_cl,
                        ya - hu, ya - hu, ya - hu, ya + ha, ya + ha, ya + ha])

        vx, vy = _filter_non_overlapping(
            np.asarray(cxs, dtype=np.float64), np.asarray(cys, dtype=np.float64),
            wu, hu, ox, oy, ow, oh, tol=1e-7,
        )
        if vx.size > 0:
            # Evaluate up to 6 best pockets balancing bbox compactness and proximity
            obb_xmin = float(np.min(ox))
            obb_ymin = float(np.min(oy))
            obb_xmax = float(np.max(ox + ow))
            obb_ymax = float(np.max(oy + oh))
            n_bb = (np.maximum(obb_xmax, vx + wu) - np.minimum(obb_xmin, vx)) * (
                np.maximum(obb_ymax, vy + hu) - np.minimum(obb_ymin, vy)
            )
            bb_norm = n_bb / max(cur_eval["bbox_area"], 1e-6)
            sc_p = max(math.sqrt(max(cur_eval["bbox_area"], 1.0)), 1.0)
            d_p = (np.abs(vx - ux) + np.abs(vy - uy)) / sc_p
            order = np.argsort(bb_norm + 0.25 * d_p)[:6]
            best_c = None
            best_ev_c = None
            for k_i in order:
                pos[u, 0] = float(vx[k_i])
                pos[u, 1] = float(vy[k_i])
                ev_c = ev.eval(pos, check_ov=False, check_dims=False)
                if best_ev_c is None or ev_c["raw_cost"] < best_ev_c["raw_cost"]:
                    best_ev_c = ev_c
                    best_c = (float(vx[k_i]), float(vy[k_i]))
            if best_c is not None and best_ev_c is not None:
                pos[u, 0], pos[u, 1] = best_c
                if _accept_or_revert(best_ev_c, temp):
                    return True
            pos[u, 0], pos[u, 1] = ux, uy

        # (b) 1-Swap with a movable non-cluster block v touching the anchor component
        ax = pos[anchor, 0]
        ay = pos[anchor, 1]
        aw = pos[anchor, 2]
        ah = pos[anchor, 3]
        non_clust = np.flatnonzero((~is_preplaced) & (clust_col != cid_u))
        if non_clust.size == 0:
            return False

        ncx = pos[non_clust, 0]
        ncy = pos[non_clust, 1]
        ncw = pos[non_clust, 2]
        nch = pos[non_clust, 3]
        dxm = np.maximum(ncx[:, None], ax[None, :]) - np.minimum((ncx + ncw)[:, None], (ax + aw)[None, :])
        dym = np.maximum(ncy[:, None], ay[None, :]) - np.minimum((ncy + nch)[:, None], (ay + ah)[None, :])
        gap_m = np.maximum(0.0, dxm) + np.maximum(0.0, dym)
        min_gap = np.min(gap_m, axis=1)
        scale_t = max(math.sqrt(max(cur_eval["bbox_area"], 1.0) / max(n, 1)), 1e-2) * 0.25
        touch_mask = min_gap <= scale_t
        if not np.any(touch_mask):
            return False

        cand_vs = non_clust[touch_mask]
        cand_gaps = min_gap[touch_mask]
        size_diff = np.abs(pos[cand_vs, 2] - wu) + np.abs(pos[cand_vs, 3] - hu)
        v_order = np.argsort(size_diff + 2.0 * cand_gaps)[:4]
        anchor_best_idx = np.argmin(gap_m[touch_mask], axis=1)

        old_u = pos[u].copy()
        for vo in v_order:
            v = int(cand_vs[vo])
            old_v = pos[v].copy()
            xv, yv, wv, hv = float(old_v[0]), float(old_v[1]), float(old_v[2]), float(old_v[3])
            a_idx = anchor[int(anchor_best_idx[vo])]
            xa, ya, wa, ha = float(pos[a_idx, 0]), float(pos[a_idx, 1]), float(pos[a_idx, 2]), float(pos[a_idx, 3])

            other_uv = np.ones(n, dtype=bool)
            other_uv[u] = False
            other_uv[v] = False
            ox_uv, oy_uv = pos[other_uv, 0], pos[other_uv, 1]
            ow_uv, oh_uv = pos[other_uv, 2], pos[other_uv, 3]

            # Candidate placements for u at v's vacated spot, including flush against anchor a
            min_ey = min(1e-2, 0.25 * min(hu, ha))
            min_ex = min(1e-2, 0.25 * min(wu, wa))
            y_cl = float(np.clip(yv, ya - hu + min_ey, ya + ha - min_ey)) if (ya - hu + min_ey <= ya + ha - min_ey) else ya
            x_cl = float(np.clip(xv, xa - wu + min_ex, xa + wa - min_ex)) if (xa - wu + min_ex <= xa + wa - min_ex) else xa
            u_cxs = np.array([
                xv, xv + wv - wu, xv + 0.5 * (wv - wu),
                xa - wu, xa + wa, x_cl, x_cl,
            ], dtype=np.float64)
            u_cys = np.array([
                yv, yv + hv - hu, yv + 0.5 * (hv - hu),
                y_cl, y_cl, ya - hu, ya + ha,
            ], dtype=np.float64)
            uvx, uvy = _filter_non_overlapping(u_cxs, u_cys, wu, hu, ox_uv, oy_uv, ow_uv, oh_uv, tol=1e-7)
            if uvx.size == 0:
                continue

            # Prefer candidate that actually touches anchor a
            dx_a = np.maximum(uvx, xa) - np.minimum(uvx + wu, xa + wa)
            dy_a = np.maximum(uvy, ya) - np.minimum(uvy + hu, ya + ha)
            touches_a = ((dx_a <= 1e-9) & (dy_a < -1e-6)) | ((dy_a <= 1e-9) & (dx_a < -1e-6))
            d_v = np.abs(uvx - xv) + np.abs(uvy - yv) - np.where(touches_a, 1e6, 0.0)
            best_uk = int(np.argmin(d_v))
            pos[u, 0] = float(uvx[best_uk])
            pos[u, 1] = float(uvy[best_uk])

            # Place v near u's vacated slot checking against all blocks except v (including new u)
            other_v = np.ones(n, dtype=bool)
            other_v[v] = False
            v_slot = _find_swap_partner_slot(
                wv, hv, ux, uy, wu, hu,
                pos[other_v, 0], pos[other_v, 1], pos[other_v, 2], pos[other_v, 3], tol=1e-7,
            )
            if v_slot is None:
                pos[u] = old_u
                continue

            pos[v, 0], pos[v, 1] = v_slot
            ev_s = ev.eval(pos, check_ov=False, check_dims=False)
            if _accept_or_revert(ev_s, temp):
                return True
            pos[u] = old_u
            pos[v] = old_v

        return False

    def _try_boundary_repair(temp: float) -> bool:
        eps = 1e-6
        x_min_bb = float(np.min(pos[:, 0]))
        y_min_bb = float(np.min(pos[:, 1]))
        x_max_bb = float(np.max(pos[:, 0] + pos[:, 2]))
        y_max_bb = float(np.max(pos[:, 1] + pos[:, 3]))

        unsat: List[int] = []
        for idx, code in zip(ev.bound_indices, ev.bound_codes):
            if is_preplaced[idx]:
                continue
            c = int(code)
            xi, yi, wi, hi = pos[idx]
            if (
                ((c & 1) and abs(xi - x_min_bb) >= eps)
                or ((c & 2) and abs(xi + wi - x_max_bb) >= eps)
                or ((c & 4) and abs(yi + hi - y_max_bb) >= eps)
                or ((c & 8) and abs(yi - y_min_bb) >= eps)
            ):
                unsat.append(int(idx))
        if not unsat:
            return False

        u = unsat[int(rng.integers(0, len(unsat)))]
        code = int(bound_col[u])
        ux, uy, wu, hu = float(pos[u, 0]), float(pos[u, 1]), float(pos[u, 2]), float(pos[u, 3])

        # (a) Swap u with a movable non-boundary block v currently sitting on u's required bbox edge
        req_mask = np.zeros(n, dtype=bool)
        if (code & 1) and abs(ux - x_min_bb) >= eps:
            req_mask |= (np.abs(pos[:, 0] - x_min_bb) < 1e-5) & ((bound_col & 1) == 0)
        if (code & 2) and abs(ux + wu - x_max_bb) >= eps:
            req_mask |= (np.abs(pos[:, 0] + pos[:, 2] - x_max_bb) < 1e-5) & ((bound_col & 2) == 0)
        if (code & 4) and abs(uy + hu - y_max_bb) >= eps:
            req_mask |= (np.abs(pos[:, 1] + pos[:, 3] - y_max_bb) < 1e-5) & ((bound_col & 4) == 0)
        if (code & 8) and abs(uy - y_min_bb) >= eps:
            req_mask |= (np.abs(pos[:, 1] - y_min_bb) < 1e-5) & ((bound_col & 8) == 0)
        req_mask &= ~is_preplaced
        req_mask[u] = False
        edge_vs = np.flatnonzero(req_mask)

        old_u = pos[u].copy()
        if edge_vs.size > 0:
            size_diff = np.abs(pos[edge_vs, 2] - wu) + np.abs(pos[edge_vs, 3] - hu)
            for v in edge_vs[np.argsort(size_diff)[:4]]:
                v = int(v)
                old_v = pos[v].copy()
                xv, yv, wv, hv = float(old_v[0]), float(old_v[1]), float(old_v[2]), float(old_v[3])

                other_uv = np.ones(n, dtype=bool)
                other_uv[u] = False
                other_uv[v] = False
                ox_uv, oy_uv = pos[other_uv, 0], pos[other_uv, 1]
                ow_uv, oh_uv = pos[other_uv, 2], pos[other_uv, 3]

                # Snap u flush to its required bbox edge(s) at v's coordinate along the free axis
                if code & 1:
                    u_xs = [x_min_bb]
                elif code & 2:
                    u_xs = [x_max_bb - wu]
                else:
                    u_xs = [xv, xv + wv - wu, xv + 0.5 * (wv - wu)]

                if code & 4:
                    u_ys = [y_max_bb - hu]
                elif code & 8:
                    u_ys = [y_min_bb]
                else:
                    u_ys = [yv, yv + hv - hu, yv + 0.5 * (hv - hu)]

                ux_grid = np.array([cx_v for cx_v in u_xs for _ in u_ys], dtype=np.float64)
                uy_grid = np.array([cy_v for _ in u_xs for cy_v in u_ys], dtype=np.float64)
                uvx, uvy = _filter_non_overlapping(ux_grid, uy_grid, wu, hu, ox_uv, oy_uv, ow_uv, oh_uv, tol=1e-7)
                if uvx.size == 0:
                    continue

                pos[u, 0] = float(uvx[0])
                pos[u, 1] = float(uvy[0])
                other_v = np.ones(n, dtype=bool)
                other_v[v] = False
                v_slot = _find_swap_partner_slot(
                    wv, hv, ux, uy, wu, hu,
                    pos[other_v, 0], pos[other_v, 1], pos[other_v, 2], pos[other_v, 3], tol=1e-7,
                )
                if v_slot is None:
                    pos[u] = old_u
                    continue

                pos[v, 0], pos[v, 1] = v_slot
                ev_s = ev.eval(pos, check_ov=False, check_dims=False)
                if _accept_or_revert(ev_s, temp):
                    return True
                pos[u] = old_u
                pos[v] = old_v

            # (b) Slide/relocate an outer-bbox outlier v inward so bbox edge shrinks toward u
            v = int(edge_vs[int(rng.integers(0, edge_vs.size))])
            old_vx, old_vy, wv, hv = float(pos[v, 0]), float(pos[v, 1]), float(pos[v, 2]), float(pos[v, 3])
            other_v = np.ones(n, dtype=bool)
            other_v[v] = False
            ox_v, oy_v = pos[other_v, 0], pos[other_v, 1]
            ow_v, oh_v = pos[other_v, 2], pos[other_v, 3]
            obb_xmin = float(np.min(ox_v))
            obb_ymin = float(np.min(oy_v))
            obb_xmax = float(np.max(ox_v + ow_v))
            obb_ymax = float(np.max(oy_v + oh_v))

            cent_x = 0.5 * (obb_xmin + obb_xmax)
            cent_y = 0.5 * (obb_ymin + obb_ymax)
            nx = _slide_inward_axis(pos, v, cent_x, cent_y, axis=0) if (code & 3) else old_vx
            ny = _slide_inward_axis(pos, v, cent_x, cent_y, axis=1) if (code & 12) else old_vy
            if (abs(nx - old_vx) > 1e-5 or abs(ny - old_vy) > 1e-5) and not _block_overlaps_any(
                nx, ny, wv, hv, ox_v, oy_v, ow_v, oh_v, tol=1e-7
            ):
                pos[v, 0], pos[v, 1] = nx, ny
                ev_s = ev.eval(pos, check_ov=False, check_dims=False)
                if _accept_or_revert(ev_s, temp):
                    return True
                pos[v, 0], pos[v, 1] = old_vx, old_vy

            # If direct slide is blocked, try relocating outlier v into an interior pocket
            m_ov = ox_v.size
            samp = rng.choice(m_ov, size=min(10, m_ov), replace=False) if m_ov > 10 else np.arange(m_ov)
            sx_v, sy_v, sw_v, sh_v = ox_v[samp], oy_v[samp], ow_v[samp], oh_v[samp]
            cx_v = np.concatenate([sx_v + sw_v, sx_v - wv, sx_v, sx_v])
            cy_v = np.concatenate([sy_v, sy_v, sy_v + sh_v, sy_v - hv])
            inward_ok = np.ones(cx_v.size, dtype=bool)
            if (code & 1) and abs(old_vx - x_min_bb) < 1e-5:
                inward_ok &= cx_v > x_min_bb + 1e-4
            if (code & 2) and abs(old_vx + wv - x_max_bb) < 1e-5:
                inward_ok &= (cx_v + wv) < x_max_bb - 1e-4
            if (code & 4) and abs(old_vy + hv - y_max_bb) < 1e-5:
                inward_ok &= (cy_v + hv) < y_max_bb - 1e-4
            if (code & 8) and abs(old_vy - y_min_bb) < 1e-5:
                inward_ok &= cy_v > y_min_bb + 1e-4
            if np.any(inward_ok):
                vvx, vvy = _filter_non_overlapping(
                    cx_v[inward_ok], cy_v[inward_ok], wv, hv, ox_v, oy_v, ow_v, oh_v, tol=1e-7
                )
                if vvx.size > 0:
                    d_v = np.abs(vvx - old_vx) + np.abs(vvy - old_vy)
                    best_k = int(np.argmin(d_v))
                    pos[v, 0], pos[v, 1] = float(vvx[best_k]), float(vvy[best_k])
                    ev_s = ev.eval(pos, check_ov=False, check_dims=False)
                    if _accept_or_revert(ev_s, temp):
                        return True
                    pos[v, 0], pos[v, 1] = old_vx, old_vy

        return False

    def _try_bbox_shrink(temp: float) -> bool:
        x_min_bb = float(np.min(pos[:, 0]))
        y_min_bb = float(np.min(pos[:, 1]))
        x_max_bb = float(np.max(pos[:, 0] + pos[:, 2]))
        y_max_bb = float(np.max(pos[:, 1] + pos[:, 3]))
        cur_bb = max((x_max_bb - x_min_bb) * (y_max_bb - y_min_bb), 1e-9)

        # Find movable blocks on each bbox edge; prioritize edges with <= 2 blocks
        single_cands: List[int] = []
        all_cands: List[int] = []
        edge_specs = [
            (np.abs(pos[:, 0] - x_min_bb) < 1e-5, 1),
            (np.abs(pos[:, 0] + pos[:, 2] - x_max_bb) < 1e-5, 2),
            (np.abs(pos[:, 1] + pos[:, 3] - y_max_bb) < 1e-5, 4),
            (np.abs(pos[:, 1] - y_min_bb) < 1e-5, 8),
        ]
        for on_e, bit in edge_specs:
            e_all = np.flatnonzero(on_e)
            if e_all.size == 0 or np.any(is_preplaced[e_all]):
                continue
            # Prefer edges without boundary-constrained blocks, or single-block overhangs
            non_bnd_edge = not np.any((bound_col[e_all] & bit) != 0)
            if e_all.size == 1 or (e_all.size == 2 and non_bnd_edge):
                single_cands.extend(e_all.tolist())
            if non_bnd_edge or e_all.size == 1:
                all_cands.extend(e_all.tolist())

        if not all_cands:
            return False
        if single_cands and float(rng.random()) < 0.75:
            u = single_cands[int(rng.integers(0, len(single_cands)))]
        else:
            u = all_cands[int(rng.integers(0, len(all_cands)))]

        old_row = pos[u].copy()
        ux, uy, wu, hu = float(old_row[0]), float(old_row[1]), float(old_row[2]), float(old_row[3])
        other = np.ones(n, dtype=bool)
        other[u] = False
        ox, oy, ow, oh = pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3]
        obb_xmin = float(np.min(ox))
        obb_ymin = float(np.min(oy))
        obb_xmax = float(np.max(ox + ow))
        obb_ymax = float(np.max(oy + oh))

        # Sample up to 14 interior blocks to generate tight zero-gap pockets
        m_other = ox.size
        if m_other > 14:
            samp = rng.choice(m_other, size=14, replace=False)
        else:
            samp = np.arange(m_other, dtype=np.int64)
        sx, sy, sw, sh = ox[samp], oy[samp], ow[samp], oh[samp]

        # Test original (wu, hu) and optionally 90-degree rotated (hu, wu) for soft blocks
        orientations: List[Tuple[float, float]] = [(wu, hu)]
        if (not is_fixed_shape[u]) and (mib_col[u] == 0) and abs(wu - hu) > 1e-4:
            a_u = float(area_arr[u])
            if a_u > 0 and abs(wu * hu - a_u) / a_u <= 0.0095 and abs(math.log(hu / max(wu, 1e-9))) <= LOG_R_MAX:
                orientations.append((hu, wu))

        best_cand = None
        best_ev_c = None
        for tw, th in orientations:
            # Pairwise abutment pockets around sampled blocks (fast: 8*14 + 4 corners)
            cx_list = [
                sx + sw, sx + sw, sx - tw, sx - tw,
                sx, sx + sw - tw, sx, sx + sw - tw,
            ]
            cy_list = [
                sy, sy + sh - th, sy, sy + sh - th,
                sy + sh, sy + sh, sy - th, sy - th,
            ]
            cand_x = np.concatenate(cx_list + [np.array([obb_xmin, obb_xmax - tw, obb_xmin, obb_xmax - tw])])
            cand_y = np.concatenate(cy_list + [np.array([obb_ymin, obb_ymin, obb_ymax - th, obb_ymax - th])])

            # Keep only pockets that strictly shrink bbox (or stay inside obb)
            n_xmin = np.minimum(obb_xmin, cand_x)
            n_ymin = np.minimum(obb_ymin, cand_y)
            n_xmax = np.maximum(obb_xmax, cand_x + tw)
            n_ymax = np.maximum(obb_ymax, cand_y + th)
            n_bb = (n_xmax - n_xmin) * (n_ymax - n_ymin)
            shrink_mask = n_bb < cur_bb * (1.0 - 1e-5)
            if not np.any(shrink_mask):
                continue

            vx, vy = _filter_non_overlapping(
                cand_x[shrink_mask], cand_y[shrink_mask], tw, th, ox, oy, ow, oh, tol=1e-7
            )
            if vx.size == 0:
                continue

            # Evaluate top 4 valid pockets closest to u's original position
            d_u = np.abs(vx - ux) + np.abs(vy - uy)
            for k_i in np.argsort(d_u)[:4]:
                pos[u] = [float(vx[k_i]), float(vy[k_i]), tw, th]
                ev_c = ev.eval(pos, check_ov=False, check_dims=False)
                if best_ev_c is None or ev_c["raw_cost"] < best_ev_c["raw_cost"]:
                    best_ev_c = ev_c
                    best_cand = (float(vx[k_i]), float(vy[k_i]), tw, th)
            if best_cand is not None:
                break

        if best_cand is not None and best_ev_c is not None:
            pos[u] = best_cand
            if _accept_or_revert(best_ev_c, temp):
                return True
        pos[u] = old_row
        return False

    for step in range(sa_steps):
        frac = step / max(1, sa_steps - 1)
        temp = t_start * ((t_end / t_start) ** frac)
        r = float(rng.random())

        need_clust = has_clusters and cur_eval["grouping_viol"] > 0
        need_bnd = has_boundaries and cur_eval["boundary_viol"] > 0

        # Adaptive move dispatch: spend budget on active violations first
        p_clust = 0.28 if need_clust else 0.0
        p_bnd = p_clust + (0.28 if need_bnd else 0.0)
        p_shrink = p_bnd + 0.24
        p_wl_shift = p_shrink + 0.10
        p_swap = p_wl_shift + 0.05

        if r < p_clust:
            _try_cluster_repair(temp)
            continue

        if r < p_bnd:
            _try_boundary_repair(temp)
            continue

        if r < p_shrink:
            _try_bbox_shrink(temp)
            continue

        if r < p_wl_shift:
            # Wirelength-guided inward/neighbor pocket slide
            idx = int(movable[int(rng.integers(0, movable.size))])
            old_x, old_y, wi, hi = float(pos[idx, 0]), float(pos[idx, 1]), float(pos[idx, 2]), float(pos[idx, 3])
            w_sum = 0.0
            tx_sum = 0.0
            ty_sum = 0.0
            for nbr, wt in b2b_nbrs[idx]:
                tx_sum += wt * (pos[nbr, 0] + 0.5 * pos[nbr, 2])
                ty_sum += wt * (pos[nbr, 1] + 0.5 * pos[nbr, 3])
                w_sum += wt
            for xpin, ypin, wt in p2b_nbrs[idx]:
                tx_sum += wt * xpin
                ty_sum += wt * ypin
                w_sum += wt
            if w_sum > 0.0:
                target_cx = tx_sum / w_sum
                target_cy = ty_sum / w_sum
            else:
                target_cx = float(np.mean(pos[:, 0] + 0.5 * pos[:, 2]))
                target_cy = float(np.mean(pos[:, 1] + 0.5 * pos[:, 3]))
            axis = int(rng.integers(0, 2))
            if axis == 0:
                nx = _slide_inward_axis(pos, idx, target_cx, target_cy, axis=0)
                ny = old_y
            else:
                nx = old_x
                ny = _slide_inward_axis(pos, idx, target_cx, target_cy, axis=1)
            if abs(nx - old_x) <= 1e-5 and abs(ny - old_y) <= 1e-5:
                continue
            other = np.ones(n, dtype=bool)
            other[idx] = False
            if _block_overlaps_any(
                nx, ny, wi, hi, pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7
            ):
                continue
            pos[idx, 0], pos[idx, 1] = nx, ny
            new_eval = ev.eval(pos, check_ov=False, check_dims=False)
            if not _accept_or_revert(new_eval, temp):
                pos[idx, 0], pos[idx, 1] = old_x, old_y
            continue

        if r < p_swap and movable.size >= 2:
            # Size-matched 1-swap between two movable blocks
            i = int(movable[int(rng.integers(0, movable.size))])
            wi, hi = float(pos[i, 2]), float(pos[i, 3])
            diffs = np.abs(pos[movable, 2] - wi) + np.abs(pos[movable, 3] - hi)
            diffs[movable == i] = 1e18
            k_top = min(6, movable.size - 1)
            top_js = movable[np.argpartition(diffs, k_top - 1)[:k_top]]
            j = int(top_js[int(rng.integers(0, top_js.size))])
            if i == j:
                continue
            old_i = pos[i].copy()
            old_j = pos[j].copy()
            cxi, cyi = old_i[0] + 0.5 * old_i[2], old_i[1] + 0.5 * old_i[3]
            cxj, cyj = old_j[0] + 0.5 * old_j[2], old_j[1] + 0.5 * old_j[3]
            pos[i, 0] = cxj - 0.5 * old_i[2]
            pos[i, 1] = cyj - 0.5 * old_i[3]
            pos[j, 0] = cxi - 0.5 * old_j[2]
            pos[j, 1] = cyi - 0.5 * old_j[3]

            other_i = np.ones(n, dtype=bool)
            other_i[i] = False
            other_j = np.ones(n, dtype=bool)
            other_j[j] = False
            if _block_overlaps_any(
                pos[i, 0], pos[i, 1], pos[i, 2], pos[i, 3],
                pos[other_i, 0], pos[other_i, 1], pos[other_i, 2], pos[other_i, 3], tol=1e-7
            ) or _block_overlaps_any(
                pos[j, 0], pos[j, 1], pos[j, 2], pos[j, 3],
                pos[other_j, 0], pos[other_j, 1], pos[other_j, 2], pos[other_j, 3], tol=1e-7
            ):
                pos[i] = old_i
                pos[j] = old_j
                continue

            new_eval = ev.eval(pos, check_ov=False, check_dims=False)
            if not _accept_or_revert(new_eval, temp):
                pos[i] = old_i
                pos[j] = old_j
            continue

        if soft_movable.size > 0 or len(mib_free_groups) > 0:
            # Aspect ratio tweak (soft or pure-soft MIB group)
            if len(mib_free_groups) > 0 and (soft_movable.size == 0 or rng.random() < 0.35):
                grp_idx, eff_area = mib_free_groups[int(rng.integers(0, len(mib_free_groups)))]
                if np.any(is_preplaced[grp_idx]) or np.any(is_fixed_shape[grp_idx]):
                    continue
                old_grp = pos[grp_idx].copy()
                cur_lr = math.log(max(float(old_grp[0, 2]), 1e-9) / max(float(old_grp[0, 3]), 1e-9))
                new_lr = round(float(np.clip(cur_lr + rng.normal(0.0, 0.15), -LOG_R_MAX, LOG_R_MAX)), 6)
                nw = math.sqrt(eff_area * math.exp(new_lr))
                nh = math.sqrt(eff_area * math.exp(-new_lr))
                if np.any(np.abs(nw * nh - area_arr[grp_idx]) / np.maximum(area_arr[grp_idx], 1e-12) > 0.0095):
                    continue
                for k_row, blk in enumerate(grp_idx):
                    cxk = old_grp[k_row, 0] + 0.5 * old_grp[k_row, 2]
                    cyk = old_grp[k_row, 1] + 0.5 * old_grp[k_row, 3]
                    pos[blk, 0] = cxk - 0.5 * nw
                    pos[blk, 1] = cyk - 0.5 * nh
                    pos[blk, 2] = nw
                    pos[blk, 3] = nh
                ov_bad = False
                for blk in grp_idx:
                    other = np.ones(n, dtype=bool)
                    other[blk] = False
                    if _block_overlaps_any(
                        pos[blk, 0], pos[blk, 1], pos[blk, 2], pos[blk, 3],
                        pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7
                    ):
                        ov_bad = True
                        break
                if ov_bad:
                    pos[grp_idx] = old_grp
                    continue
                new_eval = ev.eval(pos, check_ov=False, check_dims=False)
                if not _accept_or_revert(new_eval, temp):
                    pos[grp_idx] = old_grp
            elif soft_movable.size > 0:
                idx = int(soft_movable[int(rng.integers(0, soft_movable.size))])
                a_i = float(area_arr[idx])
                if a_i <= 0:
                    continue
                old_row = pos[idx].copy()
                cur_lr = math.log(max(float(old_row[2]), 1e-9) / max(float(old_row[3]), 1e-9))
                new_lr = float(np.clip(cur_lr + rng.normal(0.0, 0.2), -LOG_R_MAX, LOG_R_MAX))
                nw = math.sqrt(a_i * math.exp(new_lr))
                nh = math.sqrt(a_i * math.exp(-new_lr))
                cx_i = old_row[0] + 0.5 * old_row[2]
                cy_i = old_row[1] + 0.5 * old_row[3]
                nx, ny = cx_i - 0.5 * nw, cy_i - 0.5 * nh
                other = np.ones(n, dtype=bool)
                other[idx] = False
                if _block_overlaps_any(
                    nx, ny, nw, nh, pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7
                ):
                    continue
                pos[idx] = [nx, ny, nw, nh]
                new_eval = ev.eval(pos, check_ov=False, check_dims=False)
                if not _accept_or_revert(new_eval, temp):
                    pos[idx] = old_row

    return best_pos


def refine_layout_sa(
    pos_xywh,
    area: np.ndarray,
    con: np.ndarray,
    b2b: np.ndarray,
    p2b: np.ndarray,
    pins: np.ndarray,
    target_pos: Optional[np.ndarray] = None,
    sa_steps: int = 200,
    hpwl_ref: Optional[float] = None,
    area_ref: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[float, float, float, float]]:
    """Run ONLY Stage E local SA refinement on an already-legalized layout (unclamped mode)."""
    if rng is None:
        rng = np.random.default_rng(0)

    pos = _to_numpy(pos_xywh, dtype=np.float64).copy()
    if pos.ndim == 1:
        pos = pos.reshape(-1, 4)
    n = pos.shape[0]
    if n == 0:
        return []

    area_arr = _to_numpy(area, dtype=np.float64)[:n]
    con_arr = _to_numpy(con, dtype=np.float64)
    if con_arr.ndim == 2 and con_arr.shape[0] >= n:
        con_n = con_arr[:n].copy()
    else:
        con_n = np.zeros((n, 5), dtype=np.float64)
    if con_n.shape[1] < 5:
        padded = np.zeros((n, 5), dtype=np.float64)
        padded[:, : con_n.shape[1]] = con_n
        con_n = padded

    tpos = None
    if target_pos is not None:
        tpos_raw = _to_numpy(target_pos, dtype=np.float64)
        if tpos_raw.ndim == 2 and tpos_raw.shape[0] >= n and tpos_raw.shape[1] >= 4:
            tpos = tpos_raw[:n, :4]

    is_fixed = con_n[:, 0] != 0
    is_preplaced = con_n[:, 1] != 0
    is_fixed_shape = is_fixed | is_preplaced
    mib_col = con_n[:, 2].astype(np.int64)
    mib_free_groups = _extract_mib_free_groups(pos, area_arr, mib_col, is_fixed_shape)

    # Also mark fixed-anchored MIB members as fixed shape so SA doesn't alter them
    n_mib = int(np.max(mib_col)) if mib_col.size > 0 else 0
    for g in range(1, n_mib + 1):
        grp_idx = np.flatnonzero(mib_col == g)
        if grp_idx.size > 0 and np.any(is_fixed_shape[grp_idx]):
            is_fixed_shape[grp_idx] = True

    if hpwl_ref is None or hpwl_ref <= 0:
        b_i, b_j, b_w = _extract_valid_b2b(b2b, n)
        p_b, px, py, p_w = _extract_valid_p2b(p2b, pins, n)
        cx = pos[:, 0] + 0.5 * pos[:, 2]
        cy = pos[:, 1] + 0.5 * pos[:, 3]
        hb = float(np.sum(b_w * (np.abs(cx[b_j] - cx[b_i]) + np.abs(cy[b_j] - cy[b_i])))) if b_i.size > 0 else 0.0
        hp = float(np.sum(p_w * (np.abs(px - cx[p_b]) + np.abs(py - cy[p_b])))) if p_b.size > 0 else 0.0
        h_ref = max(hb + hp, 1e-6)
    else:
        h_ref = float(hpwl_ref)

    if area_ref is None or area_ref <= 0:
        pos_area = area_arr[area_arr > 0]
        a_ref = max(float(np.sum(pos_area)) if pos_area.size > 0 else 1.0, 1e-6)
    else:
        a_ref = float(area_ref)

    ev = _PreparedEvaluator(
        n, area_arr, con_n, b2b, p2b, pins, tpos, h_ref, a_ref, unclamped=True
    )
    init_eval = ev.eval(pos, check_ov=True, check_dims=True)
    if not init_eval["is_feasible"] or sa_steps <= 0:
        return [(float(row[0]), float(row[1]), float(row[2]), float(row[3])) for row in pos]

    best_pos = _stage_e_sa(
        pos,
        ev,
        area_arr,
        con_n,
        is_preplaced,
        is_fixed_shape,
        mib_free_groups,
        mib_col,
        sa_steps,
        rng,
    )
    return [(float(row[0]), float(row[1]), float(row[2]), float(row[3])) for row in best_pos]


def _dit_guided_corner_pack(
    pos: np.ndarray,
    is_preplaced: np.ndarray,
    clust_col: np.ndarray,
    bound_col: np.ndarray,
    order_mode: str = "bnd_wave",
) -> np.ndarray:
    """DiT-Guided Tight 2D Corner-Packing preserving Stage A dims and DiT topology."""
    out = pos.copy()
    n = out.shape[0]
    if n <= 1:
        return out

    orig_x = out[:, 0].copy()
    orig_y = out[:, 1].copy()
    w = out[:, 2]
    h = out[:, 3]

    tx0 = float(np.min(orig_x))
    ty0 = float(np.min(orig_y))
    tx1 = float(np.max(orig_x + w))
    ty1 = float(np.max(orig_y + h))
    tot_a = float(np.sum(w * h))
    S_die = math.sqrt(max(tot_a, 1.0))

    cur_w = tx1 - tx0
    cur_h = ty1 - ty0
    if cur_w < 1e-2 or cur_h < 1e-2 or (cur_w / cur_h) < (1.0 / 3.0) or (cur_w / cur_h) > 3.0:
        ar = (cur_w / cur_h) if (cur_w >= 1e-2 and cur_h >= 1e-2) else 1.0
        ar = min(max(ar, 1.0 / 3.0), 3.0)
        target_area = 1.10 * max(tot_a, 1e-6)
        cur_w = math.sqrt(target_area * ar)
        cur_h = math.sqrt(target_area / ar)
        tx1 = tx0 + cur_w
        ty1 = ty0 + cur_h
    if cur_w * cur_h < 1.10 * tot_a:
        sc = math.sqrt((1.10 * tot_a) / max(cur_w * cur_h, 1e-12))
        tx1 = tx0 + cur_w * sc
        ty1 = ty0 + cur_h * sc

    placed_mask = np.zeros(n, dtype=bool)
    placed_indices: List[int] = []
    for i in np.flatnonzero(is_preplaced):
        placed_mask[i] = True
        placed_indices.append(int(i))

    movable = np.flatnonzero(~is_preplaced)
    if movable.size == 0:
        return out

    dist_bl = (orig_x - tx0) + (orig_y - ty0)
    if order_mode == "bl":
        mov_order = sorted(movable.tolist(), key=lambda i: (float(dist_bl[i]), i))
    else:
        def _wave_key(i: int) -> Tuple[int, float, int]:
            b = int(bound_col[i])
            if (b & 9) != 0 and (b & 6) == 0:
                prio = 0
            elif b == 0:
                prio = 1
            else:
                prio = 2
            return (prio, float(dist_bl[i]), i)

        mov_order = sorted(movable.tolist(), key=_wave_key)

    placed_arr = np.empty((n, 4), dtype=np.float64)
    placed_clust = np.empty(n, dtype=np.int64)
    n_placed = 0
    for idx_p in placed_indices:
        placed_arr[n_placed] = out[idx_p]
        placed_clust[n_placed] = clust_col[idx_p]
        n_placed += 1

    for idx in mov_order:
        wi = float(w[idx])
        hi = float(h[idx])
        ox_i = float(orig_x[idx])
        oy_i = float(orig_y[idx])
        ocx_i = ox_i + 0.5 * wi
        ocy_i = oy_i + 0.5 * hi
        bi = int(bound_col[idx])
        ci = int(clust_col[idx])

        if n_placed == 0:
            placed_arr[0] = [ox_i, oy_i, wi, hi]
            placed_clust[0] = ci
            n_placed = 1
            placed_mask[idx] = True
            continue

        ox = placed_arr[:n_placed, 0]
        oy = placed_arr[:n_placed, 1]
        ow = placed_arr[:n_placed, 2]
        oh = placed_arr[:n_placed, 3]
        ox2 = ox + ow
        oy2 = oy + oh

        bb_xmin = float(np.min(ox))
        bb_ymin = float(np.min(oy))
        bb_xmax = float(np.max(ox2))
        bb_ymax = float(np.max(oy2))
        cur_x_l = min(tx0, bb_xmin)
        cur_x_r = max(tx1, bb_xmax)
        cur_y_b = min(ty0, bb_ymin)
        cur_y_t = max(ty1, bb_ymax)

        # Nearest 24 placed blocks + all placed cluster peers
        dists = np.abs((ox + 0.5 * ow) - ocx_i) + np.abs((oy + 0.5 * oh) - ocy_i)
        if n_placed > 24:
            nbr_sel = np.argpartition(dists, 24)[:24]
        else:
            nbr_sel = np.arange(n_placed, dtype=np.int64)

        c_peers = np.flatnonzero(placed_clust[:n_placed] == ci) if ci > 0 else np.empty(0, dtype=np.int64)
        if c_peers.size > 0:
            nbr_sel = np.unique(np.concatenate([nbr_sel, c_peers]))

        nx_o = ox[nbr_sel]
        ny_o = oy[nbr_sel]
        nw_o = ow[nbr_sel]
        nh_o = oh[nbr_sel]
        m_nbr = nbr_sel.size

        # Abutment corners against neighbors
        rx = nx_o + nw_o
        lx = nx_o - wi
        ty = ny_o + nh_o
        by = ny_o - hi

        oy_fill = np.full(m_nbr, oy_i, dtype=np.float64)
        ox_fill = np.full(m_nbr, ox_i, dtype=np.float64)

        cand_x_parts = [
            rx, rx, rx,
            lx, lx, lx,
            nx_o, nx_o + nw_o - wi, ox_fill,
            nx_o, nx_o + nw_o - wi, ox_fill,
        ]
        cand_y_parts = [
            ny_o, ny_o + nh_o - hi, oy_fill,
            ny_o, ny_o + nh_o - hi, oy_fill,
            ty, ty, ty,
            by, by, by,
        ]

        # Frame/bbox corner grid
        gx_vals = np.array([ox_i, cur_x_l, bb_xmin, cur_x_r - wi, bb_xmax - wi], dtype=np.float64)
        gy_vals = np.array([oy_i, cur_y_b, bb_ymin, cur_y_t - hi, bb_ymax - hi], dtype=np.float64)
        gx_grid, gy_grid = np.meshgrid(gx_vals, gy_vals, indexing="ij")
        cand_x_parts.append(gx_grid.ravel())
        cand_y_parts.append(gy_grid.ravel())

        # Boundary-aligned slots
        if bi != 0:
            if bi & 3:
                bxs = []
                if bi & 1:
                    bxs.extend([cur_x_l, bb_xmin])
                if bi & 2:
                    bxs.extend([cur_x_r - wi, bb_xmax - wi])
                bys = np.concatenate([
                    gy_vals, ny_o, ny_o + nh_o - hi,
                ])
                bx_g, by_g = np.meshgrid(np.asarray(bxs, dtype=np.float64), bys, indexing="ij")
                cand_x_parts.append(bx_g.ravel())
                cand_y_parts.append(by_g.ravel())
            if bi & 12:
                bys2 = []
                if bi & 8:
                    bys2.extend([cur_y_b, bb_ymin])
                if bi & 4:
                    bys2.extend([cur_y_t - hi, bb_ymax - hi])
                bxs2 = np.concatenate([
                    gx_vals, nx_o, nx_o + nw_o - wi,
                ])
                bx_g2, by_g2 = np.meshgrid(bxs2, np.asarray(bys2, dtype=np.float64), indexing="ij")
                cand_x_parts.append(bx_g2.ravel())
                cand_y_parts.append(by_g2.ravel())

        # Outer 4-side safety ring
        cand_x_parts.append(np.array([bb_xmax + 1e-4, bb_xmin - wi - 1e-4, ox_i, ox_i], dtype=np.float64))
        cand_y_parts.append(np.array([oy_i, oy_i, bb_ymax + 1e-4, bb_ymin - hi - 1e-4], dtype=np.float64))

        cx_flat = np.concatenate(cand_x_parts)
        cy_flat = np.concatenate(cand_y_parts)

        # Vectorized zero-overlap check against all placed blocks
        ovx = np.minimum(cx_flat[:, None] + wi, ox2[None, :]) - np.maximum(cx_flat[:, None], ox[None, :])
        ovy = np.minimum(cy_flat[:, None] + hi, oy2[None, :]) - np.maximum(cy_flat[:, None], oy[None, :])
        valid_mask = ~np.any((ovx > 1e-7) & (ovy > 1e-7), axis=1)

        if not np.any(valid_mask):
            best_x = bb_xmax + 1e-3
            best_y = oy_i
        else:
            vx = cx_flat[valid_mask]
            vy = cy_flat[valid_mask]
            vcx = vx + 0.5 * wi
            vcy = vy + 0.5 * hi

            d_dit = (np.abs(vcx - ocx_i) + np.abs(vcy - ocy_i)) / S_die
            n_xmin = np.minimum(bb_xmin, vx)
            n_ymin = np.minimum(bb_ymin, vy)
            n_xmax = np.maximum(bb_xmax, vx + wi)
            n_ymax = np.maximum(bb_ymax, vy + hi)
            n_bb = (n_xmax - n_xmin) * (n_ymax - n_ymin)
            bb_pen = (n_bb - tot_a) / max(tot_a, 1e-6)

            out_pen = (
                2.5 * np.maximum(0.0, cur_x_l - vx)
                + np.maximum(0.0, vx + wi - cur_x_r)
                + 2.5 * np.maximum(0.0, cur_y_b - vy)
                + np.maximum(0.0, vy + hi - cur_y_t)
            ) / S_die

            b_pen = np.zeros_like(vx)
            if bi != 0:
                if bi & 1:
                    b_pen += np.abs(vx - n_xmin) / S_die
                if bi & 2:
                    b_pen += np.abs((vx + wi) - np.maximum(n_xmax, tx1)) / S_die
                if bi & 8:
                    b_pen += np.abs(vy - n_ymin) / S_die
                if bi & 4:
                    b_pen += np.abs((vy + hi) - np.maximum(n_ymax, ty1)) / S_die

            score = 1.4 * d_dit + 1.5 * bb_pen + 1.8 * out_pen + 6.0 * b_pen

            if c_peers.size > 0:
                px_o = ox[c_peers]
                py_o = oy[c_peers]
                px2_o = ox2[c_peers]
                py2_o = oy2[c_peers]
                dxp = np.maximum(vx[:, None], px_o[None, :]) - np.minimum(vx[:, None] + wi, px2_o[None, :])
                dyp = np.maximum(vy[:, None], py_o[None, :]) - np.minimum(vy[:, None] + hi, py2_o[None, :])
                min_gap = np.min(np.maximum(0.0, dxp) + np.maximum(0.0, dyp), axis=1)
                touches = np.any(
                    ((dxp <= 1e-9) & (dyp < -1e-4)) | ((dyp <= 1e-9) & (dxp < -1e-4)),
                    axis=1,
                )
                score += 2.5 * (min_gap / S_die) - 0.40 * touches.astype(np.float64)

            best_k = int(np.argmin(score))
            best_x = float(vx[best_k])
            best_y = float(vy[best_k])

        out[idx, 0] = best_x
        out[idx, 1] = best_y
        placed_arr[n_placed] = [best_x, best_y, wi, hi]
        placed_clust[n_placed] = ci
        n_placed += 1
        placed_mask[idx] = True

    return out


def _normalize_con_and_tpos(
    n: int,
    area: np.ndarray,
    con: np.ndarray,
    target_pos: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Normalize area, constraint matrix `[n, 5]`, and optional target_pos `[n, 4]`."""
    area_arr = _to_numpy(area, dtype=np.float64)[:n]
    con_arr = _to_numpy(con, dtype=np.float64)
    if con_arr.ndim == 2 and con_arr.shape[0] >= n:
        con_n = con_arr[:n].copy()
    else:
        con_n = np.zeros((n, 5), dtype=np.float64)
    if con_n.shape[1] < 5:
        padded = np.zeros((n, 5), dtype=np.float64)
        padded[:, : con_n.shape[1]] = con_n
        con_n = padded

    tpos = None
    if target_pos is not None:
        tpos_raw = _to_numpy(target_pos, dtype=np.float64)
        if tpos_raw.ndim == 2 and tpos_raw.shape[0] >= n and tpos_raw.shape[1] >= 4:
            tpos = tpos_raw[:n, :4]
    return area_arr, con_n, tpos


def _shape_already_matches(w0: float, h0: float, wt: float, ht: float,
                           tol: float = 1e-5) -> bool:
    """True when dims differ only by float noise below scoring precision.

    The official MIB metric rounds (w, h) to 4 decimals, so shapes that agree
    to that precision are already compliant. Re-writing them from a group
    mean (rounded to 6 decimals) perturbs shared edges by a few 1e-6 and
    turns exact abutments into sliver overlaps, which forces the global
    re-packing path and inflates the floorplan bbox by 20-45%.
    """
    if abs(w0 - wt) > tol or abs(h0 - ht) > tol:
        return False
    return (round(float(w0), 4), round(float(h0), 4)) == (
        round(float(wt), 4), round(float(ht), 4))


def _apply_stage_a_shape_lock(
    pos: np.ndarray,
    area_arr: np.ndarray,
    con_n: np.ndarray,
    tpos: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, float]]]:
    """Enforce exact preplaced, fixed-shape, MIB uniform shape, and soft-area locks in-place."""
    n = pos.shape[0]
    is_fixed = con_n[:, 0] != 0
    is_preplaced = con_n[:, 1] != 0
    mib_col = con_n[:, 2].astype(np.int64)

    cx = pos[:, 0] + 0.5 * pos[:, 2]
    cy = pos[:, 1] + 0.5 * pos[:, 3]
    w = pos[:, 2].copy()
    h = pos[:, 3].copy()

    is_fixed_shape = np.zeros(n, dtype=bool)
    if tpos is not None:
        for i in range(n):
            if is_preplaced[i]:
                tx, ty, tw, th = tpos[i]
                if tw > 0 and th > 0:
                    cx[i] = tx + 0.5 * tw
                    cy[i] = ty + 0.5 * th
                    w[i] = tw
                    h[i] = th
                    is_fixed_shape[i] = True
            elif is_fixed[i]:
                tw, th = tpos[i, 2], tpos[i, 3]
                if tw > 0 and th > 0:
                    w[i] = tw
                    h[i] = th
                    is_fixed_shape[i] = True

    mib_free_groups: List[Tuple[np.ndarray, float]] = []
    n_mib = int(np.max(mib_col)) if mib_col.size > 0 else 0
    for g in range(1, n_mib + 1):
        grp_idx = np.flatnonzero(mib_col == g)
        if grp_idx.size == 0:
            continue
        fixed_members = grp_idx[is_fixed_shape[grp_idx]]
        if fixed_members.size > 0:
            anchor = int(fixed_members[0])
            tw, th = float(w[anchor]), float(h[anchor])
            for m_idx in grp_idx:
                if is_fixed_shape[m_idx]:
                    continue
                a_m = float(area_arr[m_idx])
                if a_m <= 0 or abs(tw * th - a_m) / a_m <= AREA_TOLERANCE:
                    if not _shape_already_matches(w[m_idx], h[m_idx], tw, th):
                        w[m_idx] = tw
                        h[m_idx] = th
                    is_fixed_shape[m_idx] = True
        else:
            a_grp = area_arr[grp_idx]
            valid_a = a_grp > 0
            if grp_idx.size >= 2 and np.all(valid_a):
                mean_a = float(np.mean(a_grp))
                if np.all(np.abs(mean_a - a_grp) / a_grp <= AREA_TOLERANCE):
                    lrs = [
                        math.log(w[m_idx] / h[m_idx]) if (w[m_idx] > 1e-9 and h[m_idx] > 1e-9) else 0.0
                        for m_idx in grp_idx
                    ]
                    mean_lr = round(float(np.clip(np.mean(lrs), -LOG_R_MAX, LOG_R_MAX)), 6)
                    gw = math.sqrt(mean_a * math.exp(mean_lr))
                    gh = math.sqrt(mean_a * math.exp(-mean_lr))
                    gw_r, gh_r = round(gw, 6), round(gh, 6)
                    if gw_r > 0 and gh_r > 0 and np.all(np.abs(gw_r * gh_r - a_grp) / a_grp <= 0.0099):
                        gw, gh = gw_r, gh_r
                    for m_idx in grp_idx:
                        if not _shape_already_matches(w[m_idx], h[m_idx], gw, gh):
                            w[m_idx] = gw
                            h[m_idx] = gh
                    mib_free_groups.append((grp_idx, mean_a))
                    continue

            for m_idx in grp_idx:
                if not is_fixed_shape[m_idx] and area_arr[m_idx] > 0:
                    wm, hm = w[m_idx], h[m_idx]
                    lr = math.log(wm / hm) if (wm > 1e-9 and hm > 1e-9) else 0.0
                    lr = float(np.clip(lr, -LOG_R_MAX, LOG_R_MAX))
                    w[m_idx] = math.sqrt(area_arr[m_idx] * math.exp(lr))
                    h[m_idx] = math.sqrt(area_arr[m_idx] * math.exp(-lr))

    for i in range(n):
        if is_fixed_shape[i] or mib_col[i] > 0:
            continue
        a_i = float(area_arr[i])
        if a_i > 0:
            wi, hi = float(w[i]), float(h[i])
            if wi <= 1e-9 or hi <= 1e-9 or abs(wi * hi - a_i) / a_i > 0.0095:
                lr = math.log(wi / hi) if (wi > 1e-9 and hi > 1e-9) else 0.0
                lr = float(np.clip(lr, -LOG_R_MAX, LOG_R_MAX))
                w[i] = math.sqrt(a_i * math.exp(lr))
                h[i] = math.sqrt(a_i * math.exp(-lr))

    pos[:, 0] = cx - 0.5 * w
    pos[:, 1] = cy - 0.5 * h
    pos[:, 2] = w
    pos[:, 3] = h
    return is_preplaced, is_fixed_shape, mib_free_groups


def _float64_post_polish(
    pos: np.ndarray,
    area_arr: np.ndarray,
    con_n: np.ndarray,
    b2b_np: np.ndarray,
    p2b_np: np.ndarray,
    pins_np: np.ndarray,
    tpos: Optional[np.ndarray],
    s_die: float,
) -> np.ndarray:
    """Exact float64 shape lock, minimal residual overlap cleanup, wall snap, and cluster abutment."""
    n = pos.shape[0]
    if n == 0:
        return pos

    bad = ~np.isfinite(pos)
    if np.any(bad):
        pos[bad] = 0.0

    is_preplaced, _, _ = _apply_stage_a_shape_lock(pos, area_arr, con_n, tpos)
    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)
    b_i, b_j, b_w = _extract_valid_b2b(b2b_np, n)
    p_b, px, py, p_w = _extract_valid_p2b(p2b_np, pins_np, n)

    pos_area = area_arr[area_arr > 0]
    tot_a = max(float(np.sum(pos[:, 2] * pos[:, 3])), 1e-6)
    area_ref = max(float(np.sum(pos_area)) if pos_area.size > 0 else tot_a, 1e-6)
    init_ev = _PreparedEvaluator(n, area_arr, con_n, b2b_np, p2b_np, pins_np, tpos, 1.0, area_ref, unclamped=True)
    init_res = init_ev.eval(pos, check_ov=False, check_dims=False)
    ev = _PreparedEvaluator(
        n, area_arr, con_n, b2b_np, p2b_np, pins_np, tpos, max(init_res["hpwl"], 1e-6), area_ref, unclamped=True
    )

    # 1. Minimal local min-axis push-apart only on overlapping pairs, then selective reinsert
    if n > 1:
        iu, ju = np.triu_indices(n, k=1)
        w = pos[:, 2]
        h = pos[:, 3]
        hw = 0.5 * w
        hh = 0.5 * h
        cx = pos[:, 0] + hw
        cy = pos[:, 1] + hh
        mov_f = (~is_preplaced).astype(np.float64)
        ig = np.arange(n)[:, None]
        jg = np.arange(n)[None, :]
        share = np.where(is_preplaced[None, :], 1.0, 0.5) * mov_f[:, None]

        for _p in range(40):
            dx = cx[:, None] - cx[None, :]
            dy = cy[:, None] - cy[None, :]
            ov_x = (hw[:, None] + hw[None, :]) - np.abs(dx)
            ov_y = (hh[:, None] + hh[None, :]) - np.abs(dy)
            ov_mask = (ov_x > 1e-6) & (ov_y > 1e-6)
            np.fill_diagonal(ov_mask, False)
            if not np.any(ov_mask):
                break
            px_m = ov_mask & (ov_x <= ov_y)
            py_m = ov_mask & (~px_m)
            sx = np.where(np.abs(dx) > 1e-12, np.sign(dx), np.where(ig > jg, 1.0, -1.0))
            sy = np.where(np.abs(dy) > 1e-12, np.sign(dy), np.where(ig > jg, 1.0, -1.0))
            cntx = np.sum(px_m, axis=1).astype(np.float64)
            cnty = np.sum(py_m, axis=1).astype(np.float64)
            cx += np.where(cntx > 0, 0.75 * np.sum(np.where(px_m, (ov_x + 1e-5) * sx * share, 0.0), axis=1) / np.maximum(cntx ** 0.75, 1.0), 0.0) * mov_f
            cy += np.where(cnty > 0, 0.75 * np.sum(np.where(py_m, (ov_y + 1e-5) * sy * share, 0.0), axis=1) / np.maximum(cnty ** 0.75, 1.0), 0.0) * mov_f

        pos[:, 0] = cx - hw
        pos[:, 1] = cy - hh

        ovx_r = np.minimum(pos[iu, 0] + w[iu], pos[ju, 0] + w[ju]) - np.maximum(pos[iu, 0], pos[ju, 0])
        ovy_r = np.minimum(pos[iu, 1] + h[iu], pos[ju, 1] + h[ju]) - np.maximum(pos[iu, 1], pos[ju, 1])
        if np.any((ovx_r > 1e-6) & (ovy_r > 1e-6)):
            orig_cx = pos[:, 0] + 0.5 * pos[:, 2]
            orig_cy = pos[:, 1] + 0.5 * pos[:, 3]
            _reinsert_overlapping_blocks(
                pos, orig_cx, orig_cy, is_preplaced, clust_col, b_i, b_j, b_w, p_b, px, py, p_w
            )

    # 2. Exact float64 wall-flush snap onto active bounding box walls (eliminates float32 jitter)
    tol_snap = 0.04 * max(s_die, 1.0)
    b_idx = np.flatnonzero((bound_col != 0) & (~is_preplaced))
    if b_idx.size > 0 and n > 1:
        for _ in range(2):
            changed = False
            x_min_bb = float(np.min(pos[:, 0]))
            y_min_bb = float(np.min(pos[:, 1]))
            x_max_bb = float(np.max(pos[:, 0] + pos[:, 2]))
            y_max_bb = float(np.max(pos[:, 1] + pos[:, 3]))
            for i in b_idx:
                code = int(bound_col[i])
                xi, yi, wi, hi = float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]), float(pos[i, 3])
                nx, ny = xi, yi
                if (code & 1) and not (code & 2) and 1e-12 < abs(xi - x_min_bb) <= tol_snap:
                    nx = x_min_bb
                elif (code & 2) and not (code & 1) and 1e-12 < abs(xi + wi - x_max_bb) <= tol_snap:
                    nx = x_max_bb - wi
                if (code & 8) and not (code & 4) and 1e-12 < abs(yi - y_min_bb) <= tol_snap:
                    ny = y_min_bb
                elif (code & 4) and not (code & 8) and 1e-12 < abs(yi + hi - y_max_bb) <= tol_snap:
                    ny = y_max_bb - hi
                if nx == xi and ny == yi:
                    continue
                other = np.ones(n, dtype=bool)
                other[i] = False
                ox, oy, ow, oh = pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3]
                for cx_try, cy_try in ((nx, ny), (nx, yi), (xi, ny)):
                    if cx_try == xi and cy_try == yi:
                        continue
                    if (
                        cx_try >= x_min_bb - 1e-9
                        and cx_try + wi <= x_max_bb + 1e-9
                        and cy_try >= y_min_bb - 1e-9
                        and cy_try + hi <= y_max_bb + 1e-9
                        and not _block_overlaps_any(cx_try, cy_try, wi, hi, ox, oy, ow, oh, tol=1e-7)
                    ):
                        pos[i, 0] = cx_try
                        pos[i, 1] = cy_try
                        changed = True
                        break
            if not changed:
                break

    # 3. Stage D refinement with preserve_bbox=True (cluster abutment snap + compaction without bbox blowup)
    _stage_d_refine(pos, ev, con_n, is_preplaced, preserve_bbox=True)

    # 4. Final hard-constraint safety verification
    final_eval = ev.eval(pos, check_ov=True, check_dims=True)
    if final_eval["overlap_count"] > 0:
        orig_cx = pos[:, 0] + 0.5 * pos[:, 2]
        orig_cy = pos[:, 1] + 0.5 * pos[:, 3]
        _reinsert_overlapping_blocks(
            pos, orig_cx, orig_cy, is_preplaced, clust_col, b_i, b_j, b_w, p_b, px, py, p_w
        )
    return pos


def continuous_wall_legalize_batch(
    x1_canon: "torch.Tensor",
    base_item: Dict[str, Any],
    area_np: np.ndarray,
    con_np: np.ndarray,
    b2b_np: np.ndarray,
    p2b_np: np.ndarray,
    pins_np: np.ndarray,
    target_pos_np: Optional[np.ndarray] = None,
    n_steps: int = 180,
    lr_x: float = 0.03,
    lr_w: float = 0.015,
    wall_mode: str = "free",
    outline_scale: float = 1.0,
) -> List[List[Tuple[float, float, float, float]]]:
    """Batch-parallel Wall-Pinned Box-Constrained Continuous Legalizer (float32 Adam + float64 polish).

    wall_mode:
      "free"  -- walls are optimized jointly with block positions (legacy).
      "fixed" -- walls are frozen at the raw ODE layout's bbox (scaled by
                 ``outline_scale`` around its center). This prevents the
                 push-apart expansion that inflates area_gap; if the outline
                 is too tight to remove all overlaps, the candidate simply
                 stays infeasible and the caller's selection drops it.
    """
    import torch
    import torch.nn.functional as F

    from dit_flow.geometry import Frame, project_state, state_to_norm_boxes
    from dit_flow.physics_loss import _prim_mst_edges

    K = int(x1_canon.shape[0])
    n = min(int(x1_canon.shape[1]), int(len(area_np)))
    if K == 0:
        return []
    if n == 0:
        return [[] for _ in range(K)]

    area_arr, con_n, tpos = _normalize_con_and_tpos(n, area_np, con_np, target_pos_np)
    frame = Frame.from_tensor(base_item["frame_params"])
    L_f = max(float(frame.L), 1e-6)
    s_die = max(float(frame.S), 1.0)

    if n == 1:
        results: List[List[Tuple[float, float, float, float]]] = []
        with torch.no_grad():
            boxes1 = state_to_norm_boxes(
                x1_canon[:, :1, :].float(),
                base_item["eff_area_norm"][:1].unsqueeze(0).expand(K, 1).to(x1_canon.device),
                base_item["is_fixed_shape"][:1].unsqueeze(0).expand(K, 1).to(x1_canon.device),
                base_item["fixed_wh_norm"][:1].unsqueeze(0).expand(K, 1, 2).to(x1_canon.device),
                torch.ones((K, 1), device=x1_canon.device, dtype=torch.bool),
            ).cpu().numpy().astype(np.float64)
        for k in range(K):
            w0 = boxes1[k, 0, 2] * L_f
            h0 = boxes1[k, 0, 3] * L_f
            x0 = boxes1[k, 0, 0] * L_f + frame.ox - 0.5 * w0
            y0 = boxes1[k, 0, 1] * L_f + frame.oy - 0.5 * h0
            pos_k = np.array([[x0, y0, w0, h0]], dtype=np.float64)
            _apply_stage_a_shape_lock(pos_k, area_arr, con_n, tpos)
            results.append([(float(row[0]), float(row[1]), float(row[2]), float(row[3])) for row in pos_k])
        return results

    dev = x1_canon.device
    dtype = torch.float32

    mask = torch.ones((K, n), device=dev, dtype=torch.bool)
    eff_a = base_item["eff_area_norm"][:n].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, n)
    is_prep = base_item["is_preplaced"][:n].to(device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)
    is_fix = base_item["is_fixed_shape"][:n].to(device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)
    fxy = base_item["fixed_xy_norm"][:n].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, n, 2)
    flr = base_item["fixed_log_r"][:n].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, n)
    fwh = base_item["fixed_wh_norm"][:n].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, n, 2)
    mib_free = base_item["mib_free_id"][:n].to(device=dev, dtype=torch.long).unsqueeze(0).expand(K, n)

    b2b_w = base_item["b2b_w_mat"][:n, :n].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, n, n)
    p2b_idx_1 = base_item["p2b_block_idx"].to(device=dev, dtype=torch.long)
    if p2b_idx_1.numel() > 0:
        P = int(p2b_idx_1.numel())
        p2b_idx = p2b_idx_1.clamp(0, n - 1).unsqueeze(0).expand(K, P)
        p2b_px = base_item["p2b_pin_xy_norm"][:, 0].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, P)
        p2b_py = base_item["p2b_pin_xy_norm"][:, 1].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, P)
        p2b_w = base_item["p2b_weight"].to(device=dev, dtype=dtype).unsqueeze(0).expand(K, P)
        has_p2b = True
    else:
        has_p2b = False

    eye_n = torch.eye(n, device=dev, dtype=torch.bool).unsqueeze(0)
    pair_bool = (~eye_n).expand(K, n, n)
    pair_f = pair_bool.to(dtype=dtype)
    tot_eff = eff_a.sum(dim=1).clamp_min(1e-4)

    # Opposite-side & corner-collision safe wall pinning masks
    bcode0 = base_item["boundary_code"][:n].to(dtype=torch.long).cpu().numpy()
    is_prep0 = con_n[:, 1] != 0
    mov0 = ~is_prep0
    can_L = ((bcode0 & 1) != 0) & ((bcode0 & 2) == 0) & mov0
    can_R = ((bcode0 & 2) != 0) & ((bcode0 & 1) == 0) & mov0
    can_T = ((bcode0 & 4) != 0) & ((bcode0 & 8) == 0) & mov0
    can_B = ((bcode0 & 8) != 0) & ((bcode0 & 4) == 0) & mov0

    # Ensure at most one movable block per corner pair is double-pinned to the same corner
    corner_seen: Dict[Tuple[int, int], int] = {}
    corner_order = np.argsort(-area_arr)
    for idx_c in corner_order:
        if not mov0[idx_c]:
            continue
        hx = 1 if can_L[idx_c] else (2 if can_R[idx_c] else 0)
        hy = 4 if can_T[idx_c] else (8 if can_B[idx_c] else 0)
        if hx != 0 and hy != 0:
            key_c = (hx, hy)
            if key_c in corner_seen:
                can_T[idx_c] = False
                can_B[idx_c] = False
            else:
                corner_seen[key_c] = int(idx_c)

    mov = torch.tensor(mov0, device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)
    m_L = torch.tensor(can_L, device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)
    m_R = torch.tensor(can_R, device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)
    m_T = torch.tensor(can_T, device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)
    m_B = torch.tensor(can_B, device=dev, dtype=torch.bool).unsqueeze(0).expand(K, n)

    # Exact float64 preplaced bounds mapped to canonical normalized coordinates
    prep_idx = np.flatnonzero(is_prep0)
    has_p = bool(prep_idx.size > 0 and tpos is not None)
    if has_p:
        assert tpos is not None
        px0_r = float(np.min(tpos[prep_idx, 0]))
        px1_r = float(np.max(tpos[prep_idx, 0] + tpos[prep_idx, 2]))
        py0_r = float(np.min(tpos[prep_idx, 1]))
        py1_r = float(np.max(tpos[prep_idx, 1] + tpos[prep_idx, 3]))
        p_xl = torch.full((K,), (px0_r - frame.ox) / L_f, device=dev, dtype=dtype)
        p_xr = torch.full((K,), (px1_r - frame.ox) / L_f, device=dev, dtype=dtype)
        p_yb = torch.full((K,), (py0_r - frame.oy) / L_f, device=dev, dtype=dtype)
        p_yt = torch.full((K,), (py1_r - frame.oy) / L_f, device=dev, dtype=dtype)
    else:
        p_xl = torch.zeros((K,), device=dev, dtype=dtype)
        p_xr = torch.zeros((K,), device=dev, dtype=dtype)
        p_yb = torch.zeros((K,), device=dev, dtype=dtype)
        p_yt = torch.zeros((K,), device=dev, dtype=dtype)

    x_init_k = x1_canon[:, :n, :].detach().to(device=dev, dtype=dtype)
    with torch.no_grad():
        xs0 = project_state(x_init_k, mask, is_prep, is_fix, fxy, flr, mib_free)
        b0 = state_to_norm_boxes(xs0, eff_a, is_fix, fwh, mask)
        xl0 = (b0[..., 0] - 0.5 * b0[..., 2]).min(dim=1).values
        xr0 = (b0[..., 0] + 0.5 * b0[..., 2]).max(dim=1).values
        yb0 = (b0[..., 1] - 0.5 * b0[..., 3]).min(dim=1).values
        yt0 = (b0[..., 1] + 0.5 * b0[..., 3]).max(dim=1).values
        if has_p:
            xl0 = torch.minimum(xl0, p_xl)
            xr0 = torch.maximum(xr0, p_xr)
            yb0 = torch.minimum(yb0, p_yb)
            yt0 = torch.maximum(yt0, p_yt)
        cx_w = 0.5 * (xl0 + xr0)
        cy_w = 0.5 * (yb0 + yt0)
        hw_w = 0.5 * (xr0 - xl0).clamp_min(1e-2) * 1.04
        hh_w = 0.5 * (yt0 - yb0).clamp_min(1e-2) * 1.04
        walls_init = torch.stack([cx_w - hw_w, cx_w + hw_w, cy_w - hh_w, cy_w + hh_w], dim=-1)
        if has_p:
            walls_init[:, 0] = torch.minimum(walls_init[:, 0], p_xl - 0.01)
            walls_init[:, 1] = torch.maximum(walls_init[:, 1], p_xr + 0.01)
            walls_init[:, 2] = torch.minimum(walls_init[:, 2], p_yb - 0.01)
            walls_init[:, 3] = torch.maximum(walls_init[:, 3], p_yt + 0.01)

        walls_fixed: Optional["torch.Tensor"] = None
        if wall_mode == "fixed":
            # Freeze the die at the raw ODE bbox (optionally relaxed by scale).
            sc = float(outline_scale)
            hx_f = 0.5 * (xr0 - xl0).clamp_min(1e-2) * sc
            hy_f = 0.5 * (yt0 - yb0).clamp_min(1e-2) * sc
            walls_fixed = torch.stack(
                [cx_w - hx_f, cx_w + hx_f, cy_w - hy_f, cy_w + hy_f], dim=-1
            )
            if has_p:
                walls_fixed[:, 0] = torch.minimum(walls_fixed[:, 0], p_xl)
                walls_fixed[:, 1] = torch.maximum(walls_fixed[:, 1], p_xr)
                walls_fixed[:, 2] = torch.minimum(walls_fixed[:, 2], p_yb)
                walls_fixed[:, 3] = torch.maximum(walls_fixed[:, 3], p_yt)

        bcx0, bcy0 = b0[..., 0], b0[..., 1]
        h_b2b0 = 0.5 * (
            b2b_w * ((bcx0.unsqueeze(2) - bcx0.unsqueeze(1)).abs() + (bcy0.unsqueeze(2) - bcy0.unsqueeze(1)).abs())
        ).sum(dim=(1, 2))
        if has_p2b:
            h_p2b0 = (
                p2b_w * ((torch.gather(bcx0, 1, p2b_idx) - p2b_px).abs() + (torch.gather(bcy0, 1, p2b_idx) - p2b_py).abs())
            ).sum(dim=1)
        else:
            h_p2b0 = torch.zeros((K,), device=dev, dtype=dtype)
        hpwl_scale = (h_b2b0 + h_p2b0).clamp_min(1e-4)

    # Precompute cluster index groups (identical across K canonical states)
    clust_id0 = base_item["cluster_id"][:n].long().cpu()
    clust_groups_idx: List[List[int]] = []
    max_c = int(clust_id0.max().item()) if clust_id0.numel() > 0 else 0
    for g in range(1, max_c + 1):
        g_members = torch.nonzero(clust_id0 == g, as_tuple=False).squeeze(-1).tolist()
        if len(g_members) >= 2:
            clust_groups_idx.append(g_members)

    x_param = xs0.clone().detach().requires_grad_(True)
    walls_param = walls_init.clone().detach().requires_grad_(wall_mode != "fixed")
    param_groups = [{"params": [x_param], "lr": lr_x}]
    if wall_mode != "fixed":
        param_groups.append({"params": [walls_param], "lr": lr_w})
    opt = torch.optim.Adam(param_groups)

    def _proj(xp: "torch.Tensor", wp: "torch.Tensor") -> Tuple["torch.Tensor", ...]:
        xs = project_state(xp, mask, is_prep, is_fix, fxy, flr, mib_free)
        boxes = state_to_norm_boxes(xs, eff_a, is_fix, fwh, mask)
        cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]

        max_w = w.max(dim=1).values
        max_h = h.max(dim=1).values
        if walls_fixed is not None:
            XL, XR, YB, YT = (walls_fixed[:, 0], walls_fixed[:, 1],
                              walls_fixed[:, 2], walls_fixed[:, 3])
        else:
            XL = torch.minimum(wp[:, 0], p_xl) if has_p else wp[:, 0]
            XR = torch.maximum(wp[:, 1], p_xr) if has_p else wp[:, 1]
            YB = torch.minimum(wp[:, 2], p_yb) if has_p else wp[:, 2]
            YT = torch.maximum(wp[:, 3], p_yt) if has_p else wp[:, 3]
        XR = torch.maximum(XR, XL + max_w + 1e-3)
        YT = torch.maximum(YT, YB + max_h + 1e-3)

        lo_x = XL[:, None] + 0.5 * w
        hi_x = XR[:, None] - 0.5 * w
        lo_y = YB[:, None] + 0.5 * h
        hi_y = YT[:, None] - 0.5 * h

        cx = torch.where(mov, torch.minimum(torch.maximum(cx, lo_x), hi_x), cx)
        cy = torch.where(mov, torch.minimum(torch.maximum(cy, lo_y), hi_y), cy)
        cx = torch.where(m_L, lo_x, cx)
        cx = torch.where(m_R, hi_x, cx)
        cy = torch.where(m_B, lo_y, cy)
        cy = torch.where(m_T, hi_y, cy)
        return cx, cy, w, h, XL, XR, YB, YT

    best_score = [float("inf")] * K
    best_boxes = [None] * K  # type: ignore[var-annotated]
    best_walls = [None] * K  # type: ignore[var-annotated]

    mst_b_t: Optional["torch.Tensor"] = None
    mst_u_t: Optional["torch.Tensor"] = None
    mst_v_t: Optional["torch.Tensor"] = None

    total_steps = max(1, int(n_steps))
    for step in range(total_steps):
        frac = step / float(max(1, total_steps - 1))
        lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr_x * lr_mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = lr_w * lr_mult

        opt.zero_grad(set_to_none=True)
        cx, cy, w, h, XL, XR, YB, YT = _proj(x_param, walls_param)

        # Uniform positive overlap margin across ALL pairs so clusters stay safely disjoint in Adam
        margin = 0.002 * (1.0 - 0.925 * frac)
        sep_x = (cx.unsqueeze(2) - cx.unsqueeze(1)).abs() - 0.5 * (w.unsqueeze(2) + w.unsqueeze(1))
        sep_y = (cy.unsqueeze(2) - cy.unsqueeze(1)).abs() - 0.5 * (h.unsqueeze(2) + h.unsqueeze(1))
        ov_x = F.relu(-sep_x + margin)
        ov_y = F.relu(-sep_y + margin)

        ov_area = 0.5 * (ov_x * ov_y * pair_f).sum(dim=(1, 2)) / tot_eff
        active_ov = ((ov_x > 0.0) & (ov_y > 0.0)).to(dtype=dtype) * pair_f
        ov_depth = 0.5 * (torch.minimum(ov_x, ov_y) * active_ov).sum(dim=(1, 2)) / float(n)

        wall_area = ((XR - XL) * (YT - YB)) / tot_eff

        h_b2b = 0.5 * (
            b2b_w * ((cx.unsqueeze(2) - cx.unsqueeze(1)).abs() + (cy.unsqueeze(2) - cy.unsqueeze(1)).abs())
        ).sum(dim=(1, 2))
        if has_p2b:
            h_p2b = (
                p2b_w * ((torch.gather(cx, 1, p2b_idx) - p2b_px).abs() + (torch.gather(cy, 1, p2b_idx) - p2b_py).abs())
            ).sum(dim=1)
        else:
            h_p2b = torch.zeros((K,), device=dev, dtype=dtype)
        hpwl_loss = (h_b2b + h_p2b) / hpwl_scale

        # Cached Prim MST cluster attraction (refreshed every 10 steps)
        if clust_groups_idx:
            gap_x = F.relu(sep_x)
            gap_y = F.relu(sep_y)
            e_eps = 0.01
            edge_c = torch.minimum(gap_x + F.relu(sep_y + e_eps), gap_y + F.relu(sep_x + e_eps))
            if step % 10 == 0 or mst_b_t is None:
                edge_cpu = edge_c.detach().cpu()
                b_list: List[int] = []
                u_list: List[int] = []
                v_list: List[int] = []
                for bk in range(K):
                    ec_k = edge_cpu[bk]
                    for g_members in clust_groups_idx:
                        idx_t = torch.tensor(g_members, dtype=torch.long)
                        sub_w = ec_k[idx_t][:, idx_t].tolist()
                        edges = _prim_mst_edges(sub_w)
                        for eu, ev_i in edges:
                            b_list.append(bk)
                            u_list.append(g_members[eu])
                            v_list.append(g_members[ev_i])
                if b_list:
                    mst_b_t = torch.tensor(b_list, device=dev, dtype=torch.long)
                    mst_u_t = torch.tensor(u_list, device=dev, dtype=torch.long)
                    mst_v_t = torch.tensor(v_list, device=dev, dtype=torch.long)
                else:
                    mst_b_t = torch.empty(0, device=dev, dtype=torch.long)
                    mst_u_t = torch.empty(0, device=dev, dtype=torch.long)
                    mst_v_t = torch.empty(0, device=dev, dtype=torch.long)

            if mst_b_t is not None and mst_b_t.numel() > 0:
                mst_vals = edge_c[mst_b_t, mst_u_t, mst_v_t]
                grp_loss = torch.zeros((K,), device=dev, dtype=dtype).scatter_add(0, mst_b_t, mst_vals)
            else:
                grp_loss = torch.zeros((K,), device=dev, dtype=dtype)
        else:
            grp_loss = torch.zeros((K,), device=dev, dtype=dtype)

        # Track best zero-overlap iterate in last 25% of optimization
        if frac >= 0.75:
            with torch.no_grad():
                ov_cnt_k = ((sep_x < -1e-5) & (sep_y < -1e-5) & pair_bool).sum(dim=(1, 2))
                score_k = wall_area + 0.5 * hpwl_loss
                cur_boxes_k = torch.stack([cx, cy, w, h], dim=-1)
                cur_walls_k = torch.stack([XL, XR, YB, YT], dim=-1)
                for bk in range(K):
                    if int(ov_cnt_k[bk].item()) == 0:
                        sc_v = float(score_k[bk].item())
                        if sc_v < best_score[bk]:
                            best_score[bk] = sc_v
                            best_boxes[bk] = cur_boxes_k[bk].detach().cpu().numpy()
                            best_walls[bk] = cur_walls_k[bk].detach().cpu().numpy()

        w_ov = 25.0 + 750.0 * (frac * frac)
        w_depth = 8.0 + 280.0 * (frac * frac)
        w_grp = 3.0 if frac < 0.75 else (3.0 - 2.5 * ((frac - 0.75) / 0.25))

        total_obj = (w_ov * ov_area + w_depth * ov_depth + 4.0 * wall_area + 2.5 * hpwl_loss + w_grp * grp_loss).sum()
        total_obj.backward()
        opt.step()

    with torch.no_grad():
        cx_f, cy_f, w_f, h_f, XL_f, XR_f, YB_f, YT_f = _proj(x_param, walls_param)
        fin_boxes_np = torch.stack([cx_f, cy_f, w_f, h_f], dim=-1).cpu().numpy()
        fin_walls_np = torch.stack([XL_f, XR_f, YB_f, YT_f], dim=-1).cpu().numpy()

    layouts: List[List[Tuple[float, float, float, float]]] = []
    for bk in range(K):
        b_norm = (best_boxes[bk] if best_boxes[bk] is not None else fin_boxes_np[bk]).astype(np.float64)
        w_norm = (best_walls[bk] if best_walls[bk] is not None else fin_walls_np[bk]).astype(np.float64)

        pos_k = np.empty((n, 4), dtype=np.float64)
        pos_k[:, 2] = b_norm[:, 2] * L_f
        pos_k[:, 3] = b_norm[:, 3] * L_f
        pos_k[:, 0] = b_norm[:, 0] * L_f + frame.ox - 0.5 * pos_k[:, 2]
        pos_k[:, 1] = b_norm[:, 1] * L_f + frame.oy - 0.5 * pos_k[:, 3]

        # Lock exact shapes in float64 first, then snap wall-pinned blocks to exact wall coordinates
        _apply_stage_a_shape_lock(pos_k, area_arr, con_n, tpos)
        xl_r = w_norm[0] * L_f + frame.ox
        xr_r = w_norm[1] * L_f + frame.ox
        yb_r = w_norm[2] * L_f + frame.oy
        yt_r = w_norm[3] * L_f + frame.oy
        if has_p:
            xl_r = min(xl_r, float(np.min(pos_k[prep_idx, 0])))
            xr_r = max(xr_r, float(np.max(pos_k[prep_idx, 0] + pos_k[prep_idx, 2])))
            yb_r = min(yb_r, float(np.min(pos_k[prep_idx, 1])))
            yt_r = max(yt_r, float(np.max(pos_k[prep_idx, 1] + pos_k[prep_idx, 3])))

        pos_k[can_L, 0] = xl_r
        pos_k[can_R, 0] = xr_r - pos_k[can_R, 2]
        pos_k[can_B, 1] = yb_r
        pos_k[can_T, 1] = yt_r - pos_k[can_T, 3]

        pos_k = _float64_post_polish(pos_k, area_arr, con_n, b2b_np, p2b_np, pins_np, tpos, s_die)
        layouts.append([(float(row[0]), float(row[1]), float(row[2]), float(row[3])) for row in pos_k])

    return layouts


def legalize_layout(
    raw_xywh: np.ndarray,
    area: np.ndarray,
    con: np.ndarray,
    b2b: np.ndarray,
    p2b: np.ndarray,
    pins: np.ndarray,
    target_pos: Optional[np.ndarray] = None,
    sa_steps: int = 0,
    rng: Optional[np.random.Generator] = None,
    order_mode: str = "auto",
) -> List[Tuple[float, float, float, float]]:
    """Topology-preserving legalizer guaranteeing 100% hard-constraint feasibility.

    Uses Stage A shape/hard-constraint lock, DiT-Guided Tight 2D Corner-Packing
    (``order_mode`` in ``{"auto", "bl", "bnd_wave"}``), Stage C exact fallback,
    Stage D cluster/boundary/compaction refinement, and optional Stage E local SA.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    pos = _to_numpy(raw_xywh, dtype=np.float64).copy()
    if pos.ndim == 1:
        pos = pos.reshape(-1, 4)
    n = pos.shape[0]
    if n == 0:
        return []

    area_arr, con_n, tpos = _normalize_con_and_tpos(n, area, con, target_pos)

    bad = ~np.isfinite(pos)
    if np.any(bad):
        pos[bad] = 0.0

    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)
    mib_col = con_n[:, 2].astype(np.int64)

    # -------------------------------------------------------------------------
    # Stage A: Shape & Hard-Constraint Lock
    # -------------------------------------------------------------------------
    is_preplaced, is_fixed_shape, mib_free_groups = _apply_stage_a_shape_lock(
        pos, area_arr, con_n, tpos
    )
    w = pos[:, 2].copy()
    h = pos[:, 3].copy()
    orig_cx = pos[:, 0] + 0.5 * w
    orig_cy = pos[:, 1] + 0.5 * h

    b_i, b_j, b_w = _extract_valid_b2b(b2b, n)
    p_b, px, py, p_w = _extract_valid_p2b(p2b, pins, n)

    pos_area = area_arr[area_arr > 0]
    tot_a = max(float(np.sum(w * h)), 1e-6)
    area_ref = max(float(np.sum(pos_area)) if pos_area.size > 0 else tot_a, 1e-6)
    init_ev = _PreparedEvaluator(
        n, area_arr, con_n, b2b, p2b, pins, tpos, 1.0, area_ref, unclamped=True
    )
    init_res = init_ev.eval(pos, check_ov=False, check_dims=False)
    ev = _PreparedEvaluator(
        n, area_arr, con_n, b2b, p2b, pins, tpos, max(init_res["hpwl"], 1e-6), area_ref, unclamped=True
    )

    # Check initial overlaps
    init_ov_count = 0
    init_ov_area = 0.0
    if n > 1:
        iu, ju = np.triu_indices(n, k=1)
        ov_x0 = np.minimum(pos[iu, 0] + pos[iu, 2], pos[ju, 0] + pos[ju, 2]) - np.maximum(pos[iu, 0], pos[ju, 0])
        ov_y0 = np.minimum(pos[iu, 1] + pos[iu, 3], pos[ju, 1] + pos[ju, 3]) - np.maximum(pos[iu, 1], pos[ju, 1])
        ov_m0 = (ov_x0 > 1e-6) & (ov_y0 > 1e-6)
        init_ov_count = int(np.sum(ov_m0))
        if init_ov_count > 0:
            init_ov_area = float(np.sum(ov_x0[ov_m0] * ov_y0[ov_m0]))

    def _finish_candidate(cand: np.ndarray) -> np.ndarray:
        if n > 1:
            iu_c, ju_c = np.triu_indices(n, k=1)
            ovx_c = np.minimum(cand[iu_c, 0] + cand[iu_c, 2], cand[ju_c, 0] + cand[ju_c, 2]) - np.maximum(cand[iu_c, 0], cand[ju_c, 0])
            ovy_c = np.minimum(cand[iu_c, 1] + cand[iu_c, 3], cand[ju_c, 1] + cand[ju_c, 3]) - np.maximum(cand[iu_c, 1], cand[ju_c, 1])
            if np.any((ovx_c > 1e-6) & (ovy_c > 1e-6)):
                _reinsert_overlapping_blocks(
                    cand, orig_cx, orig_cy, is_preplaced, clust_col,
                    b_i, b_j, b_w, p_b, px, py, p_w
                )
        _stage_d_refine(cand, ev, con_n, is_preplaced)
        return cand

    # -------------------------------------------------------------------------
    # Stage B / C / D: Fast Path or DiT-Guided Tight 2D Corner-Packing
    # -------------------------------------------------------------------------
    if init_ov_count == 0:
        _stage_d_refine(pos, ev, con_n, is_preplaced)
    elif order_mode in ("bl", "bnd_wave"):
        pos = _finish_candidate(
            _dit_guided_corner_pack(pos, is_preplaced, clust_col, bound_col, order_mode=order_mode)
        )
    else:
        cands: List[np.ndarray] = [
            _finish_candidate(
                _dit_guided_corner_pack(pos, is_preplaced, clust_col, bound_col, order_mode="bl")
            ),
            _finish_candidate(
                _dit_guided_corner_pack(pos, is_preplaced, clust_col, bound_col, order_mode="bnd_wave")
            ),
        ]
        if init_ov_count <= 15 and init_ov_area < 0.05 * tot_a:
            cand_iscg = pos.copy()
            _iscg_resolve_overlaps(cand_iscg, orig_cx, orig_cy, is_preplaced)
            cands.append(_finish_candidate(cand_iscg))

        best_cand = cands[0]
        best_key = (1, float("inf"))
        for c_arr in cands:
            c_ev = ev.eval(c_arr, check_ov=True, check_dims=False)
            key = (0 if c_ev["overlap_count"] == 0 else 1, c_ev["raw_cost"])
            if key < best_key:
                best_key = key
                best_cand = c_arr
        pos = best_cand

    # -------------------------------------------------------------------------
    # Stage E: Pure-Local SA Refinement
    # -------------------------------------------------------------------------
    if sa_steps > 0:
        pos = _stage_e_sa(
            pos, ev, area_arr, con_n,
            is_preplaced, is_fixed_shape, mib_free_groups, mib_col,
            sa_steps, rng
        )

    # -------------------------------------------------------------------------
    # Final Hard-Constraint Verification & Safety Fallback
    # -------------------------------------------------------------------------
    final_eval = ev.eval(pos, check_ov=True, check_dims=True)
    if final_eval["overlap_count"] > 0:
        _reinsert_overlapping_blocks(
            pos, orig_cx, orig_cy, is_preplaced, clust_col,
            b_i, b_j, b_w, p_b, px, py, p_w
        )

    return [(float(row[0]), float(row[1]), float(row[2]), float(row[3])) for row in pos]
