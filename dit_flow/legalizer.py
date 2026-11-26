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
from typing import Dict, List, Optional, Set, Tuple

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
) -> None:
    """Stage D: Cluster abutment snap, outer-bbox + inward compaction, and boundary flush snap."""
    n = pos.shape[0]
    if n <= 1:
        return

    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)
    cur_eval = ev.eval(pos, check_ov=False, check_dims=False)
    cur_raw = cur_eval["raw_cost"]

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
                if code & 1:
                    pin_xs = [obb_xmin]
                elif code & 2:
                    pin_xs = [obb_xmax - wi]
                else:
                    pin_xs = [xi]

                if code & 4:
                    pin_ys = [obb_ymax - hi]
                elif code & 8:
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
                    for cy_c in pin_ys:
                        if not _block_overlaps_any(
                            float(cx_c), float(cy_c), wi, hi, ox, oy, ow, oh, tol=1e-7
                        ):
                            cand_pairs.append((float(cx_c), float(cy_c)))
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
    """Stage E: Lightweight pure-local SA refinement on unclamped proxy preserving feasibility."""
    n = pos.shape[0]
    movable = np.flatnonzero(~is_preplaced)
    if sa_steps <= 0 or n == 0 or movable.size == 0:
        return pos

    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)
    soft_movable = np.flatnonzero((~is_preplaced) & (~is_fixed_shape) & (mib_col == 0))
    constrained_movable = np.flatnonzero((~is_preplaced) & ((clust_col > 0) | (bound_col > 0)))

    cur_eval = ev.eval(pos, check_ov=False, check_dims=False)
    cur_raw = cur_eval["raw_cost"]
    best_pos = pos.copy()
    best_raw = cur_raw

    t_start = 0.04
    t_end = 1e-4

    for step in range(sa_steps):
        frac = step / max(1, sa_steps - 1)
        temp = t_start * ((t_end / t_start) ** frac)
        r = float(rng.random())

        if r < 0.35:
            # Local translation
            idx = int(movable[int(rng.integers(0, movable.size))])
            scale = max(math.sqrt(max(cur_eval["bbox_area"], 1.0) / max(n, 1)), 1e-2) * 0.35
            dx = float(rng.normal(0.0, scale))
            dy = float(rng.normal(0.0, scale))
            old_x, old_y = pos[idx, 0], pos[idx, 1]
            nx, ny = old_x + dx, old_y + dy
            other = np.ones(n, dtype=bool)
            other[idx] = False
            if _block_overlaps_any(
                nx, ny, pos[idx, 2], pos[idx, 3],
                pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7
            ):
                continue
            pos[idx, 0] = nx
            pos[idx, 1] = ny
            new_eval = ev.eval(pos, check_ov=False, check_dims=False)
            delta = new_eval["raw_cost"] - cur_raw
            if delta <= 0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
                cur_raw = new_eval["raw_cost"]
                cur_eval = new_eval
                if cur_raw < best_raw:
                    best_raw = cur_raw
                    best_pos = pos.copy()
            else:
                pos[idx, 0] = old_x
                pos[idx, 1] = old_y

        elif r < 0.60 and movable.size >= 2:
            # Center swap
            i = int(movable[int(rng.integers(0, movable.size))])
            j = int(movable[int(rng.integers(0, movable.size))])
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
            delta = new_eval["raw_cost"] - cur_raw
            if delta <= 0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
                cur_raw = new_eval["raw_cost"]
                cur_eval = new_eval
                if cur_raw < best_raw:
                    best_raw = cur_raw
                    best_pos = pos.copy()
            else:
                pos[i] = old_i
                pos[j] = old_j

        elif r < 0.75:
            # 15% probability bbox-edge inward shrink move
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
                continue
            idx = int(outer_cands[int(rng.integers(0, outer_cands.size))])
            cent_x = float(np.mean(pos[:, 0] + 0.5 * pos[:, 2]))
            cent_y = float(np.mean(pos[:, 1] + 0.5 * pos[:, 3]))
            old_x, old_y = pos[idx, 0], pos[idx, 1]
            nx = _slide_inward_axis(pos, idx, cent_x, cent_y, axis=0) if (on_l[idx] or on_r[idx]) else old_x
            ny = _slide_inward_axis(pos, idx, cent_x, cent_y, axis=1) if (on_t[idx] or on_b[idx]) else old_y
            other = np.ones(n, dtype=bool)
            other[idx] = False
            if _block_overlaps_any(
                nx, ny, pos[idx, 2], pos[idx, 3],
                pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7
            ):
                continue
            pos[idx, 0] = nx
            pos[idx, 1] = ny
            new_eval = ev.eval(pos, check_ov=False, check_dims=False)
            delta = new_eval["raw_cost"] - cur_raw
            if delta <= 0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
                cur_raw = new_eval["raw_cost"]
                cur_eval = new_eval
                if cur_raw < best_raw:
                    best_raw = cur_raw
                    best_pos = pos.copy()
            else:
                pos[idx, 0] = old_x
                pos[idx, 1] = old_y

        elif r < 0.90 and (soft_movable.size > 0 or len(mib_free_groups) > 0):
            # Aspect ratio tweak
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
                delta = new_eval["raw_cost"] - cur_raw
                if delta <= 0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
                    cur_raw = new_eval["raw_cost"]
                    cur_eval = new_eval
                    if cur_raw < best_raw:
                        best_raw = cur_raw
                        best_pos = pos.copy()
                else:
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
                delta = new_eval["raw_cost"] - cur_raw
                if delta <= 0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
                    cur_raw = new_eval["raw_cost"]
                    cur_eval = new_eval
                    if cur_raw < best_raw:
                        best_raw = cur_raw
                        best_pos = pos.copy()
                else:
                    pos[idx] = old_row

        elif constrained_movable.size > 0:
            # Cluster / boundary targeted snap
            idx = int(constrained_movable[int(rng.integers(0, constrained_movable.size))])
            old_x, old_y = pos[idx, 0], pos[idx, 1]
            wi, hi = pos[idx, 2], pos[idx, 3]
            cid = int(clust_col[idx])
            bcode = int(bound_col[idx])
            nx, ny = old_x, old_y
            if cid > 0 and (bcode == 0 or rng.random() < 0.5):
                peers = np.flatnonzero(clust_col == cid)
                peers = peers[peers != idx]
                if peers.size == 0:
                    continue
                v = int(peers[int(rng.integers(0, peers.size))])
                xv, yv, wv, hv = pos[v]
                side = int(rng.integers(0, 4))
                min_ey = min(1e-3, 0.25 * min(hi, hv))
                min_ex = min(1e-3, 0.25 * min(wi, wv))
                if side == 0:
                    nx = xv - wi
                    ny = float(np.clip(old_y, yv - hi + min_ey, yv + hv - min_ey))
                elif side == 1:
                    nx = xv + wv
                    ny = float(np.clip(old_y, yv - hi + min_ey, yv + hv - min_ey))
                elif side == 2:
                    nx = float(np.clip(old_x, xv - wi + min_ex, xv + wv - min_ex))
                    ny = yv - hi
                else:
                    nx = float(np.clip(old_x, xv - wi + min_ex, xv + wv - min_ex))
                    ny = yv + hv
            elif bcode > 0:
                other = np.ones(n, dtype=bool)
                other[idx] = False
                ox, oy, ow, oh = pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3]
                if bcode & 1:
                    nx = float(np.min(ox))
                elif bcode & 2:
                    nx = float(np.max(ox + ow)) - wi
                if bcode & 4:
                    ny = float(np.max(oy + oh)) - hi
                elif bcode & 8:
                    ny = float(np.min(oy))
            else:
                continue

            other = np.ones(n, dtype=bool)
            other[idx] = False
            if _block_overlaps_any(
                nx, ny, wi, hi, pos[other, 0], pos[other, 1], pos[other, 2], pos[other, 3], tol=1e-7
            ):
                continue
            pos[idx, 0] = nx
            pos[idx, 1] = ny
            new_eval = ev.eval(pos, check_ov=False, check_dims=False)
            delta = new_eval["raw_cost"] - cur_raw
            if delta <= 0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-12)):
                cur_raw = new_eval["raw_cost"]
                cur_eval = new_eval
                if cur_raw < best_raw:
                    best_raw = cur_raw
                    best_pos = pos.copy()
            else:
                pos[idx, 0] = old_x
                pos[idx, 1] = old_y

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

    bad = ~np.isfinite(pos)
    if np.any(bad):
        pos[bad] = 0.0

    is_fixed = con_n[:, 0] != 0
    is_preplaced = con_n[:, 1] != 0
    mib_col = con_n[:, 2].astype(np.int64)
    clust_col = con_n[:, 3].astype(np.int64)
    bound_col = con_n[:, 4].astype(np.int64)

    # -------------------------------------------------------------------------
    # Stage A: Shape & Hard-Constraint Lock
    # -------------------------------------------------------------------------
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
                    w[grp_idx] = gw
                    h[grp_idx] = gh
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

    orig_cx = cx.copy()
    orig_cy = cy.copy()

    pos[:, 0] = cx - 0.5 * w
    pos[:, 1] = cy - 0.5 * h
    pos[:, 2] = w
    pos[:, 3] = h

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
