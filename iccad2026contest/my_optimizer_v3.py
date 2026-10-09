#!/usr/bin/env python3
"""
ICCAD 2026 FloorSet - v2 optimizer (search-side upgrade over v1).

Builds on v1 (my_optimizer.py) WITHOUT retraining the model:

  1. v1 ML prediction + width-constrained skyline packing = feasible base.
  2. Cluster-aware / local-search polish (SA) on soft blocks only:
       - shift toward b2b-neighbour centroid (HPWL), cluster centroid
         (grouping) or layout centroid (compaction)
       - rotate / aspect-nudge (area preserved)
       - swap two soft blocks' positions
       - cluster pull: move a member toward its cluster
       - component translate: rigidly move one connected component of a
         cluster toward the rest (directly attacks grouping components)
     Fixed blocks keep exact (w,h); preplaced blocks are immutable.

Internal objective mirrors the official cost:
  score = (1 + 0.5*(hpwl/hpwl0 + bbox_area/area0 - 2)) * exp(2*V_rel)
  V_rel = (grouping + boundary + mib) / n_soft, with grouping computed as
  Shapely unary_union connected-components - 1 per cluster (mirrored exactly:
  rectangles merge iff they overlap in area or share an edge of positive
  length; corner-touch does NOT merge).

Final result is self-checked with the official check_* functions and falls
back to the v1 layout if the polish ever regresses feasibility.
"""
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "ml_baseline"))

import my_optimizer as v1  # noqa: E402  (reuse model + base packer)
from iccad2026_evaluate import (  # noqa: E402
    FloorplanOptimizer,
    check_overlap,
    check_area_tolerance,
    check_dimension_hard_constraints,
)

EPS = 1e-6


# =============================================================================
# proxy terms (mirror official evaluate_solution semantics)
# =============================================================================
def _components(rect):
    """Number of connected components (overlap or positive-length shared edge)."""
    m = len(rect)
    if m <= 1:
        return m
    x, y, w, h = rect[:, 0], rect[:, 1], rect[:, 2], rect[:, 3]
    x1, y1 = x + w, y + h
    ox = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x[:, None], x[None, :])
    oy = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y[:, None], y[None, :])
    aov = np.clip(ox, 0, None) * np.clip(oy, 0, None)
    tv = (np.abs(x1[:, None] - x[None, :]) < EPS) | (np.abs(x[:, None] - x1[None, :]) < EPS)
    th = (np.abs(y1[:, None] - y[None, :]) < EPS) | (np.abs(y[:, None] - y1[None, :]) < EPS)
    conn = (aov > 1e-9) | (tv & (oy > EPS)) | (th & (ox > EPS))
    seen = np.zeros(m, dtype=bool)
    comps = 0
    for s in range(m):
        if seen[s]:
            continue
        comps += 1
        stack = [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            nbr = np.where(conn[u] & ~seen)[0]
            for v in nbr:
                seen[v] = True
                stack.append(int(v))
    return comps


def _group_excess(rect, clusters):
    e = 0
    for idxs in clusters:
        if len(idxs) > 1:
            e += _components(rect[idxs]) - 1
    return e


def _boundary_viol(x, y, w, h, bcode, bidx):
    v = 0
    if not bidx:
        return 0
    xmin, ymin = x.min(), y.min()
    xmax, ymax = (x + w).max(), (y + h).max()
    for i in bidx:
        c = bcode[i]
        ok = True
        if c & 1 and abs(x[i] - xmin) >= EPS:
            ok = False
        if c & 2 and abs(x[i] + w[i] - xmax) >= EPS:
            ok = False
        if c & 4 and abs(y[i] + h[i] - ymax) >= EPS:
            ok = False
        if c & 8 and abs(y[i] - ymin) >= EPS:
            ok = False
        if not ok:
            v += 1
    return v


def _mib_viol(w, h, mib_groups):
    v = 0
    for idxs in mib_groups:
        shapes = {(round(float(w[i]), 4), round(float(h[i]), 4)) for i in idxs}
        v += len(shapes) - 1
    return v


def _hpwl(cx, cy, bi, bj, bw, pi, pli, pw, ppx, ppy):
    a = 0.0
    if len(bi):
        a += float(np.sum(bw * (np.abs(cx[bi] - cx[bj]) + np.abs(cy[bi] - cy[bj]))))
    if len(pi):
        a += float(np.sum(pw * (np.abs(ppx[pi] - cx[pli]) + np.abs(ppy[pi] - cy[pli]))))
    return a


def _bbox_area(x, y, w, h):
    return float((x.max() + w[x.argmax()] - x.min())
                 * (y.max() + h[y.argmax()] - y.min())) if len(x) else 0.0


# =============================================================================
# optimizer
# =============================================================================
class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        v1._load_model()
        self._v1 = v1.MyOptimizer(verbose=verbose)
        self._v2 = None

    # ------------------------------------------------------------------
    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints,
              target_positions=None) -> List[Tuple[float, float, float, float]]:
        # Default: defer to the stable v2 algorithm (arms A/B/C are opt-in via
        # V3_ENABLE=1; all arms were evaluated on held-out data and did NOT
        # improve the official validation score, so they stay off by default).
        if os.environ.get("V3_ENABLE", "0") != "1":
            import my_optimizer_v2 as _v2mod
            if self._v2 is None:
                self._v2 = _v2mod.MyOptimizer(verbose=self.verbose)
            return self._v2.solve(block_count, area_targets, b2b_connectivity,
                                  p2b_connectivity, pins_pos, constraints,
                                  target_positions)
        n = int(block_count)
        # ---- v1 feasible base (also exact fallback) ----
        base = self._v1.solve(n, area_targets, b2b_connectivity, p2b_connectivity,
                              pins_pos, constraints, target_positions)
        best = [tuple(p) for p in base]
        try:
            polished = self._polish(
                n, area_targets, b2b_connectivity, p2b_connectivity, pins_pos,
                constraints, target_positions, base)
            if polished is not None:
                best = polished
        except Exception as e:  # pragma: no cover
            if self.verbose:
                print(f"[my_optimizer_v2] polish failed, using v1: {e}")
        return best

    # ------------------------------------------------------------------
    def _polish(self, n, area_targets, b2b, p2b, pins_t, constraints, tp_t,
                base):
        import os
        use_multi = os.environ.get("V3_MULTI", "0") == "1"
        seed_beta = float(os.environ.get("V3_SEED_W", "0.0"))
        seed_topk = float(os.environ.get("V3_SEED_TOPK", "0.10"))
        budget = min(18.0, 3.0 + 0.08 * n)

        area = area_targets[:n].detach().cpu().numpy().astype(float)
        con = constraints[:n].detach().cpu().numpy().astype(float)
        b2b_np = b2b.detach().cpu().numpy().astype(float) if b2b is not None else np.zeros((0, 3))
        p2b_np = p2b.detach().cpu().numpy().astype(float) if p2b is not None else np.zeros((0, 3))
        pins = pins_t.detach().cpu().numpy().astype(float) if pins_t is not None else np.zeros((0, 2))
        tp = tp_t[:n].detach().cpu().numpy().astype(float) if tp_t is not None else np.full((n, 4), -1.0)

        fixed = con[:, 0] != 0
        pre = con[:, 1] != 0
        soft = ~(fixed | pre)
        mibv = con[:, 2]
        clustv = con[:, 3]
        bcode = con[:, 4].astype(int)

        x = np.array([p[0] for p in base], dtype=float)
        y = np.array([p[1] for p in base], dtype=float)
        w = np.array([p[2] for p in base], dtype=float)
        h = np.array([p[3] for p in base], dtype=float)

        # ---- edge arrays ----
        bi = b2b_np[:, 0].astype(int) if len(b2b_np) else np.zeros(0, int)
        bj = b2b_np[:, 1].astype(int) if len(b2b_np) else np.zeros(0, int)
        bw = b2b_np[:, 2] if len(b2b_np) else np.zeros(0)
        pi = p2b_np[:, 0].astype(int) if len(p2b_np) else np.zeros(0, int)
        pli = p2b_np[:, 1].astype(int) if len(p2b_np) else np.zeros(0, int)
        pw = p2b_np[:, 2] if len(p2b_np) else np.zeros(0)
        ppx = pins[:, 0] if len(pins) else np.zeros(0)
        ppy = pins[:, 1] if len(pins) else np.zeros(0)

        nbrs = [[] for _ in range(n)]
        for e in range(len(bi)):
            nbrs[bi[e]].append((bj[e], bw[e]))
            nbrs[bj[e]].append((bi[e], bw[e]))

        clusters = []
        for g in np.unique(clustv[clustv > 0]):
            clusters.append(np.where(clustv == g)[0])
        mib_groups = []
        for g in np.unique(mibv[mibv > 0]):
            mib_groups.append(np.where(mibv == g)[0])
        bidx = [i for i in range(n) if bcode[i] != 0]

        n_soft = len(bidx) + sum(max(0, len(g) - 1) for g in mib_groups) \
            + sum(max(0, len(g) - 1) for g in clusters)

        cx, cy = x + w / 2, y + h / 2
        hpwl0 = max(_hpwl(cx, cy, bi, bj, bw, pi, pli, pw, ppx, ppy), 1e-6)
        area0 = max(_bbox_area(x, y, w, h), 1e-6)

        # ---- Arm C: interface seeds = top-K weighted b2b pairs ----
        if len(bw) > 0 and seed_beta > 0:
            thr = float(np.quantile(bw, 1.0 - seed_topk))
            m = bw >= thr
            seed_si, seed_sj, seed_sw = bi[m], bj[m], bw[m]
        else:
            seed_si = seed_sj = np.zeros(0, int)
            seed_sw = np.zeros(0)
        seed_wsum = max(float(seed_sw.sum()), 1e-9)

        def seed_pen(xx, yy, ww, hh):
            if len(seed_si) == 0:
                return 0.0
            xi, xj = xx[seed_si], xx[seed_sj]
            yi, yj = yy[seed_si], yy[seed_sj]
            wi, wj = ww[seed_si], ww[seed_sj]
            hi, hj = hh[seed_si], hh[seed_sj]
            xov = np.minimum(xi + wi, xj + wj) - np.maximum(xi, xj)
            yov = np.minimum(yi + hi, yj + hj) - np.maximum(yi, yj)
            ovl = (xov > 1e-6) & (yov > 1e-6)
            tv = ((np.abs(xi + wi - xj) < EPS) | (np.abs(xj + wj - xi) < EPS)) & (yov > EPS)
            th = ((np.abs(yi + hi - yj) < EPS) | (np.abs(yj + hj - yi) < EPS)) & (xov > EPS)
            adj = ovl | tv | th
            return float(np.sum(seed_sw * (1.0 - adj)) / seed_wsum)

        def score(xx, yy, ww, hh):
            cxx, cyy = xx + ww / 2, yy + hh / 2
            hp = _hpwl(cxx, cyy, bi, bj, bw, pi, pli, pw, ppx, ppy)
            ar = _bbox_area(xx, yy, ww, hh)
            v = _group_excess(np.stack([xx, yy, ww, hh], 1), clusters)
            v += _boundary_viol(xx, yy, ww, hh, bcode, bidx)
            v += _mib_viol(ww, hh, mib_groups)
            vrel = v / max(n_soft, 1)
            q = 1.0 + 0.5 * (hp / hpwl0 + ar / area0 - 2.0)
            s = q * math.exp(2.0 * vrel)
            if seed_beta > 0 and len(seed_si):
                s *= (1.0 + seed_beta * seed_pen(xx, yy, ww, hh))
            return s

        def overlaps(i, xx, yy, ww, hh):
            ox = np.minimum(xx + ww, x + w) - np.maximum(xx, x)
            oy = np.minimum(yy + hh, y + h) - np.maximum(yy, y)
            ov = (ox > 1e-6) & (oy > 1e-6)
            ov[i] = False
            return ov.any()

        soft_ids = np.where(soft)[0]
        if len(soft_ids) == 0:
            return None

        scale = math.sqrt(max(float(area.mean()), 1.0))
        base_score = score(x, y, w, h)

        # model-predicted physical targets (imitate GT layout)
        try:
            cen, _ = v1.predict(area, con, b2b_np, p2b_np, pins)
            bx0, by0 = x.min(), y.min()
            bx1, by1 = (x + w).max(), (y + h).max()
            pred_x = bx0 + cen[:, 0] * (bx1 - bx0)
            pred_y = by0 + cen[:, 1] * (by1 - by0)
        except Exception:
            pred_x = x + w / 2
            pred_y = y + h / 2

        # ---- build start states ----
        starts = [(x.copy(), y.copy(), w.copy(), h.copy(), "v1")]
        cf = self._pack_cluster_first(x, y, w, h, pre, bcode, clustv, area, lam=0.0)
        if cf is not None:
            cfx, cfy = cf
            if self._feasible([(float(cfx[i]), float(cfy[i]), float(w[i]), float(h[i]))
                               for i in range(n)], area, con, tp, fixed, pre):
                starts.append((cfx.copy(), cfy.copy(), w.copy(), h.copy(), "cf"))
        try:
            prx = (pred_x - w / 2).astype(float).copy()
            pry = (pred_y - h / 2).astype(float).copy()
            for i in range(n):
                if pre[i]:
                    prx[i], pry[i] = tp[i, 0], tp[i, 1]
            arr = v1._push_apart(list(zip(prx, pry)), w, h)
            ax = np.array([a[0] for a in arr])
            ay = np.array([a[1] for a in arr])
            if self._feasible([(float(ax[i]), float(ay[i]), float(w[i]), float(h[i]))
                               for i in range(n)], area, con, tp, fixed, pre):
                starts.append((ax.copy(), ay.copy(), w.copy(), h.copy(), "pred"))
        except Exception:
            pass
        # Arm B: boundary-shared clusters packed as edge strips (see _pack_edge)
        if os.environ.get("V3_ARM_B", "0") == "1":
            try:
                eb = self._pack_edge(x, y, w, h, pre, bcode, clustv, area)
                if eb is not None:
                    ebx, eby = eb
                    if self._feasible([(float(ebx[i]), float(eby[i]), float(w[i]), float(h[i]))
                                       for i in range(n)], area, con, tp, fixed, pre):
                        starts.append((ebx.copy(), eby.copy(), w.copy(), h.copy(), "edge"))
            except Exception:
                pass

        if not use_multi:
            starts = [min(starts, key=lambda s: score(s[0], s[1], s[2], s[3]))]

        # ---- Arm A: multi-start SA, split budget ----
        rng = np.random.default_rng(0)
        temp0, temp1 = 0.06, 0.004
        per_budget = budget / max(len(starts), 1)
        g_state = None
        g_score = None
        for sx0, sy0, sw0, sh0, _tag in starts:
            x = sx0.copy()
            y = sy0.copy()
            w = sw0.copy()
            h = sh0.copy()
            _mb = bcode if os.environ.get("V3_ARM_B", "0") == "1" else None
            x, y, w, h = self._merge_clusters(x, y, w, h, clusters, soft, n, _mb, pre)
            cur = score(x, y, w, h)
            best_state = (x.copy(), y.copy(), w.copy(), h.copy())
            best_score = cur
            t_start = time.time()
            t_end = t_start + per_budget
            span = max(0.1, per_budget)
            while time.time() < t_end:
                frac = min(1.0, (time.time() - t_start) / span)
                T = temp0 * (temp1 / temp0) ** frac
                i = int(soft_ids[rng.integers(len(soft_ids))])
                kind = rng.integers(0, 100)
                revert = None

                if kind < 55:  # directional shift
                    tx, ty, wtot = 0.0, 0.0, 0.0
                    if nbrs[i] and kind < 40:
                        for (j, ww) in nbrs[i]:
                            tx += ww * (x[j] + w[j] / 2)
                            ty += ww * (y[j] + h[j] / 2)
                            wtot += ww
                    if wtot > 0:
                        tx /= wtot
                        ty /= wtot
                    else:
                        tgt = None
                        for gi in clusters:
                            if i in gi:
                                tgt = gi
                                break
                        if tgt is None:
                            tx, ty = (x + w / 2).mean(), (y + h / 2).mean()
                        else:
                            tx = (x[tgt] + w[tgt] / 2).mean()
                            ty = (y[tgt] + h[tgt] / 2).mean()
                    dx, dy = tx - (x[i] + w[i] / 2), ty - (y[i] + h[i] / 2)
                    dist = math.hypot(dx, dy)
                    if dist < 1e-9:
                        continue
                    step = min(float(rng.uniform(0.12, 1.1)) * scale, dist)
                    nx = x[i] + dx / dist * step
                    ny = y[i] + dy / dist * step
                    if overlaps(i, nx, ny, w[i], h[i]):
                        continue
                    ox, oy = x[i], y[i]
                    x[i], y[i] = nx, ny
                    revert = ("xy", i, ox, oy)

                elif kind < 62:  # rotate
                    if w[i] < 1e-9:
                        continue
                    nw, nh = h[i], w[i]
                    if overlaps(i, x[i], y[i], nw, nh):
                        continue
                    ow, oh = w[i], h[i]
                    w[i], h[i] = nw, nh
                    revert = ("wh", i, ow, oh)

                elif kind < 76:  # aspect nudge (area preserved)
                    f = math.exp(float(rng.normal(0, 0.12)))
                    nw, nh = w[i] * f, h[i] / f
                    if overlaps(i, x[i], y[i], nw, nh):
                        continue
                    ow, oh = w[i], h[i]
                    w[i], h[i] = nw, nh
                    revert = ("wh", i, ow, oh)

                elif kind < 88:  # swap positions of two soft blocks
                    j = int(soft_ids[rng.integers(len(soft_ids))])
                    if j == i:
                        continue
                    xi, yi = x[i], y[i]
                    xi2, yi2 = x[j], y[j]
                    x[i], y[i] = xi2, yi2
                    x[j], y[j] = xi, yi
                    bad = False
                    for k in (i, j):
                        ox = np.minimum(x[k] + w[k], x + w) - np.maximum(x[k], x)
                        oy = np.minimum(y[k] + h[k], y + h) - np.maximum(y[k], y)
                        ov = (ox > 1e-6) & (oy > 1e-6)
                        ov[i] = False
                        ov[j] = False
                        if ov.any():
                            bad = True
                            break
                    if bad:
                        x[i], y[i] = xi, yi
                        x[j], y[j] = xi2, yi2
                        continue
                    revert = ("swap", i, j, xi, yi, xi2, yi2)

                else:  # cluster component translate
                    tgt = None
                    for gi in clusters:
                        if i in gi:
                            tgt = gi
                            break
                    if tgt is None or len(tgt) < 2:
                        continue
                    comps = self._comp_groups(np.stack([x, y, w, h], 1)[tgt])
                    if len(comps) <= 1:
                        continue
                    comp = comps[int(rng.integers(len(comps)))]
                    moved = [int(tgt[c]) for c in comp]
                    tx = (x[tgt] + w[tgt] / 2).mean()
                    ty = (y[tgt] + h[tgt] / 2).mean()
                    cxx = (x[moved] + w[moved] / 2).mean()
                    cyy = (y[moved] + h[moved] / 2).mean()
                    dx, dy = tx - cxx, ty - cyy
                    dist = math.hypot(dx, dy)
                    if dist < 1e-9:
                        continue
                    step = min(float(rng.uniform(0.15, 0.9)) * scale, dist)
                    ddx, ddy = dx / dist * step, dy / dist * step
                    ok = True
                    for j in moved:
                        if overlaps(j, x[j] + ddx, y[j] + ddy, w[j], h[j]):
                            ok = False
                            break
                    if not ok:
                        continue
                    for j in moved:
                        x[j] += ddx
                        y[j] += ddy
                    revert = ("comp", moved, ddx, ddy)

                ns = score(x, y, w, h)
                if ns < best_score:
                    best_score = ns
                    best_state = (x.copy(), y.copy(), w.copy(), h.copy())
                accept = ns <= cur or rng.random() < math.exp(-(ns - cur) / max(T, 1e-6))
                if accept:
                    cur = ns
                elif revert is not None:
                    self._revert(revert, x, y, w, h)

            if g_score is None or best_score < g_score:
                g_score = best_score
                g_state = best_state

        bx, by, bw_, bh = g_state
        if os.environ.get("V3_COMPACT", "0") == "1":
            kx, ky = self._compact(bx, by, bw_, bh, soft, bcode)
            if score(kx, ky, bw_, bh) < g_score:
                bx, by = kx, ky
                g_score = score(bx, by, bw_, bh)
        cand = [(float(bx[i]), float(by[i]), float(bw_[i]), float(bh[i])) for i in range(n)]
        if not self._feasible(cand, area, con, tp, fixed, pre):
            cand = self._repair(cand, area, con, tp, fixed, pre, bw_, bh)
        if not self._feasible(cand, area, con, tp, fixed, pre):
            return None
        if score(bx, by, bw_, bh) > base_score * 1.001:
            return None
        return cand

    # ------------------------------------------------------------------
    @staticmethod
    def _macro_shelf(mem, w, h, area):
        """Shelf-pack cluster members from x=0 (union is connected by
        construction: each row starts at x=0 and touches the row below)."""
        total = float(sum(area[i] for i in mem))
        best = None
        for c in (0.9, 1.1, 1.4, 1.9):
            Wg = max(math.sqrt(max(total, 1e-6)) * c, max(w[i] for i in mem))
            order = sorted(mem, key=lambda i: -h[i])
            xc = yc = rh = 0.0
            offs = {}
            for i in order:
                if xc > 0 and xc + w[i] > Wg + 1e-9:
                    yc += rh
                    xc = 0.0
                    rh = 0.0
                offs[i] = (xc, yc)
                xc += w[i]
                rh = max(rh, h[i])
            Wm = max(offs[i][0] + w[i] for i in mem)
            Hm = yc + rh
            if best is None or Wm * Hm < best[0]:
                best = (Wm * Hm, offs, Wm, Hm)
        return best

    def _macro_pack(self, mem, w, h, area):
        """Tighter alternative to shelf: width-constrained BL, accept only if
        the resulting union is a single connected component; else shelf."""
        total = float(sum(area[i] for i in mem))
        best = None
        for c in (0.85, 1.0, 1.2, 1.45, 1.8):
            W = max(math.sqrt(max(total, 1e-6)) * c, max(w[i] for i in mem))
            order = sorted(mem, key=lambda i: -h[i])
            res = v1._bl_place(order, w, h, [], np.zeros(len(w)), np.zeros(len(w)), W)
            ox = min(res[i][0] for i in mem)
            oy = min(res[i][1] for i in mem)
            rects = np.array([[res[i][0] - ox, res[i][1] - oy, w[i], h[i]]
                              for i in mem])
            if _components(rects) != 1:
                continue
            Wm = float((rects[:, 0] + rects[:, 2]).max())
            Hm = float((rects[:, 1] + rects[:, 3]).max())
            if best is None or Wm * Hm < best[0]:
                offs = {mem[k]: (float(rects[k, 0]), float(rects[k, 1]))
                        for k in range(len(mem))}
                best = (Wm * Hm, offs, Wm, Hm)
        if best is None:
            return self._macro_shelf(mem, w, h, area)
        return best

    @staticmethod
    def _bands_c(n, w, h, bcode, core, cx0, cy0, cx1, cy1, clustv):
        """v1._bands but stacks same-cluster members contiguously on each edge
        so boundary-flagged cluster members stay connected."""
        in_left, in_right, in_bottom, in_top = [], [], [], []
        for i in range(n):
            c = int(bcode[i])
            if c == 0 or i in core:
                continue
            left, right, top, bot = (c & 1), (c & 2), (c & 4), (c & 8)
            if left and not right:
                in_left.append(i)
            elif right and not left:
                in_right.append(i)
            elif bot and not top:
                in_bottom.append(i)
            elif top and not bot:
                in_top.append(i)
            else:
                in_top.append(i)
        Wl = max([w[i] for i in in_left], default=0.0)
        Wr = max([w[i] for i in in_right], default=0.0)
        Hb = max([h[i] for i in in_bottom], default=0.0)
        Ht = max([h[i] for i in in_top], default=0.0)
        xmin, xmax = cx0 - Wl, cx1 + Wr
        ymin, ymax = cy0 - Hb, cy1 + Ht
        pos = {}
        for side, lst in (("L", in_left), ("R", in_right)):
            low = [i for i in lst if (bcode[i] & 8)
                   and (bcode[i] & (1 if side == "L" else 2))]
            high = [i for i in lst if (bcode[i] & 4)
                    and (bcode[i] & (1 if side == "L" else 2))]
            others = [i for i in lst if i not in low and i not in high]
            others.sort(key=lambda i: (0 if clustv[i] <= 0 else 1,
                                       clustv[i], -h[i]))
            ypos = v1._first_fit(others, ymin, ymax, lambda i: h[i],
                                 low_pin=low, high_pin=high)
            for i in lst:
                xx = xmin if side == "L" else (xmax - w[i])
                pos[i] = (xx, ypos[i], w[i], h[i])
        for side, lst in (("B", in_bottom), ("T", in_top)):
            low = [i for i in lst if (bcode[i] & 1)]
            high = [i for i in lst if (bcode[i] & 2)]
            others = [i for i in lst if i not in low and i not in high]
            others.sort(key=lambda i: (0 if clustv[i] <= 0 else 1,
                                       clustv[i], -w[i]))
            xpos = v1._first_fit(others, cx0, cx1, lambda i: w[i],
                                 low_pin=low, high_pin=high)
            for i in lst:
                yy = ymin if side == "B" else (ymax - h[i])
                pos[i] = (xpos[i], yy, w[i], h[i])
        return pos

    @staticmethod
    def _bl_place_guided(order, w, h, fixed_rects, target_x, target_y, W, lam):
        """Skyline pick minimising y + lam*|centre - target_x|, so larger lam
        follows the model's predicted (GT-imitated) x positions more closely."""
        placed = [(float(x), float(y), float(rw), float(rh))
                  for (x, y, rw, rh) in fixed_rects]
        res = {}
        for idx in order:
            bw, bh = w[idx], h[idx]
            tx = target_x[idx]
            hi = max(0.0, W - bw)
            cands = {0.0, tx - bw / 2.0}
            for (px, py, pw, ph) in placed:
                cands.add(px + pw)
                cands.add(px - bw)
            best = None
            for cx in cands:
                if cx < -1e-9:
                    continue
                cx = min(cx, hi)
                y = 0.0
                for (px, py, pw, ph) in placed:
                    if cx < px + pw - 1e-9 and cx + bw > px + 1e-9:
                        y = max(y, py + ph)
                sc = y + lam * abs(cx + bw / 2.0 - tx)
                if best is None or sc < best[0]:
                    best = (sc, cx, y)
            if best is None:
                best = (0.0, 0.0, 0.0)
            _, cx, y = best
            res[idx] = (cx, y, bw, bh)
            placed.append((cx, y, bw, bh))
        return res

    def _pack_cluster_first(self, x0, y0, w, h, pre, bcode, clustv, area,
                            lam=0.0):
        """Pack clusters as connected macro-units, then skyline-place units.

        Returns (x, y) arrays for all blocks (boundary blocks via bands) or
        None.  Only positions change; w/h are untouched.
        """
        n = len(w)
        placed = {i: (x0[i], y0[i]) for i in range(n) if pre[i]}
        assigned = set(placed.keys())
        units = []
        for g in np.unique(clustv[clustv > 0]):
            mem = [int(i) for i in np.where(clustv == g)[0]
                   if not pre[i] and bcode[i] == 0]
            if len(mem) >= 2:
                _, offs, Wm, Hm = self._macro_pack(mem, w, h, area)
                units.append({"mem": mem, "offs": offs, "W": Wm, "H": Hm,
                              "tx": float(np.mean([x0[i] + w[i] / 2 for i in mem])),
                              "ty": float(np.mean([y0[i] + h[i] / 2 for i in mem]))})
                assigned.update(mem)
            elif len(mem) == 1:
                i = mem[0]
                units.append({"mem": [i], "offs": None, "W": w[i], "H": h[i],
                              "tx": x0[i] + w[i] / 2, "ty": y0[i] + h[i] / 2})
                assigned.add(i)
        for i in range(n):
            if pre[i] or bcode[i] != 0 or i in assigned:
                continue
            units.append({"mem": [i], "offs": None, "W": w[i], "H": h[i],
                          "tx": x0[i] + w[i] / 2, "ty": y0[i] + h[i] / 2})
        if not units:
            return None
        U = len(units)
        uw = np.array([u["W"] for u in units])
        uh = np.array([u["H"] for u in units])
        ux = np.array([u["tx"] for u in units])
        uy = np.array([u["ty"] for u in units])
        order = sorted(range(U), key=lambda k: (uy[k], ux[k]))
        pre_rects = [(x0[i], y0[i], w[i], h[i]) for i in range(n) if pre[i]]
        est = math.sqrt(max(float(area.sum()), 1e-6))
        maxu = float(max(uw.max(), uh.max(), 1e-6))
        best = None
        for c in (0.8, 0.95, 1.1, 1.3, 1.6, 2.0):
            W = max(est * c, maxu)
            res = (self._bl_place_guided(order, uw, uh, pre_rects, ux, uy, W, lam)
                   if lam > 0 else
                   v1._bl_place(order, uw, uh, pre_rects, ux, uy, W))
            xs, ys = {}, {}
            for k, u in enumerate(units):
                ox, oy = res[k][0], res[k][1]
                if u["offs"] is None:
                    i = u["mem"][0]
                    xs[i] = ox
                    ys[i] = oy
                else:
                    for i in u["mem"]:
                        dx, dy = u["offs"][i]
                        xs[i] = ox + dx
                        ys[i] = oy + dy
            core = set(xs.keys()) | set(placed.keys())
            prei = [i for i in range(n) if pre[i]]
            cx0 = min(list(xs.values()) + [x0[i] for i in prei])
            cy0 = min(list(ys.values()) + [y0[i] for i in prei])
            cx1 = max([xs[i] + w[i] for i in xs] + [x0[i] + w[i] for i in prei])
            cy1 = max([ys[i] + h[i] for i in ys] + [y0[i] + h[i] for i in prei])
            band = self._bands_c(n, w, h, bcode, core, cx0, cy0, cx1, cy1, clustv)
            for i, r in band.items():
                xs[i] = r[0]
                ys[i] = r[1]
            for i, (px, py) in placed.items():
                xs[i] = px
                ys[i] = py
            if len(xs) < n:
                continue
            xa = np.array([xs[i] for i in range(n)])
            ya = np.array([ys[i] for i in range(n)])
            bb = float((xa + w).max() - xa.min()) * float((ya + h).max() - ya.min())
            if best is None or bb < best[0]:
                best = (bb, xa, ya)
        if best is None:
            return None
        return best[1], best[2]

    # ------------------------------------------------------------------
    @staticmethod
    def _snap_boundary(x, y, w, h, bcode, bidx):
        """Move boundary-flagged blocks onto their required bbox edges when it
        does not create an overlap (reduces V_boundary)."""
        x, y = x.copy(), y.copy()
        for _ in range(3):
            xmin, ymin = x.min(), y.min()
            xmax, ymax = (x + w).max(), (y + h).max()
            moved = False
            for i in bidx:
                c = bcode[i]
                nx, ny = x[i], y[i]
                if c & 1:
                    nx = xmin
                elif c & 2:
                    nx = xmax - w[i]
                if c & 8:
                    ny = ymin
                elif c & 4:
                    ny = ymax - h[i]
                if abs(nx - x[i]) < 1e-12 and abs(ny - y[i]) < 1e-12:
                    continue
                ox = np.minimum(nx + w[i], x + w) - np.maximum(nx, x)
                oy = np.minimum(ny + h[i], y + h) - np.maximum(ny, y)
                ov = (ox > 1e-6) & (oy > 1e-6)
                ov[i] = False
                if not ov.any():
                    x[i], y[i] = nx, ny
                    moved = True
            if not moved:
                break
        return x, y

    # ------------------------------------------------------------------
    @staticmethod
    def _comp_groups(rect):
        m = len(rect)
        groups = []
        seen = np.zeros(m, dtype=bool)
        x, y, w, h = rect[:, 0], rect[:, 1], rect[:, 2], rect[:, 3]
        x1, y1 = x + w, y + h
        ox = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x[:, None], x[None, :])
        oy = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y[:, None], y[None, :])
        aov = np.clip(ox, 0, None) * np.clip(oy, 0, None)
        tv = (np.abs(x1[:, None] - x[None, :]) < EPS) | (np.abs(x[:, None] - x1[None, :]) < EPS)
        th = (np.abs(y1[:, None] - y[None, :]) < EPS) | (np.abs(y[:, None] - y1[None, :]) < EPS)
        conn = (aov > 1e-9) | (tv & (oy > EPS)) | (th & (ox > EPS))
        for s in range(m):
            if seen[s]:
                continue
            comp = []
            stack = [s]
            seen[s] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.where(conn[u] & ~seen)[0]:
                    seen[v] = True
                    stack.append(int(v))
            groups.append(comp)
        return groups

    @staticmethod
    def _revert(rev, x, y, w, h):
        if rev[0] == "xy":
            _, i, ox, oy = rev
            x[i], y[i] = ox, oy
        elif rev[0] == "wh":
            _, i, ow, oh = rev
            w[i], h[i] = ow, oh
        elif rev[0] == "swap":
            _, i, j, xi, yi, xj, yj = rev
            x[i], y[i], x[j], y[j] = xi, yi, xj, yj
        elif rev[0] == "comp":
            _, moved, ddx, ddy = rev
            for j in moved:
                x[j] -= ddx
                y[j] -= ddy

    @staticmethod
    def _merge_clusters(x, y, w, h, clusters, soft, n, bcode=None, pre=None):
        """Greedily translate cluster components toward their cluster centroid."""
        for tgt in clusters:
            if len(tgt) < 2:
                continue
            for _ in range(len(tgt)):
                rect = np.stack([x, y, w, h], 1)
                comps = MyOptimizer._comp_groups(rect[tgt])
                if len(comps) <= 1:
                    break
                # move every component except the largest toward the centroid
                order = sorted(range(len(comps)), key=lambda c: -len(comps[c]))
                big = [int(tgt[c]) for c in comps[order[0]]]
                cx = (x[big] + w[big] / 2).mean()
                cy = (y[big] + h[big] / 2).mean()
                progressed = False
                for c in order[1:]:
                    moved = [int(tgt[k]) for k in comps[c]]
                    if bcode is not None and any(int(bcode[k]) != 0 for k in moved):
                        continue
                    if pre is not None and any(bool(pre[k]) for k in moved):
                        continue
                    mx = (x[moved] + w[moved] / 2).mean()
                    my = (y[moved] + h[moved] / 2).mean()
                    dx, dy = cx - mx, cy - my
                    dist = math.hypot(dx, dy)
                    if dist < 1e-9:
                        continue
                    # step until it would overlap; binary-ish with shrinking step
                    for f in (1.0, 0.5, 0.25, 0.1):
                        ddx, ddy = dx * f, dy * f
                        ok = True
                        for j in moved:
                            nx = x[j] + ddx
                            ny = y[j] + ddy
                            ox = np.minimum(nx + w[j], x + w) - np.maximum(nx, x)
                            oy = np.minimum(ny + h[j], y + h) - np.maximum(ny, y)
                            ov = (ox > 1e-6) & (oy > 1e-6)
                            ov[moved] = False
                            if ov.any():
                                ok = False
                                break
                        if ok and (abs(ddx) + abs(ddy) > 1e-9):
                            for j in moved:
                                x[j] += ddx
                                y[j] += ddy
                            progressed = True
                            break
                if not progressed:
                    break
        return x, y, w, h

    @staticmethod
    def _feasible(cand, area, con, tp, fixed, pre):
        ov = check_overlap(cand)
        skip = set(np.nonzero(fixed | pre)[0].tolist())
        av = check_area_tolerance(cand, torch.as_tensor(area), skip_indices=skip)
        dv = check_dimension_hard_constraints(
            cand, [tuple(r) for r in tp.tolist()], torch.as_tensor(con), len(cand))
        return ov == 0 and av == 0 and dv == 0

    @staticmethod
    def _repair(cand, area, con, tp, fixed, pre, w, h):
        arr = [(p[0], p[1]) for p in cand]
        arr = v1._push_apart(arr, w, h)
        return [(arr[i][0], arr[i][1], w[i], h[i]) for i in range(len(cand))]

    @staticmethod
    def _compact(x, y, w, h, soft, bcode, iters=3):
        """Greedy left/down compaction of non-boundary soft blocks (reduces
        bbox area / HPWL); boundary blocks are left in place."""
        x, y = x.copy(), y.copy()
        order = np.where(soft)[0]

        def ov(i, nx, ny):
            ox = np.minimum(nx + w[i], x + w) - np.maximum(nx, x)
            oy = np.minimum(ny + h[i], y + h) - np.maximum(ny, y)
            o = (ox > 1e-6) & (oy > 1e-6)
            o[i] = False
            return o.any()

        for _ in range(iters):
            moved = False
            for i in order:
                if int(bcode[i]) != 0:
                    continue
                yov = (np.minimum(y[i] + h[i], y + h) - np.maximum(y[i], y)) > 1e-6
                cands = np.append(x[yov] + w[yov], 0.0)
                cands = np.sort(cands[cands <= x[i] - 1e-9])[::-1]
                for nx in cands:
                    if not ov(i, float(nx), y[i]):
                        x[i] = float(nx)
                        moved = True
                        break
                xov = (np.minimum(x[i] + w[i], x + w) - np.maximum(x[i], x)) > 1e-6
                cands = np.append(y[xov] + h[xov], 0.0)
                cands = np.sort(cands[cands <= y[i] - 1e-9])[::-1]
                for ny in cands:
                    if not ov(i, x[i], float(ny)):
                        y[i] = float(ny)
                        moved = True
                        break
            if not moved:
                break
        return x, y
