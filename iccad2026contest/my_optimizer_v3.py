#!/usr/bin/env python3
"""ICCAD 2026 FloorSet - v3 optimizer: B*-tree warm-start floorplanner.

Design (A2):
  1. Shape assignment first: soft area == area_target[i] exactly (1% tol),
     (w,h) from v1.predict log-aspect.  MIB groups forced to one (w,h)
     (their target areas are exactly equal, verified) -> mib violations 0.
  2. B*-tree representation: node i has left child (placed to its right) and
     right child (placed above); contour-based bottom-left packing guarantees
     no overlap by construction.
  3. Warm start from v1.predict centroids (reading order / shelf rows).
  4. Cluster rigid units: each cluster's members are shelf-packed edge-to-edge
     into one rigid node -> grouping violations 0 by construction.
  5. preplaced blocks are immovable contour obstacles; fixed-shape blocks are
     ordinary tree nodes (free position, exact dims).
  6. SA over {rotate node, detach/reattach subtree, swap two nodes}, full
     repack each move, v2's exact 'gt' proxy objective.
  7. O(n^2) no-overlap self-test on >=6 cases; final v2-style _feasible check
     with a safety fallback to v2 (and then v1 base).

Environment:
  FLOORSET_V3 = "0"      disable v3 entirely (fall back to v2)
  FLOORSET_V3_WARM = shelf|balanced   warm-start tree strategy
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

import my_optimizer as v1  # noqa: E402  (reuse model + v1 base/fallback)
from iccad2026_evaluate import (  # noqa: E402
    FloorplanOptimizer,
    check_overlap,
    check_area_tolerance,
    check_dimension_hard_constraints,
)

EPS = 1e-6
NEG = -1e18
INF = 1e18

FLOORSET_V3 = os.environ.get("FLOORSET_V3", "1")
FLOORSET_V3_WARM = os.environ.get("FLOORSET_V3_WARM", "auto")
FLOORSET_V3_BOUNDARY = os.environ.get("FLOORSET_V3_BOUNDARY", "1")


# =============================================================================
# proxy terms (identical semantics to v2)
# =============================================================================
def _components(rect):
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
            for v in np.where(conn[u] & ~seen)[0]:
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
    if not len(x):
        return 0.0
    return float((x.max() + w[x.argmax()] - x.min())
                 * (y.max() + h[y.argmax()] - y.min()))


def _max_overlap(X, Y, W, H):
    """Return (i, j, ox, oy) of the worst pairwise overlap, or None."""
    n = len(X)
    worst = None
    for i in range(n):
        ox = np.minimum(X[i] + W[i], X + W) - np.maximum(X[i], X)
        oy = np.minimum(Y[i] + H[i], Y + H) - np.maximum(Y[i], Y)
        ov = (ox > 1e-6) & (oy > 1e-6)
        ov[i] = False
        if ov.any():
            j = int(np.argmax(np.where(ov, np.minimum(ox, oy), 0.0)))
            if worst is None or min(ox[j], oy[j]) > worst[2]:
                worst = (i, j, float(ox[j]), float(oy[j]))
    return worst


def _overlaps_any(i, nx, ny, X, Y, W, H):
    ox = np.minimum(nx + W[i], X + W) - np.maximum(nx, X)
    oy = np.minimum(ny + H[i], Y + H) - np.maximum(ny, Y)
    ov = (ox > 1e-6) & (oy > 1e-6)
    ov[i] = False
    return bool(ov.any())


def _snap_boundary(X, Y, W, H, bcode, bidx, snapable):
    """Greedy pull of boundary-flagged singleton blocks onto their required
    outer edge (only if the move creates no overlap).  Cluster members and
    preplaced blocks are excluded (moving them would break grouping / the
    hard position constraint).  This is an ADDITION to the A2 design (see
    FLOORSET_V3_BOUNDARY)."""
    X = X.copy()
    Y = Y.copy()
    cand = [i for i in bidx if snapable[i]]
    if not cand:
        return X, Y
    for _ in range(8):
        xmin = float(X.min())
        ymin = float(Y.min())
        xmax = float((X + W).max())
        ymax = float((Y + H).max())
        changed = False
        for i in cand:
            c = int(bcode[i])
            targets = []
            if c & 1:
                targets.append((0, xmin))
            if c & 2:
                targets.append((0, xmax - W[i]))
            if c & 4:
                targets.append((1, ymax - H[i]))
            if c & 8:
                targets.append((1, ymin))
            for axis, t in targets:
                nx = t if axis == 0 else X[i]
                ny = t if axis == 1 else Y[i]
                if abs(nx - X[i]) < EPS and abs(ny - Y[i]) < EPS:
                    break
                if not _overlaps_any(i, nx, ny, X, Y, W, H):
                    X[i] = nx
                    Y[i] = ny
                    changed = True
                    break
        if not changed:
            break
    return X, Y


def _align_boundary(X, Y, W, H, units, unit_of, bcode, bidx, pre):
    """P1: pull boundary-violating blocks onto their target outer edge, moving
    a whole rigid unit when needed.  All translations stay inside the current
    bbox (targets use xmin/ymin/xmax/ymax) so bbox area is unchanged.  A block
    /unit is only moved if the landing position overlaps nothing.  Units whose
    boundary members demand opposite sides of the same axis are skipped."""
    X = X.copy()
    Y = Y.copy()
    xmin = float(X.min())
    ymin = float(Y.min())
    xmax = float((X + W).max())
    ymax = float((Y + H).max())

    def ov_any(i, nx, ny):
        ox = np.minimum(nx + W[i], X + W) - np.maximum(nx, X)
        oy = np.minimum(ny + H[i], Y + H) - np.maximum(ny, Y)
        o = (ox > 1e-6) & (oy > 1e-6)
        o[i] = False
        return bool(o.any())

    def sat(j, d):
        if d == 0:
            return abs(X[j] - xmin) < EPS
        if d == 1:
            return abs(X[j] + W[j] - xmax) < EPS
        if d == 2:
            return abs(Y[j] + H[j] - ymax) < EPS
        return abs(Y[j] - ymin) < EPS

    for i in bidx:
        if pre[i]:
            continue
        c = int(bcode[i])
        if c == 0:
            continue
        u = int(unit_of[i])
        mem = units[u] if u >= 0 else [i]
        needL = any(int(bcode[j]) & 1 for j in mem)
        needR = any(int(bcode[j]) & 2 for j in mem)
        needB = any(int(bcode[j]) & 8 for j in mem)
        needT = any(int(bcode[j]) & 4 for j in mem)
        dx = 0.0
        dy = 0.0
        if needL and needR:
            dx = 0.0  # opposite sides on x-axis -> cannot fix rigidly
        elif needL:
            for j in mem:
                if (int(bcode[j]) & 1) and not sat(j, 0):
                    dx = xmin - X[j]
                    break
        elif needR:
            for j in mem:
                if (int(bcode[j]) & 2) and not sat(j, 1):
                    dx = (xmax - W[j]) - X[j]
                    break
        if needB and needT:
            dy = 0.0
        elif needB:
            for j in mem:
                if (int(bcode[j]) & 8) and not sat(j, 3):
                    dy = ymin - Y[j]
                    break
        elif needT:
            for j in mem:
                if (int(bcode[j]) & 4) and not sat(j, 2):
                    dy = (ymax - H[j]) - Y[j]
                    break
        if abs(dx) < EPS and abs(dy) < EPS:
            continue
        ok = True
        for j in mem:
            if ov_any(j, X[j] + dx, Y[j] + dy):
                ok = False
                break
        if not ok:
            continue
        for j in mem:
            X[j] += dx
            Y[j] += dy
    return X, Y


# =============================================================================
# B*-tree
# =============================================================================
class _BStar:
    """B*-tree with contour bottom-left packing.

    Node payloads are rigid units (a single soft/fixed block or a whole
    cluster).  Rotation of a node swaps the unit's member (w,h) and rotates
    its internal offsets, keeping the union connected.
    """

    def __init__(self, members, dims0, offs0, pre_rects):
        self.members = [list(m) for m in members]
        self.dims0 = [np.asarray(d, dtype=float) for d in dims0]
        self.offs0 = [np.asarray(o, dtype=float) for o in offs0]
        self.W0 = np.array([float((o[:, 0] + d[:, 0]).max())
                            for o, d in zip(self.offs0, self.dims0)])
        self.H0 = np.array([float((o[:, 1] + d[:, 1]).max())
                            for o, d in zip(self.offs0, self.dims0)])
        self.pre_rects = list(pre_rects)
        self.M = len(self.members)
        self.L = np.full(self.M, -1, dtype=int)
        self.R = np.full(self.M, -1, dtype=int)
        self.P = np.full(self.M, -1, dtype=int)
        self.root = 0 if self.M else -1
        self.rot = np.zeros(self.M, dtype=bool)
        self.nw = self.W0.copy()
        self.nh = self.H0.copy()
        self.xu = np.zeros(self.M)
        self.yu = np.zeros(self.M)

    # -- contour helpers -------------------------------------------------
    @staticmethod
    def _query(segs, a, b):
        m = 0.0
        for x0, x1, h in segs:
            if x1 <= a:
                continue
            if x0 >= b:
                break
            if h > m:
                m = h
        return m

    @staticmethod
    def _raise(segs, a, b, H):
        if b <= a:
            return
        out = []
        for x0, x1, h in segs:
            if x1 <= a or x0 >= b:
                out.append((x0, x1, h))
                continue
            if x0 < a:
                out.append((x0, a, h))
            if x1 > b:
                out.append((b, x1, h))
        out.append((a, b, H))
        out.sort()
        merged = []
        for x0, x1, h in out:
            if merged and merged[-1][2] == h and abs(merged[-1][1] - x0) < 1e-9:
                merged[-1] = (merged[-1][0], x1, h)
            else:
                merged.append((x0, x1, h))
        segs[:] = merged

    # -- packing ---------------------------------------------------------
    def pack(self):
        segs = [(NEG, INF, 0.0)]
        for (px, py, pw, ph) in self.pre_rects:
            self._raise(segs, px, px + pw, py + ph)
        stack = [(self.root, 0.0)]
        while stack:
            v, xv = stack.pop()
            if v < 0:
                continue
            yv = self._query(segs, xv, xv + self.nw[v])
            self.xu[v] = xv
            self.yu[v] = yv
            self._raise(segs, xv, xv + self.nw[v], yv + self.nh[v])
            if self.R[v] >= 0:
                stack.append((self.R[v], xv))
            if self.L[v] >= 0:
                stack.append((self.L[v], xv + self.nw[v]))
        return self.xu, self.yu

    def member_dims(self, v):
        d = self.dims0[v]
        return d[:, ::-1] if self.rot[v] else d

    def member_offs(self, v):
        o = self.offs0[v]
        if not self.rot[v]:
            return o
        d = self.dims0[v]
        nx = self.H0[v] - (o[:, 1] + d[:, 1])
        ny = o[:, 0]
        return np.stack([nx, ny], axis=1)

    def rotate(self, v):
        self.rot[v] = not self.rot[v]
        self.nw[v], self.nh[v] = self.nh[v], self.nw[v]

    # -- structural ops --------------------------------------------------
    def subtree_nodes(self, v):
        out = []
        st = [v]
        while st:
            u = st.pop()
            out.append(u)
            if self.L[u] >= 0:
                st.append(self.L[u])
            if self.R[u] >= 0:
                st.append(self.R[u])
        return out

    def move_subtree(self, v, side, cand):
        """Detach subtree at v and reattach as `side` child of u in cand."""
        sub = set(self.subtree_nodes(v))
        pool = [u for u in cand if u not in sub]
        if side == 0:
            pool = [u for u in pool if self.L[u] == -1]
        else:
            pool = [u for u in pool if self.R[u] == -1]
        if not pool:
            return False
        u = pool[np.random.randint(len(pool))]
        p = self.P[v]
        if p >= 0:
            if self.L[p] == v:
                self.L[p] = -1
            elif self.R[p] == v:
                self.R[p] = -1
        if side == 0:
            self.L[u] = v
        else:
            self.R[u] = v
        self.P[v] = u
        return True

    def swap_payload(self, v, u):
        for attr in ("members", "dims0", "offs0"):
            a = getattr(self, attr)
            a[v], a[u] = a[u], a[v]
        self.W0[v], self.W0[u] = self.W0[u], self.W0[v]
        self.H0[v], self.H0[u] = self.H0[u], self.H0[v]
        self.nw[v], self.nw[u] = self.nw[u], self.nw[v]
        self.nh[v], self.nh[u] = self.nh[u], self.nh[v]
        self.rot[v], self.rot[u] = self.rot[u], self.rot[v]

    def snapshot(self):
        return (self.L.copy(), self.R.copy(), self.P.copy(), self.root,
                self.nw.copy(), self.nh.copy(), self.rot.copy(),
                list(self.members), list(self.dims0), list(self.offs0),
                self.W0.copy(), self.H0.copy())

    def restore(self, s):
        self.L[:] = s[0]
        self.R[:] = s[1]
        self.P[:] = s[2]
        self.root = s[3]
        self.nw[:] = s[4]
        self.nh[:] = s[5]
        self.rot[:] = s[6]
        self.members = list(s[7])
        self.dims0 = list(s[8])
        self.offs0 = list(s[9])
        self.W0[:] = s[10]
        self.H0[:] = s[11]


# =============================================================================
# optimizer
# =============================================================================
class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        v1._load_model()
        self._v1 = v1.MyOptimizer(verbose=verbose)
        self.dbg = {}
        self.dbg_init = {}
        self.used_v3 = False

    # ------------------------------------------------------------------
    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints,
              target_positions=None) -> List[Tuple[float, float, float, float]]:
        n = int(block_count)
        base = self._v1.solve(n, area_targets, b2b_connectivity, p2b_connectivity,
                              pins_pos, constraints, target_positions)
        best = [tuple(p) for p in base]
        if FLOORSET_V3 == "1":
            try:
                r = self._btree_solve(
                    n, area_targets, b2b_connectivity, p2b_connectivity,
                    pins_pos, constraints, target_positions, base)
                if r is not None:
                    return r
            except Exception as e:  # pragma: no cover
                if self.verbose:
                    print(f"[my_optimizer_v3] btree failed: {e}")
        # safety net: v2, then v1 base
        try:
            import my_optimizer_v2 as v2mod
            return v2mod.MyOptimizer(verbose=self.verbose).solve(
                n, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        except Exception:  # pragma: no cover
            return best

    # ------------------------------------------------------------------
    def _btree_solve(self, n, area_targets, b2b, p2b, pins_t, constraints,
                     tp_t, base):
        self.dbg = {}
        self.dbg_init = {}
        self.dbg_sa = {}
        self.dbg_repair = False
        self.used_v3 = False
        area = area_targets[:n].detach().cpu().numpy().astype(float)
        con = constraints[:n].detach().cpu().numpy().astype(float)
        b2b_np = b2b.detach().cpu().numpy().astype(float) if b2b is not None else np.zeros((0, 3))
        p2b_np = p2b.detach().cpu().numpy().astype(float) if p2b is not None else np.zeros((0, 3))
        pins = pins_t.detach().cpu().numpy().astype(float) if pins_t is not None else np.zeros((0, 2))
        tp = tp_t[:n].detach().cpu().numpy().astype(float) if tp_t is not None else np.full((n, 4), -1.0)

        fixed = con[:, 0] != 0
        pre = con[:, 1] != 0
        mibv = con[:, 2]
        clustv = con[:, 3]
        bcode = con[:, 4].astype(int)
        mibg = con[:, 2]

        clusters = [np.where(clustv == g)[0] for g in np.unique(clustv[clustv > 0])]
        cl_mib = [np.where(mibv == g)[0] for g in np.unique(mibv[mibv > 0])]
        bidx = [i for i in range(n) if bcode[i] != 0]
        n_soft = len(bidx) + sum(max(0, len(g) - 1) for g in cl_mib) \
            + sum(max(0, len(g) - 1) for g in clusters)

        # ---- edge arrays ----
        bi = b2b_np[:, 0].astype(int) if len(b2b_np) else np.zeros(0, int)
        bj = b2b_np[:, 1].astype(int) if len(b2b_np) else np.zeros(0, int)
        bw = b2b_np[:, 2] if len(b2b_np) else np.zeros(0)
        pi = p2b_np[:, 0].astype(int) if len(p2b_np) else np.zeros(0, int)
        pli = p2b_np[:, 1].astype(int) if len(p2b_np) else np.zeros(0, int)
        pw = p2b_np[:, 2] if len(p2b_np) else np.zeros(0)
        ppx = pins[:, 0] if len(pins) else np.zeros(0)
        ppy = pins[:, 1] if len(pins) else np.zeros(0)

        # ================= 1. shape assignment =================
        w = np.zeros(n)
        h = np.zeros(n)
        for i in range(n):
            if pre[i]:
                w[i], h[i] = tp[i, 2], tp[i, 3]
            elif fixed[i]:
                w[i], h[i] = tp[i, 2], tp[i, 3]
        try:
            cen, logr = v1.predict(area, con, b2b_np, p2b_np, pins)
            cen = np.asarray(cen, dtype=float)
            logr = np.asarray(logr, dtype=float).copy()
        except Exception:
            cen = np.full((n, 2), 0.5)
            logr = np.zeros(n)
        # MIB groups: identical (w,h)  (target areas are exactly equal)
        mib_done = np.zeros(n, dtype=bool)
        for g in cl_mib:
            fp = [i for i in g if fixed[i] or pre[i]]
            if fp:
                # fixed/preplaced members carry the exact GT shape; match them.
                wg = float(np.mean([w[i] for i in fp]))
                hg = float(np.mean([h[i] for i in fp]))
            else:
                a_bar = float(np.mean(area[g]))
                r = float(np.clip(math.exp(float(np.mean(logr[g]))), 0.05, 20.0))
                wg = math.sqrt(max(a_bar, 1e-9) * r)
                hg = math.sqrt(max(a_bar, 1e-9) / r)
            for i in g:
                if not (fixed[i] or pre[i]):
                    w[i], h[i] = wg, hg
                mib_done[i] = True
        for i in range(n):
            if fixed[i] or pre[i] or mib_done[i]:
                continue
            r = float(np.clip(math.exp(logr[i]), 0.05, 20.0))
            a = max(area[i], 1e-9)
            w[i] = math.sqrt(a * r)
            h[i] = math.sqrt(a / r)

        # ---- model-predicted physical positions (scale from v1 base bbox) ----
        bx = np.array([p[0] for p in base], dtype=float)
        by = np.array([p[1] for p in base], dtype=float)
        bw_ = np.array([p[2] for p in base], dtype=float)
        bh = np.array([p[3] for p in base], dtype=float)
        bx0, by0 = bx.min(), by.min()
        bx1, by1 = (bx + bw_).max(), (by + bh).max()
        pred_x = bx0 + cen[:, 0] * (bx1 - bx0)
        pred_y = by0 + cen[:, 1] * (by1 - by0)
        est = math.sqrt(max(float(area[area > 0].sum()), 1e-6))

        gt_area = max(float(area[area > 0].sum()), 1e-6)
        hpwl_ref = max(_hpwl(pred_x, pred_y, bi, bj, bw, pi, pli, pw, ppx, ppy), 1e-6)

        # ================= 2. build rigid units =================
        cl_of = -np.ones(n, dtype=int)
        for k, cl in enumerate(clusters):
            for i in cl:
                cl_of[i] = k
        frozen = np.zeros(n, dtype=bool)
        frozen_abs = {}
        node_members = []
        for cl in clusters:
            cl = [int(i) for i in cl]
            # preplaced members are immovable obstacles; the remaining members
            # (soft/fixed) are packed as one rigid tree unit.
            nonpre = [i for i in cl if not pre[i]]
            if nonpre:
                node_members.append(nonpre)
        for i in range(n):
            if cl_of[i] >= 0 or pre[i] or frozen[i]:
                continue
            node_members.append([i])
        M = len(node_members)

        members = []
        dims0 = []
        offs0 = []
        node_pred = np.zeros((M, 2))
        for v, mem in enumerate(node_members):
            members.append(mem)
            node_pred[v] = (pred_x[mem].mean(), pred_y[mem].mean())
            if len(mem) == 1:
                i = mem[0]
                dims0.append(np.array([[w[i], h[i]]]))
                offs0.append(np.array([[0.0, 0.0]]))
            else:
                md, mo, _, _ = self._shelf_unit(mem, w, h, pred_x, pred_y)
                dims0.append(md)
                offs0.append(mo)

        if M == 0:
            return None
        pre_rects = [(float(tp[i, 0]), float(tp[i, 1]), float(tp[i, 2]), float(tp[i, 3]))
                     for i in range(n) if pre[i]]
        for i in range(n):
            if frozen[i] and not pre[i]:
                pre_rects.append((frozen_abs[i][0], frozen_abs[i][1],
                                  float(w[i]), float(h[i])))

        # ================= 3. scoring closure =================
        def expand(tree):
            X = np.zeros(n)
            Y = np.zeros(n)
            W = np.zeros(n)
            H = np.zeros(n)
            for v in range(M):
                d = tree.member_dims(v)
                o = tree.member_offs(v)
                xv, yv = tree.xu[v], tree.yu[v]
                for k, gi in enumerate(tree.members[v]):
                    X[gi] = xv + o[k, 0]
                    Y[gi] = yv + o[k, 1]
                    W[gi] = d[k, 0]
                    H[gi] = d[k, 1]
            for i, (fx, fy) in frozen_abs.items():
                X[i], Y[i], W[i], H[i] = fx, fy, w[i], h[i]
            for i in range(n):
                if pre[i]:
                    X[i], Y[i], W[i], H[i] = tp[i, 0], tp[i, 1], tp[i, 2], tp[i, 3]
            return X, Y, W, H

        def evaluate(X, Y, W, H):
            cx, cy = X + W / 2, Y + H / 2
            hp = _hpwl(cx, cy, bi, bj, bw, pi, pli, pw, ppx, ppy)
            ar = _bbox_area(X, Y, W, H)
            gv = _group_excess(np.stack([X, Y, W, H], 1), clusters)
            bv = _boundary_viol(X, Y, W, H, bcode, bidx)
            mv = _mib_viol(W, H, cl_mib)
            v = gv + bv + mv
            vrel = v / max(n_soft, 1)
            hg = max(0.0, (hp - hpwl_ref) / hpwl_ref)
            ag = max(0.0, (ar - gt_area) / gt_area)
            q = 1.0 + 0.5 * (hg + ag)
            self.dbg = dict(hg=hg, ag=ag, vrel=vrel, hpwl=hp, bbox=ar,
                            n_soft=n_soft, viol=v, grp=gv, bnd=bv, mib=mv)
            return q * math.exp(2.0 * vrel)

        # ---- unit-level connectivity (BFS warm-start + directed SA move) ----
        unit_of = -np.ones(n, dtype=int)
        for v, mem in enumerate(node_members):
            for j in mem:
                unit_of[j] = v
        adj = {}
        deg = np.zeros(M)
        for a, b, wt in zip(bi, bj, bw):
            ua = int(unit_of[a])
            ub = int(unit_of[b])
            if ua < 0 or ub < 0 or ua == ub:
                continue
            adj.setdefault(ua, {})[ub] = adj.setdefault(ua, {}).get(ub, 0.0) + float(wt)
            adj.setdefault(ub, {})[ua] = adj.setdefault(ub, {}).get(ua, 0.0) + float(wt)
            deg[ua] += float(wt)
            deg[ub] += float(wt)
        nb = np.full(M, -1, dtype=int)
        for u in range(M):
            if adj.get(u):
                nb[u] = max(adj[u].items(), key=lambda kv: kv[1])[0]
        bfs_order = []
        seen = set()
        if M > 0:
            seed = int(np.argmax(deg)) if deg.max() > 0 else 0
            q = [seed]
            seen.add(seed)
            while q:
                x = q.pop(0)
                bfs_order.append(x)
                for y, _w in sorted(adj.get(x, {}).items(), key=lambda kv: -kv[1]):
                    if y not in seen:
                        seen.add(y)
                        q.append(y)
            for v in sorted(range(M), key=lambda v: -deg[v]):
                if v not in seen:
                    seen.add(v)
                    bfs_order.append(v)

        snapable = np.ones(n, dtype=bool)
        for cl in clusters:
            snapable[cl] = False
        snapable[pre] = False

        def improve_boundary(Xb, Yb, Wb, Hb, cur, tree):
            b0 = evaluate(Xb, Yb, Wb, Hb)
            v0 = self.dbg['vrel']
            g0 = self.dbg['grp']
            if FLOORSET_V3_BOUNDARY == "1":
                Xs, Ys = _snap_boundary(Xb, Yb, Wb, Hb, bcode, bidx, snapable)
                ss = evaluate(Xs, Ys, Wb, Hb)
                if ss < cur and self.dbg['grp'] <= g0 + 1e-12:
                    Xb, Yb, cur = Xs, Ys, ss
            units = [list(m) for m in tree.members]
            uof = -np.ones(n, dtype=int)
            for k, m in enumerate(units):
                for j in m:
                    uof[j] = k
            Xa, Ya = _align_boundary(Xb, Yb, Wb, Hb, units, uof, bcode, bidx, pre)
            if not (np.array_equal(Xa, Xb) and np.array_equal(Ya, Yb)):
                sa = evaluate(Xa, Ya, Wb, Hb)
                if (sa < cur and self.dbg['vrel'] <= v0 + 1e-12
                        and self.dbg['grp'] <= g0 + 1e-12):
                    Xb, Yb, cur = Xa, Ya, sa
            return Xb, Yb, Wb, Hb, cur

        # ================= 4. warm-start trees =================
        warm_kind = FLOORSET_V3_WARM
        cand_trees = []
        try:
            if warm_kind == "shelf":
                cand_trees += [(("shelf"), t) for t in self._build_trees(
                    "shelf", M, node_members, members, dims0, offs0, node_pred, pre_rects, est)]
            elif warm_kind == "balanced":
                cand_trees += [(("balanced"), t) for t in self._build_trees(
                    "balanced", M, node_members, members, dims0, offs0, node_pred, pre_rects, est)]
            else:  # auto: shelf + BFS, pick best initial score
                cand_trees += [(("shelf"), t) for t in self._build_trees(
                    "shelf", M, node_members, members, dims0, offs0, node_pred, pre_rects, est)]
                cand_trees += [(("bfs"), t) for t in self._build_trees(
                    "bfs", M, node_members, members, dims0, offs0, node_pred, pre_rects, est,
                    order=bfs_order)]
        except Exception:
            pass
        if not cand_trees:
            return None

        trees = []
        for kind, t in cand_trees:
            t.pack()
            X, Y, W, H = expand(t)
            s = evaluate(X, Y, W, H)
            trees.append((s, t, kind, self.dbg['hg']))
        trees.sort(key=lambda z: z[0])
        best_score, tree, bkind, _ = trees[0]
        tree.pack()
        Xb, Yb, Wb, Hb = expand(tree)
        evaluate(Xb, Yb, Wb, Hb)
        self.dbg_init = dict(self.dbg)
        self.dbg_init["hash"] = float(np.abs(np.round(Xb, 6)).sum())
        self.dbg_warm = [(k, round(h, 4)) for _s, _t, k, h in trees]
        best_pack = (Xb.copy(), Yb.copy(), Wb.copy(), Hb.copy())
        Xb, Yb, Wb, Hb, best_score = improve_boundary(Xb, Yb, Wb, Hb, best_score, tree)
        best_pack = (Xb.copy(), Yb.copy(), Wb.copy(), Hb.copy())
        self.dbg_init["bnd_after"] = self.dbg['bnd']

        # ================= 5. SA =================
        rng = np.random.default_rng(0)
        t_end = time.time() + min(18.0, 3.0 + 0.08 * n)
        temp0, temp1 = 0.06, 0.004
        t_start = time.time()
        span = max(0.1, t_end - t_start)
        cur = best_score

        def can_rotate(tree, v):
            return all((not fixed[i] and not pre[i] and int(mibg[i]) == 0)
                       for i in tree.members[v])

        while time.time() < t_end:
            frac = min(1.0, (time.time() - t_start) / span)
            T = temp0 * (temp1 / temp0) ** frac
            snap = tree.snapshot()
            kind = int(rng.integers(0, 100))
            moved = False
            if kind < 42:  # rotate a node (if no fixed/MIB member)
                v = int(rng.integers(M))
                if can_rotate(tree, v):
                    tree.rotate(v)
                    moved = True
            elif kind < 64:  # detach/reattach subtree (random parent)
                v = int(rng.integers(M))
                if v != tree.root:
                    side = int(rng.integers(2))
                    moved = tree.move_subtree(v, side, list(range(M)))
            elif kind < 80:  # swap payloads
                v = int(rng.integers(M))
                u = int(rng.integers(M))
                if v != u:
                    tree.swap_payload(v, u)
                    moved = True
            else:  # P3: HPWL-directed reattach toward strongest b2b neighbor
                v = int(rng.integers(M))
                u = int(nb[v]) if M > 0 else -1
                if u >= 0 and v != tree.root:
                    side = int(rng.integers(2))
                    moved = tree.move_subtree(v, side, [u])
                    if not moved:
                        moved = tree.move_subtree(v, 1 - side, [u])
            if not moved:
                tree.restore(snap)
                continue
            tree.pack()
            X, Y, W, H = expand(tree)
            if _max_overlap(X, Y, W, H) is not None:
                tree.restore(snap)
                continue
            ns = evaluate(X, Y, W, H)
            if ns < best_score:
                best_score = ns
                best_pack = (X.copy(), Y.copy(), W.copy(), H.copy())
            if ns <= cur or rng.random() < math.exp(-(ns - cur) / max(T, 1e-6)):
                cur = ns
            else:
                tree.restore(snap)

        Xb, Yb, Wb, Hb = best_pack
        best_score = evaluate(Xb, Yb, Wb, Hb)
        Xb, Yb, Wb, Hb, best_score = improve_boundary(Xb, Yb, Wb, Hb, best_score, tree)
        best_pack = (Xb.copy(), Yb.copy(), Wb.copy(), Hb.copy())

        # ================= 6. self-check + finalize =================
        ov = _max_overlap(Xb, Yb, Wb, Hb)
        if ov is not None:
            raise AssertionError(f"v3 overlap after repack: {ov}")

        cand = [(float(Xb[i]), float(Yb[i]), float(Wb[i]), float(Hb[i])) for i in range(n)]
        self.dbg_sa = dict(self.dbg)
        self.dbg_repair = False
        if not self._feasible(cand, area, con, tp, fixed, pre):
            cand = self._repair(cand, area, con, tp, fixed, pre, Wb, Hb)
            self.dbg_repair = True
        if not self._feasible(cand, area, con, tp, fixed, pre):
            return None
        self.used_v3 = True
        return cand

    # ------------------------------------------------------------------
    @staticmethod
    def _shelf_unit(mem, w, h, pred_x, pred_y):
        """Shelf-pack cluster members edge-to-edge from (0,0), zero gap.

        Rows start at x=0 and stack vertically -> the union is one connected
        component by construction (grouping violation 0).  Column width target
        is swept to minimise the unit bbox area (prefer a shape close to the
        predicted cluster outline).
        """
        total = float(sum(w[i] * h[i] for i in mem))
        best = None
        ar = 1.0
        ex = pred_x[mem].max() - pred_x[mem].min()
        ey = pred_y[mem].max() - pred_y[mem].min()
        if ex > 1e-9:
            ar = max(0.15, min(6.0, ey / ex))
        for c in (0.7, 0.85, 1.0, 1.15, 1.4, 1.7):
            Wt = max(math.sqrt(total) * c, max(w[i] for i in mem))
            order = sorted(mem, key=lambda i: -h[i])
            xc = yc = rh = best_w = 0.0
            offs = {}
            for i in order:
                if xc > 1e-9 and xc + w[i] > Wt + 1e-9:
                    best_w = max(best_w, xc)
                    yc += rh
                    xc = 0.0
                    rh = 0.0
                offs[i] = (xc, yc)
                xc += w[i]
                rh = max(rh, h[i])
            best_w = max(best_w, xc)
            yc += rh
            W, H = best_w, yc
            # prefer low bbox area, tie-break toward predicted aspect
            s = W * H + 0.05 * abs((H / max(W, 1e-9)) - ar) * W * H
            if best is None or s < best[0]:
                best = (s, offs, W, H)
        _, offs, W, H = best
        md = np.array([[w[i], h[i]] for i in mem])
        mo = np.array([offs[i] for i in mem])
        return md, mo, W, H

    # ------------------------------------------------------------------
    @staticmethod
    def _build_trees(kind, M, node_members, members, dims0, offs0, node_pred,
                     pre_rects, est, order=None):
        """Return candidate warm-start trees for `kind` in {"shelf","bfs",
        "balanced","both"} (a list).  `order` overrides the within-row fill
        order (used by BFS)."""
        out = []
        if kind in ("shelf", "bfs", "both"):
            if order is None:
                order = sorted(range(M), key=lambda v: (-node_pred[v, 1], node_pred[v, 0]))
            resort = kind != "bfs"
            for c in (0.9, 1.1, 1.4):
                tree = _BStar(members, dims0, offs0, pre_rects)
                L, R, P = tree.L, tree.R, tree.P
                L[:] = -1
                R[:] = -1
                P[:] = -1
                Wrow = max(est * c, 1.0)
                rows = []
                cur = []
                cw = 0.0
                for v in order:
                    wv = tree.nw[v]
                    if cur and cw + wv > Wrow:
                        rows.append(cur)
                        cur = []
                        cw = 0.0
                    cur.append(v)
                    cw += wv
                if cur:
                    rows.append(cur)
                if resort:
                    for r in rows:
                        r.sort(key=lambda v: node_pred[v, 0])
                for r in range(len(rows)):
                    row = rows[r]
                    for k in range(1, len(row)):
                        L[row[k - 1]] = row[k]
                        P[row[k]] = row[k - 1]
                    if r > 0:
                        R[rows[r - 1][0]] = row[0]
                        P[row[0]] = rows[r - 1][0]
                tree.root = rows[0][0]
                tree.L[:] = np.array([L[v] for v in range(M)])
                tree.R[:] = np.array([R[v] for v in range(M)])
                tree.P[:] = np.array([P[v] for v in range(M)])
                out.append(tree)
        if kind in ("balanced", "both"):
            tree = _BStar(members, dims0, offs0, pre_rects)
            L, R, P = tree.L, tree.R, tree.P
            L[:] = -1
            R[:] = -1
            P[:] = -1
            order = sorted(range(M), key=lambda v: node_pred[v, 0])

            def build(lo, hi):
                if lo >= hi:
                    return -1
                mid = (lo + hi) // 2
                v = order[mid]
                l = build(lo, mid)
                r = build(mid + 1, hi)
                L[v] = l
                R[v] = r
                if l >= 0:
                    P[l] = v
                if r >= 0:
                    P[r] = v
                return v

            root = build(0, M)
            tree.root = root if root >= 0 else 0
            out.append(tree)
        return out

    # ------------------------------------------------------------------
    def _feasible(self, cand, area, con, tp, fixed, pre):
        ov = check_overlap(cand)
        skip = set(np.nonzero(fixed | pre)[0].tolist())
        av = check_area_tolerance(cand, torch.as_tensor(area), skip_indices=skip)
        dv = check_dimension_hard_constraints(
            cand, [tuple(r) for r in tp.tolist()], torch.as_tensor(con), len(cand))
        self.dbg_feas = (ov, av, dv)
        return ov == 0 and av == 0 and dv == 0

    @staticmethod
    def _repair(cand, area, con, tp, fixed, pre, w, h):
        arr = [(p[0], p[1]) for p in cand]
        arr = v1._push_apart(arr, w, h)
        return [(arr[i][0], arr[i][1], w[i], h[i]) for i in range(len(cand))]


# =============================================================================
# self-test: O(n^2) no-overlap assertion on >= 6 validation cases
# =============================================================================
def _selftest():
    sys.path.insert(0, "/home/almalinux/Learning/CAD/FloorSet")
    from iccad2026_evaluate import ContestEvaluator  # noqa: E402
    ev = ContestEvaluator(data_path="/home/almalinux/Learning/CAD/FloorSet",
                          verbose=False)
    ev._load_dataset()
    ds = ev.dataset
    picks = [0, 19, 39, 59, 79, 99]
    opt = MyOptimizer(verbose=False)
    for idx in picks:
        sample = ds[idx]
        inputs, labels = sample["input"], sample["label"]
        area_target, b2b, p2b, pins, cons = inputs
        n = int((area_target != -1).sum().item())
        pos = opt.solve(n, area_target, b2b, p2b, pins, cons, None)
        X = np.array([p[0] for p in pos])
        Y = np.array([p[1] for p in pos])
        W = np.array([p[2] for p in pos])
        H = np.array([p[3] for p in pos])
        ov = _max_overlap(X, Y, W, H)
        assert ov is None, f"idx={idx} overlap {ov}"
        ar = np.sum(W * H)
        print(f"[selftest] idx={idx} n={n} no-overlap OK  bbox={_bbox_area(X, Y, W, H):.3f}")
    print("[selftest] all cases passed")


if __name__ == "__main__":
    _selftest()
