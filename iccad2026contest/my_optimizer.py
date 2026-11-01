#!/usr/bin/env python3
"""
ICCAD 2026 FloorSet - vanilla ML baseline optimizer.

Pipeline
--------
1. A 2-layer graph conv (ml_baseline/model.py) imitates the ground-truth
   solution: it predicts each block's normalized centre (x_hat, y_hat) and
   log aspect ratio log(w/h).
2. Shapes: soft blocks w=sqrt(a*r), h=sqrt(a/r) (area exact by construction);
   MIB groups share a single ratio; fixed/preplaced use exact target dims.
3. Placement: constructive, overlap-free-by-construction packing.
      * core  = preplaced + fixed + non-boundary blocks, packed with a
                bottom-left skyline guided by the predicted centres;
      * boundary-flagged blocks are then placed in thin bands around the
        core bbox so that each one touches its required bbox edge/corner.
   Preplaced blocks are immovable obstacles.
4. Self-check with the official check_overlap / check_area_tolerance /
   check_dimension_hard_constraints and a simple push-apart repair.
   Grouping (cluster) adjacency is intentionally NOT optimised in v1.

The evaluator imports this file from iccad2026contest/, so the checkpoint is
loaded via Path(__file__).parent.parent / "ml_baseline" / "model.pt".
"""
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "ml_baseline"))

from iccad2026_evaluate import (  # noqa: E402
    FloorplanOptimizer,
    check_overlap,
    check_area_tolerance,
    check_dimension_hard_constraints,
)

try:
    from model import FloorplanGNN, build_features  # noqa: E402
    _MODEL_IMPORT_OK = True
except Exception as _e:  # pragma: no cover
    _MODEL_IMPORT_OK = False
    FloorplanGNN = None

CKPT = _HERE.parent / "ml_baseline" / "model.pt"


# =============================================================================
# model inference
# =============================================================================
_MODEL_CACHE = {"net": None, "tried": False}


def _load_model():
    if _MODEL_CACHE["tried"]:
        return _MODEL_CACHE["net"]
    _MODEL_CACHE["tried"] = True
    if not _MODEL_IMPORT_OK or not CKPT.exists():
        return None
    try:
        ckpt = torch.load(CKPT, map_location="cpu")
        net = FloorplanGNN(in_dim=ckpt.get("in_dim", 12),
                           hidden=ckpt.get("hidden", 128))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _MODEL_CACHE["net"] = net
    except Exception as e:  # pragma: no cover
        print(f"[my_optimizer] failed to load checkpoint: {e}")
        _MODEL_CACHE["net"] = None
    return _MODEL_CACHE["net"]


@torch.no_grad()
def predict(area, con, b2b, p2b, pins):
    """Return (center [n,2] in [0,1], logr [n]).  Falls back to a heuristic."""
    n = area.shape[0]
    net = _load_model()
    if net is not None:
        x = torch.as_tensor(area, dtype=torch.float32).unsqueeze(0)
        c = torch.as_tensor(con, dtype=torch.float32).unsqueeze(0)
        b = torch.as_tensor(b2b, dtype=torch.float32).unsqueeze(0) if len(b2b) else torch.zeros(1, 0, 3)
        p = torch.as_tensor(p2b, dtype=torch.float32).unsqueeze(0) if len(p2b) else torch.zeros(1, 0, 3)
        pi = torch.as_tensor(pins, dtype=torch.float32).unsqueeze(0) if len(pins) else torch.zeros(1, 0, 2)
        mask = torch.ones(1, n, dtype=torch.bool)
        xf, adj, m = build_features(x, c, b, p, pi, mask)
        center, logr, _ = net(xf, adj, m)
        return center[0].numpy(), logr[0].numpy()

    # heuristic fallback (no checkpoint): pin-attraction centroid, square shape
    center = np.full((n, 2), 0.5, dtype=float)
    if len(pins) and len(p2b):
        pp = pins.astype(float)
        mn, mx = pp.min(0), pp.max(0)
        span = np.maximum(mx - mn, 1.0)
        wsum = np.zeros(n)
        wpos = np.zeros((n, 2))
        for e in p2b:
            pin_i, blk_i, w = int(e[0]), int(e[1]), float(e[2])
            if 0 <= blk_i < n and 0 <= pin_i < len(pp):
                wsum[blk_i] += w
                wpos[blk_i] += w * (pp[pin_i] - mn) / span
        ok = wsum > 1e-9
        center[ok] = wpos[ok] / wsum[ok, None]
    return center, np.zeros(n, dtype=float)


# =============================================================================
# packing helpers
# =============================================================================
def _bl_place(order, w, h, fixed_rects, target_x, target_y, W=None):
    """Width-constrained bottom-left packing guided by predicted targets.

    The layout has NO fixed outline, so a pure minimum-y greedy would lay
    every block in one infinite row.  We therefore clamp candidate x
    positions to [0, W - bw]; trying several W values and keeping the most
    compact result yields a near-square pack.

    fixed_rects: list of (x,y,w,h).  Returns dict idx -> (x,y,w,h).
    Guarantees no overlaps among returned blocks (touching allowed).

    实现：候选集合与 y 计算保持纯 Python 版逐位口径（向量化核心 +
    候选按 set 迭代序参与平局裁决，lexsort 稳定排序取首个最小），
    等价性由 experiments/packer_equiv.py 模糊比对保证。
    """
    placed = [(float(x), float(y), float(rw), float(rh))
              for (x, y, rw, rh) in fixed_rects]
    px_l = [p[0] for p in placed]
    py_l = [p[1] for p in placed]
    pw_l = [p[2] for p in placed]
    ph_l = [p[3] for p in placed]
    res = {}
    for idx in order:
        bw, bh = w[idx], h[idx]
        tx = target_x[idx]
        hi = None if W is None else max(0.0, W - bw)
        cands = {0.0, tx - bw / 2.0}
        if hi is not None:
            cands.add(hi)
        for (p_x, p_y, p_w, p_h) in placed:
            cands.add(p_x + p_w)
            cands.add(p_x - bw)
        # 保持 set 迭代序：平局时与原实现裁决一致
        cxs = np.array(list(cands))
        keep = cxs >= -1e-9                 # 原逻辑：负数候选直接跳过
        cxs = np.minimum(cxs, hi)[keep] if hi is not None else cxs[keep]
        if px_l:
            px = np.asarray(px_l)
            py = np.asarray(py_l)
            pw = np.asarray(pw_l)
            ph = np.asarray(ph_l)
            ov = (cxs[:, None] < (px + pw - 1e-9)[None, :]) & \
                 ((cxs[:, None] + bw) > (px + 1e-9)[None, :])
            y_arr = np.where(ov, (py + ph)[None, :], 0.0).max(axis=1)
        else:
            y_arr = np.zeros(len(cxs))
        # 字典序键 (round(y,9), |cx+bw/2-tx|)，lexsort 稳定取首个最小
        k1 = np.round(y_arr, 9)
        k2 = np.abs(cxs + bw / 2.0 - tx)
        k = np.lexsort((k2, k1))[0]
        cx, y = cxs[k], y_arr[k]
        res[idx] = (cx, y, bw, bh)
        placed.append((cx, y, bw, bh))
        px_l.append(cx)
        py_l.append(y)
        pw_l.append(bw)
        ph_l.append(bh)
    return res


def _bbox_area(res):
    if not res:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    xs0 = min(r[0] for r in res.values())
    ys0 = min(r[1] for r in res.values())
    xs1 = max(r[0] + r[2] for r in res.values())
    ys1 = max(r[1] + r[3] for r in res.values())
    return (xs1 - xs0) * (ys1 - ys0), xs0, ys0, xs1, ys1


def _first_fit(items, start, end, size_of, low_pin=(), high_pin=()):
    """1D first-fit packing along [start, end].

    items: list of idx.  size_of(idx)->length.  low_pin/high_pin: idx lists
    forced to the low/high end.  Returns idx -> position (start coordinate).
    """
    pos = {}
    ivs = []
    for idx in low_pin:
        s = start
        pos[idx] = s
        ivs.append((s, s + size_of(idx)))
    for idx in high_pin:
        s = end - size_of(idx)
        pos[idx] = s
        ivs.append((s, s + size_of(idx)))
    ivs.sort()
    for idx in items:
        ln = size_of(idx)
        cand = start
        for (a, b) in sorted(ivs):
            if cand + ln <= a + 1e-9:
                break
            cand = max(cand, b)
        pos[idx] = cand
        ivs.append((cand, cand + ln))
        ivs.sort()
    return pos


def _bands(n, w, h, bcode, core, cx0, cy0, cx1, cy1):
    """Place boundary-flagged blocks in thin bands around the core bbox."""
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
        elif left and right:
            in_top.append(i)          # full-width band at top
        else:
            in_top.append(i)

    Wl = max([w[i] for i in in_left], default=0.0)
    Wr = max([w[i] for i in in_right], default=0.0)
    Hb = max([h[i] for i in in_bottom], default=0.0)
    Ht = max([h[i] for i in in_top], default=0.0)
    xmin, xmax = cx0 - Wl, cx1 + Wr
    ymin, ymax = cy0 - Hb, cy1 + Ht

    pos = {}
    # ---- left / right vertical bands ----
    for side, lst, W in (("L", in_left, Wl), ("R", in_right, Wr)):
        low = [i for i in lst if (int(bcode[i]) & 8) and (int(bcode[i]) & 1 if side == "L" else int(bcode[i]) & 2)]
        high = [i for i in lst if (int(bcode[i]) & 4) and (int(bcode[i]) & 1 if side == "L" else int(bcode[i]) & 2)]
        others = [i for i in lst if i not in low and i not in high]
        ypos = _first_fit(others, ymin, ymax, lambda i: h[i], low_pin=low, high_pin=high)
        for i in lst:
            x = xmin if side == "L" else (xmax - w[i])
            pos[i] = (x, ypos[i], w[i], h[i])

    # ---- bottom / top horizontal bands ----
    for side, lst, H in (("B", in_bottom, Hb), ("T", in_top, Ht)):
        low = [i for i in lst if (int(bcode[i]) & 1)]
        high = [i for i in lst if (int(bcode[i]) & 2)]
        others = [i for i in lst if i not in low and i not in high]
        xpos = _first_fit(others, cx0, cx1, lambda i: w[i], low_pin=low, high_pin=high)
        for i in lst:
            y = ymin if side == "B" else (ymax - h[i])
            pos[i] = (xpos[i], y, w[i], h[i])
    return pos


def _push_apart(pos, w, h, iters=25, seed=0):
    """Simple overlap repair: push the later block up until no overlap.

    order 的洗牌用**局部** random.Random(seed)，同一输入永远得到同一结果。
    （原实现用全局 random.shuffle：Python 每进程用 OS 熵播种，导致评测
      结果跨进程漂移 2~3/100 个案例，且不可复现。）
    """
    import random
    rng = random.Random(seed)
    n = len(pos)
    for _ in range(iters):
        ov = 0
        for _sweep in range(3):
            order = list(range(n))
            rng.shuffle(order)
            for a_i in range(n):
                i = order[a_i]
                for j in range(n):
                    if i == j:
                        continue
                    xi, yi = pos[i][0], pos[i][1]
                    xj, yj = pos[j][0], pos[j][1]
                    ox = min(xi + w[i], xj + w[j]) - max(xi, xj)
                    oy = min(yi + h[i], yj + h[j]) - max(yi, yj)
                    if ox > 1e-6 and oy > 1e-6:
                        ov += 1
                        # push the one with the smaller y (upper one) further up
                        if yi >= yj:
                            pos[i] = (xi, yj + h[j] + 1e-6)
                        else:
                            pos[j] = (xj, yi + h[i] + 1e-6)
        if ov == 0:
            break
    return pos


# =============================================================================
# optimizer
# =============================================================================
class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        _load_model()

    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints,
              target_positions=None) -> List[Tuple[float, float, float, float]]:
        n = int(block_count)
        area = area_targets[:n].detach().cpu().numpy().astype(float)
        con = constraints[:n].detach().cpu().numpy().astype(float)
        b2b = b2b_connectivity.detach().cpu().numpy().astype(float) if b2b_connectivity is not None else np.zeros((0, 3))
        p2b = p2b_connectivity.detach().cpu().numpy().astype(float) if p2b_connectivity is not None else np.zeros((0, 3))
        pins = pins_pos.detach().cpu().numpy().astype(float) if pins_pos is not None else np.zeros((0, 2))
        if target_positions is not None:
            tp = target_positions[:n].detach().cpu().numpy().astype(float)
        else:
            tp = np.full((n, 4), -1.0)

        fixed = con[:, 0] != 0
        pre = con[:, 1] != 0
        mib = con[:, 2]
        bcode = con[:, 4].astype(int)

        # -- model prediction --
        center, logr = predict(area, con, b2b, p2b, pins)
        logr = np.asarray(logr, dtype=float).copy()

        # MIB groups share one aspect ratio.  If the group contains a
        # fixed-shape/preplaced member, its hard target dims must be used as
        # the shared shape: with equal member areas the soft members then
        # reproduce exactly the same (w, h), removing the MIB violation that
        # a model-predicted mean ratio would leave behind.
        for g in np.unique(mib[mib > 0]):
            m = mib == g
            hard = np.where(m & (fixed | pre))[0]
            if len(hard):
                j = int(hard[0])
                tw, th = float(tp[j, 2]), float(tp[j, 3])
                if tw > 0 and th > 0:
                    logr[m] = math.log(tw / th)
            elif m.sum() > 0:
                logr[m] = float(np.mean(logr[m]))

        r = np.clip(np.exp(logr), 0.05, 20.0)
        w = np.zeros(n)
        h = np.zeros(n)
        x = np.full(n, np.nan)
        y = np.full(n, np.nan)
        for i in range(n):
            if pre[i]:
                x[i], y[i], w[i], h[i] = tp[i]
            elif fixed[i]:
                w[i], h[i] = tp[i, 2], tp[i, 3]
            else:
                a = max(area[i], 1e-6)
                w[i] = math.sqrt(a * r[i])
                h[i] = math.sqrt(a / r[i])

        total_area = float(np.sum(w * h))
        est = math.sqrt(max(total_area, 1e-6))
        target_x = center[:, 0] * est
        target_y = center[:, 1] * est

        # -- core = preplaced + non-boundary --
        pre_idx = [i for i in range(n) if pre[i]]
        bnd_idx = [i for i in range(n) if bcode[i] != 0 and not pre[i]]
        core_ids = [i for i in range(n) if not pre[i] and bcode[i] == 0]
        core_set = set(core_ids) | set(pre_idx)

        clus = con[:, 3]
        # place cluster members contiguously to encourage grouping adjacency
        order = sorted(core_ids,
                       key=lambda i: (0 if clus[i] <= 0 else 1, clus[i],
                                      target_y[i], target_x[i]))
        fixed_rects = [(x[i], y[i], w[i], h[i]) for i in pre_idx]
        pre_xmax = max([x[i] + w[i] for i in pre_idx], default=0.0)
        pre_ymax = max([y[i] + h[i] for i in pre_idx], default=0.0)
        max_w = float(np.max(w)) if n else 1.0
        best = None
        for c in (0.75, 0.85, 0.95, 1.05, 1.2, 1.4, 1.65, 2.0):
            Wc = max(est * c, pre_xmax + 1e-6, max_w)
            r = _bl_place(order, w, h, fixed_rects, target_x, target_y, Wc)
            for i in pre_idx:
                r[i] = (x[i], y[i], w[i], h[i])
            a_val, xs0, ys0, xs1, ys1 = _bbox_area(r)
            if best is None or a_val < best[0]:
                best = (a_val, r, (xs0, ys0, xs1, ys1))
        _, res, (cx0, cy0, cx1, cy1) = best

        band = _bands(n, w, h, bcode, core_set, cx0, cy0, cx1, cy1)
        for i, rect in band.items():
            res[i] = rect

        # safety: any block not placed yet -> BL against everything placed
        missing = [i for i in range(n) if i not in res]
        if missing:
            placed_rects = list(res.values())
            extra = _bl_place(missing, w, h, placed_rects, target_x, target_y)
            res.update(extra)

        pos = [(float(res[i][0]), float(res[i][1]), float(res[i][2]), float(res[i][3]))
               for i in range(n)]

        # -- self-check + repair --
        pos = self._check_and_repair(pos, area, con, tp, fixed, pre, w, h)

        return [(float(px), float(py), float(pw), float(ph))
                for (px, py, pw, ph) in pos]

    # ------------------------------------------------------------------
    def _check_and_repair(self, pos, area, con, tp, fixed, pre, w, h):
        def violations(p):
            ov = check_overlap(p)
            skip = set(np.nonzero(fixed | pre)[0].tolist())
            av = check_area_tolerance(p, torch.as_tensor(area), skip_indices=skip)
            tp_t = torch.as_tensor(tp)
            dv = check_dimension_hard_constraints(
                p, [tuple(r) for r in tp.tolist()], torch.as_tensor(con),
                len(p))
            return ov, av, dv

        p = [(float(px), float(py), float(pw), float(ph)) for px, py, pw, ph in pos]
        ov, av, dv = violations(p)
        if ov == 0 and av == 0 and dv == 0:
            return p

        if ov > 0:
            arr = [(px, py) for px, py, _, _ in p]
            arr = _push_apart(arr, w, h)
            p = [(arr[i][0], arr[i][1], w[i], h[i]) for i in range(len(p))]
            ov, av, dv = violations(p)

        return p
