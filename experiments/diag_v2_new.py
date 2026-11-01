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

Internal objective mirrors the official cost (A1):
  score = (1 + 0.5*(max(0,hpwl_gap) + max(0,area_gap))) * exp(2*V_rel)
  hpwl_gap is relative to the ML-predicted GT-imitating layout's HPWL
  (the closest available estimate of the official GT hpwl_baseline, since
  the harness does not pass GT metrics into solve());
  area_gap is relative to sum(area_targets) == GT bbox area (partitions).
  FLOORSET_PROXY=base restores the historical self-referential objective
  (v1 base as reference, no clamping) for A/B auditing.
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
sys.path.insert(0, str(_HERE.parent / "iccad2026contest"))
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "ml_baseline"))

import my_optimizer as v1  # noqa: E402  (reuse model + base packer)
from iccad2026_evaluate import (  # noqa: E402
    FloorplanOptimizer,
    check_overlap,
    check_area_tolerance,
    check_dimension_hard_constraints,
    evaluate_solution,
)

EPS = 1e-6

# 诊断钩子：solve 结束后暴露最终布局的内部 proxy，供并行采样选择使用。
DIAG_ENABLED = False
DIAG_LAST_PROXY = None

# =========================================================================
# A1：SA 内部目标模式（环境变量开关，用于 A/B 审计）
#   "gt"   —— 新目标：镜像官方 cost。gap 相对 GT 参考且 clamp>=0
#            （area 参考 = 总面积，partition 性质下即 GT bbox area；
#             hpwl 参考 = ML 预测布局的 HPWL，即 solve 时可得的
#             最接近 GT 的估计）
#   "base" —— 旧目标：v1 base 自指参考（历史行为，仅作对照）
# =========================================================================
_PROXY_MODE = os.environ.get("FLOORSET_PROXY", "gt")

# SA 增量评分开关（profile 后引入，见 outputs/profile/）：
#   "1" —— SA 热循环用 _IncSA 增量评分（每次 move 只重算受影响块的
#          HPWL 边 / 所属 cluster 的连通性 / boundary / MIB）
#   "0" —— 退回每次 move 全量 score()（对照审计）
_INC_SA = os.environ.get("FLOORSET_V2_INC", "1")

# SA 每案例 wall-clock 预算（秒）；未设置则沿用旧公式 min(18, 3+0.08n)。
# 设计文档：design/速度项设计与标定方案.md
_TBUDGET = os.environ.get("FLOORSET_TIME_BUDGET", "")

# SA 每案例步数预算（正整数）。设置且合法时优先于 FLOORSET_TIME_BUDGET，
# 便于在固定 seed 下做确定性对照实验；未设置/非法值则沿用时间预算。
_SSTEPS = os.environ.get("FLOORSET_SA_STEPS", "")

# SA 轨迹追踪目录。设置后 SA 循环逐步写出 (it, best_score) 到
# <目录>/trace.jsonl，并在几何间隔 checkpoint（100, 200, 400, ...）把
# 当前 best_state 存为 <目录>/ckpt_<it>.npz（x/y/w/h 四数组）。
# 仅供 experiments/sa_trace.py 画质量-迭代次数曲线用；默认关闭、零开销。
_SA_TRACE = os.environ.get("FLOORSET_SA_TRACE", "")

# =========================================================================
# grouping 构造层修复开关（默认开启；设 "0" 可整体回退到修复前行为）
# =========================================================================
FLOORSET_GROUPING_REPAIR = os.environ.get("FLOORSET_GROUPING_REPAIR", "1")
# 终局（ribbon 之后）修复开关。并行采样时置 "0"：候选生成阶段不修复，
# 由包装器在选出唯一胜者后调用 final_repair() 修复一次，节省 K 倍开销。
FLOORSET_POST_RIBBON_REPAIR = os.environ.get(
    "FLOORSET_POST_RIBBON_REPAIR", "1")

# =========================================================================
# cluster 零间隙刚性单元开关（移植自 v3 的 _shelf_unit 机制；默认开启）。
# "1"   —— 构造层把每个 cluster(成员>=2) 的成员先排成零间隙 shelf 刚体，
#           整体放入 band/skyline 流程，SA 期间刚体成员禁止被单块 move 拆散；
# "0"   —— 完全回退到本开关引入前的行为。
# =========================================================================
FLOORSET_V2_RIGID_CLUSTER = os.environ.get("FLOORSET_V2_RIGID_CLUSTER", "1")
# 最终修复阶段用「跨边桥接」版 cluster 连通（构造阶段仍用保守版）；"0" 关闭。
FLOORSET_V2_BRIDGE_FINAL = os.environ.get("FLOORSET_V2_BRIDGE_FINAL", "0")
# 全局 ribbon 重排子开关（fresh skyline，可能撑大外框；受 proxy 门约束）。
# "1"(默认) —— 与局部修复一起作为构造候选；"0" —— 只用保 bbox 的局部修复。
FLOORSET_V2_EDGE_RIBBON_PACK = os.environ.get("FLOORSET_V2_EDGE_RIBBON_PACK", "1")

# =============================================================================
# 第三轮：edge-spanning ribbon 构造（P1）+ prediction-first 排序（P2）
# -----------------------------------------------------------------------------
# FLOORSET_V2_EDGE_RIBBON:
# "1"(默认) —— 对 boundary 成员分布在边上的 cluster，构造沿边的零间隙
#             ribbon（单边→贴边条，相邻双边→L 形转角），boundary 成员钉在
#             其要求的边上、其余成员零间隙桥接；作为独立构造候选，仅当
#             proxy cost 不升才采纳。
# "0"   —— 回退到第一轮 rigid cluster 行为。
# FLOORSET_V2_PRED_ORDER:
# "1"(默认) —— 增加一个按模型预测位置排序/定位的 cluster-first 构造候选。
# "0"   —— 不加该候选。
# =========================================================================
FLOORSET_V2_EDGE_RIBBON = os.environ.get("FLOORSET_V2_EDGE_RIBBON", "1")
FLOORSET_V2_PRED_ORDER = os.environ.get("FLOORSET_V2_PRED_ORDER", "1")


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
    # 计分器 iccad2026_evaluate.py evaluate_solution 用有序对
    # (round(w,4), round(h,4)) 判 distinct shapes——旋转 90° 算不同形状，
    # 必须严格镜像（utils.check_mib_const 的 shape-based 判法只用于 checker）。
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


def _has_overlap(x, y, w, h):
    """True if any pair of rectangles overlaps with positive area."""
    n = len(x)
    if n <= 1:
        return False
    x1, y1 = x + w, y + h
    ox = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x[:, None], x[None, :])
    oy = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y[:, None], y[None, :])
    ov = (ox > 1e-6) & (oy > 1e-6)
    np.fill_diagonal(ov, False)
    return bool(ov.any())


class _IncSA:
    """SA 热循环增量评分器（公式口径与 _polish 的 score() 完全一致）。

    约定：move 已 tentatively 施加到 x/y/w/h 之后才调用 propose(changed)；
    propose 只读缓存的旧分量与当前数组，返回 (ns, payload)，不修改任何
    状态；accept 时 commit(payload, changed) 同步缓存，reject 时无需回滚。
    构造候选 / 修复等低频路径仍用全量 score()，两条路径共享同一组底层
    helper（_components / _bbox_area / _hpwl），保证口径一致。

    增量规则：
      HPWL     —— 只重算 changed 块关联的 b2b 边与 p2b pin 项
      bbox     —— 全量向量化重算（O(n) 便宜，且必随新状态）
      grouping —— 只重算 changed 块所属 cluster 的连通分量
      boundary —— bbox 未变则只重算 changed 块；bbox 变了全量重算
      MIB      —— 只重算 changed 块所属组的 distinct 形状数
    """

    __slots__ = ("x", "y", "w", "h", "cx", "cy",
                 "clusters", "clust_of", "mib_groups", "mib_of",
                 "bcode", "bidx", "bstat", "bbox",
                 "b2b_of", "p2b_of", "bi", "bj", "bw",
                 "pi", "pli", "pw", "ppx", "ppy",
                 "hp", "cexc", "cexc_total", "bviol", "mexc", "mexc_total",
                 "n_soft", "hpwl_ref", "gt_area")

    def __init__(self, x, y, w, h, *, clusters, clust_of, mib_groups, mib_of,
                 bcode, bidx, b2b_of, p2b_of, bi, bj, bw, pi, pli, pw, ppx, ppy,
                 n_soft, hpwl_ref, gt_area):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.clusters, self.clust_of = clusters, clust_of
        self.mib_groups, self.mib_of = mib_groups, mib_of
        self.bcode, self.bidx = bcode, bidx
        self.b2b_of, self.p2b_of = b2b_of, p2b_of
        self.bi, self.bj, self.bw = bi, bj, bw
        self.pi, self.pli, self.pw = pi, pli, pw
        self.ppx, self.ppy = ppx, ppy
        self.n_soft = n_soft
        self.hpwl_ref, self.gt_area = hpwl_ref, gt_area
        # 已接受布局的派生缓存（propose 增量计算的"旧值"来源）
        self.cx = x + w / 2
        self.cy = y + h / 2
        # ---- 分量全量初始化（与全量 score 同口径）----
        self.hp = _hpwl(self.cx, self.cy, bi, bj, bw, pi, pli, pw, ppx, ppy)
        rect = np.stack([x, y, w, h], 1)
        self.cexc = []
        self.cexc_total = 0
        for g, idxs in enumerate(clusters):
            c = (_components(rect[idxs]) - 1) if len(idxs) > 1 else 0
            self.cexc.append(c)
            self.cexc_total += c
        self.mexc = []
        self.mexc_total = 0
        for idxs in mib_groups:
            shapes = {(round(float(w[i]), 4), round(float(h[i]), 4)) for i in idxs}
            m = len(shapes) - 1
            self.mexc.append(m)
            self.mexc_total += m
        self._recache_bbox_boundary()

    # ---- boundary helper：单块是否违反（bcode 位定义同 _boundary_viol）----
    def _bviol1(self, i, xmin, ymin, xmax, ymax):
        x, y, w, h = self.x, self.y, self.w, self.h
        c = self.bcode[i]
        if c & 1 and abs(x[i] - xmin) >= EPS:
            return 1
        if c & 2 and abs(x[i] + w[i] - xmax) >= EPS:
            return 1
        if c & 4 and abs(y[i] + h[i] - ymax) >= EPS:
            return 1
        if c & 8 and abs(y[i] - ymin) >= EPS:
            return 1
        return 0

    def _recache_bbox_boundary(self):
        x, y, w, h = self.x, self.y, self.w, self.h
        xmin, ymin = float(x.min()), float(y.min())
        xmax, ymax = float((x + w).max()), float((y + h).max())
        self.bbox = (xmin, ymin, xmax, ymax)
        self.bstat = np.zeros(len(x), dtype=np.int8)
        v = 0
        for i in self.bidx:
            nv = self._bviol1(i, xmin, ymin, xmax, ymax)
            self.bstat[i] = nv
            v += nv
        self.bviol = v

    def value(self):
        """当前已接受布局的 proxy 分（供一致性自检）。"""
        return self.propose(())[0]

    def propose(self, changed):
        """对 tentative 新状态算 proxy 分；返回 (ns, payload)，不修改状态。"""
        x, y, w, h = self.x, self.y, self.w, self.h
        cx = x + w / 2
        cy = y + h / 2
        changed = list(changed)
        # ---- HPWL 增量 ----
        hp = self.hp
        edges = set()
        rows = []
        for i in changed:
            edges.update(self.b2b_of[i])
            rows.extend(self.p2b_of[i])
        if edges:
            ocx, ocy = self.cx, self.cy
            for e in edges:
                a, b = self.bi[e], self.bj[e]
                hp -= self.bw[e] * (abs(ocx[a] - ocx[b]) + abs(ocy[a] - ocy[b]))
            for e in edges:
                a, b = self.bi[e], self.bj[e]
                hp += self.bw[e] * (abs(cx[a] - cx[b]) + abs(cy[a] - cy[b]))
        if rows:
            ocx, ocy = self.cx, self.cy
            for r in rows:
                t = self.pli[r]
                pk = self.pi[r]
                hp -= self.pw[r] * (abs(self.ppx[pk] - ocx[t])
                                    + abs(self.ppy[pk] - ocy[t]))
            for r in rows:
                t = self.pli[r]
                pk = self.pi[r]
                hp += self.pw[r] * (abs(self.ppx[pk] - cx[t])
                                    + abs(self.ppy[pk] - cy[t]))
        # ---- bbox area：全量（向量化 O(n)，便宜）----
        ar = _bbox_area(x, y, w, h)
        # ---- grouping：只重算 touched cluster ----
        gs = sorted({self.clust_of[i] for i in changed if i in self.clust_of})
        cexc_delta = []
        cexc_total = self.cexc_total
        for g in gs:
            idxs = self.clusters[g]
            if len(idxs) > 1:
                rect = np.stack([x[idxs], y[idxs], w[idxs], h[idxs]], 1)
                new = _components(rect) - 1
            else:
                new = 0
            cexc_delta.append((g, new))
            cexc_total += new - self.cexc[g]
        # ---- boundary ----
        xmin, ymin = float(x.min()), float(y.min())
        xmax, ymax = float((x + w).max()), float((y + h).max())
        bstat_upd = []           # (i, new_v)，仅记录变化的块
        if (xmin, ymin, xmax, ymax) == self.bbox:
            # bbox 参考未变：未被移动的 boundary 块状态不可能变化
            bviol = self.bviol
            for i in changed:
                if self.bcode[i]:
                    nv = self._bviol1(i, xmin, ymin, xmax, ymax)
                    if nv != self.bstat[i]:
                        bviol += nv - self.bstat[i]
                        bstat_upd.append((i, nv))
        else:
            bviol = 0
            for i in self.bidx:
                nv = self._bviol1(i, xmin, ymin, xmax, ymax)
                bviol += nv
                if nv != self.bstat[i]:
                    bstat_upd.append((i, nv))
        # ---- MIB：只重算 touched 组 ----
        ms = sorted({self.mib_of[i] for i in changed if i in self.mib_of})
        mexc_delta = []
        mexc_total = self.mexc_total
        for g in ms:
            idxs = self.mib_groups[g]
            shapes = {(round(float(w[i]), 4), round(float(h[i]), 4)) for i in idxs}
            new = len(shapes) - 1
            mexc_delta.append((g, new))
            mexc_total += new - self.mexc[g]
        # ---- 汇总（口径 = score() 的 gt 模式）----
        v = cexc_total + bviol + mexc_total
        vrel = v / max(self.n_soft, 1)
        hg = max(0.0, (hp - self.hpwl_ref) / self.hpwl_ref)
        ag = max(0.0, (ar - self.gt_area) / self.gt_area)
        ns = (1.0 + 0.5 * (hg + ag)) * math.exp(2.0 * vrel)
        payload = (hp, cexc_delta, cexc_total, bviol, bstat_upd,
                   mexc_delta, mexc_total, (xmin, ymin, xmax, ymax))
        return ns, payload

    def commit(self, payload, changed):
        """接受 move 后同步缓存。"""
        hp, cexc_delta, cexc_total, bviol, bstat_upd, mexc_delta, \
            mexc_total, bbox = payload
        self.hp = hp
        for g, new in cexc_delta:
            self.cexc[g] = new
        self.cexc_total = cexc_total
        self.bviol = bviol
        for i, nv in bstat_upd:
            self.bstat[i] = nv
        for g, new in mexc_delta:
            self.mexc[g] = new
        self.mexc_total = mexc_total
        self.bbox = bbox
        # 旧中心缓存同步：只有 changed 块的数组条目被修改过
        x, y, w, h = self.x, self.y, self.w, self.h
        idx = np.asarray(changed, dtype=int)
        self.cx[idx] = x[idx] + w[idx] / 2
        self.cy[idx] = y[idx] + h[idx] / 2


# =============================================================================
# optimizer
# =============================================================================
class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        v1._load_model()
        self._v1 = v1.MyOptimizer(verbose=verbose)

    # ------------------------------------------------------------------
    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints,
              target_positions=None) -> List[Tuple[float, float, float, float]]:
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
    def final_repair(self, block_count, area_targets, b2b_connectivity,
                     p2b_connectivity, pins_pos, constraints,
                     target_positions=None, positions=None):
        """Post-selection cluster repair on already chosen positions.

        Used by the parallel-sampling wrapper when candidate generation runs
        with FLOORSET_POST_RIBBON_REPAIR=0: only the winning candidate is
        repaired, so the K-fold repair cost disappears.  Returns the original
        positions unless the repaired layout stays hard-feasible."""
        if positions is None or FLOORSET_GROUPING_REPAIR != "1":
            return positions
        n = int(block_count)
        try:
            con = constraints[:n].detach().cpu().numpy().astype(float)
            area = area_targets[:n].detach().cpu().numpy().astype(float)
            tp = (target_positions[:n].detach().cpu().numpy().astype(float)
                  if target_positions is not None else np.full((n, 4), -1.0))
            x = np.array([p[0] for p in positions], dtype=float)
            y = np.array([p[1] for p in positions], dtype=float)
            w = np.array([p[2] for p in positions], dtype=float)
            h = np.array([p[3] for p in positions], dtype=float)
            clusters = [np.where(con[:, 3] == g)[0]
                        for g in np.unique(con[:, 3][con[:, 3] > 0])]
            pre = con[:, 1] != 0
            fixed = con[:, 0] != 0
            tp_t = (target_positions if target_positions is not None
                    else torch.full((n, 4), -1.0))
            for _ in range(2):
                if not self._repair_grouping(
                        x, y, w, h, clusters, pre, constraints, area_targets,
                        b2b_connectivity, p2b_connectivity, pins_pos, tp_t,
                        bridge=(FLOORSET_V2_BRIDGE_FINAL == "1")):
                    break
            cand = [(float(x[i]), float(y[i]), float(w[i]), float(h[i]))
                    for i in range(n)]
            if self._feasible(cand, area, con, tp, fixed, pre):
                return cand
        except Exception:
            pass
        return positions

    # ------------------------------------------------------------------
    def _polish(self, n, area_targets, b2b, p2b, pins_t, constraints, tp_t,
                base):
        global DIAG_LAST_PROXY
        DIAG_LAST_PROXY = None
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

        # neighbour lists for the HPWL-directed shift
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

        # ---- 增量评分器所需的索引结构（O(1) 反查，替代每次线性扫 clusters）----
        clust_of = {}
        for g, idxs in enumerate(clusters):
            for i in idxs:
                clust_of[int(i)] = g
        mib_of = {}
        for g, idxs in enumerate(mib_groups):
            for i in idxs:
                mib_of[int(i)] = g
        b2b_of = [[] for _ in range(n)]
        for e in range(len(bi)):
            b2b_of[bi[e]].append(e)
            b2b_of[bj[e]].append(e)
        p2b_of = [[] for _ in range(n)]
        for r in range(len(pi)):
            p2b_of[pli[r]].append(r)

        rect = np.stack([x, y, w, h], 1)
        cx, cy = x + w / 2, y + h / 2
        hpwl0 = _hpwl(cx, cy, bi, bj, bw, pi, pli, pw, ppx, ppy)
        # base 自指参考（旧 "base" 模式用；经验上搜索地形更平缓，
        # 但与官方 cost 的 GT 参考方向可能相反）
        area0 = max(_bbox_area(x, y, w, h), 1e-6)
        hpwl0 = max(hpwl0, 1e-6)
        # A1："gt" 模式的 GT 参考。area 用总面积 —— partition 性质下
        # GT bbox area == sum(area_targets)，可从输入精确重构；
        # hpwl 用 ML 预测的 GT 模仿布局的 HPWL（harness 不把 GT metrics
        # 传入 solve()，这是最接近官方 hpwl_baseline 的可得估计）。
        gt_area = max(float(area.sum()), 1e-6)

        # model-predicted physical targets (imitate GT layout)：提前计算，
        # 既供 directed moves / 第三起始布局使用，也供 hpwl_ref 使用
        try:
            cen, _ = v1.predict(area, con, b2b_np, p2b_np, pins)
            bx0, by0 = x.min(), y.min()
            bx1, by1 = (x + w).max(), (y + h).max()
            pred_x = bx0 + cen[:, 0] * (bx1 - bx0)
            pred_y = by0 + cen[:, 1] * (by1 - by0)
        except Exception:
            pred_x = x + w / 2
            pred_y = y + h / 2
        hpwl_ref = max(_hpwl(pred_x, pred_y, bi, bj, bw, pi, pli, pw, ppx, ppy), 1e-6)

        def score(xx, yy, ww, hh):
            cxx, cyy = xx + ww / 2, yy + hh / 2
            hp = _hpwl(cxx, cyy, bi, bj, bw, pi, pli, pw, ppx, ppy)
            ar = _bbox_area(xx, yy, ww, hh)
            v = _group_excess(np.stack([xx, yy, ww, hh], 1), clusters)
            v += _boundary_viol(xx, yy, ww, hh, bcode, bidx)
            v += _mib_viol(ww, hh, mib_groups)
            vrel = v / max(n_soft, 1)
            if _PROXY_MODE == "gt":
                # 镜像官方 cost：相对 GT 参考的 gap，且 clamp>=0
                # （官方对 beat GT 不奖励，见 evaluate_solution）
                hg = max(0.0, (hp - hpwl_ref) / hpwl_ref)
                ag = max(0.0, (ar - gt_area) / gt_area)
                q = 1.0 + 0.5 * (hg + ag)
            else:
                q = 1.0 + 0.5 * (hp / hpwl0 + ar / area0 - 2.0)
            return q * math.exp(2.0 * vrel)

        def overlaps(i, xx, yy, ww, hh):
            ox = np.minimum(xx + ww, x + w) - np.maximum(xx, x)
            oy = np.minimum(yy + hh, y + h) - np.maximum(yy, y)
            ov = (ox > 1e-6) & (oy > 1e-6)
            ov[i] = False
            return ov.any()

        soft_ids = np.where(soft)[0]
        if len(soft_ids) == 0:
            return None

        cur = score(x, y, w, h)
        best_score = cur
        best_state = (x.copy(), y.copy(), w.copy(), h.copy())
        scale = math.sqrt(max(float(area.mean()), 1.0))

        # ---- alternative start: cluster-first macro packing ----
        # (guided lam>0 variants were tested and regressed on held-out
        #  training samples, so only the compact lam=0 pack is used)
        for lam in (0.0,):
            cf = self._pack_cluster_first(x, y, w, h, pre, bcode, clustv, area,
                                          lam=lam)
            if cf is None:
                continue
            cfx, cfy = cf
            cand_cf = [(float(cfx[i]), float(cfy[i]), float(w[i]), float(h[i]))
                       for i in range(n)]
            if not self._feasible(cand_cf, area, con, tp, fixed, pre):
                continue
            s2 = score(cfx, cfy, w, h)
            if s2 < cur:
                x, y = cfx.copy(), cfy.copy()
                cur = s2
                best_score = s2
                best_state = (x.copy(), y.copy(), w.copy(), h.copy())

        # ---- third start: model-predicted GT positions + overlap repair ----
        try:
            prx = (pred_x - w / 2).astype(float).copy()
            pry = (pred_y - h / 2).astype(float).copy()
            for i in range(n):
                if pre[i]:
                    prx[i], pry[i] = tp[i, 0], tp[i, 1]
            arr = v1._push_apart(list(zip(prx, pry)), w, h)
            ax = np.array([a[0] for a in arr])
            ay = np.array([a[1] for a in arr])
            cand_p = [(float(ax[i]), float(ay[i]), float(w[i]), float(h[i]))
                      for i in range(n)]
            if self._feasible(cand_p, area, con, tp, fixed, pre):
                sp = score(ax, ay, w, h)
                if sp < cur:
                    x, y = ax.copy(), ay.copy()
                    cur = sp
                    best_score = sp
                    best_state = (x.copy(), y.copy(), w.copy(), h.copy())
        except Exception:
            pass

        # ---------------- cluster component merge (greedy) ----------------
        x, y, w, h = self._merge_clusters(x, y, w, h, clusters, pre, n)
        cur = score(x, y, w, h)
        if cur < best_score:
            best_score = cur
            best_state = (x.copy(), y.copy(), w.copy(), h.copy())

        # ---------------- grouping repair (constructive) ----------------
        # 在选定的最优起始布局之后、SA 之前，把每个 cluster 重排成边贴边
        # 连续的一片（保持各自 w,h），并用官方口径的验收门决定是否采纳。
        try:
            _px, _py, _ps = x.copy(), y.copy(), cur
            n_fixed_grp = self._repair_grouping(
                x, y, w, h, clusters, pre, constraints, area_targets,
                b2b, p2b, pins_t, tp_t)
            if n_fixed_grp:
                cur = score(x, y, w, h)
                if cur > _ps:          # 构造期修复若让 proxy 变差则整体回退，
                    x, y = _px, _py     # 避免污染 SA 起始布局
                    cur = _ps
                else:
                    if cur < best_score:
                        best_score = cur
                        best_state = (x.copy(), y.copy(), w.copy(), h.copy())
        except Exception:
            pass

        # ---------------- edge-ribbon (P1) + rigid-cluster construction ------
        # P1: boundary cluster 构造成贴边零间隙 ribbon（单边贴边条、相邻双边
        #     L 形转角），boundary 成员钉在要求的 bbox 边上。
        # rigid: 第一轮 v3 刚体 shelf。
        # P2: 按模型预测位置的 cluster-first 排序候选。
        # 全部作为平行构造候选，仅当 A1 proxy cost（官方 cost 口径的可得
        # 估计）不升才采纳；采纳后 rigid 标记让 SA 不再拆散刚体。
        rigid = np.zeros(n, dtype=bool)
        rigid_active = False
        cand_layouts = []          # (xa, ya, rmask)
        if FLOORSET_V2_EDGE_RIBBON == "1" and FLOORSET_V2_EDGE_RIBBON_PACK == "1":
            try:
                for (ex, ey, em) in self._edge_ribbon_pack(
                        x, y, w, h, pre, bcode, clustv, area, pred_x, pred_y):
                    cand_layouts.append((ex, ey, em))
            except Exception:
                pass
        if FLOORSET_V2_EDGE_RIBBON == "1" and len(clusters):
            try:
                lxr, lyr, n_ad = self._edge_ribbon_local(
                    x, y, w, h, pre, bcode, clustv, area, pred_x, pred_y)
                if n_ad:
                    cand_layouts.append((lxr, lyr, np.zeros(n, bool)))
            except Exception:
                pass
        if FLOORSET_V2_RIGID_CLUSTER == "1" and len(clusters):
            try:
                rx, ry, rmask = self._rigid_cluster_pack(
                    x, y, w, h, pre, bcode, clustv, area, pred_x, pred_y)
                if rx is not None:
                    cand_layouts.append((rx, ry, rmask))
            except Exception:
                pass
        if FLOORSET_V2_PRED_ORDER == "1" and len(clusters):
            try:
                cfp = self._pack_cluster_first(
                    x, y, w, h, pre, bcode, clustv, area, lam=0.0,
                    tgt=(pred_x - w / 2.0, pred_y - h / 2.0))
                if cfp is not None:
                    cand_layouts.append((cfp[0], cfp[1], np.zeros(n, bool)))
            except Exception:
                pass
        for (ca, cb, cm) in cand_layouts:
            cand_l = [(float(ca[i]), float(cb[i]), float(w[i]), float(h[i]))
                      for i in range(n)]
            if not self._feasible(cand_l, area, con, tp, fixed, pre):
                continue
            if _has_overlap(ca, cb, w, h):
                continue
            sc = score(ca, cb, w, h)
            if sc <= cur:
                x, y = ca.copy(), cb.copy()
                cur = sc
                if sc < best_score:
                    best_score = sc
                    best_state = (x.copy(), y.copy(), w.copy(), h.copy())
                rigid = cm.copy()
                rigid_active = bool(cm.any())

        # ---------------- SA ----------------
        # 增量评分器：只服务热循环；构造候选/修复仍用全量 score()。
        # 初始化时与全量 score 做一致性自检，超容差则自动回退全量路径。
        inc = None
        if _INC_SA == "1":
            try:
                inc = _IncSA(x, y, w, h, clusters=clusters, clust_of=clust_of,
                             mib_groups=mib_groups, mib_of=mib_of,
                             bcode=bcode, bidx=bidx, b2b_of=b2b_of,
                             p2b_of=p2b_of, bi=bi, bj=bj, bw=bw,
                             pi=pi, pli=pli, pw=pw, ppx=ppx, ppy=ppy,
                             n_soft=n_soft, hpwl_ref=hpwl_ref, gt_area=gt_area)
                if abs(inc.value() - cur) > 1e-6 * max(1.0, abs(cur)):
                    inc = None
            except Exception:
                inc = None
        # ---- SA 预算模式：步数预算优先于 wall-clock 预算 ----
        # 步数语义与 _sa_moves 遥测一致：while 每迭代一次算一步（含被
        # continue 跳过的非法/刚体 move），即"尝试次数"而非"接受次数"。
        step_limit = None
        _sv = _SSTEPS.strip()
        if _sv:
            try:
                _iv = int(_sv)
                if _iv > 0:
                    step_limit = _iv
            except ValueError:
                step_limit = None
        if _TBUDGET:
            try:
                time_limit = float(_TBUDGET)
            except ValueError:
                time_limit = min(18.0, 3.0 + 0.08 * n)
        else:
            time_limit = min(18.0, 3.0 + 0.08 * n)
        budget_mode = "steps" if step_limit is not None else "time"
        # 遥测：记录生效模式与两种单位的上限，便于事后换算（步/秒）
        self._sa_budget_mode = budget_mode
        self._sa_step_limit = step_limit
        self._sa_time_limit = time_limit
        t_end = time.time() + time_limit
        rng = np.random.default_rng(0)
        temp0, temp1 = 0.06, 0.004
        t_start = time.time()
        span = max(0.1, t_end - t_start)
        it = 0
        # trace 钩子：打开逐步记录文件、初始化几何 checkpoint 计数
        _trace = _ckpt = None
        if _SA_TRACE:
            try:
                os.makedirs(_SA_TRACE, exist_ok=True)
                _trace = open(os.path.join(_SA_TRACE, "trace.jsonl"), "w")
                _ckpt = 100
            except OSError:
                _trace = _ckpt = None
        while ((it < step_limit) if step_limit is not None
               else (time.time() < t_end)):
            it += 1
            if step_limit is not None:
                # 步数模式下退火进度按步数线性推进（首步 0，末步 1）
                frac = min(1.0, (it - 1) / max(1, step_limit - 1))
            else:
                frac = min(1.0, (time.time() - t_start) / span)
            T = temp0 * (temp1 / temp0) ** frac
            i = int(soft_ids[rng.integers(len(soft_ids))])
            kind = rng.integers(0, 100)
            revert = None
            changed = None     # 增量评分：本 move 改动的块集合

            if kind < 45:  # directional shift
                if rigid[i]:  # 刚体成员不被单块 move 拆散
                    continue
                tx, ty, wtot = 0.0, 0.0, 0.0
                if nbrs[i] and kind < 33:
                    for (j, ww) in nbrs[i]:
                        tx += ww * (x[j] + w[j] / 2)
                        ty += ww * (y[j] + h[j] / 2)
                        wtot += ww
                if wtot > 0:
                    tx /= wtot
                    ty /= wtot
                else:
                    # cluster centroid, else layout centroid
                    g = clust_of.get(i)
                    if g is None:
                        tx, ty = (x + w / 2).mean(), (y + h / 2).mean()
                    else:
                        tgt = clusters[g]
                        tx = (x[tgt] + w[tgt] / 2).mean()
                        ty = (y[tgt] + h[tgt] / 2).mean()
                dx, dy = tx - (x[i] + w[i] / 2), ty - (y[i] + h[i] / 2)
                dist = math.hypot(dx, dy)
                if dist < 1e-9:
                    continue
                step = float(rng.uniform(0.12, 1.1)) * scale
                step = min(step, dist)
                nx = x[i] + dx / dist * step
                ny = y[i] + dy / dist * step
                if overlaps(i, nx, ny, w[i], h[i]):
                    continue
                ox, oy = x[i], y[i]
                x[i], y[i] = nx, ny
                revert = ("xy", i, ox, oy)
                changed = (i,)

            elif kind < 52:  # rotate
                if rigid[i]:  # 刚体成员形状在成体时锁定
                    continue
                if w[i] < 1e-9:
                    continue
                nw, nh = h[i], w[i]
                if overlaps(i, x[i], y[i], nw, nh):
                    continue
                ow, oh = w[i], h[i]
                w[i], h[i] = nw, nh
                revert = ("wh", i, ow, oh)
                changed = (i,)

            elif kind < 66:  # aspect nudge (area preserved)
                if rigid[i]:  # 刚体成员形状在成体时锁定
                    continue
                f = math.exp(float(rng.normal(0, 0.12)))
                nw, nh = w[i] * f, h[i] / f
                if overlaps(i, x[i], y[i], nw, nh):
                    continue
                ow, oh = w[i], h[i]
                w[i], h[i] = nw, nh
                revert = ("wh", i, ow, oh)
                changed = (i,)

            elif kind < 78:  # swap positions of two soft blocks
                j = int(soft_ids[rng.integers(len(soft_ids))])
                if j == i or rigid[i] or rigid[j]:
                    continue
                xi, yi = x[i], y[i]
                # move i to j's spot and j to i's spot, ignoring each other
                xi2, yi2 = x[j], y[j]
                # tentatively place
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
                changed = (i, j)

            else:  # cluster (component) rigid translate
                g = clust_of.get(i)
                if g is None or len(clusters[g]) < 2:
                    continue
                tgt = clusters[g]
                if rigid_active and any(pre[m] for m in tgt):
                    # 含 preplaced 成员的 cluster 整体平移会移动 pre（违反硬
                    # 约束），故刚体模式下跳过；由构造层贴合 + 末尾 repair 兜底
                    continue
                comps = self._comp_groups(np.stack([x, y, w, h], 1)[tgt])
                comp = comps[int(rng.integers(len(comps)))]
                moved = [int(tgt[c]) for c in comp]
                if len(comps) > 1:
                    # move one disconnected component toward the rest of the
                    # cluster (directly attacks grouping connectivity)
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
                else:
                    # already edge-connected: rigidly jiggle the whole cluster
                    # (keeps internal edge contact intact by construction)
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    step = float(rng.uniform(0.05, 0.35)) * scale
                    ddx, ddy = math.cos(ang) * step, math.sin(ang) * step
                moved_set = set(moved)
                ok = True
                for j in moved:
                    nx, ny = x[j] + ddx, y[j] + ddy
                    ox = np.minimum(nx + w[j], x + w) - np.maximum(nx, x)
                    oy = np.minimum(ny + h[j], y + h) - np.maximum(ny, y)
                    ov = (ox > 1e-6) & (oy > 1e-6)
                    for mm in moved_set:
                        ov[mm] = False
                    if ov.any():
                        ok = False
                        break
                if not ok:
                    continue
                for j in moved:
                    x[j] += ddx
                    y[j] += ddy
                revert = ("comp", moved, ddx, ddy)
                changed = moved

            if changed is not None and inc is not None:
                ns, payload = inc.propose(changed)
            else:
                ns = score(x, y, w, h)
                payload = None
            if ns < best_score:
                best_score = ns
                best_state = (x.copy(), y.copy(), w.copy(), h.copy())
            if _trace is not None:
                _trace.write(f'{{"it": {it}, "best": {float(best_score)}}}\n')
                if it >= _ckpt:
                    np.savez(os.path.join(_SA_TRACE, f"ckpt_{_ckpt}.npz"),
                             x=best_state[0], y=best_state[1],
                             w=best_state[2], h=best_state[3])
                    _ckpt *= 2
            accept = ns <= cur or rng.random() < math.exp(-(ns - cur) / max(T, 1e-6))
            if accept:
                cur = ns
                if payload is not None:
                    inc.commit(payload, changed)
            else:
                if revert is not None:
                    self._revert(revert, x, y, w, h)

        if _trace is not None:
            _trace.close()
        bx, by, bw_, bh = best_state
        self._sa_moves = it      # 遥测：SA 实际步数（尝试次数，含被跳过 move）
        # ---- final constructive grouping repair on the chosen layout ----
        # SA 的随机 move 可能把起始布局里的组内贴合重新拆散；这里对最终
        # best_state 再做一次受约束的组内修复，仅当内部 proxy 不劣化时采纳
        # （_repair_grouping 内部还要求 grouping 严格下降且 boundary/mib 不升）。
        if FLOORSET_GROUPING_REPAIR == "1" and len(clusters):
            try:
                rx, ry, rw, rh = bx.copy(), by.copy(), bw_.copy(), bh.copy()
                if self._repair_grouping(rx, ry, rw, rh, clusters, pre,
                                         constraints, area_targets,
                                         b2b, p2b, pins_t, tp_t,
                                         bridge=(FLOORSET_V2_BRIDGE_FINAL == "1")):
                    if score(rx, ry, rw, rh) <= score(bx, by, bw_, bh):
                        bx, by, bw_, bh = rx, ry, rw, rh
            except Exception:
                pass
        # ---- local edge-ribbon repair (P1, bbox-preserving) ----
        # 就地重排 boundary cluster 为贴边 ribbon：仅移动该 cluster 成员、
        # 保持当前 bbox 不变（ag/hpwl 基本不动），只降低 grouping；故用
        # _feasible + A1 proxy cost 不升作为采纳门。
        if FLOORSET_V2_EDGE_RIBBON == "1" and len(clusters):
            try:
                _gp = score(bx, by, bw_, bh)
                for _ in range(2):
                    lx, ly, nadopt = self._edge_ribbon_local(
                        bx, by, bw_, bh, pre, bcode, clustv, area,
                        pred_x, pred_y)
                    if not nadopt:
                        break
                    lcand = [(float(lx[i]), float(ly[i]),
                              float(bw_[i]), float(bh[i])) for i in range(n)]
                    if not self._feasible(lcand, area, con, tp, fixed, pre):
                        break
                    if score(lx, ly, bw_, bh) <= _gp:
                        bx, by = lx, ly
                        _gp = score(bx, by, bw_, bh)
                    else:
                        break
            except Exception:
                pass
        # ---- final constructive grouping pass (post-ribbon) ----
        # ribbon 重排 boundary cluster 后可能重新拆散组内贴合；这里对最终
        # 布局再做至多 2 轮受约束修复。内部已保证组内连通严格下降、
        # boundary/mib 不升且 bbox 不变，故不与 proxy 比较直接采纳。
        if FLOORSET_GROUPING_REPAIR == "1" and \
                FLOORSET_POST_RIBBON_REPAIR == "1" and len(clusters):
            try:
                for _ in range(2):
                    if not self._repair_grouping(
                            bx, by, bw_, bh, clusters, pre,
                            constraints, area_targets, b2b, p2b, pins_t, tp_t,
                            bridge=(FLOORSET_V2_BRIDGE_FINAL == "1")):
                        break
            except Exception:
                pass
        # ---- final official self-check; fall back to v1 if anything fails ----
        cand = [(float(bx[i]), float(by[i]), float(bw_[i]), float(bh[i])) for i in range(n)]
        if not self._feasible(cand, area, con, tp, fixed, pre):
            cand = self._repair(cand, area, con, tp, fixed, pre, bw_, bh)
        if not self._feasible(cand, area, con, tp, fixed, pre):
            return None
        # only accept if the internal proxy improved over the v1 base
        if score(bx, by, bw_, bh) > score(
                np.array([p[0] for p in base]), np.array([p[1] for p in base]),
                np.array([p[2] for p in base]), np.array([p[3] for p in base])) * 1.001:
            return None
        if DIAG_ENABLED:
            DIAG_LAST_PROXY = float(score(bx, by, bw_, bh))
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
        follows the model's predicted (GT-imitated) x positions more closely.

        实现：向量化核心 + 候选 set 迭代序平局裁决，与纯 Python 版逐位
        一致（experiments/packer_equiv.py 模糊比对）。"""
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
            hi = max(0.0, W - bw)
            cands = {0.0, tx - bw / 2.0}
            for (p_x, p_y, p_w, p_h) in placed:
                cands.add(p_x + p_w)
                cands.add(p_x - bw)
            cxs = np.array(list(cands))      # 保持 set 迭代序
            keep = cxs >= -1e-9
            cxs = np.minimum(cxs, hi)[keep]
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
            sc = y_arr + lam * np.abs(cxs + bw / 2.0 - tx)
            k = int(np.argmin(sc))           # 首个最小：同原严格 < 裁决
            cx, y = cxs[k], y_arr[k]
            res[idx] = (cx, y, bw, bh)
            placed.append((cx, y, bw, bh))
            px_l.append(cx)
            py_l.append(y)
            pw_l.append(bw)
            ph_l.append(bh)
        return res

    def _pack_cluster_first(self, x0, y0, w, h, pre, bcode, clustv, area,
                            lam=0.0, tgt=None):
        """Pack clusters as connected macro-units, then skyline-place units.

        Returns (x, y) arrays for all blocks (boundary blocks via bands) or
        None.  Only positions change; w/h are untouched.  tgt=(tx,ty) 时用模型
        预测位置作为单元落点/排序（P2 prediction-first）。
        """
        n = len(w)
        gx0 = tgt[0] if tgt is not None else x0
        gy0 = tgt[1] if tgt is not None else y0
        placed = {i: (x0[i], y0[i]) for i in range(n) if pre[i]}
        assigned = set(placed.keys())
        units = []
        for g in np.unique(clustv[clustv > 0]):
            mem = [int(i) for i in np.where(clustv == g)[0]
                   if not pre[i] and bcode[i] == 0]
            if len(mem) >= 2:
                _, offs, Wm, Hm = self._macro_pack(mem, w, h, area)
                units.append({"mem": mem, "offs": offs, "W": Wm, "H": Hm,
                              "tx": float(np.mean([gx0[i] + w[i] / 2 for i in mem])),
                              "ty": float(np.mean([gy0[i] + h[i] / 2 for i in mem]))})
                assigned.update(mem)
            elif len(mem) == 1:
                i = mem[0]
                units.append({"mem": [i], "offs": None, "W": w[i], "H": h[i],
                              "tx": gx0[i] + w[i] / 2, "ty": gy0[i] + h[i] / 2})
                assigned.add(i)
        for i in range(n):
            if pre[i] or bcode[i] != 0 or i in assigned:
                continue
            units.append({"mem": [i], "offs": None, "W": w[i], "H": h[i],
                          "tx": gx0[i] + w[i] / 2, "ty": gy0[i] + h[i] / 2})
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
    def _shelf_unit(mem, w, h, pred_x, pred_y):
        """Shelf-pack cluster members edge-to-edge from (0,0) with zero gap.

        每行从 x=0 开始、行间上下相接 —— 并集按构造即单一连通分量
        （grouping violation 0）。列宽按候选比例扫描，最小化刚体 bbox
        面积，并以模型预测的 cluster 长宽比作 tie-break。
        返回 (offs, W, H)，offs[i] = (dx, dy)。
        """
        total = float(sum(w[i] * h[i] for i in mem))
        ex = float(pred_x[mem].max() - pred_x[mem].min())
        ey = float(pred_y[mem].max() - pred_y[mem].min())
        ar = 1.0
        if ex > 1e-9:
            ar = max(0.15, min(6.0, ey / ex))
        best = None
        wmax = max(w[i] for i in mem)
        for c in (0.7, 0.85, 1.0, 1.15, 1.4, 1.7):
            Wt = max(math.sqrt(max(total, 1e-9)) * c, wmax)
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
            s = W * H + 0.05 * abs((H / max(W, 1e-9)) - ar) * W * H
            if best is None or s < best[0]:
                best = (s, offs, W, H)
        _, offs, W, H = best
        return offs, W, H

    def _rigid_cluster_pack(self, x0, y0, w, h, pre, bcode, clustv, area,
                            pred_x, pred_y):
        """Construct a layout whose clusters are zero-gap shelf rigid units.

        - cluster(成员>=2) 的所有非 preplaced 成员（含 boundary 成员）排成
          shelf 刚体，作为 macro unit 参与 width-constrained skyline 放置，
          目标位置为模型预测的 cluster 质心；
        - 含 preplaced 成员的 cluster：pre 成员留在原位，刚体其余部分用
          现有 _attach_comp 以其为锚贴合（保持 boundary 边缘与 bbox）；
        - 其余是非 cluster 的单块，boundary 块由 _bands_c 贴边。
        返回 (x, y, rigid_mask) 或 (None, None, None)。w/h 不变。
        """
        n = len(w)
        bc = np.array([int(bcode[i]) for i in range(n)])
        placed = {i: (float(x0[i]), float(y0[i])) for i in range(n) if pre[i]}
        assigned = set(placed.keys())
        units = []
        cl_mem = {}
        cl_unit = {}
        for g in np.unique(clustv[clustv > 0]):
            gm = np.where(clustv == g)[0]
            cl_mem[int(g)] = [int(i) for i in gm]
            mem = [int(i) for i in gm if not pre[i] and bcode[i] == 0]
            if len(mem) >= 2:
                offs, Wm, Hm = self._shelf_unit(mem, w, h, pred_x, pred_y)
                u = dict(mem=mem, offs=offs, W=Wm, H=Hm,
                         tx=float(pred_x[mem].mean()),
                         ty=float(pred_y[mem].mean()), g=int(g))
                units.append(u)
                assigned.update(mem)
            elif len(mem) == 1:
                i = mem[0]
                u = dict(mem=[i], offs=None, W=w[i], H=h[i],
                         tx=float(pred_x[i]), ty=float(pred_y[i]), g=int(g))
                units.append(u)
                assigned.add(i)
            cl_unit[int(g)] = mem if len(mem) >= 2 else []
        for i in range(n):
            if pre[i] or clustv[i] > 0 or bcode[i] != 0 or i in assigned:
                continue
            units.append(dict(mem=[i], offs=None, W=w[i], H=h[i],
                              tx=float(pred_x[i]), ty=float(pred_y[i]), g=-1))
        if not units:
            return None, None, None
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
            res = self._bl_place_guided(order, uw, uh, pre_rects, ux, uy, W, 0.3)
            xs = {}
            ys = {}
            for k, u in enumerate(units):
                ox, oy = float(res[k][0]), float(res[k][1])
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
            # 仅接受无重叠候选（_bands_c 不保证不重叠；有重叠的候选会被
            # 上层 _feasible 直接否掉，这里提前过滤以留下可用候选）
            if _has_overlap(xa, ya, w, h):
                continue
            rigid = np.zeros(n, dtype=bool)
            bbox = (float(xa.min()), float(ya.min()),
                    float((xa + w).max()), float((ya + h).max()))
            for g, gm in cl_mem.items():
                # 把该 cluster 的各连通分量相互贴合：pre 成员优先作锚，
                # 其次 boundary 成员（须留在 bbox 边上），刚体 unit 作被移动
                # 分量。成功后整组标记 rigid，SA 不再拆散。
                for _ in range(len(gm)):
                    comps = self._comp_groups(
                        np.stack([xa, ya, w, h], 1)[gm])
                    if len(comps) <= 1:
                        break

                    def _seed_key(c):
                        idxs = [gm[k] for k in comps[c]]
                        return (sum(1 for i in idxs if pre[i]) > 0,
                                sum(1 for i in idxs if bcode[i] != 0) > 0,
                                len(idxs))

                    seed_k = max(range(len(comps)), key=_seed_key)
                    union = [gm[k] for k in comps[seed_k]]
                    progressed = False
                    for k in sorted(range(len(comps)),
                                    key=lambda c: -len(comps[c])):
                        if k == seed_k:
                            continue
                        cg = [gm[j] for j in comps[k]]
                        if any(pre[i] for i in cg):
                            continue
                        if self._attach_comp(cg, union, xa, ya, w, h, bbox, bc):
                            union += cg
                            progressed = True
                    if not progressed:
                        break
                if _components(np.stack([xa, ya, w, h], 1)[gm]) == 1:
                    rigid[gm] = True
                else:
                    # 整组未连通：至少把已经零间隙成体的 shelf unit 标记为
                    # 刚体，SA 就不会再拆散它（组内已连通部分得以保持）。
                    um = cl_unit.get(g, [])
                    if len(um) >= 2 and \
                            _components(np.stack([xa, ya, w, h], 1)[um]) == 1:
                        rigid[um] = True
            bb = float((xa + w).max() - xa.min()) * float((ya + h).max() - ya.min())
            if best is None or bb < best[0]:
                best = (bb, xa.copy(), ya.copy(), rigid.copy())
        if best is None:
            return None, None, None
        return best[1], best[2], best[3]

    # ==================================================================
    # 第三轮：edge-spanning ribbon（P1）
    # ==================================================================
    @staticmethod
    def _boundary_shelf(mem, bc, w, h, total, vflag, hflag):
        """零间隙 shelf：带 vflag 的成员排在本地 x=0（行首），带 hflag 的
        成员排在 hflag 对应的边行。返回 (offs, UW, UH)，offs[i]=(lx, ly)
        为本地上左原点、y 向上的偏移。并集按构造连通。
        """
        vmem = [i for i in mem if (int(bc[i]) & vflag)] if vflag else []
        hmem = [i for i in mem if (int(bc[i]) & hflag)] if hflag else []
        vs = set(vmem)
        hs = set(hmem)
        corner = [i for i in mem if i in vs and i in hs]
        # hflag 行：角点优先，其余按高降序
        row0 = []
        if corner:
            c0 = min(corner, key=lambda i: -h[i])
            row0.append(c0)
        for i in sorted([i for i in hmem if i not in row0], key=lambda i: -h[i]):
            row0.append(i)
        placed = set(row0)
        rest = [i for i in mem if i not in placed]
        wmax = max((w[i] for i in mem), default=1e-6)
        Wt = max(math.sqrt(max(total, 1e-9)), wmax)
        vrest = [i for i in rest if i in vs]
        orest = [i for i in rest if i not in vs]
        rows = []
        if row0:
            rows.append(row0)
        orest = list(orest)
        for i in vrest:                       # 每个 vflag 成员起一行（x=0）
            row = [i]
            wsum = w[i]
            while orest and wsum + w[orest[0]] <= Wt:
                j = orest.pop(0)
                row.append(j)
                wsum += w[j]
            rows.append(row)
        cur = []
        wsum = 0.0
        for j in orest:
            if cur and wsum + w[j] > Wt:
                rows.append(cur)
                cur = []
                wsum = 0.0
            cur.append(j)
            wsum += w[j]
        if cur:
            rows.append(cur)
        if not rows:
            rows = [[i] for i in mem]
        hmem_set = set(hmem)
        if hflag == 8:                        # B：hflag 行落在底部
            vorder = rows
        else:                                 # T / 无：hflag 行落在顶部
            vorder = list(reversed(rows))
        offs = {}
        UW = 0.0
        y = 0.0
        for row in vorder:
            rowH = max(h[i] for i in row)
            is_hrow = any(i in hmem_set for i in row)
            x = 0.0
            for i in row:
                if is_hrow and hflag == 4:    # T 行顶部对齐
                    ly = y + (rowH - h[i])
                else:                         # 其余底部对齐
                    ly = y
                offs[i] = (x, ly)
                x += w[i]
            UW = max(UW, x)
            y += rowH
        UH = y
        return offs, float(UW), float(UH)

    def _edge_unit(self, mem, bc, w, h, area):
        """为 boundary cluster 构造沿边 ribbon，返回
        (offs, UW, UH, sides, vside, hside)；无法（对边/三边）返回 None。
        local: vside 成员在 lx=0、hside 成员在对应的边行。
        """
        sides = set()
        for i in mem:
            b = int(bc[i])
            if b & 1:
                sides.add('L')
            if b & 2:
                sides.add('R')
            if b & 4:
                sides.add('T')
            if b & 8:
                sides.add('B')
        if not sides:
            return None
        if ('L' in sides and 'R' in sides) or ('T' in sides and 'B' in sides):
            return None                       # 对边：退回 rigid/attach 路径
        vside = 'L' if 'L' in sides else ('R' if 'R' in sides else None)
        hside = 'T' if 'T' in sides else ('B' if 'B' in sides else None)
        vflag = 1 if vside == 'L' else (2 if vside == 'R' else 0)
        hflag = 4 if hside == 'T' else (8 if hside == 'B' else 0)
        total = float(sum(w[i] * h[i] for i in mem))
        offs, UW, UH = self._boundary_shelf(mem, bc, w, h, total, vflag, hflag)
        return offs, UW, UH, sides, vside, hside

    @staticmethod
    def _rects_overlap(x, y, ww, hh, occ):
        for (px, py, pw, ph) in occ:
            if (x < px + pw - 1e-9 and x + ww > px + 1e-9 and
                    y < py + ph - 1e-9 and y + hh > py + 1e-9):
                return True
        return False

    def _place_ribbon(self, UW, UH, vside, hside, W, H, occ):
        """确定 ribbon 整体左下角 (ox, oy)。vside/hside 对应轴固定到外框，
        自由轴扫描避让 occ；固定轴冲突时退化为单轴锚定。"""
        fx = 0.0 if vside == 'L' else (W - UW if vside == 'R' else None)
        fy = (H - UH) if hside == 'T' else (0.0 if hside == 'B' else None)
        if fx is None and fy is None:
            return None

        def ok(a, b):
            if a < -1e-9 or b < -1e-9:
                return False
            if a + UW > W + 1e-6 or b + UH > H + 1e-6:
                return False
            return not self._rects_overlap(a, b, UW, UH, occ)

        xs = ([max(0.0, min(W - UW, t))
               for t in np.linspace(0.0, max(0.0, W - UW), 48)]
              if fx is None else [fx])
        ys = ([max(0.0, min(H - UH, t))
               for t in np.linspace(0.0, max(0.0, H - UH), 64)]
              if fy is None else [fy])
        if fx is not None and fy is not None:
            if ok(fx, fy):
                return fx, fy
            # 锚点冲突：退化为单轴锚定（另一轴扫描）
            for yy in [max(0.0, min(H - UH, t))
                       for t in np.linspace(0.0, max(0.0, H - UH), 64)]:
                if ok(fx, yy):
                    return fx, yy
            for xx in [max(0.0, min(W - UW, t))
                       for t in np.linspace(0.0, max(0.0, W - UW), 48)]:
                if ok(xx, fy):
                    return xx, fy
            return None
        for yy in ys:
            for xx in xs:
                if ok(xx, yy):
                    return xx, yy
        return None

    def _edge_ribbon_pack(self, x0, y0, w, h, pre, bcode, clustv, area,
                          pred_x, pred_y):
        """P1：把 boundary cluster 构造成贴边 ribbon，整体放进一个规划外框，
        boundary 成员钉在要求的 bbox 边上；返回候选列表 [(x, y, rigid), ...]。
        """
        n = len(w)
        bc = np.asarray(bcode, dtype=int)
        baseW = max(float((x0 + w).max() - x0.min()), 1e-6)
        baseH = max(float((y0 + h).max() - y0.min()), 1e-6)
        prei = [i for i in range(n) if pre[i]]
        clset = {}
        for g in np.unique(clustv[clustv > 0]):
            clset[int(g)] = [int(i) for i in np.where(clustv == g)[0]]
        groups = []          # (mem, sides, offs, UW, UH, vside, hside)
        handled = set(prei)
        for g, mem in clset.items():
            if any(pre[i] for i in mem):
                # 含 preplaced 成员的 cluster：pre 成员留在原位，其余
                # boundary 成员各自贴边（grouping 交回 rigid/attach 兜底）
                for i in mem:
                    if pre[i] or bc[i] == 0:
                        continue
                    u = self._edge_unit([i], bc, w, h, area)
                    if u is None:
                        continue
                    offs, UW, UH, sides, vside, hside = u
                    groups.append(([i], sides, offs, UW, UH, vside, hside))
                    handled.add(i)
                continue
            mem2 = [i for i in mem if bc[i] != 0]
            if not mem2:
                continue
            u = self._edge_unit(mem, bc, w, h, area)
            if u is None:
                continue
            offs, UW, UH, sides, vside, hside = u
            groups.append((list(mem), sides, offs, UW, UH, vside, hside))
            handled.update(mem)
        for i in range(n):
            if pre[i] or clustv[i] > 0 or bc[i] == 0:
                continue
            u = self._edge_unit([i], bc, w, h, area)
            if u is None:
                continue
            offs, UW, UH, sides, vside, hside = u
            groups.append(([i], sides, offs, UW, UH, vside, hside))
            handled.add(i)

        # 核心：非 boundary cluster 作为紧凑 shelf 单元 + 其余单块
        done = set(handled) | set(prei)
        core = []
        for g, mem in clset.items():
            mm = [i for i in mem if not pre[i] and i not in done]
            if len(mm) >= 2:
                offs, Wm, Hm = self._shelf_unit(mm, w, h, pred_x, pred_y)
                core.append({"mem": mm, "offs": offs, "W": Wm, "H": Hm})
            else:
                for i in mm:
                    core.append({"mem": [i], "offs": None,
                                 "W": float(w[i]), "H": float(h[i])})
        for i in range(n):
            if pre[i] or i in done:
                continue
            core.append({"mem": [i], "offs": None,
                         "W": float(w[i]), "H": float(h[i])})

        est = math.sqrt(max(float(area.sum()), 1e-6))
        maxRUW = max([g[3] for g in groups] + [1e-6])
        maxRUH = max([g[4] for g in groups] + [1e-6])
        maxcu = max([max(u["W"], u["H"]) for u in core] + [1e-6])
        cands = []
        for (cw, ch) in ((1.0, 1.0), (1.15, 1.0), (1.0, 1.15), (1.2, 1.2),
                         (1.35, 1.15), (1.15, 1.35)):
            W = max(baseW * cw, maxRUW, maxcu, est * 1.05)
            H = max(baseH * ch, maxRUH, maxcu, est * 1.05)
            X = np.full(n, np.nan)
            Y = np.full(n, np.nan)
            occ = []
            ok = True
            for i in prei:
                X[i], Y[i] = float(x0[i]), float(y0[i])
                occ.append((float(x0[i]), float(y0[i]), float(w[i]), float(h[i])))
            for (mem, sides, offs, UW, UH, vside, hside) in groups:
                pl = self._place_ribbon(UW, UH, vside, hside, W, H, occ)
                if pl is None:
                    ok = False
                    break
                ox, oy = pl
                for i in mem:
                    lx0, ly0 = offs[i]
                    lx = (UW - lx0 - w[i]) if vside == 'R' else lx0
                    X[i] = ox + lx
                    Y[i] = oy + ly0
                    occ.append((float(X[i]), float(Y[i]), float(w[i]), float(h[i])))
            if not ok:
                continue
            if core:
                U = len(core)
                uw = np.array([u["W"] for u in core])
                uh = np.array([u["H"] for u in core])
                ux = np.array([float(np.mean([pred_x[i] for i in u["mem"]]))
                               for u in core])
                uy = np.array([float(np.mean([pred_y[i] for i in u["mem"]]))
                               for u in core])
                order = sorted(range(U), key=lambda k: (uy[k], ux[k]))
                res = self._bl_place_guided(order, uw, uh, list(occ),
                                            ux, uy, W, 0.3)
                for k, u in enumerate(core):
                    ox, oy = res[k][0], res[k][1]
                    if u["offs"] is None:
                        X[u["mem"][0]] = ox
                        Y[u["mem"][0]] = oy
                    else:
                        for i in u["mem"]:
                            dx, dy = u["offs"][i]
                            X[i] = ox + dx
                            Y[i] = oy + dy
            if np.isnan(X).any():
                continue
            if float((Y + h).max()) > H + 1e-6:
                continue                      # 顶/右边锚点会被破坏
            if _has_overlap(X, Y, w, h):
                continue
            rm = np.zeros(n, dtype=bool)
            for (mem, sides, offs, UW, UH, vside, hside) in groups:
                if len(mem) >= 2:
                    rm[mem] = True
            for u in core:
                if len(u["mem"]) >= 2:
                    rm[u["mem"]] = True
            cands.append((X.copy(), Y.copy(), rm.copy()))
        return cands

    def _edge_ribbon_local(self, x, y, w, h, pre, bcode, clustv, area,
                           pred_x, pred_y):
        """P1（局部版）：保持现有布局不动，只把 boundary cluster 的成员
        就地重排成贴边 ribbon —— boundary 成员钉在**当前** bbox 边上、其余
        成员零间隙桥接。仅当新排列不与 cluster 外任何块重叠、且不改变 bbox
        时提交该 cluster（保 hpwl/area 与 boundary）。返回 (x, y, n_adopt)。
        """
        n = len(w)
        bc = np.asarray(bcode, dtype=int)
        xs = np.asarray(x, dtype=float).copy()
        ys = np.asarray(y, dtype=float).copy()
        adopted = 0
        clset = {}
        for g in np.unique(clustv[clustv > 0]):
            clset[int(g)] = [int(i) for i in np.where(clustv == g)[0]]

        def bbox():
            return (float(xs.min()), float((xs + w).max()),
                    float(ys.min()), float((ys + h).max()))

        for g, mem in clset.items():
            if any(pre[i] for i in mem):
                continue
            if not any(bc[i] != 0 for i in mem):
                continue
            u = self._edge_unit(mem, bc, w, h, area)
            if u is None:
                continue
            offs, UW, UH, sides, vside, hside = u
            X0, X1, Y0, Y1 = bbox()
            fw, fh = X1 - X0, Y1 - Y0
            if UW > fw + 1e-6 or UH > fh + 1e-6:
                continue
            others = [(float(xs[j]), float(ys[j]), float(w[j]), float(h[j]))
                      for j in range(n) if j not in mem]

            def place(ox, oy):
                pos = {}
                for i in mem:
                    lx0, ly0 = offs[i]
                    lx = (UW - lx0 - w[i]) if vside == 'R' else lx0
                    gx = ox + lx
                    gy = oy + ly0
                    pos[i] = (gx, gy)
                for i in mem:
                    gx, gy = pos[i]
                    if gx < X0 - 1e-9 or gx + w[i] > X1 + 1e-9:
                        return None
                    if gy < Y0 - 1e-9 or gy + h[i] > Y1 + 1e-9:
                        return None
                # boundary 成员必须正好落在当前 bbox 边上
                for i in mem:
                    c = bc[i]
                    gx, gy = pos[i]
                    if (c & 1) and abs(gx - X0) > 1e-6:
                        return None
                    if (c & 2) and abs(gx + w[i] - X1) > 1e-6:
                        return None
                    if (c & 8) and abs(gy - Y0) > 1e-6:
                        return None
                    if (c & 4) and abs(gy + h[i] - Y1) > 1e-6:
                        return None
                for i in mem:
                    if self._rects_overlap(pos[i][0], pos[i][1], w[i], h[i],
                                           others):
                        return None
                return pos

            # 锚定：固定轴贴外框，自由轴就近预测质心扫描
            ox0 = X0 if vside == 'L' else (X1 - UW if vside == 'R' else None)
            oy0 = (Y1 - UH) if hside == 'T' else (Y0 if hside == 'B' else None)
            cand_ox = ([ox0] if ox0 is not None else
                       [max(X0, min(X1 - UW, float(pred_x[mem].mean()) - UW / 2.0)),
                        X0, X1 - UW])
            cand_oy = ([oy0] if oy0 is not None else
                       [max(Y0, min(Y1 - UH, float(pred_y[mem].mean()) - UH / 2.0)),
                        Y0, Y1 - UH])
            done = False
            for oy in cand_oy:
                for ox in cand_ox:
                    pos = place(ox, oy)
                    if pos is None:
                        continue
                    for i in mem:
                        xs[i], ys[i] = pos[i]
                    adopted += 1
                    done = True
                    break
                if done:
                    break
        return xs, ys, adopted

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
    def _merge_clusters(x, y, w, h, clusters, pre, n):
        """Greedily translate cluster components toward their cluster centroid.
        Components containing a preplaced block are position-locked and never
        translated (doing so violates a hard constraint and forces the final
        feasibility fallback, which shatters clusters)."""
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
                    if any(pre[j] for j in moved):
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

    # ------------------------------------------------------------------
    # grouping repair (constructive)
    # ------------------------------------------------------------------
    def _attach_comp(self, cg, union, x, y, w, h, bbox, bc):
        """Rigidly move component `cg` (global block indices, relative layout
        preserved) so it shares a positive-length edge with the already
        connected `union`, without overlapping any other block.  Candidate
        placements are kept inside the current floorplan bbox `bbox` and must
        keep every boundary-flagged member of `cg` on its required edge, so
        the attachment cannot raise boundary violations.  Tries flush
        placements along each side of the union first, then a coarse grid.
        Mutates x, y and returns True on success."""
        gx0, gy0, gx1, gy1 = bbox
        eps = 0.05
        bx0 = min(x[i] for i in cg)
        by0 = min(y[i] for i in cg)
        rel = [(float(x[i] - bx0), float(y[i] - by0)) for i in cg]
        cw = max(x[i] + w[i] for i in cg) - bx0
        ch = max(y[i] + h[i] for i in cg) - by0

        def _bc_ok(npos):
            for k, i in enumerate(cg):
                b = int(bc[i])
                if b == 0:
                    continue
                nx, ny = npos[k]
                if (b & 1) and nx > gx0 + eps:
                    return False
                if (b & 2) and nx + w[i] < gx1 - eps:
                    return False
                if (b & 4) and ny + h[i] < gy1 - eps:
                    return False
                if (b & 8) and ny > gy0 + eps:
                    return False
            return True

        ux0 = min(x[i] for i in union)
        uy0 = min(y[i] for i in union)
        ux1 = max(x[i] + w[i] for i in union)
        uy1 = max(y[i] + h[i] for i in union)
        step = max(0.4, 0.2 * min(cw, ch))
        cands = []
        for py in np.arange(uy0 - ch, uy1 + 0.5 * step, step):
            cands.append((float(ux1), float(py)))
            cands.append((float(ux0 - cw), float(py)))
        for px in np.arange(ux0 - cw, ux1 + 0.5 * step, step):
            cands.append((float(px), float(uy1)))
            cands.append((float(px), float(uy0 - ch)))
        for px in np.arange(ux0 - cw, ux1 + step, 2.0 * step):
            for py in np.arange(uy0 - ch, uy1 + step, 2.0 * step):
                cands.append((float(px), float(py)))
        seen = set()
        uniq = []
        for px, py in cands:
            if px < gx0 - eps or py < gy0 - eps \
                    or px + cw > gx1 + eps or py + ch > gy1 + eps:
                continue  # would grow the floorplan bbox
            key = (round(px, 4), round(py, 4))
            if key in seen:
                continue
            seen.add(key)
            uniq.append((math.hypot(px - bx0, py - by0), px, py))
        uniq.sort()
        cgset = set(cg)
        for _d, px, py in uniq:
            npos = [(px + rel[k][0], py + rel[k][1]) for k in range(len(cg))]
            if not _bc_ok(npos):
                continue
            ok = True
            for k, i in enumerate(cg):
                nx, ny = npos[k]
                ox = np.minimum(nx + w[i], x + w) - np.maximum(nx, x)
                oy = np.minimum(ny + h[i], y + h) - np.maximum(ny, y)
                ov = (ox > 1e-6) & (oy > 1e-6)
                for j in cgset:
                    ov[j] = False
                if ov.any():
                    ok = False
                    break
            if not ok:
                continue
            for k, i in enumerate(cg):
                x[i], y[i] = npos[k]
            if _components(np.stack([x, y, w, h], 1)[list(union) + list(cg)]) == 1:
                return True
            for k, i in enumerate(cg):  # restore original position
                x[i], y[i] = bx0 + rel[k][0], by0 + rel[k][1]
        return False

    def _connect_cluster(self, mem, x, y, w, h, fixed, bc, bbox):
        """Make one disconnected cluster edge-connected by keeping a seed
        component in place and rigidly attaching the other components to it.
        Members flagged `fixed` (preplaced) are never moved; hard-fixed blocks
        only lock dimensions and may translate with their component.
        Returns True if at least one component was attached."""
        rect = np.stack([x, y, w, h], 1)[mem]
        comps = MyOptimizer._comp_groups(rect)
        if len(comps) <= 1:
            return False
        seed_k = None
        for k, c in enumerate(comps):
            if any(fixed[mem[j]] for j in c):
                if seed_k is None or len(c) > len(comps[seed_k]):
                    seed_k = k
        if seed_k is None:
            seed_k = max(range(len(comps)), key=lambda k: len(comps[k]))
        union = [mem[j] for j in comps[seed_k]]
        moved = False
        others = [c for k, c in enumerate(comps) if k != seed_k]
        for c in sorted(others, key=len, reverse=True):
            cg = [mem[j] for j in c]
            if any(fixed[i] for i in cg):
                continue  # cannot move a component containing a fixed block
            if self._attach_comp(cg, union, x, y, w, h, bbox, bc):
                union += cg
                moved = True
                continue
            # 反向：若被移组件带 boundary 标记（钉在边界上，无法内移），
            # 则改为把当前已连通片整体贴到它上面（union 无 fixed 成员时可行）。
            if not any(fixed[i] for i in union) \
                    and self._attach_comp(list(union), cg, x, y, w, h, bbox, bc):
                union += cg
                moved = True
        return moved

    def _connect_cluster_bridge(self, mem, x, y, w, h, fixed, bc, bbox):
        """跨边增强版 cluster 连通：把组件分成「锚」(含 preplaced 或 boundary
        成员, 只能沿自身边滑动) 与「自由」(无约束, 可任意移动)；先让自由
        组件相互桥接 / 贴到锚上把连通片撑大, 再尝试把锚沿边滑贴上来 ——
        这样 left 边锚与 bottom 边锚可通过内部自由成员组成的 L 形桥连成
        一片。仅在最终修复阶段使用（构造阶段仍用保守的 _connect_cluster）。"""
        rect = np.stack([x, y, w, h], 1)[mem]
        comps = MyOptimizer._comp_groups(rect)
        if len(comps) <= 1:
            return False
        cgs = [[mem[j] for j in c] for c in comps]

        def _is_anchor(cg):
            return any(fixed[i] or bc[i] != 0 for i in cg)

        anchors = [cg for cg in cgs if _is_anchor(cg)]
        free = [cg for cg in cgs if not _is_anchor(cg)]
        if not anchors:
            if not free:
                return False
            anchors = [max(free, key=len)]
            free = [cg for cg in free if cg is not anchors[0]]
        unions = [list(cg) for cg in anchors]

        moved = False
        # 1) 自由组件优先贴到任意已连通片, 撑大连通片
        pend = sorted(free, key=len, reverse=True)
        changed = True
        while changed:
            changed = False
            rest = []
            for cg in pend:
                hit = -1
                for ui, u in enumerate(unions):
                    if self._attach_comp(cg, u, x, y, w, h, bbox, bc):
                        unions[ui] = u + cg
                        hit = ui
                        moved = True
                        changed = True
                        break
                if hit < 0:
                    rest.append(cg)
            pend = rest
        # 2) 仍未贴上的自由组件, 尝试把某个「纯自由」连通片整体贴到它上面
        for cg in list(pend):
            done = False
            for ui, u in enumerate(unions):
                if any(fixed[i] or bc[i] != 0 for i in u):
                    continue
                if self._attach_comp(list(u), cg, x, y, w, h, bbox, bc):
                    unions[ui] = u + cg
                    done = moved = True
                    break
            if not done:
                unions.append(list(cg))
        # 3) 最后把锚组件沿边滑贴到已连通片上
        for ui, u in enumerate(list(unions)):
            if not any(fixed[i] or bc[i] != 0 for i in u):
                continue
            for uj, v in enumerate(unions):
                if uj == ui or not any(fixed[i] or bc[i] != 0 for i in v):
                    continue
                if any(fixed[i] for i in v):
                    continue  # preplaced 成员不可移动
                if self._attach_comp(list(v), list(u), x, y, w, h, bbox, bc):
                    unions[ui] = list(u) + list(v)
                    unions[uj] = []
                    moved = True
                elif not any(fixed[i] for i in u) \
                        and self._attach_comp(list(u), list(v),
                                             x, y, w, h, bbox, bc):
                    unions[ui] = list(u) + list(v)
                    unions[uj] = []
                    moved = True
        return moved

    def _repair_grouping(self, x, y, w, h, clusters, pre, con_t, area_t,
                         b2b_t, p2b_t, pins_t, tp_t, bridge=False):
        """Constructive grouping fix: rebuild each disconnected cluster by
        rigidly attaching its components to a seed component (unchanged w,h).
        Only preplaced blocks are position-locked; hard-fixed blocks only
        lock dimensions and may be translated as part of a component.
        Accept a cluster only if official grouping violations strictly drop
        while boundary+mib do not rise.

        x, y are modified in place; w, h untouched.  Returns #accepted."""
        if FLOORSET_GROUPING_REPAIR != "1":
            return 0
        n = len(x)
        targets = [m for m in clusters if len(m) >= 2]
        if not targets:
            return 0
        fixed = np.array([bool(con_t[i, 1] != 0) for i in range(n)])
        bc = np.array([int(con_t[i, 4]) for i in range(n)])
        bbox = (float(x.min()), float(y.min()),
                float((x + w).max()), float((y + h).max()))

        def _viol():
            pos = [(float(x[i]), float(y[i]), float(w[i]), float(h[i]))
                   for i in range(n)]
            m = evaluate_solution(
                {"positions": pos, "runtime": 1.0},
                {"hpwl_baseline": 1.0, "area_baseline": 1.0},
                con_t, b2b_t, p2b_t, pins_t, area_t,
                [tuple(r) for r in tp_t.tolist()])
            return m.grouping_violations, m.boundary_violations, m.mib_violations

        rect = np.stack([x, y, w, h], 1)
        if sum(_components(rect[m]) - 1 for m in targets) <= 0:
            return 0

        # ---- 快速分项计数（官方口径同源 helper），首次与 evaluate_solution
        # 对账，不一致则本次调用整体回退官方口径 ----
        mib_col = con_t[:n, 2].detach().cpu().numpy()
        mib_groups = [np.where(mib_col == g)[0]
                      for g in np.unique(mib_col[mib_col > 0])]
        bidx_l = [i for i in range(n) if bc[i]]

        def _counts():
            r = np.stack([x, y, w, h], 1)
            g = 0
            for m in targets:
                if len(m) >= 2:
                    g += _components(r[m]) - 1
            b = _boundary_viol(x, y, w, h, bc, bidx_l)
            return g, b, _mib_viol(w, h, mib_groups)

        use_fast = True
        g_b, b_b, m_b = _counts()
        try:
            g_o, b_o, m_o = _viol()
            if (g_o, b_o, m_o) != (g_b, b_b, m_b):
                use_fast = False
        except Exception:
            use_fast = False
        if not use_fast:
            g_b, b_b, m_b = _viol()

        accepted = 0
        for tgt in targets:
            mem = [int(i) for i in tgt]
            old_gt = _components(np.stack([x, y, w, h], 1)[mem]) - 1
            if old_gt <= 0:
                continue
            old = {i: (float(x[i]), float(y[i])) for i in mem}
            _conn = self._connect_cluster_bridge if bridge else self._connect_cluster
            if not _conn(mem, x, y, w, h, fixed, bc, bbox):
                continue
            if use_fast:
                # 只动了一个 cluster：grouping 按差量更新；boundary 全量
                # 重算（|bidx| 小）；mib 不受 x/y 影响，保持 m_b
                new_gt = _components(np.stack([x, y, w, h], 1)[mem]) - 1
                g_a = g_b - old_gt + new_gt
                b_a = _boundary_viol(x, y, w, h, bc, bidx_l)
                m_a = m_b
            else:
                g_a, b_a, m_a = _viol()
            if g_a < g_b and (b_a + m_a) <= (b_b + m_b):
                g_b, b_b, m_b = g_a, b_a, m_a
                accepted += 1
            else:
                for i in mem:
                    x[i], y[i] = old[i]
        return accepted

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
