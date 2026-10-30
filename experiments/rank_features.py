#!/usr/bin/env python3
"""候选布局的可部署特征：只依赖 solve() 内可获得的输入与输出，不用 GT。

这些特征同时用于离线训练排序器和在线选择器，保证口径一致。
官方 metric 只在训练集收集时作为标签；在线特征全部可由
`evaluate_solution` 的 dummy baseline 路径算出（violations 与 baseline 无关）。
"""
import math

import numpy as np
import torch

from iccad2026_evaluate import evaluate_solution


def _valid_b2b(t, n):
    if t is None or len(t) == 0:
        return t
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    keep = (t[:, 0] >= 0) & (t[:, 1] >= 0) & (t[:, 0] < n) & (t[:, 1] < n)
    return t[keep]


def _valid_p2b(t, n):
    if t is None or len(t) == 0:
        return t
    t = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    keep = (t[:, 0] >= 0) & (t[:, 1] >= 0) & (t[:, 1] < n)
    return t[keep]


def case_context(s):
    con = np.asarray(s['con'], dtype=float)
    area = np.asarray(s['area'], dtype=float)
    n = len(area)
    clus = con[:, 3]
    mib = con[:, 2]
    b2b = np.asarray(s['b2b'], dtype=float)
    bv = b2b[(b2b[:, 0] >= 0) & (b2b[:, 1] >= 0) &
             (b2b[:, 0] < n) & (b2b[:, 1] < n)] if len(b2b) else b2b
    return {
        'n': n, 'log_n': math.log(n),
        'cluster_frac': float((clus > 0).mean()),
        'boundary_frac': float((con[:, 4] != 0).mean()),
        'mib_frac': float((mib > 0).mean()),
        'fixed_frac': float((con[:, 0] != 0).mean()),
        'pre_frac': float((con[:, 1] != 0).mean()),
        'n_clusters': int(len(np.unique(clus[clus > 0]))),
        'b2b_edges': int(len(bv)),
        'b2b_w_sum': float(bv[:, 2].sum()) if len(bv) else 0.0,
    }


def candidate_features(s, positions, met=None):
    """positions: [(x,y,w,h)]；met 可传入已算好的官方 metrics 以省时间。"""
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    area_sum = float(np.asarray(s['area'], dtype=float).sum())
    sqrt_a = math.sqrt(max(area_sum, 1e-9))
    eps = 1e-9

    if met is None:
        dummy = {'hpwl_baseline': 1.0, 'area_baseline': 1.0}
        tp = [tuple(r) for r in s['tp'].tolist()]
        met = evaluate_solution(
            {'positions': positions, 'runtime': 1.0}, dummy,
            s['con'], s['b2b'], s['p2b'], s['pins'], s['area'], tp,
            median_runtime=1.0)

    b2b = _valid_b2b(s['b2b'], n)
    p2b = _valid_p2b(s['p2b'], n)
    wsum = (float(b2b[:, 2].sum()) if len(b2b) else 0.0) + \
           (float(p2b[:, 2].sum()) if len(p2b) else 0.0)

    x, y = pos[:, 0], pos[:, 1]
    w, h = pos[:, 2], pos[:, 3]
    bw = float(x.max() + w[x.argmax()] - x.min())
    bh = float(y.max() + h[y.argmax()] - y.min())
    hpwl = float(met.hpwl_total)

    soft = (np.asarray(s['con'], dtype=float)[:, 0] == 0) & \
           (np.asarray(s['con'], dtype=float)[:, 1] == 0)
    soft_frac = float(soft.mean()) if n else 0.0

    feats = {
        'hpwl_per_w': hpwl / max(wsum, eps) / max(sqrt_a, eps),
        'hpwl_b2b_frac': float(met.hpwl_b2b) / max(hpwl, eps),
        'area_util': float(met.bbox_area) / max(area_sum, eps),
        'bbox_log_aspect': math.log(max(bw, eps) / max(bh, eps)),
        'bbox_w_norm': bw / max(sqrt_a, eps),
        'bbox_h_norm': bh / max(sqrt_a, eps),
        'grp_frac': float(met.grouping_violations) / max(n * soft_frac, 1.0),
        'bnd_frac': float(met.boundary_violations) / max(n, 1),
        'mib_frac': float(met.mib_violations) / max(n, 1),
        'vrel': float(met.violations_relative),
        'overlap': float(met.overlap_violations),
        'area_viol': float(met.area_violations),
        'dim_viol': float(met.dimension_violations),
    }
    return feats
