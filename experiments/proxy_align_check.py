"""A1 验收：SA 内部目标与官方 cost 的排序一致性检查。

对每个样本生成 3 个候选布局：
  v1 base 布局 / FLOORSET_PROXY=base 的 SA 结果 / FLOORSET_PROXY=gt 的 SA 结果
分别计算：
  官方 cost（evaluate_solution + GT baseline，speed 因子固定为 1）
  内部 proxy 分数（base 旧公式 与 gt 新公式 各算一遍）
报告逐样本排序 + 全局 Spearman 相关。

说明：只读机制验证（不改任何超参数），样本取自验证集仅为复现 harness
数据接口；gt 模式相对 base 模式的排序一致性才是验收对象。
"""
import json
import math
import os
import sys

import numpy as np
import torch
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import ContestEvaluator, evaluate_solution  # noqa: E402
import my_optimizer as v1  # noqa: E402
import my_optimizer_v2 as v2mod  # noqa: E402

K = int(os.environ.get("K_SAMPLES", "6"))
OUTPUT_DIR = Path(os.environ.get("FLOORSET_OUTPUT_DIR", REPO / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("OUT", OUTPUT_DIR / "proxy_align.json"))


# ---------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------
def spearman(xs, ys):
    """简单 Spearman 秩相关（无并列处理，分数连续并列概率为 0）。"""
    def ranks(a):
        order = np.argsort(np.argsort(a))
        return order.astype(float)
    rx, ry = ranks(np.asarray(xs, float)), ranks(np.asarray(ys, float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def official_cost(ev, idx, labels, pos, constraints, b2b, p2b, pins, area_target, n):
    baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    m = evaluate_solution(
        {'positions': pos, 'runtime': 1.0}, baseline, constraints,
        b2b, p2b, pins, area_target, target_pos, median_runtime=1.0)
    return float(m.cost), bool(m.is_feasible), baseline


def proxy_scores(pos, ctx):
    """用 v2 的同源 helper 计算两种内部 proxy 分数。"""
    x = np.array([p[0] for p in pos], dtype=float)
    y = np.array([p[1] for p in pos], dtype=float)
    w = np.array([p[2] for p in pos], dtype=float)
    h = np.array([p[3] for p in pos], dtype=float)
    cx, cy = x + w / 2, y + h / 2
    hp = v2mod._hpwl(cx, cy, ctx['bi'], ctx['bj'], ctx['bw'],
                     ctx['pi'], ctx['pli'], ctx['pw'], ctx['ppx'], ctx['ppy'])
    ar = v2mod._bbox_area(x, y, w, h)
    rect = np.stack([x, y, w, h], 1)
    v = v2mod._group_excess(rect, ctx['clusters'])
    v += v2mod._boundary_viol(x, y, w, h, ctx['bcode'], ctx['bidx'])
    v += v2mod._mib_viol(w, h, ctx['mib_groups'])
    vrel = v / max(ctx['n_soft'], 1)
    pen = math.exp(2.0 * vrel)
    q_base = 1.0 + 0.5 * (hp / ctx['hpwl0'] + ar / ctx['area0'] - 2.0)
    hg = max(0.0, (hp - ctx['hpwl_ref']) / ctx['hpwl_ref'])
    ag = max(0.0, (ar - ctx['gt_area']) / ctx['gt_area'])
    q_gt = 1.0 + 0.5 * (hg + ag)
    return q_base * pen, q_gt * pen


# ---------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------
def main():
    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()
    ds = ev.dataset

    # ---- 选取 n 分散的 K 个样本 ----
    stats_path = OUTPUT_DIR / "case_stats.json"
    if os.path.exists(stats_path):
        rows = json.loads(stats_path.read_text())
        rows = [r for r in rows if r['n'] > 0]
        rows.sort(key=lambda r: r['n'])
        picks = [rows[int(i * (len(rows) - 1) / max(K - 1, 1))]['idx'] for i in range(K)]
    else:
        picks = [int(i * len(ds) / K) for i in range(K)]

    v1opt = v1.MyOptimizer(verbose=False)
    rows_out = []
    area_check = []

    for idx in picks:
        sample = ds[idx]
        inputs, labels = sample['input'], sample['label']
        area_target, b2b, p2b, pins, constraints = inputs
        n = int((area_target != -1).sum().item())

        # 复现 harness 的 opt_target_pos
        polygons, metrics = labels
        opt_target_pos = torch.full((n, 4), -1.0)
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        if target_pos is not None:
            nc = constraints.shape[1] if constraints.dim() > 1 else 0
            for i in range(n):
                is_fixed = nc > 0 and constraints[i, 0] != 0
                is_pre = nc > 1 and constraints[i, 1] != 0
                if is_pre:
                    opt_target_pos[i] = torch.tensor(target_pos[i])
                elif is_fixed:
                    opt_target_pos[i, 2] = target_pos[i][2]
                    opt_target_pos[i, 3] = target_pos[i][3]

        # ---- 参考量（与 my_optimizer_v2._polish 同法计算）----
        area_np = area_target[:n].detach().cpu().numpy().astype(float)
        con = constraints[:n].detach().cpu().numpy().astype(float)
        b2b_np = b2b.detach().cpu().numpy().astype(float) if b2b is not None else np.zeros((0, 3))
        p2b_np = p2b.detach().cpu().numpy().astype(float) if p2b is not None else np.zeros((0, 3))
        pins_np = pins.detach().cpu().numpy().astype(float) if pins is not None else np.zeros((0, 2))

        clustv, mibv, bcode = con[:, 3], con[:, 2], con[:, 4].astype(int)
        clusters = [np.where(clustv == g)[0] for g in np.unique(clustv[clustv > 0])]
        mib_groups = [np.where(mibv == g)[0] for g in np.unique(mibv[mibv > 0])]
        bidx = [i for i in range(n) if bcode[i] != 0]
        n_soft = len(bidx) + sum(max(0, len(g) - 1) for g in mib_groups) \
            + sum(max(0, len(g) - 1) for g in clusters)

        gt_area = max(float(area_np[area_np > 0].sum()), 1e-6)

        base = v1opt.solve(n, area_target, b2b, p2b, pins, constraints, opt_target_pos)
        base = [tuple(p) for p in base]
        bx = np.array([p[0] for p in base]); by = np.array([p[1] for p in base])
        bw_ = np.array([p[2] for p in base]); bh = np.array([p[3] for p in base])
        hpwl0 = max(v2mod._hpwl(bx + bw_ / 2, by + bh / 2,
                                b2b_np[:, 0].astype(int), b2b_np[:, 1].astype(int), b2b_np[:, 2],
                                p2b_np[:, 0].astype(int), p2b_np[:, 1].astype(int), p2b_np[:, 2],
                                pins_np[:, 0], pins_np[:, 1]), 1e-6)
        area0 = max(v2mod._bbox_area(bx, by, bw_, bh), 1e-6)
        try:
            cen, _ = v1.predict(area_np, con, b2b_np, p2b_np, pins_np)
            pred_x = bx.min() + cen[:, 0] * ((bx + bw_).max() - bx.min())
            pred_y = by.min() + cen[:, 1] * ((by + bh).max() - by.min())
        except Exception:
            pred_x, pred_y = bx + bw_ / 2, by + bh / 2
        hpwl_ref = max(v2mod._hpwl(pred_x, pred_y,
                                   b2b_np[:, 0].astype(int), b2b_np[:, 1].astype(int), b2b_np[:, 2],
                                   p2b_np[:, 0].astype(int), p2b_np[:, 1].astype(int), p2b_np[:, 2],
                                   pins_np[:, 0], pins_np[:, 1]), 1e-6)

        ctx = dict(bi=b2b_np[:, 0].astype(int), bj=b2b_np[:, 1].astype(int), bw=b2b_np[:, 2],
                   pi=p2b_np[:, 0].astype(int), pli=p2b_np[:, 1].astype(int), pw=p2b_np[:, 2],
                   ppx=pins_np[:, 0], ppy=pins_np[:, 1],
                   clusters=clusters, mib_groups=mib_groups, bcode=bcode, bidx=bidx,
                   n_soft=n_soft, hpwl0=hpwl0, area0=area0, gt_area=gt_area, hpwl_ref=hpwl_ref)

        # GT area 恒等式检查：sum(area_targets) ?= metrics[0]
        if metrics is not None and len(metrics) >= 1 and float(metrics[0]) > 0:
            area_check.append(abs(gt_area - float(metrics[0])) / float(metrics[0]))

        # ---- 两种模式各跑一次 SA ----
        cands = {'v1_base': base}
        v2opt = v2mod.MyOptimizer(verbose=False)
        for mode in ("base", "gt"):
            v2mod._PROXY_MODE = mode
            pos = v2opt.solve(n, area_target, b2b, p2b, pins, constraints, opt_target_pos)
            cands[f'sa_{mode}'] = [tuple(p) for p in pos]
            # 布局指纹：检验两种模式是否真的产生了不同搜索轨迹
            fp = np.array(cands[f'sa_{mode}'], dtype=float).round(6)
            rows_out.append(dict(idx=idx, n=n, layout=f'fp_{mode}',
                                 hash=float(np.abs(fp).sum()),
                                 pos=fp.tolist()))

        # ---- 评分 ----
        for name, pos in cands.items():
            cost, feas, _ = official_cost(ev, idx, labels, pos, constraints, b2b, p2b, pins, area_target, n)
            pb, pg = proxy_scores(pos, ctx)
            rows_out.append(dict(idx=idx, n=n, layout=name, official=cost,
                                 feasible=feas, proxy_base=pb, proxy_gt=pg))

        print(f"[done] idx={idx} n={n}")

    # ---- 汇总 ----
    scored = [r for r in rows_out if 'official' in r]
    official = [r['official'] for r in scored]
    pb = [r['proxy_base'] for r in scored]
    pg = [r['proxy_gt'] for r in scored]
    s_base = spearman(pb, official)
    s_gt = spearman(pg, official)

    # 指纹对比：sa_base 与 sa_gt 布局是否逐坐标一致
    print("\n==== SA 轨迹指纹（|pos| 和，6 位小数）====")
    for idx in picks:
        hs = {r['layout'][3:]: r['hash'] for r in rows_out
              if r['idx'] == idx and r['layout'].startswith('fp_')}
        same = 'SAME' if len(set(hs.values())) < 2 else 'DIFF'
        print(f"idx={idx:>3}  base={hs.get('base')}  gt={hs.get('gt')}  -> {same}")

    # 逐样本：两种 proxy 是否把 SA 结果排在 base 之上，与官方是否一致
    per_sample = []
    for idx in picks:
        rs = [r for r in scored if r['idx'] == idx]
        o_rank = sorted(rs, key=lambda r: r['official'])
        b_rank = sorted(rs, key=lambda r: r['proxy_base'])
        g_rank = sorted(rs, key=lambda r: r['proxy_gt'])
        per_sample.append(dict(
            idx=idx, n=rs[0]['n'],
            official_order=[r['layout'] for r in o_rank],
            proxy_base_order=[r['layout'] for r in b_rank],
            proxy_gt_order=[r['layout'] for r in g_rank]))

    summary = dict(
        spearman_base=s_base, spearman_gt=s_gt,
        gt_area_relerr_max=max(area_check) if area_check else None,
        rows=rows_out, per_sample=per_sample)
    with OUT.open("w") as f:
        json.dump(summary, f, indent=1)

    print("\n==== 逐样本排序（左优右劣）====")
    for p in per_sample:
        print(f"idx={p['idx']:>3} n={p['n']:>3}  official: {p['official_order']}")
        print(f"             proxy_base: {p['proxy_base_order']}")
        print(f"             proxy_gt:   {p['proxy_gt_order']}")
    print(f"\nSpearman(proxy_base, official) = {s_base:+.3f}")
    print(f"Spearman(proxy_gt,   official) = {s_gt:+.3f}")
    if area_check:
        print(f"GT area 恒等式 max rel err = {max(area_check):.2e}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
