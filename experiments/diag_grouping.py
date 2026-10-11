"""诊断 v2 grouping 违反来源（只读，不优化）。

对验证集前 6 个案例，逐 cluster 统计构造层各阶段布局的连通组件数：
  1. v1 base 起始布局
  2. v2 cluster-first macro pack 起始布局（若可行）
  3. v2 base 经 _merge_clusters 之后
  4. v2 最终 solve() 布局
并直接用官方 evaluate_solution 统计最终布局的 grouping 违反。

回答：违反是 cluster-first pack 起始就存在，还是 _merge_clusters 引入。
"""
import os
import sys

import numpy as np
import torch

from pathlib import Path

REPO = str(Path(__file__).resolve().parent)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "iccad2026contest"))

from iccad2026_evaluate import ContestEvaluator, evaluate_solution  # noqa: E402
import my_optimizer as v1  # noqa: E402
import my_optimizer_v2 as v2mod  # noqa: E402

K = int(os.environ.get("K_SAMPLES", "6"))


def comp_dist(x, y, w, h, clusters):
    """每个 cluster 的 (块数, 组件数)，仅返回 len>=2 的 cluster。"""
    rect = np.stack([x, y, w, h], 1)
    out = []
    for tgt in clusters:
        if len(tgt) < 2:
            continue
        out.append((int(len(tgt)), int(v2mod._components(rect[tgt]))))
    return out


def summarize(name, dist):
    bad = [(nb, c) for (nb, c) in dist if c > 1]
    extra = sum(c - 1 for (_nb, c) in bad)
    print(f"    {name:<28} clusters(multi)= {len(bad):>3} "
          f" viol_extra= {extra:>3}  "
          f"{' '.join(f'[n={nb},c={c}]' for nb, c in bad[:12])}"
          + (" ..." if len(bad) > 12 else ""))
    return extra


def build_opt_tp(ev, idx, labels, b2b, p2b, pins, n, constraints):
    target_pos = None
    if True:
        _baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    tp = torch.full((n, 4), -1.0)
    if target_pos is not None:
        for i in range(n):
            is_fixed = constraints[i, 0] != 0
            is_pre = constraints[i, 1] != 0
            if is_pre:
                tp[i] = torch.tensor(target_pos[i])
            elif is_fixed:
                tp[i, 2] = target_pos[i][2]
                tp[i, 3] = target_pos[i][3]
    return tp, target_pos


def main():
    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()
    ds = ev.dataset

    v1opt = v1.MyOptimizer(verbose=False)
    v2opt = v2mod.MyOptimizer(verbose=False)

    picks = list(range(min(K, len(ds))))

    totals = {"base": 0, "cf": 0, "merge": 0, "final": 0}
    official_group_all = []

    for idx in picks:
        sample = ds[idx]
        inputs, labels = sample["input"], sample["label"]
        area_target, b2b, p2b, pins, constraints = inputs
        n = int((area_target != -1).sum().item())

        area = area_target[:n].detach().cpu().numpy().astype(float)
        con = constraints[:n].detach().cpu().numpy().astype(float)
        b2b_np = b2b.detach().cpu().numpy().astype(float) if b2b is not None else np.zeros((0, 3))
        p2b_np = p2b.detach().cpu().numpy().astype(float) if p2b is not None else np.zeros((0, 3))
        pins_np = pins.detach().cpu().numpy().astype(float) if pins is not None else np.zeros((0, 2))

        fixed = con[:, 0] != 0
        pre = con[:, 1] != 0
        clustv = con[:, 3]
        bcode = con[:, 4].astype(int)
        clusters = [np.where(clustv == g)[0] for g in np.unique(clustv[clustv > 0])]

        tp, target_pos = build_opt_tp(ev, idx, labels, b2b, p2b, pins, n, constraints)

        # ---- v1 base ----
        base = [tuple(p) for p in v1opt.solve(
            n, area_target, b2b, p2b, pins, constraints, tp)]
        bx = np.array([p[0] for p in base], float)
        by = np.array([p[1] for p in base], float)
        bw = np.array([p[2] for p in base], float)
        bh = np.array([p[3] for p in base], float)

        print(f"\n==== idx={idx} n={n}  nclusters={len(clusters)} "
              f"(multi={sum(1 for g in clusters if len(g) >= 2)}) ====")
        d_base = comp_dist(bx, by, bw, bh, clusters)
        totals["base"] += summarize("v1 base", d_base)

        # ---- cluster-first macro pack ----
        try:
            cf = v2opt._pack_cluster_first(bx.copy(), by.copy(), bw, bh, pre,
                                            bcode, clustv, area, lam=0.0)
        except Exception as e:
            cf = None
            print(f"    [cluster-first pack failed: {e}]")
        if cf is not None:
            d_cf = comp_dist(cf[0], cf[1], bw, bh, clusters)
            totals["cf"] += summarize("cluster-first pack start", d_cf)
        else:
            print("    cluster-first pack start        (None)")

        # ---- base after _merge_clusters ----
        mx, my, mw, mh = v2opt._merge_clusters(
            bx.copy(), by.copy(), bw.copy(), bh.copy(), clusters, ~fixed & ~pre, n)
        d_merge = comp_dist(mx, my, mw, mh, clusters)
        totals["merge"] += summarize("base after _merge_clusters", d_merge)

        # ---- final v2 solve ----
        final = [tuple(p) for p in v2opt.solve(
            n, area_target, b2b, p2b, pins, constraints, tp)]
        fx = np.array([p[0] for p in final], float)
        fy = np.array([p[1] for p in final], float)
        fw = np.array([p[2] for p in final], float)
        fh = np.array([p[3] for p in final], float)
        d_final = comp_dist(fx, fy, fw, fh, clusters)
        totals["final"] += summarize("v2 final solve", d_final)

        # ---- official grouping violation ----
        baseline, _tp2 = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        m = evaluate_solution(
            {"positions": final, "runtime": 1.0}, baseline, constraints,
            b2b, p2b, pins, area_target, tp, median_runtime=1.0)
        ns = max(m.max_possible_violations, 1)
        official_group_all.append(m.grouping_violations / ns)
        print(f"    official: grouping={m.grouping_violations}  "
              f"boundary={m.boundary_violations}  mib={m.mib_violations}  "
              f"n_soft={m.max_possible_violations}  "
              f"V_rel={m.violations_relative:.4f}")

    print("\n==== 汇总（6 案例累加 grouping 组件超额 viol_extra）====")
    for k in ("base", "cf", "merge", "final"):
        print(f"  {k:<8}: {totals[k]}")
    if official_group_all:
        print(f"  official grouping V_rel 均值: {np.mean(official_group_all):.4f}")


if __name__ == "__main__":
    main()
