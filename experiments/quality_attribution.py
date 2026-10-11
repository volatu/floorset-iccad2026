"""质量侧归因分析（只读，不优化任何东西）：

1. HPWL gap 归因：raw ML 预测（不打包、无视重叠）的 HG vs v1 base vs v2 最终。
   回答：HPWL 差是模型不准（B 轨问题）还是打包/搜索破坏（A 轨问题）。
2. 违反项按类型拆分（boundary/grouping/mib），GT 与 v2 最终布局各算一遍，
   对照 GT 结构地板。
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import ContestEvaluator  # noqa: E402
from utils import (  # noqa: E402
    check_boundary_const, check_clust_const, check_mib_const,
)
import my_optimizer as v1  # noqa: E402
import my_optimizer_v2 as m2  # noqa: E402

# ---------------------------------------------------------------------
def n_soft_of(con):
    mibv, clustv, bcode = con[:, 2], con[:, 3], con[:, 4]
    n_b = int((bcode != 0).sum())
    n_mib = sum(max(0, int((mibv == g).sum()) - 1)
                for g in torch.unique(mibv[mibv > 0]).tolist())
    n_clu = sum(max(0, int((clustv == g).sum()) - 1)
                for g in torch.unique(clustv[clustv > 0]).tolist())
    return n_b + n_mib + n_clu


def viol_breakdown(pos, con, area_target, b2b, p2b, pins, baseline):
    """直接调用官方 evaluate_solution，取 SolutionMetrics 里的分项违反数。"""
    from iccad2026_evaluate import evaluate_solution
    m = evaluate_solution({'positions': [tuple(p) for p in pos], 'runtime': 1.0},
                          baseline, con, b2b, p2b, pins, area_target)
    ns = max(m.max_possible_violations, 1)
    return m.boundary_violations / ns, m.grouping_violations / ns, m.mib_violations / ns


def hpwl_of(pos, b2b_np, p2b_np, pins_np):
    x = np.array([p[0] for p in pos]); y = np.array([p[1] for p in pos])
    w = np.array([p[2] for p in pos]); h = np.array([p[3] for p in pos])
    return m2._hpwl(x + w / 2, y + h / 2,
                    b2b_np[:, 0].astype(int), b2b_np[:, 1].astype(int), b2b_np[:, 2],
                    p2b_np[:, 0].astype(int), p2b_np[:, 1].astype(int), p2b_np[:, 2],
                    pins_np[:, 0], pins_np[:, 1])


# ---------------------------------------------------------------------
def main():
    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()

    eval_dir = Path(os.environ.get("FLOORSET_EVAL_DIR", REPO / "outputs" / "evals"))
    v1res = {
        r['test_id']: r
        for r in json.loads((eval_dir / "v1.json").read_text())['test_results']
    }
    v2res = {
        r['test_id']: r
        for r in json.loads((eval_dir / "v2gt.json").read_text())['test_results']
    }

    hg_pred_all, hg_pred_rel_all, vb_gt_all, vg_gt_all, vm_gt_all = [], [], [], [], []
    vb_v2_all, vg_v2_all, vm_v2_all, ns_all = [], [], [], []

    for tid in sorted(v1res.keys()):
        sample = ev.dataset[tid]
        inputs, labels = sample['input'], sample['label']
        area_target, b2b, p2b, pins, constraints = inputs
        n = int((area_target != -1).sum().item())
        con = constraints[:n]
        area_np = area_target[:n].detach().cpu().numpy().astype(float)
        con_np = con.detach().cpu().numpy().astype(float)
        b2b_np = b2b.detach().cpu().numpy().astype(float)
        p2b_np = p2b.detach().cpu().numpy().astype(float)
        pins_np = pins.detach().cpu().numpy().astype(float)

        # GT 布局与 HPWL 基准
        baseline, gt_pos = ev._extract_baseline(tid, labels, b2b, p2b, pins, n)
        hp_gt = hpwl_of(gt_pos, b2b_np, p2b_np, pins_np)

        # ---- raw 模型预测（不打包）：centroid 反归一化到 GT bbox ----
        try:
            cen, _ = v1.predict(area_np, con_np, b2b_np, p2b_np, pins_np)
            gx0 = min(p[0] for p in gt_pos); gy0 = min(p[1] for p in gt_pos)
            gx1 = max(p[0] + p[2] for p in gt_pos); gy1 = max(p[1] + p[3] for p in gt_pos)
            pred = [(gx0 + float(cen[i, 0]) * (gx1 - gx0) - gt_pos[i][2] / 2,
                     gy0 + float(cen[i, 1]) * (gy1 - gy0) - gt_pos[i][3] / 2,
                     gt_pos[i][2], gt_pos[i][3]) for i in range(n)]
            hp_pred = hpwl_of(pred, b2b_np, p2b_np, pins_np)
            hg_pred_all.append((hp_pred - hp_gt) / hp_gt)
        except Exception as e:
            print(f"tid={tid} predict failed: {e}")

        # HG 相对 GT bbox 归一（面积无关，纯相对位置质量）
        hg1 = v1res[tid]['hpwl_gap']
        hg2 = v2res[tid]['hpwl_gap']
        hg_pred_rel_all.append((hg1, hg2))

        # ---- 违反拆分（viol_breakdown 内部已按官方 N_soft 归一）----
        ns = n_soft_of(con)
        ns_all.append(ns)
        vb, vg, vm = viol_breakdown(gt_pos, constraints, area_target, b2b, p2b, pins, baseline)
        vb_gt_all.append(vb); vg_gt_all.append(vg); vm_gt_all.append(vm)
        pos2 = [tuple(p) for p in v2res[tid]['positions']]
        vb, vg, vm = viol_breakdown(pos2, constraints, area_target, b2b, p2b, pins, baseline)
        vb_v2_all.append(vb); vg_v2_all.append(vg); vm_v2_all.append(vm)

    print("\n==== HPWL gap 归因（均值）====")
    print(f"raw 模型预测 HG（不打包）: {np.mean(hg_pred_all):.3f}")
    print(f"v1 base HG: {np.mean([h[0] for h in hg_pred_rel_all]):.3f}")
    print(f"v2 最终 HG: {np.mean([h[1] for h in hg_pred_rel_all]):.3f}")

    print("\n==== 违反按类型拆分（V_rel 贡献均值）====")
    print(f"GT  : boundary={np.mean(vb_gt_all):.4f} grouping={np.mean(vg_gt_all):.4f} mib={np.mean(vm_gt_all):.4f}  合计={np.mean(vb_gt_all)+np.mean(vg_gt_all)+np.mean(vm_gt_all):.4f}")
    print(f"v2  : boundary={np.mean(vb_v2_all):.4f} grouping={np.mean(vg_v2_all):.4f} mib={np.mean(vm_v2_all):.4f}  合计={np.mean(vb_v2_all)+np.mean(vg_v2_all)+np.mean(vm_v2_all):.4f}")


if __name__ == "__main__":
    main()
