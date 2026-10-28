"""Quality-vs-T 快速扫描：FLOORSET_TIME_BUDGET 各档位下的官方 cost（验证集抽样）。

用法（仓库根）：
    .venv/bin/python experiments/budget_sweep.py --budgets 0.3 1.0 --ids 0 41 89

说明：预算-质量曲线的快速版（3-10 案例）；正式曲线在 held-out 子集上跑。
样本取自验证集仅为复现 harness 数据接口。
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import evaluate_solution  # noqa: E402
from inc_gate import build_inputs, load_v2         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=float, nargs="+", required=True)
    ap.add_argument("--ids", type=int, nargs="*", default=[0, 41, 89])
    args = ap.parse_args()

    import torch
    from iccad2026_evaluate import ContestEvaluator
    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()

    rows = []
    for tb in args.budgets:
        os.environ["FLOORSET_TIME_BUDGET"] = str(tb)
        mod = load_v2("1")
        opt = mod.MyOptimizer(verbose=False)
        for idx in args.ids:
            inputs = build_inputs(ev, idx)
            base_in = inputs[:7]
            baseline = inputs[7]
            block_count = base_in[0]
            opt._sa_moves = 0
            t0 = time.time()
            pos = opt.solve(*base_in)
            wall = time.time() - t0
            if pos is None:
                print(f"T={tb:5.2f} 案例 {idx:3d}: solve 返回 None")
                continue
            m = evaluate_solution({'positions': pos, 'runtime': 1.0}, baseline,
                                  base_in[5], base_in[2], base_in[3], base_in[4],
                                  base_in[1], base_in[6], median_runtime=1.0)
            rows.append({"budget": tb, "idx": idx, "n": block_count, "wall": wall,
                         "moves": getattr(opt, "_sa_moves", 0),
                         "cost": float(m.cost),
                         "vrel": float(m.violations_relative),
                         "feasible": bool(m.is_feasible)})
            print(f"T={tb:5.2f} 案例 {idx:3d} (n={block_count:3d}): "
                  f"wall={wall:5.2f}s moves={opt._sa_moves:6d} "
                  f"cost={m.cost:.4f} vrel={m.violations_relative:.3f} "
                  f"feasible={m.is_feasible}")

    out = REPO / "outputs" / "budget_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"\n已写出: {out}")


if __name__ == "__main__":
    main()
