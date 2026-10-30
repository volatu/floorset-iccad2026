"""SA 轨迹追踪：质量（官方 cost）关于迭代次数的曲线。

原理：my_optimizer_v2 的 SA 循环在 FLOORSET_SA_TRACE=<目录> 时逐步写出
(it, best_score) 到 <目录>/trace.jsonl，并在几何间隔 checkpoint
（100, 200, 400, ...）保存 best_state 快照（ckpt_<it>.npz）。
本脚本在快照上用官方口径（evaluate_solution, RuntimeFactor=1.0）复算
cost / vrel，汇总并画图：x = SA 迭代次数（log），y = 官方 cost，
每个案例一条线 + 均值线。

注意：快照是 SA 循环内部的原始 best_state，未经过循环后的 grouping /
edge-ribbon 修复，故曲线末端可能比 solve() 最终输出略差；看收敛趋势
（曲线形状与饱和点）不受影响。

用法（仓库根）：
    .venv/bin/python experiments/sa_trace.py --ids 0 41 89 --steps 100000

说明：快速版（3-10 案例，取自验证集仅为复现 harness 数据接口）；
正式曲线在 held-out 子集上跑。
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import evaluate_solution  # noqa: E402
from inc_gate import build_inputs, load_v2         # noqa: E402

OPT = REPO / "iccad2026contest" / "my_optimizer_v2.py"


def load_v2_steps(steps: int, trace_dir: str, tag: str):
    """按指定步数预算 + 追踪目录独立加载一份 my_optimizer_v2 模块。"""
    os.environ["FLOORSET_SA_STEPS"] = str(steps)
    os.environ["FLOORSET_SA_TRACE"] = trace_dir
    spec = importlib.util.spec_from_file_location(f"v2_trace_{tag}", OPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*", default=[0, 41, 89])
    ap.add_argument("--steps", type=int, default=100000,
                    help="SA 步数预算（步数模式，退火进度按步数推进，确定性）")
    ap.add_argument("--plot", default=str(REPO / "images" / "sa_trace_quality.png"))
    args = ap.parse_args()

    import numpy as np
    import torch
    from iccad2026_evaluate import ContestEvaluator
    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()

    rows = []          # 官方口径 checkpoint 记录
    trace_curves = {}  # idx -> [(it, best_score)] 内部能量曲线（抽样点）
    for idx in args.ids:
        inputs = build_inputs(ev, idx)
        base_in = inputs[:7]
        baseline = inputs[7]
        block_count = base_in[0]

        tmp = tempfile.mkdtemp(prefix=f"sa_trace_{idx}_")
        try:
            mod = load_v2_steps(args.steps, tmp, str(idx))
            opt = mod.MyOptimizer(verbose=False)
            t0 = time.time()
            pos = opt.solve(*base_in)
            wall = time.time() - t0
            if pos is None:
                print(f"案例 {idx:3d}: solve 返回 None，跳过")
                continue

            # ---- checkpoint 快照逐一用官方口径复算 ----
            ckpts = sorted(int(p.stem.split("_")[1])
                           for p in Path(tmp).glob("ckpt_*.npz"))
            for ck in ckpts:
                d = np.load(Path(tmp) / f"ckpt_{ck}.npz")
                cand = [(float(d["x"][i]), float(d["y"][i]),
                         float(d["w"][i]), float(d["h"][i]))
                        for i in range(block_count)]
                m = evaluate_solution({'positions': cand, 'runtime': 1.0}, baseline,
                                      base_in[5], base_in[2], base_in[3], base_in[4],
                                      base_in[1], base_in[6], median_runtime=1.0)
                rows.append({"idx": idx, "n": block_count, "steps": ck,
                             "cost": float(m.cost),
                             "vrel": float(m.violations_relative),
                             "feasible": bool(m.is_feasible)})
            print(f"案例 {idx:3d} (n={block_count:3d}): wall={wall:5.1f}s "
                  f"checkpoints={len(ckpts)} "
                  f"cost[{ckpts[0]}步]={rows[-len(ckpts)]['cost']:.4f} -> "
                  f"cost[{ckpts[-1]}步]={rows[-1]['cost']:.4f}")

            # ---- 内部能量曲线（抽样：前 1 万步全量，之后每 10 步取 1）----
            pts = []
            with open(Path(tmp) / "trace.jsonl") as f:
                for line in f:
                    r = json.loads(line)
                    it = r["it"]
                    if it <= 10000 or it % 10 == 0:
                        pts.append((it, r["best"]))
            trace_curves[idx] = pts
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ---- 汇总 JSON ----
    out = REPO / "outputs" / "sa_trace.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"steps_budget": args.steps, "rows": rows}, indent=1))
    print(f"\n已写出: {out}")

    # ---- 画图：官方 cost vs 迭代次数 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 中文字体回退链（Linux: Noto Sans CJK SC/JP——matplotlib 常只注册 JP 字面；
    # macOS: PingFang SC / Hiragino Sans GB）
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP",
                                       "PingFang SC", "Hiragino Sans GB",
                                       "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 6))
    by_idx = {}
    for r in rows:
        by_idx.setdefault(r["idx"], []).append(r)
    mean_cost = {}
    for idx, rs in sorted(by_idx.items()):
        rs.sort(key=lambda r: r["steps"])
        ax.plot([r["steps"] for r in rs], [r["cost"] for r in rs],
                marker="o", ms=3, lw=1, alpha=0.75, label=f"案例 {idx} (n={rs[0]['n']})")
        for r in rs:
            mean_cost.setdefault(r["steps"], []).append(r["cost"])
    ms = sorted(mean_cost)
    ax.plot(ms, [sum(mean_cost[s]) / len(mean_cost[s]) for s in ms],
            marker="s", ms=4, lw=2, color="black", label="均值")
    ax.set_xscale("log")
    ax.set_xlabel("SA 迭代次数（步）", fontsize=12)
    ax.set_ylabel("官方 cost（越低越好）", fontsize=12)
    ax.set_title(f"质量-迭代次数曲线（步数预算 {args.steps}，3 案例）", fontsize=14)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(args.plot, dpi=150, bbox_inches="tight")
    print(f"已写出: {args.plot}")

    # ---- 内部能量收敛曲线（辅助图）----
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    for idx, pts in sorted(trace_curves.items()):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        # 画 running min，体现"历史最优"而非瞬时值
        run_min = [min(ys[:k + 1]) for k in range(len(ys))]
        ax2.plot(xs, run_min, lw=1, alpha=0.8, label=f"案例 {idx}")
    ax2.set_xscale("log")
    ax2.set_xlabel("SA 迭代次数（步）", fontsize=12)
    ax2.set_ylabel("内部 proxy 能量（running min）", fontsize=12)
    ax2.set_title("SA 内部能量收敛（running min）", fontsize=14)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=10)
    plt.tight_layout()
    fig2.savefig(str(Path(args.plot).with_name("sa_trace_energy.png")),
                 dpi=150, bbox_inches="tight")
    print(f"已写出: {Path(args.plot).with_name('sa_trace_energy.png')}")


if __name__ == "__main__":
    main()
