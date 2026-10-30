"""增量评分（FLOORSET_V2_INC）验收门：官方 cost 不升 + SA 吞吐率提升。

对每个样本分别用 INC=1（增量）与 INC=0（全量对照）各跑一次 solve()，
以官方口径（evaluate_solution，RuntimeFactor=1.0）复算 cost / V_rel，
并对比 SA 吞吐率（步数/秒）。判定：增量版 cost 不高于对照（容忍 1e-9
浮点噪声）且吞吐率提升 → PASS。

注意：SA 按 wall-clock 预算运行（t_end 钉死），单次 move 加速体现为
同等预算内步数增多，而非 wall-clock 下降；wall 的下降由
FLOORSET_TIME_BUDGET 预算削减实现（见 quality-vs-T 曲线实验）。

说明：机制验收（非调参），样本取自验证集仅为复现 harness 数据接口；
调参仍用 held-out 训练子集。用法（仓库根）：
    .venv/bin/python experiments/inc_gate.py [--ids 0 41 89]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import ContestEvaluator, evaluate_solution  # noqa: E402

OPT = REPO / "iccad2026contest" / "my_optimizer_v2.py"


def load_v2(inc: str):
    """按指定 INC 开关独立加载一份 my_optimizer_v2 模块。"""
    os.environ["FLOORSET_V2_INC"] = inc
    spec = importlib.util.spec_from_file_location(f"v2_inc{inc}", OPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_inputs(ev, idx):
    """复刻官方评测器的输入组装。"""
    sample = ev.dataset[idx]
    inputs, labels = sample['input'], sample['label']
    area_target, b2b_conn, p2b_conn, pins_pos, constraints = inputs
    block_count = int((area_target != -1).sum().item())
    baseline, target_pos = ev._extract_baseline(idx, labels, b2b_conn, p2b_conn, pins_pos, block_count)
    opt_target_pos = torch.full((block_count, 4), -1.0)
    if target_pos is not None and constraints is not None:
        nc = constraints.shape[1] if constraints.dim() > 1 else 0
        for i in range(block_count):
            is_fixed = nc > 0 and constraints[i, 0] != 0
            is_preplaced = nc > 1 and constraints[i, 1] != 0
            if is_preplaced:
                tx, ty, tw, th = target_pos[i]
                opt_target_pos[i] = torch.tensor([tx, ty, tw, th])
            elif is_fixed:
                _, _, tw, th = target_pos[i]
                opt_target_pos[i, 2] = tw
                opt_target_pos[i, 3] = th
    return block_count, area_target, b2b_conn, p2b_conn, pins_pos, constraints, opt_target_pos, baseline


def run_one(optimizer, args_in, baseline, idx):
    """跑一次 solve 并以官方口径复算；附带 SA 步数遥测。"""
    block_count, area_target, b2b, p2b, pins, constraints, tp_t = args_in
    optimizer._sa_moves = 0
    t0 = time.time()
    pos = optimizer.solve(block_count, area_target, b2b, p2b, pins, constraints, tp_t)
    wall = time.time() - t0
    moves = getattr(optimizer, "_sa_moves", 0)
    if pos is None:
        return {"idx": idx, "wall": wall, "moves": moves, "mps": moves / max(wall, 1e-9),
                "cost": 10.0, "vrel": None, "feasible": False}
    n = block_count
    m = evaluate_solution(
        {'positions': pos, 'runtime': 1.0}, baseline, constraints,
        b2b, p2b, pins, area_target, tp_t, median_runtime=1.0)
    return {"idx": idx, "wall": wall, "moves": moves, "mps": moves / max(wall, 1e-9),
            "cost": float(m.cost),
            "vrel": float(m.violations_relative), "feasible": bool(m.is_feasible)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*", default=[0, 41, 89])
    args = ap.parse_args()

    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()

    mods = {"inc": load_v2("1"), "full": load_v2("0")}
    opt = {k: v.MyOptimizer(verbose=False) for k, v in mods.items()}

    rows = []
    for idx in args.ids:
        inputs = build_inputs(ev, idx)
        base_in = inputs[:7]
        baseline = inputs[7]
        for k in ("inc", "full"):
            r = run_one(opt[k], base_in, baseline, idx)
            r["mode"] = k
            rows.append(r)
            print(f"案例 {idx:3d} [{k:4s}] wall={r['wall']:6.2f}s moves={r['moves']:6d}"
                  f" ({r['mps']:6.0f} 步/s) cost={r['cost']:.4f} "
                  f"vrel={r['vrel']} feasible={r['feasible']}")

    # ---- 汇总判定：cost 不升 + 吞吐率提升 ----
    ok = True
    for idx in args.ids:
        a = next(r for r in rows if r["idx"] == idx and r["mode"] == "inc")
        b = next(r for r in rows if r["idx"] == idx and r["mode"] == "full")
        case_ok = a["cost"] <= b["cost"] + 1e-9 and a["mps"] > b["mps"]
        ok &= case_ok
        print(f"案例 {idx:3d}: cost {b['cost']:.4f} -> {a['cost']:.4f} | "
              f"吞吐 {b['mps']:6.0f} -> {a['mps']:6.0f} 步/s "
              f"({a['mps'] / max(b['mps'], 1e-9):.1f}x)  "
              f"{'PASS' if case_ok else 'FAIL'}")
    print(f"\n总判定: {'PASS' if ok else 'FAIL'}")

    out = REPO / "outputs" / "inc_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "pass": ok}, indent=1))
    print(f"已写出: {out}")


if __name__ == "__main__":
    main()
