#!/usr/bin/env python3
"""B1: 低方差、按尺寸分层的调参评测（含逐样本配对统计）。

为什么不用官方验证集调参
----------------------
100 个案例、单案例 cost 波动 ±0.4~1.3，判断不出 0.1 量级的差异（实测两个
checkpoint 在 100 案例上互有胜负 54:46）。本工具改用 `make_tuning_set.py`
生成的**分层调参集**（默认 100 个 n × 10 个 layout = 1000 个样例），并且：

  * 报告按块数分桶的明细（看清改动影响的是小 n 还是大 n）
  * 报告**加权分**（e^{n/12}，与官方总分一致）与未加权均值
  * 逐样本结果落盘 → 两个版本可做**配对比较**（同一批样本上算差值，
    自助法给 95% 置信区间），这是"能不能分辨 0.1 差异"的判据

用法
----
  # 1) 跑评测（结果缓存，可重复比较）
  .venv/bin/python ml_baseline/tune_eval.py --optimizer my_optimizer.py --tag author
  .venv/bin/python ml_baseline/tune_eval.py --optimizer /tmp/opt_retrain_eval.py --tag retrain

  # 2) 配对比较（逐样本配对 + 自助法 CI）
  .venv/bin/python ml_baseline/tune_eval.py --compare author.json retrain.json

  # 快速跑：--limit-per-n 3 --n-min 100 --n-max 120
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "iccad2026contest"))
sys.path.insert(0, str(_HERE))

from iccad2026_evaluate import (                            # noqa: E402
    FloorplanOptimizer,
    evaluate_solution,
)

DEFAULT_MANIFEST = _ROOT / "outputs" / "tuning" / "tuning_set.json"
DEFAULT_OUTDIR = Path(os.environ.get(
    "FLOORSET_TUNE_DIR", str(_ROOT / "outputs" / "evals" / "tuning")))
CLASS_FALLBACK = ("MyOptimizer", "Optimizer", "ContestOptimizer")


# --------------------------------------------------------------- optimizer
def load_optimizer(path):
    """与官方评测器同样的类查找逻辑（含类名兜底，规避 __main__ 判定问题）。"""
    path = Path(path)
    if not path.is_absolute():
        cand = _ROOT / "iccad2026contest" / path
        path = cand if cand.exists() else path
    spec = importlib.util.spec_from_file_location("tune_opt_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in dir(mod):
        obj = getattr(mod, name)
        if (isinstance(obj, type) and issubclass(obj, FloorplanOptimizer)
                and obj.__name__ != "FloorplanOptimizer"):
            return obj(verbose=False), mod
    for name in CLASS_FALLBACK:
        if hasattr(mod, name):
            return getattr(mod, name)(verbose=False), mod
    raise ValueError(f"在 {path} 里找不到优化器类（需继承 FloorplanOptimizer，"
                     f"或命名为 {CLASS_FALLBACK} 之一）")


# ------------------------------------------------------------------ sample
def gt_targets(fp_sol, n):
    """与 ml_baseline/train.py::make_targets 完全一致的 GT 目标（center, logr）。"""
    f = fp_sol[:n]
    w, h, x, y = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
    cx, cy = x + w / 2, y + h / 2
    xmin, ymin = x.min(), y.min()
    xr = ((x + w).max() - xmin).clamp_min(1e-6)
    yr = ((y + h).max() - ymin).clamp_min(1e-6)
    center = torch.stack([(cx - xmin) / xr, (cy - ymin) / yr], dim=-1)
    logr = torch.log((w / h).clamp_min(1e-6))
    return center, logr


def load_sample(root, shard_rel, layout):
    """读一个 sample，返回 solve() 与 evaluate_solution() 需要的全部输入。"""
    obj = torch.load(str(Path(root) / shard_rel))
    area_con, b2b, p2b, pins = obj[0], obj[1], obj[2], obj[3]
    fp_sol, met = obj[5], obj[6]
    area = area_con[layout, :, 0].float()
    con = area_con[layout, :, 1:].float()
    n = int((area != -1).sum())
    area, con = area[:n], con[:n]
    f = fp_sol[layout].float()[:n]
    tp = torch.full((n, 4), -1.0)
    for i in range(n):
        if con[i, 1] != 0:                       # preplaced: x,y,w,h 全给
            tp[i] = torch.tensor([f[i, 2], f[i, 3], f[i, 0], f[i, 1]])
        elif con[i, 0] != 0:                     # fixed: 只给 w,h
            tp[i, 2] = f[i, 0]
            tp[i, 3] = f[i, 1]
    ctr_gt, lgr_gt = gt_targets(f, n)
    return {
        "n": n, "area": area, "con": con,
        "b2b": b2b[layout].float(), "p2b": p2b[layout].float(),
        "pins": pins[layout].float(), "tp": tp,
        "baseline": {"hpwl_baseline": float(met[layout][6]) + float(met[layout][7]),
                     "area_baseline": float(met[layout][0])},
        "gt_center": ctr_gt, "gt_logr": lgr_gt,
    }


def run_one(opt, s):
    t0 = time.time()
    positions = opt.solve(s["n"], s["area"], s["b2b"], s["p2b"], s["pins"],
                          s["con"], s["tp"])
    dt = time.time() - t0
    m = evaluate_solution({"positions": positions, "runtime": 1.0}, s["baseline"],
                          s["con"], s["b2b"], s["p2b"], s["pins"], s["area"],
                          [tuple(r) for r in s["tp"].tolist()],
                          median_runtime=1.0)
    return {
        "cost": float(m.cost), "feasible": bool(m.is_feasible),
        "hpwl_gap": float(m.hpwl_gap), "area_gap": float(m.area_gap),
        "v_rel": float(m.violations_relative),
        "grp": int(m.grouping_violations), "bnd": int(m.boundary_violations),
        "mib": int(m.mib_violations), "solve_s": float(dt),
    }


# ----------------------------------------------------------------- summary
def weighted(costs, ns):
    w = np.exp(np.array(ns) / 12.0)
    return float((np.array(costs) * w).sum() / w.sum())


def bucket_of(n):
    lo = n // 10 * 10
    return f"{lo}-{min(lo + 9, 120)}"


def summarize(rows, label=""):
    costs = np.array([r["cost"] for r in rows])
    ns = np.array([r["n"] for r in rows])
    feas = np.array([r["feasible"] for r in rows])
    print(f"\n=== [{label}] {len(rows)} 个样例 ===")
    print(f"  可行            : {int(feas.sum())}/{len(rows)}")
    print(f"  加权分 e^(n/12) : {weighted(costs, ns):.4f}   "
          f"（与官方总分同口径）")
    print(f"  未加权平均 cost : {costs.mean():.4f}  (min {costs.min():.2f} / "
          f"中位 {np.median(costs):.2f} / max {costs.max():.2f})")
    print(f"  平均违规        : grp={np.mean([r['grp'] for r in rows]):.2f} "
          f"bnd={np.mean([r['bnd'] for r in rows]):.2f} "
          f"mib={np.mean([r['mib'] for r in rows]):.2f} "
          f"V_rel={np.mean([r['v_rel'] for r in rows]):.3f}")
    print(f"  平均 hpwl/area gap: {np.mean([r['hpwl_gap'] for r in rows]):.2f} / "
          f"{np.mean([r['area_gap'] for r in rows]):.2f}")
    print(f"  平均求解耗时    : {np.mean([r['solve_s'] for r in rows]):.3f} s")
    print("  --- 按块数分桶 ---")
    byb = defaultdict(list)
    for r in rows:
        byb[bucket_of(r["n"])].append(r)
    for b in sorted(byb):
        rs = byb[b]
        c = np.array([r["cost"] for r in rs])
        print(f"    n={b}  例数 {len(rs):3d}  均值 cost {c.mean():.3f}  "
              f"加权 {weighted(c, [r['n'] for r in rs]):.3f}  "
              f"中位 {np.median(c):.3f}")


def paired_compare(ra, rb, label_a, label_b, n_boot=10000, seed=0):
    ka = {r["key"]: r for r in ra}
    kb = {r["key"]: r for r in rb}
    keys = sorted(set(ka) & set(kb))
    if not keys:
        raise SystemExit("两份结果没有共同样例，无法配对")
    a = np.array([ka[k]["cost"] for k in keys])
    b = np.array([kb[k]["cost"] for k in keys])
    ns = np.array([ka[k]["n"] for k in keys])
    d = b - a
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean()
                     for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    sd = d.std(ddof=1)
    t = d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
    print(f"\n=== 配对比较（同一批 {len(keys)} 个样例）===")
    print(f"  A = {label_a}   加权 {weighted(a, ns):.4f} / 均值 {a.mean():.4f}")
    print(f"  B = {label_b}   加权 {weighted(b, ns):.4f} / 均值 {b.mean():.4f}")
    print(f"  加权差 (B-A)    : {weighted(b, ns) - weighted(a, ns):+.4f}")
    print(f"  逐样本均值差    : {d.mean():+.4f}  (sd {sd:.3f}, "
          f"标准误 {sd / np.sqrt(len(d)):.4f})")
    print(f"  自助法 95% CI   : [{lo:+.4f}, {hi:+.4f}]   t={t:+.2f}")
    print(f"  B 更好的样例    : {int((d < -1e-9).sum())}  "
          f"B 更差 {int((d > 1e-9).sum())}  持平 {int((np.abs(d) <= 1e-9).sum())}")
    verdict = ("B 显著更好" if hi < 0 else "A 显著更好" if lo > 0
               else "**分辨不出差异**（CI 跨 0）")
    print(f"  结论            : {verdict}")
    return {"mean_diff": float(d.mean()), "ci": [float(lo), float(hi)],
            "n": len(keys), "verdict": verdict}


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--optimizer", help="要评测的优化器文件")
    ap.add_argument("--tag", help="结果文件名（默认用优化器文件名）")
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--limit-per-n", type=int, default=0, help="每 n 只用前 K 个")
    ap.add_argument("--n-min", type=int, default=21)
    ap.add_argument("--n-max", type=int, default=120)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        pa = Path(args.compare[0])
        pb = Path(args.compare[1])
        pa = pa if pa.exists() else outdir / pa
        pb = pb if pb.exists() else outdir / pb
        ra = json.loads(pa.read_text())
        rb = json.loads(pb.read_text())
        paired_compare(ra["rows"], rb["rows"],
                       ra.get("tag", pa.stem), rb.get("tag", pb.stem))
        return

    if not args.optimizer:
        raise SystemExit("需要 --optimizer 或 --compare")
    man = json.loads(Path(args.manifest).read_text())
    entries = [e for e in man["entries"] if args.n_min <= e["n"] <= args.n_max]
    if args.limit_per_n:
        kept, cnt = [], defaultdict(int)
        for e in entries:
            if cnt[e["n"]] < args.limit_per_n:
                kept.append(e)
                cnt[e["n"]] += 1
        entries = kept
    tag = args.tag or Path(args.optimizer).stem
    print(f"调参集: {args.manifest}（{man['meta']['total']} 条，本次用 {len(entries)} 条）")
    print(f"优化器: {args.optimizer}   → 结果将写入 {outdir / (tag + '.json')}")

    opt, _ = load_optimizer(args.optimizer)
    rows = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        s = load_sample(_ROOT, e["shard"], e["layout"])
        r = run_one(opt, s)
        r["key"] = f'{e["shard"]}#{e["layout"]}'
        r["n"] = e["n"]
        r["worker"] = e["worker"]
        rows.append(r)
        if not args.quiet and (i % 50 == 0 or i == len(entries)):
            el = time.time() - t0
            print(f"  {i}/{len(entries)}  已用 {el:.0f}s  "
                  f"预计剩余 {el / i * (len(entries) - i):.0f}s", flush=True)

    out = outdir / f"{tag}.json"
    out.write_text(json.dumps({"tag": tag, "optimizer": args.optimizer,
                               "manifest": args.manifest, "rows": rows}, indent=1))
    summarize(rows, tag)
    print(f"\n逐样本结果已保存: {out}")
    print(f"配对比较: tune_eval.py --compare {tag}.json <另一个>.json")


if __name__ == "__main__":
    main()
