#!/usr/bin/env python3
"""Held-out training-set evaluation harness.

Training used `train.py --max-samples 12000` which selects 108 shard files via
`torch.linspace(0, n_files-1, 108)`.  This harness selects files *outside* that
set so the tuning signal never touches the official validation set.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "iccad2026contest"))

from iccad2026_evaluate import evaluate_solution  # noqa: E402

DATA = os.environ.get("FLOORSET_DATA", os.path.join(_ROOT, "LiteTensorData", "floorset_lite"))
_TRAIN_N_FILES = int(os.environ.get("FLOORSET_TRAIN_FILES", "108"))


def _all_files():
    return sorted(glob.glob(os.path.join(DATA, "worker_*", "layouts*.th")))


def holdout_files():
    files = _all_files()
    sel = torch.linspace(0, len(files) - 1, _TRAIN_N_FILES).round().long().tolist()
    selset = set(sel)
    return [f for i, f in enumerate(files) if i not in selset]


def load_holdout(n_samples=60, seed=0):
    """Return a list of dicts with everything evaluate_solution needs."""
    files = holdout_files()
    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(files), generator=rng).tolist()
    files = [files[i] for i in perm]
    samples = []
    for fp in files:
        if len(samples) >= n_samples:
            break
        obj = torch.load(fp)
        area_con, b2b, p2b, pins, fp_sol, met = (
            obj[0], obj[1], obj[2], obj[3], obj[5], obj[6])
        n_layouts = area_con.shape[0]
        k = int(torch.randint(n_layouts, (1,), generator=rng).item())
        area = area_con[k, :, 0].float()
        con = area_con[k, :, 1:].float()
        n = area.shape[0]
        f = fp_sol[k].float()             # [w,h,x,y]
        tp = torch.full((n, 4), -1.0)
        for i in range(n):
            if con[i, 1] != 0:
                tp[i] = torch.tensor([f[i, 2], f[i, 3], f[i, 0], f[i, 1]])
            elif con[i, 0] != 0:
                tp[i, 2] = f[i, 0]
                tp[i, 3] = f[i, 1]
        samples.append({
            "area": area, "con": con, "b2b": b2b[k].float(),
            "p2b": p2b[k].float(), "pins": pins[k].float(), "tp": tp,
            "baseline": {"hpwl_baseline": float(met[k][6]) + float(met[k][7]),
                         "area_baseline": float(met[k][0])},
        })
    return samples


def eval_sample(optimizer, s):
    n = s["area"].shape[0]
    positions = optimizer.solve(n, s["area"], s["b2b"], s["p2b"], s["pins"],
                                s["con"], s["tp"])
    m = evaluate_solution(
        {"positions": positions, "runtime": 1.0}, s["baseline"], s["con"],
        s["b2b"], s["p2b"], s["pins"], s["area"],
        [tuple(r) for r in s["tp"].tolist()], median_runtime=1.0)
    return m


def summarize(ms, label=""):
    n = np.array([m.__dict__.get("block_count", 0) for m in ms])
    costs = np.array([m.cost for m in ms])
    feas = np.array([m.is_feasible for m in ms])
    grp = np.array([m.grouping_violations for m in ms])
    bnd = np.array([m.boundary_violations for m in ms])
    mib = np.array([m.mib_violations for m in ms])
    hg = np.array([m.hpwl_gap for m in ms])
    ag = np.array([m.area_gap for m in ms])
    vr = np.array([m.violations_relative for m in ms])
    print(f"[{label}] cases={len(ms)} feas={int(feas.sum())} "
          f"avg_cost={costs.mean():.3f} "
          f"grp={grp.mean():.2f} bnd={bnd.mean():.2f} mib={mib.mean():.2f} "
          f"hgap={hg.mean():.2f} agap={ag.mean():.2f} Vrel={vr.mean():.3f}")
    return {"cost": costs.mean(), "feasible": int(feas.sum()),
            "grp": grp.mean(), "bnd": bnd.mean(), "mib": mib.mean(),
            "hgap": hg.mean(), "agap": ag.mean(), "Vrel": vr.mean()}


if __name__ == "__main__":
    import importlib.util
    opt_path = sys.argv[1] if len(sys.argv) > 1 else "my_optimizer_v2.py"
    if not os.path.isabs(opt_path):
        opt_path = os.path.join(_ROOT, "iccad2026contest", opt_path)
    spec = importlib.util.spec_from_file_location("optmod", opt_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from iccad2026_evaluate import FloorplanOptimizer
    cls = None
    for name in dir(mod):
        o = getattr(mod, name)
        if isinstance(o, type) and issubclass(o, FloorplanOptimizer) and \
                o.__name__ != "FloorplanOptimizer":
            cls = o
            break
    opt = cls(verbose=False)
    samples = load_holdout(60)
    ms = [eval_sample(opt, s) for s in samples]
    summarize(ms, os.path.basename(opt_path))
