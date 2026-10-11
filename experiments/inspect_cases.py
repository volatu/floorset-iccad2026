"""Inspect FloorSet validation set: constraint prevalence + GT feasibility."""
import json
import os
import sys
import collections
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import ContestEvaluator, evaluate_solution

OUTPUT_DIR = Path(os.environ.get("FLOORSET_OUTPUT_DIR", REPO / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ev = ContestEvaluator(data_path=REPO, verbose=False)
ev._load_dataset()
ds = ev.dataset

rows, bmask_hist = [], collections.Counter()
for idx in range(len(ds)):
    sample = ds[idx]
    inputs, labels = sample['input'], sample['label']
    area_target, b2b, p2b, pins, constraints = inputs
    n = int((area_target != -1).sum().item())
    cons = constraints[:n]
    fixed = int((cons[:, 0] != 0).sum())
    pre = int((cons[:, 1] != 0).sum())
    mib_g = len(cons[:, 2][(cons[:, 2] > 0)].unique())
    cl_g = len(cons[:, 3][(cons[:, 3] > 0)].unique())
    bnd = cons[:, 4][(cons[:, 4] > 0)]
    for b in bnd.tolist():
        bmask_hist[b] += 1

    baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    m = evaluate_solution(
        {'positions': target_pos, 'runtime': 1.0}, baseline, constraints,
        b2b, p2b, pins, area_target, target_pos, median_runtime=1.0)

    tot_area = float(area_target[:n][area_target[:n] > 0].sum())
    density = tot_area / baseline['area_baseline'] if baseline['area_baseline'] > 0 else -1
    rows.append(dict(idx=idx, n=n, fixed=fixed, pre=pre, mib_g=mib_g, cl_g=cl_g,
                     bnd=int(len(bnd)), gt_feasible=bool(m.is_feasible),
                     gt_vrel=float(m.violations_relative),
                     hpwl_base=baseline['hpwl_baseline'],
                     area_base=baseline['area_baseline'], density=density))

print(f"cases={len(rows)}  GT feasible={sum(r['gt_feasible'] for r in rows)}")
print("cases with preplaced>0:", sum(r['pre'] > 0 for r in rows))
print("cases with fixed-shape>0:", sum(r['fixed'] > 0 for r in rows))
print("cases with MIB groups:", sum(r['mib_g'] > 0 for r in rows))
print("cases with clusters:", sum(r['cl_g'] > 0 for r in rows))
print("cases with boundary blocks:", sum(r['bnd'] > 0 for r in rows))
print("GT soft V_rel>0 cases:", sum(r['gt_vrel'] > 0 for r in rows))
print("boundary bitmask hist:", dict(sorted(bmask_hist.items())))
dens = [r['density'] for r in rows]
print(f"packing density min/med/max: {min(dens):.3f}/{statistics.median(dens):.3f}/{max(dens):.3f}")
ns = [r['n'] for r in rows]
print(f"n: min={min(ns)} max={max(ns)}  first5={ns[:5]} last5={ns[-5:]}")
stats_path = OUTPUT_DIR / "case_stats.json"
with stats_path.open("w") as f:
    json.dump(rows, f, indent=1)
print(f"saved {stats_path}")
