# FloorSet vanilla-ML baseline (imitation + constructive skyline packing)

CPU-only baseline for the ICCAD 2026 FloorSet-Lite contest. New files only:
`ml_baseline/{model.py,train.py,model.pt,README.md}` and
`iccad2026contest/my_optimizer.py`. Data subset in `LiteTensorDataSubset/`.

## Files
- `model.py`  – hand-rolled 2-layer graph conv (normalized-adjacency matmul, no PyG).
  12-D node features; heads = normalized centre (sigmoid) + log aspect ratio.
- `train.py`  – imitation on GT `fp_sol` ([w,h,x,y] -> normalised centre + log(w/h)).
- `my_optimizer.py` – inference: predicts centres/shapes, packs with a
  width-constrained bottom-left skyline (core) + boundary bands around the core
  bbox; preplaced blocks are immovable obstacles. Overlap-free by construction,
  then self-checked with the official `check_*` functions + push-apart repair.

## Retrain
```bash
cd /home/almalinux/Learning/CAD/FloorSet
.venv/bin/python ml_baseline/train.py --max-samples 12000 --epochs 80 \
    --time-budget 2100            # ~14 min CPU; writes ml_baseline/model.pt
```

## Rerun evaluation
```bash
cd /home/almalinux/Learning/CAD/FloorSet/iccad2026contest
../.venv/bin/python iccad2026_evaluate.py --evaluate my_optimizer.py --save-solutions
```

## Final results (100-case validation, RuntimeFactor=1.0 local)
- **Total Score 3.2591** (official baseline 10.0000)
- **Feasible 100/100** (baseline 0/100)
- Avg cost 3.319 (min 2.06 / median 3.21 / max 5.34); avg runtime 0.267 s
- Per-size avg cost: n<45 -> 3.24; 45<=n<85 -> 3.35; n>=85 -> 3.33
- Overfit sanity: centre loss 0.03947 -> 0.00853. Train loss 0.04493 -> 0.03072
  (val best 0.03107, 80 epochs, 840 s).
- Data: 800 v2 shards (workers 26,51,63,14,87,69,48,35,42), 89,600 samples
  (n=21..120 all sizes); 12,000 used in-memory for training.

## v2 — search-side upgrade (no retraining)
`iccad2026contest/my_optimizer_v2.py` keeps the v1 model/packing as a feasible
base, then adds:
- **Cluster-first macro packing**: each cluster's members are packed as a
  connected sub-unit (width-constrained BL, connected-only; shelf fallback),
  units placed by skyline; boundary-flagged cluster members are stacked
  contiguously by a cluster-aware band packer.
- **SA polish** (soft blocks only; fixed exact, preplaced immutable) with moves:
  shift toward b2b-neighbour / cluster / layout centroids, rotate, aspect-nudge,
  position swap, cluster pull, and rigid component translate. Overlap-free by
  construction; internal objective mirrors the official cost
  `(1+0.5*(hpwl/hpwl0+area/area0-2))*exp(2*V_rel)` with Shapely-exact grouping
  (overlap or positive shared edge; corner-touch does NOT merge).
- Final official self-check; falls back to the v1 layout if polish ever regresses.

Run: `../.venv/bin/python iccad2026_evaluate.py --evaluate my_optimizer_v2.py --save-solutions`

### v2 results (100-case validation, RuntimeFactor=1.0 local)
| | v1 | v2 |
|---|---|---|
| Total Score | 3.2591 | **2.5063** |
| Feasible | 100/100 | **100/100** |
| Avg cost (min/med/max) | 3.319 (2.06/3.21/5.34) | **2.656 (1.89/2.63/4.75)** |
| Avg / max runtime | 0.27s / 0.87s | 9.12s / 13.99s |
| V_rel (soft) | 0.281 | **0.148** |
| HPWL gap / area gap | 1.07 / 0.67 | 1.14 / 0.78 |
- Per-size avg cost: n<45 2.76 (Vrel .196), 45-84 2.67 (Vrel .145), n>=85 2.57 (Vrel .120).

## Known weaknesses (v3)
- MIB is effectively unsatisfiable here: MIB group areas differ by a median of
  140%, so identical (w,h) would break the 1% area hard constraint -> an
  irreducible V_rel floor (~0.086) from mib violations.
- Remaining controllable cost is residual grouping (boundary-flagged clusters)
  and the HPWL/area quality gap (skyline is ~2x GT hpwl).
- Guided packing toward predicted positions and boundary snapping were tested
  and regressed on held-out training samples (proxy misranks boundary vs
  grouping), so they are disabled.
- v3: multi-start SA over several basins with a global (proxy) budget split,
  boundary-aware cluster macro placement (place a cluster macro on its members'
  shared required edge), and a differentiable/learned placement objective.

## v3 — search-side arms (no retraining)
`iccad2026contest/my_optimizer_v3.py`. By default it defers to the stable v2
algorithm (no regression). Arms are opt-in: `V3_ENABLE=1` plus `V3_MULTI`
(Arm A), `V3_ARM_B` (Arm B), `V3_SEED_W`/`V3_SEED_TOPK` (Arm C), `V3_COMPACT`.
All tuning was on held-out *training* files (`ml_baseline/holdout_eval.py`).

Ablation (adopted/reverted):
- **Arm A multi-start SA** — neutral on held-out (16-sample: 3.51 on/3.53 off);
  on full validation multi = single (both 2.547); the budget split hurt large-n.
  **Reverted.**
- **Arm B boundary-aware merge** — held-out large-n improved ~8% (3.736→3.426,
  grp 8.0→5.9, bnd 4.0→2.9) but full validation regressed (2.547 vs v2 2.506).
  Held-out gain did **not** transfer. **Reverted.**
- **Arm C interface-seed adjacency bonus** (top-10% weighted b2b pairs, reward a
  positive shared edge) — held-out 20-sample: S0.35 3.875 / S0.2 3.894 vs S0
  3.790 (worse); S0.1 neutral. **Reverted → the interface objective bonus did
  NOT improve official cost.** (Caution for a v4 GNN interface predictor.)
- Compaction pass + guided packing: regressed; disabled. A latent bug
  (`_merge_clusters` could move preplaced blocks) was found and fixed.

### Results
| metric | v1 | v2 | v3 (default) |
|---|---|---|---|
| Local Total Score | 3.2591 | 2.5063 | **2.5064** |
| **beta-median Total Score** | **2.2814** | 3.6380 | 3.6430 |
| Feasible | 100/100 | 100/100 | 100/100 |
| Avg cost (min/med/max) | 3.319 | 2.656 | 2.648 |
| Avg runtime | 0.27 s | 9.12 s | 9.16 s |
- beta-median (real runtime): R median 4.56, runtime-adj median 1.58, 73/100
  cases adj>1.5 → the SA time is heavily penalised; v1 (0.7-capped) wins the
  speed-realistic score even though its quality-only score is worst.
- Local success bar ≤2.25 was **not met** (2.5064). v4 should prioritise either
  speed (reach the runtime cap) or a representation upgrade (B*-tree/sequence
  pair) for the quality term; do not invest in a GNN interface predictor yet.
