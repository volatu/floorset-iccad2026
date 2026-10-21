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
cd "$(git rev-parse --show-toplevel)"
.venv/bin/python ml_baseline/train.py --max-samples 12000 --epochs 80 \
    --time-budget 2100            # ~14 min CPU; writes ml_baseline/model.pt
```

## Rerun evaluation
```bash
cd "$(git rev-parse --show-toplevel)/iccad2026contest"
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

## B-track (2026-10): vectorisation, reproducible evaluation, tuning set

### Speed
`build_features` was rewritten without its two per-sample Python loops (b2b
adjacency -> `index_fill_`, p2b aggregation -> flattened `index_add_`). Output is
bit-identical (`torch.equal` on real batches and on edge cases: duplicate /
self / reverse edges, all-padding, out-of-range indices).
Measured (6 threads, median of 5 interleaved rounds): 12.38 -> 5.43 ms/batch
(2.28x); full train step 22.14 -> 15.34 ms; 20-epoch training 134 -> 86 s.
The previous implementation is frozen in `ml_baseline/model_v1.py`
(rollback: `cp ml_baseline/model_v1.py ml_baseline/model.py`).
`--epochs` now defaults to 20 (see the paired result below).

### Reproducibility
`iccad2026contest/my_optimizer.py::_push_apart` shuffled the repair order with
the global unseeded `random`, so the same code drifted on 2-3 of the 100
validation cases between runs (max 0.19). It now uses a per-call
`random.Random(seed=0)`: two consecutive 100-case runs are case-by-case
identical and reproduce 3.2591 exactly.
Note: `my_optimizer_v2.py`'s SA stops on a wall-clock budget
(`while time.time() < t_end`), so v2 stays non-reproducible by design; A/B runs
involving v2 need repetition (or an iteration budget).

### Tuning set (B1)
- `experiments/make_tuning_set.py` -> `outputs/tuning/tuning_set.json`:
  1000 samples (10 per block count over n=21..120, all 100 workers, 1000
  distinct shards), excluding the files `train.py` selects.
- `ml_baseline/tune_eval.py`: weighted e^(n/12) score, per-size buckets,
  violation breakdown and a paired bootstrap comparison. 0.28 s/sample
  (~4 min per 1000).
- Resolution: SE ~0.021, i.e. it resolves ~0.04, whereas the 100-case
  validation set cannot resolve 0.1.
- It is a **relative** instrument: its absolute level is higher (4.30 vs 3.32 on
  the validation set) and its per-size difficulty profile differs, so read the
  size buckets and verify milestones on the validation set.

Paired results (JSONs under `outputs/evals/tuning/`):

| comparison | paired mean diff | 95% CI | verdict |
|---|---|---|---|
| author ckpt vs retrained | +0.025 | [-0.015, +0.067] | indistinguishable |
| 80 vs 20 epochs | -0.020 | [-0.062, +0.021] | indistinguishable |
| v1 vs v2 (200 samples) | -1.202 | [-1.330, -1.081] | v2 clearly better |

Transfer check: v2 minus v1 is -1.20 on the tuning set and about -1.02 on the
validation set (v1 mean cost 3.32 -> v2 ~2.30), i.e. same sign and comparable
magnitude; spot-checked v2 on test-id 0/50/99 gives 2.047 / 2.129 / 2.896. This
validates the instrument for **large** effects only; transfer of small (~0.04)
effects is still unverified.

### Known caveats
- `val_loss` is 86% the aspect-head term (that head is only 2.4% better than
  predicting the mean, corr 0.153) -> never use it as the improvement metric.
- `uv.lock` and `pyproject.toml` are currently out of sync: `uv sync --locked`
  fails, use `uv sync --frozen` (do not run `uv lock` casually).

### B2.0 attribution: the position head has no headroom left (2026-10-21)

`experiments/oracle_ceiling.py` monkey-patches `my_optimizer.predict` (the only
ML interface) and runs five variants over the 1000-sample tuning set with the
v1 pipeline. Same samples for every variant, so the numbers are paired
(bootstrap 95% CI over 1000 cases):

| variant | weighted | mean | vs model (paired diff, 95% CI) |
|---|---|---|---|
| none (no model) | 4.1708 | 4.3847 | +0.100 [+0.058, +0.141] -> model better |
| model (current) | **4.0197** | **4.2844** | baseline |
| center (GT centres) | 3.9865 | 4.2761 | -0.008 [-0.052, +0.036] -> indistinguishable |
| shape (GT w/h) | 4.0925 | 4.3370 | +0.053 [+0.004, +0.102] -> model better |
| both (GT centre + GT w/h) | 4.1193 | 4.3607 | +0.076 [+0.025, +0.128] -> model better |

Reading:

- The current model is worth **~0.10 cost (unweighted) / 0.15 (weighted)** over
  having no model at all, and the gain **grows with n** (-0.045 at n=20-39,
  -0.102 at 60-79, -0.159 at 100-119, -0.199 at 120) -- i.e. it pays off
  exactly where the official `e^(n/12)` weighting is concentrated.
- **Oracle GT centres buy nothing**: replacing the centre head with the ground
  truth is indistinguishable from the current model, and the per-bucket delta
  (model - center) oscillates within +-0.06 with no trend. Better centre
  regression cannot move the score.
- **Oracle GT shapes are worse than the model's shapes**, and the full
  GT-imitation (`both`) is statistically indistinguishable from having no model
  at all. The model's smooth shapes behave as a better packer prior than the GT
  values, which are coupled to GT's own topology (and v1 averages `log r` per
  MIB group, where GT areas differ by a median of 140%).
- Consequence for B2: "predict GT better" is exhausted. Further gains require
  changing **what** is predicted (a packer-aware target: order, cluster/edge
  assignment, density) or a cost-aware training objective -- not more capacity
  or better imitation.
- Caveat: this is the **v1** pipeline. v2 consumes `predict()` differently (SA
  seeds and moves), so repeat this probe on v2 before closing the
  model-improvement path.

Run:
```bash
uv run python experiments/oracle_ceiling.py                    # 1000 samples
uv run python experiments/oracle_ceiling.py --limit-per-n 2    # quick check
uv run python ml_baseline/tune_eval.py --compare oracle_model.json oracle_center.json
```
