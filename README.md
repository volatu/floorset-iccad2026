# FloorSet-Flow: Constrained SoC Floorplanning via Pair-Biased DiT & Flow Matching

**Continuous Rectified Flow Matching for VLSI SoC Floorplanning** — built on [IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet) for **ICCAD 2026 CAD Contest Problem C**.

Traditional floorplanners rely on discrete combinatorial search (B\*-trees, Sequence Pairs, Simulated Annealing) or sparse GNN surrogates that struggle to jointly optimize wirelength, area, and hard geometric constraints. **FloorSet-Flow** reframes constrained floorplanning as **continuous generative transport**: a **Pair-Biased Diffusion Transformer (DiT)** trained with **Rectified Flow Matching** generates near-optimal, constraint-consistent global layouts in 15 ODE steps, followed by equivariant test-time augmentation, continuous legalization, and lightweight local refinement.

- **Quality Cost (`val100`, neutral runtime factor $R=1.0$):** **`1.2629`** (**-43.8%** over GNN + SA baseline `2.2470`)
- **Feasibility:** **`100 / 100`** (zero overlap, area, fixed-shape, preplaced, and MIB violations)
- **Efficiency:** **~5.0s / circuit** in pure PyTorch/Python with parallel Best-of-16 ODE sampling

<p align="center">
  <img src="images/flow_trajectory.png" alt="Rectified Flow Matching trajectory on FloorSet-Lite" width="100%">
</p>
<p align="center">
  <em>Actual 15-step Heun Flow Matching trajectory on <code>val100 #17</code> (38 macros): preplaced macros remain pinned from t=0 while boundary, clustered, and MIB macros self-organize into a near-legal layout before final legalization.</em>
</p>

---

## Why Flow Matching for Floorplanning?

1. **Constraint-Preserving Continuous Manifold**  
   Each macro is parameterized in a pin-centered canonical frame by 3 continuous degrees of freedom $(c_x, c_y, \log r)$, where $r = w / h$ and $(w, h)$ are derived analytically from target area. An exact projection operator enforces soft-block areas, fixed shapes, preplaced macros (inpainting-style), and Multi-Instantiation Block (MIB) shape sharing **by construction** at every training and ODE integration step.

2. **Pair-Biased DiT with Live Geometric Feedback**  
   Because SoC floorplans have $N \in [21, 120]$ macros, dense $N \times N$ all-to-all attention is tractable and eliminates sparse-GNN oversmoothing. At every point $(x_t, t)$ along the flow trajectory, the network recomputes exact pairwise overlap/abutment/repulsion bias and HPWL subgradients directly from the intermediate layout, letting the transformer resolve collisions and wirelength tension globally.

3. **Three-Stage Post-Training: Flow → Physics → Self-Distillation**  
   Pure imitation of ground-truth layouts leaves wirelength and boundary slack on the table. After **Stage 1 (Rectified Flow Matching)** pretraining, **Stage 2** fine-tunes with differentiable physical objectives (exact HPWL, smooth bounding-box area, pairwise overlap, boundary distance, and MST cluster compactness), and **Stage 3** runs **Best-of-$N$ self-distillation** on hard circuits to concentrate probability mass onto feasible, low-cost modes.

4. **Exact $D_4$ Symmetry TTA & Topology-Preserving Legalization**  
   At inference, parallel Best-of-$K$ Heun ODE trajectories run under exact $D_4$ dihedral symmetries (flips and transposes), map back into the canonical frame, and pass through dual-path legalization (wall-pinned continuous Adam legalization + constructive corner packing) plus a short 200-step targeted SA polish on the top-2 candidates.

> For exact equations, feature dimensions, and network internals, see [docs/architecture.md](docs/architecture.md).

---

## End-to-End Pipeline

<p align="center">
  <img src="images/pipeline.png" alt="FloorSet-Flow Pair-Biased DiT + Rectified Flow Matching Pipeline" width="100%">
</p>

---

## Benchmark Results (`FloorSet-Lite val100`, 100 Circuits)

In the ICCAD 2026 scoring formula, final cost multiplies layout quality by a runtime factor $\max(0.7,\ R^{\gamma})$, where $R$ is the solver's relative runtime against the benchmark median. To evaluate **pure algorithmic layout quality** independently of low-level runtime engineering, all results below report **Quality Cost with neutral runtime factor (`R = 1.0`)**, with wall-clock runtime listed separately. Even in unoptimized Python/PyTorch (without custom C++/CUDA kernels for legalization or SA), the full pipeline averages ~5.0s/circuit, so runtime-weighted scores would be lower still with standard systems optimization.

| Method | Quality Cost (`total_score`, R=1.0) | Avg Cost (R=1.0) | Feasible | `hpwl_gap` | `area_gap` | `V_rel` | Avg Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNN + Constructive Packing + SA baseline | 2.2470 | 2.3032 | 100/100 | — | — | — | 9.68s |
| Pair-Biased DiT — Stage 1 Flow Matching ($K=8$, no SA) | 1.4993 | 1.5067 | 100/100 | 0.2063 | 0.3541 | 0.0792 | 1.59s |
| + $D_4$ TTA, Wall-Pinned Continuous Legalizer & Light-SA ($K=8$) | 1.2833 | 1.2619 | 100/100 | 0.0545 | 0.1823 | 0.0583 | 5.49s |
| + Differentiable Physics Fine-Tuning & Self-Distillation ($K=8$) | 1.2672 | 1.2563 | 100/100 | 0.0493 | 0.1762 | 0.0586 | 4.65s |
| **Full Solver ($K=16$, $D_4$ TTA + Wall-Pinned Leg + Light-SA)** | **1.2629** | **1.2456** | **100/100** | **0.0416** | **0.1672** | **0.0580** | **5.05s** |

---

## Quick Start

### 1. Installation

```bash
# Using uv (recommended, matches pyproject.toml / uv.lock)
uv sync

# Or with pip
pip install -r requirements.txt
```

### 2. Model Checkpoint

Trained weights (`~154 MB`, excluded from git via `outputs/`) can be placed at `outputs/dit_base_self_distill/best.pt` or supplied via `--ckpt` / `FLOORSET_DIT_CKPT`.

### 3. Evaluation

```bash
# Evaluate on the 100-circuit FloorSet-Lite validation set (Quality Cost, R=1.0)
python dit_flow/eval_harness.py \
  --ckpt outputs/dit_base_self_distill/best.pt \
  --split val100 --k 16 --tta 1 --cont-leg 1 --sa-steps 200 --device cuda

# Run through the official ICCAD 2026 contest evaluator
FLOORSET_DIT_CKPT=outputs/dit_base_self_distill/best.pt \
  python iccad2026contest/iccad2026_evaluate.py --evaluate iccad2026contest/my_optimizer_dit.py
```

### 4. Training & Tests

```bash
# Stage 1: Rectified Flow Matching pretraining
python dit_flow/train.py --mode stage1 --preset base \
  --data-root LiteTensorDataSubset/floorset_lite --out-dir outputs/dit_base_stage1

# Stage 2: Differentiable physics fine-tuning
python dit_flow/train.py --mode stage2 --preset base \
  --init-ckpt outputs/dit_base_stage1/best.pt --out-dir outputs/dit_base_stage2

# Stage 3: Best-of-N self-distillation
python dit_flow/self_distill.py --phase all \
  --init-ckpt outputs/dit_base_stage2/best.pt --out-dir outputs/dit_base_self_distill

# Unit tests
python -m unittest discover -s dit_flow/tests
```

---

## Repository Structure

```text
├── dit_flow/                    # Core Pair-Biased DiT + Flow Matching solver
│   ├── model.py                 #   Pair-Biased DiT with dynamic geometry recomputation
│   ├── flow.py                  #   Rectified Flow Matching, Heun ODE sampler, guidance
│   ├── geometry.py              #   Canonical frame, D4 symmetries, exact project_state()
│   ├── physics_loss.py          #   Differentiable HPWL, area, overlap, boundary & MST losses
│   ├── legalizer.py             #   Wall-pinned continuous legalizer, corner packing & Light-SA
│   ├── train.py                 #   Stage 1 (FM) & Stage 2 (physics) training
│   ├── self_distill.py          #   Stage 3 Best-of-N self-distillation
│   ├── eval_harness.py          #   Standalone val100 evaluation harness
│   └── tests/                   #   Unit tests
├── iccad2026contest/            # Contest evaluation harness & FloorplanOptimizer wrapper
│   └── my_optimizer_dit.py      #   Drop-in contest optimizer powered by dit_flow
├── ml_baseline/                 # Earlier GNN + constructive packing baselines
├── experiments/                 # Profiling, SA trace, and ablation scripts
└── docs/
    ├── architecture.md          # Detailed equations, feature dims & training specs
    └── UPSTREAM_README.md       # Original IntelLabs/FloorSet dataset & contest README
```

---

## Acknowledgements & Citation

This project builds on the **FloorSet** dataset and **ICCAD 2026 CAD Contest Problem C** benchmark infrastructure by Intel Labs. For dataset format details and contest specifications, see [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) and [iccad2026contest/README.md](iccad2026contest/README.md).

```bibtex
@misc{mallappa2024floorsetvlsifloorplanning,
      title={FloorSet -- a VLSI Floorplanning Dataset with Design Constraints of Real-World SoCs},
      author={Uday Mallappa and Hesham Mostafa and Mikhail Galkin and Mariano Phielipp and Somdeb Majumdar},
      year={2024},
      eprint={2405.05480},
      archivePrefix={arXiv},
      primaryClass={cs.AR},
      url={https://arxiv.org/abs/2405.05480},
}
```

## License

Code in this repository is released under the [Apache-2.0 License](LICENSE). The FloorSet dataset is licensed by Intel Labs under [CC BY 4.0](https://huggingface.co/datasets/IntelLabs/FloorSet).
