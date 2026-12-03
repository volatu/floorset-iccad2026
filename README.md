<!-- Project Overview: Our ICCAD 2026 solution sits at the top; the upstream IntelLabs/FloorSet README follows below. -->

# FloorSet (ICCAD 2026 Problem C): Pair-Biased DiT + Flow Matching + Light-SA

This repository is built on [IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet) for **ICCAD 2026 CAD Contest Problem C (Data-Driven SoC Floorplanning)**. Our main solver replaces the earlier GNN + constructive-packing pipeline with a **Pair-Biased Diffusion Transformer (DiT) + Rectified Flow Matching** generator, followed by **D4 test-time augmentation, wall-pinned continuous legalization, and targeted light-SA repair**.

---

## Architecture

### End-to-End Pipeline

```mermaid
flowchart LR
  In["Problem Inputs<br/>(area, con, b2b, p2b, pins, target_pos)"] --> Norm["Canonical Frame &<br/>D4 TTA Batch (K samples)"]
  Norm --> ODE["Pair-Biased DiT<br/>15-step Heun ODE (x1-pred)"]
  ODE --> InvD4["Inverse D4 &<br/>project_state()"]
  InvD4 --> ContLeg["Wall-Pinned Continuous<br/>Legalizer (Adam, 180 steps)"]
  InvD4 --> PackLeg["Topology-Preserving<br/>Corner-Packing Legalizer"]
  ContLeg --> Rank["fast_eval_proxy<br/>Candidate Ranking"]
  PackLeg --> Rank
  Rank --> SA["Targeted Light-SA<br/>(top-2 candidates, 200 steps)"]
  SA --> Out["Verified Floorplan<br/>(0 hard violations)"]
```

### 1. State Space & Hard-Constraint Parameterization (`dit_flow/geometry.py`, `dit_flow/data.py`)

Instead of predicting raw pixel coordinates or discrete Sequence Pairs, the model operates in a **canonical normalized frame** (`Frame`: pin-weighted median origin and scale-normalized coordinates) and diffuses 3 continuous degrees of freedom per block:

$$s_i = (c_{x,i},\ c_{y,i},\ \log r_i), \quad r_i = \frac{w_i}{h_i}$$

Hard constraints are enforced **by construction** via `project_state()` at both training and every ODE sampling step (yielding `0` MIB/fixed/preplaced violations):
- **Soft blocks**: $w_i = \sqrt{a_i e^{\log r_i}},\ h_i = \sqrt{a_i e^{-\log r_i}}$ (exact target area).
- **Fixed-shape blocks**: $\log r_i$ locked to `fixed_log_r` so $(w_i, h_i)$ never drifts.
- **Preplaced blocks**: $(c_{x,i}, c_{y,i}, \log r_i)$ pinned to ground truth across all $t \in [0, 1]$ (inpainting-style).
- **MIB groups**: $\log r_i$ is synchronized across all members of each free MIB group (and scaled by $\sqrt{|g|}$ in `sample_prior` to preserve unit variance).

### 2. Pair-Biased DiT Backbone (`dit_flow/model.py`)

FloorSet circuits have $N \in [21, 120]$ blocks, making dense $N \times N$ all-to-all attention tractable and avoiding sparse-GNN oversmoothing or blind collisions between unconnected blocks.

| Preset | `d_model` | `n_heads` | `n_layers` | `d_pair` |
|---|---:|---:|---:|---:|
| `small` | 128 | 4 | 4 | 32 |
| `base` *(default ckpt)* | 256 | 8 | 8 | 48 |
| `large` | 384 | 8 | 12 | 64 |

- **Dynamic Geometry Recomputation (`_compute_dynamic_geometry`)**: At every forward pass $(x_t, t)$ (and optionally for self-conditioning $\hat{x}_1^{\text{sc}}$), the model recomputes:
  - **Node features** (`NODE_STATIC_DIM=40` + `NODE_DYN_SINGLE_DIM=15` $\times 2 + 1$ with self-cond): normalized `(cx, cy, log_r, w, h)`, signed distances to the 4 pin-box walls `(d_xL, d_xR, d_yB, d_yT)`, exact `p2b` and `b2b` HPWL subgradients $\sum w \cdot \text{sign}(\Delta c)$, and per-block total/relative overlap area.
  - **Pair features** (`PAIR_STATIC_DIM=10` + `PAIR_DYN_SINGLE_DIM=12` $\times 2$): static `b2b` weights, same-cluster / same-MIB indicators, plus dynamic `(dx, dy, dist, gap_x, gap_y, ov_x, ov_y, ov_area, is_ov, abut_score, repulse_x, repulse_y)`.
  - **Global conditioning** (`GLOBAL_COND_DIM=13`) + sinusoidal time embedding $t$.
- **`PairBiasedDiTBlock`**:
  - **AdaLN-Zero** modulation (`shift, scale, gate`) for both attention and FFN.
  - **QK-Norm** (`RMSNorm` per head) + **Pair Attention Bias** (`[B, H, N, N]` added to attention logits) + **Pair Value Aggregation** (`einsum("bhij,bijhd->bihd", attn, pair_v)` projected and summed with node attention output).
  - **SwiGLU** feed-forward network.
  - Predicts residual $\Delta s$ added to $x_t$ and projected via `project_state()` to produce clean state $\hat{x}_1$.

### 3. Three-Stage Training (`dit_flow/flow.py`, `dit_flow/physics_loss.py`, `dit_flow/train.py`, `dit_flow/self_distill.py`)

1. **Stage 1 — Rectified Flow Pretraining (`--mode stage1`)**
   - Linear interpolation $x_t = (1 - t) x_0 + t x_1$ with $x_1$-prediction, 80% logit-normal + 20% uniform $t$ sampling, and 50% self-conditioning.
   - Hybrid L2 + Smooth-L1 loss computed strictly on free coordinates (`mask & ~is_preplaced` for `xy`, `mask & ~is_fixed_shape` for `log_r`).
2. **Stage 2 — Differentiable Physics Fine-Tuning (`--mode stage2`)**
   - Combines FM anchor loss with `DifferentiablePhysicsLoss`: exact differentiable `b2b` + `p2b` HPWL, log-sum-exp smooth bounding-box area, pairwise overlap penalty, linear boundary wall-distance loss, and Prim-MST cluster compactness (with optional short unrolled ODE steps).
3. **Stage 3 — Best-of-$N$ Self-Distillation (`dit_flow/self_distill.py`)**
   - Runs Best-of-$N$ ODE + legalizer + SA on hard/large-$N$ graphs to collect feasible, low-cost winner layouts, then distills the Stage 2 model toward those high-quality modes.

### 4. Inference, Dual-Path Legalization & Light-SA (`iccad2026contest/my_optimizer_dit.py`, `dit_flow/legalizer.py`)

1. **Parallel Best-of-$K$ + Exact D4 TTA**: Half of the $K$ samples run in the canonical orientation and half under D4 symmetries (`flip_x`, `flip_y`, `transpose`), integrated via 15-step Heun ODE (`time_power=1.5`) and mapped back with `inv_d4_state()`.
2. **Dual-Path Legalization**:
   - **Wall-Pinned Continuous Legalizer** (`continuous_wall_legalize_batch`): 180-step Adam optimization in continuous space to eliminate residual overlap and align boundary/cluster blocks without destroying the DiT's global topology.
   - **Corner-Packing Legalizer** (`legalize_layout`): Topology-preserving Bottom-Left / Boundary-Wave constructive legalization on selected candidates.
3. **Proxy Ranking & Targeted Light-SA**: `fast_eval_proxy` scores all legalized candidates; the top-2 distinct candidates (`top_sa=2`) undergo a short 200-step local SA polish (`refine_layout_sa`) before returning the best feasible layout.

---

## Validation Results (`val100` / `LiteTensorDataTest`, 100 cases)

Following `AGENTS.md`, primary comparisons report **Quality Cost (`RuntimeFactor = 1.0`)**.

| Method / Stage | Quality Cost (`total_score`, R=1.0) | Avg Cost (R=1.0) | Feasible | `hpwl_gap` | `area_gap` | `V_rel` | Avg Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous baseline (`my_optimizer_v2`, GNN + SA) | 2.2470 | 2.3032 | 100/100 | — | — | — | 9.68s |
| DiT Stage 1 (`K=8`, corner legalizer, `sa=0`) | 1.4993 | 1.5067 | 100/100 | 0.2063 | 0.3541 | 0.0792 | 1.59s |
| DiT Wave 1 (`K=8`, TTA + wall-pinned leg, `sa=200`) | 1.2833 | 1.2619 | 100/100 | 0.0545 | 0.1823 | 0.0583 | 5.49s |
| DiT Wave 2 (`K=8`, Stage 2 + self-distill, `sa=200`) | 1.2672 | 1.2563 | 100/100 | 0.0493 | 0.1762 | 0.0586 | 4.65s |
| **DiT Wave 2 (`K=16`, TTA + wall-pinned leg, `sa=200`)** | **1.2629** | **1.2456** | **100/100** | **0.0416** | **0.1672** | **0.0580** | **5.05s** |

---

## Quick Start

### 1. Environment
```bash
# Using uv (recommended, matches pyproject.toml / uv.lock)
uv sync

# Or with pip
pip install -r requirements.txt
```

### 2. Model Weights
Model checkpoints (`~154 MB`) are excluded from git (`outputs/` is in `.gitignore`). Place your trained checkpoint (e.g., downloaded from GitHub Releases) at `outputs/dit_flow/best.pt` or pass `--ckpt` / `FLOORSET_DIT_CKPT`.

### 3. Evaluation
```bash
# Evaluate with the DiT harness on official val100 (Quality Cost, R=1.0)
python dit_flow/eval_harness.py \
  --ckpt outputs/dit_base_self_distill/best.pt \
  --split val100 --k 16 --tta 1 --cont-leg 1 --sa-steps 200 --device cuda

# Or run through the contest evaluator
FLOORSET_DIT_CKPT=outputs/dit_base_self_distill/best.pt \
  python iccad2026contest/iccad2026_evaluate.py --evaluate iccad2026contest/my_optimizer_dit.py
```

### 4. Training & Unit Tests
```bash
# Stage 1 (Flow Matching) -> Stage 2 (Physics fine-tuning) -> Best-of-N self-distillation
python dit_flow/train.py --mode stage1 --preset base --data-root LiteTensorDataSubset/floorset_lite --out-dir outputs/dit_base_stage1
python dit_flow/train.py --mode stage2 --preset base --init-ckpt outputs/dit_base_stage1/best.pt --out-dir outputs/dit_base_stage2
python dit_flow/self_distill.py --phase all --init-ckpt outputs/dit_base_stage2/best.pt --out-dir outputs/dit_base_self_distill

# Run dit_flow unit tests
python -m unittest discover -s dit_flow/tests
```

---

## Repository Layout
- `dit_flow/` — Pair-Biased DiT model, Flow Matching sampler, differentiable physics loss, continuous & corner-packing legalizers, self-distillation, evaluation harness, and unit tests.
- `iccad2026contest/my_optimizer_dit.py` — Contest-compatible `FloorplanOptimizer` wrapper for the DiT + Flow Matching + Light-SA solver.
- `iccad2026contest/my_optimizer{,_v2}.py` & `ml_baseline/` — Earlier GNN + constructive packing + SA baselines.
- `experiments/` — Profiling, SA trace, and solver ablation scripts.
- `design/` & `docs/` — Design briefs and earlier project notes.

---

<!-- Upstream IntelLabs/FloorSet README below -->

### FloorSet - a VLSI Floorplanning Dataset with Design Constraints of Real-World SoCs

## ICCAD 2026 Contest

FloorSet is the basis for the **ICCAD 2026 CAD Contest Problem C, The FloorSet Challenge: Data-Driven SoC Floorplanning**.

> **Contest participants:** Please refer to the [contest README](./iccad2026contest/README.md) for the authoritative getting started guide, constraint definitions, scoring details, and changelog. This top-level README covers the broader FloorSet dataset.

**Contest webpage:** https://www.iccad-contest.org/Problems.html

**Contest specification (PDF):** [FloorplanningContest_ICCAD_2026_v10.pdf](./iccad2026contest/FloorplanningContest_ICCAD_2026_v10.pdf)

### Contest Datasets

| Dataset | Samples | Purpose | Available |
|---------|---------|---------|-----------|
| **Training** | 1M | Train ML models | Yes (`LiteTensorData/`) |
| **Validation** | 100 | Local evaluation | Yes (`LiteTensorDataTest/`) |
| **Test** | 100 | Final ranking | Hidden |

All datasets contain floorplans with **21 to 120 blocks**.

### Quick Start

```bash
cd iccad2026contest/
cp optimizer_template.py my_optimizer.py
# Implement your algorithm in my_optimizer.py
python iccad2026_evaluate.py --evaluate my_optimizer.py
```

### Contest Infrastructure

The contest framework is in [`iccad2026contest/`](./iccad2026contest/):
- `iccad2026_evaluate.py` - Evaluation framework with auto-download dataloaders
- `optimizer_template.py` - B*-tree SA baseline (replace with your algorithm)
- `training_example.py` - Differentiable training loss example
- `README.md` - Detailed getting started guide

### Data Access

```python
from iccad2026_evaluate import get_training_dataloader, get_validation_dataloader

# Training data (1M samples) - auto-downloads from Hugging Face
train_loader = get_training_dataloader(batch_size=1, num_samples=1000)

# Validation data (100 samples) - auto-downloads from Hugging Face  
val_loader = get_validation_dataloader(batch_size=1)
```

---

## Overview 

FloorSet contains 2 MILLION floorplan benchmark circuits. These circuits reflect real-world constraints and objectives of the Floorplanning problem at SoC and sub-system hierarchies, which is a crucial component of the physical design flow. This dataset contains synthetic fixed-outline floorplan layouts in PyTorch tensor format.


<p align="center">
  <img src="images/test_layouts_noconst.gif" alt="GIF 0">
</p>




FloorSet is composed of two datasets:
1. **FloorSet-Prime** (1M layouts)
2. **FloorSet-Lite** (1M layouts)

*Each dataset includes 1M training samples, with hard constraints seen in modern design flows such as shape constraints, boundary constraints, grouping constraints, multi-instantiation blocks, fixed and pre-placement constraints. We also propose 100 testcases for the purpose of validating floorplanning algorithms.* 

FloorSet is intended to spur fundamental research on large-scale constrained optimization problems and alleviates the core issue of reproducibility in modern ML-driven solutions to such problems. FloorSet has the potential to be “the Floorplanning” benchmark for the academic research community and can speed up research in this domain. All data in FloorSet is synthetically generated based on an algorithm designed by us, with no external input.


<p align="center">
  <img src="images/primeflow.png" height=300>
</p>

### Example layouts from FloorSet-Prime dataset
| ![Image 1](images/primelayout21.png) <br> An example FloorSet-Prime layout with 21 partitions | ![Image 2](images/primelayout120.png) <br> An example FloorSet-Prime layout with 120 partitions |
|:--------------------------------------------------------------------------------------------:|:--------------------------------------------------------------------------------------------:|



### Example layouts from FloorSet-Lite dataset
| ![Image 1](images/litelayout23.png) <br> An example FloorSet-Lite layout with 21 partitions | ![Image 2](images/litelayout120.png) <br> An example FloorSet-Lite layout with 120 partitions |
|:--------------------------------------------------------------------------------------------:|:--------------------------------------------------------------------------------------------:|


### Layout distribution
| ![Image 5](images/prime_histogram.png) FloorSet-Prime benchmark distribution | ![Image 6](images/lite_histogram.png) FloorSet-Lite benchmark distribution |
|:--:|:--:|



## Prerequisites

- **Required Storage for Dataset:** 35 GB.
- **Prime Dataset:** 
  - Approximately 15 GB will be downloaded, expanding to around 25 GB when decompressed.
- **Lite Dataset:** 
  - Approximately 6.1 GB will be downloaded, expanding to around 9.5 GB when decompressed.


- ** Dependencies can be installed using pip:

```sh
pip install -r requirements.txt
```


## Loading the data

To load the dataset, 
1.  **Dataloader codes:** To load the datasets and iterate, use **primeLoader.py** and **liteLoader.py**. 
(Avoid shuffling by setting shuffle=False in the DataLoader), as it can lead to slower data loading times)
2.  **Validator code:** To report metrics for a floorplan solution, use *estimate_cost* in **validate.py**.
3.  **Wirelength and area calculation code:**   *calculate_weighted_b2b_wirelength, calculate_weighted_p2b_wirelength* in **cost.py** 

### Dataset Format

<p align="center">
  <img src="images/floorset_flow.png" height=300>
</p>


#### Inputs:

- **`area_target:`**  
  `batch_size x n_blocks`  
  Area targets for each block.

- **`b2b_connectivity:`**  
  `batch_size x b2b_edges x edge-weight`  
  Block-to-block connectivity.

- **`p2b_connectivity:`**  
  `batch_size x p2b_edges x edge-weight`  
  Pin-to-block connectivity.

- **`pins_pos:`**  
  `batch_size x n_pins x 2`  
  External pins or terminals `(x, y)` locations.

- **`placement_constraints:`**  
  `batch_size x n_blocks x 5`  
  Block-wise placement constraints [fixed, preplaced, multi-instantiation, cluster, boundary]:
  - **Fixed Flag:**  
    0/1: If 1, the shape should match the target polygon shape. Only the target polygon shape (not the location) should be inferred from the solution. Free to translate or rotate the target shape. 
  - **Preplaced Flag:**  
    0/1: If 1, the shape and location should match the target shape. The target polygon shape and location should be inferred from the solution. 
  - **Multi-instantiation Block (MIB):**  
    0 if no constraint, otherwise the index indicates the group ID that shares the shape. Each MIB group indicates instantiations of one master partition.  
    - For example, blocks with index-1 form the first MIB group, and blocks with index-2 form the second MIB group.
  - **Cluster:**  
    0 if no constraint, otherwise the index indicates the group ID that needs to be physically clustered (the union of polygons in the cluster should be one continuous polygon).  
    - For example, blocks with index-1 form the first cluster, and blocks with index-2 form the second cluster.
  - **Boundary:**  
    0 if no constraint.
    - **LEFT:** 1
    - **RIGHT:** 2
    - **TOP:** 4
    - **BOTTOM:** 8
    - **TOP-LEFT:** 5
    - **TOP-RIGHT:** 6
    - **BOTTOM-LEFT:** 9
    - **BOTTOM-RIGHT:** 10

#### Labels:

- **`sol:`**  
  `batch_size x n_blocks x vertices x 2`  
  Polygon shape of each block (target solution) containing a list of polygon vertices for each block.
  (For FloorSet-Lite, it is batch_size x n_blocks x 4, where we provide [w, h, x, y] for each block. In addition, we also provide the corresponding B*Tree representation.)

- **`metrics:`**  
  `[area, num_pins, num_total_nets, num_b2b_nets, num_p2b_nets, num_hardconstraints, b2b_weighted_wl, p2b_weighted_wl]`
  - **area:**  
    Target layout area of the bounding box.
  - **num_pins:**  
    Number of terminals (or pins) in the layout.
  - **num_total_nets:**  
    Total number of nets in the circuit.
  - **num_b2b_nets:**  
    Number of inter-block nets.
  - **num_p2b_nets:**  
    Number of terminal (or pin)-block nets.
  - **num_hardconstraints:**  
    Total number of hard constraints (a block can be part of multiple non-conflicting constraints).
  - **b2b_weighted_wl:**  
    Inter-block weighted wirelength (center-center Manhattan distance of the net * weight of the net).
  - **p2b_weighted_wl:**  
    Pin-block weighted wirelength (center-center Manhattan distance of the net * weight of the net).


## Intel Test Dataset

This repository includes a comprehensive Intel test dataset consisting of **200 static test circuits**—**100 FloorSet-Prime test cases** and **100 FloorSet-Lite test cases**—alongside **2 million training samples**. The purpose of this test dataset is to establish a standard validation protocol that is reproducible. To recap, FloorSet-Lite has "rectangular-only" partitions. 

### Dataset Details

- **Test Cases**: Each test case is annotated with placement constraints.
- **Optimal Metrics**: The optimal metrics for each test case are documented in the following files:
  - [`intel_testsuite.md`](./intel_testsuite.md)
  - [`intel_testsuite_lite.md`](./intel_testsuite_lite.md)

### Dataloaders

The dataloaders for these test circuits are implemented in the following Python scripts:
- `primetestLoader.py`
- `litetestLoader.py`



| ![GIF 1](images/test_layouts.gif) | ![GIF 2](images/test_layouts_noconst.gif) |
|:--------------------------------------------------------------------:|:--------------------------------------------------------------------:|
| FloorSet-Prime validation benchmarks, with placements and connectivity constraints                                                  | Corresponding layouts (connectivity and placement constraints removed for better visualization)                                                    |


## Citation

If you utilize this dataset for training machine learning models or validating floorplanning algorithms, we would appreciate it if you cite our work (https://arxiv.org/abs/2405.05480) [Accepted in ICCAD 2024].

```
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

This repository is released under the Apache-2.0 license. The license can be found in the LICENSE file. The dataset (https://huggingface.co/datasets/IntelLabs/FloorSet) is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0). 

## Contact

For any questions on the dataset, please email us:.

```
Uday Mallappa: uday.mallappa@intel.com
Hesham Mostafa: hesham.mostafa@intel.com
```
