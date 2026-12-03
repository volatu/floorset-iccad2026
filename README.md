<!-- Project Overview: Our ICCAD 2026 solution sits at the top; the upstream IntelLabs/FloorSet README follows below. -->

# FloorSet (ICCAD 2026 Problem C): Pair-Biased DiT + Flow Matching + Light-SA

This repository is built on [IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet) for **ICCAD 2026 CAD Contest Problem C (Data-Driven SoC Floorplanning)**. Our main solver replaces the earlier GNN + constructive-packing pipeline with a **Pair-Biased Diffusion Transformer (DiT) + Rectified Flow Matching** generator, followed by **D4 test-time augmentation, wall-pinned continuous legalization, and targeted light-SA repair**.

---

## Method Overview

1. **Hard-Constraint-Aware Continuous Representation (`dit_flow/geometry.py`, `dit_flow/data.py`)**
   - Diffuses 3 continuous variables per block in normalized frame coordinates: `(cx, cy, log(w/h))`.
   - Hard constraints are enforced by parameterization across training and inference (`0` MIB violations):
     - **Soft blocks**: $w = \sqrt{a e^{\log r}},\ h = \sqrt{a e^{-\log r}}$ (exact target area).
     - **MIB groups**: shared `log(w/h)` across group members.
     - **Fixed blocks**: locked `(w, h)`, only `(cx, cy)` diffused.
     - **Preplaced blocks**: pinned at ground-truth `(x, y, w, h)` across all flow timesteps.
2. **Pair-Biased DiT + Flow Matching (`dit_flow/model.py`, `dit_flow/flow.py`, `dit_flow/physics_loss.py`)**
   - Full self-attention Transformer with AdaLN-Zero timestep conditioning and $N \times N$ pairwise attention bias encoding static netlist/group topology (`b2b`, same-cluster, same-MIB) and dynamic geometric relations (relative offsets, edge gaps, pairwise overlap).
   - Trained with $x_1$-prediction Rectified Flow (Stage 1), differentiable physics fine-tuning (Stage 2: HPWL, bbox area, overlap, linear boundary distance, and cluster compactness), and **Best-of-N self-distillation** (`dit_flow/self_distill.py`).
3. **Inference, Continuous Legalization & Light-SA (`iccad2026contest/my_optimizer_dit.py`, `dit_flow/legalizer.py`)**
   - Parallel Best-of-$K$ Heun ODE sampling (15 steps) with **exact D4 symmetry TTA** (and optional late-ODE physics guidance / RePaint).
   - **Wall-pinned continuous legalizer**: Adam-based overlap removal and boundary/cluster alignment near the DiT output, followed by topology-preserving corner-packing legalization.
   - **Targeted light-SA**: short 200-step local SA polish on the top proxy candidates (`top_sa=2`) with official hard-constraint verification.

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
