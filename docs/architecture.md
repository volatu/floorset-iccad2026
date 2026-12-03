# Technical Architecture: Pair-Biased DiT + Flow Matching

This document details the mathematical formulation, model internals, three-stage training pipeline, and inference/legalization stack in `dit_flow/`. For a high-level overview and benchmark results, see [README.md](../README.md).

---

## 1. State Space & Hard-Constraint Parameterization

**Files:** `dit_flow/geometry.py`, `dit_flow/data.py`

Rather than predicting raw pixel coordinates or discrete sequence pairs, the solver operates in a **canonical normalized frame** (`Frame`: pin-weighted median origin and scale-normalized coordinates) and diffuses 3 continuous degrees of freedom per block:

$$s_i = (c_{x,i},\ c_{y,i},\ \log r_i), \quad r_i = \frac{w_i}{h_i}$$

Hard constraints are enforced **by construction** via `project_state()` during both training and every ODE sampling step (yielding zero area, MIB, fixed-shape, and preplaced violations):

- **Soft blocks**: $w_i = \sqrt{a_i e^{\log r_i}},\ h_i = \sqrt{a_i e^{-\log r_i}}$ (exact target area).
- **Fixed-shape blocks**: $\log r_i$ is locked to `fixed_log_r` so $(w_i, h_i)$ never drifts.
- **Preplaced blocks**: $(c_{x,i}, c_{y,i}, \log r_i)$ are pinned to ground truth across all $t \in [0, 1]$ (inpainting-style conditioning).
- **MIB groups**: $\log r_i$ is synchronized across all members of each free MIB group (and scaled by $\sqrt{|g|}$ in `sample_prior` to preserve unit variance).

---

## 2. Pair-Biased DiT Backbone

**File:** `dit_flow/model.py`

FloorSet circuits contain $N \in [21, 120]$ blocks, making dense $N \times N$ all-to-all attention tractable and avoiding sparse-GNN oversmoothing or blind collisions between unconnected blocks.

| Preset | `d_model` | `n_heads` | `n_layers` | `d_pair` |
|---|---:|---:|---:|---:|
| `small` | 128 | 4 | 4 | 32 |
| `base` *(default)* | 256 | 8 | 8 | 48 |
| `large` | 384 | 8 | 12 | 64 |

### Dynamic Geometry Recomputation (`_compute_dynamic_geometry`)

At every forward pass $(x_t, t)$ (and optionally for self-conditioning $\hat{x}_1^{\text{sc}}$), the model recomputes live geometric features from the current intermediate layout:

- **Node features** (`NODE_STATIC_DIM=40` + `NODE_DYN_SINGLE_DIM=15` $\times 2 + 1$ with self-conditioning):
  - Normalized `(cx, cy, log_r, w, h)`
  - Signed distances to the 4 pin-box walls `(d_xL, d_xR, d_yB, d_yT)`
  - Exact `p2b` and `b2b` HPWL subgradients $\sum w \cdot \text{sign}(\Delta c)$
  - Per-block total and relative overlap area
- **Pair features** (`PAIR_STATIC_DIM=10` + `PAIR_DYN_SINGLE_DIM=12` $\times 2$):
  - Static `b2b` connectivity weights, same-cluster / same-MIB indicators
  - Dynamic `(dx, dy, dist, gap_x, gap_y, ov_x, ov_y, ov_area, is_ov, abut_score, repulse_x, repulse_y)`
- **Global conditioning**: `GLOBAL_COND_DIM=13` concatenated with sinusoidal time embedding $t$.

### `PairBiasedDiTBlock`

Each transformer block combines:
- **AdaLN-Zero** modulation (`shift, scale, gate`) for both attention and FFN.
- **QK-Norm** (`RMSNorm` per head) + **Pair Attention Bias** (`[B, H, N, N]` added to attention logits) + **Pair Value Aggregation** (`einsum("bhij,bijhd->bihd", attn, pair_v)` projected and added to node attention output).
- **SwiGLU** feed-forward network.
- Residual prediction $\Delta s$ added to $x_t$ and projected via `project_state()` to produce clean state $\hat{x}_1$.

---

## 3. Three-Stage Training Pipeline

**Files:** `dit_flow/flow.py`, `dit_flow/physics_loss.py`, `dit_flow/train.py`, `dit_flow/self_distill.py`

1. **Stage 1 — Rectified Flow Pretraining (`--mode stage1`)**
   - Linear interpolation $x_t = (1 - t) x_0 + t x_1$ with $x_1$-prediction, 80% logit-normal + 20% uniform $t$ sampling, and 50% self-conditioning.
   - Hybrid L2 + Smooth-L1 loss computed strictly on free coordinates (`mask & ~is_preplaced` for `xy`, `mask & ~is_fixed_shape` for `log_r`).

2. **Stage 2 — Differentiable Physics Fine-Tuning (`--mode stage2`)**
   - Combines the Flow Matching anchor loss with `DifferentiablePhysicsLoss`:
     - Exact differentiable `b2b` + `p2b` HPWL
     - Log-sum-exp smooth bounding-box area
     - Pairwise overlap penalty
     - Linear boundary wall-distance loss
     - Prim-MST cluster compactness (with optional short unrolled ODE steps)

3. **Stage 3 — Best-of-$N$ Self-Distillation (`dit_flow/self_distill.py`)**
   - Runs Best-of-$N$ ODE + legalizer + Light-SA on hard/large-$N$ circuits to collect feasible, low-cost winner layouts, then distills the Stage 2 model toward those high-quality modes.

---

## 4. Inference, Dual-Path Legalization & Light-SA

**Files:** `iccad2026contest/my_optimizer_dit.py`, `dit_flow/legalizer.py`

1. **Parallel Best-of-$K$ + Exact $D_4$ TTA**
   - Half of the $K$ samples run in the canonical orientation and half under $D_4$ dihedral symmetries (`flip_x`, `flip_y`, `transpose`), integrated via 15-step Heun ODE (`time_power=1.5`) and mapped back with exact inverse transforms.

2. **Dual-Path Legalization**
   - **Wall-Pinned Continuous Legalizer** (`continuous_wall_legalize_batch`): 180-step Adam optimization in continuous space to eliminate residual overlap and align boundary/cluster blocks while preserving global topology from the DiT.
   - **Corner-Packing Legalizer** (`legalize_layout`): Topology-preserving Bottom-Left / Boundary-Wave constructive legalization on selected candidates.

3. **Proxy Ranking & Targeted Light-SA**
   - `fast_eval_proxy` scores all legalized candidates; the top-2 distinct candidates (`top_sa=2`) undergo a short 200-step local SA polish (`refine_layout_sa`) before returning the best feasible floorplan.
