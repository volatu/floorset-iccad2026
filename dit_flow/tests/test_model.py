"""Unit tests for PairBiasedDiT, Flow Matching, DifferentiablePhysicsLoss, and train.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Dict

import torch

from dit_flow.data import (
    GLOBAL_COND_DIM,
    NODE_STATIC_DIM,
    PAIR_STATIC_DIM,
    FloorSetShardDataset,
    build_problem_item,
    collate_floorplan_batch,
    split_shards,
)
from dit_flow.flow import ModelEMA, compute_fm_loss, sample_ode, sample_prior
from dit_flow.geometry import LOG_R_MAX, state_to_norm_boxes
from dit_flow.model import DiTConfig, PairBiasedDiT
from dit_flow.physics_loss import DifferentiablePhysicsLoss
from dit_flow.train import load_checkpoint, parse_args, run_training


def _make_synthetic_batch(seed: int = 0) -> Dict[str, torch.Tensor]:
    """Create a 2-sample collated batch with preplaced, fixed, MIB, cluster, and boundary constraints."""
    torch.manual_seed(seed)
    # Sample 1: N=6 blocks (preplaced, fixed, MIB-free pair, cluster pair, boundary)
    area1 = torch.tensor([10.0, 12.0, 8.0, 8.0, 9.0, 6.0], dtype=torch.float32)
    con1 = torch.tensor(
        [
            [0, 1, 0, 0, 0],  # 0: preplaced
            [1, 0, 0, 0, 0],  # 1: fixed
            [0, 0, 1, 1, 1],  # 2: mib=1, cluster=1, boundary=L
            [0, 0, 1, 1, 0],  # 3: mib=1, cluster=1
            [0, 0, 0, 2, 4],  # 4: cluster=2, boundary=T
            [0, 0, 0, 2, 2],  # 5: cluster=2, boundary=R
        ],
        dtype=torch.float32,
    )
    b2b1 = torch.tensor(
        [
            [0, 1, 2.0],
            [2, 3, 1.5],
            [4, 5, 3.0],
            [1, 4, 0.5],
        ],
        dtype=torch.float32,
    )
    pins1 = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=torch.float32)
    p2b1 = torch.tensor([[0, 0, 1.0], [2, 5, 2.0]], dtype=torch.float32)
    target_pos1 = torch.tensor(
        [
            [1.0, 1.0, 2.0, 5.0],     # preplaced [x, y, w, h]
            [-1.0, -1.0, 3.0, 4.0],   # fixed [-1, -1, w, h]
            [-1.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0, -1.0],
        ],
        dtype=torch.float32,
    )
    fp_sol1 = torch.tensor(
        [
            [2.0, 5.0, 1.0, 1.0],
            [3.0, 4.0, 4.0, 1.0],
            [2.0, 4.0, 0.0, 6.0],
            [2.0, 4.0, 2.0, 6.0],
            [3.0, 3.0, 5.0, 7.0],
            [2.0, 3.0, 8.0, 7.0],
        ],
        dtype=torch.float32,
    )
    item1 = build_problem_item(
        area1, con1, b2b1, p2b1, pins1, target_pos1, fp_sol_whxy=fp_sol1, d4_op=0
    )

    # Sample 2: N=4 blocks (tests variable-N padding!)
    area2 = torch.tensor([9.0, 9.0, 4.0, 6.0], dtype=torch.float32)
    con2 = torch.tensor(
        [
            [0, 0, 1, 1, 8],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
        ],
        dtype=torch.float32,
    )
    b2b2 = torch.tensor([[0, 1, 1.0], [1, 2, 2.0]], dtype=torch.float32)
    pins2 = torch.tensor([[0.0, 0.0], [8.0, 8.0]], dtype=torch.float32)
    p2b2 = torch.tensor([[0, 0, 1.0], [1, 2, 1.0]], dtype=torch.float32)
    target_pos2 = torch.tensor(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [5.0, 5.0, 2.0, 3.0],
        ],
        dtype=torch.float32,
    )
    fp_sol2 = torch.tensor(
        [
            [3.0, 3.0, 0.0, 0.0],
            [3.0, 3.0, 3.0, 0.0],
            [2.0, 2.0, 3.0, 3.0],
            [2.0, 3.0, 5.0, 5.0],
        ],
        dtype=torch.float32,
    )
    item2 = build_problem_item(
        area2, con2, b2b2, p2b2, pins2, target_pos2, fp_sol_whxy=fp_sol2, d4_op=0
    )
    return collate_floorplan_batch([item1, item2])


def _assert_hard_constraints(
    test_case: unittest.TestCase,
    x_state: torch.Tensor,
    batch: Dict[str, torch.Tensor],
) -> None:
    mask = batch["mask"].bool()
    is_prep = batch["is_preplaced"].bool()
    is_fix = batch["is_fixed_shape"].bool()
    mib_free = batch["mib_free_id"].long()

    test_case.assertTrue(torch.isfinite(x_state).all(), "x_state has NaN/Inf")
    # Padding entries strictly zero
    if (~mask).any():
        test_case.assertTrue(
            torch.allclose(x_state[~mask], torch.zeros_like(x_state[~mask]), atol=1e-6)
        )
    # log_r bounded
    test_case.assertTrue((x_state[mask, 2].abs() <= LOG_R_MAX + 1e-6).all())

    # Preplaced (cx, cy) exact
    if is_prep.any():
        test_case.assertTrue(
            torch.allclose(
                x_state[is_prep, :2],
                batch["fixed_xy_norm"][is_prep],
                atol=1e-5,
            )
        )
    # Fixed shape log_r and wh exact
    if is_fix.any():
        test_case.assertTrue(
            torch.allclose(
                x_state[is_fix, 2],
                batch["fixed_log_r"][is_fix],
                atol=1e-5,
            )
        )
    boxes = state_to_norm_boxes(
        x_state,
        batch["eff_area_norm"],
        is_fix,
        batch["fixed_wh_norm"],
        mask,
    )
    test_case.assertTrue(torch.isfinite(boxes).all())
    if is_fix.any():
        test_case.assertTrue(
            torch.allclose(boxes[is_fix, 2:4], batch["fixed_wh_norm"][is_fix], atol=1e-5)
        )

    # MIB free groups share identical log_r and identical (w, h)
    B = mask.shape[0]
    for b in range(B):
        max_g = int(mib_free[b].max().item())
        for g in range(1, max_g + 1):
            sel = (mib_free[b] == g) & mask[b]
            if int(sel.sum().item()) > 1:
                lr_g = x_state[b, sel, 2]
                test_case.assertTrue(
                    torch.allclose(lr_g, lr_g[0].expand_as(lr_g), atol=1e-5)
                )
                wh_g = boxes[b, sel, 2:4]
                test_case.assertTrue(
                    torch.allclose(wh_g, wh_g[0].unsqueeze(0).expand_as(wh_g), atol=1e-5)
                )


class TestDiTFlowModel(unittest.TestCase):
    def test_configs_and_forward_hard_constraints(self) -> None:
        batch = _make_synthetic_batch()
        B, N = batch["mask"].shape
        t = torch.tensor([0.25, 0.85], dtype=torch.float32)

        for cfg in (DiTConfig.small(), DiTConfig.base()):
            model = PairBiasedDiT(cfg).eval()
            x0 = sample_prior(batch, generator=torch.Generator().manual_seed(1))
            with torch.no_grad():
                out1 = model(x0, t, batch, x1_self_cond=None)
                out2 = model(x0, t, batch, x1_self_cond=out1)
            self.assertEqual(tuple(out1.shape), (B, N, 3))
            self.assertEqual(tuple(out2.shape), (B, N, 3))
            _assert_hard_constraints(self, out1, batch)
            _assert_hard_constraints(self, out2, batch)

        # Also check large config instantiation dimensions
        cfg_large = DiTConfig.large()
        self.assertEqual(cfg_large.d_model, 384)
        self.assertEqual(cfg_large.n_layers, 12)
        self.assertEqual(cfg_large.node_static_dim, NODE_STATIC_DIM)
        self.assertEqual(cfg_large.pair_static_dim, PAIR_STATIC_DIM)
        self.assertEqual(cfg_large.global_cond_dim, GLOBAL_COND_DIM)

    def test_real_shard_batch_forward(self) -> None:
        train_shards, _ = split_shards("LiteTensorDataSubset/floorset_lite", val_shards=40, seed=42)
        ds = FloorSetShardDataset(
            train_shards[:2],
            d4_augment=True,
            synth_mib_prob=0.5,
            max_cached_shards=2,
            max_samples=4,
            seed=7,
        )
        batch = collate_floorplan_batch([ds[0], ds[1]])
        model = PairBiasedDiT(DiTConfig.small()).eval()
        x0 = sample_prior(batch, generator=torch.Generator().manual_seed(2))
        t = torch.tensor([0.3, 0.7], dtype=torch.float32)
        with torch.no_grad():
            x1_hat = model(x0, t, batch)
        _assert_hard_constraints(self, x1_hat, batch)

    def test_backward_gradient_flow_fm_and_physics(self) -> None:
        batch = _make_synthetic_batch()
        model = PairBiasedDiT(DiTConfig.small()).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        phys_fn = DifferentiablePhysicsLoss()

        # Step 0 check: all grads exist and are finite
        opt.zero_grad()
        loss_fm, metrics_fm = compute_fm_loss(
            model, batch, self_cond_prob=1.0, generator=torch.Generator().manual_seed(3)
        )
        self.assertIn("loss", metrics_fm)
        self.assertIn("cx_loss", metrics_fm)
        self.assertIn("cy_loss", metrics_fm)
        self.assertIn("logr_loss", metrics_fm)
        loss_fm.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad on {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name}")
        opt.step()

        # Take 2 more steps (FM + Physics) so AdaLN-Zero gates and output_proj open up
        for step_idx in range(2):
            opt.zero_grad()
            x0 = sample_prior(batch, generator=torch.Generator().manual_seed(10 + step_idx))
            t = torch.tensor([0.5, 0.8], dtype=torch.float32)
            x1_hat = model(x0, t, batch, x1_self_cond=x0.detach())
            boxes = state_to_norm_boxes(
                x1_hat,
                batch["eff_area_norm"],
                batch["is_fixed_shape"],
                batch["fixed_wh_norm"],
                batch["mask"],
            )
            loss_phys, phys_comp = phys_fn(boxes, batch)
            loss_fm2, _ = compute_fm_loss(
                model, batch, self_cond_prob=0.5, generator=torch.Generator().manual_seed(20 + step_idx)
            )
            (loss_phys + loss_fm2).backward()
            if step_idx == 1:
                nonzero = [
                    name
                    for name, p in model.named_parameters()
                    if p.grad is not None and p.grad.abs().sum().item() > 0.0
                ]
                self.assertEqual(
                    len(nonzero),
                    len(list(model.parameters())),
                    f"Some params had zero grad: {[n for n, p in model.named_parameters() if p.grad.abs().sum().item() == 0.0]}",
                )
            opt.step()
        self.assertGreater(phys_comp["physics_loss"], 0.0)

    def test_physics_loss_semantics(self) -> None:
        phys_fn = DifferentiablePhysicsLoss()

        def _make_2block_case(cx1: float, cy1: float, cx2: float, cy2: float, bcode1: int = 0):
            # Two 0.2 x 0.2 blocks in cluster 1
            boxes = torch.tensor(
                [[[cx1, cy1, 0.2, 0.2], [cx2, cy2, 0.2, 0.2]]], dtype=torch.float32
            )
            batch = {
                "mask": torch.tensor([[True, True]]),
                "b2b_w_mat": torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float32),
                "p2b_block_idx": torch.tensor([[0]], dtype=torch.long),
                "p2b_pin_xy_norm": torch.tensor([[[0.0, 0.0]]], dtype=torch.float32),
                "p2b_weight": torch.tensor([[1.0]], dtype=torch.float32),
                "p2b_mask": torch.tensor([[True]]),
                "eff_area_norm": torch.tensor([[0.04, 0.04]], dtype=torch.float32),
                "hpwl_baseline_norm": torch.tensor([1.0], dtype=torch.float32),
                "area_baseline_norm": torch.tensor([0.1], dtype=torch.float32),
                "boundary_code": torch.tensor([[bcode1, 0]], dtype=torch.long),
                "cluster_id": torch.tensor([[1, 1]], dtype=torch.long),
            }
            return phys_fn(boxes, batch)

        # 1. Positive edge share (x1 + w1 == x2, aligned in y) -> grouping == 0, overlap == 0
        _, c_edge = _make_2block_case(0.0, 0.0, 0.2, 0.0, bcode1=1 | 8)
        self.assertAlmostEqual(c_edge["grouping_loss"], 0.0, places=7)
        self.assertAlmostEqual(c_edge["overlap_loss"], 0.0, places=7)
        self.assertAlmostEqual(c_edge["boundary_loss"], 0.0, places=7)

        # 2. Separated -> grouping > 0, overlap == 0
        _, c_sep = _make_2block_case(0.0, 0.0, 0.4, 0.0)
        self.assertGreater(c_sep["grouping_loss"], 0.0)
        self.assertAlmostEqual(c_sep["overlap_loss"], 0.0, places=7)

        # 3. Corner-only touch (x1+w1 == x2 and y1+h1 == y2) -> grouping > 0, overlap == 0
        _, c_corner = _make_2block_case(0.0, 0.0, 0.2, 0.2)
        self.assertGreater(c_corner["grouping_loss"], 0.0)
        self.assertAlmostEqual(c_corner["overlap_loss"], 0.0, places=7)

        # 4. Overlapping -> overlap > 0
        _, c_ov = _make_2block_case(0.0, 0.0, 0.1, 0.0)
        self.assertGreater(c_ov["overlap_loss"], 0.0)

        # 5. Violated boundary (block 0 is right of block 1, yet has boundary_code=1 Left)
        _, c_bnd = _make_2block_case(0.5, 0.0, 0.0, 0.0, bcode1=1)
        self.assertGreater(c_bnd["boundary_loss"], 0.0)

    def test_sample_ode_euler_heun_and_guidance(self) -> None:
        batch = _make_synthetic_batch()
        model = PairBiasedDiT(DiTConfig.small()).eval()
        phys_fn = DifferentiablePhysicsLoss()

        def _guidance(x1_hat: torch.Tensor, b: Dict[str, torch.Tensor]) -> torch.Tensor:
            boxes = state_to_norm_boxes(
                x1_hat, b["eff_area_norm"], b["is_fixed_shape"], b["fixed_wh_norm"], b["mask"]
            )
            loss, _ = phys_fn(boxes, b)
            return loss

        for solver in ("euler", "heun"):
            x_gen = sample_ode(
                model,
                batch,
                num_steps=4,
                solver=solver,
                time_power=1.5,
                guidance_fn=_guidance,
                guidance_scale=0.05,
                generator=torch.Generator().manual_seed(42),
            )
            _assert_hard_constraints(self, x_gen, batch)

    def test_sample_ode_guidance_t_min_and_inpaint_mask(self) -> None:
        batch = _make_synthetic_batch()
        model = PairBiasedDiT(DiTConfig.small()).eval()
        phys_fn = DifferentiablePhysicsLoss()
        calls = {"count": 0}

        def _counting_guidance(x1_hat: torch.Tensor, b: Dict[str, torch.Tensor]) -> torch.Tensor:
            calls["count"] += 1
            boxes = state_to_norm_boxes(
                x1_hat, b["eff_area_norm"], b["is_fixed_shape"], b["fixed_wh_norm"], b["mask"]
            )
            loss, _ = phys_fn(boxes, b)
            return loss

        # With num_steps=4 and t_start=0.0, max predictor t is < 0.99 so guidance_t_min=0.99 must skip all calls
        x_un = sample_ode(
            model, batch, num_steps=4, solver="heun", time_power=1.5,
            guidance_fn=None, guidance_scale=0.0, generator=torch.Generator().manual_seed(9),
        )
        x_skip = sample_ode(
            model, batch, num_steps=4, solver="heun", time_power=1.5,
            guidance_fn=_counting_guidance, guidance_scale=0.05, guidance_t_min=0.99,
            generator=torch.Generator().manual_seed(9),
        )
        self.assertEqual(calls["count"], 0)
        self.assertTrue(torch.allclose(x_un, x_skip, atol=1e-6))

        # Test inpaint_mask preserves known nodes strictly at inpaint_x1 while free nodes evolve
        B, N = batch["mask"].shape
        mask = batch["mask"].bool()
        inpaint_x1 = batch["x1_target"].clone()
        inpaint_mask = torch.zeros((B, N), dtype=torch.bool)
        inpaint_mask[0, :3] = True
        inpaint_mask[1, :2] = True
        inpaint_mask = inpaint_mask & mask
        free_movable = mask & (~inpaint_mask) & (~batch["is_preplaced"].bool())

        gen = torch.Generator().manual_seed(13)
        x0 = sample_prior(batch, generator=gen)
        t0 = 0.5
        x_init = (1.0 - t0) * x0 + t0 * inpaint_x1
        x_rep = sample_ode(
            model,
            batch,
            num_steps=4,
            solver="heun",
            time_power=1.5,
            t_start=t0,
            x_init=x_init,
            x1_self_cond_init=inpaint_x1,
            inpaint_mask=inpaint_mask,
            inpaint_x1=inpaint_x1,
            inpaint_x0=x0,
            generator=gen,
        )
        _assert_hard_constraints(self, x_rep, batch)
        self.assertTrue(
            torch.allclose(x_rep[inpaint_mask, :2], inpaint_x1[inpaint_mask, :2], atol=1e-5)
        )
        self.assertGreater(
            float((x_rep[free_movable, :2] - inpaint_x1[free_movable, :2]).abs().max().item()),
            1e-5,
        )

    def test_overfit_and_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "ckpt"
            args = parse_args(
                [
                    "--mode",
                    "overfit",
                    "--preset",
                    "small",
                    "--steps",
                    "20",
                    "--batch-size",
                    "2",
                    "--overfit-samples",
                    "2",
                    "--lr",
                    "1e-3",
                    "--eval-every",
                    "10",
                    "--save-every",
                    "10",
                    "--device",
                    "cpu",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            res = run_training(args)
            self.assertIsNotNone(res["init_eval_loss"])
            self.assertIsNotNone(res["final_eval_loss"])
            self.assertLess(
                res["final_eval_loss"],
                res["init_eval_loss"],
                "Overfit fixed-seed FM loss did not decrease over 20 steps",
            )
            best_pt = out_dir / "best.pt"
            latest_pt = out_dir / "latest.pt"
            self.assertTrue(best_pt.exists())
            self.assertTrue(latest_pt.exists())

            cfg_loaded, ckpt = load_checkpoint(best_pt, torch.device("cpu"))
            m_loaded = PairBiasedDiT(cfg_loaded)
            m_loaded.load_state_dict(ckpt["model"])
            ema = ModelEMA(m_loaded)
            ema.load_state_dict(ckpt["ema"])
            ema.apply_to(m_loaded)

            # Stage 2 checkpoint init sanity (2 steps)
            out_s2 = Path(tmpdir) / "s2"
            args_s2 = parse_args(
                [
                    "--mode",
                    "stage2",
                    "--preset",
                    "small",
                    "--init-ckpt",
                    str(best_pt),
                    "--steps",
                    "2",
                    "--batch-size",
                    "2",
                    "--max-samples",
                    "4",
                    "--unroll-steps",
                    "2",
                    "--eval-every",
                    "2",
                    "--save-every",
                    "2",
                    "--device",
                    "cpu",
                    "--out-dir",
                    str(out_s2),
                ]
            )
            res_s2 = run_training(args_s2)
            self.assertTrue((out_s2 / "latest.pt").exists())
            self.assertIn("physics_loss", res_s2["last_metrics"])


if __name__ == "__main__":
    unittest.main()
