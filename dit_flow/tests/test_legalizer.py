"""Unit tests for dit_flow.legalizer, MyDiTOptimizer, and eval_harness."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "iccad2026contest") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "iccad2026contest"))

from dit_flow.legalizer import (  # noqa: E402
    fast_eval_proxy,
    legalize_layout,
    refine_layout_sa,
)
from iccad2026contest.iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator,
    evaluate_solution,
)
from litetestLoader import FloorplanDatasetLiteTest  # noqa: E402


class TestFastEvalProxy(unittest.TestCase):
    """Verify fast_eval_proxy matches official iccad2026_evaluate.evaluate_solution."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        cls.ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)

    def test_exact_match_on_real_validation_cases(self) -> None:
        rng = np.random.default_rng(123)
        for idx in [0, 1, 7, 15, 30, 50, 75, 99]:
            sample = self.ds[idx]
            area_t, b2b, p2b, pins, con = sample["input"]
            bc = int((area_t != -1).sum().item())
            baseline, gt_pos = self.ev._extract_baseline(
                idx, sample["label"], b2b, p2b, pins, bc
            )
            gt_arr = np.asarray(gt_pos, dtype=np.float64)

            for tag, arr in [
                ("gt", gt_arr),
                ("perturbed", gt_arr + rng.normal(0.0, 0.5, size=gt_arr.shape)),
            ]:
                pos_list = [tuple(row) for row in arr.tolist()]
                off = evaluate_solution(
                    {"positions": pos_list, "runtime": 1.0},
                    baseline,
                    con,
                    b2b,
                    p2b,
                    pins,
                    area_t,
                    gt_pos,
                    median_runtime=1.0,
                )
                proxy = fast_eval_proxy(
                    arr,
                    area_t[:bc],
                    con[:bc],
                    b2b,
                    p2b,
                    pins,
                    np.asarray(gt_pos, dtype=np.float64),
                    hpwl_ref=baseline["hpwl_baseline"],
                    area_ref=baseline["area_baseline"],
                )
                msg = f"idx={idx} ({tag})"
                self.assertAlmostEqual(off.cost, proxy["cost"], places=5, msg=msg)
                self.assertEqual(off.is_feasible, proxy["is_feasible"], msg=msg)
                self.assertEqual(off.overlap_violations, proxy["overlap_count"], msg=msg)
                self.assertEqual(off.area_violations, proxy["area_viol"], msg=msg)
                self.assertEqual(off.dimension_violations, proxy["dim_viol"], msg=msg)
                self.assertEqual(off.boundary_violations, proxy["boundary_viol"], msg=msg)
                self.assertEqual(off.grouping_violations, proxy["grouping_viol"], msg=msg)
                self.assertEqual(off.mib_violations, proxy["mib_viol"], msg=msg)
                self.assertAlmostEqual(off.hpwl_total, proxy["hpwl"], places=4, msg=msg)
                self.assertAlmostEqual(off.bbox_area, proxy["bbox_area"], places=4, msg=msg)
                self.assertAlmostEqual(off.violations_relative, proxy["v_rel"], places=6, msg=msg)

    def test_unclamped_mode_is_monotone_below_baseline(self) -> None:
        area = np.array([100.0, 100.0], dtype=np.float64)
        con = np.zeros((2, 5), dtype=np.float64)
        b2b = np.array([[0, 1, 1.0]], dtype=np.float64)
        p2b = np.empty((0, 3), dtype=np.float64)
        pins = np.empty((0, 2), dtype=np.float64)
        # Disjoint boxes with HPWL=10 and bbox=200 vs HPWL=20 and bbox=300, with large ref
        p_better = np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 10.0, 10.0]])
        p_worse = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 0.0, 10.0, 10.0]])
        e_b = fast_eval_proxy(p_better, area, con, b2b, p2b, pins, hpwl_ref=100.0, area_ref=1000.0, unclamped=True)
        e_w = fast_eval_proxy(p_worse, area, con, b2b, p2b, pins, hpwl_ref=100.0, area_ref=1000.0, unclamped=True)
        self.assertLess(e_b["raw_cost"], e_w["raw_cost"])
        self.assertLess(e_b["cost"], e_w["cost"])

    def test_grouping_edge_touch_vs_gap_vs_corner(self) -> None:
        area = np.array([100.0, 100.0], dtype=np.float64)
        con = np.array(
            [
                [0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0],
            ],
            dtype=np.float64,
        )
        b2b = np.empty((0, 3), dtype=np.float64)
        p2b = np.empty((0, 3), dtype=np.float64)
        pins = np.empty((0, 2), dtype=np.float64)
        area_t = torch.tensor(area, dtype=torch.float32)
        con_t = torch.tensor(con, dtype=torch.float32)
        b2b_t = torch.zeros((0, 3), dtype=torch.float32)
        p2b_t = torch.zeros((0, 3), dtype=torch.float32)
        pins_t = torch.zeros((0, 2), dtype=torch.float32)
        baseline = {"hpwl_baseline": 1.0, "area_baseline": 200.0}

        cases = [
            ("edge_touch", np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 0.0, 10.0, 10.0]])),
            ("gap_1e-7", np.array([[0.0, 0.0, 10.0, 10.0], [10.0 + 1e-7, 0.0, 10.0, 10.0]])),
            ("corner_only", np.array([[0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 10.0, 10.0]])),
        ]
        for name, pos_arr in cases:
            pos_list = [tuple(r) for r in pos_arr.tolist()]
            off = evaluate_solution(
                {"positions": pos_list, "runtime": 1.0},
                baseline,
                con_t,
                b2b_t,
                p2b_t,
                pins_t,
                area_t,
                None,
                median_runtime=1.0,
            )
            proxy = fast_eval_proxy(
                pos_arr, area, con, b2b, p2b, pins, hpwl_ref=1.0, area_ref=200.0
            )
            self.assertEqual(off.grouping_violations, proxy["grouping_viol"], msg=name)
            if name == "edge_touch":
                self.assertEqual(proxy["grouping_viol"], 0)
            else:
                self.assertEqual(proxy["grouping_viol"], 1)


class TestLegalizeLayout(unittest.TestCase):
    """Verify 100% hard-constraint feasibility, speed, and quality preservation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        cls.ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)

    def _build_opt_target(self, con: torch.Tensor, gt_pos: list, bc: int) -> np.ndarray:
        opt_target = np.full((bc, 4), -1.0, dtype=np.float64)
        for i in range(bc):
            if con[i, 1] != 0:
                opt_target[i] = gt_pos[i]
            elif con[i, 0] != 0:
                opt_target[i, 2:] = gt_pos[i][2:]
        return opt_target

    def test_adversarial_n120_collapsed_origin_and_speed(self) -> None:
        idx = 99  # N=120 with preplaced, fixed, MIB, cluster, boundary
        sample = self.ds[idx]
        area_t, b2b, p2b, pins, con = sample["input"]
        bc = int((area_t != -1).sum().item())
        baseline, gt_pos = self.ev._extract_baseline(
            idx, sample["label"], b2b, p2b, pins, bc
        )
        opt_target = self._build_opt_target(con, gt_pos, bc)

        raw = np.zeros((bc, 4), dtype=np.float64)
        raw[:, 2] = 1.0
        raw[:, 3] = 1.0

        t0 = time.perf_counter()
        leg0 = legalize_layout(
            raw, area_t[:bc], con[:bc], b2b, p2b, pins,
            target_pos=opt_target, sa_steps=0, rng=np.random.default_rng(7),
        )
        elapsed0 = time.perf_counter() - t0
        self.assertLess(elapsed0, 0.4, f"N=120 sa=0 took {elapsed0:.3f}s (>= 0.4s)")

        leg200 = legalize_layout(
            raw, area_t[:bc], con[:bc], b2b, p2b, pins,
            target_pos=opt_target, sa_steps=200, rng=np.random.default_rng(7),
        )
        for sa_steps, leg in ((0, leg0), (200, leg200)):
            self.assertEqual(len(leg), bc)
            m = evaluate_solution(
                {"positions": leg, "runtime": 1.0},
                baseline,
                con,
                b2b,
                p2b,
                pins,
                area_t,
                gt_pos,
                median_runtime=1.0,
            )
            self.assertTrue(m.is_feasible, f"Infeasible at sa_steps={sa_steps}")
            self.assertEqual(m.overlap_violations, 0)
            self.assertEqual(m.area_violations, 0)
            self.assertEqual(m.dimension_violations, 0)
            self.assertEqual(m.mib_violations, 0)

    def test_near_gt_quality_preserved(self) -> None:
        rng = np.random.default_rng(99)
        for idx, max_cost in [(0, 2.0), (29, 2.0), (99, 1.85)]:
            sample = self.ds[idx]
            area_t, b2b, p2b, pins, con = sample["input"]
            bc = int((area_t != -1).sum().item())
            baseline, gt_pos = self.ev._extract_baseline(
                idx, sample["label"], b2b, p2b, pins, bc
            )
            opt_target = self._build_opt_target(con, gt_pos, bc)
            gt_arr = np.asarray(gt_pos, dtype=np.float64)
            scale = float(np.sqrt(np.mean(np.maximum(area_t[:bc].numpy(), 1.0))))
            noisy = gt_arr.copy()
            noisy[:, 0] += rng.normal(0.0, 0.03 * scale, size=bc)
            noisy[:, 1] += rng.normal(0.0, 0.03 * scale, size=bc)
            noisy[:, 2] *= rng.uniform(0.97, 1.03, size=bc)
            noisy[:, 3] *= rng.uniform(0.97, 1.03, size=bc)

            t0 = time.perf_counter()
            leg = legalize_layout(
                noisy, area_t[:bc], con[:bc], b2b, p2b, pins,
                target_pos=opt_target, sa_steps=0, rng=rng, order_mode="bnd_wave",
            )
            elapsed = time.perf_counter() - t0
            if bc == 120:
                self.assertLess(elapsed, 0.4, f"N=120 bnd_wave took {elapsed:.3f}s")
            m = evaluate_solution(
                {"positions": leg, "runtime": 1.0},
                baseline,
                con,
                b2b,
                p2b,
                pins,
                area_t,
                gt_pos,
                median_runtime=1.0,
            )
            self.assertTrue(m.is_feasible, f"idx={idx}")
            self.assertEqual(m.mib_violations, 0, f"idx={idx}")
            self.assertLess(m.cost, max_cost, f"idx={idx} cost={m.cost} (hg={m.hpwl_gap:.3f}, ag={m.area_gap:.3f})")

    def test_refine_layout_sa_monotone_and_feasible(self) -> None:
        sample = self.ds[10]
        area_t, b2b, p2b, pins, con = sample["input"]
        bc = int((area_t != -1).sum().item())
        baseline, gt_pos = self.ev._extract_baseline(
            10, sample["label"], b2b, p2b, pins, bc
        )
        opt_target = self._build_opt_target(con, gt_pos, bc)

        raw = np.zeros((bc, 4), dtype=np.float64)
        raw[:, 0] = np.arange(bc) * 0.5
        raw[:, 2] = np.sqrt(np.maximum(area_t[:bc].numpy(), 1.0))
        raw[:, 3] = np.sqrt(np.maximum(area_t[:bc].numpy(), 1.0))

        leg = legalize_layout(
            raw, area_t[:bc], con[:bc], b2b, p2b, pins, target_pos=opt_target, sa_steps=0
        )
        hpwl_ref = baseline["hpwl_baseline"]
        area_ref = baseline["area_baseline"]

        before = fast_eval_proxy(
            np.asarray(leg, dtype=np.float64),
            area_t[:bc], con[:bc], b2b, p2b, pins,
            target_pos=opt_target, hpwl_ref=hpwl_ref, area_ref=area_ref, unclamped=True,
        )
        refined = refine_layout_sa(
            leg, area_t[:bc], con[:bc], b2b, p2b, pins,
            target_pos=opt_target, sa_steps=200, hpwl_ref=hpwl_ref, area_ref=area_ref,
            rng=np.random.default_rng(11),
        )
        after = fast_eval_proxy(
            np.asarray(refined, dtype=np.float64),
            area_t[:bc], con[:bc], b2b, p2b, pins,
            target_pos=opt_target, hpwl_ref=hpwl_ref, area_ref=area_ref, unclamped=True,
        )
        self.assertTrue(after["is_feasible"])
        self.assertEqual(after["overlap_count"], 0)
        self.assertEqual(after["area_viol"], 0)
        self.assertEqual(after["dim_viol"], 0)
        self.assertEqual(after["mib_viol"], 0)
        self.assertLessEqual(after["raw_cost"], before["raw_cost"] + 1e-12)

    def test_heavy_overlap_multiple_cases(self) -> None:
        rng = np.random.default_rng(2026)
        for idx in [0, 7, 35, 70]:
            sample = self.ds[idx]
            area_t, b2b, p2b, pins, con = sample["input"]
            bc = int((area_t != -1).sum().item())
            baseline, gt_pos = self.ev._extract_baseline(
                idx, sample["label"], b2b, p2b, pins, bc
            )
            opt_target = self._build_opt_target(con, gt_pos, bc)

            raw = np.zeros((bc, 4), dtype=np.float64)
            raw[:, 0] = rng.normal(0.0, 2.0, size=bc)
            raw[:, 1] = rng.normal(0.0, 2.0, size=bc)
            raw[:, 2] = np.sqrt(np.maximum(area_t[:bc].numpy(), 1.0)) * rng.uniform(0.6, 1.5, size=bc)
            raw[:, 3] = np.sqrt(np.maximum(area_t[:bc].numpy(), 1.0)) * rng.uniform(0.6, 1.5, size=bc)

            leg = legalize_layout(
                raw, area_t[:bc], con[:bc], b2b, p2b, pins,
                target_pos=opt_target, sa_steps=50, rng=rng,
            )
            m = evaluate_solution(
                {"positions": leg, "runtime": 1.0},
                baseline, con, b2b, p2b, pins, area_t, gt_pos, median_runtime=1.0,
            )
            self.assertTrue(m.is_feasible, f"Failed idx={idx}")
            self.assertEqual(m.overlap_violations, 0)
            self.assertEqual(m.area_violations, 0)
            self.assertEqual(m.dimension_violations, 0)
            self.assertEqual(m.mib_violations, 0)

    def test_preplaced_jam_stage_c_fallback_and_mib(self) -> None:
        area = np.array([100.0, 25.0, 36.0, 36.0], dtype=np.float64)
        con = np.array(
            [
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
            ],
            dtype=np.float64,
        )
        tpos = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [-1.0, -1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0, -1.0],
            ],
            dtype=np.float64,
        )
        raw = np.array(
            [
                [50.0, 50.0, 2.0, 2.0],
                [0.0, 0.0, 5.0, 5.0],
                [0.0, 0.0, 9.0, 4.0],
                [0.0, 0.0, 4.0, 9.0],
            ],
            dtype=np.float64,
        )
        b2b = np.empty((0, 3), dtype=np.float64)
        p2b = np.empty((0, 3), dtype=np.float64)
        pins = np.empty((0, 2), dtype=np.float64)

        leg = legalize_layout(raw, area, con, b2b, p2b, pins, target_pos=tpos, sa_steps=50)
        ev = fast_eval_proxy(
            np.asarray(leg, dtype=np.float64), area, con, b2b, p2b, pins, target_pos=tpos
        )
        self.assertTrue(ev["is_feasible"])
        self.assertEqual(ev["overlap_count"], 0)
        self.assertEqual(ev["area_viol"], 0)
        self.assertEqual(ev["dim_viol"], 0)
        self.assertEqual(ev["mib_viol"], 0)
        self.assertAlmostEqual(leg[0][0], 0.0, places=5)
        self.assertAlmostEqual(leg[0][1], 0.0, places=5)
        self.assertAlmostEqual(leg[0][2], 10.0, places=5)
        self.assertAlmostEqual(leg[0][3], 10.0, places=5)


class TestMyDiTOptimizerAndValidate(unittest.TestCase):
    """Verify MyDiTOptimizer checkpoint loading, solve(), and official --validate."""

    def test_load_train_style_ema_checkpoint(self) -> None:
        from dit_flow.flow import ModelEMA
        from dit_flow.model import DiTConfig, PairBiasedDiT
        from iccad2026contest.my_optimizer_dit import MyDiTOptimizer

        cfg = DiTConfig.small()
        model = PairBiasedDiT(cfg)
        ema = ModelEMA(model, decay=0.999)
        # Perturb EMA weights distinctly from raw model weights so we verify EMA is loaded
        with torch.no_grad():
            for p in ema.ema_model.parameters():
                p.add_(0.1234)
        ema_sd = ema.state_dict()
        payload = {
            "config": asdict(cfg),
            "model": model.state_dict(),
            "ema": ema_sd,
            "step": 10,
            "mode": "stage1",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "best.pt"
            torch.save(payload, ckpt_path)
            opt = MyDiTOptimizer(ckpt_path=str(ckpt_path), k=1, steps=2, sa_steps=0, device="cpu")
            first_key = next(iter(ema_sd["model"].keys()))
            self.assertTrue(
                torch.allclose(opt.model.state_dict()[first_key], ema_sd["model"][first_key])
            )

    def test_optimizer_solve_on_real_case(self) -> None:
        from iccad2026contest.my_optimizer_dit import MyDiTOptimizer

        ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)
        sample = ds[0]
        area_t, b2b, p2b, pins, con = sample["input"]
        bc = int((area_t != -1).sum().item())
        baseline, gt_pos = ev._extract_baseline(0, sample["label"], b2b, p2b, pins, bc)

        opt_target = torch.full((bc, 4), -1.0)
        for i in range(bc):
            if con[i, 1] != 0:
                opt_target[i] = torch.tensor(gt_pos[i])
            elif con[i, 0] != 0:
                opt_target[i, 2:] = torch.tensor(gt_pos[i][2:])

        opt = MyDiTOptimizer(
            ckpt_path=str(_REPO_ROOT / "outputs" / "dit_flow" / "__nonexistent__.pt"),
            k=2,
            steps=3,
            sa_steps=20,
            solver="euler",
            device="cpu",
        )
        pos = opt.solve(bc, area_t, b2b, p2b, pins, con, opt_target)
        self.assertEqual(len(pos), bc)
        m = evaluate_solution(
            {"positions": pos, "runtime": 1.0},
            baseline, con, b2b, p2b, pins, area_t, gt_pos, median_runtime=1.0,
        )
        self.assertTrue(m.is_feasible)
        self.assertEqual(m.overlap_violations, 0)
        self.assertEqual(m.area_violations, 0)
        self.assertEqual(m.dimension_violations, 0)

    def test_d4_tta_inverse_roundtrip_all_8_ops(self) -> None:
        from dit_flow.data import build_problem_item
        from dit_flow.geometry import Frame, apply_d4_to_sample, norm_boxes_to_real_xywh, state_to_norm_boxes
        from iccad2026contest.my_optimizer_dit import apply_d4_norm_boxes, inv_d4_norm_boxes

        torch.manual_seed(7)
        boxes = torch.randn(16, 4, dtype=torch.float32)
        boxes[:, 2:] = boxes[:, 2:].abs() + 0.1
        for op in range(8):
            rt = inv_d4_norm_boxes(apply_d4_norm_boxes(boxes, op), op)
            max_err = float((rt - boxes).abs().max().item())
            self.assertLess(max_err, 1e-5, f"D4 roundtrip failed for op={op}, max_err={max_err}")

        # Verify preplaced blocks stay at exact (tx, ty, tw, th) through D4 + inverse D4 on a real case
        ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)
        sample = ds[99]
        area_t, b2b, p2b, pins, con = sample["input"]
        bc = int((area_t != -1).sum().item())
        _, gt_pos = ev._extract_baseline(99, sample["label"], b2b, p2b, pins, bc)
        opt_target = torch.full((bc, 4), -1.0)
        for i in range(bc):
            if con[i, 1] != 0:
                opt_target[i] = torch.tensor(gt_pos[i])
            elif con[i, 0] != 0:
                opt_target[i, 2:] = torch.tensor(gt_pos[i][2:])

        base_item = build_problem_item(
            area=area_t[:bc], con=con[:bc], b2b=b2b, p2b=p2b, pins=pins,
            target_pos=opt_target, fp_sol_whxy=None, d4_op=0,
        )
        base_frame = Frame.from_tensor(base_item["frame_params"])
        prep_idx = torch.where(base_item["is_preplaced"])[0]
        self.assertGreater(prep_idx.numel(), 0)

        for op in range(8):
            it = base_item if op == 0 else apply_d4_to_sample(base_item, op)
            x_state = torch.cat([it["fixed_xy_norm"], it["fixed_log_r"].unsqueeze(-1)], dim=-1)
            mask = torch.ones(bc, dtype=torch.bool)
            b_norm = state_to_norm_boxes(
                x_state, it["eff_area_norm"], it["is_fixed_shape"], it["fixed_wh_norm"], mask
            )
            b_inv = inv_d4_norm_boxes(b_norm, op)
            real_xywh = norm_boxes_to_real_xywh(b_inv, base_frame)
            for idx_p in prep_idx.tolist():
                err = float((real_xywh[idx_p] - opt_target[idx_p]).abs().max().item())
                self.assertLess(err, 1e-4, f"Preplaced mismatch at op={op}, idx={idx_p}, err={err}")

    def test_inv_d4_state_roundtrip_all_8_ops(self) -> None:
        from dit_flow.data import build_problem_item
        from dit_flow.geometry import Frame, apply_d4_to_sample, norm_boxes_to_real_xywh, state_to_norm_boxes
        from iccad2026contest.my_optimizer_dit import inv_d4_state

        torch.manual_seed(11)
        x_state = torch.randn(12, 3, dtype=torch.float32)
        ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)
        sample = ds[99]
        area_t, b2b, p2b, pins, con = sample["input"]
        bc = int((area_t != -1).sum().item())
        _, gt_pos = ev._extract_baseline(99, sample["label"], b2b, p2b, pins, bc)
        opt_target = torch.full((bc, 4), -1.0)
        for i in range(bc):
            if con[i, 1] != 0:
                opt_target[i] = torch.tensor(gt_pos[i])
            elif con[i, 0] != 0:
                opt_target[i, 2:] = torch.tensor(gt_pos[i][2:])

        # Build canonical sample WITH gt fp_sol_whxy so x1_target is populated for all nodes
        gt_whxy = torch.tensor([[r[2], r[3], r[0], r[1]] for r in gt_pos], dtype=torch.float32)
        base_item = build_problem_item(
            area=area_t[:bc], con=con[:bc], b2b=b2b, p2b=p2b, pins=pins,
            target_pos=opt_target, fp_sol_whxy=gt_whxy, d4_op=0,
        )
        base_frame = Frame.from_tensor(base_item["frame_params"])
        x1_canon = base_item["x1_target"].clone()

        for op in range(8):
            it = apply_d4_to_sample(base_item, op)
            rt = inv_d4_state(it["x1_target"], op)
            max_err = float((rt - x1_canon).abs().max().item())
            self.assertLess(max_err, 1e-5, f"inv_d4_state roundtrip failed at op={op}, err={max_err}")
            # Also check preplaced reconstruction from inv_d4_state
            mask = torch.ones(bc, dtype=torch.bool)
            b_norm = state_to_norm_boxes(
                rt, base_item["eff_area_norm"], base_item["is_fixed_shape"], base_item["fixed_wh_norm"], mask
            )
            real_xywh = norm_boxes_to_real_xywh(b_norm, base_frame)
            prep_idx = torch.where(base_item["is_preplaced"])[0]
            for idx_p in prep_idx.tolist():
                err_p = float((real_xywh[idx_p] - opt_target[idx_p]).abs().max().item())
                self.assertLess(err_p, 1e-4, f"Preplaced state roundtrip failed at op={op}, idx={idx_p}")

        # Verify synthetic random state under apply_d4_to_sample matches inv_d4_state
        syn_item = {"x1_target": x_state}
        for op in range(8):
            tr = apply_d4_to_sample(syn_item, op)["x1_target"]
            self.assertLess(float((inv_d4_state(tr, op) - x_state).abs().max().item()), 1e-6)

    def test_continuous_wall_legalize_batch_feasible_and_tight(self) -> None:
        from dit_flow.data import build_problem_item
        from dit_flow.legalizer import continuous_wall_legalize_batch

        ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)
        torch.manual_seed(42)
        for idx in (89, 99):
            sample = ds[idx]
            area_t, b2b, p2b, pins, con = sample["input"]
            bc = int((area_t != -1).sum().item())
            baseline, gt_pos = ev._extract_baseline(idx, sample["label"], b2b, p2b, pins, bc)
            opt_target = np.full((bc, 4), -1.0, dtype=np.float64)
            for i in range(bc):
                if con[i, 1] != 0:
                    opt_target[i] = gt_pos[i]
                elif con[i, 0] != 0:
                    opt_target[i, 2:] = gt_pos[i][2:]
            gt_whxy = torch.tensor([[r[2], r[3], r[0], r[1]] for r in gt_pos], dtype=torch.float32)
            base_item = build_problem_item(
                area=area_t[:bc], con=con[:bc], b2b=b2b, p2b=p2b, pins=pins,
                target_pos=torch.tensor(opt_target, dtype=torch.float32), fp_sol_whxy=gt_whxy, d4_op=0,
            )
            x1_canon = base_item["x1_target"].unsqueeze(0).repeat(2, 1, 1)
            x1_noisy = x1_canon + 0.04 * torch.randn_like(x1_canon)
            area_np = area_t[:bc].numpy().astype(np.float64)
            con_np = con[:bc].numpy().astype(np.float64)
            b2b_np = b2b.numpy().astype(np.float64)
            p2b_np = p2b.numpy().astype(np.float64)
            pins_np = pins.numpy().astype(np.float64)

            cands = continuous_wall_legalize_batch(
                x1_noisy, base_item, area_np, con_np, b2b_np, p2b_np, pins_np,
                target_pos_np=opt_target, n_steps=160,
            )
            self.assertEqual(len(cands), 2)
            for k_i, leg in enumerate(cands):
                m = evaluate_solution(
                    {"positions": leg, "runtime": 1.0},
                    baseline, con, b2b, p2b, pins, area_t, gt_pos, median_runtime=1.0,
                )
                self.assertTrue(m.is_feasible, f"Infeasible at idx={idx}, k={k_i}")
                self.assertEqual(m.overlap_violations, 0, f"idx={idx}, k={k_i}")
                self.assertEqual(m.area_violations, 0, f"idx={idx}, k={k_i}")
                self.assertEqual(m.dimension_violations, 0, f"idx={idx}, k={k_i}")
                self.assertEqual(m.mib_violations, 0, f"idx={idx}, k={k_i}")
                self.assertLess(m.area_gap, 0.35, f"idx={idx}, k={k_i} ag={m.area_gap}")

    def test_sa_targeted_moves_improve_and_fast_on_n120(self) -> None:
        # 1. Synthetic cluster + boundary + bbox-outlier repair test
        # Block 0 (cluster 1) at (0,0), Block 1 (movable, non-cluster, Left-edge) at (10,0),
        # Block 2 (cluster 1, disconnected) at (30,0), Block 3 (Left-boundary, unsatisfied) at (20,0).
        area = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        con = np.array(
            [
                [0, 0, 0, 1, 0],  # cluster 1
                [0, 0, 0, 0, 0],  # free block on Left edge
                [0, 0, 0, 1, 0],  # cluster 1 (disconnected outlier)
                [0, 0, 0, 0, 1],  # Left boundary (unsatisfied)
            ],
            dtype=np.float64,
        )
        pos0 = np.array(
            [
                [10.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [40.0, 20.0, 10.0, 10.0],
                [20.0, 0.0, 10.0, 10.0],
            ],
            dtype=np.float64,
        )
        b2b = np.empty((0, 3), dtype=np.float64)
        p2b = np.empty((0, 3), dtype=np.float64)
        pins = np.empty((0, 2), dtype=np.float64)
        before = fast_eval_proxy(pos0, area, con, b2b, p2b, pins, hpwl_ref=100.0, area_ref=400.0, unclamped=True)
        self.assertEqual(before["grouping_viol"], 1)
        self.assertEqual(before["boundary_viol"], 1)

        ref = refine_layout_sa(
            pos0, area, con, b2b, p2b, pins,
            sa_steps=80, hpwl_ref=100.0, area_ref=400.0, rng=np.random.default_rng(42),
        )
        after = fast_eval_proxy(
            np.asarray(ref, dtype=np.float64), area, con, b2b, p2b, pins,
            hpwl_ref=100.0, area_ref=400.0, unclamped=True,
        )
        self.assertTrue(after["is_feasible"])
        self.assertEqual(after["grouping_viol"], 0)
        self.assertEqual(after["boundary_viol"], 0)
        self.assertLess(after["bbox_area"], before["bbox_area"])

        # 2. Speed test: sa=200 on N=120 must be < 0.25s (target < 0.15s)
        ds = FloorplanDatasetLiteTest(str(_REPO_ROOT))
        ev = ContestEvaluator(str(_REPO_ROOT), verbose=False)
        sample = ds[99]
        area_t, b2b_t, p2b_t, pins_t, con_t = sample["input"]
        bc = int((area_t != -1).sum().item())
        baseline, gt_pos = ev._extract_baseline(99, sample["label"], b2b_t, p2b_t, pins_t, bc)
        opt_target = np.full((bc, 4), -1.0, dtype=np.float64)
        for i in range(bc):
            if con_t[i, 1] != 0:
                opt_target[i] = gt_pos[i]
            elif con_t[i, 0] != 0:
                opt_target[i, 2:] = gt_pos[i][2:]

        t0 = time.perf_counter()
        ref99 = refine_layout_sa(
            np.asarray(gt_pos, dtype=np.float64),
            area_t[:bc], con_t[:bc], b2b_t, p2b_t, pins_t,
            target_pos=opt_target, sa_steps=200,
            hpwl_ref=baseline["hpwl_baseline"], area_ref=baseline["area_baseline"],
            rng=np.random.default_rng(7),
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.25, f"refine_layout_sa(sa=200, N=120) took {elapsed:.3f}s")
        m99 = evaluate_solution(
            {"positions": ref99, "runtime": 1.0},
            baseline, con_t, b2b_t, p2b_t, pins_t, area_t, gt_pos, median_runtime=1.0,
        )
        self.assertTrue(m99.is_feasible)

    def test_official_validate_from_repo_root_and_contest_dir(self) -> None:
        py = str(_REPO_ROOT / ".venv" / "bin" / "python")
        env = os.environ.copy()
        env["FLOORSET_DIT_K"] = "2"
        env["FLOORSET_DIT_STEPS"] = "3"
        env["FLOORSET_DIT_SA_STEPS"] = "10"

        res_root = subprocess.run(
            [
                py,
                "iccad2026contest/iccad2026_evaluate.py",
                "--validate",
                "iccad2026contest/my_optimizer_dit.py",
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            res_root.returncode,
            0,
            f"validate from repo root failed:\n{res_root.stdout}\n{res_root.stderr}",
        )

        res_sub = subprocess.run(
            [
                py,
                "iccad2026_evaluate.py",
                "--validate",
                "my_optimizer_dit.py",
            ],
            cwd=str(_REPO_ROOT / "iccad2026contest"),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            res_sub.returncode,
            0,
            f"validate from iccad2026contest/ failed:\n{res_sub.stdout}\n{res_sub.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
