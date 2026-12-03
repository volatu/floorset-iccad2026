"""Unit tests for `dit_flow.geometry` and `dit_flow.data`."""

from __future__ import annotations

import glob
import math
import os
import random
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "iccad2026contest") not in sys.path:
    sys.path.insert(0, str(ROOT / "iccad2026contest"))

from dit_flow.data import (  # noqa: E402
    GLOBAL_COND_DIM,
    NODE_STATIC_DIM,
    PAIR_STATIC_DIM,
    FloorSetShardDataset,
    build_problem_item,
    collate_floorplan_batch,
    load_val_test_items,
    split_shards,
)
from dit_flow.geometry import (  # noqa: E402
    LOG_R_MAX,
    Frame,
    apply_d4_boundary,
    apply_d4_to_sample,
    compute_frame,
    norm_boxes_to_real_xywh,
    project_state,
    sanitize_and_build_constraints,
    state_to_norm_boxes,
)
from iccad2026_evaluate import (  # noqa: E402
    calculate_hpwl_b2b,
    calculate_hpwl_p2b,
    check_area_tolerance,
    check_dimension_hard_constraints,
    check_overlap,
)


class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_root = str(ROOT / "LiteTensorDataSubset" / "floorset_lite")
        cls.train_shards, cls.val_shards = split_shards(
            data_root=cls.data_root, val_shards=40, seed=42
        )
        cls.sample_shard = torch.load(
            cls.train_shards[0], map_location="cpu", weights_only=False
        )
        cls.test_items = load_val_test_items(str(ROOT))

    def test_split_shards_deterministic_disjoint(self) -> None:
        tr2, va2 = split_shards(data_root=self.data_root, val_shards=40, seed=42)
        self.assertEqual(self.train_shards, tr2)
        self.assertEqual(self.val_shards, va2)
        self.assertEqual(len(self.train_shards), 760)
        self.assertEqual(len(self.val_shards), 40)
        self.assertTrue(set(self.train_shards).isdisjoint(set(self.val_shards)))

    def test_frame_roundtrip_and_fallback(self) -> None:
        area = torch.tensor([100.0, 300.0])
        pins = torch.tensor([[-1.0, -1.0], [10.0, 20.0], [30.0, 60.0]])
        f = compute_frame(area, pins)
        self.assertTrue(f.has_pin_box)
        self.assertAlmostEqual(f.S, 20.0, places=5)
        self.assertAlmostEqual(f.L, 10.0, places=5)
        self.assertAlmostEqual(f.ox, 20.0, places=5)
        self.assertAlmostEqual(f.oy, 40.0, places=5)
        self.assertAlmostEqual(f.W_pin, 20.0, places=5)
        self.assertAlmostEqual(f.H_pin, 40.0, places=5)
        f2 = Frame.from_tensor(f.to_tensor())
        self.assertAlmostEqual(f2.ox, f.ox, places=5)
        self.assertAlmostEqual(f2.oy, f.oy, places=5)
        self.assertAlmostEqual(f2.L, f.L, places=5)
        self.assertTrue(f2.has_pin_box)

        # Fallback when pins are empty or all -1
        f_empty = compute_frame(area, torch.empty((0, 2)))
        self.assertFalse(f_empty.has_pin_box)
        self.assertAlmostEqual(f_empty.ox, 10.0, places=5)
        self.assertAlmostEqual(f_empty.oy, 10.0, places=5)
        self.assertAlmostEqual(f_empty.W_pin, 20.0, places=5)
        f_pad = compute_frame(area, torch.tensor([[-1.0, -1.0]]))
        self.assertFalse(f_pad.has_pin_box)

    def test_shard_mib_bug_fix_and_synth_mib(self) -> None:
        # Find a shard where k=0 has genuine MIB and k>0 has mismatched raw MIB
        found_good_k0 = False
        found_corrupted_k = False
        for shard_path in self.train_shards[:10]:
            sh = torch.load(shard_path, map_location="cpu", weights_only=False)
            # Check k=0
            area0 = sh[0][0][:, 0].float()
            con0 = sh[0][0][:, 1:].float()
            fp0 = sh[5][0].float()  # [w, h, x, y]
            if (con0[:, 2] >= 1).sum().item() >= 2:
                c0 = sanitize_and_build_constraints(
                    area0, con0, target_pos=None, gt_wh=fp0[:, :2], synth_mib_prob=0.0
                )
                if (c0["mib_eff_id"] > 0).sum().item() >= 2:
                    found_good_k0 = True
                    # Verify all members in each mib_eff_id group match in gt_wh
                    for g in range(1, int(c0["mib_eff_id"].max().item()) + 1):
                        idx = torch.where(c0["mib_eff_id"] == g)[0]
                        whs = fp0[idx, :2]
                        self.assertLess((whs - whs[0]).abs().max().item(), 1e-2 + 1e-6)

            # Check k=1..20 for completely corrupted MIB (all members have distinct gt_wh)
            for k in range(1, 30):
                areak = sh[0][k][:, 0].float()
                conk = sh[0][k][:, 1:].float()
                fpk = sh[5][k].float()
                raw_ids = conk[:, 2]
                if (raw_ids >= 1).sum().item() >= 2:
                    # Check if raw group 1 is totally mismatched in gt_wh
                    g1 = torch.where(raw_ids == 1)[0]
                    if len(g1) >= 2:
                        diffs = []
                        for a_idx in range(len(g1)):
                            for b_idx in range(a_idx + 1, len(g1)):
                                d = (fpk[g1[a_idx], :2] - fpk[g1[b_idx], :2]).abs().max().item()
                                diffs.append(d)
                        if min(diffs) > 0.5:
                            found_corrupted_k = True
                            ck = sanitize_and_build_constraints(
                                areak, conk, target_pos=None, gt_wh=fpk[:, :2], synth_mib_prob=0.0
                            )
                            self.assertEqual(int((ck["mib_eff_id"] > 0).sum().item()), 0)

                            # Now test synth_mib_prob=1.0 recovers natural identical-(w,h) groups if present
                            ck_synth = sanitize_and_build_constraints(
                                areak,
                                conk,
                                target_pos=None,
                                gt_wh=fpk[:, :2],
                                synth_mib_prob=1.0,
                                rng=random.Random(123),
                            )
                            for g in range(1, int(ck_synth["mib_eff_id"].max().item()) + 1):
                                idx = torch.where(ck_synth["mib_eff_id"] == g)[0]
                                self.assertGreaterEqual(len(idx), 2)
                                whs = fpk[idx, :2]
                                self.assertLess((whs - whs[0]).abs().max().item(), 1e-2 + 1e-6)
                            break
            if found_good_k0 and found_corrupted_k:
                break

        self.assertTrue(found_good_k0)
        self.assertTrue(found_corrupted_k)

        # Synthetic deterministic check for synth_mib_prob=1.0 when 0 raw MIBs exist
        area_s = torch.tensor([100.0, 100.0, 200.0, 200.0, 150.0])
        con_s = torch.zeros((5, 5), dtype=torch.float32)
        gt_wh_s = torch.tensor(
            [[10.0, 10.0], [10.0, 10.0], [20.0, 10.0], [20.0, 10.0], [15.0, 10.0]]
        )
        cs = sanitize_and_build_constraints(
            area_s, con_s, target_pos=None, gt_wh=gt_wh_s, synth_mib_prob=1.0, rng=random.Random(7)
        )
        self.assertGreater(int(cs["mib_eff_id"].max().item()), 0)

    def test_val_test_mib_fixed_propagation_and_zero_violations(self) -> None:
        checked_mib_fixed = 0
        for t_item in self.test_items:
            area = t_item["area"]
            con = t_item["con"]
            b2b = t_item["b2b"]
            p2b = t_item["p2b"]
            pins = t_item["pins"]
            target_pos = t_item["target_pos"]
            gt_pos = t_item["gt_positions"]  # list of (x, y, w, h)
            N = t_item["block_count"]

            # Convert gt_pos [x,y,w,h] -> fp_sol_whxy [w,h,x,y]
            fp_whxy = torch.tensor([[p[2], p[3], p[0], p[1]] for p in gt_pos], dtype=torch.float32)
            item = build_problem_item(
                area=area,
                con=con,
                b2b=b2b,
                p2b=p2b,
                pins=pins,
                target_pos=target_pos,
                fp_sol_whxy=fp_whxy,
                baseline_metrics=t_item["baseline"],
            )
            self.assertEqual(item["node_static"].shape, (N, NODE_STATIC_DIM))
            self.assertEqual(item["pair_static"].shape, (N, N, PAIR_STATIC_DIM))
            self.assertEqual(item["global_cond"].shape, (GLOBAL_COND_DIM,))
            self.assertTrue(torch.isfinite(item["node_static"]).all())
            self.assertTrue(torch.isfinite(item["pair_static"]).all())
            self.assertTrue(torch.isfinite(item["global_cond"]).all())

            if (con[:, 2] >= 1).any() and ((con[:, 0] != 0) | (con[:, 1] != 0)).any():
                checked_mib_fixed += 1

            # Project GT state -> norm boxes -> real xywh -> check 0 hard & MIB violations
            frame = Frame.from_tensor(item["frame_params"])
            mask = torch.ones((1, N), dtype=torch.bool)
            x1_proj = project_state(
                item["x1_target"].unsqueeze(0),
                mask,
                item["is_preplaced"].unsqueeze(0),
                item["is_fixed_shape"].unsqueeze(0),
                item["fixed_xy_norm"].unsqueeze(0),
                item["fixed_log_r"].unsqueeze(0),
                item["mib_free_id"].unsqueeze(0),
            )
            boxes_norm = state_to_norm_boxes(
                x1_proj,
                item["eff_area_norm"].unsqueeze(0),
                item["is_fixed_shape"].unsqueeze(0),
                item["fixed_wh_norm"].unsqueeze(0),
                mask,
            ).squeeze(0)
            real_xywh = norm_boxes_to_real_xywh(boxes_norm, frame)
            pos_list = [tuple(float(v) for v in row) for row in real_xywh.tolist()]

            max_roundtrip_diff = max(
                abs(a - b)
                for p1, p2 in zip(gt_pos, pos_list)
                for a, b in zip(p1, p2)
            )
            self.assertLess(
                max_roundtrip_diff,
                1e-4,
                f"roundtrip diff too large on test_id={t_item['test_id']}: {max_roundtrip_diff}",
            )
            fixed_or_prep = {
                i for i in range(N) if con[i, 0] != 0 or con[i, 1] != 0
            }
            self.assertEqual(
                check_area_tolerance(pos_list, area, skip_indices=fixed_or_prep),
                0,
                f"area viol on test_id={t_item['test_id']}",
            )
            self.assertEqual(
                check_dimension_hard_constraints(
                    pos_list, [tuple(r) for r in target_pos.tolist()], con, N
                ),
                0,
                f"dim viol on test_id={t_item['test_id']}",
            )
            # Check MIB violations (round(w, 4), round(h, 4))
            mib_col = con[:, 2]
            for g in range(1, int(mib_col.max().item()) + 1):
                idxs = torch.where(mib_col == g)[0].tolist()
                shapes = {(round(pos_list[i][2], 4), round(pos_list[i][3], 4)) for i in idxs}
                self.assertEqual(
                    len(shapes),
                    1,
                    f"mib viol on test_id={t_item['test_id']}, group={g}, shapes={shapes}",
                )

        self.assertGreater(checked_mib_fixed, 0)

    def test_d4_symmetry_equivariance_all_8_ops(self) -> None:
        # Test across all 8 D4 operations on a real test case with pins, fixed, preplaced, boundary, MIB
        t_item = self.test_items[0]
        area = t_item["area"]
        con = t_item["con"]
        b2b = t_item["b2b"]
        p2b = t_item["p2b"]
        pins = t_item["pins"]
        target_pos = t_item["target_pos"]
        gt_pos = t_item["gt_positions"]
        N = t_item["block_count"]
        fp_whxy = torch.tensor([[p[2], p[3], p[0], p[1]] for p in gt_pos], dtype=torch.float32)

        base_item = build_problem_item(
            area=area,
            con=con,
            b2b=b2b,
            p2b=p2b,
            pins=pins,
            target_pos=target_pos,
            fp_sol_whxy=fp_whxy,
            baseline_metrics=t_item["baseline"],
            d4_op=0,
        )
        base_frame = Frame.from_tensor(base_item["frame_params"])
        base_boxes = state_to_norm_boxes(
            base_item["x1_target"].unsqueeze(0),
            base_item["eff_area_norm"].unsqueeze(0),
            base_item["is_fixed_shape"].unsqueeze(0),
            base_item["fixed_wh_norm"].unsqueeze(0),
            torch.ones((1, N), dtype=torch.bool),
        ).squeeze(0)
        base_hpwl = self._norm_hpwl(
            base_boxes[:, :2],
            base_item["b2b_w_mat"],
            base_item["p2b_block_idx"],
            base_item["p2b_pin_xy_norm"],
            base_item["p2b_weight"],
            base_frame.L,
        )

        # Verify boundary bitmask transforms match group table
        b_all = torch.tensor([1, 2, 4, 8, 5, 6, 9, 10], dtype=torch.long)
        # op=1 (flip_x): 1<->2
        self.assertEqual(apply_d4_boundary(b_all, 1).tolist(), [2, 1, 4, 8, 6, 5, 10, 9])
        # op=2 (flip_y): 4<->8
        self.assertEqual(apply_d4_boundary(b_all, 2).tolist(), [1, 2, 8, 4, 9, 10, 5, 6])
        # op=4 (transpose): 1<->8, 2<->4
        self.assertEqual(apply_d4_boundary(b_all, 4).tolist(), [8, 4, 2, 1, 10, 6, 9, 5])

        for op_id in range(8):
            item_op = build_problem_item(
                area=area,
                con=con,
                b2b=b2b,
                p2b=p2b,
                pins=pins,
                target_pos=target_pos,
                fp_sol_whxy=fp_whxy,
                baseline_metrics=t_item["baseline"],
                d4_op=op_id,
            )
            item_applied = apply_d4_to_sample(base_item, op_id)

            # Compare build_problem_item(..., d4_op) vs apply_d4_to_sample
            for key in (
                "node_static",
                "pair_static",
                "global_cond",
                "p2b_pin_xy_norm",
                "fixed_xy_norm",
                "fixed_log_r",
                "fixed_wh_norm",
                "boundary_code",
                "pin_box_norm",
                "frame_params",
                "x1_target",
            ):
                self.assertTrue(
                    torch.allclose(item_op[key].float(), item_applied[key].float(), atol=1e-6),
                    f"Mismatch for op_id={op_id} on key={key}",
                )

            # Check HPWL invariance under D4
            frame_op = Frame.from_tensor(item_op["frame_params"])
            boxes_op = state_to_norm_boxes(
                item_op["x1_target"].unsqueeze(0),
                item_op["eff_area_norm"].unsqueeze(0),
                item_op["is_fixed_shape"].unsqueeze(0),
                item_op["fixed_wh_norm"].unsqueeze(0),
                torch.ones((1, N), dtype=torch.bool),
            ).squeeze(0)
            hpwl_op = self._norm_hpwl(
                boxes_op[:, :2],
                item_op["b2b_w_mat"],
                item_op["p2b_block_idx"],
                item_op["p2b_pin_xy_norm"],
                item_op["p2b_weight"],
                frame_op.L,
            )
            self.assertAlmostEqual(hpwl_op, base_hpwl, places=4)

            # Check log_r negation on transpose
            transpose = bool((op_id >> 2) & 1)
            expected_lr = -base_item["x1_target"][:, 2] if transpose else base_item["x1_target"][:, 2]
            self.assertTrue(torch.allclose(item_op["x1_target"][:, 2], expected_lr, atol=1e-6))

    @staticmethod
    def _norm_hpwl(
        cxy: torch.Tensor,
        b2b_w_mat: torch.Tensor,
        p2b_idx: torch.Tensor,
        p2b_xy: torch.Tensor,
        p2b_w: torch.Tensor,
        L: float,
    ) -> float:
        dx = (cxy[:, None, 0] - cxy[None, :, 0]).abs()
        dy = (cxy[:, None, 1] - cxy[None, :, 1]).abs()
        b2b_norm = 0.5 * (b2b_w_mat * (dx + dy)).sum().item()
        if p2b_idx.numel() > 0:
            bx = cxy[p2b_idx, 0]
            by = cxy[p2b_idx, 1]
            p2b_norm = (p2b_w * ((bx - p2b_xy[:, 0]).abs() + (by - p2b_xy[:, 1]).abs())).sum().item()
        else:
            p2b_norm = 0.0
        return (b2b_norm + p2b_norm) * L

    def test_exact_hpwl_match_with_official_evaluator(self) -> None:
        for t_item in self.test_items[:15]:
            area = t_item["area"]
            con = t_item["con"]
            b2b = t_item["b2b"]
            p2b = t_item["p2b"]
            pins = t_item["pins"]
            gt_pos = t_item["gt_positions"]
            N = t_item["block_count"]
            fp_whxy = torch.tensor([[p[2], p[3], p[0], p[1]] for p in gt_pos], dtype=torch.float32)

            item = build_problem_item(
                area=area,
                con=con,
                b2b=b2b,
                p2b=p2b,
                pins=pins,
                target_pos=t_item["target_pos"],
                fp_sol_whxy=fp_whxy,
                baseline_metrics=t_item["baseline"],
            )
            frame = Frame.from_tensor(item["frame_params"])
            cxy = item["x1_target"][:, :2]
            dx = (cxy[:, None, 0] - cxy[None, :, 0]).abs()
            dy = (cxy[:, None, 1] - cxy[None, :, 1]).abs()
            b2b_pred = 0.5 * (item["b2b_w_mat"] * (dx + dy)).sum().item() * frame.L
            if item["p2b_block_idx"].numel() > 0:
                idx = item["p2b_block_idx"]
                pxy = item["p2b_pin_xy_norm"]
                pw = item["p2b_weight"]
                p2b_pred = (
                    pw * ((cxy[idx, 0] - pxy[:, 0]).abs() + (cxy[idx, 1] - pxy[:, 1]).abs())
                ).sum().item() * frame.L
            else:
                p2b_pred = 0.0

            b2b_ref = calculate_hpwl_b2b(gt_pos, b2b)
            p2b_ref = calculate_hpwl_p2b(gt_pos, p2b, pins)
            self.assertAlmostEqual(b2b_pred, b2b_ref, delta=max(1e-3, 1e-4 * b2b_ref))
            self.assertAlmostEqual(p2b_pred, p2b_ref, delta=max(1e-3, 1e-4 * p2b_ref))

    def test_collate_padding_and_zero_edge_safety(self) -> None:
        # Synthetic zero-edge item + real item from shard dataset with different N
        item0 = build_problem_item(
            area=torch.tensor([100.0, 200.0, 150.0]),
            con=torch.zeros((3, 5)),
            b2b=torch.empty((0, 3)),
            p2b=torch.empty((0, 3)),
            pins=torch.empty((0, 2)),
            target_pos=None,
            fp_sol_whxy=torch.tensor(
                [[10.0, 10.0, 0.0, 0.0], [20.0, 10.0, 10.0, 0.0], [15.0, 10.0, 0.0, 10.0]]
            ),
        )
        ds = FloorSetShardDataset(
            self.train_shards[:2], d4_augment=True, synth_mib_prob=0.5, max_cached_shards=2, seed=42
        )
        item1 = ds[0]
        batch = collate_floorplan_batch([item0, item1])

        max_n = max(item0["num_blocks"], item1["num_blocks"])
        max_p = max(1, int(item0["p2b_block_idx"].numel()), int(item1["p2b_block_idx"].numel()))
        self.assertEqual(batch["node_static"].shape, (2, max_n, NODE_STATIC_DIM))
        self.assertEqual(batch["pair_static"].shape, (2, max_n, max_n, PAIR_STATIC_DIM))
        self.assertEqual(batch["global_cond"].shape, (2, GLOBAL_COND_DIM))
        self.assertEqual(batch["mask"].shape, (2, max_n))
        self.assertEqual(batch["p2b_mask"].shape, (2, max_p))
        self.assertEqual(batch["p2b_block_idx"].shape, (2, max_p))

        # Item 0 has 0 p2b edges -> all p2b_mask False, weights 0, block_idx 0
        self.assertFalse(batch["p2b_mask"][0].any().item())
        self.assertTrue((batch["p2b_weight"][0] == 0.0).all().item())
        self.assertTrue((batch["p2b_block_idx"][0] == 0).all().item())

        # Check padded node entries are zeroed
        n0 = item0["num_blocks"]
        self.assertTrue((batch["node_static"][0, n0:] == 0.0).all().item())
        self.assertTrue((batch["x1_target"][0, n0:] == 0.0).all().item())
        self.assertFalse(batch["mask"][0, n0:].any().item())

    def test_project_state_differentiable(self) -> None:
        x = torch.randn((2, 4, 3), requires_grad=True)
        mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
        is_prep = torch.tensor([[True, False, False, False], [False, False, False, False]])
        is_fixed = torch.tensor([[True, False, False, False], [False, True, False, False]])
        fxy = torch.zeros((2, 4, 2))
        fxy[0, 0] = torch.tensor([0.25, -0.5])
        flr = torch.zeros((2, 4))
        flr[0, 0] = 0.3
        flr[1, 1] = -0.4
        mib_free = torch.tensor([[0, 1, 1, 0], [0, 0, 2, 2]])
        proj = project_state(x, mask, is_prep, is_fixed, fxy, flr, mib_free)
        self.assertAlmostEqual(proj[0, 1, 2].item(), proj[0, 2, 2].item(), places=6)
        self.assertAlmostEqual(proj[1, 2, 2].item(), proj[1, 3, 2].item(), places=6)
        self.assertAlmostEqual(proj[0, 0, 0].item(), 0.25, places=6)
        self.assertAlmostEqual(proj[0, 0, 2].item(), 0.3, places=6)
        self.assertAlmostEqual(proj[1, 1, 2].item(), -0.4, places=6)
        self.assertTrue((proj[0, 3] == 0.0).all().item())
        loss = (proj ** 2).sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())


if __name__ == "__main__":
    unittest.main()
