#!/usr/bin/env python3
"""Per-stage area_gap instrumentation for the DiT pipeline (needs ckpt).

Runs MyDiTOptimizer.solve on selected cases and records every candidate's
official metrics at each stage:
  raw    -- ODE samples (canonical x1 states before legalization)
  wall   -- continuous wall legalizer outputs
  pack   -- legalize_layout (corner-packing) candidates
  sa     -- refine_layout_sa output

Prints per case: bbox area, area_gap, whitespace excess vs GT, overlaps,
feasibility, and which stage/candidate was finally returned.

    .venv/bin/python experiments/dit_area_probe.py --test-ids 99,90,80,60 --k 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "iccad2026contest"))

from dit_flow.data import load_val_test_items  # noqa: E402
from dit_flow.geometry import (  # noqa: E402
    Frame, norm_boxes_to_real_xywh, state_to_norm_boxes,
)
from iccad2026_evaluate import evaluate_solution  # noqa: E402
import my_optimizer_dit as mod  # noqa: E402


def _metrics(pos, item):
    pos = np.asarray(pos, dtype=np.float64)
    m = evaluate_solution(
        {"positions": [tuple(map(float, p)) for p in pos], "runtime": 1.0},
        item["baseline"], item["con"], item["b2b"], item["p2b"],
        item["pins"], item["area"], item["gt_positions"], median_runtime=1.0,
    )
    bbox = float(m.bbox_area)
    ws = bbox - float(np.sum(pos[:, 2] * pos[:, 3]))
    return {
        "ag": float(m.area_gap), "cost": float(m.cost), "feas": bool(m.is_feasible),
        "ov": int(m.overlap_violations), "vrel": float(m.violations_relative),
        "bnd": int(m.boundary_violations), "grp": int(m.grouping_violations),
        "bbox": bbox, "ws": ws,
    }


def _raw_layouts(x1_canon, base_item):
    frame = Frame.from_tensor(base_item["frame_params"])
    k, n = int(x1_canon.shape[0]), int(x1_canon.shape[1])
    mask = torch.ones((k, n), dtype=torch.bool)
    boxes = state_to_norm_boxes(
        x1_canon.float(),
        base_item["eff_area_norm"].unsqueeze(0).expand(k, n),
        base_item["is_fixed_shape"].unsqueeze(0).expand(k, n),
        base_item["fixed_wh_norm"].unsqueeze(0).expand(k, n, 2),
        mask,
    ).cpu()
    return [norm_boxes_to_real_xywh(boxes[i], frame).numpy()
            for i in range(k)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ids", default="99,90,80,60,40,20")
    ap.add_argument("--ckpt", default=str(
        _ROOT / "outputs" / "dit_base_self_distill" / "best.pt"))
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    items = load_val_test_items(str(_ROOT))
    ids = [int(s) for s in args.test_ids.split(",") if s]

    optimizer = mod.MyDiTOptimizer(
        verbose=False, ckpt_path=args.ckpt, k=args.k, steps=15,
        sa_steps=200, solver="heun", device="cpu", use_tta=True,
        use_continuous_leg=True, cont_steps=180, top_sa=2,
    )

    records = []
    orig_cont = mod.continuous_wall_legalize_batch
    orig_leg = mod.legalize_layout
    orig_sa = mod.refine_layout_sa

    def rec_cont(x1_canon, base_item, *a, **kw):
        for i, pos in enumerate(_raw_layouts(x1_canon, base_item)):
            records.append(("raw", i, pos))
        out = orig_cont(x1_canon, base_item, *a, **kw)
        for i, pos in enumerate(out):
            records.append(("wall", i, np.asarray(pos, dtype=np.float64)))
        return out

    def rec_leg(raw_xywh, *a, **kw):
        out = orig_leg(raw_xywh, *a, **kw)
        records.append(("pack", len(records), np.asarray(out, dtype=np.float64)))
        return out

    def rec_sa(pos, *a, **kw):
        out = orig_sa(pos, *a, **kw)
        records.append(("sa", len(records), np.asarray(out, dtype=np.float64)))
        return out

    mod.continuous_wall_legalize_batch = rec_cont
    mod.legalize_layout = rec_leg
    mod.refine_layout_sa = rec_sa

    for tid in ids:
        it = items[tid]
        records.clear()
        final = np.asarray(optimizer.solve(
            it["block_count"], it["area"], it["b2b"], it["p2b"],
            it["pins"], it["con"], it["target_pos"]), dtype=np.float64)

        area_sum = float(np.sum(final[:, 2] * final[:, 3]))
        gt_bbox = float(it["baseline"]["area_baseline"])
        gt_ws = gt_bbox - area_sum
        print(f"\n=== case {tid}  n={it['block_count']}  "
              f"Σarea={area_sum:.0f} GT_bbox={gt_bbox:.0f} GT_ws={gt_ws:.0f} "
              f"({100*gt_ws/gt_bbox:.1f}%) ===")
        for stage, i, pos in records:
            m = _metrics(pos, it)
            print(f"  {stage:4s}[{i:2d}] bbox={m['bbox']:8.0f} ag={m['ag']:+.3f} "
                  f"ws={m['ws']:7.0f} ov={m['ov']:3d} vrel={m['vrel']:.3f} "
                  f"b/g={m['bnd']}/{m['grp']} cost={m['cost']:.3f} feas={m['feas']}")
        m = _metrics(final, it)
        hit = None
        for stage, i, pos in records:
            if pos.shape == final.shape and np.allclose(pos, final, atol=1e-9):
                hit = (stage, i)
        print(f"  FINAL  bbox={m['bbox']:.0f} ag={m['ag']:+.3f} ws={m['ws']:.0f} "
              f"vrel={m['vrel']:.3f} b/g={m['bnd']}/{m['grp']} cost={m['cost']:.3f} "
              f"feas={m['feas']}  selected_from={hit}")

    mod.continuous_wall_legalize_batch = orig_cont
    mod.legalize_layout = orig_leg
    mod.refine_layout_sa = orig_sa


if __name__ == "__main__":
    main()
