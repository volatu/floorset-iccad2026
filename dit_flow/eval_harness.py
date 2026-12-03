#!/usr/bin/env python3
"""Independent evaluation harness for Pair-Biased DiT + Flow Matching on FloorSet.

Reports Quality Cost (RuntimeFactor = 1.0) per AGENTS.md:
  - Total Score (exp(n/12)-weighted Quality Cost)
  - Avg Cost (unweighted Quality Cost)
  - Feasibility rate
  - Mean hpwl_gap, area_gap, V_rel, boundary, grouping, mib violations
  - Wall-clock runtime reported separately.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "iccad2026contest") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "iccad2026contest"))

from dit_flow.data import load_val_test_items, split_shards  # noqa: E402
from dit_flow.geometry import sanitize_and_build_constraints  # noqa: E402
from iccad2026_evaluate import (  # noqa: E402
    calculate_bbox_area,
    calculate_hpwl_b2b,
    calculate_hpwl_p2b,
    compute_total_score,
    evaluate_solution,
)
from iccad2026contest.my_optimizer_dit import MyDiTOptimizer  # noqa: E402


def _parse_test_ids(spec: Optional[str], total: int) -> List[int]:
    if not spec:
        return list(range(total))
    ids: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            ids.extend(range(lo, hi + 1))
        else:
            ids.append(int(part))
    return [i for i in ids if 0 <= i < total]


def _load_local_val_items(data_root: str) -> List[Dict[str, Any]]:
    """Load local validation samples from held-out training shards with MIB sanitization."""
    shard_root = str(Path(data_root) / "LiteTensorDataSubset" / "floorset_lite")
    _, val_shards = split_shards(shard_root, val_shards=40, seed=42)
    items: List[Dict[str, Any]] = []
    idx_counter = 0
    for shard_path in val_shards:
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        n_layouts = int(shard[0].shape[0])
        for layout_idx in range(n_layouts):
            area_con = shard[0][layout_idx]
            area_v = area_con[:, 0].float().clone()
            con_v = area_con[:, 1:].float().clone()
            b2b = shard[1][layout_idx].float().clone()
            p2b = shard[2][layout_idx].float().clone()
            pins = shard[3][layout_idx].float().clone()
            fp_v = shard[5][layout_idx].float().clone()  # [N, 4] = [w, h, x, y]
            metrics = shard[6][layout_idx].float().clone()

            bc = int(area_v.shape[0])
            gt_pos = [
                (float(fp_v[i, 2]), float(fp_v[i, 3]), float(fp_v[i, 0]), float(fp_v[i, 1]))
                for i in range(bc)
            ]
            tpos = torch.full((bc, 4), -1.0, dtype=torch.float32)
            for i in range(bc):
                if con_v[i, 1] != 0:
                    tpos[i] = torch.tensor(gt_pos[i], dtype=torch.float32)
                elif con_v[i, 0] != 0:
                    tpos[i, 2] = gt_pos[i][2]
                    tpos[i, 3] = gt_pos[i][3]

            cinfo = sanitize_and_build_constraints(
                area_v, con_v, tpos, gt_wh=fp_v[:, :2], synth_mib_prob=0.0
            )
            con_v[:, 2] = cinfo["mib_eff_id"].float()
            con_v[:, 3] = cinfo["cluster_id"].float()

            hpwl_b2b = float(metrics[6].item()) if metrics.numel() >= 8 and metrics[6] > 0 else calculate_hpwl_b2b(gt_pos, b2b)
            hpwl_p2b = float(metrics[7].item()) if metrics.numel() >= 8 and metrics[7] >= 0 else calculate_hpwl_p2b(gt_pos, p2b, pins)
            bbox_a = float(metrics[0].item()) if metrics.numel() >= 1 and metrics[0] > 0 else calculate_bbox_area(gt_pos)
            items.append(
                {
                    "test_id": idx_counter,
                    "block_count": bc,
                    "area": area_v,
                    "b2b": b2b,
                    "p2b": p2b,
                    "pins": pins,
                    "con": con_v,
                    "target_pos": tpos,
                    "gt_positions": gt_pos,
                    "baseline": {
                        "hpwl_baseline": hpwl_b2b + hpwl_p2b,
                        "area_baseline": bbox_a,
                    },
                }
            )
            idx_counter += 1
    return items


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    if args.split == "val100":
        items = load_val_test_items(args.data_root)
    else:
        items = _load_local_val_items(args.data_root)

    selected_ids = _parse_test_ids(args.test_ids, len(items))
    if args.limit is not None and args.limit > 0:
        selected_ids = selected_ids[: args.limit]

    optimizer = MyDiTOptimizer(
        verbose=False,
        ckpt_path=args.ckpt,
        k=args.k,
        steps=args.steps,
        sa_steps=args.sa_steps,
        solver=args.solver,
        device=args.device,
        use_tta=bool(args.tta),
        use_continuous_leg=bool(args.cont_leg),
        cont_steps=args.cont_steps,
        guidance_scale=args.guidance,
        guidance_t_min=args.guidance_t_min,
        repaint_rounds=args.repaint,
        top_sa=args.top_sa,
    )

    per_case: List[Dict[str, Any]] = []
    for idx in selected_ids:
        item = items[idx]
        bc = int(item["block_count"])
        t0 = time.perf_counter()
        positions = optimizer.solve(
            bc,
            item["area"],
            item["b2b"],
            item["p2b"],
            item["pins"],
            item["con"],
            item["target_pos"],
        )
        runtime_s = time.perf_counter() - t0

        m = evaluate_solution(
            {"positions": positions, "runtime": 1.0},
            item["baseline"],
            item["con"],
            item["b2b"],
            item["p2b"],
            item["pins"],
            item["area"],
            item["gt_positions"],
            median_runtime=1.0,
        )
        per_case.append(
            {
                "test_id": int(item.get("test_id", idx)),
                "block_count": bc,
                "is_feasible": bool(m.is_feasible),
                "cost": float(m.cost),
                "hpwl_gap": float(m.hpwl_gap),
                "area_gap": float(m.area_gap),
                "v_rel": float(m.violations_relative),
                "boundary_violations": int(m.boundary_violations),
                "grouping_violations": int(m.grouping_violations),
                "mib_violations": int(m.mib_violations),
                "overlap_violations": int(m.overlap_violations),
                "area_violations": int(m.area_violations),
                "dimension_violations": int(m.dimension_violations),
                "runtime_s": float(runtime_s),
            }
        )

    n_cases = len(per_case)
    costs = [r["cost"] for r in per_case]
    blocks = [r["block_count"] for r in per_case]
    total_score = compute_total_score(costs, blocks)
    avg_cost = sum(costs) / max(n_cases, 1)
    n_feas = sum(1 for r in per_case if r["is_feasible"])
    feas_rate = n_feas / max(n_cases, 1)

    summary = {
        "split": args.split,
        "ckpt": str(optimizer.ckpt_path),
        "k": args.k,
        "tta": bool(args.tta),
        "cont_leg": bool(args.cont_leg),
        "cont_steps": int(args.cont_steps),
        "guidance": float(args.guidance),
        "guidance_t_min": float(args.guidance_t_min),
        "repaint": int(args.repaint),
        "top_sa": int(args.top_sa),
        "steps": args.steps,
        "sa_steps": args.sa_steps,
        "solver": args.solver,
        "num_cases": n_cases,
        "num_feasible": n_feas,
        "feasibility_rate": feas_rate,
        "quality_cost_total_score_R1": float(total_score),
        "quality_cost_avg_R1": float(avg_cost),
        "mean_hpwl_gap": sum(r["hpwl_gap"] for r in per_case) / max(n_cases, 1),
        "mean_area_gap": sum(r["area_gap"] for r in per_case) / max(n_cases, 1),
        "mean_v_rel": sum(r["v_rel"] for r in per_case) / max(n_cases, 1),
        "total_boundary_violations": sum(r["boundary_violations"] for r in per_case),
        "total_grouping_violations": sum(r["grouping_violations"] for r in per_case),
        "total_mib_violations": sum(r["mib_violations"] for r in per_case),
        "avg_runtime_s": sum(r["runtime_s"] for r in per_case) / max(n_cases, 1),
    }

    buckets = [
        ("N[21..45]", 0, 45),
        ("N[46..75]", 46, 75),
        ("N[76..100]", 76, 100),
        ("N[101..120]", 101, 10000),
    ]
    bucket_stats: Dict[str, Dict[str, Any]] = {}
    for label, lo, hi in buckets:
        sub = [r for r in per_case if lo <= r["block_count"] <= hi]
        if sub:
            b_total = compute_total_score([r["cost"] for r in sub], [r["block_count"] for r in sub])
            b_avg = sum(r["cost"] for r in sub) / len(sub)
            b_hg = sum(r["hpwl_gap"] for r in sub) / len(sub)
            b_ag = sum(r["area_gap"] for r in sub) / len(sub)
            b_vr = sum(r["v_rel"] for r in sub) / len(sub)
            b_bnd = sum(r["boundary_violations"] for r in sub)
            b_grp = sum(r["grouping_violations"] for r in sub)
            b_mib = sum(r["mib_violations"] for r in sub)
            bucket_stats[label] = {
                "count": len(sub),
                "total_score_R1": float(b_total),
                "avg_cost_R1": float(b_avg),
                "mean_hpwl_gap": float(b_hg),
                "mean_area_gap": float(b_ag),
                "mean_v_rel": float(b_vr),
                "bnd": int(b_bnd),
                "grp": int(b_grp),
                "mib": int(b_mib),
            }
    summary["buckets"] = bucket_stats

    print("=" * 64)
    print(f"FloorSet DiT Evaluation ({args.split}, N_cases={n_cases})")
    print("=" * 64)
    print(f"Quality Cost (R=1.0) total_score : {summary['quality_cost_total_score_R1']:.4f}")
    print(f"Quality Cost (R=1.0) avg_cost    : {summary['quality_cost_avg_R1']:.4f}")
    print(f"Feasible                         : {n_feas}/{n_cases} ({100.0 * feas_rate:.1f}%)")
    print(f"Mean hpwl_gap                    : {summary['mean_hpwl_gap']:.4f}")
    print(f"Mean area_gap                    : {summary['mean_area_gap']:.4f}")
    print(f"Mean V_rel                       : {summary['mean_v_rel']:.4f}")
    print(
        f"Soft Violations (bnd/grp/mib)    : "
        f"{summary['total_boundary_violations']} / "
        f"{summary['total_grouping_violations']} / "
        f"{summary['total_mib_violations']}"
    )
    if bucket_stats:
        print("-" * 64)
        for label, st in bucket_stats.items():
            print(
                f"  {label:12s} (n={st['count']:2d}): cost={st['total_score_R1']:.4f} "
                f"avg={st['avg_cost_R1']:.4f} hg={st['mean_hpwl_gap']:.3f} "
                f"ag={st['mean_area_gap']:.3f} b/g/m={st['bnd']}/{st['grp']}/{st['mib']}"
            )
    print("-" * 64)
    print(f"Wall-clock avg_runtime_s         : {summary['avg_runtime_s']:.3f}s")

    out_payload = {"summary": summary, "cases": per_case}
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out_payload, f, indent=2)
        print(f"Saved report to {out_path}")

    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Pair-Biased DiT FloorSet optimizer")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to DiT checkpoint")
    parser.add_argument("--split", choices=["val100", "local_val"], default="val100")
    parser.add_argument("--data-root", type=str, default=".", help="Workspace root containing datasets")
    parser.add_argument("--test-ids", type=str, default=None, help="Comma-separated IDs or ranges (e.g. 0-9,15)")
    parser.add_argument("--limit", type=int, default=None, help="Max number of cases to evaluate")
    parser.add_argument("--k", type=int, default=8, help="Best-of-K parallel ODE samples")
    parser.add_argument("--tta", type=int, default=1, choices=[0, 1], help="Enable exact D4 TTA (0/1)")
    parser.add_argument("--cont-leg", type=int, default=1, choices=[0, 1], help="Enable continuous wall legalizer (0/1)")
    parser.add_argument("--cont-steps", type=int, default=180, help="Continuous wall legalizer Adam steps")
    parser.add_argument("--guidance", type=float, default=0.0, help="Late-ODE physics guidance scale")
    parser.add_argument("--guidance-t-min", type=float, default=0.55, help="Minimum t to enable ODE guidance")
    parser.add_argument("--repaint", type=int, default=0, help="Targeted RePaint partial re-noising rounds")
    parser.add_argument("--top-sa", type=int, default=2, help="Number of top candidates to refine with SA")
    parser.add_argument("--steps", type=int, default=15, help="ODE integration steps")
    parser.add_argument("--sa-steps", type=int, default=200, help="Local SA refinement steps")
    parser.add_argument("--solver", type=str, default="heun", choices=["heun", "euler"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
