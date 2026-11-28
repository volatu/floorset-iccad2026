#!/usr/bin/env python3
"""Closed-loop Best-of-N Official Quality Cost (R=1.0) Self-Distillation for PairBiasedDiT.

Phase 1 (`--phase generate`):
  Samples training graphs from `train_shards` (strictly disjoint from `val_shards` and `val100`),
  biased toward medium/large graphs (N >= 76, 97.6% of contest weight), solves each with
  `MyDiTOptimizer` (Wave 1 continuous wall-pinned legalizer + mixed D4 TTA + SA), scores with
  official `evaluate_solution` (R=1.0), and caches high-quality feasible winners.

Phase 2 (`--phase train`):
  Fine-tunes `PairBiasedDiT` with quality-weighted Rectified Flow Matching on a mixture of
  D4-augmented winner layouts and GT anchor layouts (plus optional physics anchor), closing the
  "ODE -> continuous wall legalizer -> official Quality Cost" loop.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "iccad2026contest") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "iccad2026contest"))

from dit_flow.data import (  # noqa: E402
    FloorSetShardDataset,
    ShardGroupedSampler,
    build_problem_item,
    collate_floorplan_batch,
    split_shards,
)
from dit_flow.flow import ModelEMA, compute_fm_loss  # noqa: E402
from dit_flow.geometry import sanitize_and_build_constraints  # noqa: E402
from dit_flow.model import PairBiasedDiT  # noqa: E402
from dit_flow.physics_loss import DifferentiablePhysicsLoss  # noqa: E402
from dit_flow.train import (  # noqa: E402
    _amp_context,
    _compute_stage2_loss,
    evaluate_loader,
    evaluate_stage2_physics,
    load_checkpoint,
    move_batch_to_device,
    resolve_device,
    save_checkpoint,
)
from iccad2026_evaluate import (  # noqa: E402
    calculate_bbox_area,
    calculate_hpwl_b2b,
    calculate_hpwl_p2b,
    evaluate_solution,
)
from iccad2026contest.my_optimizer_dit import MyDiTOptimizer  # noqa: E402


def _extract_layout_from_shard(
    shard: Tuple[torch.Tensor, ...], layout_idx: int
) -> Dict[str, Any]:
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

    hpwl_b2b = (
        float(metrics[6].item())
        if metrics.numel() >= 8 and metrics[6] > 0
        else calculate_hpwl_b2b(gt_pos, b2b)
    )
    hpwl_p2b = (
        float(metrics[7].item())
        if metrics.numel() >= 8 and metrics[7] >= 0
        else calculate_hpwl_p2b(gt_pos, p2b, pins)
    )
    bbox_a = (
        float(metrics[0].item())
        if metrics.numel() >= 1 and metrics[0] > 0
        else calculate_bbox_area(gt_pos)
    )
    return {
        "block_count": bc,
        "area": area_v,
        "con": con_v,
        "b2b": b2b,
        "p2b": p2b,
        "pins": pins,
        "target_pos": tpos,
        "gt_positions": gt_pos,
        "baseline": {
            "hpwl_baseline": float(hpwl_b2b + hpwl_p2b),
            "area_baseline": float(bbox_a),
        },
    }


def generate_winners(args: argparse.Namespace) -> Path:
    rng = random.Random(args.seed)
    train_shards, _ = split_shards(args.data_root, val_shards=40, seed=42)
    shuffled_shards = list(train_shards)
    rng.shuffle(shuffled_shards)

    target_large = int(round(args.num_graphs * args.large_n_frac))
    target_small = args.num_graphs - target_large
    sampled_items: List[Dict[str, Any]] = []
    n_large = 0
    n_small = 0

    print(
        f"[self_distill:gen] Scanning train shards for {args.num_graphs} graphs "
        f"(target large N>=76: {target_large}, small N<76: {target_small})...",
        flush=True,
    )
    for sp in shuffled_shards:
        if n_large >= target_large and n_small >= target_small:
            break
        shard = torch.load(sp, map_location="cpu", weights_only=False)
        n_lay = int(shard[0].shape[0])
        bc_shard = int(shard[0].shape[1])
        is_large = bc_shard >= 76
        if is_large and n_large >= target_large:
            continue
        if (not is_large) and n_small >= target_small:
            continue
        # Sample up to 6 layouts per shard for broad graph diversity
        pick_k = min(
            6,
            n_lay,
            (target_large - n_large) if is_large else (target_small - n_small),
        )
        for li in rng.sample(range(n_lay), pick_k):
            sampled_items.append(_extract_layout_from_shard(shard, li))
            if is_large:
                n_large += 1
            else:
                n_small += 1

    print(
        f"[self_distill:gen] Collected {len(sampled_items)} graphs "
        f"(large={n_large}, small={n_small}). Initializing optimizer on {args.device}...",
        flush=True,
    )
    optimizer = MyDiTOptimizer(
        verbose=False,
        ckpt_path=args.init_ckpt,
        k=args.k,
        steps=args.ode_steps,
        sa_steps=args.sa_steps,
        solver="heun",
        device=args.device,
        seed=args.seed,
        use_tta=True,
        use_continuous_leg=True,
        cont_steps=args.cont_steps,
        guidance_scale=0.0,
        repaint_rounds=0,
        top_sa=2,
    )

    winners: List[Dict[str, Any]] = []
    t0 = time.time()
    n_beat_gt = 0
    n_feas = 0
    all_costs: List[float] = []

    for idx, item in enumerate(sampled_items):
        bc = item["block_count"]
        positions = optimizer.solve(
            bc,
            item["area"],
            item["b2b"],
            item["p2b"],
            item["pins"],
            item["con"],
            item["target_pos"],
        )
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
        m_gt = evaluate_solution(
            {"positions": item["gt_positions"], "runtime": 1.0},
            item["baseline"],
            item["con"],
            item["b2b"],
            item["p2b"],
            item["pins"],
            item["area"],
            item["gt_positions"],
            median_runtime=1.0,
        )
        if m.is_feasible:
            n_feas += 1
            all_costs.append(float(m.cost))
            if m.cost < m_gt.cost:
                n_beat_gt += 1
            if m.cost <= args.max_cost:
                # Convert [x, y, w, h] -> [w, h, x, y] for build_problem_item(fp_sol_whxy=...)
                win_whxy = torch.tensor(
                    [[p[2], p[3], p[0], p[1]] for p in positions], dtype=torch.float32
                )
                winners.append(
                    {
                        "area": item["area"],
                        "con": item["con"],
                        "b2b": item["b2b"],
                        "p2b": item["p2b"],
                        "pins": item["pins"],
                        "target_pos": item["target_pos"],
                        "winner_whxy": win_whxy,
                        "baseline": item["baseline"],
                        "cost": float(m.cost),
                        "gt_cost": float(m_gt.cost),
                        "hpwl_gap": float(m.hpwl_gap),
                        "area_gap": float(m.area_gap),
                        "v_rel": float(m.violations_relative),
                    }
                )

        if (idx + 1) % 50 == 0 or (idx + 1) == len(sampled_items):
            el = time.time() - t0
            mean_c = sum(all_costs) / max(len(all_costs), 1)
            print(
                f"[self_distill:gen] {idx+1:4d}/{len(sampled_items)} elapsed={el:.1f}s "
                f"({el/(idx+1):.2f}s/g) feas={n_feas} kept={len(winners)} "
                f"mean_cost={mean_c:.4f} beat_gt={n_beat_gt}",
                flush=True,
            )

    cache_path = Path(args.winners_cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(winners, cache_path)
    print(f"[self_distill:gen] Saved {len(winners)} winner layouts to {cache_path}", flush=True)
    return cache_path


class _WinnerDataset(Dataset):
    """D4-augmented dataset over cached official Quality-Cost winner layouts."""

    def __init__(self, winners: List[Dict[str, Any]], seed: int = 42, tau: float = 2.5):
        self.winners = winners
        self.seed = int(seed)
        costs = np.array([float(w["cost"]) for w in winners], dtype=np.float64)
        raw_w = np.exp(-float(tau) * np.maximum(0.0, costs - 1.0))
        self.probs = raw_w / max(float(raw_w.sum()), 1e-12)
        self._rng = random.Random(self.seed)

    def __len__(self) -> int:
        return len(self.winners)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        w = self.winners[idx]
        op = self._rng.randint(0, 7)
        return build_problem_item(
            area=w["area"],
            con=w["con"],
            b2b=w["b2b"],
            p2b=w["p2b"],
            pins=w["pins"],
            target_pos=w["target_pos"],
            fp_sol_whxy=w["winner_whxy"],
            baseline_metrics=w["baseline"],
            d4_op=op,
            synth_mib_prob=0.0,
            rng=self._rng,
        )


def train_self_distill(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    winners: List[Dict[str, Any]] = torch.load(
        args.winners_cache, map_location="cpu", weights_only=False
    )
    if not winners:
        raise RuntimeError(f"No winners found in {args.winners_cache}")
    print(
        f"[self_distill:train] Loaded {len(winners)} winners "
        f"(mean_cost={sum(w['cost'] for w in winners)/len(winners):.4f})",
        flush=True,
    )

    train_shards, val_shards = split_shards(args.data_root, val_shards=40, seed=42)
    gt_ds = FloorSetShardDataset(
        train_shards,
        d4_augment=True,
        synth_mib_prob=0.5,
        max_cached_shards=20,
        seed=args.seed,
    )
    val_ds = FloorSetShardDataset(
        val_shards,
        d4_augment=False,
        synth_mib_prob=0.5,
        max_cached_shards=8,
        max_samples=256,
        seed=args.seed + 1,
    )
    win_ds = _WinnerDataset(winners, seed=args.seed + 17, tau=args.weight_tau)

    gt_sampler = ShardGroupedSampler(
        len(gt_ds), layouts_per_shard=gt_ds.layouts_per_shard, window_shards=16, seed=args.seed
    )
    bs_win = max(1, int(round(args.batch_size * args.winner_frac)))
    bs_gt = max(1, args.batch_size - bs_win)

    gt_loader = DataLoader(
        gt_ds,
        batch_size=bs_gt,
        sampler=gt_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_floorplan_batch,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_floorplan_batch,
    )

    cfg, ckpt = load_checkpoint(Path(args.init_ckpt), device, preset_fallback="base")
    model = PairBiasedDiT(cfg).to(device)
    ema = ModelEMA(model, decay=0.999)
    # Initialize from EMA weights of init_ckpt if present
    ema_obj = ckpt.get("ema")
    if isinstance(ema_obj, dict) and isinstance(ema_obj.get("model"), dict):
        model.load_state_dict(ema_obj["model"])
        ema.ema_model.load_state_dict(ema_obj["model"])
    else:
        model.load_state_dict(ckpt["model"])
        ema.ema_model.load_state_dict(ckpt["model"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    physics_fn = DifferentiablePhysicsLoss(
        w_hpwl=1.0,
        w_area=1.0,
        w_overlap=args.w_overlap,
        w_boundary=args.w_boundary,
        w_grouping=2.0,
        linear_boundary=True,
    ).to(device)

    np_rng = np.random.default_rng(args.seed + 99)
    train_gen = torch.Generator(device=device).manual_seed(args.seed + 100)
    gt_iter = iter(gt_loader)
    model.train()

    warmup_steps = max(1, args.steps // 10)
    best_metric = float("inf")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        if step <= warmup_steps:
            lr_val = args.lr * (step / float(warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, args.steps - warmup_steps))
            cos_m = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            lr_val = args.lr * (0.05 + 0.95 * cos_m)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val

        # Sample quality-weighted winner sub-batch
        w_idxs = np_rng.choice(len(win_ds), size=bs_win, replace=True, p=win_ds.probs)
        win_batch = move_batch_to_device(
            collate_floorplan_batch([win_ds[int(i)] for i in w_idxs]), device
        )
        try:
            gt_batch = next(gt_iter)
        except StopIteration:
            gt_iter = iter(gt_loader)
            gt_batch = next(gt_iter)
        gt_batch = move_batch_to_device(gt_batch, device)

        optimizer.zero_grad(set_to_none=True)
        with _amp_context(args.amp, device):
            loss_win, m_win = compute_fm_loss(
                model, win_batch, self_cond_prob=0.5, generator=train_gen
            )
            loss_gt, m_gt = compute_fm_loss(
                model, gt_batch, self_cond_prob=0.5, generator=train_gen
            )
            total_loss = args.winner_frac * loss_win + (1.0 - args.winner_frac) * loss_gt
            phys_m: Dict[str, float] = {}
            if args.phys_weight > 0.0:
                loss_p, phys_m = _compute_stage2_loss(
                    model,
                    physics_fn,
                    win_batch,
                    fm_anchor_weight=0.0,
                    phys_weight=args.phys_weight,
                    unroll_steps=args.unroll_steps,
                    generator=train_gen,
                )
                total_loss = total_loss + loss_p

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)

        if step % max(1, args.eval_every) == 0 or step == args.steps:
            val_fm = evaluate_loader(
                ema.ema_model, val_loader, max_batches=8, device=device, seed=args.seed + 999
            )
            val_phys = evaluate_stage2_physics(
                ema.ema_model,
                val_loader,
                physics_fn,
                max_batches=8,
                device=device,
                unroll_steps=max(1, args.unroll_steps),
                seed=args.seed + 999,
            )
            el = time.time() - t0
            vp_val = val_phys["physics_loss"] if val_phys is not None else float("inf")
            print(
                f"[sd step {step:5d}] lr={lr_val:.2e} win_fm={m_win['loss']:.5f} "
                f"gt_fm={m_gt['loss']:.5f} val_fm={val_fm or 0.0:.5f} "
                f"val_phys={vp_val:.4f} (ov={val_phys['overlap_loss'] if val_phys else 0:.4f} "
                f"bnd={val_phys['boundary_loss'] if val_phys else 0:.4f} "
                f"area={val_phys['area_loss'] if val_phys else 0:.4f}) elapsed={el:.1f}s",
                flush=True,
            )
            if vp_val < best_metric:
                best_metric = vp_val
                save_checkpoint(
                    out_dir / "best.pt",
                    cfg,
                    model,
                    ema,
                    optimizer,
                    step,
                    "self_distill",
                    val_loss=best_metric,
                )

        if step % max(1, args.save_every) == 0 or step == args.steps:
            save_checkpoint(
                out_dir / "latest.pt",
                cfg,
                model,
                ema,
                optimizer,
                step,
                "self_distill",
                val_loss=best_metric if math.isfinite(best_metric) else None,
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Closed-loop Best-of-N Official Quality Cost Self-Distillation")
    p.add_argument("--phase", choices=["generate", "train", "all"], default="all")
    p.add_argument("--data-root", default="LiteTensorDataSubset/floorset_lite")
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--winners-cache", default="outputs/self_distill/winners.pt")
    p.add_argument("--out-dir", default="outputs/dit_base_self_distill")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="bf16")
    p.add_argument("--seed", type=int, default=42)
    # Generation args
    p.add_argument("--num-graphs", type=int, default=600)
    p.add_argument("--large-n-frac", type=float, default=0.80)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--ode-steps", type=int, default=15)
    p.add_argument("--cont-steps", type=int, default=150)
    p.add_argument("--sa-steps", type=int, default=120)
    p.add_argument("--max-cost", type=float, default=1.35)
    # Training args
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--winner-frac", type=float, default=0.60)
    p.add_argument("--weight-tau", type=float, default=2.5)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--phys-weight", type=float, default=0.20)
    p.add_argument("--w-overlap", type=float, default=10.0)
    p.add_argument("--w-boundary", type=float, default=10.0)
    p.add_argument("--unroll-steps", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    if args.phase in ("generate", "all"):
        generate_winners(args)
    if args.phase in ("train", "all"):
        train_self_distill(args)


if __name__ == "__main__":
    main()
