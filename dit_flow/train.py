"""Training CLI for PairBiasedDiT + Rectified Flow Matching (overfit / stage1 / stage2)."""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dit_flow.data import (
    FloorSetShardDataset,
    ShardGroupedSampler,
    collate_floorplan_batch,
    split_shards,
)
from dit_flow.flow import ModelEMA, compute_fm_loss, sample_ode, sample_prior
from dit_flow.geometry import project_state, state_to_norm_boxes
from dit_flow.model import DiTConfig, PairBiasedDiT
from dit_flow.physics_loss import DifferentiablePhysicsLoss


class _CachedItemsDataset(Dataset):
    """Tiny in-memory dataset wrapper used for overfit mode."""

    def __init__(self, items: List[Dict[str, Any]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def build_config(preset: str, config_dict: Optional[Dict[str, Any]] = None) -> DiTConfig:
    if config_dict is not None:
        valid_fields = {f for f in DiTConfig.__dataclass_fields__}
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        return DiTConfig(**filtered)
    preset = preset.lower()
    if preset == "small":
        return DiTConfig.small()
    if preset == "base":
        return DiTConfig.base()
    if preset == "large":
        return DiTConfig.large()
    raise ValueError(f"Unknown preset: {preset}")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _amp_context(amp: str, device: torch.device):
    if amp == "none" or device.type != "cuda":
        return nullcontext()
    if amp == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if amp == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError(f"Unsupported amp mode: {amp}")


def move_batch_to_device(
    batch: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def save_checkpoint(
    path: Path,
    cfg: DiTConfig,
    model: PairBiasedDiT,
    ema: Optional[ModelEMA],
    optimizer: torch.optim.Optimizer,
    step: int,
    mode: str,
    val_loss: Optional[float] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(cfg),
        "model": model.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "opt": optimizer.state_dict(),
        "step": int(step),
        "mode": mode,
        "val_loss": val_loss,
    }
    tmp_path = path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    device: torch.device,
    preset_fallback: str = "small",
) -> Tuple[DiTConfig, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = build_config(preset_fallback, ckpt.get("config"))
    return cfg, ckpt


def _compute_stage2_loss(
    model: PairBiasedDiT,
    physics_fn: DifferentiablePhysicsLoss,
    batch: Dict[str, torch.Tensor],
    fm_anchor_weight: float = 0.25,
    phys_weight: float = 1.0,
    unroll_steps: int = 0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    fm_loss, fm_metrics = compute_fm_loss(
        model, batch, self_cond_prob=0.5, generator=generator
    )

    mask = batch["mask"].bool()
    is_preplaced = batch["is_preplaced"].bool()
    is_fixed_shape = batch["is_fixed_shape"].bool()
    fixed_xy_norm = batch["fixed_xy_norm"]
    fixed_log_r = batch["fixed_log_r"]
    mib_free_id = batch["mib_free_id"]
    B = mask.shape[0]
    device = mask.device
    dtype = batch["x1_target"].dtype

    x1_target = project_state(
        batch["x1_target"],
        mask,
        is_preplaced,
        is_fixed_shape,
        fixed_xy_norm,
        fixed_log_r,
        mib_free_id,
    )
    x0 = sample_prior(batch, generator=generator)

    # Bias t toward high-t regime [0.4, 0.99] where x1_hat directly refines final geometry
    u = torch.rand((B,), device=device, dtype=dtype, generator=generator)
    t = (0.4 + 0.59 * u).clamp(1e-4, 1.0 - 1e-4)
    x_t = (1.0 - t.view(B, 1, 1)) * x0 + t.view(B, 1, 1) * x1_target

    x1_sc = None
    if model.config.use_self_cond:
        with torch.no_grad():
            x1_sc = model(x_t, t, batch, x1_self_cond=None).detach()

    if unroll_steps > 0:
        t_cur = t
        for s in range(unroll_steps):
            x1_hat = model(x_t, t_cur, batch, x1_self_cond=x1_sc)
            if s < unroll_steps - 1:
                t_next = t_cur + (1.0 - t_cur) / float(unroll_steps - s)
                dt = (t_next - t_cur).view(B, 1, 1)
                vel = (x1_hat - x_t) / (1.0 - t_cur).clamp_min(1e-2).view(B, 1, 1)
                x_t = project_state(
                    x_t + dt * vel,
                    mask,
                    is_preplaced,
                    is_fixed_shape,
                    fixed_xy_norm,
                    fixed_log_r,
                    mib_free_id,
                )
                x1_sc = x1_hat.detach()
                t_cur = t_next
    else:
        x1_hat = model(x_t, t, batch, x1_self_cond=x1_sc)

    boxes_norm = state_to_norm_boxes(
        x1_hat,
        batch["eff_area_norm"],
        is_fixed_shape,
        batch["fixed_wh_norm"],
        mask,
    )
    phys_loss, phys_metrics = physics_fn(boxes_norm, batch)

    total_loss = fm_anchor_weight * fm_loss + phys_weight * phys_loss
    merged = dict(fm_metrics)
    merged.update(phys_metrics)
    merged["total_loss"] = float(total_loss.detach().item())
    return total_loss, merged


@torch.no_grad()
def evaluate_loader(
    model: PairBiasedDiT,
    val_loader: Optional[DataLoader],
    max_batches: int = 8,
    device: torch.device = torch.device("cpu"),
    seed: int = 123,
) -> Optional[float]:
    if val_loader is None:
        return None
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    losses: List[float] = []
    for idx, batch in enumerate(val_loader):
        if idx >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        loss, _ = compute_fm_loss(model, batch, self_cond_prob=0.5, generator=gen)
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    if not losses:
        return None
    return float(sum(losses) / len(losses))


@torch.no_grad()
def evaluate_stage2_physics(
    model: PairBiasedDiT,
    val_loader: Optional[DataLoader],
    physics_fn: DifferentiablePhysicsLoss,
    max_batches: int = 8,
    device: torch.device = torch.device("cpu"),
    unroll_steps: int = 2,
    seed: int = 123,
) -> Optional[Dict[str, float]]:
    if val_loader is None:
        return None
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    acc: Dict[str, List[float]] = {
        "physics_loss": [],
        "hpwl_loss": [],
        "area_loss": [],
        "overlap_loss": [],
        "boundary_loss": [],
        "grouping_loss": [],
    }
    for idx, batch in enumerate(val_loader):
        if idx >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        _, comp = _compute_stage2_loss(
            model,
            physics_fn,
            batch,
            fm_anchor_weight=0.0,
            phys_weight=1.0,
            unroll_steps=unroll_steps,
            generator=gen,
        )
        for k in acc:
            if k in comp:
                acc[k].append(float(comp[k]))
    if was_training:
        model.train()
    if not acc["physics_loss"]:
        return None
    return {k: float(sum(v) / max(len(v), 1)) for k, v in acc.items()}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PairBiasedDiT + Flow Matching")
    p.add_argument("--mode", choices=["overfit", "stage1", "stage2"], default="stage1")
    p.add_argument("--preset", choices=["small", "base", "large"], default="small")
    p.add_argument("--data-root", default="LiteTensorDataSubset/floorset_lite")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--resume", default=None)
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--out-dir", default="outputs/dit_flow")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overfit-samples", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--fm-anchor-weight", type=float, default=0.25)
    p.add_argument("--phys-weight", type=float, default=1.0)
    p.add_argument("--w-hpwl", type=float, default=1.0)
    p.add_argument("--w-area", type=float, default=1.0)
    p.add_argument("--w-overlap", type=float, default=5.0)
    p.add_argument("--w-boundary", type=float, default=1.0)
    p.add_argument("--w-grouping", type=float, default=2.0)
    p.add_argument("--unroll-steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=-1, help="LR warmup steps (-1=auto 5% for stage1/2)")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--window-shards", type=int, default=16, help="ShardGroupedSampler window size")
    return p.parse_args(argv)


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset splits
    train_shards, val_shards = split_shards(args.data_root, val_shards=40, seed=42)

    if args.mode == "overfit":
        base_ds = FloorSetShardDataset(
            train_shards[:4],
            d4_augment=False,
            synth_mib_prob=0.0,
            max_cached_shards=4,
            max_samples=args.overfit_samples,
            seed=args.seed,
        )
        cached = [base_ds[i] for i in range(min(args.overfit_samples, len(base_ds)))]
        train_ds = _CachedItemsDataset(cached)
        val_ds = None
        bs = min(args.batch_size, len(train_ds))
    else:
        train_ds = FloorSetShardDataset(
            train_shards,
            d4_augment=True,
            synth_mib_prob=0.5,
            max_cached_shards=max(20, args.window_shards + 4),
            max_samples=args.max_samples,
            seed=args.seed,
        )
        val_ds = FloorSetShardDataset(
            val_shards,
            d4_augment=False,
            synth_mib_prob=0.5,
            max_cached_shards=8,
            max_samples=min(256, args.max_samples) if args.max_samples else 256,
            seed=args.seed + 1,
        )
        bs = args.batch_size

    if args.mode == "overfit":
        train_loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_floorplan_batch,
            drop_last=False,
        )
    else:
        sampler = ShardGroupedSampler(
            len(train_ds),
            layouts_per_shard=train_ds.layouts_per_shard,
            window_shards=args.window_shards,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=bs,
            sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate_floorplan_batch,
            drop_last=False,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_floorplan_batch,
        )
        if val_ds is not None
        else None
    )

    start_step = 0
    best_val = float("inf")
    ckpt_resume = None
    if args.resume:
        cfg, ckpt_resume = load_checkpoint(Path(args.resume), device, args.preset)
    elif args.init_ckpt:
        cfg, ckpt_resume = load_checkpoint(Path(args.init_ckpt), device, args.preset)
    else:
        cfg = build_config(args.preset)

    model = PairBiasedDiT(cfg).to(device)
    ema = ModelEMA(model, decay=0.999)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    if ckpt_resume is not None:
        model.load_state_dict(ckpt_resume["model"])
        if ckpt_resume.get("ema") is not None:
            ema.load_state_dict(ckpt_resume["ema"])
        else:
            ema = ModelEMA(model, decay=0.999)
        if args.resume and "opt" in ckpt_resume:
            optimizer.load_state_dict(ckpt_resume["opt"])
            start_step = int(ckpt_resume.get("step", 0))
            if ckpt_resume.get("val_loss") is not None:
                best_val = float(ckpt_resume["val_loss"])

    physics_fn = (
        DifferentiablePhysicsLoss(
            w_hpwl=args.w_hpwl,
            w_area=args.w_area,
            w_overlap=args.w_overlap,
            w_boundary=args.w_boundary,
            w_grouping=args.w_grouping,
            linear_boundary=True,
        ).to(device)
        if args.mode == "stage2"
        else None
    )
    scaler = torch.amp.GradScaler("cuda") if (args.amp == "fp16" and device.type == "cuda") else None

    train_gen = torch.Generator(device=device).manual_seed(args.seed + 100)
    data_iter = iter(train_loader)
    model.train()

    history: List[Dict[str, float]] = []
    t0 = time.time()

    eval_loader_for_overfit = (
        DataLoader(
            train_ds,
            batch_size=len(train_ds),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_floorplan_batch,
        )
        if args.mode == "overfit"
        else val_loader
    )
    init_eval_loss = evaluate_loader(
        model, eval_loader_for_overfit, max_batches=8, device=device, seed=args.seed + 999
    )
    final_eval_loss = init_eval_loss

    total_target_steps = start_step + args.steps
    warmup_steps = (
        0
        if args.mode == "overfit"
        else (min(500, max(1, total_target_steps // 20)) if args.warmup_steps < 0 else args.warmup_steps)
    )

    def _set_lr(cur_step: int) -> float:
        if args.mode == "overfit":
            return args.lr
        if warmup_steps > 0 and cur_step <= warmup_steps:
            lr_val = args.lr * (cur_step / float(warmup_steps))
        else:
            prog = (cur_step - warmup_steps) / float(max(1, total_target_steps - warmup_steps))
            prog = min(max(prog, 0.0), 1.0)
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
            lr_val = args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cos_mult)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val
        return lr_val

    for step in range(start_step + 1, total_target_steps + 1):
        cur_lr = _set_lr(step)
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)
        with _amp_context(args.amp, device):
            if args.mode == "stage2":
                assert physics_fn is not None
                loss, metrics = _compute_stage2_loss(
                    model,
                    physics_fn,
                    batch,
                    fm_anchor_weight=args.fm_anchor_weight,
                    phys_weight=args.phys_weight,
                    unroll_steps=args.unroll_steps,
                    generator=train_gen,
                )
            else:
                loss, metrics = compute_fm_loss(
                    model, batch, self_cond_prob=0.5, generator=train_gen
                )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        ema.update(model)
        history.append(metrics)

        if step % max(1, args.eval_every) == 0 or step == start_step + args.steps:
            eval_model = model if args.mode == "overfit" else ema.ema_model
            val_loss = evaluate_loader(
                eval_model, eval_loader_for_overfit, max_batches=8, device=device, seed=args.seed + 999
            )
            if val_loss is not None:
                final_eval_loss = val_loss
            val_phys_dict = None
            if args.mode == "stage2" and physics_fn is not None and val_loader is not None:
                val_phys_dict = evaluate_stage2_physics(
                    eval_model,
                    val_loader,
                    physics_fn,
                    max_batches=8,
                    device=device,
                    unroll_steps=args.unroll_steps,
                    seed=args.seed + 999,
                )
            if args.mode == "stage2" and val_phys_dict is not None:
                metric_for_best = val_phys_dict["physics_loss"]
            else:
                metric_for_best = val_loss if val_loss is not None else metrics["loss"]
            elapsed = time.time() - t0
            msg = (
                f"[step {step:6d}] mode={args.mode} train_loss={metrics['loss']:.5f}"
                + (f" val_loss={val_loss:.5f}" if val_loss is not None else "")
                + f" elapsed={elapsed:.1f}s"
            )
            if args.mode == "stage2":
                msg += (
                    f" phys={metrics['physics_loss']:.4f}"
                    f" hpwl={metrics['hpwl_loss']:.4f}"
                    f" area={metrics['area_loss']:.4f}"
                    f" ov={metrics['overlap_loss']:.4f}"
                    f" bnd={metrics['boundary_loss']:.4f}"
                    f" grp={metrics['grouping_loss']:.4f}"
                )
                if val_phys_dict is not None:
                    msg += (
                        f" | val_phys={val_phys_dict['physics_loss']:.4f}"
                        f" (ov={val_phys_dict['overlap_loss']:.4f}"
                        f" bnd={val_phys_dict['boundary_loss']:.4f}"
                        f" area={val_phys_dict['area_loss']:.4f})"
                    )
            print(msg, flush=True)

            if metric_for_best < best_val:
                best_val = metric_for_best
                save_checkpoint(
                    out_dir / "best.pt",
                    cfg,
                    model,
                    ema,
                    optimizer,
                    step,
                    args.mode,
                    val_loss=best_val,
                )

        if step % max(1, args.save_every) == 0 or step == start_step + args.steps:
            save_checkpoint(
                out_dir / "latest.pt",
                cfg,
                model,
                ema,
                optimizer,
                step,
                args.mode,
                val_loss=best_val if math.isfinite(best_val) else None,
            )

    if args.mode == "overfit":
        # Quick ODE reconstruction check on cached training items
        ema.ema_model.eval()
        batch_check = move_batch_to_device(collate_floorplan_batch(train_ds.items), device)
        with torch.no_grad():
            x_gen = sample_ode(
                ema.ema_model,
                batch_check,
                num_steps=15,
                solver="heun",
                generator=torch.Generator(device=device).manual_seed(args.seed + 7),
            )
            mask = batch_check["mask"].bool()
            mae = (x_gen - batch_check["x1_target"]).abs()[mask].mean().item()
        print(f"[overfit-eval] ODE MAE vs x1_target: {mae:.5f}", flush=True)

    return {
        "best_val": best_val,
        "init_eval_loss": init_eval_loss,
        "final_eval_loss": final_eval_loss,
        "last_metrics": history[-1] if history else {},
        "first_metrics": history[0] if history else {},
        "out_dir": str(out_dir),
    }


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
