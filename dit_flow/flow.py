"""Rectified Flow Matching training objective, ODE sampling, and EMA wrapper."""

from __future__ import annotations

import copy
import inspect
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dit_flow.geometry import project_state


def sample_prior(
    batch: Dict[str, torch.Tensor],
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample Gaussian N(0, I) prior with synchronized MIB log_r and hard-constraint projection."""
    mask = batch["mask"].bool()
    B, N = mask.shape
    device = mask.device
    dtype = batch["fixed_xy_norm"].dtype

    x0 = torch.randn((B, N, 3), device=device, dtype=dtype, generator=generator)

    # Rescale MIB free group log_r by sqrt(group_size) before project_state's mean
    # so the synchronized group log_r preserves unit variance N(0, 1).
    mib_free = batch["mib_free_id"].long()
    max_g = int(mib_free.max().item()) if mib_free.numel() > 0 else 0
    if max_g > 0:
        log_r = x0[..., 2].clone()
        for b in range(B):
            m_b = mib_free[b]
            if int(m_b.max().item()) == 0:
                continue
            for g in range(1, int(m_b.max().item()) + 1):
                sel = (m_b == g) & mask[b]
                cnt = int(sel.sum().item())
                if cnt > 1:
                    log_r[b, sel] = log_r[b, sel] * (cnt ** 0.5)
        x0 = torch.stack([x0[..., 0], x0[..., 1], log_r], dim=-1)

    return project_state(
        x0,
        mask,
        batch["is_preplaced"],
        batch["is_fixed_shape"],
        batch["fixed_xy_norm"],
        batch["fixed_log_r"],
        mib_free,
    )


def sample_timesteps(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
    t_min: float = 1e-4,
    t_max: float = 1.0 - 1e-4,
) -> torch.Tensor:
    """Sample 80% logit-normal (sigma=1.0) + 20% uniform in [t_min, t_max]."""
    z = torch.randn((batch_size,), device=device, dtype=dtype, generator=generator)
    t_logit = torch.sigmoid(z)
    t_uni = torch.rand((batch_size,), device=device, dtype=dtype, generator=generator)
    use_uni = torch.rand((batch_size,), device=device, dtype=dtype, generator=generator) < 0.2
    t = torch.where(use_uni, t_uni, t_logit)
    return t.clamp(t_min, t_max)


def compute_fm_loss(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    self_cond_prob: float = 0.5,
    weight_cap: float = 20.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Rectified Flow x1-prediction loss on free coordinates only."""
    mask = batch["mask"].bool()
    is_preplaced = batch["is_preplaced"].bool()
    is_fixed_shape = batch["is_fixed_shape"].bool()
    B = mask.shape[0]
    device = mask.device
    dtype = batch["x1_target"].dtype

    x1_target = project_state(
        batch["x1_target"],
        mask,
        is_preplaced,
        is_fixed_shape,
        batch["fixed_xy_norm"],
        batch["fixed_log_r"],
        batch["mib_free_id"],
    )
    x0 = sample_prior(batch, generator=generator)
    t = sample_timesteps(B, device=device, dtype=dtype, generator=generator)
    t_view = t.view(B, 1, 1)
    x_t = (1.0 - t_view) * x0 + t_view * x1_target

    x1_sc = None
    if getattr(model.config, "use_self_cond", False) and self_cond_prob > 0.0:
        coin = float(torch.rand((), device=device, generator=generator).item())
        if coin < self_cond_prob:
            with torch.no_grad():
                x1_sc = model(x_t, t, batch, x1_self_cond=None).detach()

    x1_pred = model(x_t, t, batch, x1_self_cond=x1_sc)

    err = x1_pred - x1_target
    per_elem_loss = 0.5 * err.square() + 0.5 * F.smooth_l1_loss(
        x1_pred, x1_target, beta=0.05, reduction="none"
    )

    free_xy = (mask & (~is_preplaced)).to(dtype=dtype)
    free_logr = (mask & (~is_fixed_shape)).to(dtype=dtype)

    xy_denom = free_xy.sum(dim=1).clamp_min(1.0)
    logr_denom = free_logr.sum(dim=1).clamp_min(1.0)
    has_free_xy = (free_xy.sum(dim=1) > 0).to(dtype=dtype)
    has_free_logr = (free_logr.sum(dim=1) > 0).to(dtype=dtype)

    cx_per_b = (per_elem_loss[..., 0] * free_xy).sum(dim=1) / xy_denom
    cy_per_b = (per_elem_loss[..., 1] * free_xy).sum(dim=1) / xy_denom
    logr_per_b = (per_elem_loss[..., 2] * free_logr).sum(dim=1) / logr_denom

    w_t = (1.0 / ((1.0 - t).square() + 0.05 ** 2)).clamp(max=weight_cap)
    w_t = w_t / w_t.mean().clamp_min(1e-6)

    cx_loss = (w_t * cx_per_b * has_free_xy).sum() / has_free_xy.sum().clamp_min(1.0)
    cy_loss = (w_t * cy_per_b * has_free_xy).sum() / has_free_xy.sum().clamp_min(1.0)
    logr_loss = (w_t * logr_per_b * has_free_logr).sum() / has_free_logr.sum().clamp_min(1.0)

    total_loss = cx_loss + cy_loss + 0.5 * logr_loss

    metrics = {
        "loss": float(total_loss.detach().item()),
        "cx_loss": float(cx_loss.detach().item()),
        "cy_loss": float(cy_loss.detach().item()),
        "logr_loss": float(logr_loss.detach().item()),
    }
    return total_loss, metrics


def _call_guidance_fn(
    guidance_fn: Callable,
    x1_hat: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    t_vec: torch.Tensor,
) -> torch.Tensor:
    n_params = len(inspect.signature(guidance_fn).parameters)
    if n_params >= 3:
        out = guidance_fn(x1_hat, batch, t_vec)
    else:
        out = guidance_fn(x1_hat, batch)
    if isinstance(out, tuple):
        return out[0]
    return out


def sample_ode(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    num_steps: int = 20,
    solver: str = "heun",
    time_power: float = 1.5,
    guidance_fn: Optional[Callable] = None,
    guidance_scale: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Integrate the Rectified Flow ODE from t=0 to t=1 with self-conditioning recycling."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    solver = solver.lower()
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported ODE solver: {solver}")

    mask = batch["mask"].bool()
    is_preplaced = batch["is_preplaced"].bool()
    is_fixed_shape = batch["is_fixed_shape"].bool()
    fixed_xy_norm = batch["fixed_xy_norm"]
    fixed_log_r = batch["fixed_log_r"]
    mib_free_id = batch["mib_free_id"]

    B = mask.shape[0]
    device = mask.device
    dtype = fixed_xy_norm.dtype

    x = sample_prior(batch, generator=generator)
    u = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
    t_sched = 1.0 - (1.0 - u).pow(time_power)

    use_sc = getattr(model.config, "use_self_cond", False)
    x1_sc: Optional[torch.Tensor] = None

    def _project(state: torch.Tensor) -> torch.Tensor:
        return project_state(
            state,
            mask,
            is_preplaced,
            is_fixed_shape,
            fixed_xy_norm,
            fixed_log_r,
            mib_free_id,
        )

    def _predict_x1_and_vel(
        x_cur: torch.Tensor,
        t_scalar: float,
        sc: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_vec = torch.full((B,), t_scalar, device=device, dtype=dtype)
        with torch.no_grad():
            x1_hat = model(x_cur, t_vec, batch, x1_self_cond=sc if use_sc else None)

        if guidance_fn is not None and guidance_scale > 0.0:
            with torch.enable_grad():
                x1_g = x1_hat.detach().requires_grad_(True)
                g_val = _call_guidance_fn(guidance_fn, x1_g, batch, t_vec)
                grad = torch.autograd.grad(g_val, x1_g)[0]
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            grad = grad.clamp(-5.0, 5.0)
            x1_hat = _project(x1_hat - guidance_scale * grad)

        denom = max(1.0 - t_scalar, 1e-3)
        vel = (x1_hat - x_cur) / denom
        return x1_hat, vel

    for step in range(num_steps):
        t_cur = float(t_sched[step].item())
        t_next = float(t_sched[step + 1].item())
        dt = t_next - t_cur

        x1_hat, v1 = _predict_x1_and_vel(x, t_cur, x1_sc)
        if step == num_steps - 1:
            return _project(x1_hat)

        if solver == "euler" or t_next >= 1.0 - 1e-5:
            x = _project(x + dt * v1)
        else:
            x_euler = _project(x + dt * v1)
            _, v2 = _predict_x1_and_vel(x_euler, t_next, x1_hat)
            x = _project(x + 0.5 * dt * (v1 + v2))

        x1_sc = x1_hat

    return _project(x)


class ModelEMA:
    """Exponential Moving Average wrapper maintaining an inference-ready EMA model copy."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1.0 + self.num_updates) / (10.0 + self.num_updates))

        ema_sd = self.ema_model.state_dict()
        src_sd = model.state_dict()
        for k, v_ema in ema_sd.items():
            v_src = src_sd[k].detach()
            if torch.is_floating_point(v_ema):
                v_ema.mul_(d).add_(v_src, alpha=1.0 - d)
            else:
                v_ema.copy_(v_src)

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "model": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        if "model" in state_dict:
            self.decay = float(state_dict.get("decay", self.decay))
            self.warmup = bool(state_dict.get("warmup", self.warmup))
            self.num_updates = int(state_dict.get("num_updates", 0))
            self.ema_model.load_state_dict(state_dict["model"])
        else:
            # Support loading a raw model state_dict directly
            self.ema_model.load_state_dict(state_dict)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.ema_model.state_dict())
