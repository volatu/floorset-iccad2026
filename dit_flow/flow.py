"""Rectified Flow Matching training objective, ODE sampling, and EMA wrapper."""

from __future__ import annotations

import copy
import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dit_flow.geometry import Frame, project_state, state_to_norm_boxes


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
    guidance_t_min: float = 0.0,
    t_start: float = 0.0,
    x_init: Optional[torch.Tensor] = None,
    x1_self_cond_init: Optional[torch.Tensor] = None,
    inpaint_mask: Optional[torch.Tensor] = None,
    inpaint_x1: Optional[torch.Tensor] = None,
    inpaint_x0: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Integrate the Rectified Flow ODE from t=t_start to t=1 with optional late guidance and inpainting."""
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

    t_s = float(min(max(t_start, 0.0), 0.999))
    u = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
    if t_s > 0.0:
        t_sched = t_s + (1.0 - t_s) * (1.0 - (1.0 - u).pow(time_power))
    else:
        t_sched = 1.0 - (1.0 - u).pow(time_power)

    imp_m: Optional[torch.Tensor] = None
    imp_x1: Optional[torch.Tensor] = None
    imp_x0: Optional[torch.Tensor] = None
    if inpaint_mask is not None and inpaint_x1 is not None:
        imp_m = inpaint_mask.bool().to(device=device) & mask
        imp_x1 = inpaint_x1.to(device=device, dtype=dtype)
        imp_x0 = (
            inpaint_x0.to(device=device, dtype=dtype)
            if inpaint_x0 is not None
            else torch.zeros_like(imp_x1)
        )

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

    def _apply_inpaint(state: torch.Tensor, t_val: float, is_x1: bool = False) -> torch.Tensor:
        if imp_m is None or imp_x1 is None:
            return state
        if is_x1:
            known = imp_x1
        else:
            assert imp_x0 is not None
            known = (1.0 - t_val) * imp_x0 + t_val * imp_x1
        return torch.where(imp_m.unsqueeze(-1), known, state)

    if x_init is not None:
        x = _project(_apply_inpaint(x_init.to(device=device, dtype=dtype), t_s, is_x1=False))
    else:
        x = _project(_apply_inpaint(sample_prior(batch, generator=generator), t_s, is_x1=False))

    use_sc = getattr(model.config, "use_self_cond", False)
    x1_sc: Optional[torch.Tensor] = (
        x1_self_cond_init.to(device=device, dtype=dtype) if x1_self_cond_init is not None else None
    )

    def _predict_x1_and_vel(
        x_cur: torch.Tensor,
        t_scalar: float,
        sc: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_vec = torch.full((B,), t_scalar, device=device, dtype=dtype)
        with torch.no_grad():
            x1_hat = model(x_cur, t_vec, batch, x1_self_cond=sc if use_sc else None)

        if guidance_fn is not None and guidance_scale > 0.0 and t_scalar >= guidance_t_min:
            with torch.enable_grad():
                x1_g = x1_hat.detach().requires_grad_(True)
                g_val = _call_guidance_fn(guidance_fn, x1_g, batch, t_vec)
                grad = torch.autograd.grad(g_val, x1_g)[0]
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            grad = grad.clamp(-2.0, 2.0)
            g_norm = grad.norm(dim=-1, keepdim=True).clamp_min(1.0)
            grad = grad / g_norm
            if imp_m is not None:
                grad = grad.masked_fill(imp_m.unsqueeze(-1), 0.0)
            x1_hat = _project(x1_hat - guidance_scale * grad)

        x1_hat = _project(_apply_inpaint(x1_hat, 1.0, is_x1=True))
        denom = max(1.0 - t_scalar, 1e-3)
        vel = (x1_hat - x_cur) / denom
        return x1_hat, vel

    for step in range(num_steps):
        t_cur = float(t_sched[step].item())
        t_next = float(t_sched[step + 1].item())
        dt = t_next - t_cur

        x1_hat, v1 = _predict_x1_and_vel(x, t_cur, x1_sc)
        if step == num_steps - 1:
            return _project(_apply_inpaint(x1_hat, 1.0, is_x1=True))

        if solver == "euler" or t_next >= 1.0 - 1e-5:
            x = _project(_apply_inpaint(x + dt * v1, t_next, is_x1=False))
        else:
            x_euler = _project(_apply_inpaint(x + dt * v1, t_next, is_x1=False))
            _, v2 = _predict_x1_and_vel(x_euler, t_next, x1_hat)
            x = _project(_apply_inpaint(x + 0.5 * dt * (v1 + v2), t_next, is_x1=False))

        x1_sc = x1_hat

    return _project(_apply_inpaint(x, 1.0, is_x1=True))


def make_physics_guidance_fn(
    w_ov: float = 8.0,
    w_depth: float = 4.0,
    w_bnd: float = 3.0,
    w_area: float = 1.0,
    w_grp: float = 2.0,
) -> Callable[[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor], torch.Tensor]:
    """Build differentiable physics guidance objective for late-stage ODE sampling."""
    from dit_flow.physics_loss import _prim_mst_edges

    def _guidance(
        x1_hat: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        t_vec: torch.Tensor,
    ) -> torch.Tensor:
        del t_vec
        mask = batch["mask"].bool()
        B, N, _ = x1_hat.shape
        dtype = x1_hat.dtype
        device = x1_hat.device

        boxes = state_to_norm_boxes(
            x1_hat,
            batch["eff_area_norm"],
            batch["is_fixed_shape"],
            batch["fixed_wh_norm"],
            mask,
        )
        cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
        eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
        pair_f = ((mask.unsqueeze(2) & mask.unsqueeze(1)) & (~eye)).to(dtype=dtype)

        sep_x = (cx.unsqueeze(2) - cx.unsqueeze(1)).abs() - 0.5 * (w.unsqueeze(2) + w.unsqueeze(1))
        sep_y = (cy.unsqueeze(2) - cy.unsqueeze(1)).abs() - 0.5 * (h.unsqueeze(2) + h.unsqueeze(1))
        ov_x = F.relu(-sep_x + 1e-3)
        ov_y = F.relu(-sep_y + 1e-3)
        tot_eff = (batch["eff_area_norm"] * mask.to(dtype=dtype)).sum(dim=1).clamp_min(1e-4)
        ov_area = 0.5 * (ov_x * ov_y * pair_f).sum(dim=(1, 2)) / tot_eff
        active_ov = ((ov_x > 0.0) & (ov_y > 0.0)).to(dtype=dtype) * pair_f
        ov_depth = 0.5 * (torch.minimum(ov_x, ov_y) * active_ov).sum(dim=(1, 2)) / mask.to(dtype=dtype).sum(dim=1).clamp_min(1.0)

        x_l = cx - 0.5 * w
        x_r = cx + 0.5 * w
        y_b = cy - 0.5 * h
        y_t = cy + 0.5 * h
        xl_m = x_l.masked_fill(~mask, 1e4)
        yb_m = y_b.masked_fill(~mask, 1e4)
        xr_m = x_r.masked_fill(~mask, -1e4)
        yt_m = y_t.masked_fill(~mask, -1e4)
        tau = 0.02
        s_xmin = -tau * torch.logsumexp(-xl_m / tau, dim=1)
        s_ymin = -tau * torch.logsumexp(-yb_m / tau, dim=1)
        s_xmax = tau * torch.logsumexp(xr_m / tau, dim=1)
        s_ymax = tau * torch.logsumexp(yt_m / tau, dim=1)
        area_loss = (s_xmax - s_xmin).clamp_min(0.0) * (s_ymax - s_ymin).clamp_min(0.0) / tot_eff

        ex_xmin = xl_m.min(dim=1).values.detach()
        ex_ymin = yb_m.min(dim=1).values.detach()
        ex_xmax = xr_m.max(dim=1).values.detach()
        ex_ymax = yt_m.max(dim=1).values.detach()
        bcode = batch["boundary_code"].long()
        has_b = (bcode > 0) & mask
        b_err = (
            (x_l - ex_xmin[:, None]).clamp_min(0.0) * (((bcode & 1) != 0) & mask).to(dtype=dtype)
            + (ex_xmax[:, None] - x_r).clamp_min(0.0) * (((bcode & 2) != 0) & mask).to(dtype=dtype)
            + (ex_ymax[:, None] - y_t).clamp_min(0.0) * (((bcode & 4) != 0) & mask).to(dtype=dtype)
            + (y_b - ex_ymin[:, None]).clamp_min(0.0) * (((bcode & 8) != 0) & mask).to(dtype=dtype)
        )
        bnd_loss = b_err.sum(dim=1) / has_b.to(dtype=dtype).sum(dim=1).clamp_min(1.0)

        grp_terms: List[torch.Tensor] = []
        cluster_id = batch["cluster_id"].long()
        gap_x = F.relu(sep_x)
        gap_y = F.relu(sep_y)
        edge_c = torch.minimum(gap_x + F.relu(sep_y + 0.008), gap_y + F.relu(sep_x + 0.008))
        for b in range(B):
            gl = x1_hat.new_zeros(())
            mc = int(cluster_id[b].max().item()) if cluster_id.numel() > 0 else 0
            for g in range(1, mc + 1):
                idx = torch.nonzero((cluster_id[b] == g) & mask[b], as_tuple=False).squeeze(-1)
                if idx.numel() > 1:
                    edges = _prim_mst_edges(edge_c[b][idx][:, idx].detach().cpu().tolist())
                    if edges:
                        u_i = idx[torch.tensor([u for u, _ in edges], device=device, dtype=torch.long)]
                        v_i = idx[torch.tensor([v for _, v in edges], device=device, dtype=torch.long)]
                        gl = gl + edge_c[b, u_i, v_i].mean()
            grp_terms.append(gl)
        grp_loss = torch.stack(grp_terms) if grp_terms else torch.zeros_like(area_loss)

        per_b = w_ov * ov_area + w_depth * ov_depth + w_bnd * bnd_loss + w_area * area_loss + w_grp * grp_loss
        return per_b.sum()

    return _guidance


def select_repaint_free_mask(
    pos_xywh: np.ndarray,
    con_np: np.ndarray,
    b2b_np: np.ndarray,
    max_frac: float = 0.25,
    min_blocks: int = 4,
) -> np.ndarray:
    """Select up to `max_frac` movable blocks to partially re-noise & repaint (violations + 1-hop neighbors)."""
    from dit_flow.legalizer import _count_group_components

    pos = np.asarray(pos_xywh, dtype=np.float64)
    n = pos.shape[0]
    free_mask = np.zeros(n, dtype=bool)
    if n <= 2:
        return free_mask

    is_prep = (con_np[:n, 1] != 0) if con_np.shape[1] > 1 else np.zeros(n, dtype=bool)
    clust_col = con_np[:n, 3].astype(np.int64) if con_np.shape[1] > 3 else np.zeros(n, dtype=np.int64)
    bound_col = con_np[:n, 4].astype(np.int64) if con_np.shape[1] > 4 else np.zeros(n, dtype=np.int64)
    movable = np.flatnonzero(~is_prep)
    if movable.size <= 2:
        return free_mask

    x = pos[:, 0]
    y = pos[:, 1]
    w = pos[:, 2]
    h = pos[:, 3]
    x_min_bb = float(np.min(x))
    y_min_bb = float(np.min(y))
    x_max_bb = float(np.max(x + w))
    y_max_bb = float(np.max(y + h))

    seeds: List[int] = []
    eps = 1e-6
    for i in movable:
        c = int(bound_col[i])
        if c > 0 and (
            ((c & 1) and abs(x[i] - x_min_bb) >= eps)
            or ((c & 2) and abs(x[i] + w[i] - x_max_bb) >= eps)
            or ((c & 4) and abs(y[i] + h[i] - y_max_bb) >= eps)
            or ((c & 8) and abs(y[i] - y_min_bb) >= eps)
        ):
            seeds.append(int(i))

    max_c = int(np.max(clust_col)) if clust_col.size > 0 else 0
    for g in range(1, max_c + 1):
        g_idx = np.flatnonzero(clust_col == g)
        if g_idx.size > 1:
            comps = _count_group_components(x, y, w, h, g_idx)
            if len(comps) > 1:
                comps.sort(key=len, reverse=True)
                for comp in comps[1:]:
                    for u in comp:
                        if not is_prep[u]:
                            seeds.append(int(u))

    # Include non-boundary overhang blocks on outer edges if few blocks sit on that edge
    for on_e, bit in (
        (np.abs(x - x_min_bb) < 1e-5, 1),
        (np.abs(x + w - x_max_bb) < 1e-5, 2),
        (np.abs(y + h - y_max_bb) < 1e-5, 4),
        (np.abs(y - y_min_bb) < 1e-5, 8),
    ):
        e_idx = np.flatnonzero(on_e)
        if 0 < e_idx.size <= 2 and not np.any(is_prep[e_idx]):
            for u in e_idx:
                if (int(bound_col[u]) & bit) == 0:
                    seeds.append(int(u))

    uniq_seeds = list(dict.fromkeys(seeds))
    if len(uniq_seeds) < 2:
        return free_mask

    budget = min(int(movable.size), max(min_blocks, int(round(max_frac * float(movable.size)))))
    selected: List[int] = uniq_seeds[:budget]
    sel_set = set(selected)

    # Expand with highest-weight b2b neighbors and spatially closest movable neighbors up to budget
    if len(selected) < budget:
        b2b_nbr_scores: Dict[int, float] = {}
        if b2b_np.ndim == 2 and b2b_np.shape[0] > 0 and b2b_np.shape[1] >= 3:
            for row in b2b_np:
                u, v, wt = int(row[0]), int(row[1]), float(row[2])
                if u < 0 or v < 0 or u >= n or v >= n or wt <= 0:
                    continue
                if u in sel_set and v not in sel_set and not is_prep[v]:
                    b2b_nbr_scores[v] = b2b_nbr_scores.get(v, 0.0) + wt
                elif v in sel_set and u not in sel_set and not is_prep[u]:
                    b2b_nbr_scores[u] = b2b_nbr_scores.get(u, 0.0) + wt
        for cand_v, _ in sorted(b2b_nbr_scores.items(), key=lambda kv: -kv[1]):
            if len(selected) >= budget:
                break
            selected.append(cand_v)
            sel_set.add(cand_v)

    if len(selected) < budget:
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        seed_arr = np.asarray(uniq_seeds, dtype=np.int64)
        rem = np.array([m for m in movable if m not in sel_set], dtype=np.int64)
        if rem.size > 0:
            d = np.min(
                np.abs(cx[rem, None] - cx[seed_arr][None, :]) + np.abs(cy[rem, None] - cy[seed_arr][None, :]),
                axis=1,
            )
            for idx_r in rem[np.argsort(d)]:
                if len(selected) >= budget:
                    break
                selected.append(int(idx_r))
                sel_set.add(int(idx_r))

    free_mask[selected] = True
    return free_mask


def targeted_repaint_refine(
    model: nn.Module,
    base_item: Dict[str, Any],
    base_frame: Frame,
    best_pos_np: np.ndarray,
    area_np: np.ndarray,
    con_np: np.ndarray,
    b2b_np: np.ndarray,
    p2b_np: np.ndarray,
    pins_np: np.ndarray,
    tpos_np: Optional[np.ndarray],
    device: torch.device,
    seed: int,
    n_rollouts: int = 4,
    t_start: float = 0.50,
    num_steps: int = 8,
    cont_steps: int = 120,
    guidance_fn: Optional[Callable] = None,
    guidance_scale: float = 0.0,
    guidance_t_min: float = 0.55,
) -> List[List[Tuple[float, float, float, float]]]:
    """Partially re-noise & repaint problematic/neighbor blocks via Flow-Matching inpainting."""
    from dit_flow.data import collate_floorplan_batch
    from dit_flow.legalizer import continuous_wall_legalize_batch

    pos = np.asarray(best_pos_np, dtype=np.float64)
    n = pos.shape[0]
    free_mask_np = select_repaint_free_mask(pos, con_np, b2b_np)
    if int(free_mask_np.sum()) < 2:
        return []

    L_f = max(float(base_frame.L), 1e-6)
    cx_n = (pos[:, 0] + 0.5 * pos[:, 2] - base_frame.ox) / L_f
    cy_n = (pos[:, 1] + 0.5 * pos[:, 3] - base_frame.oy) / L_f
    lr_n = np.log(np.maximum(pos[:, 2], 1e-6) / np.maximum(pos[:, 3], 1e-6))
    x1_cur_np = np.stack([cx_n, cy_n, lr_n], axis=-1).astype(np.float32)

    batch_cpu = collate_floorplan_batch([base_item] * n_rollouts)
    batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_cpu.items()}

    x1_cur = torch.from_numpy(x1_cur_np).to(device=device, dtype=batch_dev["fixed_xy_norm"].dtype)
    x1_cur = x1_cur.unsqueeze(0).expand(n_rollouts, n, 3).clone()
    x1_cur = project_state(
        x1_cur,
        batch_dev["mask"],
        batch_dev["is_preplaced"],
        batch_dev["is_fixed_shape"],
        batch_dev["fixed_xy_norm"],
        batch_dev["fixed_log_r"],
        batch_dev["mib_free_id"],
    )

    known_mask = (~torch.from_numpy(free_mask_np).to(device=device)).unsqueeze(0).expand(n_rollouts, n)
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.no_grad():
        x0_r = sample_prior(batch_dev, generator=gen)
        x_init = (1.0 - t_start) * x0_r + t_start * x1_cur
        x1_rep = sample_ode(
            model,
            batch_dev,
            num_steps=num_steps,
            solver="heun",
            time_power=1.5,
            guidance_fn=guidance_fn if guidance_scale > 0.0 else None,
            guidance_scale=guidance_scale,
            guidance_t_min=guidance_t_min,
            t_start=t_start,
            x_init=x_init,
            x1_self_cond_init=x1_cur,
            inpaint_mask=known_mask,
            inpaint_x1=x1_cur,
            inpaint_x0=x0_r,
            generator=gen,
        )

    return continuous_wall_legalize_batch(
        x1_rep[:, :n, :],
        base_item,
        area_np,
        con_np,
        b2b_np,
        p2b_np,
        pins_np,
        target_pos_np=tpos_np,
        n_steps=cont_steps,
    )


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
