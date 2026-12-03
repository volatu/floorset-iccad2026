"""Pair-Biased Diffusion Transformer (DiT) for FloorSet Flow Matching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dit_flow.data import GLOBAL_COND_DIM, NODE_STATIC_DIM, PAIR_STATIC_DIM
from dit_flow.geometry import LOG_R_MAX, project_state, state_to_norm_boxes

NODE_DYN_SINGLE_DIM = 15
PAIR_DYN_SINGLE_DIM = 12


@dataclass
class DiTConfig:
    """Configuration for PairBiasedDiT."""

    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_pair: int = 32
    dropout: float = 0.0
    use_self_cond: bool = True
    node_static_dim: int = NODE_STATIC_DIM
    pair_static_dim: int = PAIR_STATIC_DIM
    global_cond_dim: int = GLOBAL_COND_DIM
    mlp_ratio: float = 4.0

    @classmethod
    def small(cls, **overrides) -> "DiTConfig":
        kwargs = dict(d_model=128, n_heads=4, n_layers=4, d_pair=32)
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def base(cls, **overrides) -> "DiTConfig":
        kwargs = dict(d_model=256, n_heads=8, n_layers=8, d_pair=48)
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def large(cls, **overrides) -> "DiTConfig":
        kwargs = dict(d_model=384, n_heads=8, n_layers=12, d_pair=64)
        kwargs.update(overrides)
        return cls(**kwargs)


def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def _sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for scalar time t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half, 1)
    )
    args = t.float().unsqueeze(-1) * (2.0 * math.pi * freqs.unsqueeze(0))
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype=t.dtype)


class RMSNorm(nn.Module):
    """RMSNorm used for QK-Norm."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        raw_hidden = int(2.0 * d_model * mlp_ratio / 3.0)
        hidden = max(16, ((raw_hidden + 15) // 16) * 16)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_out = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


def _compute_dynamic_geometry(
    x_state: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    pair_mask_offdiag: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute dynamic node [B, N, 15] and pair [B, N, N, 12] features from a state."""
    eff_area_norm = batch["eff_area_norm"]
    is_fixed_shape = batch["is_fixed_shape"]
    fixed_wh_norm = batch["fixed_wh_norm"]

    safe_state = torch.stack(
        [
            x_state[..., 0].clamp(-20.0, 20.0),
            x_state[..., 1].clamp(-20.0, 20.0),
            x_state[..., 2].clamp(-LOG_R_MAX, LOG_R_MAX),
        ],
        dim=-1,
    )
    boxes = state_to_norm_boxes(
        safe_state, eff_area_norm, is_fixed_shape, fixed_wh_norm, mask
    )
    cx = boxes[..., 0]
    cy = boxes[..., 1]
    w = boxes[..., 2]
    h = boxes[..., 3]
    log_r = torch.where(
        is_fixed_shape.bool(),
        batch["fixed_log_r"],
        safe_state[..., 2],
    )
    log_r = torch.where(mask, log_r, torch.zeros_like(log_r))

    # Pairwise geometry [B, N, N]
    dx = (cx.unsqueeze(1) - cx.unsqueeze(2)).clamp(-20.0, 20.0)  # cx_j - cx_i
    dy = (cy.unsqueeze(1) - cy.unsqueeze(2)).clamp(-20.0, 20.0)  # cy_j - cy_i
    dist = torch.sqrt(dx.square() + dy.square() + 1e-8).clamp_max(28.0)

    hw_sum = 0.5 * (w.unsqueeze(2) + w.unsqueeze(1))
    hh_sum = 0.5 * (h.unsqueeze(2) + h.unsqueeze(1))

    sep_x = dx.abs() - hw_sum
    sep_y = dy.abs() - hh_sum

    gap_x = torch.relu(sep_x).clamp_max(20.0)
    gap_y = torch.relu(sep_y).clamp_max(20.0)
    ov_x = torch.relu(-sep_x).clamp_max(20.0)
    ov_y = torch.relu(-sep_y).clamp_max(20.0)

    raw_ov_area = ov_x * ov_y
    ov_area = torch.log1p(10.0 * raw_ov_area)
    is_ov = ((ov_x > 1e-6) & (ov_y > 1e-6)).to(dtype=boxes.dtype)

    h_avg = 0.5 * (h.unsqueeze(2) + h.unsqueeze(1)).clamp_min(1e-4)
    w_avg = 0.5 * (w.unsqueeze(2) + w.unsqueeze(1)).clamp_min(1e-4)
    x_abut = torch.exp(-15.0 * (gap_x + ov_x)) * (ov_y / h_avg).clamp(0.0, 1.0)
    y_abut = torch.exp(-15.0 * (gap_y + ov_y)) * (ov_x / w_avg).clamp(0.0, 1.0)
    abut_score = torch.maximum(x_abut, y_abut)

    # Repulsion direction for node i away from node j along minimum penetration axis
    push_x = torch.where(dx >= 0.0, -ov_x, ov_x)
    push_y = torch.where(dy >= 0.0, -ov_y, ov_y)
    min_x = (ov_x <= ov_y).to(dtype=boxes.dtype)
    repulse_x = is_ov * min_x * push_x
    repulse_y = is_ov * (1.0 - min_x) * push_y

    pair_dyn = torch.stack(
        [
            dx,
            dy,
            dist,
            gap_x,
            gap_y,
            ov_x,
            ov_y,
            ov_area,
            is_ov,
            abut_score,
            repulse_x,
            repulse_y,
        ],
        dim=-1,
    )
    pair_mask_f = pair_mask_offdiag.unsqueeze(-1).to(dtype=boxes.dtype)
    pair_dyn = pair_dyn * pair_mask_f

    # Node features [B, N, 15]
    pin_box = batch["pin_box_norm"]  # [B, 4] = [xL, xR, yB, yT]
    x_l = cx - 0.5 * w
    x_r = cx + 0.5 * w
    y_b = cy - 0.5 * h
    y_t = cy + 0.5 * h
    d_xL = (x_l - pin_box[:, 0:1]).clamp(-20.0, 20.0)
    d_xR = (pin_box[:, 1:2] - x_r).clamp(-20.0, 20.0)
    d_yB = (y_b - pin_box[:, 2:3]).clamp(-20.0, 20.0)
    d_yT = (pin_box[:, 3:4] - y_t).clamp(-20.0, 20.0)

    # Exact dynamic p2b HPWL subgradient wrt (cx, cy)
    B, N = cx.shape
    p2b_idx = batch["p2b_block_idx"].long()
    p2b_w = batch["p2b_weight"] * batch["p2b_mask"].to(dtype=boxes.dtype)
    p2b_pin = batch["p2b_pin_xy_norm"]
    bx_p = torch.gather(cx, 1, p2b_idx)
    by_p = torch.gather(cy, 1, p2b_idx)
    gx_p2b = torch.zeros((B, N), device=boxes.device, dtype=boxes.dtype)
    gy_p2b = torch.zeros((B, N), device=boxes.device, dtype=boxes.dtype)
    gx_p2b.scatter_add_(1, p2b_idx, p2b_w * torch.sign(bx_p - p2b_pin[..., 0]))
    gy_p2b.scatter_add_(1, p2b_idx, p2b_w * torch.sign(by_p - p2b_pin[..., 1]))

    # Exact dynamic b2b HPWL subgradient wrt (cx, cy): sum_j w_ij * sign(cx_i - cx_j)
    # Note dx = cx_j - cx_i, so cx_i - cx_j = -dx
    b2b_w = batch["b2b_w_mat"]
    gx_b2b = (b2b_w * torch.sign(-dx)).sum(dim=2)
    gy_b2b = (b2b_w * torch.sign(-dy)).sum(dim=2)

    # Per-block total overlap area
    tot_ov = (raw_ov_area * pair_mask_offdiag.to(dtype=boxes.dtype)).sum(dim=2)
    rel_ov = tot_ov / eff_area_norm.clamp_min(1e-4)

    node_dyn = torch.stack(
        [
            cx,
            cy,
            log_r,
            w,
            h,
            d_xL,
            d_xR,
            d_yB,
            d_yT,
            _signed_log1p(gx_p2b),
            _signed_log1p(gy_p2b),
            _signed_log1p(gx_b2b),
            _signed_log1p(gy_b2b),
            torch.log1p(tot_ov),
            torch.log1p(rel_ov),
        ],
        dim=-1,
    )
    node_dyn = node_dyn * mask.unsqueeze(-1).to(dtype=boxes.dtype)
    return node_dyn, pair_dyn


class PairBiasedDiTBlock(nn.Module):
    """Transformer block with AdaLN-Zero, QK-Norm, Pair Attention Bias, Pair Value Aggregation, and SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_pair: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_pv = max(4, d_pair // n_heads)

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.pair_norm = nn.LayerNorm(d_pair, eps=1e-6)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

        self.pair_to_bias = nn.Linear(d_pair, n_heads, bias=False)
        self.pair_to_val = nn.Linear(d_pair, n_heads * self.d_pv, bias=False)
        self.pv_to_node = nn.Linear(n_heads * self.d_pv, d_model, bias=False)

        self.attn_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.out_proj = nn.Linear(d_model, d_model)
        self.mlp = SwiGLU(d_model, mlp_ratio=mlp_ratio, dropout=dropout)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        pair_feat: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(cond).chunk(6, dim=-1)
        )

        # Self-attention with pair bias & pair value aggregation
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, N, Dh]
        k = self.k_norm(k).transpose(1, 2)  # [B, H, N, Dh]
        v = v.transpose(1, 2)  # [B, H, N, Dh]

        p_norm = self.pair_norm(pair_feat)
        pair_bias = self.pair_to_bias(p_norm).permute(0, 3, 1, 2)  # [B, H, N, N]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head) + pair_bias

        key_mask = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
        logits = logits.masked_fill(~key_mask, torch.finfo(logits.dtype).min)
        attn = F.softmax(logits, dim=-1)
        attn = attn * mask.unsqueeze(1).unsqueeze(3).to(dtype=attn.dtype)
        attn = self.attn_drop(attn)

        out_node = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.d_model)

        pair_v = self.pair_to_val(p_norm).view(B, N, N, self.n_heads, self.d_pv)
        out_pair = torch.einsum("bhij,bijhd->bihd", attn, pair_v).reshape(
            B, N, self.n_heads * self.d_pv
        )
        attn_out = self.out_proj(out_node + self.pv_to_node(out_pair))

        x = x + gate_msa.unsqueeze(1) * attn_out

        # SwiGLU FFN
        h_mlp = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h_mlp)

        return x * mask.unsqueeze(-1).to(dtype=x.dtype)


class PairBiasedDiT(nn.Module):
    """Pair-Biased Diffusion Transformer predicting clean state x1_hat from (x_t, t, batch)."""

    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        d_model = config.d_model
        d_pair = config.d_pair

        node_dyn_dim = (
            NODE_DYN_SINGLE_DIM * 2 + 1 if config.use_self_cond else NODE_DYN_SINGLE_DIM
        )
        pair_dyn_dim = (
            PAIR_DYN_SINGLE_DIM * 2 if config.use_self_cond else PAIR_DYN_SINGLE_DIM
        )

        self.node_in = nn.Sequential(
            nn.Linear(config.node_static_dim + node_dyn_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.pair_in = nn.Sequential(
            nn.Linear(config.pair_static_dim + pair_dyn_dim, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, d_pair),
        )

        self.t_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.g_embed = nn.Sequential(
            nn.Linear(config.global_cond_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [
                PairBiasedDiTBlock(
                    d_model=d_model,
                    n_heads=config.n_heads,
                    d_pair=d_pair,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

        self.output_proj = nn.Linear(d_model, 3)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        x1_self_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = batch["mask"].bool()
        B, N, _ = x_t.shape
        eye = torch.eye(N, device=x_t.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1)
        pair_mask_offdiag = pair_mask & (~eye)

        node_dyn_t, pair_dyn_t = _compute_dynamic_geometry(
            x_t, batch, mask, pair_mask_offdiag
        )

        if self.config.use_self_cond:
            if x1_self_cond is not None:
                node_dyn_sc, pair_dyn_sc = _compute_dynamic_geometry(
                    x1_self_cond, batch, mask, pair_mask_offdiag
                )
                has_sc = torch.ones(
                    (B, N, 1), device=x_t.device, dtype=node_dyn_t.dtype
                )
            else:
                node_dyn_sc = torch.zeros_like(node_dyn_t)
                pair_dyn_sc = torch.zeros_like(pair_dyn_t)
                has_sc = torch.zeros(
                    (B, N, 1), device=x_t.device, dtype=node_dyn_t.dtype
                )
            has_sc = has_sc * mask.unsqueeze(-1).to(dtype=node_dyn_t.dtype)
            node_cat = torch.cat(
                [batch["node_static"], node_dyn_t, node_dyn_sc, has_sc], dim=-1
            )
            pair_cat = torch.cat([batch["pair_static"], pair_dyn_t, pair_dyn_sc], dim=-1)
        else:
            node_cat = torch.cat([batch["node_static"], node_dyn_t], dim=-1)
            pair_cat = torch.cat([batch["pair_static"], pair_dyn_t], dim=-1)

        x = self.node_in(node_cat) * mask.unsqueeze(-1).to(dtype=x_t.dtype)
        pair_feat = self.pair_in(pair_cat) * pair_mask.unsqueeze(-1).to(dtype=x_t.dtype)

        cond = self.t_embed(_sinusoidal_embedding(t, self.config.d_model)) + self.g_embed(
            batch["global_cond"]
        )

        for block in self.blocks:
            x = block(x, pair_feat, cond, mask)

        shift_f, scale_f = self.final_adaLN(cond).chunk(2, dim=-1)
        h_final = self.final_norm(x) * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)
        delta = self.output_proj(h_final) * mask.unsqueeze(-1).to(dtype=x_t.dtype)

        x1_raw = x_t + delta
        return project_state(
            x1_raw,
            mask,
            batch["is_preplaced"],
            batch["is_fixed_shape"],
            batch["fixed_xy_norm"],
            batch["fixed_log_r"],
            batch["mib_free_id"],
        )
