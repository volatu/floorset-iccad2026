"""Differentiable physics losses aligned with ICCAD 2026 FloorSet objectives."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prim_mst_edges(weight_matrix: List[List[float]]) -> List[Tuple[int, int]]:
    """Exact Prim's MST on a dense k x k symmetric non-negative weight matrix."""
    k = len(weight_matrix)
    if k <= 1:
        return []
    in_tree = [False] * k
    min_w = [float("inf")] * k
    parent = [-1] * k
    min_w[0] = 0.0
    edges: List[Tuple[int, int]] = []

    for _ in range(k):
        u = -1
        best = float("inf")
        for i in range(k):
            if not in_tree[i] and min_w[i] < best:
                best = min_w[i]
                u = i
        if u < 0:
            break
        in_tree[u] = True
        if parent[u] >= 0:
            edges.append((parent[u], u))
        row = weight_matrix[u]
        for v in range(k):
            if not in_tree[v] and row[v] < min_w[v]:
                min_w[v] = row[v]
                parent[v] = u
    return edges


class DifferentiablePhysicsLoss(nn.Module):
    """Computes differentiable HPWL, bbox area, overlap, boundary, and MST grouping losses."""

    def __init__(
        self,
        w_hpwl: float = 1.0,
        w_area: float = 1.0,
        w_overlap: float = 5.0,
        w_boundary: float = 1.0,
        w_grouping: float = 2.0,
        area_tau: float = 0.02,
        boundary_beta: float = 0.05,
        edge_eps: float = 1e-3,
        linear_boundary: bool = True,
    ):
        super().__init__()
        self.w_hpwl = w_hpwl
        self.w_area = w_area
        self.w_overlap = w_overlap
        self.w_boundary = w_boundary
        self.w_grouping = w_grouping
        self.area_tau = area_tau
        self.boundary_beta = boundary_beta
        self.edge_eps = edge_eps
        self.linear_boundary = bool(linear_boundary)

    def forward(
        self,
        boxes_norm: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            boxes_norm: Tensor[B, N, 4] = [cx_norm, cy_norm, w_norm, h_norm]
            batch: Collated batch dict from collate_floorplan_batch
        """
        mask = batch["mask"].bool()
        B, N, _ = boxes_norm.shape
        dtype = boxes_norm.dtype
        device = boxes_norm.device

        cx = boxes_norm[..., 0]
        cy = boxes_norm[..., 1]
        w = boxes_norm[..., 2]
        h = boxes_norm[..., 3]

        # 1. Exact differentiable HPWL (b2b + p2b)
        dx_abs = (cx.unsqueeze(2) - cx.unsqueeze(1)).abs()
        dy_abs = (cy.unsqueeze(2) - cy.unsqueeze(1)).abs()
        b2b_hpwl = 0.5 * (batch["b2b_w_mat"] * (dx_abs + dy_abs)).sum(dim=(1, 2))

        p2b_idx = batch["p2b_block_idx"].long()
        p2b_mask = batch["p2b_mask"].to(dtype=dtype)
        bx_p = torch.gather(cx, 1, p2b_idx)
        by_p = torch.gather(cy, 1, p2b_idx)
        px = batch["p2b_pin_xy_norm"][..., 0]
        py = batch["p2b_pin_xy_norm"][..., 1]
        p2b_hpwl = (
            batch["p2b_weight"] * p2b_mask * ((bx_p - px).abs() + (by_p - py).abs())
        ).sum(dim=1)

        hpwl_total = b2b_hpwl + p2b_hpwl
        hpwl_scale = batch["hpwl_baseline_norm"].detach().clamp_min(1e-4)
        hpwl_loss = (hpwl_total / hpwl_scale).mean()

        # 2. Smooth logsumexp + straight-through exact bounding box area
        x_l = cx - 0.5 * w
        x_r = cx + 0.5 * w
        y_b = cy - 0.5 * h
        y_t = cy + 0.5 * h

        x_l_m = x_l.masked_fill(~mask, 1e4)
        y_b_m = y_b.masked_fill(~mask, 1e4)
        x_r_m = x_r.masked_fill(~mask, -1e4)
        y_t_m = y_t.masked_fill(~mask, -1e4)

        tau = self.area_tau
        soft_xmin = -tau * torch.logsumexp(-x_l_m / tau, dim=1)
        soft_ymin = -tau * torch.logsumexp(-y_b_m / tau, dim=1)
        soft_xmax = tau * torch.logsumexp(x_r_m / tau, dim=1)
        soft_ymax = tau * torch.logsumexp(y_t_m / tau, dim=1)
        soft_area = (soft_xmax - soft_xmin).clamp_min(0.0) * (
            soft_ymax - soft_ymin
        ).clamp_min(0.0)

        exact_xmin = x_l_m.min(dim=1).values
        exact_ymin = y_b_m.min(dim=1).values
        exact_xmax = x_r_m.max(dim=1).values
        exact_ymax = y_t_m.max(dim=1).values
        exact_area = (exact_xmax - exact_xmin).clamp_min(0.0) * (
            exact_ymax - exact_ymin
        ).clamp_min(0.0)

        st_area = exact_area.detach() + (soft_area - soft_area.detach())
        area_scale = batch["area_baseline_norm"].detach().clamp_min(1e-4)
        area_loss = (st_area / area_scale).mean()

        # 3. Pairwise overlap penalty (exact 0 when disjoint)
        eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
        pair_offdiag = (mask.unsqueeze(2) & mask.unsqueeze(1)) & (~eye)
        pair_f = pair_offdiag.to(dtype=dtype)

        hw_sum = 0.5 * (w.unsqueeze(2) + w.unsqueeze(1))
        hh_sum = 0.5 * (h.unsqueeze(2) + h.unsqueeze(1))
        sep_x = (cx.unsqueeze(2) - cx.unsqueeze(1)).abs() - hw_sum
        sep_y = (cy.unsqueeze(2) - cy.unsqueeze(1)).abs() - hh_sum

        ov_x = torch.relu(-sep_x)
        ov_y = torch.relu(-sep_y)
        ov_area = 0.5 * (ov_x * ov_y * pair_f).sum(dim=(1, 2))
        tot_eff_area = (batch["eff_area_norm"] * mask.to(dtype=dtype)).sum(dim=1).clamp_min(1e-4)
        overlap_loss = (ov_area / tot_eff_area).mean()

        # 4. Boundary loss (bitmask 1:L, 2:R, 4:T, 8:B)
        bcode = batch["boundary_code"].long()
        has_b = (bcode > 0) & mask
        d_L = (x_l - exact_xmin.unsqueeze(1)).clamp_min(0.0)
        d_R = (exact_xmax.unsqueeze(1) - x_r).clamp_min(0.0)
        d_T = (exact_ymax.unsqueeze(1) - y_t).clamp_min(0.0)
        d_B = (y_b - exact_ymin.unsqueeze(1)).clamp_min(0.0)

        m_L = ((bcode & 1) != 0) & mask
        m_R = ((bcode & 2) != 0) & mask
        m_T = ((bcode & 4) != 0) & mask
        m_B = ((bcode & 8) != 0) & mask

        if self.linear_boundary:
            b_err = (
                d_L * m_L.to(dtype=dtype)
                + d_R * m_R.to(dtype=dtype)
                + d_T * m_T.to(dtype=dtype)
                + d_B * m_B.to(dtype=dtype)
            )
        else:
            zeros_bn = torch.zeros_like(d_L)
            b_err = (
                F.smooth_l1_loss(d_L, zeros_bn, beta=self.boundary_beta, reduction="none") * m_L.to(dtype=dtype)
                + F.smooth_l1_loss(d_R, zeros_bn, beta=self.boundary_beta, reduction="none") * m_R.to(dtype=dtype)
                + F.smooth_l1_loss(d_T, zeros_bn, beta=self.boundary_beta, reduction="none") * m_T.to(dtype=dtype)
                + F.smooth_l1_loss(d_B, zeros_bn, beta=self.boundary_beta, reduction="none") * m_B.to(dtype=dtype)
            )
        n_b_per_sample = has_b.sum(dim=1)
        has_any_b = (n_b_per_sample > 0).to(dtype=dtype)
        b_sample = b_err.sum(dim=1) / n_b_per_sample.clamp_min(1).to(dtype=dtype)
        boundary_loss = (b_sample * has_any_b).sum() / has_any_b.sum().clamp_min(1.0)

        # 5. Grouping loss via exact Prim's MST on positive-edge-sharing gap cost
        # A pair (i, j) shares a positive vertical edge when gap_x == 0 and ov_y >= eps_edge
        # (equivalently sep_y <= -eps_edge), or a positive horizontal edge when gap_y == 0
        # and sep_x <= -eps_edge. Corner-only touch (sep_x == 0, sep_y == 0) yields eps_edge^2 > 0.
        gap_x = torch.relu(sep_x)
        gap_y = torch.relu(sep_y)
        min_side = torch.minimum(
            torch.minimum(w.unsqueeze(2), w.unsqueeze(1)),
            torch.minimum(h.unsqueeze(2), h.unsqueeze(1)),
        )
        edge_eps = torch.minimum(
            torch.full_like(min_side, self.edge_eps),
            (0.1 * min_side).clamp_min(1e-6),
        )
        vert_cost = gap_x.square() + torch.relu(sep_y + edge_eps).square()
        horiz_cost = gap_y.square() + torch.relu(sep_x + edge_eps).square()
        edge_cost = torch.minimum(vert_cost, horiz_cost)

        # Tie-breaker on detached weights to strictly prefer positive-edge pairs over corner-only
        corner_tie = 1e-4 * (
            torch.relu(sep_x + edge_eps).detach() + torch.relu(sep_y + edge_eps).detach()
        )
        mst_select_cost = (edge_cost.detach() + corner_tie) * pair_f

        cluster_id = batch["cluster_id"].long()
        group_terms = []
        n_group_samples = 0
        for b in range(B):
            cid_b = cluster_id[b]
            max_c = int(cid_b.max().item()) if cid_b.numel() > 0 else 0
            if max_c < 1:
                continue
            sample_terms = []
            for g in range(1, max_c + 1):
                idx = torch.nonzero((cid_b == g) & mask[b], as_tuple=False).squeeze(-1)
                k = int(idx.numel())
                if k <= 1:
                    continue
                sub_w = mst_select_cost[b][idx][:, idx].cpu().tolist()
                mst_edges = _prim_mst_edges(sub_w)
                if mst_edges:
                    u_idx = torch.tensor([idx[u] for u, _ in mst_edges], device=device, dtype=torch.long)
                    v_idx = torch.tensor([idx[v] for _, v in mst_edges], device=device, dtype=torch.long)
                    sample_terms.append(edge_cost[b, u_idx, v_idx].sum())
            if sample_terms:
                n_group_samples += 1
                group_terms.append(torch.stack(sample_terms).sum())

        if group_terms:
            grouping_loss = torch.stack(group_terms).sum() / float(n_group_samples)
        else:
            grouping_loss = boxes_norm.sum() * 0.0

        total_loss = (
            self.w_hpwl * hpwl_loss
            + self.w_area * area_loss
            + self.w_overlap * overlap_loss
            + self.w_boundary * boundary_loss
            + self.w_grouping * grouping_loss
        )

        components = {
            "physics_loss": float(total_loss.detach().item()),
            "hpwl_loss": float(hpwl_loss.detach().item()),
            "area_loss": float(area_loss.detach().item()),
            "overlap_loss": float(overlap_loss.detach().item()),
            "boundary_loss": float(boundary_loss.detach().item()),
            "grouping_loss": float(grouping_loss.detach().item()),
        }
        return total_loss, components
