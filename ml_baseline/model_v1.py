# =============================================================================
# frozen reference / 冻结参照 —— 请勿在本文件上继续开发
# 本文件 = model.py 在「向量化 build_features」之前的原始实现（代码部分逐字节相同，
# 只在文件头部加了这段注释）。用途：前后基准对照与回退：
#     cp ml_baseline/model_v1.py ml_baseline/model.py
# 后续模型改动请写在 model.py。
# =============================================================================
#!/usr/bin/env python3
"""
ICCAD 2026 FloorSet - vanilla ML baseline: hand-rolled 2-layer graph conv.

No PyG / torch-geometric.  Message passing is a single normalized-adjacency
matmul per layer (A_norm @ H @ W).  Small and CPU friendly.

Feature vector per block (FEATURE_DIM = 12):
    0        log(area_target), per-sample mean-centered over valid blocks (/3)
    1        fixed flag
    2        preplaced flag
    3        MIB   (constraint[:,2] > 0)
    4        cluster(constraint[:,3] > 0)
    5..8     boundary bitmask bits [left(1), right(2), top(4), bottom(8)]
    9        log1p(b2b degree) / 3
    10,11    p2b weighted pin-attraction centroid, pins normalized per-sample
             to their own bbox; (0.5, 0.5) when a block has no pins.

Heads:
    center  : sigmoid -> normalized (x_hat, y_hat) in [0,1]
    aspect  : raw    -> log(w/h)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_DIM = 12
HIDDEN = 128


def _edge_valid(edge: torch.Tensor, n: int) -> torch.Tensor:
    """Valid if both endpoints are non-negative and inside [0, n)."""
    return ((edge[..., 0] >= 0) & (edge[..., 1] >= 0)
            & (edge[..., 0] < n) & (edge[..., 1] < n))


@torch.no_grad()
def build_features(area, constraints, b2b, p2b, pins, mask):
    """Build node features and normalized adjacency for a padded batch.

    Args:
        area:        [B, N]     area targets (-1 / 0 for padded)
        constraints: [B, N, 5]  (fixed, preplaced, mib, cluster, boundary)
        b2b:         [B, E, 3]  (i, j, weight); -1 padded
        p2b:         [B, P, 3]  (pin, block, weight); -1 padded
        pins:        [B, M, 2]  pin coords; -1 padded
        mask:        [B, N]     bool, True for real blocks
    Returns:
        x [B, N, FEATURE_DIM], adj [B, N, N], mask
    """
    B, N = area.shape
    dev = area.device
    maskf = mask.float()

    # ---- log area (per-sample mean-centered over valid blocks) ----
    loga = torch.log(area.clamp_min(1e-6)) * maskf
    mean = loga.sum(1, keepdim=True) / maskf.sum(1, keepdim=True).clamp_min(1.0)
    loga = ((loga - mean) / 3.0) * maskf
    loga = loga.unsqueeze(-1)

    # ---- constraint flags ----
    c = constraints
    fixed = (c[..., 0] != 0).float() * maskf
    prep = (c[..., 1] != 0).float() * maskf
    mib = (c[..., 2] > 0).float() * maskf
    clus = (c[..., 3] > 0).float() * maskf
    code = c[..., 4].long()
    bl = torch.stack([(code & 1) > 0, (code & 2) > 0,
                      (code & 4) > 0, (code & 8) > 0], dim=-1).float()
    bl = bl * maskf.unsqueeze(-1)

    # ---- b2b adjacency + degree ----
    adj = torch.zeros(B, N, N, device=dev)
    ev = _edge_valid(b2b, N)
    bi = b2b[..., 0].long().clamp(0, N - 1)
    bj = b2b[..., 1].long().clamp(0, N - 1)
    for b in range(B):
        e = ev[b]
        if e.any():
            ii = bi[b][e]
            jj = bj[b][e]
            adj[b, ii, jj] = 1.0
            adj[b, jj, ii] = 1.0
    deg = adj.sum(-1)
    logdeg = (torch.log1p(deg) / 3.0).unsqueeze(-1) * maskf.unsqueeze(-1)

    # ---- p2b weighted pin-attraction centroid ----
    M = pins.shape[1]
    pv = _edge_valid(p2b, N) & (p2b[..., 0] < M)
    pin_i = p2b[..., 0].long().clamp(0, M - 1)
    blk_i = p2b[..., 1].long().clamp(0, N - 1)
    pw = p2b[..., 2]

    valid_pin = (pins[..., 0] >= 0)
    big = torch.full_like(pins, 1e9)
    pmin = torch.where(valid_pin.unsqueeze(-1), pins, big).amin(1)
    pmax = torch.where(valid_pin.unsqueeze(-1), pins, -big).amax(1)
    span = (pmax - pmin).clamp_min(1.0)
    normed = (pins - pmin[:, None, :]) / span[:, None, :]
    normed = torch.where(valid_pin.unsqueeze(-1), normed, torch.zeros_like(normed))
    pc = torch.gather(normed, 1, pin_i.unsqueeze(-1).expand(-1, -1, 2))

    wsum = torch.zeros(B, N, device=dev)
    wpos = torch.zeros(B, N, 2, device=dev)
    for b in range(B):
        e = pv[b]
        if e.any():
            wsum[b].index_add_(0, blk_i[b][e], pw[b][e])
            wpos[b].index_add_(0, blk_i[b][e],
                               pc[b][e] * pw[b][e].unsqueeze(-1))
    cent = wpos / wsum.clamp_min(1e-6).unsqueeze(-1)
    cent = torch.where((wsum < 1e-6).unsqueeze(-1),
                       torch.full_like(cent, 0.5), cent)
    cent = cent * maskf.unsqueeze(-1)

    x = torch.cat([loga, fixed.unsqueeze(-1), prep.unsqueeze(-1),
                   mib.unsqueeze(-1), clus.unsqueeze(-1), bl,
                   logdeg, cent], dim=-1)
    x = x * maskf.unsqueeze(-1)
    assert x.shape[-1] == FEATURE_DIM, x.shape

    # ---- normalized adjacency: D^-1/2 (A + I) D^-1/2, masked ----
    A = adj + torch.eye(N, device=dev).unsqueeze(0)
    d = A.sum(-1).clamp_min(1e-6).pow(-0.5)
    adjn = A * d.unsqueeze(-1) * d.unsqueeze(-2)
    adjn = adjn * maskf.unsqueeze(-1) * maskf.unsqueeze(-2)
    return x, adjn, mask


class FloorplanGNN(nn.Module):
    """Two-layer graph conv with center + aspect heads."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden: int = HIDDEN):
        super().__init__()
        self.gc1 = nn.Linear(in_dim, hidden)
        self.gc2 = nn.Linear(hidden, hidden)
        # raw-feature skip into the heads mitigates GCN over-smoothing
        self.center_head = nn.Linear(hidden + in_dim, 2)
        self.aspect_head = nn.Linear(hidden + in_dim, 1)

    def forward(self, x, adj, mask):
        """
        Returns:
            center [B, N, 2] in [0,1]
            logr   [B, N]    log(w/h), 0 on padded
            h      [B, N, hidden]
        """
        h = F.relu(self.gc1(torch.bmm(adj, x)))
        h = F.relu(self.gc2(torch.bmm(adj, h)))
        maskf = mask.float().unsqueeze(-1)
        h = h * maskf
        head_in = torch.cat([h, x], dim=-1)
        center = torch.sigmoid(self.center_head(head_in)) * maskf
        logr = self.aspect_head(head_in).squeeze(-1) * mask.float()
        return center, logr, h


if __name__ == "__main__":
    # tiny smoke test
    B, N, E, P, Mp = 2, 5, 4, 6, 3
    area = torch.ones(B, N) * 100.0
    con = torch.zeros(B, N, 5)
    b2b = torch.randint(0, N, (B, E, 3)).float()
    p2b = torch.randint(0, min(N, Mp), (B, P, 3)).float()
    pins = torch.rand(B, Mp, 2) * 100
    mask = torch.ones(B, N, dtype=torch.bool)
    x, adj, m = build_features(area, con, b2b, p2b, pins, mask)
    net = FloorplanGNN()
    ctr, lr, h = net(x, adj, m)
    print("x", tuple(x.shape), "adj", tuple(adj.shape),
          "center", tuple(ctr.shape), "logr", tuple(lr.shape))
