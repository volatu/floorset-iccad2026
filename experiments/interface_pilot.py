"""Pilot: is GT adjacency (shared edges) predictable from b2b connectivity weight?
Measures: base adjacency rate, b2b-pair adjacency rate, top-K% weight precision, per-sample AUC,
cluster-member pair adjacency rate, avg interfaces per block."""
import glob, random, math
import numpy as np
import torch
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

random.seed(0)
ROOT = REPO / "LiteTensorDataSubset" / "floorset_lite"
files = sorted(ROOT.glob("worker_*/*.th"))
random.shuffle(files)
files = files[:16]  # ~1792 layouts

tot_pairs = tot_adj = 0
b2b_pairs = b2b_adj = 0
top_pairs = top_adj = 0
clu_pairs = clu_adj = 0
deg_sum = 0
blocks_sum = 0
aucs = []

def adj_matrix(x, y, w, h, eps):
    n = len(x)
    x1, x2, y1, y2 = x, x + w, y, y + h
    ADJ = np.zeros((n, n), dtype=bool)
    for i in range(n):
        # vertical-edge sharing: |xi2 - xj1|<eps or |xj2 - xi1|<eps, y-overlap > eps
        xv = (np.abs(x2[i] - x1) < eps) | (np.abs(x2 - x1[i]) < eps)
        ov_y = np.minimum(y2[i], y2) - np.maximum(y1[i], y1)
        yh = (np.abs(y2[i] - y1) < eps) | (np.abs(y2 - y1[i]) < eps)
        ov_x = np.minimum(x2[i], x2) - np.maximum(x1[i], x1)
        ADJ[i] = (xv & (ov_y > eps)) | (yh & (ov_x > eps))
    np.fill_diagonal(ADJ, False)
    return ADJ

for f in files:
    C = torch.load(f, weights_only=False)
    for li in range(len(C[0])):
        area = C[0][li][:, 0].numpy()
        n = int((area > 0).sum())
        if n < 2:
            continue
        cons = C[0][li][:, 1:].numpy()
        fp = C[5][li].numpy()[:n]          # [w,h,x,y]
        w, h, x, y = fp[:, 0], fp[:, 1], fp[:, 2], fp[:, 3]
        span = max(x.max() + w.max() - x.min(), y.max() + h.max() - y.min())
        eps = 1e-3 * span
        A = adj_matrix(x, y, w, h, eps)
        iu = np.triu_indices(n, 1)
        adj_flat = A[iu]
        tot_pairs += len(adj_flat); tot_adj += int(adj_flat.sum())
        deg_sum += int(A.sum()); blocks_sum += n
        # b2b edges
        b2b = C[1][li].numpy()
        b2b = b2b[(b2b[:, 0] >= 0) & (b2b[:, 0] < n) & (b2b[:, 1] >= 0) & (b2b[:, 1] < n)]
        if len(b2b):
            i, j, wt = b2b[:, 0].astype(int), b2b[:, 1].astype(int), b2b[:, 2]
            am = A[i, j]
            b2b_pairs += len(b2b); b2b_adj += int(am.sum())
            thr = np.quantile(wt, 0.9)
            m = wt >= thr
            top_pairs += int(m.sum()); top_adj += int(am[m].sum())
            if am.any() and (~am).any():
                # rank AUC per sample
                order = np.argsort(wt)
                pos = np.arange(1, len(wt) + 1)[order]
                r_pos = np.zeros(len(wt)); r_pos[order] = pos
                npos = am.sum(); nneg = len(wt) - npos
                aucs.append(((r_pos[am].sum() - npos * (npos + 1) / 2) / (npos * nneg)))
        # cluster pairs
        cl = cons[:n, 3]
        for cid in np.unique(cl[cl > 0]):
            mem = np.where(cl == cid)[0]
            for a in range(len(mem)):
                for b in range(a + 1, len(mem)):
                    clu_pairs += 1; clu_adj += int(A[mem[a], mem[b]])

print(f"samples~{blocks_sum} blocks avg n={blocks_sum/len(open('/dev/null') and range(1)) if False else 0:.0f}")
print(f"avg interfaces per block: {2*tot_adj/blocks_sum:.2f}")
print(f"base adjacency rate (random pairs): {tot_adj/tot_pairs:.4f}")
print(f"b2b-connected pairs adjacency rate: {b2b_adj/max(b2b_pairs,1):.4f}  (n={b2b_pairs})")
print(f"top-10% weight b2b adjacency rate:  {top_adj/max(top_pairs,1):.4f}  (n={top_pairs})")
print(f"per-sample weight->adjacency AUC:   mean={np.mean(aucs):.4f}  median={np.median(aucs):.4f}  (samples={len(aucs)})")
print(f"same-cluster pair adjacency rate:   {clu_adj/max(clu_pairs,1):.4f}  (n={clu_pairs})")
