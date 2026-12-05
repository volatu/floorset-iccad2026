#!/usr/bin/env python3
"""
Imitation-learning trainer for the ICCAD 2026 FloorSet ML baseline.

Loads a local subset of the FloorSet-Lite training shards (the same
`floorset_lite/worker_*/layouts*.th` layout used by the official
`liteLoader.py` / `lite_dataset.py`) WITHOUT auto-downloading anything.

Ground-truth target per block (from fp_sol, order [w, h, x, y]):
    center = block centre normalized to the GT layout bbox  -> [0,1]^2
    logr   = log(w / h)

Two phases:
    (a) overfit sanity on <=100 samples -- if this cannot drive the loss
        near zero the pipeline is broken and we stop.
    (b) real training on the subset for a wall-clock budget, saving the
        best-validation checkpoint to ml_baseline/model.pt.

Run (from repo root):  .venv/bin/python ml_baseline/train.py
"""
import argparse
import glob
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from model import FloorplanGNN, build_features  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "LiteTensorDataSubset" / "floorset_lite"
DEFAULT_OUT = HERE / "model.pt"


def make_targets(fp_sol):
    """fp_sol [n,4] = (w,h,x,y) -> normalized center [n,2], logr [n]."""
    w, h, x, y = fp_sol[:, 0], fp_sol[:, 1], fp_sol[:, 2], fp_sol[:, 3]
    cx, cy = x + w / 2, y + h / 2
    xmin, ymin = x.min(), y.min()
    xmax, ymax = (x + w).max(), (y + h).max()
    xr = (xmax - xmin).clamp_min(1e-6)
    yr = (ymax - ymin).clamp_min(1e-6)
    center = torch.stack([(cx - xmin) / xr, (cy - ymin) / yr], dim=-1)
    logr = torch.log((w / h).clamp_min(1e-6))
    return center, logr


class SampleDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def load_subset(root, max_samples, seed=0):
    root = str(root)
    files = sorted(glob.glob(os.path.join(root, "worker_*", "layouts*.th")))
    if not files:
        raise FileNotFoundError(
            f"No shards under {root}. Expected worker_*/layouts*.th")
    layouts_per_file = 112
    n_files = min(len(files), max(1, math.ceil(max_samples / layouts_per_file)))
    if n_files < len(files):
        idxs = torch.linspace(0, len(files) - 1, n_files).round().long().tolist()
        files = [files[i] for i in idxs]

    rng = random.Random(seed)
    samples = []
    for fp in files:
        obj = torch.load(fp)
        area_con, b2b, p2b, pins, fp_sol = obj[0], obj[1], obj[2], obj[3], obj[5]
        n_layouts = area_con.shape[0]
        order = list(range(n_layouts))
        rng.shuffle(order)
        for k in order:
            if len(samples) >= max_samples:
                break
            area = area_con[k, :, 0].float().clone()
            con = area_con[k, :, 1:].float().clone()
            center, logr = make_targets(fp_sol[k].float())
            samples.append({
                "area": area,
                "con": con,
                "b2b": b2b[k].float().clone(),
                "p2b": p2b[k].float().clone(),
                "pins": pins[k].float().clone(),
                "center": center,
                "logr": logr,
            })
        if len(samples) >= max_samples:
            break
    return samples


def collate(batch):
    B = len(batch)
    N = max(s["area"].shape[0] for s in batch)
    M = max(s["pins"].shape[0] for s in batch)
    E = max(s["b2b"].shape[0] for s in batch)
    P = max(s["p2b"].shape[0] for s in batch)

    area = torch.full((B, N), -1.0)
    con = torch.full((B, N, 5), -1.0)
    mask = torch.zeros(B, N, dtype=torch.bool)
    center = torch.zeros(B, N, 2)
    logr = torch.zeros(B, N)
    b2b = torch.full((B, E, 3), -1.0)
    p2b = torch.full((B, P, 3), -1.0)
    pins = torch.full((B, M, 2), -1.0)

    for b, s in enumerate(batch):
        n, m = s["area"].shape[0], s["pins"].shape[0]
        e, p = s["b2b"].shape[0], s["p2b"].shape[0]
        area[b, :n] = s["area"]
        con[b, :n] = s["con"]
        mask[b, :n] = True
        center[b, :n] = s["center"]
        logr[b, :n] = s["logr"]
        b2b[b, :e] = s["b2b"]
        p2b[b, :p] = s["p2b"]
        pins[b, :m] = s["pins"]
    return {"area": area, "con": con, "b2b": b2b, "p2b": p2b,
            "pins": pins, "mask": mask, "center": center, "logr": logr}


ASPECT_WEIGHT = 0.2  # soft-block log-aspect is ~unpredictable (std 0.52,
                     # corr(log(area))=-0.08), so down-weight its loss


def batch_loss(net, batch):
    x, adj, mask = build_features(batch["area"], batch["con"], batch["b2b"],
                                  batch["p2b"], batch["pins"], batch["mask"])
    center_p, logr_p, _ = net(x, adj, mask)
    v = mask
    c_loss = F.smooth_l1_loss(center_p[v], batch["center"][v])
    r_loss = F.smooth_l1_loss(logr_p[v], batch["logr"][v])
    return c_loss + ASPECT_WEIGHT * r_loss, c_loss, r_loss


@torch.no_grad()
def eval_loss(net, loader):
    net.eval()
    tot = n = 0.0
    for batch in loader:
        loss, _, _ = batch_loss(net, batch)
        tot += float(loss) * batch["area"].shape[0]
        n += batch["area"].shape[0]
    net.train()
    return tot / max(n, 1.0)


def overfit_phase(samples, device, steps=400):
    print("\n=== Phase (a): overfit sanity on <=100 samples ===")
    sub = samples[:min(100, len(samples))]
    loader = DataLoader(SampleDataset(sub), batch_size=16, shuffle=True,
                        collate_fn=collate)
    net = FloorplanGNN().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    it = iter(loader)
    first_c = last_c = None
    last_r = None
    for step in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        loss, c_loss, r_loss = batch_loss(net, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        c = float(c_loss.detach())
        if first_c is None:
            first_c = c
        last_c = c
        last_r = float(r_loss.detach())
        if (step + 1) % 50 == 0:
            print(f"  step {step+1:4d}  center={c:.5f} logr={last_r:.5f}")
    print(f"  overfit center loss: first={first_c:.5f} last={last_c:.5f}")
    print(f"  (log-aspect loss floor ~0.10: soft-block aspect is near-random, "
          f"corr(log area)={-0.08:.2f}; head learns the marginal.)")
    if last_c > 0.02:
        print("  !! OVERFIT FAILED (center last > 0.02). Pipeline likely "
              "buggy -- STOP and inspect before training.")
        return None
    print("  overfit OK (center memorized)")
    return net


def train_phase(samples, device, epochs, time_budget, out_path, val_frac=0.05,
                batch_size=64, seed=0):
    print("\n=== Phase (b): training on subset ===")
    rng = random.Random(seed)
    perm = list(range(len(samples)))
    rng.shuffle(perm)
    n_val = max(1, int(len(samples) * val_frac))
    val_idx = set(perm[:n_val])
    train_samples = [samples[i] for i in perm[n_val:]]
    val_samples = [samples[i] for i in perm[:n_val]]
    print(f"  train={len(train_samples)}  val={len(val_samples)}")

    train_loader = DataLoader(SampleDataset(train_samples), batch_size=batch_size,
                              shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(SampleDataset(val_samples), batch_size=batch_size,
                            shuffle=False, collate_fn=collate)

    net = FloorplanGNN().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best_val = float("inf")
    t0 = time.time()
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        tot = n = 0.0
        for batch in train_loader:
            loss, _, _ = batch_loss(net, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * batch["area"].shape[0]
            n += batch["area"].shape[0]
        tr = tot / max(n, 1.0)
        va = eval_loss(net, val_loader)
        history.append((epoch, tr, va))
        elapsed = time.time() - t0
        print(f"  epoch {epoch:3d}  train={tr:.5f}  val={va:.5f}  "
              f"({elapsed:.0f}s)")
        if va < best_val:
            best_val = va
            torch.save({"state_dict": net.state_dict(),
                        "in_dim": 12, "hidden": 128,
                        "val_loss": best_val, "epoch": epoch}, out_path)
            print(f"    saved checkpoint (val={best_val:.5f}) -> {out_path}")
        if elapsed > time_budget:
            print(f"  time budget {time_budget}s reached")
            break
    return history, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--max-samples", type=int, default=15000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--time-budget", type=float, default=2400.0,
                    help="seconds for phase (b)")
    ap.add_argument("--overfit-only", action="store_true")
    ap.add_argument("--skip-overfit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = "cpu"

    t0 = time.time()
    print(f"Loading subset from {args.data} (max {args.max_samples} samples)...")
    samples = load_subset(args.data, args.max_samples, seed=args.seed)
    print(f"Loaded {len(samples)} samples in {time.time()-t0:.1f}s")
    ns = sorted({int(s['area'].shape[0]) for s in samples})
    print(f"block-count range in subset: {ns[0]}..{ns[-1]} ({len(ns)} distinct)")

    if not args.skip_overfit:
        net = overfit_phase(samples, device)
        if net is None:
            sys.exit(1)
    if args.overfit_only:
        return

    history, best_val = train_phase(
        samples, device, args.epochs, args.time_budget, args.out,
        seed=args.seed)
    if history:
        print(f"\ntrain loss: first={history[0][1]:.5f} "
              f"last={history[-1][1]:.5f}")
        print(f"val loss  : best={best_val:.5f}")
    print(f"checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
