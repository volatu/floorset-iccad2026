#!/usr/bin/env python3
"""Benchmark fused pair-feature kernel vs the torch reference.

    .venv/bin/python cuda_kernels/bench.py --batch 8 --n 120 --iters 20

The N x N x 12 block is tiny per circuit (N <= 120), so the kernel mainly
saves launch/overhead when many circuits/candidates are batched. On a
CPU-only machine this script times the reference implementation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from cuda_kernels import backend_status, reference  # noqa: E402
from cuda_kernels.cuda_ops import get_extension  # noqa: E402


def _bench(fn, iters: int, cuda: bool) -> float:
    fn()
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    status = backend_status()
    print("backend:", status)
    ext = get_extension()
    device = "cuda" if ext is not None else "cpu"
    cuda = device == "cuda"

    torch.manual_seed(0)
    cx = torch.rand(args.batch, args.n, device=device) * 20.0
    cy = torch.rand(args.batch, args.n, device=device) * 20.0
    w = torch.rand(args.batch, args.n, device=device) * 3.0 + 0.5
    h = torch.rand(args.batch, args.n, device=device) * 3.0 + 0.5
    mask = 1.0 - torch.eye(args.n, device=device)

    ref_ms = _bench(
        lambda: reference.pair_features(cx, cy, w, h, mask), args.iters, cuda)
    print(f"torch reference : {ref_ms:8.3f} ms  "
          f"(B={args.batch}, N={args.n})")

    if ext is not None:
        ext_ms = _bench(
            lambda: ext.pair_features(cx, cy, w, h, mask), args.iters, cuda)
        print(f"fused cuda kernel: {ext_ms:8.3f} ms  "
              f"speedup {ref_ms / ext_ms:.2f}x")

        x = cx[0].double()
        y = cy[0].double()
        ww = w[0].double()
        hh = h[0].double()
        edges = torch.randint(0, args.n, (4096, 3), device=device).to(
            torch.float64)
        edges[:, 2] = torch.rand(4096, device=device, dtype=torch.float64)
        wl_ref = _bench(lambda: reference.hpwl_b2b(x, y, ww, hh, edges),
                        args.iters, True)
        wl_ext = _bench(lambda: ext.hpwl_b2b(x, y, ww, hh, edges),
                        args.iters, True)
        print(f"hpwl torch ref  : {wl_ref:8.3f} ms")
        print(f"hpwl cuda kernel: {wl_ext:8.3f} ms  "
              f"speedup {wl_ref / wl_ext:.2f}x")
    else:
        print("no CUDA extension; only the reference path is timed")


if __name__ == "__main__":
    main()
