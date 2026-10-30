#!/usr/bin/env python3
"""并行采样 worker：独立模块，便于 multiprocessing pickle 和 fork 复用。"""
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "iccad2026contest"))
sys.path.insert(0, str(_ROOT / "ml_baseline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NOISE = {"c": None, "r": None}
_OPT = None
_MOD = None
_ORIG = None


def init_worker():
    global _OPT, _MOD, _ORIG
    if _OPT is not None:
        return
    import torch
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    import diag_v2_new as d
    import my_optimizer as v1mod
    d.DIAG_ENABLED = True
    _MOD = d
    _ORIG = v1mod.predict

    def noisy_predict(area, con, b2b, p2b, pins):
        c, r = _ORIG(area, con, b2b, p2b, pins)
        if NOISE["c"] is not None:
            c = np.clip(c + NOISE["c"], 0.02, 0.98)
            r = r + NOISE["r"]
        return c, r

    v1mod.predict = noisy_predict
    _OPT = d.MyOptimizer(verbose=False)


def ping(_):
    return 1


def worker(task):
    (n, area, b2b, p2b, pins, con, tp, seed, sigma, sigma_r) = task
    rng = np.random.default_rng(seed)
    NOISE["c"] = rng.normal(0.0, sigma, size=(n, 2))
    NOISE["r"] = rng.normal(0.0, sigma_r, size=n)
    _MOD.DIAG_LAST_PROXY = None
    pos = _OPT.solve(n, area, b2b, p2b, pins, con, tp)
    proxy = getattr(_MOD, "DIAG_LAST_PROXY", None)
    NOISE["c"] = None
    NOISE["r"] = None
    return pos, proxy
