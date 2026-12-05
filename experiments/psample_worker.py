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
_RF = None
_USE_FEATS = False


def init_worker():
    global _OPT, _MOD, _ORIG, _RF, _USE_FEATS
    if _OPT is not None:
        return
    import torch
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    import diag_v2_new as d
    import my_optimizer as v1mod
    import rank_features as rf
    d.DIAG_ENABLED = True
    _MOD = d
    _RF = rf
    _USE_FEATS = os.environ.get("FLOORSET_RANKER_OFF", "0") != "1"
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
    feats = None
    if _USE_FEATS and pos is not None:
        s = {"n": n, "area": area, "b2b": b2b, "p2b": p2b,
             "pins": pins, "con": con, "tp": tp}
        try:
            feats = _RF.candidate_features(s, pos)
        except Exception:
            feats = None
    return pos, proxy, feats
