#!/usr/bin/env python3
"""v2 + 并行模型采样（B 轨原型，可直接被官方评测器 --evaluate 加载）。

架构
----
- `__init__`（评测器不计时）里建一个 6 进程 fork Pool，并预热：
  每个 worker 加载一份 v2（diagnostic 副本，暴露内部 proxy）。
- `solve()`（计时）里：
  1. 对当前案例生成 K 个扰动预测（中心 + log(长宽比)）；
  2. 把 K 个任务发给持久 Pool，每个 worker 用对应扰动跑一次 v2；
  3. 用 v2 内部 proxy 选最好的布局返回。
- Pool 失败时回退到单次 solve。

用法（在 iccad2026contest/ 下）：
  FLOORSET_SA_STEPS=100 ../.venv/bin/python iccad2026_evaluate.py \
      --evaluate ../experiments/opt_v2_psample.py --test-id 0
"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "iccad2026contest"))
sys.path.insert(0, str(_ROOT / "ml_baseline"))
sys.path.insert(0, str(_HERE))

# 默认部署预算：A 轨实测 steps=100 与满预算质量持平；显式设置可覆盖。
os.environ.setdefault("FLOORSET_SA_STEPS", "100")
# 候选生成阶段不做终局修复（K 个候选各修一次太贵），改由 solve() 选出
# 唯一胜者后调用 final_repair() 修复一次；显式设 "1" 可回退旧行为。
os.environ.setdefault("FLOORSET_POST_RIBBON_REPAIR", "0")
# 跨边桥接修复：官方 100 例 2.0926->2.0831、beta 1.4834->1.4778，
# 全部桶持平或更好且 100/100 可行（配对 CI 含 0）；显式设 "0" 可关闭。
os.environ.setdefault("FLOORSET_V2_BRIDGE_FINAL", "1")

from iccad2026_evaluate import FloorplanOptimizer  # noqa: E402
import psample_worker                                # noqa: E402
import rank_features as RF                           # noqa: E402

K_SAMPLES = int(os.environ.get("FLOORSET_SAMPLES", "5"))
# σ 扫描（100 例）与 400 例确认：σ=0.02 优于 0.05/0.08/0.12
# （400 例加权代理均值 2.804 vs 2.869 @0.08；官方验证 2.1483 vs 2.2242）。
SIGMA = float(os.environ.get("FLOORSET_SIGMA", "0.02"))
SIGMA_R = float(os.environ.get("FLOORSET_SIGMA_R", "0.10"))
# 父进程也跑一个无扰动基线，与 worker 并行；默认 cpu_count-1 个 worker，
# 让总并发 ≈ 核数。6 核机器 → 5 worker + 父进程基线。
N_WORKERS = int(os.environ.get("FLOORSET_WORKERS",
                               str(max(1, min(6, (os.cpu_count() or 2) - 1)))))
ALPHA = float(os.environ.get("FLOORSET_ALPHA", "-0.5"))
RANKER_PATH = Path(os.environ.get("FLOORSET_RANKER",
                                  str(_HERE / "ranker_linear.json")))
# 排序器默认开启：800 例训练（跨 worker CV）在官方 100 例验证上
# local 2.1483->2.1312、beta 1.5053->1.4955、V_rel 0.1003->0.0911，
# 但配对 CI 含 0，且运行时中位 0.352->0.384s。设 FLOORSET_RANKER_OFF=1
# 可回退到纯 proxy 选择。
RANKER_OFF = os.environ.get("FLOORSET_RANKER_OFF", "0") == "1"


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        import diag_v2_new as d
        d.DIAG_ENABLED = True
        self._d = d
        self._fallback = d.MyOptimizer(verbose=verbose)
        self._rank = None
        if not RANKER_OFF and RANKER_PATH.exists():
            try:
                rk = json.loads(RANKER_PATH.read_text())
                self._rank = (rk["features"], np.array(rk["w"], dtype=float),
                              np.array(rk["mu"], dtype=float),
                              np.array(rk["sd"], dtype=float))
            except Exception as e:  # pragma: no cover
                if verbose:
                    print(f"[psample] ranker load failed: {e}")
        self._pool = None
        if N_WORKERS > 1:
            try:
                ctx = get_context("fork")
                self._pool = ctx.Pool(N_WORKERS,
                                      initializer=psample_worker.init_worker)
                # 预热：等待所有 worker 完成模块/模型加载（__init__ 不计时）
                self._pool.map(psample_worker.ping,
                               list(range(N_WORKERS)), chunksize=1)
            except Exception as e:  # pragma: no cover
                if verbose:
                    print(f"[psample] pool init failed, fallback: {e}")
                self._pool = None
        if verbose:
            print(f"[psample] K={K_SAMPLES} sigma={SIGMA} workers={N_WORKERS} "
                  f"steps={os.environ.get('FLOORSET_SA_STEPS')} "
                  f"ranker={'on' if self._rank else 'off'}")

    def _serial(self, n, area, b2b, p2b, pins, con, tp):
        return self._fallback.solve(n, area, b2b, p2b, pins, con, tp)

    def _finish(self, pos, args):
        """选出胜者后统一做一次终局 cluster 修复（见 final_repair）。"""
        return self._fallback.final_repair(*args, positions=pos)

    def _rank_score(self, feats, proxy):
        names, w, mu, sd = self._rank
        x = np.array([float(proxy)] + [float(feats[k]) for k in names[1:]])
        return float(((x - mu) / sd) @ w)

    def _pick(self, cands):
        """cands: [(pos, proxy, feats)]；返回选中的 pos。"""
        if not cands:
            return None
        if self._rank is None or any(c[2] is None for c in cands):
            return min(cands, key=lambda c: float(c[1]))[0]
        ok = [c for c in cands
              if (c[2]["overlap"] + c[2]["area_viol"]
                  + c[2]["dim_viol"]) <= 0]
        if not ok:
            ok = cands
        rs = np.array([self._rank_score(c[2], c[1]) for c in ok])
        ps = np.array([float(c[1]) for c in ok])
        if len(ok) == 1:
            return ok[0][0]
        rz = (rs - rs.mean()) / (rs.std() if rs.std() > 1e-9 else 1.0)
        pz = (ps - ps.mean()) / (ps.std() if ps.std() > 1e-9 else 1.0)
        j = int(np.argmin(rz + ALPHA * pz))
        return ok[j][0]

    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints,
              target_positions=None):
        n = int(block_count)
        args = (n, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        if self._pool is None:
            return self._finish(self._serial(*args), args)
        tasks = [args + (1000 * n + k + 1, SIGMA, SIGMA_R)
                 for k in range(K_SAMPLES)]
        try:
            pending = self._pool.map_async(psample_worker.worker, tasks,
                                           chunksize=1)
            # 父进程同时跑无扰动基线（不占 worker 核），与 worker 重叠
            self._d.DIAG_LAST_PROXY = None
            base_pos = self._serial(*args)
            base_proxy = getattr(self._d, "DIAG_LAST_PROXY", None)
            s = {"n": n, "area": area_targets, "b2b": b2b_connectivity,
                 "p2b": p2b_connectivity, "pins": pins_pos,
                 "con": constraints, "tp": target_positions}
            base_feats = None
            if self._rank is not None and base_pos is not None:
                try:
                    base_feats = RF.candidate_features(s, base_pos)
                except Exception:
                    base_feats = None
            results = pending.get()
        except Exception as e:  # pragma: no cover
            if self.verbose:
                print(f"[psample] pool map failed, fallback: {e}")
            return self._finish(self._serial(*args), args)

        cands = []
        if base_pos is not None and base_proxy is not None:
            cands.append((base_pos, float(base_proxy), base_feats))
        for pos, proxy, feats in results:
            if pos is None or proxy is None:
                continue
            cands.append((pos, float(proxy), feats))
        pick = self._pick(cands)
        return self._finish(pick if pick is not None else self._serial(*args),
                            args)

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            try:
                pool.terminate()
            except Exception:
                pass
