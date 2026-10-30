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
import os
import sys
from multiprocessing import get_context
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "iccad2026contest"))
sys.path.insert(0, str(_ROOT / "ml_baseline"))
sys.path.insert(0, str(_HERE))

# 默认部署预算：A 轨实测 steps=100 与满预算质量持平；显式设置可覆盖。
os.environ.setdefault("FLOORSET_SA_STEPS", "100")

from iccad2026_evaluate import FloorplanOptimizer  # noqa: E402
import psample_worker                                # noqa: E402

K_SAMPLES = int(os.environ.get("FLOORSET_SAMPLES", "5"))
# σ 扫描（100 例）与 400 例确认：σ=0.02 优于 0.05/0.08/0.12
# （400 例加权代理均值 2.804 vs 2.869 @0.08；官方验证 2.1483 vs 2.2242）。
SIGMA = float(os.environ.get("FLOORSET_SIGMA", "0.02"))
SIGMA_R = float(os.environ.get("FLOORSET_SIGMA_R", "0.10"))
# 父进程也跑一个无扰动基线，与 worker 并行；默认 cpu_count-1 个 worker，
# 让总并发 ≈ 核数。6 核机器 → 5 worker + 父进程基线。
N_WORKERS = int(os.environ.get("FLOORSET_WORKERS",
                               str(max(1, min(6, (os.cpu_count() or 2) - 1)))))


class MyOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        import diag_v2_new as d
        d.DIAG_ENABLED = True
        self._d = d
        self._fallback = d.MyOptimizer(verbose=verbose)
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
                  f"steps={os.environ.get('FLOORSET_SA_STEPS')}")

    def _serial(self, n, area, b2b, p2b, pins, con, tp):
        return self._fallback.solve(n, area, b2b, p2b, pins, con, tp)

    def solve(self, block_count, area_targets, b2b_connectivity,
              p2b_connectivity, pins_pos, constraints,
              target_positions=None):
        n = int(block_count)
        args = (n, area_targets, b2b_connectivity, p2b_connectivity,
                pins_pos, constraints, target_positions)
        if self._pool is None:
            return self._serial(*args)
        tasks = [args + (1000 * n + k + 1, SIGMA, SIGMA_R)
                 for k in range(K_SAMPLES)]
        try:
            pending = self._pool.map_async(psample_worker.worker, tasks,
                                           chunksize=1)
            # 父进程同时跑无扰动基线（不占 worker 核），与 worker 重叠
            self._d.DIAG_LAST_PROXY = None
            base_pos = self._serial(*args)
            base_proxy = getattr(self._d, "DIAG_LAST_PROXY", None)
            results = pending.get()
        except Exception as e:  # pragma: no cover
            if self.verbose:
                print(f"[psample] pool map failed, fallback: {e}")
            return self._serial(*args)

        best = None
        if base_pos is not None and base_proxy is not None:
            best = (float(base_proxy), base_pos)
        for pos, proxy in results:
            if pos is None or proxy is None:
                continue
            if best is None or float(proxy) < best[0]:
                best = (float(proxy), pos)
        return best[1] if best is not None else self._serial(*args)

    def __del__(self):
        pool = getattr(self, "_pool", None)
        if pool is not None:
            try:
                pool.terminate()
            except Exception:
                pass
