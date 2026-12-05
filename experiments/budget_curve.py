#!/usr/bin/env python3
"""预算-质量曲线：不改优化器代码，用虚拟时钟控制 v2 的 SA 预算，并换算成 beta 校准分。

背景
----
v2 的 SA 预算是墙钟驱动的，只由 4 处 `time.time()` 决定（`t_end`/`t_start`/`span`/`frac`）。
这里在评测侧把优化器模块里的 `time` 换成一个**加速时钟**（虚拟时间 = 真实时间 × k），
于是 `t_end` 在 1/k 的真实时间内到达 → 等价于"把预算缩小 k 倍"，而**不改 A 轨代码**。

同时用 `C_median_runtimes_beta_hidden_update.csv` 的中位数把每次运行的**真实耗时**
换算成官方评分里的 RuntimeFactor（`R = t / median`，`adj = max(0.7, R^0.3)`），
从而得到"质量 × 速度"的总分，而不是只看质量。

⚠️ 两个近似（结论里必须带上）：
  1. 中位数按块数映射（test_id = n − 21），因为调参集来自训练分片、没有官方 test_id；
  2. 虚拟时钟只压缩预算，**迭代次数仍随机器速度变化**（真正的可复现需要 A 轨给迭代预算开关）。

用法
----
  .venv/bin/python experiments/budget_curve.py --scales 2,4,8 --limit-per-n 2
  .venv/bin/python experiments/budget_curve.py --scales 1 --limit-per-n 2   # 基线
"""
import argparse
import csv
import importlib.util
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'ml_baseline'))
sys.path.insert(0, str(REPO / 'iccad2026contest'))

import tune_eval as TE                                      # noqa: E402
from iccad2026_evaluate import compute_total_score           # noqa: E402

MED = {}
with (REPO / 'C_median_runtimes_beta_hidden_update.csv').open() as f:
    for row in csv.DictReader(f):
        MED[int(row['test_id'])] = float(row['median_runtime_s'])


class FastClock:
    """把 v2 眼中的时间加速 k 倍（预算在 1/k 实际时间内耗尽）。"""

    def __init__(self, k):
        self.k = k

    def time(self):
        return time.time() * self.k

    def __getattr__(self, name):
        return getattr(time, name)


def run_scale(scale, entries, outdir, optimizer_name):
    opt, mod = TE.load_optimizer(str(REPO / 'iccad2026contest' / optimizer_name))
    if scale != 1:
        mod.time = FastClock(scale)
    rows = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        s = TE.load_sample(REPO, e['shard'], e['layout'])
        r = TE.run_one(opt, s)
        r['key'] = f'{e["shard"]}#{e["layout"]}'
        r['n'] = e['n']
        r['worker'] = e['worker']
        rows.append(r)
        if i % 50 == 0 or i == len(entries):
            el = time.time() - t0
            print(f'  [k={scale}] {i}/{len(entries)}  {el:.0f}s '
                  f'(eta {el / i * (len(entries) - i):.0f}s)', flush=True)
    out = outdir / f'budget_k{scale}.json'
    out.write_text(json.dumps({'tag': f'k{scale}', 'optimizer': optimizer_name,
                               'clock_scale': scale, 'rows': rows}, indent=1))
    return rows


def calibrate(rows):
    """按 beta 中位数换算：R = 实际耗时 / 中位；adj = max(0.7, R^0.3)。"""
    costs, adj_costs, blocks, rs, adjs = [], [], [], [], []
    for r in rows:
        med = MED.get(r['n'] - 21)
        if med is None:
            continue
        t = max(1e-3, r['solve_s'])
        R = t / med
        adj = max(0.7, max(0.01, R) ** 0.3)
        costs.append(r['cost'])
        adj_costs.append(r['cost'] * adj)
        blocks.append(r['n'])
        rs.append(R)
        adjs.append(adj)
    return {
        'n': len(costs),
        'local_mean': float(np.mean(costs)),
        'local_total': compute_total_score(costs, blocks),
        'cal_total': compute_total_score(adj_costs, blocks),
        'r_med': float(st.median(rs)),
        'adj_med': float(st.median(adjs)),
        'cap_hits': sum(a <= 0.700001 for a in adjs),
        't_med': float(st.median([max(1e-3, r['solve_s']) for r in rows])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scales', default='2,4,8')
    ap.add_argument('--manifest', default=str(TE.DEFAULT_MANIFEST))
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--limit-per-n', type=int, default=0)
    ap.add_argument('--optimizer', default='my_optimizer_v2.py')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(args.manifest).read_text())
    entries = man['entries']
    if args.limit_per_n:
        kept, cnt = [], {}
        for e in entries:
            if cnt.get(e['n'], 0) < args.limit_per_n:
                kept.append(e)
                cnt[e['n']] = cnt.get(e['n'], 0) + 1
        entries = kept
    print(f'样例 {len(entries)}；优化器 {args.optimizer}；输出 {outdir}', flush=True)

    print(f'\n{"k":>4s} {"例":>5s} {"中位耗时s":>10s} {"R中位":>7s} '
          f'{"adj中位":>8s} {"封顶0.7":>8s} {"本地total":>10s} {"beta校准":>10s}')
    for k in [float(x) for x in args.scales.split(',')]:
        rows = run_scale(k, entries, outdir, args.optimizer)
        c = calibrate(rows)
        print(f'{k:4.0f} {c["n"]:5d} {c["t_med"]:10.2f} {c["r_med"]:7.2f} '
              f'{c["adj_med"]:8.2f} {c["cap_hits"]:8d} {c["local_total"]:10.4f} '
              f'{c["cal_total"]:10.4f}', flush=True)


if __name__ == '__main__':
    main()
