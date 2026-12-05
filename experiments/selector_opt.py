#!/usr/bin/env python3
"""选择器优化：在 OOF 排序分数上比较 ranker / blend / top-m / abstain。

使用 `train_ranker.py` 产出的 `ranker_oof.json`（按案例分组的 OOF 分数），
用**分半验证**选择超参：在一半案例上选参数，在另一半上评估，再交换。
这样报告的增益不是在同一批案例上调参调出来的。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def zscore(v):
    v = np.asarray(v, dtype=float)
    s = v.std()
    return (v - v.mean()) / (s if s > 1e-9 else 1.0)


def select(rows, mode, param=0.0):
    costs, proxies = rows['costs'], rows['proxies']
    scores = rows['scores']
    ok = np.array([h <= 0 for h in rows['hard']])
    if not ok.any():
        ok = np.ones(len(costs), dtype=bool)
    base = rows['base_idx']
    s = np.asarray(scores, dtype=float)
    p = np.asarray(proxies, dtype=float)
    if mode == 'proxy':
        j = int(np.argmin(np.where(ok, p, np.inf)))
    elif mode == 'ranker':
        j = int(np.argmin(np.where(ok, s, np.inf)))
    elif mode == 'blend':
        sc = zscore(s) + param * zscore(p)
        j = int(np.argmin(np.where(ok, sc, np.inf)))
    elif mode == 'topm':
        keep = set(int(k) for k in np.argsort(np.where(ok, p, np.inf))[:int(param)])
        ok2 = ok & np.array([k in keep for k in range(len(costs))])
        j = int(np.argmin(np.where(ok2, s, np.inf)))
    elif mode == 'abstain_base':
        j = int(np.argmin(np.where(ok, s, np.inf)))
        gap = s[base] - s[j] if ok[base] else np.inf
        if gap < param:
            j = base
    elif mode == 'abstain_proxy':
        j = int(np.argmin(np.where(ok, s, np.inf)))
        k = int(np.argmin(np.where(ok, p, np.inf)))
        gap = s[k] - s[j]
        if gap < param:
            j = k
    else:
        raise ValueError(mode)
    return costs[j]


def weighted(vals, ns):
    w = np.exp(np.asarray(ns) / 12.0)
    return float((np.asarray(vals) * w).sum() / w.sum())


def wboot(delta, ns, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(delta, dtype=float)
    w = np.exp(np.asarray(ns) / 12.0)
    bs = [(d[i] * w[i]).sum() / w[i].sum()
          for i in (rng.integers(0, len(d), len(d)) for _ in range(n))]
    return np.percentile(bs, [2.5, 97.5])


def eval_param(cases, idx, mode, param):
    return weighted([select(cases[i], mode, param) for i in idx],
                    [cases[i]['n'] for i in idx])


def split_halves(ns):
    order = np.argsort(ns, kind='stable')
    a, b = [], []
    for pos, i in enumerate(order):
        (a if pos % 2 == 0 else b).append(int(i))
    return np.array(a), np.array(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(
        REPO / 'outputs' / 'evals' / 'tuning' / 'ranker_oof.json'))
    args = ap.parse_args()

    d = json.loads(Path(args.data).read_text())
    cases = []
    for key, n, c in zip(d['keys'], d['n'], d['cases']):
        c = dict(c)
        c['key'] = key
        c['n'] = n
        cases.append(c)
    ns = np.array([c['n'] for c in cases])
    all_idx = np.arange(len(cases))

    proxy_cost = np.array([select(c, 'proxy') for c in cases])
    oracle = np.array([min(cv for cv, h in zip(c['costs'], c['hard'])
                           if h <= 0) for c in cases])
    print(f'案例 {len(cases)} | proxy {weighted(proxy_cost, ns):.4f} | '
          f'oracle {weighted(oracle, ns):.4f}')

    rank = np.array([select(c, 'ranker') for c in cases])
    print(f'ranker {weighted(rank, ns):.4f}  '
          f'(更好 {(rank < proxy_cost - 1e-9).sum()}, '
          f'更差 {(rank > proxy_cost + 1e-9).sum()})')

    # 参数网格
    p = np.array([x for c in cases for x in c['proxies']])
    sg = []
    for c in cases:
        base = c['base_idx']
        j = int(np.argmin(c['scores']))
        k = int(np.argmin(c['proxies']))
        sg.append(c['scores'][base] - c['scores'][j])
        sg.append(c['scores'][k] - c['scores'][j])
    sg = np.array([x for x in sg if x > 1e-9])
    grids = {
        'blend': [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5],
        'topm': [2, 3, 4, 5, 7],
        'abstain_base': list(np.quantile(sg, [0, .1, .2, .3, .5, .7, .9])),
        'abstain_proxy': list(np.quantile(sg, [0, .1, .2, .3, .5, .7, .9])),
    }

    a, b = split_halves(ns)
    print('\n分半验证（一半选参，另一半评估）：')
    best_family = None
    for mode, grid in grids.items():
        # A 选参 -> B 评估；B 选参 -> A 评估
        pa = min(grid, key=lambda q: eval_param(cases, a, mode, q))
        pb = min(grid, key=lambda q: eval_param(cases, b, mode, q))
        va = eval_param(cases, a, mode, pb)
        vb = eval_param(cases, b, mode, pa)
        # 合并两半的逐案例 cost
        costs = np.zeros(len(cases))
        for i in a:
            costs[i] = select(cases[i], mode, pb)
        for i in b:
            costs[i] = select(cases[i], mode, pa)
        delta = costs - proxy_cost
        lo, hi = wboot(delta, ns)
        v = weighted(costs, ns)
        print(f'  {mode:14s} 选参 A:{pa:.3f} B:{pb:.3f} -> {v:.4f} '
              f'({v - weighted(proxy_cost, ns):+.4f}) CI [{lo:+.4f},{hi:+.4f}]')
        if best_family is None or v < best_family[0]:
            best_family = (v, mode, costs)

    # 全量 OOF 上各家族最优（仅参考，偏乐观）
    print('\n全量 OOF（参考，偏乐观）：')
    for mode, grid in grids.items():
        v, q = min(((eval_param(cases, all_idx, mode, q), q) for q in grid))
        print(f'  {mode:14s} param={q:.3f} -> {v:.4f} '
              f'({v - weighted(proxy_cost, ns):+.4f})')


if __name__ == '__main__':
    main()
