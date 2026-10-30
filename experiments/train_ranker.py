#!/usr/bin/env python3
"""小排序器：在 K 个噪声候选 + 基线中选择最优布局。

数据：`parallel_sampler.py --dump-features` 产出的 `*_cands.json`
（候选级可部署特征 + 官方 cost）。训练用同一案例内的成对比较，
交叉验证按案例分组，避免候选/案例泄漏。

评估口径：
  - proxy：现有内部评分选择（部署基线）
  - ranker：学习到的评分选择
  - blend α：z(ranker) + α·z(proxy)
  - top-m：只在 proxy 前 m 名里用 ranker 重排
  - oracle：K+1 个候选的最小 cost（上限）

用法：
  .venv/bin/python experiments/train_ranker.py \
      --data outputs/evals/tuning/ranker_s0.02_n400_cands.json
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'experiments'))

EXPENSIVE = {'grp_frac', 'bnd_frac', 'mib_frac', 'vrel'}


def load_cases(paths):
    if isinstance(paths, str):
        paths = [paths]
    raw = []
    seen = set()
    for p in paths:
        for c in json.loads(Path(p).read_text())['cases']:
            if c['key'] in seen:
                continue
            seen.add(c['key'])
            raw.append(c)
    out = []
    for c in raw:
        cands = sorted(c['cands'], key=lambda x: x['k'])
        base = [x for x in cands if x['k'] < 0]
        rest = [x for x in cands if x['k'] >= 0]
        if not base:
            continue
        cands = base[:1] + rest
        valid = [x for x in cands
                 if x.get('proxy') is not None and np.isfinite(x['cost'])]
        if len(valid) < 3:
            continue
        med = float(np.median([x['proxy'] for x in valid]))
        for x in cands:
            if x.get('proxy') is None:
                x['proxy'] = med
        out.append({'key': c['key'], 'n': c['n'], 'cands': cands})
    return out


def feat_names(cases, drop_expensive=False):
    keys = sorted(cases[0]['cands'][0]['feats'])
    if drop_expensive:
        keys = [k for k in keys if k not in EXPENSIVE]
    return ['proxy'] + keys


def build_arrays(cases, names):
    data = []
    for c in cases:
        rows = []
        for x in c['cands']:
            f = x['feats']
            v = [float(x['proxy'])] + [float(f[k]) for k in names[1:]]
            hard = f['overlap'] + f['area_viol'] + f['dim_viol']
            rows.append((np.array(v, dtype=float), float(x['cost']),
                         float(x['proxy']), float(hard)))
        data.append(rows)
    return data


def make_folds(ns, k=5, seed=0, groups=None):
    if groups is not None:
        uniq = list(sorted(set(groups)))
        rng = np.random.default_rng(seed)
        rng.shuffle(uniq)
        sizes = {g: sum(1 for x in groups if x == g) for g in uniq}
        load = [0] * k
        fold_of = {}
        for g in sorted(uniq, key=lambda g: -sizes[g]):
            f = min(range(k), key=lambda i: load[i])
            fold_of[g] = f
            load[f] += sizes[g]
        folds = [[] for _ in range(k)]
        for i, g in enumerate(groups):
            folds[fold_of[g]].append(i)
    else:
        rng = np.random.default_rng(seed)
        order = []
        for nval in np.unique(ns):
            idx = np.where(ns == nval)[0]
            rng.shuffle(idx)
            order.extend(int(i) for i in idx)
        folds = [[] for _ in range(k)]
        for pos, i in enumerate(order):
            folds[pos % k].append(i)
    return [(np.array([j for f in range(k) if f != i for j in folds[f]]),
             np.array(folds[i])) for i in range(k)]


def load_worker_map():
    p = REPO / 'outputs' / 'tuning' / 'tuning_set.json'
    if not p.exists():
        return {}
    man = json.loads(p.read_text())
    return {f"{e['shard']}#{e['layout']}": e.get('worker', -1)
            for e in man['entries']}


def make_pairs(data, tr, margin=0.02, cap=0.15):
    xs, ys, ws = [], [], []
    for ci in tr:
        rows = data[ci]
        for a in range(len(rows)):
            for b in range(len(rows)):
                if a == b:
                    continue
                ca, cb = rows[a][1], rows[b][1]
                if ca + margin < cb:
                    xs.append(rows[a][0] - rows[b][0])
                    ys.append(1.0)
                    ws.append(min(cb - ca, cap) / cap)
    if not xs:
        return (torch.zeros(0, len(data[0][0][0])), torch.zeros(0),
                torch.zeros(0))
    return (torch.tensor(np.array(xs), dtype=torch.float32),
            torch.tensor(np.array(ys), dtype=torch.float32),
            torch.tensor(np.array(ws), dtype=torch.float32))


def standardize(data, tr):
    X = np.array([data[i][j][0] for i in tr for j in range(len(data[i]))])
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-9] = 1.0
    for i in range(len(data)):
        for j in range(len(data[i])):
            x, *rest = data[i][j]
            data[i][j] = ((x - mu) / sd, *rest)
    return mu, sd


def train_logistic(X, y, w, dim, l2=0.01, steps=800, seed=0):
    torch.manual_seed(seed)
    ww = torch.zeros(dim, requires_grad=True)
    opt = torch.optim.Adam([ww], lr=0.05)
    lossf = nn.BCEWithLogitsLoss(reduction='none')
    for _ in range(steps):
        opt.zero_grad()
        loss = (lossf(X @ ww, y) * w).sum() / w.sum().clamp_min(1e-9)
        loss = loss + l2 * (ww ** 2).sum()
        loss.backward()
        opt.step()
    return ww.detach()


def train_mlp(X, y, w, dim, seed=0, epochs=200):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss(reduction='none')
    n = X.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            out = net(X[idx]).squeeze(-1)
            loss = ((lossf(out, y[idx]) * w[idx]).sum()
                    / w[idx].sum().clamp_min(1e-9))
            loss.backward()
            opt.step()
    net.eval()
    return net


def zscore(v):
    v = np.asarray(v, dtype=float)
    s = v.std()
    return (v - v.mean()) / (s if s > 1e-9 else 1.0)


def select(rows, scores, mode='ranker', alpha=1.0, topm=None):
    """返回选中候选的 (cost, index)。硬约束不可行候选被排除。"""
    ok = np.array([r[3] <= 0 for r in rows])
    if mode == 'proxy':
        s = np.array([r[2] for r in rows])
    else:
        s = np.asarray(scores, dtype=float)
        if mode == 'blend':
            s = zscore(s) + alpha * zscore([r[2] for r in rows])
        elif mode == 'topm':
            keep = set(int(j) for j in np.argsort([r[2] for r in rows])[:topm])
            ok = ok & np.array([j in keep for j in range(len(rows))])
    if not ok.any():
        ok = np.ones(len(rows), dtype=bool)
    j = int(np.argmin(np.where(ok, s, np.inf)))
    return rows[j][1], j


def weighted(vals, ns):
    w = np.exp(np.asarray(ns) / 12.0)
    return float((np.asarray(vals) * w).sum() / w.sum())


def eval_scores(data, scores, mode='ranker', alpha=1.0, topm=None):
    costs = []
    for i in range(len(data)):
        c, _ = select(data[i], scores[i], mode, alpha, topm)
        costs.append(c)
    return np.array(costs)


def bootstrap_ci(delta, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [delta[rng.integers(0, len(delta), len(delta))].mean()
          for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--margin', type=float, default=0.02)
    ap.add_argument('--l2', type=float, default=0.01)
    ap.add_argument('--model', choices=['linear', 'mlp', 'both'],
                    default='both')
    ap.add_argument('--drop-expensive', action='store_true',
                    help='去掉需要 shapely 的分组/边界/MIB 特征（部署更快）')
    ap.add_argument('--group-by-worker', action='store_true',
                    help='按数据 worker 分组 CV，检验跨数据源泛化')
    args = ap.parse_args()

    cases = load_cases(args.data)
    names = feat_names(cases, args.drop_expensive)
    data_raw = build_arrays(cases, names)
    ns = np.array([c['n'] for c in cases])
    groups = None
    if args.group_by_worker:
        wmap = load_worker_map()
        groups = [wmap.get(c['key'], -1) for c in cases]
        print(f'按 worker 分组：{len(set(groups))} 个组')
    print(f'案例 {len(cases)}，特征 {len(names)}: {names}')

    base_cost = np.array([data_raw[i][0][1] for i in range(len(cases))])
    proxy_cost = np.array([select(data_raw[i], None, 'proxy')[0]
                           for i in range(len(cases))])
    oracle = np.array([min(r[1] for r in data_raw[i])
                       for i in range(len(cases))])
    print(f'基线单次 {weighted(base_cost, ns):.4f} | proxy '
          f'{weighted(proxy_cost, ns):.4f} | oracle '
          f'{weighted(oracle, ns):.4f}')

    all_scores = {}
    for model in (['linear', 'mlp'] if args.model == 'both' else [args.model]):
        print(f'\n--- {model} ---')
        rep_scores = []
        for rep in range(args.repeats):
            scores = [None] * len(cases)
            for tr, te in make_folds(ns, args.folds, rep, groups):
                d = copy.deepcopy(data_raw)
                standardize(d, tr)
                X, y, w = make_pairs(d, tr, args.margin)
                if model == 'linear':
                    ww = train_logistic(X, y, w, len(names), args.l2, seed=rep)
                    # 成对训练里“更好”的分数更高；部署统一为越低越好
                    fn = lambda rows, ww=ww: -(np.array(
                        [r[0] for r in rows]) @ ww.numpy())
                else:
                    net = train_mlp(X, y, w, len(names), seed=rep)
                    fn = lambda rows, net=net: -net(
                        torch.tensor(np.array([r[0] for r in rows]),
                                     dtype=torch.float32)
                    ).detach().numpy().squeeze(-1)
                for i in te:
                    scores[i] = fn(data_raw[i])
            costs = eval_scores(data_raw, scores)
            rep_scores.append(scores)
            print(f'  rep {rep}: ranker {weighted(costs, ns):.4f}  '
                  f'(更好 {(costs < proxy_cost - 1e-9).sum()}, '
                  f'更差 {(costs > proxy_cost + 1e-9).sum()})')
        # 跨 rep 的 z-score 集成
        ens = []
        for i in range(len(cases)):
            ens.append(np.mean([zscore(s[i]) for s in rep_scores], axis=0))
        costs = eval_scores(data_raw, ens)
        print(f'  ensemble {weighted(costs, ns):.4f}  '
              f'(更好 {(costs < proxy_cost - 1e-9).sum()}, '
              f'更差 {(costs > proxy_cost + 1e-9).sum()})')
        all_scores[model] = ens

        # ---- 选择器优化：blend / top-m ----
        best = None
        for a in [-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
            c = eval_scores(data_raw, ens, 'blend', a)
            v = weighted(c, ns)
            if best is None or v < best[0]:
                best = (v, f'blend α={a}', c)
        for m in [2, 3, 4, 5, 7]:
            c = eval_scores(data_raw, ens, 'topm', topm=m)
            v = weighted(c, ns)
            if v < best[0]:
                best = (v, f'top-{m}', c)
        print(f'  best selector: {best[1]} -> {best[0]:.4f}')
        d = best[2] - proxy_cost
        lo, hi = bootstrap_ci(d)
        print(f'    vs proxy {weighted(d, ns):+.4f}  CI [{lo:+.4f},{hi:+.4f}]')

        if model == 'linear':
            oof = {'keys': [c['key'] for c in cases], 'n': ns.tolist(),
                   'cases': []}
            for i in range(len(cases)):
                oof['cases'].append({
                    'costs': [r[1] for r in data_raw[i]],
                    'proxies': [r[2] for r in data_raw[i]],
                    'hard': [r[3] for r in data_raw[i]],
                    'scores': [float(v) for v in all_scores[model][i]],
                    'base_idx': 0,
                })
            (REPO / 'outputs' / 'evals' / 'tuning' /
             'ranker_oof.json').write_text(json.dumps(oof, indent=1))

    # 保存最终线性模型（全数据训练）供部署
    if 'linear' in all_scores:
        d = copy.deepcopy(data_raw)
        mu, sd = standardize(d, np.arange(len(cases)))
        X, y, w = make_pairs(d, np.arange(len(cases)), args.margin)
        ww = train_logistic(X, y, w, len(names), args.l2, seed=0)
        out = REPO / 'experiments' / 'ranker_linear.json'
        out.write_text(json.dumps({
            'features': names, 'w': (-ww).tolist(),
            'mu': mu.tolist(), 'sd': sd.tolist(),
            'lower_is_better': True,
            'margin': args.margin, 'l2': args.l2,
        }, indent=1))
        print(f'\n线性排序器 -> {out}')


if __name__ == '__main__':
    main()
