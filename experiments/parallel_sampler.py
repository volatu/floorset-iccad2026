#!/usr/bin/env python3
"""并行采样原型：K 个模型扰动预测 → 并行构造 → proxy 选择。

背景
----
A 轨把单次 solve 压到 ~0.34s（steps=100）后，速度项不再主导；其设计文档
计划用 `FLOORSET_RESTARTS = cpu_count()` 做并行 multi-start。B 轨的贡献是
提供**多样化的 ML 初值**：对每个案例采样 K 个扰动预测，分别跑一次快速构造，
再用 v2 内部 proxy 选最好。若在 6 核上并行，墙钟 ≈ 单次解，质量接近
best-of-K。

本原型用于测量：
  - 单次无扰动 vs 并行 best-of-K 的官方 cost；
  - 并行墙钟（持久 Pool 的每案例任务组耗时）；
  - proxy 选择相对 oracle best-of-K 的捕获率。

用法
----
  # 100 个分层样本，6 进程，K=6，steps=100
  FLOORSET_SA_STEPS=100 .venv/bin/python experiments/parallel_sampler.py \
      --limit-per-n 1 --k 6 --workers 6 --sigma 0.08

注意：workers>1 时依赖 Linux fork；优化器和样本在父进程预加载后由子进程
COW 继承。每个 worker 内 torch/OMP 单线程，避免超订。
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'ml_baseline'))
sys.path.insert(0, str(REPO / 'iccad2026contest'))
sys.path.insert(0, str(REPO / 'experiments'))

import tune_eval as TE                                      # noqa: E402
import rank_features as RF                                   # noqa: E402
from iccad2026_evaluate import evaluate_solution             # noqa: E402

DIAG_OPT = REPO / 'experiments' / 'diag_v2_new.py'
GF_OPT = REPO / 'experiments' / 'diag_v2_gf_new.py'

# ---- 由父进程预加载、fork 后由子进程继承的全局 ----
SAMPLES = []
OPT = None
MOD = None
OPT2 = None
MOD2 = None
NOISE = {'c': None, 'r': None}


def official_cost(s, positions):
    tp = [tuple(r) for r in s['tp'].tolist()]
    m = evaluate_solution(
        {'positions': positions, 'runtime': 1.0}, s['baseline'],
        s['con'], s['b2b'], s['p2b'], s['pins'], s['area'], tp,
        median_runtime=1.0)
    return float(m.cost), bool(m.is_feasible), m


def worker(task):
    """一个 (样本, k, seed, sigma, sigma_r, variant, cluster_sigma) 任务；
    k=-1 表示无扰动单次。"""
    import torch
    torch.set_num_threads(1)
    os.environ['OMP_NUM_THREADS'] = '1'

    si, k, seed, sigma, sigma_r, variant, cluster_sigma = task
    s = SAMPLES[si]
    n = s['n']
    if k < 0:
        NOISE['c'] = None
        NOISE['r'] = None
    else:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, sigma, size=(n, 2))
        if cluster_sigma > 0:
            clus = s['con'][:, 3]
            for g in np.unique(clus[clus > 0]):
                shift = rng.normal(0.0, cluster_sigma, size=2)
                noise[clus == g] += shift
        NOISE['c'] = noise
        NOISE['r'] = rng.normal(0.0, sigma_r, size=n)

    opt, mod = (OPT2, MOD2) if variant == 1 else (OPT, MOD)
    mod.DIAG_ENABLED = True
    mod.DIAG_LAST_PROXY = None
    t0 = time.time()
    pos = opt.solve(s['n'], s['area'], s['b2b'], s['p2b'], s['pins'],
                    s['con'], s['tp'])
    dt = time.time() - t0
    NOISE['c'] = None
    NOISE['r'] = None
    return si, k, variant, pos, getattr(mod, 'DIAG_LAST_PROXY', None), dt


def load_and_patch(with_groupfirst=False):
    global OPT, MOD, OPT2, MOD2
    OPT, MOD = TE.load_optimizer(str(DIAG_OPT))
    if with_groupfirst:
        OPT2, MOD2 = TE.load_optimizer(str(GF_OPT))
    import my_optimizer as v1mod
    orig = v1mod.predict

    def noisy_predict(area, con, b2b, p2b, pins):
        c, r = orig(area, con, b2b, p2b, pins)
        if NOISE['c'] is not None:
            c = np.clip(c + NOISE['c'], 0.02, 0.98)
            r = r + NOISE['r']
        return c, r

    v1mod.predict = noisy_predict


def weighted(vals, ns):
    w = np.exp(np.array(ns) / 12.0)
    return float((np.array(vals) * w).sum() / w.sum())


def main():
    global SAMPLES
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--sigma', type=float, default=0.08)
    ap.add_argument('--sigma-r', type=float, default=0.10)
    ap.add_argument('--groupfirst', type=int, default=0,
                    help='最后 g 个候选改用 grouping-first 构造（额外候选）')
    ap.add_argument('--cluster-sigma', type=float, default=0.0,
                    help='额外给每个 cluster 施加的整组平移噪声（归一化坐标）')
    ap.add_argument('--dump-features', action='store_true',
                    help='额外保存候选级特征（训练排序器用）')
    ap.add_argument('--limit-per-n', type=int, default=1)
    ap.add_argument('--skip-per-n', type=int, default=0,
                    help='每个 n 跳过前几个案例（分批收集时用）')
    ap.add_argument('--manifest', default=str(TE.DEFAULT_MANIFEST))
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--tag', default=None)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(args.manifest).read_text())
    entries = man['entries']
    kept, cnt = [], defaultdict(int)
    seen = defaultdict(int)
    for e in entries:
        n = e['n']
        idx = seen[n]
        seen[n] += 1
        if idx < args.skip_per_n:
            continue
        if cnt[n] < args.limit_per_n:
            kept.append(e)
            cnt[n] += 1
    entries = kept
    tag = args.tag or f'psample_k{args.k}_w{args.workers}_n{len(entries)}'
    print(f'样例 {len(entries)}；K={args.k}；workers={args.workers}；'
          f'sigma={args.sigma}；steps={os.environ.get("FLOORSET_SA_STEPS","default")}',
          flush=True)

    load_and_patch(args.groupfirst > 0)
    SAMPLES = [TE.load_sample(REPO, e['shard'], e['layout']) for e in entries]
    print(f'样本已加载；样例数 {len(SAMPLES)}', flush=True)

    # 任务：每个样本 k=0..K-1 扰动；最后 g 个用 groupfirst 变体。
    tasks = []
    for si in range(len(SAMPLES)):
        for k in range(args.k):
            variant = 1 if (args.groupfirst and k >= args.k - args.groupfirst) else 0
            tasks.append((si, k, 1000 * si + k + 1, args.sigma, args.sigma_r,
                          variant, args.cluster_sigma))

    t_all = time.time()
    if args.workers <= 1:
        results = [worker((si, -1, 0, args.sigma, args.sigma_r, 0,
                           args.cluster_sigma))
                   for si in range(len(SAMPLES))]
        results += [worker(t) for t in tasks]
        group_time = None
    else:
        ctx = get_context('fork')
        pool = ctx.Pool(args.workers)
        results = []
        group_time = {}
        by_si = defaultdict(list)
        for t in tasks:
            by_si[t[0]].append(t)
        for si in range(len(SAMPLES)):
            # 单次无扰动：父进程（不计入并行组墙钟）
            results.append(worker((si, -1, 0, args.sigma, args.sigma_r, 0,
                                   args.cluster_sigma)))
            t0 = time.time()
            res = pool.map(worker, by_si[si], chunksize=1)
            group_time[si] = time.time() - t0
            results.extend(res)
            if (si + 1) % 10 == 0:
                print(f'  {si + 1}/{len(SAMPLES)}  '
                      f'{time.time() - t_all:.0f}s', flush=True)
        pool.close()
        pool.join()

    # ---- 汇总：official cost / proxy 选择 ----
    rows = []
    cand_rows = []
    for si in range(len(SAMPLES)):
        s = SAMPLES[si]
        single = None
        cands = []
        case_feats = []
        for (rsi, k, variant, pos, proxy, dt) in results:
            if rsi != si:
                continue
            cost, feas, met = official_cost(s, pos)
            item = {'k': k, 'variant': variant, 'cost': cost, 'proxy': proxy,
                    'solve_s': dt, 'feasible': feas}
            if args.dump_features:
                item['feats'] = RF.candidate_features(s, pos, met)
                case_feats.append({'k': k, 'cost': cost, 'proxy': proxy,
                                   'feats': item['feats']})
            if k < 0:
                single = item
            else:
                cands.append(item)
        valid = [c for c in cands if c['proxy'] is not None and c['feasible']]
        normal = [c for c in valid if c['variant'] == 0]
        gf = [c for c in valid if c['variant'] == 1]
        pool = ([single] if single['proxy'] is not None else []) + valid
        normal_pool = ([single] if single['proxy'] is not None else []) + normal
        proxy_pick = min(pool, key=lambda c: c['proxy']) if pool else min(cands, key=lambda c: c['cost'])
        proxy_pick_normal = (min(normal_pool, key=lambda c: c['proxy'])
                             if normal_pool else proxy_pick)
        oracle_pick = min(cands, key=lambda c: c['cost'])
        key = f'{entries[si]["shard"]}#{entries[si]["layout"]}'
        if args.dump_features:
            cand_rows.append({'key': key, 'n': s['n'],
                              'context': RF.case_context(s),
                              'cands': case_feats})
        rows.append({
            'key': key,
            'n': s['n'],
            'single_cost': single['cost'], 'single_proxy': single['proxy'],
            'single_solve_s': single['solve_s'],
            'proxy_cost': proxy_pick['cost'],
            'proxy_cost_normal': proxy_pick_normal['cost'],
            'gf_pick': proxy_pick['variant'] == 1,
            'oracle_cost': oracle_pick['cost'],
            'k_costs': [c['cost'] for c in cands],
            'k_proxies': [c['proxy'] for c in cands],
            'k_variants': [c['variant'] for c in cands],
            'k_solve_s': [c['solve_s'] for c in cands],
            'n_valid': len(valid),
            'parallel_group_s': group_time.get(si) if group_time else None,
        })

    out = outdir / f'{tag}.json'
    out.write_text(json.dumps({'tag': tag, 'k': args.k, 'workers': args.workers,
                               'groupfirst': args.groupfirst,
                               'cluster_sigma': args.cluster_sigma,
                               'sigma': args.sigma, 'rows': rows}, indent=1))
    if args.dump_features:
        cf = outdir / f'{tag}_cands.json'
        cf.write_text(json.dumps({'tag': tag, 'sigma': args.sigma,
                                  'cases': cand_rows}, indent=1))
        print(f'  候选特征 -> {cf}')
    ns = [r['n'] for r in rows]
    single = np.array([r['single_cost'] for r in rows])
    prox = np.array([r['proxy_cost'] for r in rows])
    prox_n = np.array([r['proxy_cost_normal'] for r in rows])
    oracle = np.array([r['oracle_cost'] for r in rows])
    print(f'\n=== {tag}：{len(rows)} 个案例 ===')
    print(f'  单次无扰动      mean {single.mean():.4f}  '
          f'weighted {weighted(single, ns):.4f}')
    print(f'  best-of-{args.k} proxy  mean {prox.mean():.4f}  '
          f'weighted {weighted(prox, ns):.4f}')
    if args.groupfirst:
        print(f'  仅常规候选 proxy   mean {prox_n.mean():.4f}  '
              f'weighted {weighted(prox_n, ns):.4f}')
        print(f'  groupfirst 被选中 {sum(r["gf_pick"] for r in rows)}/{len(rows)}')
    print(f'  best-of-{args.k} oracle mean {oracle.mean():.4f}  '
          f'weighted {weighted(oracle, ns):.4f}')
    w = np.exp(np.array(ns) / 12.0)
    for name, v in [('proxy', prox), ('oracle', oracle)]:
        d = v - single
        print(f'  {name} - single: weighted {np.mean(d * w) / w.mean():+.4f}  '
              f'更好 {int((d < -1e-9).sum())}/{len(d)}')
    if args.groupfirst:
        d = prox - prox_n
        print(f'  +groupfirst vs 常规: weighted {np.mean(d * w) / w.mean():+.4f}  '
              f'更好 {int((d < -1e-9).sum())} 更差 {int((d > 1e-9).sum())}')
    print(f'  平均单次 solve {np.mean([r["single_solve_s"] for r in rows]):.3f}s')
    if group_time:
        g = np.array([r['parallel_group_s'] for r in rows])
        print(f'  并行 K 任务组墙钟: 中位 {np.median(g):.3f}s  '
              f'均值 {g.mean():.3f}s  max {g.max():.3f}s')
    print(f'\n逐案例结果: {out}')


if __name__ == '__main__':
    main()
