#!/usr/bin/env python3
"""B 轨：用模型做「多次扰动采样 + proxy 选择」，替代低预算 SA。

动机
----
A 轨在测试时可以把 SA 迭代砍掉换速度。此时最终质量主要由「构造候选 + 选择」
决定；候选选择诊断（diag_candidate_selection.py）显示 proxy 对构造候选的排序
很准（秩相关中位 0.995），所以值得试：

  1. 用当前模型对每个案例采样 K 个扰动预测（中心 + 形状）；
  2. 每个预测跑一次 v2 构造（clock_scale 很大 → SA 关闭）；
  3. 用 v2 内部 proxy 选最好的一个（不需要 GT）；
  4. 与单次无扰动、以及 oracle best-of-K 对比。

如果 proxy 选出的 best-of-K 显著优于单次，则 B 轨的贡献是「ML 采样器」，
A 轨只需要暴露多候选接口，不需要额外搜索预算。

用法
----
  .venv/bin/python experiments/ensemble_prediction.py --limit-per-n 1 --k 4 --sigma 0.08
  .venv/bin/python experiments/ensemble_prediction.py --limit-per-n 4 --k 4 --sigma 0.15
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'ml_baseline'))
sys.path.insert(0, str(REPO / 'iccad2026contest'))
sys.path.insert(0, str(REPO / 'experiments'))

import tune_eval as TE                                      # noqa: E402
import budget_curve as BC                                   # noqa: E402
from iccad2026_evaluate import evaluate_solution             # noqa: E402

DIAG_OPT = REPO / 'experiments' / 'diag_v2_candidates.py'
NOISE = {'c': None, 'r': None}


def official_cost(s, positions):
    tp = [tuple(r) for r in s['tp'].tolist()]
    m = evaluate_solution(
        {'positions': positions, 'runtime': 1.0}, s['baseline'],
        s['con'], s['b2b'], s['p2b'], s['pins'], s['area'], tp,
        median_runtime=1.0)
    return float(m.cost), bool(m.is_feasible)


def weighted(vals, ns):
    w = np.exp(np.array(ns) / 12.0)
    return float((np.array(vals) * w).sum() / w.sum())


def bootstrap_ci(d, w, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d)
    w = np.asarray(w)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(d), len(d))
        boots.append((d[idx] * w[idx]).sum() / w[idx].sum())
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run_solve(opt, mod, s):
    mod.DIAG_CANDS.clear()
    mod.DIAG_ENABLED = True
    t0 = time.time()
    pos = opt.solve(s['n'], s['area'], s['b2b'], s['p2b'], s['pins'],
                    s['con'], s['tp'])
    dt = time.time() - t0
    proxy = getattr(mod, 'DIAG_LAST_PROXY', None)
    cost, feas = official_cost(s, pos)
    return {'cost': cost, 'feasible': feas, 'proxy': proxy,
            'solve_s': dt, 'positions': pos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--sigma', type=float, default=0.08,
                    help='中心扰动标准差（归一化坐标）')
    ap.add_argument('--sigma-r', type=float, default=0.10,
                    help='log 长宽比扰动标准差')
    ap.add_argument('--scale', type=float, default=1e6,
                    help='虚拟时钟；1e6 等价于关闭 SA（只做构造）')
    ap.add_argument('--limit-per-n', type=int, default=1)
    ap.add_argument('--manifest', default=str(TE.DEFAULT_MANIFEST))
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--tag', default=None)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(args.manifest).read_text())
    entries = man['entries']
    kept, cnt = [], defaultdict(int)
    for e in entries:
        if cnt[e['n']] < args.limit_per_n:
            kept.append(e)
            cnt[e['n']] += 1
    entries = kept
    tag = args.tag or f'ensemble_k{args.k}_s{args.sigma:g}_n{len(entries)}'
    print(f'样例 {len(entries)}；K={args.k}；sigma={args.sigma}；'
          f'scale={args.scale}；tag={tag}', flush=True)

    opt, mod = TE.load_optimizer(str(DIAG_OPT))
    if args.scale != 1:
        mod.time = BC.FastClock(args.scale)

    # 打补丁：patched predict 用当前 NOISE（每次 solve 前设置）
    import my_optimizer as v1mod                            # noqa: E402
    orig_predict = v1mod.predict

    def noisy_predict(area, con, b2b, p2b, pins):
        c, r = orig_predict(area, con, b2b, p2b, pins)
        if NOISE['c'] is not None:
            c = np.clip(c + NOISE['c'], 0.02, 0.98)
            r = r + NOISE['r']
        return c, r

    v1mod.predict = noisy_predict

    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        s = TE.load_sample(REPO, e['shard'], e['layout'])
        n = s['n']

        # 单次无扰动（SA 关闭）
        NOISE['c'], NOISE['r'] = None, None
        single = run_solve(opt, mod, s)

        # K 次扰动采样
        cands = []
        for k in range(args.k):
            NOISE['c'] = rng.normal(0.0, args.sigma, size=(n, 2))
            NOISE['r'] = rng.normal(0.0, args.sigma_r, size=n)
            cands.append(run_solve(opt, mod, s))
        NOISE['c'], NOISE['r'] = None, None

        valid = [c for c in cands if c['proxy'] is not None and c['feasible']]
        if valid:
            proxy_pick = min(valid, key=lambda c: c['proxy'])
        else:
            proxy_pick = min(cands, key=lambda c: c['cost'])
        oracle_pick = min(cands, key=lambda c: c['cost'])

        rows.append({
            'key': f'{e["shard"]}#{e["layout"]}', 'n': n,
            'worker': e['worker'],
            'single_cost': single['cost'], 'single_proxy': single['proxy'],
            'single_solve_s': single['solve_s'],
            'proxy_cost': proxy_pick['cost'],
            'proxy_proxy': proxy_pick['proxy'],
            'oracle_cost': oracle_pick['cost'],
            'k_costs': [c['cost'] for c in cands],
            'k_proxies': [c['proxy'] for c in cands],
            'k_solve_s': [c['solve_s'] for c in cands],
            'n_valid': len(valid),
        })
        if i % 10 == 0 or i == len(entries):
            el = time.time() - t0
            print(f'  {i}/{len(entries)}  {el:.0f}s '
                  f'(eta {el / i * (len(entries) - i):.0f}s)', flush=True)

    out = outdir / f'{tag}.json'
    out.write_text(json.dumps({'tag': tag, 'k': args.k, 'sigma': args.sigma,
                               'sigma_r': args.sigma_r,
                               'clock_scale': args.scale, 'rows': rows},
                              indent=1))

    ns = [r['n'] for r in rows]
    single = np.array([r['single_cost'] for r in rows])
    prox = np.array([r['proxy_cost'] for r in rows])
    oracle = np.array([r['oracle_cost'] for r in rows])
    print(f'\n=== {tag}：{len(rows)} 个案例 ===')
    print(f'  单次无扰动      mean {single.mean():.4f}  '
          f'weighted {weighted(single, ns):.4f}')
    print(f'  best-of-{args.k} proxy  mean {prox.mean():.4f}  '
          f'weighted {weighted(prox, ns):.4f}')
    print(f'  best-of-{args.k} oracle mean {oracle.mean():.4f}  '
          f'weighted {weighted(oracle, ns):.4f}')
    w = np.exp(np.array(ns) / 12.0)
    for name, v in [('proxy', prox), ('oracle', oracle)]:
        d = v - single
        lo, hi = bootstrap_ci(d, w)
        print(f'  {name} - single: weighted {np.mean(d * w) / w.mean():+.4f} '
              f'CI [{lo:+.4f},{hi:+.4f}]  '
              f'更好 {int((d < -1e-9).sum())}/{len(d)}')
    print(f'  平均单次耗时 {np.mean([r["single_solve_s"] for r in rows]):.3f}s；'
          f'K 次总耗时 '
          f'{np.mean([sum(r["k_solve_s"]) for r in rows]):.3f}s')
    print(f'  有效扰动候选比例 '
          f'{np.mean([r["n_valid"] / args.k for r in rows]):.2f}')
    print(f'\n逐案例结果: {out}')


if __name__ == '__main__':
    main()
