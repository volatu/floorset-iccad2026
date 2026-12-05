#!/usr/bin/env python3
"""诊断：v2 构造阶段「proxy 选候选」与「官方 cost 最优候选」的差距。

背景
----
低预算下 SA 几乎不改变布局（B2 budget curve），最终质量主要由构造层决定。
v2 用内部 proxy 在若干可行构造候选（v1 base / cluster-first / predicted
start / ribbon / rigid / pred-order）中挑选；若 proxy 排序与官方 cost 不一致，
则存在一个 B 轨可攻的「学习式候选排序器」杠杆。

做法
----
使用 `experiments/diag_v2_candidates.py`（v2 的诊断副本，默认不影响主线），
它在 `_polish` 里记录每个可行候选的 (proxy, layout)。本脚本对每个案例：
  1. 跑一次 v2（虚拟时钟压缩 SA 预算，默认 k=64）；
  2. 用官方 `evaluate_solution` 给每个候选算官方 cost；
  3. 比较 final / proxy-best / official-best。

输出（JSON）逐案例保存，便于后续训练排序器或做配对统计。

用法
----
  .venv/bin/python experiments/diag_candidate_selection.py --limit-per-n 2 --scale 64
  .venv/bin/python experiments/diag_candidate_selection.py --limit-per-n 4 --scale 64
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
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
CONSTRUCTION_TYPES = ('v1', 'base', 'cluster_first', 'pred_start', 'cand')


def as_positions(cand):
    """把 (x,y,w,h) 数组或 list[tuple] 统一成 list[tuple[float]]。"""
    if isinstance(cand, np.ndarray):
        return [(float(cand[0, i]), float(cand[1, i]),
                 float(cand[2, i]), float(cand[3, i]))
                for i in range(cand.shape[1])]
    return [(float(p[0]), float(p[1]), float(p[2]), float(p[3])) for p in cand]


def official_cost(s, positions):
    tp = [tuple(r) for r in s['tp'].tolist()]
    m = evaluate_solution(
        {'positions': positions, 'runtime': 1.0}, s['baseline'],
        s['con'], s['b2b'], s['p2b'], s['pins'], s['area'], tp,
        median_runtime=1.0)
    return float(m.cost), bool(m.is_feasible)


def spearman(a, b):
    """秩相关（无 scipy 依赖）。"""
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math_sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else None


def math_sqrt(v):
    return float(np.sqrt(max(float(v), 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=float, default=64.0)
    ap.add_argument('--limit-per-n', type=int, default=2)
    ap.add_argument('--manifest', default=str(TE.DEFAULT_MANIFEST))
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--tag', default='diag_cand_k64')
    ap.add_argument('--optimizer', default=str(DIAG_OPT))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(args.manifest).read_text())
    entries = man['entries']
    if args.limit_per_n:
        kept, cnt = [], defaultdict(int)
        for e in entries:
            if cnt[e['n']] < args.limit_per_n:
                kept.append(e)
                cnt[e['n']] += 1
        entries = kept
    print(f'样例 {len(entries)}；clock_scale={args.scale}；'
          f'优化器 {args.optimizer}', flush=True)

    opt, mod = TE.load_optimizer(args.optimizer)
    if not hasattr(mod, 'DIAG_CANDS'):
        raise SystemExit('优化器没有 DIAG_CANDS 钩子；请使用 diag_v2_candidates.py')
    if args.scale != 1:
        mod.time = BC.FastClock(args.scale)
    mod.DIAG_ENABLED = True

    rows = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        s = TE.load_sample(REPO, e['shard'], e['layout'])
        mod.DIAG_CANDS.clear()
        t_solve = time.time()
        final = opt.solve(s['n'], s['area'], s['b2b'], s['p2b'], s['pins'],
                          s['con'], s['tp'])
        solve_s = time.time() - t_solve

        cands = []
        for item in list(mod.DIAG_CANDS):
            if len(item) != 6:
                continue
            ctype, proxy, cx, cy, cw, ch = item
            pos = as_positions(np.stack([cx, cy, cw, ch], 0))
            cost, feas = official_cost(s, pos)
            cands.append({'type': ctype,
                          'proxy': None if proxy is None else float(proxy),
                          'cost': cost, 'feasible': feas})

        final_cost, final_feas = official_cost(s, final)
        constr = [c for c in cands if c['type'] in CONSTRUCTION_TYPES
                  and c['feasible'] and c['proxy'] is not None]
        if not constr:
            continue
        best = min(constr, key=lambda c: c['cost'])
        proxy_best = min(constr, key=lambda c: c['proxy'])
        rho = spearman([c['proxy'] for c in constr], [c['cost'] for c in constr])
        rows.append({
            'key': f'{e["shard"]}#{e["layout"]}', 'n': e['n'],
            'worker': e['worker'], 'solve_s': solve_s,
            'final_cost': final_cost, 'final_feasible': final_feas,
            'best_cost': best['cost'], 'best_type': best['type'],
            'proxy_best_cost': proxy_best['cost'],
            'proxy_best_type': proxy_best['type'],
            'proxy_best_proxy': proxy_best['proxy'],
            'proxy_best_official_rank': sorted(c['cost'] for c in constr).index(
                proxy_best['cost']) if len(constr) > 1 else 0,
            'n_cands': len(constr), 'rho': rho,
            'cands': cands,
        })
        if i % 25 == 0 or i == len(entries):
            el = time.time() - t0
            print(f'  {i}/{len(entries)}  {el:.0f}s '
                  f'(eta {el / i * (len(entries) - i):.0f}s)', flush=True)

    out = outdir / f'{args.tag}.json'
    out.write_text(json.dumps({'tag': args.tag, 'clock_scale': args.scale,
                               'optimizer': args.optimizer, 'rows': rows},
                              indent=1))

    # ---------------- summary ----------------
    print(f'\n=== {args.tag}：{len(rows)} 个案例 ===')
    final = np.array([r['final_cost'] for r in rows])
    best = np.array([r['best_cost'] for r in rows])
    prox = np.array([r['proxy_best_cost'] for r in rows])
    gap_best = final - best
    gap_prox = final - prox
    print(f'  final 均值            {final.mean():.4f}')
    print(f'  官方最优候选 均值     {best.mean():.4f}   （选择上限）')
    print(f'  proxy 选中候选 均值   {prox.mean():.4f}')
    print(f'  final - 官方最优      {gap_best.mean():+.4f}  '
          f'(中位 {np.median(gap_best):+.4f}, >0.05 案例 '
          f'{int((gap_best > 0.05).sum())}/{len(rows)})')
    print(f'  final - proxy 选中    {gap_prox.mean():+.4f}')
    exact_best = sum(abs(r['final_cost'] - r['best_cost']) < 1e-9 for r in rows)
    exact_prox = sum(abs(r['proxy_best_cost'] - r['best_cost']) < 1e-9
                     for r in rows)
    print(f'  final == 官方最优      {exact_best}/{len(rows)}')
    print(f'  proxy 选中 == 官方最优 {exact_prox}/{len(rows)}')
    print(f'  proxy best 的官方排名 均值 '
          f'{np.mean([r["proxy_best_official_rank"] for r in rows]):.2f} '
          f'(0=最优)')
    rhos = [r['rho'] for r in rows if r['rho'] is not None]
    print(f'  案例内 proxy/cost 秩相关 中位 '
          f'{np.median(rhos) if rhos else float("nan"):+.3f}')
    print(f'  候选类型分布: '
          f'{dict(Counter(c["type"] for r in rows for c in r["cands"]))}')
    print('\n  --- 按块数分桶 ---')
    for lo in range(20, 121, 10):
        rs = [r for r in rows if lo <= r['n'] < lo + 10]
        if not rs:
            continue
        f = np.array([r['final_cost'] for r in rs])
        b = np.array([r['best_cost'] for r in rs])
        p = np.array([r['proxy_best_cost'] for r in rs])
        print(f'    n={lo:3d}-{lo+9:<3d} N={len(rs):3d} '
              f'final={f.mean():.3f} best={b.mean():.3f} '
              f'proxy={p.mean():.3f} gap={np.mean(f - b):+.3f}')
    print(f'\n逐案例结果: {out}')


if __name__ == '__main__':
    main()
