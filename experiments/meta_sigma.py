#!/usr/bin/env python3
"""元标签 σ 预测器：用实例特征预测“哪个采样尺度最划算”。

数据来自已有的 σ 网格（K=6 并行采样，每案例 5 个 σ）。标签是下游
proxy 选择后的官方 cost（也可用 oracle cost），目标不是分类 σ*，而是
回归“相对 σ=0.02 的 cost 差”，再取预测最优 σ——这样 5 个点都参与训练，
比只学 argmin 更省样本。

当前阶段只做可行性检查：5 折交叉验证，比较
  - 固定 σ=0.02
  - per-case oracle σ（上限）
  - ridge 元模型（OOF）
  - 按 n 分桶查表（OOF）
若 ridge 相对固定 σ 没有稳定改善，就不值得扩数据/上线。

用法：
  .venv/bin/python experiments/meta_sigma.py --target proxy
  .venv/bin/python experiments/meta_sigma.py --target oracle --alpha 10
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'ml_baseline'))
sys.path.insert(0, str(REPO / 'iccad2026contest'))
sys.path.insert(0, str(REPO / 'experiments'))

import tune_eval as TE                                      # noqa: E402

GRID = [0.02, 0.03, 0.05, 0.08, 0.12]
BUCKETS = [(21, 39), (40, 59), (60, 79), (80, 99), (100, 120)]


def load_sigma_rows(outdir):
    """选所有 σ 都存在的最大批量（如 n400），避免混用不同批次的种子。"""
    per = {}
    for f in glob.glob(str(outdir / 'psample_s0.*_n*_proxies.json')):
        name = Path(f).name
        sig = float(name.split('psample_s')[1].split('_')[0])
        rows = json.loads(Path(f).read_text())['rows']
        per.setdefault(sig, {})[len(rows)] = rows
    sigs = sorted(per)
    sizes = set.intersection(*[set(d) for d in per.values()])
    size = max(sizes)
    data = {s: {r['key']: r for r in per[s][size]} for s in sigs}
    keys = sorted(set.intersection(*[set(d) for d in data.values()]))
    return data, sigs, keys


def proxy_pick(r):
    cand = [(float(p), c) for p, c in zip(r['k_proxies'], r['k_costs'])
            if p is not None]
    if r['single_proxy'] is not None:
        cand.append((float(r['single_proxy']), r['single_cost']))
    return min(cand)[1] if cand else min(r['k_costs'])


def oracle_pick(r):
    return min([r['single_cost']] + list(r['k_costs']))


def case_features(s):
    """只用推理时可获得的输入 + 模型预测，不含任何 GT 布局信息。"""
    import my_optimizer as v1
    area = np.asarray(s['area'], dtype=float)
    con = np.asarray(s['con'], dtype=float)
    b2b = np.asarray(s['b2b'], dtype=float)
    p2b = np.asarray(s['p2b'], dtype=float)
    pins = np.asarray(s['pins'], dtype=float)
    n = len(area)

    fixed = con[:, 0] != 0
    pre = con[:, 1] != 0
    mib = con[:, 2]
    clus = con[:, 3]
    bc = con[:, 4].astype(int)
    bnd = bc != 0

    cl_ids = np.unique(clus[clus > 0])
    cl_sizes = [int((clus == g).sum()) for g in cl_ids]
    mib_ids = np.unique(mib[mib > 0])
    mib_sizes = [int((mib == g).sum()) for g in mib_ids]

    # 去掉 padding 边（-1），否则结构特征会被样本长度污染
    bv = b2b[(b2b[:, 0] >= 0) & (b2b[:, 1] >= 0) &
             (b2b[:, 0] < n) & (b2b[:, 1] < n)] if len(b2b) else b2b
    pe = p2b[(p2b[:, 0] >= 0) & (p2b[:, 1] >= 0) &
             (p2b[:, 1] < n)] if len(p2b) else p2b
    bsum = float(bv[:, 2].sum()) if len(bv) else 0.0
    psum = float(pe[:, 2].sum()) if len(pe) else 0.0
    deg = np.zeros(n)
    for i, j, _ in bv:
        deg[int(i)] += 1
        deg[int(j)] += 1

    pin_span = [0.0, 0.0]
    if len(pins):
        pinv = pins[(pins[:, 0] >= 0)]
        if len(pinv):
            span = pinv.max(0) - pinv.min(0)
            pin_span = [float(max(span[0], 1.0)), float(max(span[1], 1.0))]

    center, logr = v1.predict(area.astype(np.float32), con.astype(np.float32),
                              b2b.astype(np.float32), p2b.astype(np.float32),
                              pins.astype(np.float32))
    soft = ~fixed & ~pre
    c_soft = center[soft] if soft.any() else center
    a_soft = logr[soft] if soft.any() else logr

    # 预测布局的廉价代理指标：不跑 packing，只用 center/logr 估计
    est = math.sqrt(max(float(area.sum()), 1e-6))
    rr = np.clip(np.exp(logr), 0.05, 20.0)
    ww = np.sqrt(np.maximum(area, 1e-6) * rr)
    hh = np.sqrt(np.maximum(area, 1e-6) / rr)
    px = center[:, 0] * est
    py = center[:, 1] * est
    x0, x1 = px - ww / 2, px + ww / 2
    y0, y1 = py - hh / 2, py + hh / 2
    pred_w = float(x1.max() - x0.min())
    pred_h = float(y1.max() - y0.min())
    pred_area = pred_w * pred_h
    hp = 0.0
    for i, j, wt in bv:
        i, j = int(i), int(j)
        hp += wt * (abs((px[i] + ww[i] / 2) - (px[j] + ww[j] / 2))
                    + abs((py[i] + hh[i] / 2) - (py[j] + hh[j] / 2)))
    base_hpwl = float(s['baseline']['hpwl_baseline'])
    base_area = float(s['baseline']['area_baseline'])
    spreads = []
    for g in cl_ids:
        mem = np.where(clus == g)[0]
        if len(mem) >= 2:
            cg = center[mem].mean(0)
            spreads.append(float(np.linalg.norm(center[mem] - cg, axis=1).mean()))

    feats = {
        'n': n, 'log_n': math.log(n),
        'log_area': math.log(max(float(area.sum()), 1e-6)),
        'area_cv': float(area.std() / max(area.mean(), 1e-9)),
        'area_max_ratio': float(area.max() / max(area.mean(), 1e-9)),
        'fixed_frac': float(fixed.mean()),
        'pre_frac': float(pre.mean()),
        'mib_frac': float((mib > 0).mean()),
        'cluster_frac': float((clus > 0).mean()),
        'boundary_frac': float(bnd.mean()),
        'multi_boundary_frac': float(((bc & (bc - 1)) != 0).mean()),
        'n_clusters': len(cl_ids),
        'cluster_size_mean': float(np.mean(cl_sizes)) if cl_sizes else 0.0,
        'cluster_size_max': float(np.max(cl_sizes)) if cl_sizes else 0.0,
        'n_mib_groups': len(mib_ids),
        'mib_size_mean': float(np.mean(mib_sizes)) if mib_sizes else 0.0,
        'b2b_edges': len(bv),
        'b2b_w_sum': bsum,
        'b2b_w_mean': bsum / max(len(bv), 1),
        'b2b_w_max': float(bv[:, 2].max()) if len(bv) else 0.0,
        'b2b_deg_mean': float(deg.mean()),
        'b2b_deg_max': float(deg.max()),
        'p2b_edges': len(pe),
        'p2b_w_sum': psum,
        'p2b_w_mean': psum / max(len(pe), 1),
        'n_pins': len(pins),
        'pin_log_aspect': math.log(pin_span[0] / pin_span[1]),
        'pred_std_x': float(c_soft[:, 0].std()),
        'pred_std_y': float(c_soft[:, 1].std()),
        'pred_edge_frac': float(((c_soft < 0.1) | (c_soft > 0.9)).mean()),
        'pred_aspect_std': float(a_soft.std()),
        'pred_aspect_absmean': float(np.abs(a_soft).mean()),
        'hpwl_ratio': hp / max(base_hpwl, 1e-6),
        'pred_area_ratio': pred_area / max(base_area, 1e-6),
        'pred_log_aspect': math.log(max(pred_w, 1e-6) / max(pred_h, 1e-6)),
        'cluster_spread_mean': float(np.mean(spreads)) if spreads else 0.0,
        'cluster_spread_max': float(np.max(spreads)) if spreads else 0.0,
    }
    # n 分桶 one-hot：让线性模型能表达“桶内不同策略”
    for lo, hi in BUCKETS:
        feats[f'is_n_{lo}_{hi}'] = 1.0 if lo <= n <= hi else 0.0
    return feats


def fit_ridge(X, Y, w, alpha):
    """加权多输出 ridge；X 已标准化，Y 为相对 0.02 的 cost 差。"""
    sw = np.sqrt(w)[:, None]
    Xw = X * sw
    Yw = Y * sw
    A = Xw.T @ Xw + alpha * np.eye(X.shape[1])
    B = Xw.T @ Yw
    return np.linalg.solve(A, B)


def cv_predict(X, Y, w, folds, alpha, select_k=0):
    pred = np.zeros_like(Y)
    for tr, te in folds:
        mu = X[tr].mean(0)
        sd = X[tr].std(0)
        sd[sd < 1e-9] = 1.0
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd
        sel = np.arange(X.shape[1])
        if 0 < select_k < X.shape[1]:
            sw = w[tr]
            Xc = Xtr - (Xtr * sw[:, None]).sum(0) / sw.sum()
            Yc = Y[tr] - (Y[tr] * sw[:, None]).sum(0) / sw.sum()
            num = (Xc * sw[:, None]).T @ Yc
            den = np.sqrt(((Xc ** 2 * sw[:, None]).sum(0))[:, None]
                          * ((Yc ** 2 * sw[:, None]).sum(0))[None, :])
            corr = num / np.maximum(den, 1e-12)
            score = np.nanmean(np.abs(corr), axis=1)
            sel = np.argsort(-score)[:select_k]
        b = fit_ridge(Xtr[:, sel], Y[tr], w[tr], alpha)
        pred[te] = Xte[:, sel] @ b
    return pred


def make_folds(ns, k=5, offset=0):
    """按 n 分层后随机打乱，再轮转分配；offset 作为随机种子。"""
    rng = np.random.default_rng(offset)
    order = []
    for nval in np.unique(ns):
        idx = np.where(ns == nval)[0]
        rng.shuffle(idx)
        order.extend(int(i) for i in idx)
    folds = [[] for _ in range(k)]
    for pos, idx in enumerate(order):
        folds[pos % k].append(idx)
    out = []
    for i in range(k):
        te = np.array(folds[i], dtype=int)
        tr = np.array([j for f in range(k) if f != i for j in folds[f]],
                      dtype=int)
        out.append((tr, te))
    return out


def wmean(vals, ns):
    w = np.exp(ns / 12.0)
    return float((np.asarray(vals) * w).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--target', choices=['proxy', 'oracle'], default='proxy')
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--select-k', type=int, default=0,
                    help='每折内按加权相关选前 k 个特征；0 表示全用')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    data, sigs, keys = load_sigma_rows(outdir)
    print(f'σ 网格 {sigs}；共同案例 {len(keys)}', flush=True)

    pick = proxy_pick if args.target == 'proxy' else oracle_pick
    C = np.array([[pick(data[s][k]) for s in sigs] for k in keys])
    ns = np.array([data[sigs[0]][k]['n'] for k in keys])

    feats = []
    for i, k in enumerate(keys, 1):
        shard, layout = k.split('#')
        s = TE.load_sample(REPO, shard, int(layout))
        feats.append(case_features(s))
        if i % 25 == 0 or i == len(keys):
            print(f'  特征 {i}/{len(keys)}', flush=True)
    names = sorted(feats[0])
    X = np.array([[f[n] for n in names] for f in feats], dtype=float)

    ref = sigs.index(0.02)
    alt = [j for j in range(len(sigs)) if j != ref]
    Y = (C - C[:, [ref]])[:, alt]
    w = np.exp(ns / 12.0)
    fixed = C[:, ref]
    orc = C.min(1)
    best_fixed = int(np.argmin([wmean(C[:, j], ns) for j in range(len(sigs))]))

    taus = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
    model_costs = {t: [] for t in taus}
    bucket_costs = []
    pooled_choice, pooled_pred = None, None

    for rep in range(args.repeats):
        folds = make_folds(ns, args.folds, offset=rep)
        pred = cv_predict(X, Y, w, folds, args.alpha, args.select_k)
        for t in taus:
            gain = np.maximum(0.0, -pred.min(1))
            choice = np.where(gain > t, np.argmin(pred, 1) + 1, 0)
            sig_idx = np.array([ref if c == 0 else alt[c - 1] for c in choice])
            cc = C[np.arange(len(keys)), sig_idx]
            model_costs[t].append(wmean(cc, ns))
            if t == 0.0:
                pooled_choice, pooled_pred = sig_idx, pred
        # 按 n 分桶查表（每折训练集选桶内最优 σ）
        cost_bucket = np.zeros(len(keys))
        for tr, te in folds:
            for lo, hi in BUCKETS:
                tr_b = tr[(ns[tr] >= lo) & (ns[tr] <= hi)]
                te_b = te[(ns[te] >= lo) & (ns[te] <= hi)]
                if len(tr_b) == 0 or len(te_b) == 0:
                    continue
                wb = np.exp(ns[tr_b] / 12.0)
                means = (C[tr_b] * wb[:, None]).sum(0) / wb.sum()
                cost_bucket[te_b] = C[te_b, int(np.argmin(means))]
        bucket_costs.append(wmean(cost_bucket, ns))
        print(f'  CV 第 {rep + 1}/{args.repeats} 折完成', flush=True)

    print(f'\n=== 元标签可行性（target={args.target}, α={args.alpha}, '
          f'select_k={args.select_k}）===')
    print(f'  固定 σ={sigs[ref]:.2f}           {wmean(fixed, ns):.4f}')
    print(f'  全局最优固定 σ={sigs[best_fixed]:.2f}（乐观） '
          f'{wmean(C[:, best_fixed], ns):.4f}')
    print(f'  per-case oracle σ（上限）    {wmean(orc, ns):.4f}')
    for t in taus:
        v = np.array(model_costs[t])
        print(f'  ridge OOF τ={t:<5.3f}          {v.mean():.4f}'
              f' ± {v.std():.4f}')
    print(f'  n 分桶查表 OOF               {np.mean(bucket_costs):.4f}'
          f' ± {np.std(bucket_costs):.4f}')

    best_t = min(taus, key=lambda t: np.mean(model_costs[t]))
    print(f'  -> 最优 abstain τ={best_t}; 相对固定 σ=0.02 '
          f'{np.mean(model_costs[best_t]) - wmean(fixed, ns):+.4f}')
    from collections import Counter
    print('  预测 σ 分布 (τ=0):',
          Counter(np.round([sigs[j] for j in pooled_choice], 3).tolist()))
    oracle_sig = [sigs[int(np.argmin(C[i]))] for i in range(len(keys))]
    print('  oracle σ 分布:',
          Counter(np.round(oracle_sig, 3).tolist()))
    hit = sum(abs(sigs[pooled_choice[i]] - oracle_sig[i]) < 1e-9
              for i in range(len(keys)))
    print(f'  预测 σ 命中 oracle: {hit}/{len(keys)}')

    # 线性模型里权重最大的特征（标准化后，全数据）
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    b = fit_ridge((X - mu) / sd, Y, w, args.alpha)
    imp = np.abs(b).sum(1)
    order = np.argsort(-imp)[:10]
    print('  ridge 重要特征:',
          ', '.join(f'{names[i]}({imp[i]:.2f})' for i in order))

    out = outdir / 'meta_sigma_dataset.json'
    out.write_text(json.dumps({
        'grid': sigs, 'keys': keys, 'features': names,
        'X': X.tolist(), 'costs': C.tolist(), 'n': ns.tolist(),
        'oof_choice': [sigs[j] for j in pooled_choice],
        'oof_pred': pooled_pred.tolist(),
        'best_tau': best_t,
        'cv_scores': {str(t): model_costs[t] for t in taus},
    }, indent=1))
    print(f'  -> {out}')


if __name__ == '__main__':
    main()
