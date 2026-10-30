#!/usr/bin/env python3
"""ML 初值 × v2 预算：低预算下"更好的预测"还值不值钱？

背景（B2.0 之后的关键追问）
--------------------------
B2.0 在 v1 流水线、**满预算**下测出：把预测中心换成 GT 中心，端到端无差别。
但 v2 是"9.5 s 搜索"的选手；如果预算被砍到 1/5~1/10，**初值质量可能重新变得重要**。
若"低预算下 oracle 初值显著更好、满预算下无差别"，则 ML 的价值是**预算相关**的，
摊销推理就成立：用更好的预测换掉搜索时间。

做法
----
v2 通过 `v1.predict` 取模型输出（`import my_optimizer as v1`），所以补丁打在
`sys.modules['my_optimizer']` 上即可，**不改 v2、也不改 v1 的源码**：

  init=model         现状 checkpoint
  init=oracle_center  GT 中心（按 GT bbox 归一化），其余不变
  init=none          CKPT 指向不存在 → v1 走启发式兜底（引脚质心 + 方形）

预算仍用虚拟时钟（`mod.time` 加速 k 倍，见 experiments/budget_curve.py）。
输出与 budget_curve 同目录，带 beta 校准。

用法：
  .venv/bin/python experiments/init_x_budget.py --scale 8 --init model
  .venv/bin/python experiments/init_x_budget.py --scale 8 --init oracle_center
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'ml_baseline'))
sys.path.insert(0, str(REPO / 'iccad2026contest'))
sys.path.insert(0, str(REPO / 'experiments'))

import tune_eval as TE                                      # noqa: E402
import budget_curve as BC                                   # noqa: E402

ORACLE = {'center': None, 'logr': None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=float, default=8.0)
    ap.add_argument('--init', choices=['model', 'oracle_center', 'oracle_shape',
                                       'oracle_both', 'none'],
                    default='model')
    ap.add_argument('--manifest', default=str(TE.DEFAULT_MANIFEST))
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--limit-per-n', type=int, default=0)
    ap.add_argument('--tag', help='结果文件名（默认 init_<variant>_k<scale>）')
    ap.add_argument('--optimizer', default='my_optimizer_v2.py',
                    help='相对 iccad2026contest/ 或仓库根的文件名')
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

    opt_path = Path(args.optimizer)
    if not opt_path.is_absolute():
        cand = REPO / 'iccad2026contest' / opt_path
        opt_path = cand if cand.exists() else REPO / opt_path
    opt, mod = TE.load_optimizer(str(opt_path))
    if args.scale != 1:
        mod.time = BC.FastClock(args.scale)

    # 关键：v2 通过 `import my_optimizer as v1` 取模型，所以打补丁在 sys.modules 上
    import my_optimizer as v1mod                            # noqa: E402
    if args.init == 'none':
        v1mod.CKPT = Path('/nonexistent/disabled.pt')
        v1mod._MODEL_CACHE = {'net': None, 'tried': False}
        v1mod._load_model()                                  # 触发 fallback 缓存
    elif args.init in ('oracle_center', 'oracle_shape', 'oracle_both'):
        orig = v1mod.predict

        def oracle_predict(area, con, b2b, p2b, pins):
            c, r = orig(area, con, b2b, p2b, pins)
            if args.init in ('oracle_center', 'oracle_both'):
                c = ORACLE['center']
            if args.init in ('oracle_shape', 'oracle_both'):
                r = ORACLE['logr']
            return c, r

        v1mod.predict = oracle_predict

    print(f'init={args.init}  clock_scale={args.scale}  样例={len(entries)}', flush=True)
    rows = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        s = TE.load_sample(REPO, e['shard'], e['layout'])
        ORACLE['center'] = s['gt_center'].numpy()
        ORACLE['logr'] = s['gt_logr'].numpy()
        r = TE.run_one(opt, s)
        r['key'] = f'{e["shard"]}#{e["layout"]}'
        r['n'] = e['n']
        r['worker'] = e['worker']
        rows.append(r)
        if i % 25 == 0 or i == len(entries):
            el = time.time() - t0
            print(f'  {i}/{len(entries)}  {el:.0f}s (eta '
                  f'{el / i * (len(entries) - i):.0f}s)', flush=True)

    tag = args.tag or f'init_{args.init}_k{args.scale:g}'
    out = outdir / f'{tag}.json'
    out.write_text(json.dumps({'tag': tag, 'init': args.init,
                               'clock_scale': args.scale,
                               'n_samples': len(rows), 'rows': rows}, indent=1))
    c = BC.calibrate(rows)
    print(f'\n=== {tag} ===')
    print(f'  中位耗时 {c["t_med"]:.2f}s | R中位 {c["r_med"]:.2f} | '
          f'adj中位 {c["adj_med"]:.2f} | 本地total {c["local_total"]:.4f} | '
          f'beta校准 {c["cal_total"]:.4f}')
    print(f'  -> {out}')


if __name__ == '__main__':
    main()
