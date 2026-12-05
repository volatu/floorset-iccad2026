#!/usr/bin/env python3
"""B2.0 归因/上限实验：ML 信号在端到端 cost 上到底值多少。

在分层调参集上，用 v1（iccad2026contest/my_optimizer.py）流水线跑 5 个变体。
不改仓库里的模型代码，只在评测侧 monkey-patch `my_optimizer.predict`（ML 与
优化器之间唯一的接口）。输出与 ml_baseline/tune_eval.py 相同的 JSON，
之后可直接 `tune_eval.py --compare a.json b.json` 做逐样本配对统计。

变体：
  none    关闭模型（CKPT 指向不存在的文件 → v1 走启发式兜底：引脚质心 + 方形）
  model   现状 checkpoint（基线）
  center  oracle 中心（GT 中心）+ 模型 logr
  shape   模型中心 + oracle logr（GT 的 log(w/h)）
  both    中心与形状都用 GT

⚠️ 两点限制（写进结论里）：
  1. oracle 中心是「按 GT bbox 归一化」的中心，即 **position-head 在现有目标框架下
     的上限**，不是物理位置的上限；
  2. 官方评测器不把 GT 交给优化器，所以本实验**只能在调参集上做**，不能给出官方侧数字。

用法：
  .venv/bin/python experiments/oracle_ceiling.py --limit-per-n 2      # 快速试跑
  .venv/bin/python experiments/oracle_ceiling.py                     # 全量 1000 样例
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'ml_baseline'))
sys.path.insert(0, str(REPO / 'iccad2026contest'))

import tune_eval as TE                                      # noqa: E402

VARIANTS = ('none', 'model', 'center', 'shape', 'both')
ORACLE = {'center': None, 'logr': None}


def make_predict(orig, variant):
    """包装原 predict：按变体替换 center / logr。"""
    def pred(area, con, b2b, p2b, pins):
        c, r = orig(area, con, b2b, p2b, pins)
        if variant in ('center', 'both'):
            c = ORACLE['center']
        if variant in ('shape', 'both'):
            r = ORACLE['logr']
        return c, r
    return pred


def run_variant(variant, entries, outdir, tag_prefix):
    opt, mod = TE.load_optimizer(str(REPO / 'iccad2026contest' / 'my_optimizer.py'))
    if variant == 'none':
        # 让 v1 的 _load_model() 失败 → 走启发式兜底
        mod.CKPT = Path('/nonexistent/disabled.pt')
        mod._MODEL_CACHE = {'net': None, 'tried': False}
    elif variant in ('center', 'shape', 'both'):
        mod.predict = make_predict(mod.predict, variant)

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
        if i % 100 == 0 or i == len(entries):
            el = time.time() - t0
            print(f'  [{variant}] {i}/{len(entries)}  {el:.0f}s  '
                  f'(eta {el / i * (len(entries) - i):.0f}s)', flush=True)

    out = outdir / f'{tag_prefix}{variant}.json'
    out.write_text(json.dumps({'tag': f'oracle_{variant}',
                               'optimizer': 'my_optimizer.py',
                               'variant': variant, 'rows': rows}, indent=1))
    TE.summarize(rows, f'oracle_{variant}')
    print(f'  -> {out}\n', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(TE.DEFAULT_MANIFEST))
    ap.add_argument('--outdir', default=str(TE.DEFAULT_OUTDIR))
    ap.add_argument('--limit-per-n', type=int, default=0)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--tag-prefix', default='oracle_')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(args.manifest).read_text())
    entries = man['entries']
    if args.limit_per_n:
        kept, cnt = [], {}
        for e in entries:
            k = e['n']
            if cnt.get(k, 0) < args.limit_per_n:
                kept.append(e)
                cnt[k] = cnt.get(k, 0) + 1
        entries = kept
    print(f'样例 {len(entries)} 个；输出目录 {outdir}', flush=True)

    for v in args.variants.split(','):
        v = v.strip()
        if v not in VARIANTS:
            raise SystemExit(f'未知变体 {v}')
        print(f'=== 变体 {v} ===', flush=True)
        run_variant(v, entries, outdir, args.tag_prefix)

    print('=== 配对比较（versus model 基线）===', flush=True)
    for v in args.variants.split(','):
        v = v.strip()
        if v == 'model':
            continue
        a = outdir / f'{args.tag_prefix}model.json'
        b = outdir / f'{args.tag_prefix}{v}.json'
        if a.exists() and b.exists():
            print(f'\n--- model vs {v} ---', flush=True)
            TE.paired_compare(json.loads(a.read_text())['rows'],
                              json.loads(b.read_text())['rows'],
                              'model', v)


if __name__ == '__main__':
    main()
