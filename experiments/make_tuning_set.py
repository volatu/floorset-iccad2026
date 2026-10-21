#!/usr/bin/env python3
"""B1: 构建按块数分层的调参集（size-stratified tuning set）清单。

背景 / 为什么需要它
------------------
官方验证集只有 100 个案例，且单个案例的 cost 波动可达 ±0.4~1.3 —— 用它判断
"某个改动有没有效"，看不出 0.1 量级的差异（实测两个 checkpoint 在 100 案例上
互有胜负 54:46）。原 `ml_baseline/holdout_eval.py` 用 held-out 训练文件当信号，
但只用 60 个案例、且不按尺寸分层，与验证集的失配很大（实测 avg_cost 4.30 vs 3.32）。

本脚本产出
---------
`LiteTensorData/tuning_set.json`：一份清单，每条 = (shard, layout_idx, n, worker)
  * 按 n = 21..120 分层，每层 `--per-n` 个（默认 10 → 1000 个样例）
  * 尽量分散到不同 worker（同一 n 上按 worker 轮转取分片）
  * **排除 train.py 会选中的训练文件**（同一条 torch.linspace 规则复现，避免泄漏）
另外缓存 `LiteTensorData/shard_index.json`（分片 → 块数），下次运行秒开。

用法
----
  .venv/bin/python experiments/make_tuning_set.py                 # 每层 10 个
  .venv/bin/python experiments/make_tuning_set.py --per-n 20
  .venv/bin/python experiments/make_tuning_set.py --rebuild-index

注意：调参集来自**训练集**，其绝对 cost 系统性高于官方验证集（更难），
所以它只适合做**相对比较（配对）**，不要拿它的绝对值当排行榜分数。
"""
import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "LiteTensorData" / "floorset_lite"
LAYOUTS_PER_FILE = 112


def shard_info(path):
    """返回 (块数, layout 数)；分片内所有 layout 块数相同。"""
    try:
        a = torch.load(path)[0]
        return int((a[0, :, 0] != -1).sum()), int(a.shape[0]), None
    except Exception as e:                                   # noqa: BLE001
        return None, None, f"{type(e).__name__}: {e}"


def build_index(files, cache: Path, rebuild=False):
    if cache.exists() and not rebuild:
        idx = json.loads(cache.read_text())
        if len(idx) == len(files):
            print(f"复用分片索引缓存: {cache}（{len(idx)} 条）")
            return idx
        print("缓存条目数与分片数不符，重建索引")
    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"建立分片索引（{len(files)} 个分片，8 进程并行读）...")
    idx = {}
    with ProcessPoolExecutor(8) as ex:
        for f, (n, nl, err) in zip(files, ex.map(shard_info, files, chunksize=8)):
            idx[f] = {"n": n, "layouts": nl, "error": err}
    cache.write_text(json.dumps(idx))
    print(f"索引已缓存: {cache}")
    return idx


def train_file_selection(files, max_samples):
    """复现 train.py::load_subset 的文件选择规则。"""
    n_files = min(len(files), max(1, math.ceil(max_samples / LAYOUTS_PER_FILE)))
    sel = torch.linspace(0, len(files) - 1, n_files).round().long().tolist()
    return {files[i] for i in sel}, n_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-n", type=int, default=10,
                    help="每个块数取多少个 layout（默认 10 → 1000 个）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=12000,
                    help="与 train.py 一致，用于确定要排除的训练文件")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tuning" / "tuning_set.json"))
    ap.add_argument("--rebuild-index", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data, "worker_*", "layouts*.th")))
    if not files:
        raise SystemExit(f"没有在 {args.data} 下找到 worker_*/layouts*.th")
    print(f"分片总数: {len(files)}")

    cache = ROOT / "outputs" / "tuning" / "shard_index.json"
    idx = build_index(files, cache, args.rebuild_index)
    bad = [f for f, v in idx.items() if v["n"] is None]
    if bad:
        print(f"!! {len(bad)} 个分片读取失败（已跳过），例如 {bad[:2]}")

    train_files, n_train = train_file_selection(files, args.max_samples)
    print(f"train.py 规则会选中 {n_train} 个文件作为训练输入 → 全部排除")

    by_n = defaultdict(list)
    for f, v in idx.items():
        if v["n"] is None or f in train_files:
            continue
        worker = Path(f).parent.name
        by_n[v["n"]].append((worker, f, v["layouts"]))

    rng = random.Random(args.seed)
    entries = []
    for n in range(21, 121):
        cand = by_n.get(n, [])
        if not cand:
            continue
        by_worker = defaultdict(list)
        for w, f, nl in cand:
            by_worker[w].append((f, nl))
        for w in by_worker:
            rng.shuffle(by_worker[w])
        workers = sorted(by_worker)
        rng.shuffle(workers)  # 每个 n 随机起点，避免总挑字母序最前的 worker
        picked = []
        while len(picked) < args.per_n and any(by_worker[w] for w in workers):
            for w in workers:
                if len(picked) >= args.per_n:
                    break
                if by_worker[w]:
                    f, nl = by_worker[w].pop()
                    picked.append((w, f, rng.randrange(nl)))

        # 分片不够时（该 n 的候选分片少于 per-n）允许同一分片取多个 layout
        guard = 0
        while len(picked) < args.per_n and cand and guard < 10000:
            f, nl = cand[rng.randrange(len(cand))][1], cand[rng.randrange(len(cand))][2]
            picked.append((Path(f).parent.name, f, rng.randrange(nl)))
            guard += 1

        for w, f, k in picked[:args.per_n]:
            entries.append({
                "shard": os.path.relpath(f, ROOT),
                "layout": k,
                "n": n,
                "worker": w,
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "meta": {
            "per_n": args.per_n,
            "seed": args.seed,
            "max_samples_for_train_exclusion": args.max_samples,
            "excluded_train_files": n_train,
            "data_root": os.path.relpath(Path(args.data), ROOT),
            "total": len(entries),
        },
        "entries": entries,
    }
    out.write_text(json.dumps(manifest, indent=1))

    cnt = defaultdict(int)
    workers_used = set()
    shards_used = set()
    for e in entries:
        cnt[e["n"]] += 1
        workers_used.add(e["worker"])
        shards_used.add(e["shard"])
    print(f"\n=== 调参集已生成: {out} ===")
    print(f"  样例总数   : {len(entries)}")
    print(f"  覆盖块数   : {min(cnt)} .. {max(cnt)}（{len(cnt)} 个不同 n）")
    print(f"  涉及分片   : {len(shards_used)} 个")
    print(f"  涉及 worker: {len(workers_used)} / 100")
    miss = [n for n in range(21, 121) if n not in cnt]
    print(f"  缺失的 n   : {miss if miss else '无'}")
    print("  每 n 计数   : " + " ".join(f"{n}:{cnt[n]}" for n in sorted(cnt)[:12]) + " ...")


if __name__ == "__main__":
    main()
