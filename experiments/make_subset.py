#!/usr/bin/env python3
"""
流式抽取 FloorSet-Lite 训练子集，复现 ml_baseline/train.py 需要的

    LiteTensorDataSubset/floorset_lite/worker_<i>/layouts*.th

目录结构。

不下载完整 tarball（完整约 GB 级），而是用 HTTP 流 + tarfile 流模式
（`r|gz`）边下边解，只把选定的 worker / 分片落盘，磁盘占用可控。

默认参数复现我们使用的 9 个 worker（14,26,35,42,48,51,63,69,87）、
每 worker 最多 89 个分片（每分片 112 个样例），覆盖 n=21..120 全部块数。
实际数量以数据源为准（脚本结束会打印每个 worker 的计数）。

用法：
    .venv/bin/python experiments/make_subset.py
    .venv/bin/python experiments/make_subset.py --workers 14,26,35 --max-per-worker 20
"""
import argparse
import sys
import tarfile
from pathlib import Path

import requests

URL = ("https://huggingface.co/datasets/IntelLabs/FloorSet/"
       "resolve/main/LiteTensorData_v2.tar.gz")
DEFAULT_WORKERS = "14,26,35,42,48,51,63,69,87"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "LiteTensorDataSubset"
LAYOUTS_PER_FILE = 112  # 与 lite_dataset.py / ml_baseline/train.py 一致


def parse_workers(spec):
    """把 '14,26,35' 解析成 {14, 26, 35}。"""
    return {int(w) for w in str(spec).replace(" ", "").split(",") if w}


def member_worker_and_name(name):
    """把 tar 成员名解析为 (worker_idx, filename)；非目标返回 (None, None)。"""
    name = name.lstrip("./")
    parts = name.split("/")
    # 期望 floorset_lite/worker_<i>/layouts*
    for i, p in enumerate(parts):
        if p.startswith("worker_") and i + 1 < len(parts):
            try:
                widx = int(p.split("_", 1)[1])
            except ValueError:
                continue
            return widx, parts[-1]
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", default=DEFAULT_WORKERS,
                    help="逗号分隔的 worker 编号")
    ap.add_argument("--max-per-worker", type=int, default=89,
                    help="每个 worker 最多抽取的分片数（0 = 不限）")
    args = ap.parse_args()

    wanted = parse_workers(args.workers)
    out_root = Path(args.out)
    print(f"目标 worker : {sorted(wanted)}")
    print(f"输出目录    : {out_root}")
    print(f"数据源      : {args.url}")
    print(f"每 worker 上限: {args.max_per_worker or '不限'}")
    print("开始流式下载与抽取（只落盘选定分片）...")

    kept = {w: 0 for w in wanted}
    total = 0

    resp = requests.get(args.url, stream=True, timeout=120)
    resp.raise_for_status()
    with tarfile.open(fileobj=resp.raw, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            widx, fname = member_worker_and_name(member.name)
            if (widx is None or fname is None or widx not in wanted
                    or not fname.startswith("layouts")):
                continue
            if args.max_per_worker and kept[widx] >= args.max_per_worker:
                continue

            dest_dir = out_root / "floorset_lite" / f"worker_{widx}"
            dest_dir.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with open(dest_dir / fname, "wb") as f:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            kept[widx] += 1
            total += 1
            if total % 50 == 0:
                print(f"  已抽取 {total} 个分片 ...")

            if args.max_per_worker and all(
                    kept[w] >= args.max_per_worker for w in wanted):
                print("  所有 worker 达到上限，提前停止。")
                break

    print(f"\n完成：共 {total} 个分片")
    for w in sorted(kept):
        print(f"  worker_{w}: {kept[w]} 分片")
    print(f"样例总数（每分片 {LAYOUTS_PER_FILE}）：约 {total * LAYOUTS_PER_FILE:,}")


if __name__ == "__main__":
    sys.exit(main())
