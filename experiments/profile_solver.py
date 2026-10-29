"""Profile my_optimizer_v2.solve：拆解每案例耗时的热点分布。

用法（在仓库根执行）：
    .venv/bin/python experiments/profile_solver.py [--optimizer my_optimizer_v2.py] \
        [--k 3] [--out outputs/profile/v2.txt]

做法：按块数均匀选取 K 个验证集案例，对每个案例的 solve() 单独跑 cProfile，
输出 top 函数（cumtime / tottime / ncalls）并汇总总 wall-clock。

注意：本脚本只做性能测量，不参与评分；样本取自验证集仅为复现 harness
数据接口（v2 的输入组装逻辑与官方评测器一致）。
"""
import argparse
import cProfile
import io
import json
import pstats
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import ContestEvaluator  # noqa: E402

OPT_DIR = REPO / "iccad2026contest"


# =============================================
# 工具函数
# =============================================
def pick_case_ids(ev, k):
    """按块数均匀选取 K 个案例索引（小/中/大分散）。"""
    stats_path = REPO / "outputs" / "case_stats.json"
    if stats_path.exists():
        rows = [r for r in json.loads(stats_path.read_text()) if r.get("n", 0) > 0]
        rows.sort(key=lambda r: r["n"])
        picks = [rows[int(i * (len(rows) - 1) / max(k - 1, 1))]["idx"] for i in range(k)]
    else:
        picks = list(range(k))
    return picks


def build_inputs(ev, idx):
    """复刻官方评测器的输入组装（含 opt_target_pos 构造）。"""
    sample = ev.dataset[idx]
    inputs, labels = sample['input'], sample['label']
    area_target, b2b_conn, p2b_conn, pins_pos, constraints = inputs
    block_count = int((area_target != -1).sum().item())
    baseline, target_pos = ev._extract_baseline(idx, labels, b2b_conn, p2b_conn, pins_pos, block_count)
    opt_target_pos = torch.full((block_count, 4), -1.0)
    if target_pos is not None and constraints is not None:
        nc = constraints.shape[1] if constraints.dim() > 1 else 0
        for i in range(block_count):
            is_fixed = nc > 0 and constraints[i, 0] != 0
            is_preplaced = nc > 1 and constraints[i, 1] != 0
            if is_preplaced:
                tx, ty, tw, th = target_pos[i]
                opt_target_pos[i] = torch.tensor([tx, ty, tw, th])
            elif is_fixed:
                _, _, tw, th = target_pos[i]
                opt_target_pos[i, 2] = tw
                opt_target_pos[i, 3] = th
    return block_count, area_target, b2b_conn, p2b_conn, pins_pos, constraints, opt_target_pos


def fmt_table(stats, topn=25):
    """把 pstats 排序结果格式化为文本表。"""
    buf = io.StringIO()
    ps = pstats.Stats(stats, stream=buf)
    ps.sort_stats("cumulative")
    ps.print_stats(topn)
    return buf.getvalue()


# =============================================
# 主流程
# =============================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", default="my_optimizer_v2.py")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--ids", type=int, nargs="*", default=None,
                    help="直接指定案例索引（优先于 --k 自动选取）")
    ap.add_argument("--topn", type=int, default=25)
    ap.add_argument("--out", default=str(REPO / "outputs" / "profile" / "v2.txt"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ev = ContestEvaluator(data_path=REPO, verbose=False)
    ev._load_dataset()
    optimizer = ev._load_optimizer(str(OPT_DIR / args.optimizer))

    picks = args.ids if args.ids else pick_case_ids(ev, args.k)
    print(f"选中案例: {picks}")

    sections = []
    total_wall = 0.0
    for idx in picks:
        block_count, *solve_args = build_inputs(ev, idx)
        prof = cProfile.Profile()
        t0 = time.time()
        prof.enable()
        optimizer.solve(block_count, *solve_args)
        prof.disable()
        wall = time.time() - t0
        total_wall += wall
        print(f"案例 {idx} (n={block_count}): {wall:.2f}s")
        sections.append(
            f"\n{'=' * 72}\n案例 idx={idx}  n={block_count}  wall={wall:.2f}s\n"
            f"{'=' * 72}\n" + fmt_table(prof, args.topn)
        )

    header = (f"优化器: {args.optimizer}\n案例数: {len(picks)}\n"
              f"总 wall-clock: {total_wall:.2f}s  平均: {total_wall / len(picks):.2f}s/案例\n")
    text = header + "".join(sections)
    out_path.write_text(text)
    print(f"\n已写出: {out_path}")


if __name__ == "__main__":
    main()
