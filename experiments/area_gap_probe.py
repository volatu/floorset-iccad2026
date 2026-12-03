#!/usr/bin/env python3
"""Probe legalizer-induced area_gap on the official val100 scorer.

Two checkpoint-free inputs:
  gt      -- ground-truth layouts (near-legal; mimics wall-legalizer output)
  frozen  -- frozen feasible solutions from iccad2026contest/*_solutions.json

For each case: legalize_layout(...) then evaluate before/after with the
official evaluate_solution. Reports mean cost / area_gap / V_rel, feasibility
and MIB violations.

    .venv/bin/python experiments/area_gap_probe.py --mode gt
    .venv/bin/python experiments/area_gap_probe.py --mode frozen \
        --solutions iccad2026contest/my_optimizer_v2_solutions.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "iccad2026contest"))

from dit_flow.data import load_val_test_items  # noqa: E402
from dit_flow.legalizer import legalize_layout  # noqa: E402
from iccad2026_evaluate import evaluate_solution  # noqa: E402


def _score(pos, item):
    return evaluate_solution(
        {"positions": [tuple(map(float, p)) for p in pos], "runtime": 1.0},
        item["baseline"], item["con"], item["b2b"], item["p2b"],
        item["pins"], item["area"], item["gt_positions"], median_runtime=1.0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gt", "frozen"], default="gt")
    ap.add_argument("--solutions", default=str(
        _ROOT / "iccad2026contest" / "my_optimizer_v2_solutions.json"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = load_val_test_items(str(_ROOT))
    if args.mode == "gt":
        raw = [np.array(it["gt_positions"], dtype=np.float64) for it in items]
    else:
        data = json.loads(Path(args.solutions).read_text())["solutions"]
        raw = [np.array(r["positions"], dtype=np.float64) for r in data]

    ids = range(len(items)) if args.limit <= 0 else range(min(args.limit, len(items)))
    rows = []
    for idx in ids:
        it = items[idx]
        out = legalize_layout(
            raw[idx], it["area"].numpy(), it["con"].numpy(),
            it["b2b"].numpy(), it["p2b"].numpy(), it["pins"].numpy(),
            it["target_pos"].numpy(), sa_steps=0,
        )
        m0 = _score(raw[idx], it)
        m1 = _score(np.array(out), it)
        rows.append((m0, m1))

    def mean(ms, attr):
        return st.mean(getattr(m, attr) for m in ms)

    print(f"mode={args.mode} cases={len(rows)}")
    print(f"feasible      {sum(m.is_feasible for m, _ in rows)} -> "
          f"{sum(n.is_feasible for _, n in rows)}")
    for attr, name in (("cost", "cost"), ("area_gap", "area_gap"),
                       ("hpwl_gap", "hpwl_gap"),
                       ("violations_relative", "v_rel")):
        a = mean([m for m, _ in rows], attr)
        b = mean([n for _, n in rows], attr)
        print(f"{name:9s} {a:.4f} -> {b:.4f}  delta {b - a:+.4f}")
    print("MIB violations after:", sum(n.mib_violations for _, n in rows))


if __name__ == "__main__":
    main()
