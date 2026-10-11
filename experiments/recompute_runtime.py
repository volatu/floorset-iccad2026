"""Re-score frozen v1/v2 solutions with REAL beta median runtimes (RuntimeFactor != 1).
Uses official compute_cost/compute_total_score for exact semantics."""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "iccad2026contest"))

from iccad2026_evaluate import compute_cost, compute_total_score

MED = {}
with (REPO / "C_median_runtimes_beta_hidden_update.csv").open() as f:
    for row in csv.DictReader(f):
        MED[int(row["test_id"])] = float(row["median_runtime_s"])
assert len(MED) == 100

for name, local_total in [("v1", 3.2591), ("v2", 2.5063)]:
    path = {"v1": "my_optimizer_results.json", "v2": "my_optimizer_v2_results.json"}[name]
    d = json.loads((REPO / path).read_text())
    new_costs, blocks, rs, adjs = [], [], [], []
    for tr in d["test_results"]:
        med = MED[tr["test_id"]]
        R = tr["runtime_seconds"] / med
        adj = max(0.7, max(0.01, R) ** 0.3)
        c = compute_cost(tr["hpwl_gap"], tr["area_gap"], tr["violations_relative"], R, tr["is_feasible"])
        new_costs.append(c); blocks.append(tr["block_count"]); rs.append(R); adjs.append(adj)
    total = compute_total_score(new_costs, blocks)
    import statistics as st
    capped = sum(a <= 0.700001 for a in adjs)
    penal = sum(a > 1.5 for a in adjs)
    print(f"== {name}: local total {local_total} -> beta-median total {total:.4f}")
    print(f"   runtime factor R: min {min(rs):.2f} / med {st.median(rs):.2f} / max {max(rs):.2f}"
          f" | runtime_adj: med {st.median(adjs):.2f} max {max(adjs):.2f}"
          f" | cases at 0.7 cap: {capped}/100, adj>1.5: {penal}/100")
    print(f"   avg cost {st.mean(new_costs):.3f} (was {d['summary']['avg_cost']:.3f})")
    # runtime needed for full 0.7 cap: R<=0.7^(1/0.3)=~0.30
    need = [0.30 * MED[tr["test_id"]] for tr in d["test_results"]]
    print(f"   per-case time to hit 0.7 cap (R<=0.30): median {st.median(need):.2f}s"
          f" | our median {st.median([tr['runtime_seconds'] for tr in d['test_results']]):.2f}s")
