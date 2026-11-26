# Project Conventions (FloorSet / ICCAD 2026)

## Cost & Score Reporting

- **Primary metric — Quality Cost (without runtime factor)**: When reporting evaluation results, comparisons, ablations, or training progress, **default to reporting quality cost with neutral runtime factor (`RuntimeFactor = 1.0`)**, i.e.:
  $$\text{Quality Cost} = \min\!\Big((1 + \alpha(\max(0, \text{HPWL\_gap}) + \max(0, \text{Area\_gap})))\cdot e^{\beta \cdot V_{\text{rel}}},\ M - \epsilon\Big)$$
  (or $M = 10$ if infeasible), along with feasibility rate and key sub-metrics (`hpwl_gap`, `area_gap`, `V_rel` / `boundary`, `grouping`, `mib`) where helpful.
- **Runtime-adjusted cost (optional / final only)**: Because runtime optimization is treated separately, do **not** mix runtime-weighted scores into quality comparisons. If reporting final end-to-end scores that include the runtime factor $\max(0.7, R^\gamma)$, **label them explicitly and separately** (e.g. `quality_cost (R=1.0)` vs `final_cost (with runtime factor)`), and report wall-clock runtime separately.

## Git & PR Workflow

- **Local commits**: Agents may create feature branches and run `git commit` directly without asking for confirmation each time (never commit large checkpoints/outputs).
- **Pull Requests**: **Always ask for user confirmation before opening a PR (Pull Request) or merging into `main`.**
