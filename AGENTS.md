# FloorSet 项目 Agent 协作指南

> 本文件面向 AI Agent 与协作者，约定环境纪律、评测工作流与实验规范。
> 团队 fork：`origin` = volatu/floorset-iccad2026；`upstream` = IntelLabs/FloorSet（官方）。

## 1. 项目概览

ICCAD 2026 Problem C 布图规划竞赛：给定模块面积、连接关系（b2b/p2b 带权边）与约束
（boundary / grouping cluster / MIB / fixed / preplaced），输出无重叠布局。
官方计分器（`iccad2026contest/iccad2026_evaluate.py`）打分：

```
cost = (1 + 0.5·(hpwl_gap⁺ + area_gap⁺)) · exp(2·V_rel) · speed_factor
```

- gap 参考 **GT 布局**（隐藏基准；area 基准可用 Σarea_targets 精确重构）
- V_rel = (boundary + grouping + mib 违反数) / N_soft
- 不可行直接 cost = 10

**当前主线成绩**（100 案例验证集，`my_optimizer_v2.py`）：mean cost ≈ 2.30，
100/100 可行。阶段目标（11.15 里程碑）：≤ 2.0。

## 2. 目录结构与写权限

| 路径 | 内容 | 规则 |
|---|---|---|
| `iccad2026contest/` | 优化器 + 官方评测器 | `iccad2026_evaluate.py`、`utils.py`（仓库根）**官方只读，禁止修改** |
| `iccad2026contest/my_optimizer.py` | v1 基线（模仿学习模型 + skyline 打包） | 模型权重在此，v2 通过 `v1.predict()` 调用 |
| `iccad2026contest/my_optimizer_v2.py` | **主线优化器**（v1 base + 构造层 + SA） | A 轨主战场 |
| `iccad2026contest/my_optimizer_v3.py` | B*-tree 实验存档（负结果，cost 3.95） | 不再投入；v2 不依赖它 |
| `experiments/` | 分析 / 对齐 / 诊断脚本 | 新脚本放这里 |
| `outputs/` | **评估 JSON + 日志唯一去处**（gitignored） | 禁止写到 /tmp 或仓库其他位置；建议子目录 `outputs/evals/` |
| `ml_baseline/` | B 轨模型训练代码 | B 轨负责 |
| `LiteTensorDataTest/`、`LiteTensorDataSubset/` | 验证集 / 训练子集（gitignored） | 本地自备，不进 git |

## 3. 环境纪律（血泪教训）

- **只用 uv**：`uv sync` 按 `uv.lock` 建环境；禁止 pip/poetry/conda。
- 已验证版本组合：shapely 2.2.0 + numpy 2.4.6 + torch 2.14.1（Python 3.11）。
- **改 `pyproject.toml` / `uv.lock` 必须先冒烟再合并**：shapely 2.0.5 与 numpy≥2
  不兼容曾导致计分器全案例崩溃（所有解 cost=10）。合并依赖改动前至少跑一个
  1–2 案例的评估确认无异常。

## 4. 评测工作流

```bash
# 全量评估（100 案例，约 10–18 分钟；在 iccad2026contest/ 下执行）
uv run python iccad2026_evaluate.py --evaluate my_optimizer_v2.py \
    --data-path ../ --output ../../outputs/evals/<run_name>.json

# 快速对齐检查（6 样本 × {v1, v2×2 proxy 模式}，分钟级；在仓库根执行）
uv run python experiments/proxy_align_check.py
```

- **验证集只用于里程碑评估和最终验证，禁止调参**；调参用训练子集或专门 held-out。
- 评测 JSON 是结论的审计凭证：每个 adopt/revert 决定都要有对应 JSON 存档在
  `outputs/evals/`，报告里写清 run 名与命令。
- 新机制必须带**官方口径验收门**（`evaluate_solution`）：仅当 cost / vrel 不升才
  采纳，否则自动回退——`my_optimizer_v2.py` 里所有构造候选都遵守此模式，照抄。

## 5. 主线优化器的 A/B 开关（环境变量）

| 开关 | 默认 | 作用 |
|---|---|---|
| `FLOORSET_PROXY` | `gt` | SA 内部目标：`gt` = 镜像官方 GT 参考 proxy（A1 后标准）；`base` = 旧自指目标（对照审计） |
| `FLOORSET_GROUPING_REPAIR` | `1` | 构造层 + 收尾的 cluster 连片修复 |
| `FLOORSET_V2_RIGID_CLUSTER` | `1` | cluster 零间隙刚性单元构造 |
| `FLOORSET_V2_EDGE_RIBBON` / `_PACK` | `1` | 跨边 cluster ribbon 构造候选（局部保 bbox / 全局重排） |
| `FLOORSET_V2_PRED_ORDER` | `1` | 模型预测位置排序的构造候选 |
| `FLOORSET_V3` / `_WARM` / `_BOUNDARY` | — | v3 实验开关（存档，一般不用） |

## 6. 实验与协作纪律

- **三件套**：假设 → held-out 数字 → adopt/revert。负结果同样要记录（v3 即负结果存档）。
- git：一个 commit 一个功能；分支 + PR 合并，**不直接推 main**；不 rewrite 已推送历史。
- Python 注释用中文；输出信息用中文 + f-string。
- 分工：A 轨（EDA：构造层/表示/搜索）改 `my_optimizer_v2.py`；B 轨（ML）改
  `ml_baseline/`。两轨接口：`v1.predict(area, con, b2b_np, p2b_np, pins)` →
  `(centroid 归一化坐标, logr)`。

## 7. 已知事实速查（避免重复踩坑）

- 每案例 fixed 块最多 ~10 个、preplaced ~7 个；cluster / MIB 组内**嵌有** fixed/preplaced
  成员，构造时必须处理。
- grouping 地板：359 个 cluster 中 ~193 个的 boundary 成员分散在不同边，
  "不违反 boundary 就无法连片"——ribbon 构造只解决了一部分。
- GT 自身 V_rel ≈ 0.05（boundary 检查用解自身 bbox，结构性地板）。
- GT bbox 面积 == Σarea_targets 是**近似**恒等（6 样本最大偏差 4.2%），非精确。
- SA 内部时间的温度/预算参数影响速度因子；速度优化优先级低（当前 ~9.5s/案例）。

---
**版本**：1.0（2026-10-15）
