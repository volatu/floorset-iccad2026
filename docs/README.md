# FloorSet 课程项目 — 文档与复现索引

> VLSI CAD（林亦波）课程项目 · FloorSet / ICCAD 2026 Problem C
> 上游官方仓库：[IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet)

本仓库在官方 FloorSet 代码之上加入我们的方法：**模仿学习位置先验 + 构造式打包 + SA 精修**。
本文件是项目入口：环境、数据、复现命令、实验结果与文档索引。

---

## 1. 问题概述

- **任务**：固定轮廓（fixed-outline）软模块布图。给定 21–120 个块（面积、连接、引脚、
  约束），输出每块的 `(x, y, w, h)`。
- **硬约束**（违反 → cost 10.0）：无重叠、preplaced 不动、fixed 尺寸、grouping、
  multi-instantiation（MIB）、boundary。
- **软约束**：面积最小化、线长（HPWL）最小化。
- **评分**：
  `cost = (1 + 0.5·(HPWL_gap + Area_gap)) · exp(2·V_rel) · max(0.7, R^0.3)`，
  gap 相对 GT 归一化；总分按 `e^(n/12)` 加权。

## 2. 仓库结构

```
FloorSet/
├── docs/                      # 本文档目录（项目入口）
│   ├── README.md              # 本文件
│   ├── FloorSet初步调研.md     # 题目/评分/实验记录与审计
│   ├── 项目计划.md             # 路线图与 A/B 轨分工
│   └── Project思考.md          # 选题思考过程记录
├── iccad2026contest/
│   ├── iccad2026_evaluate.py  # 官方评测框架
│   ├── optimizer_template.py  # 官方 B*-tree SA 模板（L1）
│   ├── my_optimizer.py        # v1：模仿学习 + skyline 打包
│   ├── my_optimizer_v2.py     # v2：+ cluster 宏块打包 + SA 精修
│   └── my_optimizer_v3.py     # v3：搜索侧探索（默认退回 v2）
├── ml_baseline/               # GNN 位置预测（模型/训练/评测）
│   ├── model.py               # 手写 2 层图卷积（无 PyG）
│   ├── train.py               # 模仿学习训练
│   ├── holdout_eval.py        # held-out 调参评估
│   └── model.pt               # 训练好的 checkpoint（77KB）
├── experiments/               # 数据分析 / 审计脚本
│   ├── inspect_cases.py
│   ├── interface_pilot.py
│   ├── leakage_audit.py
│   ├── recompute_runtime.py
│   └── make_subset.py         # 训练子集复现（流式抽取 HF 数据）
├── LiteTensorDataTest/        # 官方验证集（100 案例，随仓库提供）
└── requirements.txt
```

## 3. 环境准备

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理环境：

```bash
cd FloorSet
uv venv --python 3.12
uv pip install -r requirements.txt
```

## 4. 数据准备

- **验证集**：`LiteTensorDataTest/`（100 案例）随仓库提供，评测直接可用。
- **训练子集**：仓库**不含**（约 2.1GB），需按需生成到 `LiteTensorDataSubset/`：
  ```bash
  .venv/bin/python experiments/make_subset.py
  ```
  该脚本从 HuggingFace `IntelLabs/FloorSet` 流式抽取官方 `LiteTensorData_v2.tar.gz`
  中的 `floorset_lite/worker_*/layouts*.th`，只落盘选定的 worker/分片，得到
  `train.py` 期望的目录结构。也可直接运行官方 `lite_dataset.py::download_dataset`
  下载完整数据集（约 GB 级，体积大）。

## 5. 复现命令

```bash
# 重训 GNN（约 14 分钟 CPU；写出 ml_baseline/model.pt）
.venv/bin/python ml_baseline/train.py --max-samples 12000 --epochs 80 --time-budget 2100

# 评测（在 iccad2026contest/ 下运行）
cd iccad2026contest
../.venv/bin/python iccad2026_evaluate.py --evaluate my_optimizer.py    --save-solutions
../.venv/bin/python iccad2026_evaluate.py --evaluate my_optimizer_v2.py --save-solutions
../.venv/bin/python iccad2026_evaluate.py --evaluate my_optimizer_v3.py --save-solutions

# 加速配置（A 轨步数预算）+ 并行模型采样（B 轨原型）
FLOORSET_SA_STEPS=100 ../.venv/bin/python iccad2026_evaluate.py \
    --evaluate ../experiments/opt_v2_psample.py \
    --output ../outputs/evals/<run_name>.json
```

> `*_solutions.json` 为冻结解，可用于 `--score` 复算审计（不重新跑搜索）。
> 并行采样默认 `σ=0.02`、`K=5+基线`、6 进程持久池，可用 `FLOORSET_SIGMA` /
> `FLOORSET_SAMPLES` / `FLOORSET_WORKERS` 覆盖。包装器另默认
> `FLOORSET_POST_RIBBON_REPAIR=0`（候选不修复，仅胜者调用 `final_repair()`）
> 与 `FLOORSET_V2_BRIDGE_FINAL=1`（跨边桥接修复）。

## 6. 实验结果（100 案例验证集，RuntimeFactor=1.0 本地）

| 指标 | v1（模仿+打包） | v2（+cluster+SA，9s） | v3（默认=v2） | v2 fast（steps=100） | v2 fast + 并行采样 | ＋排序器选择 | ＋MIB/终局修复（最终） |
|---|---|---|---|---|---|---|---|
| 本地 Total Score | 3.2591 | 2.5063 | 2.5064 | 2.2499 | 2.1483 | 2.1312 | **2.0831** |
| beta 校准 Total Score | 2.2814 | 3.6380 | 3.6430 | 1.5749 | 1.5053 | 1.4964 | **1.4759** |
| 可行率 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| 平均 cost (min/med/max) | 3.319 (2.06/3.21/5.34) | 2.656 (1.89/2.63/4.75) | 2.648 | 2.299 (1.72/2.16/3.54) | 2.174 (1.69/2.11/3.36) | 2.158 (1.69/2.10/3.03) | **2.081 (1.67/2.03/2.93)** |
| 平均 runtime | 0.27 s | 9.12 s | 9.16 s | 0.34 s | 0.43 s | 0.47 s | 0.53 s |
| V_rel（soft） | 0.281 | 0.148 | — | 0.116 | 0.100 | 0.091 | **0.076** |

- 官方 baseline（`optimizer_template.py`）Total Score 10.0 / 可行 0/100。
- **v2 fast**：A 轨 `FLOORSET_SA_STEPS=100` 步数预算，单次约 0.34s，质量与满预算
  持平；beta 校准分从满预算的 3.6380 降到 1.5749，已优于 v1 的 2.2814。
- **并行采样**（`experiments/opt_v2_psample.py`）：同一案例采样 K=5 个扰动预测
  （σ=0.02），连同父进程无扰动基线并行构造，用 v2 内部 proxy 选优。本地总分
  2.2499→2.1483（−0.1016，配对 CI [−0.189,−0.039]），beta 1.5749→1.5053
  （−0.0696，CI [−0.131,−0.025]），98/100 仍吃满 0.7 速度封顶。
- **排序器选择**：800 个 held-out 案例训练的小型成对线性排序器（14 维候选特征），
  对 proxy 与 ranker 分数做 z-score blend（α=−0.5）。官方验证 2.1483→2.1312
  （−0.0171，配对 CI [−0.045,+0.007]），beta 1.5053→1.4955，V_rel 0.1003→0.0911，
  五个 n 桶全部改善；代价是运行时中位 0.352→0.387s（97/100 仍吃满封顶）。
  100 例上 CI 含 0，且 400 例训练版曾回退（+0.028），因此该增益应视为**弱证据**；
  `FLOORSET_RANKER_OFF=1` 可回退纯 proxy。
- **MIB 形状继承（A 轨，`my_optimizer.py`）**：v1 原本只让 MIB 组共享预测长宽比，
  组内 fixed/preplaced 成员却使用硬目标尺寸，导致每组出现 2 种形状。验证集 56 个
  违规组全部满足「组内面积严格相等 + 含硬约束成员 + GT 单一形状」；改为优先继承
  硬成员的目标比例后，MIB 违规 56→0，软成员形状精确复现。官方 2.1469→2.1059
  （ranker off）。该修复与采样增益近似正交（形状对所有候选一致）。
- **preplaced merge 修复 + 终局修复（A 轨，`my_optimizer_v2.py` / `diag_v2_new.py`）**：
  `_merge_clusters` 会把含 preplaced 的连通片整体平移，制造维度硬违规；终局
  `_feasible` 失败后触发 push-apart，把刚修好的 cluster 重新拆散。禁止移动含
  preplaced 的组件后，串行单解 2.2499→2.1934（−0.0565，grouping 328→297）。
  ribbon 之后新增 2 轮终局修复在 100 例调参集上 3.1145→2.9645（−0.150），但并行
  采样已间接修复大部分 grouping，故官方净增益主要来自 MIB。
- **终局修复后置**：候选生成阶段跳过终局修复（`FLOORSET_POST_RIBBON_REPAIR=0`），
  包装器只对选出的胜者调用 `final_repair()` 一次（平均 ~11 ms），把 K 倍修复
  开销降为 1 倍。跨边桥接修复（`FLOORSET_V2_BRIDGE_FINAL=1`，现为包装器默认）
  再降 2.0926→2.0831（−0.0095，CI 含 0，13 胜 5 负）。
- **最终 vs 并行采样基线**：local 2.1483→2.0831（−0.0651，配对 CI
  [−0.157,−0.043]，74 胜 16 负），beta 1.5053→1.4759（−0.0294，CI
  [−0.106,−0.026]），V_rel 0.100→0.076；代价是运行时长导致速度封顶案例
  98→91，且 beta 仍显著优于旧最佳。
- 注：beta 校准分按 `C_median_runtimes_beta_hidden_update.csv` 的 per-case 中位
  换算（`test_id = n − 21`）；官方中位数来自 48 核评测环境，对本机 6 核偏保守。

## 7. 关键发现（供后续工作）

1. **代理与官方目标反向（v2 的真实 blocker）**：SA 内部代理改善时官方 cost 变差
   （代理 1.92<2.30 vs 官方 4.07>3.47）→ 任何搜索侧增量改进都被随机化。**必须先修
   代理对齐**（exp 惩罚、gap clamp、增量评估）。
2. **GT 长宽比不可预测**（soft 块 `corr(log area) = −0.08`）：形状参数只能靠搜索，
   不能靠预测。
3. **MIB 地板依赖数据分布，且可部分消除**：在训练/调参分片上，MIB 组内面积
   中位差 396%，GT 自身也有 398 个 MIB 违规（不可约）；但验证集 100 个 MIB 组
   中 56 个违规组全部「面积严格相等 + 含 fixed/preplaced 成员 + GT 单一形状」，
   此时用硬成员目标形状统一全组即可把 MIB 降到 0（实测 56→0）。v1 原先只共享
   预测比例、对硬成员沿用目标尺寸，因而白留 2 种形状。
4. **速度主导 beta 场**：真实运行时中位数仅 0.6–1.1s/案例，SA 的秒级耗时被重罚。
5. **分界面富集为真、奖励形态已证伪**：top-10% 权重 b2b 边有 61.5% 真正邻接，但
   在 SA 里奖励"共享边"并未改善官方 cost（v3 Arm C 回退）。
6. **加速后质量重回唯一杠杆，B 轨增益来自初值多样性**：steps=100 单次 2.2499；
   并行采样 K=5、σ=0.02 → 2.1483（−0.102）。模型点预测已饱和（oracle center 不显著、
   oracle shape 为负），内部构造候选上的 proxy 排序已近最优（Spearman 中位 0.995）。
   剩余最大杠杆是 grouping 违反（GT 0.059 vs v2 ~5.2，估算上限 −14%~−16%），
   属 A 轨结构性修复；简单 group-first 候选已证伪（200 例混合仅 −0.021，胜负 80/98）。
7. **排序器可小幅回收噪声候选间的选择遗憾，但需要足够训练数据**：噪声候选上
   proxy 与官方 cost 的 within-case Spearman 仅 0.77，proxy→oracle 遗憾 ~0.03。
   800 例训练的 14 维线性成对 ranker + blend 在官方验证上 −0.017（CI 含 0），
   五个 n 桶全部改善；400 例训练版反而 +0.028，说明是样本量/稳定性问题。
   σ 元标签则不可学：逐案例 oracle σ 上限 −0.078，但特征命中 21%≈随机，
   分桶/线性预测均劣于固定 σ=0.02。
8. **A 轨存在隐性硬约束 bug，修复收益与采样高度重叠**：`_merge_clusters` 平移
   含 preplaced 的组件会制造维度硬违规，终局可行性回退（push-apart）再把 cluster
   拆散；修复后串行单解 −0.057、grouping 328→297，但 K=5 采样自身已修复大部分
   grouping（旧并行 2.1483 vs 旧串行 2.2499），两者叠加仅 −0.002。真正正交的
   增益来自 MIB 形状继承（所有候选同形状），给出 −0.041。剩余最大软约束杠杆
   仍是 grouping：验证集 n=100–120 桶内 grouping 占 V_rel 0.0585，GT 仅 0.0032；
   边界已优于 GT（0.0225 vs 0.0489），MIB 已为 0。
   已试并回退：给 `_attach_comp` 增加沿整条 bbox 边的扫描候选（串行调参集
   2.9645→2.9011、grouping 335→320），但采样式配置下选中结果 2 胜 2 负、
   运行时长 +18%（速度封顶 91→71 例），净分变差，故未保留。

## 8. 路线与分工

- **搜索 / 工程侧**：构造式打包、SA 精修、评估器对齐、速度优化。
- **模型 / 数据侧**：GNN 位置倾向预测、训练与特征调参。
- 详见 `项目计划.md`。

## 9. 文档索引

| 文档 | 内容 |
|---|---|
| [`FloorSet初步调研.md`](./FloorSet初步调研.md) | 题目、评分、全部实验记录与审计 |
| [`项目计划.md`](./项目计划.md) | 路线图、A/B 轨分工 |
| [`Project思考.md`](./Project思考.md) | 选题决策过程记录 |
