# FloorSet（ICCAD 2026 Problem C）初步调研报告

日期：2026-09-28 · 环境：本机 CPU，`FloorSet/` 仓库已 clone 于 workspace，uv 虚拟环境 `.venv`

## 一句话结论

官方 SA baseline 在全部 100 个验证案例上**不可行**（Score=10.0，理论最差），因为它完全忽略 preplaced/fixed/MIB/boundary 约束；而**任何一个可行解就能低于 10.0**——起步门槛极低，往上每一步（软约束、0.97 密度打包、速度）都是真实 headroom。竞赛已结束（2026-08-28 截止），但全部材料公开，非常适合做课程项目。

## 竞赛状态与材料

- 竞赛已结束（注册 2026-05-15 截止，提交 2026-08-28 截止，11 月颁奖）；**无公开解法、无第三方 solution 仓库、排行榜 hidden**
- 仓库：`github.com/IntelLabs/FloorSet`（本地 `FloorSet/`），验证集 100 样本已随仓库附带（`FloorSet/LiteTensorDataTest/`，100 个 config，共 ~255MB，每案例 `litedata_1.pth` + `litelabel_1.pth`）
- 训练集 1M 样本在 HuggingFace `IntelLabs/FloorSet`（~15-30GB，未下载）
- 组织方最强公开 baseline PARSAC（IntelLabs/parsac，已归档）被官方吐槽 >10min、gap≥10%；Intel 内部 diffusion 模型未放代码

## 问题形式（实测代码确认）

- 输入：block_count(21–120)、area_targets、b2b/p2b 连接权重、pins_pos、constraints[n,5]=(fixed, preplaced, MIB_id, cluster_id, boundary_bitmask)
- 输出：每块 (x,y,w,h)，浮点、任意长宽比
- **硬约束**（违反→Cost=10）：无重叠；软块面积误差≤1%；fixed 形状精确；preplaced 位置+形状精确
- **软约束**（exp(2·V_rel) 惩罚）：grouping 邻接、MIB 同尺寸、boundary 触边（相对**你自己解的 bbox**）
- Cost = (1+0.5·(HPWL_gap+Area_gap))·exp(2·V_rel)·max(0.7, R^0.3)；gap 下限 clamp 到 0（超 baseline 不加分）；R=你/各提交中位数（慢罚无上限）；总分按 e^(n/12) 加权，n=116–120 桶占 34%
- test_id ↔ n：test_id = n − 21（0 号=21 块，99 号=120 块）

## 实测数据（本地复现命令见文末）

### 官方 SA baseline（optimizer_template.py）

| 指标 | 数值 |
|---|---|
| Total Score | **10.0000（最差）** |
| 可行案例 | **0 / 100** |
| 单案例耗时 | n=21: ~1.8s → n=120: ~115s（全量 100 案例跑了 34 分钟） |

不可行原因（代码级）：① B*-tree 从 (0,0) 开始打包，preplaced 块位置永远错位（100% 案例含 preplaced）；② move_rotate 会旋转 fixed/preplaced 块破坏精确尺寸；③ SA 内部 cost=hpwl+0.01·area，与竞赛公式不一致；④ 温度调度只 ~880 次迭代，严重欠优化；⑤ 完全忽略 grouping/MIB/boundary 软约束

### 验证集统计（100 案例，GT 标签分析）

- **100/100 案例含全部五类约束**（preplaced、fixed、MIB、cluster、boundary 都有）
- GT 布局：100/100 满足硬约束；但 **90/100 的 GT 软约束 V_rel>0**（连参考解都不干净——软约束是真难点）
- **打包密度（块面积和/GT bbox）= 0.954–0.987**：近完美密铺，重叠无关解基本等于"重构一个 tiling"，方块初始化的 SA 到不了这个密度
- boundary bitmask 分布：{1:681, 2:496, 4:377, 8:451（单边）, 5/6/9/10:~100 每个（角落）}
- 统计数据存于 `/tmp/opencode/case_stats.json`（含每案例 n、约束计数、GT baseline HPWL/面积、密度）

## 机会点（按性价比排序）

1. **先做到可行**（预计 1–2 天）：pin 住 preplaced、不旋转 fixed、软块形状用合理长宽比初始化 → 立即 <10.0，超过官方 baseline
2. **软约束修复层**：boundary 向自身 bbox 吸附、MIB 强制同尺寸、grouping 邻接插入启发式——V_rel 乘 exp(2·V_rel)，杠杆大
3. **形状优化是核心**：长宽比自由 ⇒ 每块的 (w,h) 选择决定能否达到 0.97 密度；可从 fp_sol 统计长宽比先验，或直接学
4. **模仿学习**：1M 样本带 fp_sol 真值，训练模型预测 (w,h,x,y) 或 B*-tree/序列，再 SA 精修；官方提供可微分 proxy loss（`compute_training_loss_differentiable`，不含约束与运行时）
5. **速度**：官方 R 无上限慢罚；纯 Python SA 在 n=120 已 70s+，需 numpy 向量化 / 批量 restart / GPU

## 风险

- 软约束 + 0.97 密度同时满足 = 真研究难点（headroom 的另一面是工作量）
- 本机无 GPU：小模型 CPU 可起步，正经训练需租 GPU（AutoDL）
- 官方反作弊条款：禁止逆向数据生成器（模仿学习 fp_sol 是学布局风格，属正当 ML，但注意边界）
- 结果文件较大勿提交 git（results json ~1MB 可接受）

## 复现命令（AGENTS.md 规则：全部 uv）

```bash
cd FloorSet
uv venv .venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r iccad2026contest/requirements.txt
cd iccad2026contest
../.venv/bin/python iccad2026_evaluate.py --evaluate optimizer_template.py --test-id 0   # 单案例
../.venv/bin/python iccad2026_evaluate.py --evaluate optimizer_template.py              # 全量(~35min)
../.venv/bin/python /tmp/opencode/inspect_cases.py                                       # 约束统计
```

## 到 10.12 选题答辩的路线

- 已完成：本报告全部实测数字（benchmark 来源、评估方法、baseline 对比、思路）
- 下一步：实现"可行版 SA"（机会点 1+2）→ 拿到第一个 <10 的分数；视进度决定是否上模仿学习
- 答辩 PPT 骨架：问题建模 → benchmark/评估 → baseline 实测 10.0 的归因 → 我们的改进路线

---

## 进展记录

### v1：vanilla ML baseline（已完成，ml_baseline/ + iccad2026contest/my_optimizer.py）
- 手写 2 层图卷积（无 PyG），模仿学习 1M 样本子集（HF 流式抽取 0.58GB，89,600 样本，全规模覆盖）；预测粗位置 + 长宽比 → 面积按构造精确的形状 + 带 boundary 贴边带、绕 preplaced 障碍的 skyline 打包（无重叠按构造保证）
- **Total Score 3.2591，100/100 可行，avg 0.27s/案例**（官方 baseline：10.0 / 0 可行 / 20s）
- 关键发现：GT 长宽比与块属性几乎不相关（std 0.52，corr(面积) −0.08）——形状是密铺的"结果"而非块的属性，逐块回归不可行；正确分工 = ML 预测可学的粗布局，形状交给构造/搜索

### v2：grouping 感知 + SA 精修（已完成，iccad2026contest/my_optimizer_v2.py）
- cluster-first 宏块打包 + SA（镜像官方 cost 的内部目标，含 Shapely 精确语义的 grouping 代理）；v1 兜底保证不退化
- **Total Score 2.5063，100/100 可行**（V_rel 0.281→0.148；grouping 违反均数 8.6→4.6）；运行时升到 avg 9.1s / max 14s（本地 RuntimeFactor=1，官方 MedianFactor 下需关注）
- 关键发现：**MIB 有结构性下限**——MIB 组内目标面积差中位数 140%，同 (w,h) 与 ±1% 面积硬约束矛盾 → V_rel≈0.086 不可消（与 GT 自身 90/100 案例软违反一致，对所有参赛者一样）；剩余成本大头已是 quality gap（HPWL 1.14×、area 0.78×，skyline ≈ 2× GT HPWL）

### 分界面 pilot（用户点子：预测块间共享边；/tmp/opencode/interface_pilot.py，1792 训练样本）
- 结构确认：平均每块 4.11 个分界面 ≈ mosaic 密铺（~2n 条边，近平面图）
- 信号检验：随机块对邻接率 4.5%；b2b 连接对仅 8.5%（1.9×，弱）；**权重 top-10% 的边 61.5% 邻接（13.6× 富集，强）**；但全局 weight→adjacency AUC=0.499（随机）
- 解读：朴素版"权重预测分界面"已死；但结构化版本有据——高权重边是"必邻接"种子，同 cluster 对 38.7% 邻接（8.6× 富集），目标图是稀疏近平面子图 → v3 可走"GNN 预测分界面图 + mosaic 构造 + SA 精修"，直接打 quality gap 主矛盾

### 速度项实测校准（用户提供官方 beta hidden 每案例中位数 CSV：C_median_runtimes_beta_hidden_update.csv，2026-09-28）
用官方 compute_cost 对冻结解代入真实 RuntimeFactor 重算（脚本 /tmp/opencode/recompute_runtime.py）：
- **beta 中位数仅 0.6–1.1s/案例**（Q&A 的 ~11s 传言不实）——beta 场上全是亚秒级求解器
- **v1：本地 3.2591 → 校准 2.2814**（100/100 案例吃到 0.7 封顶加速奖；我们中位 0.16s ≪ 封顶所需 ~0.19s）
- **v2：本地 2.5063 → 校准 3.6380**（R 中位 4.56 → 1.58× 慢罚，73/100 案例罚超 1.5×）——**速度换质量是净亏损，v1 实际反超 v2**
- 定量：v2 的质量/违反收益 = 1.25×，慢罚 = 1.58×，净 0.79×。v2 若压到中位平价（~0.7s）≈ 2.51；压到 0.7 封顶（~0.2s）≈ 1.76
- Caveats：中位数测于官方 48 核+A100 机器，我们 6 核 EPYC VPS（代码基本单线程，单核性能可比但仍有偏差）；beta 中位数≠决赛中位数（决赛只会更快）；beta hidden 案例↔验证集按 test_id（即块数）近似匹配
- **v3 结论：速度是第一优先级**——保留 v2 约束/质量收益，把 SA 向量化/增量评估/并行 restart 压到 <0.3s/案例，再叠加分界面质量提升
三项独立审计全部通过：① 官方 evaluator 对冻结解文件重打分（--score）→ 2.5063 分毫不差；② 无评估器篡改（无 monkey-patching，git diff 为空，仅新增文件）；③ 零数据泄漏（100 验证样本面积向量指纹 vs 89,600 训练样本 → 交集 0；训练集内部有 ~5.6% 面积指纹重复，属生成器特性，非泄漏）
**诚实定位**：10.0→2.5 的跳跃 80% 来自评分悬崖（不可行=一律 10.0，可行即落入 2–4 区间），官方 baseline 是自称"REPLACE THIS CLASS"的模板而非竞争者；我们的绝对质量平庸（HPWL≈2.14× GT，面积≈1.78× GT），强学术 SA 大概率质量更优；对真实参赛队伍（40+ 队 + Intel 内部 diffusion）排名不可知。**本地 RuntimeFactor=1 是假设中位数**：官方分随全场速度分布可能在 ~1.8（慢场，吃满 30% 加速奖）到 ~4.2（快场，9.1s/案例被罚）之间浮动。v2 已现平台期（5 项改进尝试全部回退）——"越往后越难"正是无泡沫的证据
