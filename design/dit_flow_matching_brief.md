# FloorSet 新架构交接简报：Pair-Biased DiT + Flow Matching

> 供 Gemini Orchestrator 统筹执行用。本文只定方向、边界与验收口径，不锁死实现细节；如需完整诊断数据，可回看诊断会话 `2d81a1b7-140f-41c5-9d98-e49a3a0caf84`。

---

## 1. 背景与核心教训（必须避开的坑）

1. **禁止被旧 `v1`/`v2` 重建器架空**：此前 Codex 的 GNN+RL 失败，首要原因是 `iccad2026contest/my_optimizer_v2.py` 的 `_polish()` 在进 SA 前会用冻结的旧 2 层 GCN（`ml_baseline/model.py`）触发 `_rigid_cluster_pack` / `pred_order` / `_edge_ribbon_pack`，在 ~90% 案例中直接覆盖并扔掉了新模型生成的布局。**新方案必须彻底独立，不调用旧 v1 预测与整盘重建打包器。**
2. **SA 仅作轻量收尾**：`outputs/sa_trace.json` 表明现有 SA 在 100–200 步即基本饱和，后面几万步几乎无增益。**全局几何质量必须由神经网络主导**，下游只保留“保拓扑轻量合法化 + 极短局部 SA 小修”。
3. **放弃 Sequence Pair + 冷启动 RL**：SP 是为 SA 设计的离散表示，随机初始化面积天生膨胀 4x–7x 且天然破坏 boundary/cluster 软约束；此外此前特征只给了 `cluster > 0` / `mib > 0` 二值标志，未告诉模型哪些块同组。

---

## 2. 目标技术路线：Pair-Biased DiT + Flow Matching ($x_1$-pred)

核心思想：在连续 2D 几何空间直接建模多模态条件分布 $p(\text{layout} \mid G)$，以强表达力的 Transformer 骨架为主导，端到端打通物理目标梯度。

### 2.1 表示与硬约束参数化
- 每个块扩散 3 个连续量：归一化中心 `(cx, cy)` 与对数长宽比 `log(w/h)`（坐标尺度需与 `pins` / `preplaced` 统一，注意 FloorSet 无固定外框，须设计合理的尺度归一化方案）。
- 硬约束直接写进参数化，推理与训练天然保持 0 违反：
  - **Soft blocks**：$w = \sqrt{a e^{\log r}},\ h = \sqrt{a e^{-\log r}}$（面积精确满足 1% 容差）；
  - **MIB 组**：组内共享/强制对齐同一 `log r`（MIB 违反恒为 0）；
  - **Fixed blocks**：锁定真实 `(w, h)`，仅扩散 `(cx, cy)`；
  - **Preplaced blocks**：所有时间步 $t$ 采用 inpainting 式钉死在真实 `(x, y, w, h)`（不加噪、不更新）。

### 2.2 去噪骨架：Pair-Biased DiT（非稀疏 GNN、非像素 UNet）
- FloorSet 节点数仅 $N \in [21, 120]$，适合直接用全连接 Self-Attention Transformer（AdaLN-Zero 注入时间步 $t$），避免稀疏 GNN 的过平滑与“无连线块碰撞不可见”问题。
- **Node 特征**：面积、约束类型、boundary bitmask、pin 吸引统计、当前步 `(cx_t, cy_t, w_t, h_t)`。
- **Pair 特征 / Attention Bias ($N \times N$)**：
  - 静态：`b2b` 权重、**同 cluster 标记**、**同 MIB 标记**；
  - 动态（第 $t$ 步）：块间相对位移、边缘间距、当前重叠量。

### 2.3 两阶段训练
- **Stage 1（Flow Matching 预训练）**：在 `LiteTensorDataSubset`（本地已有 800 shards ≈ 8.96 万 GT 布局，可按需扩展到完整 1M 数据集）上训练 $x_1$-prediction Rectified Flow（直线插值 $x_t = (1-t)x_0 + t x_1$，直接预测干净布局 $\hat{x}_1$）。
- **Stage 2（可微物理损失微调）**：直接在 $\hat{x}_1$（及可选的短步 unrolled 采样末端）挂载可微物理目标——**HPWL + BBox 面积 + 成对重叠面积惩罚 + boundary 贴边距离 + cluster 紧凑/紧邻损失**——实现端到端梯度回传，直接对齐竞赛质量指标。

### 2.4 推理与轻量后处理
- ODE 采样（15–30 步）支持 **并行 Best-of-$K$ 多采样**（例如 $K = 8\text{–}16$）+ 可选采样末段物理梯度引导；
- **保拓扑轻量合法化**：仅在网络输出坐标附近消除残余微小重叠、做 boundary 贴边与 cluster 零间隙微吸附，禁止推倒重来；
- **短步纯局部 SA**：只对 proxy 最优的候选跑少量局部微调（如 100–200 步），输出前通过官方 `check_*` 硬约束自检。

---

## 3. 建议里程碑与工程约束

1. **M1 — 最小闭环与过拟合验证（本地 CPU 可跑通）**：
   - 搭建干净数据管线（确保训练集与本地 holdout、官方 100 题 `LiteTensorDataTest` 严格隔离无泄漏）、Pair-Biased DiT + Flow Matching 训练脚本；
   - 在小样本上跑通 overfit sanity check，确认网络能精确复现 GT 布局、零硬约束违反。
2. **M2 — Stage 1 全量训练 + 轻量合法化 & Best-of-$K$ 评测（GPU 训练）**：
   - 算力由用户提供 GPU，训练代码需支持 GPU、混合精度、断点续训与独立评测；
   - 先测“纯模型 + 轻量合法化（无 SA）”和“+ 200 步纯局部 SA”的 Quality Cost，与 `my_optimizer_v2` 正面对比。
3. **M3 — Stage 2 可微物理微调 / 采样引导**：
   - 在 Stage 1 基础上引入可微物理损失微调与采样期物理引导，重点压低 `hpwl_gap`、`area_gap`、`boundary` 与 `grouping` 违反。

---

## 4. 评测与报告硬性约定（见 `AGENTS.md`）

- **主指标一律报 Quality Cost（`RuntimeFactor = 1.0`）**，同时给出可行率及分项指标（`hpwl_gap`, `area_gap`, `V_rel`, `boundary`, `grouping`, `mib`）。
- 若额外报告含时间因子 $\max(0.7, R^\gamma)$ 的综合分，必须**单独明确标注**并分开汇报耗时，不得与 Quality Cost 混用。
- 参考基线：当前 `my_optimizer_v2` 在官方 100 题验证集 `Quality Cost (total_score, R=1.0) = 2.2470`（`feasible = 100/100`，见 `outputs/evals/main_head_fix.log`）。

## 5. 关键参考文件
- 报告规范：`AGENTS.md`
- 官方评测口径：`iccad2026contest/iccad2026_evaluate.py`
- 现有 v2 基线：`iccad2026contest/my_optimizer_v2.py`
- Holdout 加载参考：`ml_baseline/holdout_eval.py`
