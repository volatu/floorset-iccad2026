# A 轨维护文档：环境变量开关登记表

> 本文件由 A 轨（EDA：构造层 / 表示 / 搜索）自行维护。
> 新增或废弃 `FLOORSET_*` 开关时同步更新此表；AGENTS.md 只指向本文件，不记明细。

## my_optimizer_v2.py（主线）

| 开关 | 默认 | 作用 |
|---|---|---|
| `FLOORSET_PROXY` | `gt` | SA 内部目标：`gt` = 镜像官方 GT 参考 proxy（A1 后标准）；`base` = 旧自指目标（对照审计） |
| `FLOORSET_GROUPING_REPAIR` | `1` | 构造层 + 收尾的 cluster 连片修复 |
| `FLOORSET_V2_RIGID_CLUSTER` | `1` | cluster 零间隙刚性单元构造 |
| `FLOORSET_V2_EDGE_RIBBON` | `1` | 跨边 cluster ribbon 构造候选 |
| `FLOORSET_V2_EDGE_RIBBON_PACK` | `1` | ribbon 的"全局重排"打包变体（配合上者） |
| `FLOORSET_V2_PRED_ORDER` | `1` | 模型预测位置排序的构造候选 |
| `FLOORSET_V2_BRIDGE_FINAL` | — | 收尾 bridging move（历史开关，当前默认路径行为） |

## my_optimizer_v3.py（B*-tree 实验存档，不再投入）

| 开关 | 默认 | 作用 |
|---|---|---|
| `FLOORSET_V3` | — | v3 入口开关 |
| `FLOORSET_V3_WARM` | — | warm-start 模式选择 |
| `FLOORSET_V3_BOUNDARY` | — | boundary 贴边平移 |

---
**维护者**：A 轨（EDA 侧）  
**更新时机**：任何引入 / 废弃 / 改默认值的 PR 必须同步改本表
