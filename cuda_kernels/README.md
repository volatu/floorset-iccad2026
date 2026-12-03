# cuda_kernels — FloorSet 的 CUDA 算子（pair 几何 + b2b HPWL）

本目录把新方案（`dit_flow/`，Pair-Biased DiT + Flow Matching）里最适合 GPU 的两个
计算抽成 CUDA 核，并提供纯 PyTorch 参考实现：

| 算子 | 语义对应 | 位置 |
|---|---|---|
| `pair_features` | `dit_flow/model.py::_compute_dynamic_geometry` 的 `pair_dyn`（12 通道 N×N） | 注意力里的 live geometric feedback |
| `hpwl_b2b` | `iccad2026contest/iccad2026_evaluate.py::calculate_hpwl_b2b` | 官方评分口径 |

**定位说明**：单个电路 N ≤ 120，N×N×12 只有 ~17 万个数，单例 kernel 的收益主要来自
把 ~20 个 torch 小算子融合成 1 次 launch；真正能摊薄开销的是“跨电路/跨候选 batch”。
官方评测逐 case 调用 `solve()` 且跑在 CPU 上，因此本目录默认**不接入**主流程，只作为
可选加速与教学/演示组件；无 GPU 时自动走参考实现。

## 目录结构

```
cuda_kernels/
├── __init__.py            # 公共 API：pair_features / hpwl_b2b / backend_status
├── cuda_ops.py            # 首次使用时用 torch.utils.cpp_extension 编译并加载扩展
├── reference.py           # 纯 PyTorch 参考实现（任意 device），回退与测试基准
├── src/
│   ├── launchers.h        # 核函数启动声明
│   ├── pairwise_ops.cu    # CUDA kernels
│   └── binding.cpp        # pybind11 绑定
├── test_cuda_ops.py       # 自测（本机 CPU 也全部可跑）
├── bench.py               # 参考实现 vs 融合核的计时对比
└── README.md
```

## 算子语义

### `pair_features(cx, cy, w, h, pair_mask=None) -> [B, N, N, 12]`

输入是归一化坐标的块中心与宽高（float32）。12 个通道与 `model.py` 完全一致：

| ch | 名称 | 定义 |
|---|---|---|
| 0 | dx | `clamp(cx_j - cx_i, ±20)` |
| 1 | dy | `clamp(cy_j - cy_i, ±20)` |
| 2 | dist | `min(sqrt(dx²+dy²+1e-8), 28)` |
| 3,4 | gap_x, gap_y | `clamp(sep, 0, 20)`，`sep = |d| - (s_i+s_j)/2` |
| 5,6 | ov_x, ov_y | `clamp(-sep, 0, 20)` |
| 7 | ov_area | `log1p(10·ov_x·ov_y)` |
| 8 | is_ov | `ov_x>1e-6 且 ov_y>1e-6` |
| 9 | abut_score | `max(exp(-15(gap_x+ov_x))·clamp(ov_y/h_avg,0,1), exp(-15(gap_y+ov_y))·clamp(ov_x/w_avg,0,1))` |
| 10,11 | repulse_x, repulse_y | 沿最小穿透轴的分离方向 × `is_ov` |

最后整体乘 `pair_mask`（模型传入的是 off-diagonal mask）。`test_parity_with_dit_model`
直接调用 `_compute_dynamic_geometry` 做逐元素对齐。

### `hpwl_b2b(x, y, w, h, edges) -> 标量`

`Σ weight_e · (|Δcx| + |Δcy|)`，double 精度，`edges` 为 `[M,2]` 或 `[M,3]`
（`i, j[, weight]`）。含 `-1` 哨兵或越界的边贡献 0。真实数据只有 `(-1, -1)` 哨兵；
官方 `calculate_hpwl_b2b` 只判 `edge[0] == -1`，对 `j<0` 会走 Python 负索引（数据中不存在），
本实现按无效边处理。

## 使用

```python
from cuda_kernels import backend_status, pair_features, hpwl_b2b
print(backend_status())   # {'backend': 'cuda'|'reference', 'cuda_available': ..., 'error': ...}

feat = pair_features(cx, cy, w, h, pair_mask=mask)   # [B, N, N, 12]
wl = hpwl_b2b(x, y, w, h, edges)                     # torch scalar (float64)
```

- 输入在 CUDA 上且扩展可用时走融合核，否则走 `reference.py`（任意 device）。
- 扩展在首次调用时用 `torch.utils.cpp_extension.load` 自动编译并缓存到
  `~/.cache/torch_extensions/`；需要 CUDA toolkit（nvcc）和可见 GPU。
- 调试编译可设 `FLOORSET_CUDA_VERBOSE=1`。
- 编译/加载失败不会中断程序，自动回退参考实现，原因见 `backend_status()["error"]`。

## 测试与基准

```bash
# 7 项自测：手工小例、对称性、mask、平移不变、官方 HPWL 对齐、
# dit_flow.model 逐元素对齐、GPU 核 vs 参考（有 GPU 时才实际执行）
.venv/bin/python cuda_kernels/test_cuda_ops.py

# 计时（无 GPU 时只计参考实现）
.venv/bin/python cuda_kernels/bench.py --batch 8 --n 120 --iters 20
```

本机（无 NVIDIA GPU、无 nvcc）验证结果：

```
backend: {'backend': 'reference', 'cuda_available': False, ...}
all 7 tests passed
torch reference : 3.98 ms  (B=8, N=120)
```

即参考实现与 `model.py`、官方 HPWL 完全一致；`src/` 下的 CUDA 代码**尚未在本机编译**
（缺少 nvcc/GPU），需要在有 CUDA 环境的机器上跑 `test_cuda_ops.py` 完成核函数验证。
若分支上还没有 `dit_flow/`（例如 PR #9 未合并时的 main），与模型对齐的测试会自动跳过。

## 注意事项

- `pair_features` 用 float32（与模型训练/推理 dtype 一致），`hpwl_b2b` 用 double
  （与官方评分器对齐）。两者都有独立参考实现，可随时回归。
- 融合核按 `(b, i, j)` 一线程映射，输出 `[B, N, N, 12]`；grid 上限为 2³¹ 线程。
- 不修改 `dit_flow/` 与官方评测器；如需接入，建议只替换
  `_compute_dynamic_geometry` 的 `pair_dyn` 段，并保持 off-diagonal mask 语义。
