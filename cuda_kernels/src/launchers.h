#pragma once

#include <cuda_runtime.h>

#include <cstdint>

// 12 通道成对几何特征（对应 dit_flow/model.py::_compute_dynamic_geometry 的 pair_dyn）。
// 输入均为 [B, N] 连续 float32；mask 可为 nullptr（视为全 1），否则为 [B, N, N]。
// 输出 [B, N, N, 12] 连续 float32，通道顺序见 pairwise_ops.cu。
void launch_pair_features(const float* cx, const float* cy, const float* w,
                          const float* h, const float* pair_mask, int batch,
                          int n, float* out, cudaStream_t stream);

// 官方评测口径的 b2b HPWL 逐边贡献（iccad2026_evaluate.calculate_hpwl_b2b）。
// 输出 [M] double，调用方再求和；非法边（含 -1 哨兵或越界）写 0。
void launch_hpwl_b2b(const double* x, const double* y, const double* w,
                     const double* h, const int64_t* edge_i,
                     const int64_t* edge_j, const double* edge_w, int m,
                     int n, double* out, cudaStream_t stream);
