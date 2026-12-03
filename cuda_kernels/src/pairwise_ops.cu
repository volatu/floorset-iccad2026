// CUDA kernels for FloorSet pair geometry and b2b HPWL.
//
// pair_features_kernel mirrors the torch implementation in
// dit_flow/model.py::_compute_dynamic_geometry (pair_dyn, 12 channels).
// Everything is computed with float32 on the GPU; the Python reference uses
// float32 tensors too, so results agree up to float rounding.
//
// hpwl_b2b_kernel mirrors iccad2026_evaluate.py::calculate_hpwl_b2b and works
// in float64 so it can be compared bit-for-bit (within fp rounding) to the
// official Python scorer.

#include "launchers.h"

#include <cstdint>

#include <cmath>

namespace {

constexpr int kPairChannels = 12;

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

// idx 覆盖 B * N * N 个 (b, i, j) 对；输出布局为 [B, N, N, 12]。
__global__ void pair_features_kernel(const float* __restrict__ cx,
                                     const float* __restrict__ cy,
                                     const float* __restrict__ w,
                                     const float* __restrict__ h,
                                     const float* __restrict__ mask, int n,
                                     long long total, float* __restrict__ out) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int j = (int)(idx % n);
    const int i = (int)((idx / n) % n);
    const int b = (int)(idx / ((long long)n * n));
    const long long base = (long long)b * n;

    const float cxi = cx[base + i];
    const float cxj = cx[base + j];
    const float cyi = cy[base + i];
    const float cyj = cy[base + j];
    const float wi = w[base + i];
    const float wj = w[base + j];
    const float hi = h[base + i];
    const float hj = h[base + j];

    // 0: dx = cx_j - cx_i（与 model.py 的 unsqueeze 方向一致）
    const float dx = clampf(cxj - cxi, -20.0f, 20.0f);
    const float dy = clampf(cyj - cyi, -20.0f, 20.0f);
    const float dist = fminf(sqrtf(dx * dx + dy * dy + 1e-8f), 28.0f);

    const float sep_x = fabsf(dx) - 0.5f * (wi + wj);
    const float sep_y = fabsf(dy) - 0.5f * (hi + hj);
    const float gap_x = clampf(sep_x, 0.0f, 20.0f);
    const float gap_y = clampf(sep_y, 0.0f, 20.0f);
    const float ov_x = clampf(-sep_x, 0.0f, 20.0f);
    const float ov_y = clampf(-sep_y, 0.0f, 20.0f);

    const float raw_ov_area = ov_x * ov_y;
    const float ov_area = log1pf(10.0f * raw_ov_area);
    const float is_ov = (ov_x > 1e-6f && ov_y > 1e-6f) ? 1.0f : 0.0f;

    const float h_avg = fmaxf(0.5f * (hi + hj), 1e-4f);
    const float w_avg = fmaxf(0.5f * (wi + wj), 1e-4f);
    const float x_abut =
        expf(-15.0f * (gap_x + ov_x)) * clampf(ov_y / h_avg, 0.0f, 1.0f);
    const float y_abut =
        expf(-15.0f * (gap_y + ov_y)) * clampf(ov_x / w_avg, 0.0f, 1.0f);
    const float abut_score = fmaxf(x_abut, y_abut);

    // 沿最小穿透轴把 i 推离 j（model.py 的 repulse_x / repulse_y）
    const float push_x = (dx >= 0.0f) ? -ov_x : ov_x;
    const float push_y = (dy >= 0.0f) ? -ov_y : ov_y;
    const float use_x = (ov_x <= ov_y) ? 1.0f : 0.0f;
    const float repulse_x = is_ov * use_x * push_x;
    const float repulse_y = is_ov * (1.0f - use_x) * push_y;

    const float m = (mask != nullptr) ? mask[idx] : 1.0f;

    float* dst = out + idx * kPairChannels;
    dst[0] = dx * m;
    dst[1] = dy * m;
    dst[2] = dist * m;
    dst[3] = gap_x * m;
    dst[4] = gap_y * m;
    dst[5] = ov_x * m;
    dst[6] = ov_y * m;
    dst[7] = ov_area * m;
    dst[8] = is_ov * m;
    dst[9] = abut_score * m;
    dst[10] = repulse_x * m;
    dst[11] = repulse_y * m;
}

__global__ void hpwl_b2b_kernel(const double* __restrict__ x,
                                const double* __restrict__ y,
                                const double* __restrict__ w,
                                const double* __restrict__ h,
                                const int64_t* __restrict__ edge_i,
                                const int64_t* __restrict__ edge_j,
                                const double* __restrict__ edge_w, int m,
                                int n, double* __restrict__ out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;

    const int64_t i = edge_i[e];
    const int64_t j = edge_j[e];
    if (i < 0 || j < 0 || i >= n || j >= n) {
        out[e] = 0.0;
        return;
    }

    const double cxi = x[i] + 0.5 * w[i];
    const double cyi = y[i] + 0.5 * h[i];
    const double cxj = x[j] + 0.5 * w[j];
    const double cyj = y[j] + 0.5 * h[j];
    out[e] = edge_w[e] * (fabs(cxj - cxi) + fabs(cyj - cyi));
}

constexpr int kBlock = 256;

}  // namespace

void launch_pair_features(const float* cx, const float* cy, const float* w,
                          const float* h, const float* pair_mask, int batch,
                          int n, float* out, cudaStream_t stream) {
    const long long total = (long long)batch * n * n;
    if (total <= 0) return;
    const long long blocks = (total + kBlock - 1) / kBlock;
    pair_features_kernel<<<(unsigned int)blocks, kBlock, 0, stream>>>(
        cx, cy, w, h, pair_mask, n, total, out);
}

void launch_hpwl_b2b(const double* x, const double* y, const double* w,
                     const double* h, const int64_t* edge_i,
                     const int64_t* edge_j, const double* edge_w, int m,
                     int n, double* out, cudaStream_t stream) {
    if (m <= 0) return;
    const int blocks = (m + kBlock - 1) / kBlock;
    hpwl_b2b_kernel<<<blocks, kBlock, 0, stream>>>(x, y, w, h, edge_i,
                                                   edge_j, edge_w, m, n, out);
}
