// pybind11 bindings for the FloorSet CUDA ops.
//
// Build (requires CUDA toolkit + NVIDIA GPU, e.g. through torch's loader):
//   torch.utils.cpp_extension.load(
//       name="floorset_cuda_ops",
//       sources=["binding.cpp", "pairwise_ops.cu"], ...)
// The Python wrapper in cuda_kernels/cuda_ops.py does this automatically and
// falls back to a pure-torch reference when no GPU/toolkit is present.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <vector>

#include "launchers.h"

namespace {

void check_2d_float(const torch::Tensor& t, const char* name, int64_t batch,
                    int64_t n) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.size(0) == batch && t.size(1) == n,
                name, " must have shape [B, N]");
}

void check_1d_double(const torch::Tensor& t, const char* name, int64_t n) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat64, name, " must be float64");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.numel() == n, name, " must have N elements");
}

std::vector<torch::Tensor> pair_features(torch::Tensor cx, torch::Tensor cy,
                                         torch::Tensor w, torch::Tensor h,
                                         c10::optional<torch::Tensor> pair_mask) {
    TORCH_CHECK(cx.dim() == 2, "cx must be [B, N]");
    const int64_t batch = cx.size(0);
    const int64_t n = cx.size(1);
    check_2d_float(cx, "cx", batch, n);
    check_2d_float(cy, "cy", batch, n);
    check_2d_float(w, "w", batch, n);
    check_2d_float(h, "h", batch, n);

    const float* mask_ptr = nullptr;
    if (pair_mask.has_value()) {
        const auto& m = pair_mask.value();
        TORCH_CHECK(m.is_cuda() && m.scalar_type() == torch::kFloat32 &&
                        m.is_contiguous(),
                    "pair_mask must be contiguous CUDA float32");
        TORCH_CHECK(m.dim() == 3 && m.size(0) == batch && m.size(1) == n &&
                        m.size(2) == n,
                    "pair_mask must have shape [B, N, N]");
        mask_ptr = m.data_ptr<float>();
    }

    const int64_t total = batch * n * n;
    TORCH_CHECK(total < (int64_t)1 << 31, "B * N * N too large for int32 grid");

    const at::cuda::CUDAGuard guard(cx.device());
    auto out = torch::empty({batch, n, n, 12}, cx.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    launch_pair_features(cx.data_ptr<float>(), cy.data_ptr<float>(),
                         w.data_ptr<float>(), h.data_ptr<float>(), mask_ptr,
                         (int)batch, (int)n, out.data_ptr<float>(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out};
}

torch::Tensor hpwl_b2b(torch::Tensor x, torch::Tensor y, torch::Tensor w,
                       torch::Tensor h, torch::Tensor edges) {
    TORCH_CHECK(edges.is_cuda(), "edges must be a CUDA tensor");
    TORCH_CHECK(edges.dim() == 2 && (edges.size(1) == 2 || edges.size(1) == 3),
                "edges must be [M, 2] or [M, 3] (i, j[, weight])");
    const int64_t n = x.numel();
    const int64_t m = edges.size(0);
    check_1d_double(x, "x", n);
    check_1d_double(y, "y", n);
    check_1d_double(w, "w", n);
    check_1d_double(h, "h", n);

    const at::cuda::CUDAGuard guard(x.device());
    auto edge_i = edges.select(1, 0).to(torch::kLong).contiguous();
    auto edge_j = edges.select(1, 1).to(torch::kLong).contiguous();
    torch::Tensor edge_w;
    if (edges.size(1) >= 3) {
        edge_w = edges.select(1, 2).to(torch::kDouble).contiguous();
    } else {
        edge_w = torch::ones({m}, x.options());
    }

    auto out = torch::empty({m}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_hpwl_b2b(x.data_ptr<double>(), y.data_ptr<double>(),
                    w.data_ptr<double>(), h.data_ptr<double>(),
                    edge_i.data_ptr<int64_t>(), edge_j.data_ptr<int64_t>(),
                    edge_w.data_ptr<double>(), (int)m, (int)n,
                    out.data_ptr<double>(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.sum();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pair_features", &pair_features, "Fused 12-channel pair geometry",
          py::arg("cx"), py::arg("cy"), py::arg("w"), py::arg("h"),
          py::arg("pair_mask") = py::none());
    m.def("hpwl_b2b", &hpwl_b2b, "Official b2b HPWL (per-edge values summed)",
          py::arg("x"), py::arg("y"), py::arg("w"), py::arg("h"),
          py::arg("edges"));
}
