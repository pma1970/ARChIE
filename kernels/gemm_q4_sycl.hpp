#pragma once

#include "core/tensor.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>

namespace iearc::kernels {

// High-throughput Q4_ARC GEMM for prefill (M >= 1):
//   Y[M, N] = X[M, K] * W[N, K]^T + (residual ? residual[M, N] : 0)
// Automatically routes:
//   - M == 1        -> high-bandwidth SIMD16 GEMV
//   - M > 1 (DPAS)  -> XMX/DPAS joint_matrix FP16->FP32 with on-the-fly Q4->FP16 SLM tiling
//   - fallback      -> SLM-tiled FP32 GEMM
sycl::event gemm_q4_arc_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr,
    bool force_no_dpas = false);

// High-throughput Q8_ARC_G32 GEMM (XMX/DPAS for prefill, SIMD16 GEMV for decode):
//   Y[M, N] = X[M, K] * W_q8[N, K]^T + (residual ? residual[M, N] : 0)
sycl::event gemm_q8_arc_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr,
    bool force_no_dpas = false);

// FP16 GEMM fallback for numerical verification mode:
//   Y[M, N] = X[M, K] * W_fp16[N, K]^T + (residual ? residual[M, N] : 0)
sycl::event gemm_fp16_f32(
    sycl::queue& q,
    const float* X,
    const sycl::half* W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

// FP32 GEMM/GEMV for small precision-critical projections (e.g., ssm_alpha, MoE router gates):
//   Y[M, N] = X[M, K] * W_f32[N, K]^T + (residual ? residual[M, N] : 0)
sycl::event gemm_f32(
    sycl::queue& q,
    const float* X,
    const float* W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

}  // namespace iearc::kernels
