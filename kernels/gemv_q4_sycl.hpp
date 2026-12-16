#pragma once

#include "core/tensor.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>

namespace iearc::kernels {

// High-bandwidth SIMD16 Q4_ARC GEMV for decode (M=1):
//   y[n] = dot(W[n, :], x[:]) + (residual ? residual[n] : 0)
// Supports Q4_ARC_G32 and Q4_ARC_G128. Uses 64B cache-line coalesced loads and SLM activation cache.
sycl::event gemv_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

// Small-batch (2 <= M <= 8) Q4_ARC multi-token GEMV optimized for speculative decoding verification:
// Reads W[N, K] from DRAM ONCE and accumulates all M activation rows simultaneously in registers!
sycl::event gemv_q4_arc_small_m_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

// Fused RMSNorm + Q4_ARC GEMV (M=1):
//   x_norm = rmsnorm(x, norm_w, eps, norm_weight_offset)  [computed & kept in SLM]
//   y[n]   = dot(W[n, :], x_norm[:]) + (residual ? residual[n] : 0)
sycl::event rmsnorm_gemv_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset = 0.0f,
    const float* residual = nullptr);

// Fused RMSNorm + Dual Gate/Up Q4_ARC GEMV + SwiGLU (M=1):
//   x_norm = rmsnorm(x, norm_w, eps, norm_weight_offset)  [computed & kept in SLM]
//   out[n] = silu(dot(W_gate[n, :], x_norm)) * dot(W_up[n, :], x_norm)
// Eliminates 3 kernel launches and 2 full intermediate buffers of size N.
sycl::event rmsnorm_gate_up_swiglu_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const TensorView& W_gate,
    const TensorView& W_up,
    float* out,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset = 0.0f);

// FP16 GEMV fallback for numerical verification mode:
//   y[n] = dot(W_fp16[n, :], x[:]) + (residual ? residual[n] : 0)
sycl::event gemv_fp16_f32(
    sycl::queue& q,
    const float* x,
    const sycl::half* W,
    float* y,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

// High-bandwidth SIMD16 Q8_ARC_G32 GEMV for sensitive non-MoE layers (M=1 and small-batch M=2..8)
sycl::event gemv_q8_arc_f32(
    sycl::queue& q,
    const float* x,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

sycl::event gemv_q8_arc_small_m_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr);

// Fused Dual Gate/Up Q8_ARC_G32 GEMV + SwiGLU (for M=1..8, e.g. Qwen4 Shared Expert):
//   out[m, n] = silu(dot(W_gate[n, :], X[m, :])) * dot(W_up[n, :], X[m, :])
// Reads X into SLM once, streams both matrices in one launch, and uses Split-K for small N.
sycl::event gate_up_swiglu_q8_arc_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W_gate,
    const TensorView& W_up,
    float* out,
    std::size_t M,
    std::size_t N,
    std::size_t K);

}  // namespace iearc::kernels
