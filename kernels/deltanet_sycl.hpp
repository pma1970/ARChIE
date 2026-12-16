#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>

namespace iearc::kernels {

// Causal Depthwise Conv1D (kernel_size=4) + SiLU with in-place shift-state update.
//   in_qkv:       [n_tokens, channels] (FP32)
//   conv_w:       [channels, 4] (row-major FP32)
//   conv_state:   [3, channels] (FP32, updated in-place)
//   out_qkv:      [n_tokens, channels] (FP32)
//   conv_history: optional [n_tokens-1, 3, channels] checkpoint after each token t < n_tokens-1
//                 (used for zero-replay speculative decoding rollback).
sycl::event causal_conv1d_silu_f32(
    sycl::queue& q,
    const float* in_qkv,
    const float* conv_w,
    float* conv_state,
    float* out_qkv,
    std::size_t n_tokens,
    std::size_t channels,
    float* conv_history = nullptr);

// Register-resident Gated DeltaNet recurrence + fused L2-norm + fused Gated RMSNorm output.
// Keeps the 128x128 per-head state matrix S in Xe GRF float4 registers across all `n_tokens`
// in a prefill/decode chunk (1 DRAM read + 1 DRAM write of state per chunk regardless of M!).
//   state_history: optional [n_tokens-1, n_v_heads, head_dim, head_dim] checkpoint after each
//                  token t < n_tokens-1 for zero-replay speculative rollback.
sycl::event gated_deltanet_step_f32(
    sycl::queue& q,
    const float* qkv_conv,
    const float* z_gate,
    const float* alpha,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm,
    float* state,
    float* out,
    std::size_t n_tokens,
    std::size_t n_qk_heads,
    std::size_t n_v_heads,
    std::size_t head_dim,
    float eps,
    float norm_weight_offset = 0.0f,
    float* state_history = nullptr,
    bool use_sigmoid_gate = false);

}  // namespace iearc::kernels
