#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::kernels {

// Mamba-2 Causal Conv1D (kernel_size=4) + optional bias + SiLU on xBC slice of zxBCdt:
//   zxBCdt:     [M, d_in_proj] FP32 (reads xBC at column offset `xbc_offset`, length `d_conv_ch`)
//   conv_state: [d_conv - 1, d_conv_ch] FP32 (updated in-place with last d_conv-1 raw xBC vectors)
//   conv_w:     [d_conv_ch, d_conv] FP32
//   conv_b:     [d_conv_ch] FP32 (optional, may be nullptr)
//   xbc_out:    [M, d_conv_ch] FP32
//   conv_history_out: optional [max_history_steps, d_conv - 1, d_conv_ch] FP32 for speculative rollback
sycl::event mamba2_conv1d_silu_f32(
    sycl::queue& q,
    const float* zxBCdt,
    float* conv_state,
    const float* conv_w,
    const float* conv_b,
    float* xbc_out,
    std::size_t M,
    std::size_t d_in_proj,
    std::size_t xbc_offset,
    std::size_t d_conv_ch,
    std::size_t d_conv = 4,
    float* conv_history_out = nullptr,
    std::size_t max_history_steps = 0);

// Mamba-2 SSM Recurrence + Skip D + SiLU(z) Gate (Xe2 GRF-resident SIMD16 kernel):
//   zxBCdt:     [M, d_in_proj] FP32 (reads z at offset 0 [d_inner], dt at offset dt_offset [n_head])
//   xbc_silu:   [M, d_conv_ch] FP32 (reads x [0..d_inner), B [d_inner..+n_group*d_state), C [+n_group*d_state))
//   ssm_state:  [n_head, head_dim, d_state] FP32 (updated in-place)
//   ssm_dt_b:   [n_head] FP32
//   ssm_a:      [n_head] FP32 (negative decay)
//   ssm_d:      [n_head] FP32 (skip connection)
//   y_out:      [M, d_inner] FP32 = (y_ssm + x * ssm_d[h]) * silu(z)
//   ssm_history_out: optional [max_history_steps, n_head, head_dim, d_state] FP32 for speculative rollback
sycl::event mamba2_ssm_scan_gated_f32(
    sycl::queue& q,
    const float* zxBCdt,
    const float* xbc_silu,
    float* ssm_state,
    const float* ssm_dt_b,
    const float* ssm_a,
    const float* ssm_d,
    float* y_out,
    std::size_t M,
    std::size_t d_in_proj,
    std::size_t dt_offset,
    std::size_t d_conv_ch,
    std::size_t n_head,
    std::size_t head_dim,
    std::size_t n_group,
    std::size_t d_state,
    float* ssm_history_out = nullptr,
    std::size_t max_history_steps = 0);

// Grouped RMSNorm in-place on [M, d_inner] split into `n_group` groups of `d_inner / n_group` channels:
//   weight: [d_inner] FP32 (matches GGUF ssm_norm.weight [d_inner / n_group, n_group])
sycl::event mamba2_grouped_rmsnorm_f32(
    sycl::queue& q,
    float* y,
    const float* weight,
    std::size_t M,
    std::size_t d_inner,
    std::size_t n_group,
    float eps);

// Elementwise Squared-ReLU in-place: x[i] = max(0, x[i])^2 (for Nemotron-H MLP & Shared Expert)
sycl::event relu_sqr_inplace_f32(
    sycl::queue& q,
    float* x,
    std::size_t count);

// Direct NoPE FP32 -> FP16 KV Cache Write (for Nemotron-H NoPE Attention layers):
//   k_in, v_in: [M, n_kv_heads * head_dim] FP32
//   k_cache, v_cache: [max_seq, n_kv_heads, head_dim] FP16 written at [start_pos .. start_pos + M)
sycl::event nope_kv_cache_write_fp16(
    sycl::queue& q,
    const float* k_in,
    const float* v_in,
    sycl::half* k_cache,
    sycl::half* v_cache,
    std::size_t M,
    std::size_t start_pos,
    std::size_t n_kv_heads,
    std::size_t head_dim);

}  // namespace iearc::kernels
