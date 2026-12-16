#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::vision {

// Standard LayerNorm (mean + variance) with weight & bias:
//   y[m, d] = ((x[m, d] - mean) * inv_std) * weight[d] + bias[d]
sycl::event layernorm_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    std::size_t M,
    std::size_t D,
    float eps);

// In-place bias add: y[m, d] += bias[d]
sycl::event add_bias_f32(
    sycl::queue& q,
    float* y,
    const float* bias,
    std::size_t M,
    std::size_t D);

// In-place bias add + exact GELU (tanh approximation matching PyTorch/ggml):
//   y[m, d] = gelu(y[m, d] + bias[d])
sycl::event add_bias_gelu_f32(
    sycl::queue& q,
    float* y,
    const float* bias,
    std::size_t M,
    std::size_t D);

// In-place residual add: dst[i] += src[i]
sycl::event add_residual_inplace_f32(
    sycl::queue& q,
    float* dst,
    const float* src,
    std::size_t total);

// Qwen3-VL / Qwen4 2D Vision M-RoPE on packed QKV [N, 3 * n_heads * head_dim]:
//   Rotates Q (offset 0) and K (offset n_heads * head_dim) in-place!
//   For each head (head_dim=72, half=36, quarter=18):
//     i in [0..17]:  theta = pos_y[p] * freq_base^(-2*i / 36)
//     i in [18..35]: theta = pos_x[p] * freq_base^(-2*(i-18) / 36)
//     pairs (i, i + 36) rotated with NeoX convention.
sycl::event vision_rope_2d_qkv_f32(
    sycl::queue& q,
    float* qkv,
    const std::int32_t* pos_y,
    const std::int32_t* pos_x,
    std::size_t n_pos,
    std::size_t n_heads,
    std::size_t head_dim,
    float freq_base = 10000.0f);

// Bidirectional Multi-Head Self-Attention on packed QKV [N, 3 * n_heads * head_dim] -> out [N, n_heads * head_dim]
sycl::event vision_attn_bidir_f32(
    sycl::queue& q,
    const float* qkv,
    float* out,
    std::size_t n_pos,
    std::size_t n_heads,
    std::size_t head_dim,
    float scale);

}  // namespace iearc::vision
