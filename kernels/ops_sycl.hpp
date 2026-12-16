#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::kernels {

// RMSNorm: out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * (weight[i] + weight_offset)
sycl::event rmsnorm_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset = 0.0f);

// Fused Per-Head RMSNorm (optional) + Partial NeoX RoPE (rope_dim <= head_dim).
// Input/Output: [n_tokens, n_heads, head_dim] (with optional `head_stride >= head_dim`, default head_dim).
// Supports in-place execution (in == out) and interleaved [Q, gate] buffers (head_stride = 2*head_dim).
sycl::event partial_rope_f32(
    sycl::queue& q,
    const float* in,
    const float* head_norm_w,  // nullable
    float* out,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    float freq_base,
    float rms_eps,
    float norm_weight_offset = 0.0f,
    std::size_t head_stride = 0,
    const std::int32_t* pos_mrope = nullptr);  // optional [n_tokens, 3] (t, h, w) IMRoPE coordinates

// Fused K-RMSNorm (optional) + Partial NeoX RoPE + Direct FP16 KV-Cache write.
// K_in, V_in: [n_tokens, n_kv_heads, head_dim] (FP32)
// K_cache, V_cache: [max_seq_len, n_kv_heads, head_dim] (FP16) written at positions[t]
sycl::event rope_and_kv_write_fp16(
    sycl::queue& q,
    const float* k_in,
    const float* v_in,
    const float* k_norm_w,  // nullable
    sycl::half* k_cache,
    sycl::half* v_cache,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_kv_heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    float freq_base,
    float rms_eps,
    float norm_weight_offset = 0.0f,
    const std::int32_t* pos_mrope = nullptr);  // optional [n_tokens, 3] (t, h, w) IMRoPE coordinates

// SwiGLU: out[i] = silu(gate[i]) * up[i]
sycl::event swiglu_f32(
    sycl::queue& q,
    const float* gate,
    const float* up,
    float* out,
    std::size_t n);

// Residual add: out[i] = a[i] + b[i] (safe when out == a or out == b)
sycl::event add_residual_f32(
    sycl::queue& q,
    const float* a,
    const float* b,
    float* out,
    std::size_t n);

}  // namespace iearc::kernels
