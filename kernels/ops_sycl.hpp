#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::kernels {

// RMSNorm: out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * (weight ? (weight[i] + weight_offset) : 1.0f)
sycl::event rmsnorm_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,  // nullable -> weightless RMSNorm
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset = 0.0f);

// Fused Per-Head RMSNorm (optional) + Partial/Proportional NeoX RoPE (rope_dim <= head_dim).
// Input/Output: [n_tokens, n_heads, head_dim] (with optional `head_stride >= head_dim`, default head_dim).
// Supports in-place execution (in == out), interleaved [Q, gate] buffers, 3D IMRoPE, and Gemma4 `rope_freqs`.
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
    const std::int32_t* pos_mrope = nullptr,   // optional [n_tokens, 3] (t, h, w) IMRoPE coordinates
    const float* rope_freqs = nullptr);        // optional [rope_dim/2] inverse frequency divisors (Gemma4)

// Fused K-RMSNorm (optional) + Partial/Proportional NeoX RoPE + optional V-RMSNorm + Direct FP16 KV-Cache write.
// K_in, V_in: [n_tokens, n_kv_heads, head_dim] (FP32)
// K_cache, V_cache: [cache_slots, n_kv_heads, head_dim] (FP16) written at positions[t] (% kv_ring_size if > 0)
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
    const std::int32_t* pos_mrope = nullptr,   // optional [n_tokens, 3] (t, h, w) IMRoPE coordinates
    const float* rope_freqs = nullptr,         // optional [rope_dim/2] inverse frequency divisors (Gemma4)
    bool v_weightless_norm = false,            // Gemma4: per-head weightless RMSNorm on V before cache write
    std::size_t kv_ring_size = 0);             // >0: ring-buffer slot = pos % kv_ring_size (SWA layers)

// SwiGLU: out[i] = silu(gate[i]) * up[i]
sycl::event swiglu_f32(
    sycl::queue& q,
    const float* gate,
    const float* up,
    float* out,
    std::size_t n);

// GeGLU (gelu_pytorch_tanh): out[i] = gelu_tanh(gate[i]) * up[i]
sycl::event geglu_f32(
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

// Scalar multiply: out[i] = x[i] * scalar (in-place safe)
sycl::event scale_f32(
    sycl::queue& q,
    const float* x,
    float* out,
    std::size_t n,
    float scalar);

// Residual add + device-scalar multiply: out[i] = (a[i] + b[i]) * (*dev_scalar)
sycl::event add_and_scale_dev_f32(
    sycl::queue& q,
    const float* a,
    const float* b,
    const float* dev_scalar,
    float* out,
    std::size_t n);

// Fused Gemma4 router input: out[r, i] = weightless_rmsnorm(x[r], eps)[i] * scalar * vec_scale[i]
sycl::event rmsnorm_scale_mul_f32(
    sycl::queue& q,
    const float* x,
    const float* vec_scale,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float scalar);

// Final logit soft-capping (in-place): x[i] = cap * tanh(x[i] / cap)
sycl::event softcap_tanh_f32(
    sycl::queue& q,
    float* x,
    std::size_t n,
    float cap);

}  // namespace iearc::kernels
