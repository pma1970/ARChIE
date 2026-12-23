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
    const float* rope_freqs = nullptr,         // optional [rope_dim/2] inverse frequency divisors (Gemma4)
    const float* rope_inv_freqs = nullptr,     // optional [rope_dim/2] precomputed inv_freq (e.g. YaRN)
    float rope_mscale = 1.0f);                 // optional YaRN cos/sin magnitude scale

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
    std::size_t kv_ring_size = 0,              // >0: ring-buffer slot = pos % kv_ring_size (SWA layers)
    const float* rope_inv_freqs = nullptr,     // optional [rope_dim/2] precomputed inv_freq (e.g. YaRN)
    float rope_mscale = 1.0f);                 // optional YaRN cos/sin magnitude scale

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

// In-place broadcast bias add: y[m * N + n] += bias[n]
sycl::event add_bias_f32(
    sycl::queue& q,
    float* y,
    const float* bias,
    std::size_t M,
    std::size_t N);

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

// Fused RMSNorm + Residual Add (Gemma 4 post-attn / post-MoE):
//   out[r, i] = residual[r, i] + rmsnorm(x[r], weight, eps, weight_offset)[i]
// Safe when out == x or out == residual.
sycl::event rmsnorm_add_residual_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    const float* residual,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset = 0.0f);

// Fused RMSNorm + Residual Add + optional Device-Scalar Multiply (Gemma 4 layer epilogue):
//   out[r, i] = (residual[r, i] + rmsnorm(x[r], weight, eps)[i]) * (dev_scalar ? dev_scalar[0] : 1.0f)
sycl::event rmsnorm_add_and_scale_dev_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    const float* residual,
    const float* dev_scalar,  // nullable
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset = 0.0f);

// In-place GPU repetition/presence penalty over unique token IDs in `unique_ids[0..n_unique-1]`.
sycl::event apply_logit_penalties_f32(
    sycl::queue& q,
    float* logits,
    const std::int32_t* unique_ids,
    std::size_t n_unique,
    std::size_t vocab_size,
    float repetition_penalty,
    float presence_penalty);

// High-speed GPU Logit Argmax & Adaptive Threshold Candidate Filter (eliminates 1 MB D2H + CPU scan!).
// - Uses Device-memory scratch + SLM-aggregated atomics (ZERO USM Shared atomics!).
// - Stage 1+2: Exact global argmax (`out_max_val[0]`, `out_argmax_id[0]`).
// - If `target_min_cands > 0` (i.e. temp > 0):
//   Stage 3: 128-bin SLM+Device histogram of (max_val - logit) chooses exact tight cutoff
//            containing >= target_min_cands and <= max_cands (zero overflow, zero contention!).
//   Stage 4: Per-WG SLM gather + 1 Device atomic per WG writes exact candidates into Device buffers.
sycl::event logits_argmax_and_filter_f32(
    sycl::queue& q,
    const float* logits,
    std::size_t vocab_size,
    float max_cutoff_delta,          // <= 0 -> argmax only (greedy)
    std::size_t target_min_cands,    // e.g. max(top_k, 64)
    std::size_t max_cands,           // e.g. 4096
    float* block_max_scratch,        // Device [64]
    std::int32_t* block_id_scratch,  // Device [64]
    std::uint32_t* hist_scratch,     // Device [128]
    float* dev_cand_vals,            // Device [max_cands]
    std::int32_t* dev_cand_ids,      // Device [max_cands]
    std::uint32_t* dev_cand_count,   // Device [1]
    float* out_max_val,              // Shared [1]
    std::int32_t* out_argmax_id,     // Shared [1]
    float* out_chosen_cutoff,        // Device [1] (or Shared [1])
    std::uint32_t* out_cand_count);  // Shared [1]

}  // namespace iearc::kernels
