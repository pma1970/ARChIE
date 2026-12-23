#pragma once

#include "core/tensor.hpp"
#include "kernels/attention_sycl.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::kernels {

// DeepSeek2 / GLM-4.7-Flash Multi-Head Latent Attention (MLA) absorbed Q projection + NORM RoPE:
//   q_in:     [M, n_heads, nope_dim + rope_dim] (FP32, e.g. [M, 20, 192 + 64 = 256])
//   W_k_b:    [n_heads, kv_lora_rank, nope_dim] (Q8_ARC_G32, F16, or F32, e.g. [20, 512, 192])
//   positions:[M] (int32)
//   Q_out:    [M, n_heads, kv_lora_rank + rope_dim] (FP32, e.g. [M, 20, 512 + 64 = 576])
// Computes:
//   Q_out[m, h, 0 .. kv_lora_rank-1]     = W_k_b[h] @ q_in[m, h, 0 .. nope_dim-1]
//   Q_out[m, h, kv_lora_rank .. +rope-1] = rope_norm(q_in[m, h, nope_dim .. +rope-1], pos[m])
sycl::event mla_q_absorb_and_rope_f32(
    sycl::queue& q,
    const float* q_in,
    const TensorView& W_k_b,
    float* Q_out,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t n_heads,
    std::size_t nope_dim,
    std::size_t rope_dim,
    std::size_t kv_lora_rank,
    float rope_freq_base);

// DeepSeek2 / GLM-4.7-Flash MLA KV latent RMSNorm + NORM RoPE + single FP16 KV-Cache write:
//   kv_in:     [M, kv_lora_rank + rope_dim] (FP32, e.g. [M, 576])
//   kv_norm_w: [kv_lora_rank] (FP32)
//   kv_cache:  [max_seq_len, kv_lora_rank + rope_dim] (FP16 — shared K & V latent cache!)
//   positions: [M] (int32)
sycl::event mla_kv_norm_rope_write_fp16(
    sycl::queue& q,
    const float* kv_in,
    const float* kv_norm_w,
    sycl::half* kv_cache,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t kv_lora_rank,
    std::size_t rope_dim,
    float rms_eps,
    float rope_freq_base);

// DeepSeek2 / GLM-4.7-Flash Causal MLA Attention (MQA with n_kv_heads = 1, k_dim != v_dim):
//   Q:        [M, n_heads, k_dim] (FP32, k_dim = kv_lora_rank + rope_dim = 576)
//   KV_cache: [max_seq_len, k_dim] (FP16; first v_dim = kv_lora_rank = 512 elements serve as V!)
//   out:      [M, n_heads, v_dim] (FP32, v_dim = 512)
//   scale:    1.0f / sqrt(n_embd_head_k_mla) (= 1/sqrt(256) for GLM-4.7-Flash)
// Supports both single-stage (prefill / short decode) and 2-stage FlashDecoding Split-KV (M=1, kv>=256).
sycl::event attention_mla_causal_f32(
    sycl::queue& q,
    const float* Q,
    const sycl::half* KV_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t n_heads,
    std::size_t k_dim,
    std::size_t v_dim,
    float scale,
    const FlashDecodeScratch* decode_scratch = nullptr,
    std::size_t decode_kv_len_hint = 0);

// DeepSeek2 / GLM-4.7-Flash MLA V-Expansion per head:
//   attn_latent: [M, n_heads, kv_lora_rank] (FP32, e.g. [M, 20, 512])
//   W_v_b:       [n_heads, v_head_dim, kv_lora_rank] (Q8_ARC_G32, F16, or F32, e.g. [20, 256, 512])
//   out:         [M, n_heads, v_head_dim] (FP32, e.g. [M, 20, 256] -> [M, 5120])
sycl::event mla_v_expand_f32(
    sycl::queue& q,
    const float* attn_latent,
    const TensorView& W_v_b,
    float* out,
    std::size_t M,
    std::size_t n_heads,
    std::size_t v_head_dim,
    std::size_t kv_lora_rank);

}  // namespace iearc::kernels
