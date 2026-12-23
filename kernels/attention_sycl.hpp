#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::kernels {

// Pre-allocated zero-alloc scratch workspace for 2-stage FlashDecoding Split-KV (M=1).
// Required capacities for `max_q_heads`, `max_splits`, `head_dim`:
//   partial_out: max_q_heads * max_splits * head_dim floats
//   partial_m:   max_q_heads * max_splits floats
//   partial_l:   max_q_heads * max_splits floats
struct FlashDecodeScratch {
    float* partial_out = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
    std::size_t max_splits = 0;
};

// Causal GQA Attention with FP16 KV Cache and optional fused Qwen 3.5 / Qwen 4 output gate.
//   Q:        [n_tokens, n_q_heads, head_dim] (with stride `q_head_stride` between heads, default head_dim)
//   out_gate: nullable, [n_tokens, n_q_heads, head_dim] (with stride `gate_head_stride`); if non-null,
//             multiplies output by sigmoid(out_gate) in the epilogue.
//   K_cache:  [max_seq_len, n_kv_heads, head_dim] (FP16)
//   V_cache:  [max_seq_len, n_kv_heads, head_dim] (FP16)
//   out:      [n_tokens, n_q_heads, head_dim] (FP32)
//   positions:[n_tokens] (each token attends causally to KV positions [0 .. positions[t]])
//
// Supports head_dim divisible by 32 up to 512 (covers head_dim=64, 128, 256, 512 for Qwen & Gemma4).
// When n_tokens == 1, kv_len >= 256, and scratch != nullptr, dispatches 2-stage FlashDecoding Split-KV.
sycl::event attention_gqa_causal_f32(
    sycl::queue& q,
    const float* Q,
    const float* out_gate,
    const sycl::half* K_cache,
    const sycl::half* V_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_q_heads,
    std::size_t n_kv_heads,
    std::size_t head_dim,
    float scale,
    std::size_t q_head_stride = 0,
    std::size_t gate_head_stride = 0,
    const FlashDecodeScratch* decode_scratch = nullptr,
    std::size_t decode_kv_len_hint = 0,
    const std::int32_t* qsa_sel_blocks = nullptr,   // optional [n_tokens, qsa_n_top_blocks]
    const std::int32_t* qsa_sel_counts = nullptr,   // optional [n_tokens] (0=dense, >0=sparse)
    std::size_t qsa_n_top_blocks = 0,
    std::size_t qsa_kpool = 4,
    std::size_t sliding_window = 0,                 // >0: attend only to [max(0, pos+1-W), pos]
    std::size_t kv_ring_size = 0,                   // >0: KV cache indexed by (pos % kv_ring_size)
    const float* attn_sinks = nullptr);             // optional [n_q_heads] learned softmax sinks (GPT-OSS)

}  // namespace iearc::kernels
