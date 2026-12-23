#pragma once

#include "core/tensor.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace iearc::kernels {

// MoE Top-K Router on GPU:
//   logits = x_norm @ gate_w^T  [M, n_experts] (gate_w is F32 [n_experts, hidden])
//   probs  = softmax(logits)
//   Selects top_k experts per token and renormalizes their weights to sum to 1.0.
//   Optional `router_logits_scratch` ([M, n_experts] floats) enables multi-WG parallel projection
//   across all 12 Xe-cores (~5x faster router!).
sycl::event moe_router_topk_f32(
    sycl::queue& q,
    const float* x_norm,
    const float* gate_w,
    std::int32_t* topk_ids,    // [M, top_k]
    float* topk_weights,       // [M, top_k]
    std::size_t M,
    std::size_t hidden_size,
    std::size_t n_experts,
    std::size_t top_k,
    bool norm_topk_prob = true,
    float* router_logits_scratch = nullptr,
    const float* per_expert_scale = nullptr,   // optional [n_experts] Gemma4 down_exps.scale
    const float* router_bias = nullptr,        // optional [n_experts] GPT-OSS ffn_gate_inp.bias
    bool softmax_after_topk = false,           // GPT-OSS: pick top-K on raw logits, then softmax over top-K
    bool use_sigmoid = false,                  // DeepSeek2/GLM-4.7: sigmoid(logits) instead of softmax
    const float* exp_probs_bias = nullptr,     // DeepSeek2/GLM-4.7: bias added to probs for selection only
    float weights_scale = 1.0f);               // DeepSeek2/GLM-4.7: final scalar multiplier (e.g. 1.8)

// Fused MoE Expert Gate + Up + SwiGLU over 3D Q4_ARC expert tensors:
//   W_gate_exps: [n_experts, moe_inter, hidden_size] (Q4_ARC_G32 or Q4_ARC_G128)
//   W_up_exps:   [n_experts, moe_inter, hidden_size] (matching Q4_ARC dtype)
//   x_norm:      [M, hidden_size] (FP32)
//   topk_ids:    [M, top_k] (int32)
//   out_mid:     [M, top_k, moe_inter] (FP32) = silu(W_gate[e] @ x) * (W_up[e] @ x)
sycl::event moe_gate_up_swiglu_q4_arc_f32(
    sycl::queue& q,
    const float* x_norm,
    const TensorView& W_gate_exps,
    const TensorView& W_up_exps,
    const std::int32_t* topk_ids,
    float* out_mid,
    std::size_t M,
    std::size_t top_k,
    std::size_t moe_inter,
    std::size_t hidden_size,
    bool use_geglu = false,
    bool use_oai_swiglu = false,
    const float* gate_bias = nullptr,   // optional [n_experts, moe_inter] F32 (GPT-OSS)
    const float* up_bias = nullptr,     // optional [n_experts, moe_inter] F32 (GPT-OSS)
    bool use_relu_sqr = false);         // Nemotron-H: 2-matrix MoE (up + relu^2, no gate!)

// Fused MoE Expert Down projection + weighted sum over top_k experts + residual add:
//   W_down_exps:  [n_experts, hidden_size, moe_inter] (Q4_ARC_G32 or Q4_ARC_G128)
//   mid:          [M, top_k, moe_inter] (FP32)
//   topk_ids:     [M, top_k]
//   topk_weights: [M, top_k]
//   out:          [M, hidden_size] = residual + sum_{k=0..top_k-1} topk_weights[m,k] * (W_down[e] @ mid[m,k])
sycl::event moe_down_accumulate_q4_arc_f32(
    sycl::queue& q,
    const float* mid,
    const TensorView& W_down_exps,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    float* out,
    std::size_t M,
    std::size_t top_k,
    std::size_t hidden_size,
    std::size_t moe_inter,
    const float* residual = nullptr,
    const float* down_bias = nullptr);  // optional [n_experts, hidden_size] F32 (GPT-OSS)

// Shared-expert sigmoid scalar gate + accumulate into `out`:
//   gate_scalar[m] = sigmoid(dot(x_norm[m], shexp_gate_inp))
//   out[m, i]     += gate_scalar[m] * shexp_out[m, i]
sycl::event moe_add_gated_shared_expert_f32(
    sycl::queue& q,
    const float* x_norm,
    const float* shexp_gate_inp,  // [hidden_size] F32
    const float* shexp_out,       // [M, hidden_size] FP32
    float* out,                   // [M, hidden_size] FP32 (accumulated in-place)
    std::size_t M,
    std::size_t hidden_size);

// Pre-allocated tiny VRAM scratch (~16 KiB) for zero-CPU-sync Expert-Grouped MoE Prefill.
struct MoeGroupedScratch {
    static constexpr std::size_t kTileT = 16;  // Matches 2x Intel Xe2 DPAS kTM=8 tiles!
    std::int32_t* sorted_mk = nullptr;    // Device [max_M * top_k]
    std::int32_t* tile_expert = nullptr;  // Device [max_tiles]
    std::int32_t* tile_start = nullptr;   // Device [max_tiles]
    std::int32_t* tile_len = nullptr;     // Device [max_tiles]
    std::uint32_t* tile_count = nullptr;  // Device [1]
    std::size_t max_tiles = 0;
};

// Stage 0 (100% GPU, zero CPU sync): buckets M*top_k routing pairs by expert into compact
// tiles of up to kTileT=8 tokens sharing the same expert weights!
sycl::event moe_group_tokens_by_expert(
    sycl::queue& q,
    const std::int32_t* topk_ids,  // [M, top_k]
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    const MoeGroupedScratch& scratch);

// Stage 1: Expert-Grouped Gate+Up+SwiGLU/GeGLU prefill kernel:
// Reads W_gate[e] and W_up[e] ONCE from DRAM per tile of up to 8 tokens (4x-7x less weight traffic!).
sycl::event moe_grouped_gate_up_swiglu_q4_arc_f32(
    sycl::queue& q,
    const float* x_norm,
    const TensorView& W_gate_exps,
    const TensorView& W_up_exps,
    const MoeGroupedScratch& scratch,
    float* out_mid,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    std::size_t moe_inter,
    std::size_t hidden_size,
    bool use_geglu = false,
    bool use_oai_swiglu = false,
    const float* gate_bias = nullptr,
    const float* up_bias = nullptr,
    bool use_relu_sqr = false);

// Stage 2: Expert-Grouped Down projection + weighted atomic scatter + optional residual:
// Reads W_down[e] ONCE from DRAM per tile of up to 8 tokens!
sycl::event moe_grouped_down_scatter_q4_arc_f32(
    sycl::queue& q,
    const float* mid,
    const TensorView& W_down_exps,
    const float* topk_weights,
    const MoeGroupedScratch& scratch,
    float* out,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    std::size_t hidden_size,
    std::size_t moe_inter,
    const float* residual = nullptr,
    const float* down_bias = nullptr);

// Single-launch vectorized (16-byte uint4) GPU scatter-upload from pinned USM Host staging
// directly into USM Device GpuExpertCache slots (eliminates WDDM pageable q.memcpy traps!).
sycl::event moe_cache_upload_experts(
    sycl::queue& q,
    const std::uint8_t* src_g_qs,
    const std::uint8_t* src_g_sc,
    const std::uint8_t* src_u_qs,
    const std::uint8_t* src_u_sc,
    const std::uint8_t* src_d_qs,
    const std::uint8_t* src_d_sc,
    std::uint8_t* dst_g_qs,
    std::uint8_t* dst_g_sc,
    std::uint8_t* dst_u_qs,
    std::uint8_t* dst_u_sc,
    std::uint8_t* dst_d_qs,
    std::uint8_t* dst_d_sc,
    const std::int32_t* dst_slots,
    std::size_t n_batch,
    std::size_t gu_qs_bytes,
    std::size_t gu_sc_bytes,
    std::size_t dn_qs_bytes,
    std::size_t dn_sc_bytes);

}  // namespace iearc::kernels
