#pragma once

#include "core/tensor.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>

namespace iearc::kernels {

// Broadcasts single-stream embeddings x[M, H] into hc identical residual streams res_hc[M, hc, H].
sycl::event hc_init_streams_f32(
    sycl::queue& q,
    const float* x,
    float* res_hc,
    std::size_t M,
    std::size_t hc,
    std::size_t H);

// Per-stream grouped RMSNorm: for each (m, s), normalizes res_hc[m, s, 0..H-1] independently
// and multiplies by w_norm[s, 0..H-1] (+1 already folded in GGUF). Writes flat xn[M, hc * H].
sycl::event hc_grouped_rmsnorm_f32(
    sycl::queue& q,
    const float* res_hc,
    const float* w_norm,
    float* xn,
    std::size_t M,
    std::size_t hc,
    std::size_t H,
    float eps);

// Splits & scales combined `lo_inject[M, low_rank + hc]` (or `lo[M, low_rank]` if inject_out == nullptr):
//   lo_out[m, i]     = silu(lo_inject[m, i] * inv_hc)
//   inject_out[m, s] = lo_inject[m, low_rank + s] * inv_hc
sycl::event hc_split_scale_silu_f32(
    sycl::queue& q,
    const float* lo_inject,
    float* lo_out,
    float* inject_out,
    std::size_t M,
    std::size_t low_rank,
    std::size_t hc);

// Fused HC pre-gate + stream mean (matches ggml_dsv4_hc_pre_gated):
//   mixed[m, d] = (1 / hc) * sum_{s=0..hc-1} (xn[m, s*H + d] * sigmoid(gate[m, s*H + d]))
sycl::event hc_pre_gate_mean_f32(
    sycl::queue& q,
    const float* xn,
    const float* gate,
    float* mixed,
    std::size_t M,
    std::size_t hc,
    std::size_t H);

// Fused M=1 Qwen4 mHC Down+Split+Scale+SiLU (Q8_ARC_G32 or Q4_ARC_G32/G128):
//   Eliminates hc_lo_inj buffer + hc_split_scale_silu_f32 launch (81 launches/token saved!).
sycl::event hc_down_split_silu_m1_f32(
    sycl::queue& q,
    const float* xn,
    const TensorView& W_down,
    float* lo_out,
    float* inject_out,  // nullable when W_down has only low_rank rows (output head)
    std::size_t low_rank,
    std::size_t hc,
    std::size_t hc_dim);

// Fused M=1 Qwen4 mHC Up+PreGate+StreamMean (Q8_ARC_G32 or Q4_ARC_G32/G128):
//   Computes gate[s, d] = dot(W_up[s*H + d, :], lo[:]) and directly outputs
//   mixed[d] = (1 / hc) * sum_{s=0..hc-1} (xn[s*H + d] * sigmoid(gate[s, d])).
//   Eliminates hc_gate buffer (5.2 MB/token DRAM traffic) + 81 launches/token!
sycl::event hc_up_pre_gate_mean_m1_f32(
    sycl::queue& q,
    const float* lo,
    const TensorView& W_up,
    const float* xn,
    float* mixed,
    std::size_t hc,
    std::size_t H,
    std::size_t low_rank);

// Fused HC post-combine (matches ggml_dsv4_hc_post):
//   res_hc[m, s, d] += (2.0f * sigmoid(inject[m, s])) * block_out[m, d]
sycl::event hc_post_combine_f32(
    sycl::queue& q,
    float* res_hc,
    const float* block_out,
    const float* inject,
    std::size_t M,
    std::size_t hc,
    std::size_t H);

// Splits contiguous [M, dim_a + dim_b] into dst_a[M, dim_a] and dst_b[M, dim_b].
sycl::event split_rows_2_f32(
    sycl::queue& q,
    const float* src,
    float* dst_a,
    float* dst_b,
    std::size_t M,
    std::size_t dim_a,
    std::size_t dim_b);

// Fused Qwen4 PLE (Engram) gating + value broadcast + conv RMSNorm:
//   key:        [M, hc, H] (raw projection of PLE emb)
//   value:      [M, H]     (raw projection of PLE emb)
//   res_hc:     [M, hc, H] (current multi-stream residual)
//   norm_key:   [hc, H]
//   norm_query: [hc, H]
//   norm_conv:  [hc, H]
//   out_gated:  [M, hc, H] = value[m, d] * sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
//   out_normed: [M, hc, H] = grouped_rmsnorm(out_gated, norm_conv)
sycl::event ple_gate_value_norm_f32(
    sycl::queue& q,
    const float* key,
    const float* value,
    const float* res_hc,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    float* out_gated,
    float* out_normed,
    std::size_t M,
    std::size_t hc,
    std::size_t H,
    float eps);

// Dilated causal depthwise Conv1D + SiLU + fused residual add for Qwen4 PLE:
//   in_normed:  [M, channels] (channels = hc * H = 8192)
//   in_gated:   [M, channels]
//   conv_w:     [channels, kernel] (row-major FP32, kernel = 4)
//   conv_state: [hist, channels] (hist = (kernel - 1) * dilation = 9, updated in-place)
//   res_hc:     [M, channels] (updated in-place: res_hc += in_gated + silu(conv_out))
//   conv_hist_ckpt: optional [M-1, hist, channels] checkpoints for speculative rollback
sycl::event ple_dilated_conv1d_silu_add_f32(
    sycl::queue& q,
    const float* in_normed,
    const float* in_gated,
    const float* conv_w,
    float* conv_state,
    float* res_hc,
    std::size_t M,
    std::size_t channels,
    std::size_t kernel_size,
    std::size_t dilation,
    float* conv_hist_ckpt = nullptr);

// Qwen4 QSA Sparse Attention Indexer:
// Step 1: Write raw indexer keys k_raw[M, idx_dim] into k_raw_cache[start_pos .. start_pos + M - 1] (FP16),
//         then for every newly completed `kpool`-token block b in [start_pos/kpool, (start_pos+M)/kpool),
//         mean-pool its `kpool` raw keys, apply RMSNorm (`k_norm_w`), apply Partial NeoX RoPE (`rope_dim`)
//         at position `b * kpool` (plus optional `mrope_pos_delta`), and store into `k_pool_cache[b]` (FP16).
sycl::event qsa_store_and_pool_k_fp16(
    sycl::queue& q,
    const float* k_raw,
    const float* k_norm_w,
    sycl::half* k_raw_cache,
    sycl::half* k_pool_cache,
    std::size_t start_pos,
    std::size_t M,
    std::size_t idx_dim,
    std::size_t kpool,
    std::size_t rope_dim,
    float freq_base,
    float rms_eps,
    std::int64_t pos_delta = 0);

// Step 2: Score all causally visible pooled blocks b in [0, (positions[tok]+1)/kpool) via Qwen4 Lightning Indexer:
//         score(tok, b) = sum_{h=0..idx_n_heads-1} max(0, dot(q_idx[tok, h], k_pool_cache[b])) / sqrt(idx_dim)
//         Then run exact 4-pass 8-bit SLM radix-select to write `n_top_blocks` unique winning block indices into
//         `sel_blocks_out[tok, 0..n_top_blocks-1]` and set `sel_counts_out[tok] = n_top_blocks`
//         (or `0` when n_vis <= n_top_blocks, signaling exact dense attention).
sycl::event qsa_score_topk_f32(
    sycl::queue& q,
    const float* q_idx,
    const sycl::half* k_pool_cache,
    const std::int32_t* positions,
    float* scores_scratch,        // [M, max_blocks] Device scratch
    std::int32_t* sel_blocks_out, // [M, n_top_blocks] Device output
    std::int32_t* sel_counts_out, // [M] Device output (0 = dense, else n_top_blocks)
    std::size_t M,
    std::size_t idx_n_heads,
    std::size_t idx_dim,
    std::size_t kpool,
    std::size_t max_blocks,
    std::size_t n_top_blocks);

}  // namespace iearc::kernels
