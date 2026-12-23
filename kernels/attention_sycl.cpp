#include "kernels/attention_sycl.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace iearc::kernels {

namespace {

constexpr std::size_t kSgSize = 16;
constexpr std::size_t kSgsPerWg = 16;   // 256 work-items/WG = 16 SIMD16 sub-groups
constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
constexpr std::size_t kMaxHeadDim = 512;
constexpr std::size_t kMaxPairsPerLane = kMaxHeadDim / (kSgSize * 2);  // up to 16 half2 = 32 floats/lane

// Single-stage online-softmax causal GQA kernel:
//   - Launches (n_tokens * n_q_heads) work-groups, each with 16 SIMD16 sub-groups.
//   - All 16 sub-groups split the KV sequence strided, maintain exact FP32 online softmax
//     in registers, merge in SLM (<= 16 KiB), and apply optional fused sigmoid(out_gate).
sycl::event launch_gqa_single_stage(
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
    std::size_t q_head_stride,
    std::size_t gate_head_stride,
    const std::int32_t* qsa_sel_blocks,
    const std::int32_t* qsa_sel_counts,
    std::size_t qsa_n_top_blocks,
    std::size_t qsa_kpool,
    std::size_t sliding_window,
    std::size_t kv_ring_size,
    const float* attn_sinks) {
    const std::size_t total_wgs = n_tokens * n_q_heads;
    const std::size_t gqa_ratio = n_q_heads / n_kv_heads;
    const std::size_t q_tok_stride = n_q_heads * q_head_stride;
    const std::size_t g_tok_stride = n_q_heads * gate_head_stride;
    const std::size_t kv_tok_stride = n_kv_heads * head_dim;
    const std::size_t pairs_per_lane = head_dim / (kSgSize * 2);  // e.g. 8 for 256, 16 for 512

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_acc(sycl::range<1>(kSgsPerWg * head_dim), h);
        sycl::local_accessor<float, 1> smem_m(sycl::range<1>(kSgsPerWg), h);
        sycl::local_accessor<float, 1> smem_l(sycl::range<1>(kSgsPerWg), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tok = wg_id / n_q_heads;
                const std::size_t head = wg_id % n_q_heads;
                const std::size_t kv_head = head / gqa_ratio;
                const std::size_t kv_end = static_cast<std::size_t>(positions[tok]) + 1;
                const std::size_t kv_start =
                    (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
                const std::size_t kv_len_raw = kv_end - kv_start;
                const std::size_t n_sel_blks =
                    (qsa_sel_counts != nullptr) ? static_cast<std::size_t>(qsa_sel_counts[tok]) : 0;
                const std::size_t n_sel_toks = n_sel_blks * qsa_kpool;
                const std::size_t tail_start = (kv_end / qsa_kpool) * qsa_kpool;
                const std::size_t kv_len =
                    (n_sel_blks > 0) ? (n_sel_toks + (kv_end - tail_start)) : kv_len_raw;

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();

                const float* q_ptr = Q + tok * q_tok_stride + head * q_head_stride;

                // Load Q once into registers in half2-aligned order (64B coalesced match with K/V)
                float q_reg[kMaxPairsPerLane * 2];
                float acc_reg[kMaxPairsPerLane * 2];
                for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                    const std::size_t d = (p * kSgSize + lane) * 2;
                    q_reg[p * 2] = q_ptr[d];
                    q_reg[p * 2 + 1] = q_ptr[d + 1];
                    acc_reg[p * 2] = 0.0f;
                    acc_reg[p * 2 + 1] = 0.0f;
                }

                float m_sg = -std::numeric_limits<float>::infinity();
                float l_sg = 0.0f;

                // Each sub-group scans strided KV positions (dense/SWA or QSA sparse block+tail list)
                for (std::size_t v_pos = sg_id; v_pos < kv_len; v_pos += kSgsPerWg) {
                    const std::size_t pos = (n_sel_blks == 0)
                        ? (kv_start + v_pos)
                        : ((v_pos < n_sel_toks)
                               ? (static_cast<std::size_t>(
                                      qsa_sel_blocks[tok * qsa_n_top_blocks + (v_pos / qsa_kpool)]) *
                                      qsa_kpool +
                                  (v_pos % qsa_kpool))
                               : (tail_start + (v_pos - n_sel_toks)));
                    const std::size_t slot = (kv_ring_size > 0) ? (pos % kv_ring_size) : pos;
                    const std::size_t kv_off = slot * kv_tok_stride + kv_head * head_dim;
                    const auto* k_h2 = reinterpret_cast<const sycl::half2*>(K_cache + kv_off);
                    const auto* v_h2 = reinterpret_cast<const sycl::half2*>(V_cache + kv_off);

                    float dot_part = 0.0f;
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const sycl::half2 kv = k_h2[p * kSgSize + lane];
                        dot_part = sycl::fma(q_reg[p * 2], static_cast<float>(kv.x()), dot_part);
                        dot_part = sycl::fma(q_reg[p * 2 + 1], static_cast<float>(kv.y()), dot_part);
                    }
                    const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;

                    const float new_m = sycl::fmax(m_sg, score);
                    const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - new_m) : 0.0f;
                    const float w = sycl::exp(score - new_m);
                    l_sg = l_sg * rescale + w;
                    m_sg = new_m;

                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const sycl::half2 vv = v_h2[p * kSgSize + lane];
                        acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2] * rescale);
                        acc_reg[p * 2 + 1] =
                            sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1] * rescale);
                    }
                }

                // Store per-subgroup partials into SLM
                if (lane == 0) {
                    smem_m[sg_id] = m_sg;
                    smem_l[sg_id] = l_sg;
                }
                for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                    const std::size_t d = (p * kSgSize + lane) * 2;
                    smem_acc[sg_id * head_dim + d] = acc_reg[p * 2];
                    smem_acc[sg_id * head_dim + d + 1] = acc_reg[p * 2 + 1];
                }
                sycl::group_barrier(item.get_group());

                // Merge all 16 sub-groups in parallel across head_dim (supports head_dim up to 512!)
                const std::size_t lid = item.get_local_linear_id();
                float m_global = (attn_sinks != nullptr)
                    ? attn_sinks[head]
                    : -std::numeric_limits<float>::infinity();
                for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                    if (smem_l[s] > 0.0f) {
                        m_global = sycl::fmax(m_global, smem_m[s]);
                    }
                }
                float l_total = (attn_sinks != nullptr) ? sycl::exp(attn_sinks[head] - m_global) : 0.0f;
                for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                    const float ls = smem_l[s];
                    if (ls > 0.0f) {
                        l_total += ls * sycl::exp(smem_m[s] - m_global);
                    }
                }
                for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                    float val_total = 0.0f;
                    for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                        if (smem_l[s] > 0.0f) {
                            const float factor = sycl::exp(smem_m[s] - m_global);
                            val_total = sycl::fma(smem_acc[s * head_dim + d], factor, val_total);
                        }
                    }

                    float res = (l_total > 0.0f) ? (val_total / l_total) : 0.0f;
                    if (out_gate != nullptr) {
                        const float g = out_gate[tok * g_tok_stride + head * gate_head_stride + d];
                        res *= 1.0f / (1.0f + sycl::exp(-g));
                    }
                    out[(tok * n_q_heads + head) * head_dim + d] = res;
                }
            });
    });
}

// 2-stage GQA Head-Sharing FlashDecoding Split-KV for single-token decode (M=1) at long context.
// Launches (n_kv_heads * n_splits) work-groups; each WG loads K/V tiles into SLM ONCE and shares
// them across all `gqa_ratio` Q-heads in that KV group (4x less KV DRAM traffic on Qwen3.5, 8x on Qwen4!).
sycl::event launch_gqa_flash_decode_splitkv(
    sycl::queue& q,
    const float* Q,
    const float* out_gate,
    const sycl::half* K_cache,
    const sycl::half* V_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t n_q_heads,
    std::size_t n_kv_heads,
    std::size_t head_dim,
    float scale,
    std::size_t q_head_stride,
    std::size_t gate_head_stride,
    const FlashDecodeScratch& scratch,
    std::size_t kv_len_hint,
    const std::int32_t* qsa_sel_blocks,
    const std::int32_t* qsa_sel_counts,
    std::size_t qsa_kpool,
    std::size_t sliding_window,
    std::size_t kv_ring_size,
    const float* attn_sinks) {
    const std::size_t gqa_ratio = n_q_heads / n_kv_heads;
    const std::size_t target_splits = std::max<std::size_t>(1, kv_len_hint / 128);
    const std::size_t n_splits = std::min(scratch.max_splits, std::min<std::size_t>(16, target_splits));
    const std::size_t kv_tok_stride = n_kv_heads * head_dim;
    const std::size_t pairs_per_lane = head_dim / (kSgSize * 2);

    float* p_out = scratch.partial_out;
    float* p_m = scratch.partial_m;
    float* p_l = scratch.partial_l;

    // Direct L2 Split-KV is faster on Arc B390 for gqa_ratio <= 4 (no SLM barrier overhead);
    // enable SLM head-sharing for high GQA ratios (>= 8, e.g. Qwen4 16Q/2KV & Gemma4 Global 16Q/2KV).
    const bool use_head_sharing = (gqa_ratio >= 8 && (kSgsPerWg % gqa_ratio) == 0);

    if (use_head_sharing) {
        constexpr std::size_t kTileKV = 16;  // 16 KV positions/tile -> 16 KiB (256d) or 32 KiB (512d) SLM
        const std::size_t sgs_per_q = kSgsPerWg / gqa_ratio;

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> k_tile(sycl::range<1>(kTileKV * head_dim), h);
            sycl::local_accessor<sycl::half, 1> v_tile(sycl::range<1>(kTileKV * head_dim), h);
            sycl::local_accessor<float, 1> smem_acc(sycl::range<1>(kSgsPerWg * head_dim), h);
            sycl::local_accessor<float, 1> smem_m(sycl::range<1>(kSgsPerWg), h);
            sycl::local_accessor<float, 1> smem_l(sycl::range<1>(kSgsPerWg), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_kv_heads * n_splits * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t wg_id = item.get_group_linear_id();
                    const std::size_t kv_head = wg_id / n_splits;
                    const std::size_t split = wg_id % n_splits;
                    const std::size_t kv_end = static_cast<std::size_t>(positions[0]) + 1;
                    const std::size_t kv_start =
                        (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
                    const std::size_t kv_len_raw = kv_end - kv_start;
                    const std::size_t n_sel_blks =
                        (qsa_sel_counts != nullptr) ? static_cast<std::size_t>(qsa_sel_counts[0]) : 0;
                    const std::size_t n_sel_toks = n_sel_blks * qsa_kpool;
                    const std::size_t tail_start = (kv_end / qsa_kpool) * qsa_kpool;
                    const std::size_t kv_len =
                        (n_sel_blks > 0) ? (n_sel_toks + (kv_end - tail_start)) : kv_len_raw;

                    const std::size_t chunk = (kv_len + n_splits - 1) / n_splits;
                    const std::size_t pos_begin = split * chunk;
                    const std::size_t pos_end = sycl::min(kv_len, pos_begin + chunk);

                    const auto sg = item.get_sub_group();
                    const std::size_t sg_id = sg.get_group_linear_id();
                    const std::size_t lane = sg.get_local_linear_id();
                    const std::size_t lid = item.get_local_linear_id();

                    const std::size_t q_local = sg_id / sgs_per_q;   // 0..gqa_ratio-1
                    const std::size_t sub_idx = sg_id % sgs_per_q;   // 0..sgs_per_q-1
                    const std::size_t q_head = kv_head * gqa_ratio + q_local;

                    if (pos_begin >= pos_end) {
                        if (sub_idx == 0 && lane == 0) {
                            const std::size_t out_slot = q_head * n_splits + split;
                            p_m[out_slot] = -std::numeric_limits<float>::infinity();
                            p_l[out_slot] = 0.0f;
                        }
                        if (sub_idx == 0) {
                            const std::size_t out_slot = q_head * n_splits + split;
                            for (std::size_t d = lane; d < head_dim; d += kSgSize) {
                                p_out[out_slot * head_dim + d] = 0.0f;
                            }
                        }
                        return;
                    }

                    const float* q_ptr = Q + q_head * q_head_stride;
                    float q_reg[kMaxPairsPerLane * 2];
                    float acc_reg[kMaxPairsPerLane * 2];
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        q_reg[p * 2] = q_ptr[d];
                        q_reg[p * 2 + 1] = q_ptr[d + 1];
                        acc_reg[p * 2] = 0.0f;
                        acc_reg[p * 2 + 1] = 0.0f;
                    }

                    float m_sg = -std::numeric_limits<float>::infinity();
                    float l_sg = 0.0f;

                    sycl::half* k_tile_ptr = k_tile.template get_multi_ptr<sycl::access::decorated::no>().get();
                    sycl::half* v_tile_ptr = v_tile.template get_multi_ptr<sycl::access::decorated::no>().get();

                    // Tile across [pos_begin, pos_end): load K/V from DRAM ONCE into SLM for all gqa_ratio Q-heads!
                    auto* kt_h2 = reinterpret_cast<sycl::half2*>(k_tile_ptr);
                    auto* vt_h2 = reinterpret_cast<sycl::half2*>(v_tile_ptr);

                    for (std::size_t t_base = pos_begin; t_base < pos_end; t_base += kTileKV) {
                        const std::size_t t_count = sycl::min(kTileKV, pos_end - t_base);
                        const std::size_t valid_pairs = (t_count * head_dim) / 2;
                        const std::size_t hd2 = head_dim / 2;

                        for (std::size_t idx = lid; idx < valid_pairs; idx += kWgSize) {
                            const std::size_t lp = idx / hd2;
                            const std::size_t ld2 = idx % hd2;
                            const std::size_t v_pos = t_base + lp;
                            const std::size_t phys_pos = (n_sel_blks == 0)
                                ? (kv_start + v_pos)
                                : ((v_pos < n_sel_toks)
                                       ? (static_cast<std::size_t>(qsa_sel_blocks[v_pos / qsa_kpool]) * qsa_kpool +
                                          (v_pos % qsa_kpool))
                                       : (tail_start + (v_pos - n_sel_toks)));
                            const std::size_t slot = (kv_ring_size > 0) ? (phys_pos % kv_ring_size) : phys_pos;
                            const std::size_t kv_off = slot * kv_tok_stride + kv_head * head_dim;
                            kt_h2[idx] = reinterpret_cast<const sycl::half2*>(K_cache + kv_off)[ld2];
                            vt_h2[idx] = reinterpret_cast<const sycl::half2*>(V_cache + kv_off)[ld2];
                        }
                        sycl::group_barrier(item.get_group());

                        // Each sub-group processes strided positions inside the SLM tile
                        for (std::size_t lp = sub_idx; lp < t_count; lp += sgs_per_q) {
                            const auto* k_h2 = reinterpret_cast<const sycl::half2*>(k_tile_ptr + lp * head_dim);
                            const auto* v_h2 = reinterpret_cast<const sycl::half2*>(v_tile_ptr + lp * head_dim);

                            float dot_part = 0.0f;
                            for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                                const sycl::half2 kv = k_h2[p * kSgSize + lane];
                                dot_part = sycl::fma(q_reg[p * 2], static_cast<float>(kv.x()), dot_part);
                                dot_part = sycl::fma(q_reg[p * 2 + 1], static_cast<float>(kv.y()), dot_part);
                            }
                            const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;

                            const float new_m = sycl::fmax(m_sg, score);
                            const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - new_m) : 0.0f;
                            const float w = sycl::exp(score - new_m);
                            l_sg = l_sg * rescale + w;
                            m_sg = new_m;

                            for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                                const sycl::half2 vv = v_h2[p * kSgSize + lane];
                                acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2] * rescale);
                                acc_reg[p * 2 + 1] =
                                    sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1] * rescale);
                            }
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    // Store per-subgroup partials into SLM and merge the `sgs_per_q` sub-groups per Q-head
                    if (lane == 0) {
                        smem_m[sg_id] = m_sg;
                        smem_l[sg_id] = l_sg;
                    }
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        smem_acc[sg_id * head_dim + d] = acc_reg[p * 2];
                        smem_acc[sg_id * head_dim + d + 1] = acc_reg[p * 2 + 1];
                    }
                    sycl::group_barrier(item.get_group());

                    // Each Q-head's first sub-group (sub_idx == 0) reduces across its `sgs_per_q` sub-groups
                    if (sub_idx == 0) {
                        const std::size_t sg_base = q_local * sgs_per_q;
                        float m_split = -std::numeric_limits<float>::infinity();
                        for (std::size_t s = 0; s < sgs_per_q; ++s) {
                            if (smem_l[sg_base + s] > 0.0f) m_split = sycl::fmax(m_split, smem_m[sg_base + s]);
                        }
                        const std::size_t out_slot = q_head * n_splits + split;
                        float l_split_out = 0.0f;
                        for (std::size_t d = lane; d < head_dim; d += kSgSize) {
                            float l_split = 0.0f;
                            float v_split = 0.0f;
                            for (std::size_t s = 0; s < sgs_per_q; ++s) {
                                const float ls = smem_l[sg_base + s];
                                if (ls > 0.0f) {
                                    const float factor = sycl::exp(smem_m[sg_base + s] - m_split);
                                    l_split += ls * factor;
                                    v_split = sycl::fma(smem_acc[(sg_base + s) * head_dim + d], factor, v_split);
                                }
                            }
                            p_out[out_slot * head_dim + d] = v_split;
                            l_split_out = l_split;
                        }
                        if (lane == 0) {
                            p_m[out_slot] = m_split;
                            p_l[out_slot] = l_split_out;
                        }
                    }
                });
        });
    } else {
        // Fallback Stage 1 (when gqa_ratio == 1 or doesn't divide 16): n_q_heads * n_splits work-groups
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem_acc(sycl::range<1>(kSgsPerWg * head_dim), h);
            sycl::local_accessor<float, 1> smem_m(sycl::range<1>(kSgsPerWg), h);
            sycl::local_accessor<float, 1> smem_l(sycl::range<1>(kSgsPerWg), h);

            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_q_heads * n_splits * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t wg_id = item.get_group_linear_id();
                    const std::size_t head = wg_id / n_splits;
                    const std::size_t split = wg_id % n_splits;
                    const std::size_t kv_head = head / gqa_ratio;
                    const std::size_t kv_end = static_cast<std::size_t>(positions[0]) + 1;
                    const std::size_t kv_start =
                        (sliding_window > 0 && kv_end > sliding_window) ? (kv_end - sliding_window) : 0;
                    const std::size_t kv_len_raw = kv_end - kv_start;
                    const std::size_t n_sel_blks =
                        (qsa_sel_counts != nullptr) ? static_cast<std::size_t>(qsa_sel_counts[0]) : 0;
                    const std::size_t n_sel_toks = n_sel_blks * qsa_kpool;
                    const std::size_t tail_start = (kv_end / qsa_kpool) * qsa_kpool;
                    const std::size_t kv_len =
                        (n_sel_blks > 0) ? (n_sel_toks + (kv_end - tail_start)) : kv_len_raw;

                    const std::size_t chunk = (kv_len + n_splits - 1) / n_splits;
                    const std::size_t pos_begin = split * chunk;
                    const std::size_t pos_end = sycl::min(kv_len, pos_begin + chunk);

                    const auto sg = item.get_sub_group();
                    const std::size_t sg_id = sg.get_group_linear_id();
                    const std::size_t lane = sg.get_local_linear_id();
                    const std::size_t lid = item.get_local_linear_id();

                    if (pos_begin >= pos_end) {
                        if (lid == 0) {
                            p_m[wg_id] = -std::numeric_limits<float>::infinity();
                            p_l[wg_id] = 0.0f;
                        }
                        for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                            p_out[wg_id * head_dim + d] = 0.0f;
                        }
                        return;
                    }

                    const float* q_ptr = Q + head * q_head_stride;
                    float q_reg[kMaxPairsPerLane * 2];
                    float acc_reg[kMaxPairsPerLane * 2];
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        q_reg[p * 2] = q_ptr[d];
                        q_reg[p * 2 + 1] = q_ptr[d + 1];
                        acc_reg[p * 2] = 0.0f;
                        acc_reg[p * 2 + 1] = 0.0f;
                    }

                    float m_sg = -std::numeric_limits<float>::infinity();
                    float l_sg = 0.0f;

                    for (std::size_t v_pos = pos_begin + sg_id; v_pos < pos_end; v_pos += kSgsPerWg) {
                        const std::size_t pos = (n_sel_blks == 0)
                            ? (kv_start + v_pos)
                            : ((v_pos < n_sel_toks)
                                   ? (static_cast<std::size_t>(qsa_sel_blocks[v_pos / qsa_kpool]) * qsa_kpool +
                                      (v_pos % qsa_kpool))
                                   : (tail_start + (v_pos - n_sel_toks)));
                        const std::size_t slot = (kv_ring_size > 0) ? (pos % kv_ring_size) : pos;
                        const std::size_t kv_off = slot * kv_tok_stride + kv_head * head_dim;
                        const auto* k_h2 = reinterpret_cast<const sycl::half2*>(K_cache + kv_off);
                        const auto* v_h2 = reinterpret_cast<const sycl::half2*>(V_cache + kv_off);

                        float dot_part = 0.0f;
                        for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                            const sycl::half2 kv = k_h2[p * kSgSize + lane];
                            dot_part = sycl::fma(q_reg[p * 2], static_cast<float>(kv.x()), dot_part);
                            dot_part = sycl::fma(q_reg[p * 2 + 1], static_cast<float>(kv.y()), dot_part);
                        }
                        const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;

                        const float new_m = sycl::fmax(m_sg, score);
                        const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - new_m) : 0.0f;
                        const float w = sycl::exp(score - new_m);
                        l_sg = l_sg * rescale + w;
                        m_sg = new_m;

                        for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                            const sycl::half2 vv = v_h2[p * kSgSize + lane];
                            acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2] * rescale);
                            acc_reg[p * 2 + 1] =
                                sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1] * rescale);
                        }
                    }

                    if (lane == 0) {
                        smem_m[sg_id] = m_sg;
                        smem_l[sg_id] = l_sg;
                    }
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        smem_acc[sg_id * head_dim + d] = acc_reg[p * 2];
                        smem_acc[sg_id * head_dim + d + 1] = acc_reg[p * 2 + 1];
                    }
                    sycl::group_barrier(item.get_group());

                    float m_split = -std::numeric_limits<float>::infinity();
                    for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                        if (smem_l[s] > 0.0f) m_split = sycl::fmax(m_split, smem_m[s]);
                    }
                    float l_split = 0.0f;
                    for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                        const float ls = smem_l[s];
                        if (ls > 0.0f) l_split += ls * sycl::exp(smem_m[s] - m_split);
                    }
                    if (lid == 0) {
                        p_m[wg_id] = m_split;
                        p_l[wg_id] = l_split;
                    }
                    for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                        float v_split = 0.0f;
                        for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                            if (smem_l[s] > 0.0f) {
                                const float factor = sycl::exp(smem_m[s] - m_split);
                                v_split = sycl::fma(smem_acc[s * head_dim + d], factor, v_split);
                            }
                        }
                        p_out[wg_id * head_dim + d] = v_split;
                    }
                });
        });
    }

    // Stage 2: merge n_splits partials per head + optional fused sigmoid(out_gate)
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_q_heads * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t head = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();

                const std::size_t base = head * n_splits;
                float m_global = (attn_sinks != nullptr)
                    ? attn_sinks[head]
                    : -std::numeric_limits<float>::infinity();
                for (std::size_t s = 0; s < n_splits; ++s) {
                    if (p_l[base + s] > 0.0f) {
                        m_global = sycl::fmax(m_global, p_m[base + s]);
                    }
                }
                float l_total = (attn_sinks != nullptr) ? sycl::exp(attn_sinks[head] - m_global) : 0.0f;
                for (std::size_t s = 0; s < n_splits; ++s) {
                    const float ls = p_l[base + s];
                    if (ls > 0.0f) {
                        l_total += ls * sycl::exp(p_m[base + s] - m_global);
                    }
                }
                for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                    float val_total = 0.0f;
                    for (std::size_t s = 0; s < n_splits; ++s) {
                        if (p_l[base + s] > 0.0f) {
                            const float factor = sycl::exp(p_m[base + s] - m_global);
                            val_total = sycl::fma(p_out[(base + s) * head_dim + d], factor, val_total);
                        }
                    }

                    float res = (l_total > 0.0f) ? (val_total / l_total) : 0.0f;
                    if (out_gate != nullptr) {
                        const float g = out_gate[head * gate_head_stride + d];
                        res *= 1.0f / (1.0f + sycl::exp(-g));
                    }
                    out[head * head_dim + d] = res;
                }
            });
    });
}

}  // namespace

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
    std::size_t q_head_stride,
    std::size_t gate_head_stride,
    const FlashDecodeScratch* decode_scratch,
    std::size_t decode_kv_len_hint,
    const std::int32_t* qsa_sel_blocks,
    const std::int32_t* qsa_sel_counts,
    std::size_t qsa_n_top_blocks,
    std::size_t qsa_kpool,
    std::size_t sliding_window,
    std::size_t kv_ring_size,
    const float* attn_sinks) {
    if (n_tokens == 0 || n_q_heads == 0) {
        return sycl::event{};
    }
    if (head_dim == 0 || head_dim > kMaxHeadDim || (head_dim % 32) != 0) {
        throw std::invalid_argument("attention_gqa_causal_f32: head_dim must be a multiple of 32 and <= 512.");
    }
    if (n_kv_heads == 0 || (n_q_heads % n_kv_heads) != 0) {
        throw std::invalid_argument("attention_gqa_causal_f32: n_q_heads must be divisible by n_kv_heads.");
    }

    if (q_head_stride == 0) q_head_stride = head_dim;
    if (gate_head_stride == 0) gate_head_stride = head_dim;
    if (qsa_kpool == 0) qsa_kpool = 4;

    const std::size_t eff_kv_hint = (sliding_window > 0)
        ? std::min(decode_kv_len_hint, sliding_window)
        : decode_kv_len_hint;

    if (n_tokens == 1 && decode_scratch != nullptr &&
        decode_scratch->partial_out != nullptr && decode_scratch->max_splits >= 2 &&
        eff_kv_hint >= 256) {
        const std::size_t eff_hint = (qsa_sel_counts != nullptr && qsa_n_top_blocks > 0)
            ? std::min(eff_kv_hint, qsa_n_top_blocks * qsa_kpool + qsa_kpool)
            : eff_kv_hint;
        return launch_gqa_flash_decode_splitkv(
            q, Q, out_gate, K_cache, V_cache, out, positions,
            n_q_heads, n_kv_heads, head_dim, scale, q_head_stride, gate_head_stride,
            *decode_scratch, eff_hint, qsa_sel_blocks, qsa_sel_counts, qsa_kpool,
            sliding_window, kv_ring_size, attn_sinks);
    }

    return launch_gqa_single_stage(
        q, Q, out_gate, K_cache, V_cache, out, positions,
        n_tokens, n_q_heads, n_kv_heads, head_dim, scale, q_head_stride, gate_head_stride,
        qsa_sel_blocks, qsa_sel_counts, qsa_n_top_blocks, qsa_kpool,
        sliding_window, kv_ring_size, attn_sinks);
}

}  // namespace iearc::kernels
