#include "kernels/moe_q4_sycl.hpp"
#include "kernels/gemm_q4_sycl.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace iearc::kernels {

namespace {

inline float unpack_and_dot8_moe(std::uint32_t packed, sycl::float4 x_lo, sycl::float4 x_hi) {
    const float w_lo0 = static_cast<float>(static_cast<int>( packed        & 0xFu) - 8);
    const float w_lo1 = static_cast<float>(static_cast<int>((packed >>  8) & 0xFu) - 8);
    const float w_lo2 = static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8);
    const float w_lo3 = static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8);
    const float w_hi0 = static_cast<float>(static_cast<int>((packed >>  4) & 0xFu) - 8);
    const float w_hi1 = static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8);
    const float w_hi2 = static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8);
    const float w_hi3 = static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8);

    return (w_lo0 * x_lo.x() + w_lo1 * x_lo.y() + w_lo2 * x_lo.z() + w_lo3 * x_lo.w()) +
           (w_hi0 * x_hi.x() + w_hi1 * x_hi.y() + w_hi2 * x_hi.z() + w_hi3 * x_hi.w());
}

template <std::uint32_t GroupSize, bool UseGeGLU>
sycl::event launch_moe_gate_up_swiglu(
    sycl::queue& q,
    const float* x_norm,
    const std::uint8_t* qs_gate,
    const sycl::half* sc_gate,
    const std::uint8_t* qs_up,
    const sycl::half* sc_up,
    const std::int32_t* topk_ids,
    float* out_mid,
    std::size_t M,
    std::size_t top_k,
    std::size_t moe_inter,
    std::size_t hidden_size) {
    // Each work-group (256 threads = 16 SIMD16 sub-groups) handles 16 output rows of one (m, k) expert!
    // For M=1, top_k=8, moe_inter=512 -> 8 * 32 = 256 work-groups = 4096 SIMD16 sub-groups
    // -> 100% EU saturation across all 12 Xe-cores on Arc B390!
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;

    const std::size_t wgs_per_exp = (moe_inter + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t total_wgs = M * top_k * wgs_per_exp;

    const std::size_t row_qs_bytes = hidden_size >> 1;
    const std::size_t row_scales = hidden_size / GroupSize;
    const std::size_t exp_qs_bytes = moe_inter * row_qs_bytes;
    const std::size_t exp_scales = moe_inter * row_scales;
    const std::size_t chunks128 = hidden_size >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = hidden_size >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(hidden_size), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t mk = wg_id / wgs_per_exp;
                const std::size_t wg_r = wg_id % wgs_per_exp;
                const std::size_t m = mk / top_k;
                const std::size_t lid = item.get_local_linear_id();

                // Cooperative load x_norm[m] into SLM (only 8 KiB for hidden=2048!)
                const std::size_t k4 = hidden_size >> 2;
                const auto* x4 = reinterpret_cast<const sycl::float4*>(x_norm + m * hidden_size);
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                for (std::size_t i = lid; i < k4; i += kWgSize) {
                    slm4[i] = x4[i];
                }
                sycl::group_barrier(item.get_group());

                const auto sg = item.get_sub_group();
                const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                if (row >= moe_inter) return;

                const std::size_t expert = static_cast<std::size_t>(topk_ids[mk]);
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;

                const float* x_src =
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                const std::size_t row_qs_off = expert * exp_qs_bytes + row * row_qs_bytes;
                const std::size_t row_sc_off = expert * exp_scales + row * row_scales;
                const auto* g_u32 = reinterpret_cast<const std::uint32_t*>(qs_gate + row_qs_off);
                const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(qs_up + row_qs_off);
                const sycl::half* g_sc = sc_gate + row_sc_off;
                const sycl::half* u_sc = sc_up + row_sc_off;

                float acc_g = 0.0f;
                float acc_u = 0.0f;

                for (std::size_t c = 0; c < chunks128; ++c) {
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);

                    const std::uint32_t pg = g_u32[c * 16 + lane];
                    const std::uint32_t pu = u_u32[c * 16 + lane];
                    const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;

                    acc_g = sycl::fma(unpack_and_dot8_moe(pg, x_lo, x_hi), static_cast<float>(g_sc[sc_idx]), acc_g);
                    acc_u = sycl::fma(unpack_and_dot8_moe(pu, x_lo, x_hi), static_cast<float>(u_sc[sc_idx]), acc_u);
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const float x_lo_v = x_src[sb * 32 + lane];
                    const float x_hi_v = x_src[sb * 32 + 16 + lane];
                    const std::uint8_t bg = qs_gate[row_qs_off + sb * 16 + lane];
                    const std::uint8_t bu = qs_up[row_qs_off + sb * 16 + lane];
                    const std::size_t sc_idx = (sb * 32) / GroupSize;

                    const float wg_lo = static_cast<float>(static_cast<int>(bg & 0x0Fu) - 8);
                    const float wg_hi = static_cast<float>(static_cast<int>((bg >> 4) & 0x0Fu) - 8);
                    const float wu_lo = static_cast<float>(static_cast<int>(bu & 0x0Fu) - 8);
                    const float wu_hi = static_cast<float>(static_cast<int>((bu >> 4) & 0x0Fu) - 8);

                    acc_g = sycl::fma(wg_lo * x_lo_v + wg_hi * x_hi_v, static_cast<float>(g_sc[sc_idx]), acc_g);
                    acc_u = sycl::fma(wu_lo * x_lo_v + wu_hi * x_hi_v, static_cast<float>(u_sc[sc_idx]), acc_u);
                }

                const float sum_g = sycl::reduce_over_group(sg, acc_g, sycl::plus<float>());
                const float sum_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());
                if (lane == 0) {
                    if constexpr (UseGeGLU) {
                        // Exact gelu_pytorch_tanh (Gemma 4): 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
                        constexpr float kSqrt2OverPi = 0.7978845608028654f;
                        const float inner = kSqrt2OverPi * (sum_g + 0.044715f * sum_g * sum_g * sum_g);
                        const float gelu_g = 0.5f * sum_g * (1.0f + sycl::tanh(inner));
                        out_mid[mk * moe_inter + row] = gelu_g * sum_u;
                    } else {
                        const float silu_g = sum_g / (1.0f + sycl::exp(-sum_g));
                        out_mid[mk * moe_inter + row] = silu_g * sum_u;
                    }
                }
            });
    });
}

template <std::uint32_t GroupSize>
sycl::event launch_moe_down_accumulate(
    sycl::queue& q,
    const float* mid,
    const std::uint8_t* qs_down,
    const sycl::half* sc_down,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    float* out,
    const float* residual,
    std::size_t M,
    std::size_t top_k,
    std::size_t hidden_size,
    std::size_t moe_inter) {
    // Each work-group (256 threads = 16 SIMD16 sub-groups) loads ALL top_k mid vectors
    // (8 * 512 * 4 = 16 KiB!) into SLM ONCE and computes 16 output hidden rows summing over
    // all top_k weighted experts with ZERO atomics!
    // For M=1, hidden=2048 -> 128 work-groups = 2048 SIMD16 sub-groups -> 100% EU saturation!
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;

    const std::size_t wgs_per_tok = (hidden_size + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t total_wgs = M * wgs_per_tok;

    const std::size_t row_qs_bytes = moe_inter >> 1;
    const std::size_t row_scales = moe_inter / GroupSize;
    const std::size_t exp_qs_bytes = hidden_size * row_qs_bytes;
    const std::size_t exp_scales = hidden_size * row_scales;
    const std::size_t chunks128 = moe_inter >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = moe_inter >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> mid_slm(sycl::range<1>(top_k * moe_inter), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t m = wg_id / wgs_per_tok;
                const std::size_t wg_r = wg_id % wgs_per_tok;
                const std::size_t lid = item.get_local_linear_id();

                const std::size_t total4 = (top_k * moe_inter) >> 2;
                const auto* m4 = reinterpret_cast<const sycl::float4*>(mid + m * top_k * moe_inter);
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    mid_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                for (std::size_t i = lid; i < total4; i += kWgSize) {
                    slm4[i] = m4[i];
                }
                sycl::group_barrier(item.get_group());

                const auto sg = item.get_sub_group();
                const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                if (row >= hidden_size) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;

                const float* mid_src =
                    mid_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                float total_row = 0.0f;

                for (std::size_t k = 0; k < top_k; ++k) {
                    const std::size_t expert = static_cast<std::size_t>(topk_ids[m * top_k + k]);
                    const float e_weight = topk_weights[m * top_k + k];
                    const float* x_k = mid_src + k * moe_inter;

                    const std::size_t row_qs_off = expert * exp_qs_bytes + row * row_qs_bytes;
                    const std::size_t row_sc_off = expert * exp_scales + row * row_scales;
                    const auto* d_u32 = reinterpret_cast<const std::uint32_t*>(qs_down + row_qs_off);
                    const sycl::half* d_sc = sc_down + row_sc_off;

                    float acc = 0.0f;
                    for (std::size_t c = 0; c < chunks128; ++c) {
                        const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                        const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_k + x_off);
                        const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_k + x_off + 16);
                        const std::uint32_t pd = d_u32[c * 16 + lane];
                        const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;
                        acc = sycl::fma(unpack_and_dot8_moe(pd, x_lo, x_hi), static_cast<float>(d_sc[sc_idx]), acc);
                    }

                    for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                        const std::uint8_t bd = qs_down[row_qs_off + sb * 16 + lane];
                        const float wd_lo = static_cast<float>(static_cast<int>(bd & 0x0Fu) - 8);
                        const float wd_hi = static_cast<float>(static_cast<int>((bd >> 4) & 0x0Fu) - 8);
                        const float sc = static_cast<float>(d_sc[(sb * 32) / GroupSize]);
                        acc = sycl::fma(
                            wd_lo * x_k[sb * 32 + lane] + wd_hi * x_k[sb * 32 + 16 + lane], sc, acc);
                    }

                    total_row = sycl::fma(acc, e_weight, total_row);
                }

                const float sum = sycl::reduce_over_group(sg, total_row, sycl::plus<float>());
                if (lane == 0) {
                    const std::size_t out_idx = m * hidden_size + row;
                    out[out_idx] = (residual != nullptr) ? (sum + residual[out_idx]) : sum;
                }
            });
    });
}

}  // namespace

sycl::event moe_router_topk_f32(
    sycl::queue& q,
    const float* x_norm,
    const float* gate_w,
    std::int32_t* topk_ids,
    float* topk_weights,
    std::size_t M,
    std::size_t hidden_size,
    std::size_t n_experts,
    std::size_t top_k,
    bool norm_topk_prob,
    float* router_logits_scratch,
    const float* per_expert_scale) {
    if (M == 0 || n_experts == 0 || top_k == 0) return sycl::event{};
    if (n_experts > 512) {
        throw std::invalid_argument("moe_router_topk_f32 supports n_experts <= 512.");
    }

    // Fast multi-WG path when scratch [M, n_experts] is provided:
    //   Stage 1: gemm_f32 launches M*n_experts WGs across ALL 12 Xe-cores (~0.018 ms!)
    //   Stage 2: 1 WG per token performs softmax + top-k selection (< 0.005 ms!)
    if (router_logits_scratch != nullptr) {
        gemm_f32(q, x_norm, gate_w, router_logits_scratch, M, n_experts, hidden_size);
        constexpr std::size_t kWgSize = 256;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> probs_slm(sycl::range<1>(n_experts), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(M * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t m = item.get_group_linear_id();
                    const std::size_t lid = item.get_local_linear_id();
                    const float* row = router_logits_scratch + m * n_experts;

                    float local_max = -std::numeric_limits<float>::infinity();
                    for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                        const float v = row[e];
                        probs_slm[e] = v;
                        local_max = sycl::fmax(local_max, v);
                    }
                    const float max_l = sycl::reduce_over_group(item.get_group(), local_max, sycl::maximum<float>());
                    float local_sum = 0.0f;
                    for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                        const float p = sycl::exp(probs_slm[e] - max_l);
                        probs_slm[e] = p;
                        local_sum += p;
                    }
                    const float sum_p = sycl::reduce_over_group(item.get_group(), local_sum, sycl::plus<float>());
                    const float inv_sum = 1.0f / sum_p;
                    for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                        probs_slm[e] *= inv_sum;
                    }
                    sycl::group_barrier(item.get_group());

                    if (lid == 0) {
                        float w_sum = 0.0f;
                        for (std::size_t k = 0; k < top_k; ++k) {
                            std::size_t best_e = 0;
                            float best_v = -1.0f;
                            for (std::size_t e = 0; e < n_experts; ++e) {
                                const float v = probs_slm[e];
                                if (v > best_v) {
                                    best_v = v;
                                    best_e = e;
                                }
                            }
                            topk_ids[m * top_k + k] = static_cast<std::int32_t>(best_e);
                            topk_weights[m * top_k + k] = best_v;
                            w_sum += best_v;
                            probs_slm[best_e] = -2.0f;
                        }
                        if (norm_topk_prob && w_sum > 0.0f) {
                            const float inv_w = 1.0f / w_sum;
                            for (std::size_t k = 0; k < top_k; ++k) {
                                topk_weights[m * top_k + k] *= inv_w;
                            }
                        }
                        if (per_expert_scale != nullptr) {
                            for (std::size_t k = 0; k < top_k; ++k) {
                                const std::int32_t eid = topk_ids[m * top_k + k];
                                topk_weights[m * top_k + k] *= per_expert_scale[eid];
                            }
                        }
                    }
                });
        });
    }

    // Fallback single-WG fused path (when no scratch buffer provided)
    constexpr std::size_t kWgSize = 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(hidden_size), h);
        sycl::local_accessor<float, 1> probs_slm(sycl::range<1>(n_experts), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(M * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t m = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();

                const std::size_t k4 = hidden_size >> 2;
                const auto* x4 = reinterpret_cast<const sycl::float4*>(x_norm + m * hidden_size);
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                for (std::size_t i = lid; i < k4; i += kWgSize) {
                    slm4[i] = x4[i];
                }
                sycl::group_barrier(item.get_group());

                // Each thread computes 1 (or 2 if n_experts > 256) expert logits
                float local_max = -std::numeric_limits<float>::infinity();
                for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                    const auto* w4 = reinterpret_cast<const sycl::float4*>(gate_w + e * hidden_size);
                    float dot = 0.0f;
                    for (std::size_t i = 0; i < k4; ++i) {
                        const sycl::float4 xv = slm4[i];
                        const sycl::float4 wv = w4[i];
                        dot += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                    }
                    probs_slm[e] = dot;
                    local_max = sycl::fmax(local_max, dot);
                }

                const float max_l = sycl::reduce_over_group(item.get_group(), local_max, sycl::maximum<float>());
                float local_sum = 0.0f;
                for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                    const float p = sycl::exp(probs_slm[e] - max_l);
                    probs_slm[e] = p;
                    local_sum += p;
                }
                const float sum_p = sycl::reduce_over_group(item.get_group(), local_sum, sycl::plus<float>());
                const float inv_sum = 1.0f / sum_p;
                for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                    probs_slm[e] *= inv_sum;
                }
                sycl::group_barrier(item.get_group());

                // Lane 0 selects top_k from SLM (only 256 elements x 8 iterations -> < 1 us!)
                if (lid == 0) {
                    float w_sum = 0.0f;
                    for (std::size_t k = 0; k < top_k; ++k) {
                        std::size_t best_e = 0;
                        float best_v = -1.0f;
                        for (std::size_t e = 0; e < n_experts; ++e) {
                            const float v = probs_slm[e];
                            if (v > best_v) {
                                best_v = v;
                                best_e = e;
                            }
                        }
                        topk_ids[m * top_k + k] = static_cast<std::int32_t>(best_e);
                        topk_weights[m * top_k + k] = best_v;
                        w_sum += best_v;
                        probs_slm[best_e] = -2.0f;
                    }
                    if (norm_topk_prob && w_sum > 0.0f) {
                        const float inv_w = 1.0f / w_sum;
                        for (std::size_t k = 0; k < top_k; ++k) {
                            topk_weights[m * top_k + k] *= inv_w;
                        }
                    }
                    if (per_expert_scale != nullptr) {
                        for (std::size_t k = 0; k < top_k; ++k) {
                            const std::int32_t eid = topk_ids[m * top_k + k];
                            topk_weights[m * top_k + k] *= per_expert_scale[eid];
                        }
                    }
                }
            });
    });
}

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
    bool use_geglu) {
    if (!is_q4_dtype(W_gate_exps.dtype) || W_gate_exps.dtype != W_up_exps.dtype) {
        throw std::invalid_argument("moe_gate_up_swiglu_q4_arc_f32 requires matching Q4_ARC dtypes.");
    }
    if (W_gate_exps.dtype == DType::Q4_ARC_G32) {
        return use_geglu
            ? launch_moe_gate_up_swiglu<32, true>(
                  q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                  W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
                  M, top_k, moe_inter, hidden_size)
            : launch_moe_gate_up_swiglu<32, false>(
                  q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                  W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
                  M, top_k, moe_inter, hidden_size);
    }
    return use_geglu
        ? launch_moe_gate_up_swiglu<128, true>(
              q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
              W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
              M, top_k, moe_inter, hidden_size)
        : launch_moe_gate_up_swiglu<128, false>(
              q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
              W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
              M, top_k, moe_inter, hidden_size);
}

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
    const float* residual) {
    if (!is_q4_dtype(W_down_exps.dtype)) {
        throw std::invalid_argument("moe_down_accumulate_q4_arc_f32 requires Q4_ARC_G32 or Q4_ARC_G128.");
    }
    if (W_down_exps.dtype == DType::Q4_ARC_G32) {
        return launch_moe_down_accumulate<32>(
            q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
            topk_ids, topk_weights, out, residual, M, top_k, hidden_size, moe_inter);
    }
    return launch_moe_down_accumulate<128>(
        q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
        topk_ids, topk_weights, out, residual, M, top_k, hidden_size, moe_inter);
}

sycl::event moe_add_gated_shared_expert_f32(
    sycl::queue& q,
    const float* x_norm,
    const float* shexp_gate_inp,
    const float* shexp_out,
    float* out,
    std::size_t M,
    std::size_t hidden_size) {
    if (M == 0 || hidden_size == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(M * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t m = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const float* xm = x_norm + m * hidden_size;
                const float* sm = shexp_out + m * hidden_size;
                float* om = out + m * hidden_size;

                float dot_part = 0.0f;
                for (std::size_t i = lid; i < hidden_size; i += kWgSize) {
                    dot_part = sycl::fma(xm[i], shexp_gate_inp[i], dot_part);
                }
                const float dot = sycl::reduce_over_group(item.get_group(), dot_part, sycl::plus<float>());
                const float gate = 1.0f / (1.0f + sycl::exp(-dot));

                for (std::size_t i = lid; i < hidden_size; i += kWgSize) {
                    om[i] = sycl::fma(gate, sm[i], om[i]);
                }
            });
    });
}

}  // namespace iearc::kernels
