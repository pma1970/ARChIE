#include "kernels/moe_q4_sycl.hpp"
#include "kernels/gemm_q4_sycl.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace iearc::kernels {

namespace {

inline float sum_x8_moe(sycl::float4 x_lo, sycl::float4 x_hi) {
    return (x_lo.x() + x_lo.y() + x_lo.z() + x_lo.w()) +
           (x_hi.x() + x_hi.y() + x_hi.z() + x_hi.w());
}

inline float unpack_and_dot8_u4_moe(
    std::uint32_t packed, sycl::float4 x_lo, sycl::float4 x_hi, float x_sum) {
    const float s0 = sycl::fma(static_cast<float>( packed        & 0xFu), x_lo.x(),
                               static_cast<float>((packed >>  4) & 0xFu) * x_hi.x());
    const float s1 = sycl::fma(static_cast<float>((packed >>  8) & 0xFu), x_lo.y(),
                               static_cast<float>((packed >> 12) & 0xFu) * x_hi.y());
    const float s2 = sycl::fma(static_cast<float>((packed >> 16) & 0xFu), x_lo.z(),
                               static_cast<float>((packed >> 20) & 0xFu) * x_hi.z());
    const float s3 = sycl::fma(static_cast<float>((packed >> 24) & 0xFu), x_lo.w(),
                               static_cast<float>((packed >> 28) & 0xFu) * x_hi.w());
    return sycl::fma(-8.0f, x_sum, (s0 + s1) + (s2 + s3));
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
    // 1 row per SIMD16 sub-group (16 rows/WG) for maximum EU occupancy & zero GRF spilling on Arc B390,
    // combined with pre-summed unsigned-nibble dot (eliminates 8 subtractions/8 weights) + 2x K-unroll!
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
    const std::size_t chunks256 = chunks128 >> 1;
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

                for (std::size_t c2 = 0; c2 < chunks256; ++c2) {
                    const std::size_t c0 = c2 * 2;
                    const std::size_t c1 = c0 + 1;
                    const std::size_t x_off0 = c0 * 128 + sb_local * 32 + j0;
                    const std::size_t x_off1 = c1 * 128 + sb_local * 32 + j0;
                    const sycl::float4 x0_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off0);
                    const sycl::float4 x0_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off0 + 16);
                    const sycl::float4 x1_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off1);
                    const sycl::float4 x1_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off1 + 16);
                    const float xs0 = sum_x8_moe(x0_lo, x0_hi);
                    const float xs1 = sum_x8_moe(x1_lo, x1_hi);
                    const std::size_t sc_idx0 = (GroupSize == 32) ? (c0 * 4 + sb_local) : c0;
                    const std::size_t sc_idx1 = (GroupSize == 32) ? (c1 * 4 + sb_local) : c1;

                    const std::uint32_t pg0 = g_u32[c0 * 16 + lane];
                    const std::uint32_t pg1 = g_u32[c1 * 16 + lane];
                    const std::uint32_t pu0 = u_u32[c0 * 16 + lane];
                    const std::uint32_t pu1 = u_u32[c1 * 16 + lane];

                    acc_g = sycl::fma(unpack_and_dot8_u4_moe(pg0, x0_lo, x0_hi, xs0), static_cast<float>(g_sc[sc_idx0]), acc_g);
                    acc_g = sycl::fma(unpack_and_dot8_u4_moe(pg1, x1_lo, x1_hi, xs1), static_cast<float>(g_sc[sc_idx1]), acc_g);
                    acc_u = sycl::fma(unpack_and_dot8_u4_moe(pu0, x0_lo, x0_hi, xs0), static_cast<float>(u_sc[sc_idx0]), acc_u);
                    acc_u = sycl::fma(unpack_and_dot8_u4_moe(pu1, x1_lo, x1_hi, xs1), static_cast<float>(u_sc[sc_idx1]), acc_u);
                }

                if (chunks128 & 1u) {
                    const std::size_t c = chunks128 - 1;
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);
                    const float xs = sum_x8_moe(x_lo, x_hi);
                    const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;
                    acc_g = sycl::fma(unpack_and_dot8_u4_moe(g_u32[c * 16 + lane], x_lo, x_hi, xs), static_cast<float>(g_sc[sc_idx]), acc_g);
                    acc_u = sycl::fma(unpack_and_dot8_u4_moe(u_u32[c * 16 + lane], x_lo, x_hi, xs), static_cast<float>(u_sc[sc_idx]), acc_u);
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const float x_lo_v = x_src[sb * 32 + lane];
                    const float x_hi_v = x_src[sb * 32 + 16 + lane];
                    const std::size_t sc_idx = (sb * 32) / GroupSize;
                    const std::uint8_t bg = qs_gate[row_qs_off + sb * 16 + lane];
                    const std::uint8_t bu = qs_up[row_qs_off + sb * 16 + lane];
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
    // 1 row per SIMD16 sub-group (128+ WGs = 2048+ SGs) for full EU occupancy + zero register spill,
    // with SLM-cached topk_ids/weights, 2x K-unroll, and pre-summed unsigned-nibble dot!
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
    const std::size_t chunks256 = chunks128 >> 1;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = moe_inter >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> mid_slm(sycl::range<1>(top_k * moe_inter), h);
        sycl::local_accessor<std::int32_t, 1> ids_slm(sycl::range<1>(top_k), h);
        sycl::local_accessor<float, 1> w_slm(sycl::range<1>(top_k), h);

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
                if (lid < top_k) {
                    ids_slm[lid] = topk_ids[m * top_k + lid];
                    w_slm[lid] = topk_weights[m * top_k + lid];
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
                    const std::size_t expert = static_cast<std::size_t>(ids_slm[k]);
                    const float e_weight = w_slm[k];
                    const float* x_k = mid_src + k * moe_inter;

                    const std::size_t row_qs_off = expert * exp_qs_bytes + row * row_qs_bytes;
                    const std::size_t row_sc_off = expert * exp_scales + row * row_scales;
                    const auto* d_u32 = reinterpret_cast<const std::uint32_t*>(qs_down + row_qs_off);
                    const sycl::half* d_sc = sc_down + row_sc_off;

                    float acc = 0.0f;

                    for (std::size_t c2 = 0; c2 < chunks256; ++c2) {
                        const std::size_t c0 = c2 * 2;
                        const std::size_t c1 = c0 + 1;
                        const std::size_t x_off0 = c0 * 128 + sb_local * 32 + j0;
                        const std::size_t x_off1 = c1 * 128 + sb_local * 32 + j0;
                        const sycl::float4 x0_lo = *reinterpret_cast<const sycl::float4*>(x_k + x_off0);
                        const sycl::float4 x0_hi = *reinterpret_cast<const sycl::float4*>(x_k + x_off0 + 16);
                        const sycl::float4 x1_lo = *reinterpret_cast<const sycl::float4*>(x_k + x_off1);
                        const sycl::float4 x1_hi = *reinterpret_cast<const sycl::float4*>(x_k + x_off1 + 16);
                        const float xs0 = sum_x8_moe(x0_lo, x0_hi);
                        const float xs1 = sum_x8_moe(x1_lo, x1_hi);
                        const std::size_t sc_idx0 = (GroupSize == 32) ? (c0 * 4 + sb_local) : c0;
                        const std::size_t sc_idx1 = (GroupSize == 32) ? (c1 * 4 + sb_local) : c1;
                        const std::uint32_t pd0 = d_u32[c0 * 16 + lane];
                        const std::uint32_t pd1 = d_u32[c1 * 16 + lane];
                        acc = sycl::fma(unpack_and_dot8_u4_moe(pd0, x0_lo, x0_hi, xs0), static_cast<float>(d_sc[sc_idx0]), acc);
                        acc = sycl::fma(unpack_and_dot8_u4_moe(pd1, x1_lo, x1_hi, xs1), static_cast<float>(d_sc[sc_idx1]), acc);
                    }

                    if (chunks128 & 1u) {
                        const std::size_t c = chunks128 - 1;
                        const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                        const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_k + x_off);
                        const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_k + x_off + 16);
                        const float xs = sum_x8_moe(x_lo, x_hi);
                        const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;
                        acc = sycl::fma(unpack_and_dot8_u4_moe(d_u32[c * 16 + lane], x_lo, x_hi, xs), static_cast<float>(d_sc[sc_idx]), acc);
                    }

                    for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                        const std::uint8_t bd = qs_down[row_qs_off + sb * 16 + lane];
                        const float wd_lo = static_cast<float>(static_cast<int>(bd & 0x0Fu) - 8);
                        const float wd_hi = static_cast<float>(static_cast<int>((bd >> 4) & 0x0Fu) - 8);
                        const float sc = static_cast<float>(d_sc[(sb * 32) / GroupSize]);
                        acc = sycl::fma(wd_lo * x_k[sb * 32 + lane] + wd_hi * x_k[sb * 32 + 16 + lane], sc, acc);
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
    //   Stage 1: SLM-cached Split-K F32 GEMV (2 experts/WG, 8 SGs/expert -> 64..128 WGs across all 96 EUs!)
    //   Stage 2: 1 WG per token with PARALLEL 256-thread softmax + O(top_k) hardware group-reduce argmax!
    if (router_logits_scratch != nullptr) {
        if ((hidden_size & 3u) == 0u && hidden_size <= 16384) {
            constexpr std::size_t kWgSize = 256;
            constexpr std::size_t kSgsPerRow = 8;   // 8 SIMD16 SGs cooperate on 1 expert row -> 2 experts/WG
            constexpr std::size_t kRowsPerWg = 2;   // 16 SGs / 8 = 2
            const std::size_t wgs_per_tok = (n_experts + kRowsPerWg - 1) / kRowsPerWg;
            const std::size_t h4 = hidden_size >> 2;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> x_slm(sycl::range<1>(hidden_size), h);
                sycl::local_accessor<float, 1> red_slm(sycl::range<1>(16), h);
                h.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(M * wgs_per_tok * kWgSize), sycl::range<1>(kWgSize)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const std::size_t wg_id = item.get_group_linear_id();
                        const std::size_t m = wg_id / wgs_per_tok;
                        const std::size_t wg_e = wg_id % wgs_per_tok;
                        const std::size_t lid = item.get_local_linear_id();

                        const auto* x4 = reinterpret_cast<const sycl::float4*>(x_norm + m * hidden_size);
                        auto* slm4 = reinterpret_cast<sycl::float4*>(
                            x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                        for (std::size_t i = lid; i < h4; i += kWgSize) {
                            slm4[i] = x4[i];
                        }
                        sycl::group_barrier(item.get_group());

                        const auto sg = item.get_sub_group();
                        const std::size_t sg_id = sg.get_group_linear_id();
                        const std::size_t lane = sg.get_local_linear_id();
                        const std::size_t local_row = sg_id / kSgsPerRow;
                        const std::size_t k_split = sg_id % kSgsPerRow;
                        const std::size_t e = wg_e * kRowsPerWg + local_row;

                        float acc = 0.0f;
                        if (e < n_experts) {
                            const auto* w4 = reinterpret_cast<const sycl::float4*>(gate_w + e * hidden_size);
                            const std::size_t stride = kSgsPerRow * 16;  // 128 float4 = 512 floats
                            for (std::size_t i = k_split * 16 + lane; i < h4; i += stride) {
                                const sycl::float4 xv = slm4[i];
                                const sycl::float4 wv = w4[i];
                                acc = sycl::fma(xv.x(), wv.x(),
                                      sycl::fma(xv.y(), wv.y(),
                                      sycl::fma(xv.z(), wv.z(),
                                      sycl::fma(xv.w(), wv.w(), acc))));
                            }
                        }
                        const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) red_slm[sg_id] = sg_sum;
                        sycl::group_barrier(item.get_group());

                        if (k_split == 0 && lane == 0 && e < n_experts) {
                            float total = 0.0f;
                            const std::size_t base = local_row * kSgsPerRow;
                            #pragma unroll
                            for (std::size_t s = 0; s < kSgsPerRow; ++s) {
                                total += red_slm[base + s];
                            }
                            router_logits_scratch[m * n_experts + e] = total;
                        }
                    });
            });
        } else {
            gemm_f32(q, x_norm, gate_w, router_logits_scratch, M, n_experts, hidden_size);
        }

        constexpr std::size_t kWgSize = 256;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> probs_slm(sycl::range<1>(n_experts), h);
            sycl::local_accessor<float, 1> topw_slm(sycl::range<1>(top_k), h);
            sycl::local_accessor<std::int32_t, 1> topi_slm(sycl::range<1>(top_k), h);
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

                    // Parallel O(top_k) argmax via packed uint64 group-reduce (replaces 2048-iter serial lid==0 loop!)
                    for (std::size_t k = 0; k < top_k; ++k) {
                        std::uint64_t best_local = 0ULL;
                        for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                            const float p = probs_slm[e];
                            if (p >= 0.0f) {
                                const std::uint64_t key =
                                    (static_cast<std::uint64_t>(sycl::bit_cast<std::uint32_t>(p) + 1u) << 32) |
                                    static_cast<std::uint64_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(e));
                                if (key > best_local) best_local = key;
                            }
                        }
                        const std::uint64_t best_all =
                            sycl::reduce_over_group(item.get_group(), best_local, sycl::maximum<std::uint64_t>());
                        const std::uint32_t best_e = 0xFFFFFFFFu - static_cast<std::uint32_t>(best_all & 0xFFFFFFFFu);
                        if (lid == 0) {
                            const float best_v = probs_slm[best_e];
                            topi_slm[k] = static_cast<std::int32_t>(best_e);
                            topw_slm[k] = best_v;
                            probs_slm[best_e] = -2.0f;
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    if (lid < top_k) {
                        const std::int32_t eid = topi_slm[lid];
                        float w = topw_slm[lid];
                        if (norm_topk_prob) {
                            float total_w = 0.0f;
                            for (std::size_t k = 0; k < top_k; ++k) total_w += topw_slm[k];
                            if (total_w > 0.0f) w /= total_w;
                        }
                        if (per_expert_scale != nullptr) {
                            w *= per_expert_scale[eid];
                        }
                        topk_ids[m * top_k + lid] = eid;
                        topk_weights[m * top_k + lid] = w;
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
