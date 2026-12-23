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

enum class MoeActKind : std::uint8_t {
    SwiGLU = 0,
    GeGLU = 1,
    SwiGLU_OAI = 2,
    ReLU2 = 3,
};

template <MoeActKind Act>
inline float apply_moe_act(float g, float u) {
    if constexpr (Act == MoeActKind::GeGLU) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + sycl::tanh(inner)) * u;
    } else if constexpr (Act == MoeActKind::SwiGLU_OAI) {
        const float gx = sycl::fmin(g, 7.0f);
        const float ux = sycl::clamp(u, -7.0f, 7.0f);
        const float glu = gx / (1.0f + sycl::exp(-1.702f * gx));
        return glu * (ux + 1.0f);
    } else if constexpr (Act == MoeActKind::ReLU2) {
        (void)g;
        const float r = sycl::fmax(u, 0.0f);
        return r * r;
    } else {
        return (g / (1.0f + sycl::exp(-g))) * u;
    }
}

template <std::uint32_t GroupSize, MoeActKind Act>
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
    std::size_t hidden_size,
    const float* gate_bias,
    const float* up_bias) {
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
                const auto* g_u32 = (Act != MoeActKind::ReLU2)
                    ? reinterpret_cast<const std::uint32_t*>(qs_gate + row_qs_off) : nullptr;
                const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(qs_up + row_qs_off);
                const sycl::half* g_sc = (Act != MoeActKind::ReLU2) ? (sc_gate + row_sc_off) : nullptr;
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

                    if constexpr (Act != MoeActKind::ReLU2) {
                        const std::uint32_t pg0 = g_u32[c0 * 16 + lane];
                        const std::uint32_t pg1 = g_u32[c1 * 16 + lane];
                        acc_g = sycl::fma(unpack_and_dot8_u4_moe(pg0, x0_lo, x0_hi, xs0), static_cast<float>(g_sc[sc_idx0]), acc_g);
                        acc_g = sycl::fma(unpack_and_dot8_u4_moe(pg1, x1_lo, x1_hi, xs1), static_cast<float>(g_sc[sc_idx1]), acc_g);
                    }
                    const std::uint32_t pu0 = u_u32[c0 * 16 + lane];
                    const std::uint32_t pu1 = u_u32[c1 * 16 + lane];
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
                    if constexpr (Act != MoeActKind::ReLU2) {
                        acc_g = sycl::fma(unpack_and_dot8_u4_moe(g_u32[c * 16 + lane], x_lo, x_hi, xs), static_cast<float>(g_sc[sc_idx]), acc_g);
                    }
                    acc_u = sycl::fma(unpack_and_dot8_u4_moe(u_u32[c * 16 + lane], x_lo, x_hi, xs), static_cast<float>(u_sc[sc_idx]), acc_u);
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const float x_lo_v = x_src[sb * 32 + lane];
                    const float x_hi_v = x_src[sb * 32 + 16 + lane];
                    const std::size_t sc_idx = (sb * 32) / GroupSize;
                    if constexpr (Act != MoeActKind::ReLU2) {
                        const std::uint8_t bg = qs_gate[row_qs_off + sb * 16 + lane];
                        const float wg_lo = static_cast<float>(static_cast<int>(bg & 0x0Fu) - 8);
                        const float wg_hi = static_cast<float>(static_cast<int>((bg >> 4) & 0x0Fu) - 8);
                        acc_g = sycl::fma(wg_lo * x_lo_v + wg_hi * x_hi_v, static_cast<float>(g_sc[sc_idx]), acc_g);
                    }
                    const std::uint8_t bu = qs_up[row_qs_off + sb * 16 + lane];
                    const float wu_lo = static_cast<float>(static_cast<int>(bu & 0x0Fu) - 8);
                    const float wu_hi = static_cast<float>(static_cast<int>((bu >> 4) & 0x0Fu) - 8);
                    acc_u = sycl::fma(wu_lo * x_lo_v + wu_hi * x_hi_v, static_cast<float>(u_sc[sc_idx]), acc_u);
                }

                const float sum_g = (Act != MoeActKind::ReLU2)
                    ? sycl::reduce_over_group(sg, acc_g, sycl::plus<float>()) : 0.0f;
                const float sum_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());
                if (lane == 0) {
                    const float gv = sum_g + ((gate_bias != nullptr) ? gate_bias[expert * moe_inter + row] : 0.0f);
                    const float uv = sum_u + ((up_bias != nullptr) ? up_bias[expert * moe_inter + row] : 0.0f);
                    out_mid[mk * moe_inter + row] = apply_moe_act<Act>(gv, uv);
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
    std::size_t moe_inter,
    const float* down_bias) {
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
                    if (down_bias != nullptr && lane == 0) {
                        total_row = sycl::fma(down_bias[expert * hidden_size + row], e_weight, total_row);
                    }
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
    const float* per_expert_scale,
    const float* router_bias,
    bool softmax_after_topk,
    bool use_sigmoid,
    const float* exp_probs_bias,
    float weights_scale) {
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
            sycl::local_accessor<float, 1> sel_slm(sycl::range<1>(n_experts), h);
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
                        const float v = row[e] + ((router_bias != nullptr) ? router_bias[e] : 0.0f);
                        probs_slm[e] = v;
                        local_max = sycl::fmax(local_max, v);
                    }
                    if (use_sigmoid) {
                        for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                            const float p = 1.0f / (1.0f + sycl::exp(-probs_slm[e]));
                            probs_slm[e] = p;
                            sel_slm[e] = p + ((exp_probs_bias != nullptr) ? exp_probs_bias[e] : 0.0f);
                        }
                    } else if (!softmax_after_topk) {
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
                            const float p = probs_slm[e] * inv_sum;
                            probs_slm[e] = p;
                            sel_slm[e] = p + ((exp_probs_bias != nullptr) ? exp_probs_bias[e] : 0.0f);
                        }
                    } else {
                        for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                            sel_slm[e] = probs_slm[e];
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    // Parallel O(top_k) argmax via sign-ordered uint64 group-reduce (supports negative scores!)
                    for (std::size_t k = 0; k < top_k; ++k) {
                        std::uint64_t best_local = 0ULL;
                        for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                            const float p = sel_slm[e];
                            if (!(sycl::isinf(p) && p < 0.0f)) {
                                const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(p);
                                const std::uint32_t ord =
                                    (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                                const std::uint64_t key =
                                    (static_cast<std::uint64_t>(ord) << 32) |
                                    static_cast<std::uint64_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(e));
                                if (key > best_local) best_local = key;
                            }
                        }
                        const std::uint64_t best_all =
                            sycl::reduce_over_group(item.get_group(), best_local, sycl::maximum<std::uint64_t>());
                        const std::uint32_t best_e = 0xFFFFFFFFu - static_cast<std::uint32_t>(best_all & 0xFFFFFFFFu);
                        if (lid == 0) {
                            topi_slm[k] = static_cast<std::int32_t>(best_e);
                            topw_slm[k] = probs_slm[best_e];  // Always unbiased weight!
                            sel_slm[best_e] = -std::numeric_limits<float>::infinity();
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    if (lid < top_k) {
                        const std::int32_t eid = topi_slm[lid];
                        float w = topw_slm[lid];
                        if (softmax_after_topk) {
                            float max_t = -std::numeric_limits<float>::infinity();
                            for (std::size_t k = 0; k < top_k; ++k) max_t = sycl::fmax(max_t, topw_slm[k]);
                            float sum_e = 0.0f;
                            for (std::size_t k = 0; k < top_k; ++k) sum_e += sycl::exp(topw_slm[k] - max_t);
                            w = sycl::exp(w - max_t) / sum_e;
                        } else if (norm_topk_prob) {
                            float total_w = 0.0f;
                            for (std::size_t k = 0; k < top_k; ++k) total_w += topw_slm[k];
                            total_w = sycl::fmax(total_w, 6.103515625e-5f);
                            w /= total_w;
                        }
                        w *= weights_scale;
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
        sycl::local_accessor<float, 1> sel_slm(sycl::range<1>(n_experts), h);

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
                    if (router_bias != nullptr) dot += router_bias[e];
                    probs_slm[e] = dot;
                    local_max = sycl::fmax(local_max, dot);
                }

                if (use_sigmoid) {
                    for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                        const float p = 1.0f / (1.0f + sycl::exp(-probs_slm[e]));
                        probs_slm[e] = p;
                        sel_slm[e] = p + ((exp_probs_bias != nullptr) ? exp_probs_bias[e] : 0.0f);
                    }
                } else if (!softmax_after_topk) {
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
                        const float p = probs_slm[e] * inv_sum;
                        probs_slm[e] = p;
                        sel_slm[e] = p + ((exp_probs_bias != nullptr) ? exp_probs_bias[e] : 0.0f);
                    }
                } else {
                    for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                        sel_slm[e] = probs_slm[e];
                    }
                }
                sycl::group_barrier(item.get_group());

                // Lane 0 selects top_k from SLM (only 256 elements x 8 iterations -> < 1 us!)
                if (lid == 0) {
                    float w_sum = 0.0f;
                    for (std::size_t k = 0; k < top_k; ++k) {
                        std::size_t best_e = 0;
                        float best_v = -std::numeric_limits<float>::infinity();
                        for (std::size_t e = 0; e < n_experts; ++e) {
                            const float v = sel_slm[e];
                            if (v > best_v) {
                                best_v = v;
                                best_e = e;
                            }
                        }
                        topk_ids[m * top_k + k] = static_cast<std::int32_t>(best_e);
                        topk_weights[m * top_k + k] = probs_slm[best_e];
                        w_sum += probs_slm[best_e];
                        sel_slm[best_e] = -std::numeric_limits<float>::infinity();
                    }
                    if (softmax_after_topk) {
                        float max_t = -std::numeric_limits<float>::infinity();
                        for (std::size_t k = 0; k < top_k; ++k) max_t = sycl::fmax(max_t, topk_weights[m * top_k + k]);
                        float sum_e = 0.0f;
                        for (std::size_t k = 0; k < top_k; ++k) {
                            topk_weights[m * top_k + k] = sycl::exp(topk_weights[m * top_k + k] - max_t);
                            sum_e += topk_weights[m * top_k + k];
                        }
                        const float inv_e = 1.0f / sum_e;
                        for (std::size_t k = 0; k < top_k; ++k) topk_weights[m * top_k + k] *= inv_e;
                    } else if (norm_topk_prob) {
                        const float inv_w = 1.0f / sycl::fmax(w_sum, 6.103515625e-5f);
                        for (std::size_t k = 0; k < top_k; ++k) {
                            topk_weights[m * top_k + k] *= inv_w;
                        }
                    }
                    if (weights_scale != 1.0f) {
                        for (std::size_t k = 0; k < top_k; ++k) topk_weights[m * top_k + k] *= weights_scale;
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
    bool use_geglu,
    bool use_oai_swiglu,
    const float* gate_bias,
    const float* up_bias,
    bool use_relu_sqr) {
    if (!is_q4_dtype(W_up_exps.dtype) ||
        (!use_relu_sqr && (!is_q4_dtype(W_gate_exps.dtype) || W_gate_exps.dtype != W_up_exps.dtype))) {
        throw std::invalid_argument("moe_gate_up_swiglu_q4_arc_f32 requires matching Q4_ARC dtypes.");
    }
    auto dispatch = [&](auto gs_tag) -> sycl::event {
        constexpr std::uint32_t GS = decltype(gs_tag)::value;
        if (use_relu_sqr) {
            return launch_moe_gate_up_swiglu<GS, MoeActKind::ReLU2>(
                q, x_norm, nullptr, nullptr,
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
                M, top_k, moe_inter, hidden_size, nullptr, up_bias);
        }
        if (use_oai_swiglu) {
            return launch_moe_gate_up_swiglu<GS, MoeActKind::SwiGLU_OAI>(
                q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
                M, top_k, moe_inter, hidden_size, gate_bias, up_bias);
        }
        if (use_geglu) {
            return launch_moe_gate_up_swiglu<GS, MoeActKind::GeGLU>(
                q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
                M, top_k, moe_inter, hidden_size, gate_bias, up_bias);
        }
        return launch_moe_gate_up_swiglu<GS, MoeActKind::SwiGLU>(
            q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
            W_up_exps.q4_qs(), W_up_exps.q4_scales(), topk_ids, out_mid,
            M, top_k, moe_inter, hidden_size, gate_bias, up_bias);
    };
    if (W_up_exps.dtype == DType::Q4_ARC_G32) {
        return dispatch(std::integral_constant<std::uint32_t, 32>{});
    }
    return dispatch(std::integral_constant<std::uint32_t, 128>{});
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
    const float* residual,
    const float* down_bias) {
    if (!is_q4_dtype(W_down_exps.dtype)) {
        throw std::invalid_argument("moe_down_accumulate_q4_arc_f32 requires Q4_ARC_G32 or Q4_ARC_G128.");
    }
    if (W_down_exps.dtype == DType::Q4_ARC_G32) {
        return launch_moe_down_accumulate<32>(
            q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
            topk_ids, topk_weights, out, residual, M, top_k, hidden_size, moe_inter, down_bias);
    }
    return launch_moe_down_accumulate<128>(
        q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
        topk_ids, topk_weights, out, residual, M, top_k, hidden_size, moe_inter, down_bias);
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

sycl::event moe_group_tokens_by_expert(
    sycl::queue& q,
    const std::int32_t* topk_ids,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    const MoeGroupedScratch& scratch) {
    if (M == 0 || top_k == 0 || n_experts == 0) return sycl::event{};
    if (n_experts > 2048) {
        throw std::invalid_argument("moe_group_tokens_by_expert supports n_experts <= 2048.");
    }
    const std::size_t total_mk = M * top_k;
    constexpr std::size_t kWgSize = 256;
    constexpr std::size_t kTileT = MoeGroupedScratch::kTileT;

    std::int32_t* sorted_mk = scratch.sorted_mk;
    std::int32_t* tile_expert = scratch.tile_expert;
    std::int32_t* tile_start = scratch.tile_start;
    std::int32_t* tile_len = scratch.tile_len;
    std::uint32_t* tile_count = scratch.tile_count;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint32_t, 1> counts(sycl::range<1>(n_experts), h);
        sycl::local_accessor<std::uint32_t, 1> offsets(sycl::range<1>(n_experts), h);
        sycl::local_accessor<std::uint32_t, 1> cursors(sycl::range<1>(n_experts), h);
        sycl::local_accessor<std::uint32_t, 1> tile_offs(sycl::range<1>(n_experts), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();

                for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                    counts[e] = 0u;
                }
                sycl::group_barrier(item.get_group());

                for (std::size_t mk = lid; mk < total_mk; mk += kWgSize) {
                    const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                    if (e < n_experts) {
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
                            cref(counts[e]);
                        cref.fetch_add(1u);
                    }
                }
                sycl::group_barrier(item.get_group());

                if (lid == 0) {
                    std::uint32_t acc = 0u;
                    std::uint32_t t_acc = 0u;
                    for (std::size_t e = 0; e < n_experts; ++e) {
                        const std::uint32_t c = counts[e];
                        offsets[e] = acc;
                        cursors[e] = acc;
                        tile_offs[e] = t_acc;
                        acc += c;
                        if (c > 0u) {
                            t_acc += (c + static_cast<std::uint32_t>(kTileT) - 1u) /
                                     static_cast<std::uint32_t>(kTileT);
                        }
                    }
                    tile_count[0] = t_acc;
                }
                sycl::group_barrier(item.get_group());

                for (std::size_t mk = lid; mk < total_mk; mk += kWgSize) {
                    const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                    if (e < n_experts) {
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
                            cur_ref(cursors[e]);
                        const std::uint32_t dst = cur_ref.fetch_add(1u);
                        sorted_mk[dst] = static_cast<std::int32_t>(mk);
                    }
                }

                for (std::size_t e = lid; e < n_experts; e += kWgSize) {
                    const std::uint32_t c = counts[e];
                    if (c > 0u) {
                        const std::uint32_t base_off = offsets[e];
                        const std::uint32_t base_t = tile_offs[e];
                        const std::uint32_t n_t =
                            (c + static_cast<std::uint32_t>(kTileT) - 1u) /
                            static_cast<std::uint32_t>(kTileT);
                        for (std::uint32_t t = 0u; t < n_t; ++t) {
                            const std::uint32_t start = t * static_cast<std::uint32_t>(kTileT);
                            const std::uint32_t rem = c - start;
                            const std::uint32_t len =
                                (rem < static_cast<std::uint32_t>(kTileT))
                                    ? rem
                                    : static_cast<std::uint32_t>(kTileT);
                            tile_expert[base_t + t] = static_cast<std::int32_t>(e);
                            tile_start[base_t + t] = static_cast<std::int32_t>(base_off + start);
                            tile_len[base_t + t] = static_cast<std::int32_t>(len);
                        }
                    }
                }
            });
    });
}

namespace {

#ifdef SYCL_EXT_ONEAPI_MATRIX
namespace sycl_mat = sycl::ext::oneapi::experimental::matrix;

// Hardware XMX/DPAS Expert-Grouped MoE Gate+Up+SwiGLU/GeGLU Prefill:
//   - Tile: kBM = 16 tokens (kTileT=16 = 2x DPAS kTM=8), kBN = 128 output rows (8x DPAS kTN=16), kBK = 64
//   - Only 42 KiB SLM total, ZERO register spill, runs at Intel Arc B390 XMX/DPAS peak (4+ TFLOPS)!
template <std::uint32_t GroupSize, MoeActKind Act>
sycl::event launch_moe_grouped_dpas_gate_up(
    sycl::queue& q,
    const float* x_norm,
    const std::uint8_t* qs_gate,
    const sycl::half* sc_gate,
    const std::uint8_t* qs_up,
    const sycl::half* sc_up,
    const MoeGroupedScratch& scratch,
    float* out_mid,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    std::size_t moe_inter,
    std::size_t hidden_size,
    const float* gate_bias,
    const float* up_bias) {
    constexpr std::size_t kTM = 8;
    constexpr std::size_t kTN = 16;
    constexpr std::size_t kTK = 16;
    constexpr std::size_t kSgRows = 2;  // 2 * 8 = 16 tokens (kTileT)
    constexpr std::size_t kSgCols = 8;  // 8 * 16 = 128 output rows per WG
    constexpr std::size_t kSgsPerWg = kSgRows * kSgCols;  // 16
    constexpr std::size_t kWgSize = kSgsPerWg * 16;       // 256
    constexpr std::size_t kBM = kSgRows * kTM;            // 16
    constexpr std::size_t kBN = kSgCols * kTN;            // 128
    constexpr std::size_t kBK = 64;                       // 4 DPAS K-steps per barrier

    const std::size_t total_mk = M * top_k;
    const std::size_t max_launch_tiles = std::min(total_mk, n_experts + total_mk / kBM);
    const std::size_t wgs_per_tile = (moe_inter + kBN - 1) / kBN;
    const std::size_t total_wgs = max_launch_tiles * wgs_per_tile;

    const std::size_t row_qs_bytes = hidden_size >> 1;
    const std::size_t row_scales = hidden_size / GroupSize;
    const std::size_t exp_qs_bytes = moe_inter * row_qs_bytes;
    const std::size_t exp_scales = moe_inter * row_scales;
    const std::size_t n_k_tiles = hidden_size / kBK;

    const std::int32_t* sorted_mk = scratch.sorted_mk;
    const std::int32_t* tile_expert = scratch.tile_expert;
    const std::int32_t* tile_start = scratch.tile_start;
    const std::int32_t* tile_len = scratch.tile_len;
    const std::uint32_t* tile_count = scratch.tile_count;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> a_slm(sycl::range<1>(kBM * kBK), h);   // 2 KiB
        sycl::local_accessor<sycl::half, 1> bg_slm(sycl::range<1>(kBN * kBK), h);  // 16 KiB
        sycl::local_accessor<sycl::half, 1> bu_slm(sycl::range<1>(kBN * kBK), h);  // 16 KiB
        sycl::local_accessor<float, 1> c_slm(sycl::range<1>(kSgsPerWg * kTM * kTN), h);  // 8 KiB
        sycl::local_accessor<std::int32_t, 1> mk_slm(sycl::range<1>(kBM), h);
        sycl::local_accessor<std::int32_t, 1> tok_slm(sycl::range<1>(kBM), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tile_id = wg_id / wgs_per_tile;
                if (tile_id >= static_cast<std::size_t>(tile_count[0])) return;

                const std::size_t wg_n = wg_id % wgs_per_tile;
                const std::size_t lid = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t sg_m = sg_id / kSgCols;
                const std::size_t sg_n = sg_id % kSgCols;
                const std::size_t lane = sg.get_local_linear_id();

                const std::size_t expert = static_cast<std::size_t>(tile_expert[tile_id]);
                const std::size_t t_start = static_cast<std::size_t>(tile_start[tile_id]);
                const std::size_t t_len = static_cast<std::size_t>(tile_len[tile_id]);
                const std::size_t n_base = wg_n * kBN;

                if (lid < t_len) {
                    const std::int32_t mk = sorted_mk[t_start + lid];
                    mk_slm[lid] = mk;
                    tok_slm[lid] = static_cast<std::int32_t>(static_cast<std::size_t>(mk) / top_k);
                }
                sycl::group_barrier(item.get_group());

                auto a_ptr = a_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto bg_ptr = bg_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto bu_ptr = bu_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>();

                const std::uint8_t* exp_qs_g = (Act != MoeActKind::ReLU2) ? (qs_gate + expert * exp_qs_bytes) : nullptr;
                const std::uint8_t* exp_qs_u = qs_up + expert * exp_qs_bytes;
                const sycl::half* exp_sc_g = (Act != MoeActKind::ReLU2) ? (sc_gate + expert * exp_scales) : nullptr;
                const sycl::half* exp_sc_u = sc_up + expert * exp_scales;

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, kTM, kTN> acc_g;
                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, kTM, kTN> acc_u;
                if constexpr (Act != MoeActKind::ReLU2) {
                    sycl_mat::joint_matrix_fill(sg, acc_g, 0.0f);
                }
                sycl_mat::joint_matrix_fill(sg, acc_u, 0.0f);

                for (std::size_t kt = 0; kt < n_k_tiles; ++kt) {
                    const std::size_t k_base = kt * kBK;

                    // 1) Load A[16, 64] -> half4 SLM (256 threads load 256 half4s = 1 per thread!)
                    auto* a_h4 = reinterpret_cast<sycl::half4*>(a_ptr.get());
                    {
                        const std::size_t lm = lid >> 4;    // 0..15
                        const std::size_t lk4 = lid & 15u;  // 0..15
                        if (lm < t_len) {
                            const std::size_t gm = static_cast<std::size_t>(tok_slm[lm]);
                            const sycl::float4 v =
                                reinterpret_cast<const sycl::float4*>(x_norm + gm * hidden_size + k_base)[lk4];
                            a_h4[lid] = sycl::half4(
                                sycl::half(v.x()), sycl::half(v.y()), sycl::half(v.z()), sycl::half(v.w()));
                        } else {
                            a_h4[lid] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    // 2) Coalesced Q4 dequant of Bg[128, 64] & Bu[128, 64] -> half4 SLM (zero transpose!)
                    constexpr std::size_t kBWords = kBN * 8;  // 1024 uint32 words = 4 per thread
                    auto* bg_h4 = reinterpret_cast<sycl::half4*>(bg_ptr.get());
                    auto* bu_h4 = reinterpret_cast<sycl::half4*>(bu_ptr.get());
                    for (std::size_t idx = lid; idx < kBWords; idx += kWgSize) {
                        const std::size_t ln = idx >> 3;
                        const std::size_t w_in_row = idx & 7u;
                        const std::size_t sb_in_tile = w_in_row >> 2;
                        const std::size_t u32_in_sb = w_in_row & 3u;
                        const std::size_t gn = n_base + ln;
                        const std::size_t dst_base = ln * 16 + sb_in_tile * 8 + u32_in_sb;
                        if (gn < moe_inter) {
                            const std::size_t sb_global = kt * 2 + sb_in_tile;
                            const std::size_t sc_off = gn * row_scales + (sb_global * 32) / GroupSize;
                            if constexpr (Act != MoeActKind::ReLU2) {
                                const auto* g_u32 = reinterpret_cast<const std::uint32_t*>(exp_qs_g + gn * row_qs_bytes);
                                const std::uint32_t pg = g_u32[sb_global * 4 + u32_in_sb];
                                const float sg_v = static_cast<float>(exp_sc_g[sc_off]);
                                bg_h4[dst_base] = sycl::half4(
                                    sycl::half(static_cast<float>(static_cast<int>( pg        & 0xFu) - 8) * sg_v),
                                    sycl::half(static_cast<float>(static_cast<int>((pg >>  8) & 0xFu) - 8) * sg_v),
                                    sycl::half(static_cast<float>(static_cast<int>((pg >> 16) & 0xFu) - 8) * sg_v),
                                    sycl::half(static_cast<float>(static_cast<int>((pg >> 24) & 0xFu) - 8) * sg_v));
                                bg_h4[dst_base + 4] = sycl::half4(
                                    sycl::half(static_cast<float>(static_cast<int>((pg >>  4) & 0xFu) - 8) * sg_v),
                                    sycl::half(static_cast<float>(static_cast<int>((pg >> 12) & 0xFu) - 8) * sg_v),
                                    sycl::half(static_cast<float>(static_cast<int>((pg >> 20) & 0xFu) - 8) * sg_v),
                                    sycl::half(static_cast<float>(static_cast<int>((pg >> 28) & 0xFu) - 8) * sg_v));
                            }
                            const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(exp_qs_u + gn * row_qs_bytes);
                            const std::uint32_t pu = u_u32[sb_global * 4 + u32_in_sb];
                            const float su_v = static_cast<float>(exp_sc_u[sc_off]);
                            bu_h4[dst_base] = sycl::half4(
                                sycl::half(static_cast<float>(static_cast<int>( pu        & 0xFu) - 8) * su_v),
                                sycl::half(static_cast<float>(static_cast<int>((pu >>  8) & 0xFu) - 8) * su_v),
                                sycl::half(static_cast<float>(static_cast<int>((pu >> 16) & 0xFu) - 8) * su_v),
                                sycl::half(static_cast<float>(static_cast<int>((pu >> 24) & 0xFu) - 8) * su_v));
                            bu_h4[dst_base + 4] = sycl::half4(
                                sycl::half(static_cast<float>(static_cast<int>((pu >>  4) & 0xFu) - 8) * su_v),
                                sycl::half(static_cast<float>(static_cast<int>((pu >> 12) & 0xFu) - 8) * su_v),
                                sycl::half(static_cast<float>(static_cast<int>((pu >> 20) & 0xFu) - 8) * su_v),
                                sycl::half(static_cast<float>(static_cast<int>((pu >> 28) & 0xFu) - 8) * su_v));
                        } else {
                            if constexpr (Act != MoeActKind::ReLU2) {
                                bg_h4[dst_base] = sycl::half4(sycl::half(0.0f));
                                bg_h4[dst_base + 4] = sycl::half4(sycl::half(0.0f));
                            }
                            bu_h4[dst_base] = sycl::half4(sycl::half(0.0f));
                            bu_h4[dst_base + 4] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    sycl::group_barrier(item.get_group());

                    // 3) 4 hardware DPAS 8x16x16 K-steps (skip empty sg_m when t_len <= 8!)
                    const std::size_t a_row = sg_m * kTM;
                    const std::size_t b_col = sg_n * kTN;
                    if (a_row < t_len) {
                        #pragma unroll
                        for (std::size_t kk = 0; kk < kBK; kk += kTK) {
                            sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::a,
                                                   kTM, kTK, sycl_mat::layout::row_major> sub_a;
                            sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::b,
                                                   kTK, kTN, sycl_mat::layout::col_major> sub_bu;
                            sycl_mat::joint_matrix_load(sg, sub_a, a_ptr + a_row * kBK + kk, kBK);
                            if constexpr (Act != MoeActKind::ReLU2) {
                                sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::b,
                                                       kTK, kTN, sycl_mat::layout::col_major> sub_bg;
                                sycl_mat::joint_matrix_load(sg, sub_bg, bg_ptr + b_col * kBK + kk, kBK);
                                sycl_mat::joint_matrix_mad(sg, acc_g, sub_a, sub_bg, acc_g);
                            }
                            sycl_mat::joint_matrix_load(sg, sub_bu, bu_ptr + b_col * kBK + kk, kBK);
                            sycl_mat::joint_matrix_mad(sg, acc_u, sub_a, sub_bu, acc_u);
                        }
                    }

                    sycl::group_barrier(item.get_group());
                }

                // 4) Epilogue: fuse SwiGLU/GeGLU/ReLU2 through per-SG 8x16 SLM tile -> out_mid[mk, row]
                const std::size_t tile_m = sg_m * kTM;
                if (tile_m >= t_len) return;
                auto sg_c_ptr = c_ptr + sg_id * (kTM * kTN);
                const std::size_t gn = n_base + sg_n * kTN + lane;

                float g_vals[kTM];
                if constexpr (Act != MoeActKind::ReLU2) {
                    sycl_mat::joint_matrix_store(sg, acc_g, sg_c_ptr, kTN, sycl_mat::layout::row_major);
                    sycl::group_barrier(sg);
                    #pragma unroll
                    for (std::size_t r = 0; r < kTM; ++r) {
                        g_vals[r] = sg_c_ptr.get()[r * kTN + lane];
                    }
                    sycl::group_barrier(sg);
                } else {
                    #pragma unroll
                    for (std::size_t r = 0; r < kTM; ++r) {
                        g_vals[r] = 0.0f;
                    }
                }

                sycl_mat::joint_matrix_store(sg, acc_u, sg_c_ptr, kTN, sycl_mat::layout::row_major);
                sycl::group_barrier(sg);
                if (gn < moe_inter) {
                    const float bg_v = (gate_bias != nullptr) ? gate_bias[expert * moe_inter + gn] : 0.0f;
                    const float bu_v = (up_bias != nullptr) ? up_bias[expert * moe_inter + gn] : 0.0f;
                    #pragma unroll
                    for (std::size_t r = 0; r < kTM; ++r) {
                        const std::size_t lt = tile_m + r;
                        if (lt < t_len) {
                            const float gv = g_vals[r] + bg_v;
                            const float uv = sg_c_ptr.get()[r * kTN + lane] + bu_v;
                            const std::size_t mk = static_cast<std::size_t>(mk_slm[lt]);
                            out_mid[mk * moe_inter + gn] = apply_moe_act<Act>(gv, uv);
                        }
                    }
                }
            });
    });
}

// Hardware XMX/DPAS Expert-Grouped MoE Down + Weighted Atomic Scatter Prefill:
//   - Tile: kBM = 16 tokens, kBN = 128 hidden rows, kBK = 64
//   - Only 26 KiB SLM total, 1 DPAS accumulator/SG, native FP32 atomic scatter!
template <std::uint32_t GroupSize>
sycl::event launch_moe_grouped_dpas_down_scatter(
    sycl::queue& q,
    const float* mid,
    const std::uint8_t* qs_down,
    const sycl::half* sc_down,
    const float* topk_weights,
    const MoeGroupedScratch& scratch,
    float* out,
    const float* residual,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    std::size_t hidden_size,
    std::size_t moe_inter,
    const float* down_bias) {
    if (residual != nullptr) {
        if (residual != out) {
            q.memcpy(out, residual, M * hidden_size * sizeof(float));
        }
    } else {
        q.memset(out, 0, M * hidden_size * sizeof(float));
    }

    constexpr std::size_t kTM = 8;
    constexpr std::size_t kTN = 16;
    constexpr std::size_t kTK = 16;
    constexpr std::size_t kSgRows = 2;
    constexpr std::size_t kSgCols = 8;
    constexpr std::size_t kSgsPerWg = kSgRows * kSgCols;
    constexpr std::size_t kWgSize = kSgsPerWg * 16;
    constexpr std::size_t kBM = kSgRows * kTM;  // 16
    constexpr std::size_t kBN = kSgCols * kTN;  // 128
    constexpr std::size_t kBK = 64;

    const std::size_t total_mk = M * top_k;
    const std::size_t max_launch_tiles = std::min(total_mk, n_experts + total_mk / kBM);
    const std::size_t wgs_per_tile = (hidden_size + kBN - 1) / kBN;
    const std::size_t total_wgs = max_launch_tiles * wgs_per_tile;

    const std::size_t row_qs_bytes = moe_inter >> 1;
    const std::size_t row_scales = moe_inter / GroupSize;
    const std::size_t exp_qs_bytes = hidden_size * row_qs_bytes;
    const std::size_t exp_scales = hidden_size * row_scales;
    const std::size_t n_k_tiles = moe_inter / kBK;

    const std::int32_t* sorted_mk = scratch.sorted_mk;
    const std::int32_t* tile_expert = scratch.tile_expert;
    const std::int32_t* tile_start = scratch.tile_start;
    const std::int32_t* tile_len = scratch.tile_len;
    const std::uint32_t* tile_count = scratch.tile_count;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> a_slm(sycl::range<1>(kBM * kBK), h);  // 2 KiB
        sycl::local_accessor<sycl::half, 1> b_slm(sycl::range<1>(kBN * kBK), h);  // 16 KiB
        sycl::local_accessor<float, 1> c_slm(sycl::range<1>(kSgsPerWg * kTM * kTN), h);  // 8 KiB
        sycl::local_accessor<std::int32_t, 1> mk_slm(sycl::range<1>(kBM), h);
        sycl::local_accessor<std::int32_t, 1> tok_slm(sycl::range<1>(kBM), h);
        sycl::local_accessor<float, 1> w_slm(sycl::range<1>(kBM), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tile_id = wg_id / wgs_per_tile;
                if (tile_id >= static_cast<std::size_t>(tile_count[0])) return;

                const std::size_t wg_n = wg_id % wgs_per_tile;
                const std::size_t lid = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t sg_m = sg_id / kSgCols;
                const std::size_t sg_n = sg_id % kSgCols;
                const std::size_t lane = sg.get_local_linear_id();

                const std::size_t expert = static_cast<std::size_t>(tile_expert[tile_id]);
                const std::size_t t_start = static_cast<std::size_t>(tile_start[tile_id]);
                const std::size_t t_len = static_cast<std::size_t>(tile_len[tile_id]);
                const std::size_t n_base = wg_n * kBN;

                if (lid < t_len) {
                    const std::int32_t mk = sorted_mk[t_start + lid];
                    mk_slm[lid] = mk;
                    tok_slm[lid] = static_cast<std::int32_t>(static_cast<std::size_t>(mk) / top_k);
                    w_slm[lid] = topk_weights[mk];
                }
                sycl::group_barrier(item.get_group());

                auto a_ptr = a_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_ptr = b_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>();

                const std::uint8_t* exp_qs = qs_down + expert * exp_qs_bytes;
                const sycl::half* exp_sc = sc_down + expert * exp_scales;

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, kTM, kTN> acc;
                sycl_mat::joint_matrix_fill(sg, acc, 0.0f);

                for (std::size_t kt = 0; kt < n_k_tiles; ++kt) {
                    const std::size_t k_base = kt * kBK;

                    auto* a_h4 = reinterpret_cast<sycl::half4*>(a_ptr.get());
                    {
                        const std::size_t lm = lid >> 4;
                        const std::size_t lk4 = lid & 15u;
                        if (lm < t_len) {
                            const std::size_t mk = static_cast<std::size_t>(mk_slm[lm]);
                            const sycl::float4 v =
                                reinterpret_cast<const sycl::float4*>(mid + mk * moe_inter + k_base)[lk4];
                            a_h4[lid] = sycl::half4(
                                sycl::half(v.x()), sycl::half(v.y()), sycl::half(v.z()), sycl::half(v.w()));
                        } else {
                            a_h4[lid] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    constexpr std::size_t kBWords = kBN * 8;
                    auto* b_h4 = reinterpret_cast<sycl::half4*>(b_ptr.get());
                    for (std::size_t idx = lid; idx < kBWords; idx += kWgSize) {
                        const std::size_t ln = idx >> 3;
                        const std::size_t w_in_row = idx & 7u;
                        const std::size_t sb_in_tile = w_in_row >> 2;
                        const std::size_t u32_in_sb = w_in_row & 3u;
                        const std::size_t gn = n_base + ln;
                        const std::size_t dst_base = ln * 16 + sb_in_tile * 8 + u32_in_sb;
                        if (gn < hidden_size) {
                            const std::size_t sb_global = kt * 2 + sb_in_tile;
                            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(exp_qs + gn * row_qs_bytes);
                            const std::uint32_t pd = row_u32[sb_global * 4 + u32_in_sb];
                            const float sc = static_cast<float>(exp_sc[gn * row_scales + (sb_global * 32) / GroupSize]);
                            b_h4[dst_base] = sycl::half4(
                                sycl::half(static_cast<float>(static_cast<int>( pd        & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((pd >>  8) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((pd >> 16) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((pd >> 24) & 0xFu) - 8) * sc));
                            b_h4[dst_base + 4] = sycl::half4(
                                sycl::half(static_cast<float>(static_cast<int>((pd >>  4) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((pd >> 12) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((pd >> 20) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((pd >> 28) & 0xFu) - 8) * sc));
                        } else {
                            b_h4[dst_base] = sycl::half4(sycl::half(0.0f));
                            b_h4[dst_base + 4] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    sycl::group_barrier(item.get_group());

                    const std::size_t a_row = sg_m * kTM;
                    const std::size_t b_col = sg_n * kTN;
                    if (a_row < t_len) {
                        #pragma unroll
                        for (std::size_t kk = 0; kk < kBK; kk += kTK) {
                            sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::a,
                                                   kTM, kTK, sycl_mat::layout::row_major> sub_a;
                            sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::b,
                                                   kTK, kTN, sycl_mat::layout::col_major> sub_b;
                            sycl_mat::joint_matrix_load(sg, sub_a, a_ptr + a_row * kBK + kk, kBK);
                            sycl_mat::joint_matrix_load(sg, sub_b, b_ptr + b_col * kBK + kk, kBK);
                            sycl_mat::joint_matrix_mad(sg, acc, sub_a, sub_b, acc);
                        }
                    }

                    sycl::group_barrier(item.get_group());
                }

                const std::size_t tile_m = sg_m * kTM;
                if (tile_m >= t_len) return;
                auto sg_c_ptr = c_ptr + sg_id * (kTM * kTN);
                const std::size_t gn = n_base + sg_n * kTN + lane;
                sycl_mat::joint_matrix_store(sg, acc, sg_c_ptr, kTN, sycl_mat::layout::row_major);
                sycl::group_barrier(sg);

                if (gn < hidden_size) {
                    const float bd_v = (down_bias != nullptr) ? down_bias[expert * hidden_size + gn] : 0.0f;
                    #pragma unroll
                    for (std::size_t r = 0; r < kTM; ++r) {
                        const std::size_t lt = tile_m + r;
                        if (lt < t_len) {
                            const std::size_t tok = static_cast<std::size_t>(tok_slm[lt]);
                            const float weighted = (sg_c_ptr.get()[r * kTN + lane] + bd_v) * w_slm[lt];
                            sycl::atomic_ref<
                                float,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::device,
                                sycl::access::address_space::global_space>
                                out_ref(out[tok * hidden_size + gn]);
                            out_ref.fetch_add(weighted);
                        }
                    }
                }
            });
    });
}
#endif  // SYCL_EXT_ONEAPI_MATRIX

template <std::uint32_t GroupSize, MoeActKind Act>
sycl::event launch_moe_grouped_gate_up(
    sycl::queue& q,
    const float* x_norm,
    const std::uint8_t* qs_gate,
    const sycl::half* sc_gate,
    const std::uint8_t* qs_up,
    const sycl::half* sc_up,
    const MoeGroupedScratch& scratch,
    float* out_mid,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    std::size_t moe_inter,
    std::size_t hidden_size,
    const float* gate_bias,
    const float* up_bias) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kTileT = MoeGroupedScratch::kTileT;  // 8

    // Strict mathematical upper bound on active tiles (zero CPU sync needed!):
    // sum_{e: c_e>0} ceil(c_e / 8) <= min(M*top_k, n_experts + (M*top_k) / 8)
    const std::size_t total_mk = M * top_k;
    const std::size_t max_launch_tiles = std::min(total_mk, n_experts + total_mk / kTileT);
    const std::size_t wgs_per_tile = (moe_inter + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t total_wgs = max_launch_tiles * wgs_per_tile;

    const std::size_t row_qs_bytes = hidden_size >> 1;
    const std::size_t row_scales = hidden_size / GroupSize;
    const std::size_t exp_qs_bytes = moe_inter * row_qs_bytes;
    const std::size_t exp_scales = moe_inter * row_scales;
    const std::size_t chunks128 = hidden_size >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = hidden_size >> 5;

    const std::int32_t* sorted_mk = scratch.sorted_mk;
    const std::int32_t* tile_expert = scratch.tile_expert;
    const std::int32_t* tile_start = scratch.tile_start;
    const std::int32_t* tile_len = scratch.tile_len;
    const std::uint32_t* tile_count = scratch.tile_count;

    return q.submit([&](sycl::handler& h) {
        // Store up to 8 token activation rows in FP16 SLM (32 KiB for H=2048, 44 KiB for H=2816 -> high occupancy!)
        sycl::local_accessor<sycl::half, 1> x_slm(sycl::range<1>(kTileT * hidden_size), h);
        sycl::local_accessor<std::int32_t, 1> mk_slm(sycl::range<1>(kTileT), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tile_id = wg_id / wgs_per_tile;
                if (tile_id >= static_cast<std::size_t>(tile_count[0])) return;

                const std::size_t wg_r = wg_id % wgs_per_tile;
                const std::size_t lid = item.get_local_linear_id();

                const std::size_t expert = static_cast<std::size_t>(tile_expert[tile_id]);
                const std::size_t t_start = static_cast<std::size_t>(tile_start[tile_id]);
                const std::size_t t_len = static_cast<std::size_t>(tile_len[tile_id]);

                if (lid < t_len) {
                    mk_slm[lid] = sorted_mk[t_start + lid];
                }
                sycl::group_barrier(item.get_group());

                // Cooperative float4 -> half4 load of all t_len activation vectors into SLM
                const std::size_t h4 = hidden_size >> 2;
                const std::size_t total4 = t_len * h4;
                auto* slm_h4 = reinterpret_cast<sycl::half4*>(
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                for (std::size_t idx = lid; idx < total4; idx += kWgSize) {
                    const std::size_t t = idx / h4;
                    const std::size_t k4_i = idx % h4;
                    const std::size_t m = static_cast<std::size_t>(mk_slm[t]) / top_k;
                    const sycl::float4 v = reinterpret_cast<const sycl::float4*>(x_norm + m * hidden_size)[k4_i];
                    slm_h4[idx] = sycl::half4(
                        sycl::half(v.x()), sycl::half(v.y()), sycl::half(v.z()), sycl::half(v.w()));
                }
                sycl::group_barrier(item.get_group());

                const auto sg = item.get_sub_group();
                const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                if (row >= moe_inter) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;

                const sycl::half* x_src =
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                const std::size_t row_qs_off = expert * exp_qs_bytes + row * row_qs_bytes;
                const std::size_t row_sc_off = expert * exp_scales + row * row_scales;
                const auto* g_u32 = (Act != MoeActKind::ReLU2)
                    ? reinterpret_cast<const std::uint32_t*>(qs_gate + row_qs_off) : nullptr;
                const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(qs_up + row_qs_off);
                const sycl::half* g_sc = (Act != MoeActKind::ReLU2) ? (sc_gate + row_sc_off) : nullptr;
                const sycl::half* u_sc = sc_up + row_sc_off;

                float acc_g[kTileT];
                float acc_u[kTileT];
                #pragma unroll
                for (std::size_t t = 0; t < kTileT; ++t) {
                    acc_g[t] = 0.0f;
                    acc_u[t] = 0.0f;
                }

                for (std::size_t c = 0; c < chunks128; ++c) {
                    // Load Q4 gate + up weights ONCE from DRAM and reuse across all t_len tokens!
                    const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;
                    float wg_lo0 = 0.0f, wg_lo1 = 0.0f, wg_lo2 = 0.0f, wg_lo3 = 0.0f;
                    float wg_hi0 = 0.0f, wg_hi1 = 0.0f, wg_hi2 = 0.0f, wg_hi3 = 0.0f;
                    if constexpr (Act != MoeActKind::ReLU2) {
                        const std::uint32_t pg = g_u32[c * 16 + lane];
                        const float sg_v = static_cast<float>(g_sc[sc_idx]);
                        wg_lo0 = static_cast<float>(static_cast<int>( pg        & 0xFu) - 8) * sg_v;
                        wg_lo1 = static_cast<float>(static_cast<int>((pg >>  8) & 0xFu) - 8) * sg_v;
                        wg_lo2 = static_cast<float>(static_cast<int>((pg >> 16) & 0xFu) - 8) * sg_v;
                        wg_lo3 = static_cast<float>(static_cast<int>((pg >> 24) & 0xFu) - 8) * sg_v;
                        wg_hi0 = static_cast<float>(static_cast<int>((pg >>  4) & 0xFu) - 8) * sg_v;
                        wg_hi1 = static_cast<float>(static_cast<int>((pg >> 12) & 0xFu) - 8) * sg_v;
                        wg_hi2 = static_cast<float>(static_cast<int>((pg >> 20) & 0xFu) - 8) * sg_v;
                        wg_hi3 = static_cast<float>(static_cast<int>((pg >> 28) & 0xFu) - 8) * sg_v;
                    }
                    const std::uint32_t pu = u_u32[c * 16 + lane];
                    const float su_v = static_cast<float>(u_sc[sc_idx]);

                    const float wu_lo0 = static_cast<float>(static_cast<int>( pu        & 0xFu) - 8) * su_v;
                    const float wu_lo1 = static_cast<float>(static_cast<int>((pu >>  8) & 0xFu) - 8) * su_v;
                    const float wu_lo2 = static_cast<float>(static_cast<int>((pu >> 16) & 0xFu) - 8) * su_v;
                    const float wu_lo3 = static_cast<float>(static_cast<int>((pu >> 24) & 0xFu) - 8) * su_v;
                    const float wu_hi0 = static_cast<float>(static_cast<int>((pu >>  4) & 0xFu) - 8) * su_v;
                    const float wu_hi1 = static_cast<float>(static_cast<int>((pu >> 12) & 0xFu) - 8) * su_v;
                    const float wu_hi2 = static_cast<float>(static_cast<int>((pu >> 20) & 0xFu) - 8) * su_v;
                    const float wu_hi3 = static_cast<float>(static_cast<int>((pu >> 28) & 0xFu) - 8) * su_v;

                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    #pragma unroll
                    for (std::size_t t = 0; t < kTileT; ++t) {
                        if (t < t_len) {
                            const sycl::half* xt = x_src + t * hidden_size + x_off;
                            const sycl::half4 h_lo = *reinterpret_cast<const sycl::half4*>(xt);
                            const sycl::half4 h_hi = *reinterpret_cast<const sycl::half4*>(xt + 16);
                            const float xl0 = static_cast<float>(h_lo.x());
                            const float xl1 = static_cast<float>(h_lo.y());
                            const float xl2 = static_cast<float>(h_lo.z());
                            const float xl3 = static_cast<float>(h_lo.w());
                            const float xh0 = static_cast<float>(h_hi.x());
                            const float xh1 = static_cast<float>(h_hi.y());
                            const float xh2 = static_cast<float>(h_hi.z());
                            const float xh3 = static_cast<float>(h_hi.w());

                            if constexpr (Act != MoeActKind::ReLU2) {
                                acc_g[t] = sycl::fma(wg_lo0, xl0, sycl::fma(wg_lo1, xl1,
                                           sycl::fma(wg_lo2, xl2, sycl::fma(wg_lo3, xl3,
                                           sycl::fma(wg_hi0, xh0, sycl::fma(wg_hi1, xh1,
                                           sycl::fma(wg_hi2, xh2, sycl::fma(wg_hi3, xh3, acc_g[t]))))))));
                            }
                            acc_u[t] = sycl::fma(wu_lo0, xl0, sycl::fma(wu_lo1, xl1,
                                       sycl::fma(wu_lo2, xl2, sycl::fma(wu_lo3, xl3,
                                       sycl::fma(wu_hi0, xh0, sycl::fma(wu_hi1, xh1,
                                       sycl::fma(wu_hi2, xh2, sycl::fma(wu_hi3, xh3, acc_u[t]))))))));
                        }
                    }
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const std::size_t sc_idx = (sb * 32) / GroupSize;
                    float wg_lo = 0.0f, wg_hi = 0.0f;
                    if constexpr (Act != MoeActKind::ReLU2) {
                        const std::uint8_t bg = qs_gate[row_qs_off + sb * 16 + lane];
                        const float sg_v = static_cast<float>(g_sc[sc_idx]);
                        wg_lo = static_cast<float>(static_cast<int>(bg & 0x0Fu) - 8) * sg_v;
                        wg_hi = static_cast<float>(static_cast<int>((bg >> 4) & 0x0Fu) - 8) * sg_v;
                    }
                    const std::uint8_t bu = qs_up[row_qs_off + sb * 16 + lane];
                    const float su_v = static_cast<float>(u_sc[sc_idx]);
                    const float wu_lo = static_cast<float>(static_cast<int>(bu & 0x0Fu) - 8) * su_v;
                    const float wu_hi = static_cast<float>(static_cast<int>((bu >> 4) & 0x0Fu) - 8) * su_v;
                    #pragma unroll
                    for (std::size_t t = 0; t < kTileT; ++t) {
                        if (t < t_len) {
                            const sycl::half* xt = x_src + t * hidden_size;
                            const float xl = static_cast<float>(xt[sb * 32 + lane]);
                            const float xh = static_cast<float>(xt[sb * 32 + 16 + lane]);
                            if constexpr (Act != MoeActKind::ReLU2) {
                                acc_g[t] = sycl::fma(wg_lo, xl, sycl::fma(wg_hi, xh, acc_g[t]));
                            }
                            acc_u[t] = sycl::fma(wu_lo, xl, sycl::fma(wu_hi, xh, acc_u[t]));
                        }
                    }
                }

                #pragma unroll
                for (std::size_t t = 0; t < kTileT; ++t) {
                    if (t < t_len) {
                        const float sum_g = (Act != MoeActKind::ReLU2)
                            ? sycl::reduce_over_group(sg, acc_g[t], sycl::plus<float>()) : 0.0f;
                        const float sum_u = sycl::reduce_over_group(sg, acc_u[t], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t mk = static_cast<std::size_t>(mk_slm[t]);
                            const float gv = sum_g + ((gate_bias != nullptr) ? gate_bias[expert * moe_inter + row] : 0.0f);
                            const float uv = sum_u + ((up_bias != nullptr) ? up_bias[expert * moe_inter + row] : 0.0f);
                            out_mid[mk * moe_inter + row] = apply_moe_act<Act>(gv, uv);
                        }
                    }
                }
            });
    });
}

template <std::uint32_t GroupSize>
sycl::event launch_moe_grouped_down_scatter(
    sycl::queue& q,
    const float* mid,
    const std::uint8_t* qs_down,
    const sycl::half* sc_down,
    const float* topk_weights,
    const MoeGroupedScratch& scratch,
    float* out,
    const float* residual,
    std::size_t M,
    std::size_t top_k,
    std::size_t n_experts,
    std::size_t hidden_size,
    std::size_t moe_inter,
    const float* down_bias) {
    // Prepare output accumulator buffer
    if (residual != nullptr) {
        if (residual != out) {
            q.memcpy(out, residual, M * hidden_size * sizeof(float));
        }
    } else {
        q.memset(out, 0, M * hidden_size * sizeof(float));
    }

    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kTileT = MoeGroupedScratch::kTileT;  // 8

    const std::size_t total_mk = M * top_k;
    const std::size_t max_launch_tiles = std::min(total_mk, n_experts + total_mk / kTileT);
    const std::size_t wgs_per_tile = (hidden_size + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t total_wgs = max_launch_tiles * wgs_per_tile;

    const std::size_t row_qs_bytes = moe_inter >> 1;
    const std::size_t row_scales = moe_inter / GroupSize;
    const std::size_t exp_qs_bytes = hidden_size * row_qs_bytes;
    const std::size_t exp_scales = hidden_size * row_scales;
    const std::size_t chunks128 = moe_inter >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = moe_inter >> 5;

    const std::int32_t* sorted_mk = scratch.sorted_mk;
    const std::int32_t* tile_expert = scratch.tile_expert;
    const std::int32_t* tile_start = scratch.tile_start;
    const std::int32_t* tile_len = scratch.tile_len;
    const std::uint32_t* tile_count = scratch.tile_count;

    return q.submit([&](sycl::handler& h) {
        // Up to 8 mid vectors in exact FP32 SLM (<= 8 * 768 * 4 = 24 KiB -> full occupancy!)
        sycl::local_accessor<float, 1> mid_slm(sycl::range<1>(kTileT * moe_inter), h);
        sycl::local_accessor<std::int32_t, 1> tok_slm(sycl::range<1>(kTileT), h);
        sycl::local_accessor<float, 1> w_slm(sycl::range<1>(kTileT), h);
        sycl::local_accessor<std::int32_t, 1> mk_slm(sycl::range<1>(kTileT), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tile_id = wg_id / wgs_per_tile;
                if (tile_id >= static_cast<std::size_t>(tile_count[0])) return;

                const std::size_t wg_r = wg_id % wgs_per_tile;
                const std::size_t lid = item.get_local_linear_id();

                const std::size_t expert = static_cast<std::size_t>(tile_expert[tile_id]);
                const std::size_t t_start = static_cast<std::size_t>(tile_start[tile_id]);
                const std::size_t t_len = static_cast<std::size_t>(tile_len[tile_id]);

                if (lid < t_len) {
                    const std::int32_t mk = sorted_mk[t_start + lid];
                    mk_slm[lid] = mk;
                    tok_slm[lid] = static_cast<std::int32_t>(static_cast<std::size_t>(mk) / top_k);
                    w_slm[lid] = topk_weights[mk];
                }
                sycl::group_barrier(item.get_group());

                const std::size_t inter4 = moe_inter >> 2;
                const std::size_t total4 = t_len * inter4;
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    mid_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                for (std::size_t idx = lid; idx < total4; idx += kWgSize) {
                    const std::size_t t = idx / inter4;
                    const std::size_t i4 = idx % inter4;
                    const std::size_t mk = static_cast<std::size_t>(mk_slm[t]);
                    slm4[idx] = reinterpret_cast<const sycl::float4*>(mid + mk * moe_inter)[i4];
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

                const std::size_t row_qs_off = expert * exp_qs_bytes + row * row_qs_bytes;
                const std::size_t row_sc_off = expert * exp_scales + row * row_scales;
                const auto* d_u32 = reinterpret_cast<const std::uint32_t*>(qs_down + row_qs_off);
                const sycl::half* d_sc = sc_down + row_sc_off;

                float acc[kTileT];
                #pragma unroll
                for (std::size_t t = 0; t < kTileT; ++t) acc[t] = 0.0f;

                for (std::size_t c = 0; c < chunks128; ++c) {
                    // Load Q4 down weights ONCE from DRAM and reuse across all t_len tokens!
                    const std::uint32_t pd = d_u32[c * 16 + lane];
                    const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;
                    const float sc = static_cast<float>(d_sc[sc_idx]);

                    const float w_lo0 = static_cast<float>(static_cast<int>( pd        & 0xFu) - 8) * sc;
                    const float w_lo1 = static_cast<float>(static_cast<int>((pd >>  8) & 0xFu) - 8) * sc;
                    const float w_lo2 = static_cast<float>(static_cast<int>((pd >> 16) & 0xFu) - 8) * sc;
                    const float w_lo3 = static_cast<float>(static_cast<int>((pd >> 24) & 0xFu) - 8) * sc;
                    const float w_hi0 = static_cast<float>(static_cast<int>((pd >>  4) & 0xFu) - 8) * sc;
                    const float w_hi1 = static_cast<float>(static_cast<int>((pd >> 12) & 0xFu) - 8) * sc;
                    const float w_hi2 = static_cast<float>(static_cast<int>((pd >> 20) & 0xFu) - 8) * sc;
                    const float w_hi3 = static_cast<float>(static_cast<int>((pd >> 28) & 0xFu) - 8) * sc;

                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    #pragma unroll
                    for (std::size_t t = 0; t < kTileT; ++t) {
                        if (t < t_len) {
                            const float* xt = mid_src + t * moe_inter + x_off;
                            const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(xt);
                            const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(xt + 16);
                            acc[t] = sycl::fma(w_lo0, x_lo.x(), sycl::fma(w_lo1, x_lo.y(),
                                     sycl::fma(w_lo2, x_lo.z(), sycl::fma(w_lo3, x_lo.w(),
                                     sycl::fma(w_hi0, x_hi.x(), sycl::fma(w_hi1, x_hi.y(),
                                     sycl::fma(w_hi2, x_hi.z(), sycl::fma(w_hi3, x_hi.w(), acc[t]))))))));
                        }
                    }
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const std::uint8_t bd = qs_down[row_qs_off + sb * 16 + lane];
                    const float sc = static_cast<float>(d_sc[(sb * 32) / GroupSize]);
                    const float w_lo = static_cast<float>(static_cast<int>(bd & 0x0Fu) - 8) * sc;
                    const float w_hi = static_cast<float>(static_cast<int>((bd >> 4) & 0x0Fu) - 8) * sc;
                    #pragma unroll
                    for (std::size_t t = 0; t < kTileT; ++t) {
                        if (t < t_len) {
                            const float* xt = mid_src + t * moe_inter;
                            acc[t] = sycl::fma(w_lo, xt[sb * 32 + lane],
                                     sycl::fma(w_hi, xt[sb * 32 + 16 + lane], acc[t]));
                        }
                    }
                }

                #pragma unroll
                for (std::size_t t = 0; t < kTileT; ++t) {
                    if (t < t_len) {
                        const float sum = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                        if (lane == 0) {
                            const std::size_t tok = static_cast<std::size_t>(tok_slm[t]);
                            const float bd_v = (down_bias != nullptr) ? down_bias[expert * hidden_size + row] : 0.0f;
                            const float weighted = (sum + bd_v) * w_slm[t];
                            sycl::atomic_ref<
                                float,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::device,
                                sycl::access::address_space::global_space>
                                out_ref(out[tok * hidden_size + row]);
                            out_ref.fetch_add(weighted);
                        }
                    }
                }
            });
    });
}

}  // namespace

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
    bool use_geglu,
    bool use_oai_swiglu,
    const float* gate_bias,
    const float* up_bias,
    bool use_relu_sqr) {
    if (!is_q4_dtype(W_up_exps.dtype) ||
        (!use_relu_sqr && (!is_q4_dtype(W_gate_exps.dtype) || W_gate_exps.dtype != W_up_exps.dtype))) {
        throw std::invalid_argument("moe_grouped_gate_up_swiglu_q4_arc_f32 requires matching Q4_ARC dtypes.");
    }
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if ((hidden_size % 64) == 0 && q.get_device().has(sycl::aspect::fp16)) {
        auto dispatch_dpas = [&](auto gs_tag) -> sycl::event {
            constexpr std::uint32_t GS = decltype(gs_tag)::value;
            if (use_relu_sqr) {
                return launch_moe_grouped_dpas_gate_up<GS, MoeActKind::ReLU2>(
                    q, x_norm, nullptr, nullptr,
                    W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                    M, top_k, n_experts, moe_inter, hidden_size, nullptr, up_bias);
            }
            if (use_oai_swiglu) {
                return launch_moe_grouped_dpas_gate_up<GS, MoeActKind::SwiGLU_OAI>(
                    q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                    W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                    M, top_k, n_experts, moe_inter, hidden_size, gate_bias, up_bias);
            }
            if (use_geglu) {
                return launch_moe_grouped_dpas_gate_up<GS, MoeActKind::GeGLU>(
                    q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                    W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                    M, top_k, n_experts, moe_inter, hidden_size, gate_bias, up_bias);
            }
            return launch_moe_grouped_dpas_gate_up<GS, MoeActKind::SwiGLU>(
                q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                M, top_k, n_experts, moe_inter, hidden_size, gate_bias, up_bias);
        };
        if (W_up_exps.dtype == DType::Q4_ARC_G32) {
            return dispatch_dpas(std::integral_constant<std::uint32_t, 32>{});
        }
        return dispatch_dpas(std::integral_constant<std::uint32_t, 128>{});
    }
#endif
    auto dispatch_fb = [&](auto gs_tag) -> sycl::event {
        constexpr std::uint32_t GS = decltype(gs_tag)::value;
        if (use_relu_sqr) {
            return launch_moe_grouped_gate_up<GS, MoeActKind::ReLU2>(
                q, x_norm, nullptr, nullptr,
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                M, top_k, n_experts, moe_inter, hidden_size, nullptr, up_bias);
        }
        if (use_oai_swiglu) {
            return launch_moe_grouped_gate_up<GS, MoeActKind::SwiGLU_OAI>(
                q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                M, top_k, n_experts, moe_inter, hidden_size, gate_bias, up_bias);
        }
        if (use_geglu) {
            return launch_moe_grouped_gate_up<GS, MoeActKind::GeGLU>(
                q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
                W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
                M, top_k, n_experts, moe_inter, hidden_size, gate_bias, up_bias);
        }
        return launch_moe_grouped_gate_up<GS, MoeActKind::SwiGLU>(
            q, x_norm, W_gate_exps.q4_qs(), W_gate_exps.q4_scales(),
            W_up_exps.q4_qs(), W_up_exps.q4_scales(), scratch, out_mid,
            M, top_k, n_experts, moe_inter, hidden_size, gate_bias, up_bias);
    };
    if (W_up_exps.dtype == DType::Q4_ARC_G32) {
        return dispatch_fb(std::integral_constant<std::uint32_t, 32>{});
    }
    return dispatch_fb(std::integral_constant<std::uint32_t, 128>{});
}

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
    const float* residual,
    const float* down_bias) {
    if (!is_q4_dtype(W_down_exps.dtype)) {
        throw std::invalid_argument("moe_grouped_down_scatter_q4_arc_f32 requires Q4_ARC_G32 or Q4_ARC_G128.");
    }
#ifdef SYCL_EXT_ONEAPI_MATRIX
    if ((moe_inter % 64) == 0 && q.get_device().has(sycl::aspect::fp16)) {
        if (W_down_exps.dtype == DType::Q4_ARC_G32) {
            return launch_moe_grouped_dpas_down_scatter<32>(
                q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
                topk_weights, scratch, out, residual, M, top_k, n_experts, hidden_size, moe_inter, down_bias);
        }
        return launch_moe_grouped_dpas_down_scatter<128>(
            q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
            topk_weights, scratch, out, residual, M, top_k, n_experts, hidden_size, moe_inter, down_bias);
    }
#endif
    if (W_down_exps.dtype == DType::Q4_ARC_G32) {
        return launch_moe_grouped_down_scatter<32>(
            q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
            topk_weights, scratch, out, residual, M, top_k, n_experts, hidden_size, moe_inter, down_bias);
    }
    return launch_moe_grouped_down_scatter<128>(
        q, mid, W_down_exps.q4_qs(), W_down_exps.q4_scales(),
        topk_weights, scratch, out, residual, M, top_k, n_experts, hidden_size, moe_inter, down_bias);
}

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
    std::size_t dn_sc_bytes) {
    if (n_batch == 0) return sycl::event{};

    const bool has_gate = (src_g_qs != nullptr && dst_g_qs != nullptr);
    const std::size_t g_qs_b = has_gate ? gu_qs_bytes : 0;
    const std::size_t g_sc_b = has_gate ? gu_sc_bytes : 0;
    const std::size_t g_qs_v = g_qs_b >> 4;
    const std::size_t g_sc_v = g_sc_b >> 4;
    const std::size_t gu_qs_v = gu_qs_bytes >> 4;
    const std::size_t gu_sc_v = gu_sc_bytes >> 4;
    const std::size_t dn_qs_v = dn_qs_bytes >> 4;
    const std::size_t dn_sc_v = dn_sc_bytes >> 4;
    const std::size_t per_exp_v = g_qs_v + g_sc_v + gu_qs_v + gu_sc_v + dn_qs_v + dn_sc_v;
    const bool aligned16 =
        ((gu_qs_bytes | gu_sc_bytes | dn_qs_bytes | dn_sc_bytes) & 15u) == 0u;

    constexpr std::size_t kWgSize = 256;
    const std::size_t wgs_per_exp = (n_batch <= 4) ? 24 : ((n_batch <= 12) ? 12 : 8);
    const std::size_t total_wgs = n_batch * wgs_per_exp;
    const std::size_t threads_per_exp = wgs_per_exp * kWgSize;

    if (aligned16) {
        const std::size_t off1 = g_qs_v;
        const std::size_t off2 = off1 + g_sc_v;
        const std::size_t off3 = off2 + gu_qs_v;
        const std::size_t off4 = off3 + gu_sc_v;
        const std::size_t off5 = off4 + dn_qs_v;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) {
                    const std::size_t wg = item.get_group_linear_id();
                    const std::size_t b = wg / wgs_per_exp;
                    const std::size_t local_wg = wg % wgs_per_exp;
                    const std::size_t tid = local_wg * kWgSize + item.get_local_linear_id();
                    const std::size_t dst_slot = static_cast<std::size_t>(dst_slots[b]);

                    const auto* sg_qs = has_gate ? reinterpret_cast<const sycl::uint4*>(src_g_qs + b * gu_qs_bytes) : nullptr;
                    const auto* sg_sc = has_gate ? reinterpret_cast<const sycl::uint4*>(src_g_sc + b * gu_sc_bytes) : nullptr;
                    const auto* su_qs = reinterpret_cast<const sycl::uint4*>(src_u_qs + b * gu_qs_bytes);
                    const auto* su_sc = reinterpret_cast<const sycl::uint4*>(src_u_sc + b * gu_sc_bytes);
                    const auto* sd_qs = reinterpret_cast<const sycl::uint4*>(src_d_qs + b * dn_qs_bytes);
                    const auto* sd_sc = reinterpret_cast<const sycl::uint4*>(src_d_sc + b * dn_sc_bytes);

                    auto* dg_qs = has_gate ? reinterpret_cast<sycl::uint4*>(dst_g_qs + dst_slot * gu_qs_bytes) : nullptr;
                    auto* dg_sc = has_gate ? reinterpret_cast<sycl::uint4*>(dst_g_sc + dst_slot * gu_sc_bytes) : nullptr;
                    auto* du_qs = reinterpret_cast<sycl::uint4*>(dst_u_qs + dst_slot * gu_qs_bytes);
                    auto* du_sc = reinterpret_cast<sycl::uint4*>(dst_u_sc + dst_slot * gu_sc_bytes);
                    auto* dd_qs = reinterpret_cast<sycl::uint4*>(dst_d_qs + dst_slot * dn_qs_bytes);
                    auto* dd_sc = reinterpret_cast<sycl::uint4*>(dst_d_sc + dst_slot * dn_sc_bytes);

                    for (std::size_t idx = tid; idx < per_exp_v; idx += threads_per_exp) {
                        if (idx < off1) {
                            dg_qs[idx] = sg_qs[idx];
                        } else if (idx < off2) {
                            dg_sc[idx - off1] = sg_sc[idx - off1];
                        } else if (idx < off3) {
                            du_qs[idx - off2] = su_qs[idx - off2];
                        } else if (idx < off4) {
                            du_sc[idx - off3] = su_sc[idx - off3];
                        } else if (idx < off5) {
                            dd_qs[idx - off4] = sd_qs[idx - off4];
                        } else {
                            dd_sc[idx - off5] = sd_sc[idx - off5];
                        }
                    }
                });
        });
    }

    // Portable byte fallback if any slice isn't 16-byte aligned
    const std::size_t per_exp_b = g_qs_b + g_sc_b + gu_qs_bytes + gu_sc_bytes + dn_qs_bytes + dn_sc_bytes;
    const std::size_t o1 = g_qs_b;
    const std::size_t o2 = o1 + g_sc_b;
    const std::size_t o3 = o2 + gu_qs_bytes;
    const std::size_t o4 = o3 + gu_sc_bytes;
    const std::size_t o5 = o4 + dn_qs_bytes;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) {
                const std::size_t wg = item.get_group_linear_id();
                const std::size_t b = wg / wgs_per_exp;
                const std::size_t local_wg = wg % wgs_per_exp;
                const std::size_t tid = local_wg * kWgSize + item.get_local_linear_id();
                const std::size_t dst_slot = static_cast<std::size_t>(dst_slots[b]);
                for (std::size_t idx = tid; idx < per_exp_b; idx += threads_per_exp) {
                    if (idx < o1) {
                        dst_g_qs[dst_slot * gu_qs_bytes + idx] = src_g_qs[b * gu_qs_bytes + idx];
                    } else if (idx < o2) {
                        const std::size_t k = idx - o1;
                        dst_g_sc[dst_slot * gu_sc_bytes + k] = src_g_sc[b * gu_sc_bytes + k];
                    } else if (idx < o3) {
                        const std::size_t k = idx - o2;
                        dst_u_qs[dst_slot * gu_qs_bytes + k] = src_u_qs[b * gu_qs_bytes + k];
                    } else if (idx < o4) {
                        const std::size_t k = idx - o3;
                        dst_u_sc[dst_slot * gu_sc_bytes + k] = src_u_sc[b * gu_sc_bytes + k];
                    } else if (idx < o5) {
                        const std::size_t k = idx - o4;
                        dst_d_qs[dst_slot * dn_qs_bytes + k] = src_d_qs[b * dn_qs_bytes + k];
                    } else {
                        const std::size_t k = idx - o5;
                        dst_d_sc[dst_slot * dn_sc_bytes + k] = src_d_sc[b * dn_sc_bytes + k];
                    }
                }
            });
    });
}

}  // namespace iearc::kernels
