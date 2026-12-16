#include "kernels/gemv_q4_sycl.hpp"

#include <cstdint>
#include <stdexcept>

namespace iearc::kernels {

namespace {

constexpr std::size_t kMaxSlmFloats = 24576;  // 96 KiB < 128 KiB SLM on Intel Arc B390

// Unpack 4 lo + 4 hi nibbles from 32-bit packed word and dot against two float4 x vectors.
inline float unpack_and_dot8(std::uint32_t packed, sycl::float4 x_lo, sycl::float4 x_hi) {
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

// Coalesced 64B-per-iteration Q4_ARC GEMV helper for 1 or 2 rows per SIMD16 sub-group.
template <std::uint32_t GroupSize, int RowsPerSg, bool UseFusedRmsNorm, bool UseSlmX>
sycl::event launch_gemv_q4_impl(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const std::uint8_t* qs,
    const sycl::half* scales,
    float* y,
    const float* residual,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;  // 256 work-items/WG = 16 SIMD16 sub-groups
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kRowsPerWg = kSgsPerWg * RowsPerSg;

    const std::size_t n_wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;
    const std::size_t chunks128 = K >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = K >> 5;
    const std::size_t slm_elems = UseSlmX ? K : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();

                // Cooperative load of x (and optional fused RMSNorm) into SLM
                if constexpr (UseSlmX) {
                    if constexpr (UseFusedRmsNorm) {
                        float sum_sq = 0.0f;
                        const std::size_t k4 = K >> 2;
                        const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                        auto* slm4 = reinterpret_cast<sycl::float4*>(
                            x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            const sycl::float4 v = x4[i];
                            slm4[i] = v;
                            sum_sq += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                        }
                        const float total_sq =
                            sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                        const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(K) + eps);
                        const auto* w4 = reinterpret_cast<const sycl::float4*>(norm_w);
                        const sycl::float4 w_off(norm_weight_offset);
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            slm4[i] = slm4[i] * inv_rms * (w4[i] + w_off);
                        }
                    } else {
                        const std::size_t k4 = K >> 2;
                        const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                        auto* slm4 = reinterpret_cast<sycl::float4*>(
                            x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            slm4[i] = x4[i];
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t base_row = sg_id * RowsPerSg;
                if (base_row >= N) return;

                const std::size_t sb_local = lane >> 2;    // 0..3
                const std::size_t j0 = (lane & 3u) << 2;   // 0, 4, 8, 12

                const float* x_src = UseSlmX
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : x;

                float acc[RowsPerSg];
                #pragma unroll
                for (int r = 0; r < RowsPerSg; ++r) {
                    acc[r] = 0.0f;
                }

                // Fast path: 256 weights (128 bytes = 2 cachelines via uint2) per iteration across SIMD16
                const std::size_t chunks256 = chunks128 >> 1;
                for (std::size_t c2 = 0; c2 < chunks256; ++c2) {
                    const std::size_t c0 = c2 * 2;
                    const std::size_t c1 = c0 + 1;

                    const std::size_t x_off0 = c0 * 128 + sb_local * 32 + j0;
                    const std::size_t x_off1 = c1 * 128 + sb_local * 32 + j0;
                    const sycl::float4 x0_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off0);
                    const sycl::float4 x0_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off0 + 16);
                    const sycl::float4 x1_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off1);
                    const sycl::float4 x1_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off1 + 16);

                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* row_u32 =
                                reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                            const std::uint32_t p0 = row_u32[c0 * 16 + lane];
                            const std::uint32_t p1 = row_u32[c1 * 16 + lane];

                            const sycl::half* row_sc = scales + row * row_scales;
                            const float sc0 = (GroupSize == 32)
                                ? static_cast<float>(row_sc[c0 * 4 + sb_local])
                                : static_cast<float>(row_sc[c0]);
                            const float sc1 = (GroupSize == 32)
                                ? static_cast<float>(row_sc[c1 * 4 + sb_local])
                                : static_cast<float>(row_sc[c1]);

                            acc[r] = sycl::fma(unpack_and_dot8(p0, x0_lo, x0_hi), sc0, acc[r]);
                            acc[r] = sycl::fma(unpack_and_dot8(p1, x1_lo, x1_hi), sc1, acc[r]);
                        }
                    }
                }

                // Odd 128-weight chunk if chunks128 is odd
                if (chunks128 & 1u) {
                    const std::size_t c = chunks128 - 1;
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);

                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* row_u32 =
                                reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                            const std::uint32_t packed = row_u32[c * 16 + lane];
                            const sycl::half* row_sc = scales + row * row_scales;
                            const float sc = (GroupSize == 32)
                                ? static_cast<float>(row_sc[c * 4 + sb_local])
                                : static_cast<float>(row_sc[c]);
                            acc[r] = sycl::fma(unpack_and_dot8(packed, x_lo, x_hi), sc, acc[r]);
                        }
                    }
                }

                // Tail path for K % 128 != 0 (only possible for G32)
                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const float x_lo_v = x_src[sb * 32 + lane];
                    const float x_hi_v = x_src[sb * 32 + 16 + lane];
                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const std::uint8_t b = qs[row * row_qs_bytes + sb * 16 + lane];
                            const float w_lo = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                            const float w_hi = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                            const float sc = static_cast<float>(scales[row * row_scales + (sb * 32) / GroupSize]);
                            acc[r] = sycl::fma(w_lo * x_lo_v + w_hi * x_hi_v, sc, acc[r]);
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < RowsPerSg; ++r) {
                    const std::size_t row = base_row + r;
                    if (row < N) {
                        const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (lane == 0) {
                            y[row] = (residual != nullptr) ? (sum + residual[row]) : sum;
                        }
                    }
                }
            });
    });
}

// Split-K kernel for small N (e.g. ssm_alpha/beta N=32) so all 96 EUs stay saturated.
template <std::uint32_t GroupSize, bool UseFusedRmsNorm>
sycl::event launch_gemv_q4_small_n(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const std::uint8_t* qs,
    const sycl::half* scales,
    float* y,
    const float* residual,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    // 1 work-group (256 threads = 16 SIMD16 sub-groups) cooperatively computes 1 output row.
    constexpr std::size_t kWgSize = 256;
    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;
    const std::size_t chunks128 = K >> 7;
    const std::size_t total_sb32 = K >> 5;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const bool use_slm = (K <= kMaxSlmFloats);
    const std::size_t slm_elems = use_slm ? K : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(N * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const std::size_t sg_local_id = sg.get_group_linear_id();
                const std::size_t n_sgs = sg.get_group_linear_range();
                const std::size_t lane = sg.get_local_linear_id();

                if (use_slm) {
                    const std::size_t k4 = K >> 2;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                    auto* slm4 = reinterpret_cast<sycl::float4*>(
                        x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                    if constexpr (UseFusedRmsNorm) {
                        float sum_sq = 0.0f;
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            const sycl::float4 v = x4[i];
                            slm4[i] = v;
                            sum_sq += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                        }
                        const float total_sq =
                            sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                        const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(K) + eps);
                        const auto* w4 = reinterpret_cast<const sycl::float4*>(norm_w);
                        const sycl::float4 w_off(norm_weight_offset);
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            slm4[i] = slm4[i] * inv_rms * (w4[i] + w_off);
                        }
                    } else {
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            slm4[i] = x4[i];
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                const float* x_src = use_slm
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : x;
                const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                const sycl::half* row_sc = scales + row * row_scales;

                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;
                float acc = 0.0f;

                for (std::size_t c = sg_local_id; c < chunks128; c += n_sgs) {
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);
                    const std::uint32_t packed = row_u32[c * 16 + lane];
                    const float sc = (GroupSize == 32)
                        ? static_cast<float>(row_sc[c * 4 + sb_local])
                        : static_cast<float>(row_sc[c]);
                    acc = sycl::fma(unpack_and_dot8(packed, x_lo, x_hi), sc, acc);
                }

                if (sg_local_id == 0) {
                    for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                        const std::uint8_t b = qs[row * row_qs_bytes + sb * 16 + lane];
                        const float w_lo = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                        const float w_hi = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                        const float sc = static_cast<float>(row_sc[(sb * 32) / GroupSize]);
                        acc = sycl::fma(
                            w_lo * x_src[sb * 32 + lane] + w_hi * x_src[sb * 32 + 16 + lane],
                            sc, acc);
                    }
                }

                const float total = sycl::reduce_over_group(item.get_group(), acc, sycl::plus<float>());
                if (lid == 0) {
                    y[row] = (residual != nullptr) ? (total + residual[row]) : total;
                }
            });
    });
}

template <std::uint32_t GroupSize>
sycl::event launch_fused_gate_up_swiglu(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const std::uint8_t* qs_gate,
    const sycl::half* sc_gate,
    const std::uint8_t* qs_up,
    const sycl::half* sc_up,
    float* out,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;

    const std::size_t n_wgs = (N + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;
    const std::size_t chunks128 = K >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = K >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t k4 = K >> 2;
                const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());

                // Fused RMSNorm directly into SLM
                float sum_sq = 0.0f;
                for (std::size_t i = lid; i < k4; i += kWgSize) {
                    const sycl::float4 v = x4[i];
                    slm4[i] = v;
                    sum_sq += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                }
                const float total_sq =
                    sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(K) + eps);
                const auto* w4 = reinterpret_cast<const sycl::float4*>(norm_w);
                const sycl::float4 w_off(norm_weight_offset);
                for (std::size_t i = lid; i < k4; i += kWgSize) {
                    slm4[i] = slm4[i] * inv_rms * (w4[i] + w_off);
                }
                sycl::group_barrier(item.get_group());

                const auto sg = item.get_sub_group();
                const std::size_t row = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;

                const float* x_src =
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                const auto* g_u32 = reinterpret_cast<const std::uint32_t*>(qs_gate + row * row_qs_bytes);
                const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(qs_up + row * row_qs_bytes);
                const sycl::half* g_sc = sc_gate + row * row_scales;
                const sycl::half* u_sc = sc_up + row * row_scales;

                float acc_g = 0.0f;
                float acc_u = 0.0f;

                for (std::size_t c = 0; c < chunks128; ++c) {
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);

                    const std::uint32_t pg = g_u32[c * 16 + lane];
                    const std::uint32_t pu = u_u32[c * 16 + lane];
                    const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;

                    acc_g = sycl::fma(unpack_and_dot8(pg, x_lo, x_hi), static_cast<float>(g_sc[sc_idx]), acc_g);
                    acc_u = sycl::fma(unpack_and_dot8(pu, x_lo, x_hi), static_cast<float>(u_sc[sc_idx]), acc_u);
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const float x_lo_v = x_src[sb * 32 + lane];
                    const float x_hi_v = x_src[sb * 32 + 16 + lane];
                    const std::uint8_t bg = qs_gate[row * row_qs_bytes + sb * 16 + lane];
                    const std::uint8_t bu = qs_up[row * row_qs_bytes + sb * 16 + lane];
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
                    const float silu_g = sum_g / (1.0f + sycl::exp(-sum_g));
                    out[row] = silu_g * sum_u;
                }
            });
    });
}

}  // namespace

sycl::event gemv_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    if (!is_q4_dtype(W.dtype)) {
        throw std::invalid_argument("gemv_q4_arc_f32 requires Q4_ARC_G32 or Q4_ARC_G128 tensor.");
    }
    const std::uint8_t* qs = W.q4_qs();
    const sycl::half* scales = W.q4_scales();

    if (N < 256) {
        if (W.dtype == DType::Q4_ARC_G32) {
            return launch_gemv_q4_small_n<32, false>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
        }
        return launch_gemv_q4_small_n<128, false>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
    }

    const bool use_slm = (K <= kMaxSlmFloats);
    const bool use_4rows = (N >= 8192);
    const bool use_2rows = (N >= 1024);

    if (W.dtype == DType::Q4_ARC_G32) {
        if (use_slm) {
            if (use_4rows)
                return launch_gemv_q4_impl<32, 4, false, true>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
            return use_2rows
                ? launch_gemv_q4_impl<32, 2, false, true>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f)
                : launch_gemv_q4_impl<32, 1, false, true>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
        }
        return launch_gemv_q4_impl<32, 2, false, false>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
    }

    if (use_slm) {
        return use_2rows
            ? launch_gemv_q4_impl<128, 2, false, true>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f)
            : launch_gemv_q4_impl<128, 1, false, true>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
    }
    return launch_gemv_q4_impl<128, 2, false, false>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
}

namespace {

// Small-batch multi-token GEMV (2 <= M <= 8): reads each Q4 weight word ONCE from DRAM
// and multiplies against all M activation vectors in registers.
template <std::uint32_t GroupSize, int BatchM, bool UseSlmX>
sycl::event launch_gemv_q4_small_m_impl(
    sycl::queue& q,
    const float* X,
    const std::uint8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;  // 256 threads/WG
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;

    const std::size_t n_wgs = (N + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;
    const std::size_t chunks128 = K >> 7;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = K >> 5;
    const std::size_t slm_elems = UseSlmX ? (BatchM * K) : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();

                if constexpr (UseSlmX) {
                    const std::size_t total4 = (BatchM * K) >> 2;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(X);
                    auto* slm4 = reinterpret_cast<sycl::float4*>(
                        x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                    for (std::size_t i = lid; i < total4; i += kWgSize) {
                        slm4[i] = x4[i];
                    }
                    sycl::group_barrier(item.get_group());
                }

                const auto sg = item.get_sub_group();
                const std::size_t row = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;

                const float* x_base = UseSlmX
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : X;
                const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                const sycl::half* row_sc = scales + row * row_scales;

                float acc[BatchM];
                #pragma unroll
                for (int m = 0; m < BatchM; ++m) acc[m] = 0.0f;

                for (std::size_t c = 0; c < chunks128; ++c) {
                    // Single 64B coalesced weight load shared across all BatchM tokens!
                    const std::uint32_t packed = row_u32[c * 16 + lane];
                    const float sc = (GroupSize == 32)
                        ? static_cast<float>(row_sc[c * 4 + sb_local])
                        : static_cast<float>(row_sc[c]);

                    const float w_lo0 = static_cast<float>(static_cast<int>( packed        & 0xFu) - 8) * sc;
                    const float w_lo1 = static_cast<float>(static_cast<int>((packed >>  8) & 0xFu) - 8) * sc;
                    const float w_lo2 = static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8) * sc;
                    const float w_lo3 = static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8) * sc;
                    const float w_hi0 = static_cast<float>(static_cast<int>((packed >>  4) & 0xFu) - 8) * sc;
                    const float w_hi1 = static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8) * sc;
                    const float w_hi2 = static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8) * sc;
                    const float w_hi3 = static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8) * sc;

                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    #pragma unroll
                    for (int m = 0; m < BatchM; ++m) {
                        const float* xm = x_base + static_cast<std::size_t>(m) * K + x_off;
                        const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(xm);
                        const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(xm + 16);
                        acc[m] += (w_lo0 * x_lo.x() + w_lo1 * x_lo.y() + w_lo2 * x_lo.z() + w_lo3 * x_lo.w()) +
                                  (w_hi0 * x_hi.x() + w_hi1 * x_hi.y() + w_hi2 * x_hi.z() + w_hi3 * x_hi.w());
                    }
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const std::uint8_t b = qs[row * row_qs_bytes + sb * 16 + lane];
                    const float sc = static_cast<float>(row_sc[(sb * 32) / GroupSize]);
                    const float w_lo = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                    const float w_hi = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * sc;
                    #pragma unroll
                    for (int m = 0; m < BatchM; ++m) {
                        const float* xm = x_base + static_cast<std::size_t>(m) * K;
                        acc[m] += w_lo * xm[sb * 32 + lane] + w_hi * xm[sb * 32 + 16 + lane];
                    }
                }

                #pragma unroll
                for (int m = 0; m < BatchM; ++m) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) {
                        const std::size_t idx = static_cast<std::size_t>(m) * N + row;
                        Y[idx] = (residual != nullptr) ? (sum + residual[idx]) : sum;
                    }
                }
            });
    });
}

template <std::uint32_t GroupSize>
sycl::event dispatch_gemv_q4_small_m(
    sycl::queue& q,
    const float* X,
    const std::uint8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    const bool use_slm = (M * K <= kMaxSlmFloats);
    switch (M) {
        case 2: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 2, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 2, false>(q, X, qs, scales, Y, residual, N, K);
        case 3: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 3, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 3, false>(q, X, qs, scales, Y, residual, N, K);
        case 4: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 4, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 4, false>(q, X, qs, scales, Y, residual, N, K);
        case 5: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 5, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 5, false>(q, X, qs, scales, Y, residual, N, K);
        case 6: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 6, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 6, false>(q, X, qs, scales, Y, residual, N, K);
        case 7: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 7, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 7, false>(q, X, qs, scales, Y, residual, N, K);
        case 8: return use_slm
            ? launch_gemv_q4_small_m_impl<GroupSize, 8, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q4_small_m_impl<GroupSize, 8, false>(q, X, qs, scales, Y, residual, N, K);
        default:
            throw std::invalid_argument("gemv_q4_arc_small_m_f32 supports 2 <= M <= 8.");
    }
}

}  // namespace

sycl::event gemv_q4_arc_small_m_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    if (!is_q4_dtype(W.dtype)) {
        throw std::invalid_argument("gemv_q4_arc_small_m_f32 requires Q4_ARC_G32 or Q4_ARC_G128.");
    }
    if (M == 1) {
        return gemv_q4_arc_f32(q, X, W, Y, N, K, residual);
    }
    if (W.dtype == DType::Q4_ARC_G32) {
        return dispatch_gemv_q4_small_m<32>(q, X, W.q4_qs(), W.q4_scales(), Y, residual, M, N, K);
    }
    return dispatch_gemv_q4_small_m<128>(q, X, W.q4_qs(), W.q4_scales(), Y, residual, M, N, K);
}

sycl::event rmsnorm_gemv_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset,
    const float* residual) {
    if (!is_q4_dtype(W.dtype)) {
        throw std::invalid_argument("rmsnorm_gemv_q4_arc_f32 requires Q4_ARC_G32 or Q4_ARC_G128 tensor.");
    }
    if (K > kMaxSlmFloats) {
        throw std::invalid_argument("rmsnorm_gemv_q4_arc_f32 requires K <= 24576 for SLM fusion.");
    }
    const std::uint8_t* qs = W.q4_qs();
    const sycl::half* scales = W.q4_scales();

    if (N < 256) {
        if (W.dtype == DType::Q4_ARC_G32) {
            return launch_gemv_q4_small_n<32, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
        }
        return launch_gemv_q4_small_n<128, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
    }

    const bool use_2rows = (N >= 2048);
    if (W.dtype == DType::Q4_ARC_G32) {
        return use_2rows
            ? launch_gemv_q4_impl<32, 2, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset)
            : launch_gemv_q4_impl<32, 1, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
    }
    return use_2rows
        ? launch_gemv_q4_impl<128, 2, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset)
        : launch_gemv_q4_impl<128, 1, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
}

sycl::event rmsnorm_gate_up_swiglu_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const TensorView& W_gate,
    const TensorView& W_up,
    float* out,
    std::size_t N,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    if (!is_q4_dtype(W_gate.dtype) || W_gate.dtype != W_up.dtype) {
        throw std::invalid_argument("rmsnorm_gate_up_swiglu_q4_arc_f32 requires matching Q4_ARC dtypes.");
    }
    if (K > kMaxSlmFloats) {
        throw std::invalid_argument("rmsnorm_gate_up_swiglu_q4_arc_f32 requires K <= 24576 for SLM fusion.");
    }
    if (W_gate.dtype == DType::Q4_ARC_G32) {
        return launch_fused_gate_up_swiglu<32>(
            q, x, norm_w, W_gate.q4_qs(), W_gate.q4_scales(),
            W_up.q4_qs(), W_up.q4_scales(), out, N, K, eps, norm_weight_offset);
    }
    return launch_fused_gate_up_swiglu<128>(
        q, x, norm_w, W_gate.q4_qs(), W_gate.q4_scales(),
        W_up.q4_qs(), W_up.q4_scales(), out, N, K, eps, norm_weight_offset);
}

sycl::event gemv_fp16_f32(
    sycl::queue& q,
    const float* x,
    const sycl::half* W,
    float* y,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    const std::size_t n_wgs = (N + kSgsPerWg - 1) / kSgsPerWg;
    const bool use_slm = (K <= kMaxSlmFloats);
    const std::size_t slm_elems = use_slm ? K : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if (use_slm) {
                    for (std::size_t i = lid; i < K; i += kWgSize) {
                        x_slm[i] = x[i];
                    }
                    sycl::group_barrier(item.get_group());
                }

                const auto sg = item.get_sub_group();
                const std::size_t row = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const float* x_src = use_slm
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : x;
                const sycl::half* w_row = W + row * K;

                float acc = 0.0f;
                for (std::size_t k = lane; k < K; k += kSgSize) {
                    acc = sycl::fma(static_cast<float>(w_row[k]), x_src[k], acc);
                }

                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    y[row] = (residual != nullptr) ? (sum + residual[row]) : sum;
                }
            });
    });
}

sycl::event gemv_q8_arc_f32(
    sycl::queue& q,
    const float* x,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    if (N == 0 || K == 0) return sycl::event{};
    if (!is_q8_dtype(W.dtype) || (K % 32) != 0) {
        throw std::invalid_argument("gemv_q8_arc_f32 requires Q8_ARC_G32 and K divisible by 32.");
    }
    const std::int8_t* qs = W.q8_qs();
    const sycl::half* scales = W.q8_scales();
    const std::size_t n_groups = K >> 5;

    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    const std::size_t n_wgs = (N + kSgsPerWg - 1) / kSgsPerWg;
    const bool use_slm = (K <= kMaxSlmFloats);
    const std::size_t slm_elems = use_slm ? K : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if (use_slm) {
                    for (std::size_t i = lid; i < K; i += kWgSize) {
                        x_slm[i] = x[i];
                    }
                    sycl::group_barrier(item.get_group());
                }
                const auto sg = item.get_sub_group();
                const std::size_t row = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const float* x_src = use_slm
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : x;
                const std::int8_t* w_row = qs + row * K;
                const sycl::half* sc_row = scales + row * n_groups;

                float acc = 0.0f;
                for (std::size_t g = 0; g < n_groups; ++g) {
                    const float sc = static_cast<float>(sc_row[g]);
                    const std::size_t k0 = g * 32 + lane * 2;
                    const float d0 = static_cast<float>(w_row[k0]) * x_src[k0];
                    const float d1 = static_cast<float>(w_row[k0 + 1]) * x_src[k0 + 1];
                    acc = sycl::fma(d0 + d1, sc, acc);
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    y[row] = (residual != nullptr) ? (sum + residual[row]) : sum;
                }
            });
    });
}

sycl::event gemv_q8_arc_small_m_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    if (M == 0 || N == 0 || K == 0) return sycl::event{};
    if (M == 1) return gemv_q8_arc_f32(q, X, W, Y, N, K, residual);
    if (!is_q8_dtype(W.dtype) || (K % 32) != 0 || M > 8) {
        throw std::invalid_argument("gemv_q8_arc_small_m_f32 requires Q8_ARC_G32, K%32==0, M<=8.");
    }
    const std::int8_t* qs = W.q8_qs();
    const sycl::half* scales = W.q8_scales();
    const std::size_t n_groups = K >> 5;

    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    const std::size_t n_wgs = (N + kSgsPerWg - 1) / kSgsPerWg;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const std::size_t row = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::int8_t* w_row = qs + row * K;
                const sycl::half* sc_row = scales + row * n_groups;

                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (std::size_t g = 0; g < n_groups; ++g) {
                    const float sc = static_cast<float>(sc_row[g]);
                    const std::size_t k0 = g * 32 + lane * 2;
                    const float w0 = static_cast<float>(w_row[k0]) * sc;
                    const float w1 = static_cast<float>(w_row[k0 + 1]) * sc;
                    for (std::size_t m = 0; m < M; ++m) {
                        const float* xm = X + m * K + k0;
                        acc[m] = sycl::fma(w0, xm[0], sycl::fma(w1, xm[1], acc[m]));
                    }
                }
                for (std::size_t m = 0; m < M; ++m) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) {
                        const std::size_t out_idx = m * N + row;
                        Y[out_idx] = (residual != nullptr) ? (sum + residual[out_idx]) : sum;
                    }
                }
            });
    });
}

}  // namespace iearc::kernels
