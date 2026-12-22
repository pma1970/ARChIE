#include "kernels/gemv_q4_sycl.hpp"

#include <cstdint>
#include <stdexcept>

namespace iearc::kernels {

namespace {

constexpr std::size_t kMaxSlmFloats = 24576;  // 96 KiB < 128 KiB SLM on Intel Arc B390

// Pre-summed unsigned nibble dot: sum_i (q_i - 8) * x_i = sum_i (q_i * x_i) - 8 * sum_x.
// Saves 8 integer subtractions + sign-extensions per 8 weights across every row sharing x!
inline float sum_x8(sycl::float4 x_lo, sycl::float4 x_hi) {
    return (x_lo.x() + x_lo.y() + x_lo.z() + x_lo.w()) +
           (x_hi.x() + x_hi.y() + x_hi.z() + x_hi.w());
}

inline float unpack_and_dot8_u4(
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

inline float unpack_and_dot8(std::uint32_t packed, sycl::float4 x_lo, sycl::float4 x_hi) {
    return unpack_and_dot8_u4(packed, x_lo, x_hi, sum_x8(x_lo, x_hi));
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
                    const float xs0 = sum_x8(x0_lo, x0_hi);
                    const float xs1 = sum_x8(x1_lo, x1_hi);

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

                            acc[r] = sycl::fma(unpack_and_dot8_u4(p0, x0_lo, x0_hi, xs0), sc0, acc[r]);
                            acc[r] = sycl::fma(unpack_and_dot8_u4(p1, x1_lo, x1_hi, xs1), sc1, acc[r]);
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

template <std::uint32_t GroupSize, bool UseGeGLU>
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
    constexpr int kRowsPerSg = 2;
    constexpr std::size_t kRowsPerWg = kSgsPerWg * kRowsPerSg;

    const std::size_t n_wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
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
                const std::size_t base_row =
                    (item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id()) * kRowsPerSg;
                if (base_row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;

                const float* x_src =
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                float acc_g[kRowsPerSg] = {0.0f, 0.0f};
                float acc_u[kRowsPerSg] = {0.0f, 0.0f};

                for (std::size_t c = 0; c < chunks128; ++c) {
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);
                    const float xs = sum_x8(x_lo, x_hi);
                    const std::size_t sc_idx = (GroupSize == 32) ? (c * 4 + sb_local) : c;

                    #pragma unroll
                    for (int r = 0; r < kRowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* g_u32 = reinterpret_cast<const std::uint32_t*>(qs_gate + row * row_qs_bytes);
                            const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(qs_up + row * row_qs_bytes);
                            const sycl::half* g_sc = sc_gate + row * row_scales;
                            const sycl::half* u_sc = sc_up + row * row_scales;
                            const std::uint32_t pg = g_u32[c * 16 + lane];
                            const std::uint32_t pu = u_u32[c * 16 + lane];
                            acc_g[r] = sycl::fma(unpack_and_dot8_u4(pg, x_lo, x_hi, xs), static_cast<float>(g_sc[sc_idx]), acc_g[r]);
                            acc_u[r] = sycl::fma(unpack_and_dot8_u4(pu, x_lo, x_hi, xs), static_cast<float>(u_sc[sc_idx]), acc_u[r]);
                        }
                    }
                }

                for (std::size_t sb = tail_sb32_start; sb < total_sb32; ++sb) {
                    const float x_lo_v = x_src[sb * 32 + lane];
                    const float x_hi_v = x_src[sb * 32 + 16 + lane];
                    const std::size_t sc_idx = (sb * 32) / GroupSize;
                    #pragma unroll
                    for (int r = 0; r < kRowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const std::uint8_t bg = qs_gate[row * row_qs_bytes + sb * 16 + lane];
                            const std::uint8_t bu = qs_up[row * row_qs_bytes + sb * 16 + lane];
                            const sycl::half* g_sc = sc_gate + row * row_scales;
                            const sycl::half* u_sc = sc_up + row * row_scales;
                            const float wg_lo = static_cast<float>(static_cast<int>(bg & 0x0Fu) - 8);
                            const float wg_hi = static_cast<float>(static_cast<int>((bg >> 4) & 0x0Fu) - 8);
                            const float wu_lo = static_cast<float>(static_cast<int>(bu & 0x0Fu) - 8);
                            const float wu_hi = static_cast<float>(static_cast<int>((bu >> 4) & 0x0Fu) - 8);
                            acc_g[r] = sycl::fma(wg_lo * x_lo_v + wg_hi * x_hi_v, static_cast<float>(g_sc[sc_idx]), acc_g[r]);
                            acc_u[r] = sycl::fma(wu_lo * x_lo_v + wu_hi * x_hi_v, static_cast<float>(u_sc[sc_idx]), acc_u[r]);
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < kRowsPerSg; ++r) {
                    const std::size_t row = base_row + r;
                    if (row < N) {
                        const float sum_g = sycl::reduce_over_group(sg, acc_g[r], sycl::plus<float>());
                        const float sum_u = sycl::reduce_over_group(sg, acc_u[r], sycl::plus<float>());
                        if (lane == 0) {
                            if constexpr (UseGeGLU) {
                                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                                const float inner = kSqrt2OverPi * (sum_g + 0.044715f * sum_g * sum_g * sum_g);
                                out[row] = 0.5f * sum_g * (1.0f + sycl::tanh(inner)) * sum_u;
                            } else {
                                const float silu_g = sum_g / (1.0f + sycl::exp(-sum_g));
                                out[row] = silu_g * sum_u;
                            }
                        }
                    }
                }
            });
    });
}

// Fused RMSNorm + QKV Q4_ARC GEMV (M=1): zero warp divergence by assigning whole WGs to Q, K, or V!
template <std::uint32_t GroupSize, int RowsPerSg>
sycl::event launch_fused_rmsnorm_qkv(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const std::uint8_t* qs_q,
    const sycl::half* sc_q,
    const std::uint8_t* qs_k,
    const sycl::half* sc_k,
    const std::uint8_t* qs_v,
    const sycl::half* sc_v,
    float* y_q,
    float* y_k,
    float* y_v,
    std::size_t N_q,
    std::size_t N_k,
    std::size_t N_v,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kRowsPerWg = kSgsPerWg * RowsPerSg;

    const std::size_t wgs_q = (N_q + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t wgs_k = (N_k + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t wgs_v = (qs_v != nullptr && N_v > 0) ? ((N_v + kRowsPerWg - 1) / kRowsPerWg) : 0;
    const std::size_t total_wgs = wgs_q + wgs_k + wgs_v;

    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;
    const std::size_t chunks128 = K >> 7;
    const std::size_t chunks256 = chunks128 >> 1;
    const std::size_t tail_sb32_start = chunks128 * 4;
    const std::size_t total_sb32 = K >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t k4 = K >> 2;
                const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());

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

                const std::size_t wg_id = item.get_group_linear_id();
                const std::uint8_t* qs = nullptr;
                const sycl::half* scales = nullptr;
                float* y = nullptr;
                std::size_t N = 0;
                std::size_t local_wg = 0;

                if (wg_id < wgs_q) {
                    qs = qs_q; scales = sc_q; y = y_q; N = N_q; local_wg = wg_id;
                } else if (wg_id < wgs_q + wgs_k) {
                    qs = qs_k; scales = sc_k; y = y_k; N = N_k; local_wg = wg_id - wgs_q;
                } else {
                    qs = qs_v; scales = sc_v; y = y_v; N = N_v; local_wg = wg_id - wgs_q - wgs_k;
                }

                const auto sg = item.get_sub_group();
                const std::size_t base_row = (local_wg * kSgsPerWg + sg.get_group_linear_id()) * RowsPerSg;
                if (base_row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t sb_local = lane >> 2;
                const std::size_t j0 = (lane & 3u) << 2;
                const float* x_src =
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                float acc[RowsPerSg];
                #pragma unroll
                for (int r = 0; r < RowsPerSg; ++r) acc[r] = 0.0f;

                for (std::size_t c2 = 0; c2 < chunks256; ++c2) {
                    const std::size_t c0 = c2 * 2;
                    const std::size_t c1 = c0 + 1;
                    const std::size_t x_off0 = c0 * 128 + sb_local * 32 + j0;
                    const std::size_t x_off1 = c1 * 128 + sb_local * 32 + j0;
                    const sycl::float4 x0_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off0);
                    const sycl::float4 x0_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off0 + 16);
                    const sycl::float4 x1_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off1);
                    const sycl::float4 x1_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off1 + 16);
                    const float xs0 = sum_x8(x0_lo, x0_hi);
                    const float xs1 = sum_x8(x1_lo, x1_hi);

                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                            const std::uint32_t p0 = row_u32[c0 * 16 + lane];
                            const std::uint32_t p1 = row_u32[c1 * 16 + lane];
                            const sycl::half* row_sc = scales + row * row_scales;
                            const float sc0 = (GroupSize == 32)
                                ? static_cast<float>(row_sc[c0 * 4 + sb_local])
                                : static_cast<float>(row_sc[c0]);
                            const float sc1 = (GroupSize == 32)
                                ? static_cast<float>(row_sc[c1 * 4 + sb_local])
                                : static_cast<float>(row_sc[c1]);
                            acc[r] = sycl::fma(unpack_and_dot8_u4(p0, x0_lo, x0_hi, xs0), sc0, acc[r]);
                            acc[r] = sycl::fma(unpack_and_dot8_u4(p1, x1_lo, x1_hi, xs1), sc1, acc[r]);
                        }
                    }
                }

                if (chunks128 & 1u) {
                    const std::size_t c = chunks128 - 1;
                    const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                    const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(x_src + x_off);
                    const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(x_src + x_off + 16);
                    const float xs = sum_x8(x_lo, x_hi);
                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                            const std::uint32_t packed = row_u32[c * 16 + lane];
                            const sycl::half* row_sc = scales + row * row_scales;
                            const float sc = (GroupSize == 32)
                                ? static_cast<float>(row_sc[c * 4 + sb_local])
                                : static_cast<float>(row_sc[c]);
                            acc[r] = sycl::fma(unpack_and_dot8_u4(packed, x_lo, x_hi, xs), sc, acc[r]);
                        }
                    }
                }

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
                            y[row] = sum;
                        }
                    }
                }
            });
    });
}

// Fused RMSNorm + QKV Q8_ARC_G32 GEMV (M=1, zero warp divergence by assigning whole WGs to Q, K, or V!)
inline float dot_q8_u32_f4_inline(std::uint32_t packed, sycl::float4 xv) {
    const float w0 = static_cast<float>(static_cast<std::int8_t>( packed        & 0xFFu));
    const float w1 = static_cast<float>(static_cast<std::int8_t>((packed >>  8) & 0xFFu));
    const float w2 = static_cast<float>(static_cast<std::int8_t>((packed >> 16) & 0xFFu));
    const float w3 = static_cast<float>(static_cast<std::int8_t>((packed >> 24) & 0xFFu));
    return sycl::fma(w0, xv.x(), sycl::fma(w1, xv.y(), sycl::fma(w2, xv.z(), w3 * xv.w())));
}

sycl::event launch_fused_rmsnorm_qkv_q8(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const std::int8_t* qs_q,
    const sycl::half* sc_q,
    const std::int8_t* qs_k,
    const sycl::half* sc_k,
    const std::int8_t* qs_v,
    const sycl::half* sc_v,
    float* y_q,
    float* y_k,
    float* y_v,
    std::size_t N_q,
    std::size_t N_k,
    std::size_t N_v,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;

    const std::size_t wgs_q = (N_q + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t wgs_k = (N_k + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t wgs_v = (qs_v != nullptr && N_v > 0) ? ((N_v + kSgsPerWg - 1) / kSgsPerWg) : 0;
    const std::size_t total_wgs = wgs_q + wgs_k + wgs_v;

    const std::size_t n_groups = K >> 5;
    const std::size_t chunks64 = K >> 6;
    const std::size_t chunks128 = chunks64 >> 1;
    const bool has_tail32 = (K & 32u) != 0u;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t k4 = K >> 2;
                const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                auto* slm4 = reinterpret_cast<sycl::float4*>(
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());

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

                const std::size_t wg_id = item.get_group_linear_id();
                const std::int8_t* qs = nullptr;
                const sycl::half* scales = nullptr;
                float* y = nullptr;
                std::size_t N = 0;
                std::size_t local_wg = 0;
                if (wg_id < wgs_q) {
                    qs = qs_q; scales = sc_q; y = y_q; N = N_q; local_wg = wg_id;
                } else if (wg_id < wgs_q + wgs_k) {
                    qs = qs_k; scales = sc_k; y = y_k; N = N_k; local_wg = wg_id - wgs_q;
                } else {
                    qs = qs_v; scales = sc_v; y = y_v; N = N_v; local_wg = wg_id - wgs_q - wgs_k;
                }

                const auto sg = item.get_sub_group();
                const std::size_t row = local_wg * kSgsPerWg + sg.get_group_linear_id();
                if (row >= N) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t g_local = lane >> 3;
                const float* x_src =
                    x_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * K);
                const sycl::half* row_sc = scales + row * n_groups;

                float acc = 0.0f;
                for (std::size_t c2 = 0; c2 < chunks128; ++c2) {
                    const std::size_t c0 = c2 * 2;
                    const std::size_t c1 = c0 + 1;
                    const sycl::float4 xv0 = *reinterpret_cast<const sycl::float4*>(x_src + c0 * 64 + lane * 4);
                    const sycl::float4 xv1 = *reinterpret_cast<const sycl::float4*>(x_src + c1 * 64 + lane * 4);
                    const std::uint32_t p0 = row_u32[c0 * 16 + lane];
                    const std::uint32_t p1 = row_u32[c1 * 16 + lane];
                    const float sc0 = static_cast<float>(row_sc[c0 * 2 + g_local]);
                    const float sc1 = static_cast<float>(row_sc[c1 * 2 + g_local]);
                    acc = sycl::fma(dot_q8_u32_f4_inline(p0, xv0), sc0, acc);
                    acc = sycl::fma(dot_q8_u32_f4_inline(p1, xv1), sc1, acc);
                }
                if (chunks64 & 1u) {
                    const std::size_t c = chunks64 - 1;
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x_src + c * 64 + lane * 4);
                    const std::uint32_t p = row_u32[c * 16 + lane];
                    const float sc = static_cast<float>(row_sc[c * 2 + g_local]);
                    acc = sycl::fma(dot_q8_u32_f4_inline(p, xv), sc, acc);
                }
                if (has_tail32) {
                    const std::size_t k0 = chunks64 * 64 + lane * 2;
                    const std::int8_t* w_row = qs + row * K;
                    const float sc = static_cast<float>(row_sc[n_groups - 1]);
                    acc = sycl::fma(static_cast<float>(w_row[k0]) * x_src[k0] +
                                    static_cast<float>(w_row[k0 + 1]) * x_src[k0 + 1], sc, acc);
                }

                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    y[row] = sum;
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
        if (use_4rows)
            return launch_gemv_q4_impl<128, 4, false, true>(q, x, nullptr, qs, scales, y, residual, N, K, 0.0f, 0.0f);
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

    const bool use_4rows = (N >= 8192);
    const bool use_2rows = (N >= 1024);
    if (W.dtype == DType::Q4_ARC_G32) {
        if (use_4rows)
            return launch_gemv_q4_impl<32, 4, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
        return use_2rows
            ? launch_gemv_q4_impl<32, 2, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset)
            : launch_gemv_q4_impl<32, 1, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
    }
    if (use_4rows)
        return launch_gemv_q4_impl<128, 4, true, true>(q, x, norm_w, qs, scales, y, residual, N, K, eps, norm_weight_offset);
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
    float norm_weight_offset,
    bool use_geglu) {
    if (!is_q4_dtype(W_gate.dtype) || W_gate.dtype != W_up.dtype) {
        throw std::invalid_argument("rmsnorm_gate_up_swiglu_q4_arc_f32 requires matching Q4_ARC dtypes.");
    }
    if (K > kMaxSlmFloats) {
        throw std::invalid_argument("rmsnorm_gate_up_swiglu_q4_arc_f32 requires K <= 24576 for SLM fusion.");
    }
    if (W_gate.dtype == DType::Q4_ARC_G32) {
        return use_geglu
            ? launch_fused_gate_up_swiglu<32, true>(
                  q, x, norm_w, W_gate.q4_qs(), W_gate.q4_scales(),
                  W_up.q4_qs(), W_up.q4_scales(), out, N, K, eps, norm_weight_offset)
            : launch_fused_gate_up_swiglu<32, false>(
                  q, x, norm_w, W_gate.q4_qs(), W_gate.q4_scales(),
                  W_up.q4_qs(), W_up.q4_scales(), out, N, K, eps, norm_weight_offset);
    }
    return use_geglu
        ? launch_fused_gate_up_swiglu<128, true>(
              q, x, norm_w, W_gate.q4_qs(), W_gate.q4_scales(),
              W_up.q4_qs(), W_up.q4_scales(), out, N, K, eps, norm_weight_offset)
        : launch_fused_gate_up_swiglu<128, false>(
              q, x, norm_w, W_gate.q4_qs(), W_gate.q4_scales(),
              W_up.q4_qs(), W_up.q4_scales(), out, N, K, eps, norm_weight_offset);
}

sycl::event rmsnorm_qkv_q4_arc_f32(
    sycl::queue& q,
    const float* x,
    const float* norm_w,
    const TensorView& W_q,
    const TensorView& W_k,
    const TensorView* W_v,
    float* y_q,
    float* y_k,
    float* y_v,
    std::size_t N_q,
    std::size_t N_k,
    std::size_t N_v,
    std::size_t K,
    float eps,
    float norm_weight_offset) {
    if (W_q.dtype != W_k.dtype || (W_v != nullptr && W_v->dtype != W_q.dtype)) {
        throw std::invalid_argument("rmsnorm_qkv_q4_arc_f32 requires matching Q4_ARC or Q8_ARC dtypes.");
    }
    if (K > kMaxSlmFloats) {
        throw std::invalid_argument("rmsnorm_qkv_q4_arc_f32 requires K <= 24576 for SLM fusion.");
    }
    if (is_q8_dtype(W_q.dtype)) {
        const std::int8_t* qs_v = (W_v != nullptr) ? W_v->q8_qs() : nullptr;
        const sycl::half* sc_v = (W_v != nullptr) ? W_v->q8_scales() : nullptr;
        return launch_fused_rmsnorm_qkv_q8(
            q, x, norm_w, W_q.q8_qs(), W_q.q8_scales(),
            W_k.q8_qs(), W_k.q8_scales(), qs_v, sc_v,
            y_q, y_k, y_v, N_q, N_k, N_v, K, eps, norm_weight_offset);
    }
    if (!is_q4_dtype(W_q.dtype)) {
        throw std::invalid_argument("rmsnorm_qkv_q4_arc_f32 requires Q4_ARC or Q8_ARC dtypes.");
    }
    const std::uint8_t* qs_v = (W_v != nullptr) ? W_v->q4_qs() : nullptr;
    const sycl::half* sc_v = (W_v != nullptr) ? W_v->q4_scales() : nullptr;
    if (W_q.dtype == DType::Q4_ARC_G32) {
        return launch_fused_rmsnorm_qkv<32, 2>(
            q, x, norm_w, W_q.q4_qs(), W_q.q4_scales(),
            W_k.q4_qs(), W_k.q4_scales(), qs_v, sc_v,
            y_q, y_k, y_v, N_q, N_k, N_v, K, eps, norm_weight_offset);
    }
    return launch_fused_rmsnorm_qkv<128, 2>(
        q, x, norm_w, W_q.q4_qs(), W_q.q4_scales(),
        W_k.q4_qs(), W_k.q4_scales(), qs_v, sc_v,
        y_q, y_k, y_v, N_q, N_k, N_v, K, eps, norm_weight_offset);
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

namespace {

inline float dot_q8_u32_f4(std::uint32_t packed, sycl::float4 xv) {
    const float w0 = static_cast<float>(static_cast<std::int8_t>( packed        & 0xFFu));
    const float w1 = static_cast<float>(static_cast<std::int8_t>((packed >>  8) & 0xFFu));
    const float w2 = static_cast<float>(static_cast<std::int8_t>((packed >> 16) & 0xFFu));
    const float w3 = static_cast<float>(static_cast<std::int8_t>((packed >> 24) & 0xFFu));
    return sycl::fma(w0, xv.x(), sycl::fma(w1, xv.y(), sycl::fma(w2, xv.z(), w3 * xv.w())));
}

// High-bandwidth coalesced 64B/128B Q8_ARC_G32 GEMV for medium/large N (1, 2, or 4 rows per SIMD16 SG).
template <int RowsPerSg, bool UseSlmX>
sycl::event launch_gemv_q8_multi_row(
    sycl::queue& q,
    const float* x,
    const std::int8_t* qs,
    const sycl::half* scales,
    float* y,
    const float* residual,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kRowsPerWg = kSgsPerWg * RowsPerSg;

    const std::size_t n_wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t n_groups = K >> 5;
    const std::size_t chunks64 = K >> 6;
    const std::size_t chunks128 = chunks64 >> 1;
    const bool has_tail32 = (K & 32u) != 0u;
    const std::size_t slm_elems = UseSlmX ? K : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if constexpr (UseSlmX) {
                    const std::size_t k4 = K >> 2;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                    auto* slm4 = reinterpret_cast<sycl::float4*>(
                        x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                    for (std::size_t i = lid; i < k4; i += kWgSize) {
                        slm4[i] = x4[i];
                    }
                    sycl::group_barrier(item.get_group());
                }

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t base_row = sg_id * RowsPerSg;
                if (base_row >= N) return;

                const std::size_t g_local = lane >> 3;  // 0 for lanes 0..7, 1 for lanes 8..15
                const float* x_src = UseSlmX
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : x;

                float acc[RowsPerSg];
                #pragma unroll
                for (int r = 0; r < RowsPerSg; ++r) acc[r] = 0.0f;

                // 2x unrolled: 128 weights (128B = 2 cachelines) per iteration across SIMD16
                for (std::size_t c2 = 0; c2 < chunks128; ++c2) {
                    const std::size_t c0 = c2 * 2;
                    const std::size_t c1 = c0 + 1;
                    const sycl::float4 xv0 = *reinterpret_cast<const sycl::float4*>(x_src + c0 * 64 + lane * 4);
                    const sycl::float4 xv1 = *reinterpret_cast<const sycl::float4*>(x_src + c1 * 64 + lane * 4);

                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * K);
                            const sycl::half* row_sc = scales + row * n_groups;
                            const std::uint32_t p0 = row_u32[c0 * 16 + lane];
                            const std::uint32_t p1 = row_u32[c1 * 16 + lane];
                            const float sc0 = static_cast<float>(row_sc[c0 * 2 + g_local]);
                            const float sc1 = static_cast<float>(row_sc[c1 * 2 + g_local]);
                            acc[r] = sycl::fma(dot_q8_u32_f4(p0, xv0), sc0, acc[r]);
                            acc[r] = sycl::fma(dot_q8_u32_f4(p1, xv1), sc1, acc[r]);
                        }
                    }
                }

                if (chunks64 & 1u) {
                    const std::size_t c = chunks64 - 1;
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x_src + c * 64 + lane * 4);
                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * K);
                            const sycl::half* row_sc = scales + row * n_groups;
                            const std::uint32_t p = row_u32[c * 16 + lane];
                            const float sc = static_cast<float>(row_sc[c * 2 + g_local]);
                            acc[r] = sycl::fma(dot_q8_u32_f4(p, xv), sc, acc[r]);
                        }
                    }
                }

                if (has_tail32) {
                    const std::size_t k0 = chunks64 * 64 + lane * 2;
                    const float x0 = x_src[k0];
                    const float x1 = x_src[k0 + 1];
                    #pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const std::size_t row = base_row + r;
                        if (row < N) {
                            const std::int8_t* w_row = qs + row * K;
                            const float sc = static_cast<float>(scales[row * n_groups + (n_groups - 1)]);
                            const float d = static_cast<float>(w_row[k0]) * x0 + static_cast<float>(w_row[k0 + 1]) * x1;
                            acc[r] = sycl::fma(d, sc, acc[r]);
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

// Split-K Q8_ARC_G32 GEMV for small/medium N (e.g. N=64, 128, 256, 260, 512) so all 96 EUs stay saturated.
// SgsPerRow = 16 -> 1 row/WG (N WGs), SgsPerRow = 4 -> 4 rows/WG (ceil(N/4) WGs).
template <std::size_t SgsPerRow, bool UseSlmX>
sycl::event launch_gemv_q8_split_k(
    sycl::queue& q,
    const float* x,
    const std::int8_t* qs,
    const sycl::half* scales,
    float* y,
    const float* residual,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kRowsPerWg = kSgsPerWg / SgsPerRow;

    const std::size_t n_wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t n_groups = K >> 5;
    const std::size_t chunks64 = K >> 6;
    const bool has_tail32 = (K & 32u) != 0u;
    const std::size_t slm_elems = UseSlmX ? K : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);
        sycl::local_accessor<float, 1> red_slm(sycl::range<1>(kSgsPerWg), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if constexpr (UseSlmX) {
                    const std::size_t k4 = K >> 2;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(x);
                    auto* slm4 = reinterpret_cast<sycl::float4*>(
                        x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                    for (std::size_t i = lid; i < k4; i += kWgSize) {
                        slm4[i] = x4[i];
                    }
                    sycl::group_barrier(item.get_group());
                }

                const auto sg = item.get_sub_group();
                const std::size_t sg_local = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t local_row = sg_local / SgsPerRow;
                const std::size_t k_split = sg_local % SgsPerRow;
                const std::size_t row = item.get_group_linear_id() * kRowsPerWg + local_row;

                const float* x_src = UseSlmX
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : x;

                float acc = 0.0f;
                if (row < N) {
                    const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * K);
                    const sycl::half* row_sc = scales + row * n_groups;
                    const std::size_t g_local = lane >> 3;

                    for (std::size_t c = k_split; c < chunks64; c += SgsPerRow) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x_src + c * 64 + lane * 4);
                        const std::uint32_t p = row_u32[c * 16 + lane];
                        const float sc = static_cast<float>(row_sc[c * 2 + g_local]);
                        acc = sycl::fma(dot_q8_u32_f4(p, xv), sc, acc);
                    }
                    if (has_tail32 && k_split == 0) {
                        const std::size_t k0 = chunks64 * 64 + lane * 2;
                        const std::int8_t* w_row = qs + row * K;
                        const float sc = static_cast<float>(row_sc[n_groups - 1]);
                        const float d = static_cast<float>(w_row[k0]) * x_src[k0] +
                                        static_cast<float>(w_row[k0 + 1]) * x_src[k0 + 1];
                        acc = sycl::fma(d, sc, acc);
                    }
                }

                if constexpr (SgsPerRow == kSgsPerWg) {
                    const float total = sycl::reduce_over_group(item.get_group(), acc, sycl::plus<float>());
                    if (lid == 0 && row < N) {
                        y[row] = (residual != nullptr) ? (total + residual[row]) : total;
                    }
                } else {
                    const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) {
                        red_slm[sg_local] = sg_sum;
                    }
                    sycl::group_barrier(item.get_group());
                    if (k_split == 0 && lane == 0 && row < N) {
                        float total = 0.0f;
                        const std::size_t base = local_row * SgsPerRow;
                        #pragma unroll
                        for (std::size_t s = 0; s < SgsPerRow; ++s) {
                            total += red_slm[base + s];
                        }
                        y[row] = (residual != nullptr) ? (total + residual[row]) : total;
                    }
                }
            });
    });
}

// Small-batch (2 <= M <= 8) Q8_ARC_G32 GEMV with SLM activation caching, 64B coalesced weight loads,
// and optional Split-K (SgsPerRow = 1, 4, or 16) for speculative decoding verification.
template <int BatchM, std::size_t SgsPerRow, bool UseSlmX>
sycl::event launch_gemv_q8_small_m_impl(
    sycl::queue& q,
    const float* X,
    const std::int8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kRowsPerWg = kSgsPerWg / SgsPerRow;

    const std::size_t n_wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t n_groups = K >> 5;
    const std::size_t chunks64 = K >> 6;
    const bool has_tail32 = (K & 32u) != 0u;
    const std::size_t slm_elems = UseSlmX ? (BatchM * K) : 1;
    const std::size_t red_elems = (SgsPerRow > 1) ? (kSgsPerWg * BatchM) : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);
        sycl::local_accessor<float, 1> red_slm(sycl::range<1>(red_elems), h);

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
                const std::size_t sg_local = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t local_row = sg_local / SgsPerRow;
                const std::size_t k_split = sg_local % SgsPerRow;
                const std::size_t row = item.get_group_linear_id() * kRowsPerWg + local_row;

                const float* x_base = UseSlmX
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : X;

                float acc[BatchM];
                #pragma unroll
                for (int m = 0; m < BatchM; ++m) acc[m] = 0.0f;

                if (row < N) {
                    const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * K);
                    const sycl::half* row_sc = scales + row * n_groups;
                    const std::size_t g_local = lane >> 3;

                    for (std::size_t c = k_split; c < chunks64; c += SgsPerRow) {
                        const std::uint32_t p = row_u32[c * 16 + lane];
                        const float sc = static_cast<float>(row_sc[c * 2 + g_local]);
                        const float w0 = static_cast<float>(static_cast<std::int8_t>( p        & 0xFFu)) * sc;
                        const float w1 = static_cast<float>(static_cast<std::int8_t>((p >>  8) & 0xFFu)) * sc;
                        const float w2 = static_cast<float>(static_cast<std::int8_t>((p >> 16) & 0xFFu)) * sc;
                        const float w3 = static_cast<float>(static_cast<std::int8_t>((p >> 24) & 0xFFu)) * sc;
                        const std::size_t k_off = c * 64 + lane * 4;

                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            const sycl::float4 xv =
                                *reinterpret_cast<const sycl::float4*>(x_base + static_cast<std::size_t>(m) * K + k_off);
                            acc[m] = sycl::fma(w0, xv.x(),
                                     sycl::fma(w1, xv.y(),
                                     sycl::fma(w2, xv.z(),
                                     sycl::fma(w3, xv.w(), acc[m]))));
                        }
                    }

                    if (has_tail32 && k_split == 0) {
                        const std::size_t k0 = chunks64 * 64 + lane * 2;
                        const std::int8_t* w_row = qs + row * K;
                        const float sc = static_cast<float>(row_sc[n_groups - 1]);
                        const float w0 = static_cast<float>(w_row[k0]) * sc;
                        const float w1 = static_cast<float>(w_row[k0 + 1]) * sc;
                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            const float* xm = x_base + static_cast<std::size_t>(m) * K + k0;
                            acc[m] = sycl::fma(w0, xm[0], sycl::fma(w1, xm[1], acc[m]));
                        }
                    }
                }

                if constexpr (SgsPerRow == 1) {
                    if (row < N) {
                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                            if (lane == 0) {
                                const std::size_t out_idx = static_cast<std::size_t>(m) * N + row;
                                Y[out_idx] = (residual != nullptr) ? (sum + residual[out_idx]) : sum;
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < BatchM; ++m) {
                        const float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                        if (lane == 0) {
                            red_slm[sg_local * BatchM + m] = sg_sum;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (k_split == 0 && lane == 0 && row < N) {
                        const std::size_t base = local_row * SgsPerRow;
                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            float total = 0.0f;
                            #pragma unroll
                            for (std::size_t s = 0; s < SgsPerRow; ++s) {
                                total += red_slm[(base + s) * BatchM + m];
                            }
                            const std::size_t out_idx = static_cast<std::size_t>(m) * N + row;
                            Y[out_idx] = (residual != nullptr) ? (total + residual[out_idx]) : total;
                        }
                    }
                }
            });
    });
}

template <int BatchM>
sycl::event dispatch_gemv_q8_small_m_batch(
    sycl::queue& q,
    const float* X,
    const std::int8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t N,
    std::size_t K) {
    const bool use_slm = (static_cast<std::size_t>(BatchM) * K <= kMaxSlmFloats);
    if (N <= 128) {
        return use_slm
            ? launch_gemv_q8_small_m_impl<BatchM, 16, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q8_small_m_impl<BatchM, 16, false>(q, X, qs, scales, Y, residual, N, K);
    }
    if (N <= 512) {
        return use_slm
            ? launch_gemv_q8_small_m_impl<BatchM, 4, true>(q, X, qs, scales, Y, residual, N, K)
            : launch_gemv_q8_small_m_impl<BatchM, 4, false>(q, X, qs, scales, Y, residual, N, K);
    }
    return use_slm
        ? launch_gemv_q8_small_m_impl<BatchM, 1, true>(q, X, qs, scales, Y, residual, N, K)
        : launch_gemv_q8_small_m_impl<BatchM, 1, false>(q, X, qs, scales, Y, residual, N, K);
}

// Fused Dual Gate/Up Q8_ARC_G32 GEMV + SwiGLU for 1 <= BatchM <= 8 with Split-K.
template <int BatchM, std::size_t SgsPerRow, bool UseSlmX>
sycl::event launch_gate_up_swiglu_q8_impl(
    sycl::queue& q,
    const float* X,
    const std::int8_t* qs_gate,
    const sycl::half* sc_gate,
    const std::int8_t* qs_up,
    const sycl::half* sc_up,
    float* out,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    constexpr std::size_t kRowsPerWg = kSgsPerWg / SgsPerRow;

    const std::size_t n_wgs = (N + kRowsPerWg - 1) / kRowsPerWg;
    const std::size_t n_groups = K >> 5;
    const std::size_t chunks64 = K >> 6;
    const bool has_tail32 = (K & 32u) != 0u;
    const std::size_t slm_elems = UseSlmX ? (BatchM * K) : 1;
    const std::size_t red_elems = (SgsPerRow > 1) ? (kSgsPerWg * BatchM * 2) : 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(slm_elems), h);
        sycl::local_accessor<float, 1> red_slm(sycl::range<1>(red_elems), h);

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
                const std::size_t sg_local = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t local_row = sg_local / SgsPerRow;
                const std::size_t k_split = sg_local % SgsPerRow;
                const std::size_t row = item.get_group_linear_id() * kRowsPerWg + local_row;

                const float* x_base = UseSlmX
                    ? x_slm.template get_multi_ptr<sycl::access::decorated::no>().get()
                    : X;

                float acc_g[BatchM];
                float acc_u[BatchM];
                #pragma unroll
                for (int m = 0; m < BatchM; ++m) {
                    acc_g[m] = 0.0f;
                    acc_u[m] = 0.0f;
                }

                if (row < N) {
                    const auto* g_u32 = reinterpret_cast<const std::uint32_t*>(qs_gate + row * K);
                    const auto* u_u32 = reinterpret_cast<const std::uint32_t*>(qs_up + row * K);
                    const sycl::half* g_sc = sc_gate + row * n_groups;
                    const sycl::half* u_sc = sc_up + row * n_groups;
                    const std::size_t g_local = lane >> 3;

                    for (std::size_t c = k_split; c < chunks64; c += SgsPerRow) {
                        const std::uint32_t pg = g_u32[c * 16 + lane];
                        const std::uint32_t pu = u_u32[c * 16 + lane];
                        const std::size_t sc_idx = c * 2 + g_local;
                        const float sg_v = static_cast<float>(g_sc[sc_idx]);
                        const float su_v = static_cast<float>(u_sc[sc_idx]);
                        const std::size_t k_off = c * 64 + lane * 4;

                        if constexpr (BatchM == 1) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x_base + k_off);
                            acc_g[0] = sycl::fma(dot_q8_u32_f4(pg, xv), sg_v, acc_g[0]);
                            acc_u[0] = sycl::fma(dot_q8_u32_f4(pu, xv), su_v, acc_u[0]);
                        } else {
                            const float wg0 = static_cast<float>(static_cast<std::int8_t>( pg        & 0xFFu)) * sg_v;
                            const float wg1 = static_cast<float>(static_cast<std::int8_t>((pg >>  8) & 0xFFu)) * sg_v;
                            const float wg2 = static_cast<float>(static_cast<std::int8_t>((pg >> 16) & 0xFFu)) * sg_v;
                            const float wg3 = static_cast<float>(static_cast<std::int8_t>((pg >> 24) & 0xFFu)) * sg_v;
                            const float wu0 = static_cast<float>(static_cast<std::int8_t>( pu        & 0xFFu)) * su_v;
                            const float wu1 = static_cast<float>(static_cast<std::int8_t>((pu >>  8) & 0xFFu)) * su_v;
                            const float wu2 = static_cast<float>(static_cast<std::int8_t>((pu >> 16) & 0xFFu)) * su_v;
                            const float wu3 = static_cast<float>(static_cast<std::int8_t>((pu >> 24) & 0xFFu)) * su_v;
                            #pragma unroll
                            for (int m = 0; m < BatchM; ++m) {
                                const sycl::float4 xv =
                                    *reinterpret_cast<const sycl::float4*>(x_base + static_cast<std::size_t>(m) * K + k_off);
                                acc_g[m] = sycl::fma(wg0, xv.x(),
                                           sycl::fma(wg1, xv.y(),
                                           sycl::fma(wg2, xv.z(),
                                           sycl::fma(wg3, xv.w(), acc_g[m]))));
                                acc_u[m] = sycl::fma(wu0, xv.x(),
                                           sycl::fma(wu1, xv.y(),
                                           sycl::fma(wu2, xv.z(),
                                           sycl::fma(wu3, xv.w(), acc_u[m]))));
                            }
                        }
                    }

                    if (has_tail32 && k_split == 0) {
                        const std::size_t k0 = chunks64 * 64 + lane * 2;
                        const std::int8_t* wg_row = qs_gate + row * K;
                        const std::int8_t* wu_row = qs_up + row * K;
                        const float sg_v = static_cast<float>(g_sc[n_groups - 1]);
                        const float su_v = static_cast<float>(u_sc[n_groups - 1]);
                        const float wg0 = static_cast<float>(wg_row[k0]) * sg_v;
                        const float wg1 = static_cast<float>(wg_row[k0 + 1]) * sg_v;
                        const float wu0 = static_cast<float>(wu_row[k0]) * su_v;
                        const float wu1 = static_cast<float>(wu_row[k0 + 1]) * su_v;
                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            const float* xm = x_base + static_cast<std::size_t>(m) * K + k0;
                            acc_g[m] = sycl::fma(wg0, xm[0], sycl::fma(wg1, xm[1], acc_g[m]));
                            acc_u[m] = sycl::fma(wu0, xm[0], sycl::fma(wu1, xm[1], acc_u[m]));
                        }
                    }
                }

                if constexpr (SgsPerRow == 1) {
                    if (row < N) {
                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            const float sum_g = sycl::reduce_over_group(sg, acc_g[m], sycl::plus<float>());
                            const float sum_u = sycl::reduce_over_group(sg, acc_u[m], sycl::plus<float>());
                            if (lane == 0) {
                                const float silu_g = sum_g / (1.0f + sycl::exp(-sum_g));
                                out[static_cast<std::size_t>(m) * N + row] = silu_g * sum_u;
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < BatchM; ++m) {
                        const float sg_g = sycl::reduce_over_group(sg, acc_g[m], sycl::plus<float>());
                        const float sg_u = sycl::reduce_over_group(sg, acc_u[m], sycl::plus<float>());
                        if (lane == 0) {
                            red_slm[(sg_local * BatchM + m) * 2 + 0] = sg_g;
                            red_slm[(sg_local * BatchM + m) * 2 + 1] = sg_u;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (k_split == 0 && lane == 0 && row < N) {
                        const std::size_t base = local_row * SgsPerRow;
                        #pragma unroll
                        for (int m = 0; m < BatchM; ++m) {
                            float sum_g = 0.0f;
                            float sum_u = 0.0f;
                            #pragma unroll
                            for (std::size_t s = 0; s < SgsPerRow; ++s) {
                                sum_g += red_slm[((base + s) * BatchM + m) * 2 + 0];
                                sum_u += red_slm[((base + s) * BatchM + m) * 2 + 1];
                            }
                            const float silu_g = sum_g / (1.0f + sycl::exp(-sum_g));
                            out[static_cast<std::size_t>(m) * N + row] = silu_g * sum_u;
                        }
                    }
                }
            });
    });
}

template <int BatchM>
sycl::event dispatch_gate_up_swiglu_q8_batch(
    sycl::queue& q,
    const float* X,
    const std::int8_t* qs_gate,
    const sycl::half* sc_gate,
    const std::int8_t* qs_up,
    const sycl::half* sc_up,
    float* out,
    std::size_t N,
    std::size_t K) {
    const bool use_slm = (static_cast<std::size_t>(BatchM) * K <= kMaxSlmFloats);
    if (N <= 1024) {
        return use_slm
            ? launch_gate_up_swiglu_q8_impl<BatchM, 4, true>(q, X, qs_gate, sc_gate, qs_up, sc_up, out, N, K)
            : launch_gate_up_swiglu_q8_impl<BatchM, 4, false>(q, X, qs_gate, sc_gate, qs_up, sc_up, out, N, K);
    }
    return use_slm
        ? launch_gate_up_swiglu_q8_impl<BatchM, 1, true>(q, X, qs_gate, sc_gate, qs_up, sc_up, out, N, K)
        : launch_gate_up_swiglu_q8_impl<BatchM, 1, false>(q, X, qs_gate, sc_gate, qs_up, sc_up, out, N, K);
}

}  // namespace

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
    const bool use_slm = (K <= kMaxSlmFloats);

    // Small-N Split-K paths saturate all 96 EUs on hc_down_inject (260), ssm_beta_alpha (64),
    // indexer.k_proj (128), attn_k/v (512), and shexp (512)!
    if (N <= 384) {
        return use_slm
            ? launch_gemv_q8_split_k<16, true>(q, x, qs, scales, y, residual, N, K)
            : launch_gemv_q8_split_k<16, false>(q, x, qs, scales, y, residual, N, K);
    }
    if (N <= 1024) {
        return use_slm
            ? launch_gemv_q8_split_k<4, true>(q, x, qs, scales, y, residual, N, K)
            : launch_gemv_q8_split_k<4, false>(q, x, qs, scales, y, residual, N, K);
    }
    if (N >= 16384) {
        return use_slm
            ? launch_gemv_q8_multi_row<4, true>(q, x, qs, scales, y, residual, N, K)
            : launch_gemv_q8_multi_row<4, false>(q, x, qs, scales, y, residual, N, K);
    }
    if (N >= 4096) {
        return use_slm
            ? launch_gemv_q8_multi_row<2, true>(q, x, qs, scales, y, residual, N, K)
            : launch_gemv_q8_multi_row<2, false>(q, x, qs, scales, y, residual, N, K);
    }
    return use_slm
        ? launch_gemv_q8_multi_row<1, true>(q, x, qs, scales, y, residual, N, K)
        : launch_gemv_q8_multi_row<1, false>(q, x, qs, scales, y, residual, N, K);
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
    switch (M) {
        case 2: return dispatch_gemv_q8_small_m_batch<2>(q, X, qs, scales, Y, residual, N, K);
        case 3: return dispatch_gemv_q8_small_m_batch<3>(q, X, qs, scales, Y, residual, N, K);
        case 4: return dispatch_gemv_q8_small_m_batch<4>(q, X, qs, scales, Y, residual, N, K);
        case 5: return dispatch_gemv_q8_small_m_batch<5>(q, X, qs, scales, Y, residual, N, K);
        case 6: return dispatch_gemv_q8_small_m_batch<6>(q, X, qs, scales, Y, residual, N, K);
        case 7: return dispatch_gemv_q8_small_m_batch<7>(q, X, qs, scales, Y, residual, N, K);
        case 8: return dispatch_gemv_q8_small_m_batch<8>(q, X, qs, scales, Y, residual, N, K);
        default:
            throw std::invalid_argument("gemv_q8_arc_small_m_f32 supports 2 <= M <= 8.");
    }
}

sycl::event gate_up_swiglu_q8_arc_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W_gate,
    const TensorView& W_up,
    float* out,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    if (M == 0 || N == 0 || K == 0) return sycl::event{};
    if (!is_q8_dtype(W_gate.dtype) || !is_q8_dtype(W_up.dtype) || (K % 32) != 0 || M > 8) {
        throw std::invalid_argument("gate_up_swiglu_q8_arc_f32 requires Q8_ARC_G32, K%32==0, 1<=M<=8.");
    }
    const std::int8_t* g_qs = W_gate.q8_qs();
    const sycl::half* g_sc = W_gate.q8_scales();
    const std::int8_t* u_qs = W_up.q8_qs();
    const sycl::half* u_sc = W_up.q8_scales();
    switch (M) {
        case 1: return dispatch_gate_up_swiglu_q8_batch<1>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 2: return dispatch_gate_up_swiglu_q8_batch<2>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 3: return dispatch_gate_up_swiglu_q8_batch<3>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 4: return dispatch_gate_up_swiglu_q8_batch<4>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 5: return dispatch_gate_up_swiglu_q8_batch<5>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 6: return dispatch_gate_up_swiglu_q8_batch<6>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 7: return dispatch_gate_up_swiglu_q8_batch<7>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        case 8: return dispatch_gate_up_swiglu_q8_batch<8>(q, X, g_qs, g_sc, u_qs, u_sc, out, N, K);
        default:
            throw std::invalid_argument("gate_up_swiglu_q8_arc_f32 supports 1 <= M <= 8.");
    }
}

}  // namespace iearc::kernels
