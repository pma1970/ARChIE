#include "kernels/qwen4_sycl.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace iearc::kernels {

sycl::event hc_init_streams_f32(
    sycl::queue& q,
    const float* x,
    float* res_hc,
    std::size_t M,
    std::size_t hc,
    std::size_t H) {
    if (M == 0 || hc == 0 || H == 0) return sycl::event{};
    const std::size_t total = M * hc * H;
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const std::size_t d = idx % H;
                const std::size_t m = idx / (hc * H);
                res_hc[idx] = x[m * H + d];
            });
    });
}

sycl::event hc_grouped_rmsnorm_f32(
    sycl::queue& q,
    const float* res_hc,
    const float* w_norm,
    float* xn,
    std::size_t M,
    std::size_t hc,
    std::size_t H,
    float eps) {
    if (M == 0 || hc == 0 || H == 0) return sycl::event{};
    constexpr std::size_t kWg = 256;
    const std::size_t n_groups = M * hc;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ms = item.get_group_linear_id();
                const std::size_t s = ms % hc;
                const std::size_t lid = item.get_local_linear_id();

                const float* src = res_hc + ms * H;
                const float* w = w_norm + s * H;
                float* dst = xn + ms * H;

                float sum_sq = 0.0f;
                if ((H & 3u) == 0u) {
                    const std::size_t h4 = H >> 2;
                    const auto* s4 = reinterpret_cast<const sycl::float4*>(src);
                    for (std::size_t i = lid; i < h4; i += kWg) {
                        const sycl::float4 v = s4[i];
                        sum_sq += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                    }
                } else {
                    for (std::size_t i = lid; i < H; i += kWg) {
                        const float v = src[i];
                        sum_sq = sycl::fma(v, v, sum_sq);
                    }
                }

                const float mean_sq =
                    sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>()) /
                    static_cast<float>(H);
                const float inv_rms = sycl::rsqrt(mean_sq + eps);

                if ((H & 3u) == 0u) {
                    const std::size_t h4 = H >> 2;
                    const auto* s4 = reinterpret_cast<const sycl::float4*>(src);
                    const auto* w4 = reinterpret_cast<const sycl::float4*>(w);
                    auto* d4 = reinterpret_cast<sycl::float4*>(dst);
                    const sycl::float4 ir(inv_rms);
                    for (std::size_t i = lid; i < h4; i += kWg) {
                        d4[i] = s4[i] * ir * w4[i];
                    }
                } else {
                    for (std::size_t i = lid; i < H; i += kWg) {
                        dst[i] = src[i] * inv_rms * w[i];
                    }
                }
            });
    });
}

sycl::event hc_split_scale_silu_f32(
    sycl::queue& q,
    const float* lo_inject,
    float* lo_out,
    float* inject_out,
    std::size_t M,
    std::size_t low_rank,
    std::size_t hc) {
    if (M == 0 || low_rank == 0) return sycl::event{};
    const std::size_t in_stride = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
    const std::size_t total = M * in_stride;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const std::size_t m = idx / in_stride;
                const std::size_t c = idx % in_stride;
                const float v = lo_inject[idx] * inv_hc;
                if (c < low_rank) {
                    lo_out[m * low_rank + c] = v / (1.0f + sycl::exp(-v));
                } else if (inject_out != nullptr) {
                    inject_out[m * hc + (c - low_rank)] = v;
                }
            });
    });
}

sycl::event hc_pre_gate_mean_f32(
    sycl::queue& q,
    const float* xn,
    const float* gate,
    float* mixed,
    std::size_t M,
    std::size_t hc,
    std::size_t H) {
    if (M == 0 || hc == 0 || H == 0) return sycl::event{};
    const std::size_t total = M * H;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const std::size_t m = idx / H;
                const std::size_t d = idx % H;
                const std::size_t base = m * hc * H + d;
                float acc = 0.0f;
                for (std::size_t s = 0; s < hc; ++s) {
                    const std::size_t off = base + s * H;
                    const float g = 1.0f / (1.0f + sycl::exp(-gate[off]));
                    acc = sycl::fma(xn[off], g, acc);
                }
                mixed[idx] = acc * inv_hc;
            });
    });
}

namespace {

inline float dot_q8_u32_f4_hc(std::uint32_t packed, sycl::float4 xv) {
    const float w0 = static_cast<float>(static_cast<std::int8_t>( packed        & 0xFFu));
    const float w1 = static_cast<float>(static_cast<std::int8_t>((packed >>  8) & 0xFFu));
    const float w2 = static_cast<float>(static_cast<std::int8_t>((packed >> 16) & 0xFFu));
    const float w3 = static_cast<float>(static_cast<std::int8_t>((packed >> 24) & 0xFFu));
    return sycl::fma(w0, xv.x(), sycl::fma(w1, xv.y(), sycl::fma(w2, xv.z(), w3 * xv.w())));
}

inline float dot_q4_u32_f4_hc(std::uint32_t packed, sycl::float4 x_lo, sycl::float4 x_hi) {
    const float xs = (x_lo.x() + x_lo.y() + x_lo.z() + x_lo.w()) +
                     (x_hi.x() + x_hi.y() + x_hi.z() + x_hi.w());
    const float s0 = sycl::fma(static_cast<float>( packed        & 0xFu), x_lo.x(),
                               static_cast<float>((packed >>  4) & 0xFu) * x_hi.x());
    const float s1 = sycl::fma(static_cast<float>((packed >>  8) & 0xFu), x_lo.y(),
                               static_cast<float>((packed >> 12) & 0xFu) * x_hi.y());
    const float s2 = sycl::fma(static_cast<float>((packed >> 16) & 0xFu), x_lo.z(),
                               static_cast<float>((packed >> 20) & 0xFu) * x_hi.z());
    const float s3 = sycl::fma(static_cast<float>((packed >> 24) & 0xFu), x_lo.w(),
                               static_cast<float>((packed >> 28) & 0xFu) * x_hi.w());
    return sycl::fma(-8.0f, xs, (s0 + s1) + (s2 + s3));
}

}  // namespace

sycl::event hc_down_split_silu_m1_f32(
    sycl::queue& q,
    const float* xn,
    const TensorView& W_down,
    float* lo_out,
    float* inject_out,
    std::size_t low_rank,
    std::size_t hc,
    std::size_t hc_dim) {
    const std::size_t N = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
    const std::size_t K = hc_dim;
    if (N == 0 || K == 0) return sycl::event{};
    const float inv_hc = 1.0f / static_cast<float>(hc);
    constexpr std::size_t kWgSize = 256;  // 16 SIMD16 SGs cooperatively compute 1 output row -> N=260 WGs!

    if (is_q8_dtype(W_down.dtype)) {
        const std::int8_t* qs = W_down.q8_qs();
        const sycl::half* scales = W_down.q8_scales();
        const std::size_t n_groups = K >> 5;
        const std::size_t chunks64 = K >> 6;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(N * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t row = item.get_group_linear_id();
                    const std::size_t lid = item.get_local_linear_id();
                    const auto sg = item.get_sub_group();
                    const std::size_t sg_local = sg.get_group_linear_id();
                    const std::size_t lane = sg.get_local_linear_id();
                    const std::size_t g_local = lane >> 3;

                    const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * K);
                    const sycl::half* row_sc = scales + row * n_groups;

                    float acc = 0.0f;
                    for (std::size_t c = sg_local; c < chunks64; c += 16) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xn + c * 64 + lane * 4);
                        const std::uint32_t p = row_u32[c * 16 + lane];
                        const float sc = static_cast<float>(row_sc[c * 2 + g_local]);
                        acc = sycl::fma(dot_q8_u32_f4_hc(p, xv), sc, acc);
                    }
                    const float total = sycl::reduce_over_group(item.get_group(), acc, sycl::plus<float>());
                    if (lid == 0) {
                        const float v = total * inv_hc;
                        if (row < low_rank) {
                            lo_out[row] = v / (1.0f + sycl::exp(-v));
                        } else if (inject_out != nullptr) {
                            inject_out[row - low_rank] = v;
                        }
                    }
                });
        });
    }

    if (is_q4_dtype(W_down.dtype)) {
        const std::uint8_t* qs = W_down.q4_qs();
        const sycl::half* scales = W_down.q4_scales();
        const std::uint32_t gs = dtype_group_size(W_down.dtype);
        const std::size_t row_qs_bytes = K >> 1;
        const std::size_t row_scales = K / gs;
        const std::size_t chunks128 = K >> 7;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(N * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t row = item.get_group_linear_id();
                    const std::size_t lid = item.get_local_linear_id();
                    const auto sg = item.get_sub_group();
                    const std::size_t sg_local = sg.get_group_linear_id();
                    const std::size_t lane = sg.get_local_linear_id();
                    const std::size_t sb_local = lane >> 2;
                    const std::size_t j0 = (lane & 3u) << 2;

                    const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                    const sycl::half* row_sc = scales + row * row_scales;

                    float acc = 0.0f;
                    for (std::size_t c = sg_local; c < chunks128; c += 16) {
                        const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                        const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(xn + x_off);
                        const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(xn + x_off + 16);
                        const std::uint32_t p = row_u32[c * 16 + lane];
                        const float sc = (gs == 32u)
                            ? static_cast<float>(row_sc[c * 4 + sb_local])
                            : static_cast<float>(row_sc[c]);
                        acc = sycl::fma(dot_q4_u32_f4_hc(p, x_lo, x_hi), sc, acc);
                    }
                    const float total = sycl::reduce_over_group(item.get_group(), acc, sycl::plus<float>());
                    if (lid == 0) {
                        const float v = total * inv_hc;
                        if (row < low_rank) {
                            lo_out[row] = v / (1.0f + sycl::exp(-v));
                        } else if (inject_out != nullptr) {
                            inject_out[row - low_rank] = v;
                        }
                    }
                });
        });
    }

    throw std::invalid_argument("hc_down_split_silu_m1_f32 requires Q8_ARC or Q4_ARC weights.");
}

sycl::event hc_up_pre_gate_mean_m1_f32(
    sycl::queue& q,
    const float* lo,
    const TensorView& W_up,
    const float* xn,
    float* mixed,
    std::size_t hc,
    std::size_t H,
    std::size_t low_rank) {
    if (hc == 0 || H == 0 || low_rank == 0) return sycl::event{};
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;  // 256
    const std::size_t n_wgs = (H + kSgsPerWg - 1) / kSgsPerWg;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if (is_q8_dtype(W_up.dtype)) {
        const std::int8_t* qs = W_up.q8_qs();
        const sycl::half* scales = W_up.q8_scales();
        const std::size_t n_groups = low_rank >> 5;
        const std::size_t chunks64 = low_rank >> 6;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> lo_slm(sycl::range<1>(low_rank), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t lid = item.get_local_linear_id();
                    for (std::size_t i = lid; i < low_rank; i += kWgSize) {
                        lo_slm[i] = lo[i];
                    }
                    sycl::group_barrier(item.get_group());

                    const auto sg = item.get_sub_group();
                    const std::size_t d = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                    if (d >= H) return;
                    const std::size_t lane = sg.get_local_linear_id();
                    const std::size_t g_local = lane >> 3;
                    const float* lo_ptr = lo_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                    float stream_sum = 0.0f;
                    for (std::size_t s = 0; s < hc; ++s) {
                        const std::size_t row = s * H + d;
                        const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * low_rank);
                        const sycl::half* row_sc = scales + row * n_groups;
                        float acc = 0.0f;
                        for (std::size_t c = 0; c < chunks64; ++c) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(lo_ptr + c * 64 + lane * 4);
                            const std::uint32_t p = row_u32[c * 16 + lane];
                            const float sc = static_cast<float>(row_sc[c * 2 + g_local]);
                            acc = sycl::fma(dot_q8_u32_f4_hc(p, xv), sc, acc);
                        }
                        const float gate_val = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) {
                            const float g = 1.0f / (1.0f + sycl::exp(-gate_val));
                            stream_sum = sycl::fma(xn[row], g, stream_sum);
                        }
                    }
                    if (lane == 0) {
                        mixed[d] = stream_sum * inv_hc;
                    }
                });
        });
    }

    if (is_q4_dtype(W_up.dtype)) {
        const std::uint8_t* qs = W_up.q4_qs();
        const sycl::half* scales = W_up.q4_scales();
        const std::uint32_t gs = dtype_group_size(W_up.dtype);
        const std::size_t row_qs_bytes = low_rank >> 1;
        const std::size_t row_scales = low_rank / gs;
        const std::size_t chunks128 = low_rank >> 7;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> lo_slm(sycl::range<1>(low_rank), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_wgs * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t lid = item.get_local_linear_id();
                    for (std::size_t i = lid; i < low_rank; i += kWgSize) {
                        lo_slm[i] = lo[i];
                    }
                    sycl::group_barrier(item.get_group());

                    const auto sg = item.get_sub_group();
                    const std::size_t d = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                    if (d >= H) return;
                    const std::size_t lane = sg.get_local_linear_id();
                    const std::size_t sb_local = lane >> 2;
                    const std::size_t j0 = (lane & 3u) << 2;
                    const float* lo_ptr = lo_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                    float stream_sum = 0.0f;
                    for (std::size_t s = 0; s < hc; ++s) {
                        const std::size_t row = s * H + d;
                        const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(qs + row * row_qs_bytes);
                        const sycl::half* row_sc = scales + row * row_scales;
                        float acc = 0.0f;
                        for (std::size_t c = 0; c < chunks128; ++c) {
                            const std::size_t x_off = c * 128 + sb_local * 32 + j0;
                            const sycl::float4 x_lo = *reinterpret_cast<const sycl::float4*>(lo_ptr + x_off);
                            const sycl::float4 x_hi = *reinterpret_cast<const sycl::float4*>(lo_ptr + x_off + 16);
                            const std::uint32_t p = row_u32[c * 16 + lane];
                            const float sc = (gs == 32u)
                                ? static_cast<float>(row_sc[c * 4 + sb_local])
                                : static_cast<float>(row_sc[c]);
                            acc = sycl::fma(dot_q4_u32_f4_hc(p, x_lo, x_hi), sc, acc);
                        }
                        const float gate_val = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) {
                            const float g = 1.0f / (1.0f + sycl::exp(-gate_val));
                            stream_sum = sycl::fma(xn[row], g, stream_sum);
                        }
                    }
                    if (lane == 0) {
                        mixed[d] = stream_sum * inv_hc;
                    }
                });
        });
    }

    throw std::invalid_argument("hc_up_pre_gate_mean_m1_f32 requires Q8_ARC or Q4_ARC weights.");
}

sycl::event hc_post_combine_f32(
    sycl::queue& q,
    float* res_hc,
    const float* block_out,
    const float* inject,
    std::size_t M,
    std::size_t hc,
    std::size_t H) {
    if (M == 0 || hc == 0 || H == 0) return sycl::event{};
    const std::size_t total = M * hc * H;
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const std::size_t d = idx % H;
                const std::size_t ms = idx / H;
                const std::size_t m = ms / hc;
                const float w = 2.0f / (1.0f + sycl::exp(-inject[ms]));
                res_hc[idx] = sycl::fma(w, block_out[m * H + d], res_hc[idx]);
            });
    });
}

sycl::event split_rows_2_f32(
    sycl::queue& q,
    const float* src,
    float* dst_a,
    float* dst_b,
    std::size_t M,
    std::size_t dim_a,
    std::size_t dim_b) {
    if (M == 0 || (dim_a + dim_b) == 0) return sycl::event{};
    const std::size_t stride = dim_a + dim_b;
    const std::size_t total = M * stride;
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const std::size_t m = idx / stride;
                const std::size_t c = idx % stride;
                const float v = src[idx];
                if (c < dim_a) {
                    dst_a[m * dim_a + c] = v;
                } else {
                    dst_b[m * dim_b + (c - dim_a)] = v;
                }
            });
    });
}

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
    float eps) {
    if (M == 0 || hc == 0 || H == 0) return sycl::event{};
    constexpr std::size_t kWg = 256;
    const std::size_t n_groups = M * hc;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_groups * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ms = item.get_group_linear_id();
                const std::size_t m = ms / hc;
                const std::size_t s = ms % hc;
                const std::size_t lid = item.get_local_linear_id();

                const float* k_ptr = key + ms * H;
                const float* q_ptr = res_hc + ms * H;
                const float* v_ptr = value + m * H;
                const float* nk = norm_key + s * H;
                const float* nq = norm_query + s * H;
                const float* nc = norm_conv + s * H;
                float* g_dst = out_gated + ms * H;
                float* n_dst = out_normed + ms * H;

                // Pass 1: RMS of key[m,s] and query[m,s]
                float k_sq = 0.0f;
                float q_sq = 0.0f;
                for (std::size_t i = lid; i < H; i += kWg) {
                    const float kv = k_ptr[i];
                    const float qv = q_ptr[i];
                    k_sq = sycl::fma(kv, kv, k_sq);
                    q_sq = sycl::fma(qv, qv, q_sq);
                }
                const float k_inv_rms = sycl::rsqrt(
                    sycl::reduce_over_group(item.get_group(), k_sq, sycl::plus<float>()) /
                    static_cast<float>(H) + eps);
                const float q_inv_rms = sycl::rsqrt(
                    sycl::reduce_over_group(item.get_group(), q_sq, sycl::plus<float>()) /
                    static_cast<float>(H) + eps);

                // Pass 2: Dot product of normed key and normed query
                float dot_part = 0.0f;
                for (std::size_t i = lid; i < H; i += kWg) {
                    const float kn = k_ptr[i] * k_inv_rms * nk[i];
                    const float qn = q_ptr[i] * q_inv_rms * nq[i];
                    dot_part = sycl::fma(kn, qn, dot_part);
                }
                const float s_val =
                    sycl::reduce_over_group(item.get_group(), dot_part, sycl::plus<float>()) * inv_sqrt_h;

                // Signed square-root gate: sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
                const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s_val), 1e-6f));
                const float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
                const float gate = 1.0f / (1.0f + sycl::exp(-(sgn * mag)));

                // Pass 3: gated = value * gate, plus RMS of gated for conv norm
                float g_sq = 0.0f;
                for (std::size_t i = lid; i < H; i += kWg) {
                    const float gv = v_ptr[i] * gate;
                    g_dst[i] = gv;
                    g_sq = sycl::fma(gv, gv, g_sq);
                }
                const float g_inv_rms = sycl::rsqrt(
                    sycl::reduce_over_group(item.get_group(), g_sq, sycl::plus<float>()) /
                    static_cast<float>(H) + eps);

                for (std::size_t i = lid; i < H; i += kWg) {
                    n_dst[i] = g_dst[i] * g_inv_rms * nc[i];
                }
            });
    });
}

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
    float* conv_hist_ckpt) {
    if (M == 0 || channels == 0) return sycl::event{};
    const std::size_t hist = (kernel_size - 1) * dilation;
    if (kernel_size > 8 || hist > 32) {
        throw std::invalid_argument("ple_dilated_conv1d_silu_add_f32 supports kernel<=8, hist<=32.");
    }
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((channels + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t c = item.get_global_linear_id();
                if (c >= channels) return;

                float w[8];
                for (std::size_t k = 0; k < kernel_size; ++k) {
                    w[k] = conv_w[c * kernel_size + k];
                }

                // Ring/shift history of length `hist` in registers (only 9 floats for K=4, dil=3!)
                float st[32];
                for (std::size_t i = 0; i < hist; ++i) {
                    st[i] = conv_state[i * channels + c];
                }

                for (std::size_t t = 0; t < M; ++t) {
                    const float x_cur = in_normed[t * channels + c];
                    // out[t] = sum_{k=0..K-2} w[k] * st[k * dilation] + w[K-1] * x_cur
                    // (since st[hist-1] is t-1, st[hist - (K-1-k)*dil] = st[k*dil]!)
                    float acc = w[kernel_size - 1] * x_cur;
                    for (std::size_t k = 0; k + 1 < kernel_size; ++k) {
                        acc = sycl::fma(w[k], st[k * dilation], acc);
                    }
                    const float conv_silu = acc / (1.0f + sycl::exp(-acc));
                    const std::size_t off = t * channels + c;
                    res_hc[off] += in_gated[off] + conv_silu;

                    // Shift history left by 1 and push x_cur at st[hist - 1]
                    for (std::size_t i = 0; i + 1 < hist; ++i) {
                        st[i] = st[i + 1];
                    }
                    if (hist > 0) {
                        st[hist - 1] = x_cur;
                    }

                    if (conv_hist_ckpt != nullptr && t + 1 < M) {
                        float* ck = conv_hist_ckpt + t * hist * channels;
                        for (std::size_t i = 0; i < hist; ++i) {
                            ck[i * channels + c] = st[i];
                        }
                    }
                }

                for (std::size_t i = 0; i < hist; ++i) {
                    conv_state[i * channels + c] = st[i];
                }
            });
    });
}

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
    std::int64_t pos_delta) {
    if (M == 0 || idx_dim == 0 || kpool == 0) return sycl::event{};

    // Phase 1: store M raw indexer keys into FP16 k_raw_cache[start_pos .. start_pos + M - 1]
    const std::size_t total_raw = M * idx_dim;
    constexpr std::size_t kWgRaw = 256;
    const std::size_t grid_raw = ((total_raw + kWgRaw - 1) / kWgRaw) * kWgRaw;
    sycl::event ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid_raw), sycl::range<1>(kWgRaw)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total_raw) return;
                k_raw_cache[start_pos * idx_dim + idx] = sycl::half(k_raw[idx]);
            });
    });

    // Phase 2: mean-pool + RMSNorm + Partial NeoX RoPE for every newly completed block
    const std::size_t first_blk = start_pos / kpool;
    const std::size_t end_blk = (start_pos + M) / kpool;
    if (end_blk <= first_blk) {
        return ev;
    }

    const std::size_t n_new_blks = end_blk - first_blk;
    const std::size_t half_rope = rope_dim >> 1;
    const float inv_kpool = 1.0f / static_cast<float>(kpool);
    constexpr std::size_t kWgPool = 128;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(idx_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_new_blks * kWgPool), sycl::range<1>(kWgPool)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t blk = first_blk + item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();

                float sum_sq = 0.0f;
                for (std::size_t d = lid; d < idx_dim; d += kWgPool) {
                    float acc = 0.0f;
                    for (std::size_t j = 0; j < kpool; ++j) {
                        acc += static_cast<float>(k_raw_cache[(blk * kpool + j) * idx_dim + d]);
                    }
                    const float mean_v = acc * inv_kpool;
                    smem[d] = mean_v;
                    sum_sq += mean_v * mean_v;
                }

                const float total_sq =
                    sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(idx_dim) + rms_eps);
                for (std::size_t d = lid; d < idx_dim; d += kWgPool) {
                    smem[d] = smem[d] * inv_rms * (k_norm_w != nullptr ? k_norm_w[d] : 1.0f);
                }
                sycl::group_barrier(item.get_group());

                const float pos = static_cast<float>(static_cast<std::int64_t>(blk * kpool) + pos_delta);
                sycl::half* dst = k_pool_cache + blk * idx_dim;
                for (std::size_t i = lid; i < half_rope; i += kWgPool) {
                    const float inv_freq = sycl::pow(
                        freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                    const float angle = pos * inv_freq;
                    float c = 0.0f;
                    const float s = sycl::sincos(angle, &c);
                    const float x0 = smem[i];
                    const float x1 = smem[i + half_rope];
                    dst[i] = sycl::half(x0 * c - x1 * s);
                    dst[i + half_rope] = sycl::half(x0 * s + x1 * c);
                }
                for (std::size_t d = rope_dim + lid; d < idx_dim; d += kWgPool) {
                    dst[d] = sycl::half(smem[d]);
                }
            });
    });
}

sycl::event qsa_score_topk_f32(
    sycl::queue& q,
    const float* q_idx,
    const sycl::half* k_pool_cache,
    const std::int32_t* positions,
    float* scores_scratch,
    std::int32_t* sel_blocks_out,
    std::int32_t* sel_counts_out,
    std::size_t M,
    std::size_t idx_n_heads,
    std::size_t idx_dim,
    std::size_t kpool,
    std::size_t max_blocks,
    std::size_t n_top_blocks) {
    if (M == 0 || idx_n_heads == 0 || idx_dim == 0 || kpool == 0 || n_top_blocks == 0) {
        return sycl::event{};
    }
    if (idx_n_heads > 8 || (idx_dim % 32) != 0 || idx_dim > 256) {
        throw std::invalid_argument("qsa_score_topk_f32: unsupported idx_n_heads or idx_dim.");
    }

    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;  // 256
    const std::size_t pairs_per_lane = idx_dim / (kSgSize * 2);  // 4 for idx_dim=128
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(idx_dim));

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint32_t, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<std::uint32_t, 1> smem_meta(sycl::range<1>(4), h);  // [0]=chosen_bin, [1]=rem, [2]=w_gt, [3]=w_eq

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(M * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t tok = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();

                const std::size_t n_vis = (static_cast<std::size_t>(positions[tok]) + 1) / kpool;
                if (n_vis <= n_top_blocks) {
                    if (lid == 0) sel_counts_out[tok] = 0;
                    return;
                }

                // Phase 1: Score all n_vis blocks in parallel across 16 SIMD16 sub-groups
                float q_reg[8][16];  // up to 8 heads x 16 floats/lane (idx_dim <= 256)
                const float* q_tok = q_idx + tok * idx_n_heads * idx_dim;
                for (std::size_t hd = 0; hd < idx_n_heads; ++hd) {
                    const float* qh = q_tok + hd * idx_dim;
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        q_reg[hd][p * 2] = qh[d];
                        q_reg[hd][p * 2 + 1] = qh[d + 1];
                    }
                }

                float* scores_row = scores_scratch + tok * max_blocks;
                for (std::size_t b = sg_id; b < n_vis; b += kSgsPerWg) {
                    const auto* kp_h2 = reinterpret_cast<const sycl::half2*>(k_pool_cache + b * idx_dim);
                    float k_reg[16];
                    for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                        const sycl::half2 kv = kp_h2[p * kSgSize + lane];
                        k_reg[p * 2] = static_cast<float>(kv.x());
                        k_reg[p * 2 + 1] = static_cast<float>(kv.y());
                    }

                    float total_s = 0.0f;
                    for (std::size_t hd = 0; hd < idx_n_heads; ++hd) {
                        float dot_p = 0.0f;
                        for (std::size_t p = 0; p < pairs_per_lane; ++p) {
                            dot_p = sycl::fma(q_reg[hd][p * 2], k_reg[p * 2], dot_p);
                            dot_p = sycl::fma(q_reg[hd][p * 2 + 1], k_reg[p * 2 + 1], dot_p);
                        }
                        const float dot_all = sycl::reduce_over_group(sg, dot_p, sycl::plus<float>());
                        total_s += sycl::fmax(0.0f, dot_all);
                    }
                    if (lane == 0) {
                        scores_row[b] = total_s * inv_sqrt_dim;
                    }
                }
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
                sycl::group_barrier(item.get_group());

                // Phase 2: Exact 4-pass 8-bit SLM radix-select on non-negative IEEE-754 scores (zero-UB masks!)
                auto float_key = [](float v) -> std::uint32_t {
                    return (v > 0.0f) ? sycl::bit_cast<std::uint32_t>(v) : 0u;
                };

                constexpr std::uint32_t kPrefixMasks[4] = {
                    0x00000000u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u
                };
                std::uint32_t prefix = 0u;
                if (lid == 0) {
                    smem_meta[1] = static_cast<std::uint32_t>(n_top_blocks);
                }
                sycl::group_barrier(item.get_group());

                for (int pass = 0; pass < 4; ++pass) {
                    const unsigned shift = static_cast<unsigned>(24 - pass * 8);
                    const std::uint32_t pmask = kPrefixMasks[pass];
                    hist[lid] = 0u;
                    sycl::group_barrier(item.get_group());

                    for (std::size_t b = lid; b < n_vis; b += kWgSize) {
                        const std::uint32_t k = float_key(scores_row[b]);
                        if ((k & pmask) == prefix) {
                            const unsigned bin = (k >> shift) & 0xFFu;
                            sycl::atomic_ref<
                                std::uint32_t,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::work_group,
                                sycl::access::address_space::local_space>
                                bin_ref(hist[bin]);
                            bin_ref.fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (lid == 0) {
                        std::uint32_t rem = smem_meta[1];
                        std::uint32_t acc = 0u;
                        std::uint32_t chosen = 0u;
                        for (int bin = 255; bin >= 0; --bin) {
                            const std::uint32_t c = hist[static_cast<std::size_t>(bin)];
                            if (acc + c >= rem) {
                                chosen = static_cast<std::uint32_t>(bin);
                                rem -= acc;
                                break;
                            }
                            acc += c;
                        }
                        smem_meta[0] = chosen;
                        smem_meta[1] = rem;
                    }
                    sycl::group_barrier(item.get_group());
                    prefix |= (smem_meta[0] << shift);
                }

                // Phase 3: Emit exact n_top_blocks unique winning block indices
                const std::uint32_t thresh = prefix;
                const std::uint32_t eq_needed = smem_meta[1];
                const std::uint32_t n_gt = static_cast<std::uint32_t>(n_top_blocks) - eq_needed;
                if (lid == 0) {
                    smem_meta[2] = 0u;  // write_gt counter
                    smem_meta[3] = 0u;  // write_eq counter
                    sel_counts_out[tok] = static_cast<std::int32_t>(n_top_blocks);
                }
                sycl::group_barrier(item.get_group());

                std::int32_t* out_row = sel_blocks_out + tok * n_top_blocks;
                for (std::size_t b = lid; b < n_vis; b += kWgSize) {
                    const std::uint32_t k = float_key(scores_row[b]);
                    if (k > thresh) {
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
                            w_gt(smem_meta[2]);
                        const std::uint32_t slot = w_gt.fetch_add(1u);
                        if (slot < n_gt) {
                            out_row[slot] = static_cast<std::int32_t>(b);
                        }
                    } else if (k == thresh) {
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
                            w_eq(smem_meta[3]);
                        const std::uint32_t slot = w_eq.fetch_add(1u);
                        if (slot < eq_needed) {
                            out_row[n_gt + slot] = static_cast<std::int32_t>(b);
                        }
                    }
                }
            });
    });
}

}  // namespace iearc::kernels
