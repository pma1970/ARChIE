#include "kernels/mla_sycl.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace iearc::kernels {

namespace {

constexpr std::size_t kSgSize = 16;
constexpr std::size_t kSgsPerWg = 16;
constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;  // 256
constexpr std::size_t kMaxMlaKDim = 640;              // covers 576 (512 + 64)
constexpr std::size_t kMaxMlaKPairs = kMaxMlaKDim / (kSgSize * 2);  // 20 half2 pairs/lane
constexpr std::size_t kMlaTileKv = 8;                 // 8 FP16 KV tokens in SLM (9 KiB -> high occupancy!)
constexpr std::size_t kMlaMaxHeadsPerWg = 20;         // covers all 20 GLM-4.7-Flash heads in 1 WG (320 threads)
constexpr std::size_t kMlaMaxSplits = 64;

// Batched per-head matvec/matmul: out[m, h, r] = dot(W[h, r, :], x[m, h, :])
// Supports Q8_ARC_G32 (exact GGUF Q8_0 precision), F16, and F32!
// Input stride: x[m, h, k] at x + (m * n_heads + h) * x_head_stride + k
// Output stride: out[m, h, r] at out + (m * n_heads + h) * out_head_stride + r
sycl::event launch_batched_head_linear_f32(
    sycl::queue& q,
    const float* x,
    const TensorView& W,
    float* out,
    std::size_t M,
    std::size_t n_heads,
    std::size_t N,  // output rows per head
    std::size_t K,  // input cols per head
    std::size_t x_head_stride,
    std::size_t out_head_stride) {
    if (M == 0 || n_heads == 0 || N == 0 || K == 0) return sycl::event{};

    const std::size_t wgs_per_mh = (N + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t total_wgs = M * n_heads * wgs_per_mh;

    if (W.dtype == DType::Q8_ARC_G32) {
        if ((K & 31u) != 0u) {
            throw std::invalid_argument("launch_batched_head_linear_f32(Q8): K must be divisible by 32.");
        }
        const std::int8_t* qs = W.q8_qs();
        const sycl::half* sc = W.q8_scales();
        const std::size_t n_sb = K >> 5;
        const std::size_t head_qs_elems = N * K;
        const std::size_t head_sc_elems = N * n_sb;

        // Fast vectorized char4 + float4 coalesced path (64 bytes/load = full L1 cache line per sub-group!)
        if ((K & 63u) == 0u) {
            const std::size_t n_sb_pairs = n_sb >> 1;
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);
                h.parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const std::size_t wg_id = item.get_group_linear_id();
                        const std::size_t mh = wg_id / wgs_per_mh;
                        const std::size_t wg_r = wg_id % wgs_per_mh;
                        const std::size_t head = mh % n_heads;
                        const std::size_t lid = item.get_local_linear_id();

                        const float* x_src = x + mh * x_head_stride;
                        for (std::size_t i = lid; i < K; i += kWgSize) {
                            x_slm[i] = x_src[i];
                        }
                        sycl::group_barrier(item.get_group());

                        const auto sg = item.get_sub_group();
                        const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                        if (row >= N) return;
                        const std::size_t lane = sg.get_local_linear_id();
                        const std::size_t sb_off = lane >> 3;  // lanes 0..7 -> sb, lanes 8..15 -> sb+1

                        const auto* w_c4 = reinterpret_cast<const sycl::char4*>(
                            qs + head * head_qs_elems + row * K);
                        const sycl::half* s_row = sc + head * head_sc_elems + row * n_sb;
                        const auto* x_f4 = reinterpret_cast<const sycl::float4*>(&x_slm[0]);

                        float acc = 0.0f;
                        for (std::size_t p = 0; p < n_sb_pairs; ++p) {
                            const float sv = static_cast<float>(s_row[p * 2 + sb_off]);
                            const sycl::char4 w4 = w_c4[p * kSgSize + lane];
                            const sycl::float4 x4 = x_f4[p * kSgSize + lane];
                            float dot = static_cast<float>(w4.x()) * x4.x();
                            dot = sycl::fma(static_cast<float>(w4.y()), x4.y(), dot);
                            dot = sycl::fma(static_cast<float>(w4.z()), x4.z(), dot);
                            dot = sycl::fma(static_cast<float>(w4.w()), x4.w(), dot);
                            acc = sycl::fma(dot, sv, acc);
                        }
                        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                        if (lane == 0) {
                            out[mh * out_head_stride + row] = sum;
                        }
                    });
            });
        }

        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t wg_id = item.get_group_linear_id();
                    const std::size_t mh = wg_id / wgs_per_mh;
                    const std::size_t wg_r = wg_id % wgs_per_mh;
                    const std::size_t head = mh % n_heads;
                    const std::size_t lid = item.get_local_linear_id();

                    const float* x_src = x + mh * x_head_stride;
                    for (std::size_t i = lid; i < K; i += kWgSize) {
                        x_slm[i] = x_src[i];
                    }
                    sycl::group_barrier(item.get_group());

                    const auto sg = item.get_sub_group();
                    const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                    if (row >= N) return;
                    const std::size_t lane = sg.get_local_linear_id();

                    const std::int8_t* w_row = qs + head * head_qs_elems + row * K;
                    const sycl::half* s_row = sc + head * head_sc_elems + row * n_sb;

                    float acc = 0.0f;
                    for (std::size_t sb = 0; sb < n_sb; ++sb) {
                        const float sv = static_cast<float>(s_row[sb]);
                        const std::size_t base = sb * 32;
                        const float w0 = static_cast<float>(w_row[base + lane]);
                        const float w1 = static_cast<float>(w_row[base + 16 + lane]);
                        const float x0 = x_slm[base + lane];
                        const float x1 = x_slm[base + 16 + lane];
                        acc = sycl::fma(w0 * x0 + w1 * x1, sv, acc);
                    }
                    const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) {
                        out[mh * out_head_stride + row] = sum;
                    }
                });
        });
    }

    if (W.dtype == DType::F16) {
        const sycl::half* wp = W.ptr<sycl::half>();
        const std::size_t head_elems = N * K;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t wg_id = item.get_group_linear_id();
                    const std::size_t mh = wg_id / wgs_per_mh;
                    const std::size_t wg_r = wg_id % wgs_per_mh;
                    const std::size_t head = mh % n_heads;
                    const std::size_t lid = item.get_local_linear_id();
                    const float* x_src = x + mh * x_head_stride;
                    for (std::size_t i = lid; i < K; i += kWgSize) x_slm[i] = x_src[i];
                    sycl::group_barrier(item.get_group());

                    const auto sg = item.get_sub_group();
                    const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                    if (row >= N) return;
                    const std::size_t lane = sg.get_local_linear_id();
                    const sycl::half* w_row = wp + head * head_elems + row * K;
                    float acc = 0.0f;
                    for (std::size_t k = lane; k < K; k += kSgSize) {
                        acc = sycl::fma(static_cast<float>(w_row[k]), x_slm[k], acc);
                    }
                    const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) out[mh * out_head_stride + row] = sum;
                });
        });
    }

    if (W.dtype == DType::F32) {
        const float* wp = W.ptr<float>();
        const std::size_t head_elems = N * K;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t wg_id = item.get_group_linear_id();
                    const std::size_t mh = wg_id / wgs_per_mh;
                    const std::size_t wg_r = wg_id % wgs_per_mh;
                    const std::size_t head = mh % n_heads;
                    const std::size_t lid = item.get_local_linear_id();
                    const float* x_src = x + mh * x_head_stride;
                    for (std::size_t i = lid; i < K; i += kWgSize) x_slm[i] = x_src[i];
                    sycl::group_barrier(item.get_group());

                    const auto sg = item.get_sub_group();
                    const std::size_t row = wg_r * kSgsPerWg + sg.get_group_linear_id();
                    if (row >= N) return;
                    const std::size_t lane = sg.get_local_linear_id();
                    const float* w_row = wp + head * head_elems + row * K;
                    float acc = 0.0f;
                    for (std::size_t k = lane; k < K; k += kSgSize) {
                        acc = sycl::fma(w_row[k], x_slm[k], acc);
                    }
                    const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) out[mh * out_head_stride + row] = sum;
                });
        });
    }

    throw std::invalid_argument("launch_batched_head_linear_f32: unsupported weight dtype.");
}

// Compile-time specialized Cooperative Multi-Head SLM-Shared MLA kernel (ZERO GRF/alloca spill!).
// When KDim and VDim are compile-time multiples of 64 (e.g., GLM-4.7-Flash <576, 512> or <192, 128>),
// every array index is compile-time constant (#pragma unroll), so IGC keeps q_h4 and acc4 100% in GRF
// registers and issues 64-bit half4 SLM reads with zero private scratch memory traffic!
template <std::size_t KDim, std::size_t VDim, bool SplitKv>
sycl::event launch_mla_attn_specialized(
    sycl::queue& q,
    const float* Q,
    const sycl::half* KV_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t n_heads,
    float scale,
    float* p_out,
    float* p_m,
    float* p_l,
    std::size_t n_splits) {
    static_assert((KDim % 64) == 0 && (VDim % 64) == 0 && VDim <= KDim);
    constexpr std::size_t kKH4 = KDim / (kSgSize * 4);  // 9 for 576
    constexpr std::size_t kVH4 = VDim / (kSgSize * 4);  // 8 for 512
    constexpr std::size_t kRowH4 = KDim >> 2;           // 144 for 576

    const std::size_t heads_per_wg = std::min(n_heads, kMlaMaxHeadsPerWg);
    const std::size_t head_tiles = (n_heads + heads_per_wg - 1) / heads_per_wg;
    const std::size_t wg_size = heads_per_wg * kSgSize;
    const std::size_t total_wgs = SplitKv ? (head_tiles * n_splits) : (M * head_tiles);

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv_slm(sycl::range<1>(kMlaTileKv * KDim), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * wg_size), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                std::size_t tok = 0;
                std::size_t ht = 0;
                std::size_t split = 0;
                if constexpr (SplitKv) {
                    ht = wg_id / n_splits;
                    split = wg_id % n_splits;
                } else {
                    tok = wg_id / head_tiles;
                    ht = wg_id % head_tiles;
                }

                const std::size_t kv_len = static_cast<std::size_t>(positions[tok]) + 1;
                std::size_t pos_begin = 0;
                std::size_t pos_end = kv_len;
                if constexpr (SplitKv) {
                    const std::size_t chunk = (kv_len + n_splits - 1) / n_splits;
                    pos_begin = split * chunk;
                    pos_end = sycl::min(kv_len, pos_begin + chunk);
                }

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t head = ht * heads_per_wg + sg_id;
                const bool head_active = (head < n_heads);

                if constexpr (SplitKv) {
                    if (pos_begin >= pos_end) {
                        if (head_active) {
                            const std::size_t slot = head * n_splits + split;
                            if (lane == 0) {
                                p_m[slot] = -std::numeric_limits<float>::infinity();
                                p_l[slot] = 0.0f;
                            }
                            auto* dst4 = reinterpret_cast<sycl::float4*>(p_out + slot * VDim);
                            #pragma unroll
                            for (std::size_t p = 0; p < kVH4; ++p) {
                                dst4[p * kSgSize + lane] = sycl::float4(0.0f);
                            }
                        }
                        return;
                    }
                }

                sycl::half4 q_h4[kKH4];
                sycl::float4 acc4[kVH4];
                if (head_active) {
                    const auto* q_src4 = reinterpret_cast<const sycl::float4*>(
                        Q + (tok * n_heads + head) * KDim);
                    #pragma unroll
                    for (std::size_t p = 0; p < kKH4; ++p) {
                        const sycl::float4 qv = q_src4[p * kSgSize + lane];
                        q_h4[p] = sycl::half4(
                            sycl::half(qv.x()), sycl::half(qv.y()),
                            sycl::half(qv.z()), sycl::half(qv.w()));
                    }
                    #pragma unroll
                    for (std::size_t p = 0; p < kVH4; ++p) {
                        acc4[p] = sycl::float4(0.0f);
                    }
                }

                float m_sg = -std::numeric_limits<float>::infinity();
                float l_sg = 0.0f;

                for (std::size_t tile_pos = pos_begin; tile_pos < pos_end; tile_pos += kMlaTileKv) {
                    const std::size_t tile_len = sycl::min(kMlaTileKv, pos_end - tile_pos);
                    const std::size_t total_h4 = tile_len * kRowH4;
                    const auto* src_h4 = reinterpret_cast<const sycl::half4*>(KV_cache + tile_pos * KDim);
                    auto* dst_h4 = reinterpret_cast<sycl::half4*>(&kv_slm[0]);
                    for (std::size_t idx = lid; idx < total_h4; idx += wg_size) {
                        dst_h4[idx] = src_h4[idx];
                    }
                    sycl::group_barrier(item.get_group());

                    if (head_active) {
                        if (tile_len == kMlaTileKv) {
                            // Full-tile fast path: ALL indices compile-time constant -> 100% GRF registers!
                            float sc[kMlaTileKv];
                            float tile_max = m_sg;
                            #pragma unroll
                            for (std::size_t t = 0; t < kMlaTileKv; ++t) {
                                const auto* kv4 = reinterpret_cast<const sycl::half4*>(&kv_slm[t * KDim]);
                                float dot_part = 0.0f;
                                #pragma unroll
                                for (std::size_t p = 0; p < kKH4; ++p) {
                                    const sycl::half4 kv = kv4[p * kSgSize + lane];
                                    const sycl::half4 qv = q_h4[p];
                                    dot_part = sycl::fma(static_cast<float>(qv.x()), static_cast<float>(kv.x()), dot_part);
                                    dot_part = sycl::fma(static_cast<float>(qv.y()), static_cast<float>(kv.y()), dot_part);
                                    dot_part = sycl::fma(static_cast<float>(qv.z()), static_cast<float>(kv.z()), dot_part);
                                    dot_part = sycl::fma(static_cast<float>(qv.w()), static_cast<float>(kv.w()), dot_part);
                                }
                                sc[t] = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;
                                tile_max = sycl::fmax(tile_max, sc[t]);
                            }

                            const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - tile_max) : 0.0f;
                            l_sg *= rescale;
                            m_sg = tile_max;
                            #pragma unroll
                            for (std::size_t p = 0; p < kVH4; ++p) {
                                acc4[p] *= rescale;
                            }

                            #pragma unroll
                            for (std::size_t t = 0; t < kMlaTileKv; ++t) {
                                const float w = sycl::exp(sc[t] - m_sg);
                                l_sg += w;
                                const auto* kv4 = reinterpret_cast<const sycl::half4*>(&kv_slm[t * KDim]);
                                #pragma unroll
                                for (std::size_t p = 0; p < kVH4; ++p) {
                                    const sycl::half4 vv = kv4[p * kSgSize + lane];
                                    acc4[p].x() = sycl::fma(w, static_cast<float>(vv.x()), acc4[p].x());
                                    acc4[p].y() = sycl::fma(w, static_cast<float>(vv.y()), acc4[p].y());
                                    acc4[p].z() = sycl::fma(w, static_cast<float>(vv.z()), acc4[p].z());
                                    acc4[p].w() = sycl::fma(w, static_cast<float>(vv.w()), acc4[p].w());
                                }
                            }
                        } else {
                            // Tail (< kMlaTileKv tokens): online per-token update (no stack array needed!)
                            for (std::size_t t = 0; t < tile_len; ++t) {
                                const auto* kv4 = reinterpret_cast<const sycl::half4*>(&kv_slm[t * KDim]);
                                float dot_part = 0.0f;
                                #pragma unroll
                                for (std::size_t p = 0; p < kKH4; ++p) {
                                    const sycl::half4 kv = kv4[p * kSgSize + lane];
                                    const sycl::half4 qv = q_h4[p];
                                    dot_part = sycl::fma(static_cast<float>(qv.x()), static_cast<float>(kv.x()), dot_part);
                                    dot_part = sycl::fma(static_cast<float>(qv.y()), static_cast<float>(kv.y()), dot_part);
                                    dot_part = sycl::fma(static_cast<float>(qv.z()), static_cast<float>(kv.z()), dot_part);
                                    dot_part = sycl::fma(static_cast<float>(qv.w()), static_cast<float>(kv.w()), dot_part);
                                }
                                const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;
                                const float new_m = sycl::fmax(m_sg, score);
                                const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - new_m) : 0.0f;
                                const float w = sycl::exp(score - new_m);
                                l_sg = l_sg * rescale + w;
                                m_sg = new_m;
                                #pragma unroll
                                for (std::size_t p = 0; p < kVH4; ++p) {
                                    const sycl::half4 vv = kv4[p * kSgSize + lane];
                                    acc4[p].x() = sycl::fma(w, static_cast<float>(vv.x()), acc4[p].x() * rescale);
                                    acc4[p].y() = sycl::fma(w, static_cast<float>(vv.y()), acc4[p].y() * rescale);
                                    acc4[p].z() = sycl::fma(w, static_cast<float>(vv.z()), acc4[p].z() * rescale);
                                    acc4[p].w() = sycl::fma(w, static_cast<float>(vv.w()), acc4[p].w() * rescale);
                                }
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (head_active) {
                    if constexpr (SplitKv) {
                        const std::size_t slot = head * n_splits + split;
                        if (lane == 0) {
                            p_m[slot] = m_sg;
                            p_l[slot] = l_sg;
                        }
                        auto* dst4 = reinterpret_cast<sycl::float4*>(p_out + slot * VDim);
                        #pragma unroll
                        for (std::size_t p = 0; p < kVH4; ++p) {
                            dst4[p * kSgSize + lane] = acc4[p];
                        }
                    } else {
                        const float inv_l = (l_sg > 0.0f) ? (1.0f / l_sg) : 0.0f;
                        auto* dst4 = reinterpret_cast<sycl::float4*>(
                            out + (tok * n_heads + head) * VDim);
                        #pragma unroll
                        for (std::size_t p = 0; p < kVH4; ++p) {
                            dst4[p * kSgSize + lane] = acc4[p] * inv_l;
                        }
                    }
                }
            });
    });
}

// Cooperative Multi-Head SLM-Shared MLA Attention (Single-Stage: Prefill M >= 1 or short M = 1 decode).
sycl::event launch_mla_attn_single_stage(
    sycl::queue& q,
    const float* Q,
    const sycl::half* KV_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t n_heads,
    std::size_t k_dim,
    std::size_t v_dim,
    float scale) {
    if (k_dim == 576 && v_dim == 512) {
        return launch_mla_attn_specialized<576, 512, false>(
            q, Q, KV_cache, out, positions, M, n_heads, scale, nullptr, nullptr, nullptr, 1);
    }
    if (k_dim == 192 && v_dim == 128) {
        return launch_mla_attn_specialized<192, 128, false>(
            q, Q, KV_cache, out, positions, M, n_heads, scale, nullptr, nullptr, nullptr, 1);
    }
    const std::size_t heads_per_wg = std::min(n_heads, kMlaMaxHeadsPerWg);
    const std::size_t head_tiles = (n_heads + heads_per_wg - 1) / heads_per_wg;
    const std::size_t wg_size = heads_per_wg * kSgSize;
    const std::size_t total_wgs = M * head_tiles;
    const std::size_t k_pairs = k_dim / (kSgSize * 2);
    const std::size_t v_pairs = v_dim / (kSgSize * 2);
    const std::size_t k_h4 = k_dim >> 2;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv_slm(sycl::range<1>(kMlaTileKv * k_dim), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * wg_size), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tok = wg_id / head_tiles;
                const std::size_t ht = wg_id % head_tiles;
                const std::size_t kv_len = static_cast<std::size_t>(positions[tok]) + 1;

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t head = ht * heads_per_wg + sg_id;
                const bool head_active = (head < n_heads);

                sycl::half2 q_h2[kMaxMlaKPairs];
                float acc_reg[kMaxMlaKPairs * 2];
                if (head_active) {
                    const float* q_ptr = Q + (tok * n_heads + head) * k_dim;
                    for (std::size_t p = 0; p < k_pairs; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        q_h2[p] = sycl::half2(sycl::half(q_ptr[d]), sycl::half(q_ptr[d + 1]));
                    }
                    for (std::size_t p = 0; p < v_pairs; ++p) {
                        acc_reg[p * 2] = 0.0f;
                        acc_reg[p * 2 + 1] = 0.0f;
                    }
                }

                float m_sg = -std::numeric_limits<float>::infinity();
                float l_sg = 0.0f;

                for (std::size_t tile_pos = 0; tile_pos < kv_len; tile_pos += kMlaTileKv) {
                    const std::size_t tile_len = sycl::min(kMlaTileKv, kv_len - tile_pos);
                    const std::size_t total_h4 = tile_len * k_h4;
                    const auto* src_h4 = reinterpret_cast<const sycl::half4*>(KV_cache + tile_pos * k_dim);
                    auto* dst_h4 = reinterpret_cast<sycl::half4*>(&kv_slm[0]);
                    for (std::size_t idx = lid; idx < total_h4; idx += wg_size) {
                        dst_h4[idx] = src_h4[idx];
                    }
                    sycl::group_barrier(item.get_group());

                    if (head_active) {
                        float scores[kMlaTileKv];
                        float tile_max = m_sg;
                        for (std::size_t t = 0; t < tile_len; ++t) {
                            const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(&kv_slm[t * k_dim]);
                            float dot_part = 0.0f;
                            for (std::size_t p = 0; p < k_pairs; ++p) {
                                const sycl::half2 kv = kv_h2[p * kSgSize + lane];
                                const sycl::half2 qv = q_h2[p];
                                dot_part = sycl::fma(static_cast<float>(qv.x()), static_cast<float>(kv.x()), dot_part);
                                dot_part = sycl::fma(static_cast<float>(qv.y()), static_cast<float>(kv.y()), dot_part);
                            }
                            const float sc = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;
                            scores[t] = sc;
                            tile_max = sycl::fmax(tile_max, sc);
                        }

                        const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - tile_max) : 0.0f;
                        l_sg *= rescale;
                        m_sg = tile_max;
                        for (std::size_t p = 0; p < v_pairs; ++p) {
                            acc_reg[p * 2] *= rescale;
                            acc_reg[p * 2 + 1] *= rescale;
                        }
                        for (std::size_t t = 0; t < tile_len; ++t) {
                            const float w = sycl::exp(scores[t] - m_sg);
                            l_sg += w;
                            const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(&kv_slm[t * k_dim]);
                            for (std::size_t p = 0; p < v_pairs; ++p) {
                                const sycl::half2 vv = kv_h2[p * kSgSize + lane];
                                acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2]);
                                acc_reg[p * 2 + 1] = sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (head_active) {
                    const float inv_l = (l_sg > 0.0f) ? (1.0f / l_sg) : 0.0f;
                    float* dst = out + (tok * n_heads + head) * v_dim;
                    for (std::size_t p = 0; p < v_pairs; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        dst[d] = acc_reg[p * 2] * inv_l;
                        dst[d + 1] = acc_reg[p * 2 + 1] * inv_l;
                    }
                }
            });
    });
}

// Cooperative Multi-Head SLM-Shared Split-KV FlashDecoding for M = 1 decode.
// Each work-group covers 1 KV split for up to 20 heads simultaneously:
// - Reads each FP16 KV token from global memory ONCE across all 20 heads (20x bandwidth reduction!).
// - Stages 16 tokens in SLM (18 KiB), amortizing softmax rescaling 16x across the tile.
// - Scales splits up to 64 to saturate all 96 EUs on Intel Arc B390 at long contexts.
sycl::event launch_mla_attn_flash_decode(
    sycl::queue& q,
    const float* Q,
    const sycl::half* KV_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t n_heads,
    std::size_t k_dim,
    std::size_t v_dim,
    float scale,
    const FlashDecodeScratch& scratch,
    std::size_t kv_len_hint) {
    const std::size_t target_splits = std::max<std::size_t>(2, (kv_len_hint + 47) / 48);
    const std::size_t n_splits = std::min(scratch.max_splits, std::min(kMlaMaxSplits, target_splits));
    const std::size_t heads_per_wg = std::min(n_heads, kMlaMaxHeadsPerWg);
    const std::size_t head_tiles = (n_heads + heads_per_wg - 1) / heads_per_wg;
    const std::size_t wg_size = heads_per_wg * kSgSize;
    const std::size_t total_wgs = head_tiles * n_splits;
    const std::size_t k_pairs = k_dim / (kSgSize * 2);
    const std::size_t v_pairs = v_dim / (kSgSize * 2);
    const std::size_t k_h4 = k_dim >> 2;

    float* p_out = scratch.partial_out;
    float* p_m = scratch.partial_m;
    float* p_l = scratch.partial_l;

    // Stage 1: head_tiles * n_splits work-groups (1 WG per split for GLM-4.7-Flash's 20 heads!)
    if (k_dim == 576 && v_dim == 512) {
        launch_mla_attn_specialized<576, 512, true>(
            q, Q, KV_cache, out, positions, 1, n_heads, scale, p_out, p_m, p_l, n_splits);
    } else if (k_dim == 192 && v_dim == 128) {
        launch_mla_attn_specialized<192, 128, true>(
            q, Q, KV_cache, out, positions, 1, n_heads, scale, p_out, p_m, p_l, n_splits);
    } else {
        q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv_slm(sycl::range<1>(kMlaTileKv * k_dim), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * wg_size), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t ht = wg_id / n_splits;
                const std::size_t split = wg_id % n_splits;
                const std::size_t kv_len = static_cast<std::size_t>(positions[0]) + 1;
                const std::size_t chunk = (kv_len + n_splits - 1) / n_splits;
                const std::size_t pos_begin = split * chunk;
                const std::size_t pos_end = sycl::min(kv_len, pos_begin + chunk);

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t head = ht * heads_per_wg + sg_id;
                const bool head_active = (head < n_heads);

                if (pos_begin >= pos_end) {
                    if (head_active) {
                        const std::size_t slot = head * n_splits + split;
                        if (lane == 0) {
                            p_m[slot] = -std::numeric_limits<float>::infinity();
                            p_l[slot] = 0.0f;
                        }
                        float* dst = p_out + slot * v_dim;
                        for (std::size_t p = 0; p < v_pairs; ++p) {
                            const std::size_t d = (p * kSgSize + lane) * 2;
                            dst[d] = 0.0f;
                            dst[d + 1] = 0.0f;
                        }
                    }
                    return;
                }

                sycl::half2 q_h2[kMaxMlaKPairs];
                float acc_reg[kMaxMlaKPairs * 2];
                if (head_active) {
                    const float* q_ptr = Q + head * k_dim;
                    for (std::size_t p = 0; p < k_pairs; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        q_h2[p] = sycl::half2(sycl::half(q_ptr[d]), sycl::half(q_ptr[d + 1]));
                    }
                    for (std::size_t p = 0; p < v_pairs; ++p) {
                        acc_reg[p * 2] = 0.0f;
                        acc_reg[p * 2 + 1] = 0.0f;
                    }
                }

                float m_sg = -std::numeric_limits<float>::infinity();
                float l_sg = 0.0f;

                for (std::size_t tile_pos = pos_begin; tile_pos < pos_end; tile_pos += kMlaTileKv) {
                    const std::size_t tile_len = sycl::min(kMlaTileKv, pos_end - tile_pos);
                    const std::size_t total_h4 = tile_len * k_h4;
                    const auto* src_h4 = reinterpret_cast<const sycl::half4*>(KV_cache + tile_pos * k_dim);
                    auto* dst_h4 = reinterpret_cast<sycl::half4*>(&kv_slm[0]);
                    for (std::size_t idx = lid; idx < total_h4; idx += wg_size) {
                        dst_h4[idx] = src_h4[idx];
                    }
                    sycl::group_barrier(item.get_group());

                    if (head_active) {
                        float scores[kMlaTileKv];
                        float tile_max = m_sg;
                        for (std::size_t t = 0; t < tile_len; ++t) {
                            const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(&kv_slm[t * k_dim]);
                            float dot_part = 0.0f;
                            for (std::size_t p = 0; p < k_pairs; ++p) {
                                const sycl::half2 kv = kv_h2[p * kSgSize + lane];
                                const sycl::half2 qv = q_h2[p];
                                dot_part = sycl::fma(static_cast<float>(qv.x()), static_cast<float>(kv.x()), dot_part);
                                dot_part = sycl::fma(static_cast<float>(qv.y()), static_cast<float>(kv.y()), dot_part);
                            }
                            const float sc = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;
                            scores[t] = sc;
                            tile_max = sycl::fmax(tile_max, sc);
                        }

                        const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - tile_max) : 0.0f;
                        l_sg *= rescale;
                        m_sg = tile_max;
                        for (std::size_t p = 0; p < v_pairs; ++p) {
                            acc_reg[p * 2] *= rescale;
                            acc_reg[p * 2 + 1] *= rescale;
                        }
                        for (std::size_t t = 0; t < tile_len; ++t) {
                            const float w = sycl::exp(scores[t] - m_sg);
                            l_sg += w;
                            const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(&kv_slm[t * k_dim]);
                            for (std::size_t p = 0; p < v_pairs; ++p) {
                                const sycl::half2 vv = kv_h2[p * kSgSize + lane];
                                acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2]);
                                acc_reg[p * 2 + 1] = sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (head_active) {
                    const std::size_t slot = head * n_splits + split;
                    if (lane == 0) {
                        p_m[slot] = m_sg;
                        p_l[slot] = l_sg;
                    }
                    float* dst = p_out + slot * v_dim;
                    for (std::size_t p = 0; p < v_pairs; ++p) {
                        const std::size_t d = (p * kSgSize + lane) * 2;
                        dst[d] = acc_reg[p * 2];
                        dst[d + 1] = acc_reg[p * 2 + 1];
                    }
                }
            });
        });
    }

    // Stage 2: merge n_splits partials per head (caches split weights in SLM!)
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_w(sycl::range<1>(kMlaMaxSplits), h);
        sycl::local_accessor<float, 1> smem_inv_l(sycl::range<1>(1), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_heads * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t head = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t base = head * n_splits;
                if (lid == 0) {
                    float m_global = -std::numeric_limits<float>::infinity();
                    for (std::size_t s = 0; s < n_splits; ++s) {
                        if (p_l[base + s] > 0.0f) m_global = sycl::fmax(m_global, p_m[base + s]);
                    }
                    float l_total = 0.0f;
                    for (std::size_t s = 0; s < n_splits; ++s) {
                        const float ls = p_l[base + s];
                        const float f = (ls > 0.0f) ? sycl::exp(p_m[base + s] - m_global) : 0.0f;
                        smem_w[s] = f;
                        l_total += ls * f;
                    }
                    smem_inv_l[0] = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
                }
                sycl::group_barrier(item.get_group());

                const float inv_l = smem_inv_l[0];
                for (std::size_t d = lid; d < v_dim; d += kWgSize) {
                    float val_total = 0.0f;
                    for (std::size_t s = 0; s < n_splits; ++s) {
                        const float f = smem_w[s];
                        if (f > 0.0f) {
                            val_total = sycl::fma(p_out[(base + s) * v_dim + d], f, val_total);
                        }
                    }
                    out[head * v_dim + d] = val_total * inv_l;
                }
            });
    });
}

}  // namespace

sycl::event mla_q_absorb_and_rope_f32(
    sycl::queue& q,
    const float* q_in,
    const TensorView& W_k_b,
    float* Q_out,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t n_heads,
    std::size_t nope_dim,
    std::size_t rope_dim,
    std::size_t kv_lora_rank,
    float rope_freq_base) {
    if (M == 0 || n_heads == 0) return sycl::event{};
    const std::size_t in_stride = nope_dim + rope_dim;
    const std::size_t out_stride = kv_lora_rank + rope_dim;

    // 1. Batched per-head absorption: Q_out[m, h, 0..kv_lora_rank-1] = W_k_b[h] @ q_in[m, h, 0..nope_dim-1]
    launch_batched_head_linear_f32(
        q, q_in, W_k_b, Q_out, M, n_heads, kv_lora_rank, nope_dim, in_stride, out_stride);

    // 2. Interleaved NORM RoPE (pairs (2*i, 2*i+1)) on trailing q_pe -> Q_out[m, h, kv_lora_rank..+rope_dim-1]
    const std::size_t half_rope = rope_dim >> 1;
    const std::size_t total_pairs = M * n_heads * half_rope;
    const std::size_t global = ((total_pairs + kWgSize - 1) / kWgSize) * kWgSize;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total_pairs) return;
                const std::size_t mh = idx / half_rope;
                const std::size_t i = idx % half_rope;
                const std::size_t tok = mh / n_heads;
                const float pos = static_cast<float>(positions[tok]);
                const float inv_freq = sycl::pow(
                    rope_freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                const float angle = pos * inv_freq;
                float c = 0.0f;
                const float s = sycl::sincos(angle, &c);

                const float* src = q_in + mh * in_stride + nope_dim;
                float* dst = Q_out + mh * out_stride + kv_lora_rank;
                const float x0 = src[2 * i];
                const float x1 = src[2 * i + 1];
                dst[2 * i] = x0 * c - x1 * s;
                dst[2 * i + 1] = x0 * s + x1 * c;
            });
    });
}

sycl::event mla_kv_norm_rope_write_fp16(
    sycl::queue& q,
    const float* kv_in,
    const float* kv_norm_w,
    sycl::half* kv_cache,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t kv_lora_rank,
    std::size_t rope_dim,
    float rms_eps,
    float rope_freq_base) {
    if (M == 0) return sycl::event{};
    const std::size_t k_dim = kv_lora_rank + rope_dim;
    const std::size_t half_rope = rope_dim >> 1;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(M * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t m = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::int32_t pos_i = positions[m];
                const float pos = static_cast<float>(pos_i);

                const float* src = kv_in + m * k_dim;
                sycl::half* dst = kv_cache + static_cast<std::size_t>(pos_i) * k_dim;

                // 1. RMSNorm on kv_cmpr [0..kv_lora_rank-1] -> FP16 cache
                float sum_sq = 0.0f;
                for (std::size_t d = lid; d < kv_lora_rank; d += kWgSize) {
                    const float v = src[d];
                    sum_sq += v * v;
                }
                const float total_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(kv_lora_rank) + rms_eps);
                for (std::size_t d = lid; d < kv_lora_rank; d += kWgSize) {
                    dst[d] = sycl::half(src[d] * inv_rms * kv_norm_w[d]);
                }

                // 2. Interleaved NORM RoPE on k_pe [kv_lora_rank .. k_dim-1] -> FP16 cache
                for (std::size_t i = lid; i < half_rope; i += kWgSize) {
                    const float inv_freq = sycl::pow(
                        rope_freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                    const float angle = pos * inv_freq;
                    float c = 0.0f;
                    const float s = sycl::sincos(angle, &c);
                    const float x0 = src[kv_lora_rank + 2 * i];
                    const float x1 = src[kv_lora_rank + 2 * i + 1];
                    dst[kv_lora_rank + 2 * i] = sycl::half(x0 * c - x1 * s);
                    dst[kv_lora_rank + 2 * i + 1] = sycl::half(x0 * s + x1 * c);
                }
            });
    });
}

sycl::event attention_mla_causal_f32(
    sycl::queue& q,
    const float* Q,
    const sycl::half* KV_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t M,
    std::size_t n_heads,
    std::size_t k_dim,
    std::size_t v_dim,
    float scale,
    const FlashDecodeScratch* decode_scratch,
    std::size_t decode_kv_len_hint) {
    if (M == 0 || n_heads == 0) return sycl::event{};
    if (k_dim > kMaxMlaKDim || (k_dim % 32) != 0 || (v_dim % 32) != 0 || v_dim > k_dim) {
        throw std::invalid_argument("attention_mla_causal_f32: invalid k_dim/v_dim.");
    }

    if (M == 1 && decode_scratch != nullptr &&
        decode_scratch->partial_out != nullptr && decode_scratch->max_splits >= 2 &&
        decode_kv_len_hint >= 64) {
        return launch_mla_attn_flash_decode(
            q, Q, KV_cache, out, positions, n_heads, k_dim, v_dim, scale,
            *decode_scratch, decode_kv_len_hint);
    }

    return launch_mla_attn_single_stage(
        q, Q, KV_cache, out, positions, M, n_heads, k_dim, v_dim, scale);
}

sycl::event mla_v_expand_f32(
    sycl::queue& q,
    const float* attn_latent,
    const TensorView& W_v_b,
    float* out,
    std::size_t M,
    std::size_t n_heads,
    std::size_t v_head_dim,
    std::size_t kv_lora_rank) {
    return launch_batched_head_linear_f32(
        q, attn_latent, W_v_b, out, M, n_heads, v_head_dim, kv_lora_rank, kv_lora_rank, v_head_dim);
}

}  // namespace iearc::kernels
