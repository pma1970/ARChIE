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
    const std::size_t total_wgs = M * n_heads;
    const std::size_t k_pairs = k_dim / (kSgSize * 2);
    const std::size_t v_pairs = v_dim / (kSgSize * 2);

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_acc(sycl::range<1>(kSgsPerWg * v_dim), h);
        sycl::local_accessor<float, 1> smem_m(sycl::range<1>(kSgsPerWg), h);
        sycl::local_accessor<float, 1> smem_l(sycl::range<1>(kSgsPerWg), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t tok = wg_id / n_heads;
                const std::size_t kv_len = static_cast<std::size_t>(positions[tok]) + 1;

                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();

                const float* q_ptr = Q + wg_id * k_dim;
                float q_reg[kMaxMlaKPairs * 2];
                float acc_reg[kMaxMlaKPairs * 2];
                for (std::size_t p = 0; p < k_pairs; ++p) {
                    const std::size_t d = (p * kSgSize + lane) * 2;
                    q_reg[p * 2] = q_ptr[d];
                    q_reg[p * 2 + 1] = q_ptr[d + 1];
                }
                for (std::size_t p = 0; p < v_pairs; ++p) {
                    acc_reg[p * 2] = 0.0f;
                    acc_reg[p * 2 + 1] = 0.0f;
                }

                float m_sg = -std::numeric_limits<float>::infinity();
                float l_sg = 0.0f;

                for (std::size_t pos = sg_id; pos < kv_len; pos += kSgsPerWg) {
                    const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(KV_cache + pos * k_dim);

                    float dot_part = 0.0f;
                    for (std::size_t p = 0; p < k_pairs; ++p) {
                        const sycl::half2 kv = kv_h2[p * kSgSize + lane];
                        dot_part = sycl::fma(q_reg[p * 2], static_cast<float>(kv.x()), dot_part);
                        dot_part = sycl::fma(q_reg[p * 2 + 1], static_cast<float>(kv.y()), dot_part);
                    }
                    const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;

                    const float new_m = sycl::fmax(m_sg, score);
                    const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - new_m) : 0.0f;
                    const float w = sycl::exp(score - new_m);
                    l_sg = l_sg * rescale + w;
                    m_sg = new_m;

                    for (std::size_t p = 0; p < v_pairs; ++p) {
                        const sycl::half2 vv = kv_h2[p * kSgSize + lane];
                        acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2] * rescale);
                        acc_reg[p * 2 + 1] = sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1] * rescale);
                    }
                }

                if (lane == 0) {
                    smem_m[sg_id] = m_sg;
                    smem_l[sg_id] = l_sg;
                }
                for (std::size_t p = 0; p < v_pairs; ++p) {
                    const std::size_t d = (p * kSgSize + lane) * 2;
                    smem_acc[sg_id * v_dim + d] = acc_reg[p * 2];
                    smem_acc[sg_id * v_dim + d + 1] = acc_reg[p * 2 + 1];
                }
                sycl::group_barrier(item.get_group());

                const std::size_t lid = item.get_local_linear_id();
                float m_global = -std::numeric_limits<float>::infinity();
                for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                    if (smem_l[s] > 0.0f) m_global = sycl::fmax(m_global, smem_m[s]);
                }
                float l_total = 0.0f;
                for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                    const float ls = smem_l[s];
                    if (ls > 0.0f) l_total += ls * sycl::exp(smem_m[s] - m_global);
                }
                for (std::size_t d = lid; d < v_dim; d += kWgSize) {
                    float val_total = 0.0f;
                    for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                        if (smem_l[s] > 0.0f) {
                            const float factor = sycl::exp(smem_m[s] - m_global);
                            val_total = sycl::fma(smem_acc[s * v_dim + d], factor, val_total);
                        }
                    }
                    out[wg_id * v_dim + d] = (l_total > 0.0f) ? (val_total / l_total) : 0.0f;
                }
            });
    });
}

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
    const std::size_t target_splits = std::max<std::size_t>(1, kv_len_hint / 128);
    const std::size_t n_splits = std::min(scratch.max_splits, std::min<std::size_t>(16, target_splits));
    const std::size_t k_pairs = k_dim / (kSgSize * 2);
    const std::size_t v_pairs = v_dim / (kSgSize * 2);

    float* p_out = scratch.partial_out;
    float* p_m = scratch.partial_m;
    float* p_l = scratch.partial_l;

    // Stage 1: n_heads * n_splits work-groups
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_acc(sycl::range<1>(kSgsPerWg * v_dim), h);
        sycl::local_accessor<float, 1> smem_m(sycl::range<1>(kSgsPerWg), h);
        sycl::local_accessor<float, 1> smem_l(sycl::range<1>(kSgsPerWg), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_heads * n_splits * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group_linear_id();
                const std::size_t head = wg_id / n_splits;
                const std::size_t split = wg_id % n_splits;
                const std::size_t kv_len = static_cast<std::size_t>(positions[0]) + 1;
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
                    for (std::size_t d = lid; d < v_dim; d += kWgSize) {
                        p_out[wg_id * v_dim + d] = 0.0f;
                    }
                    return;
                }

                const float* q_ptr = Q + head * k_dim;
                float q_reg[kMaxMlaKPairs * 2];
                float acc_reg[kMaxMlaKPairs * 2];
                for (std::size_t p = 0; p < k_pairs; ++p) {
                    const std::size_t d = (p * kSgSize + lane) * 2;
                    q_reg[p * 2] = q_ptr[d];
                    q_reg[p * 2 + 1] = q_ptr[d + 1];
                }
                for (std::size_t p = 0; p < v_pairs; ++p) {
                    acc_reg[p * 2] = 0.0f;
                    acc_reg[p * 2 + 1] = 0.0f;
                }

                float m_sg = -std::numeric_limits<float>::infinity();
                float l_sg = 0.0f;

                for (std::size_t pos = pos_begin + sg_id; pos < pos_end; pos += kSgsPerWg) {
                    const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(KV_cache + pos * k_dim);
                    float dot_part = 0.0f;
                    for (std::size_t p = 0; p < k_pairs; ++p) {
                        const sycl::half2 kv = kv_h2[p * kSgSize + lane];
                        dot_part = sycl::fma(q_reg[p * 2], static_cast<float>(kv.x()), dot_part);
                        dot_part = sycl::fma(q_reg[p * 2 + 1], static_cast<float>(kv.y()), dot_part);
                    }
                    const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;

                    const float new_m = sycl::fmax(m_sg, score);
                    const float rescale = (l_sg > 0.0f) ? sycl::exp(m_sg - new_m) : 0.0f;
                    const float w = sycl::exp(score - new_m);
                    l_sg = l_sg * rescale + w;
                    m_sg = new_m;

                    for (std::size_t p = 0; p < v_pairs; ++p) {
                        const sycl::half2 vv = kv_h2[p * kSgSize + lane];
                        acc_reg[p * 2] = sycl::fma(w, static_cast<float>(vv.x()), acc_reg[p * 2] * rescale);
                        acc_reg[p * 2 + 1] = sycl::fma(w, static_cast<float>(vv.y()), acc_reg[p * 2 + 1] * rescale);
                    }
                }

                if (lane == 0) {
                    smem_m[sg_id] = m_sg;
                    smem_l[sg_id] = l_sg;
                }
                for (std::size_t p = 0; p < v_pairs; ++p) {
                    const std::size_t d = (p * kSgSize + lane) * 2;
                    smem_acc[sg_id * v_dim + d] = acc_reg[p * 2];
                    smem_acc[sg_id * v_dim + d + 1] = acc_reg[p * 2 + 1];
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
                for (std::size_t d = lid; d < v_dim; d += kWgSize) {
                    float v_split = 0.0f;
                    for (std::size_t s = 0; s < kSgsPerWg; ++s) {
                        if (smem_l[s] > 0.0f) {
                            v_split = sycl::fma(smem_acc[s * v_dim + d], sycl::exp(smem_m[s] - m_split), v_split);
                        }
                    }
                    p_out[wg_id * v_dim + d] = v_split;
                }
            });
    });

    // Stage 2: merge n_splits partials per head
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_heads * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t head = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t base = head * n_splits;
                float m_global = -std::numeric_limits<float>::infinity();
                for (std::size_t s = 0; s < n_splits; ++s) {
                    if (p_l[base + s] > 0.0f) m_global = sycl::fmax(m_global, p_m[base + s]);
                }
                float l_total = 0.0f;
                for (std::size_t s = 0; s < n_splits; ++s) {
                    const float ls = p_l[base + s];
                    if (ls > 0.0f) l_total += ls * sycl::exp(p_m[base + s] - m_global);
                }
                for (std::size_t d = lid; d < v_dim; d += kWgSize) {
                    float val_total = 0.0f;
                    for (std::size_t s = 0; s < n_splits; ++s) {
                        if (p_l[base + s] > 0.0f) {
                            val_total = sycl::fma(p_out[(base + s) * v_dim + d], sycl::exp(p_m[base + s] - m_global), val_total);
                        }
                    }
                    out[head * v_dim + d] = (l_total > 0.0f) ? (val_total / l_total) : 0.0f;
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
        decode_kv_len_hint >= 256) {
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
