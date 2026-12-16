#include "vision/vision_kernels.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace iearc::vision {

sycl::event layernorm_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    std::size_t M,
    std::size_t D,
    float eps) {
    if (M == 0 || D == 0) return sycl::event{};
    constexpr std::size_t kWg = 256;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(M * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t m = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const float* xm = x + m * D;
                float* ym = y + m * D;

                float sum = 0.0f;
                for (std::size_t i = lid; i < D; i += kWg) sum += xm[i];
                const float mean =
                    sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>()) / static_cast<float>(D);

                float var_part = 0.0f;
                for (std::size_t i = lid; i < D; i += kWg) {
                    const float diff = xm[i] - mean;
                    var_part = sycl::fma(diff, diff, var_part);
                }
                const float var =
                    sycl::reduce_over_group(item.get_group(), var_part, sycl::plus<float>()) / static_cast<float>(D);
                const float inv_std = sycl::rsqrt(var + eps);

                for (std::size_t i = lid; i < D; i += kWg) {
                    const float norm = (xm[i] - mean) * inv_std;
                    ym[i] = sycl::fma(norm, weight[i], bias != nullptr ? bias[i] : 0.0f);
                }
            });
    });
}

sycl::event add_bias_f32(
    sycl::queue& q,
    float* y,
    const float* bias,
    std::size_t M,
    std::size_t D) {
    if (M == 0 || D == 0 || bias == nullptr) return sycl::event{};
    const std::size_t total = M * D;
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                y[idx] += bias[idx % D];
            });
    });
}

sycl::event add_bias_gelu_f32(
    sycl::queue& q,
    float* y,
    const float* bias,
    std::size_t M,
    std::size_t D) {
    if (M == 0 || D == 0) return sycl::event{};
    const std::size_t total = M * D;
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    // Exact ggml_gelu tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const float v = y[idx] + (bias != nullptr ? bias[idx % D] : 0.0f);
                const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
                y[idx] = 0.5f * v * (1.0f + sycl::tanh(inner));
            });
    });
}

sycl::event add_residual_inplace_f32(
    sycl::queue& q,
    float* dst,
    const float* src,
    std::size_t total) {
    if (total == 0) return sycl::event{};
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx < total) dst[idx] += src[idx];
            });
    });
}

sycl::event vision_rope_2d_qkv_f32(
    sycl::queue& q,
    float* qkv,
    const std::int32_t* pos_y,
    const std::int32_t* pos_x,
    std::size_t n_pos,
    std::size_t n_heads,
    std::size_t head_dim,
    float freq_base) {
    if (n_pos == 0 || n_heads == 0 || head_dim == 0) return sycl::event{};
    const std::size_t half = head_dim / 2;
    const std::size_t quarter = head_dim / 4;
    const std::size_t emb_dim = n_heads * head_dim;
    const std::size_t total = n_pos * n_heads * half;
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((total + kWg - 1) / kWg) * kWg;
    const float inv_half = -2.0f / static_cast<float>(half);

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                const std::size_t i = idx % half;
                const std::size_t ph = idx / half;
                const std::size_t p = ph / n_heads;
                const std::size_t hd = ph % n_heads;

                const bool is_x = (i >= quarter);
                const std::size_t k_idx = is_x ? (i - quarter) : i;
                const float pos = static_cast<float>(is_x ? pos_x[p] : pos_y[p]);
                const float theta = pos * sycl::pow(freq_base, static_cast<float>(k_idx) * inv_half);
                const float c = sycl::cos(theta);
                const float s = sycl::sin(theta);

                // Rotate Q and K in packed [n_pos, 3 * emb_dim]
                const std::size_t q_base = p * (3 * emb_dim) + hd * head_dim;
                const std::size_t k_base = q_base + emb_dim;

                const float q0 = qkv[q_base + i];
                const float q1 = qkv[q_base + i + half];
                qkv[q_base + i]        = q0 * c - q1 * s;
                qkv[q_base + i + half] = q0 * s + q1 * c;

                const float k0 = qkv[k_base + i];
                const float k1 = qkv[k_base + i + half];
                qkv[k_base + i]        = k0 * c - k1 * s;
                qkv[k_base + i + half] = k0 * s + k1 * c;
            });
    });
}

sycl::event vision_attn_bidir_f32(
    sycl::queue& q,
    const float* qkv,
    float* out,
    std::size_t n_pos,
    std::size_t n_heads,
    std::size_t head_dim,
    float scale) {
    if (n_pos == 0 || n_heads == 0 || head_dim == 0) return sycl::event{};
    const std::size_t emb_dim = n_heads * head_dim;
    const std::size_t qkv_stride = 3 * emb_dim;

    // 1 SIMD16 sub-group per (query_pos, head) -> online softmax over all n_pos keys!
    // Each lane handles head_dim / 16 (ceil = 5 for head_dim=72) elements in registers!
    constexpr std::size_t kSg = 16;
    constexpr std::size_t kSgsPerWg = 16;
    constexpr std::size_t kWg = kSg * kSgsPerWg;
    const std::size_t total_qh = n_pos * n_heads;
    const std::size_t n_wgs = (total_qh + kSgsPerWg - 1) / kSgsPerWg;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wgs * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const std::size_t qh = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (qh >= total_qh) return;
                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t qp = qh / n_heads;
                const std::size_t hd = qh % n_heads;

                // Load Q[qp, hd, :] into registers (up to 128 dims = 8 elems/lane)
                float q_reg[8];
                float acc[8];
                const float* q_ptr = qkv + qp * qkv_stride + hd * head_dim;
                int n_chunks = 0;
                for (std::size_t d = lane; d < head_dim; d += kSg) {
                    q_reg[n_chunks] = q_ptr[d];
                    acc[n_chunks] = 0.0f;
                    ++n_chunks;
                }

                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;

                for (std::size_t kp = 0; kp < n_pos; ++kp) {
                    const float* k_ptr = qkv + kp * qkv_stride + emb_dim + hd * head_dim;
                    const float* v_ptr = qkv + kp * qkv_stride + 2 * emb_dim + hd * head_dim;

                    float dot_part = 0.0f;
                    for (int c = 0; c < n_chunks; ++c) {
                        dot_part = sycl::fma(q_reg[c], k_ptr[lane + c * kSg], dot_part);
                    }
                    const float score = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>()) * scale;

                    const float m_new = sycl::fmax(m_i, score);
                    const float alpha = sycl::exp(m_i - m_new);
                    const float p = sycl::exp(score - m_new);
                    l_i = l_i * alpha + p;
                    for (int c = 0; c < n_chunks; ++c) {
                        acc[c] = sycl::fma(p, v_ptr[lane + c * kSg], acc[c] * alpha);
                    }
                    m_i = m_new;
                }

                const float inv_l = 1.0f / l_i;
                float* o_ptr = out + qp * emb_dim + hd * head_dim;
                for (int c = 0; c < n_chunks; ++c) {
                    o_ptr[lane + c * kSg] = acc[c] * inv_l;
                }
            });
    });
}

}  // namespace iearc::vision
