#include "kernels/mamba2_sycl.hpp"

#include <cmath>
#include <stdexcept>

namespace iearc::kernels {

sycl::event mamba2_conv1d_silu_f32(
    sycl::queue& q,
    const float* zxBCdt,
    float* conv_state,
    const float* conv_w,
    const float* conv_b,
    float* xbc_out,
    std::size_t M,
    std::size_t d_in_proj,
    std::size_t xbc_offset,
    std::size_t d_conv_ch,
    std::size_t d_conv,
    float* conv_history_out,
    std::size_t max_history_steps) {
    if (M == 0 || d_conv_ch == 0) return sycl::event{};
    if (d_conv != 4) {
        throw std::invalid_argument("mamba2_conv1d_silu_f32 currently requires d_conv == 4.");
    }

    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((d_conv_ch + kWgSize - 1) / kWgSize) * kWgSize;
    const std::size_t hist_stride = 3 * d_conv_ch;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) {
                const std::size_t c = item.get_global_linear_id();
                if (c >= d_conv_ch) return;

                float h0 = conv_state[0 * d_conv_ch + c];
                float h1 = conv_state[1 * d_conv_ch + c];
                float h2 = conv_state[2 * d_conv_ch + c];

                const float w0 = conv_w[c * 4 + 0];
                const float w1 = conv_w[c * 4 + 1];
                const float w2 = conv_w[c * 4 + 2];
                const float w3 = conv_w[c * 4 + 3];
                const float bias = (conv_b != nullptr) ? conv_b[c] : 0.0f;

                for (std::size_t t = 0; t < M; ++t) {
                    const float cur = zxBCdt[t * d_in_proj + xbc_offset + c];
                    const float acc = sycl::fma(w0, h0,
                                      sycl::fma(w1, h1,
                                      sycl::fma(w2, h2,
                                      sycl::fma(w3, cur, bias))));
                    const float silu = acc / (1.0f + sycl::exp(-acc));
                    xbc_out[t * d_conv_ch + c] = silu;

                    h0 = h1;
                    h1 = h2;
                    h2 = cur;

                    if (conv_history_out != nullptr && t < max_history_steps) {
                        float* dst_h = conv_history_out + t * hist_stride;
                        dst_h[0 * d_conv_ch + c] = h0;
                        dst_h[1 * d_conv_ch + c] = h1;
                        dst_h[2 * d_conv_ch + c] = h2;
                    }
                }

                conv_state[0 * d_conv_ch + c] = h0;
                conv_state[1 * d_conv_ch + c] = h1;
                conv_state[2 * d_conv_ch + c] = h2;
            });
    });
}

sycl::event mamba2_ssm_scan_gated_f32(
    sycl::queue& q,
    const float* zxBCdt,
    const float* xbc_silu,
    float* ssm_state,
    const float* ssm_dt_b,
    const float* ssm_a,
    const float* ssm_d,
    float* y_out,
    std::size_t M,
    std::size_t d_in_proj,
    std::size_t dt_offset,
    std::size_t d_conv_ch,
    std::size_t n_head,
    std::size_t head_dim,
    std::size_t n_group,
    std::size_t d_state,
    float* ssm_history_out,
    std::size_t max_history_steps) {
    if (M == 0 || n_head == 0 || head_dim == 0) return sycl::event{};
    if (d_state != 128 && (d_state % 16) != 0) {
        throw std::invalid_argument("mamba2_ssm_scan_gated_f32 requires d_state divisible by 16.");
    }
    if (d_state > 256) {
        throw std::invalid_argument("mamba2_ssm_scan_gated_f32 supports d_state <= 256.");
    }

    const std::size_t d_inner = n_head * head_dim;
    const std::size_t heads_per_group = n_head / n_group;
    const std::size_t b_off = d_inner;
    const std::size_t c_off = d_inner + n_group * d_state;
    const std::size_t state_stride = d_inner * d_state;

    // 1 SIMD16 sub-group per (h, d) channel; 8 sub-groups (128 threads) per WG -> 512 WGs for 4096 channels!
    // Each lane holds `d_state / 16` (8 for d_state=128) FP32 state elements permanently in GRF registers!
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 8;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;
    const std::size_t num_wgs = (d_inner + kSgsPerWg - 1) / kSgsPerWg;
    const std::size_t s_iters = d_state / kSgSize;  // 8 for d_state=128

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = item.get_sub_group();
                const std::size_t hd = item.get_group_linear_id() * kSgsPerWg + sg.get_group_linear_id();
                if (hd >= d_inner) return;

                const std::size_t lane = sg.get_local_linear_id();
                const std::size_t head = hd / head_dim;
                const std::size_t group = head / heads_per_group;

                const float dt_b = ssm_dt_b[head];
                const float a_val = ssm_a[head];
                const float d_val = ssm_d[head];

                float* st_row = ssm_state + hd * d_state;
                float s_reg[16];  // up to d_state=256 (only s_iters=8 used for d_state=128)
                for (std::size_t k = 0; k < s_iters; ++k) {
                    s_reg[k] = st_row[k * kSgSize + lane];
                }

                for (std::size_t t = 0; t < M; ++t) {
                    const float dt_raw = zxBCdt[t * d_in_proj + dt_offset + head] + dt_b;
                    const float dt_sp = (dt_raw > 20.0f) ? dt_raw : sycl::log1p(sycl::exp(dt_raw));
                    const float dA = sycl::exp(dt_sp * a_val);

                    const float* xbc_t = xbc_silu + t * d_conv_ch;
                    const float x_val = xbc_t[hd];
                    const float x_dt = x_val * dt_sp;
                    const float* B_g = xbc_t + b_off + group * d_state;
                    const float* C_g = xbc_t + c_off + group * d_state;

                    float dot_part = 0.0f;
                    for (std::size_t k = 0; k < s_iters; ++k) {
                        const std::size_t s_idx = k * kSgSize + lane;
                        const float ns = sycl::fma(s_reg[k], dA, B_g[s_idx] * x_dt);
                        s_reg[k] = ns;
                        dot_part = sycl::fma(ns, C_g[s_idx], dot_part);
                    }

                    const float y_ssm = sycl::reduce_over_group(sg, dot_part, sycl::plus<float>());
                    if (lane == 0) {
                        const float y_skip = sycl::fma(x_val, d_val, y_ssm);
                        const float z_val = zxBCdt[t * d_in_proj + hd];
                        const float silu_z = z_val / (1.0f + sycl::exp(-z_val));
                        y_out[t * d_inner + hd] = y_skip * silu_z;
                    }

                    if (ssm_history_out != nullptr && t < max_history_steps) {
                        float* dst_row = ssm_history_out + t * state_stride + hd * d_state;
                        for (std::size_t k = 0; k < s_iters; ++k) {
                            dst_row[k * kSgSize + lane] = s_reg[k];
                        }
                    }
                }

                for (std::size_t k = 0; k < s_iters; ++k) {
                    st_row[k * kSgSize + lane] = s_reg[k];
                }
            });
    });
}

sycl::event mamba2_grouped_rmsnorm_f32(
    sycl::queue& q,
    float* y,
    const float* weight,
    std::size_t M,
    std::size_t d_inner,
    std::size_t n_group,
    float eps) {
    if (M == 0 || d_inner == 0 || n_group == 0) return sycl::event{};
    const std::size_t group_size = d_inner / n_group;
    constexpr std::size_t kWgSize = 128;
    const std::size_t total_wgs = M * n_group;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_wgs * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg = item.get_group_linear_id();
                const std::size_t m = wg / n_group;
                const std::size_t g = wg % n_group;
                const std::size_t lid = item.get_local_linear_id();

                float* yg = y + m * d_inner + g * group_size;
                const float* wg_ptr = weight + g * group_size;

                float sum_sq = 0.0f;
                for (std::size_t i = lid; i < group_size; i += kWgSize) {
                    const float v = yg[i];
                    sum_sq = sycl::fma(v, v, sum_sq);
                }
                const float total_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(group_size) + eps);

                for (std::size_t i = lid; i < group_size; i += kWgSize) {
                    yg[i] = yg[i] * inv_rms * wg_ptr[i];
                }
            });
    });
}

sycl::event relu_sqr_inplace_f32(
    sycl::queue& q,
    float* x,
    std::size_t count) {
    if (count == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((count + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) {
                const std::size_t i = item.get_global_linear_id();
                if (i < count) {
                    const float r = sycl::fmax(x[i], 0.0f);
                    x[i] = r * r;
                }
            });
    });
}

sycl::event nope_kv_cache_write_fp16(
    sycl::queue& q,
    const float* k_in,
    const float* v_in,
    sycl::half* k_cache,
    sycl::half* v_cache,
    std::size_t M,
    std::size_t start_pos,
    std::size_t n_kv_heads,
    std::size_t head_dim) {
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t total = M * kv_dim;
    if (total == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((total + kWgSize - 1) / kWgSize) * kWgSize;
    const std::size_t base_off = start_pos * kv_dim;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) {
                const std::size_t idx = item.get_global_linear_id();
                if (idx < total) {
                    k_cache[base_off + idx] = static_cast<sycl::half>(k_in[idx]);
                    v_cache[base_off + idx] = static_cast<sycl::half>(v_in[idx]);
                }
            });
    });
}

}  // namespace iearc::kernels
