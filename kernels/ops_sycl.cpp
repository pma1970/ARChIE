#include "kernels/ops_sycl.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace iearc::kernels {

sycl::event rmsnorm_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset) {
    if (rows == 0 || dim == 0) {
        return sycl::event{};
    }

    constexpr std::size_t kWgSize = 256;
    const std::size_t global_size = rows * kWgSize;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const float* xr = x + row * dim;
                float* yr = out + row * dim;

                float sum_sq = 0.0f;
                if ((dim & 3u) == 0u) {
                    const std::size_t dim4 = dim >> 2;
                    const auto* xr4 = reinterpret_cast<const sycl::float4*>(xr);
                    for (std::size_t i = lid; i < dim4; i += kWgSize) {
                        const sycl::float4 v = xr4[i];
                        sum_sq += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                    }
                } else {
                    for (std::size_t i = lid; i < dim; i += kWgSize) {
                        const float v = xr[i];
                        sum_sq += v * v;
                    }
                }

                const float total_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(dim) + eps);

                if ((dim & 3u) == 0u) {
                    const std::size_t dim4 = dim >> 2;
                    const auto* xr4 = reinterpret_cast<const sycl::float4*>(xr);
                    auto* yr4 = reinterpret_cast<sycl::float4*>(yr);
                    if (weight != nullptr) {
                        const auto* w4 = reinterpret_cast<const sycl::float4*>(weight);
                        const sycl::float4 w_off(weight_offset);
                        for (std::size_t i = lid; i < dim4; i += kWgSize) {
                            yr4[i] = xr4[i] * inv_rms * (w4[i] + w_off);
                        }
                    } else {
                        for (std::size_t i = lid; i < dim4; i += kWgSize) {
                            yr4[i] = xr4[i] * inv_rms;
                        }
                    }
                } else {
                    for (std::size_t i = lid; i < dim; i += kWgSize) {
                        const float wv = (weight != nullptr) ? (weight[i] + weight_offset) : 1.0f;
                        yr[i] = xr[i] * inv_rms * wv;
                    }
                }
            });
    });
}

sycl::event partial_rope_f32(
    sycl::queue& q,
    const float* in,
    const float* head_norm_w,
    float* out,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    float freq_base,
    float rms_eps,
    float norm_weight_offset,
    std::size_t head_stride,
    const std::int32_t* pos_mrope,
    const float* rope_freqs,
    const float* rope_inv_freqs,
    float rope_mscale) {
    if (n_tokens == 0 || n_heads == 0) {
        return sycl::event{};
    }
    if ((rope_dim & 1u) != 0u || rope_dim > head_dim) {
        throw std::invalid_argument("partial_rope_f32: rope_dim must be even and <= head_dim.");
    }
    if (head_stride == 0) head_stride = head_dim;

    // 1 work-group per (token, head) -> keeps head vector in SLM for fused RMSNorm + NeoX RoPE
    constexpr std::size_t kWgSize = 256;
    const std::size_t total_heads = n_tokens * n_heads;
    const std::size_t half_rope = rope_dim >> 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(head_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_heads * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t gid = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t tok = gid / n_heads;
                const float pos = static_cast<float>(positions[tok]);

                const float* src = in + gid * head_stride;
                float* dst = out + gid * head_stride;

                float sum_sq = 0.0f;
                for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                    const float v = src[d];
                    smem[d] = v;
                    sum_sq += v * v;
                }

                if (head_norm_w != nullptr) {
                    const float total_sq =
                        sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                    const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(head_dim) + rms_eps);
                    for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                        smem[d] = smem[d] * inv_rms * (head_norm_w[d] + norm_weight_offset);
                    }
                }
                sycl::group_barrier(item.get_group());

                // Apply NeoX half-split RoPE (or Qwen3-VL/Qwen4 3D Interleaved M-RoPE when pos_mrope != nullptr)
                const std::size_t s1_lim = 3 * ((half_rope + 1) / 3);
                const std::size_t s2_lim = 3 * (half_rope / 3);
                for (std::size_t i = lid; i < half_rope; i += kWgSize) {
                    float inv_freq = (rope_inv_freqs != nullptr)
                        ? rope_inv_freqs[i]
                        : sycl::pow(freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                    if (rope_inv_freqs == nullptr && rope_freqs != nullptr) {
                        inv_freq /= rope_freqs[i];
                    }
                    float pos_eff = pos;
                    if (pos_mrope != nullptr) {
                        const std::size_t mod3 = i % 3;
                        if (mod3 == 1 && i < s1_lim)      pos_eff = static_cast<float>(pos_mrope[tok * 3 + 1]);
                        else if (mod3 == 2 && i < s2_lim) pos_eff = static_cast<float>(pos_mrope[tok * 3 + 2]);
                        else                              pos_eff = static_cast<float>(pos_mrope[tok * 3 + 0]);
                    }
                    const float angle = pos_eff * inv_freq;
                    float c = 0.0f;
                    const float s = sycl::sincos(angle, &c) * rope_mscale;
                    c *= rope_mscale;
                    const float x0 = smem[i];
                    const float x1 = smem[i + half_rope];
                    dst[i] = x0 * c - x1 * s;
                    dst[i + half_rope] = x0 * s + x1 * c;
                }

                // Pass-through non-rotated tail [rope_dim..head_dim)
                for (std::size_t d = rope_dim + lid; d < head_dim; d += kWgSize) {
                    dst[d] = smem[d];
                }
            });
    });
}

sycl::event rope_and_kv_write_fp16(
    sycl::queue& q,
    const float* k_in,
    const float* v_in,
    const float* k_norm_w,
    sycl::half* k_cache,
    sycl::half* v_cache,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_kv_heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    float freq_base,
    float rms_eps,
    float norm_weight_offset,
    const std::int32_t* pos_mrope,
    const float* rope_freqs,
    bool v_weightless_norm,
    std::size_t kv_ring_size,
    const float* rope_inv_freqs,
    float rope_mscale) {
    if (n_tokens == 0 || n_kv_heads == 0) {
        return sycl::event{};
    }
    if ((rope_dim & 1u) != 0u || rope_dim > head_dim) {
        throw std::invalid_argument("rope_and_kv_write_fp16: rope_dim must be even and <= head_dim.");
    }

    constexpr std::size_t kWgSize = 256;
    const std::size_t total_heads = n_tokens * n_kv_heads;
    const std::size_t half_rope = rope_dim >> 1;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(head_dim), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_heads * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t gid = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t tok = gid / n_kv_heads;
                const std::size_t head = gid % n_kv_heads;
                const std::int32_t pos_i = positions[tok];
                const float pos = static_cast<float>(pos_i);

                const float* k_src = k_in + gid * head_dim;
                const float* v_src = v_in + gid * head_dim;
                const std::size_t slot =
                    (kv_ring_size > 0) ? (static_cast<std::size_t>(pos_i) % kv_ring_size) : static_cast<std::size_t>(pos_i);
                const std::size_t cache_offset =
                    (slot * n_kv_heads + head) * head_dim;
                sycl::half* k_dst = k_cache + cache_offset;
                sycl::half* v_dst = v_cache + cache_offset;

                // Load K into SLM + optionally compute V weightless RMSNorm before writing FP16 V cache
                float sum_sq = 0.0f;
                float sum_sq_v = 0.0f;
                for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                    const float kv = k_src[d];
                    smem[d] = kv;
                    sum_sq += kv * kv;
                    if (v_weightless_norm) {
                        const float vv = v_src[d];
                        sum_sq_v += vv * vv;
                    } else {
                        v_dst[d] = sycl::half(v_src[d]);
                    }
                }

                if (v_weightless_norm) {
                    const float total_sq_v =
                        sycl::reduce_over_group(item.get_group(), sum_sq_v, sycl::plus<float>());
                    const float inv_rms_v = sycl::rsqrt(total_sq_v / static_cast<float>(head_dim) + rms_eps);
                    for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                        v_dst[d] = sycl::half(v_src[d] * inv_rms_v);
                    }
                }

                if (k_norm_w != nullptr) {
                    const float total_sq =
                        sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                    const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(head_dim) + rms_eps);
                    for (std::size_t d = lid; d < head_dim; d += kWgSize) {
                        smem[d] = smem[d] * inv_rms * (k_norm_w[d] + norm_weight_offset);
                    }
                }
                sycl::group_barrier(item.get_group());

                const std::size_t s1_lim = 3 * ((half_rope + 1) / 3);
                const std::size_t s2_lim = 3 * (half_rope / 3);
                for (std::size_t i = lid; i < half_rope; i += kWgSize) {
                    float inv_freq = (rope_inv_freqs != nullptr)
                        ? rope_inv_freqs[i]
                        : sycl::pow(freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                    if (rope_inv_freqs == nullptr && rope_freqs != nullptr) {
                        inv_freq /= rope_freqs[i];
                    }
                    float pos_eff = pos;
                    if (pos_mrope != nullptr) {
                        const std::size_t mod3 = i % 3;
                        if (mod3 == 1 && i < s1_lim)      pos_eff = static_cast<float>(pos_mrope[tok * 3 + 1]);
                        else if (mod3 == 2 && i < s2_lim) pos_eff = static_cast<float>(pos_mrope[tok * 3 + 2]);
                        else                              pos_eff = static_cast<float>(pos_mrope[tok * 3 + 0]);
                    }
                    const float angle = pos_eff * inv_freq;
                    float c = 0.0f;
                    const float s = sycl::sincos(angle, &c) * rope_mscale;
                    c *= rope_mscale;
                    const float x0 = smem[i];
                    const float x1 = smem[i + half_rope];
                    k_dst[i] = sycl::half(x0 * c - x1 * s);
                    k_dst[i + half_rope] = sycl::half(x0 * s + x1 * c);
                }

                for (std::size_t d = rope_dim + lid; d < head_dim; d += kWgSize) {
                    k_dst[d] = sycl::half(smem[d]);
                }
            });
    });
}

sycl::event swiglu_f32(
    sycl::queue& q,
    const float* gate,
    const float* up,
    float* out,
    std::size_t n) {
    if (n == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;

    if ((n & 3u) == 0u) {
        const std::size_t n4 = n >> 2;
        const std::size_t global = ((n4 + kWgSize - 1) / kWgSize) * kWgSize;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t idx = item.get_global_linear_id();
                    if (idx >= n4) return;
                    const sycl::float4 g = reinterpret_cast<const sycl::float4*>(gate)[idx];
                    const sycl::float4 u = reinterpret_cast<const sycl::float4*>(up)[idx];
                    const sycl::float4 silu = g / (sycl::float4(1.0f) + sycl::exp(-g));
                    reinterpret_cast<sycl::float4*>(out)[idx] = silu * u;
                });
        });
    }

    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n) return;
                const float g = gate[idx];
                out[idx] = (g / (1.0f + sycl::exp(-g))) * up[idx];
            });
    });
}

sycl::event add_residual_f32(
    sycl::queue& q,
    const float* a,
    const float* b,
    float* out,
    std::size_t n) {
    if (n == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;

    if ((n & 3u) == 0u) {
        const std::size_t n4 = n >> 2;
        const std::size_t global = ((n4 + kWgSize - 1) / kWgSize) * kWgSize;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t idx = item.get_global_linear_id();
                    if (idx >= n4) return;
                    const sycl::float4 va = reinterpret_cast<const sycl::float4*>(a)[idx];
                    const sycl::float4 vb = reinterpret_cast<const sycl::float4*>(b)[idx];
                    reinterpret_cast<sycl::float4*>(out)[idx] = va + vb;
                });
        });
    }

    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n) return;
                out[idx] = a[idx] + b[idx];
            });
    });
}

sycl::event add_bias_f32(
    sycl::queue& q,
    float* y,
    const float* bias,
    std::size_t M,
    std::size_t N) {
    if (M == 0 || N == 0 || bias == nullptr) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    if ((N & 3u) == 0u) {
        const std::size_t n4 = N >> 2;
        const std::size_t total4 = M * n4;
        const std::size_t global = ((total4 + kWgSize - 1) / kWgSize) * kWgSize;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t idx = item.get_global_linear_id();
                    if (idx >= total4) return;
                    const std::size_t col4 = idx % n4;
                    auto* y4 = reinterpret_cast<sycl::float4*>(y);
                    const auto* b4 = reinterpret_cast<const sycl::float4*>(bias);
                    y4[idx] += b4[col4];
                });
        });
    }
    const std::size_t total = M * N;
    const std::size_t global = ((total + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= total) return;
                y[idx] += bias[idx % N];
            });
    });
}

sycl::event geglu_f32(
    sycl::queue& q,
    const float* gate,
    const float* up,
    float* out,
    std::size_t n) {
    if (n == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n) return;
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                const float g = gate[idx];
                const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
                out[idx] = 0.5f * g * (1.0f + sycl::tanh(inner)) * up[idx];
            });
    });
}

sycl::event scale_f32(
    sycl::queue& q,
    const float* x,
    float* out,
    std::size_t n,
    float scalar) {
    if (n == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n) return;
                out[idx] = x[idx] * scalar;
            });
    });
}

sycl::event add_and_scale_dev_f32(
    sycl::queue& q,
    const float* a,
    const float* b,
    const float* dev_scalar,
    float* out,
    std::size_t n) {
    if (n == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n) return;
                out[idx] = (a[idx] + b[idx]) * dev_scalar[0];
            });
    });
}

sycl::event rmsnorm_scale_mul_f32(
    sycl::queue& q,
    const float* x,
    const float* vec_scale,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float scalar) {
    if (rows == 0 || dim == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(rows * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const float* xr = x + row * dim;
                float* yr = out + row * dim;

                float sum_sq = 0.0f;
                for (std::size_t i = lid; i < dim; i += kWgSize) {
                    const float v = xr[i];
                    sum_sq += v * v;
                }
                const float total_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float factor = sycl::rsqrt(total_sq / static_cast<float>(dim) + eps) * scalar;
                for (std::size_t i = lid; i < dim; i += kWgSize) {
                    yr[i] = xr[i] * factor * vec_scale[i];
                }
            });
    });
}

sycl::event softcap_tanh_f32(
    sycl::queue& q,
    float* x,
    std::size_t n,
    float cap) {
    if (n == 0 || cap <= 0.0f) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const float inv_cap = 1.0f / cap;
    if ((n & 3u) == 0u) {
        const std::size_t n4 = n >> 2;
        const std::size_t global = ((n4 + kWgSize - 1) / kWgSize) * kWgSize;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t idx = item.get_global_linear_id();
                    if (idx >= n4) return;
                    auto* x4 = reinterpret_cast<sycl::float4*>(x);
                    const sycl::float4 v = x4[idx] * inv_cap;
                    x4[idx] = sycl::float4(
                        cap * sycl::tanh(v.x()),
                        cap * sycl::tanh(v.y()),
                        cap * sycl::tanh(v.z()),
                        cap * sycl::tanh(v.w()));
                });
        });
    }
    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n) return;
                x[idx] = cap * sycl::tanh(x[idx] * inv_cap);
            });
    });
}

sycl::event rmsnorm_add_residual_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    const float* residual,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset) {
    return rmsnorm_add_and_scale_dev_f32(
        q, x, weight, residual, nullptr, out, rows, dim, eps, weight_offset);
}

sycl::event rmsnorm_add_and_scale_dev_f32(
    sycl::queue& q,
    const float* x,
    const float* weight,
    const float* residual,
    const float* dev_scalar,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset) {
    if (rows == 0 || dim == 0) return sycl::event{};
    constexpr std::size_t kWgSize = 256;
    const std::size_t global_size = rows * kWgSize;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const float* xr = x + row * dim;
                const float* rr = residual + row * dim;
                float* yr = out + row * dim;

                float sum_sq = 0.0f;
                if ((dim & 3u) == 0u) {
                    const std::size_t dim4 = dim >> 2;
                    const auto* xr4 = reinterpret_cast<const sycl::float4*>(xr);
                    for (std::size_t i = lid; i < dim4; i += kWgSize) {
                        const sycl::float4 v = xr4[i];
                        sum_sq += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                    }
                } else {
                    for (std::size_t i = lid; i < dim; i += kWgSize) {
                        const float v = xr[i];
                        sum_sq += v * v;
                    }
                }

                const float total_sq = sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
                const float inv_rms = sycl::rsqrt(total_sq / static_cast<float>(dim) + eps);
                const float scale_d = (dev_scalar != nullptr) ? dev_scalar[0] : 1.0f;

                if ((dim & 3u) == 0u) {
                    const std::size_t dim4 = dim >> 2;
                    const auto* xr4 = reinterpret_cast<const sycl::float4*>(xr);
                    const auto* rr4 = reinterpret_cast<const sycl::float4*>(rr);
                    auto* yr4 = reinterpret_cast<sycl::float4*>(yr);
                    const sycl::float4 sc4(scale_d);
                    if (weight != nullptr) {
                        const auto* w4 = reinterpret_cast<const sycl::float4*>(weight);
                        const sycl::float4 w_off(weight_offset);
                        for (std::size_t i = lid; i < dim4; i += kWgSize) {
                            const sycl::float4 normed = xr4[i] * inv_rms * (w4[i] + w_off);
                            yr4[i] = (rr4[i] + normed) * sc4;
                        }
                    } else {
                        for (std::size_t i = lid; i < dim4; i += kWgSize) {
                            const sycl::float4 normed = xr4[i] * inv_rms;
                            yr4[i] = (rr4[i] + normed) * sc4;
                        }
                    }
                } else {
                    for (std::size_t i = lid; i < dim; i += kWgSize) {
                        const float wv = (weight != nullptr) ? (weight[i] + weight_offset) : 1.0f;
                        yr[i] = (rr[i] + xr[i] * inv_rms * wv) * scale_d;
                    }
                }
            });
    });
}

sycl::event apply_logit_penalties_f32(
    sycl::queue& q,
    float* logits,
    const std::int32_t* unique_ids,
    std::size_t n_unique,
    std::size_t vocab_size,
    float repetition_penalty,
    float presence_penalty) {
    if (n_unique == 0 || (repetition_penalty == 1.0f && presence_penalty == 0.0f)) {
        return sycl::event{};
    }
    constexpr std::size_t kWg = 256;
    const std::size_t grid = ((n_unique + kWg - 1) / kWg) * kWg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(grid), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t idx = item.get_global_linear_id();
                if (idx >= n_unique) return;
                const std::int32_t tid = unique_ids[idx];
                if (tid < 0 || static_cast<std::size_t>(tid) >= vocab_size) return;
                float v = logits[tid];
                if (repetition_penalty != 1.0f) {
                    v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
                }
                if (presence_penalty != 0.0f) {
                    v -= presence_penalty;
                }
                logits[tid] = v;
            });
    });
}

sycl::event logits_argmax_and_filter_f32(
    sycl::queue& q,
    const float* logits,
    std::size_t vocab_size,
    float max_cutoff_delta,
    std::size_t target_min_cands,
    std::size_t max_cands,
    float* block_max_scratch,
    std::int32_t* block_id_scratch,
    std::uint32_t* hist_scratch,
    float* dev_cand_vals,
    std::int32_t* dev_cand_ids,
    std::uint32_t* dev_cand_count,
    float* out_max_val,
    std::int32_t* out_argmax_id,
    float* out_chosen_cutoff,
    std::uint32_t* out_cand_count) {
    if (vocab_size == 0) return sycl::event{};

    constexpr std::size_t kNumBlocks = 64;
    constexpr std::size_t kWgSize = 256;
    constexpr std::size_t kHistBins = 128;

    // Stage 1: 64 WGs x 256 threads find per-block max + argmax via coalesced float4 reads
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_val(sycl::range<1>(kWgSize), h);
        sycl::local_accessor<std::int32_t, 1> smem_id(sycl::range<1>(kWgSize), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kNumBlocks * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t bid = item.get_group_linear_id();
                const std::size_t lid = item.get_local_linear_id();
                const std::size_t stride = kNumBlocks * kWgSize;

                float best_v = -std::numeric_limits<float>::infinity();
                std::int32_t best_id = 0;

                const std::size_t v4 = vocab_size >> 2;
                const auto* l4 = reinterpret_cast<const sycl::float4*>(logits);
                for (std::size_t i = bid * kWgSize + lid; i < v4; i += stride) {
                    const sycl::float4 v = l4[i];
                    const std::int32_t base = static_cast<std::int32_t>(i << 2);
                    if (v.x() > best_v) { best_v = v.x(); best_id = base + 0; }
                    if (v.y() > best_v) { best_v = v.y(); best_id = base + 1; }
                    if (v.z() > best_v) { best_v = v.z(); best_id = base + 2; }
                    if (v.w() > best_v) { best_v = v.w(); best_id = base + 3; }
                }
                if (bid == 0) {
                    for (std::size_t i = (v4 << 2) + lid; i < vocab_size; i += kWgSize) {
                        const float v = logits[i];
                        if (v > best_v) { best_v = v; best_id = static_cast<std::int32_t>(i); }
                    }
                }

                smem_val[lid] = best_v;
                smem_id[lid] = best_id;
                sycl::group_barrier(item.get_group());

                for (std::size_t off = kWgSize >> 1; off > 0; off >>= 1) {
                    if (lid < off) {
                        const float rv = smem_val[lid + off];
                        const std::int32_t rid = smem_id[lid + off];
                        if (rv > smem_val[lid] || (rv == smem_val[lid] && rid < smem_id[lid])) {
                            smem_val[lid] = rv;
                            smem_id[lid] = rid;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (lid == 0) {
                    block_max_scratch[bid] = smem_val[0];
                    block_id_scratch[bid] = smem_id[0];
                }
            });
    });

    // Stage 2: 1 WG reduces 64 blocks -> global max + argmax + zeroes Device hist/count
    const bool do_filter =
        (max_cutoff_delta > 0.0f && hist_scratch != nullptr && dev_cand_vals != nullptr &&
         dev_cand_ids != nullptr && dev_cand_count != nullptr && out_chosen_cutoff != nullptr &&
         out_cand_count != nullptr && max_cands > 0);

    sycl::event ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem_val(sycl::range<1>(kNumBlocks), h);
        sycl::local_accessor<std::int32_t, 1> smem_id(sycl::range<1>(kNumBlocks), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kHistBins), sycl::range<1>(kHistBins)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if (do_filter) {
                    hist_scratch[lid] = 0u;
                }
                if (lid < kNumBlocks) {
                    smem_val[lid] = block_max_scratch[lid];
                    smem_id[lid] = block_id_scratch[lid];
                }
                sycl::group_barrier(item.get_group());

                for (std::size_t off = kNumBlocks >> 1; off > 0; off >>= 1) {
                    if (lid < off) {
                        const float rv = smem_val[lid + off];
                        const std::int32_t rid = smem_id[lid + off];
                        if (rv > smem_val[lid] || (rv == smem_val[lid] && rid < smem_id[lid])) {
                            smem_val[lid] = rv;
                            smem_id[lid] = rid;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (lid == 0) {
                    out_max_val[0] = smem_val[0];
                    out_argmax_id[0] = smem_id[0];
                    if (do_filter) {
                        dev_cand_count[0] = 0u;
                        out_cand_count[0] = 0u;
                    }
                }
            });
    });

    if (!do_filter) {
        return ev;
    }

    // Stage 3: 128-bin SLM-aggregated histogram of delta = (max_val - logit) in [0, max_cutoff_delta]
    const float bin_scale = static_cast<float>(kHistBins - 1) / max_cutoff_delta;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<std::uint32_t, 1> slm_hist(sycl::range<1>(kHistBins), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kNumBlocks * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if (lid < kHistBins) slm_hist[lid] = 0u;
                sycl::group_barrier(item.get_group());

                const float max_v = out_max_val[0];
                const float min_v = max_v - max_cutoff_delta;
                const std::size_t gid = item.get_global_linear_id();
                const std::size_t stride = kNumBlocks * kWgSize;

                auto bin_one = [&](float v) {
                    if (v >= min_v) {
                        const float d = sycl::fmax(0.0f, max_v - v);
                        const std::size_t bi = static_cast<std::size_t>(d * bin_scale);
                        const std::size_t b = (bi < kHistBins) ? bi : (kHistBins - 1);
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
                            href(slm_hist[b]);
                        href.fetch_add(1u);
                    }
                };

                const std::size_t v4 = vocab_size >> 2;
                const auto* l4 = reinterpret_cast<const sycl::float4*>(logits);
                for (std::size_t i = gid; i < v4; i += stride) {
                    const sycl::float4 v = l4[i];
                    if (sycl::fmax(sycl::fmax(v.x(), v.y()), sycl::fmax(v.z(), v.w())) >= min_v) {
                        bin_one(v.x());
                        bin_one(v.y());
                        bin_one(v.z());
                        bin_one(v.w());
                    }
                }
                if (gid < (vocab_size & 3u)) {
                    bin_one(logits[(v4 << 2) + gid]);
                }

                sycl::group_barrier(item.get_group());
                if (lid < kHistBins) {
                    const std::uint32_t c = slm_hist[lid];
                    if (c > 0u) {
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>
                            gref(hist_scratch[lid]);
                        gref.fetch_add(c);
                    }
                }
            });
    });

    // Stage 3b: Pick tightest threshold covering >= target_min_cands while staying <= max_cands!
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            const float bin_width = max_cutoff_delta / static_cast<float>(kHistBins - 1);
            std::uint32_t cum = 0u;
            float chosen = max_cutoff_delta;
            for (std::size_t b = 0; b < kHistBins; ++b) {
                const std::uint32_t next_cum = cum + hist_scratch[b];
                if (next_cum > max_cands && cum >= target_min_cands) {
                    chosen = static_cast<float>(b) * bin_width;
                    break;
                }
                cum = next_cum;
                if (cum >= target_min_cands && (b + 1 < kHistBins) && (cum + hist_scratch[b + 1] > max_cands)) {
                    chosen = static_cast<float>(b + 1) * bin_width;
                    break;
                }
                // If target_min_cands is already safely exceeded (e.g. top_k=40 and cum >= 256), stop early!
                if (target_min_cands > 0 && cum >= std::max<std::size_t>(target_min_cands, 256)) {
                    chosen = static_cast<float>(b + 1) * bin_width;
                    break;
                }
            }
            out_chosen_cutoff[0] = sycl::fmin(chosen, max_cutoff_delta);
        });
    });

    // Stage 4: Gather only the winning candidates (typically 64..512!) into Device memory via SLM buffering
    // -> AT MOST 64 fast Device atomics (ZERO USM Shared atomics!)
    q.submit([&](sycl::handler& h) {
        constexpr std::size_t kLocalCap = 256;
        sycl::local_accessor<float, 1> l_vals(sycl::range<1>(kLocalCap), h);
        sycl::local_accessor<std::int32_t, 1> l_ids(sycl::range<1>(kLocalCap), h);
        sycl::local_accessor<std::uint32_t, 1> l_meta(sycl::range<1>(2), h);  // [0]=l_cnt, [1]=g_base

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kNumBlocks * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                if (lid == 0) l_meta[0] = 0u;
                sycl::group_barrier(item.get_group());

                const float thresh = out_max_val[0] - out_chosen_cutoff[0];
                const std::size_t gid = item.get_global_linear_id();
                const std::size_t stride = kNumBlocks * kWgSize;

                auto push_local = [&](float v, std::int32_t id) {
                    sycl::atomic_ref<
                        std::uint32_t,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope::work_group,
                        sycl::access::address_space::local_space>
                        lref(l_meta[0]);
                    const std::uint32_t lslot = lref.fetch_add(1u);
                    if (lslot < kLocalCap) {
                        l_vals[lslot] = v;
                        l_ids[lslot] = id;
                    } else {
                        // Overflowed per-WG SLM cap: spill directly to Device atomic
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>
                            gref(dev_cand_count[0]);
                        const std::uint32_t gslot = gref.fetch_add(1u);
                        if (gslot < max_cands) {
                            dev_cand_vals[gslot] = v;
                            dev_cand_ids[gslot] = id;
                        }
                    }
                };

                const std::size_t v4 = vocab_size >> 2;
                const auto* l4 = reinterpret_cast<const sycl::float4*>(logits);
                for (std::size_t i = gid; i < v4; i += stride) {
                    const sycl::float4 v = l4[i];
                    if (sycl::fmax(sycl::fmax(v.x(), v.y()), sycl::fmax(v.z(), v.w())) >= thresh) {
                        const std::int32_t base = static_cast<std::int32_t>(i << 2);
                        if (v.x() >= thresh) push_local(v.x(), base + 0);
                        if (v.y() >= thresh) push_local(v.y(), base + 1);
                        if (v.z() >= thresh) push_local(v.z(), base + 2);
                        if (v.w() >= thresh) push_local(v.w(), base + 3);
                    }
                }
                if (gid < (vocab_size & 3u)) {
                    const std::size_t idx = (v4 << 2) + gid;
                    const float v = logits[idx];
                    if (v >= thresh) push_local(v, static_cast<std::int32_t>(idx));
                }

                sycl::group_barrier(item.get_group());
                const std::uint32_t l_cnt =
                    (l_meta[0] < static_cast<std::uint32_t>(kLocalCap))
                        ? l_meta[0]
                        : static_cast<std::uint32_t>(kLocalCap);
                if (l_cnt > 0u) {
                    if (lid == 0) {
                        sycl::atomic_ref<
                            std::uint32_t,
                            sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>
                            gref(dev_cand_count[0]);
                        l_meta[1] = gref.fetch_add(l_cnt);
                    }
                    sycl::group_barrier(item.get_group());
                    const std::uint32_t g_base = l_meta[1];
                    if (lid < l_cnt) {
                        const std::uint32_t dst = g_base + static_cast<std::uint32_t>(lid);
                        if (dst < max_cands) {
                            dev_cand_vals[dst] = l_vals[lid];
                            dev_cand_ids[dst] = l_ids[lid];
                        }
                    }
                }
            });
    });

    // Publish final count to USM Shared (1 uint32 = 4 bytes!)
    return q.memcpy(out_cand_count, dev_cand_count, sizeof(std::uint32_t));
}

}  // namespace iearc::kernels
