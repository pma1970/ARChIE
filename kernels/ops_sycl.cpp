#include "kernels/ops_sycl.hpp"

#include <cmath>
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
    const float* rope_freqs) {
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
                    float inv_freq = sycl::pow(
                        freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                    if (rope_freqs != nullptr) {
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
                    const float s = sycl::sincos(angle, &c);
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
    std::size_t kv_ring_size) {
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
                    float inv_freq = sycl::pow(
                        freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                    if (rope_freqs != nullptr) {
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
                    const float s = sycl::sincos(angle, &c);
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
    const std::size_t global = ((n + kWgSize - 1) / kWgSize) * kWgSize;
    const float inv_cap = 1.0f / cap;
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

}  // namespace iearc::kernels
