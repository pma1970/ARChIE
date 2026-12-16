#pragma once

#include "core/tensor.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace iearc::ref {

// Standard / offset RMSNorm over [rows, dim]
inline void rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    std::size_t rows,
    std::size_t dim,
    float eps,
    float weight_offset = 0.0f) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float* yr = out + r * dim;
        double sum_sq = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
        for (std::size_t i = 0; i < dim; ++i) {
            yr[i] = xr[i] * inv_rms * (weight[i] + weight_offset);
        }
    }
}

// SwiGLU: out[i] = silu(gate[i]) * up[i]
inline void swiglu_f32(const float* gate, const float* up, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

// Residual add: out[i] = a[i] + b[i]
inline void add_residual_f32(const float* a, const float* b, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

// Partial RoPE (NeoX half-split convention used by Qwen2/3/3.5/4) with optional per-head RMSNorm.
// Input/Output layout: [n_tokens, n_heads, head_dim]
// Only the first `rope_dim` elements of each head are rotated; elements [rope_dim .. head_dim-1] pass through.
inline void partial_rope_f32(
    const float* in,
    const float* head_norm_w,  // nullable; if non-null, RMSNorm applied per head before RoPE
    float* out,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_heads,
    std::size_t head_dim,
    std::size_t rope_dim,
    float freq_base,
    float rms_eps,
    float norm_weight_offset = 0.0f) {
    const std::size_t half_rope = rope_dim / 2;
    std::vector<float> tmp(head_dim);

    for (std::size_t t = 0; t < n_tokens; ++t) {
        const float pos = static_cast<float>(positions[t]);
        for (std::size_t h = 0; h < n_heads; ++h) {
            const float* src = in + (t * n_heads + h) * head_dim;
            float* dst = out + (t * n_heads + h) * head_dim;

            if (head_norm_w != nullptr) {
                double sum_sq = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    sum_sq += static_cast<double>(src[d]) * static_cast<double>(src[d]);
                }
                const float inv_rms =
                    1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(head_dim)) + rms_eps);
                for (std::size_t d = 0; d < head_dim; ++d) {
                    tmp[d] = src[d] * inv_rms * (head_norm_w[d] + norm_weight_offset);
                }
            } else {
                std::copy(src, src + head_dim, tmp.begin());
            }

            // NeoX split rotation on [0 .. rope_dim)
            for (std::size_t i = 0; i < half_rope; ++i) {
                const float inv_freq = std::pow(
                    freq_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
                const float angle = pos * inv_freq;
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const float x0 = tmp[i];
                const float x1 = tmp[i + half_rope];
                dst[i] = x0 * c - x1 * s;
                dst[i + half_rope] = x0 * s + x1 * c;
            }
            for (std::size_t d = rope_dim; d < head_dim; ++d) {
                dst[d] = tmp[d];
            }
        }
    }
}

// Reference FP32 GEMM against Q4_ARC_G32 or Q4_ARC_G128 weights:
//   X: [M, K] (row-major FP32)
//   W: [N, K] (row-major Q4_ARC)
//   Y: [M, N] (row-major FP32) = X * W^T
inline void gemm_q4_arc_f32(
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    std::vector<float> w_f32;
    dequantize_q4_arc_cpu(W, w_f32);

    for (std::size_t m = 0; m < M; ++m) {
        const float* xm = X + m * K;
        float* ym = Y + m * N;
        for (std::size_t n = 0; n < N; ++n) {
            const float* wn = w_f32.data() + n * K;
            double acc = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
            }
            ym[n] = static_cast<float>(acc);
        }
    }
}

// Reference FP32 GEMM against FP16 weights:
//   X: [M, K] FP32, W: [N, K] FP16, Y: [M, N] FP32 = X * W^T
inline void gemm_fp16_f32(
    const float* X,
    const sycl::half* W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    for (std::size_t m = 0; m < M; ++m) {
        const float* xm = X + m * K;
        float* ym = Y + m * N;
        for (std::size_t n = 0; n < N; ++n) {
            const sycl::half* wn = W + n * K;
            double acc = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                acc += static_cast<double>(xm[k]) * static_cast<double>(static_cast<float>(wn[k]));
            }
            ym[n] = static_cast<float>(acc);
        }
    }
}

// Reference Causal GQA Attention with FP16 KV Cache and optional Qwen3.5/4 output gate.
//   Q:       [n_tokens, n_q_heads, head_dim] (with stride `q_head_stride` between heads)
//   gate:    nullable, [n_tokens, n_q_heads, head_dim] (with stride `gate_head_stride`)
//   K_cache: [max_seq_len, n_kv_heads, head_dim] (FP16)
//   V_cache: [max_seq_len, n_kv_heads, head_dim] (FP16)
//   out:     [n_tokens, n_q_heads, head_dim] (FP32)
inline void attention_gqa_causal_f32(
    const float* Q,
    const float* out_gate,
    const sycl::half* K_cache,
    const sycl::half* V_cache,
    float* out,
    const std::int32_t* positions,
    std::size_t n_tokens,
    std::size_t n_q_heads,
    std::size_t n_kv_heads,
    std::size_t head_dim,
    float scale,
    std::size_t q_head_stride = 0,
    std::size_t gate_head_stride = 0) {
    if (q_head_stride == 0) q_head_stride = head_dim;
    if (gate_head_stride == 0) gate_head_stride = head_dim;
    const std::size_t gqa_ratio = n_q_heads / n_kv_heads;
    const std::size_t q_tok_stride = n_q_heads * q_head_stride;
    const std::size_t g_tok_stride = n_q_heads * gate_head_stride;

    std::vector<double> scores;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const std::size_t kv_len = static_cast<std::size_t>(positions[t]) + 1;
        scores.resize(kv_len);
        for (std::size_t h = 0; h < n_q_heads; ++h) {
            const std::size_t kvh = h / gqa_ratio;
            const float* qh = Q + t * q_tok_stride + h * q_head_stride;

            double max_s = -1e300;
            for (std::size_t p = 0; p < kv_len; ++p) {
                const sycl::half* kh = K_cache + (p * n_kv_heads + kvh) * head_dim;
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(static_cast<float>(kh[d]));
                }
                const double s = dot * static_cast<double>(scale);
                scores[p] = s;
                if (s > max_s) max_s = s;
            }

            double sum_exp = 0.0;
            for (std::size_t p = 0; p < kv_len; ++p) {
                scores[p] = std::exp(scores[p] - max_s);
                sum_exp += scores[p];
            }

            float* oh = out + (t * n_q_heads + h) * head_dim;
            const float* gh = out_gate ? (out_gate + t * g_tok_stride + h * gate_head_stride) : nullptr;
            for (std::size_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (std::size_t p = 0; p < kv_len; ++p) {
                    const sycl::half* vh = V_cache + (p * n_kv_heads + kvh) * head_dim;
                    acc += (scores[p] / sum_exp) * static_cast<double>(static_cast<float>(vh[d]));
                }
                float val = static_cast<float>(acc);
                if (gh != nullptr) {
                    const float g = gh[d];
                    val *= 1.0f / (1.0f + std::exp(-g));
                }
                oh[d] = val;
            }
        }
    }
}

// Reference Causal Depthwise Conv1D (kernel_size=4) + SiLU with in-place state update.
//   in_qkv:     [n_tokens, channels] (FP32)
//   conv_w:     [channels, 4] (row-major; matches GGUF dims=[4, 8192] reversed -> [8192, 4]!)
//   conv_state: [3, channels] (last 3 pre-conv tokens: oldest=0, newest=2)
//   out_qkv:    [n_tokens, channels] (FP32, after SiLU)
inline void causal_conv1d_silu_f32(
    const float* in_qkv,
    const float* conv_w,
    float* conv_state,
    float* out_qkv,
    std::size_t n_tokens,
    std::size_t channels) {
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const float* xt = in_qkv + t * channels;
        float* yt = out_qkv + t * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            const float s0 = conv_state[0 * channels + c];
            const float s1 = conv_state[1 * channels + c];
            const float s2 = conv_state[2 * channels + c];
            const float s3 = xt[c];
            const float* wc = conv_w + c * 4;
            const float v = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * s3;
            yt[c] = v / (1.0f + std::exp(-v));

            conv_state[0 * channels + c] = s1;
            conv_state[1 * channels + c] = s2;
            conv_state[2 * channels + c] = s3;
        }
    }
}

// Reference Gated DeltaNet recurrence + fused Gated RMSNorm output (Qwen 3.5 / Qwen 4).
//   qkv_conv: [n_tokens, q_dim + k_dim + v_dim] (after conv1d+SiLU)
//             where q_dim = k_dim = n_qk_heads * head_dim, v_dim = n_v_heads * head_dim
//   z_gate:   [n_tokens, n_v_heads * head_dim] (output gate from attn_gate)
//   alpha:    [n_tokens, n_v_heads] (raw alpha projection)
//   beta_raw: [n_tokens, n_v_heads] (raw beta projection)
//   dt_bias:  [n_v_heads]
//   ssm_a:    [n_v_heads] (negative decay scale, e.g. -exp(A_log))
//   ssm_norm: [head_dim] (per-head RMSNorm weight)
//   state:    [n_v_heads, head_dim (dv), head_dim (dk)] (updated in-place!)
//   out:      [n_tokens, n_v_heads * head_dim]
inline void gated_deltanet_f32(
    const float* qkv_conv,
    const float* z_gate,
    const float* alpha,
    const float* beta_raw,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm,
    float* state,
    float* out,
    std::size_t n_tokens,
    std::size_t n_qk_heads,
    std::size_t n_v_heads,
    std::size_t head_dim,
    float eps,
    float norm_weight_offset = 0.0f) {
    const std::size_t q_dim = n_qk_heads * head_dim;
    const std::size_t k_dim = n_qk_heads * head_dim;
    const std::size_t v_dim = n_v_heads * head_dim;
    const std::size_t qkv_stride = q_dim + k_dim + v_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> qn(head_dim), kn(head_dim), o_head(head_dim);

    for (std::size_t t = 0; t < n_tokens; ++t) {
        const float* qkv = qkv_conv + t * qkv_stride;
        const float* q_all = qkv;
        const float* k_all = qkv + q_dim;
        const float* v_all = qkv + q_dim + k_dim;
        const float* z_all = z_gate + t * v_dim;
        float* o_all = out + t * v_dim;

        for (std::size_t hv = 0; hv < n_v_heads; ++hv) {
            const std::size_t hqk = hv % n_qk_heads;
            const float* q_raw = q_all + hqk * head_dim;
            const float* k_raw = k_all + hqk * head_dim;
            const float* v_vec = v_all + hv * head_dim;
            const float* z_vec = z_all + hv * head_dim;
            float* o_vec = o_all + hv * head_dim;

            // L2 norm on Q and K + scale Q by 1/sqrt(head_dim)
            double q_sq = 0.0, k_sq = 0.0;
            for (std::size_t i = 0; i < head_dim; ++i) {
                q_sq += static_cast<double>(q_raw[i]) * static_cast<double>(q_raw[i]);
                k_sq += static_cast<double>(k_raw[i]) * static_cast<double>(k_raw[i]);
            }
            const float q_inv = q_scale / std::sqrt(static_cast<float>(q_sq) + eps);
            const float k_inv = 1.0f / std::sqrt(static_cast<float>(k_sq) + eps);
            for (std::size_t i = 0; i < head_dim; ++i) {
                qn[i] = q_raw[i] * q_inv;
                kn[i] = k_raw[i] * k_inv;
            }

            // Decay g = exp(softplus(alpha + dt_bias) * ssm_a) and beta = sigmoid(beta_raw)
            const float a_in = alpha[t * n_v_heads + hv] + dt_bias[hv];
            const float sp = (a_in > 20.0f) ? a_in : std::log1p(std::exp(a_in));
            const float g = std::exp(sp * ssm_a[hv]);
            const float beta = 1.0f / (1.0f + std::exp(-beta_raw[t * n_v_heads + hv]));

            float* S_head = state + hv * head_dim * head_dim;
            for (std::size_t j = 0; j < head_dim; ++j) {
                float* S_row = S_head + j * head_dim;
                double v_pred = 0.0;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    S_row[i] *= g;
                    v_pred += static_cast<double>(S_row[i]) * static_cast<double>(kn[i]);
                }
                const float delta = beta * (v_vec[j] - static_cast<float>(v_pred));
                double oj = 0.0;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    S_row[i] += kn[i] * delta;
                    oj += static_cast<double>(S_row[i]) * static_cast<double>(qn[i]);
                }
                o_head[j] = static_cast<float>(oj);
            }

            // Fused Gated RMSNorm: rmsnorm(o_head, ssm_norm) * silu(z_vec)
            double o_sq = 0.0;
            for (std::size_t j = 0; j < head_dim; ++j) {
                o_sq += static_cast<double>(o_head[j]) * static_cast<double>(o_head[j]);
            }
            const float o_inv_rms =
                1.0f / std::sqrt(static_cast<float>(o_sq / static_cast<double>(head_dim)) + eps);
            for (std::size_t j = 0; j < head_dim; ++j) {
                const float z = z_vec[j];
                const float silu_z = z / (1.0f + std::exp(-z));
                o_vec[j] = o_head[j] * o_inv_rms * (ssm_norm[j] + norm_weight_offset) * silu_z;
            }
        }
    }
}

}  // namespace iearc::ref
