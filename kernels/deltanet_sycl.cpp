#include "kernels/deltanet_sycl.hpp"

#include <cmath>
#include <stdexcept>

namespace iearc::kernels {

sycl::event causal_conv1d_silu_f32(
    sycl::queue& q,
    const float* in_qkv,
    const float* conv_w,
    float* conv_state,
    float* out_qkv,
    std::size_t n_tokens,
    std::size_t channels,
    float* conv_history) {
    if (n_tokens == 0 || channels == 0) {
        return sycl::event{};
    }

    constexpr std::size_t kWgSize = 256;
    const std::size_t global = ((channels + kWgSize - 1) / kWgSize) * kWgSize;

    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t c = item.get_global_linear_id();
                if (c >= channels) return;

                // Load state & 4-tap conv weights once into registers
                float s0 = conv_state[0 * channels + c];
                float s1 = conv_state[1 * channels + c];
                float s2 = conv_state[2 * channels + c];
                const sycl::float4 w = reinterpret_cast<const sycl::float4*>(conv_w)[c];

                for (std::size_t t = 0; t < n_tokens; ++t) {
                    const float s3 = in_qkv[t * channels + c];
                    const float v = sycl::fma(w.w(), s3,
                                    sycl::fma(w.z(), s2,
                                    sycl::fma(w.y(), s1, w.x() * s0)));
                    out_qkv[t * channels + c] = v / (1.0f + sycl::exp(-v));
                    s0 = s1;
                    s1 = s2;
                    s2 = s3;
                    if (conv_history != nullptr && t + 1 < n_tokens) {
                        float* dst = conv_history + t * 3 * channels;
                        dst[0 * channels + c] = s0;
                        dst[1 * channels + c] = s1;
                        dst[2 * channels + c] = s2;
                    }
                }

                conv_state[0 * channels + c] = s0;
                conv_state[1 * channels + c] = s1;
                conv_state[2 * channels + c] = s2;
            });
    });
}

sycl::event gated_deltanet_step_f32(
    sycl::queue& q,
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
    float norm_weight_offset,
    float* state_history,
    bool use_sigmoid_gate) {
    if (n_tokens == 0 || n_v_heads == 0) {
        return sycl::event{};
    }
    if (head_dim != 128) {
        throw std::invalid_argument("gated_deltanet_step_f32: currently specialized for head_dim == 128 (Qwen3.5/Qwen4).");
    }
    if (n_qk_heads == 0 || (n_v_heads % n_qk_heads) != 0) {
        throw std::invalid_argument("gated_deltanet_step_f32: n_v_heads must be divisible by n_qk_heads.");
    }

    // 1 work-group per V-head (32 WGs for Qwen3.5/Qwen4) x 512 work-items (32 SIMD16 sub-groups)
    // = 1024 concurrent sub-groups on Arc B390 (960 HW threads -> 100% EU saturation!).
    // Each SIMD16 sub-group owns 4 rows of S[hv, 128, 128], holding all 4*8 = 32 floats/lane
    // in float4 GRF registers across the entire n_tokens chunk!
    constexpr std::size_t kHeadDim = 128;
    constexpr std::size_t kSgSize = 16;
    constexpr std::size_t kSgsPerWg = 32;
    constexpr std::size_t kWgSize = kSgSize * kSgsPerWg;  // 512
    constexpr int kRowsPerSg = static_cast<int>(kHeadDim / kSgsPerWg);  // 4

    const std::size_t q_dim = n_qk_heads * kHeadDim;
    const std::size_t k_dim = n_qk_heads * kHeadDim;
    const std::size_t v_dim = n_v_heads * kHeadDim;
    const std::size_t qkv_stride = q_dim + k_dim + v_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> q_slm(sycl::range<1>(kHeadDim), h);
        sycl::local_accessor<float, 1> k_slm(sycl::range<1>(kHeadDim), h);
        sycl::local_accessor<float, 1> o_slm(sycl::range<1>(kHeadDim), h);
        sycl::local_accessor<float, 1> norm_slm(sycl::range<1>(kHeadDim), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_v_heads * kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t hv = item.get_group_linear_id();
                // GGUF qwen35/qwen4 stores V heads in tiled groups of n_qk_heads: (hv % n_qk_heads)
                const std::size_t hqk = hv % n_qk_heads;
                const std::size_t lid = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t lane = sg.get_local_linear_id();

                // Cache ssm_norm weights once into SLM
                if (lid < kHeadDim) {
                    norm_slm[lid] = ssm_norm[lid] + norm_weight_offset;
                }

                // Load this sub-group's 4 rows of S[hv, 128, 128] ONCE into float4 registers!
                float* S_head = state + hv * kHeadDim * kHeadDim;
                sycl::float4 s_lo[kRowsPerSg];
                sycl::float4 s_hi[kRowsPerSg];
                #pragma unroll
                for (int r = 0; r < kRowsPerSg; ++r) {
                    const std::size_t j = sg_id * kRowsPerSg + r;
                    const auto* row4 = reinterpret_cast<const sycl::float4*>(S_head + j * kHeadDim);
                    s_lo[r] = row4[lane];
                    s_hi[r] = row4[lane + kSgSize];
                }

                const float dt_b = dt_bias[hv];
                const float a_val = ssm_a[hv];

                float* q_slm_ptr = q_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* k_slm_ptr = k_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (std::size_t t = 0; t < n_tokens; ++t) {
                    const float* qkv = qkv_conv + t * qkv_stride;
                    const float* q_raw = qkv + hqk * kHeadDim;
                    const float* k_raw = qkv + q_dim + hqk * kHeadDim;
                    const float* v_vec = qkv + q_dim + k_dim + hv * kHeadDim;
                    const float* z_vec = z_gate + t * v_dim + hv * kHeadDim;
                    float* o_out = out + t * v_dim + hv * kHeadDim;

                    // 1) Cooperative L2-norm of Q and K in SLM
                    float q_sq_part = 0.0f;
                    float k_sq_part = 0.0f;
                    if (lid < kHeadDim) {
                        const float qv = q_raw[lid];
                        const float kv = k_raw[lid];
                        q_slm_ptr[lid] = qv;
                        k_slm_ptr[lid] = kv;
                        q_sq_part = qv * qv;
                        k_sq_part = kv * kv;
                    }
                    const float q_sq = sycl::reduce_over_group(item.get_group(), q_sq_part, sycl::plus<float>());
                    const float k_sq = sycl::reduce_over_group(item.get_group(), k_sq_part, sycl::plus<float>());
                    if (lid < kHeadDim) {
                        q_slm_ptr[lid] *= q_scale * sycl::rsqrt(q_sq + eps);
                        k_slm_ptr[lid] *= sycl::rsqrt(k_sq + eps);
                    }
                    sycl::group_barrier(item.get_group());

                    // 2) Load normalized q, k as coalesced float4 from SLM
                    const sycl::float4 q_lo = reinterpret_cast<const sycl::float4*>(q_slm_ptr)[lane];
                    const sycl::float4 q_hi = reinterpret_cast<const sycl::float4*>(q_slm_ptr)[lane + kSgSize];
                    const sycl::float4 k_lo = reinterpret_cast<const sycl::float4*>(k_slm_ptr)[lane];
                    const sycl::float4 k_hi = reinterpret_cast<const sycl::float4*>(k_slm_ptr)[lane + kSgSize];

                    const float a_in = alpha[t * n_v_heads + hv] + dt_b;
                    const float sp = (a_in > 20.0f) ? a_in : sycl::log1p(sycl::exp(a_in));
                    const float g = sycl::exp(sp * a_val);
                    const float beta = 1.0f / (1.0f + sycl::exp(-beta_raw[t * n_v_heads + hv]));

                    const sycl::float4 g4(g);

                    // 3) Register-resident Delta Rule state update + output readout for all 4 rows
                    #pragma unroll
                    for (int r = 0; r < kRowsPerSg; ++r) {
                        const std::size_t j = sg_id * kRowsPerSg + r;

                        s_lo[r] = s_lo[r] * g4;
                        s_hi[r] = s_hi[r] * g4;

                        const sycl::float4 vp_lo = s_lo[r] * k_lo;
                        const sycl::float4 vp_hi = s_hi[r] * k_hi;
                        const float vp_part =
                            (vp_lo.x() + vp_lo.y() + vp_lo.z() + vp_lo.w()) +
                            (vp_hi.x() + vp_hi.y() + vp_hi.z() + vp_hi.w());
                        const float v_pred = sycl::reduce_over_group(sg, vp_part, sycl::plus<float>());

                        const float delta = beta * (v_vec[j] - v_pred);
                        const sycl::float4 d4(delta);
                        s_lo[r] = sycl::fma(k_lo, d4, s_lo[r]);
                        s_hi[r] = sycl::fma(k_hi, d4, s_hi[r]);

                        const sycl::float4 o_lo = s_lo[r] * q_lo;
                        const sycl::float4 o_hi = s_hi[r] * q_hi;
                        const float o_part =
                            (o_lo.x() + o_lo.y() + o_lo.z() + o_lo.w()) +
                            (o_hi.x() + o_hi.y() + o_hi.z() + o_hi.w());
                        const float oj = sycl::reduce_over_group(sg, o_part, sycl::plus<float>());
                        if (lane == 0) {
                            o_slm[j] = oj;
                        }
                    }

                    sycl::group_barrier(item.get_group());

                    // 4) Fused Gated RMSNorm output: rmsnorm(o_slm, norm_slm) * silu(z_vec)
                    float o_sq_part = 0.0f;
                    if (lid < kHeadDim) {
                        const float ov = o_slm[lid];
                        o_sq_part = ov * ov;
                    }
                    const float o_sq = sycl::reduce_over_group(item.get_group(), o_sq_part, sycl::plus<float>());
                    if (lid < kHeadDim) {
                        const float o_inv_rms = sycl::rsqrt(o_sq / static_cast<float>(kHeadDim) + eps);
                        const float z = z_vec[lid];
                        const float sig_z = 1.0f / (1.0f + sycl::exp(-z));
                        const float gate_z = use_sigmoid_gate ? sig_z : (z * sig_z);
                        o_out[lid] = o_slm[lid] * o_inv_rms * norm_slm[lid] * gate_z;
                    }

                    // Optional per-token checkpoint dump directly from registers (speculative rollback)
                    if (state_history != nullptr && t + 1 < n_tokens) {
                        float* hist_head =
                            state_history + (t * n_v_heads + hv) * kHeadDim * kHeadDim;
                        #pragma unroll
                        for (int r = 0; r < kRowsPerSg; ++r) {
                            const std::size_t j = sg_id * kRowsPerSg + r;
                            auto* row4 = reinterpret_cast<sycl::float4*>(hist_head + j * kHeadDim);
                            row4[lane] = s_lo[r];
                            row4[lane + kSgSize] = s_hi[r];
                        }
                    }

                    sycl::group_barrier(item.get_group());
                }

                // Store updated state S[hv, 128, 128] back to global memory ONCE!
                #pragma unroll
                for (int r = 0; r < kRowsPerSg; ++r) {
                    const std::size_t j = sg_id * kRowsPerSg + r;
                    auto* row4 = reinterpret_cast<sycl::float4*>(S_head + j * kHeadDim);
                    row4[lane] = s_lo[r];
                    row4[lane + kSgSize] = s_hi[r];
                }
            });
    });
}

}  // namespace iearc::kernels
