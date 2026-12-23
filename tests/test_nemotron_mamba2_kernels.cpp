#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/mamba2_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "model/gpu_expert_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace iearc;

std::vector<std::uint8_t> pack_q4_g32(const std::vector<float>& w, std::size_t rows, std::size_t K) {
    const std::size_t qs_bytes = rows * (K / 2);
    const std::size_t qs_pad = (qs_bytes + 63u) & ~std::size_t{63u};
    const std::size_t n_sc = rows * (K / 32);
    const std::size_t total = (qs_pad + n_sc * 2 + 63u) & ~std::size_t{63u};
    std::vector<std::uint8_t> out(total, 0);
    auto* sc = reinterpret_cast<sycl::half*>(out.data() + qs_pad);

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t sb = 0; sb < K / 32; ++sb) {
            float amax = 0.0f;
            for (std::size_t j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(w[r * K + sb * 32 + j]));
            }
            const float d = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            const sycl::half d16 = static_cast<sycl::half>(d);
            sc[r * (K / 32) + sb] = d16;
            const float inv = (static_cast<float>(d16) > 0.0f) ? (1.0f / static_cast<float>(d16)) : 0.0f;
            for (std::size_t j = 0; j < 16; ++j) {
                const int q0 = std::clamp(static_cast<int>(std::lround(w[r * K + sb * 32 + j] * inv)) + 8, 0, 15);
                const int q1 = std::clamp(static_cast<int>(std::lround(w[r * K + sb * 32 + 16 + j] * inv)) + 8, 0, 15);
                out[r * (K / 2) + sb * 16 + j] = static_cast<std::uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }
    return out;
}

std::vector<float> dequant_q4_g32(const std::vector<std::uint8_t>& blob, std::size_t rows, std::size_t K) {
    const std::size_t qs_bytes = rows * (K / 2);
    const std::size_t qs_pad = (qs_bytes + 63u) & ~std::size_t{63u};
    const auto* sc = reinterpret_cast<const sycl::half*>(blob.data() + qs_pad);
    std::vector<float> out(rows * K);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t sb = 0; sb < K / 32; ++sb) {
            const float d = static_cast<float>(sc[r * (K / 32) + sb]);
            for (std::size_t j = 0; j < 16; ++j) {
                const std::uint8_t b = blob[r * (K / 2) + sb * 16 + j];
                out[r * K + sb * 32 + j] = static_cast<float>(static_cast<int>(b & 0xF) - 8) * d;
                out[r * K + sb * 32 + 16 + j] = static_cast<float>(static_cast<int>((b >> 4) & 0xF) - 8) * d;
            }
        }
    }
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

bool test_mamba2_pipeline(DeviceContext& ctx) {
    auto& q = ctx.queue();
    // Exact Nemotron-3-Nano Mamba-2 dimensions!
    constexpr std::size_t M = 5;
    constexpr std::size_t n_head = 64;
    constexpr std::size_t head_dim = 64;
    constexpr std::size_t d_inner = n_head * head_dim;  // 4096
    constexpr std::size_t n_group = 8;
    constexpr std::size_t d_state = 128;
    constexpr std::size_t d_conv = 4;
    constexpr std::size_t d_conv_ch = d_inner + 2 * n_group * d_state;        // 6144
    constexpr std::size_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;  // 10304
    constexpr std::size_t max_hist = 3;
    constexpr float eps = 1e-5f;

    std::vector<float> h_in(M * d_in_proj);
    for (std::size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = 0.25f * std::sin(static_cast<float>(i) * 0.013f + 0.1f);
    }
    std::vector<float> h_conv_st_init(3 * d_conv_ch);
    for (std::size_t i = 0; i < h_conv_st_init.size(); ++i) {
        h_conv_st_init[i] = 0.15f * std::cos(static_cast<float>(i) * 0.017f);
    }
    std::vector<float> h_conv_w(d_conv_ch * d_conv);
    for (std::size_t i = 0; i < h_conv_w.size(); ++i) {
        h_conv_w[i] = 0.3f * std::sin(static_cast<float>(i) * 0.07f);
    }
    std::vector<float> h_conv_b(d_conv_ch);
    for (std::size_t i = 0; i < d_conv_ch; ++i) {
        h_conv_b[i] = 0.05f * std::cos(static_cast<float>(i) * 0.03f);
    }
    std::vector<float> h_ssm_st_init(d_inner * d_state);
    for (std::size_t i = 0; i < h_ssm_st_init.size(); ++i) {
        h_ssm_st_init[i] = 0.05f * std::sin(static_cast<float>(i) * 0.009f);
    }
    std::vector<float> h_dt_b(n_head), h_a(n_head), h_d(n_head);
    for (std::size_t h = 0; h < n_head; ++h) {
        h_dt_b[h] = -0.5f + 0.03f * static_cast<float>(h);
        h_a[h] = -0.2f - 0.05f * static_cast<float>(h);  // negative decay!
        h_d[h] = 0.5f + 0.1f * std::sin(static_cast<float>(h));
    }
    std::vector<float> h_norm_w(d_inner);
    for (std::size_t i = 0; i < d_inner; ++i) {
        h_norm_w[i] = 0.8f + 0.2f * std::cos(static_cast<float>(i) * 0.011f);
    }

    // === CPU FP32 Reference ===
    std::vector<float> ref_conv_st = h_conv_st_init;
    std::vector<float> ref_xbc(M * d_conv_ch);
    std::vector<float> ref_conv_hist(max_hist * 3 * d_conv_ch, 0.0f);
    for (std::size_t t = 0; t < M; ++t) {
        for (std::size_t c = 0; c < d_conv_ch; ++c) {
            const float cur = h_in[t * d_in_proj + d_inner + c];
            const float acc = ref_conv_st[0 * d_conv_ch + c] * h_conv_w[c * 4 + 0] +
                              ref_conv_st[1 * d_conv_ch + c] * h_conv_w[c * 4 + 1] +
                              ref_conv_st[2 * d_conv_ch + c] * h_conv_w[c * 4 + 2] +
                              cur * h_conv_w[c * 4 + 3] + h_conv_b[c];
            ref_xbc[t * d_conv_ch + c] = acc / (1.0f + std::exp(-acc));
            ref_conv_st[0 * d_conv_ch + c] = ref_conv_st[1 * d_conv_ch + c];
            ref_conv_st[1 * d_conv_ch + c] = ref_conv_st[2 * d_conv_ch + c];
            ref_conv_st[2 * d_conv_ch + c] = cur;
            if (t < max_hist) {
                ref_conv_hist[(t * 3 + 0) * d_conv_ch + c] = ref_conv_st[0 * d_conv_ch + c];
                ref_conv_hist[(t * 3 + 1) * d_conv_ch + c] = ref_conv_st[1 * d_conv_ch + c];
                ref_conv_hist[(t * 3 + 2) * d_conv_ch + c] = ref_conv_st[2 * d_conv_ch + c];
            }
        }
    }

    std::vector<float> ref_ssm_st = h_ssm_st_init;
    std::vector<float> ref_y(M * d_inner, 0.0f);
    std::vector<float> ref_ssm_hist(max_hist * d_inner * d_state, 0.0f);
    for (std::size_t t = 0; t < M; ++t) {
        for (std::size_t h = 0; h < n_head; ++h) {
            const float u = h_in[t * d_in_proj + d_inner + d_conv_ch + h] + h_dt_b[h];
            const float dt_sp = (u > 20.0f) ? u : std::log1p(std::exp(u));
            const float dA = std::exp(dt_sp * h_a[h]);
            const std::size_t g = h / (n_head / n_group);
            for (std::size_t d = 0; d < head_dim; ++d) {
                const std::size_t hd = h * head_dim + d;
                const float x_val = ref_xbc[t * d_conv_ch + hd];
                const float x_dt = x_val * dt_sp;
                float y_ssm = 0.0f;
                for (std::size_t s = 0; s < d_state; ++s) {
                    const float b_v = ref_xbc[t * d_conv_ch + d_inner + g * d_state + s];
                    const float c_v = ref_xbc[t * d_conv_ch + d_inner + n_group * d_state + g * d_state + s];
                    float& st = ref_ssm_st[hd * d_state + s];
                    st = st * dA + b_v * x_dt;
                    y_ssm += st * c_v;
                }
                const float z_val = h_in[t * d_in_proj + hd];
                const float silu_z = z_val / (1.0f + std::exp(-z_val));
                ref_y[t * d_inner + hd] = (y_ssm + x_val * h_d[h]) * silu_z;
            }
        }
        if (t < max_hist) {
            std::memcpy(ref_ssm_hist.data() + t * d_inner * d_state,
                        ref_ssm_st.data(), d_inner * d_state * sizeof(float));
        }
    }

    // Grouped RMSNorm CPU reference
    const std::size_t g_sz = d_inner / n_group;
    for (std::size_t t = 0; t < M; ++t) {
        for (std::size_t g = 0; g < n_group; ++g) {
            float sq = 0.0f;
            for (std::size_t i = 0; i < g_sz; ++i) {
                const float v = ref_y[t * d_inner + g * g_sz + i];
                sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(sq / static_cast<float>(g_sz) + eps);
            for (std::size_t i = 0; i < g_sz; ++i) {
                ref_y[t * d_inner + g * g_sz + i] *= inv * h_norm_w[g * g_sz + i];
            }
        }
    }

    // === GPU SYCL Execution ===
    auto d_in = UsmBuffer::allocate(ctx, h_in.size() * 4, AllocKind::Device);
    auto d_conv_st = UsmBuffer::allocate(ctx, h_conv_st_init.size() * 4, AllocKind::Device);
    auto d_conv_w = UsmBuffer::allocate(ctx, h_conv_w.size() * 4, AllocKind::Device);
    auto d_conv_b = UsmBuffer::allocate(ctx, h_conv_b.size() * 4, AllocKind::Device);
    auto d_xbc = UsmBuffer::allocate(ctx, ref_xbc.size() * 4, AllocKind::Device);
    auto d_conv_hist = UsmBuffer::allocate(ctx, ref_conv_hist.size() * 4, AllocKind::Device);
    auto d_ssm_st = UsmBuffer::allocate(ctx, h_ssm_st_init.size() * 4, AllocKind::Device);
    auto d_dt_b = UsmBuffer::allocate(ctx, h_dt_b.size() * 4, AllocKind::Device);
    auto d_a = UsmBuffer::allocate(ctx, h_a.size() * 4, AllocKind::Device);
    auto d_d = UsmBuffer::allocate(ctx, h_d.size() * 4, AllocKind::Device);
    auto d_y = UsmBuffer::allocate(ctx, ref_y.size() * 4, AllocKind::Device);
    auto d_ssm_hist = UsmBuffer::allocate(ctx, ref_ssm_hist.size() * 4, AllocKind::Device);
    auto d_norm_w = UsmBuffer::allocate(ctx, h_norm_w.size() * 4, AllocKind::Device);

    q.memcpy(d_in.data(), h_in.data(), h_in.size() * 4);
    q.memcpy(d_conv_st.data(), h_conv_st_init.data(), h_conv_st_init.size() * 4);
    q.memcpy(d_conv_w.data(), h_conv_w.data(), h_conv_w.size() * 4);
    q.memcpy(d_conv_b.data(), h_conv_b.data(), h_conv_b.size() * 4);
    q.memcpy(d_ssm_st.data(), h_ssm_st_init.data(), h_ssm_st_init.size() * 4);
    q.memcpy(d_dt_b.data(), h_dt_b.data(), h_dt_b.size() * 4);
    q.memcpy(d_a.data(), h_a.data(), h_a.size() * 4);
    q.memcpy(d_d.data(), h_d.data(), h_d.size() * 4);
    q.memcpy(d_norm_w.data(), h_norm_w.data(), h_norm_w.size() * 4);

    kernels::mamba2_conv1d_silu_f32(
        q, d_in.as<float>(), d_conv_st.as<float>(), d_conv_w.as<float>(), d_conv_b.as<float>(),
        d_xbc.as<float>(), M, d_in_proj, d_inner, d_conv_ch, d_conv, d_conv_hist.as<float>(), max_hist);
    kernels::mamba2_ssm_scan_gated_f32(
        q, d_in.as<float>(), d_xbc.as<float>(), d_ssm_st.as<float>(),
        d_dt_b.as<float>(), d_a.as<float>(), d_d.as<float>(), d_y.as<float>(),
        M, d_in_proj, d_inner + d_conv_ch, d_conv_ch, n_head, head_dim, n_group, d_state,
        d_ssm_hist.as<float>(), max_hist);
    kernels::mamba2_grouped_rmsnorm_f32(
        q, d_y.as<float>(), d_norm_w.as<float>(), M, d_inner, n_group, eps);

    std::vector<float> gpu_xbc(ref_xbc.size());
    std::vector<float> gpu_conv_st(ref_conv_st.size());
    std::vector<float> gpu_conv_hist(ref_conv_hist.size());
    std::vector<float> gpu_ssm_st(ref_ssm_st.size());
    std::vector<float> gpu_ssm_hist(ref_ssm_hist.size());
    std::vector<float> gpu_y(ref_y.size());
    q.memcpy(gpu_xbc.data(), d_xbc.data(), gpu_xbc.size() * 4);
    q.memcpy(gpu_conv_st.data(), d_conv_st.data(), gpu_conv_st.size() * 4);
    q.memcpy(gpu_conv_hist.data(), d_conv_hist.data(), gpu_conv_hist.size() * 4);
    q.memcpy(gpu_ssm_st.data(), d_ssm_st.data(), gpu_ssm_st.size() * 4);
    q.memcpy(gpu_ssm_hist.data(), d_ssm_hist.data(), gpu_ssm_hist.size() * 4);
    q.memcpy(gpu_y.data(), d_y.data(), gpu_y.size() * 4);
    q.wait_and_throw();

    const float err_xbc = max_abs_diff(gpu_xbc, ref_xbc);
    const float err_cst = max_abs_diff(gpu_conv_st, ref_conv_st);
    const float err_ch = max_abs_diff(gpu_conv_hist, ref_conv_hist);
    const float err_sst = max_abs_diff(gpu_ssm_st, ref_ssm_st);
    const float err_sh = max_abs_diff(gpu_ssm_hist, ref_ssm_hist);
    const float err_y = max_abs_diff(gpu_y, ref_y);

    std::cout << "[PASS?] Mamba2 pipeline diffs: xbc=" << err_xbc
              << " conv_st=" << err_cst << " conv_hist=" << err_ch
              << " ssm_st=" << err_sst << " ssm_hist=" << err_sh
              << " y_normed=" << err_y << "\n";
    return err_xbc < 1e-5f && err_cst < 1e-6f && err_ch < 1e-6f &&
           err_sst < 1e-4f && err_sh < 1e-4f && err_y < 1e-4f;
}

bool test_relu2_moe_and_cache(DeviceContext& ctx) {
    auto& q = ctx.queue();
    constexpr std::size_t M = 8;
    constexpr std::size_t E = 16;
    constexpr std::size_t top_k = 4;
    constexpr std::size_t H = 256;    // % 64 == 0 (tests XMX/DPAS!)
    constexpr std::size_t I = 192;    // % 64 == 0, % 32 == 0, % 128 != 0 (like Nemotron 1856!)

    std::vector<float> h_x(M * H);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = 0.4f * std::sin(static_cast<float>(i) * 0.05f);
    }
    std::vector<float> h_up(E * I * H), h_dn(E * H * I);
    for (std::size_t i = 0; i < h_up.size(); ++i) h_up[i] = 0.25f * std::cos(static_cast<float>(i) * 0.011f);
    for (std::size_t i = 0; i < h_dn.size(); ++i) h_dn[i] = 0.25f * std::sin(static_cast<float>(i) * 0.013f);

    const auto blob_up = pack_q4_g32(h_up, E * I, H);
    const auto blob_dn = pack_q4_g32(h_dn, E * H, I);
    const auto dq_up = dequant_q4_g32(blob_up, E * I, H);
    const auto dq_dn = dequant_q4_g32(blob_dn, E * H, I);

    std::vector<std::int32_t> h_ids(M * top_k);
    std::vector<float> h_w(M * top_k);
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t k = 0; k < top_k; ++k) {
            h_ids[m * top_k + k] = static_cast<std::int32_t>((m * 3 + k * 5) % E);
            h_w[m * top_k + k] = 0.625f;  // sums to 2.5f like Nemotron!
        }
    }

    // CPU reference
    std::vector<float> ref_out(M * H, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t k = 0; k < top_k; ++k) {
            const std::size_t e = static_cast<std::size_t>(h_ids[m * top_k + k]);
            const float w = h_w[m * top_k + k];
            std::vector<float> mid(I, 0.0f);
            for (std::size_t r = 0; r < I; ++r) {
                float s = 0.0f;
                for (std::size_t c = 0; c < H; ++c) s += dq_up[(e * I + r) * H + c] * h_x[m * H + c];
                const float rv = std::max(s, 0.0f);
                mid[r] = rv * rv;
            }
            for (std::size_t r = 0; r < H; ++r) {
                float s = 0.0f;
                for (std::size_t c = 0; c < I; ++c) s += dq_dn[(e * H + r) * I + c] * mid[c];
                ref_out[m * H + r] += w * s;
            }
        }
    }

    // GPU Test 1: 2-matrix GpuExpertCache (has_gate = false) + SIMD16 + Grouped XMX/DPAS!
    TensorView mmap_up{ "up", DType::Q4_ARC_G32, 3, {E, I, H, 1}, const_cast<std::uint8_t*>(blob_up.data()), blob_up.size() };
    TensorView mmap_dn{ "dn", DType::Q4_ARC_G32, 3, {E, H, I, 1}, const_cast<std::uint8_t*>(blob_dn.data()), blob_dn.size() };

    GpuExpertCache cache;
    cache.init(ctx, DType::Q4_ARC_G32, 2, E, H, I, E, M * top_k, nullptr, /*has_gate=*/false);

    auto d_x = UsmBuffer::allocate(ctx, h_x.size() * 4, AllocKind::Device);
    auto d_w = UsmBuffer::allocate(ctx, h_w.size() * 4, AllocKind::Device);
    auto d_mid = UsmBuffer::allocate(ctx, M * top_k * I * 4, AllocKind::Device);
    auto d_out_simd = UsmBuffer::allocate(ctx, M * H * 4, AllocKind::Device);
    auto d_out_grp = UsmBuffer::allocate(ctx, M * H * 4, AllocKind::Device);
    q.memcpy(d_x.data(), h_x.data(), h_x.size() * 4);
    q.memcpy(d_w.data(), h_w.data(), h_w.size() * 4);
    q.wait_and_throw();

    const auto prep = cache.prepare_layer(q, 0, TensorView{}, mmap_up, mmap_dn, h_ids.data(), M, top_k);

    // Path A: SIMD16 decode kernel
    kernels::moe_gate_up_swiglu_q4_arc_f32(
        q, d_x.as<float>(), TensorView{}, cache.up_view(), prep.slot_ids,
        d_mid.as<float>(), M, top_k, I, H, false, false, nullptr, nullptr, /*use_relu_sqr=*/true);
    kernels::moe_down_accumulate_q4_arc_f32(
        q, d_mid.as<float>(), cache.down_view(), prep.slot_ids, d_w.as<float>(),
        d_out_simd.as<float>(), M, top_k, H, I, nullptr);

    // Path B: Grouped XMX/DPAS prefill kernel
    auto d_smk = UsmBuffer::allocate(ctx, M * top_k * 4, AllocKind::Device);
    auto d_te = UsmBuffer::allocate(ctx, 64 * 4, AllocKind::Device);
    auto d_ts = UsmBuffer::allocate(ctx, 64 * 4, AllocKind::Device);
    auto d_tl = UsmBuffer::allocate(ctx, 64 * 4, AllocKind::Device);
    auto d_tc = UsmBuffer::allocate(ctx, 4, AllocKind::Device);
    kernels::MoeGroupedScratch sc{
        d_smk.as<std::int32_t>(), d_te.as<std::int32_t>(), d_ts.as<std::int32_t>(),
        d_tl.as<std::int32_t>(), d_tc.as<std::uint32_t>(), 64};

    kernels::moe_group_tokens_by_expert(q, prep.slot_ids, M, top_k, prep.effective_n_experts, sc);
    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
        q, d_x.as<float>(), TensorView{}, cache.up_view(), sc,
        d_mid.as<float>(), M, top_k, prep.effective_n_experts, I, H,
        false, false, nullptr, nullptr, /*use_relu_sqr=*/true);
    kernels::moe_grouped_down_scatter_q4_arc_f32(
        q, d_mid.as<float>(), cache.down_view(), d_w.as<float>(), sc,
        d_out_grp.as<float>(), M, top_k, prep.effective_n_experts, H, I, nullptr);

    std::vector<float> gpu_simd(M * H), gpu_grp(M * H);
    q.memcpy(gpu_simd.data(), d_out_simd.data(), M * H * 4);
    q.memcpy(gpu_grp.data(), d_out_grp.data(), M * H * 4);
    q.wait_and_throw();

    const float err_simd = max_abs_diff(gpu_simd, ref_out);
    const float err_grp = max_abs_diff(gpu_grp, ref_out);
    float max_ref = 1e-6f;
    for (float v : ref_out) max_ref = std::max(max_ref, std::fabs(v));
    const float rel_grp = err_grp / max_ref;
    std::cout << "[PASS?] ReLU2 2-matrix MoE + GpuExpertCache(no-gate): simd_err="
              << err_simd << " dpas_grp_err=" << err_grp << " (rel=" << rel_grp << ")\n";
    return err_simd < 1e-3f && rel_grp < 2e-3f;
}

bool test_relu_sqr_and_nope_kv(DeviceContext& ctx) {
    auto& q = ctx.queue();
    std::vector<float> x = {-2.0f, -0.1f, 0.0f, 1.5f, 3.0f};
    auto dx = UsmBuffer::allocate(ctx, x.size() * 4, AllocKind::Device);
    q.memcpy(dx.data(), x.data(), x.size() * 4);
    kernels::relu_sqr_inplace_f32(q, dx.as<float>(), x.size());
    std::vector<float> gx(x.size());
    q.memcpy(gx.data(), dx.data(), x.size() * 4).wait_and_throw();
    std::vector<float> ref = {0.0f, 0.0f, 0.0f, 2.25f, 9.0f};
    const float err = max_abs_diff(gx, ref);

    // NoPE KV cache write check
    constexpr std::size_t M = 2, n_kv = 2, hd = 128;
    std::vector<float> hk(M * n_kv * hd), hv(M * n_kv * hd);
    for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = 0.5f * std::sin(static_cast<float>(i) * 0.1f);
        hv[i] = 0.5f * std::cos(static_cast<float>(i) * 0.1f);
    }
    auto dk = UsmBuffer::allocate(ctx, hk.size() * 4, AllocKind::Device);
    auto dv = UsmBuffer::allocate(ctx, hv.size() * 4, AllocKind::Device);
    auto kc = UsmBuffer::allocate(ctx, 8 * n_kv * hd * sizeof(sycl::half), AllocKind::Device);
    auto vc = UsmBuffer::allocate(ctx, 8 * n_kv * hd * sizeof(sycl::half), AllocKind::Device);
    q.memcpy(dk.data(), hk.data(), hk.size() * 4);
    q.memcpy(dv.data(), hv.data(), hv.size() * 4);
    kernels::nope_kv_cache_write_fp16(
        q, dk.as<float>(), dv.as<float>(), kc.as<sycl::half>(), vc.as<sycl::half>(), M, 3, n_kv, hd);
    std::vector<sycl::half> ok(hk.size()), ov(hv.size());
    q.memcpy(ok.data(), kc.as<sycl::half>() + 3 * n_kv * hd, hk.size() * sizeof(sycl::half));
    q.memcpy(ov.data(), vc.as<sycl::half>() + 3 * n_kv * hd, hv.size() * sizeof(sycl::half));
    q.wait_and_throw();
    float k_err = 0.0f;
    for (std::size_t i = 0; i < hk.size(); ++i) {
        k_err = std::max(k_err, std::fabs(static_cast<float>(ok[i]) - hk[i]));
        k_err = std::max(k_err, std::fabs(static_cast<float>(ov[i]) - hv[i]));
    }
    std::cout << "[PASS?] relu_sqr_err=" << err << " nope_kv_err=" << k_err << "\n";
    return err < 1e-6f && k_err < 1e-3f;
}

}  // namespace

int main() {
    DeviceContext ctx;
    bool ok = true;
    ok &= test_mamba2_pipeline(ctx);
    ok &= test_relu2_moe_and_cache(ctx);
    ok &= test_relu_sqr_and_nope_kv(ctx);
    if (!ok) {
        std::cerr << "test_nemotron_mamba2_kernels FAILED\n";
        return 1;
    }
    std::cout << "ALL NEMOTRON MAMBA-2 & RELU2-MOE TESTS PASSED!\n";
    return 0;
}
