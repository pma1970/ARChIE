#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "kernels/ops_sycl.hpp"
#include "model/json_min.hpp"
#include "server/chat_template.hpp"
#include "server/stream_parser.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace iearc;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fail;
    }
}

void quantize_q4_g32_tensor(
    const std::vector<float>& src,
    std::vector<std::uint8_t>& out_buf) {
    const std::size_t n = src.size();
    const std::size_t n_sb = n / 32;
    const std::size_t qs_bytes = n / 2;
    const std::size_t qs_padded = align_up(qs_bytes, 64);
    const std::size_t sc_bytes = n_sb * sizeof(sycl::half);
    const std::size_t total = align_up(qs_padded + sc_bytes, 64);
    out_buf.assign(total, 0);

    auto* qs = out_buf.data();
    auto* sc = reinterpret_cast<sycl::half*>(out_buf.data() + qs_padded);
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < 32; ++i) {
            amax = std::max(amax, std::abs(src[sb * 32 + i]));
        }
        const sycl::half sh(amax / 7.0f);
        sc[sb] = sh;
        const float sf = static_cast<float>(sh);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        for (std::size_t j = 0; j < 16; ++j) {
            const int q0 = std::clamp(static_cast<int>(std::rint(src[sb * 32 + j] * inv)), -8, 7);
            const int q1 = std::clamp(static_cast<int>(std::rint(src[sb * 32 + j + 16] * inv)), -8, 7);
            qs[sb * 16 + j] = static_cast<std::uint8_t>(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

void dequant_q4_g32(const std::vector<std::uint8_t>& buf, std::size_t n, std::vector<float>& out) {
    out.resize(n);
    const std::size_t qs_padded = align_up(n / 2, 64);
    const auto* qs = buf.data();
    const auto* sc = reinterpret_cast<const sycl::half*>(buf.data() + qs_padded);
    for (std::size_t sb = 0; sb < n / 32; ++sb) {
        const float sf = static_cast<float>(sc[sb]);
        for (std::size_t j = 0; j < 16; ++j) {
            const std::uint8_t b = qs[sb * 16 + j];
            out[sb * 32 + j] = static_cast<float>(static_cast<int>(b & 0x0F) - 8) * sf;
            out[sb * 32 + j + 16] = static_cast<float>(static_cast<int>((b >> 4) & 0x0F) - 8) * sf;
        }
    }
}

void test_yarn_rope_and_bias(DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    constexpr std::size_t M = 4, n_heads = 8, head_dim = 64, half = head_dim / 2;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> x(M * n_heads * head_dim), bias(n_heads * head_dim), inv_freqs(half);
    for (auto& v : x) v = dist(rng);
    for (auto& v : bias) v = dist(rng);
    for (std::size_t i = 0; i < half; ++i) {
        inv_freqs[i] = std::pow(150000.0f, -static_cast<float>(2 * i) / static_cast<float>(head_dim)) * (i < 8 ? 1.0f : 0.25f);
    }
    const float mscale = 1.0f + 0.1f * std::log(32.0f);
    const std::vector<std::int32_t> pos = {0, 17, 128, 4096};

    auto d_x = UsmBuffer::allocate(ctx, x.size() * sizeof(float), AllocKind::Shared);
    auto d_b = UsmBuffer::allocate(ctx, bias.size() * sizeof(float), AllocKind::Shared);
    auto d_inv = UsmBuffer::allocate(ctx, inv_freqs.size() * sizeof(float), AllocKind::Shared);
    auto d_pos = UsmBuffer::allocate(ctx, pos.size() * sizeof(std::int32_t), AllocKind::Shared);
    std::copy(x.begin(), x.end(), d_x.as<float>());
    std::copy(bias.begin(), bias.end(), d_b.as<float>());
    std::copy(inv_freqs.begin(), inv_freqs.end(), d_inv.as<float>());
    std::copy(pos.begin(), pos.end(), d_pos.as<std::int32_t>());

    kernels::add_bias_f32(q, d_x.as<float>(), d_b.as<float>(), M, n_heads * head_dim);
    kernels::partial_rope_f32(
        q, d_x.as<float>(), nullptr, d_x.as<float>(), d_pos.as<std::int32_t>(),
        M, n_heads, head_dim, head_dim, 150000.0f, 1e-5f, 0.0f, head_dim,
        nullptr, nullptr, d_inv.as<float>(), mscale);
    q.wait_and_throw();

    float max_err = 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t base = (m * n_heads + h) * head_dim;
            for (std::size_t i = 0; i < half; ++i) {
                const float x0 = x[base + i] + bias[h * head_dim + i];
                const float x1 = x[base + i + half] + bias[h * head_dim + i + half];
                const float ang = static_cast<float>(pos[m]) * inv_freqs[i];
                const float c = std::cos(ang) * mscale;
                const float s = std::sin(ang) * mscale;
                const float r0 = x0 * c - x1 * s;
                const float r1 = x0 * s + x1 * c;
                max_err = std::max(max_err, std::abs(d_x.as<float>()[base + i] - r0));
                max_err = std::max(max_err, std::abs(d_x.as<float>()[base + i + half] - r1));
            }
        }
    }
    std::cout << "[test_gpt_oss] add_bias + YaRN RoPE max_err=" << max_err << "\n";
    check(max_err < 1e-4f, "YaRN RoPE + add_bias_f32 max error < 1e-4");
}

void test_attention_sinks_and_swa(DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    constexpr std::size_t n_q_heads = 16, n_kv_heads = 2, head_dim = 64;
    constexpr std::size_t seq_len = 300;  // Triggers BOTH single-stage (M>1) AND 2-stage FlashDecode (M=1, kv>=256)!
    constexpr std::size_t swa_w = 128, ring = 144;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(-1.0f, 3.0f);

    std::vector<float> Q(n_q_heads * head_dim), sinks(n_q_heads);
    std::vector<sycl::half> K_global(seq_len * n_kv_heads * head_dim);
    std::vector<sycl::half> V_global(seq_len * n_kv_heads * head_dim);
    std::vector<sycl::half> K_ring(ring * n_kv_heads * head_dim);
    std::vector<sycl::half> V_ring(ring * n_kv_heads * head_dim);

    for (auto& v : Q) v = dist(rng);
    for (auto& v : sinks) v = sdist(rng);
    for (std::size_t t = 0; t < seq_len; ++t) {
        for (std::size_t i = 0; i < n_kv_heads * head_dim; ++i) {
            const sycl::half kh(dist(rng)), vh(dist(rng));
            K_global[t * n_kv_heads * head_dim + i] = kh;
            V_global[t * n_kv_heads * head_dim + i] = vh;
            K_ring[(t % ring) * n_kv_heads * head_dim + i] = kh;
            V_ring[(t % ring) * n_kv_heads * head_dim + i] = vh;
        }
    }

    auto d_Q = UsmBuffer::allocate(ctx, Q.size() * sizeof(float), AllocKind::Shared);
    auto d_sinks = UsmBuffer::allocate(ctx, sinks.size() * sizeof(float), AllocKind::Shared);
    auto d_Kg = UsmBuffer::allocate(ctx, K_global.size() * sizeof(sycl::half), AllocKind::Shared);
    auto d_Vg = UsmBuffer::allocate(ctx, V_global.size() * sizeof(sycl::half), AllocKind::Shared);
    auto d_Kr = UsmBuffer::allocate(ctx, K_ring.size() * sizeof(sycl::half), AllocKind::Shared);
    auto d_Vr = UsmBuffer::allocate(ctx, V_ring.size() * sizeof(sycl::half), AllocKind::Shared);
    auto d_out_glb = UsmBuffer::allocate(ctx, Q.size() * sizeof(float), AllocKind::Shared);
    auto d_out_swa = UsmBuffer::allocate(ctx, Q.size() * sizeof(float), AllocKind::Shared);
    auto d_pos = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared);
    auto d_po = UsmBuffer::allocate(ctx, n_q_heads * 16 * head_dim * sizeof(float), AllocKind::Device);
    auto d_pm = UsmBuffer::allocate(ctx, n_q_heads * 16 * sizeof(float), AllocKind::Device);
    auto d_pl = UsmBuffer::allocate(ctx, n_q_heads * 16 * sizeof(float), AllocKind::Device);

    std::copy(Q.begin(), Q.end(), d_Q.as<float>());
    std::copy(sinks.begin(), sinks.end(), d_sinks.as<float>());
    std::copy(K_global.begin(), K_global.end(), d_Kg.as<sycl::half>());
    std::copy(V_global.begin(), V_global.end(), d_Vg.as<sycl::half>());
    std::copy(K_ring.begin(), K_ring.end(), d_Kr.as<sycl::half>());
    std::copy(V_ring.begin(), V_ring.end(), d_Vr.as<sycl::half>());
    d_pos.as<std::int32_t>()[0] = static_cast<std::int32_t>(seq_len - 1);

    kernels::FlashDecodeScratch fscratch{d_po.as<float>(), d_pm.as<float>(), d_pl.as<float>(), 16};

    // 1) Global with sinks via 2-stage FlashDecode Split-KV (kv_len=300 >= 256)
    kernels::attention_gqa_causal_f32(
        q, d_Q.as<float>(), nullptr, d_Kg.as<sycl::half>(), d_Vg.as<sycl::half>(),
        d_out_glb.as<float>(), d_pos.as<std::int32_t>(), 1, n_q_heads, n_kv_heads, head_dim,
        scale, head_dim, 0, &fscratch, seq_len, nullptr, nullptr, 0, 4, 0, 0, d_sinks.as<float>());

    // 2) SWA (W=128, ring=144) with sinks via single-stage path
    kernels::attention_gqa_causal_f32(
        q, d_Q.as<float>(), nullptr, d_Kr.as<sycl::half>(), d_Vr.as<sycl::half>(),
        d_out_swa.as<float>(), d_pos.as<std::int32_t>(), 1, n_q_heads, n_kv_heads, head_dim,
        scale, head_dim, 0, &fscratch, seq_len, nullptr, nullptr, 0, 4, swa_w, ring, d_sinks.as<float>());
    q.wait_and_throw();

    auto verify_cpu = [&](const float* got, std::size_t kv_start, const char* label) {
        float max_err = 0.0f;
        const std::size_t gqa = n_q_heads / n_kv_heads;
        for (std::size_t h = 0; h < n_q_heads; ++h) {
            const std::size_t kvh = h / gqa;
            std::vector<float> scores(seq_len - kv_start);
            float m = sinks[h];
            for (std::size_t t = kv_start; t < seq_len; ++t) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += Q[h * head_dim + d] * static_cast<float>(K_global[(t * n_kv_heads + kvh) * head_dim + d]);
                }
                scores[t - kv_start] = dot * scale;
                m = std::max(m, scores[t - kv_start]);
            }
            float l = std::exp(sinks[h] - m);
            std::vector<float> acc(head_dim, 0.0f);
            for (std::size_t t = kv_start; t < seq_len; ++t) {
                const float w = std::exp(scores[t - kv_start] - m);
                l += w;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    acc[d] += w * static_cast<float>(V_global[(t * n_kv_heads + kvh) * head_dim + d]);
                }
            }
            for (std::size_t d = 0; d < head_dim; ++d) {
                max_err = std::max(max_err, std::abs(got[h * head_dim + d] - acc[d] / l));
            }
        }
        std::cout << "[test_gpt_oss] " << label << " max_err=" << max_err << "\n";
        check(max_err < 1e-4f, label);
    };
    verify_cpu(d_out_glb.as<float>(), 0, "Global FlashDecode Split-KV + attn_sinks");
    verify_cpu(d_out_swa.as<float>(), seq_len - swa_w, "SWA W=128 ring-buffer + attn_sinks");
}

void test_gpt_oss_moe(DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    constexpr std::size_t M = 6, H = 128, I = 128, E = 16, K = 4;
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<float> x(M * H), res(M * H), r_w(E * H), r_b(E);
    std::vector<float> wg_f(E * I * H), wu_f(E * I * H), wd_f(E * H * I);
    std::vector<float> bg(E * I), bu(E * I), bd(E * H);
    for (auto& v : x) v = dist(rng);
    for (auto& v : res) v = dist(rng);
    for (auto& v : r_w) v = dist(rng);
    for (auto& v : r_b) v = dist(rng) - 1.5f;  // Include strongly negative logits!
    for (auto& v : wg_f) v = dist(rng);
    for (auto& v : wu_f) v = dist(rng);
    for (auto& v : wd_f) v = dist(rng);
    for (auto& v : bg) v = dist(rng) * 3.0f;   // Exercise >7.0 clamping too!
    for (auto& v : bu) v = dist(rng) * 3.0f;
    for (auto& v : bd) v = dist(rng);

    std::vector<std::uint8_t> wg_q4, wu_q4, wd_q4;
    quantize_q4_g32_tensor(wg_f, wg_q4);
    quantize_q4_g32_tensor(wu_f, wu_q4);
    quantize_q4_g32_tensor(wd_f, wd_q4);
    std::vector<float> wg_deq, wu_deq, wd_deq;
    dequant_q4_g32(wg_q4, wg_f.size(), wg_deq);
    dequant_q4_g32(wu_q4, wu_f.size(), wu_deq);
    dequant_q4_g32(wd_q4, wd_f.size(), wd_deq);

    auto make_tv = [](UsmBuffer& b, std::size_t d0, std::size_t d1, std::size_t d2) {
        TensorView tv;
        tv.dtype = DType::Q4_ARC_G32;
        tv.ndim = 3;
        tv.shape = {d0, d1, d2, 1};
        tv.byte_size = b.bytes();
        tv.data = b.data();
        return tv;
    };

    auto d_x = UsmBuffer::allocate(ctx, x.size() * sizeof(float), AllocKind::Shared);
    auto d_res = UsmBuffer::allocate(ctx, res.size() * sizeof(float), AllocKind::Shared);
    auto d_rw = UsmBuffer::allocate(ctx, r_w.size() * sizeof(float), AllocKind::Shared);
    auto d_rb = UsmBuffer::allocate(ctx, r_b.size() * sizeof(float), AllocKind::Shared);
    auto d_rlog = UsmBuffer::allocate(ctx, M * E * sizeof(float), AllocKind::Device);
    auto d_ids = UsmBuffer::allocate(ctx, M * K * sizeof(std::int32_t), AllocKind::Shared);
    auto d_w = UsmBuffer::allocate(ctx, M * K * sizeof(float), AllocKind::Shared);
    auto d_wg = UsmBuffer::allocate(ctx, wg_q4.size(), AllocKind::Shared);
    auto d_wu = UsmBuffer::allocate(ctx, wu_q4.size(), AllocKind::Shared);
    auto d_wd = UsmBuffer::allocate(ctx, wd_q4.size(), AllocKind::Shared);
    auto d_bg = UsmBuffer::allocate(ctx, bg.size() * sizeof(float), AllocKind::Shared);
    auto d_bu = UsmBuffer::allocate(ctx, bu.size() * sizeof(float), AllocKind::Shared);
    auto d_bd = UsmBuffer::allocate(ctx, bd.size() * sizeof(float), AllocKind::Shared);
    auto d_mid = UsmBuffer::allocate(ctx, M * K * I * sizeof(float), AllocKind::Device);
    auto d_out_u = UsmBuffer::allocate(ctx, M * H * sizeof(float), AllocKind::Shared);
    auto d_out_g = UsmBuffer::allocate(ctx, M * H * sizeof(float), AllocKind::Shared);

    std::copy(x.begin(), x.end(), d_x.as<float>());
    std::copy(res.begin(), res.end(), d_res.as<float>());
    std::copy(r_w.begin(), r_w.end(), d_rw.as<float>());
    std::copy(r_b.begin(), r_b.end(), d_rb.as<float>());
    std::copy(wg_q4.begin(), wg_q4.end(), d_wg.as<std::uint8_t>());
    std::copy(wu_q4.begin(), wu_q4.end(), d_wu.as<std::uint8_t>());
    std::copy(wd_q4.begin(), wd_q4.end(), d_wd.as<std::uint8_t>());
    std::copy(bg.begin(), bg.end(), d_bg.as<float>());
    std::copy(bu.begin(), bu.end(), d_bu.as<float>());
    std::copy(bd.begin(), bd.end(), d_bd.as<float>());

    TensorView tv_g = make_tv(d_wg, E, I, H);
    TensorView tv_u = make_tv(d_wu, E, I, H);
    TensorView tv_d = make_tv(d_wd, E, H, I);

    // Router: bias + top-4 first + softmax over top-4 only!
    kernels::moe_router_topk_f32(
        q, d_x.as<float>(), d_rw.as<float>(), d_ids.as<std::int32_t>(), d_w.as<float>(),
        M, H, E, K, false, d_rlog.as<float>(), nullptr, d_rb.as<float>(), /*softmax_after_topk=*/true);

    // Path 1: Ungrouped MoE (M < 4 decode path)
    kernels::moe_gate_up_swiglu_q4_arc_f32(
        q, d_x.as<float>(), tv_g, tv_u, d_ids.as<std::int32_t>(), d_mid.as<float>(),
        M, K, I, H, false, /*use_oai_swiglu=*/true, d_bg.as<float>(), d_bu.as<float>());
    kernels::moe_down_accumulate_q4_arc_f32(
        q, d_mid.as<float>(), tv_d, d_ids.as<std::int32_t>(), d_w.as<float>(),
        d_out_u.as<float>(), M, K, H, I, d_res.as<float>(), d_bd.as<float>());

    // Path 2: Grouped XMX/DPAS MoE (M >= 4 prefill path)
    auto s_mk = UsmBuffer::allocate(ctx, M * K * sizeof(std::int32_t), AllocKind::Device);
    auto s_exp = UsmBuffer::allocate(ctx, 64 * sizeof(std::int32_t), AllocKind::Device);
    auto s_st = UsmBuffer::allocate(ctx, 64 * sizeof(std::int32_t), AllocKind::Device);
    auto s_len = UsmBuffer::allocate(ctx, 64 * sizeof(std::int32_t), AllocKind::Device);
    auto s_cnt = UsmBuffer::allocate(ctx, sizeof(std::uint32_t), AllocKind::Device);
    kernels::MoeGroupedScratch gs{
        s_mk.as<std::int32_t>(), s_exp.as<std::int32_t>(), s_st.as<std::int32_t>(),
        s_len.as<std::int32_t>(), s_cnt.as<std::uint32_t>(), 64};

    kernels::moe_group_tokens_by_expert(q, d_ids.as<std::int32_t>(), M, K, E, gs);
    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
        q, d_x.as<float>(), tv_g, tv_u, gs, d_mid.as<float>(),
        M, K, E, I, H, false, /*use_oai_swiglu=*/true, d_bg.as<float>(), d_bu.as<float>());
    kernels::moe_grouped_down_scatter_q4_arc_f32(
        q, d_mid.as<float>(), tv_d, d_w.as<float>(), gs, d_out_g.as<float>(),
        M, K, E, H, I, d_res.as<float>(), d_bd.as<float>());
    q.wait_and_throw();

    // CPU exact FP32 reference
    float max_err_u = 0.0f, max_err_g = 0.0f, max_w_err = 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
        std::vector<std::pair<float, int>> logits(E);
        for (std::size_t e = 0; e < E; ++e) {
            float dot = r_b[e];
            for (std::size_t h = 0; h < H; ++h) dot += x[m * H + h] * r_w[e * H + h];
            logits[e] = {dot, static_cast<int>(e)};
        }
        std::sort(logits.begin(), logits.end(), [](auto a, auto b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        float mt = logits[0].first, se = 0.0f;
        std::vector<float> tw(K);
        for (std::size_t k = 0; k < K; ++k) {
            tw[k] = std::exp(logits[k].first - mt);
            se += tw[k];
        }
        for (std::size_t k = 0; k < K; ++k) {
            tw[k] /= se;
            check(d_ids.as<std::int32_t>()[m * K + k] == logits[k].second, "GPT-OSS router top-K ID exact match");
            max_w_err = std::max(max_w_err, std::abs(d_w.as<float>()[m * K + k] - tw[k]));
        }

        std::vector<float> out_ref(H);
        for (std::size_t h = 0; h < H; ++h) out_ref[h] = res[m * H + h];
        for (std::size_t k = 0; k < K; ++k) {
            const std::size_t e = static_cast<std::size_t>(logits[k].second);
            std::vector<float> mid(I);
            for (std::size_t i = 0; i < I; ++i) {
                float gv = bg[e * I + i], uv = bu[e * I + i];
                for (std::size_t h = 0; h < H; ++h) {
                    gv += x[m * H + h] * wg_deq[(e * I + i) * H + h];
                    uv += x[m * H + h] * wu_deq[(e * I + i) * H + h];
                }
                const float gx = std::min(gv, 7.0f);
                const float ux = std::clamp(uv, -7.0f, 7.0f);
                mid[i] = (gx / (1.0f + std::exp(-1.702f * gx))) * (ux + 1.0f);
            }
            for (std::size_t h = 0; h < H; ++h) {
                float dv = bd[e * H + h];
                for (std::size_t i = 0; i < I; ++i) {
                    dv += mid[i] * wd_deq[(e * H + h) * I + i];
                }
                out_ref[h] += tw[k] * dv;
            }
        }
        for (std::size_t h = 0; h < H; ++h) {
            max_err_u = std::max(max_err_u, std::abs(d_out_u.as<float>()[m * H + h] - out_ref[h]));
            max_err_g = std::max(max_err_g, std::abs(d_out_g.as<float>()[m * H + h] - out_ref[h]));
        }
    }
    std::cout << "[test_gpt_oss] MoE router_w_err=" << max_w_err
              << " ungrouped_err=" << max_err_u
              << " grouped_dpas_err=" << max_err_g << "\n";
    check(max_w_err < 1e-5f, "GPT-OSS router top-K softmax weights < 1e-5");
    check(max_err_u < 1e-4f, "GPT-OSS ungrouped MoE (OAI SwiGLU + biases) < 1e-4");
    check(max_err_g < 2e-2f, "GPT-OSS grouped XMX/DPAS MoE (OAI SwiGLU + biases) < 2e-2");
}

void test_harmony_template_and_parser() {
    // 1. Prompt rendering with tools + reasoning_effort
    const std::string req_str = R"({
        "reasoning_effort": "high",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Read foo.py"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Reads a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        }]
    })";
    const auto req = json::parse(req_str);
    const auto rendered = server::render_qwen35_chat_prompt(
        req, true, false, "", false, false, "medium", /*is_gpt_oss=*/true);
    check(rendered.full_prompt.find("Reasoning: high") != std::string::npos, "Harmony prompt includes Reasoning: high");
    check(rendered.full_prompt.find("namespace functions {") != std::string::npos, "Harmony prompt renders TypeScript tools");
    check(rendered.full_prompt.find("path: string") != std::string::npos, "Harmony tool required param");
    check(rendered.full_prompt.find("limit?: number") != std::string::npos, "Harmony tool optional param");
    check(!rendered.system_prefix.empty() && rendered.full_prompt.starts_with(rendered.system_prefix), "Harmony system_prefix valid");
    check(!rendered.conversation_prefix.empty() && rendered.full_prompt.starts_with(rendered.conversation_prefix), "Harmony conversation_prefix valid");

    // 2. Streaming parser: analysis -> tool_call (both orderings) -> final
    {
        server::QwenStreamParser parser(false, false, /*is_gpt_oss=*/true, false);
        std::vector<server::StreamEvent> evs;
        const std::string stream1 =
            "<|channel|>analysis<|message|>Need to inspect file.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>{\"path\":\"foo.py\"}<|call|>";
        // Feed 3 chars at a time to stress partial-tag buffering
        for (std::size_t i = 0; i < stream1.size(); i += 3) {
            parser.feed(stream1.substr(i, 3), evs);
        }
        parser.finish(evs);
        std::string r_txt, c_txt;
        std::vector<server::ParsedToolCall> tcs;
        for (const auto& e : evs) {
            if (e.kind == server::StreamEventKind::ReasoningDelta) r_txt += e.text;
            else if (e.kind == server::StreamEventKind::ContentDelta) c_txt += e.text;
            else if (e.kind == server::StreamEventKind::ToolCall) tcs.push_back(e.tool_call);
        }
        check(r_txt == "Need to inspect file.", "Harmony analysis -> ReasoningDelta");
        check(c_txt.empty(), "Harmony tool turn has no leaked content");
        check(tcs.size() == 1 && tcs[0].name == "read_file" && tcs[0].arguments_json == "{\"path\":\"foo.py\"}",
              "Harmony commentary tool call parsed cleanly");
    }

    // 3. Alternate Harmony ordering: `to=functions.X<|channel|>commentary json<|message|>` terminated by EOS finish()
    {
        server::QwenStreamParser parser(false, false, /*is_gpt_oss=*/true, false);
        std::vector<server::StreamEvent> evs;
        const std::string stream2 =
            "<|channel|>analysis<|message|>Checking.<|end|>"
            "<|start|>assistant to=functions.run_bash<|channel|>commentary json<|message|>{\"cmd\":\"ls\"}";
        parser.feed(stream2, evs);
        parser.finish(evs);
        bool got_tc = false;
        for (const auto& e : evs) {
            if (e.kind == server::StreamEventKind::ToolCall &&
                e.tool_call.name == "run_bash" &&
                e.tool_call.arguments_json == "{\"cmd\":\"ls\"}") {
                got_tc = true;
            }
        }
        check(got_tc, "Harmony alternate tool call ordering + finish() EOS");
    }

    // 4. Final answer channel
    {
        server::QwenStreamParser parser(false, false, /*is_gpt_oss=*/true, false);
        std::vector<server::StreamEvent> evs;
        const std::string stream3 =
            "<|channel|>analysis<|message|>2+2=4<|end|><|start|>assistant<|channel|>final<|message|>The answer is 4.";
        for (std::size_t i = 0; i < stream3.size(); i += 5) {
            parser.feed(stream3.substr(i, 5), evs);
        }
        parser.finish(evs);
        std::string r_txt, c_txt;
        for (const auto& e : evs) {
            if (e.kind == server::StreamEventKind::ReasoningDelta) r_txt += e.text;
            else if (e.kind == server::StreamEventKind::ContentDelta) c_txt += e.text;
        }
        check(r_txt == "2+2=4", "Harmony reasoning extracted");
        check(c_txt == "The answer is 4.", "Harmony final answer extracted");
    }
    std::cout << "[test_gpt_oss] Harmony template & stream parser checks done\n";
}

}  // namespace

int main() {
    try {
        DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        test_yarn_rope_and_bias(ctx);
        test_attention_sinks_and_swa(ctx);
        test_gpt_oss_moe(ctx);
        test_harmony_template_and_parser();
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }
    if (g_fail > 0) {
        std::cerr << "[test_gpt_oss_kernels] FAILED (" << g_fail << " checks failed)\n";
        return 1;
    }
    std::cout << "[test_gpt_oss_kernels] ALL CHECKS PASSED!\n";
    return 0;
}
