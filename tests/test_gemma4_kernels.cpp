#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "kernels/ops_sycl.hpp"
#include "model/tokenizer.hpp"
#include "runtime/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond, msg)                                                          \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "[FAIL] " << msg << " (at " << __FILE__ << ":" << __LINE__ \
                      << ")\n";                                                     \
            return 1;                                                               \
        }                                                                           \
    } while (0)

inline float gelu_tanh_ref(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

int test_gemma4_elementwise_ops(iearc::DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    constexpr std::size_t M = 4, H = 256;
    std::vector<float> a(M * H), b(M * H), w(H);
    for (auto& v : a) v = dist(rng);
    for (auto& v : b) v = dist(rng);
    for (auto& v : w) v = dist(rng);
    const float dev_sc_val = 0.625f;

    auto da = iearc::UsmBuffer::allocate(ctx, a.size() * sizeof(float), iearc::AllocKind::Shared);
    auto db = iearc::UsmBuffer::allocate(ctx, b.size() * sizeof(float), iearc::AllocKind::Shared);
    auto dw = iearc::UsmBuffer::allocate(ctx, w.size() * sizeof(float), iearc::AllocKind::Shared);
    auto dsc = iearc::UsmBuffer::allocate(ctx, sizeof(float), iearc::AllocKind::Shared);
    auto dout = iearc::UsmBuffer::allocate(ctx, a.size() * sizeof(float), iearc::AllocKind::Shared);
    std::copy(a.begin(), a.end(), da.as<float>());
    std::copy(b.begin(), b.end(), db.as<float>());
    std::copy(w.begin(), w.end(), dw.as<float>());
    *dsc.as<float>() = dev_sc_val;

    // 1. GeGLU
    iearc::kernels::geglu_f32(q, da.as<float>(), db.as<float>(), dout.as<float>(), M * H).wait_and_throw();
    float max_err = 0.0f;
    for (std::size_t i = 0; i < M * H; ++i) {
        max_err = std::max(max_err, std::abs(dout.as<float>()[i] - gelu_tanh_ref(a[i]) * b[i]));
    }
    REQUIRE(max_err < 1e-5f, "geglu_f32 max_err=" + std::to_string(max_err));

    // 2. Weightless RMSNorm + rmsnorm_scale_mul_f32
    const float eps = 1e-6f;
    const float sc = 1.0f / std::sqrt(static_cast<float>(H));
    iearc::kernels::rmsnorm_scale_mul_f32(
        q, da.as<float>(), dw.as<float>(), dout.as<float>(), M, H, eps, sc).wait_and_throw();
    max_err = 0.0f;
    for (std::size_t r = 0; r < M; ++r) {
        double sq = 0.0;
        for (std::size_t i = 0; i < H; ++i) sq += double(a[r * H + i]) * double(a[r * H + i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
        for (std::size_t i = 0; i < H; ++i) {
            const float ref = a[r * H + i] * inv * sc * w[i];
            max_err = std::max(max_err, std::abs(dout.as<float>()[r * H + i] - ref));
        }
    }
    REQUIRE(max_err < 1e-5f, "rmsnorm_scale_mul_f32 max_err=" + std::to_string(max_err));

    // 3. add_and_scale_dev_f32
    iearc::kernels::add_and_scale_dev_f32(
        q, da.as<float>(), db.as<float>(), dsc.as<float>(), dout.as<float>(), M * H).wait_and_throw();
    max_err = 0.0f;
    for (std::size_t i = 0; i < M * H; ++i) {
        max_err = std::max(max_err, std::abs(dout.as<float>()[i] - (a[i] + b[i]) * dev_sc_val));
    }
    REQUIRE(max_err < 1e-5f, "add_and_scale_dev_f32 max_err=" + std::to_string(max_err));

    // 4. softcap_tanh_f32
    std::copy(a.begin(), a.end(), dout.as<float>());
    for (std::size_t i = 0; i < M * H; ++i) dout.as<float>()[i] *= 25.0f;
    iearc::kernels::softcap_tanh_f32(q, dout.as<float>(), M * H, 30.0f).wait_and_throw();
    max_err = 0.0f;
    for (std::size_t i = 0; i < M * H; ++i) {
        const float ref = 30.0f * std::tanh((a[i] * 25.0f) / 30.0f);
        max_err = std::max(max_err, std::abs(dout.as<float>()[i] - ref));
    }
    REQUIRE(max_err < 1e-4f, "softcap_tanh_f32 max_err=" + std::to_string(max_err));

    std::cout << "[PASS] test_gemma4_elementwise_ops\n";
    return 0;
}

int test_gemma4_rope_512_and_swa_attn(iearc::DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Part A: Proportional RoPE (head_dim=512, rope_freqs=[0..63]=1.0, [64..255]=1e30) + weightless V-norm + 512d FlashDecode
    {
        constexpr std::size_t n_q = 4, n_kv = 2, hd = 512, kv_len = 280;
        const float freq_base = 1000000.0f, eps = 1e-6f;

        auto d_rf = iearc::UsmBuffer::allocate(ctx, (hd / 2) * sizeof(float), iearc::AllocKind::Shared);
        for (std::size_t i = 0; i < hd / 2; ++i) d_rf.as<float>()[i] = (i < 64) ? 1.0f : 1e30f;

        auto d_qnorm = iearc::UsmBuffer::allocate(ctx, hd * sizeof(float), iearc::AllocKind::Shared);
        auto d_knorm = iearc::UsmBuffer::allocate(ctx, hd * sizeof(float), iearc::AllocKind::Shared);
        for (std::size_t i = 0; i < hd; ++i) {
            d_qnorm.as<float>()[i] = 0.8f + 0.4f * dist(rng);
            d_knorm.as<float>()[i] = 0.8f + 0.4f * dist(rng);
        }

        auto d_kc = iearc::UsmBuffer::allocate(ctx, kv_len * n_kv * hd * sizeof(sycl::half), iearc::AllocKind::Shared);
        auto d_vc = iearc::UsmBuffer::allocate(ctx, kv_len * n_kv * hd * sizeof(sycl::half), iearc::AllocKind::Shared);
        auto d_k = iearc::UsmBuffer::allocate(ctx, kv_len * n_kv * hd * sizeof(float), iearc::AllocKind::Shared);
        auto d_v = iearc::UsmBuffer::allocate(ctx, kv_len * n_kv * hd * sizeof(float), iearc::AllocKind::Shared);
        auto d_pos = iearc::UsmBuffer::allocate(ctx, kv_len * sizeof(std::int32_t), iearc::AllocKind::Shared);

        for (std::size_t i = 0; i < kv_len * n_kv * hd; ++i) {
            d_k.as<float>()[i] = dist(rng);
            d_v.as<float>()[i] = dist(rng);
        }
        for (std::size_t t = 0; t < kv_len; ++t) d_pos.as<std::int32_t>()[t] = static_cast<std::int32_t>(t);

        iearc::kernels::rope_and_kv_write_fp16(
            q, d_k.as<float>(), d_v.as<float>(), d_knorm.as<float>(),
            d_kc.as<sycl::half>(), d_vc.as<sycl::half>(), d_pos.as<std::int32_t>(),
            kv_len, n_kv, hd, hd, freq_base, eps, 0.0f, nullptr, d_rf.as<float>(),
            /*v_weightless_norm=*/true, /*kv_ring_size=*/0).wait_and_throw();

        // Check V weightless RMSNorm at t=17, head=1
        {
            const std::size_t t = 17, h = 1;
            const float* v_in = d_v.as<float>() + (t * n_kv + h) * hd;
            const sycl::half* v_out = d_vc.as<sycl::half>() + (t * n_kv + h) * hd;
            double sq = 0.0;
            for (std::size_t d = 0; d < hd; ++d) sq += double(v_in[d]) * double(v_in[d]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / hd) + eps);
            float verr = 0.0f;
            for (std::size_t d = 0; d < hd; ++d) {
                verr = std::max(verr, std::abs(static_cast<float>(v_out[d]) - v_in[d] * inv));
            }
            REQUIRE(verr < 3e-3f, "V weightless norm max_err=" + std::to_string(verr));
        }

        // Check Q proportional RoPE + 512d M=1 FlashDecode vs CPU reference
        auto d_q = iearc::UsmBuffer::allocate(ctx, n_q * hd * sizeof(float), iearc::AllocKind::Shared);
        for (std::size_t i = 0; i < n_q * hd; ++i) d_q.as<float>()[i] = dist(rng);
        auto d_qpos = iearc::UsmBuffer::allocate(ctx, sizeof(std::int32_t), iearc::AllocKind::Shared);
        *d_qpos.as<std::int32_t>() = static_cast<std::int32_t>(kv_len - 1);

        iearc::kernels::partial_rope_f32(
            q, d_q.as<float>(), d_qnorm.as<float>(), d_q.as<float>(), d_qpos.as<std::int32_t>(),
            1, n_q, hd, hd, freq_base, eps, 0.0f, hd, nullptr, d_rf.as<float>()).wait_and_throw();

        constexpr std::size_t kMaxSplits = 8;
        auto d_po = iearc::UsmBuffer::allocate(ctx, n_q * kMaxSplits * hd * sizeof(float), iearc::AllocKind::Device);
        auto d_pm = iearc::UsmBuffer::allocate(ctx, n_q * kMaxSplits * sizeof(float), iearc::AllocKind::Device);
        auto d_pl = iearc::UsmBuffer::allocate(ctx, n_q * kMaxSplits * sizeof(float), iearc::AllocKind::Device);
        iearc::kernels::FlashDecodeScratch scratch{d_po.as<float>(), d_pm.as<float>(), d_pl.as<float>(), kMaxSplits};

        auto d_out = iearc::UsmBuffer::allocate(ctx, n_q * hd * sizeof(float), iearc::AllocKind::Shared);
        iearc::kernels::attention_gqa_causal_f32(
            q, d_q.as<float>(), nullptr, d_kc.as<sycl::half>(), d_vc.as<sycl::half>(),
            d_out.as<float>(), d_qpos.as<std::int32_t>(),
            1, n_q, n_kv, hd, /*scale=*/1.0f, hd, 0, &scratch, kv_len).wait_and_throw();

        float max_err = 0.0f;
        const std::size_t group = n_q / n_kv;
        for (std::size_t h = 0; h < n_q; ++h) {
            const std::size_t kvh = h / group;
            const float* qh = d_q.as<float>() + h * hd;
            std::vector<float> scores(kv_len);
            float mx = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t < kv_len; ++t) {
                const sycl::half* kh = d_kc.as<sycl::half>() + (t * n_kv + kvh) * hd;
                double dot = 0.0;
                for (std::size_t d = 0; d < hd; ++d) dot += double(qh[d]) * double(static_cast<float>(kh[d]));
                scores[t] = static_cast<float>(dot);
                mx = std::max(mx, scores[t]);
            }
            double lsum = 0.0;
            for (std::size_t t = 0; t < kv_len; ++t) {
                scores[t] = std::exp(scores[t] - mx);
                lsum += scores[t];
            }
            for (std::size_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (std::size_t t = 0; t < kv_len; ++t) {
                    const sycl::half* vh = d_vc.as<sycl::half>() + (t * n_kv + kvh) * hd;
                    acc += scores[t] * double(static_cast<float>(vh[d]));
                }
                const float ref = static_cast<float>(acc / lsum);
                max_err = std::max(max_err, std::abs(d_out.as<float>()[h * hd + d] - ref));
            }
        }
        REQUIRE(max_err < 2e-3f, "512d FlashDecode attention max_err=" + std::to_string(max_err));
    }

    // Part B: SWA Ring-Buffer wraparound test (W=8, ring=12, write pos=0..15, attend at pos=15 -> [8..15])
    {
        constexpr std::size_t n_q = 4, n_kv = 2, hd = 256, W = 8, ring = 12, total_pos = 16;
        auto d_kc = iearc::UsmBuffer::allocate(ctx, ring * n_kv * hd * sizeof(sycl::half), iearc::AllocKind::Shared);
        auto d_vc = iearc::UsmBuffer::allocate(ctx, ring * n_kv * hd * sizeof(sycl::half), iearc::AllocKind::Shared);
        auto d_k = iearc::UsmBuffer::allocate(ctx, total_pos * n_kv * hd * sizeof(float), iearc::AllocKind::Shared);
        auto d_v = iearc::UsmBuffer::allocate(ctx, total_pos * n_kv * hd * sizeof(float), iearc::AllocKind::Shared);
        auto d_pos = iearc::UsmBuffer::allocate(ctx, total_pos * sizeof(std::int32_t), iearc::AllocKind::Shared);
        for (std::size_t i = 0; i < total_pos * n_kv * hd; ++i) {
            d_k.as<float>()[i] = dist(rng);
            d_v.as<float>()[i] = dist(rng);
        }
        for (std::size_t t = 0; t < total_pos; ++t) d_pos.as<std::int32_t>()[t] = static_cast<std::int32_t>(t);

        iearc::kernels::rope_and_kv_write_fp16(
            q, d_k.as<float>(), d_v.as<float>(), nullptr,
            d_kc.as<sycl::half>(), d_vc.as<sycl::half>(), d_pos.as<std::int32_t>(),
            total_pos, n_kv, hd, hd, 10000.0f, 1e-6f, 0.0f, nullptr, nullptr,
            /*v_weightless_norm=*/true, /*kv_ring_size=*/ring).wait_and_throw();

        auto d_q = iearc::UsmBuffer::allocate(ctx, n_q * hd * sizeof(float), iearc::AllocKind::Shared);
        for (std::size_t i = 0; i < n_q * hd; ++i) d_q.as<float>()[i] = dist(rng);
        auto d_qpos = iearc::UsmBuffer::allocate(ctx, sizeof(std::int32_t), iearc::AllocKind::Shared);
        *d_qpos.as<std::int32_t>() = 15;
        auto d_out = iearc::UsmBuffer::allocate(ctx, n_q * hd * sizeof(float), iearc::AllocKind::Shared);

        iearc::kernels::attention_gqa_causal_f32(
            q, d_q.as<float>(), nullptr, d_kc.as<sycl::half>(), d_vc.as<sycl::half>(),
            d_out.as<float>(), d_qpos.as<std::int32_t>(),
            1, n_q, n_kv, hd, 1.0f, hd, 0, nullptr, total_pos,
            nullptr, nullptr, 0, 4, /*sliding_window=*/W, /*kv_ring_size=*/ring).wait_and_throw();

        float max_err = 0.0f;
        const std::size_t group = n_q / n_kv;
        for (std::size_t h = 0; h < n_q; ++h) {
            const std::size_t kvh = h / group;
            const float* qh = d_q.as<float>() + h * hd;
            std::vector<float> scores(W);
            float mx = -std::numeric_limits<float>::infinity();
            for (std::size_t i = 0; i < W; ++i) {
                const std::size_t slot = (8 + i) % ring;
                const sycl::half* kh = d_kc.as<sycl::half>() + (slot * n_kv + kvh) * hd;
                double dot = 0.0;
                for (std::size_t d = 0; d < hd; ++d) dot += double(qh[d]) * double(static_cast<float>(kh[d]));
                scores[i] = static_cast<float>(dot);
                mx = std::max(mx, scores[i]);
            }
            double lsum = 0.0;
            for (std::size_t i = 0; i < W; ++i) {
                scores[i] = std::exp(scores[i] - mx);
                lsum += scores[i];
            }
            for (std::size_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (std::size_t i = 0; i < W; ++i) {
                    const std::size_t slot = (8 + i) % ring;
                    const sycl::half* vh = d_vc.as<sycl::half>() + (slot * n_kv + kvh) * hd;
                    acc += scores[i] * double(static_cast<float>(vh[d]));
                }
                max_err = std::max(max_err, std::abs(d_out.as<float>()[h * hd + d] - static_cast<float>(acc / lsum)));
            }
        }
        REQUIRE(max_err < 2e-3f, "SWA ring-buffer attention max_err=" + std::to_string(max_err));
    }

    std::cout << "[PASS] test_gemma4_rope_512_and_swa_attn\n";
    return 0;
}

int test_gemma4_moe_geglu_and_scale(iearc::DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    constexpr std::size_t M = 2, H = 128, n_exp = 16, top_k = 4, inter = 64;
    auto dx = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float), iearc::AllocKind::Shared);
    auto dgw = iearc::UsmBuffer::allocate(ctx, n_exp * H * sizeof(float), iearc::AllocKind::Shared);
    auto dpes = iearc::UsmBuffer::allocate(ctx, n_exp * sizeof(float), iearc::AllocKind::Shared);
    auto dlogits = iearc::UsmBuffer::allocate(ctx, M * n_exp * sizeof(float), iearc::AllocKind::Shared);
    auto dids = iearc::UsmBuffer::allocate(ctx, M * top_k * sizeof(std::int32_t), iearc::AllocKind::Shared);
    auto dw = iearc::UsmBuffer::allocate(ctx, M * top_k * sizeof(float), iearc::AllocKind::Shared);

    for (std::size_t i = 0; i < M * H; ++i) dx.as<float>()[i] = dist(rng);
    for (std::size_t i = 0; i < n_exp * H; ++i) dgw.as<float>()[i] = dist(rng);
    for (std::size_t i = 0; i < n_exp; ++i) dpes.as<float>()[i] = 0.5f + 0.1f * static_cast<float>(i);

    iearc::kernels::moe_router_topk_f32(
        q, dx.as<float>(), dgw.as<float>(), dids.as<std::int32_t>(), dw.as<float>(),
        M, H, n_exp, top_k, true, dlogits.as<float>(), dpes.as<float>()).wait_and_throw();

    // Verify per_expert_scale applied AFTER top-k renorm
    for (std::size_t m = 0; m < M; ++m) {
        std::vector<float> logits(n_exp);
        float mx = -1e30f;
        for (std::size_t e = 0; e < n_exp; ++e) {
            float dot = 0.0f;
            for (std::size_t i = 0; i < H; ++i) dot += dx.as<float>()[m * H + i] * dgw.as<float>()[e * H + i];
            logits[e] = dot;
            mx = std::max(mx, dot);
        }
        float sum = 0.0f;
        for (auto& v : logits) { v = std::exp(v - mx); sum += v; }
        for (auto& v : logits) v /= sum;

        std::vector<std::pair<float, std::int32_t>> pairs;
        for (std::size_t e = 0; e < n_exp; ++e) pairs.emplace_back(logits[e], static_cast<std::int32_t>(e));
        std::sort(pairs.begin(), pairs.end(), [](auto a, auto b) { return a.first > b.first; });
        float wsum = 0.0f;
        for (std::size_t k = 0; k < top_k; ++k) wsum += pairs[k].first;
        for (std::size_t k = 0; k < top_k; ++k) {
            REQUIRE(dids.as<std::int32_t>()[m * top_k + k] == pairs[k].second, "MoE topk_id mismatch");
            const float ref_w = (pairs[k].first / wsum) * dpes.as<float>()[pairs[k].second];
            REQUIRE(std::abs(dw.as<float>()[m * top_k + k] - ref_w) < 1e-5f, "MoE per_expert_scale weight mismatch");
        }
    }

    // Verify GeGLU MoE kernel vs CPU dequantized reference
    auto pack_q4 = [&](std::size_t rows, std::size_t cols, std::vector<float>& deq_out, iearc::TensorView& tv) {
        const std::size_t n = rows * cols;
        const std::size_t qs_b = n / 2;
        const std::size_t sc_c = n / 32;
        auto buf = iearc::UsmBuffer::allocate(ctx, qs_b + sc_c * sizeof(sycl::half), iearc::AllocKind::Shared);
        auto* qs = buf.as<std::uint8_t>();
        auto* sc = reinterpret_cast<sycl::half*>(qs + qs_b);
        deq_out.resize(n);
        for (std::size_t sb = 0; sb < sc_c; ++sb) {
            const float s = 0.05f + 0.01f * static_cast<float>(sb % 7);
            sc[sb] = sycl::half(s);
            const float sf = static_cast<float>(sc[sb]);
            for (std::size_t l = 0; l < 16; ++l) {
                const int lo = static_cast<int>((sb * 17 + l * 3) % 15) - 7;
                const int hi = static_cast<int>((sb * 13 + l * 5) % 15) - 7;
                qs[sb * 16 + l] = static_cast<std::uint8_t>((lo + 8) | ((hi + 8) << 4));
                deq_out[sb * 32 + l] = static_cast<float>(lo) * sf;
                deq_out[sb * 32 + 16 + l] = static_cast<float>(hi) * sf;
            }
        }
        tv.data = buf.data();
        tv.dtype = iearc::DType::Q4_ARC_G32;
        tv.byte_size = qs_b + sc_c * sizeof(sycl::half);
        tv.ndim = 3;
        tv.shape[0] = n_exp;
        tv.shape[1] = rows / n_exp;
        tv.shape[2] = cols;
        return buf;
    };

    std::vector<float> g_deq, u_deq;
    iearc::TensorView tv_g, tv_u;
    auto bg = pack_q4(n_exp * inter, H, g_deq, tv_g);
    auto bu = pack_q4(n_exp * inter, H, u_deq, tv_u);
    auto dmid = iearc::UsmBuffer::allocate(ctx, M * top_k * inter * sizeof(float), iearc::AllocKind::Shared);

    iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
        q, dx.as<float>(), tv_g, tv_u, dids.as<std::int32_t>(), dmid.as<float>(),
        M, top_k, inter, H, /*use_geglu=*/true).wait_and_throw();

    float max_err = 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t k = 0; k < top_k; ++k) {
            const std::size_t e = static_cast<std::size_t>(dids.as<std::int32_t>()[m * top_k + k]);
            for (std::size_t r = 0; r < inter; ++r) {
                float vg = 0.0f, vu = 0.0f;
                for (std::size_t c = 0; c < H; ++c) {
                    const float xv = dx.as<float>()[m * H + c];
                    vg += g_deq[(e * inter + r) * H + c] * xv;
                    vu += u_deq[(e * inter + r) * H + c] * xv;
                }
                const float ref = gelu_tanh_ref(vg) * vu;
                max_err = std::max(max_err, std::abs(dmid.as<float>()[(m * top_k + k) * inter + r] - ref));
            }
        }
    }
    REQUIRE(max_err < 1e-4f, "MoE GeGLU max_err=" + std::to_string(max_err));

    std::cout << "[PASS] test_gemma4_moe_geglu_and_scale\n";
    return 0;
}

int test_gemma4_tokenizer_roundtrip() {
    const std::string tj = R"({
        "model": "gemma4",
        "bos_token_id": 2,
        "eos_token_id": 1,
        "eot_token_id": 5,
        "padding_token_id": 0,
        "tokens": [
            "<pad>", "<eos>", "<bos>", "<|turn>", "<|think|>", "<turn|>",
            "\n", "h", "e", "l", "o", "he", "llo", "hello",
            "\u2581", "\u2581w", "o2", "\u2581world", "w", "r", "d", "\u2581wo", "\u2581wor", "\u2581worl",
            "<0x21>"
        ],
        "token_type": [
            3, 3, 3, 3, 3, 3,
            1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            6
        ],
        "merges": [
            "h e", "l o", "l lo", "he llo",
            "\u2581 w", "\u2581w o", "\u2581wo r", "\u2581wor l", "\u2581worl d"
        ]
    })";
    auto tok = iearc::BpeTokenizer::from_json(tj);
    REQUIRE(tok.is_gemma4(), "Expected Gemma4 tokenizer mode");
    REQUIRE(tok.is_eos(1) && tok.is_eos(5), "Expected both eos and eot (<turn|>) as EOS");

    const std::string prompt = "<bos><|turn>hello world!\n<turn|>";
    const auto ids = tok.encode(prompt, true);
    // Expected: <bos>(2), <|turn>(3), hello(13), ▁world(17), <0x21>(24), \n(6), <turn|>(5)
    REQUIRE(ids.size() == 7, "Unexpected token count: " + std::to_string(ids.size()));
    REQUIRE(ids[0] == 2 && ids[1] == 3 && ids[2] == 13 && ids[3] == 17 && ids[4] == 24 && ids[5] == 6 && ids[6] == 5,
            "Unexpected Gemma4 token IDs");
    REQUIRE(tok.decode(ids, false) == prompt, "Full round-trip mismatch: " + tok.decode(ids, false));
    REQUIRE(tok.decode(ids, true) == "hello world!\n", "Skip-special decode mismatch");
    std::cout << "[PASS] test_gemma4_tokenizer_roundtrip\n";
    return 0;
}

int test_fused_qkv_geglu_and_gpu_sampler(iearc::DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1) Test fused rmsnorm_qkv_q4_arc_f32 + rmsnorm_gate_up_swiglu_q4_arc_f32(use_geglu=true) + rmsnorm_add_and_scale_dev_f32
    constexpr std::size_t K = 256, N_q = 128, N_k = 64, N_v = 64;
    auto pack_q4 = [&](std::size_t rows, std::size_t cols, std::uint32_t seed_off,
                       std::vector<float>& deq_out, iearc::TensorView& tv) {
        const std::size_t n = rows * cols;
        const std::size_t qs_b = n / 2;
        const std::size_t sc_c = n / 32;
        auto buf = iearc::UsmBuffer::allocate(ctx, qs_b + sc_c * sizeof(sycl::half), iearc::AllocKind::Shared);
        auto* qs = buf.as<std::uint8_t>();
        auto* sc = reinterpret_cast<sycl::half*>(qs + qs_b);
        deq_out.resize(n);
        for (std::size_t sb = 0; sb < sc_c; ++sb) {
            const float s = 0.04f + 0.01f * static_cast<float>((sb + seed_off) % 9);
            sc[sb] = sycl::half(s);
            const float sf = static_cast<float>(sc[sb]);
            for (std::size_t l = 0; l < 16; ++l) {
                const int lo = static_cast<int>((sb * 19 + l * 7 + seed_off) % 15) - 7;
                const int hi = static_cast<int>((sb * 11 + l * 5 + seed_off) % 15) - 7;
                qs[sb * 16 + l] = static_cast<std::uint8_t>((lo + 8) | ((hi + 8) << 4));
                deq_out[sb * 32 + l] = static_cast<float>(lo) * sf;
                deq_out[sb * 32 + 16 + l] = static_cast<float>(hi) * sf;
            }
        }
        tv.data = buf.data();
        tv.dtype = iearc::DType::Q4_ARC_G32;
        tv.ndim = 2;
        tv.byte_size = qs_b + sc_c * sizeof(sycl::half);
        tv.shape = {rows, cols, 1, 1};
        return buf;
    };

    auto dx = iearc::UsmBuffer::allocate(ctx, K * sizeof(float), iearc::AllocKind::Shared);
    auto dnw = iearc::UsmBuffer::allocate(ctx, K * sizeof(float), iearc::AllocKind::Shared);
    auto dres = iearc::UsmBuffer::allocate(ctx, K * sizeof(float), iearc::AllocKind::Shared);
    auto dsc = iearc::UsmBuffer::allocate(ctx, sizeof(float), iearc::AllocKind::Shared);
    auto dout_ras = iearc::UsmBuffer::allocate(ctx, K * sizeof(float), iearc::AllocKind::Shared);
    for (std::size_t i = 0; i < K; ++i) {
        dx.as<float>()[i] = dist(rng);
        dnw.as<float>()[i] = 0.8f + 0.3f * dist(rng);
        dres.as<float>()[i] = dist(rng);
    }
    *dsc.as<float>() = 0.73f;

    std::vector<float> x_norm_ref(K);
    double sq = 0.0;
    for (std::size_t i = 0; i < K; ++i) sq += double(dx.as<float>()[i]) * double(dx.as<float>()[i]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / K) + 1e-6f);
    for (std::size_t i = 0; i < K; ++i) x_norm_ref[i] = dx.as<float>()[i] * inv_rms * dnw.as<float>()[i];

    iearc::kernels::rmsnorm_add_and_scale_dev_f32(
        q, dx.as<float>(), dnw.as<float>(), dres.as<float>(), dsc.as<float>(),
        dout_ras.as<float>(), 1, K, 1e-6f).wait_and_throw();
    float err_ras = 0.0f;
    for (std::size_t i = 0; i < K; ++i) {
        const float ref = (dres.as<float>()[i] + x_norm_ref[i]) * 0.73f;
        err_ras = std::max(err_ras, std::abs(dout_ras.as<float>()[i] - ref));
    }
    REQUIRE(err_ras < 1e-5f, "rmsnorm_add_and_scale_dev_f32 max_err=" + std::to_string(err_ras));

    std::vector<float> wq_ref, wk_ref, wv_ref;
    iearc::TensorView tv_q, tv_k, tv_v;
    auto bq = pack_q4(N_q, K, 1, wq_ref, tv_q);
    auto bk = pack_q4(N_k, K, 2, wk_ref, tv_k);
    auto bv = pack_q4(N_v, K, 3, wv_ref, tv_v);
    auto yq = iearc::UsmBuffer::allocate(ctx, N_q * sizeof(float), iearc::AllocKind::Shared);
    auto yk = iearc::UsmBuffer::allocate(ctx, N_k * sizeof(float), iearc::AllocKind::Shared);
    auto yv = iearc::UsmBuffer::allocate(ctx, N_v * sizeof(float), iearc::AllocKind::Shared);
    iearc::kernels::rmsnorm_qkv_q4_arc_f32(
        q, dx.as<float>(), dnw.as<float>(), tv_q, tv_k, &tv_v,
        yq.as<float>(), yk.as<float>(), yv.as<float>(), N_q, N_k, N_v, K, 1e-6f).wait_and_throw();

    auto check_mv = [&](const float* got, const std::vector<float>& W, std::size_t N) {
        float me = 0.0f;
        for (std::size_t r = 0; r < N; ++r) {
            float dot = 0.0f;
            for (std::size_t c = 0; c < K; ++c) dot += W[r * K + c] * x_norm_ref[c];
            me = std::max(me, std::abs(got[r] - dot));
        }
        return me;
    };
    const float err_qkv = std::max({check_mv(yq.as<float>(), wq_ref, N_q),
                                    check_mv(yk.as<float>(), wk_ref, N_k),
                                    check_mv(yv.as<float>(), wv_ref, N_v)});
    REQUIRE(err_qkv < 1e-4f, "rmsnorm_qkv_q4_arc_f32 max_err=" + std::to_string(err_qkv));

    // Fused RMSNorm + Gate/Up + GeGLU
    auto y_geglu = iearc::UsmBuffer::allocate(ctx, N_k * sizeof(float), iearc::AllocKind::Shared);
    iearc::kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
        q, dx.as<float>(), dnw.as<float>(), tv_k, tv_v, y_geglu.as<float>(),
        N_k, K, 1e-6f, 0.0f, /*use_geglu=*/true).wait_and_throw();
    float err_geglu = 0.0f;
    for (std::size_t r = 0; r < N_k; ++r) {
        float dg = 0.0f, du = 0.0f;
        for (std::size_t c = 0; c < K; ++c) {
            dg += wk_ref[r * K + c] * x_norm_ref[c];
            du += wv_ref[r * K + c] * x_norm_ref[c];
        }
        err_geglu = std::max(err_geglu, std::abs(y_geglu.as<float>()[r] - gelu_tanh_ref(dg) * du));
    }
    REQUIRE(err_geglu < 1e-4f, "rmsnorm_gate_up_geglu max_err=" + std::to_string(err_geglu));

    // 2) Test GPU Logit Argmax & Threshold Filter + Penalties + Sampler::sample_candidates
    constexpr std::size_t V = 65539;  // non-multiple of 4 to test tail path!
    auto d_logits = iearc::UsmBuffer::allocate(ctx, V * sizeof(float), iearc::AllocKind::Shared);
    for (std::size_t i = 0; i < V; ++i) d_logits.as<float>()[i] = -20.0f + dist(rng);
    d_logits.as<float>()[12345] = 8.5f;
    d_logits.as<float>()[54321] = 11.25f;  // global argmax
    d_logits.as<float>()[65538] = 9.75f;   // tail token!

    auto blk_m = iearc::UsmBuffer::allocate(ctx, 64 * sizeof(float), iearc::AllocKind::Device);
    auto blk_i = iearc::UsmBuffer::allocate(ctx, 64 * sizeof(std::int32_t), iearc::AllocKind::Device);
    auto hist = iearc::UsmBuffer::allocate(ctx, 128 * sizeof(std::uint32_t), iearc::AllocKind::Device);
    auto dc_vals = iearc::UsmBuffer::allocate(ctx, 4096 * sizeof(float), iearc::AllocKind::Device);
    auto dc_ids = iearc::UsmBuffer::allocate(ctx, 4096 * sizeof(std::int32_t), iearc::AllocKind::Device);
    auto dc_cnt = iearc::UsmBuffer::allocate(ctx, sizeof(std::uint32_t), iearc::AllocKind::Device);
    auto d_cut = iearc::UsmBuffer::allocate(ctx, sizeof(float), iearc::AllocKind::Device);
    auto out_m = iearc::UsmBuffer::allocate(ctx, sizeof(float), iearc::AllocKind::Shared);
    auto out_i = iearc::UsmBuffer::allocate(ctx, sizeof(std::int32_t), iearc::AllocKind::Shared);
    auto c_cnt = iearc::UsmBuffer::allocate(ctx, sizeof(std::uint32_t), iearc::AllocKind::Shared);

    iearc::kernels::logits_argmax_and_filter_f32(
        q, d_logits.as<float>(), V, /*max_cutoff_delta=*/5.0f, /*target_min_cands=*/3, 4096,
        blk_m.as<float>(), blk_i.as<std::int32_t>(), hist.as<std::uint32_t>(),
        dc_vals.as<float>(), dc_ids.as<std::int32_t>(), dc_cnt.as<std::uint32_t>(),
        out_m.as<float>(), out_i.as<std::int32_t>(), d_cut.as<float>(), c_cnt.as<std::uint32_t>()).wait_and_throw();

    REQUIRE(out_i.as<std::int32_t>()[0] == 54321, "GPU argmax mismatch");
    REQUIRE(std::abs(out_m.as<float>()[0] - 11.25f) < 1e-5f, "GPU max_val mismatch");
    REQUIRE(c_cnt.as<std::uint32_t>()[0] == 3u, "Expected exactly 3 candidates above threshold");

    std::vector<float> h_vals(3);
    std::vector<std::int32_t> h_ids(3);
    q.memcpy(h_vals.data(), dc_vals.as<float>(), 3 * sizeof(float));
    q.memcpy(h_ids.data(), dc_ids.as<std::int32_t>(), 3 * sizeof(std::int32_t));
    q.wait_and_throw();

    iearc::SamplingParams sp{};
    sp.temperature = 0.7f;
    sp.top_k = 40;
    sp.top_p = 0.9f;
    sp.seed = 42;
    iearc::Sampler s_gpu(sp), s_cpu(sp);
    const std::int32_t tok_gpu = s_gpu.sample_candidates(h_vals.data(), h_ids.data(), 3);
    const std::int32_t tok_cpu = s_cpu.sample(d_logits.as<float>(), V);
    REQUIRE(tok_gpu == tok_cpu, "GPU candidate sampler mismatch vs CPU full-vocab sampler");

    std::cout << "[PASS] test_fused_qkv_geglu_and_gpu_sampler\n";
    return 0;
}

}  // namespace

int main() {
    try {
        iearc::DeviceContext ctx(false, true);
        if (test_gemma4_elementwise_ops(ctx) != 0) return 1;
        if (test_gemma4_rope_512_and_swa_attn(ctx) != 0) return 1;
        if (test_gemma4_moe_geglu_and_scale(ctx) != 0) return 1;
        if (test_fused_qkv_geglu_and_gpu_sampler(ctx) != 0) return 1;
        if (test_gemma4_tokenizer_roundtrip() != 0) return 1;
        std::cout << "ALL GEMMA 4 KERNEL & TOKENIZER TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
