#include "core/device_context.hpp"
#include "core/log.hpp"
#include "core/memory.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/cpu_ref.hpp"
#include "kernels/deltanet_sycl.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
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

struct ErrMetrics {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
};

ErrMetrics compare_f32(const float* got, const float* expected, std::size_t n) {
    ErrMetrics m{};
    for (std::size_t i = 0; i < n; ++i) {
        const float diff = std::fabs(got[i] - expected[i]);
        const float denom = std::max(1e-3f, std::fabs(expected[i]));
        m.max_abs = std::max(m.max_abs, diff);
        m.max_rel = std::max(m.max_rel, diff / denom);
    }
    return m;
}

void fill_deterministic(float* dst, std::size_t n, float scale, std::uint32_t seed) {
    std::uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
        dst[i] = u * scale;
    }
}

void fill_deterministic_fp16(sycl::half* dst, std::size_t n, float scale, std::uint32_t seed) {
    std::uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
        dst[i] = sycl::half(u * scale);
    }
}

int test_gqa_attention(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();
    constexpr std::size_t n_q_heads = 16;
    constexpr std::size_t n_kv_heads = 4;
    constexpr std::size_t head_dim = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Allocate KV cache [2048, 4, 256] FP16
    constexpr std::size_t max_seq = 2048;
    auto K_cache = iearc::UsmBuffer::allocate(ctx, max_seq * n_kv_heads * head_dim * sizeof(sycl::half));
    auto V_cache = iearc::UsmBuffer::allocate(ctx, max_seq * n_kv_heads * head_dim * sizeof(sycl::half));
    fill_deterministic_fp16(K_cache.as<sycl::half>(), max_seq * n_kv_heads * head_dim, 0.5f, 1001);
    fill_deterministic_fp16(V_cache.as<sycl::half>(), max_seq * n_kv_heads * head_dim, 0.5f, 1002);

    // 1. Decode M=1 (kv_len=64, single-stage, interleaved Q+gate layout [n_q_heads, 2, head_dim])
    {
        auto q_and_gate = iearc::UsmBuffer::allocate(ctx, n_q_heads * 2 * head_dim * sizeof(float));
        auto out = iearc::UsmBuffer::allocate(ctx, n_q_heads * head_dim * sizeof(float));
        auto pos = iearc::UsmBuffer::allocate(ctx, sizeof(std::int32_t));
        fill_deterministic(q_and_gate.as<float>(), n_q_heads * 2 * head_dim, 1.0f, 1003);
        pos.as<std::int32_t>()[0] = 63;

        const float* Q_ptr = q_and_gate.as<float>();
        const float* gate_ptr = Q_ptr + head_dim;

        iearc::kernels::attention_gqa_causal_f32(
            q, Q_ptr, gate_ptr, K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
            out.as<float>(), pos.as<std::int32_t>(),
            1, n_q_heads, n_kv_heads, head_dim, scale,
            2 * head_dim, 2 * head_dim).wait_and_throw();

        std::vector<float> ref(n_q_heads * head_dim);
        iearc::ref::attention_gqa_causal_f32(
            Q_ptr, gate_ptr, K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
            ref.data(), pos.as<std::int32_t>(),
            1, n_q_heads, n_kv_heads, head_dim, scale,
            2 * head_dim, 2 * head_dim);

        const auto e = compare_f32(out.as<float>(), ref.data(), ref.size());
        std::cout << "[TEST] gqa_decode_single_kv64+gate  | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 1e-5f, "gqa_decode_single_kv64+gate error too high");
    }

    // 2. Decode M=1 (kv_len=2048, 2-stage FlashDecoding Split-KV!)
    {
        constexpr std::size_t max_splits = 16;
        auto q_and_gate = iearc::UsmBuffer::allocate(ctx, n_q_heads * 2 * head_dim * sizeof(float));
        auto out = iearc::UsmBuffer::allocate(ctx, n_q_heads * head_dim * sizeof(float));
        auto pos = iearc::UsmBuffer::allocate(ctx, sizeof(std::int32_t));
        auto p_out = iearc::UsmBuffer::allocate(ctx, n_q_heads * max_splits * head_dim * sizeof(float));
        auto p_m = iearc::UsmBuffer::allocate(ctx, n_q_heads * max_splits * sizeof(float));
        auto p_l = iearc::UsmBuffer::allocate(ctx, n_q_heads * max_splits * sizeof(float));

        fill_deterministic(q_and_gate.as<float>(), n_q_heads * 2 * head_dim, 1.0f, 1010);
        pos.as<std::int32_t>()[0] = 2047;

        iearc::kernels::FlashDecodeScratch scratch{
            p_out.as<float>(), p_m.as<float>(), p_l.as<float>(), max_splits
        };
        const float* Q_ptr = q_and_gate.as<float>();
        const float* gate_ptr = Q_ptr + head_dim;

        iearc::kernels::attention_gqa_causal_f32(
            q, Q_ptr, gate_ptr, K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
            out.as<float>(), pos.as<std::int32_t>(),
            1, n_q_heads, n_kv_heads, head_dim, scale,
            2 * head_dim, 2 * head_dim, &scratch, 2048).wait_and_throw();

        std::vector<float> ref(n_q_heads * head_dim);
        iearc::ref::attention_gqa_causal_f32(
            Q_ptr, gate_ptr, K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
            ref.data(), pos.as<std::int32_t>(),
            1, n_q_heads, n_kv_heads, head_dim, scale,
            2 * head_dim, 2 * head_dim);

        const auto e = compare_f32(out.as<float>(), ref.data(), ref.size());
        std::cout << "[TEST] gqa_flash_decode_splitkv2048 | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 1e-5f, "gqa_flash_decode_splitkv2048 error too high");
    }

    // 3. Prefill M=24 causal (positions 16..39) with output gate
    {
        constexpr std::size_t M = 24;
        auto q_and_gate = iearc::UsmBuffer::allocate(ctx, M * n_q_heads * 2 * head_dim * sizeof(float));
        auto out = iearc::UsmBuffer::allocate(ctx, M * n_q_heads * head_dim * sizeof(float));
        auto pos = iearc::UsmBuffer::allocate(ctx, M * sizeof(std::int32_t));
        fill_deterministic(q_and_gate.as<float>(), M * n_q_heads * 2 * head_dim, 1.0f, 1020);
        for (std::size_t t = 0; t < M; ++t) {
            pos.as<std::int32_t>()[t] = static_cast<std::int32_t>(16 + t);
        }

        const float* Q_ptr = q_and_gate.as<float>();
        const float* gate_ptr = Q_ptr + head_dim;

        iearc::kernels::attention_gqa_causal_f32(
            q, Q_ptr, gate_ptr, K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
            out.as<float>(), pos.as<std::int32_t>(),
            M, n_q_heads, n_kv_heads, head_dim, scale,
            2 * head_dim, 2 * head_dim).wait_and_throw();

        std::vector<float> ref(M * n_q_heads * head_dim);
        iearc::ref::attention_gqa_causal_f32(
            Q_ptr, gate_ptr, K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
            ref.data(), pos.as<std::int32_t>(),
            M, n_q_heads, n_kv_heads, head_dim, scale,
            2 * head_dim, 2 * head_dim);

        const auto e = compare_f32(out.as<float>(), ref.data(), ref.size());
        std::cout << "[TEST] gqa_prefill_causal_M24+gate  | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 1e-5f, "gqa_prefill_causal_M24+gate error too high");
    }

    return 0;
}

int test_deltanet(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();
    constexpr std::size_t n_qk_heads = 16;
    constexpr std::size_t n_v_heads = 32;
    constexpr std::size_t head_dim = 128;
    constexpr std::size_t channels = 2 * n_qk_heads * head_dim + n_v_heads * head_dim;  // 8192
    constexpr std::size_t v_dim = n_v_heads * head_dim;  // 4096
    constexpr float eps = 1e-6f;

    // 1. Causal Conv1D + SiLU (M=16 multi-token + state verification)
    {
        constexpr std::size_t M = 16;
        auto in_qkv = iearc::UsmBuffer::allocate(ctx, M * channels * sizeof(float));
        auto conv_w = iearc::UsmBuffer::allocate(ctx, channels * 4 * sizeof(float));
        auto state_gpu = iearc::UsmBuffer::allocate(ctx, 3 * channels * sizeof(float));
        auto out_gpu = iearc::UsmBuffer::allocate(ctx, M * channels * sizeof(float));

        fill_deterministic(in_qkv.as<float>(), M * channels, 1.0f, 2001);
        fill_deterministic(conv_w.as<float>(), channels * 4, 0.5f, 2002);
        fill_deterministic(state_gpu.as<float>(), 3 * channels, 0.5f, 2003);

        std::vector<float> state_ref(state_gpu.as<float>(), state_gpu.as<float>() + 3 * channels);
        std::vector<float> out_ref(M * channels);

        iearc::kernels::causal_conv1d_silu_f32(
            q, in_qkv.as<float>(), conv_w.as<float>(), state_gpu.as<float>(),
            out_gpu.as<float>(), M, channels).wait_and_throw();

        iearc::ref::causal_conv1d_silu_f32(
            in_qkv.as<float>(), conv_w.as<float>(), state_ref.data(), out_ref.data(), M, channels);

        const auto eo = compare_f32(out_gpu.as<float>(), out_ref.data(), out_ref.size());
        const auto es = compare_f32(state_gpu.as<float>(), state_ref.data(), state_ref.size());
        std::cout << "[TEST] causal_conv1d_silu_M16       | out_err=" << eo.max_abs
                  << " state_err=" << es.max_abs << "\n";
        REQUIRE(eo.max_abs < 1e-5f && es.max_abs == 0.0f, "causal_conv1d_silu_f32 mismatch");
    }

    // 2. Gated DeltaNet Step (M=1 decode & M=16 multi-token register-resident prefill)
    for (std::size_t M : {std::size_t(1), std::size_t(16)}) {
        auto qkv_conv = iearc::UsmBuffer::allocate(ctx, M * channels * sizeof(float));
        auto z_gate = iearc::UsmBuffer::allocate(ctx, M * v_dim * sizeof(float));
        auto alpha = iearc::UsmBuffer::allocate(ctx, M * n_v_heads * sizeof(float));
        auto beta_raw = iearc::UsmBuffer::allocate(ctx, M * n_v_heads * sizeof(float));
        auto dt_bias = iearc::UsmBuffer::allocate(ctx, n_v_heads * sizeof(float));
        auto ssm_a = iearc::UsmBuffer::allocate(ctx, n_v_heads * sizeof(float));
        auto ssm_norm = iearc::UsmBuffer::allocate(ctx, head_dim * sizeof(float));
        auto state_gpu = iearc::UsmBuffer::allocate(ctx, n_v_heads * head_dim * head_dim * sizeof(float));
        auto out_gpu = iearc::UsmBuffer::allocate(ctx, M * v_dim * sizeof(float));

        fill_deterministic(qkv_conv.as<float>(), M * channels, 1.0f, 3001 + static_cast<std::uint32_t>(M));
        fill_deterministic(z_gate.as<float>(), M * v_dim, 1.0f, 3002);
        fill_deterministic(alpha.as<float>(), M * n_v_heads, 1.0f, 3003);
        fill_deterministic(beta_raw.as<float>(), M * n_v_heads, 1.0f, 3004);
        fill_deterministic(dt_bias.as<float>(), n_v_heads, 0.5f, 3005);
        for (std::size_t h = 0; h < n_v_heads; ++h) {
            ssm_a.as<float>()[h] = -0.5f - 0.05f * static_cast<float>(h);  // negative decay
        }
        fill_deterministic(ssm_norm.as<float>(), head_dim, 0.5f, 3006);
        fill_deterministic(state_gpu.as<float>(), n_v_heads * head_dim * head_dim, 0.2f, 3007);

        std::vector<float> state_ref(
            state_gpu.as<float>(), state_gpu.as<float>() + n_v_heads * head_dim * head_dim);
        std::vector<float> out_ref(M * v_dim);

        iearc::kernels::gated_deltanet_step_f32(
            q, qkv_conv.as<float>(), z_gate.as<float>(), alpha.as<float>(), beta_raw.as<float>(),
            dt_bias.as<float>(), ssm_a.as<float>(), ssm_norm.as<float>(),
            state_gpu.as<float>(), out_gpu.as<float>(),
            M, n_qk_heads, n_v_heads, head_dim, eps, 0.0f).wait_and_throw();

        iearc::ref::gated_deltanet_f32(
            qkv_conv.as<float>(), z_gate.as<float>(), alpha.as<float>(), beta_raw.as<float>(),
            dt_bias.as<float>(), ssm_a.as<float>(), ssm_norm.as<float>(),
            state_ref.data(), out_ref.data(),
            M, n_qk_heads, n_v_heads, head_dim, eps, 0.0f);

        const auto eo = compare_f32(out_gpu.as<float>(), out_ref.data(), out_ref.size());
        const auto es = compare_f32(state_gpu.as<float>(), state_ref.data(), state_ref.size());
        std::cout << "[TEST] gated_deltanet_M=" << std::left << std::setw(12) << M
                  << "| out_err=" << eo.max_abs << " state_err=" << es.max_abs << "\n";
        REQUIRE(eo.max_abs < 2e-5f && es.max_abs < 2e-5f, "gated_deltanet_step_f32 mismatch");
    }

    return 0;
}

void run_benchmarks_3b(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();
    std::cout << "\n=== Intel Arc B390 Live Benchmarks: Hybrid Attention & DeltaNet ===\n";

    // 1. FlashDecoding Split-KV vs Single-stage at 4K and 16K context
    constexpr std::size_t n_q_heads = 16, n_kv_heads = 4, head_dim = 256;
    constexpr std::size_t max_seq = 16384, max_splits = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto K_cache = iearc::UsmBuffer::allocate(ctx, max_seq * n_kv_heads * head_dim * sizeof(sycl::half));
    auto V_cache = iearc::UsmBuffer::allocate(ctx, max_seq * n_kv_heads * head_dim * sizeof(sycl::half));
    auto q_gate = iearc::UsmBuffer::allocate(ctx, n_q_heads * 2 * head_dim * sizeof(float));
    auto out = iearc::UsmBuffer::allocate(ctx, n_q_heads * head_dim * sizeof(float));
    auto pos = iearc::UsmBuffer::allocate(ctx, sizeof(std::int32_t));
    auto p_out = iearc::UsmBuffer::allocate(ctx, n_q_heads * max_splits * head_dim * sizeof(float));
    auto p_m = iearc::UsmBuffer::allocate(ctx, n_q_heads * max_splits * sizeof(float));
    auto p_l = iearc::UsmBuffer::allocate(ctx, n_q_heads * max_splits * sizeof(float));
    iearc::kernels::FlashDecodeScratch scratch{p_out.as<float>(), p_m.as<float>(), p_l.as<float>(), max_splits};

    fill_deterministic(q_gate.as<float>(), n_q_heads * 2 * head_dim, 0.5f, 4001);

    for (std::size_t kv_len : {std::size_t(4096), std::size_t(16384)}) {
        pos.as<std::int32_t>()[0] = static_cast<std::int32_t>(kv_len - 1);
        for (bool use_split : {false, true}) {
            const iearc::kernels::FlashDecodeScratch* sc = use_split ? &scratch : nullptr;
            for (int i = 0; i < 3; ++i) {
                iearc::kernels::attention_gqa_causal_f32(
                    q, q_gate.as<float>(), q_gate.as<float>() + head_dim,
                    K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
                    out.as<float>(), pos.as<std::int32_t>(),
                    1, n_q_heads, n_kv_heads, head_dim, scale,
                    2 * head_dim, 2 * head_dim, sc, kv_len).wait_and_throw();
            }
            constexpr int kIters = 20;
            double total_ms = 0.0;
            for (int i = 0; i < kIters; ++i) {
                iearc::ScopedTimer timer("gqa");
                iearc::kernels::attention_gqa_causal_f32(
                    q, q_gate.as<float>(), q_gate.as<float>() + head_dim,
                    K_cache.as<sycl::half>(), V_cache.as<sycl::half>(),
                    out.as<float>(), pos.as<std::int32_t>(),
                    1, n_q_heads, n_kv_heads, head_dim, scale,
                    2 * head_dim, 2 * head_dim, sc, kv_len).wait_and_throw();
                total_ms += timer.elapsed_ms();
            }
            const double avg_ms = total_ms / kIters;
            const double kv_bytes = 2.0 * static_cast<double>(kv_len) * n_kv_heads * head_dim * sizeof(sycl::half);
            const double gb_s = kv_bytes / (avg_ms * 1e6);
            std::cout << "  [GQA   ] " << (use_split ? "FlashDecode SplitKV " : "SingleStage GQA     ")
                      << "kv=" << std::setw(5) << kv_len
                      << " | " << std::fixed << std::setprecision(3) << avg_ms << " ms"
                      << " | " << std::setprecision(2) << gb_s << " GB/s\n";
        }
    }

    // 2. Gated DeltaNet M=1 (decode) and M=64 (register-resident prefill)
    constexpr std::size_t n_qk = 16, n_v = 32, d_ssm = 128, ch = 8192, v_dim = 4096;
    auto qkv_c = iearc::UsmBuffer::allocate(ctx, 64 * ch * sizeof(float));
    auto z_g = iearc::UsmBuffer::allocate(ctx, 64 * v_dim * sizeof(float));
    auto alp = iearc::UsmBuffer::allocate(ctx, 64 * n_v * sizeof(float));
    auto bet = iearc::UsmBuffer::allocate(ctx, 64 * n_v * sizeof(float));
    auto dtb = iearc::UsmBuffer::allocate(ctx, n_v * sizeof(float));
    auto sa = iearc::UsmBuffer::allocate(ctx, n_v * sizeof(float));
    auto sn = iearc::UsmBuffer::allocate(ctx, d_ssm * sizeof(float));
    auto st = iearc::UsmBuffer::allocate(ctx, n_v * d_ssm * d_ssm * sizeof(float));
    auto dout = iearc::UsmBuffer::allocate(ctx, 64 * v_dim * sizeof(float));
    for (std::size_t h = 0; h < n_v; ++h) sa.as<float>()[h] = -0.5f;

    for (std::size_t M : {std::size_t(1), std::size_t(64)}) {
        for (int i = 0; i < 3; ++i) {
            iearc::kernels::gated_deltanet_step_f32(
                q, qkv_c.as<float>(), z_g.as<float>(), alp.as<float>(), bet.as<float>(),
                dtb.as<float>(), sa.as<float>(), sn.as<float>(), st.as<float>(), dout.as<float>(),
                M, n_qk, n_v, d_ssm, 1e-6f).wait_and_throw();
        }
        constexpr int kIters = 25;
        double sum_ms = 0.0;
        for (int i = 0; i < kIters; ++i) {
            auto ev = iearc::kernels::gated_deltanet_step_f32(
                q, qkv_c.as<float>(), z_g.as<float>(), alp.as<float>(), bet.as<float>(),
                dtb.as<float>(), sa.as<float>(), sn.as<float>(), st.as<float>(), dout.as<float>(),
                M, n_qk, n_v, d_ssm, 1e-6f);
            ev.wait_and_throw();
            sum_ms += iearc::DeviceContext::event_elapsed_ms(ev);
        }
        const double avg_ms = sum_ms / kIters;
        const double state_rw_bytes = 2.0 * static_cast<double>(n_v * d_ssm * d_ssm) * sizeof(float);
        std::cout << "  [SSM   ] GatedDeltaNet RegRes  M=" << std::setw(3) << M
                  << "   | " << std::fixed << std::setprecision(3) << avg_ms << " ms"
                  << " (" << std::setprecision(3) << (avg_ms / static_cast<double>(M)) << " ms/tok, "
                  << std::setprecision(1) << (state_rw_bytes / (avg_ms * 1e6)) << " GB/s state)\n";
    }
}

}  // namespace

int main() {
    try {
        iearc::DeviceContext ctx(/*enable_profiling=*/true, /*prefer_level_zero=*/true);

        if (test_gqa_attention(ctx) != 0) return 1;
        if (test_deltanet(ctx) != 0) return 1;

        run_benchmarks_3b(ctx);

        std::cout << "\nALL PHASE-3B HYBRID ATTENTION & DELTANET TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
}
