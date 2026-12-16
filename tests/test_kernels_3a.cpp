#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/cpu_ref.hpp"
#include "kernels/gemm_q4_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"
#include "kernels/ops_sycl.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

// Deterministic pseudo-random float generator in [-scale, +scale]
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

// Quantize FP32 weights [N, K] into a USM Shared Q4_ARC TensorView
iearc::UsmBuffer make_q4_tensor(
    iearc::DeviceContext& ctx,
    std::size_t N,
    std::size_t K,
    iearc::DType dtype,
    std::uint32_t seed,
    iearc::TensorView& out_view) {
    const std::uint64_t numel = static_cast<std::uint64_t>(N) * K;
    const std::uint32_t gs = iearc::dtype_group_size(dtype);
    const std::size_t bytes = iearc::tensor_storage_bytes(dtype, numel);

    auto buf = iearc::UsmBuffer::allocate(ctx, bytes, iearc::AllocKind::Shared);
    std::memset(buf.data(), 0, bytes);

    out_view.name = "test_q4";
    out_view.dtype = dtype;
    out_view.ndim = 2;
    out_view.shape = {N, K, 1, 1};
    out_view.data = buf.data();
    out_view.byte_size = bytes;

    std::vector<float> src(static_cast<std::size_t>(numel));
    fill_deterministic(src.data(), src.size(), 0.25f, seed);

    auto* qs = static_cast<std::uint8_t*>(buf.data());
    auto* scales = reinterpret_cast<sycl::half*>(qs + iearc::q4_scales_offset(numel));

    const std::uint64_t n_groups = numel / gs;
    for (std::uint64_t g = 0; g < n_groups; ++g) {
        float amax = 0.0f;
        for (std::uint32_t i = 0; i < gs; ++i) {
            amax = std::max(amax, std::fabs(src[g * gs + i]));
        }
        const sycl::half sc_h(amax > 0.0f ? (amax / 7.0f) : 0.0f);
        scales[g] = sc_h;
    }

    const std::uint64_t n_sub32 = numel / 32;
    for (std::uint64_t sb = 0; sb < n_sub32; ++sb) {
        const std::uint64_t g = (sb * 32) / gs;
        const float sc = static_cast<float>(scales[g]);
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const int q_lo = std::clamp(
                static_cast<int>(std::lround(src[sb * 32 + j] * inv_sc)), -8, 7);
            const int q_hi = std::clamp(
                static_cast<int>(std::lround(src[sb * 32 + j + 16] * inv_sc)), -8, 7);
            qs[sb * 16 + j] = static_cast<std::uint8_t>(
                ((q_lo + 8) & 0x0F) | (((q_hi + 8) & 0x0F) << 4));
        }
    }

    return buf;
}

int test_ops_correctness(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();

    // 1. RMSNorm (rows=4, dim=4096, weight_offset=1.0f)
    {
        constexpr std::size_t rows = 4, dim = 4096;
        auto x = iearc::UsmBuffer::allocate(ctx, rows * dim * sizeof(float));
        auto w = iearc::UsmBuffer::allocate(ctx, dim * sizeof(float));
        auto y = iearc::UsmBuffer::allocate(ctx, rows * dim * sizeof(float));
        fill_deterministic(x.as<float>(), rows * dim, 2.0f, 101);
        fill_deterministic(w.as<float>(), dim, 0.5f, 102);

        iearc::kernels::rmsnorm_f32(q, x.as<float>(), w.as<float>(), y.as<float>(),
                                    rows, dim, 1e-6f, 1.0f).wait_and_throw();

        std::vector<float> ref(rows * dim);
        iearc::ref::rmsnorm_f32(x.as<float>(), w.as<float>(), ref.data(), rows, dim, 1e-6f, 1.0f);

        const auto e = compare_f32(y.as<float>(), ref.data(), rows * dim);
        std::cout << "[TEST] rmsnorm_f32          | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 1e-5f, "rmsnorm_f32 error too high");
    }

    // 2. Partial RoPE + per-head RMSNorm + FP16 KV Cache Write (Qwen3.5/4 real head config)
    {
        constexpr std::size_t n_tokens = 3, n_heads = 16, n_kv_heads = 4;
        constexpr std::size_t head_dim = 256, rope_dim = 64, max_seq = 64;
        constexpr float freq_base = 10000000.0f, eps = 1e-6f;

        auto q_in = iearc::UsmBuffer::allocate(ctx, n_tokens * n_heads * head_dim * sizeof(float));
        auto q_out = iearc::UsmBuffer::allocate(ctx, n_tokens * n_heads * head_dim * sizeof(float));
        auto q_norm = iearc::UsmBuffer::allocate(ctx, head_dim * sizeof(float));
        auto pos = iearc::UsmBuffer::allocate(ctx, n_tokens * sizeof(std::int32_t));
        fill_deterministic(q_in.as<float>(), n_tokens * n_heads * head_dim, 1.5f, 201);
        fill_deterministic(q_norm.as<float>(), head_dim, 0.4f, 202);
        pos.as<std::int32_t>()[0] = 0;
        pos.as<std::int32_t>()[1] = 17;
        pos.as<std::int32_t>()[2] = 42;

        iearc::kernels::partial_rope_f32(
            q, q_in.as<float>(), q_norm.as<float>(), q_out.as<float>(),
            pos.as<std::int32_t>(), n_tokens, n_heads, head_dim, rope_dim,
            freq_base, eps, 0.0f).wait_and_throw();

        std::vector<float> q_ref(n_tokens * n_heads * head_dim);
        iearc::ref::partial_rope_f32(
            q_in.as<float>(), q_norm.as<float>(), q_ref.data(),
            pos.as<std::int32_t>(), n_tokens, n_heads, head_dim, rope_dim,
            freq_base, eps, 0.0f);

        const auto eq = compare_f32(q_out.as<float>(), q_ref.data(), q_ref.size());
        std::cout << "[TEST] partial_rope_f32     | max_abs=" << eq.max_abs
                  << " max_rel=" << eq.max_rel << "\n";
        REQUIRE(eq.max_abs < 1e-5f, "partial_rope_f32 error too high");

        // Fused K-RMSNorm + RoPE + KV Cache FP16 write
        auto k_in = iearc::UsmBuffer::allocate(ctx, n_tokens * n_kv_heads * head_dim * sizeof(float));
        auto v_in = iearc::UsmBuffer::allocate(ctx, n_tokens * n_kv_heads * head_dim * sizeof(float));
        auto k_cache = iearc::UsmBuffer::allocate(ctx, max_seq * n_kv_heads * head_dim * sizeof(sycl::half));
        auto v_cache = iearc::UsmBuffer::allocate(ctx, max_seq * n_kv_heads * head_dim * sizeof(sycl::half));
        fill_deterministic(k_in.as<float>(), n_tokens * n_kv_heads * head_dim, 1.5f, 203);
        fill_deterministic(v_in.as<float>(), n_tokens * n_kv_heads * head_dim, 1.5f, 204);

        iearc::kernels::rope_and_kv_write_fp16(
            q, k_in.as<float>(), v_in.as<float>(), q_norm.as<float>(),
            k_cache.as<sycl::half>(), v_cache.as<sycl::half>(),
            pos.as<std::int32_t>(), n_tokens, n_kv_heads, head_dim, rope_dim,
            freq_base, eps, 0.0f).wait_and_throw();

        std::vector<float> k_ref(n_tokens * n_kv_heads * head_dim);
        iearc::ref::partial_rope_f32(
            k_in.as<float>(), q_norm.as<float>(), k_ref.data(),
            pos.as<std::int32_t>(), n_tokens, n_kv_heads, head_dim, rope_dim,
            freq_base, eps, 0.0f);

        float max_k_err = 0.0f, max_v_err = 0.0f;
        for (std::size_t t = 0; t < n_tokens; ++t) {
            const std::size_t p = static_cast<std::size_t>(pos.as<std::int32_t>()[t]);
            for (std::size_t i = 0; i < n_kv_heads * head_dim; ++i) {
                const float kg = static_cast<float>(k_cache.as<sycl::half>()[p * n_kv_heads * head_dim + i]);
                const float vg = static_cast<float>(v_cache.as<sycl::half>()[p * n_kv_heads * head_dim + i]);
                max_k_err = std::max(max_k_err, std::fabs(kg - k_ref[t * n_kv_heads * head_dim + i]));
                max_v_err = std::max(max_v_err, std::fabs(vg - v_in.as<float>()[t * n_kv_heads * head_dim + i]));
            }
        }
        std::cout << "[TEST] rope_kv_write_fp16   | max_k_err=" << max_k_err
                  << " max_v_err=" << max_v_err << "\n";
        REQUIRE(max_k_err < 2e-3f && max_v_err < 2e-3f, "rope_and_kv_write_fp16 error too high");
    }

    // 3. SwiGLU + Residual Add
    {
        constexpr std::size_t n = 12288;
        auto g = iearc::UsmBuffer::allocate(ctx, n * sizeof(float));
        auto u = iearc::UsmBuffer::allocate(ctx, n * sizeof(float));
        auto out = iearc::UsmBuffer::allocate(ctx, n * sizeof(float));
        fill_deterministic(g.as<float>(), n, 3.0f, 301);
        fill_deterministic(u.as<float>(), n, 2.0f, 302);

        iearc::kernels::swiglu_f32(q, g.as<float>(), u.as<float>(), out.as<float>(), n).wait_and_throw();
        std::vector<float> ref(n);
        iearc::ref::swiglu_f32(g.as<float>(), u.as<float>(), ref.data(), n);
        const auto es = compare_f32(out.as<float>(), ref.data(), n);
        std::cout << "[TEST] swiglu_f32           | max_abs=" << es.max_abs
                  << " max_rel=" << es.max_rel << "\n";
        REQUIRE(es.max_abs < 1e-5f, "swiglu_f32 error too high");

        iearc::kernels::add_residual_f32(q, out.as<float>(), g.as<float>(), out.as<float>(), n).wait_and_throw();
        iearc::ref::add_residual_f32(ref.data(), g.as<float>(), ref.data(), n);
        const auto er = compare_f32(out.as<float>(), ref.data(), n);
        std::cout << "[TEST] add_residual_f32     | max_abs=" << er.max_abs
                  << " max_rel=" << er.max_rel << "\n";
        REQUIRE(er.max_abs < 1e-5f, "add_residual_f32 error too high");
    }

    return 0;
}

int test_gemv_correctness(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();

    struct Case {
        std::size_t N;
        std::size_t K;
        iearc::DType dtype;
        bool with_res;
        const char* label;
    };

    const Case cases[] = {
        {2048, 4096, iearc::DType::Q4_ARC_G32,  false, "gemv_q4_g32_2048x4096"},
        {2048, 4096, iearc::DType::Q4_ARC_G128, true,  "gemv_q4_g128_2048x4096+res"},
        {32,   4096, iearc::DType::Q4_ARC_G32,  false, "gemv_q4_g32_smallN_32x4096"},
        {64,   96,   iearc::DType::Q4_ARC_G32,  false, "gemv_q4_g32_tailK_64x96"},
    };

    std::uint32_t seed = 400;
    for (const auto& c : cases) {
        auto x = iearc::UsmBuffer::allocate(ctx, c.K * sizeof(float));
        auto y = iearc::UsmBuffer::allocate(ctx, c.N * sizeof(float));
        auto res = iearc::UsmBuffer::allocate(ctx, c.N * sizeof(float));
        fill_deterministic(x.as<float>(), c.K, 1.0f, seed++);
        fill_deterministic(res.as<float>(), c.N, 1.0f, seed++);

        iearc::TensorView W{};
        auto w_buf = make_q4_tensor(ctx, c.N, c.K, c.dtype, seed++, W);

        iearc::kernels::gemv_q4_arc_f32(
            q, x.as<float>(), W, y.as<float>(), c.N, c.K,
            c.with_res ? res.as<float>() : nullptr).wait_and_throw();

        std::vector<float> ref(c.N);
        iearc::ref::gemm_q4_arc_f32(x.as<float>(), W, ref.data(), 1, c.N, c.K);
        if (c.with_res) {
            for (std::size_t i = 0; i < c.N; ++i) ref[i] += res.as<float>()[i];
        }

        const auto e = compare_f32(y.as<float>(), ref.data(), c.N);
        std::cout << "[TEST] " << std::left << std::setw(28) << c.label
                  << " | max_abs=" << e.max_abs << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 2e-4f, std::string(c.label) + " error too high");
    }

    // Fused RMSNorm + Q4 GEMV
    {
        constexpr std::size_t N = 2048, K = 4096;
        auto x = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto nw = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto y = iearc::UsmBuffer::allocate(ctx, N * sizeof(float));
        fill_deterministic(x.as<float>(), K, 1.5f, 501);
        fill_deterministic(nw.as<float>(), K, 0.5f, 502);

        iearc::TensorView W{};
        auto w_buf = make_q4_tensor(ctx, N, K, iearc::DType::Q4_ARC_G32, 503, W);

        iearc::kernels::rmsnorm_gemv_q4_arc_f32(
            q, x.as<float>(), nw.as<float>(), W, y.as<float>(), N, K, 1e-6f, 0.0f).wait_and_throw();

        std::vector<float> xn(K), ref(N);
        iearc::ref::rmsnorm_f32(x.as<float>(), nw.as<float>(), xn.data(), 1, K, 1e-6f, 0.0f);
        iearc::ref::gemm_q4_arc_f32(xn.data(), W, ref.data(), 1, N, K);

        const auto e = compare_f32(y.as<float>(), ref.data(), N);
        std::cout << "[TEST] rmsnorm_gemv_q4_g32          | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 2e-4f, "rmsnorm_gemv_q4_arc_f32 error too high");
    }

    // Fused RMSNorm + Gate + Up + SwiGLU
    {
        constexpr std::size_t N = 2048, K = 4096;
        auto x = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto nw = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto out = iearc::UsmBuffer::allocate(ctx, N * sizeof(float));
        fill_deterministic(x.as<float>(), K, 1.2f, 601);
        fill_deterministic(nw.as<float>(), K, 0.5f, 602);

        iearc::TensorView Wg{}, Wu{};
        auto wg_buf = make_q4_tensor(ctx, N, K, iearc::DType::Q4_ARC_G32, 603, Wg);
        auto wu_buf = make_q4_tensor(ctx, N, K, iearc::DType::Q4_ARC_G32, 604, Wu);

        iearc::kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
            q, x.as<float>(), nw.as<float>(), Wg, Wu, out.as<float>(), N, K, 1e-6f, 0.0f).wait_and_throw();

        std::vector<float> xn(K), g_ref(N), u_ref(N), ref(N);
        iearc::ref::rmsnorm_f32(x.as<float>(), nw.as<float>(), xn.data(), 1, K, 1e-6f, 0.0f);
        iearc::ref::gemm_q4_arc_f32(xn.data(), Wg, g_ref.data(), 1, N, K);
        iearc::ref::gemm_q4_arc_f32(xn.data(), Wu, u_ref.data(), 1, N, K);
        iearc::ref::swiglu_f32(g_ref.data(), u_ref.data(), ref.data(), N);

        const auto e = compare_f32(out.as<float>(), ref.data(), N);
        std::cout << "[TEST] fused_rmsnorm_gate_up_swiglu | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 5e-4f, "rmsnorm_gate_up_swiglu_q4_arc_f32 error too high");
    }

    return 0;
}

int test_gemm_dpas_and_fallback(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();

    struct GemmCase {
        std::size_t M, N, K;
        iearc::DType dtype;
        bool force_no_dpas;
        const char* label;
    };

    const GemmCase cases[] = {
        {5,  256, 512, iearc::DType::Q4_ARC_G32,  false, "gemv_smallM5_g32_5x256x512"},
        {5,  256, 512, iearc::DType::Q4_ARC_G128, false, "gemv_smallM5_g128_5x256x512"},
        {19, 133, 512, iearc::DType::Q4_ARC_G32,  false, "gemm_dpas_1x1_g32_19x133x512"},
        {67, 256, 512, iearc::DType::Q4_ARC_G32,  false, "gemm_dpas_2x2_g32_67x256x512"},
        {67, 256, 512, iearc::DType::Q4_ARC_G128, false, "gemm_dpas_2x2_g128_67x256x512"},
        {19, 133, 512, iearc::DType::Q4_ARC_G32,  true,  "gemm_tiled_fp32_19x133x512"},
    };

    std::uint32_t seed = 700;
    for (const auto& c : cases) {
        auto X = iearc::UsmBuffer::allocate(ctx, c.M * c.K * sizeof(float));
        auto Y = iearc::UsmBuffer::allocate(ctx, c.M * c.N * sizeof(float));
        fill_deterministic(X.as<float>(), c.M * c.K, 0.5f, seed++);

        iearc::TensorView W{};
        auto w_buf = make_q4_tensor(ctx, c.N, c.K, c.dtype, seed++, W);

        iearc::kernels::gemm_q4_arc_f32(
            q, X.as<float>(), W, Y.as<float>(), c.M, c.N, c.K, nullptr, c.force_no_dpas).wait_and_throw();

        std::vector<float> ref(c.M * c.N);
        iearc::ref::gemm_q4_arc_f32(X.as<float>(), W, ref.data(), c.M, c.N, c.K);

        const auto e = compare_f32(Y.as<float>(), ref.data(), c.M * c.N);
        std::cout << "[TEST] " << std::left << std::setw(30) << c.label
                  << " | max_abs=" << e.max_abs << " max_rel=" << e.max_rel << "\n";
        // DPAS casts FP32 inputs to FP16 (~1e-3 relative tolerance), FP32 tiled is < 1e-4
        const float tol = c.force_no_dpas ? 1e-4f : 5e-3f;
        REQUIRE(e.max_abs < tol, std::string(c.label) + " error too high");
    }

    // FP16 verification GEMM & GEMV
    {
        constexpr std::size_t M = 17, N = 128, K = 256;
        auto X = iearc::UsmBuffer::allocate(ctx, M * K * sizeof(float));
        auto W = iearc::UsmBuffer::allocate(ctx, N * K * sizeof(sycl::half));
        auto Y = iearc::UsmBuffer::allocate(ctx, M * N * sizeof(float));
        fill_deterministic(X.as<float>(), M * K, 0.5f, 801);
        std::vector<float> w_tmp(N * K);
        fill_deterministic(w_tmp.data(), N * K, 0.25f, 802);
        for (std::size_t i = 0; i < N * K; ++i) W.as<sycl::half>()[i] = sycl::half(w_tmp[i]);

        iearc::kernels::gemm_fp16_f32(q, X.as<float>(), W.as<sycl::half>(), Y.as<float>(), M, N, K).wait_and_throw();
        std::vector<float> ref(M * N);
        iearc::ref::gemm_fp16_f32(X.as<float>(), W.as<sycl::half>(), ref.data(), M, N, K);
        const auto e = compare_f32(Y.as<float>(), ref.data(), M * N);
        std::cout << "[TEST] gemm_fp16_verify_17x128x256    | max_abs=" << e.max_abs
                  << " max_rel=" << e.max_rel << "\n";
        REQUIRE(e.max_abs < 1e-4f, "gemm_fp16_f32 error too high");
    }

    return 0;
}

void run_arc_b390_benchmarks(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();
    std::cout << "\n=== Intel Arc B390 Live Micro-Benchmarks (Qwen3.5-9B Shapes) ===\n";

    // Decode GEMV bandwidth benchmarks
    auto bench_gemv = [&](std::size_t N, std::size_t K, iearc::DType dt, const char* name) {
        auto x = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto y = iearc::UsmBuffer::allocate(ctx, N * sizeof(float));
        fill_deterministic(x.as<float>(), K, 1.0f, 901);
        iearc::TensorView W{};
        auto w_buf = make_q4_tensor(ctx, N, K, dt, 902, W);

        // Warm-up
        for (int i = 0; i < 5; ++i) {
            iearc::kernels::gemv_q4_arc_f32(q, x.as<float>(), W, y.as<float>(), N, K).wait_and_throw();
        }
        constexpr int kIters = 30;
        double sum_ms = 0.0;
        for (int i = 0; i < kIters; ++i) {
            auto ev = iearc::kernels::gemv_q4_arc_f32(q, x.as<float>(), W, y.as<float>(), N, K);
            ev.wait_and_throw();
            sum_ms += iearc::DeviceContext::event_elapsed_ms(ev);
        }
        const double avg_ms = sum_ms / kIters;
        const double bytes = static_cast<double>(W.byte_size) +
                             static_cast<double>(K + N) * sizeof(float);
        const double gb_s = bytes / (avg_ms * 1e6);
        std::cout << "  [DECODE] " << std::left << std::setw(34) << name
                  << " | " << std::fixed << std::setprecision(3) << avg_ms << " ms"
                  << " | " << std::setprecision(2) << gb_s << " GB/s\n";
    };

    bench_gemv(4096,  4096,  iearc::DType::Q4_ARC_G32,  "Q4_G32  4096x4096 (attn_out)");
    bench_gemv(8192,  4096,  iearc::DType::Q4_ARC_G32,  "Q4_G32  8192x4096 (attn_qkv)");
    bench_gemv(12288, 4096,  iearc::DType::Q4_ARC_G32,  "Q4_G32 12288x4096 (ffn_gate)");
    bench_gemv(4096,  12288, iearc::DType::Q4_ARC_G32,  "Q4_G32  4096x12288 (ffn_down)");
    bench_gemv(12288, 4096,  iearc::DType::Q4_ARC_G128, "Q4_G128 12288x4096 (ffn_gate)");

    // Fused RMSNorm + Gate + Up + SwiGLU benchmark (12288x4096 x 2!)
    {
        constexpr std::size_t N = 12288, K = 4096;
        auto x = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto nw = iearc::UsmBuffer::allocate(ctx, K * sizeof(float));
        auto out = iearc::UsmBuffer::allocate(ctx, N * sizeof(float));
        fill_deterministic(x.as<float>(), K, 1.0f, 910);
        fill_deterministic(nw.as<float>(), K, 0.5f, 911);
        iearc::TensorView Wg{}, Wu{};
        auto bg = make_q4_tensor(ctx, N, K, iearc::DType::Q4_ARC_G32, 912, Wg);
        auto bu = make_q4_tensor(ctx, N, K, iearc::DType::Q4_ARC_G32, 913, Wu);

        for (int i = 0; i < 5; ++i) {
            iearc::kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), nw.as<float>(), Wg, Wu, out.as<float>(), N, K, 1e-6f).wait_and_throw();
        }
        constexpr int kIters = 30;
        double sum_ms = 0.0;
        for (int i = 0; i < kIters; ++i) {
            auto ev = iearc::kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), nw.as<float>(), Wg, Wu, out.as<float>(), N, K, 1e-6f);
            ev.wait_and_throw();
            sum_ms += iearc::DeviceContext::event_elapsed_ms(ev);
        }
        const double avg_ms = sum_ms / kIters;
        const double bytes = static_cast<double>(Wg.byte_size + Wu.byte_size) +
                             static_cast<double>(2 * K + N) * sizeof(float);
        const double gb_s = bytes / (avg_ms * 1e6);
        std::cout << "  [FUSED ] " << std::left << std::setw(34) << "RMSNorm+Gate+Up+SwiGLU 12288x4096"
                  << " | " << std::fixed << std::setprecision(3) << avg_ms << " ms"
                  << " | " << std::setprecision(2) << gb_s << " GB/s\n";
    }

    // Prefill GEMM TFLOPS benchmarks (DPAS vs non-DPAS)
    auto bench_gemm = [&](std::size_t M, std::size_t N, std::size_t K, bool no_dpas, const char* name) {
        auto X = iearc::UsmBuffer::allocate(ctx, M * K * sizeof(float));
        auto Y = iearc::UsmBuffer::allocate(ctx, M * N * sizeof(float));
        fill_deterministic(X.as<float>(), M * K, 0.5f, 920);
        iearc::TensorView W{};
        auto w_buf = make_q4_tensor(ctx, N, K, iearc::DType::Q4_ARC_G32, 921, W);

        for (int i = 0; i < 3; ++i) {
            iearc::kernels::gemm_q4_arc_f32(
                q, X.as<float>(), W, Y.as<float>(), M, N, K, nullptr, no_dpas).wait_and_throw();
        }
        constexpr int kIters = 15;
        double sum_ms = 0.0;
        for (int i = 0; i < kIters; ++i) {
            auto ev = iearc::kernels::gemm_q4_arc_f32(
                q, X.as<float>(), W, Y.as<float>(), M, N, K, nullptr, no_dpas);
            ev.wait_and_throw();
            sum_ms += iearc::DeviceContext::event_elapsed_ms(ev);
        }
        const double avg_ms = sum_ms / kIters;
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double tflops = flops / (avg_ms * 1e9);
        std::cout << "  [PREFIL] " << std::left << std::setw(34) << name
                  << " | " << std::fixed << std::setprecision(3) << avg_ms << " ms"
                  << " | " << std::setprecision(2) << tflops << " TFLOPS\n";
    };

    bench_gemm(5,   12288, 4096, false, "SmallM=5  Q4_G32 5x12288x4096");
    bench_gemm(128, 4096,  4096, false, "XMX/DPAS  Q4_G32 128x4096x4096");
    bench_gemm(128, 4096,  4096, true,  "TiledFP32 Q4_G32 128x4096x4096");
    bench_gemm(256, 12288, 4096, false, "XMX/DPAS  Q4_G32 256x12288x4096");
}

}  // namespace

int test_q8_arc_correctness(iearc::DeviceContext& ctx) {
    auto& q = ctx.queue();
    constexpr std::size_t M = 64, N = 256, K = 512;
    const std::size_t numel = N * K;
    const std::size_t n_groups = numel / 32;
    const std::size_t total_bytes = iearc::tensor_storage_bytes(iearc::DType::Q8_ARC_G32, numel);

    auto w_buf = iearc::UsmBuffer::allocate(ctx, total_bytes, iearc::AllocKind::Shared);
    std::vector<float> w_f32(numel);
    fill_deterministic(w_f32.data(), numel, 1.5f, 777);
    auto* qs = w_buf.as<std::int8_t>();
    auto* scales = reinterpret_cast<sycl::half*>(w_buf.as<std::uint8_t>() + iearc::q8_scales_offset(numel));
    std::vector<float> w_deq(numel);
    for (std::size_t g = 0; g < n_groups; ++g) {
        float amax = 0.0f;
        for (std::size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w_f32[g * 32 + j]));
        const sycl::half sc_h(amax > 0.0f ? (amax / 127.0f) : 1.0f);
        scales[g] = sc_h;
        const float sc = static_cast<float>(sc_h);
        for (std::size_t j = 0; j < 32; ++j) {
            const int qv = std::clamp(static_cast<int>(std::lround(w_f32[g * 32 + j] / sc)), -127, 127);
            qs[g * 32 + j] = static_cast<std::int8_t>(qv);
            w_deq[g * 32 + j] = static_cast<float>(qv) * sc;
        }
    }
    iearc::TensorView W{};
    W.name = "test_q8";
    W.dtype = iearc::DType::Q8_ARC_G32;
    W.ndim = 2;
    W.shape = {N, K, 1, 1};
    W.data = w_buf.data();
    W.byte_size = total_bytes;

    auto X = iearc::UsmBuffer::allocate(ctx, M * K * sizeof(float));
    auto res = iearc::UsmBuffer::allocate(ctx, M * N * sizeof(float));
    auto Y1 = iearc::UsmBuffer::allocate(ctx, N * sizeof(float));
    auto Y5 = iearc::UsmBuffer::allocate(ctx, 5 * N * sizeof(float));
    auto Y_dpas = iearc::UsmBuffer::allocate(ctx, M * N * sizeof(float));
    auto Y_fb = iearc::UsmBuffer::allocate(ctx, M * N * sizeof(float));
    fill_deterministic(X.as<float>(), M * K, 1.0f, 778);
    fill_deterministic(res.as<float>(), M * N, 0.5f, 779);

    iearc::kernels::gemv_q8_arc_f32(q, X.as<float>(), W, Y1.as<float>(), N, K, res.as<float>()).wait_and_throw();
    iearc::kernels::gemv_q8_arc_small_m_f32(q, X.as<float>(), W, Y5.as<float>(), 5, N, K, res.as<float>()).wait_and_throw();
    iearc::kernels::gemm_q8_arc_f32(q, X.as<float>(), W, Y_dpas.as<float>(), M, N, K, res.as<float>(), false).wait_and_throw();
    iearc::kernels::gemm_q8_arc_f32(q, X.as<float>(), W, Y_fb.as<float>(), M, N, K, res.as<float>(), true).wait_and_throw();

    std::vector<float> ref(M * N, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < N; ++n) {
            double acc = res.as<float>()[m * N + n];
            for (std::size_t k = 0; k < K; ++k) acc += X.as<float>()[m * K + k] * w_deq[n * K + k];
            ref[m * N + n] = static_cast<float>(acc);
        }
    }
    const auto e1 = compare_f32(Y1.as<float>(), ref.data(), N);
    const auto e5 = compare_f32(Y5.as<float>(), ref.data(), 5 * N);
    const auto ed = compare_f32(Y_dpas.as<float>(), ref.data(), M * N);
    const auto ef = compare_f32(Y_fb.as<float>(), ref.data(), M * N);
    std::cout << "[TEST] Q8_ARC_G32 GEMV/GEMM | gemv=" << e1.max_abs
              << " smallM5=" << e5.max_abs << " dpas=" << ed.max_abs << " fb=" << ef.max_abs << "\n";
    REQUIRE(e1.max_abs < 1e-4f && e5.max_abs < 1e-4f && ed.max_abs < 0.03f && ef.max_abs < 1e-4f,
            "Q8_ARC_G32 kernel mismatch vs CPU FP32");

    // Helper to build a Q8_ARC_G32 tensor + exact FP32 dequantized reference
    auto make_q8 = [&](std::size_t n_rows, std::size_t n_cols, std::uint32_t seed,
                       iearc::TensorView& out_view, std::vector<float>& out_deq) {
        const std::size_t sz = n_rows * n_cols;
        const std::size_t ng = sz / 32;
        const std::size_t tb = iearc::tensor_storage_bytes(iearc::DType::Q8_ARC_G32, sz);
        auto buf = iearc::UsmBuffer::allocate(ctx, tb, iearc::AllocKind::Shared);
        std::vector<float> tmp(sz);
        fill_deterministic(tmp.data(), sz, 1.2f, seed);
        auto* q_ptr = buf.as<std::int8_t>();
        auto* s_ptr = reinterpret_cast<sycl::half*>(buf.as<std::uint8_t>() + iearc::q8_scales_offset(sz));
        out_deq.resize(sz);
        for (std::size_t g = 0; g < ng; ++g) {
            float am = 0.0f;
            for (std::size_t j = 0; j < 32; ++j) am = std::max(am, std::fabs(tmp[g * 32 + j]));
            const sycl::half sh(am > 0.0f ? (am / 127.0f) : 1.0f);
            s_ptr[g] = sh;
            const float sf = static_cast<float>(sh);
            for (std::size_t j = 0; j < 32; ++j) {
                const int qv = std::clamp(static_cast<int>(std::lround(tmp[g * 32 + j] / sf)), -127, 127);
                q_ptr[g * 32 + j] = static_cast<std::int8_t>(qv);
                out_deq[g * 32 + j] = static_cast<float>(qv) * sf;
            }
        }
        out_view = iearc::TensorView{};
        out_view.dtype = iearc::DType::Q8_ARC_G32;
        out_view.ndim = 2;
        out_view.shape = {n_rows, n_cols, 1, 1};
        out_view.data = buf.data();
        out_view.byte_size = tb;
        return buf;
    };

    // Test every Q8_ARC_G32 dispatch branch: Split-K(16), Split-K(4), 1-row, 2-row, 4-row + tail32 (K%64!=0)
    struct ShapeCase { std::size_t m, n, k; const char* tag; };
    const ShapeCase cases[] = {
        {5,   260,  512, "split16_hc_down"},
        {5,   512,  512, "split4_shexp"},
        {5,  2048,  256, "row1_ssm_out"},
        {3,  4096,  128, "row2_hc_up"},
        {2, 16384,   96, "row4_tail32_lmhead"},
    };
    for (std::size_t ci = 0; ci < std::size(cases); ++ci) {
        const auto& cs = cases[ci];
        iearc::TensorView Wt{};
        std::vector<float> w_ref;
        auto w_mem = make_q8(cs.n, cs.k, 800 + static_cast<std::uint32_t>(ci * 7), Wt, w_ref);
        auto Xt = iearc::UsmBuffer::allocate(ctx, cs.m * cs.k * sizeof(float));
        auto Rt = iearc::UsmBuffer::allocate(ctx, cs.m * cs.n * sizeof(float));
        auto Ym1 = iearc::UsmBuffer::allocate(ctx, cs.n * sizeof(float));
        auto Ymm = iearc::UsmBuffer::allocate(ctx, cs.m * cs.n * sizeof(float));
        fill_deterministic(Xt.as<float>(), cs.m * cs.k, 0.8f, 810 + static_cast<std::uint32_t>(ci));
        fill_deterministic(Rt.as<float>(), cs.m * cs.n, 0.3f, 820 + static_cast<std::uint32_t>(ci));

        iearc::kernels::gemv_q8_arc_f32(q, Xt.as<float>(), Wt, Ym1.as<float>(), cs.n, cs.k, Rt.as<float>()).wait_and_throw();
        iearc::kernels::gemv_q8_arc_small_m_f32(q, Xt.as<float>(), Wt, Ymm.as<float>(), cs.m, cs.n, cs.k, Rt.as<float>()).wait_and_throw();

        std::vector<float> r_all(cs.m * cs.n, 0.0f);
        for (std::size_t m = 0; m < cs.m; ++m) {
            for (std::size_t n = 0; n < cs.n; ++n) {
                double acc = Rt.as<float>()[m * cs.n + n];
                for (std::size_t k = 0; k < cs.k; ++k) acc += Xt.as<float>()[m * cs.k + k] * w_ref[n * cs.k + k];
                r_all[m * cs.n + n] = static_cast<float>(acc);
            }
        }
        const auto err1 = compare_f32(Ym1.as<float>(), r_all.data(), cs.n);
        const auto errm = compare_f32(Ymm.as<float>(), r_all.data(), cs.m * cs.n);
        std::cout << "[TEST] Q8 branch " << cs.tag << " | m1=" << err1.max_abs << " mm=" << errm.max_abs << "\n";
        REQUIRE(err1.max_abs < 2e-4f && errm.max_abs < 2e-4f, "Q8_ARC_G32 branch mismatch vs CPU FP32");
    }

    // Test fused gate_up_swiglu_q8_arc_f32 (M=1 and M=5, Split-K4 N=512 + tail32 K=96)
    for (std::size_t test_k : {std::size_t(512), std::size_t(96)}) {
        const std::size_t sn = 512;
        const std::size_t sm = 5;
        iearc::TensorView Wg{}, Wu{};
        std::vector<float> wg_ref, wu_ref;
        auto bg = make_q8(sn, test_k, 850 + static_cast<std::uint32_t>(test_k), Wg, wg_ref);
        auto bu = make_q8(sn, test_k, 860 + static_cast<std::uint32_t>(test_k), Wu, wu_ref);
        auto Xs = iearc::UsmBuffer::allocate(ctx, sm * test_k * sizeof(float));
        auto O1 = iearc::UsmBuffer::allocate(ctx, sn * sizeof(float));
        auto O5 = iearc::UsmBuffer::allocate(ctx, sm * sn * sizeof(float));
        fill_deterministic(Xs.as<float>(), sm * test_k, 0.5f, 870 + static_cast<std::uint32_t>(test_k));

        iearc::kernels::gate_up_swiglu_q8_arc_f32(q, Xs.as<float>(), Wg, Wu, O1.as<float>(), 1, sn, test_k).wait_and_throw();
        iearc::kernels::gate_up_swiglu_q8_arc_f32(q, Xs.as<float>(), Wg, Wu, O5.as<float>(), sm, sn, test_k).wait_and_throw();

        std::vector<float> r_sw(sm * sn, 0.0f);
        for (std::size_t m = 0; m < sm; ++m) {
            for (std::size_t n = 0; n < sn; ++n) {
                double ag = 0.0, au = 0.0;
                for (std::size_t k = 0; k < test_k; ++k) {
                    const double xv = Xs.as<float>()[m * test_k + k];
                    ag += xv * wg_ref[n * test_k + k];
                    au += xv * wu_ref[n * test_k + k];
                }
                const double silu = ag / (1.0 + std::exp(-ag));
                r_sw[m * sn + n] = static_cast<float>(silu * au);
            }
        }
        const auto es1 = compare_f32(O1.as<float>(), r_sw.data(), sn);
        const auto es5 = compare_f32(O5.as<float>(), r_sw.data(), sm * sn);
        std::cout << "[TEST] Q8 gate_up_swiglu K=" << test_k << " | m1=" << es1.max_abs << " m5=" << es5.max_abs << "\n";
        REQUIRE(es1.max_abs < 5e-4f && es5.max_abs < 5e-4f, "gate_up_swiglu_q8_arc_f32 mismatch vs CPU FP32");
    }
    return 0;
}

int main() {
    try {
        iearc::DeviceContext ctx(/*enable_profiling=*/true, /*prefer_level_zero=*/true);

        if (test_ops_correctness(ctx) != 0) return 1;
        if (test_gemv_correctness(ctx) != 0) return 1;
        if (test_gemm_dpas_and_fallback(ctx) != 0) return 1;
        if (test_q8_arc_correctness(ctx) != 0) return 1;

        run_arc_b390_benchmarks(ctx);

        std::cout << "\nALL PHASE-3A KERNEL TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
}
