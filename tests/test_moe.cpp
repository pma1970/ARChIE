#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/moe_q4_sycl.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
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

void fill_det(float* dst, std::size_t n, float scale, std::uint32_t seed) {
    std::uint32_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        dst[i] = (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
    }
}

iearc::UsmBuffer make_q4_3d(
    iearc::DeviceContext& ctx,
    std::size_t E,
    std::size_t N,
    std::size_t K,
    iearc::DType dtype,
    std::uint32_t seed,
    iearc::TensorView& view,
    std::vector<float>& deq_ref) {
    const std::uint64_t numel = static_cast<std::uint64_t>(E) * N * K;
    const std::uint32_t gs = iearc::dtype_group_size(dtype);
    const std::size_t bytes = iearc::tensor_storage_bytes(dtype, numel);

    auto buf = iearc::UsmBuffer::allocate(ctx, bytes, iearc::AllocKind::Shared);
    std::memset(buf.data(), 0, bytes);

    view.name = "moe_exps";
    view.dtype = dtype;
    view.ndim = 3;
    view.shape = {E, N, K, 1};
    view.data = buf.data();
    view.byte_size = bytes;

    std::vector<float> src(static_cast<std::size_t>(numel));
    fill_det(src.data(), src.size(), 0.25f, seed);

    auto* qs = static_cast<std::uint8_t*>(buf.data());
    auto* scales = reinterpret_cast<sycl::half*>(qs + iearc::q4_scales_offset(numel));

    for (std::uint64_t g = 0; g < numel / gs; ++g) {
        float amax = 0.0f;
        for (std::uint32_t i = 0; i < gs; ++i) amax = std::max(amax, std::fabs(src[g * gs + i]));
        scales[g] = sycl::half(amax > 0.0f ? (amax / 7.0f) : 0.0f);
    }
    for (std::uint64_t sb = 0; sb < numel / 32; ++sb) {
        const float sc = static_cast<float>(scales[(sb * 32) / gs]);
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const int ql = std::clamp(static_cast<int>(std::lround(src[sb * 32 + j] * inv_sc)), -8, 7);
            const int qh = std::clamp(static_cast<int>(std::lround(src[sb * 32 + j + 16] * inv_sc)), -8, 7);
            qs[sb * 16 + j] = static_cast<std::uint8_t>(((ql + 8) & 0x0F) | (((qh + 8) & 0x0F) << 4));
        }
    }

    iearc::dequantize_q4_arc_cpu(view, deq_ref);
    return buf;
}

}  // namespace

int main() {
    try {
        iearc::DeviceContext ctx(/*enable_profiling=*/true, /*prefer_level_zero=*/true);
        auto& q = ctx.queue();

        // 1. Accuracy verification vs CPU FP32 (M=3, E=32, top_k=8, H=512, inter=256)
        {
            constexpr std::size_t M = 3, E = 32, top_k = 8, H = 512, inter = 256;
            auto x = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto res = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto gate_w = iearc::UsmBuffer::allocate(ctx, E * H * sizeof(float));
            auto router_scratch = iearc::UsmBuffer::allocate(ctx, M * E * sizeof(float));
            auto topk_ids = iearc::UsmBuffer::allocate(ctx, M * top_k * sizeof(std::int32_t));
            auto topk_w = iearc::UsmBuffer::allocate(ctx, M * top_k * sizeof(float));
            auto mid = iearc::UsmBuffer::allocate(ctx, M * top_k * inter * sizeof(float));
            auto out = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto sh_inp = iearc::UsmBuffer::allocate(ctx, H * sizeof(float));
            auto sh_out = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));

            fill_det(x.as<float>(), M * H, 1.0f, 5001);
            fill_det(res.as<float>(), M * H, 0.5f, 5002);
            fill_det(gate_w.as<float>(), E * H, 0.2f, 5003);
            fill_det(sh_inp.as<float>(), H, 0.2f, 5004);
            fill_det(sh_out.as<float>(), M * H, 0.5f, 5005);

            iearc::TensorView Wg{}, Wu{}, Wd{};
            std::vector<float> wg_ref, wu_ref, wd_ref;
            auto bg = make_q4_3d(ctx, E, inter, H, iearc::DType::Q4_ARC_G128, 5010, Wg, wg_ref);
            auto bu = make_q4_3d(ctx, E, inter, H, iearc::DType::Q4_ARC_G128, 5011, Wu, wu_ref);
            auto bd = make_q4_3d(ctx, E, H, inter, iearc::DType::Q4_ARC_G128, 5012, Wd, wd_ref);

            iearc::kernels::moe_router_topk_f32(
                q, x.as<float>(), gate_w.as<float>(), topk_ids.as<std::int32_t>(),
                topk_w.as<float>(), M, H, E, top_k, true, router_scratch.as<float>());
            iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid.as<float>(),
                M, top_k, inter, H);
            iearc::kernels::moe_down_accumulate_q4_arc_f32(
                q, mid.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(),
                out.as<float>(), M, top_k, H, inter, res.as<float>());
            iearc::kernels::moe_add_gated_shared_expert_f32(
                q, x.as<float>(), sh_inp.as<float>(), sh_out.as<float>(), out.as<float>(), M, H);
            q.wait_and_throw();

            // CPU FP32 reference
            std::vector<float> out_ref(M * H, 0.0f);
            for (std::size_t m = 0; m < M; ++m) {
                std::vector<float> logits(E);
                float ml = -1e30f;
                for (std::size_t e = 0; e < E; ++e) {
                    double d = 0.0;
                    for (std::size_t i = 0; i < H; ++i)
                        d += static_cast<double>(x.as<float>()[m * H + i]) * gate_w.as<float>()[e * H + i];
                    logits[e] = static_cast<float>(d);
                    ml = std::max(ml, logits[e]);
                }
                double sp = 0.0;
                for (std::size_t e = 0; e < E; ++e) { logits[e] = std::exp(logits[e] - ml); sp += logits[e]; }
                for (std::size_t e = 0; e < E; ++e) logits[e] /= static_cast<float>(sp);

                std::vector<std::pair<float, std::size_t>> pairs;
                for (std::size_t e = 0; e < E; ++e) pairs.emplace_back(logits[e], e);
                std::sort(pairs.begin(), pairs.end(), [](auto a, auto b) { return a.first > b.first; });
                float ws = 0.0f;
                for (std::size_t k = 0; k < top_k; ++k) ws += pairs[k].first;

                for (std::size_t i = 0; i < H; ++i) out_ref[m * H + i] = res.as<float>()[m * H + i];
                for (std::size_t k = 0; k < top_k; ++k) {
                    const std::size_t e = pairs[k].second;
                    const float w = pairs[k].first / ws;
                    REQUIRE(static_cast<std::size_t>(topk_ids.as<std::int32_t>()[m * top_k + k]) == e,
                            "Router top-k expert ID mismatch");

                    std::vector<float> mid_k(inter);
                    for (std::size_t r = 0; r < inter; ++r) {
                        double dg = 0.0, du = 0.0;
                        for (std::size_t i = 0; i < H; ++i) {
                            dg += x.as<float>()[m * H + i] * wg_ref[(e * inter + r) * H + i];
                            du += x.as<float>()[m * H + i] * wu_ref[(e * inter + r) * H + i];
                        }
                        const float g = static_cast<float>(dg);
                        mid_k[r] = (g / (1.0f + std::exp(-g))) * static_cast<float>(du);
                    }
                    for (std::size_t i = 0; i < H; ++i) {
                        double dd = 0.0;
                        for (std::size_t r = 0; r < inter; ++r) {
                            dd += mid_k[r] * wd_ref[(e * H + i) * inter + r];
                        }
                        out_ref[m * H + i] += w * static_cast<float>(dd);
                    }
                }

                // Shared expert sigmoid gate
                double sg_dot = 0.0;
                for (std::size_t i = 0; i < H; ++i)
                    sg_dot += x.as<float>()[m * H + i] * sh_inp.as<float>()[i];
                const float sg = 1.0f / (1.0f + std::exp(-static_cast<float>(sg_dot)));
                for (std::size_t i = 0; i < H; ++i) {
                    out_ref[m * H + i] += sg * sh_out.as<float>()[m * H + i];
                }
            }

            float max_err = 0.0f;
            for (std::size_t i = 0; i < M * H; ++i) {
                max_err = std::max(max_err, std::fabs(out.as<float>()[i] - out_ref[i]));
            }
            std::cout << "[TEST] moe_topk8_full_block_f32 | max_abs=" << max_err << "\n";
            REQUIRE(max_err < 1e-4f, "MoE block error too high");
        }

        // 2. Live Intel Arc B390 Benchmark: REAL Qwen3.5-35B-A3B / Qwen4-35B-A3B MoE shape!
        //    256 experts, top-8, hidden=2048, moe_inter=512 (Q4_ARC_G128 in USM Device)
        {
            constexpr std::size_t M = 1, E = 256, top_k = 8, H = 2048, inter = 512;
            const std::size_t exps_bytes = iearc::tensor_storage_bytes(
                iearc::DType::Q4_ARC_G128, static_cast<std::uint64_t>(E) * inter * H);

            auto x = iearc::UsmBuffer::allocate(ctx, H * sizeof(float), iearc::AllocKind::Device);
            auto gate_w = iearc::UsmBuffer::allocate(ctx, E * H * sizeof(float), iearc::AllocKind::Device);
            auto router_scratch = iearc::UsmBuffer::allocate(ctx, M * E * sizeof(float), iearc::AllocKind::Device);
            auto topk_ids = iearc::UsmBuffer::allocate(ctx, top_k * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto topk_w = iearc::UsmBuffer::allocate(ctx, top_k * sizeof(float), iearc::AllocKind::Device);
            auto mid = iearc::UsmBuffer::allocate(ctx, top_k * inter * sizeof(float), iearc::AllocKind::Device);
            auto out = iearc::UsmBuffer::allocate(ctx, H * sizeof(float), iearc::AllocKind::Device);
            auto wg_b = iearc::UsmBuffer::allocate(ctx, exps_bytes, iearc::AllocKind::Device);
            auto wu_b = iearc::UsmBuffer::allocate(ctx, exps_bytes, iearc::AllocKind::Device);
            auto wd_b = iearc::UsmBuffer::allocate(ctx, exps_bytes, iearc::AllocKind::Device);
            q.memset(wg_b.data(), 0x88, exps_bytes);
            q.memset(wu_b.data(), 0x88, exps_bytes);
            q.memset(wd_b.data(), 0x88, exps_bytes);
            q.memset(x.data(), 0, H * sizeof(float));
            q.memset(gate_w.data(), 0, E * H * sizeof(float));
            q.wait_and_throw();

            iearc::TensorView Wg{"g", iearc::DType::Q4_ARC_G128, 3, {E, inter, H, 1}, wg_b.data(), exps_bytes};
            iearc::TensorView Wu{"u", iearc::DType::Q4_ARC_G128, 3, {E, inter, H, 1}, wu_b.data(), exps_bytes};
            iearc::TensorView Wd{"d", iearc::DType::Q4_ARC_G128, 3, {E, H, inter, 1}, wd_b.data(), exps_bytes};

            for (int i = 0; i < 5; ++i) {
                iearc::kernels::moe_router_topk_f32(
                    q, x.as<float>(), gate_w.as<float>(), topk_ids.as<std::int32_t>(),
                    topk_w.as<float>(), M, H, E, top_k, true, router_scratch.as<float>());
                iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                    q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid.as<float>(), M, top_k, inter, H);
                iearc::kernels::moe_down_accumulate_q4_arc_f32(
                    q, mid.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(),
                    out.as<float>(), M, top_k, H, inter, x.as<float>());
                q.wait_and_throw();
            }

            constexpr int kIters = 40;
            double sum_r = 0.0, sum_gu = 0.0, sum_dn = 0.0;
            // Measure multi-WG router (2 kernels: gemm_f32 + softmax/topk) end-to-end
            q.wait_and_throw();
            const auto rt0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                iearc::kernels::moe_router_topk_f32(
                    q, x.as<float>(), gate_w.as<float>(), topk_ids.as<std::int32_t>(),
                    topk_w.as<float>(), M, H, E, top_k, true, router_scratch.as<float>());
            }
            q.wait_and_throw();
            const auto rt1 = std::chrono::steady_clock::now();
            sum_r = std::chrono::duration<double, std::milli>(rt1 - rt0).count();

            for (int i = 0; i < kIters; ++i) {
                auto e2 = iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                    q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid.as<float>(), M, top_k, inter, H);
                auto e3 = iearc::kernels::moe_down_accumulate_q4_arc_f32(
                    q, mid.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(),
                    out.as<float>(), M, top_k, H, inter, x.as<float>());
                e3.wait_and_throw();
                sum_gu += iearc::DeviceContext::event_elapsed_ms(e2);
                sum_dn += iearc::DeviceContext::event_elapsed_ms(e3);
            }
            const double t_r = sum_r / kIters;
            const double t_gu = sum_gu / kIters;
            const double t_dn = sum_dn / kIters;
            const double t_tot = t_r + t_gu + t_dn;
            const double active_bytes = 3.0 * static_cast<double>(top_k) *
                                        static_cast<double>(exps_bytes) / static_cast<double>(E);
            std::cout << "\n=== Intel Arc B390 Live MoE Benchmark (256x8, H=2048, inter=512, Q4_G128) ===\n"
                      << std::fixed << std::setprecision(3)
                      << "  Router Top-8/256       : " << t_r << " ms\n"
                      << "  MoE Gate+Up+SwiGLU (8) : " << t_gu << " ms\n"
                      << "  MoE Down+Accum (8)     : " << t_dn << " ms\n"
                      << "  Total MoE Layer        : " << t_tot << " ms ("
                      << std::setprecision(1) << (active_bytes / (t_tot * 1e6)) << " GB/s active, "
                      << "40 layers = " << std::setprecision(2) << (40.0 * t_tot) << " ms!)\n";
        }

        std::cout << "\nALL PHASE-6B MoE KERNEL TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
}
