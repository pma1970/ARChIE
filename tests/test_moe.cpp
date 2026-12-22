#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "model/gpu_expert_cache.hpp"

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

        // 1b. Expert-Grouped MoE Prefill accuracy verification (M=48, E=32, top_k=8, H=512, inter=256)
        //     Compares grouped prefill (SwiGLU G128 + GeGLU G32) directly against exact ungrouped kernels!
        {
            constexpr std::size_t M = 48, E = 32, top_k = 8, H = 512, inter = 256;
            const std::size_t max_mk = M * top_k;
            const std::size_t max_tiles = std::min(max_mk, E + max_mk / iearc::kernels::MoeGroupedScratch::kTileT);

            auto x = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto res = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto gate_w = iearc::UsmBuffer::allocate(ctx, E * H * sizeof(float));
            auto router_scratch = iearc::UsmBuffer::allocate(ctx, M * E * sizeof(float));
            auto topk_ids = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(std::int32_t));
            auto topk_w = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(float));
            auto mid_ref = iearc::UsmBuffer::allocate(ctx, max_mk * inter * sizeof(float));
            auto mid_grp = iearc::UsmBuffer::allocate(ctx, max_mk * inter * sizeof(float));
            auto out_ref = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto out_grp = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));

            auto s_mk = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_exp = iearc::UsmBuffer::allocate(ctx, max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_st = iearc::UsmBuffer::allocate(ctx, max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_len = iearc::UsmBuffer::allocate(ctx, max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_cnt = iearc::UsmBuffer::allocate(ctx, sizeof(std::uint32_t), iearc::AllocKind::Device);
            iearc::kernels::MoeGroupedScratch gscr{
                s_mk.as<std::int32_t>(), s_exp.as<std::int32_t>(), s_st.as<std::int32_t>(),
                s_len.as<std::int32_t>(), s_cnt.as<std::uint32_t>(), max_tiles
            };

            fill_det(x.as<float>(), M * H, 1.0f, 6101);
            fill_det(res.as<float>(), M * H, 0.5f, 6102);
            fill_det(gate_w.as<float>(), E * H, 0.25f, 6103);

            iearc::TensorView Wg{}, Wu{}, Wd{};
            std::vector<float> dummy_ref;
            auto bg = make_q4_3d(ctx, E, inter, H, iearc::DType::Q4_ARC_G128, 6110, Wg, dummy_ref);
            auto bu = make_q4_3d(ctx, E, inter, H, iearc::DType::Q4_ARC_G128, 6111, Wu, dummy_ref);
            auto bd = make_q4_3d(ctx, E, H, inter, iearc::DType::Q4_ARC_G128, 6112, Wd, dummy_ref);

            iearc::kernels::moe_router_topk_f32(
                q, x.as<float>(), gate_w.as<float>(), topk_ids.as<std::int32_t>(),
                topk_w.as<float>(), M, H, E, top_k, true, router_scratch.as<float>());

            // Ungrouped reference
            iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid_ref.as<float>(),
                M, top_k, inter, H, /*use_geglu=*/false);
            iearc::kernels::moe_down_accumulate_q4_arc_f32(
                q, mid_ref.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(),
                out_ref.as<float>(), M, top_k, H, inter, res.as<float>());

            // Expert-Grouped prefill
            iearc::kernels::moe_group_tokens_by_expert(
                q, topk_ids.as<std::int32_t>(), M, top_k, E, gscr);
            iearc::kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), Wg, Wu, gscr, mid_grp.as<float>(),
                M, top_k, E, inter, H, /*use_geglu=*/false);
            iearc::kernels::moe_grouped_down_scatter_q4_arc_f32(
                q, mid_grp.as<float>(), Wd, topk_w.as<float>(), gscr,
                out_grp.as<float>(), M, top_k, E, H, inter, res.as<float>());
            q.wait_and_throw();

            float max_mid_err = 0.0f, max_out_err = 0.0f;
            for (std::size_t i = 0; i < max_mk * inter; ++i)
                max_mid_err = std::max(max_mid_err, std::fabs(mid_grp.as<float>()[i] - mid_ref.as<float>()[i]));
            for (std::size_t i = 0; i < M * H; ++i)
                max_out_err = std::max(max_out_err, std::fabs(out_grp.as<float>()[i] - out_ref.as<float>()[i]));
            std::cout << "[TEST] moe_grouped_prefill_M48 (SwiGLU G128) | mid_err=" << max_mid_err
                      << " out_err=" << max_out_err << "\n";
            REQUIRE(max_mid_err < 2e-2f && max_out_err < 2e-2f, "Expert-Grouped MoE prefill (SwiGLU G128) error too high");

            // Also verify GeGLU + Q4_ARC_G32 (Gemma 4 grouped DPAS path!)
            iearc::TensorView Wg32{}, Wu32{}, Wd32{};
            auto bg32 = make_q4_3d(ctx, E, inter, H, iearc::DType::Q4_ARC_G32, 6120, Wg32, dummy_ref);
            auto bu32 = make_q4_3d(ctx, E, inter, H, iearc::DType::Q4_ARC_G32, 6121, Wu32, dummy_ref);
            auto bd32 = make_q4_3d(ctx, E, H, inter, iearc::DType::Q4_ARC_G32, 6122, Wd32, dummy_ref);
            iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), Wg32, Wu32, topk_ids.as<std::int32_t>(), mid_ref.as<float>(),
                M, top_k, inter, H, /*use_geglu=*/true);
            iearc::kernels::moe_down_accumulate_q4_arc_f32(
                q, mid_ref.as<float>(), Wd32, topk_ids.as<std::int32_t>(), topk_w.as<float>(),
                out_ref.as<float>(), M, top_k, H, inter, res.as<float>());
            iearc::kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                q, x.as<float>(), Wg32, Wu32, gscr, mid_grp.as<float>(),
                M, top_k, E, inter, H, /*use_geglu=*/true);
            iearc::kernels::moe_grouped_down_scatter_q4_arc_f32(
                q, mid_grp.as<float>(), Wd32, topk_w.as<float>(), gscr,
                out_grp.as<float>(), M, top_k, E, H, inter, res.as<float>());
            q.wait_and_throw();

            float g32_mid_err = 0.0f, g32_out_err = 0.0f;
            for (std::size_t i = 0; i < max_mk * inter; ++i)
                g32_mid_err = std::max(g32_mid_err, std::fabs(mid_grp.as<float>()[i] - mid_ref.as<float>()[i]));
            for (std::size_t i = 0; i < M * H; ++i)
                g32_out_err = std::max(g32_out_err, std::fabs(out_grp.as<float>()[i] - out_ref.as<float>()[i]));
            std::cout << "[TEST] moe_grouped_prefill_M48 (GeGLU G32)  | mid_err=" << g32_mid_err
                      << " out_err=" << g32_out_err << "\n";
            REQUIRE(g32_mid_err < 2e-2f && g32_out_err < 2e-2f, "Expert-Grouped MoE prefill (GeGLU G32) error too high");

            // 1c. Strata-style Dynamic GpuExpertCache verification (pinned USM Host staging + uint4 GPU scatter-upload!)
            {
                constexpr std::size_t kCacheSlots = 48;
                const std::size_t cache_max_tiles = std::min(
                    max_mk, kCacheSlots + max_mk / iearc::kernels::MoeGroupedScratch::kTileT);
                auto cs_mk = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(std::int32_t), iearc::AllocKind::Device);
                auto cs_exp = iearc::UsmBuffer::allocate(ctx, cache_max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
                auto cs_st = iearc::UsmBuffer::allocate(ctx, cache_max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
                auto cs_len = iearc::UsmBuffer::allocate(ctx, cache_max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
                auto cs_cnt = iearc::UsmBuffer::allocate(ctx, sizeof(std::uint32_t), iearc::AllocKind::Device);
                iearc::kernels::MoeGroupedScratch gscr_c{
                    cs_mk.as<std::int32_t>(), cs_exp.as<std::int32_t>(), cs_st.as<std::int32_t>(),
                    cs_len.as<std::int32_t>(), cs_cnt.as<std::uint32_t>(), cache_max_tiles
                };

                iearc::GpuExpertCache cache;
                // 2 layers, E=32 experts each (64 total), cache holds 48 slots (>= E=32, < 64 -> forces real LRU eviction!)
                cache.init(ctx, iearc::DType::Q4_ARC_G128, /*n_layers=*/2, E, H, inter, kCacheSlots, max_mk);

                // Step 1: Prefill M=48 on layer 0 via pinned USM Host staging + uint4 GPU scatter-upload!
                auto prep0 = cache.prepare_layer(q, 0, Wg, Wu, Wd, topk_ids.as<std::int32_t>(), M, top_k);
                REQUIRE(cache.misses() > 0 && cache.misses() <= E, "Unexpected miss count on cold layer 0");
                iearc::kernels::moe_group_tokens_by_expert(q, prep0.slot_ids, M, top_k, prep0.effective_n_experts, gscr_c);
                iearc::kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                    q, x.as<float>(), cache.gate_view(), cache.up_view(), gscr_c, mid_grp.as<float>(),
                    M, top_k, prep0.effective_n_experts, inter, H, /*use_geglu=*/false);
                iearc::kernels::moe_grouped_down_scatter_q4_arc_f32(
                    q, mid_grp.as<float>(), cache.down_view(), topk_w.as<float>(), gscr_c,
                    out_grp.as<float>(), M, top_k, prep0.effective_n_experts, H, inter, res.as<float>());
                q.wait_and_throw();

                // Re-compute SwiGLU G128 reference for exact check
                iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                    q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid_ref.as<float>(),
                    M, top_k, inter, H, /*use_geglu=*/false);
                iearc::kernels::moe_down_accumulate_q4_arc_f32(
                    q, mid_ref.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(),
                    out_ref.as<float>(), M, top_k, H, inter, res.as<float>());
                q.wait_and_throw();

                float bulk_err = 0.0f;
                for (std::size_t i = 0; i < M * H; ++i)
                    bulk_err = std::max(bulk_err, std::fabs(out_grp.as<float>()[i] - out_ref.as<float>()[i]));
                REQUIRE(bulk_err < 2e-2f, "GpuExpertCache bulk prefill error too high");

                // Step 2: Decode M=1 on layer 0 -> 100% cache HIT (0 misses!)
                const std::uint64_t misses_before_hit = cache.misses();
                auto prep_hit = cache.prepare_layer(q, 0, Wg, Wu, Wd, topk_ids.as<std::int32_t>(), 1, top_k);
                REQUIRE(!prep_hit.used_bulk_load && cache.misses() == misses_before_hit,
                        "Expected 100% cache hit on warm layer 0");
                iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                    q, x.as<float>(), cache.gate_view(), cache.up_view(), prep_hit.slot_ids, mid_grp.as<float>(),
                    1, top_k, inter, H, /*use_geglu=*/false);
                iearc::kernels::moe_down_accumulate_q4_arc_f32(
                    q, mid_grp.as<float>(), cache.down_view(), prep_hit.slot_ids, topk_w.as<float>(),
                    out_grp.as<float>(), 1, top_k, H, inter, res.as<float>());
                q.wait_and_throw();

                float hit_err = 0.0f;
                for (std::size_t i = 0; i < H; ++i)
                    hit_err = std::max(hit_err, std::fabs(out_grp.as<float>()[i] - out_ref.as<float>()[i]));
                REQUIRE(hit_err < 1e-5f, "GpuExpertCache LRU decode hit mismatch");

                // Step 3: Decode M=1 on layer 1 (misses & allocates from remaining 16 empty slots + LRU!)
                auto prep_l1 = cache.prepare_layer(q, 1, Wg, Wu, Wd, topk_ids.as<std::int32_t>(), 1, top_k);
                iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(
                    q, x.as<float>(), cache.gate_view(), cache.up_view(), prep_l1.slot_ids, mid_grp.as<float>(),
                    1, top_k, inter, H, /*use_geglu=*/false);
                iearc::kernels::moe_down_accumulate_q4_arc_f32(
                    q, mid_grp.as<float>(), cache.down_view(), prep_l1.slot_ids, topk_w.as<float>(),
                    out_grp.as<float>(), 1, top_k, H, inter, res.as<float>());
                q.wait_and_throw();

                float l1_err = 0.0f;
                for (std::size_t i = 0; i < H; ++i)
                    l1_err = std::max(l1_err, std::fabs(out_grp.as<float>()[i] - out_ref.as<float>()[i]));
                REQUIRE(l1_err < 1e-5f, "GpuExpertCache LRU decode miss+upload mismatch");

                std::cout << "[TEST] gpu_expert_cache_lru_and_bulk       | bulk_err=" << bulk_err
                          << " lru_err=" << std::max(hit_err, l1_err)
                          << " hits=" << cache.hits() << " misses=" << cache.misses()
                          << " bulk=" << cache.bulk_loads() << "\n";
            }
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

        // 3. Live Prefill M=128 Benchmark: Ungrouped vs Expert-Grouped (128x8, H=2048, inter=768, Q4_G128)
        {
            constexpr std::size_t M = 128, E = 128, top_k = 8, H = 2048, inter = 768;
            const std::size_t max_mk = M * top_k;
            const std::size_t max_tiles = std::min(max_mk, E + max_mk / iearc::kernels::MoeGroupedScratch::kTileT);
            const std::size_t exps_bytes = iearc::tensor_storage_bytes(
                iearc::DType::Q4_ARC_G128, static_cast<std::uint64_t>(E) * inter * H);

            auto x = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float), iearc::AllocKind::Device);
            auto topk_ids = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(std::int32_t), iearc::AllocKind::Shared);
            auto topk_w = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(float), iearc::AllocKind::Shared);
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t k = 0; k < top_k; ++k) {
                    topk_ids.as<std::int32_t>()[m * top_k + k] = static_cast<std::int32_t>((m * 7 + k * 13) % E);
                    topk_w.as<float>()[m * top_k + k] = 1.0f / static_cast<float>(top_k);
                }
            }
            auto mid = iearc::UsmBuffer::allocate(ctx, max_mk * inter * sizeof(float), iearc::AllocKind::Device);
            auto out = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float), iearc::AllocKind::Device);
            auto wg_b = iearc::UsmBuffer::allocate(ctx, exps_bytes, iearc::AllocKind::Device);
            auto wu_b = iearc::UsmBuffer::allocate(ctx, exps_bytes, iearc::AllocKind::Device);
            auto wd_b = iearc::UsmBuffer::allocate(ctx, exps_bytes, iearc::AllocKind::Device);
            q.memset(wg_b.data(), 0x88, exps_bytes);
            q.memset(wu_b.data(), 0x88, exps_bytes);
            q.memset(wd_b.data(), 0x88, exps_bytes);
            q.memset(x.data(), 0, M * H * sizeof(float));

            auto s_mk = iearc::UsmBuffer::allocate(ctx, max_mk * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_exp = iearc::UsmBuffer::allocate(ctx, max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_st = iearc::UsmBuffer::allocate(ctx, max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_len = iearc::UsmBuffer::allocate(ctx, max_tiles * sizeof(std::int32_t), iearc::AllocKind::Device);
            auto s_cnt = iearc::UsmBuffer::allocate(ctx, sizeof(std::uint32_t), iearc::AllocKind::Device);
            iearc::kernels::MoeGroupedScratch gscr{
                s_mk.as<std::int32_t>(), s_exp.as<std::int32_t>(), s_st.as<std::int32_t>(),
                s_len.as<std::int32_t>(), s_cnt.as<std::uint32_t>(), max_tiles
            };
            q.wait_and_throw();

            iearc::TensorView Wg{"g", iearc::DType::Q4_ARC_G128, 3, {E, inter, H, 1}, wg_b.data(), exps_bytes};
            iearc::TensorView Wu{"u", iearc::DType::Q4_ARC_G128, 3, {E, inter, H, 1}, wu_b.data(), exps_bytes};
            iearc::TensorView Wd{"d", iearc::DType::Q4_ARC_G128, 3, {E, H, inter, 1}, wd_b.data(), exps_bytes};

            // Warmup both
            iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid.as<float>(), M, top_k, inter, H);
            iearc::kernels::moe_down_accumulate_q4_arc_f32(q, mid.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(), out.as<float>(), M, top_k, H, inter, x.as<float>());
            iearc::kernels::moe_group_tokens_by_expert(q, topk_ids.as<std::int32_t>(), M, top_k, E, gscr);
            iearc::kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(q, x.as<float>(), Wg, Wu, gscr, mid.as<float>(), M, top_k, E, inter, H);
            iearc::kernels::moe_grouped_down_scatter_q4_arc_f32(q, mid.as<float>(), Wd, topk_w.as<float>(), gscr, out.as<float>(), M, top_k, E, H, inter, x.as<float>());
            q.wait_and_throw();

            constexpr int kIters = 10;
            const auto u0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                iearc::kernels::moe_gate_up_swiglu_q4_arc_f32(q, x.as<float>(), Wg, Wu, topk_ids.as<std::int32_t>(), mid.as<float>(), M, top_k, inter, H);
                iearc::kernels::moe_down_accumulate_q4_arc_f32(q, mid.as<float>(), Wd, topk_ids.as<std::int32_t>(), topk_w.as<float>(), out.as<float>(), M, top_k, H, inter, x.as<float>());
            }
            q.wait_and_throw();
            const double ungrouped_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - u0).count() / kIters;

            const auto g0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                iearc::kernels::moe_group_tokens_by_expert(q, topk_ids.as<std::int32_t>(), M, top_k, E, gscr);
                iearc::kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(q, x.as<float>(), Wg, Wu, gscr, mid.as<float>(), M, top_k, E, inter, H);
                iearc::kernels::moe_grouped_down_scatter_q4_arc_f32(q, mid.as<float>(), Wd, topk_w.as<float>(), gscr, out.as<float>(), M, top_k, E, H, inter, x.as<float>());
            }
            q.wait_and_throw();
            const double grouped_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count() / kIters;

            std::cout << "\n=== Prefill M=128 MoE Benchmark (128x8, H=2048, inter=768) ===\n"
                      << std::fixed << std::setprecision(2)
                      << "  Ungrouped MoE Layer : " << ungrouped_ms << " ms\n"
                      << "  Grouped MoE Layer   : " << grouped_ms << " ms ("
                      << (ungrouped_ms / grouped_ms) << "x speedup!)\n";
        }

        std::cout << "\nALL PHASE-6B MoE KERNEL TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
}
