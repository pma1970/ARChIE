#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/deltanet_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"
#include "kernels/qwen4_sycl.hpp"
#include "model/ple_sidecar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <unordered_set>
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

float max_abs_diff(const float* a, const float* b, std::size_t n) {
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

}  // namespace

int main() {
    try {
        iearc::DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        auto& q = ctx.queue();

        // 1. Test full mHC Hyper-Connection pipeline (init -> grouped rmsnorm -> split/scale/silu -> pre_gate_mean -> post_combine)
        {
            constexpr std::size_t M = 5, HC = 4, H = 256, LR = 64;
            constexpr float eps = 1e-6f;
            auto x = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto res_hc = iearc::UsmBuffer::allocate(ctx, M * HC * H * sizeof(float));
            auto w_norm = iearc::UsmBuffer::allocate(ctx, HC * H * sizeof(float));
            auto xn = iearc::UsmBuffer::allocate(ctx, M * HC * H * sizeof(float));
            auto lo_inj = iearc::UsmBuffer::allocate(ctx, M * (LR + HC) * sizeof(float));
            auto lo = iearc::UsmBuffer::allocate(ctx, M * LR * sizeof(float));
            auto inj = iearc::UsmBuffer::allocate(ctx, M * HC * sizeof(float));
            auto gate = iearc::UsmBuffer::allocate(ctx, M * HC * H * sizeof(float));
            auto mixed = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto blk_out = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));

            fill_det(x.as<float>(), M * H, 1.0f, 101);
            fill_det(w_norm.as<float>(), HC * H, 0.5f, 102);
            for (std::size_t i = 0; i < HC * H; ++i) w_norm.as<float>()[i] += 1.0f;
            fill_det(lo_inj.as<float>(), M * (LR + HC), 1.5f, 103);
            fill_det(gate.as<float>(), M * HC * H, 1.2f, 104);
            fill_det(blk_out.as<float>(), M * H, 0.7f, 105);

            iearc::kernels::hc_init_streams_f32(q, x.as<float>(), res_hc.as<float>(), M, HC, H);
            iearc::kernels::hc_grouped_rmsnorm_f32(q, res_hc.as<float>(), w_norm.as<float>(), xn.as<float>(), M, HC, H, eps);
            iearc::kernels::hc_split_scale_silu_f32(q, lo_inj.as<float>(), lo.as<float>(), inj.as<float>(), M, LR, HC);
            iearc::kernels::hc_pre_gate_mean_f32(q, xn.as<float>(), gate.as<float>(), mixed.as<float>(), M, HC, H);
            iearc::kernels::hc_post_combine_f32(q, res_hc.as<float>(), blk_out.as<float>(), inj.as<float>(), M, HC, H);
            q.wait_and_throw();

            // CPU FP32 reference
            std::vector<float> res_ref(M * HC * H), xn_ref(M * HC * H), lo_ref(M * LR), inj_ref(M * HC), mixed_ref(M * H);
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t s = 0; s < HC; ++s) {
                    double sq = 0.0;
                    for (std::size_t d = 0; d < H; ++d) {
                        const float v = x.as<float>()[m * H + d];
                        res_ref[(m * HC + s) * H + d] = v;
                        sq += static_cast<double>(v) * v;
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
                    for (std::size_t d = 0; d < H; ++d) {
                        xn_ref[(m * HC + s) * H + d] =
                            res_ref[(m * HC + s) * H + d] * inv_rms * w_norm.as<float>()[s * H + d];
                    }
                }
                for (std::size_t i = 0; i < LR; ++i) {
                    const float v = lo_inj.as<float>()[m * (LR + HC) + i] / static_cast<float>(HC);
                    lo_ref[m * LR + i] = v / (1.0f + std::exp(-v));
                }
                for (std::size_t s = 0; s < HC; ++s) {
                    inj_ref[m * HC + s] = lo_inj.as<float>()[m * (LR + HC) + LR + s] / static_cast<float>(HC);
                }
                for (std::size_t d = 0; d < H; ++d) {
                    double acc = 0.0;
                    for (std::size_t s = 0; s < HC; ++s) {
                        const std::size_t off = (m * HC + s) * H + d;
                        acc += xn_ref[off] * (1.0 / (1.0 + std::exp(-gate.as<float>()[off])));
                    }
                    mixed_ref[m * H + d] = static_cast<float>(acc / HC);
                }
                for (std::size_t s = 0; s < HC; ++s) {
                    const float w = 2.0f / (1.0f + std::exp(-inj_ref[m * HC + s]));
                    for (std::size_t d = 0; d < H; ++d) {
                        res_ref[(m * HC + s) * H + d] += w * blk_out.as<float>()[m * H + d];
                    }
                }
            }

            const float e_xn = max_abs_diff(xn.as<float>(), xn_ref.data(), M * HC * H);
            const float e_lo = max_abs_diff(lo.as<float>(), lo_ref.data(), M * LR);
            const float e_mix = max_abs_diff(mixed.as<float>(), mixed_ref.data(), M * H);
            const float e_res = max_abs_diff(res_hc.as<float>(), res_ref.data(), M * HC * H);
            std::cout << "[TEST] mHC pipeline | xn=" << e_xn << " lo=" << e_lo
                      << " mixed=" << e_mix << " combine=" << e_res << "\n";
            REQUIRE(e_xn < 1e-5f && e_lo < 1e-5f && e_mix < 1e-5f && e_res < 1e-5f, "mHC error too high");
        }

        // 2. Test Qwen4 PLE fused gating + dilated Conv1D (full M=12 vs chunked 5+7 equivalence!)
        {
            constexpr std::size_t M = 12, HC = 4, H = 128, C = HC * H, K = 4, DIL = 3, HIST = (K - 1) * DIL;
            constexpr float eps = 1e-6f;

            auto key = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            auto val = iearc::UsmBuffer::allocate(ctx, M * H * sizeof(float));
            auto res_full = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            auto res_chunk = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            auto nk = iearc::UsmBuffer::allocate(ctx, C * sizeof(float));
            auto nq = iearc::UsmBuffer::allocate(ctx, C * sizeof(float));
            auto nc = iearc::UsmBuffer::allocate(ctx, C * sizeof(float));
            auto conv_w = iearc::UsmBuffer::allocate(ctx, C * K * sizeof(float));
            auto gated = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            auto normed = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            auto st_full = iearc::UsmBuffer::allocate(ctx, HIST * C * sizeof(float));
            auto st_chunk = iearc::UsmBuffer::allocate(ctx, HIST * C * sizeof(float));

            fill_det(key.as<float>(), M * C, 1.0f, 201);
            fill_det(val.as<float>(), M * H, 0.8f, 202);
            fill_det(res_full.as<float>(), M * C, 0.9f, 203);
            std::memcpy(res_chunk.data(), res_full.data(), M * C * sizeof(float));
            fill_det(nk.as<float>(), C, 0.4f, 204);
            fill_det(nq.as<float>(), C, 0.4f, 205);
            fill_det(nc.as<float>(), C, 0.4f, 206);
            for (std::size_t i = 0; i < C; ++i) {
                nk.as<float>()[i] += 1.0f;
                nq.as<float>()[i] += 1.0f;
                nc.as<float>()[i] += 1.0f;
            }
            fill_det(conv_w.as<float>(), C * K, 0.5f, 207);
            std::memset(st_full.data(), 0, HIST * C * sizeof(float));
            std::memset(st_chunk.data(), 0, HIST * C * sizeof(float));

            // Full M=12 shot
            iearc::kernels::ple_gate_value_norm_f32(
                q, key.as<float>(), val.as<float>(), res_full.as<float>(),
                nk.as<float>(), nq.as<float>(), nc.as<float>(),
                gated.as<float>(), normed.as<float>(), M, HC, H, eps);
            iearc::kernels::ple_dilated_conv1d_silu_add_f32(
                q, normed.as<float>(), gated.as<float>(), conv_w.as<float>(),
                st_full.as<float>(), res_full.as<float>(), M, C, K, DIL);

            // Chunked 5 + 7 shot (must match full M=12 bit-exact!)
            constexpr std::size_t M1 = 5, M2 = M - M1;
            auto g_c = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            auto n_c = iearc::UsmBuffer::allocate(ctx, M * C * sizeof(float));
            iearc::kernels::ple_gate_value_norm_f32(
                q, key.as<float>(), val.as<float>(), res_chunk.as<float>(),
                nk.as<float>(), nq.as<float>(), nc.as<float>(),
                g_c.as<float>(), n_c.as<float>(), M1, HC, H, eps);
            iearc::kernels::ple_dilated_conv1d_silu_add_f32(
                q, n_c.as<float>(), g_c.as<float>(), conv_w.as<float>(),
                st_chunk.as<float>(), res_chunk.as<float>(), M1, C, K, DIL);
            iearc::kernels::ple_gate_value_norm_f32(
                q, key.as<float>() + M1 * C, val.as<float>() + M1 * H, res_chunk.as<float>() + M1 * C,
                nk.as<float>(), nq.as<float>(), nc.as<float>(),
                g_c.as<float>() + M1 * C, n_c.as<float>() + M1 * C, M2, HC, H, eps);
            iearc::kernels::ple_dilated_conv1d_silu_add_f32(
                q, n_c.as<float>() + M1 * C, g_c.as<float>() + M1 * C, conv_w.as<float>(),
                st_chunk.as<float>(), res_chunk.as<float>() + M1 * C, M2, C, K, DIL);
            q.wait_and_throw();

            // CPU FP32 reference for full PLE block
            std::vector<float> res_ref(M * C), g_ref(M * C), n_ref(M * C);
            fill_det(res_ref.data(), M * C, 0.9f, 203);
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t s = 0; s < HC; ++s) {
                    const std::size_t off = (m * HC + s) * H;
                    double ksq = 0.0, qsq = 0.0;
                    for (std::size_t d = 0; d < H; ++d) {
                        ksq += key.as<float>()[off + d] * key.as<float>()[off + d];
                        qsq += res_ref[off + d] * res_ref[off + d];
                    }
                    const float kir = 1.0f / std::sqrt(static_cast<float>(ksq / H) + eps);
                    const float qir = 1.0f / std::sqrt(static_cast<float>(qsq / H) + eps);
                    double dot = 0.0;
                    for (std::size_t d = 0; d < H; ++d) {
                        const float kn = key.as<float>()[off + d] * kir * nk.as<float>()[s * H + d];
                        const float qn = res_ref[off + d] * qir * nq.as<float>()[s * H + d];
                        dot += kn * qn;
                    }
                    const float sv = static_cast<float>(dot) / std::sqrt(static_cast<float>(H));
                    const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
                    const float gate = 1.0f / (1.0f + std::exp(-(sgn * std::sqrt(std::max(std::fabs(sv), 1e-6f)))));
                    double gsq = 0.0;
                    for (std::size_t d = 0; d < H; ++d) {
                        g_ref[off + d] = val.as<float>()[m * H + d] * gate;
                        gsq += g_ref[off + d] * g_ref[off + d];
                    }
                    const float gir = 1.0f / std::sqrt(static_cast<float>(gsq / H) + eps);
                    for (std::size_t d = 0; d < H; ++d) {
                        n_ref[off + d] = g_ref[off + d] * gir * nc.as<float>()[s * H + d];
                    }
                }
            }
            for (std::size_t t = 0; t < M; ++t) {
                for (std::size_t c = 0; c < C; ++c) {
                    double acc = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        const int src_t = static_cast<int>(t) - static_cast<int>((K - 1 - k) * DIL);
                        const float xv = (src_t >= 0) ? n_ref[static_cast<std::size_t>(src_t) * C + c] : 0.0f;
                        acc += conv_w.as<float>()[c * K + k] * xv;
                    }
                    const float cv = static_cast<float>(acc);
                    res_ref[t * C + c] += g_ref[t * C + c] + (cv / (1.0f + std::exp(-cv)));
                }
            }

            const float e_cpu = max_abs_diff(res_full.as<float>(), res_ref.data(), M * C);
            const float e_chk = max_abs_diff(res_full.as<float>(), res_chunk.as<float>(), M * C);
            const float e_st = max_abs_diff(st_full.as<float>(), st_chunk.as<float>(), HIST * C);
            std::cout << "[TEST] PLE gate+dilated_conv1d | vs_cpu=" << e_cpu
                      << " chunk_vs_full=" << e_chk << " state_diff=" << e_st << "\n";
            REQUIRE(e_cpu < 1e-5f && e_chk == 0.0f && e_st == 0.0f, "PLE kernel error");
        }

        // 3. Test split_rows_2_f32
        {
            constexpr std::size_t M = 4, A = 96, B = 32;
            auto src = iearc::UsmBuffer::allocate(ctx, M * (A + B) * sizeof(float));
            auto da = iearc::UsmBuffer::allocate(ctx, M * A * sizeof(float));
            auto db = iearc::UsmBuffer::allocate(ctx, M * B * sizeof(float));
            fill_det(src.as<float>(), M * (A + B), 2.0f, 301);
            iearc::kernels::split_rows_2_f32(q, src.as<float>(), da.as<float>(), db.as<float>(), M, A, B);
            q.wait_and_throw();
            for (std::size_t m = 0; m < M; ++m) {
                REQUIRE(max_abs_diff(da.as<float>() + m * A, src.as<float>() + m * (A + B), A) == 0.0f, "split A");
                REQUIRE(max_abs_diff(db.as<float>() + m * B, src.as<float>() + m * (A + B) + A, B) == 0.0f, "split B");
            }
            std::cout << "[TEST] split_rows_2_f32 | PASS (0.0 exact)\n";
        }

        // 4. Test PleSidecarTable exact qwen4exp n-gram hash + EOS reset + IQ4_NL dequant
        {
            iearc::PleHashConfig pcfg;
            pcfg.ngram_size = 3;
            pcfg.heads_per_ngram = 2;
            pcfg.n_heads = 4;
            pcfg.head_dim = 32;
            pcfg.eos_token_id = 248044;
            pcfg.layer_multipliers = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
            pcfg.head_offsets = {0u, 100u, 200u, 300u};
            pcfg.head_vocab_sizes = {97u, 89u, 83u, 79u};

            // Sequence: [10, 248044 (EOS), 20, 30] split as prev=[10, 248044] + chunk=[20, 30]
            const std::vector<std::int32_t> prev = {10, 248044};
            const std::int32_t chunk[2] = {20, 30};
            std::int32_t idx[8] = {};
            iearc::PleSidecarTable::compute_row_indices(pcfg, chunk, 2, prev, idx);

            // Token 0 (20): prev1=EOS -> cut! ctx = [20, EOS, EOS]
            const std::uint64_t m2_0 = (20ULL * pcfg.layer_multipliers[0]) ^ (248044ULL * pcfg.layer_multipliers[1]);
            const std::uint64_t m3_0 = m2_0 ^ (248044ULL * pcfg.layer_multipliers[2]);
            REQUIRE(idx[0] == static_cast<std::int32_t>(m2_0 % 97u + 0u), "PLE hash tok0 h0");
            REQUIRE(idx[1] == static_cast<std::int32_t>(m2_0 % 89u + 100u), "PLE hash tok0 h1");
            REQUIRE(idx[2] == static_cast<std::int32_t>(m3_0 % 83u + 200u), "PLE hash tok0 h2");
            REQUIRE(idx[3] == static_cast<std::int32_t>(m3_0 % 79u + 300u), "PLE hash tok0 h3");

            // Token 1 (30): prev1=20, prev2=EOS -> ctx = [30, 20, EOS]
            const std::uint64_t m2_1 = (30ULL * pcfg.layer_multipliers[0]) ^ (20ULL * pcfg.layer_multipliers[1]);
            const std::uint64_t m3_1 = m2_1 ^ (248044ULL * pcfg.layer_multipliers[2]);
            REQUIRE(idx[4] == static_cast<std::int32_t>(m2_1 % 97u + 0u), "PLE hash tok1 h0");
            REQUIRE(idx[6] == static_cast<std::int32_t>(m3_1 % 83u + 200u), "PLE hash tok1 h2");

            // IQ4_NL single-block dequant check
            std::uint8_t blk[18] = {};
            const std::uint16_t d_one = sycl::bit_cast<std::uint16_t>(sycl::half(0.5f));
            std::memcpy(blk, &d_one, 2);
            blk[2] = 0xF0u;  // lo=0 -> -127*0.5=-63.5, hi=15 -> 113*0.5=56.5
            float row[32] = {};
            iearc::PleSidecarTable::dequant_row_iq4_nl(blk, row, 32);
            REQUIRE(std::fabs(row[0] - (-63.5f)) < 1e-6f && std::fabs(row[16] - 56.5f) < 1e-6f, "IQ4_NL dequant");
            std::cout << "[TEST] PLE hash + EOS reset + IQ4_NL | PASS (0.0 exact)\n";
        }

        // 5. Test QSA Sparse Attention Indexer (k_pool + radix top-K + sparse GQA prefill & Split-KV decode)
        {
            constexpr std::size_t SEQ = 3005;        // 751 full blocks (3004) + 1 tail token (> 2048 real Qwen4 scale!)
            constexpr std::size_t KPOOL = 4;
            constexpr std::size_t IDX_H = 4;
            constexpr std::size_t IDX_D = 128;
            constexpr std::size_t ROPE_D = 64;
            constexpr std::size_t MAX_BLKS = 4096;
            constexpr std::size_t TOP_BLKS = 512;    // exact Qwen4 top_k=2048 / kpool=4 = 512 blocks!
            constexpr float FREQ_BASE = 10000000.0f;
            constexpr float EPS = 1e-6f;

            auto k_raw_in = iearc::UsmBuffer::allocate(ctx, SEQ * IDX_D * sizeof(float));
            auto k_norm_w = iearc::UsmBuffer::allocate(ctx, IDX_D * sizeof(float));
            auto k_raw_cache = iearc::UsmBuffer::allocate(ctx, SEQ * IDX_D * sizeof(sycl::half));
            auto k_pool_cache = iearc::UsmBuffer::allocate(ctx, MAX_BLKS * IDX_D * sizeof(sycl::half));
            fill_det(k_raw_in.as<float>(), SEQ * IDX_D, 1.5f, 401);
            fill_det(k_norm_w.as<float>(), IDX_D, 0.5f, 402);
            for (std::size_t d = 0; d < IDX_D; ++d) k_norm_w.as<float>()[d] += 1.0f;

            // Feed in uneven chunks (37 + 68 = 105) to verify cross-chunk block pooling!
            iearc::kernels::qsa_store_and_pool_k_fp16(
                q, k_raw_in.as<float>(), k_norm_w.as<float>(),
                k_raw_cache.as<sycl::half>(), k_pool_cache.as<sycl::half>(),
                0, 37, IDX_D, KPOOL, ROPE_D, FREQ_BASE, EPS, 0);
            iearc::kernels::qsa_store_and_pool_k_fp16(
                q, k_raw_in.as<float>() + 37 * IDX_D, k_norm_w.as<float>(),
                k_raw_cache.as<sycl::half>(), k_pool_cache.as<sycl::half>(),
                37, SEQ - 37, IDX_D, KPOOL, ROPE_D, FREQ_BASE, EPS, 0);
            q.wait_and_throw();

            // CPU FP32 reference for pooled keys (26 blocks)
            const std::size_t n_blks = SEQ / KPOOL;
            std::vector<float> k_pool_ref(n_blks * IDX_D, 0.0f);
            float max_pool_err = 0.0f;
            for (std::size_t b = 0; b < n_blks; ++b) {
                std::vector<float> tmp(IDX_D, 0.0f);
                double sq = 0.0;
                for (std::size_t d = 0; d < IDX_D; ++d) {
                    float acc = 0.0f;
                    for (std::size_t j = 0; j < KPOOL; ++j) {
                        acc += static_cast<float>(sycl::half(k_raw_in.as<float>()[(b * KPOOL + j) * IDX_D + d]));
                    }
                    tmp[d] = acc * 0.25f;
                    sq += tmp[d] * tmp[d];
                }
                const float ir = 1.0f / std::sqrt(static_cast<float>(sq / IDX_D) + EPS);
                for (std::size_t d = 0; d < IDX_D; ++d) tmp[d] *= ir * k_norm_w.as<float>()[d];
                const float pos = static_cast<float>(b * KPOOL);
                for (std::size_t i = 0; i < ROPE_D / 2; ++i) {
                    const float ang = pos * std::pow(FREQ_BASE, -static_cast<float>(2 * i) / static_cast<float>(ROPE_D));
                    const float c = std::cos(ang), s = std::sin(ang);
                    const float x0 = tmp[i], x1 = tmp[i + ROPE_D / 2];
                    k_pool_ref[b * IDX_D + i] = x0 * c - x1 * s;
                    k_pool_ref[b * IDX_D + i + ROPE_D / 2] = x0 * s + x1 * c;
                }
                for (std::size_t d = ROPE_D; d < IDX_D; ++d) k_pool_ref[b * IDX_D + d] = tmp[d];
                for (std::size_t d = 0; d < IDX_D; ++d) {
                    const float gv = static_cast<float>(k_pool_cache.as<sycl::half>()[b * IDX_D + d]);
                    max_pool_err = std::max(max_pool_err, std::fabs(gv - k_pool_ref[b * IDX_D + d]));
                }
            }
            REQUIRE(max_pool_err < 3e-3f, "QSA k_pool mismatch vs CPU FP32");

            // Test qsa_score_topk_f32 for M=3 tokens: pos=2000 (500 blks <= 512 -> dense), pos=2502 (625 blks), pos=3004 (751 blks)
            constexpr std::size_t M = 3;
            auto q_idx = iearc::UsmBuffer::allocate(ctx, M * IDX_H * IDX_D * sizeof(float));
            auto pos_q = iearc::UsmBuffer::allocate(ctx, M * sizeof(std::int32_t));
            auto scores_s = iearc::UsmBuffer::allocate(ctx, M * MAX_BLKS * sizeof(float));
            auto sel_blks = iearc::UsmBuffer::allocate(ctx, M * TOP_BLKS * sizeof(std::int32_t));
            auto sel_cnts = iearc::UsmBuffer::allocate(ctx, M * sizeof(std::int32_t));
            fill_det(q_idx.as<float>(), M * IDX_H * IDX_D, 1.2f, 403);
            pos_q.as<std::int32_t>()[0] = 2000;
            pos_q.as<std::int32_t>()[1] = 2502;
            pos_q.as<std::int32_t>()[2] = 3004;

            iearc::kernels::qsa_score_topk_f32(
                q, q_idx.as<float>(), k_pool_cache.as<sycl::half>(), pos_q.as<std::int32_t>(),
                scores_s.as<float>(), sel_blks.as<std::int32_t>(), sel_cnts.as<std::int32_t>(),
                M, IDX_H, IDX_D, KPOOL, MAX_BLKS, TOP_BLKS);
            q.wait_and_throw();

            REQUIRE(sel_cnts.as<std::int32_t>()[0] == 0, "QSA tok0 should use dense (n_vis <= TOP_BLKS)");
            REQUIRE(sel_cnts.as<std::int32_t>()[1] == static_cast<std::int32_t>(TOP_BLKS), "QSA tok1 count");
            REQUIRE(sel_cnts.as<std::int32_t>()[2] == static_cast<std::int32_t>(TOP_BLKS), "QSA tok2 count");

            // Verify exact top-K scores against CPU FP32 reference!
            const float inv_sqd = 1.0f / std::sqrt(static_cast<float>(IDX_D));
            for (std::size_t tok = 1; tok < M; ++tok) {
                const std::size_t n_vis = (static_cast<std::size_t>(pos_q.as<std::int32_t>()[tok]) + 1) / KPOOL;
                std::vector<float> cpu_sc(n_vis, 0.0f);
                for (std::size_t b = 0; b < n_vis; ++b) {
                    float ts = 0.0f;
                    for (std::size_t h = 0; h < IDX_H; ++h) {
                        float dot = 0.0f;
                        for (std::size_t d = 0; d < IDX_D; ++d) {
                            dot += q_idx.as<float>()[(tok * IDX_H + h) * IDX_D + d] *
                                   static_cast<float>(k_pool_cache.as<sycl::half>()[b * IDX_D + d]);
                        }
                        ts += std::max(0.0f, dot);
                    }
                    cpu_sc[b] = ts * inv_sqd;
                }
                std::vector<std::size_t> order(n_vis);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return cpu_sc[a] > cpu_sc[b]; });
                const float kth_score = cpu_sc[order[TOP_BLKS - 1]];

                std::unordered_set<std::int32_t> uniq;
                for (std::size_t j = 0; j < TOP_BLKS; ++j) {
                    const std::int32_t b = sel_blks.as<std::int32_t>()[tok * TOP_BLKS + j];
                    REQUIRE(b >= 0 && static_cast<std::size_t>(b) < n_vis, "QSA block out of range");
                    REQUIRE(uniq.insert(b).second, "QSA duplicate selected block");
                    REQUIRE(cpu_sc[static_cast<std::size_t>(b)] + 1e-4f >= kth_score, "QSA selected sub-optimal block");
                }
            }

            // Verify sparse GQA attention (prefill M=3 + Split-KV decode M=1 with Qwen4 16Q/2KV!) vs CPU FP32!
            constexpr std::size_t NQ = 16, NKV = 2, HD = 256;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
            auto Q_buf = iearc::UsmBuffer::allocate(ctx, M * NQ * HD * sizeof(float));
            auto G_buf = iearc::UsmBuffer::allocate(ctx, M * NQ * HD * sizeof(float));
            auto K_kv = iearc::UsmBuffer::allocate(ctx, SEQ * NKV * HD * sizeof(sycl::half));
            auto V_kv = iearc::UsmBuffer::allocate(ctx, SEQ * NKV * HD * sizeof(sycl::half));
            auto O_prefill = iearc::UsmBuffer::allocate(ctx, M * NQ * HD * sizeof(float));
            auto O_decode = iearc::UsmBuffer::allocate(ctx, NQ * HD * sizeof(float));
            fill_det(Q_buf.as<float>(), M * NQ * HD, 0.5f, 404);
            fill_det(G_buf.as<float>(), M * NQ * HD, 0.7f, 405);
            std::vector<float> tmp_kv(SEQ * NKV * HD);
            fill_det(tmp_kv.data(), tmp_kv.size(), 0.5f, 406);
            for (std::size_t i = 0; i < tmp_kv.size(); ++i) K_kv.as<sycl::half>()[i] = sycl::half(tmp_kv[i]);
            fill_det(tmp_kv.data(), tmp_kv.size(), 0.5f, 407);
            for (std::size_t i = 0; i < tmp_kv.size(); ++i) V_kv.as<sycl::half>()[i] = sycl::half(tmp_kv[i]);

            iearc::kernels::attention_gqa_causal_f32(
                q, Q_buf.as<float>(), G_buf.as<float>(), K_kv.as<sycl::half>(), V_kv.as<sycl::half>(),
                O_prefill.as<float>(), pos_q.as<std::int32_t>(), M, NQ, NKV, HD, attn_scale,
                HD, HD, nullptr, 0,
                sel_blks.as<std::int32_t>(), sel_cnts.as<std::int32_t>(), TOP_BLKS, KPOOL);

            auto p_out = iearc::UsmBuffer::allocate(ctx, NQ * 8 * HD * sizeof(float));
            auto p_m = iearc::UsmBuffer::allocate(ctx, NQ * 8 * sizeof(float));
            auto p_l = iearc::UsmBuffer::allocate(ctx, NQ * 8 * sizeof(float));
            iearc::kernels::FlashDecodeScratch fscr{p_out.as<float>(), p_m.as<float>(), p_l.as<float>(), 8};
            iearc::kernels::attention_gqa_causal_f32(
                q, Q_buf.as<float>() + 2 * NQ * HD, G_buf.as<float>() + 2 * NQ * HD,
                K_kv.as<sycl::half>(), V_kv.as<sycl::half>(),
                O_decode.as<float>(), pos_q.as<std::int32_t>() + 2, 1, NQ, NKV, HD, attn_scale,
                HD, HD, &fscr, 512,
                sel_blks.as<std::int32_t>() + 2 * TOP_BLKS, sel_cnts.as<std::int32_t>() + 2, TOP_BLKS, KPOOL);
            q.wait_and_throw();

            // CPU FP32 reference for sparse GQA across all M=3 tokens
            std::vector<float> o_ref(M * NQ * HD, 0.0f);
            for (std::size_t tok = 0; tok < M; ++tok) {
                const std::size_t kv_raw = static_cast<std::size_t>(pos_q.as<std::int32_t>()[tok]) + 1;
                const std::size_t n_sb = static_cast<std::size_t>(sel_cnts.as<std::int32_t>()[tok]);
                std::vector<std::size_t> active_pos;
                if (n_sb == 0) {
                    for (std::size_t p = 0; p < kv_raw; ++p) active_pos.push_back(p);
                } else {
                    for (std::size_t j = 0; j < n_sb; ++j) {
                        const std::size_t b = static_cast<std::size_t>(sel_blks.as<std::int32_t>()[tok * TOP_BLKS + j]);
                        for (std::size_t u = 0; u < KPOOL; ++u) active_pos.push_back(b * KPOOL + u);
                    }
                    const std::size_t ts = (kv_raw / KPOOL) * KPOOL;
                    for (std::size_t p = ts; p < kv_raw; ++p) active_pos.push_back(p);
                }
                for (std::size_t h = 0; h < NQ; ++h) {
                    const std::size_t kvh = h / (NQ / NKV);
                    const float* qv = Q_buf.as<float>() + (tok * NQ + h) * HD;
                    std::vector<float> sc(active_pos.size());
                    float mx = -1e30f;
                    for (std::size_t i = 0; i < active_pos.size(); ++i) {
                        const sycl::half* kv = K_kv.as<sycl::half>() + (active_pos[i] * NKV + kvh) * HD;
                        float dot = 0.0f;
                        for (std::size_t d = 0; d < HD; ++d) dot += qv[d] * static_cast<float>(kv[d]);
                        sc[i] = dot * attn_scale;
                        mx = std::max(mx, sc[i]);
                    }
                    float sum = 0.0f;
                    for (float& v : sc) { v = std::exp(v - mx); sum += v; }
                    for (std::size_t d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (std::size_t i = 0; i < active_pos.size(); ++i) {
                            acc += (sc[i] / sum) * static_cast<float>(V_kv.as<sycl::half>()[(active_pos[i] * NKV + kvh) * HD + d]);
                        }
                        const float g = G_buf.as<float>()[(tok * NQ + h) * HD + d];
                        o_ref[(tok * NQ + h) * HD + d] = acc / (1.0f + std::exp(-g));
                    }
                }
            }
            const float e_pre = max_abs_diff(O_prefill.as<float>(), o_ref.data(), M * NQ * HD);
            const float e_dec = max_abs_diff(O_decode.as<float>(), o_ref.data() + 2 * NQ * HD, NQ * HD);
            std::cout << "[TEST] QSA Indexer + Sparse GQA | k_pool_err=" << max_pool_err
                      << " sparse_prefill=" << e_pre << " sparse_splitkv_decode=" << e_dec << "\n";
            REQUIRE(e_pre < 1e-4f && e_dec < 1e-4f, "QSA sparse GQA error vs CPU FP32");
        }

        // 6. Test Fused M=1 Qwen4 mHC Down+Split+SiLU & Up+PreGate+Mean vs unfused reference
        {
            constexpr std::size_t HC = 4, H = 256, LR = 128, HC_DIM = HC * H;
            auto xn = iearc::UsmBuffer::allocate(ctx, HC_DIM * sizeof(float));
            fill_det(xn.as<float>(), HC_DIM, 0.5f, 601);

            auto make_q8 = [&](std::size_t rows, std::size_t cols, std::uint32_t seed, iearc::TensorView& tv) {
                const std::size_t n = rows * cols;
                const std::size_t sc_c = n / 32;
                auto buf = iearc::UsmBuffer::allocate(ctx, n + sc_c * sizeof(sycl::half));
                auto* qs = buf.as<std::int8_t>();
                auto* sc = reinterpret_cast<sycl::half*>(qs + n);
                for (std::size_t g = 0; g < sc_c; ++g) {
                    sc[g] = sycl::half(0.01f + 0.002f * static_cast<float>((g + seed) % 7));
                    for (std::size_t j = 0; j < 32; ++j) {
                        qs[g * 32 + j] = static_cast<std::int8_t>(static_cast<int>((g * 29 + j * 13 + seed) % 121) - 60);
                    }
                }
                tv.data = buf.data();
                tv.dtype = iearc::DType::Q8_ARC_G32;
                tv.ndim = 2;
                tv.byte_size = n + sc_c * sizeof(sycl::half);
                tv.shape = {rows, cols, 1, 1};
                return buf;
            };

            iearc::TensorView tv_dn, tv_up;
            auto b_dn = make_q8(LR + HC, HC_DIM, 11, tv_dn);
            auto b_up = make_q8(HC_DIM, LR, 22, tv_up);

            auto lo_inj = iearc::UsmBuffer::allocate(ctx, (LR + HC) * sizeof(float));
            auto lo_ref = iearc::UsmBuffer::allocate(ctx, LR * sizeof(float));
            auto inj_ref = iearc::UsmBuffer::allocate(ctx, HC * sizeof(float));
            auto gate_ref = iearc::UsmBuffer::allocate(ctx, HC_DIM * sizeof(float));
            auto mix_ref = iearc::UsmBuffer::allocate(ctx, H * sizeof(float));

            iearc::kernels::gemv_q8_arc_f32(q, xn.as<float>(), tv_dn, lo_inj.as<float>(), LR + HC, HC_DIM);
            iearc::kernels::hc_split_scale_silu_f32(q, lo_inj.as<float>(), lo_ref.as<float>(), inj_ref.as<float>(), 1, LR, HC);
            iearc::kernels::gemv_q8_arc_f32(q, lo_ref.as<float>(), tv_up, gate_ref.as<float>(), HC_DIM, LR);
            iearc::kernels::hc_pre_gate_mean_f32(q, xn.as<float>(), gate_ref.as<float>(), mix_ref.as<float>(), 1, HC, H);

            auto lo_fused = iearc::UsmBuffer::allocate(ctx, LR * sizeof(float));
            auto inj_fused = iearc::UsmBuffer::allocate(ctx, HC * sizeof(float));
            auto mix_fused = iearc::UsmBuffer::allocate(ctx, H * sizeof(float));

            iearc::kernels::hc_down_split_silu_m1_f32(
                q, xn.as<float>(), tv_dn, lo_fused.as<float>(), inj_fused.as<float>(), LR, HC, HC_DIM);
            iearc::kernels::hc_up_pre_gate_mean_m1_f32(
                q, lo_fused.as<float>(), tv_up, xn.as<float>(), mix_fused.as<float>(), HC, H, LR);
            q.wait_and_throw();

            const float e_lo = max_abs_diff(lo_fused.as<float>(), lo_ref.as<float>(), LR);
            const float e_inj = max_abs_diff(inj_fused.as<float>(), inj_ref.as<float>(), HC);
            const float e_mix = max_abs_diff(mix_fused.as<float>(), mix_ref.as<float>(), H);
            std::cout << "[TEST] Fused mHC M=1 | lo_err=" << e_lo << " inj_err=" << e_inj << " mix_err=" << e_mix << "\n";
            REQUIRE(e_lo < 1e-4f && e_inj < 1e-4f && e_mix < 1e-4f, "Fused mHC M=1 mismatch");
        }

        std::cout << "\nALL QWEN4 (qwen4exp) KERNEL TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
}
