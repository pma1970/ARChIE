#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "vision/qwen_vision.hpp"
#include "vision/vision_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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

float max_diff(const float* a, const float* b, std::size_t n) {
    float m = 0.0f;
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

}  // namespace

int main() {
    try {
        iearc::DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        auto& q = ctx.queue();

        // 1. LayerNorm vs CPU FP32
        {
            constexpr std::size_t M = 8, D = 1152;
            constexpr float eps = 1e-6f;
            auto x = iearc::UsmBuffer::allocate(ctx, M * D * sizeof(float));
            auto w = iearc::UsmBuffer::allocate(ctx, D * sizeof(float));
            auto b = iearc::UsmBuffer::allocate(ctx, D * sizeof(float));
            auto y = iearc::UsmBuffer::allocate(ctx, M * D * sizeof(float));
            fill_det(x.as<float>(), M * D, 2.0f, 701);
            fill_det(w.as<float>(), D, 0.5f, 702);
            fill_det(b.as<float>(), D, 0.2f, 703);

            iearc::vision::layernorm_f32(q, x.as<float>(), w.as<float>(), b.as<float>(), y.as<float>(), M, D, eps);
            q.wait_and_throw();

            std::vector<float> ref(M * D);
            for (std::size_t m = 0; m < M; ++m) {
                double sum = 0.0;
                for (std::size_t d = 0; d < D; ++d) sum += x.as<float>()[m * D + d];
                const double mean = sum / D;
                double var = 0.0;
                for (std::size_t d = 0; d < D; ++d) {
                    const double df = x.as<float>()[m * D + d] - mean;
                    var += df * df;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(var / D) + eps);
                for (std::size_t d = 0; d < D; ++d) {
                    ref[m * D + d] = (x.as<float>()[m * D + d] - static_cast<float>(mean)) * inv * w.as<float>()[d] + b.as<float>()[d];
                }
            }
            const float err = max_diff(y.as<float>(), ref.data(), M * D);
            std::cout << "[TEST] vision::layernorm_f32 | max_abs=" << err << "\n";
            REQUIRE(err < 1e-5f, "LayerNorm error");
        }

        // 2. GELU + bias vs CPU FP32
        {
            constexpr std::size_t M = 4, D = 256;
            auto y = iearc::UsmBuffer::allocate(ctx, M * D * sizeof(float));
            auto b = iearc::UsmBuffer::allocate(ctx, D * sizeof(float));
            fill_det(y.as<float>(), M * D, 3.0f, 704);
            fill_det(b.as<float>(), D, 0.5f, 705);
            std::vector<float> ref(y.as<float>(), y.as<float>() + M * D);

            iearc::vision::add_bias_gelu_f32(q, y.as<float>(), b.as<float>(), M, D);
            q.wait_and_throw();

            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t d = 0; d < D; ++d) {
                    const float v = ref[m * D + d] + b.as<float>()[d];
                    ref[m * D + d] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                }
            }
            const float err = max_diff(y.as<float>(), ref.data(), M * D);
            std::cout << "[TEST] vision::add_bias_gelu_f32 | max_abs=" << err << "\n";
            REQUIRE(err < 1e-5f, "GELU error");
        }

        // 3. 2D Vision M-RoPE + Bidirectional Attention vs CPU FP32 (exact Qwen4 head_dim=72!)
        {
            constexpr std::size_t N = 16, H = 4, HD = 72, E = H * HD;
            auto qkv = iearc::UsmBuffer::allocate(ctx, N * 3 * E * sizeof(float));
            auto out = iearc::UsmBuffer::allocate(ctx, N * E * sizeof(float));
            auto py = iearc::UsmBuffer::allocate(ctx, N * sizeof(std::int32_t));
            auto px = iearc::UsmBuffer::allocate(ctx, N * sizeof(std::int32_t));
            fill_det(qkv.as<float>(), N * 3 * E, 0.8f, 706);
            for (std::size_t i = 0; i < N; ++i) {
                py.as<std::int32_t>()[i] = static_cast<std::int32_t>(i / 4);
                px.as<std::int32_t>()[i] = static_cast<std::int32_t>(i % 4);
            }
            std::vector<float> qkv_ref(qkv.as<float>(), qkv.as<float>() + N * 3 * E);

            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
            iearc::vision::vision_rope_2d_qkv_f32(q, qkv.as<float>(), py.as<std::int32_t>(), px.as<std::int32_t>(), N, H, HD, 10000.0f);
            iearc::vision::vision_attn_bidir_f32(q, qkv.as<float>(), out.as<float>(), N, H, HD, scale);
            q.wait_and_throw();

            // CPU reference RoPE + bidirectional attention
            const std::size_t half = HD / 2, quarter = HD / 4;
            for (std::size_t p = 0; p < N; ++p) {
                for (std::size_t h = 0; h < H; ++h) {
                    for (std::size_t i = 0; i < half; ++i) {
                        const bool is_x = (i >= quarter);
                        const std::size_t k = is_x ? (i - quarter) : i;
                        const float pos = static_cast<float>(is_x ? px.as<std::int32_t>()[p] : py.as<std::int32_t>()[p]);
                        const float th = pos * std::pow(10000.0f, -2.0f * static_cast<float>(k) / static_cast<float>(half));
                        const float c = std::cos(th), s = std::sin(th);
                        for (std::size_t qk = 0; qk < 2; ++qk) {
                            const std::size_t base = p * 3 * E + qk * E + h * HD;
                            const float x0 = qkv_ref[base + i], x1 = qkv_ref[base + i + half];
                            qkv_ref[base + i] = x0 * c - x1 * s;
                            qkv_ref[base + i + half] = x0 * s + x1 * c;
                        }
                    }
                }
            }
            std::vector<float> out_ref(N * E, 0.0f);
            for (std::size_t qp = 0; qp < N; ++qp) {
                for (std::size_t h = 0; h < H; ++h) {
                    std::vector<double> sc(N);
                    double mx = -1e30;
                    for (std::size_t kp = 0; kp < N; ++kp) {
                        double dot = 0.0;
                        for (std::size_t d = 0; d < HD; ++d) {
                            dot += qkv_ref[qp * 3 * E + h * HD + d] * qkv_ref[kp * 3 * E + E + h * HD + d];
                        }
                        sc[kp] = dot * scale;
                        mx = std::max(mx, sc[kp]);
                    }
                    double sp = 0.0;
                    for (std::size_t kp = 0; kp < N; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sp += sc[kp]; }
                    for (std::size_t d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (std::size_t kp = 0; kp < N; ++kp) {
                            acc += (sc[kp] / sp) * qkv_ref[kp * 3 * E + 2 * E + h * HD + d];
                        }
                        out_ref[qp * E + h * HD + d] = static_cast<float>(acc);
                    }
                }
            }
            const float err_r = max_diff(qkv.as<float>(), qkv_ref.data(), N * 3 * E);
            const float err_a = max_diff(out.as<float>(), out_ref.data(), N * E);
            std::cout << "[TEST] vision::rope2d+bidir_attn | rope=" << err_r << " attn=" << err_a << "\n";
            REQUIRE(err_r < 1e-5f && err_a < 1e-5f, "Vision RoPE/Attn error");
        }

        // 4. Base64 + Bilinear 2x2 pos_embd check
        {
            const auto dec = iearc::vision::decode_base64("SGVsbG8gQXJjIQ==");
            const std::string s(dec.begin(), dec.end());
            REQUIRE(s == "Hello Arc!", "base64 decode mismatch");

            std::vector<float> src_pos(4 * 4 * 2);
            for (std::size_t y = 0; y < 4; ++y)
                for (std::size_t x = 0; x < 4; ++x) {
                    src_pos[(y * 4 + x) * 2 + 0] = static_cast<float>(y);
                    src_pos[(y * 4 + x) * 2 + 1] = static_cast<float>(x);
                }
            std::vector<float> dst_pos(2 * 2 * 2);
            iearc::vision::interpolate_pos_embd_2x2(src_pos.data(), 4, 2, 2, 2, dst_pos.data());
            // ALIGN_CORNERS 4x4 -> 2x2 maps corners exactly to (0,0), (0,3), (3,0), (3,3)
            REQUIRE(std::fabs(dst_pos[0] - 0.0f) < 1e-5f && std::fabs(dst_pos[1] - 0.0f) < 1e-5f, "pos (0,0)");
            REQUIRE(std::fabs(dst_pos[2] - 0.0f) < 1e-5f && std::fabs(dst_pos[3] - 3.0f) < 1e-5f, "pos (0,3)");
            REQUIRE(std::fabs(dst_pos[4] - 3.0f) < 1e-5f && std::fabs(dst_pos[5] - 0.0f) < 1e-5f, "pos (3,0)");
            REQUIRE(std::fabs(dst_pos[6] - 3.0f) < 1e-5f && std::fabs(dst_pos[7] - 3.0f) < 1e-5f, "pos (3,3)");
            std::cout << "[TEST] vision::base64 + bilinear_pos_2x2 | PASS\n";
        }

        std::cout << "\nALL PHASE-7 VISION KERNEL TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
}
