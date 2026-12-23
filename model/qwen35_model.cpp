#include "model/qwen35_model.hpp"
#include "core/log.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/deltanet_sycl.hpp"
#include "kernels/gemm_q4_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"
#include "kernels/mamba2_sycl.hpp"
#include "kernels/mla_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "kernels/ops_sycl.hpp"
#include "kernels/qwen4_sycl.hpp"
#include "model/json_min.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <immintrin.h>
#endif

namespace iearc {

namespace {

// GPU token embedding lookup (supports Q4_ARC_G32, Q4_ARC_G128, F16, F32)
sycl::event embedding_lookup_f32(
    sycl::queue& q,
    const std::int32_t* token_ids,
    const TensorView& embd_w,
    float* out,
    std::size_t n_tokens,
    std::size_t hidden_size) {
    if (is_q4_dtype(embd_w.dtype)) {
        const std::uint8_t* qs = embd_w.q4_qs();
        const sycl::half* scales = embd_w.q4_scales();
        const std::uint32_t gs = dtype_group_size(embd_w.dtype);
        const std::size_t row_qs_bytes = hidden_size >> 1;
        const std::size_t row_scales = hidden_size / gs;
        const std::size_t n_sub32 = hidden_size >> 5;
        const std::size_t items_per_tok = n_sub32 * 16;
        constexpr std::size_t kWgSize = 256;
        const std::size_t wg_per_tok = (items_per_tok + kWgSize - 1) / kWgSize;

        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_tokens, wg_per_tok * kWgSize),
                    sycl::range<2>(1, kWgSize)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t t = item.get_global_id(0);
                    const std::size_t idx = item.get_global_id(1);
                    if (idx >= items_per_tok) return;

                    const std::size_t tok = static_cast<std::size_t>(token_ids[t]);
                    const std::size_t sb = idx >> 4;
                    const std::size_t lane = idx & 15u;
                    const std::size_t grp = (sb * 32) / gs;

                    const float sc = static_cast<float>(scales[tok * row_scales + grp]);
                    const std::uint8_t packed = qs[tok * row_qs_bytes + sb * 16 + lane];
                    const int q_lo = static_cast<int>(packed & 0x0Fu) - 8;
                    const int q_hi = static_cast<int>((packed >> 4) & 0x0Fu) - 8;

                    float* dst = out + t * hidden_size;
                    dst[sb * 32 + lane] = static_cast<float>(q_lo) * sc;
                    dst[sb * 32 + lane + 16] = static_cast<float>(q_hi) * sc;
                });
        });
    }

    constexpr std::size_t kWgSize = 256;
    const std::size_t wg_per_tok = (hidden_size + kWgSize - 1) / kWgSize;
    if (embd_w.dtype == DType::F16) {
        const sycl::half* w_ptr = embd_w.ptr<sycl::half>();
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(n_tokens, wg_per_tok * kWgSize),
                    sycl::range<2>(1, kWgSize)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t t = item.get_global_id(0);
                    const std::size_t d = item.get_global_id(1);
                    if (d >= hidden_size) return;
                    const std::size_t tok = static_cast<std::size_t>(token_ids[t]);
                    out[t * hidden_size + d] = static_cast<float>(w_ptr[tok * hidden_size + d]);
                });
        });
    }

    const float* w_ptr = embd_w.ptr<float>();
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(n_tokens, wg_per_tok * kWgSize),
                sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t t = item.get_global_id(0);
                const std::size_t d = item.get_global_id(1);
                if (d >= hidden_size) return;
                const std::size_t tok = static_cast<std::size_t>(token_ids[t]);
                out[t * hidden_size + d] = w_ptr[tok * hidden_size + d];
            });
    });
}

// Zero-VRAM CPU token embedding lookup directly from mmap-backed tensor -> host Shared buffer
void embedding_lookup_mmap_cpu(
    const std::int32_t* token_ids,
    const TensorView& embd_w,
    float* out_host,
    std::size_t n_tokens,
    std::size_t hidden_size) {
    if (is_q4_dtype(embd_w.dtype)) {
        const std::uint8_t* qs = embd_w.q4_qs();
        const sycl::half* scales = embd_w.q4_scales();
        const std::uint32_t gs = dtype_group_size(embd_w.dtype);
        const std::size_t row_qs_bytes = hidden_size >> 1;
        const std::size_t row_scales = hidden_size / gs;
        const std::size_t n_sub32 = hidden_size >> 5;
        for (std::size_t t = 0; t < n_tokens; ++t) {
            const std::size_t tok = static_cast<std::size_t>(token_ids[t]);
            const std::uint8_t* r_qs = qs + tok * row_qs_bytes;
            const sycl::half* r_sc = scales + tok * row_scales;
            float* dst = out_host + t * hidden_size;
            for (std::size_t sb = 0; sb < n_sub32; ++sb) {
                const float sc = static_cast<float>(r_sc[(sb * 32) / gs]);
                const std::uint8_t* p = r_qs + sb * 16;
                float* d0 = dst + sb * 32;
                float* d1 = d0 + 16;
                for (std::size_t lane = 0; lane < 16; ++lane) {
                    const std::uint8_t b = p[lane];
                    d0[lane] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
                    d1[lane] = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * sc;
                }
            }
        }
        return;
    }
    if (embd_w.dtype == DType::F16) {
        const sycl::half* w = embd_w.ptr<sycl::half>();
        for (std::size_t t = 0; t < n_tokens; ++t) {
            const std::size_t tok = static_cast<std::size_t>(token_ids[t]);
            const sycl::half* src = w + tok * hidden_size;
            float* dst = out_host + t * hidden_size;
            for (std::size_t d = 0; d < hidden_size; ++d) dst[d] = static_cast<float>(src[d]);
        }
        return;
    }
    const float* w = embd_w.ptr<float>();
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const std::size_t tok = static_cast<std::size_t>(token_ids[t]);
        std::memcpy(out_host + t * hidden_size, w + tok * hidden_size, hidden_size * sizeof(float));
    }
}

// Fast 64K FP16->FP32 LUT (initialized once, eliminates software fp16 decode overhead in CPU MoE)
const float* fp16_lut() noexcept {
    static float lut[65536];
    static bool init = false;
    if (!init) {
        for (std::uint32_t h = 0; h < 65536; ++h) {
            sycl::half sh = sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(h));
            lut[h] = static_cast<float>(sh);
        }
        init = true;
    }
    return lut;
}

inline bool env_flag_set(const char* name) noexcept {
#ifdef _WIN32
    char* val = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&val, &len, name) == 0 && val != nullptr) {
        const bool set = (val[0] != '\0' && val[0] != '0');
        std::free(val);
        return set;
    }
    return false;
#else
    const char* val = std::getenv(name);
    return val != nullptr && val[0] != '\0' && val[0] != '0';
#endif
}

inline void cpu_pause() noexcept {
#ifdef _WIN32
    _mm_pause();
#endif
}

#ifdef __AVX2__
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55));
    return _mm_cvtss_f32(sum);
}
#endif

// Explicit AVX2+FMA Q4_ARC dot product directly on zero-copy mmap pointers
template <std::uint32_t GroupSize>
inline float dot_q4_row_cpu(
    const std::uint8_t* __restrict qs_row,
    const std::uint16_t* __restrict sc_u16,
    const float* __restrict lut,
    const float* __restrict x,
    std::size_t K) noexcept {
    const std::size_t n_sb = K >> 5;
#ifdef __AVX2__
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 total_v = _mm256_setzero_ps();

    if constexpr (GroupSize == 128) {
        const std::size_t n_g128 = n_sb >> 2;
        for (std::size_t g = 0; g < n_g128; ++g) {
            const __m256 sc_v = _mm256_set1_ps(lut[sc_u16[g]]);
            __m256 grp_acc = _mm256_setzero_ps();
            for (std::size_t s = 0; s < 4; ++s) {
                const std::size_t sb = g * 4 + s;
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_row + sb * 16));
                const __m128i lo_u8 = _mm_and_si128(bytes, mask0f);
                const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

                const __m256 w_lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_u8), eight));
                const __m256 w_lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_u8, 8)), eight));
                const __m256 w_hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_u8), eight));
                const __m256 w_hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_u8, 8)), eight));

                const float* x0 = x + sb * 32;
                grp_acc = _mm256_fmadd_ps(w_lo0, _mm256_loadu_ps(x0), grp_acc);
                grp_acc = _mm256_fmadd_ps(w_lo1, _mm256_loadu_ps(x0 + 8), grp_acc);
                grp_acc = _mm256_fmadd_ps(w_hi0, _mm256_loadu_ps(x0 + 16), grp_acc);
                grp_acc = _mm256_fmadd_ps(w_hi1, _mm256_loadu_ps(x0 + 24), grp_acc);
            }
            total_v = _mm256_fmadd_ps(grp_acc, sc_v, total_v);
        }
        return hsum256_ps(total_v);
    } else {
        for (std::size_t sb = 0; sb < n_sb; ++sb) {
            const __m256 sc_v = _mm256_set1_ps(lut[sc_u16[sb]]);
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_row + sb * 16));
            const __m128i lo_u8 = _mm_and_si128(bytes, mask0f);
            const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);

            const __m256 w_lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_u8), eight));
            const __m256 w_lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_u8, 8)), eight));
            const __m256 w_hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_u8), eight));
            const __m256 w_hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_u8, 8)), eight));

            const float* x0 = x + sb * 32;
            __m256 acc = _mm256_mul_ps(w_lo0, _mm256_loadu_ps(x0));
            acc = _mm256_fmadd_ps(w_lo1, _mm256_loadu_ps(x0 + 8), acc);
            acc = _mm256_fmadd_ps(w_hi0, _mm256_loadu_ps(x0 + 16), acc);
            acc = _mm256_fmadd_ps(w_hi1, _mm256_loadu_ps(x0 + 24), acc);
            total_v = _mm256_fmadd_ps(acc, sc_v, total_v);
        }
        return hsum256_ps(total_v);
    }
#else
    float total = 0.0f;
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        const float sc = lut[sc_u16[(GroupSize == 32) ? sb : (sb >> 2)]];
        const std::uint8_t* p = qs_row + sb * 16;
        const float* x0 = x + sb * 32;
        const float* x1 = x0 + 16;
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t b = p[j];
            const float w0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
            const float w1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
            acc += w0 * x0[j] + w1 * x1[j];
        }
        total += acc * sc;
    }
    return total;
#endif
}

template <std::uint32_t GroupSize>
inline void dot_q4_gate_up_row_cpu(
    const std::uint8_t* __restrict qs_g,
    const std::uint16_t* __restrict sc_g_u16,
    const std::uint8_t* __restrict qs_u,
    const std::uint16_t* __restrict sc_u_u16,
    const float* __restrict lut,
    const float* __restrict x,
    std::size_t K,
    float& out_g,
    float& out_u) noexcept {
    const std::size_t n_sb = K >> 5;
#ifdef __AVX2__
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 tg_v = _mm256_setzero_ps();
    __m256 tu_v = _mm256_setzero_ps();

    if constexpr (GroupSize == 128) {
        const std::size_t n_g128 = n_sb >> 2;
        for (std::size_t g = 0; g < n_g128; ++g) {
            const __m256 sg_v = _mm256_set1_ps(lut[sc_g_u16[g]]);
            const __m256 su_v = _mm256_set1_ps(lut[sc_u_u16[g]]);
            __m256 ag = _mm256_setzero_ps();
            __m256 au = _mm256_setzero_ps();
            for (std::size_t s = 0; s < 4; ++s) {
                const std::size_t sb = g * 4 + s;
                const float* x0 = x + sb * 32;
                const __m256 xv0 = _mm256_loadu_ps(x0);
                const __m256 xv1 = _mm256_loadu_ps(x0 + 8);
                const __m256 xv2 = _mm256_loadu_ps(x0 + 16);
                const __m256 xv3 = _mm256_loadu_ps(x0 + 24);

                const __m128i bg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_g + sb * 16));
                const __m128i gl = _mm_and_si128(bg, mask0f);
                const __m128i gh = _mm_and_si128(_mm_srli_epi16(bg, 4), mask0f);
                ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(gl), eight)), xv0, ag);
                ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(gl, 8)), eight)), xv1, ag);
                ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(gh), eight)), xv2, ag);
                ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(gh, 8)), eight)), xv3, ag);

                const __m128i bu = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_u + sb * 16));
                const __m128i ul = _mm_and_si128(bu, mask0f);
                const __m128i uh = _mm_and_si128(_mm_srli_epi16(bu, 4), mask0f);
                au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(ul), eight)), xv0, au);
                au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(ul, 8)), eight)), xv1, au);
                au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(uh), eight)), xv2, au);
                au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(uh, 8)), eight)), xv3, au);
            }
            tg_v = _mm256_fmadd_ps(ag, sg_v, tg_v);
            tu_v = _mm256_fmadd_ps(au, su_v, tu_v);
        }
        out_g = hsum256_ps(tg_v);
        out_u = hsum256_ps(tu_v);
        return;
    } else {
        for (std::size_t sb = 0; sb < n_sb; ++sb) {
            const __m256 sg_v = _mm256_set1_ps(lut[sc_g_u16[sb]]);
            const __m256 su_v = _mm256_set1_ps(lut[sc_u_u16[sb]]);
            const float* x0 = x + sb * 32;
            const __m256 xv0 = _mm256_loadu_ps(x0);
            const __m256 xv1 = _mm256_loadu_ps(x0 + 8);
            const __m256 xv2 = _mm256_loadu_ps(x0 + 16);
            const __m256 xv3 = _mm256_loadu_ps(x0 + 24);

            const __m128i bg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_g + sb * 16));
            const __m128i gl = _mm_and_si128(bg, mask0f);
            const __m128i gh = _mm_and_si128(_mm_srli_epi16(bg, 4), mask0f);
            __m256 ag = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(gl), eight)), xv0);
            ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(gl, 8)), eight)), xv1, ag);
            ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(gh), eight)), xv2, ag);
            ag = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(gh, 8)), eight)), xv3, ag);

            const __m128i bu = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_u + sb * 16));
            const __m128i ul = _mm_and_si128(bu, mask0f);
            const __m128i uh = _mm_and_si128(_mm_srli_epi16(bu, 4), mask0f);
            __m256 au = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(ul), eight)), xv0);
            au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(ul, 8)), eight)), xv1, au);
            au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(uh), eight)), xv2, au);
            au = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(uh, 8)), eight)), xv3, au);

            tg_v = _mm256_fmadd_ps(ag, sg_v, tg_v);
            tu_v = _mm256_fmadd_ps(au, su_v, tu_v);
        }
        out_g = hsum256_ps(tg_v);
        out_u = hsum256_ps(tu_v);
        return;
    }
#else
    float tg = 0.0f;
    float tu = 0.0f;
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        const std::size_t sc_idx = (GroupSize == 32) ? sb : (sb >> 2);
        const float sg = lut[sc_g_u16[sc_idx]];
        const float su = lut[sc_u_u16[sc_idx]];
        const std::uint8_t* pg = qs_g + sb * 16;
        const std::uint8_t* pu = qs_u + sb * 16;
        const float* x0 = x + sb * 32;
        const float* x1 = x0 + 16;
        float ag = 0.0f;
        float au = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float xv0 = x0[j];
            const float xv1 = x1[j];
            const std::uint8_t bg = pg[j];
            const std::uint8_t bu = pu[j];
            ag += static_cast<float>(static_cast<int>(bg & 0x0Fu) - 8) * xv0
                + static_cast<float>(static_cast<int>((bg >> 4) & 0x0Fu) - 8) * xv1;
            au += static_cast<float>(static_cast<int>(bu & 0x0Fu) - 8) * xv0
                + static_cast<float>(static_cast<int>((bu >> 4) & 0x0Fu) - 8) * xv1;
        }
        tg += ag * sg;
        tu += au * su;
    }
    out_g = tg;
    out_u = tu;
#endif
}

// Unified linear dispatch (Q4_ARC or FP16 verification fallback)
sycl::event linear_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr) {
    if (is_q4_dtype(W.dtype)) {
        return kernels::gemm_q4_arc_f32(q, X, W, Y, M, N, K, residual);
    }
    if (is_q8_dtype(W.dtype)) {
        return kernels::gemm_q8_arc_f32(q, X, W, Y, M, N, K, residual);
    }
    if (W.dtype == DType::F16) {
        return kernels::gemm_fp16_f32(q, X, W.ptr<sycl::half>(), Y, M, N, K, residual);
    }
    if (W.dtype == DType::F32) {
        return kernels::gemm_f32(q, X, W.ptr<float>(), Y, M, N, K, residual);
    }
    throw std::runtime_error("Unsupported weight dtype for linear projection: " + W.name);
}

}  // namespace

// Persistent low-latency CPU thread pool for zero-copy mmap MoE spillover layers.
struct Qwen35Model::CpuMoEPool {
    explicit CpuMoEPool(std::size_t n_threads)
        : n_threads_(std::max<std::size_t>(1, n_threads)) {
        workers_.reserve(n_threads_ - 1);
        for (std::size_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~CpuMoEPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    template <typename Fn>
    void parallel_for(std::size_t n_tasks, Fn&& fn) {
        if (n_tasks <= 1 || n_threads_ <= 1) {
            for (std::size_t i = 0; i < n_tasks; ++i) fn(i);
            return;
        }
        // Dynamic atomic work-stealing eliminates P-core vs E-core/LP-E tail stragglers on Intel Core Ultra!
        next_task_.store(0, std::memory_order_relaxed);
        task_fn_ = [&]() {
            while (true) {
                const std::size_t i = next_task_.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_tasks) break;
                fn(i);
            }
        };
        done_count_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        task_fn_();
        int spins = 0;
        while (done_count_.load(std::memory_order_acquire) < n_threads_ - 1) {
            if (++spins < 2000) cpu_pause();
            else std::this_thread::yield();
        }
    }

    std::size_t num_threads() const noexcept { return n_threads_; }

private:
    void worker_loop(std::size_t) {
        std::uint64_t seen = 0;
        while (true) {
            int spins = 0;
            std::uint64_t cur = epoch_.load(std::memory_order_acquire);
            while (cur == seen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 2000) cpu_pause();
                else std::this_thread::yield();
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = cur;
            task_fn_();
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    std::size_t n_threads_;
    std::vector<std::thread> workers_;
    std::atomic<std::uint64_t> epoch_{0};
    std::atomic<std::size_t> next_task_{0};
    std::atomic<std::size_t> done_count_{0};
    std::atomic<bool> stop_{false};
    std::function<void()> task_fn_;
};

Qwen35Model::~Qwen35Model() = default;

Qwen35Config Qwen35Model::parse_config(const Q4ArcFile& file) {
    const json::Value meta = json::parse(file.metadata_json());
    Qwen35Config c;

    if (const auto* v = meta.find("general.architecture"); v && v->is_string())
        c.architecture = v->as_string();
    if (const auto* v = meta.find("general.name"); v && v->is_string())
        c.model_name = v->as_string();

    const std::string pfx = c.architecture.empty() ? "qwen35" : c.architecture;
    auto get_u = [&](const std::string& suffix, std::size_t def) -> std::size_t {
        if (const auto* v = meta.find(pfx + "." + suffix); v && v->is_number())
            return static_cast<std::size_t>(v->as_int());
        return def;
    };
    auto get_f = [&](const std::string& suffix, float def) -> float {
        if (const auto* v = meta.find(pfx + "." + suffix); v && v->is_number())
            return static_cast<float>(v->as_double());
        return def;
    };

    c.n_layers = get_u("block_count", 32);
    const std::size_t nextn_layers = get_u("nextn_predict_layers", 0);
    if (nextn_layers > 0 && c.n_layers > nextn_layers) {
        const std::size_t trunk = c.n_layers - nextn_layers;
        if (!file.has_tensor("blk." + std::to_string(trunk) + ".attn_q.weight") &&
            !file.has_tensor("blk." + std::to_string(trunk) + ".hc_attn_norm.weight")) {
            c.n_layers = trunk;
        }
    }
    if (const auto* v = meta.find("q4arc.truncated_layers"); v && v->is_number()) {
        c.n_layers = static_cast<std::size_t>(v->as_int());
    }
    c.hidden_size = get_u("embedding_length", 4096);
    c.intermediate_size = get_u("feed_forward_length", 12288);
    c.context_length = get_u("context_length", 262144);
    c.n_q_heads = get_u("attention.head_count", 16);
    c.n_kv_heads = get_u("attention.head_count_kv", 4);
    c.attn_head_dim = get_u("attention.key_length", 256);
    c.rope_dim = get_u("rope.dimension_count", (c.is_qwen3_moe() || c.is_gpt_oss()) ? c.attn_head_dim : 64);
    c.rope_freq_base = get_f("rope.freq_base", 10000000.0f);
    c.rms_eps = get_f("attention.layer_norm_rms_epsilon", 1e-6f);
    c.full_attention_interval = (c.is_qwen3_moe() || c.is_gpt_oss() || c.is_deepseek2()) ? 1 : get_u("full_attention_interval", 4);

    if (c.is_gemma4() || c.is_qwen3_moe() || c.is_gpt_oss() || c.is_deepseek2()) {
        c.ssm_conv_kernel = 0;
        c.ssm_state_size = 0;
        c.ssm_group_count = 0;
        c.ssm_time_step_rank = 0;
        c.ssm_inner_size = 0;
    }
    if (c.is_deepseek2()) {
        c.q_lora_rank = get_u("attention.q_lora_rank", 768);
        c.kv_lora_rank = get_u("attention.kv_lora_rank", 512);
        c.attn_head_dim_mla_k = get_u("attention.key_length_mla", 256);
        c.attn_head_dim_mla_v = get_u("attention.value_length_mla", 256);
        c.leading_dense_layers = get_u("leading_dense_block_count", 1);
        c.expert_gating_func = get_u("expert_gating_func", 2);
        c.expert_weights_scale = get_f("expert_weights_scale", 1.0f);
        c.shared_expert_count = get_u("expert_shared_count", 1);
        if (const auto* ewn = meta.find(pfx + ".expert_weights_norm"); ewn && ewn->is_bool()) {
            c.expert_weights_norm = ewn->as_bool();
        }
    } else if (c.is_gpt_oss()) {
        c.sliding_window = get_u("attention.sliding_window", 128);
        c.attn_head_dim_swa = c.attn_head_dim;
        c.n_kv_heads_swa = c.n_kv_heads;
        c.rope_dim_swa = c.rope_dim;
        c.rope_freq_base_swa = c.rope_freq_base;
        // OpenAI GPT-OSS alternating SWA pattern 2 (dense_first=false -> even layers SWA, odd layers Global)
        c.is_swa_layer.assign(c.n_layers, 0);
        for (std::size_t i = 0; i < c.n_layers; ++i) {
            c.is_swa_layer[i] = ((i % 2) == 0) ? 1u : 0u;
        }
        if (const auto* st = meta.find(pfx + ".rope.scaling.type"); st && st->is_string() && st->as_string() == "yarn") {
            c.yarn_factor = get_f("rope.scaling.factor", 1.0f);
            c.yarn_orig_ctx = get_u("rope.scaling.original_context_length", 4096);
            c.yarn_beta_fast = get_f("rope.scaling.yarn_beta_fast", 32.0f);
            c.yarn_beta_slow = get_f("rope.scaling.yarn_beta_slow", 1.0f);
            if (c.yarn_factor > 1.0f) {
                c.yarn_mscale = 1.0f + 0.1f * std::log(c.yarn_factor);
            }
        }
    } else if (c.is_gemma4()) {

        c.attn_head_dim_swa = get_u("attention.key_length_swa", 256);
        c.rope_dim_swa = get_u("rope.dimension_count_swa", c.attn_head_dim_swa);
        c.rope_freq_base_swa = get_f("rope.freq_base_swa", 10000.0f);
        c.sliding_window = get_u("attention.sliding_window", 1024);
        c.final_logit_softcapping = get_f("final_logit_softcapping", 30.0f);

        c.is_swa_layer.assign(c.n_layers, 0);
        if (const auto* pat = meta.find(pfx + ".attention.sliding_window_pattern"); pat && pat->is_array()) {
            const auto& arr = pat->as_array();
            for (std::size_t i = 0; i < std::min(c.n_layers, arr.size()); ++i) {
                c.is_swa_layer[i] = arr[i].as_bool(false) ? 1u : 0u;
            }
        }

        // gemma4.attention.head_count_kv is an array [8,8,8,8,8,2,...] (SWA vs Global)
        if (const auto* hkv = meta.find(pfx + ".attention.head_count_kv"); hkv && hkv->is_array()) {
            const auto& arr = hkv->as_array();
            bool got_swa = false, got_global = false;
            for (std::size_t i = 0; i < std::min(c.n_layers, arr.size()); ++i) {
                const auto v = static_cast<std::size_t>(arr[i].as_int());
                if (c.is_swa_layer[i]) {
                    if (!got_swa) {
                        c.n_kv_heads_swa = v;
                        got_swa = true;
                    }
                } else {
                    if (!got_global) {
                        c.n_kv_heads = v;
                        got_global = true;
                    }
                }
            }
            if (!got_swa) c.n_kv_heads_swa = c.n_kv_heads;
        } else {
            c.n_kv_heads_swa = c.n_kv_heads;
        }
    } else if (c.is_nemotron_h()) {
        c.ssm_conv_kernel = get_u("ssm.conv_kernel", 4);
        c.ssm_state_size = get_u("ssm.state_size", 128);
        c.ssm_group_count = get_u("ssm.group_count", 8);
        c.ssm_time_step_rank = get_u("ssm.time_step_rank", 64);
        c.ssm_inner_size = get_u("ssm.inner_size", 4096);
        c.expert_gating_func = 2;  // SIGMOID
        c.expert_weights_scale = get_f("expert_weights_scale", 2.5f);
        c.shared_expert_count = get_u("expert_shared_count", 1);
        if (const auto* ewn = meta.find(pfx + ".expert_weights_norm"); ewn && ewn->is_bool()) {
            c.expert_weights_norm = ewn->as_bool();
        }

        // Per-layer hybrid schedule from head_count_kv[] & feed_forward_length[]:
        //   head_count_kv[l] > 0  -> 1 (NoPE GQA Attention)
        //   feed_forward_length[l] > 0 -> 0 (MoE / MLP)
        //   both 0 -> 2 (Mamba-2 SSM)
        c.nemotron_layer_kind.assign(c.n_layers, 0);
        const auto* hkv = meta.find(pfx + ".attention.head_count_kv");
        const auto* ffl = meta.find(pfx + ".feed_forward_length");
        std::size_t first_kv = 0;
        std::size_t first_ff = 0;
        for (std::size_t l = 0; l < c.n_layers; ++l) {
            std::size_t kv_l = 0;
            if (hkv && hkv->is_array() && l < hkv->as_array().size()) {
                kv_l = static_cast<std::size_t>(hkv->as_array()[l].as_int());
            }
            std::size_t ff_l = 0;
            if (ffl && ffl->is_array() && l < ffl->as_array().size()) {
                ff_l = static_cast<std::size_t>(ffl->as_array()[l].as_int());
            }
            if (kv_l > 0) {
                c.nemotron_layer_kind[l] = 1;
                if (first_kv == 0) first_kv = kv_l;
            } else if (ff_l > 0) {
                c.nemotron_layer_kind[l] = 0;
                if (first_ff == 0) first_ff = ff_l;
            } else {
                c.nemotron_layer_kind[l] = 2;
            }
        }
        if (first_kv > 0) c.n_kv_heads = first_kv;
        if (first_ff > 0) c.intermediate_size = first_ff;
    } else if (!c.is_qwen3_moe()) {
        c.ssm_conv_kernel = get_u("ssm.conv_kernel", 4);
        c.ssm_state_size = get_u("ssm.state_size", 128);
        c.ssm_group_count = get_u("ssm.group_count", 16);
        c.ssm_time_step_rank = get_u("ssm.time_step_rank", 32);
        c.ssm_inner_size = get_u("ssm.inner_size", 4096);
    }

    c.expert_count = get_u("expert_count", 0);
    c.expert_used_count = get_u("expert_used_count", 0);
    c.expert_ffn_size = get_u("expert_feed_forward_length", 0);
    c.shared_expert_ffn_size = get_u("expert_shared_feed_forward_length", 0);

    // Qwen4 (qwen4exp) Hyper-Connections (mHC) + Per-Layer Embeddings (PLE)
    c.hc_mult = get_u("hyper_connection.count", 0);
    c.hc_low_rank = get_u("hyper_connection.low_rank", 0);
    if (const auto* pl = meta.find(pfx + ".ple.layers"); pl && pl->is_array() && !pl->as_array().empty()) {
        c.has_ple = true;
        c.ple.ple_layer = static_cast<std::size_t>(pl->as_array()[0].as_int());
        c.ple.ngram_size = get_u("ple.ngram_size", 3);
        c.ple.heads_per_ngram = get_u("ple.heads_per_ngram", 8);
        c.ple.n_heads = (c.ple.ngram_size - 1) * c.ple.heads_per_ngram;
        c.ple.head_dim = get_u("embedding_length_per_layer_input", 128);
        c.ple.conv_kernel = get_u("ple.conv_kernel", 4);
        c.ple.eos_token_id = static_cast<std::int32_t>(get_u("ple.eos_token_id", 248044));
        if (const auto* m = meta.find(pfx + ".ple.layer_multipliers"); m && m->is_array()) {
            for (const auto& elem : m->as_array()) {
                c.ple.layer_multipliers.push_back(static_cast<std::uint64_t>(elem.as_int()));
            }
        }
        if (const auto* o = meta.find(pfx + ".ple.head_offsets"); o && o->is_array()) {
            for (const auto& elem : o->as_array()) {
                c.ple.head_offsets.push_back(static_cast<std::uint32_t>(elem.as_int()));
            }
        }
        if (const auto* vs = meta.find(pfx + ".ple.head_vocab_sizes"); vs && vs->is_array()) {
            for (const auto& elem : vs->as_array()) {
                c.ple.head_vocab_sizes.push_back(static_cast<std::uint32_t>(elem.as_int()));
            }
        }
    }

    // Qwen4 QSA Sparse Attention Indexer config (e.g. top_k=2048, kpool=4, 4 heads x 128)
    c.qsa_idx_heads = get_u("attention.indexer.head_count", 0);
    c.qsa_idx_dim = get_u("attention.indexer.key_length", 0);
    c.qsa_top_k = get_u("attention.indexer.top_k", 0);
    if (const auto* cr = meta.find(pfx + ".attention.compress_ratios"); cr && cr->is_array()) {
        for (const auto& elem : cr->as_array()) {
            const auto v = static_cast<std::size_t>(elem.as_int());
            if (v > 0) {
                c.qsa_kpool = v;
                break;
            }
        }
    }

    const auto& embd = file.mmap_tensor("token_embd.weight");
    c.vocab_size = static_cast<std::size_t>(embd.shape[0]);

    return c;
}

void Qwen35Model::load_tensor(
    const Q4ArcFile& file,
    const std::string& name,
    TensorView& dst,
    AllocKind preferred_kind,
    MemoryTracker* tracker,
    bool is_moe_expert_tensor) {
    UsmBuffer buf = file.materialize_tensor(name, ctx_, dst, preferred_kind, tracker);
    weight_bytes_ += dst.byte_size;
    device_weight_bytes_ += dst.byte_size;

    if (is_moe_expert_tensor && cfg_.expert_count > 0) {
        active_weight_bytes_ +=
            (static_cast<std::uint64_t>(dst.byte_size) * cfg_.expert_used_count) / cfg_.expert_count;
    } else if (name != "token_embd.weight") {
        active_weight_bytes_ += dst.byte_size;
    }
    weight_buffers_.push_back(std::move(buf));
}

Qwen35Model::Qwen35Model(
    DeviceContext& ctx,
    const Q4ArcFile& file,
    std::size_t max_prefill_chunk,
    AllocKind weight_alloc_kind,
    MemoryTracker* tracker,
    const std::string& ple_gguf_path,
    std::uint64_t device_headroom_bytes)
    : ctx_(ctx),
      cfg_(parse_config(file)),
      max_prefill_chunk_(max_prefill_chunk) {
    ScopedTimer timer("load_qwen35_model");

    // Reserve configurable headroom inside WDDM GPU residency cap (16.39 GiB on 32 GB Arc B390)
    // for KV cache, SSM states, Prefix Cache, Speculative checkpoints, Vision & WDDM OS.
    if (device_headroom_bytes > 0 && ctx_.info().global_mem_size > device_headroom_bytes) {
        device_weight_budget_ = ctx_.info().global_mem_size - device_headroom_bytes;
    }

    if (cfg_.has_ple && !ple_gguf_path.empty()) {
        ple_sidecar_ = PleSidecarTable::open_gguf(ple_gguf_path);
    } else if (cfg_.has_ple) {
        log_msg(LogLevel::Warn, "ple",
                "Model has PLE enabled but no --ple-gguf sidecar was provided; PLE injection disabled.");
    }

    weight_buffers_.reserve(file.tensor_count());
    if (file.has_tensor("output.weight")) {
        // Untied token_embd is only indexed by M tokens -> keep zero-copy mmap (saves 262-520 MiB WDDM VRAM!)
        token_embd_ = file.mmap_tensor("token_embd.weight");
        token_embd_mmap_ = true;
        weight_bytes_ += token_embd_.byte_size;
        mmap_weight_bytes_ += token_embd_.byte_size;
        load_tensor(file, "output.weight", output_w_, weight_alloc_kind, tracker);
    } else {
        load_tensor(file, "token_embd.weight", token_embd_, weight_alloc_kind, tracker);
        output_w_ = token_embd_;  // tied embeddings fallback
        active_weight_bytes_ += output_w_.byte_size;
    }
    if (cfg_.is_qwen4()) {
        load_tensor(file, "output_hc_norm.weight", output_hc_norm_, weight_alloc_kind, tracker);
        load_tensor(file, "output_hc_down.weight", output_hc_down_, weight_alloc_kind, tracker);
        load_tensor(file, "output_hc_up.weight", output_hc_up_, weight_alloc_kind, tracker);
    } else {
        load_tensor(file, "output_norm.weight", output_norm_, weight_alloc_kind, tracker);
    }
    if (cfg_.is_gemma4() && file.has_tensor("rope_freqs.weight")) {
        load_tensor(file, "rope_freqs.weight", rope_freqs_, weight_alloc_kind, tracker);
    }
    if (cfg_.is_gpt_oss() && cfg_.yarn_factor > 1.0f && cfg_.yarn_orig_ctx > 0) {
        constexpr float kPi = 3.14159265358979323846f;
        const std::size_t half_rope = cfg_.rope_dim / 2;
        const float n_dims = static_cast<float>(cfg_.rope_dim);
        const float orig_ctx = static_cast<float>(cfg_.yarn_orig_ctx);
        const float log_base = std::log(cfg_.rope_freq_base);
        auto corr_dim = [&](float n_rot) {
            return n_dims * std::log(orig_ctx / (n_rot * 2.0f * kPi)) / (2.0f * log_base);
        };
        const float low = std::max(0.0f, std::floor(corr_dim(cfg_.yarn_beta_fast)));
        const float high = std::min(n_dims - 1.0f, std::ceil(corr_dim(cfg_.yarn_beta_slow)));
        const float freq_scale = 1.0f / cfg_.yarn_factor;
        std::vector<float> host_inv_freqs(half_rope);
        for (std::size_t i = 0; i < half_rope; ++i) {
            const float extrap = std::pow(cfg_.rope_freq_base, -static_cast<float>(2 * i) / n_dims);
            const float interp = freq_scale * extrap;
            const float y = (static_cast<float>(i) - low) / std::max(0.001f, high - low);
            const float ramp_mix = 1.0f - std::clamp(y, 0.0f, 1.0f);
            host_inv_freqs[i] = interp * (1.0f - ramp_mix) + extrap * ramp_mix;
        }
        yarn_inv_freqs_buf_ = UsmBuffer::allocate(
            ctx_, half_rope * sizeof(float), AllocKind::Device, tracker, "yarn_inv_freqs");
        ctx_.queue().memcpy(yarn_inv_freqs_buf_.data(), host_inv_freqs.data(), half_rope * sizeof(float));
    }

    layers_.resize(cfg_.n_layers);

    // Pass 1: Load ALL always-active weights first (Attention, DeltaNet, mHC, PLE, Routers, Shared Experts)
    // so they are guaranteed to reside in fast USM Device memory!
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        LayerWeights& lw = layers_[l];
        lw.is_full_attn = cfg_.is_full_attention_layer(l);
        const std::string p = "blk." + std::to_string(l) + ".";

        if (cfg_.is_nemotron_h()) {
            load_tensor(file, p + "attn_norm.weight", lw.attn_norm, weight_alloc_kind, tracker);
            const std::uint8_t kind = (l < cfg_.nemotron_layer_kind.size()) ? cfg_.nemotron_layer_kind[l] : 0;
            if (kind == 2) {
                // Mamba-2 SSM layer
                load_tensor(file, p + "ssm_in.weight", lw.ssm_in, weight_alloc_kind, tracker);
                load_tensor(file, p + "ssm_conv1d.weight", lw.ssm_conv1d, weight_alloc_kind, tracker);
                if (file.has_tensor(p + "ssm_conv1d.bias")) {
                    load_tensor(file, p + "ssm_conv1d.bias", lw.ssm_conv1d_b, weight_alloc_kind, tracker);
                }
                load_tensor(file, p + "ssm_dt.bias", lw.ssm_dt_bias, weight_alloc_kind, tracker);
                load_tensor(file, p + "ssm_a", lw.ssm_a, weight_alloc_kind, tracker);
                load_tensor(file, p + "ssm_d", lw.ssm_d, weight_alloc_kind, tracker);
                load_tensor(file, p + "ssm_norm.weight", lw.ssm_norm, weight_alloc_kind, tracker);
                load_tensor(file, p + "ssm_out.weight", lw.ssm_out, weight_alloc_kind, tracker);
            } else if (kind == 1) {
                // NoPE GQA Attention layer
                load_tensor(file, p + "attn_q.weight", lw.attn_q, weight_alloc_kind, tracker);
                load_tensor(file, p + "attn_k.weight", lw.attn_k, weight_alloc_kind, tracker);
                load_tensor(file, p + "attn_v.weight", lw.attn_v, weight_alloc_kind, tracker);
                load_tensor(file, p + "attn_output.weight", lw.attn_output, weight_alloc_kind, tracker);
            } else {
                // ReLU^2 MoE (or Dense MLP) layer
                if (file.has_tensor(p + "ffn_gate_inp.weight")) {
                    load_tensor(file, p + "ffn_gate_inp.weight", lw.ffn_gate_inp, weight_alloc_kind, tracker);
                    if (file.has_tensor(p + "exp_probs_b.bias")) {
                        load_tensor(file, p + "exp_probs_b.bias", lw.exp_probs_b, weight_alloc_kind, tracker);
                    }
                    if (file.has_tensor(p + "ffn_up_shexp.weight")) {
                        load_tensor(file, p + "ffn_up_shexp.weight", lw.ffn_up_shexp, weight_alloc_kind, tracker);
                        load_tensor(file, p + "ffn_down_shexp.weight", lw.ffn_down_shexp, weight_alloc_kind, tracker);
                    }
                } else {
                    load_tensor(file, p + "ffn_up.weight", lw.ffn_up, weight_alloc_kind, tracker);
                    load_tensor(file, p + "ffn_down.weight", lw.ffn_down, weight_alloc_kind, tracker);
                }
            }
            continue;
        }

        if (cfg_.is_deepseek2()) {
            load_tensor(file, p + "attn_norm.weight", lw.attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_norm.weight", lw.post_attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q_a.weight", lw.attn_q_a, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q_a_norm.weight", lw.attn_q_a_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q_b.weight", lw.attn_q_b, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_kv_a_mqa.weight", lw.attn_kv_a_mqa, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_kv_a_norm.weight", lw.attn_kv_a_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k_b.weight", lw.attn_k_b, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_v_b.weight", lw.attn_v_b, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_output.weight", lw.attn_output, weight_alloc_kind, tracker);

            if (!cfg_.layer_is_moe(l)) {
                load_tensor(file, p + "ffn_gate.weight", lw.ffn_gate, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_up.weight", lw.ffn_up, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_down.weight", lw.ffn_down, weight_alloc_kind, tracker);
            } else {
                load_tensor(file, p + "ffn_gate_inp.weight", lw.ffn_gate_inp, weight_alloc_kind, tracker);
                if (file.has_tensor(p + "exp_probs_b.bias")) {
                    load_tensor(file, p + "exp_probs_b.bias", lw.exp_probs_b, weight_alloc_kind, tracker);
                }
                if (file.has_tensor(p + "ffn_gate_shexp.weight")) {
                    load_tensor(file, p + "ffn_gate_shexp.weight", lw.ffn_gate_shexp, weight_alloc_kind, tracker);
                    load_tensor(file, p + "ffn_up_shexp.weight", lw.ffn_up_shexp, weight_alloc_kind, tracker);
                    load_tensor(file, p + "ffn_down_shexp.weight", lw.ffn_down_shexp, weight_alloc_kind, tracker);
                }
            }
            continue;
        }

        if (cfg_.is_gpt_oss()) {
            lw.is_swa = cfg_.layer_is_swa(l);
            load_tensor(file, p + "attn_norm.weight", lw.attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "post_attention_norm.weight", lw.post_attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q.weight", lw.attn_q, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q.bias", lw.attn_q_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k.weight", lw.attn_k, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k.bias", lw.attn_k_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_v.weight", lw.attn_v, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_v.bias", lw.attn_v_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_output.weight", lw.attn_output, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_output.bias", lw.attn_output_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_sinks.weight", lw.attn_sinks, weight_alloc_kind, tracker);

            load_tensor(file, p + "ffn_gate_inp.weight", lw.ffn_gate_inp, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_gate_inp.bias", lw.ffn_gate_inp_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_gate_exps.bias", lw.ffn_gate_exps_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_up_exps.bias", lw.ffn_up_exps_bias, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_down_exps.bias", lw.ffn_down_exps_bias, weight_alloc_kind, tracker);
            continue;
        }

        if (cfg_.is_gemma4()) {
            lw.is_swa = cfg_.layer_is_swa(l);
            load_tensor(file, p + "attn_norm.weight", lw.attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "post_attention_norm.weight", lw.post_attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q.weight", lw.attn_q, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k.weight", lw.attn_k, weight_alloc_kind, tracker);
            lw.has_attn_v = file.has_tensor(p + "attn_v.weight");
            if (lw.has_attn_v) {
                load_tensor(file, p + "attn_v.weight", lw.attn_v, weight_alloc_kind, tracker);
            }
            load_tensor(file, p + "attn_q_norm.weight", lw.attn_q_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k_norm.weight", lw.attn_k_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_output.weight", lw.attn_output, weight_alloc_kind, tracker);

            load_tensor(file, p + "ffn_norm.weight", lw.ffn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_gate.weight", lw.ffn_gate, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_up.weight", lw.ffn_up, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_down.weight", lw.ffn_down, weight_alloc_kind, tracker);
            load_tensor(file, p + "post_ffw_norm.weight", lw.post_ffw_norm, weight_alloc_kind, tracker);

            if (cfg_.is_moe()) {
                load_tensor(file, p + "pre_ffw_norm_2.weight", lw.pre_ffw_norm_2, weight_alloc_kind, tracker);
                load_tensor(file, p + "post_ffw_norm_1.weight", lw.post_ffw_norm_1, weight_alloc_kind, tracker);
                load_tensor(file, p + "post_ffw_norm_2.weight", lw.post_ffw_norm_2, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_gate_inp.weight", lw.ffn_gate_inp, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_gate_inp.scale", lw.ffn_gate_inp_scale, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_down_exps.scale", lw.ffn_down_exps_scale, weight_alloc_kind, tracker);
            }
            if (file.has_tensor(p + "layer_output_scale.weight")) {
                load_tensor(file, p + "layer_output_scale.weight", lw.layer_output_scale, weight_alloc_kind, tracker);
            }
            continue;
        }

        if (cfg_.is_qwen4()) {
            load_tensor(file, p + "hc_attn_norm.weight", lw.hc_attn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "hc_attn_down_inject.weight", lw.hc_attn_down_inject, weight_alloc_kind, tracker);
            load_tensor(file, p + "hc_attn_up.weight", lw.hc_attn_up, weight_alloc_kind, tracker);
            load_tensor(file, p + "hc_ffn_norm.weight", lw.hc_ffn_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "hc_ffn_down_inject.weight", lw.hc_ffn_down_inject, weight_alloc_kind, tracker);
            load_tensor(file, p + "hc_ffn_up.weight", lw.hc_ffn_up, weight_alloc_kind, tracker);

            if (cfg_.has_ple && l == cfg_.ple.ple_layer && file.has_tensor(p + "ple_key.weight")) {
                lw.has_ple = true;
                load_tensor(file, p + "ple_key.weight", lw.ple_key, weight_alloc_kind, tracker);
                load_tensor(file, p + "ple_value.weight", lw.ple_value, weight_alloc_kind, tracker);
                load_tensor(file, p + "ple_norm_key.weight", lw.ple_norm_key, weight_alloc_kind, tracker);
                load_tensor(file, p + "ple_norm_query.weight", lw.ple_norm_query, weight_alloc_kind, tracker);
                load_tensor(file, p + "ple_norm_conv.weight", lw.ple_norm_conv, weight_alloc_kind, tracker);
                load_tensor(file, p + "ple_conv1d.weight", lw.ple_conv1d, weight_alloc_kind, tracker);
            }
        } else {
            load_tensor(file, p + "attn_norm.weight", lw.attn_norm, weight_alloc_kind, tracker);
            if (file.has_tensor(p + "post_attention_norm.weight")) {
                load_tensor(file, p + "post_attention_norm.weight", lw.post_attn_norm, weight_alloc_kind, tracker);
            } else {
                load_tensor(file, p + "ffn_norm.weight", lw.post_attn_norm, weight_alloc_kind, tracker);
            }
        }

        if (lw.is_full_attn) {
            load_tensor(file, p + "attn_q.weight", lw.attn_q, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k.weight", lw.attn_k, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_v.weight", lw.attn_v, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_q_norm.weight", lw.attn_q_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_k_norm.weight", lw.attn_k_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "attn_output.weight", lw.attn_output, weight_alloc_kind, tracker);
            if (cfg_.has_qsa() && file.has_tensor(p + "indexer.q_proj.weight")) {
                load_tensor(file, p + "indexer.q_proj.weight", lw.indexer_q_proj, weight_alloc_kind, tracker);
                load_tensor(file, p + "indexer.k_proj.weight", lw.indexer_k_proj, weight_alloc_kind, tracker);
                load_tensor(file, p + "indexer.q_norm.weight", lw.indexer_q_norm, weight_alloc_kind, tracker);
                load_tensor(file, p + "indexer.k_norm.weight", lw.indexer_k_norm, weight_alloc_kind, tracker);
            }
        } else {
            if (file.has_tensor(p + "attn_qkv_gate.weight")) {
                load_tensor(file, p + "attn_qkv_gate.weight", lw.attn_qkv_gate, weight_alloc_kind, tracker);
            } else {
                load_tensor(file, p + "attn_qkv.weight", lw.attn_qkv, weight_alloc_kind, tracker);
                load_tensor(file, p + "attn_gate.weight", lw.attn_gate, weight_alloc_kind, tracker);
            }
            load_tensor(file, p + "ssm_conv1d.weight", lw.ssm_conv1d, weight_alloc_kind, tracker);
            load_tensor(file, p + "ssm_a", lw.ssm_a, weight_alloc_kind, tracker);
            load_tensor(file, p + "ssm_dt.bias", lw.ssm_dt_bias, weight_alloc_kind, tracker);
            if (file.has_tensor(p + "ssm_beta_alpha.weight")) {
                load_tensor(file, p + "ssm_beta_alpha.weight", lw.ssm_beta_alpha, weight_alloc_kind, tracker);
            } else {
                load_tensor(file, p + "ssm_alpha.weight", lw.ssm_alpha, weight_alloc_kind, tracker);
                load_tensor(file, p + "ssm_beta.weight", lw.ssm_beta, weight_alloc_kind, tracker);
            }
            load_tensor(file, p + "ssm_norm.weight", lw.ssm_norm, weight_alloc_kind, tracker);
            load_tensor(file, p + "ssm_out.weight", lw.ssm_out, weight_alloc_kind, tracker);
        }

        if (cfg_.is_moe()) {
            load_tensor(file, p + "ffn_gate_inp.weight", lw.ffn_gate_inp, weight_alloc_kind, tracker);
            if (cfg_.shared_expert_ffn_size > 0 && file.has_tensor(p + "ffn_gate_shexp.weight")) {
                load_tensor(file, p + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_gate_shexp.weight", lw.ffn_gate_shexp, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_up_shexp.weight", lw.ffn_up_shexp, weight_alloc_kind, tracker);
                load_tensor(file, p + "ffn_down_shexp.weight", lw.ffn_down_shexp, weight_alloc_kind, tracker);
            }
        } else {
            load_tensor(file, p + "ffn_gate.weight", lw.ffn_gate, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_up.weight", lw.ffn_up, weight_alloc_kind, tracker);
            load_tensor(file, p + "ffn_down.weight", lw.ffn_down, weight_alloc_kind, tracker);
        }
    }

    // Pass 2: Load large 3D MoE expert tensors into USM Device up to WDDM budget.
    // If all MoE layers fit in VRAM, 100% live statically in USM Device (zero overhead).
    // Otherwise, reserve a Strata-style Dynamic GPU Expert Cache (O(1) LRU USM Device pool)
    // so ALL remaining mmap-backed layers execute 100% on GPU (including XMX/DPAS prefill!).
    if (cfg_.is_moe()) {
        const bool has_gate_exps = !cfg_.is_nemotron_h();
        std::uint64_t total_all_moe_bytes = 0;
        DType common_moe_dtype = DType::F32;
        bool have_moe_dtype = false;
        bool homogeneous_q4_moe = true;
        for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
            if (!cfg_.layer_is_moe(l)) continue;
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto& mu = file.mmap_tensor(p + "ffn_up_exps.weight");
            const auto& md = file.mmap_tensor(p + "ffn_down_exps.weight");
            if (has_gate_exps) {
                const auto& mg = file.mmap_tensor(p + "ffn_gate_exps.weight");
                total_all_moe_bytes += mg.byte_size + mu.byte_size + md.byte_size;
                if (!is_q4_dtype(mg.dtype) || mg.dtype != mu.dtype || mg.dtype != md.dtype) {
                    homogeneous_q4_moe = false;
                } else if (!have_moe_dtype) {
                    common_moe_dtype = mg.dtype;
                    have_moe_dtype = true;
                } else if (mg.dtype != common_moe_dtype) {
                    homogeneous_q4_moe = false;
                }
            } else {
                total_all_moe_bytes += mu.byte_size + md.byte_size;
                if (!is_q4_dtype(mu.dtype) || mu.dtype != md.dtype) {
                    homogeneous_q4_moe = false;
                } else if (!have_moe_dtype) {
                    common_moe_dtype = mu.dtype;
                    have_moe_dtype = true;
                } else if (mu.dtype != common_moe_dtype) {
                    homogeneous_q4_moe = false;
                }
            }
        }

        bool no_cache_flag = false;
#ifdef _WIN32
        {
            char* ev = nullptr;
            std::size_t ev_len = 0;
            if (_dupenv_s(&ev, &ev_len, "IEARC_NO_EXPERT_CACHE") == 0 && ev != nullptr) {
                no_cache_flag = (ev[0] == '1');
                std::free(ev);
            }
        }
#else
        if (const char* ev = std::getenv("IEARC_NO_EXPERT_CACHE"); ev != nullptr && ev[0] == '1') {
            no_cache_flag = true;
        }
#endif
        const bool allow_gpu_cache =
            !no_cache_flag &&
            homogeneous_q4_moe &&
            weight_alloc_kind == AllocKind::Device;

        const bool will_spill =
            (device_weight_budget_ > 0 && device_weight_bytes_ + total_all_moe_bytes > device_weight_budget_);

        std::uint64_t static_moe_budget = device_weight_budget_;
        std::uint64_t per_exp_bytes = 0;
        if (will_spill && allow_gpu_cache) {
            per_exp_bytes = GpuExpertCache::expert_bytes_for(
                common_moe_dtype, cfg_.hidden_size, cfg_.expert_ffn_size, has_gate_exps);
            if (per_exp_bytes > 0) {
                const std::size_t min_slots = cfg_.expert_count;
                const std::size_t pref_slots = std::min<std::size_t>(
                    512, std::max<std::size_t>(cfg_.expert_count * 2, 256));
                const std::uint64_t staging_slack =
                    GpuExpertCache::kStagingSlots * per_exp_bytes + (192ULL * 1024ULL * 1024ULL);
                const std::uint64_t pref_bytes = pref_slots * per_exp_bytes + staging_slack;
                const std::uint64_t min_bytes = min_slots * per_exp_bytes + staging_slack;
                const std::uint64_t avail = (device_weight_budget_ > device_weight_bytes_)
                    ? (device_weight_budget_ - device_weight_bytes_) : 0ULL;
                if (avail >= pref_bytes * 2) {
                    static_moe_budget = device_weight_budget_ - pref_bytes;
                } else if (avail >= min_bytes * 2) {
                    static_moe_budget = device_weight_budget_ - min_bytes;
                }
            }
        }

        for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
            if (!cfg_.layer_is_moe(l)) continue;
            LayerWeights& lw = layers_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto& mu = file.mmap_tensor(p + "ffn_up_exps.weight");
            const auto& md = file.mmap_tensor(p + "ffn_down_exps.weight");
            const std::uint64_t g_bytes = has_gate_exps ? file.mmap_tensor(p + "ffn_gate_exps.weight").byte_size : 0ULL;
            const std::uint64_t layer_moe_bytes = g_bytes + mu.byte_size + md.byte_size;

            if (device_weight_budget_ == 0 ||
                device_weight_bytes_ + layer_moe_bytes <= static_moe_budget) {
                if (has_gate_exps) {
                    load_tensor(file, p + "ffn_gate_exps.weight", lw.ffn_gate_exps, weight_alloc_kind, tracker, true);
                }
                load_tensor(file, p + "ffn_up_exps.weight", lw.ffn_up_exps, weight_alloc_kind, tracker, true);
                load_tensor(file, p + "ffn_down_exps.weight", lw.ffn_down_exps, weight_alloc_kind, tracker, true);
            } else {
                lw.moe_mmap_backed = true;
                if (has_gate_exps) {
                    lw.ffn_gate_exps = file.mmap_tensor(p + "ffn_gate_exps.weight");
                }
                lw.ffn_up_exps = mu;
                lw.ffn_down_exps = md;
                weight_bytes_ += layer_moe_bytes;
                mmap_weight_bytes_ += layer_moe_bytes;
                active_weight_bytes_ +=
                    (layer_moe_bytes * cfg_.expert_used_count) / cfg_.expert_count;
                has_mmap_moe_ = true;
                ++mmap_moe_layers_;
                // Sequentially pre-touch mmap pages into OS RAM cache so first-token inference
                // incurs ZERO NVMe SSD page faults!
                volatile std::uint8_t sink = 0;
                for (const TensorView* tv : {&lw.ffn_gate_exps, &lw.ffn_up_exps, &lw.ffn_down_exps}) {
                    if (tv->data == nullptr || tv->byte_size == 0) continue;
                    const auto* p8 = static_cast<const std::uint8_t*>(tv->data);
                    for (std::size_t off = 0; off < tv->byte_size; off += 4096) {
                        sink ^= p8[off];
                    }
                }
                (void)sink;
            }
        }

        if (has_mmap_moe_ && allow_gpu_cache && per_exp_bytes > 0) {
            // Reserve staging buffer + 192 MiB for model activation scratch & WDDM headroom so USM Peak stays safe!
            const std::uint64_t staging_and_slack =
                GpuExpertCache::kStagingSlots * per_exp_bytes + (192ULL * 1024ULL * 1024ULL);
            const std::uint64_t rem_vram = (device_weight_budget_ > device_weight_bytes_ + staging_and_slack)
                ? (device_weight_budget_ - device_weight_bytes_ - staging_and_slack) : 0ULL;
            const std::size_t cache_layers = cfg_.n_layers + (cfg_.is_qwen4() ? 1u : 0u);
            const std::size_t max_spilled_exps = (mmap_moe_layers_ + (cfg_.is_qwen4() ? 1u : 0u)) * cfg_.expert_count;
            const std::size_t cache_slots = std::min<std::size_t>(
                {static_cast<std::size_t>(rem_vram / per_exp_bytes), max_spilled_exps, std::size_t{512}});
            if (cache_slots >= cfg_.expert_count) {
                gpu_expert_cache_.init(
                    ctx_, common_moe_dtype, cache_layers, cfg_.expert_count,
                    cfg_.hidden_size, cfg_.expert_ffn_size, cache_slots,
                    max_prefill_chunk_ * cfg_.expert_used_count, tracker, has_gate_exps);
                device_weight_bytes_ += gpu_expert_cache_.pool_bytes();
            }
        }
    }

    // Pre-allocate reusable activation scratch buffers (zero heap alloc during inference!)
    const std::size_t M = max_prefill_chunk_;
    const std::size_t max_head_dim = cfg_.is_deepseek2()
        ? std::max({cfg_.attn_head_dim, cfg_.attn_head_dim_mla_k, cfg_.attn_head_dim_mla_v, cfg_.kv_lora_rank})
        : std::max(cfg_.attn_head_dim, cfg_.attn_head_dim_swa);
    const std::size_t q_gate_dim = cfg_.is_deepseek2()
        ? (cfg_.n_q_heads * cfg_.attn_head_dim_mla_k)
        : ((cfg_.is_gemma4() || cfg_.is_qwen3_moe() || cfg_.is_gpt_oss() || cfg_.is_nemotron_h())
               ? (cfg_.n_q_heads * max_head_dim)
               : (cfg_.n_q_heads * 2 * cfg_.attn_head_dim));
    const std::size_t kv_dim = cfg_.is_deepseek2()
        ? (cfg_.kv_lora_rank + cfg_.rope_dim)
        : std::max(cfg_.n_kv_heads * cfg_.attn_head_dim, cfg_.n_kv_heads_swa * cfg_.attn_head_dim_swa);
    const std::size_t ssm_qkv_dim = (cfg_.is_gemma4() || cfg_.is_qwen3_moe() || cfg_.is_gpt_oss() || cfg_.is_deepseek2())
        ? 0
        : (cfg_.is_nemotron_h()
               ? (2 * cfg_.ssm_inner_size + 2 * cfg_.ssm_group_count * cfg_.ssm_state_size + cfg_.ssm_time_step_rank)
               : (2 * cfg_.ssm_group_count * cfg_.ssm_state_size + cfg_.ssm_inner_size));
    const std::size_t ssm_conv_buf_dim = cfg_.is_nemotron_h()
        ? (cfg_.ssm_inner_size + 2 * cfg_.ssm_group_count * cfg_.ssm_state_size)
        : ssm_qkv_dim;
    const std::size_t attn_out_dim = cfg_.is_deepseek2()
        ? (cfg_.n_q_heads * cfg_.attn_head_dim_mla_v)
        : std::max(cfg_.n_q_heads * max_head_dim, cfg_.ssm_inner_size);
    const std::size_t ffn_scratch_dim = (cfg_.is_gemma4() || cfg_.is_deepseek2())
        ? std::max(cfg_.intermediate_size, cfg_.expert_ffn_size)
        : (cfg_.is_moe() ? std::max<std::size_t>({cfg_.shared_expert_ffn_size, cfg_.intermediate_size, 512}) : cfg_.intermediate_size);

    tok_ids_buf_ = UsmBuffer::allocate(ctx_, M * sizeof(std::int32_t), AllocKind::Shared, tracker, "tok_ids");
    pos_buf_ = UsmBuffer::allocate(ctx_, M * sizeof(std::int32_t), AllocKind::Shared, tracker, "positions");
    mrope_pos_buf_ = UsmBuffer::allocate(ctx_, M * 3 * sizeof(std::int32_t), AllocKind::Shared, tracker, "mrope_pos");
    if (token_embd_mmap_) {
        embd_host_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.hidden_size * sizeof(float), AllocKind::Shared, tracker, "embd_host");
    }
    x_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.hidden_size * sizeof(float), AllocKind::Device, tracker, "x");
    x_norm_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.hidden_size * sizeof(float), AllocKind::Device, tracker, "x_norm");
    q_or_qkv_buf_ = UsmBuffer::allocate(
        ctx_, M * std::max(q_gate_dim, ssm_qkv_dim) * sizeof(float), AllocKind::Device, tracker, "q_qkv");
    if (cfg_.is_nemotron_h()) {
        qkv_conv_buf_ = UsmBuffer::allocate(ctx_, M * ssm_conv_buf_dim * sizeof(float), AllocKind::Device, tracker, "mamba_xbc");
    } else if (!cfg_.is_gemma4() && !cfg_.is_qwen3_moe() && !cfg_.is_gpt_oss() && !cfg_.is_deepseek2()) {
        qkv_conv_buf_ = UsmBuffer::allocate(ctx_, M * ssm_qkv_dim * sizeof(float), AllocKind::Device, tracker, "qkv_conv");
        alpha_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.ssm_time_step_rank * sizeof(float), AllocKind::Device, tracker, "alpha");
        beta_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.ssm_time_step_rank * sizeof(float), AllocKind::Device, tracker, "beta");
    } else if (cfg_.is_gemma4()) {
        gemma_res_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.hidden_size * sizeof(float), AllocKind::Device, tracker, "gemma_res");
    } else if (cfg_.is_deepseek2()) {
        mla_q_a_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.q_lora_rank * sizeof(float), AllocKind::Device, tracker, "mla_q_a");
        mla_q_abs_buf_ = UsmBuffer::allocate(
            ctx_, M * cfg_.n_q_heads * (cfg_.kv_lora_rank + cfg_.rope_dim) * sizeof(float), AllocKind::Device, tracker, "mla_q_abs");
        mla_attn_lat_buf_ = UsmBuffer::allocate(
            ctx_, M * cfg_.n_q_heads * cfg_.kv_lora_rank * sizeof(float), AllocKind::Device, tracker, "mla_attn_lat");
    }
    kv_or_z_buf_ = UsmBuffer::allocate(
        ctx_, M * std::max(2 * kv_dim, cfg_.ssm_inner_size) * sizeof(float), AllocKind::Device, tracker, "kv_z");
    attn_out_buf_ = UsmBuffer::allocate(ctx_, M * attn_out_dim * sizeof(float), AllocKind::Device, tracker, "attn_out");
    ffn_gate_buf_ = UsmBuffer::allocate(ctx_, M * ffn_scratch_dim * sizeof(float), AllocKind::Device, tracker, "ffn_gate");
    ffn_up_buf_ = UsmBuffer::allocate(ctx_, M * ffn_scratch_dim * sizeof(float), AllocKind::Device, tracker, "ffn_up");
    logits_buf_ = UsmBuffer::allocate(
        ctx_, kMaxVerifyTokens * cfg_.vocab_size * sizeof(float), AllocKind::Device, tracker, "logits");
    last_hidden_buf_ = UsmBuffer::allocate(
        ctx_, kMaxVerifyTokens * cfg_.hidden_size * sizeof(float), AllocKind::Device, tracker, "last_hidden");

    if (cfg_.is_moe()) {
        moe_router_logits_ = UsmBuffer::allocate(
            ctx_, M * cfg_.expert_count * sizeof(float), AllocKind::Device, tracker, "moe_router_logits");
        moe_topk_ids_ = UsmBuffer::allocate(
            ctx_, M * cfg_.expert_used_count * sizeof(std::int32_t),
            has_mmap_moe_ ? AllocKind::Shared : AllocKind::Device, tracker, "moe_topk_ids");
        moe_topk_weights_ = UsmBuffer::allocate(
            ctx_, M * cfg_.expert_used_count * sizeof(float),
            (has_mmap_moe_ && !gpu_expert_cache_.enabled()) ? AllocKind::Shared : AllocKind::Device,
            tracker, "moe_topk_w");
        moe_mid_buf_ = UsmBuffer::allocate(
            ctx_, M * cfg_.expert_used_count * cfg_.expert_ffn_size * sizeof(float),
            AllocKind::Device, tracker, "moe_mid");
        moe_shexp_out_ = UsmBuffer::allocate(
            ctx_, M * cfg_.hidden_size * sizeof(float), AllocKind::Device, tracker, "moe_shexp_out");

        const std::size_t max_mk = M * cfg_.expert_used_count;
        const std::size_t max_e = std::max(cfg_.expert_count, gpu_expert_cache_.num_slots());
        const std::size_t max_tiles = std::min(
            max_mk, max_e + max_mk / kernels::MoeGroupedScratch::kTileT);
        moe_grp_sorted_mk_ = UsmBuffer::allocate(
            ctx_, max_mk * sizeof(std::int32_t), AllocKind::Device, tracker, "moe_grp_mk");
        moe_grp_tile_exp_ = UsmBuffer::allocate(
            ctx_, max_tiles * sizeof(std::int32_t), AllocKind::Device, tracker, "moe_grp_exp");
        moe_grp_tile_start_ = UsmBuffer::allocate(
            ctx_, max_tiles * sizeof(std::int32_t), AllocKind::Device, tracker, "moe_grp_st");
        moe_grp_tile_len_ = UsmBuffer::allocate(
            ctx_, max_tiles * sizeof(std::int32_t), AllocKind::Device, tracker, "moe_grp_len");
        moe_grp_tile_cnt_ = UsmBuffer::allocate(
            ctx_, sizeof(std::uint32_t), AllocKind::Device, tracker, "moe_grp_cnt");
        moe_grouped_scratch_ = kernels::MoeGroupedScratch{
            moe_grp_sorted_mk_.as<std::int32_t>(),
            moe_grp_tile_exp_.as<std::int32_t>(),
            moe_grp_tile_start_.as<std::int32_t>(),
            moe_grp_tile_len_.as<std::int32_t>(),
            moe_grp_tile_cnt_.as<std::uint32_t>(),
            max_tiles
        };

        if (has_mmap_moe_ && !gpu_expert_cache_.enabled()) {
            moe_cpu_x_norm_.resize(M * cfg_.hidden_size);
            moe_cpu_out_.resize(M * cfg_.hidden_size);
            moe_cpu_mid_.resize(M * cfg_.expert_used_count * cfg_.expert_ffn_size);
            const std::size_t hw = std::thread::hardware_concurrency();
            cpu_moe_pool_ = std::make_unique<CpuMoEPool>(std::clamp<std::size_t>(hw ? hw : 8, 4, 16));
        }
    }

    if (cfg_.is_qwen4()) {
        const std::size_t hc = cfg_.hc_mult;
        const std::size_t hc_dim = hc * cfg_.hidden_size;
        const std::size_t lr = cfg_.hc_low_rank;
        res_hc_buf_ = UsmBuffer::allocate(ctx_, M * hc_dim * sizeof(float), AllocKind::Device, tracker, "res_hc");
        hc_xn_buf_ = UsmBuffer::allocate(ctx_, M * hc_dim * sizeof(float), AllocKind::Device, tracker, "hc_xn");
        hc_lo_inj_buf_ = UsmBuffer::allocate(ctx_, M * (lr + hc) * sizeof(float), AllocKind::Device, tracker, "hc_lo_inj");
        hc_lo_buf_ = UsmBuffer::allocate(ctx_, M * lr * sizeof(float), AllocKind::Device, tracker, "hc_lo");
        hc_inject_buf_ = UsmBuffer::allocate(ctx_, M * hc * sizeof(float), AllocKind::Device, tracker, "hc_inject");
        hc_gate_buf_ = UsmBuffer::allocate(ctx_, M * hc_dim * sizeof(float), AllocKind::Device, tracker, "hc_gate");
        qkv_gate_buf_ = UsmBuffer::allocate(
            ctx_, M * (ssm_qkv_dim + cfg_.ssm_inner_size) * sizeof(float), AllocKind::Device, tracker, "qkv_gate");
        beta_alpha_buf_ = UsmBuffer::allocate(
            ctx_, M * 2 * cfg_.ssm_time_step_rank * sizeof(float), AllocKind::Device, tracker, "beta_alpha");
        if (cfg_.has_ple) {
            const std::size_t ple_dim = cfg_.ple.n_heads * cfg_.ple.head_dim;
            ple_emb_host_buf_ = UsmBuffer::allocate(ctx_, M * ple_dim * sizeof(float), AllocKind::Shared, tracker, "ple_emb_h");
            ple_emb_dev_buf_ = UsmBuffer::allocate(ctx_, M * ple_dim * sizeof(float), AllocKind::Device, tracker, "ple_emb_d");
            ple_key_buf_ = UsmBuffer::allocate(ctx_, M * hc_dim * sizeof(float), AllocKind::Device, tracker, "ple_key");
            ple_val_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.hidden_size * sizeof(float), AllocKind::Device, tracker, "ple_val");
            ple_gated_buf_ = UsmBuffer::allocate(ctx_, M * hc_dim * sizeof(float), AllocKind::Device, tracker, "ple_gated");
            ple_normed_buf_ = UsmBuffer::allocate(ctx_, M * hc_dim * sizeof(float), AllocKind::Device, tracker, "ple_normed");
        }
        if (cfg_.has_qsa()) {
            const std::size_t n_top_blks = cfg_.qsa_top_k / cfg_.qsa_kpool;
            qsa_k_raw_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.qsa_idx_dim * sizeof(float), AllocKind::Device, tracker, "qsa_k_raw");
            qsa_q_buf_ = UsmBuffer::allocate(ctx_, M * cfg_.qsa_idx_heads * cfg_.qsa_idx_dim * sizeof(float), AllocKind::Device, tracker, "qsa_q");
            qsa_scores_max_blocks_ = 4096;  // covers up to 16K context (2 MiB); grows lazily if needed
            qsa_scores_buf_ = UsmBuffer::allocate(ctx_, M * qsa_scores_max_blocks_ * sizeof(float), AllocKind::Device, tracker, "qsa_scores");
            qsa_sel_blocks_buf_ = UsmBuffer::allocate(ctx_, M * n_top_blks * sizeof(std::int32_t), AllocKind::Device, tracker, "qsa_sel_blks");
            qsa_sel_counts_buf_ = UsmBuffer::allocate(ctx_, M * sizeof(std::int32_t), AllocKind::Device, tracker, "qsa_sel_cnt");
        }
    }

    flash_p_out_ = UsmBuffer::allocate(
        ctx_, cfg_.n_q_heads * kFlashMaxSplits * max_head_dim * sizeof(float),
        AllocKind::Device, tracker, "flash_p_out");
    flash_p_m_ = UsmBuffer::allocate(
        ctx_, cfg_.n_q_heads * kFlashMaxSplits * sizeof(float), AllocKind::Device, tracker, "flash_p_m");
    flash_p_l_ = UsmBuffer::allocate(
        ctx_, cfg_.n_q_heads * kFlashMaxSplits * sizeof(float), AllocKind::Device, tracker, "flash_p_l");
    flash_scratch_ = kernels::FlashDecodeScratch{
        flash_p_out_.as<float>(), flash_p_m_.as<float>(), flash_p_l_.as<float>(), kFlashMaxSplits
    };

    sample_blk_max_ = UsmBuffer::allocate(ctx_, 64 * sizeof(float), AllocKind::Device, tracker, "s_blk_max");
    sample_blk_id_ = UsmBuffer::allocate(ctx_, 64 * sizeof(std::int32_t), AllocKind::Device, tracker, "s_blk_id");
    sample_hist_ = UsmBuffer::allocate(ctx_, 128 * sizeof(std::uint32_t), AllocKind::Device, tracker, "s_hist");
    // Candidates are written ONCE per WG (after SLM gather + Device atomic!) into Shared -> single sync!
    sample_dev_cand_vals_ = UsmBuffer::allocate(
        ctx_, kGpuSampleMaxCands * sizeof(float), AllocKind::Shared, tracker, "s_cand_v");
    sample_dev_cand_ids_ = UsmBuffer::allocate(
        ctx_, kGpuSampleMaxCands * sizeof(std::int32_t), AllocKind::Shared, tracker, "s_cand_id");
    sample_dev_cand_cnt_ = UsmBuffer::allocate(ctx_, sizeof(std::uint32_t), AllocKind::Device, tracker, "s_dcand_n");
    sample_chosen_cut_ = UsmBuffer::allocate(ctx_, sizeof(float), AllocKind::Device, tracker, "s_cut");
    sample_out_max_ = UsmBuffer::allocate(ctx_, sizeof(float), AllocKind::Shared, tracker, "s_out_max");
    sample_out_argmax_ = UsmBuffer::allocate(ctx_, sizeof(std::int32_t), AllocKind::Shared, tracker, "s_out_id");
    sample_cand_count_ = UsmBuffer::allocate(ctx_, sizeof(std::uint32_t), AllocKind::Shared, tracker, "s_cand_n");

    ctx_.sync();

    std::ostringstream oss;
    oss << "Loaded " << cfg_.model_name << " (" << cfg_.architecture << ", "
        << cfg_.n_layers << " layers, hidden=" << cfg_.hidden_size
        << (cfg_.is_moe() ? (", MoE=" + std::to_string(cfg_.expert_count) + "x" +
                             std::to_string(cfg_.expert_used_count)) : "")
        << ", weights=" << format_bytes(weight_bytes_)
        << " [Device=" << format_bytes(device_weight_bytes_)
        << ", mmap=" << format_bytes(mmap_weight_bytes_)
        << (has_mmap_moe_
                ? (gpu_expert_cache_.enabled()
                       ? (" (" + std::to_string(mmap_moe_layers_) + "/" + std::to_string(cfg_.n_layers) +
                          " MoE layers GPU-LRU cached: " + std::to_string(gpu_expert_cache_.num_slots()) +
                          " slots = " + format_bytes(gpu_expert_cache_.pool_bytes()) + ")")
                       : (" (" + std::to_string(mmap_moe_layers_) + "/" + std::to_string(cfg_.n_layers) +
                          " MoE layers CPU-mmap)"))
                : "")
        << "]"
        << ", active/tok=" << format_bytes(active_weight_bytes_)
        << ") in " << static_cast<int>(timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "model", oss.str());
}

void Qwen35Model::forward_chunk(
    const std::int32_t* token_ids,
    std::size_t M,
    HybridSequenceState& state,
    bool compute_logits,
    bool all_token_logits,
    SpecCheckpointBuffer* checkpoints,
    const float* custom_embd_override,
    const std::uint8_t* is_custom_mask,
    const std::int32_t* mrope_pos_override) {
    if (cfg_.is_gemma4()) {
        forward_chunk_gemma4(token_ids, M, state, compute_logits, all_token_logits);
        return;
    }
    if (cfg_.is_gpt_oss()) {
        forward_chunk_gpt_oss(token_ids, M, state, compute_logits, all_token_logits);
        return;
    }
    if (cfg_.is_deepseek2()) {
        forward_chunk_deepseek2(token_ids, M, state, compute_logits, all_token_logits);
        return;
    }
    if (cfg_.is_nemotron_h()) {
        forward_chunk_nemotron_h(token_ids, M, state, compute_logits, all_token_logits, checkpoints);
        return;
    }
    sycl::queue& q = ctx_.queue();
    const std::size_t start_pos = state.seq_len();
    if (start_pos + M > state.config().max_seq_len) {
        throw std::runtime_error("Sequence length exceeds HybridSequenceState max_seq_len.");
    }

    auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
    auto* pos_ptr = pos_buf_.as<std::int32_t>();
    const std::int32_t* mrope_ptr = nullptr;
    for (std::size_t t = 0; t < M; ++t) {
        tok_ptr[t] = token_ids[t];
        pos_ptr[t] = static_cast<std::int32_t>(start_pos + t);
    }
    if (mrope_pos_override != nullptr) {
        auto* mp = mrope_pos_buf_.as<std::int32_t>();
        std::memcpy(mp, mrope_pos_override, M * 3 * sizeof(std::int32_t));
        mrope_ptr = mp;
    } else if (state.mrope_pos_delta() != 0) {
        auto* mp = mrope_pos_buf_.as<std::int32_t>();
        const std::int64_t delta = state.mrope_pos_delta();
        for (std::size_t t = 0; t < M; ++t) {
            const std::int32_t rp = static_cast<std::int32_t>(static_cast<std::int64_t>(start_pos + t) + delta);
            mp[t * 3 + 0] = rp;
            mp[t * 3 + 1] = rp;
            mp[t * 3 + 2] = rp;
        }
        mrope_ptr = mp;
    }

    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();
    float* q_or_qkv = q_or_qkv_buf_.as<float>();
    float* qkv_conv = qkv_conv_buf_.as<float>();
    float* kv_or_z = kv_or_z_buf_.as<float>();
    float* alpha = alpha_buf_.as<float>();
    float* beta = beta_buf_.as<float>();
    float* attn_out = attn_out_buf_.as<float>();
    float* ffn_gate = ffn_gate_buf_.as<float>();
    float* ffn_up = ffn_up_buf_.as<float>();

    const std::size_t H = cfg_.hidden_size;
    const std::size_t I = cfg_.intermediate_size;
    const bool has_attn_gate = !cfg_.is_qwen3_moe();
    const std::size_t q_proj_dim = has_attn_gate
        ? (cfg_.n_q_heads * 2 * cfg_.attn_head_dim)
        : (cfg_.n_q_heads * cfg_.attn_head_dim);
    const std::size_t q_stride = has_attn_gate ? (2 * cfg_.attn_head_dim) : cfg_.attn_head_dim;
    const std::size_t kv_dim = cfg_.n_kv_heads * cfg_.attn_head_dim;
    const std::size_t ssm_qkv_dim = cfg_.is_qwen3_moe()
        ? 0
        : (2 * cfg_.ssm_group_count * cfg_.ssm_state_size + cfg_.ssm_inner_size);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.attn_head_dim));

    // 1. Token embeddings -> x[M, H] (with optional multimodal vision embedding override!)
    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(token_ids, token_embd_, host_x, M, H);
        if (custom_embd_override != nullptr && is_custom_mask != nullptr) {
            for (std::size_t t = 0; t < M; ++t) {
                if (is_custom_mask[t]) {
                    std::memcpy(host_x + t * H, custom_embd_override + t * H, H * sizeof(float));
                }
            }
        }
        q.memcpy(x, host_x, M * H * sizeof(float));
    } else {
        embedding_lookup_f32(q, tok_ptr, token_embd_, x, M, H);
        if (custom_embd_override != nullptr && is_custom_mask != nullptr) {
            for (std::size_t t = 0; t < M; ++t) {
                if (is_custom_mask[t]) {
                    q.memcpy(x + t * H, custom_embd_override + t * H, H * sizeof(float));
                }
            }
        }
    }

    const bool is_q4 = cfg_.is_qwen4();
    const std::size_t hc = cfg_.hc_mult;
    const std::size_t hc_dim = hc * H;
    const std::size_t hc_lr = cfg_.hc_low_rank;
    float* res_hc = is_q4 ? res_hc_buf_.as<float>() : nullptr;
    float* hc_xn = is_q4 ? hc_xn_buf_.as<float>() : nullptr;
    float* hc_lo_inj = is_q4 ? hc_lo_inj_buf_.as<float>() : nullptr;
    float* hc_lo = is_q4 ? hc_lo_buf_.as<float>() : nullptr;
    float* hc_inject = is_q4 ? hc_inject_buf_.as<float>() : nullptr;
    float* hc_gate = is_q4 ? hc_gate_buf_.as<float>() : nullptr;

    if (is_q4) {
        kernels::hc_init_streams_f32(q, x, res_hc, M, hc, H);
        if (cfg_.has_ple && ple_sidecar_.is_open()) {
            const std::size_t ple_dim = cfg_.ple.n_heads * cfg_.ple.head_dim;
            ple_sidecar_.lookup_f32(cfg_.ple, token_ids, M, state.token_history(), ple_emb_host_buf_.as<float>());
            q.memcpy(ple_emb_dev_buf_.data(), ple_emb_host_buf_.data(), M * ple_dim * sizeof(float));
        }
    }
    state.append_tokens(token_ids, M);

    auto run_hc_mix = [&](const float* src_hc,
                          const TensorView& w_norm,
                          const TensorView& w_down_inj,
                          const TensorView& w_down_only,
                          const TensorView& w_up,
                          float* out_mixed,
                          float* out_inject,
                          std::size_t cur_m) {
        kernels::hc_grouped_rmsnorm_f32(q, src_hc, w_norm.ptr<float>(), hc_xn, cur_m, hc, H, cfg_.rms_eps);
        const TensorView& w_dn = (w_down_inj.data != nullptr) ? w_down_inj : w_down_only;
        const bool can_fuse_m1 = (cur_m == 1) &&
            (is_q8_dtype(w_dn.dtype) || is_q4_dtype(w_dn.dtype)) &&
            (is_q8_dtype(w_up.dtype) || is_q4_dtype(w_up.dtype)) &&
            ((hc_dim % 128) == 0) && ((hc_lr % 128) == 0);
        if (can_fuse_m1) {
            kernels::hc_down_split_silu_m1_f32(
                q, hc_xn, w_dn, hc_lo, (w_down_inj.data != nullptr) ? out_inject : nullptr, hc_lr, hc, hc_dim);
            kernels::hc_up_pre_gate_mean_m1_f32(q, hc_lo, w_up, hc_xn, out_mixed, hc, H, hc_lr);
            return;
        }
        if (w_down_inj.data != nullptr) {
            linear_f32(q, hc_xn, w_down_inj, hc_lo_inj, cur_m, hc_lr + hc, hc_dim);
            kernels::hc_split_scale_silu_f32(q, hc_lo_inj, hc_lo, out_inject, cur_m, hc_lr, hc);
        } else {
            linear_f32(q, hc_xn, w_down_only, hc_lo_inj, cur_m, hc_lr, hc_dim);
            kernels::hc_split_scale_silu_f32(q, hc_lo_inj, hc_lo, nullptr, cur_m, hc_lr, hc);
        }
        linear_f32(q, hc_lo, w_up, hc_gate, cur_m, hc_dim, hc_lr);
        kernels::hc_pre_gate_mean_f32(q, hc_xn, hc_gate, out_mixed, cur_m, hc, H);
    };

    // 2. Hybrid Transformer layers (Gated DeltaNet + Full GQA Attention)
    static const bool do_profile = env_flag_set("IEARC_PROFILE");
    double prof_attn_ms = 0.0, prof_moe_gpu_ms = 0.0, prof_moe_cpu_ms = 0.0, prof_shexp_ms = 0.0;
    auto prof_mark = [&]() {
        q.wait_and_throw();
        return std::chrono::steady_clock::now();
    };
    auto prof_dt = [](auto t0, auto t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const auto t_attn0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};

        // Qwen4 PLE / Engram block (Layer 1 only)
        if (is_q4 && lw.has_ple && ple_sidecar_.is_open()) {
            const std::size_t ple_dim = cfg_.ple.n_heads * cfg_.ple.head_dim;
            linear_f32(q, ple_emb_dev_buf_.as<float>(), lw.ple_key, ple_key_buf_.as<float>(), M, hc_dim, ple_dim);
            linear_f32(q, ple_emb_dev_buf_.as<float>(), lw.ple_value, ple_val_buf_.as<float>(), M, H, ple_dim);
            kernels::ple_gate_value_norm_f32(
                q, ple_key_buf_.as<float>(), ple_val_buf_.as<float>(), res_hc,
                lw.ple_norm_key.ptr<float>(), lw.ple_norm_query.ptr<float>(), lw.ple_norm_conv.ptr<float>(),
                ple_gated_buf_.as<float>(), ple_normed_buf_.as<float>(), M, hc, H, cfg_.rms_eps);
            kernels::ple_dilated_conv1d_silu_add_f32(
                q, ple_normed_buf_.as<float>(), ple_gated_buf_.as<float>(),
                lw.ple_conv1d.ptr<float>(), state.ple_conv_state(), res_hc,
                M, hc_dim, cfg_.ple.conv_kernel, cfg_.ple.ngram_size,
                checkpoints ? checkpoints->ple_conv_history() : nullptr);
        }

        const bool fuse_qkv_m1 =
            !is_q4 && lw.is_full_attn && M == 1 &&
            (is_q4_dtype(lw.attn_q.dtype) || is_q8_dtype(lw.attn_q.dtype)) &&
            lw.attn_k.dtype == lw.attn_q.dtype &&
            lw.attn_v.dtype == lw.attn_q.dtype &&
            !cfg_.has_qsa();

        if (is_q4) {
            run_hc_mix(res_hc, lw.hc_attn_norm, lw.hc_attn_down_inject, TensorView{}, lw.hc_attn_up, x_norm, hc_inject, M);
        } else if (!fuse_qkv_m1) {
            kernels::rmsnorm_f32(q, x, lw.attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
        }

        if (lw.is_full_attn) {
            float* k_buf = kv_or_z;
            float* v_buf = kv_or_z + M * kv_dim;

            if (fuse_qkv_m1) {
                kernels::rmsnorm_qkv_q4_arc_f32(
                    q, x, lw.attn_norm.ptr<float>(), lw.attn_q, lw.attn_k, &lw.attn_v,
                    q_or_qkv, k_buf, v_buf, q_proj_dim, kv_dim, kv_dim, H, cfg_.rms_eps, 0.0f);
            } else {
                linear_f32(q, x_norm, lw.attn_q, q_or_qkv, M, q_proj_dim, H);
                linear_f32(q, x_norm, lw.attn_k, k_buf, M, kv_dim, H);
                linear_f32(q, x_norm, lw.attn_v, v_buf, M, kv_dim, H);
            }

            // In-place Q-RMSNorm + Partial/Full NeoX/3D-IMRoPE (interleaved [Q, gate] for Qwen3.5/4, pure Q for Qwen3-MoE)
            kernels::partial_rope_f32(
                q, q_or_qkv, lw.attn_q_norm.ptr<float>(), q_or_qkv, pos_ptr,
                M, cfg_.n_q_heads, cfg_.attn_head_dim, cfg_.rope_dim,
                cfg_.rope_freq_base, cfg_.rms_eps, 0.0f, q_stride, mrope_ptr);

            // Fused K-RMSNorm + Partial NeoX/3D-IMRoPE + FP16 KV Cache Write
            kernels::rope_and_kv_write_fp16(
                q, k_buf, v_buf, lw.attn_k_norm.ptr<float>(),
                state.k_cache(l), state.v_cache(l), pos_ptr,
                M, cfg_.n_kv_heads, cfg_.attn_head_dim, cfg_.rope_dim,
                cfg_.rope_freq_base, cfg_.rms_eps, 0.0f, mrope_ptr);

            // Optional Qwen4 QSA Sparse Attention Indexer:
            //   1. Always project & cache raw/pooled indexer keys (tiny ~0.01ms) so long contexts > 2048 work seamlessly.
            //   2. Only score & run sparse block attention when sequence exceeds top_k + kpool - 1 (exact dense fast path below!).
            const std::int32_t* qsa_sel_blks = nullptr;
            const std::int32_t* qsa_sel_cnts = nullptr;
            std::size_t qsa_n_top_blks = 0;
            static const bool disable_qsa = env_flag_set("IEARC_DISABLE_QSA");
            if (!disable_qsa && cfg_.has_qsa() && lw.indexer_k_proj.data != nullptr && state.qsa_k_raw_cache(l) != nullptr) {
                linear_f32(q, x_norm, lw.indexer_k_proj, qsa_k_raw_buf_.as<float>(), M, cfg_.qsa_idx_dim, H);
                kernels::qsa_store_and_pool_k_fp16(
                    q, qsa_k_raw_buf_.as<float>(), lw.indexer_k_norm.ptr<float>(),
                    state.qsa_k_raw_cache(l), state.qsa_k_pool_cache(l),
                    start_pos, M, cfg_.qsa_idx_dim, cfg_.qsa_kpool, cfg_.rope_dim,
                    cfg_.rope_freq_base, cfg_.rms_eps, state.mrope_pos_delta());

                qsa_n_top_blks = cfg_.qsa_top_k / cfg_.qsa_kpool;
                const std::size_t max_vis_blks = (start_pos + M) / cfg_.qsa_kpool;
                if (max_vis_blks > qsa_n_top_blks) {
                    if (max_vis_blks > qsa_scores_max_blocks_) {
                        qsa_scores_max_blocks_ = state.qsa_max_blocks();
                        qsa_scores_buf_ = UsmBuffer::allocate(
                            ctx_, max_prefill_chunk_ * qsa_scores_max_blocks_ * sizeof(float),
                            AllocKind::Device, nullptr, "qsa_scores");
                    }
                    linear_f32(
                        q, x_norm, lw.indexer_q_proj, qsa_q_buf_.as<float>(),
                        M, cfg_.qsa_idx_heads * cfg_.qsa_idx_dim, H);
                    kernels::partial_rope_f32(
                        q, qsa_q_buf_.as<float>(), lw.indexer_q_norm.ptr<float>(), qsa_q_buf_.as<float>(),
                        pos_ptr, M, cfg_.qsa_idx_heads, cfg_.qsa_idx_dim, cfg_.rope_dim,
                        cfg_.rope_freq_base, cfg_.rms_eps, 0.0f, cfg_.qsa_idx_dim, mrope_ptr);
                    kernels::qsa_score_topk_f32(
                        q, qsa_q_buf_.as<float>(), state.qsa_k_pool_cache(l), pos_ptr,
                        qsa_scores_buf_.as<float>(), qsa_sel_blocks_buf_.as<std::int32_t>(),
                        qsa_sel_counts_buf_.as<std::int32_t>(),
                        M, cfg_.qsa_idx_heads, cfg_.qsa_idx_dim, cfg_.qsa_kpool,
                        qsa_scores_max_blocks_, qsa_n_top_blks);
                    qsa_sel_blks = qsa_sel_blocks_buf_.as<std::int32_t>();
                    qsa_sel_cnts = qsa_sel_counts_buf_.as<std::int32_t>();
                }
            }

            // Causal GQA Attention + optional output gate + FlashDecoding Split-KV (+ QSA sparse when > 2048)
            kernels::attention_gqa_causal_f32(
                q,
                q_or_qkv,
                has_attn_gate ? (q_or_qkv + cfg_.attn_head_dim) : nullptr,
                state.k_cache(l),
                state.v_cache(l),
                attn_out,
                pos_ptr,
                M, cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.attn_head_dim, attn_scale,
                q_stride, has_attn_gate ? q_stride : 0,
                (M == 1) ? &flash_scratch_ : nullptr,
                start_pos + M,
                qsa_sel_blks, qsa_sel_cnts, qsa_n_top_blks, cfg_.qsa_kpool);

            // Output projection (+ residual add into x for Qwen3.5; pure output for Qwen4 mHC combine)
            linear_f32(q, attn_out, lw.attn_output, x, M, H, cfg_.n_q_heads * cfg_.attn_head_dim, is_q4 ? nullptr : x);
        } else {
            // Gated DeltaNet / SSM block (zero-copy direct pointer split when M == 1!)
            float* qkv_in = q_or_qkv;
            float* z_in = kv_or_z;
            if (lw.attn_qkv_gate.data != nullptr) {
                float* qg = qkv_gate_buf_.as<float>();
                linear_f32(q, x_norm, lw.attn_qkv_gate, qg, M, ssm_qkv_dim + cfg_.ssm_inner_size, H);
                if (M == 1) {
                    qkv_in = qg;
                    z_in = qg + ssm_qkv_dim;
                } else {
                    kernels::split_rows_2_f32(q, qg, q_or_qkv, kv_or_z, M, ssm_qkv_dim, cfg_.ssm_inner_size);
                }
            } else {
                linear_f32(q, x_norm, lw.attn_qkv, q_or_qkv, M, ssm_qkv_dim, H);
                linear_f32(q, x_norm, lw.attn_gate, kv_or_z, M, cfg_.ssm_inner_size, H);
            }
            float* alpha_in = alpha;
            float* beta_in = beta;
            if (lw.ssm_beta_alpha.data != nullptr) {
                float* ba = beta_alpha_buf_.as<float>();
                linear_f32(q, x_norm, lw.ssm_beta_alpha, ba, M, 2 * cfg_.ssm_time_step_rank, H);
                if (M == 1) {
                    beta_in = ba;
                    alpha_in = ba + cfg_.ssm_time_step_rank;
                } else {
                    kernels::split_rows_2_f32(q, ba, beta, alpha, M, cfg_.ssm_time_step_rank, cfg_.ssm_time_step_rank);
                }
            } else {
                linear_f32(q, x_norm, lw.ssm_alpha, alpha, M, cfg_.ssm_time_step_rank, H);
                linear_f32(q, x_norm, lw.ssm_beta, beta, M, cfg_.ssm_time_step_rank, H);
            }

            kernels::causal_conv1d_silu_f32(
                q, qkv_in, lw.ssm_conv1d.ptr<float>(), state.conv_state(l),
                qkv_conv, M, ssm_qkv_dim,
                checkpoints ? checkpoints->conv_history(l) : nullptr);

            kernels::gated_deltanet_step_f32(
                q, qkv_conv, z_in, alpha_in, beta_in,
                lw.ssm_dt_bias.ptr<float>(), lw.ssm_a.ptr<float>(), lw.ssm_norm.ptr<float>(),
                state.ssm_state(l), attn_out,
                M, cfg_.ssm_group_count, cfg_.ssm_time_step_rank, cfg_.ssm_state_size,
                cfg_.rms_eps, 0.0f,
                checkpoints ? checkpoints->ssm_history(l) : nullptr,
                /*use_sigmoid_gate=*/is_q4);

            // SSM output projection (+ residual add into x for Qwen3.5; pure output for Qwen4 mHC combine)
            linear_f32(q, attn_out, lw.ssm_out, x, M, H, cfg_.ssm_inner_size, is_q4 ? nullptr : x);
        }

        if (is_q4) {
            kernels::hc_post_combine_f32(q, res_hc, x, hc_inject, M, hc, H);
        }

        if (do_profile) prof_attn_ms += prof_dt(t_attn0, prof_mark());

        // FFN block: MoE (256x8 + Shared Expert, or 128x8 pure MoE for Qwen3-MoE) OR Dense SwiGLU
        if (cfg_.is_moe()) {
            const auto t_moe0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            const std::size_t sh_I = cfg_.shared_expert_ffn_size;
            const bool has_shexp = (sh_I > 0 && lw.ffn_gate_shexp.data != nullptr);
            const bool fuse_shexp =
                (has_shexp && !is_q4 && M == 1 && is_q4_dtype(lw.ffn_gate_shexp.dtype) && is_q4_dtype(lw.ffn_up_shexp.dtype));

            if (is_q4) {
                run_hc_mix(res_hc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, TensorView{}, lw.hc_ffn_up, x_norm, hc_inject, M);
            } else {
                // Pre-compute fused Shared Expert Gate+Up+SwiGLU while `x` is still pre-residual!
                if (fuse_shexp) {
                    kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                        q, x, lw.post_attn_norm.ptr<float>(), lw.ffn_gate_shexp, lw.ffn_up_shexp,
                        ffn_gate, sh_I, H, cfg_.rms_eps, 0.0f);
                }
                kernels::rmsnorm_f32(q, x, lw.post_attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
            }

            // 1) Routed Top-K MoE experts (+ residual add into x for Qwen3.5; pure output into x for Qwen4)
            kernels::moe_router_topk_f32(
                q, x_norm, lw.ffn_gate_inp.ptr<float>(),
                moe_topk_ids_.as<std::int32_t>(), moe_topk_weights_.as<float>(),
                M, H, cfg_.expert_count, cfg_.expert_used_count, /*norm_topk_prob=*/true,
                moe_router_logits_.as<float>());

            if (!lw.moe_mmap_backed) {
                if (M >= 4 && cfg_.expert_count <= 2048) {
                    kernels::moe_group_tokens_by_expert(
                        q, moe_topk_ids_.as<std::int32_t>(), M, cfg_.expert_used_count,
                        cfg_.expert_count, moe_grouped_scratch_);
                    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps,
                        moe_grouped_scratch_, moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, cfg_.expert_count, cfg_.expert_ffn_size, H,
                        /*use_geglu=*/false);
                    kernels::moe_grouped_down_scatter_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), lw.ffn_down_exps,
                        moe_topk_weights_.as<float>(), moe_grouped_scratch_,
                        x, M, cfg_.expert_used_count, cfg_.expert_count, H, cfg_.expert_ffn_size,
                        is_q4 ? nullptr : x);
                } else {
                    kernels::moe_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps,
                        moe_topk_ids_.as<std::int32_t>(), moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, cfg_.expert_ffn_size, H);

                    kernels::moe_down_accumulate_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), lw.ffn_down_exps,
                        moe_topk_ids_.as<std::int32_t>(), moe_topk_weights_.as<float>(),
                        x, M, cfg_.expert_used_count, H, cfg_.expert_ffn_size, is_q4 ? nullptr : x);
                }
                if (do_profile) prof_moe_gpu_ms += prof_dt(t_moe0, prof_mark());
            } else if (gpu_expert_cache_.enabled()) {
                // Strata-style Dynamic GPU Expert Cache (100% GPU execution, zero CPU compute!)
                q.wait_and_throw();
                const auto prep = gpu_expert_cache_.prepare_layer(
                    q, l, lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
                    moe_topk_ids_.as<std::int32_t>(), M, cfg_.expert_used_count);
                if (M >= 4 && prep.effective_n_experts <= 2048) {
                    kernels::moe_group_tokens_by_expert(
                        q, prep.slot_ids, M, cfg_.expert_used_count,
                        prep.effective_n_experts, moe_grouped_scratch_);
                    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, gpu_expert_cache_.gate_view(), gpu_expert_cache_.up_view(),
                        moe_grouped_scratch_, moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, prep.effective_n_experts, cfg_.expert_ffn_size, H,
                        /*use_geglu=*/false);
                    kernels::moe_grouped_down_scatter_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), gpu_expert_cache_.down_view(),
                        moe_topk_weights_.as<float>(), moe_grouped_scratch_,
                        x, M, cfg_.expert_used_count, prep.effective_n_experts, H, cfg_.expert_ffn_size,
                        is_q4 ? nullptr : x);
                } else {
                    kernels::moe_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, gpu_expert_cache_.gate_view(), gpu_expert_cache_.up_view(),
                        prep.slot_ids, moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, cfg_.expert_ffn_size, H);
                    kernels::moe_down_accumulate_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), gpu_expert_cache_.down_view(),
                        prep.slot_ids, moe_topk_weights_.as<float>(),
                        x, M, cfg_.expert_used_count, H, cfg_.expert_ffn_size, is_q4 ? nullptr : x);
                }
                if (do_profile) prof_moe_cpu_ms += prof_dt(t_moe0, prof_mark());
            } else {
                // Zero-copy in-place multi-threaded CPU execution directly on mmap weights!
                q.memcpy(moe_cpu_x_norm_.data(), x_norm, M * H * sizeof(float));
                if (is_q4) {
                    std::fill_n(moe_cpu_out_.data(), M * H, 0.0f);
                } else {
                    q.memcpy(moe_cpu_out_.data(), x, M * H * sizeof(float));
                }
                q.wait_and_throw();

                const float* lut = fp16_lut();
                const std::size_t top_k = cfg_.expert_used_count;
                const std::size_t inter = cfg_.expert_ffn_size;
                const auto* topk_ids = moe_topk_ids_.as<std::int32_t>();
                const auto* topk_w = moe_topk_weights_.as<float>();
                const float* x_in = moe_cpu_x_norm_.data();
                float* x_out = moe_cpu_out_.data();
                float* mid_all = moe_cpu_mid_.data();

                const bool is_g32 = (lw.ffn_gate_exps.dtype == DType::Q4_ARC_G32);
                const std::uint32_t gs = is_g32 ? 32u : 128u;
                const std::uint8_t* g_qs = lw.ffn_gate_exps.q4_qs();
                const auto* g_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_gate_exps.q4_scales());
                const std::uint8_t* u_qs = lw.ffn_up_exps.q4_qs();
                const auto* u_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_up_exps.q4_scales());
                const std::uint8_t* d_qs = lw.ffn_down_exps.q4_qs();
                const auto* d_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_down_exps.q4_scales());

                const std::size_t gu_row_qs = H >> 1;
                const std::size_t gu_row_sc = H / gs;
                const std::size_t gu_exp_qs = inter * gu_row_qs;
                const std::size_t gu_exp_sc = inter * gu_row_sc;
                const std::size_t dn_row_qs = inter >> 1;
                const std::size_t dn_row_sc = inter / gs;
                const std::size_t dn_exp_qs = H * dn_row_qs;
                const std::size_t dn_exp_sc = H * dn_row_sc;

                // Stage A: Expert-grouped dynamic parallel Gate+Up+SwiGLU (keeps each expert hot in L2/L3 during prefill!)
                if (M >= 4) {
                    const std::size_t E = cfg_.expert_count;
                    std::vector<std::uint32_t> counts(E, 0);
                    for (std::size_t mk = 0; mk < M * top_k; ++mk) {
                        const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                        if (e < E) ++counts[e];
                    }
                    std::vector<std::uint32_t> offsets(E + 1, 0);
                    for (std::size_t e = 0; e < E; ++e) offsets[e + 1] = offsets[e] + counts[e];
                    std::vector<std::uint32_t> cur = offsets;
                    std::vector<std::uint32_t> sorted_mk(M * top_k);
                    for (std::size_t mk = 0; mk < M * top_k; ++mk) {
                        const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                        sorted_mk[cur[e]++] = static_cast<std::uint32_t>(mk);
                    }
                    std::vector<std::uint32_t> active_exps;
                    active_exps.reserve(E);
                    for (std::size_t e = 0; e < E; ++e) {
                        if (counts[e] > 0) active_exps.push_back(static_cast<std::uint32_t>(e));
                    }
                    // Each task owns 1 active expert: loads its weights ONCE into L2/L3 for all tokens hitting it!
                    cpu_moe_pool_->parallel_for(active_exps.size(), [&](std::size_t idx) {
                        const std::size_t e = active_exps[idx];
                        const std::uint32_t b0 = offsets[e];
                        const std::uint32_t b1 = offsets[e + 1];
                        const std::uint8_t* eg_qs = g_qs + e * gu_exp_qs;
                        const std::uint16_t* eg_sc = g_sc + e * gu_exp_sc;
                        const std::uint8_t* eu_qs = u_qs + e * gu_exp_qs;
                        const std::uint16_t* eu_sc = u_sc + e * gu_exp_sc;
                        for (std::size_t r = 0; r < inter; ++r) {
                            const std::uint8_t* rg_qs = eg_qs + r * gu_row_qs;
                            const std::uint16_t* rg_sc = eg_sc + r * gu_row_sc;
                            const std::uint8_t* ru_qs = eu_qs + r * gu_row_qs;
                            const std::uint16_t* ru_sc = eu_sc + r * gu_row_sc;
                            for (std::uint32_t s = b0; s < b1; ++s) {
                                const std::size_t mk = sorted_mk[s];
                                const std::size_t m = mk / top_k;
                                const float* xm = x_in + m * H;
                                float vg = 0.0f, vu = 0.0f;
                                if (is_g32) {
                                    dot_q4_gate_up_row_cpu<32>(rg_qs, rg_sc, ru_qs, ru_sc, lut, xm, H, vg, vu);
                                } else {
                                    dot_q4_gate_up_row_cpu<128>(rg_qs, rg_sc, ru_qs, ru_sc, lut, xm, H, vg, vu);
                                }
                                mid_all[mk * inter + r] = (vg / (1.0f + std::exp(-vg))) * vu;
                            }
                        }
                    });

                    // Stage B: Expert-grouped Down + accumulate per output row tile (still zero races on out_m!)
                    constexpr std::size_t kRowTile = 32;
                    const std::size_t row_tiles = (H + kRowTile - 1) / kRowTile;
                    cpu_moe_pool_->parallel_for(row_tiles, [&](std::size_t rt) {
                        const std::size_t r0 = rt * kRowTile;
                        const std::size_t r1 = std::min(r0 + kRowTile, H);
                        for (std::uint32_t e_u : active_exps) {
                            const std::size_t e = e_u;
                            const std::uint32_t b0 = offsets[e];
                            const std::uint32_t b1 = offsets[e + 1];
                            const std::uint8_t* ed_qs = d_qs + e * dn_exp_qs;
                            const std::uint16_t* ed_sc = d_sc + e * dn_exp_sc;
                            for (std::size_t r = r0; r < r1; ++r) {
                                const std::uint8_t* rd_qs = ed_qs + r * dn_row_qs;
                                const std::uint16_t* rd_sc = ed_sc + r * dn_row_sc;
                                for (std::uint32_t s = b0; s < b1; ++s) {
                                    const std::size_t mk = sorted_mk[s];
                                    const std::size_t m = mk / top_k;
                                    const float w = topk_w[mk];
                                    const float* mid_mk = mid_all + mk * inter;
                                    const float vd = is_g32
                                        ? dot_q4_row_cpu<32>(rd_qs, rd_sc, lut, mid_mk, inter)
                                        : dot_q4_row_cpu<128>(rd_qs, rd_sc, lut, mid_mk, inter);
                                    x_out[m * H + r] += w * vd;
                                }
                            }
                        }
                    });
                } else {
                    constexpr std::size_t kGateTile = 64;
                    const std::size_t gate_tiles = (inter + kGateTile - 1) / kGateTile;
                    cpu_moe_pool_->parallel_for(M * top_k * gate_tiles, [&](std::size_t task_id) {
                        const std::size_t mk = task_id / gate_tiles;
                        const std::size_t r0 = (task_id % gate_tiles) * kGateTile;
                        const std::size_t r1 = std::min(r0 + kGateTile, inter);
                        const std::size_t m = mk / top_k;
                        const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                        const float* xm = x_in + m * H;
                        float* mid_mk = mid_all + mk * inter;
                        const std::uint8_t* eg_qs = g_qs + e * gu_exp_qs;
                        const std::uint16_t* eg_sc = g_sc + e * gu_exp_sc;
                        const std::uint8_t* eu_qs = u_qs + e * gu_exp_qs;
                        const std::uint16_t* eu_sc = u_sc + e * gu_exp_sc;
                        for (std::size_t r = r0; r < r1; ++r) {
                            float vg = 0.0f, vu = 0.0f;
                            if (is_g32) {
                                dot_q4_gate_up_row_cpu<32>(
                                    eg_qs + r * gu_row_qs, eg_sc + r * gu_row_sc,
                                    eu_qs + r * gu_row_qs, eu_sc + r * gu_row_sc, lut, xm, H, vg, vu);
                            } else {
                                dot_q4_gate_up_row_cpu<128>(
                                    eg_qs + r * gu_row_qs, eg_sc + r * gu_row_sc,
                                    eu_qs + r * gu_row_qs, eu_sc + r * gu_row_sc, lut, xm, H, vg, vu);
                            }
                            mid_mk[r] = (vg / (1.0f + std::exp(-vg))) * vu;
                        }
                    });

                    constexpr std::size_t kRowTile = 32;
                    const std::size_t row_tiles = (H + kRowTile - 1) / kRowTile;
                    cpu_moe_pool_->parallel_for(M * row_tiles, [&](std::size_t mt) {
                        const std::size_t m = mt / row_tiles;
                        const std::size_t r0 = (mt % row_tiles) * kRowTile;
                        const std::size_t r1 = std::min(r0 + kRowTile, H);
                        float* out_m = x_out + m * H;
                        for (std::size_t k = 0; k < top_k; ++k) {
                            const std::size_t mk = m * top_k + k;
                            const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                            const float w = topk_w[mk];
                            const float* mid_mk = mid_all + mk * inter;
                            const std::uint8_t* ed_qs = d_qs + e * dn_exp_qs;
                            const std::uint16_t* ed_sc = d_sc + e * dn_exp_sc;
                            for (std::size_t r = r0; r < r1; ++r) {
                                const float vd = is_g32
                                    ? dot_q4_row_cpu<32>(ed_qs + r * dn_row_qs, ed_sc + r * dn_row_sc, lut, mid_mk, inter)
                                    : dot_q4_row_cpu<128>(ed_qs + r * dn_row_qs, ed_sc + r * dn_row_sc, lut, mid_mk, inter);
                                out_m[r] += w * vd;
                            }
                        }
                    });
                }

                q.memcpy(x, moe_cpu_out_.data(), M * H * sizeof(float));
                if (do_profile) prof_moe_cpu_ms += prof_dt(t_moe0, prof_mark());
            }

            // 2) Optional shared expert with sigmoid scalar gate accumulated into x
            const auto t_sh0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            if (has_shexp) {
                if (!fuse_shexp) {
                    if (M <= 8 && is_q8_dtype(lw.ffn_gate_shexp.dtype) && is_q8_dtype(lw.ffn_up_shexp.dtype)) {
                        kernels::gate_up_swiglu_q8_arc_f32(
                            q, x_norm, lw.ffn_gate_shexp, lw.ffn_up_shexp, ffn_gate, M, sh_I, H);
                    } else {
                        linear_f32(q, x_norm, lw.ffn_gate_shexp, ffn_gate, M, sh_I, H);
                        linear_f32(q, x_norm, lw.ffn_up_shexp, ffn_up, M, sh_I, H);
                        kernels::swiglu_f32(q, ffn_gate, ffn_up, ffn_gate, M * sh_I);
                    }
                }
                linear_f32(q, ffn_gate, lw.ffn_down_shexp, moe_shexp_out_.as<float>(), M, H, sh_I);
                kernels::moe_add_gated_shared_expert_f32(
                    q, x_norm, lw.ffn_gate_inp_shexp.ptr<float>(),
                    moe_shexp_out_.as<float>(), x, M, H);
            }
            if (is_q4) {
                kernels::hc_post_combine_f32(q, res_hc, x, hc_inject, M, hc, H);
            }
            if (do_profile) prof_shexp_ms += prof_dt(t_sh0, prof_mark());
        } else if (M == 1 && is_q4_dtype(lw.ffn_gate.dtype) && is_q4_dtype(lw.ffn_up.dtype)) {
            kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                q, x, lw.post_attn_norm.ptr<float>(), lw.ffn_gate, lw.ffn_up,
                ffn_gate, I, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, ffn_gate, lw.ffn_down, x, 1, H, I, x);
        } else {
            kernels::rmsnorm_f32(q, x, lw.post_attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
            linear_f32(q, x_norm, lw.ffn_gate, ffn_gate, M, I, H);
            linear_f32(q, x_norm, lw.ffn_up, ffn_up, M, I, H);
            kernels::swiglu_f32(q, ffn_gate, ffn_up, ffn_gate, M * I);
            linear_f32(q, ffn_gate, lw.ffn_down, x, M, H, I, x);
        }
    }

    state.advance(M);

    // 3. Final RMSNorm / mHC Head + LM Head (-> zero-copy Shared logits_buf_)
    const auto t_lm0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
    if (compute_logits) {
        if (is_q4) {
            if (all_token_logits && M > 1) {
                run_hc_mix(res_hc, output_hc_norm_, TensorView{}, output_hc_down_, output_hc_up_, x_norm, nullptr, M);
                linear_f32(q, x_norm, output_w_, logits_buf_.as<float>(), M, cfg_.vocab_size, H);
            } else {
                const float* res_last = res_hc + (M - 1) * hc_dim;
                run_hc_mix(res_last, output_hc_norm_, TensorView{}, output_hc_down_, output_hc_up_, x_norm, nullptr, 1);
                linear_f32(q, x_norm, output_w_, logits_buf_.as<float>(), 1, cfg_.vocab_size, H);
            }
        } else if (all_token_logits && M > 1) {
            kernels::rmsnorm_f32(q, x, output_norm_.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
            linear_f32(q, x_norm, output_w_, logits_buf_.as<float>(), M, cfg_.vocab_size, H);
        } else {
            const float* x_last = x + (M - 1) * H;
            if (is_q4_dtype(output_w_.dtype)) {
                kernels::rmsnorm_gemv_q4_arc_f32(
                    q, x_last, output_norm_.ptr<float>(), output_w_,
                    logits_buf_.as<float>(), cfg_.vocab_size, H, cfg_.rms_eps, 0.0f);
            } else {
                kernels::rmsnorm_f32(q, x_last, output_norm_.ptr<float>(), x_norm, 1, H, cfg_.rms_eps);
                linear_f32(q, x_norm, output_w_, logits_buf_.as<float>(), 1, cfg_.vocab_size, H);
            }
        }
    }

    if (do_profile || !compute_logits) {
        q.wait_and_throw();
    }
    if (do_profile) {
        const double lm_ms = prof_dt(t_lm0, std::chrono::steady_clock::now());
        std::ostringstream ps;
        ps << "M=" << M << " | Attn/SSM=" << prof_attn_ms << "ms | MoE_GPU=" << prof_moe_gpu_ms
           << (gpu_expert_cache_.enabled() ? "ms | MoE_Cache=" : "ms | MoE_CPU=") << prof_moe_cpu_ms
           << "ms | ShExp=" << prof_shexp_ms << "ms | LMHead=" << lm_ms << "ms";
        if (gpu_expert_cache_.enabled()) {
            ps << " | CacheHit=" << static_cast<int>(gpu_expert_cache_.hit_rate() * 100.0)
               << "% (" << gpu_expert_cache_.hits() << "/"
               << (gpu_expert_cache_.hits() + gpu_expert_cache_.misses()) << ")";
        }
        log_msg(LogLevel::Info, "profile", ps.str());
    }
}

void Qwen35Model::forward_chunk_gemma4(
    const std::int32_t* token_ids,
    std::size_t M,
    HybridSequenceState& state,
    bool compute_logits,
    bool all_token_logits) {
    sycl::queue& q = ctx_.queue();
    const std::size_t start_pos = state.seq_len();
    if (start_pos + M > state.config().max_seq_len) {
        throw std::runtime_error("Sequence length exceeds HybridSequenceState max_seq_len.");
    }

    auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
    auto* pos_ptr = pos_buf_.as<std::int32_t>();
    for (std::size_t t = 0; t < M; ++t) {
        tok_ptr[t] = token_ids[t];
        pos_ptr[t] = static_cast<std::int32_t>(start_pos + t);
    }

    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();
    float* gemma_res = gemma_res_buf_.as<float>();
    float* q_buf = q_or_qkv_buf_.as<float>();
    float* kv_base = kv_or_z_buf_.as<float>();
    float* attn_out = attn_out_buf_.as<float>();
    float* ffn_gate = ffn_gate_buf_.as<float>();
    float* ffn_up = ffn_up_buf_.as<float>();
    float* shexp_out = cfg_.is_moe() ? moe_shexp_out_.as<float>() : nullptr;

    const std::size_t H = cfg_.hidden_size;
    const std::size_t I = cfg_.intermediate_size;
    const std::size_t max_kv_dim = std::max(
        cfg_.n_kv_heads * cfg_.attn_head_dim,
        cfg_.n_kv_heads_swa * cfg_.attn_head_dim_swa);
    const float embd_scale = std::sqrt(static_cast<float>(H));
    const float inv_sqrt_h = 1.0f / embd_scale;

    // 1. Token embeddings * sqrt(hidden_size)
    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(token_ids, token_embd_, host_x, M, H);
        q.memcpy(x, host_x, M * H * sizeof(float));
    } else {
        embedding_lookup_f32(q, tok_ptr, token_embd_, x, M, H);
    }
    kernels::scale_f32(q, x, x, M * H, embd_scale);
    state.append_tokens(token_ids, M);

    static const bool do_profile = env_flag_set("IEARC_PROFILE");
    double prof_attn_ms = 0.0, prof_mlp_ms = 0.0, prof_moe_ms = 0.0;
    auto prof_mark = [&]() {
        q.wait_and_throw();
        return std::chrono::steady_clock::now();
    };
    auto prof_dt = [](auto t0, auto t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const auto t_attn0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};

        const bool swa = lw.is_swa;
        const std::size_t hd = swa ? cfg_.attn_head_dim_swa : cfg_.attn_head_dim;
        const std::size_t n_kv = swa ? cfg_.n_kv_heads_swa : cfg_.n_kv_heads;
        const std::size_t r_dim = swa ? cfg_.rope_dim_swa : cfg_.rope_dim;
        const float r_base = swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;
        const float* r_freqs = (!swa && rope_freqs_.data != nullptr) ? rope_freqs_.ptr<float>() : nullptr;
        const std::size_t swa_w = swa ? cfg_.sliding_window : 0;
        const std::size_t kv_ring = swa ? state.config().swa_ring_size : 0;
        const std::size_t q_dim = cfg_.n_q_heads * hd;
        const std::size_t cur_kv_dim = n_kv * hd;

        float* k_buf = kv_base;
        float* v_buf = kv_base + M * max_kv_dim;

        // Attention block (fused RMSNorm+QKV on M=1 -> Q/K norms + RoPE + weightless V-norm -> GQA -> Wo -> fused post-norm + residual)
        const float* v_src = k_buf;
        const bool fuse_qkv_m1 =
            (M == 1) && is_q4_dtype(lw.attn_q.dtype) && lw.attn_k.dtype == lw.attn_q.dtype &&
            (!lw.has_attn_v || lw.attn_v.dtype == lw.attn_q.dtype);
        if (fuse_qkv_m1) {
            kernels::rmsnorm_qkv_q4_arc_f32(
                q, x, lw.attn_norm.ptr<float>(), lw.attn_q, lw.attn_k,
                lw.has_attn_v ? &lw.attn_v : nullptr,
                q_buf, k_buf, lw.has_attn_v ? v_buf : nullptr,
                q_dim, cur_kv_dim, lw.has_attn_v ? cur_kv_dim : 0, H, cfg_.rms_eps, 0.0f);
            if (lw.has_attn_v) v_src = v_buf;
        } else {
            kernels::rmsnorm_f32(q, x, lw.attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
            linear_f32(q, x_norm, lw.attn_q, q_buf, M, q_dim, H);
            linear_f32(q, x_norm, lw.attn_k, k_buf, M, cur_kv_dim, H);
            if (lw.has_attn_v) {
                linear_f32(q, x_norm, lw.attn_v, v_buf, M, cur_kv_dim, H);
                v_src = v_buf;
            }
        }

        kernels::partial_rope_f32(
            q, q_buf, lw.attn_q_norm.ptr<float>(), q_buf, pos_ptr,
            M, cfg_.n_q_heads, hd, r_dim, r_base, cfg_.rms_eps, 0.0f, hd, nullptr, r_freqs);

        kernels::rope_and_kv_write_fp16(
            q, k_buf, v_src, lw.attn_k_norm.ptr<float>(),
            state.k_cache(l), state.v_cache(l), pos_ptr,
            M, n_kv, hd, r_dim, r_base, cfg_.rms_eps, 0.0f, nullptr, r_freqs,
            /*v_weightless_norm=*/true, kv_ring);

        kernels::attention_gqa_causal_f32(
            q, q_buf, nullptr, state.k_cache(l), state.v_cache(l), attn_out, pos_ptr,
            M, cfg_.n_q_heads, n_kv, hd, /*scale=*/1.0f, hd, 0,
            (M == 1) ? &flash_scratch_ : nullptr,
            start_pos + M,
            nullptr, nullptr, 0, 4,
            swa_w, kv_ring);

        linear_f32(q, attn_out, lw.attn_output, x_norm, M, H, q_dim, nullptr);
        kernels::rmsnorm_add_residual_f32(q, x_norm, lw.post_attn_norm.ptr<float>(), x, gemma_res, M, H, cfg_.rms_eps);

        if (do_profile) prof_attn_ms += prof_dt(t_attn0, prof_mark());

        // Dual Parallel FFN: Shared Dense GeGLU MLP + 128x8 MoE GeGLU (both operate on gemma_res!)
        if (cfg_.is_moe()) {
            const auto t_mlp0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            // Path A: Shared Dense MLP -> shexp_out (fused RMSNorm+Gate+Up+GeGLU on M=1!)
            if (M == 1 && is_q4_dtype(lw.ffn_gate.dtype) && lw.ffn_gate.dtype == lw.ffn_up.dtype) {
                kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                    q, gemma_res, lw.ffn_norm.ptr<float>(), lw.ffn_gate, lw.ffn_up,
                    ffn_gate, I, H, cfg_.rms_eps, 0.0f, /*use_geglu=*/true);
            } else {
                kernels::rmsnorm_f32(q, gemma_res, lw.ffn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
                linear_f32(q, x_norm, lw.ffn_gate, ffn_gate, M, I, H);
                linear_f32(q, x_norm, lw.ffn_up, ffn_up, M, I, H);
                kernels::geglu_f32(q, ffn_gate, ffn_up, ffn_gate, M * I);
            }
            linear_f32(q, ffn_gate, lw.ffn_down, x_norm, M, H, I, nullptr);
            kernels::rmsnorm_f32(q, x_norm, lw.post_ffw_norm_1.ptr<float>(), shexp_out, M, H, cfg_.rms_eps);
            if (do_profile) prof_mlp_ms += prof_dt(t_mlp0, prof_mark());

            const auto t_moe0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            // Path B: MoE Router on gemma_res -> weightless_rmsnorm(gemma_res) * (1/sqrt(H)) * gate_inp.scale
            kernels::rmsnorm_scale_mul_f32(
                q, gemma_res, lw.ffn_gate_inp_scale.ptr<float>(), x_norm, M, H, cfg_.rms_eps, inv_sqrt_h);
            kernels::moe_router_topk_f32(
                q, x_norm, lw.ffn_gate_inp.ptr<float>(),
                moe_topk_ids_.as<std::int32_t>(), moe_topk_weights_.as<float>(),
                M, H, cfg_.expert_count, cfg_.expert_used_count, /*norm_topk_prob=*/true,
                moe_router_logits_.as<float>(), lw.ffn_down_exps_scale.ptr<float>());

            // Expert input norm on gemma_res
            kernels::rmsnorm_f32(q, gemma_res, lw.pre_ffw_norm_2.ptr<float>(), x_norm, M, H, cfg_.rms_eps);

            if (!lw.moe_mmap_backed) {
                if (M >= 4 && cfg_.expert_count <= 2048) {
                    kernels::moe_group_tokens_by_expert(
                        q, moe_topk_ids_.as<std::int32_t>(), M, cfg_.expert_used_count,
                        cfg_.expert_count, moe_grouped_scratch_);
                    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps,
                        moe_grouped_scratch_, moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, cfg_.expert_count, cfg_.expert_ffn_size, H,
                        /*use_geglu=*/true);
                    kernels::moe_grouped_down_scatter_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), lw.ffn_down_exps,
                        moe_topk_weights_.as<float>(), moe_grouped_scratch_,
                        x, M, cfg_.expert_used_count, cfg_.expert_count, H, cfg_.expert_ffn_size,
                        nullptr);
                } else {
                    kernels::moe_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps,
                        moe_topk_ids_.as<std::int32_t>(), moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, cfg_.expert_ffn_size, H, /*use_geglu=*/true);
                    kernels::moe_down_accumulate_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), lw.ffn_down_exps,
                        moe_topk_ids_.as<std::int32_t>(), moe_topk_weights_.as<float>(),
                        x, M, cfg_.expert_used_count, H, cfg_.expert_ffn_size, nullptr);
                }
            } else if (gpu_expert_cache_.enabled()) {
                q.wait_and_throw();
                const auto prep = gpu_expert_cache_.prepare_layer(
                    q, l, lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
                    moe_topk_ids_.as<std::int32_t>(), M, cfg_.expert_used_count);
                if (M >= 4 && prep.effective_n_experts <= 2048) {
                    kernels::moe_group_tokens_by_expert(
                        q, prep.slot_ids, M, cfg_.expert_used_count,
                        prep.effective_n_experts, moe_grouped_scratch_);
                    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, gpu_expert_cache_.gate_view(), gpu_expert_cache_.up_view(),
                        moe_grouped_scratch_, moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, prep.effective_n_experts, cfg_.expert_ffn_size, H,
                        /*use_geglu=*/true);
                    kernels::moe_grouped_down_scatter_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), gpu_expert_cache_.down_view(),
                        moe_topk_weights_.as<float>(), moe_grouped_scratch_,
                        x, M, cfg_.expert_used_count, prep.effective_n_experts, H, cfg_.expert_ffn_size,
                        nullptr);
                } else {
                    kernels::moe_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, gpu_expert_cache_.gate_view(), gpu_expert_cache_.up_view(),
                        prep.slot_ids, moe_mid_buf_.as<float>(),
                        M, cfg_.expert_used_count, cfg_.expert_ffn_size, H, /*use_geglu=*/true);
                    kernels::moe_down_accumulate_q4_arc_f32(
                        q, moe_mid_buf_.as<float>(), gpu_expert_cache_.down_view(),
                        prep.slot_ids, moe_topk_weights_.as<float>(),
                        x, M, cfg_.expert_used_count, H, cfg_.expert_ffn_size, nullptr);
                }
            } else {
                // Zero-copy CPU fallback for MoE spillover (with exact gelu_pytorch_tanh)
                q.memcpy(moe_cpu_x_norm_.data(), x_norm, M * H * sizeof(float));
                std::fill_n(moe_cpu_out_.data(), M * H, 0.0f);
                q.wait_and_throw();

                const float* lut = fp16_lut();
                const std::size_t top_k = cfg_.expert_used_count;
                const std::size_t inter = cfg_.expert_ffn_size;
                const auto* topk_ids = moe_topk_ids_.as<std::int32_t>();
                const auto* topk_w = moe_topk_weights_.as<float>();
                const float* x_in = moe_cpu_x_norm_.data();
                float* x_out = moe_cpu_out_.data();
                float* mid_all = moe_cpu_mid_.data();

                const bool is_g32 = (lw.ffn_gate_exps.dtype == DType::Q4_ARC_G32);
                const std::uint32_t gs = is_g32 ? 32u : 128u;
                const std::uint8_t* g_qs = lw.ffn_gate_exps.q4_qs();
                const auto* g_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_gate_exps.q4_scales());
                const std::uint8_t* u_qs = lw.ffn_up_exps.q4_qs();
                const auto* u_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_up_exps.q4_scales());
                const std::uint8_t* d_qs = lw.ffn_down_exps.q4_qs();
                const auto* d_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_down_exps.q4_scales());

                const std::size_t gu_row_qs = H >> 1;
                const std::size_t gu_row_sc = H / gs;
                const std::size_t gu_exp_qs = inter * gu_row_qs;
                const std::size_t gu_exp_sc = inter * gu_row_sc;
                const std::size_t dn_row_qs = inter >> 1;
                const std::size_t dn_row_sc = inter / gs;
                const std::size_t dn_exp_qs = H * dn_row_qs;
                const std::size_t dn_exp_sc = H * dn_row_sc;

                constexpr std::size_t kGateTile = 64;
                const std::size_t gate_tiles = (inter + kGateTile - 1) / kGateTile;
                cpu_moe_pool_->parallel_for(M * top_k * gate_tiles, [&](std::size_t task_id) {
                    const std::size_t mk = task_id / gate_tiles;
                    const std::size_t r0 = (task_id % gate_tiles) * kGateTile;
                    const std::size_t r1 = std::min(r0 + kGateTile, inter);
                    const std::size_t m = mk / top_k;
                    const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                    const float* xm = x_in + m * H;
                    float* mid_mk = mid_all + mk * inter;
                    const std::uint8_t* eg_qs = g_qs + e * gu_exp_qs;
                    const std::uint16_t* eg_sc = g_sc + e * gu_exp_sc;
                    const std::uint8_t* eu_qs = u_qs + e * gu_exp_qs;
                    const std::uint16_t* eu_sc = u_sc + e * gu_exp_sc;
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    for (std::size_t r = r0; r < r1; ++r) {
                        float vg = 0.0f, vu = 0.0f;
                        if (is_g32) {
                            dot_q4_gate_up_row_cpu<32>(
                                eg_qs + r * gu_row_qs, eg_sc + r * gu_row_sc,
                                eu_qs + r * gu_row_qs, eu_sc + r * gu_row_sc, lut, xm, H, vg, vu);
                        } else {
                            dot_q4_gate_up_row_cpu<128>(
                                eg_qs + r * gu_row_qs, eg_sc + r * gu_row_sc,
                                eu_qs + r * gu_row_qs, eu_sc + r * gu_row_sc, lut, xm, H, vg, vu);
                        }
                        const float gelu_g = 0.5f * vg * (1.0f + std::tanh(kSqrt2OverPi * (vg + 0.044715f * vg * vg * vg)));
                        mid_mk[r] = gelu_g * vu;
                    }
                });

                constexpr std::size_t kRowTile = 32;
                const std::size_t row_tiles = (H + kRowTile - 1) / kRowTile;
                cpu_moe_pool_->parallel_for(M * row_tiles, [&](std::size_t mt) {
                    const std::size_t m = mt / row_tiles;
                    const std::size_t r0 = (mt % row_tiles) * kRowTile;
                    const std::size_t r1 = std::min(r0 + kRowTile, H);
                    float* out_m = x_out + m * H;
                    for (std::size_t k = 0; k < top_k; ++k) {
                        const std::size_t mk = m * top_k + k;
                        const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                        const float w = topk_w[mk];
                        const float* mid_mk = mid_all + mk * inter;
                        const std::uint8_t* ed_qs = d_qs + e * dn_exp_qs;
                        const std::uint16_t* ed_sc = d_sc + e * dn_exp_sc;
                        for (std::size_t r = r0; r < r1; ++r) {
                            const float vd = is_g32
                                ? dot_q4_row_cpu<32>(ed_qs + r * dn_row_qs, ed_sc + r * dn_row_sc, lut, mid_mk, inter)
                                : dot_q4_row_cpu<128>(ed_qs + r * dn_row_qs, ed_sc + r * dn_row_sc, lut, mid_mk, inter);
                            out_m[r] += w * vd;
                        }
                    }
                });
                q.memcpy(x, moe_cpu_out_.data(), M * H * sizeof(float));
            }

            kernels::rmsnorm_add_residual_f32(
                q, x, lw.post_ffw_norm_2.ptr<float>(), shexp_out, x_norm, M, H, cfg_.rms_eps);
            if (do_profile) prof_moe_ms += prof_dt(t_moe0, prof_mark());
        } else {
            if (M == 1 && is_q4_dtype(lw.ffn_gate.dtype) && lw.ffn_gate.dtype == lw.ffn_up.dtype) {
                kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                    q, gemma_res, lw.ffn_norm.ptr<float>(), lw.ffn_gate, lw.ffn_up,
                    ffn_gate, I, H, cfg_.rms_eps, 0.0f, /*use_geglu=*/true);
            } else {
                kernels::rmsnorm_f32(q, gemma_res, lw.ffn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps);
                linear_f32(q, x_norm, lw.ffn_gate, ffn_gate, M, I, H);
                linear_f32(q, x_norm, lw.ffn_up, ffn_up, M, I, H);
                kernels::geglu_f32(q, ffn_gate, ffn_up, ffn_gate, M * I);
            }
            linear_f32(q, ffn_gate, lw.ffn_down, x_norm, M, H, I, nullptr);
        }

        // Fused Post-FFW norm + residual add + optional layer_output_scale -> x
        kernels::rmsnorm_add_and_scale_dev_f32(
            q, x_norm, lw.post_ffw_norm.ptr<float>(), gemma_res,
            (lw.layer_output_scale.data != nullptr) ? lw.layer_output_scale.ptr<float>() : nullptr,
            x, M, H, cfg_.rms_eps);
    }

    state.advance(M);

    // Final RMSNorm + tied LM Head + Logit Softcapping
    // Always capture post-output_norm hidden state(s) into last_hidden_buf_ for Gemma 4 MTP Assistant!
    const auto t_lm0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
    if (compute_logits) {
        const std::size_t n_logit_rows = (all_token_logits && M > 1) ? M : 1;
        float* last_h = last_hidden_buf_.as<float>();
        if (all_token_logits && M > 1) {
            kernels::rmsnorm_f32(q, x, output_norm_.ptr<float>(), last_h, M, H, cfg_.rms_eps);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), M, cfg_.vocab_size, H);
        } else {
            const float* x_last = x + (M - 1) * H;
            kernels::rmsnorm_f32(q, x_last, output_norm_.ptr<float>(), last_h, 1, H, cfg_.rms_eps);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), 1, cfg_.vocab_size, H);
        }
        if (cfg_.final_logit_softcapping > 0.0f) {
            kernels::softcap_tanh_f32(
                q, logits_buf_.as<float>(), n_logit_rows * cfg_.vocab_size, cfg_.final_logit_softcapping);
        }
    }

    if (do_profile || !compute_logits) {
        q.wait_and_throw();
    }
    if (do_profile) {
        const double lm_ms = prof_dt(t_lm0, std::chrono::steady_clock::now());
        std::ostringstream ps;
        ps << "Gemma4 M=" << M << " | Attn=" << prof_attn_ms << "ms | ShMLP=" << prof_mlp_ms
           << "ms | MoE=" << prof_moe_ms << "ms | LMHead=" << lm_ms << "ms";
        log_msg(LogLevel::Info, "profile", ps.str());
    }
}

void Qwen35Model::forward_chunk_gpt_oss(
    const std::int32_t* token_ids,
    std::size_t M,
    HybridSequenceState& state,
    bool compute_logits,
    bool all_token_logits) {
    sycl::queue& q = ctx_.queue();
    const std::size_t start_pos = state.seq_len();
    if (start_pos + M > state.config().max_seq_len) {
        throw std::runtime_error("Sequence length exceeds HybridSequenceState max_seq_len.");
    }

    auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
    auto* pos_ptr = pos_buf_.as<std::int32_t>();
    for (std::size_t t = 0; t < M; ++t) {
        tok_ptr[t] = token_ids[t];
        pos_ptr[t] = static_cast<std::int32_t>(start_pos + t);
    }

    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();
    float* q_buf = q_or_qkv_buf_.as<float>();
    float* kv_buf = kv_or_z_buf_.as<float>();
    float* attn_out = attn_out_buf_.as<float>();

    const std::size_t H = cfg_.hidden_size;
    const std::size_t n_q_heads = cfg_.n_q_heads;
    const std::size_t n_kv_heads = cfg_.n_kv_heads;
    const std::size_t head_dim = cfg_.attn_head_dim;
    const std::size_t q_dim = n_q_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float* yarn_inv_freqs =
        yarn_inv_freqs_buf_.valid() ? yarn_inv_freqs_buf_.as<float>() : nullptr;
    const float yarn_mscale = cfg_.yarn_mscale;
    const std::size_t top_k = cfg_.expert_used_count;
    const std::size_t inter = cfg_.expert_ffn_size;
    const std::size_t n_experts = cfg_.expert_count;

    // 1. Token embeddings -> x[M, H]
    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(token_ids, token_embd_, host_x, M, H);
        q.memcpy(x, host_x, M * H * sizeof(float));
    } else {
        embedding_lookup_f32(q, tok_ptr, token_embd_, x, M, H);
    }

    static const bool do_profile = env_flag_set("IEARC_PROFILE");
    double prof_attn_ms = 0.0, prof_moe_ms = 0.0;
    auto prof_mark = [&]() {
        q.wait_and_throw();
        return std::chrono::steady_clock::now();
    };
    auto prof_dt = [](auto t0, auto t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const auto t_a0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};

        // 1. Pre-Attention RMSNorm (standard weight, offset = 0.0f, eps = 1e-5)
        kernels::rmsnorm_f32(q, x, lw.attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps, 0.0f);

        // 2. Q / K / V projections + biases
        float* k_buf = kv_buf;
        float* v_buf = kv_buf + M * kv_dim;
        linear_f32(q, x_norm, lw.attn_q, q_buf, M, q_dim, H);
        kernels::add_bias_f32(q, q_buf, lw.attn_q_bias.ptr<float>(), M, q_dim);
        linear_f32(q, x_norm, lw.attn_k, k_buf, M, kv_dim, H);
        kernels::add_bias_f32(q, k_buf, lw.attn_k_bias.ptr<float>(), M, kv_dim);
        linear_f32(q, x_norm, lw.attn_v, v_buf, M, kv_dim, H);
        kernels::add_bias_f32(q, v_buf, lw.attn_v_bias.ptr<float>(), M, kv_dim);

        // 3. YaRN NeoX RoPE (no Q/K RMSNorm!) + FP16 KV Cache write (ring buffer on SWA layers)
        const std::size_t swa_w = lw.is_swa ? cfg_.sliding_window : 0;
        const std::size_t kv_ring = lw.is_swa ? state.config().swa_ring_size : 0;
        kernels::partial_rope_f32(
            q, q_buf, /*head_norm_w=*/nullptr, q_buf, pos_ptr,
            M, n_q_heads, head_dim, cfg_.rope_dim, cfg_.rope_freq_base,
            cfg_.rms_eps, 0.0f, head_dim, nullptr, nullptr, yarn_inv_freqs, yarn_mscale);
        kernels::rope_and_kv_write_fp16(
            q, k_buf, v_buf, /*k_norm_w=*/nullptr,
            state.k_cache(l), state.v_cache(l), pos_ptr,
            M, n_kv_heads, head_dim, cfg_.rope_dim, cfg_.rope_freq_base,
            cfg_.rms_eps, 0.0f, nullptr, nullptr, /*v_weightless_norm=*/false,
            kv_ring, yarn_inv_freqs, yarn_mscale);

        // 4. Causal GQA Attention with Alternating SWA (W=128) + Learned Per-Head Sinks
        kernels::attention_gqa_causal_f32(
            q, q_buf, /*out_gate=*/nullptr, state.k_cache(l), state.v_cache(l), attn_out,
            pos_ptr, M, n_q_heads, n_kv_heads, head_dim, attn_scale,
            head_dim, 0, &flash_scratch_, start_pos + M,
            nullptr, nullptr, 0, 4, swa_w, kv_ring, lw.attn_sinks.ptr<float>());

        // 5. Output projection + residual + wo_bias -> x
        linear_f32(q, attn_out, lw.attn_output, x, M, H, q_dim, /*residual=*/x);
        kernels::add_bias_f32(q, x, lw.attn_output_bias.ptr<float>(), M, H);
        if (do_profile) prof_attn_ms += prof_dt(t_a0, prof_mark());

        // 6. Post-Attention RMSNorm + GPT-OSS MoE (Router bias -> Top-4 -> Softmax -> Clamped OAI SwiGLU + Biases)
        const auto t_m0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
        kernels::rmsnorm_f32(q, x, lw.post_attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps, 0.0f);

        auto* topk_ids = moe_topk_ids_.as<std::int32_t>();
        auto* topk_w = moe_topk_weights_.as<float>();
        auto* moe_mid = moe_mid_buf_.as<float>();
        kernels::moe_router_topk_f32(
            q, x_norm, lw.ffn_gate_inp.ptr<float>(), topk_ids, topk_w,
            M, H, n_experts, top_k, /*norm_topk_prob=*/false,
            moe_router_logits_.as<float>(), /*per_expert_scale=*/nullptr,
            lw.ffn_gate_inp_bias.ptr<float>(), /*softmax_after_topk=*/true);

        const float* bg = lw.ffn_gate_exps_bias.ptr<float>();
        const float* bu = lw.ffn_up_exps_bias.ptr<float>();
        const float* bd = lw.ffn_down_exps_bias.ptr<float>();

        if (!lw.moe_mmap_backed) {
            if (M >= 4) {
                kernels::moe_group_tokens_by_expert(q, topk_ids, M, top_k, n_experts, moe_grouped_scratch_);
                kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                    q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps, moe_grouped_scratch_,
                    moe_mid, M, top_k, n_experts, inter, H,
                    /*use_geglu=*/false, /*use_oai_swiglu=*/true, bg, bu);
                kernels::moe_grouped_down_scatter_q4_arc_f32(
                    q, moe_mid, lw.ffn_down_exps, topk_w, moe_grouped_scratch_,
                    x, M, top_k, n_experts, H, inter, /*residual=*/x, bd);
            } else {
                kernels::moe_gate_up_swiglu_q4_arc_f32(
                    q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps, topk_ids,
                    moe_mid, M, top_k, inter, H,
                    /*use_geglu=*/false, /*use_oai_swiglu=*/true, bg, bu);
                kernels::moe_down_accumulate_q4_arc_f32(
                    q, moe_mid, lw.ffn_down_exps, topk_ids, topk_w,
                    x, M, top_k, H, inter, /*residual=*/x, bd);
            }
        } else {
            // Host fallback if run on <12 GiB VRAM GPUs
            throw std::runtime_error("GPT-OSS-20B requires GPU-resident MoE weights (~11.2 GiB VRAM).");
        }
        if (do_profile) prof_moe_ms += prof_dt(t_m0, prof_mark());
    }

    state.advance(M);

    // Final RMSNorm + LM Head
    const auto t_lm0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
    if (compute_logits) {
        float* last_h = last_hidden_buf_.as<float>();
        if (all_token_logits && M > 1) {
            kernels::rmsnorm_f32(q, x, output_norm_.ptr<float>(), last_h, M, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), M, cfg_.vocab_size, H);
        } else {
            const float* x_last = x + (M - 1) * H;
            kernels::rmsnorm_f32(q, x_last, output_norm_.ptr<float>(), last_h, 1, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), 1, cfg_.vocab_size, H);
        }
    }

    if (do_profile || !compute_logits) {
        q.wait_and_throw();
    }
    if (do_profile) {
        const double lm_ms = prof_dt(t_lm0, std::chrono::steady_clock::now());
        std::ostringstream ps;
        ps << "GPT-OSS M=" << M << " | Attn=" << prof_attn_ms << "ms | MoE=" << prof_moe_ms
           << "ms | LMHead=" << lm_ms << "ms";
        log_msg(LogLevel::Info, "profile", ps.str());
    }
}

void Qwen35Model::forward_chunk_deepseek2(
    const std::int32_t* token_ids,
    std::size_t M,
    HybridSequenceState& state,
    bool compute_logits,
    bool all_token_logits) {
    sycl::queue& q = ctx_.queue();
    const std::size_t start_pos = state.seq_len();
    if (start_pos + M > state.config().max_seq_len) {
        throw std::runtime_error("Sequence length exceeds HybridSequenceState max_seq_len.");
    }

    auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
    auto* pos_ptr = pos_buf_.as<std::int32_t>();
    for (std::size_t t = 0; t < M; ++t) {
        tok_ptr[t] = token_ids[t];
        pos_ptr[t] = static_cast<std::int32_t>(start_pos + t);
    }

    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();
    float* q_a = mla_q_a_buf_.as<float>();
    float* q_raw = q_or_qkv_buf_.as<float>();
    float* q_abs = mla_q_abs_buf_.as<float>();
    float* kv_raw = kv_or_z_buf_.as<float>();
    float* attn_lat = mla_attn_lat_buf_.as<float>();
    float* attn_out = attn_out_buf_.as<float>();
    float* ffn_gate = ffn_gate_buf_.as<float>();
    float* ffn_up = ffn_up_buf_.as<float>();

    const std::size_t H = cfg_.hidden_size;
    const std::size_t I = cfg_.intermediate_size;
    const std::size_t n_heads = cfg_.n_q_heads;
    const std::size_t q_rank = cfg_.q_lora_rank;
    const std::size_t kv_rank = cfg_.kv_lora_rank;
    const std::size_t rope_dim = cfg_.rope_dim;
    const std::size_t head_k_mla = cfg_.attn_head_dim_mla_k;
    const std::size_t head_v_mla = cfg_.attn_head_dim_mla_v;
    const std::size_t nope_dim = head_k_mla - rope_dim;
    const std::size_t k_dim = kv_rank + rope_dim;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_k_mla));
    const std::size_t top_k = cfg_.expert_used_count;
    const std::size_t inter = cfg_.expert_ffn_size;
    const std::size_t n_experts = cfg_.expert_count;
    const bool use_sigmoid = (cfg_.expert_gating_func == 2);

    // 1. Token embeddings -> x[M, H]
    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(token_ids, token_embd_, host_x, M, H);
        q.memcpy(x, host_x, M * H * sizeof(float));
    } else {
        embedding_lookup_f32(q, tok_ptr, token_embd_, x, M, H);
    }

    static const bool do_profile = env_flag_set("IEARC_PROFILE");
    double prof_attn_ms = 0.0, prof_moe_ms = 0.0;
    auto prof_mark = [&]() {
        q.wait_and_throw();
        return std::chrono::steady_clock::now();
    };
    auto prof_dt = [](auto t0, auto t1) {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const auto t_a0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};

        // 1. Pre-Attention RMSNorm
        kernels::rmsnorm_f32(q, x, lw.attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps, 0.0f);

        // 2. MLA Q-LoRA: q_a -> RMSNorm -> q_b -> absorb W_k_b + NORM RoPE
        linear_f32(q, x_norm, lw.attn_q_a, q_a, M, q_rank, H);
        kernels::rmsnorm_f32(q, q_a, lw.attn_q_a_norm.ptr<float>(), q_a, M, q_rank, cfg_.rms_eps, 0.0f);
        linear_f32(q, q_a, lw.attn_q_b, q_raw, M, n_heads * head_k_mla, q_rank);
        kernels::mla_q_absorb_and_rope_f32(
            q, q_raw, lw.attn_k_b, q_abs, pos_ptr,
            M, n_heads, nope_dim, rope_dim, kv_rank, cfg_.rope_freq_base);

        // 3. MLA KV-LoRA: kv_a_mqa -> RMSNorm(512) + NORM RoPE(64) -> single FP16 KV Cache
        linear_f32(q, x_norm, lw.attn_kv_a_mqa, kv_raw, M, k_dim, H);
        kernels::mla_kv_norm_rope_write_fp16(
            q, kv_raw, lw.attn_kv_a_norm.ptr<float>(), state.k_cache(l), pos_ptr,
            M, kv_rank, rope_dim, cfg_.rms_eps, cfg_.rope_freq_base);

        // 4. Causal MLA Attention (MQA 1 KV head, k_dim=576, v_dim=512, scale=1/sqrt(256))
        kernels::attention_mla_causal_f32(
            q, q_abs, state.k_cache(l), attn_lat, pos_ptr,
            M, n_heads, k_dim, kv_rank, kq_scale, &flash_scratch_, start_pos + M);

        // 5. MLA V-Expansion (W_v_b [20, 256, 512]) + Output projection + residual -> x
        kernels::mla_v_expand_f32(q, attn_lat, lw.attn_v_b, attn_out, M, n_heads, head_v_mla, kv_rank);
        linear_f32(q, attn_out, lw.attn_output, x, M, H, n_heads * head_v_mla, /*residual=*/x);
        if (do_profile) prof_attn_ms += prof_dt(t_a0, prof_mark());

        // 6. Post-Attention FFN Norm
        const auto t_m0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
        kernels::rmsnorm_f32(q, x, lw.post_attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps, 0.0f);

        if (!cfg_.layer_is_moe(l)) {
            // Leading Dense SwiGLU layer (blk.0)
            linear_f32(q, x_norm, lw.ffn_gate, ffn_gate, M, I, H);
            linear_f32(q, x_norm, lw.ffn_up, ffn_up, M, I, H);
            kernels::swiglu_f32(q, ffn_gate, ffn_up, ffn_gate, M * I);
            linear_f32(q, ffn_gate, lw.ffn_down, x, M, H, I, /*residual=*/x);
        } else {
            // Un-gated Shared Expert fused with residual: shexp_out = x + W_down_shexp(silu(W_g) * W_u)
            float* res_with_shexp = x;
            if (lw.ffn_gate_shexp.data != nullptr) {
                const std::size_t sh_i = static_cast<std::size_t>(lw.ffn_gate_shexp.shape[0]);
                res_with_shexp = moe_shexp_out_.as<float>();
                linear_f32(q, x_norm, lw.ffn_gate_shexp, ffn_gate, M, sh_i, H);
                linear_f32(q, x_norm, lw.ffn_up_shexp, ffn_up, M, sh_i, H);
                kernels::swiglu_f32(q, ffn_gate, ffn_up, ffn_gate, M * sh_i);
                linear_f32(q, ffn_gate, lw.ffn_down_shexp, res_with_shexp, M, H, sh_i, /*residual=*/x);
            }

            // Sigmoid + exp_probs_b selection bias + top-K norm + expert_weights_scale (1.8)
            auto* topk_ids = moe_topk_ids_.as<std::int32_t>();
            auto* topk_w = moe_topk_weights_.as<float>();
            auto* moe_mid = moe_mid_buf_.as<float>();
            kernels::moe_router_topk_f32(
                q, x_norm, lw.ffn_gate_inp.ptr<float>(), topk_ids, topk_w,
                M, H, n_experts, top_k, cfg_.expert_weights_norm,
                moe_router_logits_.as<float>(), /*per_expert_scale=*/nullptr,
                /*router_bias=*/nullptr, /*softmax_after_topk=*/false,
                use_sigmoid,
                lw.exp_probs_b.data ? lw.exp_probs_b.ptr<float>() : nullptr,
                cfg_.expert_weights_scale);

            if (!lw.moe_mmap_backed) {
                if (M >= 4) {
                    kernels::moe_group_tokens_by_expert(q, topk_ids, M, top_k, n_experts, moe_grouped_scratch_);
                    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps, moe_grouped_scratch_,
                        moe_mid, M, top_k, n_experts, inter, H);
                    kernels::moe_grouped_down_scatter_q4_arc_f32(
                        q, moe_mid, lw.ffn_down_exps, topk_w, moe_grouped_scratch_,
                        x, M, top_k, n_experts, H, inter, /*residual=*/res_with_shexp);
                } else {
                    kernels::moe_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, lw.ffn_gate_exps, lw.ffn_up_exps, topk_ids,
                        moe_mid, M, top_k, inter, H);
                    kernels::moe_down_accumulate_q4_arc_f32(
                        q, moe_mid, lw.ffn_down_exps, topk_ids, topk_w,
                        x, M, top_k, H, inter, /*residual=*/res_with_shexp);
                }
            } else if (gpu_expert_cache_.enabled()) {
                q.wait_and_throw();
                const auto prep = gpu_expert_cache_.prepare_layer(
                    q, l, lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps,
                    topk_ids, M, top_k);
                if (M >= 4 && prep.effective_n_experts <= 2048) {
                    kernels::moe_group_tokens_by_expert(
                        q, prep.slot_ids, M, top_k, prep.effective_n_experts, moe_grouped_scratch_);
                    kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, gpu_expert_cache_.gate_view(), gpu_expert_cache_.up_view(),
                        moe_grouped_scratch_, moe_mid, M, top_k, prep.effective_n_experts, inter, H);
                    kernels::moe_grouped_down_scatter_q4_arc_f32(
                        q, moe_mid, gpu_expert_cache_.down_view(), topk_w, moe_grouped_scratch_,
                        x, M, top_k, prep.effective_n_experts, H, inter, /*residual=*/res_with_shexp);
                } else {
                    kernels::moe_gate_up_swiglu_q4_arc_f32(
                        q, x_norm, gpu_expert_cache_.gate_view(), gpu_expert_cache_.up_view(),
                        prep.slot_ids, moe_mid, M, top_k, inter, H);
                    kernels::moe_down_accumulate_q4_arc_f32(
                        q, moe_mid, gpu_expert_cache_.down_view(), prep.slot_ids, topk_w,
                        x, M, top_k, H, inter, /*residual=*/res_with_shexp);
                }
            } else {
                // Zero-copy CPU mmap fallback
                q.memcpy(moe_cpu_x_norm_.data(), x_norm, M * H * sizeof(float));
                q.memcpy(moe_cpu_out_.data(), res_with_shexp, M * H * sizeof(float));
                q.wait_and_throw();
                const float* lut = fp16_lut();
                const bool is_g32 = (lw.ffn_gate_exps.dtype == DType::Q4_ARC_G32);
                const std::uint32_t gs = is_g32 ? 32u : 128u;
                const std::uint8_t* g_qs = lw.ffn_gate_exps.q4_qs();
                const auto* g_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_gate_exps.q4_scales());
                const std::uint8_t* u_qs = lw.ffn_up_exps.q4_qs();
                const auto* u_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_up_exps.q4_scales());
                const std::uint8_t* d_qs = lw.ffn_down_exps.q4_qs();
                const auto* d_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_down_exps.q4_scales());
                const std::size_t gu_row_qs = H >> 1, gu_row_sc = H / gs;
                const std::size_t gu_exp_qs = inter * gu_row_qs, gu_exp_sc = inter * gu_row_sc;
                const std::size_t dn_row_qs = inter >> 1, dn_row_sc = inter / gs;
                const std::size_t dn_exp_qs = H * dn_row_qs, dn_exp_sc = H * dn_row_sc;

                cpu_moe_pool_->parallel_for(M * top_k, [&](std::size_t mk) {
                    const std::size_t m = mk / top_k;
                    const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                    const float* xm = moe_cpu_x_norm_.data() + m * H;
                    float* mid_mk = moe_cpu_mid_.data() + mk * inter;
                    for (std::size_t r = 0; r < inter; ++r) {
                        float vg = 0.0f, vu = 0.0f;
                        if (is_g32) {
                            dot_q4_gate_up_row_cpu<32>(
                                g_qs + e * gu_exp_qs + r * gu_row_qs, g_sc + e * gu_exp_sc + r * gu_row_sc,
                                u_qs + e * gu_exp_qs + r * gu_row_qs, u_sc + e * gu_exp_sc + r * gu_row_sc,
                                lut, xm, H, vg, vu);
                        } else {
                            dot_q4_gate_up_row_cpu<128>(
                                g_qs + e * gu_exp_qs + r * gu_row_qs, g_sc + e * gu_exp_sc + r * gu_row_sc,
                                u_qs + e * gu_exp_qs + r * gu_row_qs, u_sc + e * gu_exp_sc + r * gu_row_sc,
                                lut, xm, H, vg, vu);
                        }
                        mid_mk[r] = (vg / (1.0f + std::exp(-vg))) * vu;
                    }
                });
                constexpr std::size_t kRowTile = 32;
                const std::size_t row_tiles = (H + kRowTile - 1) / kRowTile;
                cpu_moe_pool_->parallel_for(M * row_tiles, [&](std::size_t mt) {
                    const std::size_t m = mt / row_tiles;
                    const std::size_t r0 = (mt % row_tiles) * kRowTile;
                    const std::size_t r1 = std::min(r0 + kRowTile, H);
                    float* out_m = moe_cpu_out_.data() + m * H;
                    for (std::size_t k = 0; k < top_k; ++k) {
                        const std::size_t mk = m * top_k + k;
                        const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                        const float w = topk_w[mk];
                        const float* mid_mk = moe_cpu_mid_.data() + mk * inter;
                        for (std::size_t r = r0; r < r1; ++r) {
                            const float vd = is_g32
                                ? dot_q4_row_cpu<32>(d_qs + e * dn_exp_qs + r * dn_row_qs, d_sc + e * dn_exp_sc + r * dn_row_sc, lut, mid_mk, inter)
                                : dot_q4_row_cpu<128>(d_qs + e * dn_exp_qs + r * dn_row_qs, d_sc + e * dn_exp_sc + r * dn_row_sc, lut, mid_mk, inter);
                            out_m[r] += w * vd;
                        }
                    }
                });
                q.memcpy(x, moe_cpu_out_.data(), M * H * sizeof(float));
            }
        }
        if (do_profile) prof_moe_ms += prof_dt(t_m0, prof_mark());
    }

    state.advance(M);

    const auto t_lm0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
    if (compute_logits) {
        float* last_h = last_hidden_buf_.as<float>();
        if (all_token_logits && M > 1) {
            kernels::rmsnorm_f32(q, x, output_norm_.ptr<float>(), last_h, M, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), M, cfg_.vocab_size, H);
        } else {
            const float* x_last = x + (M - 1) * H;
            kernels::rmsnorm_f32(q, x_last, output_norm_.ptr<float>(), last_h, 1, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), 1, cfg_.vocab_size, H);
        }
    }

    if (do_profile || !compute_logits) {
        q.wait_and_throw();
    }
    if (do_profile) {
        const double lm_ms = prof_dt(t_lm0, std::chrono::steady_clock::now());
        std::ostringstream ps;
        ps << "DeepSeek2/GLM4.7 M=" << M << " | Attn=" << prof_attn_ms << "ms | MoE=" << prof_moe_ms
           << "ms | LMHead=" << lm_ms << "ms";
        log_msg(LogLevel::Info, "profile", ps.str());
    }
}

void Qwen35Model::forward_chunk_nemotron_h(
    const std::int32_t* token_ids,
    std::size_t M,
    HybridSequenceState& state,
    bool compute_logits,
    bool all_token_logits,
    SpecCheckpointBuffer* checkpoints) {
    sycl::queue& q = ctx_.queue();
    const std::size_t start_pos = state.seq_len();
    if (start_pos + M > state.config().max_seq_len) {
        throw std::runtime_error("Sequence length exceeds HybridSequenceState max_seq_len.");
    }

    const std::size_t H = cfg_.hidden_size;
    auto* pos_ptr = pos_buf_.as<std::int32_t>();
    for (std::size_t t = 0; t < M; ++t) {
        pos_ptr[t] = static_cast<std::int32_t>(start_pos + t);
    }
    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();

    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(token_ids, token_embd_, host_x, M, H);
        q.memcpy(x, host_x, M * H * sizeof(float));
    } else {
        auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
        for (std::size_t t = 0; t < M; ++t) tok_ptr[t] = token_ids[t];
        embedding_lookup_f32(q, tok_ptr, token_embd_, x, M, H);
    }

    const std::size_t d_inner = cfg_.ssm_inner_size;
    const std::size_t n_ssm_head = cfg_.ssm_time_step_rank;
    const std::size_t ssm_head_dim = d_inner / n_ssm_head;
    const std::size_t n_group = cfg_.ssm_group_count;
    const std::size_t d_state = cfg_.ssm_state_size;
    const std::size_t d_conv_ch = d_inner + 2 * n_group * d_state;
    const std::size_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;
    const std::size_t q_dim = cfg_.n_q_heads * cfg_.attn_head_dim;
    const std::size_t kv_dim = cfg_.n_kv_heads * cfg_.attn_head_dim;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.attn_head_dim));
    const std::size_t top_k = cfg_.expert_used_count;
    const std::size_t inter = cfg_.expert_ffn_size;

    const bool do_profile = env_flag_set("IEARC_PROFILE");
    double prof_ssm_ms = 0.0, prof_attn_ms = 0.0, prof_moe_ms = 0.0;
    auto prof_mark = [&]() {
        q.wait_and_throw();
        return std::chrono::steady_clock::now();
    };
    auto prof_dt = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& lw = layers_[l];
        const std::uint8_t kind = (l < cfg_.nemotron_layer_kind.size()) ? cfg_.nemotron_layer_kind[l] : 0;

        kernels::rmsnorm_f32(q, x, lw.attn_norm.ptr<float>(), x_norm, M, H, cfg_.rms_eps, 0.0f);

        if (kind == 2) {
            // === Mamba-2 SSM Layer ===
            const auto t0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            float* zxBCdt = q_or_qkv_buf_.as<float>();
            float* xbc_silu = qkv_conv_buf_.as<float>();
            float* y_buf = attn_out_buf_.as<float>();

            linear_f32(q, x_norm, lw.ssm_in, zxBCdt, M, d_in_proj, H);

            float* conv_hist = (checkpoints != nullptr) ? checkpoints->conv_history(l) : nullptr;
            float* ssm_hist = (checkpoints != nullptr) ? checkpoints->ssm_history(l) : nullptr;
            const std::size_t max_hist = (checkpoints != nullptr) ? checkpoints->max_draft() : 0;

            kernels::mamba2_conv1d_silu_f32(
                q, zxBCdt, state.conv_state(l),
                lw.ssm_conv1d.ptr<float>(),
                lw.ssm_conv1d_b.data ? lw.ssm_conv1d_b.ptr<float>() : nullptr,
                xbc_silu, M, d_in_proj, /*xbc_offset=*/d_inner, d_conv_ch, cfg_.ssm_conv_kernel,
                conv_hist, max_hist);

            kernels::mamba2_ssm_scan_gated_f32(
                q, zxBCdt, xbc_silu, state.ssm_state(l),
                lw.ssm_dt_bias.ptr<float>(), lw.ssm_a.ptr<float>(), lw.ssm_d.ptr<float>(),
                y_buf, M, d_in_proj, /*dt_offset=*/d_inner + d_conv_ch, d_conv_ch,
                n_ssm_head, ssm_head_dim, n_group, d_state,
                ssm_hist, max_hist);

            kernels::mamba2_grouped_rmsnorm_f32(
                q, y_buf, lw.ssm_norm.ptr<float>(), M, d_inner, n_group, cfg_.rms_eps);

            linear_f32(q, y_buf, lw.ssm_out, x, M, H, d_inner, /*residual=*/x);
            if (do_profile) prof_ssm_ms += prof_dt(t0, prof_mark());
        } else if (kind == 1) {
            // === NoPE GQA Attention Layer (NO RoPE!) ===
            const auto t0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            float* q_buf = q_or_qkv_buf_.as<float>();
            float* kv_buf = kv_or_z_buf_.as<float>();
            float* k_buf = kv_buf;
            float* v_buf = kv_buf + M * kv_dim;
            float* attn_out = attn_out_buf_.as<float>();

            linear_f32(q, x_norm, lw.attn_q, q_buf, M, q_dim, H);
            linear_f32(q, x_norm, lw.attn_k, k_buf, M, kv_dim, H);
            linear_f32(q, x_norm, lw.attn_v, v_buf, M, kv_dim, H);

            kernels::nope_kv_cache_write_fp16(
                q, k_buf, v_buf, state.k_cache(l), state.v_cache(l),
                M, start_pos, cfg_.n_kv_heads, cfg_.attn_head_dim);

            kernels::attention_gqa_causal_f32(
                q, q_buf, /*out_gate=*/nullptr, state.k_cache(l), state.v_cache(l), attn_out,
                pos_ptr, M, cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.attn_head_dim,
                attn_scale, 0, 0, (M == 1) ? &flash_scratch_ : nullptr, start_pos + M);

            linear_f32(q, attn_out, lw.attn_output, x, M, H, q_dim, /*residual=*/x);
            if (do_profile) prof_attn_ms += prof_dt(t0, prof_mark());
        } else {
            // === ReLU^2 MoE (or Dense MLP) Layer ===
            const auto t0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
            if (!cfg_.layer_is_moe(l) || lw.ffn_gate_inp.data == nullptr) {
                float* up_b = ffn_up_buf_.as<float>();
                linear_f32(q, x_norm, lw.ffn_up, up_b, M, cfg_.intermediate_size, H);
                kernels::relu_sqr_inplace_f32(q, up_b, M * cfg_.intermediate_size);
                linear_f32(q, up_b, lw.ffn_down, x, M, H, cfg_.intermediate_size, /*residual=*/x);
            } else {
                auto* topk_ids = moe_topk_ids_.as<std::int32_t>();
                auto* topk_w = moe_topk_weights_.as<float>();

                // 1) Shared Expert fused with residual: res_with_shexp = x + W_down_shexp(relu^2(W_up_shexp(x_norm)))
                float* res_with_shexp = x;
                if (lw.ffn_up_shexp.data != nullptr) {
                    const std::size_t sh_inter = cfg_.shared_expert_ffn_size;
                    res_with_shexp = moe_shexp_out_.as<float>();
                    float* up_b = ffn_up_buf_.as<float>();
                    linear_f32(q, x_norm, lw.ffn_up_shexp, up_b, M, sh_inter, H);
                    kernels::relu_sqr_inplace_f32(q, up_b, M * sh_inter);
                    linear_f32(q, up_b, lw.ffn_down_shexp, res_with_shexp, M, H, sh_inter, /*residual=*/x);
                }

                // 2) Sigmoid + exp_probs_b Top-6 Router (scale = 2.5)
                kernels::moe_router_topk_f32(
                    q, x_norm, lw.ffn_gate_inp.ptr<float>(), topk_ids, topk_w,
                    M, H, cfg_.expert_count, top_k, cfg_.expert_weights_norm,
                    moe_router_logits_.as<float>(),
                    /*per_expert_scale=*/nullptr,
                    /*router_bias=*/nullptr,
                    /*softmax_after_topk=*/false,
                    /*use_sigmoid=*/true,
                    lw.exp_probs_b.data ? lw.exp_probs_b.ptr<float>() : nullptr,
                    cfg_.expert_weights_scale);

                // 3) Routed MoE Experts (2-matrix Up + ReLU^2 -> Down, NO gate!)
                if (!lw.moe_mmap_backed) {
                    if (M >= 4) {
                        kernels::moe_group_tokens_by_expert(
                            q, topk_ids, M, top_k, cfg_.expert_count, moe_grouped_scratch_);
                        kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                            q, x_norm, TensorView{}, lw.ffn_up_exps, moe_grouped_scratch_,
                            moe_mid_buf_.as<float>(), M, top_k, cfg_.expert_count, inter, H,
                            false, false, nullptr, nullptr, /*use_relu_sqr=*/true);
                        kernels::moe_grouped_down_scatter_q4_arc_f32(
                            q, moe_mid_buf_.as<float>(), lw.ffn_down_exps, topk_w, moe_grouped_scratch_,
                            x, M, top_k, cfg_.expert_count, H, inter, /*residual=*/res_with_shexp);
                    } else {
                        kernels::moe_gate_up_swiglu_q4_arc_f32(
                            q, x_norm, TensorView{}, lw.ffn_up_exps, topk_ids,
                            moe_mid_buf_.as<float>(), M, top_k, inter, H,
                            false, false, nullptr, nullptr, /*use_relu_sqr=*/true);
                        kernels::moe_down_accumulate_q4_arc_f32(
                            q, moe_mid_buf_.as<float>(), lw.ffn_down_exps, topk_ids, topk_w,
                            x, M, top_k, H, inter, /*residual=*/res_with_shexp);
                    }
                } else if (gpu_expert_cache_.enabled()) {
                    q.wait_and_throw();
                    const auto prep = gpu_expert_cache_.prepare_layer(
                        q, l, TensorView{}, lw.ffn_up_exps, lw.ffn_down_exps,
                        topk_ids, M, top_k);
                    if (M >= 4) {
                        kernels::moe_group_tokens_by_expert(
                            q, prep.slot_ids, M, top_k, prep.effective_n_experts, moe_grouped_scratch_);
                        kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                            q, x_norm, TensorView{}, gpu_expert_cache_.up_view(),
                            moe_grouped_scratch_, moe_mid_buf_.as<float>(),
                            M, top_k, prep.effective_n_experts, inter, H,
                            false, false, nullptr, nullptr, /*use_relu_sqr=*/true);
                        kernels::moe_grouped_down_scatter_q4_arc_f32(
                            q, moe_mid_buf_.as<float>(), gpu_expert_cache_.down_view(),
                            topk_w, moe_grouped_scratch_, x,
                            M, top_k, prep.effective_n_experts, H, inter, /*residual=*/res_with_shexp);
                    } else {
                        kernels::moe_gate_up_swiglu_q4_arc_f32(
                            q, x_norm, TensorView{}, gpu_expert_cache_.up_view(),
                            prep.slot_ids, moe_mid_buf_.as<float>(), M, top_k, inter, H,
                            false, false, nullptr, nullptr, /*use_relu_sqr=*/true);
                        kernels::moe_down_accumulate_q4_arc_f32(
                            q, moe_mid_buf_.as<float>(), gpu_expert_cache_.down_view(),
                            prep.slot_ids, topk_w, x, M, top_k, H, inter, /*residual=*/res_with_shexp);
                    }
                } else {
                    // Fallback CPU AVX2 mmap execution if GPU expert cache is explicitly disabled
                    moe_cpu_x_norm_.resize(M * H);
                    moe_cpu_out_.resize(M * H);
                    moe_cpu_mid_.resize(M * top_k * inter);
                    q.memcpy(moe_cpu_x_norm_.data(), x_norm, M * H * sizeof(float));
                    q.memcpy(moe_cpu_out_.data(), res_with_shexp, M * H * sizeof(float));
                    q.wait_and_throw();

                    const float* lut = fp16_lut();
                    const bool is_g32 = (lw.ffn_up_exps.dtype == DType::Q4_ARC_G32);
                    const std::uint32_t gs = is_g32 ? 32u : 128u;
                    const std::uint8_t* u_qs = lw.ffn_up_exps.q4_qs();
                    const auto* u_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_up_exps.q4_scales());
                    const std::uint8_t* d_qs = lw.ffn_down_exps.q4_qs();
                    const auto* d_sc = reinterpret_cast<const std::uint16_t*>(lw.ffn_down_exps.q4_scales());
                    const std::size_t gu_row_qs = H >> 1;
                    const std::size_t gu_row_sc = H / gs;
                    const std::size_t gu_exp_qs = inter * gu_row_qs;
                    const std::size_t gu_exp_sc = inter * gu_row_sc;
                    const std::size_t dn_row_qs = inter >> 1;
                    const std::size_t dn_row_sc = inter / gs;
                    const std::size_t dn_exp_qs = H * dn_row_qs;
                    const std::size_t dn_exp_sc = H * dn_row_sc;

                    const std::size_t total_mk = M * top_k;
                    cpu_moe_pool_->parallel_for(total_mk, [&](std::size_t mk) {
                        const std::size_t m = mk / top_k;
                        const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                        const float* xm = moe_cpu_x_norm_.data() + m * H;
                        float* mid_mk = moe_cpu_mid_.data() + mk * inter;
                        for (std::size_t r = 0; r < inter; ++r) {
                            const float vu = is_g32
                                ? dot_q4_row_cpu<32>(u_qs + e * gu_exp_qs + r * gu_row_qs, u_sc + e * gu_exp_sc + r * gu_row_sc, lut, xm, H)
                                : dot_q4_row_cpu<128>(u_qs + e * gu_exp_qs + r * gu_row_qs, u_sc + e * gu_exp_sc + r * gu_row_sc, lut, xm, H);
                            const float rv = (vu > 0.0f) ? vu : 0.0f;
                            mid_mk[r] = rv * rv;
                        }
                    });
                    constexpr std::size_t kRowTile = 64;
                    const std::size_t row_tiles = (H + kRowTile - 1) / kRowTile;
                    cpu_moe_pool_->parallel_for(M * row_tiles, [&](std::size_t mt) {
                        const std::size_t m = mt / row_tiles;
                        const std::size_t r0 = (mt % row_tiles) * kRowTile;
                        const std::size_t r1 = std::min(r0 + kRowTile, H);
                        float* out_m = moe_cpu_out_.data() + m * H;
                        for (std::size_t k = 0; k < top_k; ++k) {
                            const std::size_t mk = m * top_k + k;
                            const std::size_t e = static_cast<std::size_t>(topk_ids[mk]);
                            const float w = topk_w[mk];
                            const float* mid_mk = moe_cpu_mid_.data() + mk * inter;
                            for (std::size_t r = r0; r < r1; ++r) {
                                const float vd = is_g32
                                    ? dot_q4_row_cpu<32>(d_qs + e * dn_exp_qs + r * dn_row_qs, d_sc + e * dn_exp_sc + r * dn_row_sc, lut, mid_mk, inter)
                                    : dot_q4_row_cpu<128>(d_qs + e * dn_exp_qs + r * dn_row_qs, d_sc + e * dn_exp_sc + r * dn_row_sc, lut, mid_mk, inter);
                                out_m[r] += w * vd;
                            }
                        }
                    });
                    q.memcpy(x, moe_cpu_out_.data(), M * H * sizeof(float));
                }
            }
            if (do_profile) prof_moe_ms += prof_dt(t0, prof_mark());
        }
    }

    state.advance(M);

    const auto t_lm0 = do_profile ? prof_mark() : std::chrono::steady_clock::time_point{};
    if (compute_logits) {
        float* last_h = last_hidden_buf_.as<float>();
        if (all_token_logits && M > 1) {
            kernels::rmsnorm_f32(q, x, output_norm_.ptr<float>(), last_h, M, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), M, cfg_.vocab_size, H);
        } else {
            const float* x_last = x + (M - 1) * H;
            kernels::rmsnorm_f32(q, x_last, output_norm_.ptr<float>(), last_h, 1, H, cfg_.rms_eps, 0.0f);
            linear_f32(q, last_h, output_w_, logits_buf_.as<float>(), 1, cfg_.vocab_size, H);
        }
    }

    if (do_profile || !compute_logits) {
        q.wait_and_throw();
    }
    if (do_profile) {
        const double lm_ms = prof_dt(t_lm0, std::chrono::steady_clock::now());
        std::ostringstream ps;
        ps << "Nemotron-H M=" << M << " | SSM=" << prof_ssm_ms << "ms | Attn=" << prof_attn_ms
           << "ms | MoE=" << prof_moe_ms << "ms | LMHead=" << lm_ms << "ms";
        log_msg(LogLevel::Info, "profile", ps.str());
    }
}

const float* Qwen35Model::forward(
    const std::int32_t* token_ids,
    std::size_t n_tokens,
    HybridSequenceState& state,
    const std::function<bool()>& on_chunk_done,
    bool compute_logits) {
    if (n_tokens == 0) {
        throw std::invalid_argument("Qwen35Model::forward requires n_tokens > 0.");
    }

    std::size_t offset = 0;
    while (offset < n_tokens) {
        const std::size_t chunk = std::min(max_prefill_chunk_, n_tokens - offset);
        const bool is_last = (offset + chunk == n_tokens);
        const std::size_t chunk_start_pos = state.seq_len();
        forward_chunk(token_ids + offset, chunk, state, compute_logits && is_last, false, nullptr);
        if (qwen4_chunk_cb_ && cfg_.is_qwen4()) {
            qwen4_chunk_cb_(token_ids + offset, chunk, chunk_start_pos, res_hc_buf_.as<float>());
        }
        offset += chunk;
        if (!is_last) {
            // Sync before reusing tok_ids_buf_/pos_buf_/embd_host_buf_ for next prefill chunk
            ctx_.sync();
        }
        if (on_chunk_done && !on_chunk_done()) {
            ctx_.sync();
            return nullptr;
        }
    }

    return logits_buf_.as<float>();
}

std::int32_t Qwen35Model::sample_logits(
    Sampler& sampler,
    const std::vector<std::int32_t>* recent_tokens,
    std::size_t row) {
    sycl::queue& q = ctx_.queue();
    const std::size_t V = cfg_.vocab_size;
    float* row_logits = logits_buf_.as<float>() + row * V;
    const SamplingParams& sp = sampler.params();

    const bool has_penalties =
        (sp.repetition_penalty != 1.0f || sp.presence_penalty != 0.0f) &&
        (recent_tokens != nullptr && !recent_tokens->empty());

    if (has_penalties) {
        if (sample_seen_host_.size() < V) sample_seen_host_.assign(V, 0);
        const std::size_t max_u = recent_tokens->size();
        if (sample_pen_cap_ < max_u) {
            sample_pen_cap_ = std::max<std::size_t>(max_u, 1024);
            sample_pen_ids_ = UsmBuffer::allocate(
                ctx_, sample_pen_cap_ * sizeof(std::int32_t), AllocKind::Shared, nullptr, "s_pen_ids");
        }
        auto* pen_dst = sample_pen_ids_.as<std::int32_t>();
        std::size_t n_unique = 0;
        for (std::int32_t tid : *recent_tokens) {
            if (tid >= 0 && static_cast<std::size_t>(tid) < V) {
                const std::size_t u = static_cast<std::size_t>(tid);
                if (!sample_seen_host_[u]) {
                    sample_seen_host_[u] = 1;
                    pen_dst[n_unique++] = tid;
                }
            }
        }
        for (std::size_t i = 0; i < n_unique; ++i) {
            sample_seen_host_[static_cast<std::size_t>(pen_dst[i])] = 0;
        }
        if (n_unique > 0) {
            kernels::apply_logit_penalties_f32(
                q, row_logits, pen_dst, n_unique, V, sp.repetition_penalty, sp.presence_penalty);
        }
    }

    if (sp.temperature <= 0.0f) {
        kernels::logits_argmax_and_filter_f32(
            q, row_logits, V, /*max_cutoff_delta=*/0.0f, 0, 0,
            sample_blk_max_.as<float>(), sample_blk_id_.as<std::int32_t>(),
            nullptr, nullptr, nullptr, nullptr,
            sample_out_max_.as<float>(), sample_out_argmax_.as<std::int32_t>(),
            nullptr, nullptr);
        q.wait_and_throw();
        return sample_out_argmax_.as<std::int32_t>()[0];
    }

    // Adaptive 128-bin SLM+Device histogram filter: picks tightest threshold covering >= target_min
    // (e.g. top_k or 128) while staying <= kGpuSampleMaxCands (ZERO Shared atomics, ZERO overflow!).
    const float max_cutoff = std::max(14.0f * sp.temperature, 12.0f);
    const std::size_t min_needed = (sp.top_k > 0)
        ? std::min<std::size_t>(static_cast<std::size_t>(sp.top_k), V)
        : std::min<std::size_t>(128, V);
    kernels::logits_argmax_and_filter_f32(
        q, row_logits, V, max_cutoff, min_needed, kGpuSampleMaxCands,
        sample_blk_max_.as<float>(), sample_blk_id_.as<std::int32_t>(),
        sample_hist_.as<std::uint32_t>(),
        sample_dev_cand_vals_.as<float>(), sample_dev_cand_ids_.as<std::int32_t>(),
        sample_dev_cand_cnt_.as<std::uint32_t>(),
        sample_out_max_.as<float>(), sample_out_argmax_.as<std::int32_t>(),
        sample_chosen_cut_.as<float>(), sample_cand_count_.as<std::uint32_t>());
    q.wait_and_throw();

    const std::size_t n_cands = sample_cand_count_.as<std::uint32_t>()[0];
    if (n_cands >= min_needed && n_cands <= kGpuSampleMaxCands) {
        return sampler.sample_candidates(
            sample_dev_cand_vals_.as<float>(), sample_dev_cand_ids_.as<std::int32_t>(), n_cands);
    }

    // Rare fallback (e.g. ultra-flat distribution at extreme temperature): full copy + zero-alloc CPU sampler
    logits_host_fallback_.resize(V);
    q.memcpy(logits_host_fallback_.data(), row_logits, V * sizeof(float)).wait_and_throw();
    return sampler.sample(logits_host_fallback_.data(), V, nullptr);
}

void Qwen35Model::copy_logits_to_host(std::vector<float>& dst_host, std::size_t n_rows) {
    const std::size_t total = n_rows * cfg_.vocab_size;
    dst_host.resize(total);
    ctx_.queue().memcpy(dst_host.data(), logits_buf_.as<float>(), total * sizeof(float)).wait_and_throw();
}

const float* Qwen35Model::forward_multimodal(
    const std::int32_t* token_ids,
    const float* custom_embd_override,
    const std::uint8_t* is_custom_mask,
    std::size_t n_tokens,
    HybridSequenceState& state,
    const std::int32_t* mrope_pos_override,
    const std::function<bool()>& on_chunk_done) {
    if (n_tokens == 0) {
        throw std::invalid_argument("Qwen35Model::forward_multimodal requires n_tokens > 0.");
    }
    const std::size_t H = cfg_.hidden_size;
    std::size_t offset = 0;
    while (offset < n_tokens) {
        const std::size_t chunk = std::min(max_prefill_chunk_, n_tokens - offset);
        const bool is_last = (offset + chunk == n_tokens);
        forward_chunk(
            token_ids + offset, chunk, state, is_last, false, nullptr,
            custom_embd_override ? (custom_embd_override + offset * H) : nullptr,
            is_custom_mask ? (is_custom_mask + offset) : nullptr,
            mrope_pos_override ? (mrope_pos_override + offset * 3) : nullptr);
        offset += chunk;
        if (!is_last) {
            ctx_.sync();
        }
        if (on_chunk_done && !on_chunk_done()) {
            ctx_.sync();
            return nullptr;
        }
    }
    return logits_buf_.as<float>();
}

void Qwen35Model::embed_tokens_f32(const std::int32_t* token_ids, std::size_t M, float* dst_dev) {
    if (M == 0) return;
    sycl::queue& q = ctx_.queue();
    const std::size_t H = cfg_.hidden_size;
    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(token_ids, token_embd_, host_x, M, H);
        q.memcpy(dst_dev, host_x, M * H * sizeof(float));
    } else {
        auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
        for (std::size_t t = 0; t < M; ++t) tok_ptr[t] = token_ids[t];
        embedding_lookup_f32(q, tok_ptr, token_embd_, dst_dev, M, H);
    }
}

void Qwen35Model::embed_single_token_scaled(std::int32_t token_id, float scale, float* dst_dev) {
    sycl::queue& q = ctx_.queue();
    const std::size_t H = cfg_.hidden_size;
    if (token_embd_mmap_) {
        float* host_x = embd_host_buf_.as<float>();
        embedding_lookup_mmap_cpu(&token_id, token_embd_, host_x, 1, H);
        q.memcpy(dst_dev, host_x, H * sizeof(float));
    } else {
        auto* tok_ptr = tok_ids_buf_.as<std::int32_t>();
        tok_ptr[0] = token_id;
        embedding_lookup_f32(q, tok_ptr, token_embd_, dst_dev, 1, H);
    }
    if (scale != 1.0f) {
        kernels::scale_f32(q, dst_dev, dst_dev, H, scale);
    }
}

const float* Qwen35Model::forward_verify(
    const std::int32_t* token_ids,
    std::size_t n_tokens,
    HybridSequenceState& state,
    SpecCheckpointBuffer* checkpoints) {
    if (n_tokens == 0 || n_tokens > kMaxVerifyTokens) {
        throw std::invalid_argument("Qwen35Model::forward_verify requires 1 <= n_tokens <= kMaxVerifyTokens.");
    }
    forward_chunk(token_ids, n_tokens, state, /*compute_logits=*/true, /*all_token_logits=*/true, checkpoints);
    return logits_buf_.as<float>();
}

}  // namespace iearc
