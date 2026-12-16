#include "kernels/gemm_q4_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"

#include <cstdint>
#include <stdexcept>

namespace iearc::kernels {

namespace {

#ifdef SYCL_EXT_ONEAPI_MATRIX
namespace sycl_mat = sycl::ext::oneapi::experimental::matrix;

// Hardware XMX/DPAS Q4_ARC GEMM kernel:
//   - Tile sizes: BM = SgRows * RegM * 8, BN = SgCols * RegN * 16, BK = 32
//   - 16 SIMD16 sub-groups per work-group (SgRows=4, SgCols=4, wg_size=256)
//   - Dequantizes Q4_ARC weights on-the-fly into SLM as FP16 [BK, BN] (transposed)
//   - Executes native Intel Xe DPAS 8x16x16 FP16->FP32 instructions
template <std::uint32_t GroupSize, int RegM, int RegN>
sycl::event launch_gemm_q4_dpas(
    sycl::queue& q,
    const float* X,
    const std::uint8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kTM = 8;
    constexpr std::size_t kTN = 16;
    constexpr std::size_t kTK = 16;
    constexpr std::size_t kSgRows = 4;
    constexpr std::size_t kSgCols = 4;
    constexpr std::size_t kSgsPerWg = kSgRows * kSgCols;  // 16
    constexpr std::size_t kWgSize = kSgsPerWg * 16;       // 256

    constexpr std::size_t kBM = kSgRows * RegM * kTM;  // 32 (RegM=1) or 64 (RegM=2)
    constexpr std::size_t kBN = kSgCols * RegN * kTN;  // 64 (RegN=1) or 128 (RegN=2)
    constexpr std::size_t kBK = 64;                    // 4 DPAS K-steps = 2 Q4 sub-blocks per barrier

    const std::size_t grid_m = (M + kBM - 1) / kBM;
    const std::size_t grid_n = (N + kBN - 1) / kBN;
    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> a_slm(sycl::range<1>(kBM * kBK), h);
        // Zero-transpose B_slm[kBN, kBK] row-major == [kBK, kBN] col_major for DPAS!
        sycl::local_accessor<sycl::half, 1> b_slm(sycl::range<1>(kBN * kBK), h);
        // Per-sub-group scratch tile (8x16 float) for safe bounds-checked epilogue store
        sycl::local_accessor<float, 1> c_slm(sycl::range<1>(kSgsPerWg * kTM * kTN), h);

        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(grid_m, grid_n * kWgSize),
                sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_m = item.get_group(0);
                const std::size_t wg_n = item.get_group(1);
                const std::size_t lid = item.get_local_id(1);
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t sg_m = sg_id / kSgCols;
                const std::size_t sg_n = sg_id % kSgCols;
                const std::size_t lane = sg.get_local_linear_id();

                const std::size_t m_base = wg_m * kBM;
                const std::size_t n_base = wg_n * kBN;

                sycl::multi_ptr<sycl::half, sycl::access::address_space::local_space,
                                sycl::access::decorated::no> a_ptr =
                    a_slm.template get_multi_ptr<sycl::access::decorated::no>();
                sycl::multi_ptr<sycl::half, sycl::access::address_space::local_space,
                                sycl::access::decorated::no> b_ptr =
                    b_slm.template get_multi_ptr<sycl::access::decorated::no>();
                sycl::multi_ptr<float, sycl::access::address_space::local_space,
                                sycl::access::decorated::no> c_ptr =
                    c_slm.template get_multi_ptr<sycl::access::decorated::no>();

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, kTM, kTN>
                    acc[RegM][RegN];
                #pragma unroll
                for (int rm = 0; rm < RegM; ++rm) {
                    #pragma unroll
                    for (int rn = 0; rn < RegN; ++rn) {
                        sycl_mat::joint_matrix_fill(sg, acc[rm][rn], 0.0f);
                    }
                }

                // Loop over K in steps of kBK = 64 (2 Q4 sub-blocks, 4 DPAS K-steps per barrier)
                const std::size_t n_k_tiles = K / kBK;
                for (std::size_t kt = 0; kt < n_k_tiles; ++kt) {
                    const std::size_t k_base = kt * kBK;

                    // 1) Vectorized float4 load of A[kBM, kBK] -> half4 SLM (unit-stride coalesced!)
                    constexpr std::size_t kATotal4 = (kBM * kBK) / 4;
                    auto* a_h4 = reinterpret_cast<sycl::half4*>(a_ptr.get());
                    for (std::size_t idx = lid; idx < kATotal4; idx += kWgSize) {
                        const std::size_t lm = idx / (kBK / 4);
                        const std::size_t lk4 = idx % (kBK / 4);
                        const std::size_t gm = m_base + lm;
                        if (gm < M) {
                            const sycl::float4 v =
                                reinterpret_cast<const sycl::float4*>(X + gm * K + k_base)[lk4];
                            a_h4[idx] = sycl::half4(
                                sycl::half(v.x()), sycl::half(v.y()),
                                sycl::half(v.z()), sycl::half(v.w()));
                        } else {
                            a_h4[idx] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    // 2) Coalesced uint32_t Q4 load + unit-stride half4 SLM write (ZERO transpose!)
                    // Each row has kBK/2 = 32 bytes = 8 uint32_t words (2 sub-blocks of 4 uint32_t).
                    constexpr std::size_t kBWords = kBN * 8;  // 8 uint32_t per row
                    auto* b_h4 = reinterpret_cast<sycl::half4*>(b_ptr.get());
                    for (std::size_t idx = lid; idx < kBWords; idx += kWgSize) {
                        const std::size_t ln = idx >> 3;        // 0..kBN-1
                        const std::size_t w_in_row = idx & 7u;  // 0..7
                        const std::size_t sb_in_tile = w_in_row >> 2;  // 0 or 1
                        const std::size_t u32_in_sb = w_in_row & 3u;   // 0..3
                        const std::size_t gn = n_base + ln;

                        // Each sub-block of 32 weights = 8 half4s in row ln:
                        //   u32_in_sb (0..3) produces lo half4 at offset u32_in_sb, hi half4 at +4
                        const std::size_t dst_base = ln * 16 + sb_in_tile * 8 + u32_in_sb;
                        if (gn < N) {
                            const std::size_t sb_global = kt * 2 + sb_in_tile;
                            const auto* row_u32 =
                                reinterpret_cast<const std::uint32_t*>(qs + gn * row_qs_bytes);
                            const std::uint32_t packed = row_u32[sb_global * 4 + u32_in_sb];
                            const float sc =
                                static_cast<float>(scales[gn * row_scales + (sb_global * 32) / GroupSize]);

                            b_h4[dst_base] = sycl::half4(
                                sycl::half(static_cast<float>(static_cast<int>( packed        & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((packed >>  8) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8) * sc));
                            b_h4[dst_base + 4] = sycl::half4(
                                sycl::half(static_cast<float>(static_cast<int>((packed >>  4) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8) * sc),
                                sycl::half(static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8) * sc));
                        } else {
                            b_h4[dst_base] = sycl::half4(sycl::half(0.0f));
                            b_h4[dst_base + 4] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    sycl::group_barrier(item.get_group());

                    // 3) Execute 4 hardware DPAS K-steps (kk=0,16,32,48) with col_major B load!
                    #pragma unroll
                    for (std::size_t kk = 0; kk < kBK; kk += kTK) {
                        sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::a,
                                               kTM, kTK, sycl_mat::layout::row_major> sub_a[RegM];
                        sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::b,
                                               kTK, kTN, sycl_mat::layout::col_major> sub_b[RegN];

                        #pragma unroll
                        for (int rm = 0; rm < RegM; ++rm) {
                            const std::size_t a_row = (sg_m * RegM + rm) * kTM;
                            sycl_mat::joint_matrix_load(sg, sub_a[rm], a_ptr + a_row * kBK + kk, kBK);
                        }
                        #pragma unroll
                        for (int rn = 0; rn < RegN; ++rn) {
                            const std::size_t b_col = (sg_n * RegN + rn) * kTN;
                            sycl_mat::joint_matrix_load(sg, sub_b[rn], b_ptr + b_col * kBK + kk, kBK);
                        }
                        #pragma unroll
                        for (int rm = 0; rm < RegM; ++rm) {
                            #pragma unroll
                            for (int rn = 0; rn < RegN; ++rn) {
                                sycl_mat::joint_matrix_mad(sg, acc[rm][rn], sub_a[rm], sub_b[rn], acc[rm][rn]);
                            }
                        }
                    }

                    sycl::group_barrier(item.get_group());
                }

                // 4) Bounds-checked epilogue via per-subgroup private 8x16 SLM tile
                auto sg_c_ptr = c_ptr + sg_id * (kTM * kTN);
                #pragma unroll
                for (int rm = 0; rm < RegM; ++rm) {
                    const std::size_t tile_m = m_base + (sg_m * RegM + rm) * kTM;
                    #pragma unroll
                    for (int rn = 0; rn < RegN; ++rn) {
                        const std::size_t tile_n = n_base + (sg_n * RegN + rn) * kTN;
                        sycl_mat::joint_matrix_store(
                            sg, acc[rm][rn], sg_c_ptr, kTN, sycl_mat::layout::row_major);
                        sycl::group_barrier(sg);

                        // 16 lanes write 8 rows x 16 cols (coalesced across N!)
                        const std::size_t gn = tile_n + lane;
                        if (gn < N) {
                            #pragma unroll
                            for (std::size_t r = 0; r < kTM; ++r) {
                                const std::size_t gm = tile_m + r;
                                if (gm < M) {
                                    const float val = sg_c_ptr.get()[r * kTN + lane];
                                    const std::size_t out_idx = gm * N + gn;
                                    Y[out_idx] = (residual != nullptr) ? (val + residual[out_idx]) : val;
                                }
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                }
            });
    });
}
#endif  // SYCL_EXT_ONEAPI_MATRIX

// Portable SLM-tiled FP32 fallback (for devices/tests without DPAS or comparison benchmarking)
template <std::uint32_t GroupSize>
sycl::event launch_gemm_q4_tiled_fallback(
    sycl::queue& q,
    const float* X,
    const std::uint8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kBM = 16;
    constexpr std::size_t kBN = 16;
    constexpr std::size_t kBK = 32;

    const std::size_t grid_m = (M + kBM - 1) / kBM;
    const std::size_t grid_n = (N + kBN - 1) / kBN;
    const std::size_t row_qs_bytes = K >> 1;
    const std::size_t row_scales = K / GroupSize;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> a_slm(sycl::range<1>(kBM * kBK), h);
        sycl::local_accessor<float, 1> b_slm(sycl::range<1>(kBK * kBN), h);

        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(grid_m * kBM, grid_n * kBN),
                sycl::range<2>(kBM, kBN)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lm = item.get_local_id(0);
                const std::size_t ln = item.get_local_id(1);
                const std::size_t gm = item.get_global_id(0);
                const std::size_t gn = item.get_global_id(1);
                const std::size_t m_base = item.get_group(0) * kBM;
                const std::size_t n_base = item.get_group(1) * kBN;

                float acc = 0.0f;
                const std::size_t n_k_tiles = K / kBK;

                for (std::size_t kt = 0; kt < n_k_tiles; ++kt) {
                    const std::size_t k_base = kt * kBK;

                    // Load A[16, 32]: 256 threads load 2 floats each
                    const std::size_t am = m_base + lm;
                    a_slm[lm * kBK + ln] = (am < M) ? X[am * K + k_base + ln] : 0.0f;
                    a_slm[lm * kBK + ln + 16] = (am < M) ? X[am * K + k_base + ln + 16] : 0.0f;

                    // Dequantize B[16, 32] -> b_slm[32, 16]: each (lm=row, ln=byte j) unpacks 2 weights
                    const std::size_t bn_row = n_base + lm;
                    if (bn_row < N) {
                        const std::uint8_t packed = qs[bn_row * row_qs_bytes + kt * 16 + ln];
                        const float sc = static_cast<float>(scales[bn_row * row_scales + (kt * 32) / GroupSize]);
                        b_slm[ln * kBN + lm] = static_cast<float>(static_cast<int>(packed & 0x0Fu) - 8) * sc;
                        b_slm[(ln + 16) * kBN + lm] =
                            static_cast<float>(static_cast<int>((packed >> 4) & 0x0Fu) - 8) * sc;
                    } else {
                        b_slm[ln * kBN + lm] = 0.0f;
                        b_slm[(ln + 16) * kBN + lm] = 0.0f;
                    }

                    sycl::group_barrier(item.get_group());

                    #pragma unroll
                    for (std::size_t k = 0; k < kBK; ++k) {
                        acc = sycl::fma(a_slm[lm * kBK + k], b_slm[k * kBN + ln], acc);
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (gm < M && gn < N) {
                    const std::size_t out_idx = gm * N + gn;
                    Y[out_idx] = (residual != nullptr) ? (acc + residual[out_idx]) : acc;
                }
            });
    });
}

}  // namespace

sycl::event gemm_q4_arc_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual,
    bool force_no_dpas) {
    if (M == 0 || N == 0 || K == 0) {
        return sycl::event{};
    }
    if (!is_q4_dtype(W.dtype)) {
        throw std::invalid_argument("gemm_q4_arc_f32 requires Q4_ARC_G32 or Q4_ARC_G128 tensor.");
    }
    if (M == 1) {
        return gemv_q4_arc_f32(q, X, W, Y, N, K, residual);
    }
    if (M <= 8 && !force_no_dpas) {
        return gemv_q4_arc_small_m_f32(q, X, W, Y, M, N, K, residual);
    }

    const std::uint8_t* qs = W.q4_qs();
    const sycl::half* scales = W.q4_scales();

#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (!force_no_dpas && (K % 64 == 0) && q.get_device().has(sycl::aspect::fp16)) {
        const bool large_m = (M >= 48 && N >= 128);
        if (W.dtype == DType::Q4_ARC_G32) {
            return large_m
                ? launch_gemm_q4_dpas<32, 2, 2>(q, X, qs, scales, Y, residual, M, N, K)
                : launch_gemm_q4_dpas<32, 1, 1>(q, X, qs, scales, Y, residual, M, N, K);
        }
        return large_m
            ? launch_gemm_q4_dpas<128, 2, 2>(q, X, qs, scales, Y, residual, M, N, K)
            : launch_gemm_q4_dpas<128, 1, 1>(q, X, qs, scales, Y, residual, M, N, K);
    }
#endif

    if (W.dtype == DType::Q4_ARC_G32) {
        return launch_gemm_q4_tiled_fallback<32>(q, X, qs, scales, Y, residual, M, N, K);
    }
    return launch_gemm_q4_tiled_fallback<128>(q, X, qs, scales, Y, residual, M, N, K);
}

#ifdef SYCL_EXT_ONEAPI_MATRIX
template <int RegM, int RegN>
sycl::event launch_gemm_q8_dpas(
    sycl::queue& q,
    const float* X,
    const std::int8_t* qs,
    const sycl::half* scales,
    float* Y,
    const float* residual,
    std::size_t M,
    std::size_t N,
    std::size_t K) {
    constexpr std::size_t kTM = 8;
    constexpr std::size_t kTN = 16;
    constexpr std::size_t kTK = 16;
    constexpr std::size_t kSgRows = 4;
    constexpr std::size_t kSgCols = 4;
    constexpr std::size_t kSgsPerWg = kSgRows * kSgCols;
    constexpr std::size_t kWgSize = kSgsPerWg * 16;

    constexpr std::size_t kBM = kSgRows * RegM * kTM;
    constexpr std::size_t kBN = kSgCols * RegN * kTN;
    constexpr std::size_t kBK = 64;

    const std::size_t grid_m = (M + kBM - 1) / kBM;
    const std::size_t grid_n = (N + kBN - 1) / kBN;
    const std::size_t row_scales = K >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> a_slm(sycl::range<1>(kBM * kBK), h);
        sycl::local_accessor<sycl::half, 1> b_slm(sycl::range<1>(kBN * kBK), h);
        sycl::local_accessor<float, 1> c_slm(sycl::range<1>(kSgsPerWg * kTM * kTN), h);

        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(grid_m, grid_n * kWgSize),
                sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_m = item.get_group(0);
                const std::size_t wg_n = item.get_group(1);
                const std::size_t lid = item.get_local_id(1);
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const std::size_t sg_m = sg_id / kSgCols;
                const std::size_t sg_n = sg_id % kSgCols;
                const std::size_t lane = sg.get_local_linear_id();

                const std::size_t m_base = wg_m * kBM;
                const std::size_t n_base = wg_n * kBN;

                auto a_ptr = a_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_ptr = b_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>();

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, kTM, kTN>
                    acc[RegM][RegN];
                #pragma unroll
                for (int rm = 0; rm < RegM; ++rm) {
                    #pragma unroll
                    for (int rn = 0; rn < RegN; ++rn) {
                        sycl_mat::joint_matrix_fill(sg, acc[rm][rn], 0.0f);
                    }
                }

                const std::size_t n_k_tiles = K / kBK;
                for (std::size_t kt = 0; kt < n_k_tiles; ++kt) {
                    const std::size_t k_base = kt * kBK;

                    constexpr std::size_t kATotal4 = (kBM * kBK) / 4;
                    auto* a_h4 = reinterpret_cast<sycl::half4*>(a_ptr.get());
                    for (std::size_t idx = lid; idx < kATotal4; idx += kWgSize) {
                        const std::size_t lm = idx / (kBK / 4);
                        const std::size_t lk4 = idx % (kBK / 4);
                        const std::size_t gm = m_base + lm;
                        if (gm < M) {
                            const sycl::float4 v =
                                reinterpret_cast<const sycl::float4*>(X + gm * K + k_base)[lk4];
                            a_h4[idx] = sycl::half4(
                                sycl::half(v.x()), sycl::half(v.y()),
                                sycl::half(v.z()), sycl::half(v.w()));
                        } else {
                            a_h4[idx] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    // Coalesced char4 Q8_ARC_G32 load -> half4 SLM (zero transpose!)
                    constexpr std::size_t kBTotal4 = (kBN * kBK) / 4;
                    auto* b_h4 = reinterpret_cast<sycl::half4*>(b_ptr.get());
                    for (std::size_t idx = lid; idx < kBTotal4; idx += kWgSize) {
                        const std::size_t ln = idx >> 4;       // 0..kBN-1 (16 half4 per row)
                        const std::size_t lk4 = idx & 15u;     // 0..15
                        const std::size_t gn = n_base + ln;
                        if (gn < N) {
                            const std::size_t gk = k_base + lk4 * 4;
                            const float sc = static_cast<float>(scales[gn * row_scales + (gk >> 5)]);
                            const std::int8_t* p = qs + gn * K + gk;
                            b_h4[idx] = sycl::half4(
                                sycl::half(static_cast<float>(p[0]) * sc),
                                sycl::half(static_cast<float>(p[1]) * sc),
                                sycl::half(static_cast<float>(p[2]) * sc),
                                sycl::half(static_cast<float>(p[3]) * sc));
                        } else {
                            b_h4[idx] = sycl::half4(sycl::half(0.0f));
                        }
                    }

                    sycl::group_barrier(item.get_group());

                    #pragma unroll
                    for (std::size_t kk = 0; kk < kBK; kk += kTK) {
                        sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::a,
                                               kTM, kTK, sycl_mat::layout::row_major> sub_a[RegM];
                        sycl_mat::joint_matrix<sycl::sub_group, sycl::half, sycl_mat::use::b,
                                               kTK, kTN, sycl_mat::layout::col_major> sub_b[RegN];
                        #pragma unroll
                        for (int rm = 0; rm < RegM; ++rm) {
                            const std::size_t a_row = (sg_m * RegM + rm) * kTM;
                            sycl_mat::joint_matrix_load(sg, sub_a[rm], a_ptr + a_row * kBK + kk, kBK);
                        }
                        #pragma unroll
                        for (int rn = 0; rn < RegN; ++rn) {
                            const std::size_t b_col = (sg_n * RegN + rn) * kTN;
                            sycl_mat::joint_matrix_load(sg, sub_b[rn], b_ptr + b_col * kBK + kk, kBK);
                        }
                        #pragma unroll
                        for (int rm = 0; rm < RegM; ++rm) {
                            #pragma unroll
                            for (int rn = 0; rn < RegN; ++rn) {
                                sycl_mat::joint_matrix_mad(sg, acc[rm][rn], sub_a[rm], sub_b[rn], acc[rm][rn]);
                            }
                        }
                    }

                    sycl::group_barrier(item.get_group());
                }

                auto sg_c_ptr = c_ptr + sg_id * (kTM * kTN);
                #pragma unroll
                for (int rm = 0; rm < RegM; ++rm) {
                    const std::size_t tile_m = m_base + (sg_m * RegM + rm) * kTM;
                    #pragma unroll
                    for (int rn = 0; rn < RegN; ++rn) {
                        const std::size_t tile_n = n_base + (sg_n * RegN + rn) * kTN;
                        sycl_mat::joint_matrix_store(
                            sg, acc[rm][rn], sg_c_ptr, kTN, sycl::ext::oneapi::experimental::matrix::layout::row_major);
                        sycl::group_barrier(sg);
                        for (std::size_t r = 0; r < kTM; ++r) {
                            const std::size_t gm = tile_m + r;
                            const std::size_t gn = tile_n + lane;
                            if (gm < M && gn < N) {
                                const std::size_t out_idx = gm * N + gn;
                                const float val = sg_c_ptr[r * kTN + lane];
                                Y[out_idx] = (residual != nullptr) ? (val + residual[out_idx]) : val;
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                }
            });
    });
}
#endif

sycl::event gemm_q8_arc_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual,
    bool force_no_dpas) {
    if (M == 0 || N == 0 || K == 0) return sycl::event{};
    if (!is_q8_dtype(W.dtype) || (K % 32) != 0) {
        throw std::invalid_argument("gemm_q8_arc_f32 requires Q8_ARC_G32 and K%32==0.");
    }
    if (M == 1) return gemv_q8_arc_f32(q, X, W, Y, N, K, residual);
    if (M <= 8 && !force_no_dpas) return gemv_q8_arc_small_m_f32(q, X, W, Y, M, N, K, residual);

    const std::int8_t* qs = W.q8_qs();
    const sycl::half* scales = W.q8_scales();

#ifdef SYCL_EXT_ONEAPI_MATRIX
    if (!force_no_dpas && (K % 64 == 0) && q.get_device().has(sycl::aspect::fp16)) {
        const bool large_m = (M >= 48 && N >= 128);
        return large_m
            ? launch_gemm_q8_dpas<2, 2>(q, X, qs, scales, Y, residual, M, N, K)
            : launch_gemm_q8_dpas<1, 1>(q, X, qs, scales, Y, residual, M, N, K);
    }
#endif

    // Clean SLM-tiled FP32 fallback
    constexpr std::size_t kBM = 16;
    constexpr std::size_t kBN = 16;
    constexpr std::size_t kBK = 16;
    const std::size_t grid_m = (M + kBM - 1) / kBM;
    const std::size_t grid_n = (N + kBN - 1) / kBN;
    const std::size_t row_scales = K >> 5;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> a_slm(sycl::range<1>(kBM * kBK), h);
        sycl::local_accessor<float, 1> b_slm(sycl::range<1>(kBK * kBN), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(grid_m * kBM, grid_n * kBN), sycl::range<2>(kBM, kBN)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lm = item.get_local_id(0);
                const std::size_t ln = item.get_local_id(1);
                const std::size_t gm = item.get_global_id(0);
                const std::size_t gn = item.get_global_id(1);
                const std::size_t m_base = item.get_group(0) * kBM;
                const std::size_t n_base = item.get_group(1) * kBN;

                float acc = 0.0f;
                for (std::size_t k_base = 0; k_base < K; k_base += kBK) {
                    const std::size_t am = m_base + lm;
                    const std::size_t ak = k_base + ln;
                    a_slm[lm * kBK + ln] = (am < M && ak < K) ? X[am * K + ak] : 0.0f;

                    const std::size_t bn_row = n_base + lm;
                    const std::size_t bk = k_base + ln;
                    if (bn_row < N && bk < K) {
                        const float sc = static_cast<float>(scales[bn_row * row_scales + (bk >> 5)]);
                        b_slm[ln * kBN + lm] = static_cast<float>(qs[bn_row * K + bk]) * sc;
                    } else {
                        b_slm[ln * kBN + lm] = 0.0f;
                    }
                    sycl::group_barrier(item.get_group());
                    #pragma unroll
                    for (std::size_t k = 0; k < kBK; ++k) {
                        acc = sycl::fma(a_slm[lm * kBK + k], b_slm[k * kBN + ln], acc);
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (gm < M && gn < N) {
                    const std::size_t out_idx = gm * N + gn;
                    Y[out_idx] = (residual != nullptr) ? (acc + residual[out_idx]) : acc;
                }
            });
    });
}

sycl::event gemm_fp16_f32(
    sycl::queue& q,
    const float* X,
    const sycl::half* W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    if (M == 0 || N == 0 || K == 0) {
        return sycl::event{};
    }
    if (M == 1) {
        return gemv_fp16_f32(q, X, W, Y, N, K, residual);
    }

    constexpr std::size_t kBM = 16;
    constexpr std::size_t kBN = 16;
    constexpr std::size_t kBK = 16;
    const std::size_t grid_m = (M + kBM - 1) / kBM;
    const std::size_t grid_n = (N + kBN - 1) / kBN;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> a_slm(sycl::range<1>(kBM * kBK), h);
        sycl::local_accessor<float, 1> b_slm(sycl::range<1>(kBK * kBN), h);

        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(grid_m * kBM, grid_n * kBN),
                sycl::range<2>(kBM, kBN)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lm = item.get_local_id(0);
                const std::size_t ln = item.get_local_id(1);
                const std::size_t gm = item.get_global_id(0);
                const std::size_t gn = item.get_global_id(1);
                const std::size_t m_base = item.get_group(0) * kBM;
                const std::size_t n_base = item.get_group(1) * kBN;

                float acc = 0.0f;
                for (std::size_t k_base = 0; k_base < K; k_base += kBK) {
                    const std::size_t am = m_base + lm;
                    const std::size_t ak = k_base + ln;
                    a_slm[lm * kBK + ln] = (am < M && ak < K) ? X[am * K + ak] : 0.0f;

                    const std::size_t bn_row = n_base + lm;
                    const std::size_t bk = k_base + ln;
                    b_slm[ln * kBN + lm] =
                        (bn_row < N && bk < K) ? static_cast<float>(W[bn_row * K + bk]) : 0.0f;

                    sycl::group_barrier(item.get_group());
                    #pragma unroll
                    for (std::size_t k = 0; k < kBK; ++k) {
                        acc = sycl::fma(a_slm[lm * kBK + k], b_slm[k * kBN + ln], acc);
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (gm < M && gn < N) {
                    const std::size_t out_idx = gm * N + gn;
                    Y[out_idx] = (residual != nullptr) ? (acc + residual[out_idx]) : acc;
                }
            });
    });
}

sycl::event gemm_f32(
    sycl::queue& q,
    const float* X,
    const float* W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual) {
    if (M == 0 || N == 0 || K == 0) {
        return sycl::event{};
    }

    // 1 work-group (256 threads = 16 SIMD16 sub-groups) per (m, n) when N <= 256 (saturates all 96 EUs!),
    // or 1 SIMD16 sub-group per (m, n) with coalesced float4 loads + SLM for N > 256.
    constexpr std::size_t kWgSize = 256;
    if (N <= 256) {
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(M, N * kWgSize),
                    sycl::range<2>(1, kWgSize)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t m = item.get_group(0);
                    const std::size_t n = item.get_group(1);
                    const std::size_t lid = item.get_local_id(1);
                    const float* xm = X + m * K;
                    const float* wn = W + n * K;

                    float acc = 0.0f;
                    if ((K & 3u) == 0u) {
                        const std::size_t k4 = K >> 2;
                        const auto* x4 = reinterpret_cast<const sycl::float4*>(xm);
                        const auto* w4 = reinterpret_cast<const sycl::float4*>(wn);
                        for (std::size_t i = lid; i < k4; i += kWgSize) {
                            const sycl::float4 xv = x4[i];
                            const sycl::float4 wv = w4[i];
                            acc += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                        }
                    } else {
                        for (std::size_t i = lid; i < K; i += kWgSize) {
                            acc = sycl::fma(xm[i], wn[i], acc);
                        }
                    }

                    const float sum = sycl::reduce_over_group(item.get_group(), acc, sycl::plus<float>());
                    if (lid == 0) {
                        const std::size_t idx = m * N + n;
                        Y[idx] = (residual != nullptr) ? (sum + residual[idx]) : sum;
                    }
                });
        });
    }

    constexpr std::size_t kSgsPerWg = 16;
    const std::size_t n_wgs = (N + kSgsPerWg - 1) / kSgsPerWg;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> x_slm(sycl::range<1>(K), h);
        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(M, n_wgs * kWgSize),
                sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t m = item.get_group(0);
                const std::size_t lid = item.get_local_id(1);
                const float* xm = X + m * K;

                // Cooperative SLM cache of xm (only 8 KiB for K=2048!)
                if ((K & 3u) == 0u) {
                    const std::size_t k4 = K >> 2;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(xm);
                    auto* slm4 = reinterpret_cast<sycl::float4*>(
                        x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                    for (std::size_t i = lid; i < k4; i += kWgSize) {
                        slm4[i] = x4[i];
                    }
                } else {
                    for (std::size_t i = lid; i < K; i += kWgSize) {
                        x_slm[i] = xm[i];
                    }
                }
                sycl::group_barrier(item.get_group());

                const auto sg = item.get_sub_group();
                const std::size_t n = item.get_group(1) * kSgsPerWg + sg.get_group_linear_id();
                if (n >= N) return;
                const std::size_t lane = sg.get_local_linear_id();

                const float* wn = W + n * K;
                float acc = 0.0f;
                if ((K & 3u) == 0u) {
                    const std::size_t k4 = K >> 2;
                    const auto* slm4 = reinterpret_cast<const sycl::float4*>(
                        x_slm.template get_multi_ptr<sycl::access::decorated::no>().get());
                    const auto* w4 = reinterpret_cast<const sycl::float4*>(wn);
                    for (std::size_t i = lane; i < k4; i += 16) {
                        const sycl::float4 xv = slm4[i];
                        const sycl::float4 wv = w4[i];
                        acc += xv.x() * wv.x() + xv.y() * wv.y() + xv.z() * wv.z() + xv.w() * wv.w();
                    }
                } else {
                    for (std::size_t k = lane; k < K; k += 16) {
                        acc = sycl::fma(x_slm[k], wn[k], acc);
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    const std::size_t idx = m * N + n;
                    Y[idx] = (residual != nullptr) ? (sum + residual[idx]) : sum;
                }
            });
    });
}

}  // namespace iearc::kernels
