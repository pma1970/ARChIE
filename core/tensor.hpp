#pragma once

#include "core/memory.hpp"

#include <sycl/sycl.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace iearc {

enum class DType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q4_ARC_G32 = 3,   // Symmetric 4-bit, group_size=32, SoA: [qs_64B_aligned][fp16_scales]
    Q4_ARC_G128 = 4,  // Symmetric 4-bit, group_size=128, SoA: [qs_64B_aligned][fp16_scales]
    I32 = 5,
    U8 = 6,
    Q8_ARC_G32 = 7,   // Symmetric 8-bit int8, group_size=32, SoA: [int8_qs_64B_aligned][fp16_scales]
};

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:         return "F32";
        case DType::F16:         return "F16";
        case DType::BF16:        return "BF16";
        case DType::Q4_ARC_G32:  return "Q4_ARC_G32";
        case DType::Q4_ARC_G128: return "Q4_ARC_G128";
        case DType::I32:         return "I32";
        case DType::U8:          return "U8";
        case DType::Q8_ARC_G32:  return "Q8_ARC_G32";
    }
    return "UNKNOWN";
}

inline std::uint32_t dtype_group_size(DType dt) {
    switch (dt) {
        case DType::Q4_ARC_G32:  return 32;
        case DType::Q4_ARC_G128: return 128;
        case DType::Q8_ARC_G32:  return 32;
        default:                 return 1;
    }
}

inline bool is_q4_dtype(DType dt) {
    return dt == DType::Q4_ARC_G32 || dt == DType::Q4_ARC_G128;
}

inline bool is_q8_dtype(DType dt) {
    return dt == DType::Q8_ARC_G32;
}

// Compute exact byte size of tensor data in .q4arc SoA layout.
// For Q4_ARC_G{32,128}:
//   - qs_bytes     = numel / 2 (packed 2 nibbles/byte, split lo=0..15, hi=16..31 per 32-elem sub-block)
//   - scales_off   = align_up(qs_bytes, 64)
//   - scales_bytes = (numel / group_size) * sizeof(uint16_t)  (IEEE-754 fp16)
//   - total_bytes  = align_up(scales_off + scales_bytes, 64)
inline std::size_t q4_qs_bytes(std::uint64_t numel) {
    return static_cast<std::size_t>(numel / 2);
}

inline std::size_t q4_scales_offset(std::uint64_t numel) {
    return align_up(q4_qs_bytes(numel), kCacheLineAlign);
}

inline std::size_t q8_scales_offset(std::uint64_t numel) {
    return align_up(static_cast<std::size_t>(numel), kCacheLineAlign);
}

inline std::size_t tensor_storage_bytes(DType dt, std::uint64_t numel) {
    switch (dt) {
        case DType::F32:
        case DType::I32:
            return static_cast<std::size_t>(numel * 4);
        case DType::F16:
        case DType::BF16:
            return static_cast<std::size_t>(numel * 2);
        case DType::U8:
            return static_cast<std::size_t>(numel);
        case DType::Q4_ARC_G32:
        case DType::Q4_ARC_G128: {
            const std::uint32_t gs = dtype_group_size(dt);
            if (numel % gs != 0) {
                throw std::invalid_argument("Q4_ARC tensor numel must be divisible by group_size.");
            }
            const std::size_t sc_off = q4_scales_offset(numel);
            const std::size_t sc_bytes = static_cast<std::size_t>((numel / gs) * 2);
            return align_up(sc_off + sc_bytes, kCacheLineAlign);
        }
        case DType::Q8_ARC_G32: {
            if (numel % 32 != 0) {
                throw std::invalid_argument("Q8_ARC_G32 tensor numel must be divisible by 32.");
            }
            const std::size_t sc_off = q8_scales_offset(numel);
            const std::size_t sc_bytes = static_cast<std::size_t>((numel / 32) * 2);
            return align_up(sc_off + sc_bytes, kCacheLineAlign);
        }
    }
    throw std::invalid_argument("Unsupported DType.");
}

struct TensorView {
    std::string name;
    DType dtype = DType::F32;
    std::uint32_t ndim = 0;
    std::array<std::uint64_t, 4> shape{1, 1, 1, 1};  // row-major: [d0, d1, d2, d3] (innermost = shape[ndim-1])
    void* data = nullptr;
    std::size_t byte_size = 0;

    std::uint64_t numel() const noexcept {
        if (ndim == 0) return 0;
        std::uint64_t n = 1;
        for (std::uint32_t i = 0; i < ndim; ++i) {
            n *= shape[i];
        }
        return n;
    }

    template <typename T>
    T* ptr() noexcept { return static_cast<T*>(data); }

    template <typename T>
    const T* ptr() const noexcept { return static_cast<const T*>(data); }

    const std::uint8_t* q4_qs() const noexcept {
        return static_cast<const std::uint8_t*>(data);
    }

    const sycl::half* q4_scales() const noexcept {
        const auto* base = static_cast<const std::uint8_t*>(data);
        return reinterpret_cast<const sycl::half*>(base + q4_scales_offset(numel()));
    }

    const std::int8_t* q8_qs() const noexcept {
        return static_cast<const std::int8_t*>(data);
    }

    const sycl::half* q8_scales() const noexcept {
        const auto* base = static_cast<const std::uint8_t*>(data);
        return reinterpret_cast<const sycl::half*>(base + q8_scales_offset(numel()));
    }
};

// CPU reference dequantization of Q4_ARC_G32 / Q4_ARC_G128 into FP32.
// Layout per 32-element sub-block (16 bytes):
//   byte[j] (j=0..15): lo nibble = elem[j] + 8, hi nibble = elem[j+16] + 8
// Each group of `group_size` elements shares one FP16 scale.
inline void dequantize_q4_arc_cpu(const TensorView& t, std::vector<float>& out) {
    if (!is_q4_dtype(t.dtype)) {
        throw std::invalid_argument("dequantize_q4_arc_cpu requires Q4_ARC_G32 or Q4_ARC_G128.");
    }
    const std::uint64_t n = t.numel();
    const std::uint32_t gs = dtype_group_size(t.dtype);
    out.resize(static_cast<std::size_t>(n));

    const std::uint8_t* qs = t.q4_qs();
    const sycl::half* scales = t.q4_scales();

    const std::uint64_t n_sub32 = n / 32;
    for (std::uint64_t sb = 0; sb < n_sub32; ++sb) {
        const std::uint64_t grp = (sb * 32) / gs;
        const float scale = static_cast<float>(scales[grp]);
        const std::uint8_t* sb_qs = qs + sb * 16;
        float* dst = out.data() + sb * 32;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const std::uint8_t b = sb_qs[j];
            const int q_lo = static_cast<int>(b & 0x0Fu) - 8;
            const int q_hi = static_cast<int>((b >> 4) & 0x0Fu) - 8;
            dst[j] = static_cast<float>(q_lo) * scale;
            dst[j + 16] = static_cast<float>(q_hi) * scale;
        }
    }
}

}  // namespace iearc
