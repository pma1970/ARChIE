#pragma once

#include "core/tensor.hpp"

#include <cstdint>

namespace iearc {

constexpr char kQ4ArcMagic[8] = {'Q', '4', 'A', 'R', 'C', '\0', '\0', '\0'};
constexpr std::uint32_t kQ4ArcVersion = 1;
constexpr std::uint32_t kQ4ArcAlignment = 64;
constexpr std::uint32_t kQ4ArcPageAlign = 4096;

enum Q4ArcFlags : std::uint32_t {
    kQ4ArcFlagNone = 0,
    kQ4ArcFlagHasTokenizer = 1u << 0,
    kQ4ArcFlagFp16Verify = 1u << 1,
};

#pragma pack(push, 1)

struct Q4ArcHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t flags;
    std::uint32_t alignment;
    std::uint32_t n_tensors;
    std::uint64_t metadata_offset;
    std::uint64_t metadata_size;
    std::uint64_t tensor_table_offset;
    std::uint64_t tensor_table_size;
    std::uint64_t data_offset;
    std::uint64_t data_size;
    std::uint64_t file_size;
    std::uint64_t reserved[6];
};

struct Q4ArcTensorEntry {
    char name[64];
    std::uint32_t dtype;
    std::uint32_t ndim;
    std::uint64_t shape[4];   // Row-major: shape[ndim-1] is contiguous inner dim K
    std::uint64_t data_offset;  // Relative to Q4ArcHeader::data_offset, 64B aligned
    std::uint64_t byte_size;
    std::uint64_t reserved;
};

#pragma pack(pop)

static_assert(sizeof(Q4ArcHeader) == 128, "Q4ArcHeader must be exactly 128 bytes");
static_assert(sizeof(Q4ArcTensorEntry) == 128, "Q4ArcTensorEntry must be exactly 128 bytes");

}  // namespace iearc
