#include "model/ple_sidecar.hpp"
#include "core/log.hpp"

#include <sycl/sycl.hpp>

#include <cstring>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace iearc {

namespace {

constexpr std::uint32_t kGgmlTypeF32 = 0;
constexpr std::uint32_t kGgmlTypeF16 = 1;
constexpr std::uint32_t kGgmlTypeQ4_0 = 2;
constexpr std::uint32_t kGgmlTypeQ8_0 = 8;
constexpr std::uint32_t kGgmlTypeIQ4_NL = 20;
constexpr std::uint32_t kGgmlTypeBF16 = 30;

constexpr float kIq4NlLut[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f,
};

inline float fp16_bits_to_f32(std::uint16_t bits) noexcept {
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

inline std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

struct Cursor {
    const std::uint8_t* p;
    const std::uint8_t* end;

    template <typename T>
    T read() {
        if (static_cast<std::size_t>(end - p) < sizeof(T)) {
            throw std::runtime_error("Unexpected EOF while parsing PLE GGUF header.");
        }
        T v{};
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string read_str() {
        const std::uint64_t n = read<std::uint64_t>();
        if (static_cast<std::size_t>(end - p) < n) {
            throw std::runtime_error("Unexpected EOF while reading GGUF string.");
        }
        std::string s(reinterpret_cast<const char*>(p), static_cast<std::size_t>(n));
        p += n;
        return s;
    }

    void skip_val(std::uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3:         p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 10: case 11: case 12: p += 8; break;
            case 8: (void)read_str(); break;
            case 9: {
                const std::uint32_t et = read<std::uint32_t>();
                const std::uint64_t cnt = read<std::uint64_t>();
                for (std::uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default:
                throw std::runtime_error("Unknown GGUF metadata value type in PLE sidecar.");
        }
    }
};

}  // namespace

PleSidecarTable::~PleSidecarTable() {
    close();
}

PleSidecarTable::PleSidecarTable(PleSidecarTable&& other) noexcept
    : file_handle_(other.file_handle_),
      map_handle_(other.map_handle_),
      map_base_(other.map_base_),
      file_size_(other.file_size_),
      tensor_data_(other.tensor_data_),
      num_rows_(other.num_rows_),
      head_dim_(other.head_dim_),
      row_bytes_(other.row_bytes_),
      ggml_type_(other.ggml_type_) {
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
    other.map_base_ = nullptr;
    other.tensor_data_ = nullptr;
}

PleSidecarTable& PleSidecarTable::operator=(PleSidecarTable&& other) noexcept {
    if (this != &other) {
        close();
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
        map_base_ = other.map_base_;
        file_size_ = other.file_size_;
        tensor_data_ = other.tensor_data_;
        num_rows_ = other.num_rows_;
        head_dim_ = other.head_dim_;
        row_bytes_ = other.row_bytes_;
        ggml_type_ = other.ggml_type_;
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
        other.map_base_ = nullptr;
        other.tensor_data_ = nullptr;
    }
    return *this;
}

void PleSidecarTable::close() noexcept {
#ifdef _WIN32
    if (map_base_) {
        UnmapViewOfFile(map_base_);
        map_base_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#endif
    tensor_data_ = nullptr;
}

PleSidecarTable PleSidecarTable::open_gguf(const std::string& gguf_path) {
    PleSidecarTable tbl;
#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        gguf_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open PLE sidecar GGUF: " + gguf_path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
        CloseHandle(hFile);
        throw std::runtime_error("Invalid PLE sidecar file size: " + gguf_path);
    }
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        throw std::runtime_error("CreateFileMapping failed for PLE sidecar: " + gguf_path);
    }
    void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("MapViewOfFile failed for PLE sidecar: " + gguf_path);
    }
    tbl.file_handle_ = hFile;
    tbl.map_handle_ = hMap;
    tbl.map_base_ = static_cast<const std::uint8_t*>(base);
    tbl.file_size_ = static_cast<std::size_t>(li.QuadPart);
#else
    throw std::runtime_error("PleSidecarTable Win32 mmap required on Windows.");
#endif

    Cursor cur{tbl.map_base_, tbl.map_base_ + tbl.file_size_};
    const std::uint32_t magic = cur.read<std::uint32_t>();
    if (magic != 0x46554747u) {  // "GGUF"
        throw std::runtime_error("PLE sidecar is not a valid GGUF file: " + gguf_path);
    }
    const std::uint32_t ver = cur.read<std::uint32_t>();
    const std::uint64_t n_tensors = cur.read<std::uint64_t>();
    const std::uint64_t n_kv = cur.read<std::uint64_t>();
    (void)ver;

    std::uint64_t alignment = 32;
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = cur.read_str();
        const std::uint32_t vt = cur.read<std::uint32_t>();
        if (key == "general.alignment" && vt == 4) {
            alignment = cur.read<std::uint32_t>();
        } else {
            cur.skip_val(vt);
        }
    }

    bool found = false;
    std::uint64_t tensor_rel_off = 0;
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        const std::string name = cur.read_str();
        const std::uint32_t ndim = cur.read<std::uint32_t>();
        std::uint64_t dims[4] = {1, 1, 1, 1};
        for (std::uint32_t d = 0; d < ndim; ++d) {
            dims[d] = cur.read<std::uint64_t>();
        }
        const std::uint32_t ttype = cur.read<std::uint32_t>();
        const std::uint64_t off = cur.read<std::uint64_t>();
        if (name == "per_layer_token_embd.weight") {
            found = true;
            tbl.head_dim_ = static_cast<std::size_t>(dims[0]);
            tbl.num_rows_ = dims[1];
            tbl.ggml_type_ = ttype;
            tensor_rel_off = off;
        }
    }
    if (!found) {
        throw std::runtime_error("PLE sidecar GGUF missing 'per_layer_token_embd.weight': " + gguf_path);
    }

    const std::uint64_t header_end = static_cast<std::uint64_t>(cur.p - tbl.map_base_);
    const std::uint64_t data_start = align_up_u64(header_end, alignment);
    tbl.tensor_data_ = tbl.map_base_ + data_start + tensor_rel_off;

    switch (tbl.ggml_type_) {
        case kGgmlTypeF32:    tbl.row_bytes_ = tbl.head_dim_ * 4; break;
        case kGgmlTypeF16:
        case kGgmlTypeBF16:   tbl.row_bytes_ = tbl.head_dim_ * 2; break;
        case kGgmlTypeQ8_0:   tbl.row_bytes_ = (tbl.head_dim_ / 32) * 34; break;
        case kGgmlTypeQ4_0:
        case kGgmlTypeIQ4_NL: tbl.row_bytes_ = (tbl.head_dim_ / 32) * 18; break;
        default:
            throw std::runtime_error("Unsupported PLE sidecar GGML type: " + std::to_string(tbl.ggml_type_));
    }

    std::ostringstream oss;
    oss << "Mounted PLE sidecar '" << gguf_path << "' (" << format_bytes(tbl.file_size_)
        << ", rows=" << tbl.num_rows_ << ", dim=" << tbl.head_dim_
        << ", row_bytes=" << tbl.row_bytes_ << ", 0 B GPU VRAM!)";
    log_msg(LogLevel::Info, "ple", oss.str());
    return tbl;
}

void PleSidecarTable::compute_row_indices(
    const PleHashConfig& cfg,
    const std::int32_t* tokens,
    std::size_t M,
    const std::vector<std::int32_t>& prev_history,
    std::int32_t* out_indices) {
    // Exact qwen4exp.cpp lines 1634-1660 n-gram multiplicative-XOR hash with EOS window reset
    const std::size_t n_gram = cfg.ngram_size;
    const std::size_t n_heads = cfg.n_heads;
    const std::size_t per_gram = cfg.heads_per_ngram;
    const std::int32_t eos = cfg.eos_token_id;
    const std::size_t hist_len = prev_history.size();

    std::uint64_t ctx[8];
    for (std::size_t i = 0; i < M; ++i) {
        ctx[0] = static_cast<std::uint64_t>(tokens[i]);
        bool cut = false;
        for (std::size_t s = 1; s < n_gram; ++s) {
            std::int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[i - s];
                } else {
                    const std::size_t back = s - i;
                    if (hist_len >= back) {
                        t = prev_history[hist_len - back];
                    }
                }
            }
            cut = cut || (t < 0) || (t == eos);
            ctx[s] = static_cast<std::uint64_t>(cut ? eos : t);
        }

        for (std::size_t n = 2; n <= n_gram; ++n) {
            std::uint64_t mixed = ctx[0] * cfg.layer_multipliers[0];
            for (std::size_t j = 1; j < n; ++j) {
                mixed ^= ctx[j] * cfg.layer_multipliers[j];
            }
            const std::size_t base = (n - 2) * per_gram;
            for (std::size_t g = 0; g < per_gram; ++g) {
                const std::size_t h_i = base + g;
                out_indices[i * n_heads + h_i] = static_cast<std::int32_t>(
                    (mixed % cfg.head_vocab_sizes[h_i]) + cfg.head_offsets[h_i]);
            }
        }
    }
}

void PleSidecarTable::dequant_row_iq4_nl(
    const std::uint8_t* src_row,
    float* dst_f32,
    std::size_t dim) {
    const std::size_t nb = dim / 32;
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = src_row + b * 18;
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_bits_to_f32(d_bits);
        const std::uint8_t* qs = blk + 2;
        float* y = dst_f32 + b * 32;
        for (std::size_t j = 0; j < 16; ++j) {
            y[j]      = d * kIq4NlLut[qs[j] & 0x0Fu];
            y[j + 16] = d * kIq4NlLut[(qs[j] >> 4) & 0x0Fu];
        }
    }
}

void PleSidecarTable::dequant_row(std::uint64_t row_idx, float* dst_f32) const {
    const std::uint8_t* src = tensor_data_ + row_idx * row_bytes_;
    if (ggml_type_ == kGgmlTypeIQ4_NL) {
        dequant_row_iq4_nl(src, dst_f32, head_dim_);
        return;
    }
    if (ggml_type_ == kGgmlTypeF32) {
        std::memcpy(dst_f32, src, head_dim_ * sizeof(float));
        return;
    }
    if (ggml_type_ == kGgmlTypeF16) {
        const auto* h = reinterpret_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < head_dim_; ++i) dst_f32[i] = fp16_bits_to_f32(h[i]);
        return;
    }
    if (ggml_type_ == kGgmlTypeBF16) {
        const auto* h = reinterpret_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < head_dim_; ++i) {
            const std::uint32_t u = static_cast<std::uint32_t>(h[i]) << 16;
            std::memcpy(&dst_f32[i], &u, 4);
        }
        return;
    }
    if (ggml_type_ == kGgmlTypeQ4_0) {
        const std::size_t nb = head_dim_ / 32;
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = src + b * 18;
            std::uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            const float d = fp16_bits_to_f32(d_bits);
            const std::uint8_t* qs = blk + 2;
            float* y = dst_f32 + b * 32;
            for (std::size_t j = 0; j < 16; ++j) {
                y[j]      = d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8);
                y[j + 16] = d * static_cast<float>(static_cast<int>((qs[j] >> 4) & 0x0Fu) - 8);
            }
        }
        return;
    }
    if (ggml_type_ == kGgmlTypeQ8_0) {
        const std::size_t nb = head_dim_ / 32;
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = src + b * 34;
            std::uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            const float d = fp16_bits_to_f32(d_bits);
            const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
            float* y = dst_f32 + b * 32;
            for (std::size_t j = 0; j < 32; ++j) y[j] = d * static_cast<float>(qs[j]);
        }
        return;
    }
}

void PleSidecarTable::lookup_f32(
    const PleHashConfig& cfg,
    const std::int32_t* tokens,
    std::size_t M,
    const std::vector<std::int32_t>& prev_history,
    float* out_f32) const {
    const std::size_t n_heads = cfg.n_heads;
    const std::size_t dim = cfg.head_dim;
    const std::size_t total_rows = M * n_heads;
    std::vector<std::int32_t> indices(total_rows);
    compute_row_indices(cfg, tokens, M, prev_history, indices.data());

#ifdef _WIN32
    // Issue all random PLE mmap page faults in parallel to the NVMe SSD queue via PrefetchVirtualMemory!
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges(total_rows);
    for (std::size_t i = 0; i < total_rows; ++i) {
        const std::uint64_t r = static_cast<std::uint64_t>(indices[i]);
        ranges[i].VirtualAddress = const_cast<std::uint8_t*>(tensor_data_ + r * row_bytes_);
        ranges[i].NumberOfBytes = row_bytes_;
    }
    PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
#endif

    for (std::size_t i = 0; i < total_rows; ++i) {
        const std::uint64_t r = static_cast<std::uint64_t>(indices[i]);
        dequant_row(r, out_f32 + i * dim);
    }
}

}  // namespace iearc
