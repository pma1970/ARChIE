#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace iearc {

struct PleHashConfig {
    std::size_t ple_layer = 1;
    std::size_t ngram_size = 3;
    std::size_t heads_per_ngram = 8;
    std::size_t n_heads = 16;          // (ngram_size - 1) * heads_per_ngram
    std::size_t head_dim = 128;        // embedding_length_per_layer_input
    std::size_t conv_kernel = 4;
    std::int32_t eos_token_id = 248044;
    std::vector<std::uint64_t> layer_multipliers;  // [ngram_size]
    std::vector<std::uint32_t> head_offsets;       // [n_heads]
    std::vector<std::uint32_t> head_vocab_sizes;   // [n_heads]
};

// Zero-VRAM Win32 mmap reader for Qwen4's massive `per_layer_token_embd.weight`
// (e.g. 10.73 GiB IQ4_NL split-2 GGUF). Never copies into GPU USM or RAM;
// dequantizes ONLY the `n_heads` (16) hashed rows per token (~1.15 KiB/tok) on CPU!
class PleSidecarTable {
public:
    PleSidecarTable() = default;
    ~PleSidecarTable();

    PleSidecarTable(const PleSidecarTable&) = delete;
    PleSidecarTable& operator=(const PleSidecarTable&) = delete;
    PleSidecarTable(PleSidecarTable&& other) noexcept;
    PleSidecarTable& operator=(PleSidecarTable&& other) noexcept;

    static PleSidecarTable open_gguf(const std::string& gguf_path);

    bool is_open() const noexcept { return tensor_data_ != nullptr; }
    std::uint64_t num_rows() const noexcept { return num_rows_; }
    std::size_t head_dim() const noexcept { return head_dim_; }
    std::uint32_t ggml_type() const noexcept { return ggml_type_; }
    std::size_t file_size() const noexcept { return file_size_; }

    // Computes exact qwen4exp n-gram hashes for tokens[0..M-1] given prior sequence history
    // `prev_history` (all tokens before this chunk) and gathers/dequantizes into `out_f32 [M, n_heads * head_dim]`.
    void lookup_f32(
        const PleHashConfig& cfg,
        const std::int32_t* tokens,
        std::size_t M,
        const std::vector<std::int32_t>& prev_history,
        float* out_f32) const;

    // Pure hash helper (exposed for unit tests)
    static void compute_row_indices(
        const PleHashConfig& cfg,
        const std::int32_t* tokens,
        std::size_t M,
        const std::vector<std::int32_t>& prev_history,
        std::int32_t* out_indices);

    // Pure IQ4_NL single-row dequant helper (exposed for unit tests)
    static void dequant_row_iq4_nl(
        const std::uint8_t* src_row,
        float* dst_f32,
        std::size_t dim);

private:
    void close() noexcept;
    void dequant_row(std::uint64_t row_idx, float* dst_f32) const;

    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
    const std::uint8_t* map_base_ = nullptr;
    std::size_t file_size_ = 0;

    const std::uint8_t* tensor_data_ = nullptr;
    std::uint64_t num_rows_ = 0;
    std::size_t head_dim_ = 0;
    std::size_t row_bytes_ = 0;
    std::uint32_t ggml_type_ = 0;
};

}  // namespace iearc
