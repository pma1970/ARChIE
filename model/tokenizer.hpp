#pragma once

#include "model/q4arc_loader.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace iearc {

class BpeTokenizer {
public:
    BpeTokenizer() = default;

    // Loads GPT-2 byte-level BPE vocab & merges from the embedded `__tokenizer.json` tensor.
    static BpeTokenizer from_q4arc(const Q4ArcFile& file);
    static BpeTokenizer from_json(std::string_view tokenizer_json);

    std::vector<std::int32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(std::int32_t id, bool skip_special = false) const;

    // Formats a standard Qwen ChatML prompt (optional thinking mode prefix; pure Instruct when is_qwen3_coder=true).
    static std::string format_qwen_chat(
        std::string_view system_prompt,
        std::string_view user_prompt,
        bool enable_thinking = true,
        bool is_qwen4 = false,
        bool is_qwen3_coder = false);

    // Formats a standard Gemma 4 turn prompt (exact match with Gemma 4 chat_template).
    static std::string format_gemma4_chat(
        std::string_view system_prompt,
        std::string_view user_prompt,
        bool enable_thinking = true);

    // Formats an OpenAI GPT-OSS Harmony prompt (exact match with gpt-oss chat_template).
    static std::string format_gpt_oss_chat(
        std::string_view system_prompt,
        std::string_view user_prompt,
        std::string_view reasoning_effort = "medium");

    // Formats a GLM-4.7-Flash prompt (exact match with GLM-4.7-Flash chat_template).
    static std::string format_glm4_chat(
        std::string_view system_prompt,
        std::string_view user_prompt,
        bool enable_thinking = true);

    std::size_t vocab_size() const noexcept { return id_to_token_.size(); }
    std::int32_t bos_token_id() const noexcept { return bos_token_id_; }
    std::int32_t eos_token_id() const noexcept { return eos_token_id_; }
    std::int32_t eot_token_id() const noexcept { return eot_token_id_; }
    std::int32_t pad_token_id() const noexcept { return pad_token_id_; }
    bool is_gemma4() const noexcept { return is_gemma4_; }
    bool is_eos(std::int32_t id) const noexcept;

private:
    void init_byte_maps();
    void encode_bpe_piece(std::string_view raw_utf8, std::vector<std::int32_t>& out) const;
    void encode_gemma4_span(std::string_view raw_utf8, std::vector<std::int32_t>& out) const;
    void encode_gemma4_piece(std::string_view piece_spm, std::vector<std::int32_t>& out) const;
    std::string decode_gemma4_piece(std::string_view tok_str, std::int32_t tok_type) const;
    std::string bytes_to_bpe_str(std::string_view raw_bytes) const;
    std::string bpe_str_to_bytes(std::string_view bpe_str) const;

    std::vector<std::string> id_to_token_;
    std::vector<std::int32_t> token_types_;
    std::unordered_map<std::string, std::int32_t> token_to_id_;
    std::unordered_map<std::string, std::int32_t> merge_ranks_;

    // Sorted longest-first special tokens for exact greedy matching
    std::vector<std::pair<std::string, std::int32_t>> special_tokens_;

    bool is_gemma4_ = false;
    bool is_gpt4o_ = false;
    std::int32_t bos_token_id_ = -1;
    std::int32_t eos_token_id_ = 248046;
    std::int32_t eot_token_id_ = -1;
    std::int32_t tool_response_token_id_ = -1;
    std::int32_t call_token_id_ = -1;
    std::int32_t observation_token_id_ = -1;
    std::int32_t pad_token_id_ = 248044;
    std::int32_t im_end_token_id_ = -1;
    std::int32_t byte_token_ids_[256];

    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, std::uint8_t> unicode_to_byte_;
};

}  // namespace iearc
