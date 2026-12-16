#include "model/tokenizer.hpp"
#include "core/log.hpp"
#include "model/json_min.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace iearc {

namespace {

// Returns length of UTF-8 codepoint starting at s[pos]
std::size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0u) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

// Exact fast C++ implementation of Qwen's official GPT-2/cl100k pre-tokenizer regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string_view> pretokenize_qwen(std::string_view text) {
    std::vector<std::string_view> pieces;
    const std::size_t n = text.size();
    std::size_t i = 0;

    auto is_ascii_letter = [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto is_space = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    auto is_word_byte = [&](unsigned char c) { return is_ascii_letter(c) || c >= 0x80u; };
    auto lower_ascii = [](unsigned char c) -> unsigned char {
        return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + 32) : c;
    };

    while (i < n) {
        const std::size_t start = i;
        const unsigned char c = static_cast<unsigned char>(text[i]);

        // 1) Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c == '\'' && i + 1 < n) {
            const unsigned char c1 = lower_ascii(static_cast<unsigned char>(text[i + 1]));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                i += 2;
                pieces.push_back(text.substr(start, 2));
                continue;
            }
            if (i + 2 < n) {
                const unsigned char c2 = lower_ascii(static_cast<unsigned char>(text[i + 2]));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3;
                    pieces.push_back(text.substr(start, 3));
                    continue;
                }
            }
        }

        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_word_byte(c)) {
            while (i < n && is_word_byte(static_cast<unsigned char>(text[i]))) {
                i += utf8_char_len(static_cast<unsigned char>(text[i]));
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }
        if (c != '\r' && c != '\n' && !is_digit(c) &&
            i + 1 < n && is_word_byte(static_cast<unsigned char>(text[i + 1]))) {
            ++i;
            while (i < n && is_word_byte(static_cast<unsigned char>(text[i]))) {
                i += utf8_char_len(static_cast<unsigned char>(text[i]));
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 3) Single digit: \p{N}
        if (is_digit(c)) {
            ++i;
            pieces.push_back(text.substr(start, 1));
            continue;
        }

        // 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
        auto is_punct = [&](unsigned char ch) {
            return !is_space(ch) && !is_word_byte(ch) && !is_digit(ch);
        };
        if (is_punct(c) || (c == ' ' && i + 1 < n && is_punct(static_cast<unsigned char>(text[i + 1])))) {
            if (c == ' ') ++i;
            while (i < n && is_punct(static_cast<unsigned char>(text[i]))) ++i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        // 5) \s*[\r\n]+
        if (is_space(c)) {
            std::size_t j = i;
            std::size_t last_nl = n;
            while (j < n && is_space(static_cast<unsigned char>(text[j]))) {
                if (text[j] == '\r' || text[j] == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != n) {
                i = last_nl + 1;
                pieces.push_back(text.substr(start, i - start));
                continue;
            }
            // 6) \s+(?!\S)  (leave the final space before a non-space if run length > 1)
            if (j < n && j - i > 1) {
                i = j - 1;
            } else {
                i = j;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        ++i;
        pieces.push_back(text.substr(start, i - start));
    }
    return pieces;
}

}  // namespace

void BpeTokenizer::init_byte_maps() {
    // Standard GPT-2 bytes_to_unicode() bijection
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);

    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }

    unicode_to_byte_.clear();
    for (std::size_t i = 0; i < bs.size(); ++i) {
        std::string u8;
        json::detail::append_utf8(u8, static_cast<std::uint32_t>(cs[i]));
        byte_to_unicode_[bs[i]] = u8;
        unicode_to_byte_[u8] = static_cast<std::uint8_t>(bs[i]);
    }
}

BpeTokenizer BpeTokenizer::from_q4arc(const Q4ArcFile& file) {
    if (!file.has_tensor("__tokenizer.json")) {
        throw std::runtime_error(".q4arc file does not contain embedded '__tokenizer.json' tensor.");
    }
    const TensorView& tok_t = file.mmap_tensor("__tokenizer.json");
    std::string_view sv(tok_t.ptr<const char>(), tok_t.byte_size);
    return from_json(sv);
}

BpeTokenizer BpeTokenizer::from_json(std::string_view tokenizer_json) {
    ScopedTimer timer("load_tokenizer");
    BpeTokenizer tok;
    tok.init_byte_maps();

    const json::Value root = json::parse(tokenizer_json);
    if (const auto* eos = root.find("eos_token_id")) {
        if (eos->is_number()) tok.eos_token_id_ = static_cast<std::int32_t>(eos->as_int());
    }
    if (const auto* pad = root.find("padding_token_id")) {
        if (pad->is_number()) tok.pad_token_id_ = static_cast<std::int32_t>(pad->as_int());
    }

    const auto* tokens_v = root.find("tokens");
    if (!tokens_v || !tokens_v->is_array()) {
        throw std::runtime_error("Tokenizer JSON missing 'tokens' array.");
    }
    const auto& tokens_arr = tokens_v->as_array();
    tok.id_to_token_.reserve(tokens_arr.size());
    tok.token_to_id_.reserve(tokens_arr.size());

    for (std::size_t i = 0; i < tokens_arr.size(); ++i) {
        const std::string& s = tokens_arr[i].as_string();
        tok.id_to_token_.push_back(s);
        tok.token_to_id_[s] = static_cast<std::int32_t>(i);
    }

    if (const auto* tt_v = root.find("token_type"); tt_v && tt_v->is_array()) {
        const auto& tt_arr = tt_v->as_array();
        tok.token_types_.reserve(tt_arr.size());
        for (std::size_t i = 0; i < tt_arr.size(); ++i) {
            const std::int32_t tt = static_cast<std::int32_t>(tt_arr[i].as_int());
            tok.token_types_.push_back(tt);
            // GGUF token_type == 3 (CONTROL) or 4 (USER_DEFINED)
            if ((tt == 3 || tt == 4) && i < tok.id_to_token_.size() && !tok.id_to_token_[i].empty()) {
                tok.special_tokens_.emplace_back(tok.id_to_token_[i], static_cast<std::int32_t>(i));
            }
        }
    }

    // Sort special tokens longest-first for greedy matching
    std::sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    if (auto it = tok.token_to_id_.find("<|im_end|>"); it != tok.token_to_id_.end()) {
        tok.im_end_token_id_ = it->second;
    }

    if (const auto* merges_v = root.find("merges"); merges_v && merges_v->is_array()) {
        const auto& merges_arr = merges_v->as_array();
        tok.merge_ranks_.reserve(merges_arr.size());
        for (std::size_t i = 0; i < merges_arr.size(); ++i) {
            tok.merge_ranks_[merges_arr[i].as_string()] = static_cast<std::int32_t>(i);
        }
    }

    std::ostringstream oss;
    oss << "Loaded GPT-2 BPE tokenizer (" << tok.id_to_token_.size() << " tokens, "
        << tok.merge_ranks_.size() << " merges, " << tok.special_tokens_.size()
        << " special tokens, eos=" << tok.eos_token_id_ << ") in "
        << static_cast<int>(timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "tokenizer", oss.str());
    return tok;
}

bool BpeTokenizer::is_eos(std::int32_t id) const noexcept {
    return id == eos_token_id_ || (im_end_token_id_ >= 0 && id == im_end_token_id_);
}

std::string BpeTokenizer::bytes_to_bpe_str(std::string_view raw_bytes) const {
    std::string out;
    out.reserve(raw_bytes.size() * 2);
    for (unsigned char b : raw_bytes) {
        out.append(byte_to_unicode_[b]);
    }
    return out;
}

std::string BpeTokenizer::bpe_str_to_bytes(std::string_view bpe_str) const {
    std::string out;
    out.reserve(bpe_str.size());
    std::size_t i = 0;
    while (i < bpe_str.size()) {
        const std::size_t len = utf8_char_len(static_cast<unsigned char>(bpe_str[i]));
        std::string key(bpe_str.substr(i, std::min(len, bpe_str.size() - i)));
        auto it = unicode_to_byte_.find(key);
        if (it != unicode_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(key);
        }
        i += len;
    }
    return out;
}

void BpeTokenizer::encode_bpe_piece(std::string_view raw_utf8, std::vector<std::int32_t>& out) const {
    if (raw_utf8.empty()) return;

    // Fast path: whole piece already in vocab
    const std::string bpe_full = bytes_to_bpe_str(raw_utf8);
    if (auto it = token_to_id_.find(bpe_full); it != token_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    // Split into initial per-byte BPE unicode symbols
    std::vector<std::string> word;
    word.reserve(raw_utf8.size());
    for (unsigned char b : raw_utf8) {
        word.push_back(byte_to_unicode_[b]);
    }

    std::string pair_key;
    while (word.size() > 1) {
        std::int32_t best_rank = std::numeric_limits<std::int32_t>::max();
        std::size_t best_idx = word.size();

        for (std::size_t i = 0; i + 1 < word.size(); ++i) {
            pair_key.clear();
            pair_key.append(word[i]);
            pair_key.push_back(' ');
            pair_key.append(word[i + 1]);
            auto it = merge_ranks_.find(pair_key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }

        if (best_idx == word.size()) {
            break;
        }

        word[best_idx].append(word[best_idx + 1]);
        word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto& sym : word) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Byte fallback
            for (unsigned char b : bpe_str_to_bytes(sym)) {
                auto bit = token_to_id_.find(byte_to_unicode_[b]);
                if (bit != token_to_id_.end()) {
                    out.push_back(bit->second);
                }
            }
        }
    }
}

std::vector<std::int32_t> BpeTokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<std::int32_t> out;
    if (text.empty()) return out;

    auto encode_plain = [&](std::string_view span) {
        for (const auto piece : pretokenize_qwen(span)) {
            encode_bpe_piece(piece, out);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        encode_plain(text);
        return out;
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
        // Find earliest matching special token starting at or after pos
        std::size_t next_pos = std::string_view::npos;
        std::size_t match_len = 0;
        std::int32_t match_id = -1;

        for (const auto& [st, sid] : special_tokens_) {
            const std::size_t found = text.find(st, pos);
            if (found != std::string_view::npos) {
                if (found < next_pos || (found == next_pos && st.size() > match_len)) {
                    next_pos = found;
                    match_len = st.size();
                    match_id = sid;
                }
            }
        }

        if (next_pos == std::string_view::npos) {
            encode_plain(text.substr(pos));
            break;
        }
        if (next_pos > pos) {
            encode_plain(text.substr(pos, next_pos - pos));
        }
        out.push_back(match_id);
        pos = next_pos + match_len;
    }

    return out;
}

std::string BpeTokenizer::decode_token(std::int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) {
        return "";
    }
    const std::size_t idx = static_cast<std::size_t>(id);
    const bool is_special = (idx < token_types_.size() && (token_types_[idx] == 3 || token_types_[idx] == 4));
    if (is_special) {
        return skip_special ? "" : id_to_token_[idx];
    }
    return bpe_str_to_bytes(id_to_token_[idx]);
}

std::string BpeTokenizer::decode(const std::vector<std::int32_t>& ids, bool skip_special) const {
    std::string out;
    for (std::int32_t id : ids) {
        out.append(decode_token(id, skip_special));
    }
    return out;
}

std::string BpeTokenizer::format_qwen_chat(
    std::string_view system_prompt,
    std::string_view user_prompt,
    bool enable_thinking,
    bool is_qwen4) {
    std::string s;
    if (!system_prompt.empty()) {
        s.append("<|im_start|>system\n");
        s.append(system_prompt);
        s.append("<|im_end|>\n");
    }
    s.append("<|im_start|>user\n");
    s.append(user_prompt);
    s.append("<|im_end|>\n<|im_start|>assistant\n");
    if (is_qwen4) {
        s.append(enable_thinking ? "<think>" : "<think></think>");
    } else if (!enable_thinking) {
        s.append("<think>\n\n</think>\n\n");
    }
    return s;
}

}  // namespace iearc
