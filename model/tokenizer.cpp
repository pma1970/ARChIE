#include "model/tokenizer.hpp"
#include "core/log.hpp"
#include "model/json_min.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>
#include <queue>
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

// Exact fast C++ implementation of Qwen's GPT-2/cl100k pre-tokenizer regex
// (and OpenAI gpt-4o / o200k_base when group_digits_3=true -> \p{N}{1,3}):
std::vector<std::string_view> pretokenize_qwen(std::string_view text, bool group_digits_3 = false) {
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

        // 3) Digits: \p{N} (Qwen) or \p{N}{1,3} (OpenAI gpt-4o / o200k_base)
        if (is_digit(c)) {
            if (group_digits_3) {
                int cnt = 0;
                while (i < n && cnt < 3 && is_digit(static_cast<unsigned char>(text[i]))) {
                    ++i;
                    ++cnt;
                }
                pieces.push_back(text.substr(start, i - start));
            } else {
                ++i;
                pieces.push_back(text.substr(start, 1));
            }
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
    if (const auto* mdl = root.find("model"); mdl && mdl->is_string()) {
        tok.is_gemma4_ = (mdl->as_string() == "gemma4");
    }
    if (const auto* pre = root.find("pre"); pre && pre->is_string()) {
        tok.is_gpt4o_ = (pre->as_string() == "gpt-4o");
    }
    if (const auto* bos = root.find("bos_token_id"); bos && bos->is_number()) {
        tok.bos_token_id_ = static_cast<std::int32_t>(bos->as_int());
    }
    if (const auto* eos = root.find("eos_token_id"); eos && eos->is_number()) {
        tok.eos_token_id_ = static_cast<std::int32_t>(eos->as_int());
    }
    if (const auto* eot = root.find("eot_token_id"); eot && eot->is_number()) {
        tok.eot_token_id_ = static_cast<std::int32_t>(eot->as_int());
    }
    if (const auto* pad = root.find("padding_token_id"); pad && pad->is_number()) {
        tok.pad_token_id_ = static_cast<std::int32_t>(pad->as_int());
    }
    std::fill_n(tok.byte_token_ids_, 256, -1);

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
    if (auto it = tok.token_to_id_.find("<|call|>"); it != tok.token_to_id_.end()) {
        tok.call_token_id_ = it->second;
    }
    if (auto it = tok.token_to_id_.find("<|observation|>"); it != tok.token_to_id_.end()) {
        tok.observation_token_id_ = it->second;
    }
    if (tok.is_gemma4_) {
        if (tok.eot_token_id_ < 0) {
            if (auto it = tok.token_to_id_.find("<turn|>"); it != tok.token_to_id_.end()) {
                tok.eot_token_id_ = it->second;
            }
        }
        // In Gemma 4 native tool calling, the model emits `<|tool_response>` right after
        // `<|tool_call>...<tool_call|>` to hand off control to the harness (stop generation!).
        if (auto it = tok.token_to_id_.find("<|tool_response>"); it != tok.token_to_id_.end()) {
            tok.tool_response_token_id_ = it->second;
        }
        char hex_buf[8];
        for (int b = 0; b < 256; ++b) {
            std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
            if (auto it = tok.token_to_id_.find(hex_buf); it != tok.token_to_id_.end()) {
                tok.byte_token_ids_[b] = it->second;
            }
        }
    }

    if (const auto* merges_v = root.find("merges"); merges_v && merges_v->is_array()) {
        const auto& merges_arr = merges_v->as_array();
        tok.merge_ranks_.reserve(merges_arr.size());
        for (std::size_t i = 0; i < merges_arr.size(); ++i) {
            tok.merge_ranks_[merges_arr[i].as_string()] = static_cast<std::int32_t>(i);
        }
    }

    std::ostringstream oss;
    oss << "Loaded " << (tok.is_gemma4_ ? "Gemma4 SPM-BPE" : "GPT-2 BPE") << " tokenizer ("
        << tok.id_to_token_.size() << " tokens, "
        << tok.merge_ranks_.size() << " merges, " << tok.special_tokens_.size()
        << " special tokens, eos=" << tok.eos_token_id_
        << (tok.eot_token_id_ >= 0 ? (", eot=" + std::to_string(tok.eot_token_id_)) : "")
        << ") in " << static_cast<int>(timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "tokenizer", oss.str());
    return tok;
}

bool BpeTokenizer::is_eos(std::int32_t id) const noexcept {
    return id == eos_token_id_ ||
           (im_end_token_id_ >= 0 && id == im_end_token_id_) ||
           (eot_token_id_ >= 0 && id == eot_token_id_) ||
           (tool_response_token_id_ >= 0 && id == tool_response_token_id_) ||
           (call_token_id_ >= 0 && id == call_token_id_) ||
           (observation_token_id_ >= 0 && id == observation_token_id_);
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

void BpeTokenizer::encode_gemma4_piece(std::string_view piece_spm, std::vector<std::int32_t>& out) const {
    if (piece_spm.empty()) return;

    // Fast path: whole piece already in vocab
    if (auto it = token_to_id_.find(std::string(piece_spm)); it != token_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    // Split UTF-8 piece into initial codepoint symbols in a doubly-linked list for O(N log N) BPE
    std::vector<std::string> syms;
    syms.reserve(piece_spm.size());
    for (std::size_t i = 0; i < piece_spm.size();) {
        const std::size_t len = std::min(utf8_char_len(static_cast<unsigned char>(piece_spm[i])), piece_spm.size() - i);
        syms.emplace_back(piece_spm.substr(i, len));
        i += len;
    }

    const std::size_t n = syms.size();
    if (n > 1) {
        constexpr std::size_t kNpos = static_cast<std::size_t>(-1);
        std::vector<std::size_t> prev(n, kNpos), next(n, kNpos);
        std::vector<std::uint32_t> ver(n, 0);
        std::vector<std::uint8_t> alive(n, 1);
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0) prev[i] = i - 1;
            if (i + 1 < n) next[i] = i + 1;
        }

        struct Cand {
            std::int32_t rank;
            std::size_t left;
            std::uint32_t left_ver;
            std::size_t right;
            std::uint32_t right_ver;
            bool operator>(const Cand& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        std::string pair_key;

        auto try_push = [&](std::size_t l) {
            if (l == kNpos || !alive[l]) return;
            const std::size_t r = next[l];
            if (r == kNpos || !alive[r]) return;
            pair_key.clear();
            pair_key.append(syms[l]);
            pair_key.push_back(' ');
            pair_key.append(syms[r]);
            if (auto it = merge_ranks_.find(pair_key); it != merge_ranks_.end()) {
                pq.push(Cand{it->second, l, ver[l], r, ver[r]});
            }
        };

        for (std::size_t i = 0; i + 1 < n; ++i) {
            try_push(i);
        }

        while (!pq.empty()) {
            const Cand c = pq.top();
            pq.pop();
            if (!alive[c.left] || !alive[c.right] ||
                ver[c.left] != c.left_ver || ver[c.right] != c.right_ver ||
                next[c.left] != c.right) {
                continue;
            }
            syms[c.left].append(syms[c.right]);
            ++ver[c.left];
            alive[c.right] = 0;
            const std::size_t rr = next[c.right];
            next[c.left] = rr;
            if (rr != kNpos) prev[rr] = c.left;

            try_push(prev[c.left]);
            try_push(c.left);
        }

        for (std::size_t idx = 0; idx != kNpos; idx = next[idx]) {
            const auto& sym = syms[idx];
            if (auto it = token_to_id_.find(sym); it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : sym) {
                    if (byte_token_ids_[b] >= 0) out.push_back(byte_token_ids_[b]);
                }
            }
        }
        return;
    }

    // Single codepoint fallback
    if (auto it = token_to_id_.find(syms[0]); it != token_to_id_.end()) {
        out.push_back(it->second);
    } else {
        for (unsigned char b : syms[0]) {
            if (byte_token_ids_[b] >= 0) out.push_back(byte_token_ids_[b]);
        }
    }
}

void BpeTokenizer::encode_gemma4_span(std::string_view raw_utf8, std::vector<std::int32_t>& out) const {
    // In Gemma 4 SPM-BPE, no merge ever crosses '\n' and non-'\n', and ASCII space ' ' maps to '▁' (U+2581).
    std::string spm_buf;
    std::size_t i = 0;
    const std::size_t n = raw_utf8.size();
    while (i < n) {
        if (raw_utf8[i] == '\n') {
            const std::size_t start = i;
            while (i < n && raw_utf8[i] == '\n') ++i;
            encode_gemma4_piece(raw_utf8.substr(start, i - start), out);
        } else {
            spm_buf.clear();
            while (i < n && raw_utf8[i] != '\n') {
                if (raw_utf8[i] == ' ') {
                    spm_buf.append("\xe2\x96\x81");
                } else {
                    spm_buf.push_back(raw_utf8[i]);
                }
                ++i;
            }
            encode_gemma4_piece(spm_buf, out);
        }
    }
}

std::string BpeTokenizer::decode_gemma4_piece(std::string_view tok_str, std::int32_t tok_type) const {
    // GGUF token_type == 6 -> BYTE token "<0xXX>"
    if (tok_type == 6 && tok_str.size() == 6 && tok_str[0] == '<' && tok_str[1] == '0' &&
        tok_str[2] == 'x' && tok_str[5] == '>') {
        auto hex_val = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        const int hi = hex_val(tok_str[3]);
        const int lo = hex_val(tok_str[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, static_cast<char>((hi << 4) | lo));
        }
    }
    // Replace U+2581 ('▁' = \xe2\x96\x81) with ASCII space ' '
    std::string out;
    out.reserve(tok_str.size());
    for (std::size_t i = 0; i < tok_str.size();) {
        if (i + 2 < tok_str.size() &&
            static_cast<unsigned char>(tok_str[i]) == 0xE2u &&
            static_cast<unsigned char>(tok_str[i + 1]) == 0x96u &&
            static_cast<unsigned char>(tok_str[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(tok_str[i]);
            ++i;
        }
    }
    return out;
}

std::vector<std::int32_t> BpeTokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<std::int32_t> out;
    if (text.empty()) return out;

    auto encode_plain = [&](std::string_view span) {
        if (is_gemma4_) {
            encode_gemma4_span(span, out);
        } else {
            for (const auto piece : pretokenize_qwen(span, is_gpt4o_)) {
                encode_bpe_piece(piece, out);
            }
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
    const std::int32_t tt = (idx < token_types_.size()) ? token_types_[idx] : 1;
    const bool is_special = (tt == 3 || tt == 4);
    if (is_special) {
        return skip_special ? "" : id_to_token_[idx];
    }
    if (is_gemma4_) {
        return decode_gemma4_piece(id_to_token_[idx], tt);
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
    bool is_qwen4,
    bool is_qwen3_coder) {
    std::string s;
    if (!system_prompt.empty()) {
        s.append("<|im_start|>system\n");
        s.append(system_prompt);
        s.append("<|im_end|>\n");
    }
    s.append("<|im_start|>user\n");
    s.append(user_prompt);
    s.append("<|im_end|>\n<|im_start|>assistant\n");
    if (is_qwen3_coder) {
        // Qwen3-Coder-Instruct is pure non-thinking Instruct (no <think> tag)
        return s;
    }
    if (is_qwen4) {
        s.append(enable_thinking ? "<think>" : "<think></think>");
    } else if (!enable_thinking) {
        s.append("<think>\n\n</think>\n\n");
    }
    return s;
}

std::string BpeTokenizer::format_gemma4_chat(
    std::string_view system_prompt,
    std::string_view user_prompt,
    bool enable_thinking) {
    std::string s;
    s.append("<bos>");
    if (enable_thinking || !system_prompt.empty()) {
        s.append("<|turn>system\n");
        if (enable_thinking) {
            s.append("<|think|>\n");
        }
        if (!system_prompt.empty()) {
            s.append(system_prompt);
        }
        s.append("<turn|>\n");
    }
    s.append("<|turn>user\n");
    s.append(user_prompt);
    s.append("<turn|>\n<|turn>model\n");
    if (!enable_thinking) {
        s.append("<|channel>thought\n<channel|>");
    }
    return s;
}

std::string BpeTokenizer::format_gpt_oss_chat(
    std::string_view system_prompt,
    std::string_view user_prompt,
    std::string_view reasoning_effort) {
    const std::string_view eff = reasoning_effort.empty() ? std::string_view("medium") : reasoning_effort;
    std::string s;
    s.append("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
             "Knowledge cutoff: 2024-06\n"
             "Current date: 2026-12-22\n\n"
             "Reasoning: ");
    s.append(eff == "off" ? std::string_view("low") : eff);
    s.append("\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>");
    if (!system_prompt.empty()) {
        s.append("<|start|>developer<|message|># Instructions\n\n");
        s.append(system_prompt);
        s.append("<|end|>");
    }
    s.append("<|start|>user<|message|>");
    s.append(user_prompt);
    s.append("<|end|><|start|>assistant");
    if (eff == "off") {
        s.append("<|channel|>final<|message|>");
    }
    return s;
}

std::string BpeTokenizer::format_glm4_chat(
    std::string_view system_prompt,
    std::string_view user_prompt,
    bool enable_thinking) {
    std::string s = "[gMASK]<sop>";
    if (!system_prompt.empty()) {
        s.append("<|system|>");
        s.append(system_prompt);
    }
    s.append("<|user|>");
    s.append(user_prompt);
    s.append("<|assistant|>");
    s.append(enable_thinking ? "<think>" : "</think>");
    return s;
}

}  // namespace iearc
