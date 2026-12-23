#include "server/stream_parser.hpp"
#include "model/json_min.hpp"
#include "server/json_writer.hpp"

#include <algorithm>
#include <cctype>

namespace iearc::server {

namespace {

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";

constexpr std::string_view kGemmaThinkOpen = "<|channel>thought";
constexpr std::string_view kGemmaThinkClose = "<channel|>";
constexpr std::string_view kGemmaToolOpen = "<|tool_call>";
constexpr std::string_view kGemmaToolClose = "<tool_call|>";
constexpr std::string_view kGemmaQuote = "<|\"|>";

void skip_ws(std::string_view s, std::size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

bool parse_gemma_dsl_value(std::string_view s, std::size_t& pos, std::string& out_json);

bool parse_gemma_dsl_object(std::string_view s, std::size_t& pos, std::string& out_json) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '{') return false;
    ++pos;
    out_json.push_back('{');
    bool first = true;
    while (true) {
        skip_ws(s, pos);
        if (pos >= s.size()) return false;
        if (s[pos] == '}') {
            ++pos;
            out_json.push_back('}');
            return true;
        }
        if (!first) {
            if (s[pos] != ',') return false;
            ++pos;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                out_json.push_back('}');
                return true;
            }
            out_json.push_back(',');
        }
        first = false;

        // Parse key: <|"|>key<|"|> OR "key" OR bare identifier up to ':'
        std::string key;
        if (s.substr(pos).starts_with(kGemmaQuote)) {
            pos += kGemmaQuote.size();
            const std::size_t end_q = s.find(kGemmaQuote, pos);
            if (end_q == std::string_view::npos) return false;
            key.assign(s.substr(pos, end_q - pos));
            pos = end_q + kGemmaQuote.size();
        } else if (s[pos] == '"') {
            ++pos;
            while (pos < s.size() && s[pos] != '"') {
                if (s[pos] == '\\' && pos + 1 < s.size()) {
                    ++pos;
                }
                key.push_back(s[pos++]);
            }
            if (pos >= s.size() || s[pos] != '"') return false;
            ++pos;
        } else {
            const std::size_t kstart = pos;
            while (pos < s.size() && s[pos] != ':' && s[pos] != '}' && s[pos] != ',') ++pos;
            std::size_t kend = pos;
            while (kend > kstart && (s[kend - 1] == ' ' || s[kend - 1] == '\t')) --kend;
            key.assign(s.substr(kstart, kend - kstart));
        }
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != ':') return false;
        ++pos;

        out_json.append(json::escape_string(key));
        out_json.push_back(':');
        if (!parse_gemma_dsl_value(s, pos, out_json)) return false;
    }
}

bool parse_gemma_dsl_value(std::string_view s, std::size_t& pos, std::string& out_json) {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;

    // Gemma native string delimiter: <|"|>...<|"|>
    if (s.substr(pos).starts_with(kGemmaQuote)) {
        pos += kGemmaQuote.size();
        const std::size_t end_q = s.find(kGemmaQuote, pos);
        if (end_q == std::string_view::npos) return false;
        out_json.append(json::escape_string(s.substr(pos, end_q - pos)));
        pos = end_q + kGemmaQuote.size();
        return true;
    }
    // Standard JSON string fallback
    if (s[pos] == '"') {
        const std::size_t start = pos++;
        while (pos < s.size()) {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                pos += 2;
                continue;
            }
            if (s[pos] == '"') {
                ++pos;
                out_json.append(s.substr(start, pos - start));
                return true;
            }
            ++pos;
        }
        return false;
    }
    // Backtick-quoted string fallback (Gemma 4 occasionally quotes multiline JS/code blocks with `...`)
    if (s[pos] == '`') {
        const bool triple = s.substr(pos).starts_with("```");
        pos += triple ? 3 : 1;
        const std::size_t start = pos;
        std::size_t end_pos = std::string_view::npos;
        std::size_t next_pos = pos;

        auto looks_like_field_end = [&](std::size_t after) -> bool {
            std::size_t p = after;
            skip_ws(s, p);
            if (p >= s.size()) return true;
            if (s[p] == '}') {
                std::size_t p2 = p + 1;
                skip_ws(s, p2);
                return p2 >= s.size();
            }
            if (s[p] == ',') {
                ++p;
                skip_ws(s, p);
                if (p < s.size() && (std::isalpha(static_cast<unsigned char>(s[p])) || s[p] == '_')) {
                    while (p < s.size() && (std::isalnum(static_cast<unsigned char>(s[p])) || s[p] == '_')) ++p;
                    skip_ws(s, p);
                    return p < s.size() && s[p] == ':';
                }
            }
            return false;
        };

        while (pos < s.size()) {
            if (s.substr(pos).starts_with(kGemmaQuote) && looks_like_field_end(pos + kGemmaQuote.size())) {
                end_pos = pos;
                next_pos = pos + kGemmaQuote.size();
                break;
            }
            if (triple && s.substr(pos).starts_with("```") && looks_like_field_end(pos + 3)) {
                end_pos = pos;
                next_pos = pos + 3;
                break;
            }
            if (!triple && s[pos] == '`' && looks_like_field_end(pos + 1)) {
                end_pos = pos;
                next_pos = pos + 1;
                break;
            }
            ++pos;
        }
        if (end_pos != std::string_view::npos) {
            out_json.append(json::escape_string(s.substr(start, end_pos - start)));
            pos = next_pos;
            return true;
        }
        pos = start - (triple ? 3 : 1);
    }
    // Nested object
    if (s[pos] == '{') {
        return parse_gemma_dsl_object(s, pos, out_json);
    }
    // Array
    if (s[pos] == '[') {
        ++pos;
        out_json.push_back('[');
        bool first = true;
        while (true) {
            skip_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == ']') {
                ++pos;
                out_json.push_back(']');
                return true;
            }
            if (!first) {
                if (s[pos] != ',') return false;
                ++pos;
                out_json.push_back(',');
            }
            first = false;
            if (!parse_gemma_dsl_value(s, pos, out_json)) return false;
        }
    }
    // Booleans / null
    if (s.substr(pos).starts_with("true")) {
        out_json.append("true");
        pos += 4;
        return true;
    }
    if (s.substr(pos).starts_with("false")) {
        out_json.append("false");
        pos += 5;
        return true;
    }
    if (s.substr(pos).starts_with("null")) {
        out_json.append("null");
        pos += 4;
        return true;
    }
    // Number
    if (s[pos] == '-' || std::isdigit(static_cast<unsigned char>(s[pos]))) {
        const std::size_t start = pos;
        if (s[pos] == '-') ++pos;
        while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) ||
                                  s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' ||
                                  s[pos] == '+' || s[pos] == '-')) {
            ++pos;
        }
        out_json.append(s.substr(start, pos - start));
        return true;
    }
    // Fallback unquoted literal up to ',' or '}' or ']'
    const std::size_t start = pos;
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
    std::size_t end = pos;
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) --end;
    if (end == start) return false;
    out_json.append(json::escape_string(s.substr(start, end - start)));
    return true;
}

// Check if a raw parameter value is a valid structured JSON value (object/array/bool/number/null)
bool try_format_param_value_as_json(std::string_view raw, std::string& out_json) {
    // Strip single leading/trailing newline that Qwen3.5 XML template adds around parameter values
    if (!raw.empty() && raw.front() == '\n') raw.remove_prefix(1);
    if (!raw.empty() && raw.back() == '\n') raw.remove_suffix(1);

    // Check if trimmed raw starts like JSON object/array/boolean/null/number
    std::size_t s = 0;
    while (s < raw.size() && (raw[s] == ' ' || raw[s] == '\t' || raw[s] == '\r' || raw[s] == '\n')) ++s;
    std::size_t e = raw.size();
    while (e > s && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
    const std::string_view trimmed = raw.substr(s, e - s);

    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        try {
            const auto parsed = json::parse(trimmed);
            out_json = json::stringify(parsed);
            return true;
        } catch (...) {
        }
    }
    if (trimmed == "true" || trimmed == "false" || trimmed == "null") {
        out_json = std::string(trimmed);
        return true;
    }
    // Check pure integer/float number (no leading zeros like "0123" which might be a string ID)
    if (!trimmed.empty() && (trimmed.front() == '-' || std::isdigit(static_cast<unsigned char>(trimmed.front())))) {
        bool valid_num = true;
        bool has_dot = false;
        std::size_t idx = (trimmed.front() == '-') ? 1 : 0;
        if (idx >= trimmed.size()) valid_num = false;
        if (valid_num && trimmed.size() - idx > 1 && trimmed[idx] == '0' && trimmed[idx + 1] != '.') {
            valid_num = false;
        }
        for (; valid_num && idx < trimmed.size(); ++idx) {
            const char c = trimmed[idx];
            if (c == '.') {
                if (has_dot) valid_num = false;
                has_dot = true;
            } else if (!std::isdigit(static_cast<unsigned char>(c))) {
                valid_num = false;
            }
        }
        if (valid_num && trimmed.back() != '.') {
            out_json = std::string(trimmed);
            return true;
        }
    }

    out_json = json::escape_string(raw);
    return true;
}

}  // namespace

QwenStreamParser::QwenStreamParser(
    bool starts_in_thinking,
    bool is_gemma4,
    bool is_gpt_oss,
    bool gpt_oss_starts_in_final)
    : state_(is_gpt_oss
                 ? (gpt_oss_starts_in_final ? State::Content : State::HarmonyHeader)
                 : (starts_in_thinking ? State::Thinking : State::Content)),
      is_gemma4_(is_gemma4),
      is_gpt_oss_(is_gpt_oss),
      think_open_(is_gemma4 ? kGemmaThinkOpen : kThinkOpen),
      think_close_(is_gemma4 ? kGemmaThinkClose : kThinkClose),
      tool_open_(is_gemma4 ? kGemmaToolOpen : kToolOpen),
      tool_close_(is_gemma4 ? kGemmaToolClose : kToolClose) {}

std::string_view QwenStreamParser::trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::size_t QwenStreamParser::partial_tag_suffix_len(std::string_view buf, std::string_view tag) {
    const std::size_t max_len = std::min(buf.size(), tag.size() - 1);
    for (std::size_t len = max_len; len > 0; --len) {
        if (buf.substr(buf.size() - len) == tag.substr(0, len)) {
            return len;
        }
    }
    return 0;
}

bool QwenStreamParser::parse_tool_call_body(std::string_view body, ParsedToolCall& out, int call_index) {
    const std::string_view trimmed = trim(body);
    if (trimmed.empty()) return false;

    out.id = "call_iearc_" + std::to_string(call_index);

    // Format 0: Gemma 4 native DSL: call:FUNC_NAME{key:<|"|>val<|"|>,num:42}
    if (trimmed.starts_with("call:")) {
        const std::size_t brace = trimmed.find('{', 5);
        if (brace == std::string_view::npos) return false;
        out.name = std::string(trim(trimmed.substr(5, brace - 5)));
        if (out.name.empty()) return false;
        std::size_t pos = brace;
        std::string args_json;
        if (!parse_gemma_dsl_object(trimmed, pos, args_json)) {
            return false;
        }
        out.arguments_json = std::move(args_json);
        return true;
    }

    // Format 1: Qwen 3.5 XML format:
    //   <function=NAME>
    //   <parameter=KEY>
    //   VALUE
    //   </parameter>
    //   </function>
    const std::size_t fn_pos = trimmed.find("<function=");
    if (fn_pos != std::string_view::npos) {
        const std::size_t name_start = fn_pos + std::string_view("<function=").size();
        const std::size_t name_end = trimmed.find('>', name_start);
        if (name_end == std::string_view::npos) return false;

        out.name = std::string(trim(trimmed.substr(name_start, name_end - name_start)));
        const std::size_t fn_close = trimmed.find("</function>", name_end + 1);
        const std::string_view params_area =
            (fn_close != std::string_view::npos)
                ? trimmed.substr(name_end + 1, fn_close - (name_end + 1))
                : trimmed.substr(name_end + 1);

        std::string args = "{";
        bool first_param = true;
        std::size_t cur = 0;
        while (cur < params_area.size()) {
            const std::size_t p_open = params_area.find("<parameter=", cur);
            if (p_open == std::string_view::npos) break;
            const std::size_t pname_start = p_open + std::string_view("<parameter=").size();
            const std::size_t pname_end = params_area.find('>', pname_start);
            if (pname_end == std::string_view::npos) break;

            const std::string_view pname = trim(params_area.substr(pname_start, pname_end - pname_start));
            const std::size_t val_start = pname_end + 1;
            const std::size_t p_close = params_area.find("</parameter>", val_start);
            const std::string_view pval =
                (p_close != std::string_view::npos)
                    ? params_area.substr(val_start, p_close - val_start)
                    : params_area.substr(val_start);

            std::string val_json;
            try_format_param_value_as_json(pval, val_json);

            if (!first_param) args.push_back(',');
            first_param = false;
            args.append(json::escape_string(pname));
            args.push_back(':');
            args.append(val_json);

            if (p_close == std::string_view::npos) break;
            cur = p_close + std::string_view("</parameter>").size();
        }
        args.push_back('}');
        out.arguments_json = std::move(args);
        return !out.name.empty();
    }

    // Format 1.5: GLM-4.7 native XML format:
    //   FUNC_NAME<arg_key>k1</arg_key><arg_value>v1</arg_value>...
    const std::size_t ak_pos = trimmed.find("<arg_key>");
    if (ak_pos != std::string_view::npos) {
        out.name = std::string(trim(trimmed.substr(0, ak_pos)));
        std::string args = "{";
        bool first_param = true;
        std::size_t cur = ak_pos;
        while (cur < trimmed.size()) {
            const std::size_t k_open = trimmed.find("<arg_key>", cur);
            if (k_open == std::string_view::npos) break;
            const std::size_t ks = k_open + std::string_view("<arg_key>").size();
            const std::size_t ke = trimmed.find("</arg_key>", ks);
            if (ke == std::string_view::npos) break;
            const std::string_view pname = trim(trimmed.substr(ks, ke - ks));

            const std::size_t v_open = trimmed.find("<arg_value>", ke + std::string_view("</arg_key>").size());
            if (v_open == std::string_view::npos) break;
            const std::size_t vs = v_open + std::string_view("<arg_value>").size();
            const std::size_t ve = trimmed.find("</arg_value>", vs);
            const std::string_view pval =
                (ve != std::string_view::npos) ? trimmed.substr(vs, ve - vs) : trimmed.substr(vs);

            std::string val_json;
            try_format_param_value_as_json(pval, val_json);
            if (!first_param) args.push_back(',');
            first_param = false;
            args.append(json::escape_string(pname));
            args.push_back(':');
            args.append(val_json);

            if (ve == std::string_view::npos) break;
            cur = ve + std::string_view("</arg_value>").size();
        }
        args.push_back('}');
        out.arguments_json = std::move(args);
        return !out.name.empty();
    }

    // Format 2: Qwen JSON format: {"name": "...", "arguments": {...}}
    if (trimmed.front() == '{') {
        try {
            const json::Value v = json::parse(trimmed);
            const auto* name_v = v.find("name");
            if (!name_v || !name_v->is_string()) return false;
            out.name = name_v->as_string();
            const auto* args_v = v.find("arguments");
            if (!args_v) {
                out.arguments_json = "{}";
            } else if (args_v->is_string()) {
                out.arguments_json = args_v->as_string();
            } else {
                out.arguments_json = json::stringify(*args_v);
            }
            return !out.name.empty();
        } catch (...) {
            return false;
        }
    }

    return false;
}

void QwenStreamParser::feed_harmony(std::vector<StreamEvent>& out_events) {
    constexpr std::string_view kMsgTag = "<|message|>";
    constexpr std::string_view kEndTag = "<|end|>";
    constexpr std::string_view kCallTag = "<|call|>";
    constexpr std::string_view kRetTag = "<|return|>";
    constexpr std::string_view kStartTag = "<|start|>";

    auto find_first_stop = [&](std::string_view s, std::size_t& tag_len) -> std::size_t {
        std::size_t best = std::string_view::npos;
        tag_len = 0;
        for (std::string_view t : {kEndTag, kCallTag, kRetTag, kStartTag}) {
            const std::size_t p = s.find(t);
            if (p != std::string_view::npos && p < best) {
                best = p;
                tag_len = t.size();
            }
        }
        return best;
    };

    auto max_stop_hold = [&](std::string_view s) -> std::size_t {
        std::size_t h = 0;
        for (std::string_view t : {kEndTag, kCallTag, kRetTag, kStartTag}) {
            h = std::max(h, partial_tag_suffix_len(s, t));
        }
        return h;
    };

    while (!buf_.empty()) {
        if (state_ == State::HarmonyHeader) {
            const std::size_t msg_pos = buf_.find(kMsgTag);
            if (msg_pos == std::string_view::npos) {
                // Still accumulating header tokens (`<|channel|>analysis`, `to=functions.foo`, etc.)
                break;
            }
            const std::string header = buf_.substr(0, msg_pos);
            buf_.erase(0, msg_pos + kMsgTag.size());

            // Check for tool call recipient `to=functions.<name>`
            const std::size_t fn_pos = header.find("to=functions.");
            if (fn_pos != std::string::npos) {
                const std::size_t ns = fn_pos + std::string_view("to=functions.").size();
                std::size_t ne = ns;
                while (ne < header.size() &&
                       header[ne] != ' ' && header[ne] != '\t' &&
                       header[ne] != '\r' && header[ne] != '\n' &&
                       header[ne] != '<') {
                    ++ne;
                }
                harmony_tool_name_ = header.substr(ns, ne - ns);
                tool_buf_.clear();
                state_ = State::ToolCall;
            } else if (header.find("analysis") != std::string::npos) {
                state_ = State::Thinking;
            } else {
                state_ = State::Content;
            }
            continue;
        }

        std::size_t tag_len = 0;
        const std::size_t stop_pos = find_first_stop(buf_, tag_len);
        if (state_ == State::ToolCall) {
            if (stop_pos != std::string_view::npos) {
                tool_buf_.append(buf_, 0, stop_pos);
                const bool is_start = (buf_.compare(stop_pos, kStartTag.size(), kStartTag) == 0);
                buf_.erase(0, stop_pos + (is_start ? 0 : tag_len));

                ParsedToolCall tc;
                tc.id = "call_iearc_" + std::to_string(next_tool_index_++);
                tc.name = harmony_tool_name_;
                const std::string_view body_t = trim(tool_buf_);
                tc.arguments_json = body_t.empty() ? "{}" : std::string(body_t);
                if (!tc.name.empty()) {
                    out_events.push_back(StreamEvent{StreamEventKind::ToolCall, {}, std::move(tc)});
                }
                tool_buf_.clear();
                harmony_tool_name_.clear();
                state_ = State::HarmonyHeader;
                continue;
            }
            const std::size_t hold = max_stop_hold(buf_);
            const std::size_t take_len = buf_.size() - hold;
            if (take_len > 0) {
                tool_buf_.append(buf_, 0, take_len);
                buf_.erase(0, take_len);
            }
            break;
        }

        // State::Thinking or State::Content
        const StreamEventKind kind =
            (state_ == State::Thinking) ? StreamEventKind::ReasoningDelta : StreamEventKind::ContentDelta;
        if (stop_pos != std::string_view::npos) {
            if (stop_pos > 0) {
                out_events.push_back(StreamEvent{kind, buf_.substr(0, stop_pos), {}});
            }
            const bool is_start = (buf_.compare(stop_pos, kStartTag.size(), kStartTag) == 0);
            buf_.erase(0, stop_pos + (is_start ? 0 : tag_len));
            state_ = State::HarmonyHeader;
            continue;
        }
        const std::size_t hold = max_stop_hold(buf_);
        const std::size_t emit_len = buf_.size() - hold;
        if (emit_len > 0) {
            out_events.push_back(StreamEvent{kind, buf_.substr(0, emit_len), {}});
            buf_.erase(0, emit_len);
        }
        break;
    }
}

void QwenStreamParser::feed(std::string_view chunk, std::vector<StreamEvent>& out_events) {
    if (chunk.empty()) return;
    buf_.append(chunk);
    if (is_gpt_oss_) {
        feed_harmony(out_events);
        return;
    }

    while (!buf_.empty()) {
        if (state_ == State::Thinking) {
            if (strip_leading_nl_in_think_) {
                if (buf_[0] == '\n') {
                    buf_.erase(0, 1);
                    strip_leading_nl_in_think_ = false;
                    if (buf_.empty()) break;
                } else if (buf_[0] == '\r') {
                    buf_.erase(0, 1);
                    if (buf_.empty()) break;
                    continue;
                } else {
                    strip_leading_nl_in_think_ = false;
                }
            }
            const std::size_t close_pos = buf_.find(think_close_);
            if (close_pos != std::string::npos) {
                if (close_pos > 0) {
                    out_events.push_back(StreamEvent{
                        StreamEventKind::ReasoningDelta, buf_.substr(0, close_pos), {}});
                }
                buf_.erase(0, close_pos + think_close_.size());
                state_ = State::Content;
                strip_leading_ws_after_think_ = true;
                continue;
            }
            const std::size_t hold = partial_tag_suffix_len(buf_, think_close_);
            const std::size_t emit_len = buf_.size() - hold;
            if (emit_len > 0) {
                out_events.push_back(StreamEvent{
                    StreamEventKind::ReasoningDelta, buf_.substr(0, emit_len), {}});
                buf_.erase(0, emit_len);
            }
            break;
        }

        if (state_ == State::ToolCall) {
            const std::size_t close_pos = buf_.find(tool_close_);
            if (close_pos != std::string::npos) {
                tool_buf_.append(buf_, 0, close_pos);
                buf_.erase(0, close_pos + tool_close_.size());

                ParsedToolCall tc;
                if (parse_tool_call_body(tool_buf_, tc, next_tool_index_++)) {
                    out_events.push_back(StreamEvent{StreamEventKind::ToolCall, {}, std::move(tc)});
                } else if (!tool_buf_.empty()) {
                    // Fallback: emit raw text if malformed
                    out_events.push_back(StreamEvent{StreamEventKind::ContentDelta, tool_buf_, {}});
                }
                tool_buf_.clear();
                state_ = State::Content;
                strip_leading_ws_after_think_ = true;
                continue;
            }
            const std::size_t hold = partial_tag_suffix_len(buf_, tool_close_);
            const std::size_t take_len = buf_.size() - hold;
            if (take_len > 0) {
                tool_buf_.append(buf_, 0, take_len);
                buf_.erase(0, take_len);
            }
            break;
        }

        // State::Content
        if (strip_leading_ws_after_think_) {
            std::size_t ws = 0;
            while (ws < buf_.size() && (buf_[ws] == '\n' || buf_[ws] == '\r')) ++ws;
            if (ws > 0) buf_.erase(0, ws);
            if (buf_.empty()) break;
            strip_leading_ws_after_think_ = false;
        }

        const std::size_t t_pos = buf_.find(think_open_);
        const std::size_t tc_pos = buf_.find(tool_open_);
        const std::size_t next_tag = std::min(t_pos, tc_pos);

        if (next_tag != std::string::npos) {
            if (next_tag > 0) {
                out_events.push_back(StreamEvent{
                    StreamEventKind::ContentDelta, buf_.substr(0, next_tag), {}});
            }
            if (next_tag == t_pos) {
                buf_.erase(0, next_tag + think_open_.size());
                state_ = State::Thinking;
                strip_leading_nl_in_think_ = is_gemma4_;
            } else {
                buf_.erase(0, next_tag + tool_open_.size());
                tool_buf_.clear();
                state_ = State::ToolCall;
            }
            continue;
        }

        const std::size_t hold = std::max(
            partial_tag_suffix_len(buf_, think_open_),
            partial_tag_suffix_len(buf_, tool_open_));
        const std::size_t emit_len = buf_.size() - hold;
        if (emit_len > 0) {
            out_events.push_back(StreamEvent{
                StreamEventKind::ContentDelta, buf_.substr(0, emit_len), {}});
            buf_.erase(0, emit_len);
        }
        break;
    }
}

void QwenStreamParser::finish(std::vector<StreamEvent>& out_events) {
    if (is_gpt_oss_) {
        if (state_ == State::ToolCall) {
            tool_buf_.append(buf_);
            buf_.clear();
            ParsedToolCall tc;
            tc.id = "call_iearc_" + std::to_string(next_tool_index_++);
            tc.name = harmony_tool_name_;
            const std::string_view body_t = trim(tool_buf_);
            tc.arguments_json = body_t.empty() ? "{}" : std::string(body_t);
            if (!tc.name.empty()) {
                out_events.push_back(StreamEvent{StreamEventKind::ToolCall, {}, std::move(tc)});
            }
            tool_buf_.clear();
            harmony_tool_name_.clear();
        } else if (state_ == State::HarmonyHeader) {
            buf_.clear();  // Drop incomplete trailing Harmony control header
        } else if (!buf_.empty()) {
            out_events.push_back(StreamEvent{
                state_ == State::Thinking ? StreamEventKind::ReasoningDelta : StreamEventKind::ContentDelta,
                buf_,
                {}});
            buf_.clear();
        }
        return;
    }
    if (state_ == State::ToolCall) {
        tool_buf_.append(buf_);
        buf_.clear();
        ParsedToolCall tc;
        if (parse_tool_call_body(tool_buf_, tc, next_tool_index_++)) {
            out_events.push_back(StreamEvent{StreamEventKind::ToolCall, {}, std::move(tc)});
        } else if (!tool_buf_.empty()) {
            out_events.push_back(StreamEvent{StreamEventKind::ContentDelta, tool_buf_, {}});
        }
        tool_buf_.clear();
    } else if (!buf_.empty()) {
        out_events.push_back(StreamEvent{
            state_ == State::Thinking ? StreamEventKind::ReasoningDelta : StreamEventKind::ContentDelta,
            buf_,
            {}});
        buf_.clear();
    }
}

}  // namespace iearc::server
