#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace iearc::server {

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class StreamEventKind {
    ContentDelta,
    ReasoningDelta,
    ToolCall,
};

struct StreamEvent {
    StreamEventKind kind = StreamEventKind::ContentDelta;
    std::string text;          // Used for ContentDelta / ReasoningDelta
    ParsedToolCall tool_call;  // Used for ToolCall
};

// Incremental token-by-token streaming parser for Qwen 3.5 / Qwen 4 & Gemma 4 outputs:
//   - Qwen:   <think>...</think> -> ReasoningDelta, <tool_call>...</tool_call> (XML/JSON) -> ToolCall
//   - Gemma4: <|channel>thought\n...<channel|> -> ReasoningDelta, <|tool_call>call:name{...}<tool_call|> -> ToolCall
//   - Emits remaining text as ContentDelta with zero leaked partial tags
//   - Preserves valid C++/HTML angle brackets (e.g. `#include <vector>`) safely
class QwenStreamParser {
public:
    explicit QwenStreamParser(
        bool starts_in_thinking = false,
        bool is_gemma4 = false,
        bool is_gpt_oss = false,
        bool gpt_oss_starts_in_final = false);

    // Feed newly decoded text piece and append zero or more complete StreamEvents.
    void feed(std::string_view chunk, std::vector<StreamEvent>& out_events);

    // Flush any buffered trailing bytes at end-of-generation.
    void finish(std::vector<StreamEvent>& out_events);

    bool is_in_thinking() const noexcept { return state_ == State::Thinking; }

    // Parse the inner body of a tool call block (Gemma 4 DSL, Qwen 3.5 XML, or JSON).
    static bool parse_tool_call_body(std::string_view body, ParsedToolCall& out, int call_index);

private:
    enum class State {
        Content,
        Thinking,
        ToolCall,
        HarmonyHeader,
    };

    static std::size_t partial_tag_suffix_len(std::string_view buf, std::string_view tag);
    static std::string_view trim(std::string_view s);
    void feed_harmony(std::vector<StreamEvent>& out_events);

    State state_;
    bool is_gemma4_ = false;
    bool is_gpt_oss_ = false;
    std::string_view think_open_;
    std::string_view think_close_;
    std::string_view tool_open_;
    std::string_view tool_close_;
    std::string buf_;
    std::string tool_buf_;
    std::string harmony_tool_name_;
    bool strip_leading_nl_in_think_ = false;
    bool strip_leading_ws_after_think_ = false;
    int next_tool_index_ = 0;
};

}  // namespace iearc::server
