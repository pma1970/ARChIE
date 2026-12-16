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

// Incremental token-by-token streaming parser for Qwen 3.5 / Qwen 4 outputs:
//   - Separates <think>...</think> into ReasoningDelta
//   - Separates <tool_call>...</tool_call> (both Qwen3.5 XML and JSON formats) into ToolCall
//   - Emits remaining text as ContentDelta with zero leaked partial tags
//   - Preserves valid C++/HTML angle brackets (e.g. `#include <vector>`) safely
class QwenStreamParser {
public:
    explicit QwenStreamParser(bool starts_in_thinking = false);

    // Feed newly decoded text piece and append zero or more complete StreamEvents.
    void feed(std::string_view chunk, std::vector<StreamEvent>& out_events);

    // Flush any buffered trailing bytes at end-of-generation.
    void finish(std::vector<StreamEvent>& out_events);

    // Parse the inner body of a <tool_call>...</tool_call> block (XML or JSON).
    static bool parse_tool_call_body(std::string_view body, ParsedToolCall& out, int call_index);

private:
    enum class State {
        Content,
        Thinking,
        ToolCall,
    };

    static std::size_t partial_tag_suffix_len(std::string_view buf, std::string_view tag);
    static std::string_view trim(std::string_view s);

    State state_;
    std::string buf_;
    std::string tool_buf_;
    bool strip_leading_ws_after_think_ = false;
    int next_tool_index_ = 0;
};

}  // namespace iearc::server
