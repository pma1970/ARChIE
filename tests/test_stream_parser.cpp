#include "server/chat_template.hpp"
#include "server/stream_parser.hpp"
#include "server/tui_dashboard.hpp"
#include "model/json_min.hpp"

#include <atomic>
#include <iostream>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond, msg)                                                          \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "[FAIL] " << msg << " (at " << __FILE__ << ":" << __LINE__ \
                      << ")\n";                                                     \
            return 1;                                                               \
        }                                                                           \
    } while (0)

}  // namespace

int main() {
    // 1. Byte-by-byte streaming of thinking + content (with C++ <vector>!) + Qwen3.5 XML tool_call
    {
        const std::string raw =
            "Let me inspect the file first.\n</think>\n\n"
            "I will read `#include <vector>` from main.cpp.\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\n"
            "src/main.cpp\n"
            "</parameter>\n"
            "<parameter=limit>\n"
            "50\n"
            "</parameter>\n"
            "<parameter=snippet>\n"
            "line 1\nline 2\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>";

        iearc::server::QwenStreamParser parser(/*starts_in_thinking=*/true);
        std::vector<iearc::server::StreamEvent> events;
        for (char c : raw) {
            parser.feed(std::string_view(&c, 1), events);
        }
        parser.finish(events);

        std::string reasoning, content;
        std::vector<iearc::server::ParsedToolCall> tools;
        for (const auto& ev : events) {
            if (ev.kind == iearc::server::StreamEventKind::ReasoningDelta) reasoning += ev.text;
            else if (ev.kind == iearc::server::StreamEventKind::ContentDelta) content += ev.text;
            else if (ev.kind == iearc::server::StreamEventKind::ToolCall) tools.push_back(ev.tool_call);
        }

        REQUIRE(reasoning == "Let me inspect the file first.\n", "Unexpected reasoning: '" + reasoning + "'");
        REQUIRE(content.find("#include <vector>") != std::string::npos, "C++ angle brackets corrupted");
        REQUIRE(tools.size() == 1, "Expected 1 XML tool call");
        REQUIRE(tools[0].name == "read_file", "Unexpected tool name: " + tools[0].name);

        const auto args = iearc::json::parse(tools[0].arguments_json);
        REQUIRE(args.find("path")->as_string() == "src/main.cpp", "Unexpected path arg");
        REQUIRE(args.find("limit")->as_int() == 50, "Expected numeric limit=50");
        REQUIRE(args.find("snippet")->as_string() == "line 1\nline 2", "Unexpected multiline snippet");
        std::cout << "[PASS] test_stream_parser_xml_byte_by_byte\n";
    }

    // 2. JSON fallback tool_call + multiple calls
    {
        const std::string raw =
            "<think>plan</think>\n"
            "<tool_call>{\"name\":\"run_cmd\",\"arguments\":{\"cmd\":\"git status\"}}</tool_call>\n"
            "<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}</tool_call>";

        iearc::server::QwenStreamParser parser(/*starts_in_thinking=*/false);
        std::vector<iearc::server::StreamEvent> events;
        parser.feed(raw, events);
        parser.finish(events);

        std::string reasoning;
        std::vector<iearc::server::ParsedToolCall> tools;
        for (const auto& ev : events) {
            if (ev.kind == iearc::server::StreamEventKind::ReasoningDelta) reasoning += ev.text;
            else if (ev.kind == iearc::server::StreamEventKind::ToolCall) tools.push_back(ev.tool_call);
        }
        REQUIRE(reasoning == "plan", "JSON test reasoning mismatch");
        REQUIRE(tools.size() == 2, "Expected 2 JSON tool calls");
        REQUIRE(tools[0].name == "run_cmd" && tools[1].name == "list_dir", "Tool names mismatch");
        std::cout << "[PASS] test_stream_parser_json_multi\n";
    }

    // 3. Gemma 4 byte-by-byte streaming: <|channel>thought\n...<channel|> + <|tool_call>call:NAME{...}<tool_call|>
    {
        const std::string raw =
            "<|channel>thought\nI should write the file with braces {}.\n<channel|>"
            "Sure, calling tool now.\n"
            "<|tool_call>call:write_file{content:<|\"|>int f() { return 42; }\n<|\"|>,lines:[1,2],meta:{ok:true,tag:<|\"|>v1<|\"|>},path:<|\"|>a.cpp<|\"|>}<tool_call|>"
            "<|tool_call>call:ping{}<tool_call|>";

        iearc::server::QwenStreamParser parser(/*starts_in_thinking=*/false, /*is_gemma4=*/true);
        std::vector<iearc::server::StreamEvent> events;
        for (char c : raw) {
            parser.feed(std::string_view(&c, 1), events);
        }
        parser.finish(events);

        std::string reasoning, content;
        std::vector<iearc::server::ParsedToolCall> tools;
        for (const auto& ev : events) {
            if (ev.kind == iearc::server::StreamEventKind::ReasoningDelta) reasoning += ev.text;
            else if (ev.kind == iearc::server::StreamEventKind::ContentDelta) content += ev.text;
            else if (ev.kind == iearc::server::StreamEventKind::ToolCall) tools.push_back(ev.tool_call);
        }

        REQUIRE(reasoning == "I should write the file with braces {}.\n", "Gemma4 reasoning mismatch: '" + reasoning + "'");
        REQUIRE(content == "Sure, calling tool now.\n", "Gemma4 content mismatch: '" + content + "'");
        REQUIRE(tools.size() == 2, "Expected 2 Gemma4 tool calls");
        REQUIRE(tools[0].name == "write_file", "Gemma4 tool[0] name mismatch");
        const auto args0 = iearc::json::parse(tools[0].arguments_json);
        REQUIRE(args0.find("path")->as_string() == "a.cpp", "Gemma4 path arg mismatch");
        REQUIRE(args0.find("content")->as_string() == "int f() { return 42; }\n", "Gemma4 content arg mismatch");
        REQUIRE(args0.find("lines")->as_array().size() == 2, "Gemma4 lines array mismatch");
        REQUIRE(args0.find("meta")->find("ok")->as_bool() == true, "Gemma4 nested bool mismatch");
        REQUIRE(tools[1].name == "ping" && tools[1].arguments_json == "{}", "Gemma4 empty tool call mismatch");

        // Backtick-quoted JS code containing braces, commas, and `${SIZE}px` template literals
        const std::string js_raw =
            "<|tool_call>call:edit{"
            "newString:<|\"|>const x = `${SIZE}px`;<|\"|>,"
            "oldString:`const COLORS = { face: '#1e293b', rim: '#334155' }; const s = `${SIZE}px`;`,"
            "path:<|\"|>clock.html<|\"|>"
            "}<tool_call|>";
        iearc::server::QwenStreamParser js_parser(false, true);
        std::vector<iearc::server::StreamEvent> js_evs;
        js_parser.feed(js_raw, js_evs);
        js_parser.finish(js_evs);
        REQUIRE(js_evs.size() == 1 && js_evs[0].kind == iearc::server::StreamEventKind::ToolCall,
                "Expected single parsed Gemma4 backtick tool call");
        const auto js_args = iearc::json::parse(js_evs[0].tool_call.arguments_json);
        REQUIRE(js_args.find("path") && js_args.find("path")->as_string() == "clock.html",
                "Gemma4 backtick tool call lost path field!");
        REQUIRE(js_args.find("oldString")->as_string().find("rim: '#334155'") != std::string::npos,
                "Gemma4 backtick oldString truncated at comma/brace!");

        std::cout << "[PASS] test_stream_parser_gemma4_dsl\n";
    }

    // 4. Strata-style Live TUI frame renderer smoke check
    {
        iearc::server::LiveTelemetry tel;
        tel.model_id = "gemma4-26b-a4b";
        tel.device_name = "Intel(R) Arc(TM) B390 GPU";
        tel.global_mem_bytes = 16ULL * 1024 * 1024 * 1024;
        tel.n_layers = 30;
        tel.max_seq_len = 32768;
        tel.total_weight_bytes = 13ULL * 1024 * 1024 * 1024;
        tel.device_weight_bytes = 13ULL * 1024 * 1024 * 1024;
        tel.state.store(static_cast<int>(iearc::server::ModelRunState::Generating));
        tel.active_gen_tokens.store(120);
        tel.active_max_tokens.store(1024);
        tel.live_decode_tps.store(25.4);
        tel.live_bw_gbs.store(55.6);
        tel.push_request_start(512, 256);
        tel.update_active_request("Gen...", 120, 420.0, 25.4, 55.6, 5.1);

        iearc::MemoryTracker tracker(tel.global_mem_bytes);
        std::atomic<bool> stop{false};
        iearc::server::TuiDashboard tui(tel, tracker, stop);
        const std::string frame = tui.render_frame(112, 30);
        std::string plain;
        plain.reserve(frame.size());
        for (std::size_t i = 0; i < frame.size(); ++i) {
            if (frame[i] == '\x1b' && i + 1 < frame.size() && frame[i + 1] == '[') {
                i += 2;
                while (i < frame.size() && frame[i] != 'm' && frame[i] != 'K' && frame[i] != 'H' && frame[i] != 'J') ++i;
                continue;
            }
            plain.push_back(frame[i]);
        }
        REQUIRE(plain.find("ARChIE") != std::string::npos, "TUI missing ARChIE header");
        REQUIRE(frame.find("25.4 tok/s") != std::string::npos, "TUI missing live speed");
        REQUIRE(frame.find("Recent requests") != std::string::npos, "TUI missing requests table");
        std::cout << "[PASS] test_tui_dashboard_render\n";
    }

    // 5. Reasoning effort & thinking budget resolution (default fallback + off/low/medium/high)
    {
        auto req_def = iearc::json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
        auto r_def = iearc::server::render_qwen35_chat_prompt(req_def, true, true, "", false, false, "medium");
        REQUIRE(r_def.thinking_enabled && r_def.thinking_budget_tokens == 2048 && r_def.resolved_effort == "medium",
                "Default medium reasoning_effort mismatch");

        auto req_low = iearc::json::parse(R"({"reasoning_effort":"low","messages":[{"role":"user","content":"hi"}]})");
        auto r_low = iearc::server::render_qwen35_chat_prompt(req_low, true, false, "", true, false, "medium");
        REQUIRE(r_low.thinking_enabled && r_low.thinking_budget_tokens == 512 && r_low.resolved_effort == "low",
                "Gemma4 low reasoning_effort mismatch");
        REQUIRE(r_low.full_prompt.find("<|think|>") != std::string::npos, "Expected <|think|> for Gemma4 low");

        auto req_none = iearc::json::parse(R"({"reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]})");
        auto r_none = iearc::server::render_qwen35_chat_prompt(req_none, true, true, "", false, false, "medium");
        REQUIRE(!r_none.thinking_enabled && r_none.thinking_budget_tokens == 0 && r_none.resolved_effort == "off",
                "Qwen4 none reasoning_effort mismatch");
        REQUIRE(r_none.full_prompt.find("<think></think>") != std::string::npos, "Expected <think></think> for Qwen4 off");

        auto req_high = iearc::json::parse(R"({"reasoning":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]})");
        auto r_high = iearc::server::render_qwen35_chat_prompt(req_high, true, true, "", false, false, "low");
        REQUIRE(r_high.thinking_enabled && r_high.thinking_budget_tokens == -1 && r_high.resolved_effort == "high",
                "Nested reasoning.effort=high mismatch");

        auto r_coder = iearc::server::render_qwen35_chat_prompt(req_high, true, false, "", false, true, "high");
        REQUIRE(!r_coder.thinking_enabled && r_coder.thinking_budget_tokens == 0 && r_coder.resolved_effort == "off",
                "Qwen3-Coder must remain pure non-thinking Instruct");
        std::cout << "[PASS] test_reasoning_effort_budgets\n";
    }

    std::cout << "ALL PHASE-5 STREAM PARSER TESTS PASSED.\n";
    return 0;
}
