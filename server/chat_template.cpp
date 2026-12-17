#include "server/chat_template.hpp"
#include "server/json_writer.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace iearc::server {

namespace {

std::string extract_content_text(const json::Value* content_v, std::vector<std::string>* image_urls = nullptr) {
    if (!content_v || content_v->is_null()) return "";
    if (content_v->is_string()) return content_v->as_string();
    if (content_v->is_array()) {
        std::string out;
        for (const auto& item : content_v->as_array()) {
            if (item.is_string()) {
                out.append(item.as_string());
            } else if (item.is_object()) {
                const auto* type_v = item.find("type");
                if (type_v && type_v->is_string() && type_v->as_string() == "image_url") {
                    std::string url;
                    if (const auto* iu = item.find("image_url")) {
                        if (iu->is_string()) {
                            url = iu->as_string();
                        } else if (iu->is_object()) {
                            if (const auto* uv = iu->find("url"); uv && uv->is_string()) {
                                url = uv->as_string();
                            }
                        }
                    }
                    if (!url.empty() && image_urls != nullptr) {
                        out.append("<|vision_start|><|image_pad|><|vision_end|>");
                        image_urls->push_back(std::move(url));
                    }
                } else if (const auto* tv = item.find("text"); tv && tv->is_string()) {
                    out.append(tv->as_string());
                }
            }
        }
        return out;
    }
    return "";
}

std::string trim_copy(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

void append_tool_call_xml(std::string& out, const json::Value& tc_val) {
    const json::Value* fn = tc_val.find("function");
    const json::Value& target = (fn && fn->is_object()) ? *fn : tc_val;

    const auto* name_v = target.find("name");
    if (!name_v || !name_v->is_string()) return;

    out.append("<tool_call>\n<function=");
    out.append(name_v->as_string());
    out.append(">\n");

    if (const auto* args_v = target.find("arguments")) {
        json::Value parsed_args;
        const json::Value* args_obj = nullptr;
        if (args_v->is_object()) {
            args_obj = args_v;
        } else if (args_v->is_string() && !args_v->as_string().empty()) {
            try {
                parsed_args = json::parse(args_v->as_string());
                if (parsed_args.is_object()) args_obj = &parsed_args;
            } catch (...) {
            }
        }
        if (args_obj) {
            for (const auto& [k, v] : args_obj->as_object()) {
                out.append("<parameter=");
                out.append(k);
                out.append(">\n");
                if (v.is_string()) {
                    out.append(v.as_string());
                } else {
                    out.append(json::stringify(v));
                }
                out.append("\n</parameter>\n");
            }
        }
    }

    out.append("</function>\n</tool_call>");
}

}  // namespace

RenderedChatPrompt render_qwen35_chat_prompt(
    const json::Value& request_obj,
    bool default_enable_thinking,
    bool is_qwen4,
    const std::string& default_system_prompt) {
    const auto* msgs_v = request_obj.find("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
        throw std::invalid_argument("Request JSON missing non-empty 'messages' array.");
    }
    const auto& msgs = msgs_v->as_array();

    bool enable_thinking = default_enable_thinking;
    if (const auto* ctk = request_obj.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->find("enable_thinking"); et && et->is_bool()) {
            enable_thinking = et->as_bool();
        }
    }
    if (const auto* et = request_obj.find("enable_thinking"); et && et->is_bool()) {
        enable_thinking = et->as_bool();
    }

    const auto* tools_v = request_obj.find("tools");
    const bool has_tools = (tools_v && tools_v->is_array() && !tools_v->as_array().empty());

    // Collect leading system/developer message if present (else optional server fallback)
    std::string first_sys;
    std::size_t start_idx = 0;
    if (!msgs.empty() && msgs[0].is_object()) {
        if (const auto* role_v = msgs[0].find("role");
            role_v && role_v->is_string() &&
            (role_v->as_string() == "system" || role_v->as_string() == "developer")) {
            first_sys = trim_copy(extract_content_text(msgs[0].find("content")));
            start_idx = 1;
        }
    }
    if (first_sys.empty() && !default_system_prompt.empty()) {
        first_sys = trim_copy(default_system_prompt);
    }

    RenderedChatPrompt res;
    std::string& p = res.full_prompt;

    if (has_tools) {
        p.append("<|im_start|>system\n");
        p.append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const auto& tool : tools_v->as_array()) {
            p.push_back('\n');
            p.append(json::stringify(tool));
        }
        p.append("\n</tools>\n\n");
        p.append("If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                 "<tool_call>\n"
                 "<function=example_function_name>\n"
                 "<parameter=example_parameter_1>\n"
                 "value_1\n"
                 "</parameter>\n"
                 "<parameter=example_parameter_2>\n"
                 "This is the value for the second parameter\n"
                 "that can span\n"
                 "multiple lines\n"
                 "</parameter>\n"
                 "</function>\n"
                 "</tool_call>\n\n"
                 "<IMPORTANT>\n"
                 "Reminder:\n"
                 "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                 "- Required parameters MUST be specified\n"
                 "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                 "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                 "</IMPORTANT>");
        if (!first_sys.empty()) {
            p.append("\n\n");
            p.append(first_sys);
        }
        p.append("<|im_end|>\n");
        res.system_prefix = p;
    } else if (!first_sys.empty()) {
        p.append("<|im_start|>system\n");
        p.append(first_sys);
        p.append("<|im_end|>\n");
        res.system_prefix = p;
    }

    for (std::size_t i = start_idx; i < msgs.size(); ++i) {
        if (!msgs[i].is_object()) continue;
        const auto* role_v = msgs[i].find("role");
        if (!role_v || !role_v->is_string()) continue;
        const std::string& role = role_v->as_string();
        const std::string content = trim_copy(extract_content_text(msgs[i].find("content"), &res.image_urls));

        if (role == "system" || role == "developer") {
            p.append("<|im_start|>system\n");
            p.append(content);
            p.append("<|im_end|>\n");
        } else if (role == "user") {
            p.append("<|im_start|>user\n");
            p.append(content);
            p.append("<|im_end|>\n");
        } else if (role == "assistant") {
            p.append("<|im_start|>assistant\n");
            if (!content.empty()) {
                p.append(content);
            }
            if (const auto* tcs = msgs[i].find("tool_calls"); tcs && tcs->is_array() && !tcs->as_array().empty()) {
                const auto& tc_arr = tcs->as_array();
                for (std::size_t j = 0; j < tc_arr.size(); ++j) {
                    if (j == 0 && !content.empty()) {
                        p.append("\n\n");
                    } else if (j > 0) {
                        p.push_back('\n');
                    }
                    append_tool_call_xml(p, tc_arr[j]);
                }
            }
            p.append("<|im_end|>\n");
        } else if (role == "tool") {
            // Group consecutive tool responses inside a single <|im_start|>user turn
            const bool prev_is_tool = (i > start_idx && msgs[i - 1].is_object() &&
                                       msgs[i - 1].find("role") &&
                                       msgs[i - 1].find("role")->as_string() == "tool");
            const bool next_is_tool = (i + 1 < msgs.size() && msgs[i + 1].is_object() &&
                                       msgs[i + 1].find("role") &&
                                       msgs[i + 1].find("role")->as_string() == "tool");
            if (!prev_is_tool) {
                p.append("<|im_start|>user");
            }
            p.append("\n<tool_response>\n");
            p.append(content);
            p.append("\n</tool_response>");
            if (!next_is_tool) {
                p.append("<|im_end|>\n");
            }
        }
    }

    p.append("<|im_start|>assistant\n");
    if (is_qwen4) {
        // Exact official Qwen 4 GGUF chat_template: `<think>` (on) or `<think></think>` (off), NO extra newlines!
        if (enable_thinking) {
            p.append("<think>");
            res.starts_in_thinking = true;
        } else {
            p.append("<think></think>");
            res.starts_in_thinking = false;
        }
    } else {
        if (enable_thinking) {
            p.append("<think>\n");
            res.starts_in_thinking = true;
        } else {
            p.append("<think>\n\n</think>\n\n");
            res.starts_in_thinking = false;
        }
    }

    return res;
}

}  // namespace iearc::server
