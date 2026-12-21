#pragma once

#include "model/json_min.hpp"

#include <string>
#include <vector>

namespace iearc::server {

struct RenderedChatPrompt {
    std::string full_prompt;
    std::string system_prefix;  // Stable system+tools prefix for PrefixStateCache
    std::vector<std::string> image_urls;  // OpenAI image_url entries matching <|image_pad|> sentinels
    bool starts_in_thinking = false;
};

// Renders OpenAI `/v1/chat/completions` `messages` and optional `tools` JSON values
// into Qwen 3.5 / Qwen 4 / Qwen3-Coder ChatML + XML tool-calling OR Gemma 4 native format.
RenderedChatPrompt render_qwen35_chat_prompt(
    const json::Value& request_obj,
    bool default_enable_thinking = true,
    bool is_qwen4 = false,
    const std::string& default_system_prompt = "",
    bool is_gemma4 = false,
    bool is_qwen3_coder = false);

}  // namespace iearc::server
