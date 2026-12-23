#pragma once

#include "model/json_min.hpp"

#include <string>
#include <vector>

namespace iearc::server {

struct RenderedChatPrompt {
    std::string full_prompt;
    std::string system_prefix;        // Stable system+tools prefix (Host RAM slot)
    std::string conversation_prefix;  // Full history up to trailing assistant prompt (VRAM slot)
    std::vector<std::string> image_urls;  // OpenAI image_url entries matching <|image_pad|> sentinels
    bool starts_in_thinking = false;
    bool thinking_enabled = false;
    int thinking_budget_tokens = -1;  // 0 = off, >0 = max thinking tokens before forced close, -1 = unlimited
    std::string resolved_effort = "medium";  // "off", "low", "medium", "high"
};

// Renders OpenAI `/v1/chat/completions` `messages` and optional `tools` JSON values
// into Qwen 3.5 / Qwen 4 / Qwen3-Coder ChatML + XML, Gemma 4 native, OR GPT-OSS Harmony format.
RenderedChatPrompt render_qwen35_chat_prompt(
    const json::Value& request_obj,
    bool default_enable_thinking = true,
    bool is_qwen4 = false,
    const std::string& default_system_prompt = "",
    bool is_gemma4 = false,
    bool is_qwen3_coder = false,
    const std::string& default_reasoning_effort = "medium",
    bool is_gpt_oss = false,
    bool is_glm4 = false,
    bool is_nemotron = false);

}  // namespace iearc::server
