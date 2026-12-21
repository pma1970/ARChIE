#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "model/qwen35_model.hpp"
#include "model/tokenizer.hpp"
#include "runtime/kv_state.hpp"
#include "runtime/speculative.hpp"
#include "server/tui_dashboard.hpp"
#include "vision/qwen_vision.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace iearc::server {

struct ServerConfig {
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string model_id = "qwen3.5-9b";
    std::size_t max_seq_len = 16384;
    int default_max_tokens = 16384;
    float default_temperature = 0.6f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    float default_min_p = 0.0f;
    float default_repetition_penalty = 1.0f;
    float default_presence_penalty = 0.0f;
    std::string default_system_prompt;
    bool default_enable_thinking = true;
    bool enable_prefix_cache = true;
    bool enable_speculative = true;
    bool enable_tui = false;
};

struct ServerMetrics {
    std::uint64_t total_requests = 0;
    std::uint64_t aborted_requests = 0;
    std::uint64_t prefix_cache_hits = 0;
    double last_ttft_ms = 0.0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    double last_eff_bw_gbs = 0.0;
};

class LocalOpenAIServer {
public:
    LocalOpenAIServer(
        DeviceContext& ctx,
        Qwen35Model& model,
        const BpeTokenizer& tokenizer,
        MemoryTracker& tracker,
        const ServerConfig& cfg,
        vision::QwenVisionEncoder* vision_encoder = nullptr);

    // Runs blocking HTTP accept loop until `stop_flag` becomes true.
    void run(std::atomic<bool>& stop_flag);

private:
    void warmup_gpu();

    DeviceContext& ctx_;
    Qwen35Model& model_;
    const BpeTokenizer& tokenizer_;
    MemoryTracker& tracker_;
    ServerConfig cfg_;
    vision::QwenVisionEncoder* vision_encoder_ = nullptr;

    HybridSequenceState state_;
    PrefixStateCache prefix_cache_;
    std::unique_ptr<SpecCheckpointBuffer> spec_ckpt_;
    ServerMetrics metrics_{};
    LiveTelemetry telemetry_{};
};

}  // namespace iearc::server
