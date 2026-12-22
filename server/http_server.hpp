#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "model/gemma4_mtp.hpp"
#include "model/q4arc_loader.hpp"
#include "model/qwen35_model.hpp"
#include "model/qwen4_mtp.hpp"
#include "model/tokenizer.hpp"
#include "runtime/kv_state.hpp"
#include "runtime/speculative.hpp"
#include "server/tui_dashboard.hpp"
#include "vision/qwen_vision.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace iearc::server {

struct ServerConfig {
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string model_id = "qwen3.5-9b";
    std::string initial_model_path;
    std::string models_dir;       // Auto-derived from initial_model_path parent if empty
    std::string ple_gguf_path;    // Optional Qwen4 PLE sidecar GGUF
    std::string mmproj_path;      // Optional Qwen4 Vision mmproj-F16 GGUF
    std::string mtp_gguf_path;    // Optional Gemma 4 MTP (.gguf) or Qwen 4 MTP (.q4mtp) (auto-detected if present)
    std::size_t mtp_max_draft = 4;
    std::size_t max_seq_len = 16384;
    std::size_t prefill_chunk = 256;
    int default_max_tokens = 16384;
    float default_temperature = 0.6f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    float default_min_p = 0.0f;
    float default_repetition_penalty = 1.0f;
    float default_presence_penalty = 0.0f;
    std::string default_system_prompt;
    bool default_enable_thinking = true;
    std::string default_reasoning_effort = "medium";  // "off", "low" (512), "medium" (2048), "high" (unlimited)
    bool enable_prefix_cache = true;
    bool enable_speculative = true;
    bool enable_tui = false;
    bool auto_swap_models = true;
};

struct ServerMetrics {
    std::uint64_t total_requests = 0;
    std::uint64_t aborted_requests = 0;
    std::uint64_t prefix_cache_hits = 0;
    std::uint64_t model_swaps = 0;
    double last_ttft_ms = 0.0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    double last_eff_bw_gbs = 0.0;
    std::string last_error;
};

struct ModelCatalogEntry {
    std::string id;
    std::string path;
    std::vector<std::string> aliases;
};

class LocalOpenAIServer {
public:
    LocalOpenAIServer(
        DeviceContext& ctx,
        MemoryTracker& tracker,
        const ServerConfig& cfg);

    // Runs blocking HTTP accept loop until `stop_flag` becomes true.
    void run(std::atomic<bool>& stop_flag);

private:
    std::vector<ModelCatalogEntry> scan_models_catalog() const;
    bool resolve_model_request(std::string_view requested, ModelCatalogEntry& out) const;
    void load_model(const std::string& model_path, const std::string& model_id);
    void warmup_gpu();

    DeviceContext& ctx_;
    MemoryTracker& tracker_;
    ServerConfig cfg_;
    std::string current_model_path_;

    // Dynamically owned GPU model & runtime states (cleanly released on hot-swap -> 0 B VRAM leak!)
    std::unique_ptr<Q4ArcFile> file_;
    std::unique_ptr<BpeTokenizer> tokenizer_;
    std::unique_ptr<Qwen35Model> model_;
    std::unique_ptr<vision::QwenVisionEncoder> vision_encoder_;
    std::unique_ptr<Gemma4MtpDrafter> mtp_drafter_;
    std::unique_ptr<Qwen4MtpDrafter> qwen4_mtp_drafter_;
    std::unique_ptr<HybridSequenceState> state_;
    std::unique_ptr<PrefixStateCache> prefix_cache_;
    std::unique_ptr<SpecCheckpointBuffer> spec_ckpt_;

    ServerMetrics metrics_{};
    LiveTelemetry telemetry_{};
};

}  // namespace iearc::server
