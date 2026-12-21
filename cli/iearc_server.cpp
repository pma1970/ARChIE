#include "core/device_context.hpp"
#include "core/log.hpp"
#include "core/memory.hpp"
#include "model/q4arc_loader.hpp"
#include "model/qwen35_model.hpp"
#include "model/tokenizer.hpp"
#include "server/http_server.hpp"
#include "vision/qwen_vision.hpp"

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

void print_usage() {
    std::cout
        << "InferenceEngineARC Local OpenAI-Compatible Server (OpenCode & Pi Coding Agent)\n"
        << "Usage: iearc_server --model <file.q4arc> [options]\n"
        << "  --host <ip>        Bind address (default: 127.0.0.1)\n"
        << "  --port <port>      Listen port (default: 8080)\n"
        << "  --model-id <id>    Exposed OpenAI model ID (default: qwen3.5-9b)\n"
        << "  --max-seq <N>           Max KV context length (default: 16384)\n"
        << "  --max-tokens <N>        Default max output tokens when omitted (default: 16384)\n"
        << "  --chunk <N>             Prefill chunk size (default: 128)\n"
        << "  --temp <float>          Default temperature (default: 0.6)\n"
        << "  --top-p <float>         Default top-p nucleus sampling (default: 0.95)\n"
        << "  --top-k <N>             Default top-k sampling (default: 20)\n"
        << "  --min-p <float>         Default min-p sampling (default: 0.0 = off)\n"
        << "  --repeat-penalty <f>    Default repetition penalty (default: 1.0)\n"
        << "  --presence-penalty <f>  Default presence penalty (default: 0.0)\n"
        << "  --system <text>         Optional fallback system prompt if omitted by client\n"
        << "  --no-think              Disable <think> reasoning by default\n"
        << "  --no-prefix-cache       Disable GPU prefix state cache\n"
        << "  --no-speculative        Disable N-Gram prompt-lookup speculative decoding\n"
        << "  --tui                   Enable Strata-style real-time live console TUI dashboard\n"
        << "  --no-tui                Disable live console TUI (standard log output)\n"
        << "  --ple-gguf <file>       Optional Qwen4 PLE sidecar GGUF (zero-VRAM mmap)\n"
        << "  --mmproj <file>         Optional Vision projector GGUF (mmproj-F16.gguf)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::string model_path;
    std::string ple_gguf_path;
    std::string mmproj_path;
    std::size_t prefill_chunk = 128;
    iearc::server::ServerConfig cfg{};

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--banner") {
            iearc::server::print_startup_banner(cfg.host, cfg.port, "interactive launcher", true);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            model_path = next_val();
        } else if (arg == "--ple-gguf") {
            ple_gguf_path = next_val();
        } else if (arg == "--mmproj") {
            mmproj_path = next_val();
        } else if (arg == "--host") {
            cfg.host = next_val();
        } else if (arg == "--port" || arg == "-p") {
            cfg.port = static_cast<std::uint16_t>(std::atoi(next_val().c_str()));
        } else if (arg == "--model-id") {
            cfg.model_id = next_val();
        } else if (arg == "--max-seq") {
            cfg.max_seq_len = static_cast<std::size_t>(std::atoll(next_val().c_str()));
        } else if (arg == "--max-tokens") {
            cfg.default_max_tokens = std::atoi(next_val().c_str());
        } else if (arg == "--chunk") {
            prefill_chunk = static_cast<std::size_t>(std::atoll(next_val().c_str()));
        } else if (arg == "--temp" || arg == "--temperature") {
            cfg.default_temperature = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--top-p") {
            cfg.default_top_p = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--top-k") {
            cfg.default_top_k = std::atoi(next_val().c_str());
        } else if (arg == "--min-p") {
            cfg.default_min_p = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--repeat-penalty" || arg == "--repetition-penalty") {
            cfg.default_repetition_penalty = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--presence-penalty") {
            cfg.default_presence_penalty = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--system") {
            cfg.default_system_prompt = next_val();
        } else if (arg == "--no-think") {
            cfg.default_enable_thinking = false;
        } else if (arg == "--no-prefix-cache") {
            cfg.enable_prefix_cache = false;
        } else if (arg == "--no-speculative") {
            cfg.enable_speculative = false;
        } else if (arg == "--tui") {
            cfg.enable_tui = true;
        } else if (arg == "--no-tui") {
            cfg.enable_tui = false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage();
            return 2;
        }
    }

    if (model_path.empty()) {
        print_usage();
        return 2;
    }

    try {
        iearc::server::print_startup_banner(cfg.host, cfg.port, cfg.model_id, cfg.enable_tui);
        iearc::DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        iearc::MemoryTracker tracker(ctx.info().global_mem_size);

        auto file = iearc::Q4ArcFile::open(model_path);
        auto tokenizer = iearc::BpeTokenizer::from_q4arc(file);
        // Compute exact WDDM USM Device headroom from actual model KV/QSA/SSM/Spec/Vision sizes
        // (+ 450 MiB safety margin for activation scratch + Level Zero driver/OS residency)
        // so maximum MoE layers stay resident on GPU without approaching the 16.39 GiB cap!
        const auto pre_cfg = iearc::Qwen35Model::parse_config(file);
        const auto state_cfg = pre_cfg.to_state_config(cfg.max_seq_len);
        const std::uint64_t state_bytes =
            state_cfg.estimate_state_bytes() * (cfg.enable_prefix_cache ? 2ULL : 1ULL);
        const std::uint64_t spec_bytes =
            cfg.enable_speculative ? state_cfg.estimate_spec_checkpoint_bytes(4) : 0ULL;
        const std::uint64_t vision_bytes = mmproj_path.empty() ? 0ULL : (200ULL * 1024ULL * 1024ULL);
        const std::uint64_t safety_margin = 450ULL * 1024ULL * 1024ULL;
        const std::uint64_t headroom_bytes = state_bytes + spec_bytes + vision_bytes + safety_margin;
        iearc::Qwen35Model model(
            ctx, file, prefill_chunk, iearc::AllocKind::Device, &tracker, ple_gguf_path, headroom_bytes);
        iearc::vision::QwenVisionEncoder vision_enc;
        if (!mmproj_path.empty()) {
            vision_enc = iearc::vision::QwenVisionEncoder::load_gguf(ctx, mmproj_path, &tracker);
        }

        iearc::server::LocalOpenAIServer server(
            ctx, model, tokenizer, tracker, cfg, vision_enc.is_loaded() ? &vision_enc : nullptr);
        server.run(g_stop);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
