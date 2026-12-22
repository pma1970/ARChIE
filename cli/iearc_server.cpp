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
        << "  --chunk <N>             Prefill chunk size (default: 256)\n"
        << "  --temp <float>          Default temperature (default: 0.6)\n"
        << "  --top-p <float>         Default top-p nucleus sampling (default: 0.95)\n"
        << "  --top-k <N>             Default top-k sampling (default: 20)\n"
        << "  --min-p <float>         Default min-p sampling (default: 0.0 = off)\n"
        << "  --repeat-penalty <f>    Default repetition penalty (default: 1.0)\n"
        << "  --presence-penalty <f>  Default presence penalty (default: 0.0)\n"
        << "  --system <text>         Optional fallback system prompt if omitted by client\n"
        << "  --reasoning-effort <L>  Default reasoning effort: off|low|medium|high (default: medium)\n"
        << "  --no-think              Disable <think> reasoning by default (alias: --reasoning-effort off)\n"
        << "  --no-prefix-cache       Disable GPU prefix state cache\n"
        << "  --no-speculative        Disable N-Gram prompt-lookup speculative decoding\n"
        << "  --tui                   Enable Strata-style real-time live console TUI dashboard\n"
        << "  --no-tui                Disable live console TUI (standard log output)\n"
        << "  --models-dir <dir>      Directory scanned for automatic on-demand model hot-swap\n"
        << "  --no-auto-swap          Disable automatic model hot-swap when client changes 'model'\n"
        << "  --ple-gguf <file>       Optional Qwen4 PLE sidecar GGUF (zero-VRAM mmap)\n"
        << "  --mmproj <file>         Optional Vision projector GGUF (mmproj-F16.gguf)\n"
        << "  --mtp <file>            Optional Gemma 4 MTP Assistant GGUF (auto-detected if present)\n"
        << "  --mtp-draft <N>         Max MTP draft tokens per step (1..5, default: 4)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::string model_path;
    std::string ple_gguf_path;
    std::string mmproj_path;
    std::size_t prefill_chunk = 256;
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
        } else if (arg == "--mtp") {
            cfg.mtp_gguf_path = next_val();
        } else if (arg == "--mtp-draft") {
            cfg.mtp_max_draft = std::clamp<std::size_t>(
                static_cast<std::size_t>(std::atoll(next_val().c_str())),
                1, iearc::Qwen35Model::kMaxVerifyTokens - 1);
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
        } else if (arg == "--reasoning-effort") {
            cfg.default_reasoning_effort = next_val();
            if (cfg.default_reasoning_effort == "off" || cfg.default_reasoning_effort == "none") {
                cfg.default_enable_thinking = false;
            } else {
                cfg.default_enable_thinking = true;
            }
        } else if (arg == "--no-think") {
            cfg.default_enable_thinking = false;
            cfg.default_reasoning_effort = "off";
        } else if (arg == "--no-prefix-cache") {
            cfg.enable_prefix_cache = false;
        } else if (arg == "--no-speculative") {
            cfg.enable_speculative = false;
        } else if (arg == "--tui") {
            cfg.enable_tui = true;
        } else if (arg == "--no-tui") {
            cfg.enable_tui = false;
        } else if (arg == "--models-dir") {
            cfg.models_dir = next_val();
        } else if (arg == "--no-auto-swap") {
            cfg.auto_swap_models = false;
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
        cfg.initial_model_path = model_path;
        cfg.ple_gguf_path = ple_gguf_path;
        cfg.mmproj_path = mmproj_path;
        cfg.prefill_chunk = prefill_chunk;

        iearc::server::print_startup_banner(cfg.host, cfg.port, cfg.model_id, cfg.enable_tui);
        iearc::DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        iearc::MemoryTracker tracker(ctx.info().global_mem_size);

        iearc::server::LocalOpenAIServer server(ctx, tracker, cfg);
        server.run(g_stop);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
