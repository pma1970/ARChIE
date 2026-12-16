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
        << "  --max-seq <N>      Max KV context length (default: 16384)\n"
        << "  --chunk <N>        Prefill chunk size (default: 128)\n"
        << "  --no-think         Disable <think> reasoning by default\n"
        << "  --no-prefix-cache  Disable GPU prefix state cache\n"
        << "  --no-speculative   Disable N-Gram prompt-lookup speculative decoding\n"
        << "  --ple-gguf <file>  Optional Qwen4 PLE sidecar GGUF (zero-VRAM mmap)\n"
        << "  --mmproj <file>    Optional Vision projector GGUF (mmproj-F16.gguf)\n";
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
        } else if (arg == "--chunk") {
            prefill_chunk = static_cast<std::size_t>(std::atoll(next_val().c_str()));
        } else if (arg == "--no-think") {
            cfg.default_enable_thinking = false;
        } else if (arg == "--no-prefix-cache") {
            cfg.enable_prefix_cache = false;
        } else if (arg == "--no-speculative") {
            cfg.enable_speculative = false;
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
        iearc::DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        iearc::MemoryTracker tracker(ctx.info().global_mem_size);

        auto file = iearc::Q4ArcFile::open(model_path);
        auto tokenizer = iearc::BpeTokenizer::from_q4arc(file);
        // Reserve extra WDDM headroom for server-side PrefixStateCache + SpecCheckpointBuffer + long KV/QSA cache
        const std::uint64_t kv_est_mb = (cfg.max_seq_len / 4096 + 1) * 185ULL * (cfg.enable_prefix_cache ? 2ULL : 1ULL);
        const std::uint64_t spec_est_mb = cfg.enable_speculative ? 300ULL : 0ULL;
        const std::uint64_t headroom_bytes = (1000ULL + kv_est_mb + spec_est_mb) * 1024ULL * 1024ULL;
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
