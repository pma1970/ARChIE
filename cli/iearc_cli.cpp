#include "core/device_context.hpp"
#include "core/log.hpp"
#include "core/memory.hpp"
#include "model/gemma4_mtp.hpp"
#include "model/q4arc_loader.hpp"
#include "model/qwen35_model.hpp"
#include "model/qwen4_mtp.hpp"
#include "model/tokenizer.hpp"
#include "runtime/kv_state.hpp"
#include "runtime/sampler.hpp"
#include "runtime/speculative.hpp"
#include "vision/qwen_vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_abort{false};

void handle_sigint(int) {
    g_abort.store(true, std::memory_order_relaxed);
}

void print_usage() {
    std::cout
        << "ARChIE CLI (Intel Arc SYCL / Qwen 4, Gemma 4, Qwen3-Coder, Qwen 3.5)\n"
        << "Usage: iearc_cli --model <file.q4arc> [options]\n"
        << "  --prompt <text>         User prompt (default: coding benchmark prompt)\n"
        << "  --system <text>         System prompt\n"
        << "  --raw                   Do not wrap prompt with Qwen ChatML template\n"
        << "  --no-think              Disable <think> reasoning block\n"
        << "  --max-tokens <N>        Max tokens to generate (default: 128)\n"
        << "  --max-seq <N>           Max KV cache context length (default: 4096)\n"
        << "  --chunk <N>             Prefill chunk size (default: 256)\n"
        << "  --temp <float>          Temperature, <=0 for greedy (default: 0.0)\n"
        << "  --top-k <N>             Top-K sampling (default: 40)\n"
        << "  --top-p <float>         Top-P nucleus sampling (default: 0.95)\n"
        << "  --repeat-penalty <f>    Repetition penalty (default: 1.0)\n"
        << "  --seed <N>              RNG seed (default: 42)\n"
        << "  --speculative           Enable lossless N-Gram prompt-lookup speculative decoding\n"
        << "  --mtp <file>            Optional MTP drafter (Gemma 4 .gguf or Qwen 4 .q4mtp)\n"
        << "  --mtp-draft <N>         Max MTP draft tokens per step (1..5, default: 4)\n"
        << "  --ple-gguf <file.gguf>  Optional Qwen4 PLE sidecar GGUF (zero-VRAM mmap)\n"
        << "  --mmproj <file.gguf>    Optional Vision projector GGUF (mmproj-F16.gguf)\n"
        << "  --image <file.png/jpg>  Optional image file to analyze (requires --mmproj)\n"
        << "  --usm-shared            Store model weights in USM Shared instead of USM Device\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sigint);

    std::string model_path;
    std::string ple_gguf_path;
    std::string mmproj_path;
    std::string mtp_path;
    std::string image_path;
    std::string system_prompt = "You are a concise, expert systems and C++ engineer.";
    std::string user_prompt = "Write a concise C++20 function to compute the 10th Fibonacci number and explain it in one sentence.";
    bool raw_prompt = false;
    bool enable_thinking = true;
    bool debug_mode = false;
    bool enable_speculative = false;
    std::size_t mtp_max_draft = 4;
    int max_tokens = 128;
    std::size_t max_seq = 4096;
    std::size_t prefill_chunk = 256;
    iearc::SamplingParams sp{};
    iearc::AllocKind weight_kind = iearc::AllocKind::Device;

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
        } else if (arg == "--mtp") {
            mtp_path = next_val();
            enable_speculative = true;
        } else if (arg == "--mtp-draft") {
            mtp_max_draft = std::clamp<std::size_t>(
                static_cast<std::size_t>(std::atoll(next_val().c_str())),
                1, iearc::Qwen35Model::kMaxVerifyTokens - 1);
        } else if (arg == "--image") {
            image_path = next_val();
        } else if (arg == "--prompt" || arg == "-p") {
            user_prompt = next_val();
        } else if (arg == "--prompt-file") {
            std::ifstream ifs(next_val(), std::ios::binary);
            if (!ifs) {
                std::cerr << "Failed to open prompt file.\n";
                return 2;
            }
            user_prompt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        } else if (arg == "--system") {
            system_prompt = next_val();
        } else if (arg == "--raw") {
            raw_prompt = true;
        } else if (arg == "--no-think") {
            enable_thinking = false;
        } else if (arg == "--max-tokens" || arg == "-n") {
            max_tokens = std::atoi(next_val().c_str());
        } else if (arg == "--max-seq") {
            max_seq = static_cast<std::size_t>(std::atoll(next_val().c_str()));
        } else if (arg == "--chunk") {
            prefill_chunk = static_cast<std::size_t>(std::atoll(next_val().c_str()));
        } else if (arg == "--temp") {
            sp.temperature = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--top-k") {
            sp.top_k = std::atoi(next_val().c_str());
        } else if (arg == "--top-p") {
            sp.top_p = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--repeat-penalty") {
            sp.repetition_penalty = std::strtof(next_val().c_str(), nullptr);
        } else if (arg == "--seed") {
            sp.seed = static_cast<std::uint64_t>(std::atoll(next_val().c_str()));
        } else if (arg == "--usm-shared") {
            weight_kind = iearc::AllocKind::Shared;
        } else if (arg == "--speculative") {
            enable_speculative = true;
        } else if (arg == "--debug") {
            debug_mode = true;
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
        const auto pre_cfg = iearc::Qwen35Model::parse_config(file);
        const auto pre_state_cfg = pre_cfg.to_state_config(max_seq);
        const std::size_t max_ckpt_draft = std::min<std::size_t>(
            std::max<std::size_t>(mtp_max_draft, 4u), iearc::Qwen35Model::kMaxVerifyTokens - 1);
        const std::uint64_t mtp_reserve = mtp_path.empty()
            ? 0ULL
            : (pre_cfg.is_qwen4()
                   ? iearc::Qwen4MtpDrafter::estimate_vram_bytes(max_seq)
                   : (320ULL * 1024ULL * 1024ULL));
        const std::uint64_t cli_headroom =
            pre_state_cfg.estimate_state_bytes() +
            (enable_speculative ? pre_state_cfg.estimate_spec_checkpoint_bytes(max_ckpt_draft) : 0ULL) +
            (mmproj_path.empty() ? 0ULL : (200ULL * 1024ULL * 1024ULL)) +
            mtp_reserve +
            (900ULL * 1024ULL * 1024ULL);
        iearc::Qwen35Model model(ctx, file, prefill_chunk, weight_kind, &tracker, ple_gguf_path, cli_headroom);
        iearc::vision::QwenVisionEncoder vision_enc;
        if (!mmproj_path.empty()) {
            vision_enc = iearc::vision::QwenVisionEncoder::load_gguf(ctx, mmproj_path, &tracker);
        }
        iearc::Gemma4MtpDrafter mtp_drafter;
        iearc::Qwen4MtpDrafter qwen4_mtp;
        if (!mtp_path.empty()) {
            if (model.config().is_qwen4()) {
                qwen4_mtp = iearc::Qwen4MtpDrafter::load_q4mtp(ctx, mtp_path, model, max_seq, &tracker);
                model.set_qwen4_chunk_callback(
                    [&model, &qwen4_mtp](const std::int32_t* toks, std::size_t M, std::size_t pos, const float* h_dev) {
                        qwen4_mtp.process_target_chunk(model, toks, M, pos, h_dev);
                    });
            } else {
                mtp_drafter = iearc::Gemma4MtpDrafter::load_gguf(ctx, mtp_path, &tracker);
            }
        }

        const auto state_cfg = model.config().to_state_config(max_seq);
        iearc::HybridSequenceState state(ctx, state_cfg, &tracker);
        std::unique_ptr<iearc::SpecCheckpointBuffer> spec_ckpt;
        if (enable_speculative) {
            spec_ckpt = std::make_unique<iearc::SpecCheckpointBuffer>(ctx, state_cfg, max_ckpt_draft, &tracker);
        }

        bool has_vision = false;
        std::vector<float> custom_embds;
        std::vector<std::uint8_t> custom_mask;
        std::vector<std::int32_t> mrope_pos;
        std::int64_t mrope_delta = 0;
        std::string effective_user = user_prompt;
        iearc::vision::VisionEncoding vis_enc{};
        if (!image_path.empty()) {
            if (!vision_enc.is_loaded()) {
                std::cerr << "--image requires --mmproj <mmproj-F16.gguf>\n";
                return 2;
            }
            vis_enc = vision_enc.encode_file(image_path);
            effective_user = "<|vision_start|><|image_pad|><|vision_end|>\n" + user_prompt;
            has_vision = true;
        }

        const std::string prompt_str = raw_prompt
            ? effective_user
            : (model.config().is_deepseek2()
                   ? iearc::BpeTokenizer::format_glm4_chat(system_prompt, effective_user, enable_thinking)
                   : (model.config().is_gpt_oss()
                          ? iearc::BpeTokenizer::format_gpt_oss_chat(
                                system_prompt, effective_user, enable_thinking ? "medium" : "off")
                          : (model.config().is_gemma4()
                                 ? iearc::BpeTokenizer::format_gemma4_chat(system_prompt, effective_user, enable_thinking)
                                 : iearc::BpeTokenizer::format_qwen_chat(
                                       system_prompt, effective_user, enable_thinking,
                                       model.config().is_qwen4(), model.config().is_qwen3_moe()))));
        std::vector<std::int32_t> prompt_tokens = tokenizer.encode(prompt_str, /*parse_special=*/true);

        if (has_vision) {
            const std::int32_t img_pad_id = tokenizer.encode("<|image_pad|>", true).front();
            const std::size_t H = model.config().hidden_size;
            const std::size_t sm = vision_enc.config().spatial_merge_size;
            std::vector<std::int32_t> expanded;
            bool injected = false;
            std::int32_t cur_pos = 0;
            for (std::int32_t tid : prompt_tokens) {
                if (tid == img_pad_id && !injected) {
                    injected = true;
                    const std::size_t mh = vis_enc.grid_h / sm;
                    const std::size_t mw = vis_enc.grid_w / sm;
                    for (std::size_t k = 0; k < vis_enc.n_tokens; ++k) {
                        const std::size_t r = k / mw;
                        const std::size_t c = k % mw;
                        expanded.push_back(img_pad_id);
                        custom_mask.push_back(1);
                        mrope_pos.push_back(cur_pos);
                        mrope_pos.push_back(cur_pos + static_cast<std::int32_t>(r));
                        mrope_pos.push_back(cur_pos + static_cast<std::int32_t>(c));
                        custom_embds.insert(
                            custom_embds.end(),
                            vis_enc.embeddings.begin() + k * H,
                            vis_enc.embeddings.begin() + (k + 1) * H);
                    }
                    cur_pos += static_cast<std::int32_t>(std::max(mh, mw));
                } else {
                    expanded.push_back(tid);
                    custom_mask.push_back(0);
                    mrope_pos.push_back(cur_pos);
                    mrope_pos.push_back(cur_pos);
                    mrope_pos.push_back(cur_pos);
                    ++cur_pos;
                    custom_embds.insert(custom_embds.end(), H, 0.0f);
                }
            }
            prompt_tokens = std::move(expanded);
            mrope_delta = static_cast<std::int64_t>(cur_pos) - static_cast<std::int64_t>(prompt_tokens.size());
        }

        if (prompt_tokens.empty()) {
            std::cerr << "Prompt encoded to 0 tokens.\n";
            return 1;
        }

        if (debug_mode) {
            std::cout << "[DEBUG] Prompt tokens (" << prompt_tokens.size() << "):";
            for (auto tid : prompt_tokens) {
                std::cout << " " << tid << "('" << tokenizer.decode_token(tid, false) << "')";
            }
            std::cout << "\n";
        }

        std::cout << "\n=== Generation ===\n";
        iearc::Sampler sampler(sp);
        std::vector<std::int32_t> generated;
        generated.reserve(static_cast<std::size_t>(max_tokens));

        // 1. Prefill + TTFT measurement
        const auto t_prefill_start = std::chrono::steady_clock::now();
        (void)(has_vision
            ? model.forward_multimodal(
                  prompt_tokens.data(), custom_embds.data(), custom_mask.data(), prompt_tokens.size(), state,
                  mrope_pos.data())
            : model.forward(prompt_tokens.data(), prompt_tokens.size(), state));
        if (has_vision) {
            state.set_mrope_pos_delta(mrope_delta);
        }
        if (debug_mode) {
            std::vector<float> host_logits;
            model.copy_logits_to_host(host_logits, 1);
            std::vector<std::pair<float, std::int32_t>> top;
            top.reserve(model.config().vocab_size);
            for (std::size_t i = 0; i < model.config().vocab_size; ++i) {
                top.emplace_back(host_logits[i], static_cast<std::int32_t>(i));
            }
            std::partial_sort(top.begin(), top.begin() + 8, top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            std::cout << "[DEBUG] Top-8 logits after prefill:\n";
            for (int k = 0; k < 8; ++k) {
                std::cout << "  #" << k << " id=" << top[k].second
                          << " logit=" << top[k].first
                          << " tok='" << tokenizer.decode_token(top[k].second, false) << "'\n";
            }
        }
        std::int32_t next_tok = model.sample_logits(sampler, &prompt_tokens);
        const auto t_prefill_end = std::chrono::steady_clock::now();
        const double prefill_ms =
            std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

        if (!tokenizer.is_eos(next_tok)) {
            generated.push_back(next_tok);
            std::cout << tokenizer.decode_token(next_tok, /*skip_special=*/false) << std::flush;
        }

        // 2. Autoregressive Decode loop (with optional N-Gram speculative decoding)
        const auto t_decode_start = std::chrono::steady_clock::now();
        std::vector<std::int32_t> recent = prompt_tokens;
        if (!generated.empty()) recent.push_back(next_tok);

        iearc::NGramDrafter drafter(/*max_draft=*/4, /*min_ngram=*/2, /*max_ngram=*/4);
        iearc::SpeculativeStats spec_stats{};

        std::vector<std::int32_t> draft_toks;
        std::vector<std::int32_t> verify_batch;
        std::size_t last_hidden_row = 0;

        while (static_cast<int>(generated.size()) < max_tokens &&
               !g_abort.load(std::memory_order_relaxed)) {
            if (tokenizer.is_eos(next_tok)) break;
            if (state.seq_len() >= max_seq) break;

            if (enable_speculative && spec_ckpt) {
                const std::size_t remaining_budget = std::min<std::size_t>(
                    static_cast<std::size_t>(max_tokens) - generated.size() - 1,
                    (max_seq > state.seq_len() + 1) ? (max_seq - state.seq_len() - 1) : 0);
                const bool use_q4_mtp = !has_vision && qwen4_mtp.is_loaded() &&
                                        model.config().is_qwen4() && (qwen4_mtp.seq_len() == state.seq_len());
                if (mtp_drafter.is_loaded() && model.config().is_gemma4()) {
                    const std::size_t k_draft = std::min(mtp_max_draft, remaining_budget);
                    mtp_drafter.draft(
                        model, state, next_tok, model.last_hidden_device(last_hidden_row),
                        k_draft, draft_toks, tokenizer.eos_token_id(), tokenizer.eot_token_id());
                } else if (use_q4_mtp) {
                    const std::size_t k_draft = std::min(mtp_max_draft, remaining_budget);
                    qwen4_mtp.draft(
                        model, next_tok, k_draft, draft_toks,
                        tokenizer.eos_token_id(), tokenizer.eot_token_id());
                } else {
                    drafter.draft(recent, draft_toks);
                }
                const std::size_t max_allowed_draft = std::min(draft_toks.size(), remaining_budget);

                if (max_allowed_draft > 0) {
                    draft_toks.resize(max_allowed_draft);
                    verify_batch.clear();
                    verify_batch.push_back(next_tok);
                    verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());

                    const std::size_t start_seq = state.seq_len();
                    (void)model.forward_verify(
                        verify_batch.data(), verify_batch.size(), state, spec_ckpt.get());

                    ++spec_stats.verify_steps;
                    spec_stats.drafted_tokens += max_allowed_draft;

                    if (debug_mode && spec_stats.verify_steps <= 5) {
                        std::cout << "\n[MTP-DBG step=" << spec_stats.verify_steps
                                  << " seq=" << start_seq << " h_row=" << last_hidden_row
                                  << " seed=" << next_tok << "('" << tokenizer.decode_token(next_tok, false) << "')]";
                        std::cout << " draft=[";
                        for (std::size_t i = 0; i < max_allowed_draft; ++i) {
                            std::cout << (i ? "," : "") << draft_toks[i] << "('"
                                      << tokenizer.decode_token(draft_toks[i], false) << "')";
                        }
                        std::cout << "] target=[";
                        for (std::size_t i = 0; i < max_allowed_draft; ++i) {
                            const std::int32_t t = model.sample_logits(sampler, &recent, i);
                            std::cout << (i ? "," : "") << t << "('"
                                      << tokenizer.decode_token(t, false) << "')";
                        }
                        std::cout << "]\n";
                    }
                    std::size_t n_accepted = 0;
                    std::int32_t bonus_tok = -1;
                    for (std::size_t i = 0; i < max_allowed_draft; ++i) {
                        const std::int32_t target = model.sample_logits(sampler, &recent, i);
                        if (target == draft_toks[i]) {
                            ++n_accepted;
                            ++spec_stats.accepted_tokens;
                            if (tokenizer.is_eos(target)) {
                                next_tok = target;
                                break;
                            }
                            generated.push_back(target);
                            recent.push_back(target);
                            std::cout << tokenizer.decode_token(target, /*skip_special=*/false) << std::flush;
                        } else {
                            bonus_tok = target;
                            break;
                        }
                    }

                    if (!tokenizer.is_eos(next_tok)) {
                        if (n_accepted == max_allowed_draft) {
                            // All draft tokens accepted! Sample bonus token from last logit row; ZERO rollback!
                            bonus_tok = model.sample_logits(sampler, &recent, max_allowed_draft);
                        } else {
                            // Roll back SSM & Conv1D states to checkpoint[n_accepted] (state after start_seq + n_accepted + 1)
                            spec_ckpt->restore_step(
                                ctx.queue(), n_accepted, state, start_seq + n_accepted + 1);
                            ctx.sync();
                        }
                        if (use_q4_mtp) {
                            qwen4_mtp.on_verify_accept(
                                model, draft_toks.data(), n_accepted, start_seq, model.qwen4_res_hc_device());
                        }

                        last_hidden_row = n_accepted;
                        next_tok = bonus_tok;
                        if (!tokenizer.is_eos(next_tok) && static_cast<int>(generated.size()) < max_tokens) {
                            generated.push_back(next_tok);
                            recent.push_back(next_tok);
                            std::cout << tokenizer.decode_token(next_tok, /*skip_special=*/false) << std::flush;
                        }
                    }
                    continue;
                }
                ++spec_stats.fallback_m1_steps;
            }

            (void)model.forward(&next_tok, 1, state);
            last_hidden_row = 0;
            next_tok = model.sample_logits(sampler, &recent);
            if (tokenizer.is_eos(next_tok)) break;

            generated.push_back(next_tok);
            recent.push_back(next_tok);
            std::cout << tokenizer.decode_token(next_tok, /*skip_special=*/false) << std::flush;
        }
        const auto t_decode_end = std::chrono::steady_clock::now();
        const double decode_ms =
            std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

        // Metrics report
        const std::size_t n_prompt = prompt_tokens.size();
        const std::size_t n_gen = generated.size();
        const std::size_t decode_steps = (n_gen > 1) ? (n_gen - 1) : 0;
        const double prefill_tps = (prefill_ms > 0.0) ? (static_cast<double>(n_prompt) * 1000.0 / prefill_ms) : 0.0;
        const double decode_tps = (decode_ms > 0.0 && decode_steps > 0)
            ? (static_cast<double>(decode_steps) * 1000.0 / decode_ms)
            : 0.0;
        // Effective decode DRAM bandwidth: active weights read per token
        const double active_weight_gb = static_cast<double>(model.active_weight_bytes()) / 1e9;
        const double eff_bw_gbs = active_weight_gb * decode_tps;
        const auto mem = tracker.snapshot();

        std::cout << "\n\n=== Performance Metrics (Intel Arc B390) ===\n"
                  << std::fixed << std::setprecision(2)
                  << "  Prompt tokens      : " << n_prompt << "\n"
                  << "  Generated tokens   : " << n_gen << "\n"
                  << "  TTFT / Prefill     : " << prefill_ms << " ms (" << prefill_tps << " tok/s)\n"
                  << "  Decode             : " << decode_ms << " ms (" << decode_tps << " tok/s)\n"
                  << "  Eff. Memory BW     : " << eff_bw_gbs << " GB/s (active="
                  << iearc::format_bytes(model.active_weight_bytes()) << ", total="
                  << iearc::format_bytes(model.weight_bytes()) << ")\n"
                  << "  USM Footprint      : Device=" << iearc::format_bytes(mem.device_bytes)
                  << " | Host=" << iearc::format_bytes(mem.host_bytes)
                  << " | Shared=" << iearc::format_bytes(mem.shared_bytes)
                  << " | Peak=" << iearc::format_bytes(mem.peak_total_bytes) << "\n";
        if (enable_speculative) {
            const bool any_mtp = mtp_drafter.is_loaded() || qwen4_mtp.is_loaded();
            std::cout << (any_mtp ? "  Speculative MTP    : " : "  Speculative N-Gram : ")
                      << "verify_steps=" << spec_stats.verify_steps
                      << " | accepted=" << spec_stats.accepted_tokens << "/" << spec_stats.drafted_tokens
                      << " (" << std::setprecision(1) << (spec_stats.acceptance_rate() * 100.0) << "%)"
                      << " | fallback_m1=" << spec_stats.fallback_m1_steps << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] " << e.what() << "\n";
        return 1;
    }
}
