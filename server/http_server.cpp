#include "server/http_server.hpp"
#include "core/log.hpp"
#include "model/json_min.hpp"
#include "runtime/sampler.hpp"
#include "server/chat_template.hpp"
#include "server/json_writer.hpp"
#include "server/stream_parser.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketHandle s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
inline void close_socket(SocketHandle s) { ::close(s); }
#endif

namespace iearc::server {

namespace {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool send_all(SocketHandle sock, std::string_view data) {
    std::size_t sent_total = 0;
    while (sent_total < data.size()) {
        const int n = ::send(
            sock,
            data.data() + sent_total,
            static_cast<int>(data.size() - sent_total),
            0);
        if (n <= 0) {
            return false;
        }
        sent_total += static_cast<std::size_t>(n);
    }
    return true;
}

// Non-blocking check whether client closed/reset TCP connection (cooperative abort!).
bool is_client_disconnected(SocketHandle sock) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(sock, &rfds);
    timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    const int ready = ::select(static_cast<int>(sock) + 1, &rfds, nullptr, nullptr, &tv);
    if (ready > 0) {
        char peek_buf[1];
        const int n = ::recv(sock, peek_buf, 1, MSG_PEEK);
        if (n <= 0) {
            return true;  // EOF (0) or socket error (<0)
        }
    }
    return false;
}

bool decode_chunked_body(std::string_view raw, std::string& out) {
    std::size_t pos = 0;
    while (pos < raw.size()) {
        const std::size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string_view::npos) return false;
        std::string size_str(raw.substr(pos, crlf - pos));
        const std::size_t semi = size_str.find(';');
        if (semi != std::string::npos) size_str.resize(semi);
        const std::size_t chunk_sz = std::strtoull(size_str.c_str(), nullptr, 16);
        pos = crlf + 2;
        if (chunk_sz == 0) {
            return true;
        }
        if (pos + chunk_sz + 2 > raw.size()) return false;
        out.append(raw.substr(pos, chunk_sz));
        pos += chunk_sz + 2;
    }
    return false;
}

bool read_http_request(SocketHandle sock, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const int n = ::recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<std::size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 16 * 1024 * 1024) return false;
    }

    const std::string_view header_sv(raw.data(), header_end);
    const std::size_t first_line_end = header_sv.find("\r\n");
    const std::string_view req_line = header_sv.substr(0, first_line_end);
    const std::size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    const std::size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return false;

    req.method = std::string(req_line.substr(0, sp1));
    req.path = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    const std::size_t qmark = req.path.find('?');
    if (qmark != std::string::npos) req.path.resize(qmark);

    std::size_t content_length = 0;
    bool is_chunked = false;
    std::size_t pos = (first_line_end == std::string_view::npos) ? header_sv.size() : first_line_end + 2;
    while (pos < header_sv.size()) {
        std::size_t next = header_sv.find("\r\n", pos);
        if (next == std::string_view::npos) next = header_sv.size();
        const std::string_view line = header_sv.substr(pos, next - pos);
        const std::size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            const std::string k = to_lower_ascii(line.substr(0, colon));
            std::string_view v = line.substr(colon + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
            if (k == "content-length") {
                content_length = static_cast<std::size_t>(std::strtoull(std::string(v).c_str(), nullptr, 10));
            } else if (k == "transfer-encoding" && to_lower_ascii(v).find("chunked") != std::string::npos) {
                is_chunked = true;
            }
        }
        pos = next + 2;
    }

    const std::size_t body_start = header_end + 4;
    if (is_chunked) {
        while (true) {
            std::string decoded;
            if (decode_chunked_body(std::string_view(raw).substr(body_start), decoded)) {
                req.body = std::move(decoded);
                return true;
            }
            const int n = ::recv(sock, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, static_cast<std::size_t>(n));
            if (raw.size() > 32 * 1024 * 1024) return false;
        }
    } else {
        while (raw.size() < body_start + content_length) {
            const int n = ::recv(sock, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, static_cast<std::size_t>(n));
        }
        req.body = raw.substr(body_start, content_length);
        return true;
    }
}

void send_json_response(SocketHandle sock, int status_code, std::string_view status_text, std::string_view body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(sock, oss.str());
}

bool send_sse_headers(SocketHandle sock) {
    constexpr std::string_view hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return send_all(sock, hdr);
}

std::int64_t unix_timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string build_sse_chunk(
    const std::string& completion_id,
    std::int64_t created,
    const std::string& model_id,
    const std::string& delta_json,
    const std::string& finish_reason_json,
    const std::string& usage_json = "") {
    std::ostringstream oss;
    oss << "data: {\"id\":" << json::escape_string(completion_id)
        << ",\"object\":\"chat.completion.chunk\""
        << ",\"created\":" << created
        << ",\"model\":" << json::escape_string(model_id)
        << ",\"choices\":[{\"index\":0,\"delta\":" << delta_json
        << ",\"finish_reason\":" << finish_reason_json << "}]";
    if (!usage_json.empty()) {
        oss << ",\"usage\":" << usage_json;
    }
    oss << "}\n\n";
    return oss.str();
}

// Check if accumulated generated text ends with any user-specified stop sequence
bool check_stop_sequences(std::string_view generated_text, const std::vector<std::string>& stops) {
    for (const auto& s : stops) {
        if (!s.empty() && generated_text.size() >= s.size() &&
            generated_text.substr(generated_text.size() - s.size()) == s) {
            return true;
        }
    }
    return false;
}

std::string get_env_str(const char* name) {
#ifdef _WIN32
    char* val = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&val, &len, name) == 0 && val != nullptr) {
        std::string s(val);
        std::free(val);
        return s;
    }
    return "";
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : "";
#endif
}

std::string canonical_model_id_from_stem(const std::string& stem) {
    const std::string low = to_lower_ascii(stem);
    if (low == "qwen35-9b") return "qwen3.5-9b";
    if (low == "qwen35-35b-a3b") return "qwen3.5-35b-a3b";
    return stem;
}

std::string normalize_model_key(std::string_view raw) {
    std::string s = to_lower_ascii(raw);
    if (s.starts_with("iearc/")) s.erase(0, 6);
    if (s.ends_with(".q4arc")) s.resize(s.size() - 6);
    return s;
}

}  // namespace

LocalOpenAIServer::LocalOpenAIServer(
    DeviceContext& ctx,
    MemoryTracker& tracker,
    const ServerConfig& cfg)
    : ctx_(ctx),
      tracker_(tracker),
      cfg_(cfg) {
    namespace fs = std::filesystem;
    if (cfg_.models_dir.empty() && !cfg_.initial_model_path.empty()) {
        std::error_code ec;
        const fs::path p = fs::absolute(fs::path(cfg_.initial_model_path), ec);
        if (!ec && p.has_parent_path()) {
            cfg_.models_dir = p.parent_path().string();
        }
    }

    // Static host/device telemetry fields
    telemetry_.host = cfg_.host;
    telemetry_.port = cfg_.port;
    telemetry_.device_name = ctx_.info().name;
    telemetry_.driver_version = ctx_.info().driver_version;
    telemetry_.compute_units = ctx_.info().max_compute_units;
    telemetry_.global_mem_bytes = ctx_.info().global_mem_size;
    telemetry_.max_seq_len = cfg_.max_seq_len;
    telemetry_.default_max_tokens = cfg_.default_max_tokens;
    telemetry_.prefix_cache_enabled = cfg_.enable_prefix_cache;
    telemetry_.speculative_enabled = cfg_.enable_speculative;
    telemetry_.thinking_enabled = cfg_.default_enable_thinking;

    load_model(cfg_.initial_model_path, cfg_.model_id);
}

std::vector<ModelCatalogEntry> LocalOpenAIServer::scan_models_catalog() const {
    namespace fs = std::filesystem;
    std::vector<ModelCatalogEntry> entries;
    if (cfg_.models_dir.empty()) return entries;

    std::error_code ec;
    if (!fs::exists(cfg_.models_dir, ec) || !fs::is_directory(cfg_.models_dir, ec)) {
        return entries;
    }

    for (const auto& de : fs::directory_iterator(cfg_.models_dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec)) continue;
        const fs::path p = de.path();
        if (to_lower_ascii(p.extension().string()) != ".q4arc") continue;
        const std::string stem = p.stem().string();
        const std::string cid = canonical_model_id_from_stem(stem);
        ModelCatalogEntry e;
        e.id = cid;
        e.path = fs::absolute(p, ec).string();
        e.aliases.push_back(to_lower_ascii(cid));
        const std::string low_stem = to_lower_ascii(stem);
        if (low_stem != to_lower_ascii(cid)) {
            e.aliases.push_back(low_stem);
        }
        entries.push_back(std::move(e));
    }

    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return a.id < b.id;
    });
    return entries;
}

bool LocalOpenAIServer::resolve_model_request(std::string_view requested, ModelCatalogEntry& out) const {
    const std::string key = normalize_model_key(requested);
    if (key.empty()) return false;

    const auto catalog = scan_models_catalog();
    for (const auto& e : catalog) {
        for (const auto& a : e.aliases) {
            if (a == key) {
                out = e;
                return true;
            }
        }
    }
    return false;
}

void LocalOpenAIServer::load_model(const std::string& model_path, const std::string& model_id) {
    namespace fs = std::filesystem;
    ScopedTimer swap_timer("load_model");

    // 1. Release all existing GPU allocations BEFORE allocating the next model (strictly respects 16.39 GiB WDDM cap!)
    ctx_.sync();
    if (model_) model_->set_qwen4_chunk_callback({});
    spec_ckpt_.reset();
    prefix_cache_.reset();
    state_.reset();
    qwen4_mtp_drafter_.reset();
    mtp_drafter_.reset();
    vision_encoder_.reset();
    model_.reset();
    tokenizer_.reset();
    file_.reset();
    ctx_.sync();

    // 2. Open new .q4arc and embedded tokenizer
    auto new_file = std::make_unique<Q4ArcFile>(Q4ArcFile::open(model_path));
    auto new_tok = std::make_unique<BpeTokenizer>(BpeTokenizer::from_q4arc(*new_file));
    const auto pre_cfg = Qwen35Model::parse_config(*new_file);
    const auto state_cfg = pre_cfg.to_state_config(cfg_.max_seq_len);

    // Auto-resolve Qwen 4 PLE & Vision GGUFs so swapping Gemma 4 -> Qwen 4 seamlessly enables PLE + Vision!
    std::string effective_ple;
    std::string effective_mmproj;
    std::string effective_mtp;
    std::string effective_q4_mtp;
    std::error_code ec;
    const std::string user_home = get_env_str("USERPROFILE");
    const fs::path default_q4_dir = user_home.empty()
        ? fs::path()
        : (fs::path(user_home) / ".lmstudio" / "models" / "unsloth" / "Qwen4-35B-A3B-GGUF");
    const fs::path default_g4_dir = user_home.empty()
        ? fs::path()
        : (fs::path(user_home) / ".lmstudio" / "models" / "unsloth" / "gemma-4-26B-A4B-it-qat-GGUF");

    if (pre_cfg.has_ple) {
        if (!cfg_.ple_gguf_path.empty() && fs::exists(cfg_.ple_gguf_path, ec)) {
            effective_ple = cfg_.ple_gguf_path;
        } else if (!default_q4_dir.empty()) {
            const fs::path cand = default_q4_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf";
            if (fs::exists(cand, ec)) effective_ple = cand.string();
        }
    }
    if (pre_cfg.is_qwen4()) {
        if (!cfg_.mmproj_path.empty() && fs::exists(cfg_.mmproj_path, ec)) {
            effective_mmproj = cfg_.mmproj_path;
        } else if (!default_q4_dir.empty()) {
            const fs::path cand = default_q4_dir / "mmproj-F16.gguf";
            if (fs::exists(cand, ec)) effective_mmproj = cand.string();
        }
    }
    if (pre_cfg.is_gemma4() && cfg_.enable_speculative) {
        if (!cfg_.mtp_gguf_path.empty() && fs::exists(cfg_.mtp_gguf_path, ec)) {
            effective_mtp = cfg_.mtp_gguf_path;
        } else {
            const fs::path model_dir = fs::path(model_path).parent_path();
            const std::vector<fs::path> cands = {
                default_g4_dir / "mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
                default_g4_dir / "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
                model_dir / "mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
                model_dir / "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
            };
            for (const auto& c : cands) {
                if (!c.empty() && fs::exists(c, ec)) {
                    effective_mtp = c.string();
                    break;
                }
            }
        }
    }
    if (pre_cfg.is_qwen4() && cfg_.enable_speculative) {
        if (!cfg_.mtp_gguf_path.empty() &&
            to_lower_ascii(fs::path(cfg_.mtp_gguf_path).extension().string()) == ".q4mtp" &&
            fs::exists(cfg_.mtp_gguf_path, ec)) {
            effective_q4_mtp = cfg_.mtp_gguf_path;
        } else {
            const fs::path mp(model_path);
            const fs::path sidecar = mp.parent_path() / (mp.stem().string() + ".q4mtp");
            if (fs::exists(sidecar, ec)) {
                effective_q4_mtp = sidecar.string();
            }
        }
    }

    const std::uint64_t state_bytes =
        state_cfg.estimate_state_bytes() * (cfg_.enable_prefix_cache ? 2ULL : 1ULL);
    const std::size_t max_ckpt_draft = std::min<std::size_t>(
        std::max<std::size_t>(cfg_.mtp_max_draft, 4u), Qwen35Model::kMaxVerifyTokens - 1);
    const std::uint64_t spec_bytes =
        cfg_.enable_speculative ? state_cfg.estimate_spec_checkpoint_bytes(max_ckpt_draft) : 0ULL;
    const std::uint64_t vision_bytes = effective_mmproj.empty() ? 0ULL : (200ULL * 1024ULL * 1024ULL);
    const std::uint64_t mtp_bytes = !effective_mtp.empty()
        ? (320ULL * 1024ULL * 1024ULL)
        : (!effective_q4_mtp.empty() ? Qwen4MtpDrafter::estimate_vram_bytes(cfg_.max_seq_len) : 0ULL);
    const std::uint64_t safety_margin = 900ULL * 1024ULL * 1024ULL;
    const std::uint64_t headroom_bytes = state_bytes + spec_bytes + vision_bytes + mtp_bytes + safety_margin;

    auto new_model = std::make_unique<Qwen35Model>(
        ctx_, *new_file, cfg_.prefill_chunk, AllocKind::Device, &tracker_, effective_ple, headroom_bytes);

    std::unique_ptr<vision::QwenVisionEncoder> new_vision;
    if (!effective_mmproj.empty()) {
        new_vision = std::make_unique<vision::QwenVisionEncoder>(
            vision::QwenVisionEncoder::load_gguf(ctx_, effective_mmproj, &tracker_));
    }
    std::unique_ptr<Gemma4MtpDrafter> new_mtp;
    if (!effective_mtp.empty()) {
        new_mtp = std::make_unique<Gemma4MtpDrafter>(
            Gemma4MtpDrafter::load_gguf(ctx_, effective_mtp, &tracker_));
    }
    std::unique_ptr<Qwen4MtpDrafter> new_q4_mtp;
    if (!effective_q4_mtp.empty()) {
        new_q4_mtp = std::make_unique<Qwen4MtpDrafter>(
            Qwen4MtpDrafter::load_q4mtp(ctx_, effective_q4_mtp, *new_model, cfg_.max_seq_len, &tracker_));
    }

    auto new_state = std::make_unique<HybridSequenceState>(
        ctx_, new_model->config().to_state_config(cfg_.max_seq_len), &tracker_);
    std::unique_ptr<PrefixStateCache> new_prefix;
    if (cfg_.enable_prefix_cache) {
        new_prefix = std::make_unique<PrefixStateCache>(
            ctx_, new_model->config().to_state_config(cfg_.max_seq_len), &tracker_);
    }
    std::unique_ptr<SpecCheckpointBuffer> new_spec;
    if (cfg_.enable_speculative) {
        new_spec = std::make_unique<SpecCheckpointBuffer>(
            ctx_, new_model->config().to_state_config(cfg_.max_seq_len), max_ckpt_draft, &tracker_);
    }

    file_ = std::move(new_file);
    tokenizer_ = std::move(new_tok);
    model_ = std::move(new_model);
    vision_encoder_ = std::move(new_vision);
    mtp_drafter_ = std::move(new_mtp);
    qwen4_mtp_drafter_ = std::move(new_q4_mtp);
    state_ = std::move(new_state);
    prefix_cache_ = std::move(new_prefix);
    spec_ckpt_ = std::move(new_spec);

    if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
        Qwen35Model* m_ptr = model_.get();
        Qwen4MtpDrafter* mtp_ptr = qwen4_mtp_drafter_.get();
        model_->set_qwen4_chunk_callback(
            [m_ptr, mtp_ptr](const std::int32_t* toks, std::size_t M, std::size_t pos, const float* h_dev) {
                mtp_ptr->process_target_chunk(*m_ptr, toks, M, pos, h_dev);
            });
    }

    cfg_.model_id = model_id;
    current_model_path_ = fs::absolute(fs::path(model_path), ec).string();
    if (ec) current_model_path_ = model_path;

    // Update TUI telemetry metadata under history_mu (100% data-race free)
    {
        std::lock_guard<std::mutex> lock(telemetry_.history_mu);
        telemetry_.model_id = cfg_.model_id;
        telemetry_.model_name = model_->config().model_name;
        telemetry_.architecture = model_->config().architecture;
        telemetry_.n_layers = model_->config().n_layers;
        telemetry_.hidden_size = model_->config().hidden_size;
        telemetry_.expert_count = model_->config().expert_count;
        telemetry_.expert_used_count = model_->config().expert_used_count;
        telemetry_.mmap_moe_layers = model_->mmap_moe_layers();
        telemetry_.gpu_expert_cache_slots = model_->gpu_expert_cache_slots();
        telemetry_.gpu_expert_cache_bytes = model_->gpu_expert_cache_bytes();
        telemetry_.max_seq_len = cfg_.max_seq_len;
        telemetry_.total_weight_bytes = model_->weight_bytes();
        telemetry_.device_weight_bytes = model_->device_weight_bytes();
        telemetry_.mmap_weight_bytes = model_->mmap_weight_bytes();
        telemetry_.active_weight_bytes = model_->active_weight_bytes();
        telemetry_.vision_enabled = (vision_encoder_ != nullptr && vision_encoder_->is_loaded());
        telemetry_.mtp_enabled =
            (mtp_drafter_ != nullptr && mtp_drafter_->is_loaded()) ||
            (qwen4_mtp_drafter_ != nullptr && qwen4_mtp_drafter_->is_loaded());
        telemetry_.ple_enabled = model_->config().has_ple && !effective_ple.empty();
        telemetry_.swapping_to_model.clear();
    }
    telemetry_.current_seq_len.store(0, std::memory_order_relaxed);
    telemetry_.gpu_expert_cache_hits.store(0, std::memory_order_relaxed);
    telemetry_.gpu_expert_cache_misses.store(0, std::memory_order_relaxed);

    warmup_gpu();

    std::ostringstream oss;
    oss << "Active model ready: '" << cfg_.model_id << "' (" << model_->config().architecture
        << ", " << format_bytes(model_->device_weight_bytes()) << " GPU) in "
        << static_cast<int>(swap_timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "server", oss.str());
}

void LocalOpenAIServer::warmup_gpu() {
    ScopedTimer timer("gpu_jit_warmup");
    log_msg(LogLevel::Info, "server", "Running GPU kernel warm-up (prefill + decode) to eliminate cold JIT...");
    state_->clear(ctx_.queue());
    if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
        qwen4_mtp_drafter_->clear(ctx_.queue());
    }
    const std::int32_t dummy_prefill[2] = {1, 2};
    model_->forward(dummy_prefill, 2, *state_);
    ctx_.sync();
    const std::int32_t dummy_decode = 3;
    model_->forward(&dummy_decode, 1, *state_);
    SamplingParams warm_sp{};
    warm_sp.temperature = 0.7f;
    Sampler warm_sampler(warm_sp);
    (void)model_->sample_logits(warm_sampler);
    if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
        std::vector<std::int32_t> wd;
        qwen4_mtp_drafter_->draft(*model_, 4, 1, wd);
        qwen4_mtp_drafter_->clear(ctx_.queue());
    }
    state_->clear(ctx_.queue());
    ctx_.sync();

    std::ostringstream oss;
    oss << "GPU warm-up complete in " << static_cast<int>(timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "server", oss.str());
}

void LocalOpenAIServer::run(std::atomic<bool>& stop_flag) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("WSAStartup failed.");
    }
#endif

    SocketHandle listen_sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == kInvalidSocket) {
        throw std::runtime_error("Failed to create TCP listen socket.");
    }

    int opt = 1;
    ::setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        close_socket(listen_sock);
        throw std::runtime_error("Invalid listen host IP: " + cfg_.host);
    }

    if (::bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(listen_sock);
        throw std::runtime_error("Failed to bind to " + cfg_.host + ":" + std::to_string(cfg_.port));
    }
    if (::listen(listen_sock, 16) != 0) {
        close_socket(listen_sock);
        throw std::runtime_error("listen() failed.");
    }

    {
        std::ostringstream oss;
        oss << "OpenAI-compatible server listening on http://" << cfg_.host << ":" << cfg_.port
            << " (model_id='" << cfg_.model_id << "', max_seq=" << cfg_.max_seq_len
            << ", prefix_cache=" << (cfg_.enable_prefix_cache ? "ON" : "OFF") << ")";
        log_msg(LogLevel::Info, "server", oss.str());
    }

    std::unique_ptr<TuiDashboard> tui;
    if (cfg_.enable_tui) {
        tui = std::make_unique<TuiDashboard>(telemetry_, tracker_, stop_flag);
        tui->start();
    }

    while (!stop_flag.load(std::memory_order_relaxed)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_sock, &rfds);
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 250000;  // 250ms poll for clean SIGINT shutdown

        const int ready = ::select(static_cast<int>(listen_sock) + 1, &rfds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;

        SocketHandle client = ::accept(listen_sock, nullptr, nullptr);
        if (client == kInvalidSocket) continue;

        int nodelay = 1;
        ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD sock_timeout_ms = 15000;
        ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&sock_timeout_ms), sizeof(sock_timeout_ms));
        ::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&sock_timeout_ms), sizeof(sock_timeout_ms));
#else
        timeval sock_tv{};
        sock_tv.tv_sec = 15;
        ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &sock_tv, sizeof(sock_tv));
        ::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &sock_tv, sizeof(sock_tv));
#endif

        HttpRequest req;
        if (!read_http_request(client, req)) {
            close_socket(client);
            continue;
        }

        bool sse_headers_sent = false;
        std::string active_comp_id;
        std::int64_t active_created = 0;

        try {
            if (req.method == "OPTIONS") {
                send_json_response(client, 200, "OK", "{}");
            } else if (req.method == "GET" && req.path == "/health") {
                const auto mem = tracker_.snapshot();
                const int st_i = telemetry_.state.load(std::memory_order_relaxed);
                const char* st_str = (st_i == static_cast<int>(ModelRunState::Error)) ? "error" : "ok";
                std::ostringstream body;
                body << std::fixed << std::setprecision(2)
                     << "{\"status\":" << json::escape_string(st_str)
                     << ",\"device\":" << json::escape_string(ctx_.info().name)
                     << ",\"model\":" << json::escape_string(cfg_.model_id)
                     << ",\"auto_swap\":" << (cfg_.auto_swap_models ? "true" : "false")
                     << ",\"model_swaps\":" << metrics_.model_swaps
                     << ",\"total_requests\":" << metrics_.total_requests
                     << ",\"aborted_requests\":" << metrics_.aborted_requests
                     << ",\"prefix_cache_hits\":" << metrics_.prefix_cache_hits
                     << ",\"last_ttft_ms\":" << metrics_.last_ttft_ms
                     << ",\"last_prefill_tps\":" << metrics_.last_prefill_tps
                     << ",\"last_decode_tps\":" << metrics_.last_decode_tps
                     << ",\"last_eff_bw_gbs\":" << metrics_.last_eff_bw_gbs
                     << ",\"usm_device_bytes\":" << mem.device_bytes
                     << ",\"usm_shared_bytes\":" << mem.shared_bytes
                     << ",\"last_error\":" << json::escape_string(metrics_.last_error)
                     << "}";
                send_json_response(client, 200, "OK", body.str());
            } else if (req.method == "GET" && req.path == "/v1/models") {
                const std::int64_t now_ts = unix_timestamp();
                std::vector<std::string> model_ids;
                model_ids.push_back(cfg_.model_id);
                if (cfg_.auto_swap_models) {
                    for (const auto& entry : scan_models_catalog()) {
                        if (to_lower_ascii(entry.id) != to_lower_ascii(cfg_.model_id)) {
                            model_ids.push_back(entry.id);
                        }
                    }
                }
                std::ostringstream body;
                body << "{\"object\":\"list\",\"data\":[";
                for (std::size_t i = 0; i < model_ids.size(); ++i) {
                    if (i > 0) body << ",";
                    body << "{\"id\":" << json::escape_string(model_ids[i])
                         << ",\"object\":\"model\",\"created\":" << now_ts
                         << ",\"owned_by\":\"ARChIE\"}";
                }
                body << "]}";
                send_json_response(client, 200, "OK", body.str());
            } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                ++metrics_.total_requests;
                telemetry_.total_requests.fetch_add(1, std::memory_order_relaxed);
                const auto t_req_start = std::chrono::steady_clock::now();
                const json::Value jreq = json::parse(req.body);

                const bool stream = jreq.find("stream") ? jreq.find("stream")->as_bool(false) : false;
                active_comp_id = "chatcmpl-iearc-" + std::to_string(metrics_.total_requests);
                active_created = unix_timestamp();

                // Automatic on-demand hot-swap when OpenCode / Pi requests a different model from models_dir!
                if (cfg_.auto_swap_models) {
                    if (const auto* mv = jreq.find("model"); mv && mv->is_string() && !mv->as_string().empty()) {
                        ModelCatalogEntry target;
                        if (resolve_model_request(mv->as_string(), target) &&
                            to_lower_ascii(target.path) != to_lower_ascii(current_model_path_)) {
                            log_msg(LogLevel::Info, "server",
                                    "Auto-swapping model '" + cfg_.model_id + "' -> '" + target.id + "'...");
                            {
                                std::lock_guard<std::mutex> lock(telemetry_.history_mu);
                                telemetry_.swapping_to_model = target.id;
                            }
                            telemetry_.state.store(static_cast<int>(ModelRunState::Loading), std::memory_order_relaxed);

                            // Send SSE headers BEFORE unloading/reloading and pulse `: keepalive\n\n` every 2.5s
                            // so OpenCode / Pi never hit headersTimeout or UND_ERR_BODY_TIMEOUT during reload!
                            std::atomic<bool> swap_done{false};
                            std::thread swap_keepalive;
                            if (stream) {
                                if (!send_sse_headers(client)) {
                                    telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);
                                    close_socket(client);
                                    continue;
                                }
                                sse_headers_sent = true;
                                swap_keepalive = std::thread([&]() {
                                    while (!swap_done.load(std::memory_order_acquire)) {
                                        for (int step = 0; step < 25 && !swap_done.load(std::memory_order_acquire); ++step) {
                                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                                        }
                                        if (swap_done.load(std::memory_order_acquire)) break;
                                        if (!send_all(client, ": keepalive\n\n")) break;
                                    }
                                });
                            }

                            try {
                                load_model(target.path, target.id);
                                ++metrics_.model_swaps;
                            } catch (...) {
                                swap_done.store(true, std::memory_order_release);
                                if (swap_keepalive.joinable()) swap_keepalive.join();
                                telemetry_.state.store(static_cast<int>(ModelRunState::Error), std::memory_order_relaxed);
                                throw;
                            }
                            swap_done.store(true, std::memory_order_release);
                            if (swap_keepalive.joinable()) swap_keepalive.join();
                        }
                    }
                }
                int max_tokens = cfg_.default_max_tokens;
                if (const auto* mt = jreq.find("max_tokens"); mt && mt->is_number())
                    max_tokens = static_cast<int>(mt->as_int());
                if (const auto* mct = jreq.find("max_completion_tokens"); mct && mct->is_number())
                    max_tokens = static_cast<int>(mct->as_int());

                SamplingParams sp{};
                sp.temperature = cfg_.default_temperature;
                sp.top_p = cfg_.default_top_p;
                sp.top_k = cfg_.default_top_k;
                sp.min_p = cfg_.default_min_p;
                sp.repetition_penalty = cfg_.default_repetition_penalty;
                sp.presence_penalty = cfg_.default_presence_penalty;
                if (const auto* v = jreq.find("temperature"); v && v->is_number())
                    sp.temperature = static_cast<float>(v->as_double());
                if (const auto* v = jreq.find("top_p"); v && v->is_number())
                    sp.top_p = static_cast<float>(v->as_double());
                if (const auto* v = jreq.find("top_k"); v && v->is_number())
                    sp.top_k = static_cast<int>(v->as_int());
                if (const auto* v = jreq.find("min_p"); v && v->is_number())
                    sp.min_p = static_cast<float>(v->as_double());
                if (const auto* v = jreq.find("repetition_penalty"); v && v->is_number())
                    sp.repetition_penalty = static_cast<float>(v->as_double());
                if (const auto* v = jreq.find("presence_penalty"); v && v->is_number())
                    sp.presence_penalty = static_cast<float>(v->as_double());
                if (const auto* v = jreq.find("seed"); v && v->is_number())
                    sp.seed = static_cast<std::uint64_t>(v->as_int());
                else
                    sp.seed = static_cast<std::uint64_t>(unix_timestamp()) ^ metrics_.total_requests;

                std::vector<std::string> stop_seqs;
                if (const auto* sv = jreq.find("stop")) {
                    if (sv->is_string()) stop_seqs.push_back(sv->as_string());
                    else if (sv->is_array()) {
                        for (const auto& it : sv->as_array()) {
                            if (it.is_string()) stop_seqs.push_back(it.as_string());
                        }
                    }
                }

                const RenderedChatPrompt rendered = render_qwen35_chat_prompt(
                    jreq, cfg_.default_enable_thinking, model_->config().is_qwen4(),
                    cfg_.default_system_prompt, model_->config().is_gemma4(),
                    model_->config().is_qwen3_moe(), cfg_.default_reasoning_effort,
                    model_->config().is_gpt_oss(), model_->config().is_deepseek2(),
                    model_->config().is_nemotron_h());
                std::vector<std::int32_t> prompt_tokens =
                    tokenizer_->encode(rendered.full_prompt, /*parse_special=*/true);

                // Optional Multimodal Vision expansion: encode OpenAI image_url items and expand <|image_pad|>
                bool has_vision = false;
                std::vector<float> custom_embds;
                std::vector<std::uint8_t> custom_mask;
                std::vector<std::int32_t> mrope_pos;
                std::int64_t mrope_delta = 0;
                if (!rendered.image_urls.empty()) {
                    if (vision_encoder_ == nullptr || !vision_encoder_->is_loaded()) {
                        if (!sse_headers_sent) {
                            send_json_response(client, 400, "Bad Request",
                                               "{\"error\":{\"message\":\"Image received but active model has no Vision projector\"}}");
                        }
                        close_socket(client);
                        continue;
                    }
                    std::vector<vision::VisionEncoding> encs;
                    encs.reserve(rendered.image_urls.size());
                    for (const auto& u : rendered.image_urls) {
                        encs.push_back(vision_encoder_->encode_data_url(u));
                    }
                    const std::int32_t img_pad_id = tokenizer_->encode("<|image_pad|>", true).front();
                    const std::size_t H = model_->config().hidden_size;
                    const std::size_t sm = vision_encoder_->config().spatial_merge_size;
                    std::vector<std::int32_t> expanded;
                    std::size_t img_idx = 0;
                    std::int32_t cur_pos = 0;
                    for (std::int32_t tid : prompt_tokens) {
                        if (tid == img_pad_id && img_idx < encs.size()) {
                            const auto& e = encs[img_idx++];
                            const std::size_t mh = e.grid_h / sm;
                            const std::size_t mw = e.grid_w / sm;
                            for (std::size_t k = 0; k < e.n_tokens; ++k) {
                                const std::size_t r = k / mw;
                                const std::size_t c = k % mw;
                                expanded.push_back(img_pad_id);
                                custom_mask.push_back(1);
                                mrope_pos.push_back(cur_pos);
                                mrope_pos.push_back(cur_pos + static_cast<std::int32_t>(r));
                                mrope_pos.push_back(cur_pos + static_cast<std::int32_t>(c));
                                custom_embds.insert(
                                    custom_embds.end(),
                                    e.embeddings.begin() + k * H,
                                    e.embeddings.begin() + (k + 1) * H);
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
                    has_vision = true;
                }

                if (prompt_tokens.empty() || prompt_tokens.size() >= cfg_.max_seq_len) {
                    if (!sse_headers_sent) {
                        send_json_response(client, 400, "Bad Request",
                                           "{\"error\":{\"message\":\"Prompt empty or exceeds max_seq_len\"}}");
                    }
                    close_socket(client);
                    continue;
                }

                const std::string& comp_id = active_comp_id;
                const std::int64_t created = active_created;

                // Send SSE headers immediately BEFORE prefill/prefix-cache so HTTP clients never hit headersTimeout!
                if (stream && !sse_headers_sent) {
                    if (!send_sse_headers(client)) {
                        close_socket(client);
                        continue;
                    }
                    sse_headers_sent = true;
                }

                // Periodic W3C SSE keepalive comment (`: keepalive\n\n`) every 3s prevents Node.js/undici
                // UND_ERR_BODY_TIMEOUT during long prefills or large <tool_call> file writes, AND detects dead sockets!
                auto last_sse_send = std::chrono::steady_clock::now();
                bool aborted = false;
                auto send_sse_bytes = [&](std::string_view payload) -> bool {
                    if (!send_all(client, payload)) {
                        aborted = true;
                        return false;
                    }
                    last_sse_send = std::chrono::steady_clock::now();
                    return true;
                };
                auto keepalive_and_check = [&]() -> bool {
                    if (stop_flag.load(std::memory_order_relaxed) || is_client_disconnected(client)) {
                        aborted = true;
                        return false;
                    }
                    if (stream) {
                        const auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sse_send).count() >= 3000) {
                            if (!send_sse_bytes(": keepalive\n\n")) {
                                return false;
                            }
                        }
                    }
                    return true;
                };

                // Prefix State Cache lookup / save (skip full-prompt restore if images exist, system prefix still hits!)
                telemetry_.state.store(static_cast<int>(ModelRunState::Reading), std::memory_order_relaxed);
                telemetry_.active_prompt_tokens.store(prompt_tokens.size(), std::memory_order_relaxed);
                telemetry_.active_gen_tokens.store(0, std::memory_order_relaxed);
                telemetry_.active_max_tokens.store(static_cast<std::size_t>(std::max(1, max_tokens)), std::memory_order_relaxed);

                state_->clear(ctx_.queue());
                if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
                    qwen4_mtp_drafter_->clear(ctx_.queue());
                }
                std::size_t cached_prefix = 0;
                if (cfg_.enable_prefix_cache) {
                    cached_prefix = prefix_cache_->try_restore(ctx_.queue(), prompt_tokens, *state_);
                    if (cached_prefix > 0) {
                        if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
                            (void)qwen4_mtp_drafter_->try_restore_prefix(ctx_.queue(), prompt_tokens, cached_prefix);
                        }
                        ++metrics_.prefix_cache_hits;
                        telemetry_.prefix_cache_hits.fetch_add(1, std::memory_order_relaxed);
                        telemetry_.prefix_tokens_saved.fetch_add(cached_prefix, std::memory_order_relaxed);
                    } else if (!rendered.system_prefix.empty() && !has_vision) {
                        // Cold miss: prefill system+tools prefix first and snapshot into Host RAM slot (0 B VRAM!)
                        // so even starting a brand-new chat session always gets instant system-prompt reuse!
                        std::vector<std::int32_t> sys_toks =
                            tokenizer_->encode(rendered.system_prefix, /*parse_special=*/true);
                        if (!sys_toks.empty() && sys_toks.size() < prompt_tokens.size()) {
                            bool matches = true;
                            for (std::size_t i = 0; i < sys_toks.size(); ++i) {
                                if (sys_toks[i] != prompt_tokens[i]) {
                                    matches = false;
                                    break;
                                }
                            }
                            if (matches) {
                                const float* sys_ok = model_->forward(
                                    sys_toks.data(), sys_toks.size(), *state_, keepalive_and_check, /*compute_logits=*/false);
                                if (sys_ok != nullptr) {
                                    prefix_cache_->save_system(ctx_.queue(), sys_toks, *state_);
                                    if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
                                        qwen4_mtp_drafter_->save_system_prefix(ctx_.queue(), sys_toks);
                                    }
                                    cached_prefix = sys_toks.size();
                                } else {
                                    aborted = true;
                                }
                            }
                        }
                    }
                }

                telemetry_.active_reused_tokens.store(cached_prefix, std::memory_order_relaxed);
                telemetry_.push_request_start(prompt_tokens.size(), cached_prefix);

                if (aborted) {
                    ++metrics_.aborted_requests;
                    telemetry_.aborted_requests.fetch_add(1, std::memory_order_relaxed);
                    const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req_start).count();
                    telemetry_.update_active_request("Aborted", 0, 0.0, 0.0, 0.0, dur_s);
                    telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);
                    log_msg(LogLevel::Info, "server", "POST /v1/chat/completions [ABORTED during prefix prefill]");
                    close_socket(client);
                    continue;
                }

                // Prefill remaining tokens (with Full Conversation Prefix Cache snapshot before trailing assistant tag!)
                const auto t_prefill_start = std::chrono::steady_clock::now();
                const std::size_t rem_tokens = prompt_tokens.size() - cached_prefix;
                const float* logits = nullptr;

                std::size_t conv_prefix_len = 0;
                if (cfg_.enable_prefix_cache && !has_vision && !rendered.conversation_prefix.empty()) {
                    const std::vector<std::int32_t> conv_toks =
                        tokenizer_->encode(rendered.conversation_prefix, /*parse_special=*/true);
                    if (conv_toks.size() > cached_prefix && conv_toks.size() < prompt_tokens.size()) {
                        bool matches = true;
                        for (std::size_t i = 0; i < conv_toks.size(); ++i) {
                            if (conv_toks[i] != prompt_tokens[i]) {
                                matches = false;
                                break;
                            }
                        }
                        if (matches) conv_prefix_len = conv_toks.size();
                    }
                }

                if (has_vision) {
                    logits = model_->forward_multimodal(
                        prompt_tokens.data() + cached_prefix,
                        custom_embds.data() + cached_prefix * model_->config().hidden_size,
                        custom_mask.data() + cached_prefix,
                        rem_tokens, *state_,
                        mrope_pos.data() + cached_prefix * 3,
                        keepalive_and_check);
                } else if (conv_prefix_len > cached_prefix) {
                    // Stage 1: Prefill up to end of conversation history (before `<|im_start|>assistant\n`)
                    const float* ok_conv = model_->forward(
                        prompt_tokens.data() + cached_prefix, conv_prefix_len - cached_prefix,
                        *state_, keepalive_and_check, /*compute_logits=*/false);
                    if (ok_conv != nullptr && !aborted) {
                        // Snapshot full conversation prefix into Primary VRAM slot (~2-4 ms D2D!) so next
                        // OpenCode/Pi tool-use turn skips 95-99% of prefill!
                        std::vector<std::int32_t> conv_slice(
                            prompt_tokens.begin(), prompt_tokens.begin() + static_cast<std::ptrdiff_t>(conv_prefix_len));
                        prefix_cache_->save(ctx_.queue(), conv_slice, *state_);
                        if (qwen4_mtp_drafter_ && qwen4_mtp_drafter_->is_loaded()) {
                            qwen4_mtp_drafter_->save_prefix(ctx_.queue(), conv_slice);
                        }
                        // Stage 2: Prefill only the 3-6 trailing generation tokens to compute logits
                        logits = model_->forward(
                            prompt_tokens.data() + conv_prefix_len, prompt_tokens.size() - conv_prefix_len,
                            *state_, keepalive_and_check, /*compute_logits=*/true);
                    }
                } else {
                    logits = model_->forward(
                        prompt_tokens.data() + cached_prefix, rem_tokens, *state_, keepalive_and_check);
                }
                if (logits == nullptr || aborted) {
                    ++metrics_.aborted_requests;
                    telemetry_.aborted_requests.fetch_add(1, std::memory_order_relaxed);
                    const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req_start).count();
                    telemetry_.update_active_request("Aborted", 0, 0.0, 0.0, 0.0, dur_s);
                    telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);
                    log_msg(LogLevel::Info, "server", "POST /v1/chat/completions [ABORTED during prefill]");
                    close_socket(client);
                    continue;
                }
                if (has_vision) {
                    state_->set_mrope_pos_delta(mrope_delta);
                }
                Sampler sampler(sp);
                std::int32_t next_tok = model_->sample_logits(sampler, &prompt_tokens);
                const auto t_prefill_end = std::chrono::steady_clock::now();
                const double ttft_ms =
                    std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
                const double prefill_tps_now = (ttft_ms > 0.0) ? (static_cast<double>(rem_tokens) * 1000.0 / ttft_ms) : 0.0;
                telemetry_.last_ttft_ms.store(ttft_ms, std::memory_order_relaxed);
                telemetry_.last_prefill_tps.store(prefill_tps_now, std::memory_order_relaxed);
                telemetry_.current_seq_len.store(state_->seq_len(), std::memory_order_relaxed);
                telemetry_.gpu_expert_cache_hits.store(model_->gpu_expert_cache_hits(), std::memory_order_relaxed);
                telemetry_.gpu_expert_cache_misses.store(model_->gpu_expert_cache_misses(), std::memory_order_relaxed);
                telemetry_.state.store(static_cast<int>(ModelRunState::Generating), std::memory_order_relaxed);

                // Prepare incremental parser + streaming/accumulation buffers
                QwenStreamParser parser(
                    rendered.starts_in_thinking,
                    model_->config().is_gemma4(),
                    model_->config().is_gpt_oss(),
                    model_->config().is_gpt_oss() && !rendered.thinking_enabled);
                std::vector<StreamEvent> events;
                std::string full_content;
                std::string full_reasoning;
                std::vector<ParsedToolCall> all_tool_calls;
                std::string raw_generated;
                int streamed_tool_idx = 0;
                bool hit_stop = false;

                if (stream) {
                    const std::string role_chunk = build_sse_chunk(
                        comp_id, created, cfg_.model_id, "{\"role\":\"assistant\",\"content\":\"\"}", "null");
                    if (!send_sse_bytes(role_chunk)) {
                        aborted = true;
                    }
                }

                auto emit_events = [&](const std::vector<StreamEvent>& evs) -> bool {
                    for (const auto& ev : evs) {
                        if (ev.kind == StreamEventKind::ContentDelta) {
                            full_content.append(ev.text);
                            if (stream) {
                                const std::string delta = "{\"content\":" + json::escape_string(ev.text) + "}";
                                if (!send_sse_bytes(build_sse_chunk(comp_id, created, cfg_.model_id, delta, "null"))) {
                                    return false;
                                }
                            }
                        } else if (ev.kind == StreamEventKind::ReasoningDelta) {
                            full_reasoning.append(ev.text);
                            if (stream) {
                                const std::string delta =
                                    "{\"reasoning_content\":" + json::escape_string(ev.text) + "}";
                                if (!send_sse_bytes(build_sse_chunk(comp_id, created, cfg_.model_id, delta, "null"))) {
                                    return false;
                                }
                            }
                        } else if (ev.kind == StreamEventKind::ToolCall) {
                            all_tool_calls.push_back(ev.tool_call);
                            if (stream) {
                                std::ostringstream d;
                                d << "{\"tool_calls\":[{\"index\":" << streamed_tool_idx++
                                  << ",\"id\":" << json::escape_string(ev.tool_call.id)
                                  << ",\"type\":\"function\",\"function\":{"
                                  << "\"name\":" << json::escape_string(ev.tool_call.name)
                                  << ",\"arguments\":" << json::escape_string(ev.tool_call.arguments_json)
                                  << "}}]}";
                                if (!send_sse_bytes(build_sse_chunk(comp_id, created, cfg_.model_id, d.str(), "null"))) {
                                    return false;
                                }
                            }
                        }
                    }
                    return true;
                };

                // Decode loop (with optional lossless N-Gram speculative decoding for greedy/low-temp)
                const auto t_decode_start = std::chrono::steady_clock::now();
                std::size_t n_gen = 0;
                std::vector<std::int32_t> recent = prompt_tokens;

                const bool use_spec = cfg_.enable_speculative && spec_ckpt_ != nullptr;
                const bool use_mtp = use_spec && mtp_drafter_ != nullptr &&
                                     mtp_drafter_->is_loaded() && model_->config().is_gemma4();
                const bool use_q4_mtp = use_spec && !has_vision && qwen4_mtp_drafter_ != nullptr &&
                                        qwen4_mtp_drafter_->is_loaded() && model_->config().is_qwen4() &&
                                        (qwen4_mtp_drafter_->seq_len() == state_->seq_len());
                NGramDrafter drafter(/*max_draft=*/4, /*min_ngram=*/2, /*max_ngram=*/4);
                SpeculativeStats spec_stats{};
                std::vector<std::int32_t> draft_toks;
                std::vector<std::int32_t> verify_batch;
                std::size_t last_hidden_row = 0;

                // Thinking budget enforcement for `reasoning_effort` (low=512, medium=2048, high=unlimited)
                const int think_budget = rendered.thinking_budget_tokens;
                int thinking_tokens_used = 0;
                bool forced_think_close = false;
                bool need_force_close_think = false;
                std::vector<std::int32_t> close_think_tokens;
                if (think_budget > 0) {
                    const char* close_str = model_->config().is_gpt_oss()
                        ? "<|end|><|start|>assistant<|channel|>final<|message|>"
                        : (model_->config().is_gemma4() ? "\n<channel|>\n" : "\n</think>\n");
                    close_think_tokens = tokenizer_->encode(close_str, /*parse_special=*/true);
                }

                auto emit_single_token = [&](std::int32_t tok) -> bool {
                    if (tokenizer_->is_eos(tok)) return false;
                    ++n_gen;
                    recent.push_back(tok);

                    // Zero-overhead atomic live telemetry update for Strata TUI
                    telemetry_.active_gen_tokens.store(n_gen, std::memory_order_relaxed);
                    telemetry_.current_seq_len.store(state_->seq_len(), std::memory_order_relaxed);
                telemetry_.gpu_expert_cache_hits.store(model_->gpu_expert_cache_hits(), std::memory_order_relaxed);
                telemetry_.gpu_expert_cache_misses.store(model_->gpu_expert_cache_misses(), std::memory_order_relaxed);
                    if (n_gen > 1) {
                        const auto now_t = std::chrono::steady_clock::now();
                        const double el_ms = std::chrono::duration<double, std::milli>(now_t - t_decode_start).count();
                        if (el_ms > 5.0) {
                            const double cur_tps = static_cast<double>(n_gen - 1) * 1000.0 / el_ms;
                            const double cur_bw = (static_cast<double>(model_->active_weight_bytes()) / 1e9) * cur_tps;
                            telemetry_.live_decode_tps.store(cur_tps, std::memory_order_relaxed);
                            telemetry_.live_bw_gbs.store(cur_bw, std::memory_order_relaxed);
                            if ((n_gen & 3u) == 0u) {
                                const double dur_s = std::chrono::duration<double>(now_t - t_req_start).count();
                                telemetry_.update_active_request("Gen...", n_gen, ttft_ms, cur_tps, cur_bw, dur_s);
                            }
                        }
                    }

                    const std::string piece = tokenizer_->decode_token(tok, /*skip_special=*/false);
                    raw_generated.append(piece);

                    events.clear();
                    parser.feed(piece, events);
                    if (!emit_events(events)) {
                        aborted = true;
                        return false;
                    }
                    if (!forced_think_close && think_budget > 0 && parser.is_in_thinking()) {
                        ++thinking_tokens_used;
                        if (thinking_tokens_used >= think_budget) {
                            need_force_close_think = true;
                        }
                    }
                    if (!stop_seqs.empty() && check_stop_sequences(raw_generated, stop_seqs)) {
                        hit_stop = true;
                        return false;
                    }
                    return true;
                };

                // Emit first token from prefill
                bool keep_going = (max_tokens > 0) && emit_single_token(next_tok);

                while (keep_going && static_cast<int>(n_gen) < max_tokens &&
                       !aborted && !stop_flag.load(std::memory_order_relaxed)) {
                    if (!keepalive_and_check()) {
                        break;
                    }
                    if (state_->seq_len() >= cfg_.max_seq_len) break;

                    // Cleanly close </think> / <channel|> when thinking budget is reached,
                    // feeding [next_tok, close_think_tokens...] into KV cache in one step!
                    if (need_force_close_think && !forced_think_close && !close_think_tokens.empty()) {
                        forced_think_close = true;
                        need_force_close_think = false;
                        if (state_->seq_len() + 1 + close_think_tokens.size() < cfg_.max_seq_len) {
                            std::vector<std::int32_t> inject;
                            inject.reserve(1 + close_think_tokens.size());
                            inject.push_back(next_tok);
                            for (std::int32_t ct : close_think_tokens) {
                                inject.push_back(ct);
                                if (!emit_single_token(ct)) {
                                    keep_going = false;
                                    break;
                                }
                            }
                            if (!keep_going) break;
                            logits = model_->forward(inject.data(), inject.size(), *state_);
                            last_hidden_row = 0;
                            next_tok = model_->sample_logits(sampler, &recent);
                            keep_going = emit_single_token(next_tok);
                            continue;
                        }
                    }

                    if (use_spec && !need_force_close_think) {
                        const std::size_t remaining_budget = std::min<std::size_t>(
                            static_cast<std::size_t>(max_tokens) - n_gen - 1,
                            (cfg_.max_seq_len > state_->seq_len() + 1)
                                ? (cfg_.max_seq_len - state_->seq_len() - 1)
                                : 0);
                        if (use_mtp) {
                            const std::size_t k_draft = std::min(cfg_.mtp_max_draft, remaining_budget);
                            mtp_drafter_->draft(
                                *model_, *state_, next_tok, model_->last_hidden_device(last_hidden_row),
                                k_draft, draft_toks, tokenizer_->eos_token_id(), tokenizer_->eot_token_id());
                        } else if (use_q4_mtp && qwen4_mtp_drafter_->seq_len() == state_->seq_len()) {
                            const std::size_t k_draft = std::min(cfg_.mtp_max_draft, remaining_budget);
                            qwen4_mtp_drafter_->draft(
                                *model_, next_tok, k_draft, draft_toks,
                                tokenizer_->eos_token_id(), tokenizer_->eot_token_id());
                        } else {
                            drafter.draft(recent, draft_toks);
                        }
                        const std::size_t max_allowed = std::min(draft_toks.size(), remaining_budget);
                        if (max_allowed > 0) {
                            draft_toks.resize(max_allowed);
                            verify_batch.clear();
                            verify_batch.push_back(next_tok);
                            verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());

                            const std::size_t start_seq = state_->seq_len();
                            (void)model_->forward_verify(
                                verify_batch.data(), verify_batch.size(), *state_, spec_ckpt_.get());

                            ++spec_stats.verify_steps;
                            spec_stats.drafted_tokens += max_allowed;

                            std::size_t n_acc = 0;
                            std::int32_t bonus_tok = -1;
                            for (std::size_t i = 0; i < max_allowed; ++i) {
                                const std::int32_t target = model_->sample_logits(sampler, &recent, i);
                                if (target == draft_toks[i]) {
                                    ++n_acc;
                                    ++spec_stats.accepted_tokens;
                                    if (!emit_single_token(target)) {
                                        keep_going = false;
                                        break;
                                    }
                                } else {
                                    bonus_tok = target;
                                    break;
                                }
                            }

                            if (keep_going) {
                                if (n_acc == max_allowed) {
                                    bonus_tok = model_->sample_logits(sampler, &recent, max_allowed);
                                } else {
                                    spec_ckpt_->restore_step(
                                        ctx_.queue(), n_acc, *state_, start_seq + n_acc + 1);
                                    ctx_.sync();
                                }
                                if (use_q4_mtp && qwen4_mtp_drafter_->seq_len() == start_seq) {
                                    qwen4_mtp_drafter_->on_verify_accept(
                                        *model_, draft_toks.data(), n_acc, start_seq, model_->qwen4_res_hc_device());
                                }
                                last_hidden_row = n_acc;
                                next_tok = bonus_tok;
                                if (static_cast<int>(n_gen) < max_tokens) {
                                    keep_going = emit_single_token(next_tok);
                                }
                            }
                            continue;
                        }
                        ++spec_stats.fallback_m1_steps;
                    }

                    logits = model_->forward(&next_tok, 1, *state_);
                    last_hidden_row = 0;
                    next_tok = model_->sample_logits(sampler, &recent);
                    keep_going = emit_single_token(next_tok);
                }

                const auto t_decode_end = std::chrono::steady_clock::now();
                const double decode_ms =
                    std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

                if (!aborted) {
                    events.clear();
                    parser.finish(events);
                    aborted = !emit_events(events);
                }

                // Metrics
                const std::size_t decode_steps = (n_gen > 1) ? (n_gen - 1) : 0;
                const double prefill_tps = (ttft_ms > 0.0) ? (static_cast<double>(rem_tokens) * 1000.0 / ttft_ms) : 0.0;
                const double decode_tps = (decode_ms > 0.0 && decode_steps > 0)
                    ? (static_cast<double>(decode_steps) * 1000.0 / decode_ms)
                    : 0.0;
                const double eff_bw = (static_cast<double>(model_->active_weight_bytes()) / 1e9) * decode_tps;

                metrics_.last_ttft_ms = ttft_ms;
                metrics_.last_prefill_tps = prefill_tps;
                metrics_.last_decode_tps = decode_tps;
                metrics_.last_eff_bw_gbs = eff_bw;
                metrics_.last_error.clear();
                if (aborted) {
                    ++metrics_.aborted_requests;
                    telemetry_.aborted_requests.fetch_add(1, std::memory_order_relaxed);
                }

                const double total_dur_s = std::chrono::duration<double>(t_decode_end - t_req_start).count();
                telemetry_.last_ttft_ms.store(ttft_ms, std::memory_order_relaxed);
                telemetry_.last_prefill_tps.store(prefill_tps, std::memory_order_relaxed);
                telemetry_.last_decode_tps.store(decode_tps, std::memory_order_relaxed);
                telemetry_.last_eff_bw_gbs.store(eff_bw, std::memory_order_relaxed);
                telemetry_.current_seq_len.store(state_->seq_len(), std::memory_order_relaxed);
                telemetry_.gpu_expert_cache_hits.store(model_->gpu_expert_cache_hits(), std::memory_order_relaxed);
                telemetry_.gpu_expert_cache_misses.store(model_->gpu_expert_cache_misses(), std::memory_order_relaxed);
                if (spec_stats.drafted_tokens > 0) {
                    telemetry_.spec_drafted_total.fetch_add(spec_stats.drafted_tokens, std::memory_order_relaxed);
                    telemetry_.spec_accepted_total.fetch_add(spec_stats.accepted_tokens, std::memory_order_relaxed);
                }
                telemetry_.update_active_request(
                    aborted ? "Aborted" : "Done", n_gen, ttft_ms, decode_tps, eff_bw, total_dur_s);
                telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);

                const bool hit_len_limit =
                    !hit_stop && (static_cast<int>(n_gen) >= max_tokens || state_->seq_len() >= cfg_.max_seq_len);
                const std::string finish_reason = !all_tool_calls.empty()
                    ? "tool_calls"
                    : (hit_len_limit ? "length" : "stop");

                std::ostringstream usage_ss;
                usage_ss << "{\"prompt_tokens\":" << prompt_tokens.size()
                         << ",\"completion_tokens\":" << n_gen
                         << ",\"total_tokens\":" << (prompt_tokens.size() + n_gen)
                         << ",\"cached_prompt_tokens\":" << cached_prefix << "}";

                if (stream) {
                    if (!aborted) {
                        send_all(client, build_sse_chunk(
                            comp_id, created, cfg_.model_id, "{}",
                            json::escape_string(finish_reason), usage_ss.str()));
                        send_all(client, "data: [DONE]\n\n");
                    }
                } else if (!aborted) {
                    std::ostringstream body;
                    body << std::fixed << std::setprecision(2)
                         << "{\"id\":" << json::escape_string(comp_id)
                         << ",\"object\":\"chat.completion\""
                         << ",\"created\":" << created
                         << ",\"model\":" << json::escape_string(cfg_.model_id)
                         << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\""
                         << ",\"content\":"
                         << (full_content.empty() && !all_tool_calls.empty()
                                 ? "null"
                                 : json::escape_string(full_content));
                    if (!full_reasoning.empty()) {
                        body << ",\"reasoning_content\":" << json::escape_string(full_reasoning);
                    }
                    if (!all_tool_calls.empty()) {
                        body << ",\"tool_calls\":[";
                        for (std::size_t i = 0; i < all_tool_calls.size(); ++i) {
                            if (i > 0) body << ",";
                            body << "{\"id\":" << json::escape_string(all_tool_calls[i].id)
                                 << ",\"type\":\"function\",\"function\":{"
                                 << "\"name\":" << json::escape_string(all_tool_calls[i].name)
                                 << ",\"arguments\":" << json::escape_string(all_tool_calls[i].arguments_json)
                                 << "}}";
                        }
                        body << "]";
                    }
                    body << "},\"finish_reason\":" << json::escape_string(finish_reason) << "}]"
                         << ",\"usage\":" << usage_ss.str()
                         << ",\"timings\":{\"ttft_ms\":" << ttft_ms
                         << ",\"prefill_tps\":" << prefill_tps
                         << ",\"decode_tps\":" << decode_tps
                         << ",\"eff_bw_gbs\":" << eff_bw << "}}";
                    send_json_response(client, 200, "OK", body.str());
                }

                std::ostringstream log_ss;
                log_ss << std::fixed << std::setprecision(2)
                       << "POST /v1/chat/completions stream=" << (stream ? "true" : "false")
                       << " effort=" << rendered.resolved_effort
                       << (forced_think_close ? "(capped)" : "")
                       << " prompt=" << prompt_tokens.size() << " (cached=" << cached_prefix << ")"
                       << " gen=" << n_gen << " tools=" << all_tool_calls.size()
                       << " ttft=" << ttft_ms << "ms decode=" << decode_tps << " tok/s ("
                       << eff_bw << " GB/s)" << (aborted ? " [ABORTED]" : "");
                log_msg(LogLevel::Info, "server", log_ss.str());
            } else {
                send_json_response(client, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}");
            }
        } catch (const std::exception& e) {
            metrics_.last_error = e.what();
            telemetry_.state.store(static_cast<int>(ModelRunState::Error), std::memory_order_relaxed);
            telemetry_.update_active_request("Error", 0, 0.0, 0.0, 0.0, 0.0);
            if (sse_headers_sent) {
                const std::string notice = std::string("\n\n[ARChIE Server Error: ") + e.what() + "]";
                const std::string delta = "{\"content\":" + json::escape_string(notice) + "}";
                send_all(client, build_sse_chunk(
                    active_comp_id.empty() ? "chatcmpl-iearc-err" : active_comp_id,
                    active_created ? active_created : unix_timestamp(),
                    cfg_.model_id, delta, "\"stop\""));
                send_all(client, "data: [DONE]\n\n");
            } else {
                const std::string err = "{\"error\":{\"message\":" + json::escape_string(e.what()) + "}}";
                send_json_response(client, 500, "Internal Server Error", err);
            }
            log_msg(LogLevel::Error, "server", e.what());
        }

        close_socket(client);
    }

    if (tui) {
        tui->stop();
    }
    close_socket(listen_sock);
#ifdef _WIN32
    WSACleanup();
#endif
    log_msg(LogLevel::Info, "server", "Server shut down cleanly.");
}

}  // namespace iearc::server
