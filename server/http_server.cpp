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
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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

}  // namespace

LocalOpenAIServer::LocalOpenAIServer(
    DeviceContext& ctx,
    Qwen35Model& model,
    const BpeTokenizer& tokenizer,
    MemoryTracker& tracker,
    const ServerConfig& cfg,
    vision::QwenVisionEncoder* vision_encoder)
    : ctx_(ctx),
      model_(model),
      tokenizer_(tokenizer),
      tracker_(tracker),
      cfg_(cfg),
      vision_encoder_(vision_encoder),
      state_(ctx, model.config().to_state_config(cfg.max_seq_len), &tracker),
      prefix_cache_(ctx, model.config().to_state_config(cfg.max_seq_len), &tracker) {
    if (cfg_.enable_speculative) {
        spec_ckpt_ = std::make_unique<SpecCheckpointBuffer>(
            ctx, model.config().to_state_config(cfg.max_seq_len), 4, &tracker);
    }

    // Populate static telemetry metadata for Live TUI & /health
    telemetry_.host = cfg_.host;
    telemetry_.port = cfg_.port;
    telemetry_.model_id = cfg_.model_id;
    telemetry_.model_name = model_.config().model_name;
    telemetry_.architecture = model_.config().architecture;
    telemetry_.device_name = ctx_.info().name;
    telemetry_.driver_version = ctx_.info().driver_version;
    telemetry_.compute_units = ctx_.info().max_compute_units;
    telemetry_.global_mem_bytes = ctx_.info().global_mem_size;
    telemetry_.n_layers = model_.config().n_layers;
    telemetry_.hidden_size = model_.config().hidden_size;
    telemetry_.expert_count = model_.config().expert_count;
    telemetry_.expert_used_count = model_.config().expert_used_count;
    telemetry_.mmap_moe_layers = model_.mmap_moe_layers();
    telemetry_.max_seq_len = cfg_.max_seq_len;
    telemetry_.default_max_tokens = cfg_.default_max_tokens;
    telemetry_.total_weight_bytes = model_.weight_bytes();
    telemetry_.device_weight_bytes = model_.device_weight_bytes();
    telemetry_.mmap_weight_bytes = model_.mmap_weight_bytes();
    telemetry_.active_weight_bytes = model_.active_weight_bytes();
    telemetry_.prefix_cache_enabled = cfg_.enable_prefix_cache;
    telemetry_.speculative_enabled = cfg_.enable_speculative;
    telemetry_.vision_enabled = (vision_encoder_ != nullptr && vision_encoder_->is_loaded());
    telemetry_.ple_enabled = model_.config().has_ple;
    telemetry_.thinking_enabled = cfg_.default_enable_thinking;

    warmup_gpu();
}

void LocalOpenAIServer::warmup_gpu() {
    ScopedTimer timer("gpu_jit_warmup");
    log_msg(LogLevel::Info, "server", "Running GPU kernel warm-up (prefill + decode) to eliminate cold JIT...");
    state_.clear(ctx_.queue());
    const std::int32_t dummy_prefill[2] = {1, 2};
    model_.forward(dummy_prefill, 2, state_);
    const std::int32_t dummy_decode = 3;
    model_.forward(&dummy_decode, 1, state_);
    state_.clear(ctx_.queue());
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

        try {
            if (req.method == "OPTIONS") {
                send_json_response(client, 200, "OK", "{}");
            } else if (req.method == "GET" && req.path == "/health") {
                const auto mem = tracker_.snapshot();
                std::ostringstream body;
                body << std::fixed << std::setprecision(2)
                     << "{\"status\":\"ok\""
                     << ",\"device\":" << json::escape_string(ctx_.info().name)
                     << ",\"model\":" << json::escape_string(cfg_.model_id)
                     << ",\"total_requests\":" << metrics_.total_requests
                     << ",\"aborted_requests\":" << metrics_.aborted_requests
                     << ",\"prefix_cache_hits\":" << metrics_.prefix_cache_hits
                     << ",\"last_ttft_ms\":" << metrics_.last_ttft_ms
                     << ",\"last_prefill_tps\":" << metrics_.last_prefill_tps
                     << ",\"last_decode_tps\":" << metrics_.last_decode_tps
                     << ",\"last_eff_bw_gbs\":" << metrics_.last_eff_bw_gbs
                     << ",\"usm_device_bytes\":" << mem.device_bytes
                     << ",\"usm_shared_bytes\":" << mem.shared_bytes
                     << "}";
                send_json_response(client, 200, "OK", body.str());
            } else if (req.method == "GET" && req.path == "/v1/models") {
                std::ostringstream body;
                body << "{\"object\":\"list\",\"data\":[{"
                     << "\"id\":" << json::escape_string(cfg_.model_id)
                     << ",\"object\":\"model\",\"created\":" << unix_timestamp()
                     << ",\"owned_by\":\"InferenceEngineARC\"}]}";
                send_json_response(client, 200, "OK", body.str());
            } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                ++metrics_.total_requests;
                telemetry_.total_requests.store(metrics_.total_requests, std::memory_order_relaxed);
                const auto t_req_start = std::chrono::steady_clock::now();
                const json::Value jreq = json::parse(req.body);

                const bool stream = jreq.find("stream") ? jreq.find("stream")->as_bool(false) : false;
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
                    jreq, cfg_.default_enable_thinking, model_.config().is_qwen4(),
                    cfg_.default_system_prompt, model_.config().is_gemma4());
                std::vector<std::int32_t> prompt_tokens =
                    tokenizer_.encode(rendered.full_prompt, /*parse_special=*/true);

                // Optional Multimodal Vision expansion: encode OpenAI image_url items and expand <|image_pad|>
                bool has_vision = false;
                std::vector<float> custom_embds;
                std::vector<std::uint8_t> custom_mask;
                std::vector<std::int32_t> mrope_pos;
                std::int64_t mrope_delta = 0;
                if (!rendered.image_urls.empty()) {
                    if (vision_encoder_ == nullptr || !vision_encoder_->is_loaded()) {
                        send_json_response(client, 400, "Bad Request",
                                           "{\"error\":{\"message\":\"Image received but server was started without --mmproj\"}}");
                        close_socket(client);
                        continue;
                    }
                    std::vector<vision::VisionEncoding> encs;
                    encs.reserve(rendered.image_urls.size());
                    for (const auto& u : rendered.image_urls) {
                        encs.push_back(vision_encoder_->encode_data_url(u));
                    }
                    const std::int32_t img_pad_id = tokenizer_.encode("<|image_pad|>", true).front();
                    const std::size_t H = model_.config().hidden_size;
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
                    send_json_response(client, 400, "Bad Request",
                                       "{\"error\":{\"message\":\"Prompt empty or exceeds max_seq_len\"}}");
                    close_socket(client);
                    continue;
                }

                const std::string comp_id = "chatcmpl-iearc-" + std::to_string(metrics_.total_requests);
                const std::int64_t created = unix_timestamp();

                // Send SSE headers immediately BEFORE prefill/prefix-cache so HTTP clients never hit headersTimeout!
                if (stream && !send_sse_headers(client)) {
                    close_socket(client);
                    continue;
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

                state_.clear(ctx_.queue());
                std::size_t cached_prefix = 0;
                if (cfg_.enable_prefix_cache) {
                    cached_prefix = prefix_cache_.try_restore(ctx_.queue(), prompt_tokens, state_);
                    if (cached_prefix > 0) {
                        ++metrics_.prefix_cache_hits;
                        telemetry_.prefix_cache_hits.store(metrics_.prefix_cache_hits, std::memory_order_relaxed);
                        telemetry_.prefix_tokens_saved.fetch_add(cached_prefix, std::memory_order_relaxed);
                    } else if (!rendered.system_prefix.empty()) {
                        // Prefill system+tools prefix first and snapshot it for future turns!
                        std::vector<std::int32_t> sys_toks =
                            tokenizer_.encode(rendered.system_prefix, /*parse_special=*/true);
                        if (!sys_toks.empty() && sys_toks.size() < prompt_tokens.size()) {
                            bool matches = true;
                            for (std::size_t i = 0; i < sys_toks.size(); ++i) {
                                if (sys_toks[i] != prompt_tokens[i]) {
                                    matches = false;
                                    break;
                                }
                            }
                            if (matches) {
                                const float* sys_ok = model_.forward(
                                    sys_toks.data(), sys_toks.size(), state_, keepalive_and_check);
                                if (sys_ok != nullptr) {
                                    prefix_cache_.save(ctx_.queue(), sys_toks, state_);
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
                    telemetry_.aborted_requests.store(metrics_.aborted_requests, std::memory_order_relaxed);
                    const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req_start).count();
                    telemetry_.update_active_request("Aborted", 0, 0.0, 0.0, 0.0, dur_s);
                    telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);
                    log_msg(LogLevel::Info, "server", "POST /v1/chat/completions [ABORTED during prefix prefill]");
                    close_socket(client);
                    continue;
                }

                // Prefill remaining tokens (with mid-prefill keepalive & cooperative abort!)
                const auto t_prefill_start = std::chrono::steady_clock::now();
                const std::size_t rem_tokens = prompt_tokens.size() - cached_prefix;
                const float* logits = has_vision
                    ? model_.forward_multimodal(
                          prompt_tokens.data() + cached_prefix,
                          custom_embds.data() + cached_prefix * model_.config().hidden_size,
                          custom_mask.data() + cached_prefix,
                          rem_tokens, state_,
                          mrope_pos.data() + cached_prefix * 3,
                          keepalive_and_check)
                    : model_.forward(
                          prompt_tokens.data() + cached_prefix, rem_tokens, state_, keepalive_and_check);
                if (logits == nullptr || aborted) {
                    ++metrics_.aborted_requests;
                    telemetry_.aborted_requests.store(metrics_.aborted_requests, std::memory_order_relaxed);
                    const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req_start).count();
                    telemetry_.update_active_request("Aborted", 0, 0.0, 0.0, 0.0, dur_s);
                    telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);
                    log_msg(LogLevel::Info, "server", "POST /v1/chat/completions [ABORTED during prefill]");
                    close_socket(client);
                    continue;
                }
                if (has_vision) {
                    state_.set_mrope_pos_delta(mrope_delta);
                }
                Sampler sampler(sp);
                std::int32_t next_tok = sampler.sample(logits, model_.config().vocab_size, &prompt_tokens);
                const auto t_prefill_end = std::chrono::steady_clock::now();
                const double ttft_ms =
                    std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
                const double prefill_tps_now = (ttft_ms > 0.0) ? (static_cast<double>(rem_tokens) * 1000.0 / ttft_ms) : 0.0;
                telemetry_.last_ttft_ms.store(ttft_ms, std::memory_order_relaxed);
                telemetry_.last_prefill_tps.store(prefill_tps_now, std::memory_order_relaxed);
                telemetry_.current_seq_len.store(state_.seq_len(), std::memory_order_relaxed);
                telemetry_.state.store(static_cast<int>(ModelRunState::Generating), std::memory_order_relaxed);

                // Prepare incremental parser + streaming/accumulation buffers
                QwenStreamParser parser(rendered.starts_in_thinking, model_.config().is_gemma4());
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
                const std::size_t vocab_size = model_.config().vocab_size;

                const bool use_spec = cfg_.enable_speculative && spec_ckpt_ != nullptr;
                NGramDrafter drafter(/*max_draft=*/4, /*min_ngram=*/2, /*max_ngram=*/4);
                SpeculativeStats spec_stats{};
                std::vector<std::int32_t> draft_toks;
                std::vector<std::int32_t> verify_batch;

                auto emit_single_token = [&](std::int32_t tok) -> bool {
                    if (tokenizer_.is_eos(tok)) return false;
                    ++n_gen;
                    recent.push_back(tok);

                    // Zero-overhead atomic live telemetry update for Strata TUI
                    telemetry_.active_gen_tokens.store(n_gen, std::memory_order_relaxed);
                    telemetry_.current_seq_len.store(state_.seq_len(), std::memory_order_relaxed);
                    if (n_gen > 1) {
                        const auto now_t = std::chrono::steady_clock::now();
                        const double el_ms = std::chrono::duration<double, std::milli>(now_t - t_decode_start).count();
                        if (el_ms > 5.0) {
                            const double cur_tps = static_cast<double>(n_gen - 1) * 1000.0 / el_ms;
                            const double cur_bw = (static_cast<double>(model_.active_weight_bytes()) / 1e9) * cur_tps;
                            telemetry_.live_decode_tps.store(cur_tps, std::memory_order_relaxed);
                            telemetry_.live_bw_gbs.store(cur_bw, std::memory_order_relaxed);
                            if ((n_gen & 3u) == 0u) {
                                const double dur_s = std::chrono::duration<double>(now_t - t_req_start).count();
                                telemetry_.update_active_request("Gen...", n_gen, ttft_ms, cur_tps, cur_bw, dur_s);
                            }
                        }
                    }

                    const std::string piece = tokenizer_.decode_token(tok, /*skip_special=*/false);
                    raw_generated.append(piece);

                    events.clear();
                    parser.feed(piece, events);
                    if (!emit_events(events)) {
                        aborted = true;
                        return false;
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
                    if (state_.seq_len() >= cfg_.max_seq_len) break;

                    if (use_spec) {
                        drafter.draft(recent, draft_toks);
                        const std::size_t max_allowed = std::min<std::size_t>(
                            draft_toks.size(),
                            std::min<std::size_t>(
                                static_cast<std::size_t>(max_tokens) - n_gen - 1,
                                (cfg_.max_seq_len > state_.seq_len() + 1)
                                    ? (cfg_.max_seq_len - state_.seq_len() - 1)
                                    : 0));
                        if (max_allowed > 0) {
                            draft_toks.resize(max_allowed);
                            verify_batch.clear();
                            verify_batch.push_back(next_tok);
                            verify_batch.insert(verify_batch.end(), draft_toks.begin(), draft_toks.end());

                            const std::size_t start_seq = state_.seq_len();
                            const float* multi_logits = model_.forward_verify(
                                verify_batch.data(), verify_batch.size(), state_, spec_ckpt_.get());

                            ++spec_stats.verify_steps;
                            spec_stats.drafted_tokens += max_allowed;

                            std::size_t n_acc = 0;
                            std::int32_t bonus_tok = -1;
                            for (std::size_t i = 0; i < max_allowed; ++i) {
                                const std::int32_t target =
                                    sampler.sample(multi_logits + i * vocab_size, vocab_size, &recent);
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
                                    bonus_tok = sampler.sample(
                                        multi_logits + max_allowed * vocab_size, vocab_size, &recent);
                                } else {
                                    spec_ckpt_->restore_step(
                                        ctx_.queue(), n_acc, state_, start_seq + n_acc + 1);
                                    ctx_.sync();
                                }
                                next_tok = bonus_tok;
                                if (static_cast<int>(n_gen) < max_tokens) {
                                    keep_going = emit_single_token(next_tok);
                                }
                            }
                            continue;
                        }
                        ++spec_stats.fallback_m1_steps;
                    }

                    logits = model_.forward(&next_tok, 1, state_);
                    next_tok = sampler.sample(logits, vocab_size, &recent);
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
                const double eff_bw = (static_cast<double>(model_.active_weight_bytes()) / 1e9) * decode_tps;

                metrics_.last_ttft_ms = ttft_ms;
                metrics_.last_prefill_tps = prefill_tps;
                metrics_.last_decode_tps = decode_tps;
                metrics_.last_eff_bw_gbs = eff_bw;
                if (aborted) ++metrics_.aborted_requests;

                const double total_dur_s = std::chrono::duration<double>(t_decode_end - t_req_start).count();
                telemetry_.last_ttft_ms.store(ttft_ms, std::memory_order_relaxed);
                telemetry_.last_prefill_tps.store(prefill_tps, std::memory_order_relaxed);
                telemetry_.last_decode_tps.store(decode_tps, std::memory_order_relaxed);
                telemetry_.last_eff_bw_gbs.store(eff_bw, std::memory_order_relaxed);
                telemetry_.aborted_requests.store(metrics_.aborted_requests, std::memory_order_relaxed);
                telemetry_.current_seq_len.store(state_.seq_len(), std::memory_order_relaxed);
                if (spec_stats.drafted_tokens > 0) {
                    telemetry_.spec_drafted_total.fetch_add(spec_stats.drafted_tokens, std::memory_order_relaxed);
                    telemetry_.spec_accepted_total.fetch_add(spec_stats.accepted_tokens, std::memory_order_relaxed);
                }
                telemetry_.update_active_request(
                    aborted ? "Aborted" : "Done", n_gen, ttft_ms, decode_tps, eff_bw, total_dur_s);
                telemetry_.state.store(static_cast<int>(ModelRunState::Idle), std::memory_order_relaxed);

                const bool hit_len_limit =
                    !hit_stop && (static_cast<int>(n_gen) >= max_tokens || state_.seq_len() >= cfg_.max_seq_len);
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
                       << " prompt=" << prompt_tokens.size() << " (cached=" << cached_prefix << ")"
                       << " gen=" << n_gen << " tools=" << all_tool_calls.size()
                       << " ttft=" << ttft_ms << "ms decode=" << decode_tps << " tok/s ("
                       << eff_bw << " GB/s)" << (aborted ? " [ABORTED]" : "");
                log_msg(LogLevel::Info, "server", log_ss.str());
            } else {
                send_json_response(client, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}");
            }
        } catch (const std::exception& e) {
            telemetry_.state.store(static_cast<int>(ModelRunState::Error), std::memory_order_relaxed);
            const std::string err = "{\"error\":{\"message\":" + json::escape_string(e.what()) + "}}";
            send_json_response(client, 500, "Internal Server Error", err);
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
