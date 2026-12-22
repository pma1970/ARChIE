#pragma once

#include "core/log.hpp"
#include "core/memory.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace iearc::server {

enum class ModelRunState : int {
    Idle = 0,
    Loading = 1,
    Reading = 2,
    Generating = 3,
    Error = 4,
};

struct RequestRecord {
    std::string time_str;     // "HH:MM:SS"
    std::string status;       // "Reading", "Gen...", "Done", "Aborted", "Error"
    std::size_t prompt_tokens = 0;
    std::size_t reused_tokens = 0;
    std::size_t output_tokens = 0;
    double ttft_ms = 0.0;
    double decode_tps = 0.0;
    double eff_bw_gbs = 0.0;
    double duration_s = 0.0;
};

struct LogEntry {
    LogLevel level = LogLevel::Info;
    std::string time_str;
    std::string component;
    std::string message;
};

// Shared zero-overhead live telemetry bridge between LocalOpenAIServer and TuiDashboard.
struct LiveTelemetry {
    // Static / startup metadata
    std::string host = "127.0.0.1";
    std::uint16_t port = 8080;
    std::string model_id;
    std::string model_name;
    std::string architecture;
    std::string device_name;
    std::string driver_version;
    std::uint32_t compute_units = 0;
    std::uint64_t global_mem_bytes = 0;
    std::size_t n_layers = 0;
    std::size_t hidden_size = 0;
    std::size_t expert_count = 0;
    std::size_t expert_used_count = 0;
    std::size_t mmap_moe_layers = 0;
    std::size_t gpu_expert_cache_slots = 0;
    std::uint64_t gpu_expert_cache_bytes = 0;
    std::size_t max_seq_len = 16384;
    int default_max_tokens = 16384;
    std::uint64_t total_weight_bytes = 0;
    std::uint64_t device_weight_bytes = 0;
    std::uint64_t mmap_weight_bytes = 0;
    std::uint64_t active_weight_bytes = 0;
    bool prefix_cache_enabled = true;
    bool speculative_enabled = true;
    bool vision_enabled = false;
    bool mtp_enabled = false;
    bool ple_enabled = false;
    bool thinking_enabled = true;

    // Hot atomic counters updated during prefill/decode (<50 ns overhead!)
    std::atomic<int> state{static_cast<int>(ModelRunState::Idle)};
    std::string swapping_to_model;  // guarded by history_mu
    std::atomic<std::size_t> active_prompt_tokens{0};
    std::atomic<std::size_t> active_reused_tokens{0};
    std::atomic<std::size_t> active_gen_tokens{0};
    std::atomic<std::size_t> active_max_tokens{0};
    std::atomic<std::size_t> current_seq_len{0};

    std::atomic<double> live_decode_tps{0.0};
    std::atomic<double> live_bw_gbs{0.0};
    std::atomic<double> last_ttft_ms{0.0};
    std::atomic<double> last_prefill_tps{0.0};
    std::atomic<double> last_decode_tps{0.0};
    std::atomic<double> last_eff_bw_gbs{0.0};

    std::atomic<std::uint64_t> total_requests{0};
    std::atomic<std::uint64_t> aborted_requests{0};
    std::atomic<std::uint64_t> prefix_cache_hits{0};
    std::atomic<std::uint64_t> prefix_tokens_saved{0};
    std::atomic<std::uint64_t> spec_accepted_total{0};
    std::atomic<std::uint64_t> spec_drafted_total{0};
    std::atomic<std::uint64_t> gpu_expert_cache_hits{0};
    std::atomic<std::uint64_t> gpu_expert_cache_misses{0};

    // Cold history (locked only at request start/end and log append)
    mutable std::mutex history_mu;
    std::deque<RequestRecord> recent_requests;
    std::deque<LogEntry> logs;

    void push_request_start(std::size_t prompt_toks, std::size_t reused_toks);
    void update_active_request(
        const std::string& status,
        std::size_t output_toks,
        double ttft_ms,
        double decode_tps,
        double bw_gbs,
        double duration_s);
    void push_log(LogLevel level, std::string_view component, std::string_view msg);
    void clear_logs();
    void clear_all();
};

// Enables UTF-8 and 24-bit ANSI TrueColor VT processing on Windows consoles.
void enable_ansi_console();

// Prints the Pi-inspired colorful pixel-block IEARC startup banner.
void print_startup_banner(
    const std::string& host,
    std::uint16_t port,
    const std::string& model_id,
    bool tui_enabled);

// Strata-inspired live real-time console TUI running on a dedicated lightweight thread.
class TuiDashboard {
public:
    TuiDashboard(
        LiveTelemetry& telemetry,
        MemoryTracker& tracker,
        std::atomic<bool>& stop_flag);
    ~TuiDashboard();

    void start();
    void stop();

    // Pure frame renderer (exposed for testing and verification).
    std::string render_frame(int term_w, int term_h);

private:
    void loop();
    void sample_host_metrics();
    void handle_keys();
    static void log_sink_trampoline(LogLevel level, std::string_view comp, std::string_view msg, void* ud);

    LiveTelemetry& telemetry_;
    MemoryTracker& tracker_;
    std::atomic<bool>& stop_flag_;

    std::atomic<bool> running_{false};
    std::thread thread_;

    // Interactive TUI state
    int active_view_ = 1;  // 1=Overview, 2=Requests, 3=Engine, 4=Logs
    bool frozen_ = false;
    bool arc_theme_ = false;  // false = Strata Lime, true = Intel Arc Cyan

    // Host metrics (real Win32 GetSystemTimes + GlobalMemoryStatusEx)
    double cpu_percent_ = 0.0;
    std::uint32_t cpu_threads_ = 0;
    std::uint64_t ram_used_bytes_ = 0;
    std::uint64_t ram_total_bytes_ = 0;
    std::uint64_t prev_idle_time_ = 0;
    std::uint64_t prev_kernel_time_ = 0;
    std::uint64_t prev_user_time_ = 0;
    bool has_prev_cpu_ = false;

    // Rolling sparkline histories (last 24 samples)
    static constexpr std::size_t kHistLen = 24;
    std::deque<double> hist_tps_;
    std::deque<double> hist_bw_;
    std::deque<double> hist_ttft_;
    std::deque<double> hist_cpu_;
    std::deque<double> hist_spec_;
    std::deque<double> hist_cache_;
};

}  // namespace iearc::server
