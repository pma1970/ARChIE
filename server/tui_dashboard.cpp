#include "server/tui_dashboard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>

#ifdef _WIN32
#include <conio.h>
#include <windows.h>
#endif

namespace iearc::server {

namespace {

std::string current_hhmmss() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return std::string(buf);
}

std::string fmt_commas(std::uint64_t v) {
    std::string s = std::to_string(v);
    std::string out;
    out.reserve(s.size() + s.size() / 3);
    const std::size_t n = s.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (i > 0 && ((n - i) % 3) == 0) out.push_back(',');
        out.push_back(s[i]);
    }
    return out;
}

std::string fmt_k(std::size_t v) {
    if (v >= 1024 && (v % 1024) == 0) {
        return std::to_string(v / 1024) + "K";
    }
    if (v >= 1000) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(v) / 1000.0) << "K";
        return oss.str();
    }
    return std::to_string(v);
}

std::string fmt_fixed(double v, int prec = 1) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string truncate_ascii(std::string_view s, std::size_t max_len) {
    if (s.size() <= max_len) return std::string(s);
    if (max_len <= 3) return std::string(s.substr(0, max_len));
    return std::string(s.substr(0, max_len - 3)) + "...";
}

// Compute display columns of a UTF-8 string containing optional ANSI CSI escapes.
std::size_t visible_width(std::string_view s) {
    std::size_t w = 0;
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && (s[i] < '@' || s[i] > '~')) ++i;
            if (i < s.size()) ++i;
            continue;
        }
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c & 0x80u) == 0u) i += 1;
        else if ((c & 0xE0u) == 0xC0u) i += 2;
        else if ((c & 0xF0u) == 0xE0u) i += 3;
        else if ((c & 0xF8u) == 0xF0u) i += 4;
        else i += 1;
        ++w;
    }
    return w;
}

std::string pad_right_vis(const std::string& s, std::size_t target_w) {
    const std::size_t vw = visible_width(s);
    if (vw >= target_w) return s;
    return s + std::string(target_w - vw, ' ');
}

std::string pad_left_vis(const std::string& s, std::size_t target_w) {
    const std::size_t vw = visible_width(s);
    if (vw >= target_w) return s;
    return std::string(target_w - vw, ' ') + s;
}

std::string repeat_str(std::string_view unit, std::size_t count) {
    std::string out;
    out.reserve(unit.size() * count);
    for (std::size_t i = 0; i < count; ++i) out.append(unit);
    return out;
}

// ANSI TrueColor helpers
struct Palette {
    const char* reset   = "\x1b[0m";
    const char* bold    = "\x1b[1m";
    const char* fg_main = "\x1b[38;2;232;236;242m";
    const char* fg_dim  = "\x1b[38;2;130;138;150m";
    const char* fg_mut  = "\x1b[38;2;88;94;106m";
    const char* fg_acc  = "\x1b[38;2;140;224;0m";    // Strata Lime (or Arc Cyan)
    const char* fg_acc2 = "\x1b[38;2;0;199;253m";    // Intel Arc Cyan
    const char* fg_warn = "\x1b[38;2;245;166;35m";   // Amber
    const char* fg_err  = "\x1b[38;2;255;95;86m";    // Red
    const char* bg_bar  = "\x1b[48;2;140;224;0m";
    const char* bg_trk  = "\x1b[48;2;52;56;62m";
    const char* fg_trk  = "\x1b[38;2;58;62;68m";
};

Palette make_palette(bool arc_theme) {
    Palette p;
    if (arc_theme) {
        p.fg_acc  = "\x1b[38;2;0;199;253m";   // Intel Arc Electric Cyan
        p.fg_acc2 = "\x1b[38;2;140;224;0m";   // Lime secondary
        p.bg_bar  = "\x1b[48;2;0;199;253m";
    }
    return p;
}

std::string make_bar(double frac, std::size_t width, const char* fg_fill, const char* fg_track) {
    frac = std::clamp(frac, 0.0, 1.0);
    const std::size_t filled = static_cast<std::size_t>(std::lround(frac * static_cast<double>(width)));
    std::string out;
    out.append(fg_fill);
    out.append(repeat_str("\xe2\x96\x88", filled));  // █
    out.append(fg_track);
    out.append(repeat_str("\xe2\x96\x88", width - filled));  // █ in dark track color
    out.append("\x1b[0m");
    return out;
}

std::string make_sparkline(
    const std::deque<double>& vals,
    std::size_t width,
    double min_scale,
    const char* fg_fill,
    const char* fg_track) {
    static constexpr const char* kBars[8] = {
        "\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
        "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88"
    };
    double mx = min_scale;
    for (double v : vals) mx = std::max(mx, v);

    std::string out;
    const std::size_t n = vals.size();
    const std::size_t pad = (width > n) ? (width - n) : 0;
    if (pad > 0) {
        out.append(fg_track);
        out.append(repeat_str("\xe2\x96\x81", pad));
    }
    const std::size_t start = (n > width) ? (n - width) : 0;
    for (std::size_t i = start; i < n; ++i) {
        const double v = vals[i];
        if (v <= 0.0001) {
            out.append(fg_track);
            out.append("\xe2\x96\x81");
        } else {
            const double norm = std::clamp(v / mx, 0.0, 1.0);
            const std::size_t lvl = std::min<std::size_t>(7, static_cast<std::size_t>(norm * 7.99));
            out.append(fg_fill);
            out.append(kBars[lvl]);
        }
    }
    out.append("\x1b[0m");
    return out;
}

struct CardLines {
    std::string line[5];
};

CardLines build_card(
    const std::string& title,
    const std::string& value_line,
    const std::string& sub_line,
    const std::string& bottom_graphic,
    std::size_t card_w,
    const Palette& pal) {
    // card_w includes left & right borders; inner = card_w - 2
    const std::size_t inner = (card_w >= 6) ? (card_w - 2) : 4;
    CardLines c;

    // Top: ┌─ Title ─────────┐
    const std::string title_vis = " " + truncate_ascii(title, inner - 3) + " ";
    const std::size_t dash_right = (inner > 1 + title_vis.size()) ? (inner - 1 - title_vis.size()) : 0;
    c.line[0] = std::string(pal.fg_mut) + "\xe2\x94\x8c\xe2\x94\x80" +
                pal.fg_dim + title_vis +
                pal.fg_mut + repeat_str("\xe2\x94\x80", dash_right) + "\xe2\x94\x90" + pal.reset;

    auto body_row = [&](const std::string& content) {
        return std::string(pal.fg_mut) + "\xe2\x94\x82" + pal.reset +
               " " + pad_right_vis(content, inner - 2) + " " +
               pal.fg_mut + "\xe2\x94\x82" + pal.reset;
    };

    c.line[1] = body_row(std::string(pal.bold) + pal.fg_main + truncate_ascii(value_line, inner - 2) + pal.reset);
    c.line[2] = body_row(std::string(pal.fg_dim) + truncate_ascii(sub_line, inner - 2) + pal.reset);
    c.line[3] = body_row(bottom_graphic);
    c.line[4] = std::string(pal.fg_mut) + "\xe2\x94\x94" + repeat_str("\xe2\x94\x80", inner) + "\xe2\x94\x98" + pal.reset;
    return c;
}

}  // namespace

void LiveTelemetry::push_request_start(std::size_t prompt_toks, std::size_t reused_toks) {
    std::lock_guard<std::mutex> lock(history_mu);
    RequestRecord rec;
    rec.time_str = current_hhmmss();
    rec.status = "Reading";
    rec.prompt_tokens = prompt_toks;
    rec.reused_tokens = reused_toks;
    recent_requests.push_front(std::move(rec));
    if (recent_requests.size() > 32) recent_requests.pop_back();
}

void LiveTelemetry::update_active_request(
    const std::string& status,
    std::size_t output_toks,
    double ttft_ms,
    double decode_tps,
    double bw_gbs,
    double duration_s) {
    std::lock_guard<std::mutex> lock(history_mu);
    if (recent_requests.empty()) return;
    auto& rec = recent_requests.front();
    rec.status = status;
    rec.output_tokens = output_toks;
    rec.ttft_ms = ttft_ms;
    rec.decode_tps = decode_tps;
    rec.eff_bw_gbs = bw_gbs;
    rec.duration_s = duration_s;
}

void LiveTelemetry::push_log(LogLevel level, std::string_view component, std::string_view msg) {
    std::lock_guard<std::mutex> lock(history_mu);
    LogEntry e;
    e.level = level;
    e.time_str = current_hhmmss();
    e.component = std::string(component);
    e.message = std::string(msg);
    logs.push_back(std::move(e));
    if (logs.size() > 200) logs.pop_front();
}

void LiveTelemetry::clear_logs() {
    std::lock_guard<std::mutex> lock(history_mu);
    logs.clear();
}

void LiveTelemetry::clear_all() {
    {
        std::lock_guard<std::mutex> lock(history_mu);
        logs.clear();
        recent_requests.clear();
    }
    total_requests.store(0, std::memory_order_relaxed);
    aborted_requests.store(0, std::memory_order_relaxed);
    prefix_cache_hits.store(0, std::memory_order_relaxed);
    prefix_tokens_saved.store(0, std::memory_order_relaxed);
    spec_accepted_total.store(0, std::memory_order_relaxed);
    spec_drafted_total.store(0, std::memory_order_relaxed);
    last_ttft_ms.store(0.0, std::memory_order_relaxed);
    last_prefill_tps.store(0.0, std::memory_order_relaxed);
    last_decode_tps.store(0.0, std::memory_order_relaxed);
    last_eff_bw_gbs.store(0.0, std::memory_order_relaxed);
    if (static_cast<ModelRunState>(state.load(std::memory_order_relaxed)) == ModelRunState::Idle) {
        active_gen_tokens.store(0, std::memory_order_relaxed);
        live_decode_tps.store(0.0, std::memory_order_relaxed);
        live_bw_gbs.store(0.0, std::memory_order_relaxed);
    }
}

void enable_ansi_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    for (DWORD std_id : {STD_OUTPUT_HANDLE, STD_ERROR_HANDLE}) {
        HANDLE h = GetStdHandle(std_id);
        if (h != INVALID_HANDLE_VALUE && h != nullptr) {
            DWORD mode = 0;
            if (GetConsoleMode(h, &mode)) {
                SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
        }
    }
#endif
}

void print_startup_banner(
    const std::string& host,
    std::uint16_t port,
    const std::string& model_id,
    bool tui_enabled) {
    enable_ansi_console();
#ifdef _WIN32
    SetConsoleTitleA("ARChIE — Intel Arc SYCL Engine");
#endif
    // Clean geometric Intel Arc emblem (6x5 half-block arch in Cyan -> Intel Blue + Lime core)
    const char* c_sky   = "\x1b[38;2;72;218;255m";
    const char* c_cyan  = "\x1b[38;2;0;199;253m";
    const char* c_blue  = "\x1b[38;2;32;128;255m";
    const char* c_deep  = "\x1b[38;2;0;104;181m";
    const char* c_lime  = "\x1b[38;2;140;224;0m";
    const char* c_main  = "\x1b[1;38;2;238;242;248m";
    const char* c_dim   = "\x1b[38;2;140;148;160m";
    const char* c_mut   = "\x1b[38;2;92;99;112m";
    const char* c_rst   = "\x1b[0m";

    std::ostringstream oss;
    oss << "\n"
        << "   " << c_cyan << "\xe2\x96\x84" << c_sky << "\xe2\x96\x88\xe2\x96\x88" << c_cyan << "\xe2\x96\x84" << c_rst << " "
        << "   " << "\x1b[1m" << c_blue << "ARC" << c_main << "h" << c_cyan << "IE" << c_rst << " " << c_dim << "v1.0" << c_rst
        << "  " << c_cyan << "Intel Arc SYCL / Xe2" << c_rst << "\n"
        << "  " << c_blue << "\xe2\x96\x88" << c_cyan << "\xe2\x96\x88\xe2\x96\x80\xe2\x96\x80\xe2\x96\x88" << c_blue << "\xe2\x96\x88" << c_rst
        << "   " << c_dim << "model " << c_rst << c_lime << model_id << c_rst
        << c_mut << " \xc2\xb7 " << c_dim << "http://" << host << ":" << port << "/v1"
        << c_mut << " \xc2\xb7 " << c_dim << (tui_enabled ? "live TUI enabled" : "--tui for live monitor") << c_rst << "\n"
        << "  " << c_deep << "\xe2\x96\x80" << " " << c_lime << "\xe2\x96\x80\xe2\x96\x80" << " " << c_deep << "\xe2\x96\x80" << c_rst
        << "   " << c_dim << "ctrl+c quit \xc2\xb7 Qwen 4 (mHC+PLE+MTP) \xc2\xb7 Gemma 4 (SWA+MTP) \xc2\xb7 Qwen3-Coder" << c_rst << "\n"
        << "  " << c_mut << repeat_str("\xe2\x94\x80", 78) << c_rst << "\n";
    std::cout << oss.str() << std::flush;
}

TuiDashboard::TuiDashboard(
    LiveTelemetry& telemetry,
    MemoryTracker& tracker,
    std::atomic<bool>& stop_flag)
    : telemetry_(telemetry),
      tracker_(tracker),
      stop_flag_(stop_flag) {
    cpu_threads_ = std::max(1u, std::thread::hardware_concurrency());
    sample_host_metrics();
}

TuiDashboard::~TuiDashboard() {
    stop();
}

void TuiDashboard::log_sink_trampoline(LogLevel level, std::string_view comp, std::string_view msg, void* ud) {
    if (ud != nullptr) {
        static_cast<LiveTelemetry*>(ud)->push_log(level, comp, msg);
    }
}

void TuiDashboard::start() {
    if (running_.exchange(true)) return;
    enable_ansi_console();
    // Mute direct console output while TUI owns the alternate screen; capture into Logs tab
    set_log_sink(&TuiDashboard::log_sink_trampoline, &telemetry_, /*mute_console=*/true);
    // Enter alternate screen buffer & hide cursor
    std::fwrite("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H", 1, 21, stdout);
    std::fflush(stdout);
    thread_ = std::thread([this]() { loop(); });
}

void TuiDashboard::stop() {
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) {
        thread_.join();
    }
    set_log_sink(nullptr, nullptr, /*mute_console=*/false);
    // Restore cursor & main screen buffer
    std::fwrite("\x1b[0m\x1b[?25h\x1b[?1049l", 1, 18, stdout);
    std::fflush(stdout);
}

void TuiDashboard::sample_host_metrics() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        ram_total_bytes_ = ms.ullTotalPhys;
        ram_used_bytes_ = ms.ullTotalPhys - ms.ullAvailPhys;
    }

    FILETIME ft_idle{}, ft_kern{}, ft_user{};
    if (GetSystemTimes(&ft_idle, &ft_kern, &ft_user)) {
        auto to_u64 = [](const FILETIME& ft) -> std::uint64_t {
            return (static_cast<std::uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
        };
        const std::uint64_t idle = to_u64(ft_idle);
        const std::uint64_t kern = to_u64(ft_kern);
        const std::uint64_t user = to_u64(ft_user);
        if (has_prev_cpu_) {
            const std::uint64_t d_idle = idle - prev_idle_time_;
            const std::uint64_t d_total = (kern - prev_kernel_time_) + (user - prev_user_time_);
            if (d_total > 0) {
                cpu_percent_ = std::clamp(
                    100.0 * static_cast<double>(d_total > d_idle ? (d_total - d_idle) : 0) /
                        static_cast<double>(d_total),
                    0.0, 100.0);
            }
        }
        prev_idle_time_ = idle;
        prev_kernel_time_ = kern;
        prev_user_time_ = user;
        has_prev_cpu_ = true;
    }
#endif
}

void TuiDashboard::handle_keys() {
#ifdef _WIN32
    while (_kbhit()) {
        const int ch = _getch();
        if (ch == 0 || ch == 224) {
            (void)_getch();  // consume arrow/fn scan code
            continue;
        }
        if (ch == '1') active_view_ = 1;
        else if (ch == '2') active_view_ = 2;
        else if (ch == '3') active_view_ = 3;
        else if (ch == '4') active_view_ = 4;
        else if (ch == ' ') frozen_ = !frozen_;
        else if (ch == 't' || ch == 'T') arc_theme_ = !arc_theme_;
        else if (ch == 'c' || ch == 'C') {
            telemetry_.clear_all();
            hist_tps_.clear();
            hist_bw_.clear();
            hist_ttft_.clear();
            hist_cpu_.clear();
            hist_spec_.clear();
            hist_cache_.clear();
        }
        else if (ch == 'q' || ch == 'Q' || ch == 3) {
            stop_flag_.store(true, std::memory_order_relaxed);
        }
    }
#endif
}

void TuiDashboard::loop() {
    auto last_sample = std::chrono::steady_clock::now();
    while (running_.load(std::memory_order_relaxed) && !stop_flag_.load(std::memory_order_relaxed)) {
        handle_keys();
        if (stop_flag_.load(std::memory_order_relaxed)) break;

        const auto now = std::chrono::steady_clock::now();
        if (!frozen_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sample).count() >= 500) {
            sample_host_metrics();
            last_sample = now;

            auto push_hist = [](std::deque<double>& q, double v) {
                q.push_back(v);
                if (q.size() > kHistLen) q.pop_front();
            };
            const auto st = static_cast<ModelRunState>(telemetry_.state.load(std::memory_order_relaxed));
            const double cur_tps = (st == ModelRunState::Generating)
                ? telemetry_.live_decode_tps.load(std::memory_order_relaxed)
                : telemetry_.last_decode_tps.load(std::memory_order_relaxed);
            const double cur_bw = (st == ModelRunState::Generating)
                ? telemetry_.live_bw_gbs.load(std::memory_order_relaxed)
                : telemetry_.last_eff_bw_gbs.load(std::memory_order_relaxed);
            const std::uint64_t sd = telemetry_.spec_drafted_total.load(std::memory_order_relaxed);
            const std::uint64_t sa = telemetry_.spec_accepted_total.load(std::memory_order_relaxed);
            const double spec_pct = (sd > 0) ? (100.0 * static_cast<double>(sa) / static_cast<double>(sd)) : 0.0;

            push_hist(hist_tps_, (st == ModelRunState::Generating) ? cur_tps : 0.0);
            push_hist(hist_bw_, (st == ModelRunState::Generating) ? cur_bw : 0.0);
            push_hist(hist_ttft_, telemetry_.last_ttft_ms.load(std::memory_order_relaxed));
            push_hist(hist_cpu_, cpu_percent_);
            push_hist(hist_spec_, spec_pct);
            push_hist(hist_cache_, static_cast<double>(telemetry_.prefix_cache_hits.load(std::memory_order_relaxed)));
        }

        int term_w = 112;
        int term_h = 30;
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO csbi{};
        if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
            term_w = std::max(84, static_cast<int>(csbi.srWindow.Right - csbi.srWindow.Left + 1));
            term_h = std::max(24, static_cast<int>(csbi.srWindow.Bottom - csbi.srWindow.Top + 1));
        }
#endif
        const std::string frame = render_frame(term_w, term_h);
        std::fwrite(frame.data(), 1, frame.size(), stdout);
        std::fflush(stdout);

        std::this_thread::sleep_for(std::chrono::milliseconds(160));
    }
}

std::string TuiDashboard::render_frame(int term_w, int term_h) {
    const std::size_t W = static_cast<std::size_t>(std::clamp(term_w, 84, 150));
    const Palette pal = make_palette(arc_theme_);
    const auto mem = tracker_.snapshot();

    const auto st = static_cast<ModelRunState>(telemetry_.state.load(std::memory_order_relaxed));
    const std::size_t act_gen = telemetry_.active_gen_tokens.load(std::memory_order_relaxed);
    const std::size_t act_max = std::max<std::size_t>(1, telemetry_.active_max_tokens.load(std::memory_order_relaxed));
    const std::size_t cur_seq = telemetry_.current_seq_len.load(std::memory_order_relaxed);

    // Thread-safe snapshot of model metadata (may change live during hot-swap!)
    std::string snap_model_id, snap_model_name, snap_arch, snap_swap_target;
    std::size_t snap_n_layers = 0, snap_hidden = 0, snap_exp = 0, snap_exp_used = 0, snap_mmap_layers = 0;
    std::size_t snap_cache_slots = 0;
    std::size_t snap_max_seq = 1;
    std::uint64_t snap_dev_w = 0, snap_mmap_w = 0, snap_tot_w = 0, snap_act_w = 0, snap_cache_bytes = 0;
    bool snap_ple = false, snap_vision = false, snap_mtp = false;
    {
        std::lock_guard<std::mutex> lock(telemetry_.history_mu);
        snap_model_id = telemetry_.model_id;
        snap_model_name = telemetry_.model_name;
        snap_arch = telemetry_.architecture;
        snap_swap_target = telemetry_.swapping_to_model;
        snap_n_layers = telemetry_.n_layers;
        snap_hidden = telemetry_.hidden_size;
        snap_exp = telemetry_.expert_count;
        snap_exp_used = telemetry_.expert_used_count;
        snap_mmap_layers = telemetry_.mmap_moe_layers;
        snap_cache_slots = telemetry_.gpu_expert_cache_slots;
        snap_cache_bytes = telemetry_.gpu_expert_cache_bytes;
        snap_max_seq = std::max<std::size_t>(1, telemetry_.max_seq_len);
        snap_dev_w = telemetry_.device_weight_bytes;
        snap_mmap_w = telemetry_.mmap_weight_bytes;
        snap_tot_w = telemetry_.total_weight_bytes;
        snap_act_w = telemetry_.active_weight_bytes;
        snap_ple = telemetry_.ple_enabled;
        snap_vision = telemetry_.vision_enabled;
        snap_mtp = telemetry_.mtp_enabled;
    }
    const std::size_t max_seq = snap_max_seq;
    const double gen_pct = (st == ModelRunState::Generating)
        ? std::clamp(100.0 * static_cast<double>(act_gen) / static_cast<double>(act_max), 0.0, 100.0)
        : 0.0;

    std::ostringstream out;
    out << "\x1b[H";  // Cursor home (zero flicker overwrite)

    auto emit_line = [&](const std::string& line) {
        out << line << "\x1b[K\n";
    };

    // 1. Header Bar (Pi mini color glyph + Strata header)
    {
        const char* view_name = (active_view_ == 1) ? "Overview" :
                                (active_view_ == 2) ? "Requests" :
                                (active_view_ == 3) ? "Engine" : "Logs";
        std::string st_dot, st_txt;
        if (st == ModelRunState::Generating) {
            st_dot = std::string(pal.fg_acc) + "\xe2\x97\x8f ";
            st_txt = "Generating \xc2\xb7 " + fmt_fixed(gen_pct, 0) + "%";
        } else if (st == ModelRunState::Loading) {
            st_dot = std::string(pal.fg_warn) + "\xe2\x97\x8f ";
            st_txt = snap_swap_target.empty() ? "Loading model..." : ("Swapping -> " + truncate_ascii(snap_swap_target, 20));
        } else if (st == ModelRunState::Reading) {
            st_dot = std::string(pal.fg_acc2) + "\xe2\x97\x8f ";
            st_txt = "Reading prompt";
        } else if (st == ModelRunState::Error) {
            st_dot = std::string(pal.fg_err) + "\xe2\x97\x8f ";
            st_txt = "Error";
        } else {
            st_dot = std::string(pal.fg_dim) + "\xe2\x97\x8f ";
            st_txt = "Idle";
        }

        const std::string glyph =
            "\x1b[38;2;32;128;255m\xe2\x96\x84"
            "\x1b[38;2;0;199;253m\xe2\x96\x80"
            "\x1b[38;2;32;128;255m\xe2\x96\x84\x1b[0m";
        const std::string brand =
            std::string(pal.bold) + "\x1b[38;2;32;128;255mARC" +
            pal.fg_main + "h" +
            pal.fg_acc + "IE" + pal.reset;
        const std::string left =
            glyph + " " + brand + " " +
            pal.fg_main + view_name + "  " +
            pal.fg_dim + "http://" + telemetry_.host + ":" + std::to_string(telemetry_.port) + "  " +
            pal.fg_main + truncate_ascii(snap_model_id, 22) + " " +
            pal.fg_dim + fmt_k(max_seq) + "  " +
            st_dot + pal.fg_main + st_txt + pal.reset;
        const std::string badge = frozen_
            ? (std::string(pal.fg_warn) + "[PAUSED]" + pal.reset)
            : (std::string(pal.fg_acc) + "[LIVE]" + pal.reset);
        const std::size_t lw = visible_width(left);
        const std::size_t rw = visible_width(badge);
        const std::size_t gap = (W > lw + rw) ? (W - lw - rw) : 1;
        emit_line(left + std::string(gap, ' ') + badge);
    }

    // 2. Tabs row
    {
        auto tab = [&](int idx, const char* name) {
            if (active_view_ == idx) {
                return std::string(pal.bold) + pal.fg_acc + "[" + std::to_string(idx) + " " + name + "]" + pal.reset;
            }
            return std::string(pal.fg_dim) + " " + std::to_string(idx) + " " + name + " " + pal.reset;
        };
        emit_line(tab(1, "Overview") + "  " + tab(2, "Requests") + "  " + tab(3, "Engine") + "  " + tab(4, "Logs"));
    }
    emit_line(std::string(pal.fg_mut) + repeat_str("\xe2\x94\x80", W) + pal.reset);

    if (active_view_ == 1) {
        // ===== VIEW 1: STRATA-STYLE OVERVIEW =====
        auto st_lbl = [&](ModelRunState target, const char* name) {
            if (st == target) {
                const char* col = (target == ModelRunState::Error) ? pal.fg_err :
                                  (target == ModelRunState::Loading) ? pal.fg_warn : pal.fg_acc;
                return std::string(pal.bold) + col + "[" + name + "]" + pal.reset;
            }
            return std::string(pal.fg_dim) + name + pal.reset;
        };
        const std::string st_left =
            std::string(pal.fg_acc) + "Model state" + pal.reset + "   " +
            st_lbl(ModelRunState::Idle, "Idle") + "   " +
            st_lbl(ModelRunState::Loading, "Loading") + "   " +
            st_lbl(ModelRunState::Reading, "Reading") + "   " +
            st_lbl(ModelRunState::Generating, "Generating") + "   " +
            st_lbl(ModelRunState::Error, "Error");
        const std::string st_right =
            std::string(pal.fg_dim) + fmt_commas(act_gen) + " / " + fmt_commas(act_max) +
            " tokens \xc2\xb7 " + fmt_fixed(gen_pct, 0) + "%" + pal.reset;
        const std::size_t sgap = (W > visible_width(st_left) + visible_width(st_right))
            ? (W - visible_width(st_left) - visible_width(st_right)) : 2;
        emit_line(st_left + std::string(sgap, ' ') + st_right);
        emit_line(make_bar(gen_pct / 100.0, W, pal.fg_acc, pal.fg_trk));
        emit_line("");

        // 2x4 Cards grid
        const std::size_t gap_c = 2;
        const std::size_t card_w = (W - 3 * gap_c) / 4;
        const std::size_t inner_g = (card_w >= 6) ? (card_w - 4) : 4;

        const double disp_tps = (st == ModelRunState::Generating)
            ? telemetry_.live_decode_tps.load(std::memory_order_relaxed)
            : telemetry_.last_decode_tps.load(std::memory_order_relaxed);
        const double disp_bw = (st == ModelRunState::Generating)
            ? telemetry_.live_bw_gbs.load(std::memory_order_relaxed)
            : telemetry_.last_eff_bw_gbs.load(std::memory_order_relaxed);
        const double ttft_ms = telemetry_.last_ttft_ms.load(std::memory_order_relaxed);
        const double prefill_tps = telemetry_.last_prefill_tps.load(std::memory_order_relaxed);

        const double vram_used_gb = static_cast<double>(mem.device_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double vram_cap_gb = std::max(0.1, static_cast<double>(telemetry_.global_mem_bytes) / (1024.0 * 1024.0 * 1024.0));
        const double vram_frac = vram_used_gb / vram_cap_gb;
        const std::size_t gpu_layers = (snap_n_layers >= snap_mmap_layers) ? (snap_n_layers - snap_mmap_layers) : 0;

        const double ram_used_gb = static_cast<double>(ram_used_bytes_) / (1024.0 * 1024.0 * 1024.0);
        const double ram_tot_gb = std::max(0.1, static_cast<double>(ram_total_bytes_) / (1024.0 * 1024.0 * 1024.0));
        const double ram_frac = ram_used_gb / ram_tot_gb;

        const std::uint64_t sd = telemetry_.spec_drafted_total.load(std::memory_order_relaxed);
        const std::uint64_t sa = telemetry_.spec_accepted_total.load(std::memory_order_relaxed);
        const double spec_pct = (sd > 0) ? (100.0 * static_cast<double>(sa) / static_cast<double>(sd)) : 0.0;

        const std::uint64_t pc_hits = telemetry_.prefix_cache_hits.load(std::memory_order_relaxed);
        const std::uint64_t pc_saved = telemetry_.prefix_tokens_saved.load(std::memory_order_relaxed);
        const std::uint64_t ec_hits = telemetry_.gpu_expert_cache_hits.load(std::memory_order_relaxed);
        const std::uint64_t ec_misses = telemetry_.gpu_expert_cache_misses.load(std::memory_order_relaxed);
        const double ec_hit_pct = (ec_hits + ec_misses > 0)
            ? (100.0 * static_cast<double>(ec_hits) / static_cast<double>(ec_hits + ec_misses)) : 0.0;
        const std::string vram_sub = (snap_cache_slots > 0)
            ? (std::to_string(gpu_layers) + "+" + std::to_string(snap_cache_slots) + " LRU (" +
               fmt_fixed(ec_hit_pct, 0) + "% hit)")
            : (std::to_string(gpu_layers) + "/" + std::to_string(snap_n_layers) + " layers GPU");

        CardLines r1[4] = {
            build_card(
                "Speed",
                fmt_fixed(disp_tps, 1) + " tok/s",
                (st == ModelRunState::Generating) ? "now (live)" : "last decode",
                make_sparkline(hist_tps_, inner_g, 30.0, pal.fg_acc, pal.fg_trk),
                card_w, pal),
            build_card(
                "Memory BW",
                fmt_fixed(disp_bw, 1) + " GB/s",
                "of 122 GB/s Arc",
                make_sparkline(hist_bw_, inner_g, 80.0, pal.fg_acc, pal.fg_trk),
                card_w, pal),
            build_card(
                "VRAM (USM)",
                fmt_fixed(vram_used_gb, 2) + " / " + fmt_fixed(vram_cap_gb, 1) + " GiB",
                vram_sub,
                make_bar(vram_frac, inner_g, (vram_frac > 0.93 ? pal.fg_warn : pal.fg_acc), pal.fg_trk),
                card_w, pal),
            build_card(
                "TTFT",
                fmt_fixed(ttft_ms, 0) + " ms",
                fmt_fixed(prefill_tps, 1) + " tok/s prefill",
                make_sparkline(hist_ttft_, inner_g, 1000.0, pal.fg_acc2, pal.fg_trk),
                card_w, pal),
        };

        CardLines r2[4] = {
            build_card(
                "CPU Load",
                fmt_fixed(cpu_percent_, 0) + " %",
                std::to_string(cpu_threads_) + " logical cores",
                make_sparkline(hist_cpu_, inner_g, 100.0, pal.fg_acc, pal.fg_trk),
                card_w, pal),
            build_card(
                "System RAM",
                fmt_fixed(ram_used_gb, 1) + " / " + fmt_fixed(ram_tot_gb, 0) + " GiB",
                fmt_fixed(ram_frac * 100.0, 0) + " % unified",
                make_bar(ram_frac, inner_g, (ram_frac > 0.88 ? pal.fg_warn : pal.fg_acc), pal.fg_trk),
                card_w, pal),
            build_card(
                "Speculative",
                telemetry_.speculative_enabled ? (fmt_fixed(spec_pct, 1) + " % acc") : "OFF",
                fmt_commas(sa) + " / " + fmt_commas(sd) + (snap_mtp ? " MTP" : " N-Gram"),
                make_sparkline(hist_spec_, inner_g, 100.0, pal.fg_acc, pal.fg_trk),
                card_w, pal),
            build_card(
                "Prefix Cache",
                fmt_commas(pc_hits) + " hits",
                fmt_commas(pc_saved) + " tok reused",
                make_sparkline(hist_cache_, inner_g, 5.0, pal.fg_acc2, pal.fg_trk),
                card_w, pal),
        };

        for (int row = 0; row < 5; ++row) {
            emit_line(r1[0].line[row] + "  " + r1[1].line[row] + "  " + r1[2].line[row] + "  " + r1[3].line[row]);
        }
        for (int row = 0; row < 5; ++row) {
            emit_line(r2[0].line[row] + "  " + r2[1].line[row] + "  " + r2[2].line[row] + "  " + r2[3].line[row]);
        }
        emit_line("");

        // Bottom 2-column section: Left progress bars + Right Recent Requests table
        const std::size_t left_w = std::min<std::size_t>(38, W / 3 + 4);
        const std::size_t right_w = (W > left_w + 3) ? (W - left_w - 3) : 40;

        const double ctx_frac = static_cast<double>(cur_seq) / static_cast<double>(max_seq);
        const double dev_w_gb = static_cast<double>(snap_dev_w) / (1024.0 * 1024.0 * 1024.0);
        const double tot_w_gb = std::max(0.01, static_cast<double>(snap_tot_w) / (1024.0 * 1024.0 * 1024.0));
        const double w_frac = dev_w_gb / tot_w_gb;

        std::vector<std::string> left_col(7);
        left_col[0] = std::string(pal.fg_main) + "Context fill" + pal.reset + "  " +
                      pal.fg_dim + fmt_k(cur_seq) + " / " + fmt_k(max_seq) + "  " +
                      fmt_fixed(ctx_frac * 100.0, 0) + "%" + pal.reset;
        left_col[1] = make_bar(ctx_frac, left_w, pal.fg_acc, pal.fg_trk);
        if (snap_cache_slots > 0 && snap_exp > 0) {
            const std::size_t total_exps = snap_n_layers * snap_exp;
            const std::size_t vram_exps = gpu_layers * snap_exp + snap_cache_slots;
            const double exp_frac = (total_exps > 0)
                ? (static_cast<double>(vram_exps) / static_cast<double>(total_exps)) : w_frac;
            left_col[2] = std::string(pal.fg_main) + "Experts VRAM" + pal.reset + "  " +
                          pal.fg_dim + fmt_commas(vram_exps) + " \xc2\xb7 " +
                          fmt_fixed(static_cast<double>(snap_cache_bytes) / (1024.0 * 1024.0), 0) + " MiB LRU" + pal.reset;
            left_col[3] = make_bar(exp_frac, left_w, pal.fg_acc, pal.fg_trk);
        } else {
            left_col[2] = std::string(pal.fg_main) + "Weights VRAM" + pal.reset + "  " +
                          pal.fg_dim + fmt_fixed(dev_w_gb, 2) + " / " + fmt_fixed(tot_w_gb, 2) + " GiB" + pal.reset;
            left_col[3] = make_bar(w_frac, left_w, pal.fg_acc, pal.fg_trk);
        }
        left_col[4] = std::string(pal.fg_main) + "System RAM  " + pal.reset + "  " +
                      pal.fg_dim + fmt_fixed(ram_used_gb, 1) + " / " + fmt_fixed(ram_tot_gb, 0) + " GiB" + pal.reset;
        left_col[5] = make_bar(ram_frac, left_w, (ram_frac > 0.88 ? pal.fg_warn : pal.fg_acc), pal.fg_trk);
        left_col[6] = std::string(pal.fg_dim) + "Requests: " + fmt_commas(telemetry_.total_requests.load()) +
                      "  Aborted: " + fmt_commas(telemetry_.aborted_requests.load()) + pal.reset;

        std::vector<std::string> right_col;
        right_col.push_back(std::string(pal.bold) + pal.fg_main + "Recent requests" + pal.reset);
        right_col.push_back(
            std::string(pal.fg_dim) +
            pad_right_vis("TIME", 10) +
            pad_right_vis("STATUS", 10) +
            pad_left_vis("PROMPT", 8) +
            pad_left_vis("REUSED", 8) +
            pad_left_vis("OUTPUT", 8) +
            pad_left_vis("TOK/S", 8) +
            pad_left_vis("DURATION", 10) + pal.reset);

        {
            std::lock_guard<std::mutex> lock(telemetry_.history_mu);
            for (std::size_t i = 0; i < std::min<std::size_t>(5, telemetry_.recent_requests.size()); ++i) {
                const auto& r = telemetry_.recent_requests[i];
                const char* scol = (r.status == "Done") ? pal.fg_acc :
                                   (r.status == "Aborted" || r.status == "Error") ? pal.fg_warn : pal.fg_acc2;
                std::string row =
                    std::string(pal.fg_dim) + pad_right_vis(r.time_str, 10) +
                    scol + pad_right_vis(r.status, 10) +
                    pal.fg_main +
                    pad_left_vis(fmt_commas(r.prompt_tokens), 8) +
                    pad_left_vis(fmt_commas(r.reused_tokens), 8) +
                    pad_left_vis(fmt_commas(r.output_tokens), 8) +
                    pad_left_vis(fmt_fixed(r.decode_tps, 1), 8) +
                    pad_left_vis(fmt_fixed(r.duration_s, 1) + " s", 10) + pal.reset;
                right_col.push_back(std::move(row));
            }
        }
        while (right_col.size() < 7) {
            right_col.push_back(std::string(pal.fg_mut) + "  (waiting for requests...)" + pal.reset);
        }

        for (std::size_t i = 0; i < 7; ++i) {
            (void)right_w;
            emit_line(pad_right_vis(left_col[i], left_w) + "   " + right_col[i]);
        }
    } else if (active_view_ == 2) {
        // ===== VIEW 2: FULL REQUESTS HISTORY =====
        emit_line(std::string(pal.bold) + pal.fg_acc + "Request History (most recent first)" + pal.reset);
        emit_line(
            std::string(pal.fg_dim) +
            pad_right_vis("TIME", 10) +
            pad_right_vis("STATUS", 11) +
            pad_left_vis("PROMPT", 9) +
            pad_left_vis("REUSED", 9) +
            pad_left_vis("OUTPUT", 9) +
            pad_left_vis("TTFT", 10) +
            pad_left_vis("TOK/S", 9) +
            pad_left_vis("BW GB/S", 10) +
            pad_left_vis("DURATION", 10) + pal.reset);
        emit_line(std::string(pal.fg_mut) + repeat_str("\xe2\x94\x80", W) + pal.reset);

        const std::size_t max_rows = static_cast<std::size_t>(std::max(6, term_h - 9));
        std::lock_guard<std::mutex> lock(telemetry_.history_mu);
        if (telemetry_.recent_requests.empty()) {
            emit_line(std::string(pal.fg_dim) + "  No requests processed yet. Send a POST to /v1/chat/completions." + pal.reset);
        } else {
            for (std::size_t i = 0; i < std::min(max_rows, telemetry_.recent_requests.size()); ++i) {
                const auto& r = telemetry_.recent_requests[i];
                const char* scol = (r.status == "Done") ? pal.fg_acc :
                                   (r.status == "Aborted" || r.status == "Error") ? pal.fg_warn : pal.fg_acc2;
                emit_line(
                    std::string(pal.fg_dim) + pad_right_vis(r.time_str, 10) +
                    scol + pad_right_vis(r.status, 11) +
                    pal.fg_main +
                    pad_left_vis(fmt_commas(r.prompt_tokens), 9) +
                    pad_left_vis(fmt_commas(r.reused_tokens), 9) +
                    pad_left_vis(fmt_commas(r.output_tokens), 9) +
                    pad_left_vis(fmt_fixed(r.ttft_ms, 0) + " ms", 10) +
                    pad_left_vis(fmt_fixed(r.decode_tps, 1), 9) +
                    pad_left_vis(fmt_fixed(r.eff_bw_gbs, 1), 10) +
                    pad_left_vis(fmt_fixed(r.duration_s, 2) + " s", 10) + pal.reset);
            }
        }
    } else if (active_view_ == 3) {
        // ===== VIEW 3: ENGINE & HARDWARE DETAILS =====
        auto kv_row = [&](const char* k, const std::string& v) {
            emit_line("  " + std::string(pal.fg_dim) + pad_right_vis(k, 24) + pal.fg_main + v + pal.reset);
        };
        emit_line(std::string(pal.bold) + pal.fg_acc + "GPU & SYCL Runtime" + pal.reset);
        kv_row("Device", telemetry_.device_name);
        kv_row("Driver", telemetry_.driver_version + " (Level Zero / AOT ptl-h)");
        kv_row("Compute Units", std::to_string(telemetry_.compute_units) + " CU");
        kv_row("WDDM VRAM Budget", format_bytes(telemetry_.global_mem_bytes));
        kv_row("USM Device / Peak", format_bytes(mem.device_bytes) + " / " + format_bytes(mem.peak_total_bytes));
        emit_line("");
        emit_line(std::string(pal.bold) + pal.fg_acc + "Model & Memory Placement" + pal.reset);
        kv_row("Model ID", snap_model_id + " (" + snap_arch + ")");
        kv_row("Name", snap_model_name);
        kv_row("Topology",
               std::to_string(snap_n_layers) + " layers, hidden=" + std::to_string(snap_hidden) +
               (snap_exp > 0
                    ? (", MoE " + std::to_string(snap_exp) + "x" + std::to_string(snap_exp_used))
                    : ", dense"));
        kv_row("Weights (Device/mmap)",
               format_bytes(snap_dev_w) + " GPU + " +
               format_bytes(snap_mmap_w) + " mmap (" +
               std::to_string(snap_n_layers >= snap_mmap_layers ? (snap_n_layers - snap_mmap_layers) : 0) + "/" +
               std::to_string(snap_n_layers) + " GPU layers)");
        kv_row("Active Weights / tok", format_bytes(snap_act_w));
        kv_row("Context / Max Output", fmt_commas(max_seq) + " / " + fmt_commas(telemetry_.default_max_tokens));
        kv_row("Features",
               std::string("PrefixCache=") + (telemetry_.prefix_cache_enabled ? "ON" : "OFF") +
               "  Speculative=" + (telemetry_.speculative_enabled ? "ON" : "OFF") +
               "  MTP=" + (snap_mtp ? "ON" : "OFF") +
               "  Thinking=" + (telemetry_.thinking_enabled ? "ON" : "OFF") +
               "  PLE=" + (snap_ple ? "ON" : "OFF") +
               "  Vision=" + (snap_vision ? "ON" : "OFF"));
    } else {
        // ===== VIEW 4: LIVE LOGS =====
        emit_line(std::string(pal.bold) + pal.fg_acc + "Live Engine Logs" + pal.reset +
                  pal.fg_dim + "  (press 'c' to clear)" + pal.reset);
        emit_line(std::string(pal.fg_mut) + repeat_str("\xe2\x94\x80", W) + pal.reset);
        const std::size_t max_lines = static_cast<std::size_t>(std::max(8, term_h - 8));
        std::lock_guard<std::mutex> lock(telemetry_.history_mu);
        const std::size_t total = telemetry_.logs.size();
        const std::size_t start = (total > max_lines) ? (total - max_lines) : 0;
        for (std::size_t i = start; i < total; ++i) {
            const auto& e = telemetry_.logs[i];
            const char* lcol = (e.level == LogLevel::Error) ? pal.fg_err :
                               (e.level == LogLevel::Warn) ? pal.fg_warn : pal.fg_acc2;
            const std::string line =
                std::string(pal.fg_mut) + e.time_str + " " +
                lcol + "[" + log_level_tag(e.level) + "][" + e.component + "] " +
                pal.fg_main + truncate_ascii(e.message, W > 28 ? (W - 28) : 40) + pal.reset;
            emit_line(line);
        }
    }

    // Footer
    emit_line("");
    emit_line(std::string(pal.fg_mut) + repeat_str("\xe2\x94\x80", W) + pal.reset);
    emit_line(
        std::string(pal.fg_main) + "1-4" + pal.fg_dim + " views   " +
        pal.fg_main + "Space" + pal.fg_dim + " freeze   " +
        pal.fg_main + "c" + pal.fg_dim + " clear   " +
        pal.fg_main + "t" + pal.fg_dim + " theme (" + (arc_theme_ ? "Arc Cyan" : "Strata Lime") + ")   " +
        pal.fg_main + "q" + pal.fg_dim + " quit" + pal.reset);
    out << "\x1b[J";  // Clear any leftover rows below footer
    return out.str();
}

}  // namespace iearc::server
