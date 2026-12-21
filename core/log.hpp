#pragma once

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace iearc {

enum class LogLevel : int {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
};

inline LogLevel& global_log_level() {
    static LogLevel level = LogLevel::Info;
    return level;
}

inline void set_log_level(LogLevel level) {
    global_log_level() = level;
}

inline const char* log_level_tag(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info:  return "INFO ";
        case LogLevel::Warn:  return "WARN ";
        case LogLevel::Error: return "ERROR";
    }
    return "INFO ";
}

using LogSinkFn = void (*)(LogLevel, std::string_view, std::string_view, void*);

struct LogSinkState {
    std::mutex mu;
    LogSinkFn fn = nullptr;
    void* user_data = nullptr;
    bool mute_console = false;
};

inline LogSinkState& global_log_sink() {
    static LogSinkState state;
    return state;
}

inline void set_log_sink(LogSinkFn fn, void* user_data = nullptr, bool mute_console = false) {
    auto& s = global_log_sink();
    std::lock_guard<std::mutex> lock(s.mu);
    s.fn = fn;
    s.user_data = user_data;
    s.mute_console = mute_console;
}

inline void log_msg(LogLevel level, std::string_view component, std::string_view msg) {
    if (static_cast<int>(level) < static_cast<int>(global_log_level())) {
        return;
    }
    auto& s = global_log_sink();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.fn != nullptr) {
        s.fn(level, component, msg, s.user_data);
    }
    if (!s.mute_console) {
        std::ostream& os = (level == LogLevel::Error || level == LogLevel::Warn) ? std::cerr : std::cout;
        os << "[" << log_level_tag(level) << "][" << component << "] " << msg << "\n";
    }
}

inline std::string format_bytes(std::uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= static_cast<std::uint64_t>(kGiB)) {
        oss << (static_cast<double>(bytes) / kGiB) << " GiB";
    } else if (bytes >= static_cast<std::uint64_t>(kMiB)) {
        oss << (static_cast<double>(bytes) / kMiB) << " MiB";
    } else if (bytes >= static_cast<std::uint64_t>(kKiB)) {
        oss << (static_cast<double>(bytes) / kKiB) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

class ScopedTimer {
public:
    explicit ScopedTimer(std::string label, bool log_on_exit = false)
        : label_(std::move(label)),
          start_(std::chrono::steady_clock::now()),
          log_on_exit_(log_on_exit) {}

    ~ScopedTimer() {
        if (log_on_exit_) {
            std::ostringstream oss;
            oss << label_ << ": " << std::fixed << std::setprecision(3) << elapsed_ms() << " ms";
            log_msg(LogLevel::Info, "timer", oss.str());
        }
    }

    double elapsed_ms() const {
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    std::string label_;
    std::chrono::steady_clock::time_point start_;
    bool log_on_exit_;
};

}  // namespace iearc
