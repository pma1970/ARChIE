#pragma once

#include "model/json_min.hpp"

#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace iearc::json {

inline std::string escape_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

inline std::string stringify(const Value& v) {
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_int()) return std::to_string(v.as_int());
    if (v.is_number()) {
        std::ostringstream oss;
        oss << std::setprecision(15) << v.as_double();
        return oss.str();
    }
    if (v.is_string()) return escape_string(v.as_string());
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (std::size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            out.append(stringify(arr[i]));
        }
        out.push_back(']');
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        const auto& obj = v.as_object();
        bool first = true;
        for (const auto& [k, val] : obj) {
            if (!first) out.push_back(',');
            first = false;
            out.append(escape_string(k));
            out.push_back(':');
            out.append(stringify(val));
        }
        out.push_back('}');
        return out;
    }
    return "null";
}

}  // namespace iearc::json
