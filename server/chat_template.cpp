#include "server/chat_template.hpp"
#include "server/json_writer.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

namespace iearc::server {

namespace {

std::string extract_content_text(const json::Value* content_v, std::vector<std::string>* image_urls = nullptr) {
    if (!content_v || content_v->is_null()) return "";
    if (content_v->is_string()) return content_v->as_string();
    if (content_v->is_array()) {
        std::string out;
        for (const auto& item : content_v->as_array()) {
            if (item.is_string()) {
                out.append(item.as_string());
            } else if (item.is_object()) {
                const auto* type_v = item.find("type");
                if (type_v && type_v->is_string() && type_v->as_string() == "image_url") {
                    std::string url;
                    if (const auto* iu = item.find("image_url")) {
                        if (iu->is_string()) {
                            url = iu->as_string();
                        } else if (iu->is_object()) {
                            if (const auto* uv = iu->find("url"); uv && uv->is_string()) {
                                url = uv->as_string();
                            }
                        }
                    }
                    if (!url.empty() && image_urls != nullptr) {
                        out.append("<|vision_start|><|image_pad|><|vision_end|>");
                        image_urls->push_back(std::move(url));
                    }
                } else if (const auto* tv = item.find("text"); tv && tv->is_string()) {
                    out.append(tv->as_string());
                }
            }
        }
        return out;
    }
    return "";
}

std::string trim_copy(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

void append_tool_call_xml(std::string& out, const json::Value& tc_val) {
    const json::Value* fn = tc_val.find("function");
    const json::Value& target = (fn && fn->is_object()) ? *fn : tc_val;

    const auto* name_v = target.find("name");
    if (!name_v || !name_v->is_string()) return;

    out.append("<tool_call>\n<function=");
    out.append(name_v->as_string());
    out.append(">\n");

    if (const auto* args_v = target.find("arguments")) {
        json::Value parsed_args;
        const json::Value* args_obj = nullptr;
        if (args_v->is_object()) {
            args_obj = args_v;
        } else if (args_v->is_string() && !args_v->as_string().empty()) {
            try {
                parsed_args = json::parse(args_v->as_string());
                if (parsed_args.is_object()) args_obj = &parsed_args;
            } catch (...) {
            }
        }
        if (args_obj) {
            for (const auto& [k, v] : args_obj->as_object()) {
                out.append("<parameter=");
                out.append(k);
                out.append(">\n");
                if (v.is_string()) {
                    out.append(v.as_string());
                } else {
                    out.append(json::stringify(v));
                }
                out.append("\n</parameter>\n");
            }
        }
    }

    out.append("</function>\n</tool_call>");
}

// ===== Gemma 4 Native Template Helpers (exact match with gemma4 chat_template) =====

std::string to_upper_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return out;
}

std::vector<std::string> sorted_keys(const json::Object& obj) {
    std::vector<std::string> keys;
    keys.reserve(obj.size());
    for (const auto& [k, _] : obj) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    return keys;
}

void append_gemma4_arg(std::string& out, const json::Value& val, bool escape_keys) {
    if (val.is_null()) {
        out.append("null");
    } else if (val.is_string()) {
        out.append("<|\"|>");
        out.append(val.as_string());
        out.append("<|\"|>");
    } else if (val.is_bool()) {
        out.append(val.as_bool() ? "true" : "false");
    } else if (val.is_number()) {
        out.append(json::stringify(val));
    } else if (val.is_array()) {
        out.push_back('[');
        const auto& arr = val.as_array();
        for (std::size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            append_gemma4_arg(out, arr[i], escape_keys);
        }
        out.push_back(']');
    } else if (val.is_object()) {
        out.push_back('{');
        const auto& obj = val.as_object();
        const auto keys = sorted_keys(obj);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) out.push_back(',');
            if (escape_keys) {
                out.append("<|\"|>");
                out.append(keys[i]);
                out.append("<|\"|>");
            } else {
                out.append(keys[i]);
            }
            out.push_back(':');
            append_gemma4_arg(out, obj.at(keys[i]), escape_keys);
        }
        out.push_back('}');
    }
}

void append_gemma4_parameters(std::string& out, const json::Object& props) {
    const auto keys = sorted_keys(props);
    bool first = true;
    for (const auto& key : keys) {
        const auto& v = props.at(key);
        if (!v.is_object()) continue;
        if (!first) out.push_back(',');
        first = false;
        out.append(key);
        out.append(":{");
        bool add_comma = false;
        if (const auto* desc = v.find("description"); desc && desc->is_string() && !desc->as_string().empty()) {
            out.append("description:<|\"|>");
            out.append(desc->as_string());
            out.append("<|\"|>");
            add_comma = true;
        }
        std::string upper_type;
        if (const auto* tv = v.find("type"); tv && tv->is_string()) {
            upper_type = to_upper_ascii(tv->as_string());
        }
        if (upper_type == "STRING") {
            if (const auto* ev = v.find("enum"); ev && ev->is_array() && !ev->as_array().empty()) {
                if (add_comma) out.push_back(',');
                add_comma = true;
                out.append("enum:");
                append_gemma4_arg(out, *ev, true);
            }
        } else if (upper_type == "ARRAY") {
            if (const auto* iv = v.find("items"); iv && iv->is_object() && !iv->as_object().empty()) {
                if (add_comma) out.push_back(',');
                add_comma = true;
                out.append("items:{");
                const auto ikeys = sorted_keys(iv->as_object());
                bool ifirst = true;
                for (const auto& ik : ikeys) {
                    const auto& ival = iv->as_object().at(ik);
                    if (ival.is_null()) continue;
                    if (!ifirst) out.push_back(',');
                    ifirst = false;
                    if (ik == "properties" && ival.is_object()) {
                        out.append("properties:{");
                        append_gemma4_parameters(out, ival.as_object());
                        out.push_back('}');
                    } else if (ik == "required" && ival.is_array()) {
                        out.append("required:[");
                        for (std::size_t ri = 0; ri < ival.as_array().size(); ++ri) {
                            if (ri > 0) out.push_back(',');
                            out.append("<|\"|>");
                            if (ival.as_array()[ri].is_string()) out.append(ival.as_array()[ri].as_string());
                            out.append("<|\"|>");
                        }
                        out.push_back(']');
                    } else if (ik == "type" && ival.is_string()) {
                        out.append("type:<|\"|>");
                        out.append(to_upper_ascii(ival.as_string()));
                        out.append("<|\"|>");
                    } else {
                        out.append(ik);
                        out.push_back(':');
                        append_gemma4_arg(out, ival, true);
                    }
                }
                out.push_back('}');
            }
        }
        if (const auto* nv = v.find("nullable"); nv && nv->is_bool() && nv->as_bool()) {
            if (add_comma) out.push_back(',');
            add_comma = true;
            out.append("nullable:true");
        }
        if (upper_type == "OBJECT") {
            if (const auto* subp = v.find("properties"); subp && subp->is_object()) {
                if (add_comma) out.push_back(',');
                add_comma = true;
                out.append("properties:{");
                append_gemma4_parameters(out, subp->as_object());
                out.push_back('}');
            }
            if (const auto* req = v.find("required"); req && req->is_array() && !req->as_array().empty()) {
                if (add_comma) out.push_back(',');
                add_comma = true;
                out.append("required:[");
                for (std::size_t ri = 0; ri < req->as_array().size(); ++ri) {
                    if (ri > 0) out.push_back(',');
                    out.append("<|\"|>");
                    if (req->as_array()[ri].is_string()) out.append(req->as_array()[ri].as_string());
                    out.append("<|\"|>");
                }
                out.push_back(']');
            }
        }
        if (!upper_type.empty()) {
            if (add_comma) out.push_back(',');
            out.append("type:<|\"|>");
            out.append(upper_type);
            out.append("<|\"|>");
        }
        out.push_back('}');
    }
}

void append_gemma4_tool_declaration(std::string& out, const json::Value& tool_val) {
    const json::Value* fn = tool_val.find("function");
    const json::Value& target = (fn && fn->is_object()) ? *fn : tool_val;
    const auto* name_v = target.find("name");
    if (!name_v || !name_v->is_string()) return;

    out.append("<|tool>declaration:");
    out.append(name_v->as_string());
    out.append("{description:<|\"|>");
    if (const auto* desc = target.find("description"); desc && desc->is_string()) {
        out.append(desc->as_string());
    }
    out.append("<|\"|>");

    if (const auto* params = target.find("parameters"); params && params->is_object() && !params->as_object().empty()) {
        out.append(",parameters:{");
        if (const auto* props = params->find("properties"); props && props->is_object() && !props->as_object().empty()) {
            out.append("properties:{");
            append_gemma4_parameters(out, props->as_object());
            out.append("},");
        }
        if (const auto* req = params->find("required"); req && req->is_array() && !req->as_array().empty()) {
            out.append("required:[");
            for (std::size_t i = 0; i < req->as_array().size(); ++i) {
                if (i > 0) out.push_back(',');
                out.append("<|\"|>");
                if (req->as_array()[i].is_string()) out.append(req->as_array()[i].as_string());
                out.append("<|\"|>");
            }
            out.append("],");
        }
        std::string ptype = "OBJECT";
        if (const auto* pt = params->find("type"); pt && pt->is_string()) {
            ptype = to_upper_ascii(pt->as_string());
        }
        out.append("type:<|\"|>");
        out.append(ptype);
        out.append("<|\"|>}");
    }
    out.append("}<tool|>");
}

void append_gemma4_tool_call(std::string& out, const json::Value& tc_val) {
    const json::Value* fn = tc_val.find("function");
    const json::Value& target = (fn && fn->is_object()) ? *fn : tc_val;
    const auto* name_v = target.find("name");
    if (!name_v || !name_v->is_string()) return;

    out.append("<|tool_call>call:");
    out.append(name_v->as_string());
    out.push_back('{');
    if (const auto* args_v = target.find("arguments")) {
        json::Value parsed_args;
        const json::Value* args_obj = nullptr;
        if (args_v->is_object()) {
            args_obj = args_v;
        } else if (args_v->is_string() && !args_v->as_string().empty()) {
            try {
                parsed_args = json::parse(args_v->as_string());
                if (parsed_args.is_object()) args_obj = &parsed_args;
            } catch (...) {
            }
        }
        if (args_obj) {
            const auto keys = sorted_keys(args_obj->as_object());
            for (std::size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out.push_back(',');
                out.append(keys[i]);
                out.push_back(':');
                append_gemma4_arg(out, args_obj->as_object().at(keys[i]), false);
            }
        }
    }
    out.append("}<tool_call|>");
}

void append_gemma4_tool_response(std::string& out, std::string_view tool_name, std::string_view body) {
    out.append("<|tool_response>response:");
    out.append(tool_name.empty() ? std::string_view("unknown") : tool_name);
    out.push_back('{');
    // If body is a JSON object, emit its keys directly; else wrap as {value:<|"|>body<|"|>}
    const std::string trimmed = trim_copy(body);
    bool emitted_obj = false;
    if (!trimmed.empty() && trimmed.front() == '{' && trimmed.back() == '}') {
        try {
            const json::Value parsed = json::parse(trimmed);
            if (parsed.is_object()) {
                const auto keys = sorted_keys(parsed.as_object());
                for (std::size_t i = 0; i < keys.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out.append(keys[i]);
                    out.push_back(':');
                    append_gemma4_arg(out, parsed.as_object().at(keys[i]), false);
                }
                emitted_obj = true;
            }
        } catch (...) {
        }
    }
    if (!emitted_obj) {
        out.append("value:<|\"|>");
        out.append(body);
        out.append("<|\"|>");
    }
    out.append("}<tool_response|>");
}

std::string strip_gemma4_thinking(std::string_view text) {
    std::string out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t open = text.find("<|channel>", pos);
        if (open == std::string_view::npos) {
            out.append(text.substr(pos));
            break;
        }
        out.append(text.substr(pos, open - pos));
        const std::size_t close = text.find("<channel|>", open);
        if (close == std::string_view::npos) break;
        pos = close + std::string_view("<channel|>").size();
    }
    return trim_copy(out);
}

RenderedChatPrompt render_gemma4_chat_prompt(
    const std::vector<json::Value>& msgs,
    const json::Value* tools_v,
    bool has_tools,
    bool enable_thinking,
    const std::string& first_sys,
    std::size_t start_idx) {
    RenderedChatPrompt res;
    std::string& p = res.full_prompt;

    p.append("<bos>");
    if (enable_thinking || has_tools || !first_sys.empty()) {
        p.append("<|turn>system\n");
        if (enable_thinking) {
            p.append("<|think|>\n");
        }
        if (!first_sys.empty()) {
            p.append(first_sys);
        }
        if (has_tools) {
            for (const auto& tool : tools_v->as_array()) {
                append_gemma4_tool_declaration(p, tool);
            }
        }
        p.append("<turn|>\n");
        res.system_prefix = p;
    }

    std::string prev_non_tool_role;
    std::string last_msg_type;  // "", "tool_call", "tool_response"

    for (std::size_t i = start_idx; i < msgs.size(); ++i) {
        if (!msgs[i].is_object()) continue;
        const auto* role_v = msgs[i].find("role");
        if (!role_v || !role_v->is_string()) continue;
        const std::string& role = role_v->as_string();
        if (role == "tool") continue;  // Consumed by preceding assistant turn

        last_msg_type.clear();
        const std::string gemma_role = (role == "assistant") ? "model" : ((role == "developer") ? "system" : role);
        const bool continue_same_model = (gemma_role == "model" && prev_non_tool_role == "assistant");
        if (!continue_same_model) {
            p.append("<|turn>");
            p.append(gemma_role);
            p.push_back('\n');
        }

        bool emitted_tool_response = false;
        const auto* tcs = msgs[i].find("tool_calls");
        const bool has_tcs = (tcs && tcs->is_array() && !tcs->as_array().empty());
        if (has_tcs) {
            for (const auto& tc : tcs->as_array()) {
                append_gemma4_tool_call(p, tc);
            }
            last_msg_type = "tool_call";

            // Forward-scan consecutive role=="tool" messages and embed inside same model turn
            for (std::size_t k = i + 1; k < msgs.size(); ++k) {
                if (!msgs[k].is_object()) break;
                const auto* kr = msgs[k].find("role");
                if (!kr || !kr->is_string() || kr->as_string() != "tool") break;

                std::string tname = "unknown";
                if (const auto* nv = msgs[k].find("name"); nv && nv->is_string() && !nv->as_string().empty()) {
                    tname = nv->as_string();
                }
                if (const auto* tid_v = msgs[k].find("tool_call_id"); tid_v && tid_v->is_string()) {
                    for (const auto& tc : tcs->as_array()) {
                        if (const auto* idv = tc.find("id"); idv && idv->is_string() && idv->as_string() == tid_v->as_string()) {
                            const json::Value* fn = tc.find("function");
                            const json::Value& tgt = (fn && fn->is_object()) ? *fn : tc;
                            if (const auto* fnm = tgt.find("name"); fnm && fnm->is_string()) {
                                tname = fnm->as_string();
                            }
                            break;
                        }
                    }
                }
                const std::string tbody = extract_content_text(msgs[k].find("content"));
                append_gemma4_tool_response(p, tname, tbody);
                emitted_tool_response = true;
                last_msg_type = "tool_response";
            }
        }

        const std::string raw_content = extract_content_text(msgs[i].find("content"));
        const std::string content = (gemma_role == "model") ? strip_gemma4_thinking(raw_content) : trim_copy(raw_content);
        if (!content.empty()) {
            p.append(content);
        }

        // Find next non-tool message role
        std::string next_nt_role;
        for (std::size_t j = i + 1; j < msgs.size(); ++j) {
            if (!msgs[j].is_object()) continue;
            const auto* jr = msgs[j].find("role");
            if (jr && jr->is_string() && jr->as_string() != "tool") {
                next_nt_role = jr->as_string();
                break;
            }
        }
        const bool continues_into_next =
            (gemma_role == "model" && next_nt_role == "assistant" && (!has_tcs || emitted_tool_response));

        if (last_msg_type == "tool_call" && !emitted_tool_response) {
            p.append("<|tool_response>");
        } else if (continues_into_next) {
            // Leave turn open
        } else if (!(emitted_tool_response && content.empty() && next_nt_role.empty())) {
            p.append("<turn|>\n");
        }

        prev_non_tool_role = role;
    }

    // Everything rendered up to the trailing model generation prompt is an exact prefix of the next turn!
    res.conversation_prefix = p;

    if (last_msg_type != "tool_response" && last_msg_type != "tool_call") {
        p.append("<|turn>model\n");
        if (!enable_thinking) {
            p.append("<|channel>thought\n<channel|>");
        }
        res.starts_in_thinking = false;
    } else if (last_msg_type == "tool_response" && enable_thinking) {
        p.append("<|channel>thought\n");
        res.starts_in_thinking = true;
    } else {
        res.starts_in_thinking = false;
    }

    return res;
}

// ===== OpenAI GPT-OSS Harmony Template Helpers (exact match with gpt-oss chat_template) =====

std::string render_harmony_ts_type(const json::Value& spec) {
    if (!spec.is_object()) return "any";
    const auto* tv = spec.find("type");
    const bool nullable = (spec.find("nullable") && spec.find("nullable")->is_bool() && spec.find("nullable")->as_bool());
    std::string out = "any";
    if (tv && tv->is_string()) {
        const std::string& t = tv->as_string();
        if (t == "string") {
            if (const auto* ev = spec.find("enum"); ev && ev->is_array() && !ev->as_array().empty()) {
                out.clear();
                for (std::size_t i = 0; i < ev->as_array().size(); ++i) {
                    if (i > 0) out.append(" | ");
                    out.push_back('"');
                    if (ev->as_array()[i].is_string()) out.append(ev->as_array()[i].as_string());
                    else out.append(json::stringify(ev->as_array()[i]));
                    out.push_back('"');
                }
                return out;
            }
            out = "string";
        } else if (t == "number" || t == "integer") {
            out = "number";
        } else if (t == "boolean") {
            out = "boolean";
        } else if (t == "array") {
            if (const auto* items = spec.find("items"); items && items->is_object()) {
                const std::string inner = render_harmony_ts_type(*items);
                out = (inner.size() > 50) ? "any[]" : (inner + "[]");
            } else {
                out = "any[]";
            }
        } else if (t == "object") {
            if (const auto* props = spec.find("properties"); props && props->is_object() && !props->as_object().empty()) {
                out = "{ ";
                std::vector<std::string> req;
                if (const auto* rv = spec.find("required"); rv && rv->is_array()) {
                    for (const auto& r : rv->as_array()) {
                        if (r.is_string()) req.push_back(r.as_string());
                    }
                }
                bool first = true;
                for (const auto& [k, v] : props->as_object()) {
                    if (!first) out.append(", ");
                    first = false;
                    out.append(k);
                    if (std::find(req.begin(), req.end(), k) == req.end()) out.push_back('?');
                    out.append(": ");
                    out.append(render_harmony_ts_type(v));
                }
                out.append(" }");
            } else {
                out = "object";
            }
        }
    } else if (tv && tv->is_array() && !tv->as_array().empty()) {
        out.clear();
        for (std::size_t i = 0; i < tv->as_array().size(); ++i) {
            if (i > 0) out.append(" | ");
            if (tv->as_array()[i].is_string()) out.append(tv->as_array()[i].as_string());
        }
    }
    if (nullable && out.find("null") == std::string::npos) {
        out.append(" | null");
    }
    return out;
}

void append_harmony_tools_namespace(std::string& p, const json::Array& tools) {
    p.append("## functions\n\nnamespace functions {\n\n");
    for (const auto& tool : tools) {
        const json::Value* fn = tool.find("function");
        const json::Value& t = (fn && fn->is_object()) ? *fn : tool;
        const auto* name_v = t.find("name");
        if (!name_v || !name_v->is_string()) continue;
        if (const auto* desc = t.find("description"); desc && desc->is_string() && !desc->as_string().empty()) {
            std::string d = trim_copy(desc->as_string());
            for (char& ch : d) {
                if (ch == '\n' || ch == '\r') ch = ' ';
            }
            p.append("// ");
            p.append(d);
            p.push_back('\n');
        }
        p.append("type ");
        p.append(name_v->as_string());
        p.append(" = ");
        const auto* params = t.find("parameters");
        const auto* props = (params && params->is_object()) ? params->find("properties") : nullptr;
        if (props && props->is_object() && !props->as_object().empty()) {
            std::vector<std::string> req;
            if (const auto* rv = params->find("required"); rv && rv->is_array()) {
                for (const auto& r : rv->as_array()) {
                    if (r.is_string()) req.push_back(r.as_string());
                }
            }
            p.append("(_: {\n");
            for (const auto& [pname, pspec] : props->as_object()) {
                if (pspec.is_object()) {
                    if (const auto* pd = pspec.find("description"); pd && pd->is_string() && !pd->as_string().empty()) {
                        std::string ds = trim_copy(pd->as_string());
                        for (char& ch : ds) {
                            if (ch == '\n' || ch == '\r') ch = ' ';
                        }
                        p.append("// ");
                        p.append(ds);
                        p.push_back('\n');
                    }
                }
                p.append(pname);
                if (std::find(req.begin(), req.end(), pname) == req.end()) {
                    p.push_back('?');
                }
                p.append(": ");
                p.append(render_harmony_ts_type(pspec));
                if (pspec.is_object()) {
                    if (const auto* dv = pspec.find("default"); dv && !dv->is_null()) {
                        p.append(", // default: ");
                        p.append(json::stringify(*dv));
                    }
                }
                p.append(",\n");
            }
            p.append("}) => any;\n\n");
        } else {
            p.append("() => any;\n\n");
        }
    }
    p.append("} // namespace functions");
}

RenderedChatPrompt render_gpt_oss_chat_prompt(
    const std::vector<json::Value>& msgs,
    const json::Value* tools_v,
    bool has_tools,
    bool enable_thinking,
    const std::string& resolved_effort,
    const std::string& first_sys,
    std::size_t start_idx) {
    RenderedChatPrompt res;
    std::string& p = res.full_prompt;

    const std::string harmony_effort =
        (resolved_effort == "low" || resolved_effort == "medium" || resolved_effort == "high")
            ? resolved_effort
            : (enable_thinking ? "medium" : "low");

    p.append("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
             "Knowledge cutoff: 2024-06\n"
             "Current date: 2026-12-22\n\n"
             "Reasoning: ");
    p.append(harmony_effort);
    p.append("\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.");
    if (has_tools) {
        p.append("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    p.append("<|end|>");

    if (!first_sys.empty() || has_tools) {
        p.append("<|start|>developer<|message|>");
        if (!first_sys.empty()) {
            p.append("# Instructions\n\n");
            p.append(first_sys);
        }
        if (has_tools) {
            if (!first_sys.empty()) p.append("\n\n");
            p.append("# Tools\n\n");
            append_harmony_tools_namespace(p, tools_v->as_array());
        }
        p.append("<|end|>");
    }
    res.system_prefix = p;

    std::string last_tool_name;
    std::vector<std::pair<std::string, std::string>> call_id_to_name;

    for (std::size_t i = start_idx; i < msgs.size(); ++i) {
        if (!msgs[i].is_object()) continue;
        const auto* role_v = msgs[i].find("role");
        if (!role_v || !role_v->is_string()) continue;
        const std::string& role = role_v->as_string();
        const std::string content = extract_content_text(msgs[i].find("content"));

        if (role == "system" || role == "developer") {
            p.append("<|start|>developer<|message|>");
            p.append(content);
            p.append("<|end|>");
        } else if (role == "user") {
            p.append("<|start|>user<|message|>");
            p.append(content);
            p.append("<|end|>");
        } else if (role == "assistant") {
            const auto* tcs = msgs[i].find("tool_calls");
            if (tcs && tcs->is_array() && !tcs->as_array().empty()) {
                // Retain analysis CoT before tool call only if no later non-tool assistant final turn exists
                bool future_final = false;
                for (std::size_t j = i + 1; j < msgs.size(); ++j) {
                    if (!msgs[j].is_object()) continue;
                    const auto* jr = msgs[j].find("role");
                    const auto* jtcs = msgs[j].find("tool_calls");
                    if (jr && jr->is_string() && jr->as_string() == "assistant" &&
                        (!jtcs || !jtcs->is_array() || jtcs->as_array().empty())) {
                        future_final = true;
                        break;
                    }
                }
                std::string reasoning_txt;
                if (const auto* rv = msgs[i].find("reasoning_content"); rv && rv->is_string()) {
                    reasoning_txt = rv->as_string();
                } else if (const auto* tv = msgs[i].find("thinking"); tv && tv->is_string()) {
                    reasoning_txt = tv->as_string();
                }
                if (!future_final) {
                    const std::string& analysis_body = !reasoning_txt.empty() ? reasoning_txt : content;
                    if (!analysis_body.empty()) {
                        p.append("<|start|>assistant<|channel|>analysis<|message|>");
                        p.append(analysis_body);
                        p.append("<|end|>");
                    }
                }
                for (const auto& tc_val : tcs->as_array()) {
                    const json::Value* fn = tc_val.find("function");
                    const json::Value& target = (fn && fn->is_object()) ? *fn : tc_val;
                    const auto* name_v = target.find("name");
                    if (!name_v || !name_v->is_string()) continue;
                    const std::string& fn_name = name_v->as_string();
                    last_tool_name = fn_name;
                    if (const auto* idv = tc_val.find("id"); idv && idv->is_string()) {
                        call_id_to_name.emplace_back(idv->as_string(), fn_name);
                    }
                    p.append("<|start|>assistant to=functions.");
                    p.append(fn_name);
                    p.append("<|channel|>commentary json<|message|>");
                    if (const auto* av = target.find("arguments")) {
                        if (av->is_string()) p.append(av->as_string());
                        else p.append(json::stringify(*av));
                    } else {
                        p.append("{}");
                    }
                    p.append("<|call|>");
                }
            } else {
                p.append("<|start|>assistant<|channel|>final<|message|>");
                p.append(content);
                p.append("<|end|>");
                last_tool_name.clear();
            }
        } else if (role == "tool") {
            std::string tname;
            if (const auto* nv = msgs[i].find("name"); nv && nv->is_string() && !nv->as_string().empty()) {
                tname = nv->as_string();
            }
            if (tname.empty()) {
                if (const auto* cid = msgs[i].find("tool_call_id"); cid && cid->is_string()) {
                    for (auto it = call_id_to_name.rbegin(); it != call_id_to_name.rend(); ++it) {
                        if (it->first == cid->as_string()) {
                            tname = it->second;
                            break;
                        }
                    }
                }
            }
            if (tname.empty()) tname = !last_tool_name.empty() ? last_tool_name : "unknown";
            p.append("<|start|>functions.");
            p.append(tname);
            p.append(" to=assistant<|channel|>commentary<|message|>");
            p.append(content);
            p.append("<|end|>");
        }
    }

    res.conversation_prefix = p;
    p.append("<|start|>assistant");
    if (!enable_thinking) {
        p.append("<|channel|>final<|message|>");
    }
    res.starts_in_thinking = false;
    return res;
}

// ===== GLM-4.7-Flash Native Chat/Tool Template (exact match with GGUF chat_template) =====

RenderedChatPrompt render_glm4_chat_prompt(
    const std::vector<json::Value>& msgs,
    const json::Value* tools_v,
    bool has_tools,
    bool enable_thinking,
    const std::string& first_sys,
    std::size_t start_idx) {
    RenderedChatPrompt res;
    std::string& p = res.full_prompt;

    p.append("[gMASK]<sop>");
    if (has_tools) {
        p.append("<|system|>\n# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>");
        for (const auto& tool : tools_v->as_array()) {
            p.push_back('\n');
            p.append(json::stringify(tool));
        }
        p.append("\n</tools>\n\n"
                 "For each function call, output the function name and arguments within the following XML format:\n"
                 "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
                 "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>");
    }
    if (!first_sys.empty()) {
        p.append("<|system|>");
        p.append(first_sys);
    }
    res.system_prefix = p;

    std::size_t last_user_idx = 0;
    bool has_user = false;
    for (std::size_t i = start_idx; i < msgs.size(); ++i) {
        if (!msgs[i].is_object()) continue;
        if (const auto* r = msgs[i].find("role"); r && r->is_string() && r->as_string() == "user") {
            last_user_idx = i;
            has_user = true;
        }
    }

    for (std::size_t i = start_idx; i < msgs.size(); ++i) {
        if (!msgs[i].is_object()) continue;
        const auto* role_v = msgs[i].find("role");
        if (!role_v || !role_v->is_string()) continue;
        const std::string& role = role_v->as_string();
        const std::string content = extract_content_text(msgs[i].find("content"));

        if (role == "system" || role == "developer") {
            p.append("<|system|>");
            p.append(content);
        } else if (role == "user") {
            p.append("<|user|>");
            p.append(content);
        } else if (role == "assistant") {
            p.append("<|assistant|>");
            std::string reasoning;
            if (const auto* rv = msgs[i].find("reasoning_content"); rv && rv->is_string()) {
                reasoning = trim_copy(rv->as_string());
            }
            if (has_user && i > last_user_idx && !reasoning.empty()) {
                p.append("<think>");
                p.append(reasoning);
                p.append("</think>");
            } else {
                p.append("</think>");
            }
            const std::string ctrim = trim_copy(content);
            if (!ctrim.empty()) {
                p.append(ctrim);
            }
            if (const auto* tcs = msgs[i].find("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc_val : tcs->as_array()) {
                    const json::Value* fn = tc_val.find("function");
                    const json::Value& tgt = (fn && fn->is_object()) ? *fn : tc_val;
                    const auto* nv = tgt.find("name");
                    if (!nv || !nv->is_string()) continue;
                    p.append("<tool_call>");
                    p.append(nv->as_string());
                    if (const auto* av = tgt.find("arguments")) {
                        json::Value parsed;
                        const json::Value* obj = nullptr;
                        if (av->is_object()) obj = av;
                        else if (av->is_string() && !av->as_string().empty()) {
                            try {
                                parsed = json::parse(av->as_string());
                                if (parsed.is_object()) obj = &parsed;
                            } catch (...) {}
                        }
                        if (obj) {
                            for (const auto& [k, v] : obj->as_object()) {
                                p.append("<arg_key>");
                                p.append(k);
                                p.append("</arg_key><arg_value>");
                                if (v.is_string()) p.append(v.as_string());
                                else p.append(json::stringify(v));
                                p.append("</arg_value>");
                            }
                        }
                    }
                    p.append("</tool_call>");
                }
            }
        } else if (role == "tool") {
            const bool prev_is_tool = (i > start_idx && msgs[i - 1].is_object() &&
                                       msgs[i - 1].find("role") &&
                                       msgs[i - 1].find("role")->as_string() == "tool");
            if (!prev_is_tool) {
                p.append("<|observation|>");
            }
            p.append("<tool_response>");
            p.append(content);
            p.append("</tool_response>");
        }
    }

    res.conversation_prefix = p;
    p.append("<|assistant|>");
    if (enable_thinking) {
        p.append("<think>");
        res.starts_in_thinking = true;
    } else {
        p.append("</think>");
        res.starts_in_thinking = false;
    }
    return res;
}

}  // namespace

void append_qwen3_coder_tool_xml(std::string& p, const json::Value& tool) {
    const json::Value* fn = tool.find("function");
    const json::Value& t = (fn && fn->is_object()) ? *fn : tool;
    const auto* name_v = t.find("name");
    if (!name_v || !name_v->is_string()) return;

    p.append("\n<function>\n<name>");
    p.append(name_v->as_string());
    p.append("</name>");
    if (const auto* desc = t.find("description"); desc && desc->is_string()) {
        p.append("\n<description>");
        p.append(trim_copy(desc->as_string()));
        p.append("</description>");
    }
    p.append("\n<parameters>");
    if (const auto* params = t.find("parameters"); params && params->is_object()) {
        if (const auto* props = params->find("properties"); props && props->is_object()) {
            for (const auto& [pname, pval] : props->as_object()) {
                p.append("\n<parameter>\n<name>");
                p.append(pname);
                p.append("</name>");
                if (pval.is_object()) {
                    if (const auto* tv = pval.find("type"); tv && tv->is_string()) {
                        p.append("\n<type>");
                        p.append(tv->as_string());
                        p.append("</type>");
                    }
                    if (const auto* dv = pval.find("description"); dv && dv->is_string()) {
                        p.append("\n<description>");
                        p.append(trim_copy(dv->as_string()));
                        p.append("</description>");
                    }
                    if (const auto* ev = pval.find("enum"); ev && ev->is_array() && !ev->as_array().empty()) {
                        p.append("\n<enum>[");
                        for (std::size_t i = 0; i < ev->as_array().size(); ++i) {
                            if (i > 0) p.append(", ");
                            if (ev->as_array()[i].is_string()) {
                                p.push_back('`');
                                p.append(ev->as_array()[i].as_string());
                                p.push_back('`');
                            } else {
                                p.append(json::stringify(ev->as_array()[i]));
                            }
                        }
                        p.append("]</enum>");
                    }
                }
                p.append("\n</parameter>");
            }
        }
        if (const auto* req = params->find("required"); req && req->is_array() && !req->as_array().empty()) {
            p.append("\n<required>[");
            for (std::size_t i = 0; i < req->as_array().size(); ++i) {
                if (i > 0) p.append(", ");
                if (req->as_array()[i].is_string()) {
                    p.push_back('`');
                    p.append(req->as_array()[i].as_string());
                    p.push_back('`');
                } else {
                    p.append(json::stringify(req->as_array()[i]));
                }
            }
            p.append("]</required>");
        }
    }
    p.append("\n</parameters>\n</function>");
}

std::string to_lower_ascii_ct(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool parse_effort_level(std::string_view raw, bool& out_enable, int& out_budget, std::string& out_norm) {
    const std::string low = to_lower_ascii_ct(trim_copy(raw));
    if (low == "off" || low == "none" || low == "disabled" || low == "false" || low == "0") {
        out_enable = false;
        out_budget = 0;
        out_norm = "off";
        return true;
    }
    if (low == "minimal" || low == "low") {
        out_enable = true;
        out_budget = 512;
        out_norm = "low";
        return true;
    }
    if (low == "medium" || low == "mid" || low == "default" || low == "auto") {
        out_enable = true;
        out_budget = 2048;
        out_norm = "medium";
        return true;
    }
    if (low == "high" || low == "xhigh" || low == "max") {
        out_enable = true;
        out_budget = -1;
        out_norm = "high";
        return true;
    }
    return false;
}

RenderedChatPrompt render_qwen35_chat_prompt(
    const json::Value& request_obj,
    bool default_enable_thinking,
    bool is_qwen4,
    const std::string& default_system_prompt,
    bool is_gemma4,
    bool is_qwen3_coder,
    const std::string& default_reasoning_effort,
    bool is_gpt_oss,
    bool is_glm4,
    bool is_nemotron) {
    const auto* msgs_v = request_obj.find("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->as_array().empty()) {
        throw std::invalid_argument("Request JSON missing non-empty 'messages' array.");
    }
    const auto& msgs = msgs_v->as_array();

    // 1. Initialize from server defaults (guaranteed fallback if client omits reasoning_effort)
    bool enable_thinking = default_enable_thinking;
    int thinking_budget = enable_thinking ? 2048 : 0;
    std::string resolved_effort = enable_thinking ? "medium" : "off";
    if (!default_reasoning_effort.empty()) {
        parse_effort_level(default_reasoning_effort, enable_thinking, thinking_budget, resolved_effort);
    }
    if (!default_enable_thinking) {
        enable_thinking = false;
        thinking_budget = 0;
        resolved_effort = "off";
    }

    // 2. Per-request boolean enable_thinking overrides (Pi qwen-chat-template / vLLM)
    auto apply_bool_think = [&](bool v) {
        if (!v) {
            enable_thinking = false;
            thinking_budget = 0;
            resolved_effort = "off";
        } else if (!enable_thinking) {
            enable_thinking = true;
            thinking_budget = 2048;
            resolved_effort = "medium";
        }
    };
    if (const auto* ctk = request_obj.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->find("enable_thinking"); et && et->is_bool()) {
            apply_bool_think(et->as_bool());
        }
    }
    if (const auto* et = request_obj.find("enable_thinking"); et && et->is_bool()) {
        apply_bool_think(et->as_bool());
    }

    // 3. Per-request OpenAI / OpenCode / Pi `reasoning_effort` (and `reasoning.effort` / `reasoningEffort`)
    if (const auto* re = request_obj.find("reasoning_effort"); re && re->is_string()) {
        parse_effort_level(re->as_string(), enable_thinking, thinking_budget, resolved_effort);
    } else if (const auto* re2 = request_obj.find("reasoningEffort"); re2 && re2->is_string()) {
        parse_effort_level(re2->as_string(), enable_thinking, thinking_budget, resolved_effort);
    } else if (const auto* robj = request_obj.find("reasoning"); robj && robj->is_object()) {
        if (const auto* eff = robj->find("effort"); eff && eff->is_string()) {
            parse_effort_level(eff->as_string(), enable_thinking, thinking_budget, resolved_effort);
        }
        if (const auto* mt = robj->find("max_tokens"); mt && mt->is_number()) {
            const int b = static_cast<int>(mt->as_int());
            if (b <= 0) {
                enable_thinking = false;
                thinking_budget = 0;
                resolved_effort = "off";
            } else {
                enable_thinking = true;
                thinking_budget = b;
            }
        }
    }
    if (const auto* tb = request_obj.find("thinking_budget"); tb && tb->is_number()) {
        const int b = static_cast<int>(tb->as_int());
        if (b <= 0) {
            enable_thinking = false;
            thinking_budget = 0;
            resolved_effort = "off";
        } else {
            enable_thinking = true;
            thinking_budget = b;
        }
    }

    if (is_qwen3_coder) {
        enable_thinking = false;
        thinking_budget = 0;
        resolved_effort = "off";
    }

    const auto* tools_v = request_obj.find("tools");
    const bool has_tools = (tools_v && tools_v->is_array() && !tools_v->as_array().empty());

    // Collect leading system/developer message if present (else optional server fallback)
    std::string first_sys;
    std::size_t start_idx = 0;
    if (!msgs.empty() && msgs[0].is_object()) {
        if (const auto* role_v = msgs[0].find("role");
            role_v && role_v->is_string() &&
            (role_v->as_string() == "system" || role_v->as_string() == "developer")) {
            first_sys = trim_copy(extract_content_text(msgs[0].find("content")));
            start_idx = 1;
        }
    }
    if (first_sys.empty() && !default_system_prompt.empty()) {
        first_sys = trim_copy(default_system_prompt);
    }

    if (is_glm4) {
        RenderedChatPrompt zres = render_glm4_chat_prompt(
            msgs, tools_v, has_tools, enable_thinking, first_sys, start_idx);
        zres.thinking_enabled = enable_thinking;
        zres.thinking_budget_tokens = thinking_budget;
        zres.resolved_effort = resolved_effort;
        return zres;
    }
    if (is_gpt_oss) {
        RenderedChatPrompt hres = render_gpt_oss_chat_prompt(
            msgs, tools_v, has_tools, enable_thinking, resolved_effort, first_sys, start_idx);
        hres.thinking_enabled = enable_thinking;
        hres.thinking_budget_tokens = thinking_budget;
        hres.resolved_effort = resolved_effort;
        return hres;
    }
    if (is_gemma4) {
        RenderedChatPrompt gres = render_gemma4_chat_prompt(msgs, tools_v, has_tools, enable_thinking, first_sys, start_idx);
        gres.thinking_enabled = enable_thinking;
        gres.thinking_budget_tokens = thinking_budget;
        gres.resolved_effort = resolved_effort;
        return gres;
    }

    RenderedChatPrompt res;
    res.thinking_enabled = enable_thinking;
    res.thinking_budget_tokens = thinking_budget;
    res.resolved_effort = resolved_effort;
    std::string& p = res.full_prompt;

    if (has_tools) {
        p.append("<|im_start|>system\n");
        if (is_qwen3_coder || is_nemotron) {
            if (!first_sys.empty()) {
                p.append(first_sys);
                p.append(is_nemotron ? "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
                                     : "\n\nYou have access to the following functions:\n\n<tools>");
            } else if (is_nemotron) {
                p.append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            } else {
                p.append("You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks."
                         "\n\nYou have access to the following functions:\n\n<tools>");
            }
            for (const auto& tool : tools_v->as_array()) {
                append_qwen3_coder_tool_xml(p, tool);
            }
            p.append("\n</tools>\n\n");
            p.append("If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                     "<tool_call>\n"
                     "<function=example_function_name>\n"
                     "<parameter=example_parameter_1>\n"
                     "value_1\n"
                     "</parameter>\n"
                     "<parameter=example_parameter_2>\n"
                     "This is the value for the second parameter\n"
                     "that can span\n"
                     "multiple lines\n"
                     "</parameter>\n"
                     "</function>\n"
                     "</tool_call>\n\n"
                     "<IMPORTANT>\n"
                     "Reminder:\n"
                     "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                     "- Required parameters MUST be specified\n"
                     "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                     "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                     "</IMPORTANT>");
            p.append("<|im_end|>\n");
            res.system_prefix = p;
        } else {
            p.append("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for (const auto& tool : tools_v->as_array()) {
                p.push_back('\n');
                p.append(json::stringify(tool));
            }
            p.append("\n</tools>\n\n");
            p.append("If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                     "<tool_call>\n"
                     "<function=example_function_name>\n"
                     "<parameter=example_parameter_1>\n"
                     "value_1\n"
                     "</parameter>\n"
                     "<parameter=example_parameter_2>\n"
                     "This is the value for the second parameter\n"
                     "that can span\n"
                     "multiple lines\n"
                     "</parameter>\n"
                     "</function>\n"
                     "</tool_call>\n\n"
                     "<IMPORTANT>\n"
                     "Reminder:\n"
                     "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                     "- Required parameters MUST be specified\n"
                     "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                     "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                     "</IMPORTANT>");
            if (!first_sys.empty()) {
                p.append("\n\n");
                p.append(first_sys);
            }
            p.append("<|im_end|>\n");
            res.system_prefix = p;
        }
    } else if (!first_sys.empty()) {
        p.append("<|im_start|>system\n");
        p.append(first_sys);
        p.append("<|im_end|>\n");
        res.system_prefix = p;
    }

    for (std::size_t i = start_idx; i < msgs.size(); ++i) {
        if (!msgs[i].is_object()) continue;
        const auto* role_v = msgs[i].find("role");
        if (!role_v || !role_v->is_string()) continue;
        const std::string& role = role_v->as_string();
        const std::string content = trim_copy(extract_content_text(msgs[i].find("content"), &res.image_urls));

        if (role == "system" || role == "developer") {
            p.append("<|im_start|>system\n");
            p.append(content);
            p.append("<|im_end|>\n");
        } else if (role == "user") {
            p.append("<|im_start|>user\n");
            p.append(content);
            p.append("<|im_end|>\n");
        } else if (role == "assistant") {
            p.append("<|im_start|>assistant\n");
            if (!content.empty()) {
                p.append(content);
            }
            if (const auto* tcs = msgs[i].find("tool_calls"); tcs && tcs->is_array() && !tcs->as_array().empty()) {
                const auto& tc_arr = tcs->as_array();
                for (std::size_t j = 0; j < tc_arr.size(); ++j) {
                    if (j == 0 && !content.empty()) {
                        p.append("\n\n");
                    } else if (j > 0) {
                        p.push_back('\n');
                    }
                    append_tool_call_xml(p, tc_arr[j]);
                }
            }
            p.append("<|im_end|>\n");
        } else if (role == "tool") {
            // Group consecutive tool responses inside a single <|im_start|>user turn
            const bool prev_is_tool = (i > start_idx && msgs[i - 1].is_object() &&
                                       msgs[i - 1].find("role") &&
                                       msgs[i - 1].find("role")->as_string() == "tool");
            const bool next_is_tool = (i + 1 < msgs.size() && msgs[i + 1].is_object() &&
                                       msgs[i + 1].find("role") &&
                                       msgs[i + 1].find("role")->as_string() == "tool");
            if (!prev_is_tool) {
                p.append("<|im_start|>user");
            }
            p.append("\n<tool_response>\n");
            p.append(content);
            p.append("\n</tool_response>");
            if (!next_is_tool) {
                p.append("<|im_end|>\n");
            }
        }
    }

    // Everything rendered up to `<|im_start|>assistant\n` is an exact prefix of the next turn!
    res.conversation_prefix = p;

    p.append("<|im_start|>assistant\n");
    if (is_qwen3_coder) {
        // Qwen3-Coder-30B-A3B-Instruct is pure non-thinking Instruct (exact match with Unsloth/Qwen chat_template)
        res.starts_in_thinking = false;
    } else if (is_qwen4) {
        // Exact official Qwen 4 GGUF chat_template: `<think>` (on) or `<think></think>` (off), NO extra newlines!
        if (enable_thinking) {
            p.append("<think>");
            res.starts_in_thinking = true;
        } else {
            p.append("<think></think>");
            res.starts_in_thinking = false;
        }
    } else if (is_nemotron) {
        // Exact official Nemotron-3-Nano GGUF chat_template: `<think>\n` (on) or `<think></think>` (off)
        if (enable_thinking) {
            p.append("<think>\n");
            res.starts_in_thinking = true;
        } else {
            p.append("<think></think>");
            res.starts_in_thinking = false;
        }
    } else {
        if (enable_thinking) {
            p.append("<think>\n");
            res.starts_in_thinking = true;
        } else {
            p.append("<think>\n\n</think>\n\n");
            res.starts_in_thinking = false;
        }
    }

    return res;
}

}  // namespace iearc::server
