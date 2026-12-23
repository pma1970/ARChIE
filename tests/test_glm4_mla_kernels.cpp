#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/mla_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "model/json_min.hpp"
#include "server/chat_template.hpp"
#include "server/stream_parser.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace iearc;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fail;
    }
}

void quantize_q8_g32(const std::vector<float>& src, std::vector<std::uint8_t>& out, std::vector<float>& deq) {
    const std::size_t n = src.size();
    const std::size_t n_sb = n / 32;
    const std::size_t qs_pad = align_up(n, 64);
    const std::size_t total = align_up(qs_pad + n_sb * sizeof(sycl::half), 64);
    out.assign(total, 0);
    deq.resize(n);
    auto* qs = reinterpret_cast<std::int8_t*>(out.data());
    auto* sc = reinterpret_cast<sycl::half*>(out.data() + qs_pad);
    for (std::size_t sb = 0; sb < n_sb; ++sb) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < 32; ++i) amax = std::max(amax, std::abs(src[sb * 32 + i]));
        const sycl::half sh(amax / 127.0f);
        sc[sb] = sh;
        const float sf = static_cast<float>(sh);
        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
        for (std::size_t i = 0; i < 32; ++i) {
            const int q = std::clamp(static_cast<int>(std::rint(src[sb * 32 + i] * inv)), -127, 127);
            qs[sb * 32 + i] = static_cast<std::int8_t>(q);
            deq[sb * 32 + i] = static_cast<float>(q) * sf;
        }
    }
}

void test_mla_pipeline(DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    constexpr std::size_t n_heads = 4, nope_dim = 64, rope_dim = 64, kv_rank = 128, v_dim = 64;
    constexpr std::size_t k_dim = kv_rank + rope_dim;  // 192
    constexpr std::size_t seq_len = 280;  // Triggers BOTH single-stage (M=4) AND FlashDecode (M=1, kv>=256)!
    const float rope_base = 1000000.0f;
    const float eps = 1e-5f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_dim + rope_dim));

    std::mt19937 rng(404);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> wk_b_f(n_heads * kv_rank * nope_dim), wv_b_f(n_heads * v_dim * kv_rank);
    std::vector<float> kv_norm_w(kv_rank);
    for (auto& v : wk_b_f) v = dist(rng);
    for (auto& v : wv_b_f) v = dist(rng);
    for (auto& v : kv_norm_w) v = 1.0f + 0.1f * dist(rng);

    std::vector<std::uint8_t> wk_q8, wv_q8;
    std::vector<float> wk_deq, wv_deq;
    quantize_q8_g32(wk_b_f, wk_q8, wk_deq);
    quantize_q8_g32(wv_b_f, wv_q8, wv_deq);

    auto d_wk = UsmBuffer::allocate(ctx, wk_q8.size(), AllocKind::Shared);
    auto d_wv = UsmBuffer::allocate(ctx, wv_q8.size(), AllocKind::Shared);
    auto d_kvn = UsmBuffer::allocate(ctx, kv_norm_w.size() * sizeof(float), AllocKind::Shared);
    std::copy(wk_q8.begin(), wk_q8.end(), d_wk.as<std::uint8_t>());
    std::copy(wv_q8.begin(), wv_q8.end(), d_wv.as<std::uint8_t>());
    std::copy(kv_norm_w.begin(), kv_norm_w.end(), d_kvn.as<float>());

    TensorView tv_kb{ "kb", DType::Q8_ARC_G32, 3, {n_heads, kv_rank, nope_dim, 1}, d_wk.data(), d_wk.bytes() };
    TensorView tv_vb{ "vb", DType::Q8_ARC_G32, 3, {n_heads, v_dim, kv_rank, 1}, d_wv.data(), d_wv.bytes() };

    // Populate KV cache [seq_len, k_dim] via mla_kv_norm_rope_write_fp16
    std::vector<float> kv_in(seq_len * k_dim);
    std::vector<std::int32_t> all_pos(seq_len);
    for (auto& v : kv_in) v = dist(rng);
    for (std::size_t t = 0; t < seq_len; ++t) all_pos[t] = static_cast<std::int32_t>(t);

    auto d_kvin = UsmBuffer::allocate(ctx, kv_in.size() * sizeof(float), AllocKind::Shared);
    auto d_allpos = UsmBuffer::allocate(ctx, all_pos.size() * sizeof(std::int32_t), AllocKind::Shared);
    auto d_kvcache = UsmBuffer::allocate(ctx, seq_len * k_dim * sizeof(sycl::half), AllocKind::Shared);
    std::copy(kv_in.begin(), kv_in.end(), d_kvin.as<float>());
    std::copy(all_pos.begin(), all_pos.end(), d_allpos.as<std::int32_t>());

    kernels::mla_kv_norm_rope_write_fp16(
        q, d_kvin.as<float>(), d_kvn.as<float>(), d_kvcache.as<sycl::half>(),
        d_allpos.as<std::int32_t>(), seq_len, kv_rank, rope_dim, eps, rope_base);

    // Query for last token (pos = seq_len - 1 -> triggers 2-stage FlashDecode!)
    std::vector<float> q_in(n_heads * (nope_dim + rope_dim));
    for (auto& v : q_in) v = dist(rng);
    auto d_qin = UsmBuffer::allocate(ctx, q_in.size() * sizeof(float), AllocKind::Shared);
    auto d_qabs = UsmBuffer::allocate(ctx, n_heads * k_dim * sizeof(float), AllocKind::Shared);
    auto d_lat = UsmBuffer::allocate(ctx, n_heads * kv_rank * sizeof(float), AllocKind::Shared);
    auto d_out = UsmBuffer::allocate(ctx, n_heads * v_dim * sizeof(float), AllocKind::Shared);
    auto d_pos1 = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared);
    auto d_po = UsmBuffer::allocate(ctx, n_heads * 16 * kv_rank * sizeof(float), AllocKind::Device);
    auto d_pm = UsmBuffer::allocate(ctx, n_heads * 16 * sizeof(float), AllocKind::Device);
    auto d_pl = UsmBuffer::allocate(ctx, n_heads * 16 * sizeof(float), AllocKind::Device);
    std::copy(q_in.begin(), q_in.end(), d_qin.as<float>());
    d_pos1.as<std::int32_t>()[0] = static_cast<std::int32_t>(seq_len - 1);

    kernels::FlashDecodeScratch fs{d_po.as<float>(), d_pm.as<float>(), d_pl.as<float>(), 16};
    kernels::mla_q_absorb_and_rope_f32(
        q, d_qin.as<float>(), tv_kb, d_qabs.as<float>(), d_pos1.as<std::int32_t>(),
        1, n_heads, nope_dim, rope_dim, kv_rank, rope_base);
    kernels::attention_mla_causal_f32(
        q, d_qabs.as<float>(), d_kvcache.as<sycl::half>(), d_lat.as<float>(),
        d_pos1.as<std::int32_t>(), 1, n_heads, k_dim, kv_rank, scale, &fs, seq_len);
    kernels::mla_v_expand_f32(
        q, d_lat.as<float>(), tv_vb, d_out.as<float>(), 1, n_heads, v_dim, kv_rank);
    q.wait_and_throw();

    // CPU exact FP32 reference
    std::vector<float> kv_ref(seq_len * k_dim);
    for (std::size_t t = 0; t < seq_len; ++t) {
        float ss = 0.0f;
        for (std::size_t d = 0; d < kv_rank; ++d) ss += kv_in[t * k_dim + d] * kv_in[t * k_dim + d];
        const float ir = 1.0f / std::sqrt(ss / static_cast<float>(kv_rank) + eps);
        for (std::size_t d = 0; d < kv_rank; ++d) {
            kv_ref[t * k_dim + d] = static_cast<float>(sycl::half(kv_in[t * k_dim + d] * ir * kv_norm_w[d]));
        }
        for (std::size_t i = 0; i < rope_dim / 2; ++i) {
            const float inv_f = std::pow(rope_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
            const float ang = static_cast<float>(t) * inv_f;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = kv_in[t * k_dim + kv_rank + 2 * i];
            const float x1 = kv_in[t * k_dim + kv_rank + 2 * i + 1];
            kv_ref[t * k_dim + kv_rank + 2 * i] = static_cast<float>(sycl::half(x0 * c - x1 * s));
            kv_ref[t * k_dim + kv_rank + 2 * i + 1] = static_cast<float>(sycl::half(x0 * s + x1 * c));
        }
    }

    float max_err = 0.0f;
    for (std::size_t h = 0; h < n_heads; ++h) {
        std::vector<float> qh(k_dim, 0.0f);
        for (std::size_t r = 0; r < kv_rank; ++r) {
            float dot = 0.0f;
            for (std::size_t k = 0; k < nope_dim; ++k) {
                dot += wk_deq[(h * kv_rank + r) * nope_dim + k] * q_in[h * (nope_dim + rope_dim) + k];
            }
            qh[r] = dot;
        }
        for (std::size_t i = 0; i < rope_dim / 2; ++i) {
            const float inv_f = std::pow(rope_base, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
            const float ang = static_cast<float>(seq_len - 1) * inv_f;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = q_in[h * (nope_dim + rope_dim) + nope_dim + 2 * i];
            const float x1 = q_in[h * (nope_dim + rope_dim) + nope_dim + 2 * i + 1];
            qh[kv_rank + 2 * i] = x0 * c - x1 * s;
            qh[kv_rank + 2 * i + 1] = x0 * s + x1 * c;
        }
        std::vector<float> sc(seq_len);
        float m = -1e30f;
        for (std::size_t t = 0; t < seq_len; ++t) {
            float dot = 0.0f;
            for (std::size_t d = 0; d < k_dim; ++d) dot += qh[d] * kv_ref[t * k_dim + d];
            sc[t] = dot * scale;
            m = std::max(m, sc[t]);
        }
        float l = 0.0f;
        std::vector<float> lat(kv_rank, 0.0f);
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float w = std::exp(sc[t] - m);
            l += w;
            for (std::size_t d = 0; d < kv_rank; ++d) lat[d] += w * kv_ref[t * k_dim + d];
        }
        for (std::size_t d = 0; d < kv_rank; ++d) lat[d] /= l;
        for (std::size_t r = 0; r < v_dim; ++r) {
            float dot = 0.0f;
            for (std::size_t k = 0; k < kv_rank; ++k) dot += wv_deq[(h * v_dim + r) * kv_rank + k] * lat[k];
            max_err = std::max(max_err, std::abs(d_out.as<float>()[h * v_dim + r] - dot));
        }
    }
    std::cout << "[test_glm4_mla] Full MLA pipeline (Q-absorb + NORM RoPE + KV-norm + FlashDecode + V-expand) max_err=" << max_err << "\n";
    check(max_err < 1e-3f, "Full MLA pipeline GPU vs CPU FP32 < 1e-3");
}

void test_mla_glm4_full_scale_4k(DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    constexpr std::size_t n_heads = 20, k_dim = 576, v_dim = 512, seq_len = 4096, max_splits = 64;
    const float scale = 1.0f / std::sqrt(256.0f);

    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    std::vector<float> q_host(n_heads * k_dim);
    std::vector<sycl::half> kv_host(seq_len * k_dim);
    for (auto& v : q_host) v = dist(rng);
    for (auto& v : kv_host) v = sycl::half(dist(rng));

    auto d_q = UsmBuffer::allocate(ctx, q_host.size() * sizeof(float), AllocKind::Device);
    auto d_kv = UsmBuffer::allocate(ctx, kv_host.size() * sizeof(sycl::half), AllocKind::Device);
    auto d_out = UsmBuffer::allocate(ctx, n_heads * v_dim * sizeof(float), AllocKind::Shared);
    auto d_out_ss = UsmBuffer::allocate(ctx, n_heads * v_dim * sizeof(float), AllocKind::Shared);
    auto d_pos = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared);
    auto d_po = UsmBuffer::allocate(ctx, n_heads * max_splits * v_dim * sizeof(float), AllocKind::Device);
    auto d_pm = UsmBuffer::allocate(ctx, n_heads * max_splits * sizeof(float), AllocKind::Device);
    auto d_pl = UsmBuffer::allocate(ctx, n_heads * max_splits * sizeof(float), AllocKind::Device);

    q.memcpy(d_q.data(), q_host.data(), q_host.size() * sizeof(float));
    q.memcpy(d_kv.data(), kv_host.data(), kv_host.size() * sizeof(sycl::half));
    d_pos.as<std::int32_t>()[0] = static_cast<std::int32_t>(seq_len - 1);
    q.wait_and_throw();

    kernels::FlashDecodeScratch fs{d_po.as<float>(), d_pm.as<float>(), d_pl.as<float>(), max_splits};
    // Compare 2-stage FlashDecode (64 splits) vs single-stage cooperative multi-head AND CPU FP32!
    kernels::attention_mla_causal_f32(
        q, d_q.as<float>(), d_kv.as<sycl::half>(), d_out.as<float>(),
        d_pos.as<std::int32_t>(), 1, n_heads, k_dim, v_dim, scale, &fs, seq_len);
    kernels::attention_mla_causal_f32(
        q, d_q.as<float>(), d_kv.as<sycl::half>(), d_out_ss.as<float>(),
        d_pos.as<std::int32_t>(), 1, n_heads, k_dim, v_dim, scale, nullptr, 0);
    q.wait_and_throw();

    // Check FlashDecode vs SingleStage agreement across all 20 heads
    float max_ss_diff = 0.0f;
    for (std::size_t i = 0; i < n_heads * v_dim; ++i) {
        max_ss_diff = std::max(max_ss_diff, std::abs(d_out.as<float>()[i] - d_out_ss.as<float>()[i]));
    }
    // Check head 0 & head 19 against exact CPU FP32 reference
    float max_cpu_err = 0.0f;
    for (std::size_t h : {std::size_t{0}, std::size_t{19}}) {
        std::vector<float> sc(seq_len);
        float m = -1e30f;
        for (std::size_t t = 0; t < seq_len; ++t) {
            float dot = 0.0f;
            for (std::size_t d = 0; d < k_dim; ++d) {
                dot += q_host[h * k_dim + d] * static_cast<float>(kv_host[t * k_dim + d]);
            }
            sc[t] = dot * scale;
            m = std::max(m, sc[t]);
        }
        float l = 0.0f;
        std::vector<float> ref(v_dim, 0.0f);
        for (std::size_t t = 0; t < seq_len; ++t) {
            const float w = std::exp(sc[t] - m);
            l += w;
            for (std::size_t d = 0; d < v_dim; ++d) {
                ref[d] += w * static_cast<float>(kv_host[t * k_dim + d]);
            }
        }
        for (std::size_t d = 0; d < v_dim; ++d) {
            max_cpu_err = std::max(max_cpu_err, std::abs(d_out.as<float>()[h * v_dim + d] - ref[d] / l));
        }
    }

    // Microbenchmark 47 layers at seq_len=4096 (real GLM-4.7-Flash 1-token MLA attention cost!)
    constexpr int kIters = 47;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        kernels::attention_mla_causal_f32(
            q, d_q.as<float>(), d_kv.as<sycl::half>(), d_out.as<float>(),
            d_pos.as<std::int32_t>(), 1, n_heads, k_dim, v_dim, scale, &fs, seq_len);
    }
    q.wait_and_throw();
    const double ms_47 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double eff_bw = (static_cast<double>(kIters) * seq_len * k_dim * sizeof(sycl::half) / 1e9) / (ms_47 / 1e3);
    std::cout << "[test_glm4_mla] GLM-4.7 4K (20h x 576k x 512v, 64 splits): cpu_err=" << max_cpu_err
              << " ss_diff=" << max_ss_diff << " | 47-layer attn=" << ms_47
              << " ms (" << (ms_47 / kIters) << " ms/layer, unique KV BW=" << eff_bw << " GB/s)\n";
    check(max_ss_diff < 1e-4f, "GLM-4.7 4K FlashDecode vs SingleStage < 1e-4");
    check(max_cpu_err < 1e-3f, "GLM-4.7 4K FlashDecode vs CPU FP32 < 1e-3");
}

void test_sigmoid_bias_router(DeviceContext& ctx) {
    sycl::queue& q = ctx.queue();
    constexpr std::size_t M = 4, H = 64, E = 64, K = 4;
    const float w_scale = 1.8f;
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<float> x(M * H), rw(E * H), eb(E);
    for (auto& v : x) v = dist(rng);
    for (auto& v : rw) v = dist(rng);
    for (auto& v : eb) v = dist(rng) * 0.5f;

    auto d_x = UsmBuffer::allocate(ctx, x.size() * sizeof(float), AllocKind::Shared);
    auto d_rw = UsmBuffer::allocate(ctx, rw.size() * sizeof(float), AllocKind::Shared);
    auto d_eb = UsmBuffer::allocate(ctx, eb.size() * sizeof(float), AllocKind::Shared);
    auto d_rlog = UsmBuffer::allocate(ctx, M * E * sizeof(float), AllocKind::Device);
    auto d_ids = UsmBuffer::allocate(ctx, M * K * sizeof(std::int32_t), AllocKind::Shared);
    auto d_w = UsmBuffer::allocate(ctx, M * K * sizeof(float), AllocKind::Shared);
    std::copy(x.begin(), x.end(), d_x.as<float>());
    std::copy(rw.begin(), rw.end(), d_rw.as<float>());
    std::copy(eb.begin(), eb.end(), d_eb.as<float>());

    kernels::moe_router_topk_f32(
        q, d_x.as<float>(), d_rw.as<float>(), d_ids.as<std::int32_t>(), d_w.as<float>(),
        M, H, E, K, /*norm_topk_prob=*/true, d_rlog.as<float>(), nullptr, nullptr, false,
        /*use_sigmoid=*/true, d_eb.as<float>(), w_scale);
    q.wait_and_throw();

    float max_err = 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
        std::vector<float> probs(E);
        std::vector<std::pair<float, int>> sel(E);
        for (std::size_t e = 0; e < E; ++e) {
            float dot = 0.0f;
            for (std::size_t h = 0; h < H; ++h) dot += x[m * H + h] * rw[e * H + h];
            probs[e] = 1.0f / (1.0f + std::exp(-dot));
            sel[e] = {probs[e] + eb[e], static_cast<int>(e)};
        }
        std::sort(sel.begin(), sel.end(), [](auto a, auto b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        float wsum = 0.0f;
        for (std::size_t k = 0; k < K; ++k) wsum += probs[static_cast<std::size_t>(sel[k].second)];
        wsum = std::max(wsum, 6.103515625e-5f);
        for (std::size_t k = 0; k < K; ++k) {
            check(d_ids.as<std::int32_t>()[m * K + k] == sel[k].second, "Sigmoid+bias router top-4 ID match");
            const float ref_w = (probs[static_cast<std::size_t>(sel[k].second)] / wsum) * w_scale;
            max_err = std::max(max_err, std::abs(d_w.as<float>()[m * K + k] - ref_w));
        }
    }
    std::cout << "[test_glm4_mla] Sigmoid + exp_probs_b + scale=1.8 router max_err=" << max_err << "\n";
    check(max_err < 1e-5f, "Sigmoid+bias router weights < 1e-5");
}

void test_glm4_template_and_tool_parser() {
    const auto req = json::parse(R"({
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Check app.py"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Reads a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }
        }]
    })");
    const auto r = server::render_qwen35_chat_prompt(
        req, true, false, "", false, false, "medium", false, /*is_glm4=*/true);
    check(r.full_prompt.starts_with("[gMASK]<sop><|system|>"), "GLM-4.7 prompt starts with [gMASK]<sop><|system|>");
    check(r.full_prompt.find("<arg_key>{arg-key-1}</arg_key>") != std::string::npos, "GLM-4.7 tools format");
    check(r.full_prompt.ends_with("<|assistant|><think>"), "GLM-4.7 generation prompt ends with <|assistant|><think>");
    check(r.starts_in_thinking, "GLM-4.7 starts_in_thinking=true");

    server::QwenStreamParser parser(true, false, false, false);
    std::vector<server::StreamEvent> evs;
    const std::string out =
        "I should read app.py.</think><tool_call>read_file<arg_key>path</arg_key><arg_value>app.py</arg_value><arg_key>limit</arg_key><arg_value>50</arg_value></tool_call>";
    for (std::size_t i = 0; i < out.size(); i += 4) parser.feed(out.substr(i, 4), evs);
    parser.finish(evs);
    std::string r_txt;
    std::vector<server::ParsedToolCall> tcs;
    for (const auto& e : evs) {
        if (e.kind == server::StreamEventKind::ReasoningDelta) r_txt += e.text;
        else if (e.kind == server::StreamEventKind::ToolCall) tcs.push_back(e.tool_call);
    }
    check(r_txt == "I should read app.py.", "GLM-4.7 reasoning parsed");
    check(tcs.size() == 1 && tcs[0].name == "read_file", "GLM-4.7 tool name parsed");
    const auto args = json::parse(tcs[0].arguments_json);
    check(args.find("path")->as_string() == "app.py" && args.find("limit")->as_int() == 50,
          "GLM-4.7 <arg_key>/<arg_value> arguments parsed cleanly");
    std::cout << "[test_glm4_mla] GLM-4.7 template & tool parser checks done\n";
}

}  // namespace

int main() {
    try {
        DeviceContext ctx(/*enable_profiling=*/false, /*prefer_level_zero=*/true);
        test_mla_pipeline(ctx);
        test_mla_glm4_full_scale_4k(ctx);
        test_sigmoid_bias_router(ctx);
        test_glm4_template_and_tool_parser();
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }
    if (g_fail > 0) {
        std::cerr << "[test_glm4_mla_kernels] FAILED (" << g_fail << " checks failed)\n";
        return 1;
    }
    std::cout << "[test_glm4_mla_kernels] ALL CHECKS PASSED!\n";
    return 0;
}
