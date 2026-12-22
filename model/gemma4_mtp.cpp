#include "model/gemma4_mtp.hpp"

#include "core/log.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/gemm_q4_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"
#include "kernels/ops_sycl.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace iearc {

namespace {

constexpr std::uint32_t kGgmlTypeF32  = 0;
constexpr std::uint32_t kGgmlTypeF16  = 1;
constexpr std::uint32_t kGgmlTypeQ4_0 = 2;
constexpr std::uint32_t kGgmlTypeQ8_0 = 8;
constexpr std::uint32_t kGgmlTypeBF16 = 30;

inline std::size_t align_up_64(std::size_t n) noexcept {
    return (n + 63u) & ~std::size_t{63u};
}

inline std::uint64_t align_up_u64(std::uint64_t n, std::uint64_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

inline float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            std::uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct GgufTensorDesc {
    std::string name;
    std::uint32_t ndim = 0;
    std::uint64_t shape[4] = {1, 1, 1, 1};  // row-major (reversed from GGUF dims)
    std::uint32_t ttype = 0;
    std::uint64_t rel_offset = 0;
};

template <typename T>
T read_pod(std::ifstream& f) {
    T v{};
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("Unexpected EOF while parsing Gemma 4 MTP GGUF.");
    return v;
}

std::string read_gguf_str(std::ifstream& f) {
    const std::uint64_t len = read_pod<std::uint64_t>(f);
    std::string s(static_cast<std::size_t>(len), '\0');
    if (len > 0) {
        f.read(s.data(), static_cast<std::streamsize>(len));
        if (!f) throw std::runtime_error("Unexpected EOF while reading GGUF string.");
    }
    return s;
}

std::size_t gguf_scalar_size(std::uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void skip_gguf_val(std::ifstream& f, std::uint32_t vtype) {
    if (vtype == 8) {
        (void)read_gguf_str(f);
        return;
    }
    if (vtype == 9) {
        const std::uint32_t et = read_pod<std::uint32_t>(f);
        const std::uint64_t cnt = read_pod<std::uint64_t>(f);
        const std::size_t sz = gguf_scalar_size(et);
        if (sz > 0) {
            f.seekg(static_cast<std::streamoff>(cnt * sz), std::ios::cur);
        } else {
            for (std::uint64_t i = 0; i < cnt; ++i) skip_gguf_val(f, et);
        }
        return;
    }
    const std::size_t sz = gguf_scalar_size(vtype);
    if (sz == 0) throw std::runtime_error("Unsupported GGUF metadata value type in MTP GGUF.");
    f.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
}

std::uint64_t read_gguf_uint(std::ifstream& f, std::uint32_t vtype) {
    switch (vtype) {
        case 0: case 7: return read_pod<std::uint8_t>(f);
        case 1: return static_cast<std::uint64_t>(read_pod<std::int8_t>(f));
        case 2: return read_pod<std::uint16_t>(f);
        case 3: return static_cast<std::uint64_t>(read_pod<std::int16_t>(f));
        case 4: return read_pod<std::uint32_t>(f);
        case 5: return static_cast<std::uint64_t>(read_pod<std::int32_t>(f));
        case 10: return read_pod<std::uint64_t>(f);
        case 11: return static_cast<std::uint64_t>(read_pod<std::int64_t>(f));
        default: skip_gguf_val(f, vtype); return 0;
    }
}

float read_gguf_float(std::ifstream& f, std::uint32_t vtype) {
    if (vtype == 6) return read_pod<float>(f);
    if (vtype == 12) return static_cast<float>(read_pod<double>(f));
    skip_gguf_val(f, vtype);
    return 0.0f;
}

sycl::event mtp_linear_m1(
    sycl::queue& q,
    const float* x,
    const TensorView& W,
    float* y,
    std::size_t N,
    std::size_t K) {
    if (is_q4_dtype(W.dtype)) {
        return kernels::gemv_q4_arc_f32(q, x, W, y, N, K);
    }
    if (is_q8_dtype(W.dtype)) {
        return kernels::gemv_q8_arc_f32(q, x, W, y, N, K);
    }
    if (W.dtype == DType::F16) {
        return kernels::gemm_fp16_f32(q, x, W.ptr<sycl::half>(), y, 1, N, K);
    }
    if (W.dtype == DType::F32) {
        return kernels::gemm_f32(q, x, W.ptr<float>(), y, 1, N, K);
    }
    throw std::runtime_error("Unsupported MTP weight dtype for: " + W.name);
}

}  // namespace

Gemma4MtpDrafter Gemma4MtpDrafter::load_gguf(
    DeviceContext& ctx,
    const std::string& gguf_path,
    MemoryTracker* tracker) {
    ScopedTimer timer("load_gemma4_mtp");
    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open Gemma 4 MTP GGUF: " + gguf_path);
    }

    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Not a valid GGUF file: " + gguf_path);
    }
    const std::uint32_t version = read_pod<std::uint32_t>(f);
    (void)version;
    const std::uint64_t n_tensors = read_pod<std::uint64_t>(f);
    const std::uint64_t n_kv = read_pod<std::uint64_t>(f);

    Gemma4MtpDrafter out;
    out.ctx_ = &ctx;
    Gemma4MtpConfig& cfg = out.cfg_;
    std::uint64_t alignment = 32;
    std::string arch = "gemma4-assistant";

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = read_gguf_str(f);
        const std::uint32_t vtype = read_pod<std::uint32_t>(f);
        if (key == "general.alignment") {
            alignment = read_gguf_uint(f, vtype);
        } else if (key == "general.architecture" && vtype == 8) {
            arch = read_gguf_str(f);
        } else if (key == "general.name" && vtype == 8) {
            cfg.model_name = read_gguf_str(f);
        } else if (key == arch + ".block_count") {
            cfg.n_layers = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".embedding_length") {
            cfg.hidden_size = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".embedding_length_out") {
            cfg.backbone_hidden_size = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".feed_forward_length") {
            cfg.ffn_size = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".attention.head_count") {
            cfg.n_q_heads = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".attention.key_length") {
            cfg.head_dim_global = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".attention.key_length_swa") {
            cfg.head_dim_swa = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".rope.dimension_count") {
            cfg.rope_dim_global = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".rope.dimension_count_swa") {
            cfg.rope_dim_swa = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".attention.sliding_window") {
            cfg.sliding_window = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".nextn_predict_layers") {
            cfg.nextn_predict_layers = static_cast<std::size_t>(read_gguf_uint(f, vtype));
        } else if (key == arch + ".rope.freq_base") {
            cfg.rope_freq_base_global = read_gguf_float(f, vtype);
        } else if (key == arch + ".rope.freq_base_swa") {
            cfg.rope_freq_base_swa = read_gguf_float(f, vtype);
        } else if (key == arch + ".attention.layer_norm_rms_epsilon") {
            cfg.rms_eps = read_gguf_float(f, vtype);
        } else if (key == arch + ".attention.head_count_kv" && vtype == 9) {
            const std::uint32_t et = read_pod<std::uint32_t>(f);
            const std::uint64_t cnt = read_pod<std::uint64_t>(f);
            cfg.n_kv_heads_per_layer.resize(static_cast<std::size_t>(cnt));
            for (std::uint64_t k = 0; k < cnt; ++k) {
                cfg.n_kv_heads_per_layer[static_cast<std::size_t>(k)] =
                    static_cast<std::size_t>(read_gguf_uint(f, et));
            }
        } else if (key == arch + ".attention.sliding_window_pattern" && vtype == 9) {
            const std::uint32_t et = read_pod<std::uint32_t>(f);
            const std::uint64_t cnt = read_pod<std::uint64_t>(f);
            cfg.is_swa_layer.resize(static_cast<std::size_t>(cnt));
            for (std::uint64_t k = 0; k < cnt; ++k) {
                cfg.is_swa_layer[static_cast<std::size_t>(k)] =
                    (read_gguf_uint(f, et) != 0) ? 1u : 0u;
            }
        } else {
            skip_gguf_val(f, vtype);
        }
    }

    if (arch != "gemma4-assistant") {
        throw std::runtime_error("Expected gemma4-assistant GGUF architecture, got: " + arch);
    }

    std::unordered_map<std::string, GgufTensorDesc> descs;
    descs.reserve(static_cast<std::size_t>(n_tensors));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorDesc d;
        d.name = read_gguf_str(f);
        d.ndim = read_pod<std::uint32_t>(f);
        std::uint64_t gguf_dims[4] = {1, 1, 1, 1};
        for (std::uint32_t k = 0; k < d.ndim && k < 4; ++k) {
            gguf_dims[k] = read_pod<std::uint64_t>(f);
        }
        for (std::uint32_t k = 0; k < d.ndim && k < 4; ++k) {
            d.shape[k] = gguf_dims[d.ndim - 1 - k];
        }
        d.ttype = read_pod<std::uint32_t>(f);
        d.rel_offset = read_pod<std::uint64_t>(f);
        if (d.name == "token_embd.weight" && d.ndim == 2) {
            cfg.vocab_size = static_cast<std::size_t>(d.shape[0]);
        }
        descs.emplace(d.name, std::move(d));
    }

    const std::uint64_t data_start = align_up_u64(static_cast<std::uint64_t>(f.tellg()), alignment);
    sycl::queue& q = ctx.queue();
    std::vector<std::uint8_t> raw_buf;
    std::vector<std::uint8_t> packed_buf;

    auto load_tensor_to_device = [&](const std::string& name, TensorView& tv) {
        auto it = descs.find(name);
        if (it == descs.end()) {
            throw std::runtime_error("Missing required tensor in Gemma 4 MTP GGUF: " + name);
        }
        const GgufTensorDesc& d = it->second;
        std::uint64_t numel = 1;
        for (std::uint32_t k = 0; k < d.ndim; ++k) numel *= d.shape[k];

        f.seekg(static_cast<std::streamoff>(data_start + d.rel_offset), std::ios::beg);
        if (!f) throw std::runtime_error("Seek failed for MTP tensor: " + name);

        DType target_dtype = DType::F32;
        std::size_t target_bytes = 0;

        if (d.ttype == kGgmlTypeF32) {
            target_dtype = DType::F32;
            target_bytes = static_cast<std::size_t>(numel * sizeof(float));
            packed_buf.resize(target_bytes);
            f.read(reinterpret_cast<char*>(packed_buf.data()), static_cast<std::streamsize>(target_bytes));
        } else if (d.ttype == kGgmlTypeF16) {
            target_dtype = (d.ndim == 1) ? DType::F32 : DType::F16;
            const std::size_t raw_bytes = static_cast<std::size_t>(numel * 2);
            raw_buf.resize(raw_bytes);
            f.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(raw_bytes));
            if (target_dtype == DType::F32) {
                target_bytes = static_cast<std::size_t>(numel * sizeof(float));
                packed_buf.resize(target_bytes);
                const auto* src = reinterpret_cast<const std::uint16_t*>(raw_buf.data());
                auto* dst = reinterpret_cast<float*>(packed_buf.data());
                for (std::uint64_t i = 0; i < numel; ++i) dst[i] = fp16_to_f32(src[i]);
            } else {
                target_bytes = raw_bytes;
                packed_buf.assign(raw_buf.begin(), raw_buf.end());
            }
        } else if (d.ttype == kGgmlTypeBF16) {
            // Convert BF16 -> FP16 (2D matrices) or FP32 (1D norms/scales)
            const std::size_t raw_bytes = static_cast<std::size_t>(numel * 2);
            raw_buf.resize(raw_bytes);
            f.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(raw_bytes));
            const auto* src = reinterpret_cast<const std::uint16_t*>(raw_buf.data());
            if (d.ndim == 1) {
                target_dtype = DType::F32;
                target_bytes = static_cast<std::size_t>(numel * sizeof(float));
                packed_buf.resize(target_bytes);
                auto* dst = reinterpret_cast<float*>(packed_buf.data());
                for (std::uint64_t i = 0; i < numel; ++i) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
                    std::memcpy(&dst[i], &bits, sizeof(float));
                }
            } else {
                target_dtype = DType::F16;
                target_bytes = static_cast<std::size_t>(numel * sizeof(sycl::half));
                packed_buf.resize(target_bytes);
                auto* dst = reinterpret_cast<sycl::half*>(packed_buf.data());
                for (std::uint64_t i = 0; i < numel; ++i) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &bits, sizeof(float));
                    dst[i] = sycl::half(fv);
                }
            }
        } else if (d.ttype == kGgmlTypeQ4_0) {
            // Zero-loss bit-exact de-interleave from GGML Q4_0 [fp16 scale, 16B qs] -> Q4_ARC_G32!
            target_dtype = DType::Q4_ARC_G32;
            const std::size_t n_blocks = static_cast<std::size_t>(numel / 32);
            const std::size_t raw_bytes = n_blocks * 18;
            raw_buf.resize(raw_bytes);
            f.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(raw_bytes));

            const std::size_t qs_bytes = n_blocks * 16;
            const std::size_t sc_off = align_up_64(qs_bytes);
            target_bytes = static_cast<std::size_t>(tensor_storage_bytes(DType::Q4_ARC_G32, numel));
            packed_buf.assign(target_bytes, 0u);
            auto* dst_qs = packed_buf.data();
            auto* dst_sc = packed_buf.data() + sc_off;
            const auto* src = raw_buf.data();
            for (std::size_t b = 0; b < n_blocks; ++b) {
                const std::uint8_t* blk = src + b * 18;
                std::memcpy(dst_sc + b * 2, blk, 2);
                std::memcpy(dst_qs + b * 16, blk + 2, 16);
            }
        } else if (d.ttype == kGgmlTypeQ8_0) {
            // Zero-loss bit-exact de-interleave from GGML Q8_0 [fp16 scale, 32B qs] -> Q8_ARC_G32!
            target_dtype = DType::Q8_ARC_G32;
            const std::size_t n_blocks = static_cast<std::size_t>(numel / 32);
            const std::size_t raw_bytes = n_blocks * 34;
            raw_buf.resize(raw_bytes);
            f.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(raw_bytes));

            const std::size_t qs_bytes = n_blocks * 32;
            const std::size_t sc_off = align_up_64(qs_bytes);
            target_bytes = static_cast<std::size_t>(tensor_storage_bytes(DType::Q8_ARC_G32, numel));
            packed_buf.assign(target_bytes, 0u);
            auto* dst_qs = packed_buf.data();
            auto* dst_sc = packed_buf.data() + sc_off;
            const auto* src = raw_buf.data();
            for (std::size_t b = 0; b < n_blocks; ++b) {
                const std::uint8_t* blk = src + b * 34;
                std::memcpy(dst_sc + b * 2, blk, 2);
                std::memcpy(dst_qs + b * 32, blk + 2, 32);
            }
        } else {
            throw std::runtime_error(
                "Unsupported GGML tensor type " + std::to_string(d.ttype) + " for MTP tensor: " + name);
        }

        if (!f) throw std::runtime_error("Read failed for MTP tensor: " + name);

        auto buf = UsmBuffer::allocate(ctx, target_bytes, AllocKind::Device, tracker, "mtp_" + name);
        q.memcpy(buf.data(), packed_buf.data(), target_bytes).wait_and_throw();

        tv = TensorView{};
        tv.name = name;
        tv.dtype = target_dtype;
        tv.ndim = d.ndim;
        for (int k = 0; k < 4; ++k) tv.shape[k] = d.shape[k];
        tv.data = buf.data();
        tv.byte_size = target_bytes;

        out.weight_bytes_ += target_bytes;
        out.weight_buffers_.push_back(std::move(buf));
    };

    out.weight_buffers_.reserve(descs.size());
    load_tensor_to_device("nextn.pre_projection.weight", out.pre_projection_);
    load_tensor_to_device("nextn.post_projection.weight", out.post_projection_);
    load_tensor_to_device("output_norm.weight", out.output_norm_);
    load_tensor_to_device("token_embd.weight", out.output_w_);
    if (descs.count("rope_freqs.weight")) {
        load_tensor_to_device("rope_freqs.weight", out.rope_freqs_);
    }

    if (cfg.is_swa_layer.size() != cfg.n_layers) {
        cfg.is_swa_layer.assign(cfg.n_layers, 1u);
        if (cfg.n_layers > 0) cfg.is_swa_layer[cfg.n_layers - 1] = 0u;
    }
    if (cfg.n_kv_heads_per_layer.size() != cfg.n_layers) {
        cfg.n_kv_heads_per_layer.assign(cfg.n_layers, 8);
        if (cfg.n_layers > 0) cfg.n_kv_heads_per_layer[cfg.n_layers - 1] = 2;
    }

    out.layers_.resize(cfg.n_layers);
    for (std::size_t l = 0; l < cfg.n_layers; ++l) {
        Gemma4MtpLayerWeights& lw = out.layers_[l];
        lw.is_swa = (cfg.is_swa_layer[l] != 0u);
        const std::string p = "blk." + std::to_string(l) + ".";
        load_tensor_to_device(p + "attn_norm.weight", lw.attn_norm);
        load_tensor_to_device(p + "attn_q.weight", lw.attn_q);
        load_tensor_to_device(p + "attn_q_norm.weight", lw.attn_q_norm);
        load_tensor_to_device(p + "attn_output.weight", lw.attn_output);
        load_tensor_to_device(p + "post_attention_norm.weight", lw.post_attention_norm);
        load_tensor_to_device(p + "ffn_norm.weight", lw.ffn_norm);
        load_tensor_to_device(p + "ffn_gate.weight", lw.ffn_gate);
        load_tensor_to_device(p + "ffn_up.weight", lw.ffn_up);
        load_tensor_to_device(p + "ffn_down.weight", lw.ffn_down);
        load_tensor_to_device(p + "post_ffw_norm.weight", lw.post_ffw_norm);
        if (descs.count(p + "layer_output_scale.weight")) {
            load_tensor_to_device(p + "layer_output_scale.weight", lw.layer_output_scale);
        }
    }

    // Allocate compact reusable GPU scratch buffers (~2.5 MiB total)
    const std::size_t max_hd = std::max(cfg.head_dim_swa, cfg.head_dim_global);
    out.xh_buf_ = UsmBuffer::allocate(ctx, 2 * cfg.backbone_hidden_size * sizeof(float), AllocKind::Device, tracker, "mtp_xh");
    out.x_buf_ = UsmBuffer::allocate(ctx, cfg.hidden_size * sizeof(float), AllocKind::Device, tracker, "mtp_x");
    out.x_norm_buf_ = UsmBuffer::allocate(ctx, cfg.hidden_size * sizeof(float), AllocKind::Device, tracker, "mtp_xn");
    out.res_buf_ = UsmBuffer::allocate(ctx, cfg.hidden_size * sizeof(float), AllocKind::Device, tracker, "mtp_res");
    out.q_buf_ = UsmBuffer::allocate(ctx, cfg.n_q_heads * max_hd * sizeof(float), AllocKind::Device, tracker, "mtp_q");
    out.attn_out_buf_ = UsmBuffer::allocate(ctx, cfg.n_q_heads * max_hd * sizeof(float), AllocKind::Device, tracker, "mtp_ao");
    out.ffn_gate_buf_ = UsmBuffer::allocate(ctx, cfg.ffn_size * sizeof(float), AllocKind::Device, tracker, "mtp_fg");
    out.ffn_up_buf_ = UsmBuffer::allocate(ctx, cfg.ffn_size * sizeof(float), AllocKind::Device, tracker, "mtp_fu");
    out.h_next_buf_ = UsmBuffer::allocate(ctx, cfg.backbone_hidden_size * sizeof(float), AllocKind::Device, tracker, "mtp_hn");
    out.logits_buf_ = UsmBuffer::allocate(ctx, cfg.vocab_size * sizeof(float), AllocKind::Device, tracker, "mtp_logits");
    out.pos_rope_buf_ = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared, tracker, "mtp_pos_r");
    out.pos_kv_buf_ = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared, tracker, "mtp_pos_kv");

    out.flash_p_out_ = UsmBuffer::allocate(ctx, cfg.n_q_heads * kFlashMaxSplits * max_hd * sizeof(float), AllocKind::Device, tracker, "mtp_fpo");
    out.flash_p_m_ = UsmBuffer::allocate(ctx, cfg.n_q_heads * kFlashMaxSplits * sizeof(float), AllocKind::Device, tracker, "mtp_fpm");
    out.flash_p_l_ = UsmBuffer::allocate(ctx, cfg.n_q_heads * kFlashMaxSplits * sizeof(float), AllocKind::Device, tracker, "mtp_fpl");
    out.flash_scratch_ = kernels::FlashDecodeScratch{
        out.flash_p_out_.as<float>(), out.flash_p_m_.as<float>(), out.flash_p_l_.as<float>(), kFlashMaxSplits
    };

    out.argmax_blk_max_ = UsmBuffer::allocate(ctx, 64 * sizeof(float), AllocKind::Device, tracker, "mtp_am_bm");
    out.argmax_blk_id_ = UsmBuffer::allocate(ctx, 64 * sizeof(std::int32_t), AllocKind::Device, tracker, "mtp_am_bi");
    out.argmax_out_max_ = UsmBuffer::allocate(ctx, sizeof(float), AllocKind::Shared, tracker, "mtp_am_om");
    out.argmax_out_id_ = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared, tracker, "mtp_am_oi");

    out.loaded_ = true;

    std::ostringstream oss;
    oss << "Loaded Gemma 4 MTP Assistant '" << cfg.model_name << "' (" << cfg.n_layers
        << " shared-KV layers, hidden=" << cfg.hidden_size << ", backbone=" << cfg.backbone_hidden_size
        << ", vocab=" << cfg.vocab_size << ", VRAM=" << format_bytes(out.weight_bytes_)
        << ") in " << static_cast<int>(timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "mtp", oss.str());
    return out;
}

void Gemma4MtpDrafter::draft(
    Qwen35Model& target,
    HybridSequenceState& state,
    std::int32_t seed_token,
    const float* seed_hidden_dev,
    std::size_t max_draft,
    std::vector<std::int32_t>& out_draft,
    std::int32_t eos_token,
    std::int32_t eot_token) {
    out_draft.clear();
    if (!loaded_ || max_draft == 0 || seed_hidden_dev == nullptr || state.seq_len() == 0) {
        return;
    }

    const std::size_t target_n_layers = target.config().n_layers;
    if (target_n_layers < 2) return;
    const std::size_t swa_kv_layer = target_n_layers - 2;
    const std::size_t glb_kv_layer = target_n_layers - 1;

    sycl::queue& q = ctx_->queue();
    const std::size_t H = cfg_.hidden_size;
    const std::size_t HB = cfg_.backbone_hidden_size;
    const std::size_t I = cfg_.ffn_size;
    const float embd_scale = std::sqrt(static_cast<float>(HB));
    const std::size_t cur_seq = state.seq_len();

    // Per official Gemma 4 Assistant spec:
    //   - RoPE query position is constant = cur_seq for all draft steps
    //   - Attention attends strictly to target's populated KV cells [0 .. cur_seq - 1]
    pos_rope_buf_.as<std::int32_t>()[0] = static_cast<std::int32_t>(cur_seq);
    pos_kv_buf_.as<std::int32_t>()[0] = static_cast<std::int32_t>(cur_seq - 1);

    float* xh = xh_buf_.as<float>();
    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();
    float* res = res_buf_.as<float>();
    float* q_buf = q_buf_.as<float>();
    float* attn_out = attn_out_buf_.as<float>();
    float* ffn_gate = ffn_gate_buf_.as<float>();
    float* ffn_up = ffn_up_buf_.as<float>();
    float* h_next = h_next_buf_.as<float>();
    float* logits = logits_buf_.as<float>();

    std::int32_t cur_tok = seed_token;
    const float* cur_h = seed_hidden_dev;

    for (std::size_t step = 0; step < max_draft; ++step) {
        // 1. xh = concat([target_embed(cur_tok) * sqrt(HB), cur_h]) -> pre_projection -> x [1024]
        target.embed_single_token_scaled(cur_tok, embd_scale, xh);
        q.memcpy(xh + HB, cur_h, HB * sizeof(float));
        mtp_linear_m1(q, xh, pre_projection_, x, H, 2 * HB);

        // 2. 4 Assistant Transformer Layers sharing target KV cache (zero KV writes!)
        for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
            const Gemma4MtpLayerWeights& lw = layers_[l];
            const bool swa = lw.is_swa;
            const std::size_t hd = swa ? cfg_.head_dim_swa : cfg_.head_dim_global;
            const std::size_t n_kv = cfg_.n_kv_heads_per_layer[l];
            const std::size_t r_dim = swa ? cfg_.rope_dim_swa : cfg_.rope_dim_global;
            const float r_base = swa ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base_global;
            const float* r_freqs = (!swa && rope_freqs_.data != nullptr) ? rope_freqs_.ptr<float>() : nullptr;
            const std::size_t kv_layer = swa ? swa_kv_layer : glb_kv_layer;
            const std::size_t swa_w = swa ? cfg_.sliding_window : 0;
            const std::size_t kv_ring = swa ? state.config().swa_ring_size : 0;
            const std::size_t q_dim = cfg_.n_q_heads * hd;

            if (is_q4_dtype(lw.attn_q.dtype)) {
                kernels::rmsnorm_gemv_q4_arc_f32(
                    q, x, lw.attn_norm.ptr<float>(), lw.attn_q, q_buf, q_dim, H, cfg_.rms_eps, 0.0f);
            } else {
                kernels::rmsnorm_f32(q, x, lw.attn_norm.ptr<float>(), x_norm, 1, H, cfg_.rms_eps);
                mtp_linear_m1(q, x_norm, lw.attn_q, q_buf, q_dim, H);
            }

            kernels::partial_rope_f32(
                q, q_buf, lw.attn_q_norm.ptr<float>(), q_buf, pos_rope_buf_.as<std::int32_t>(),
                1, cfg_.n_q_heads, hd, r_dim, r_base, cfg_.rms_eps, 0.0f, hd, nullptr, r_freqs);

            kernels::attention_gqa_causal_f32(
                q, q_buf, nullptr, state.k_cache(kv_layer), state.v_cache(kv_layer),
                attn_out, pos_kv_buf_.as<std::int32_t>(),
                1, cfg_.n_q_heads, n_kv, hd, /*scale=*/1.0f, hd, 0,
                &flash_scratch_, cur_seq, nullptr, nullptr, 0, 4, swa_w, kv_ring);

            mtp_linear_m1(q, attn_out, lw.attn_output, x_norm, H, q_dim);
            kernels::rmsnorm_add_residual_f32(q, x_norm, lw.post_attention_norm.ptr<float>(), x, res, 1, H, cfg_.rms_eps);

            if (is_q4_dtype(lw.ffn_gate.dtype) && lw.ffn_gate.dtype == lw.ffn_up.dtype) {
                kernels::rmsnorm_gate_up_swiglu_q4_arc_f32(
                    q, res, lw.ffn_norm.ptr<float>(), lw.ffn_gate, lw.ffn_up,
                    ffn_gate, I, H, cfg_.rms_eps, 0.0f, /*use_geglu=*/true);
            } else {
                kernels::rmsnorm_f32(q, res, lw.ffn_norm.ptr<float>(), x_norm, 1, H, cfg_.rms_eps);
                mtp_linear_m1(q, x_norm, lw.ffn_gate, ffn_gate, I, H);
                mtp_linear_m1(q, x_norm, lw.ffn_up, ffn_up, I, H);
                kernels::geglu_f32(q, ffn_gate, ffn_up, ffn_gate, I);
            }
            mtp_linear_m1(q, ffn_gate, lw.ffn_down, x_norm, H, I);
            kernels::rmsnorm_add_and_scale_dev_f32(
                q, x_norm, lw.post_ffw_norm.ptr<float>(), res,
                (lw.layer_output_scale.data != nullptr) ? lw.layer_output_scale.ptr<float>() : nullptr,
                x, 1, H, cfg_.rms_eps);
        }

        // 3. Final RMSNorm -> assistant tied LMHead (262K x 1024) + post_projection (for next draft step)
        kernels::rmsnorm_f32(q, x, output_norm_.ptr<float>(), x_norm, 1, H, cfg_.rms_eps);
        if (step + 1 < max_draft) {
            mtp_linear_m1(q, x_norm, post_projection_, h_next, HB, H);
        }
        mtp_linear_m1(q, x_norm, output_w_, logits, cfg_.vocab_size, H);

        // 4. Single-sync GPU greedy argmax (target model verifies losslessly with user's exact sampler!)
        kernels::logits_argmax_and_filter_f32(
            q, logits, cfg_.vocab_size, 0.0f, 0, 0,
            argmax_blk_max_.as<float>(), argmax_blk_id_.as<std::int32_t>(),
            nullptr, nullptr, nullptr, nullptr,
            argmax_out_max_.as<float>(), argmax_out_id_.as<std::int32_t>(),
            nullptr, nullptr);
        q.wait_and_throw();

        const std::int32_t next_draft = argmax_out_id_.as<std::int32_t>()[0];
        out_draft.push_back(next_draft);
        if (next_draft == eos_token || next_draft == eot_token) {
            break;
        }
        cur_tok = next_draft;
        cur_h = h_next;
    }
}

}  // namespace iearc
