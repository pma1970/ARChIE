#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/attention_sycl.hpp"
#include "model/qwen35_model.hpp"
#include "runtime/kv_state.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace iearc {

struct Gemma4MtpConfig {
    std::string model_name = "gemma4-assistant";
    std::size_t n_layers = 4;
    std::size_t hidden_size = 1024;
    std::size_t backbone_hidden_size = 2816;
    std::size_t ffn_size = 8192;
    std::size_t vocab_size = 262144;
    std::size_t n_q_heads = 16;
    std::size_t head_dim_swa = 256;
    std::size_t head_dim_global = 512;
    std::size_t rope_dim_swa = 256;
    std::size_t rope_dim_global = 512;
    std::size_t sliding_window = 1024;
    std::size_t nextn_predict_layers = 4;
    float rope_freq_base_swa = 10000.0f;
    float rope_freq_base_global = 1000000.0f;
    float rms_eps = 1e-6f;
    std::vector<std::size_t> n_kv_heads_per_layer;
    std::vector<std::uint8_t> is_swa_layer;
};

struct Gemma4MtpLayerWeights {
    bool is_swa = true;
    TensorView attn_norm;
    TensorView attn_q;
    TensorView attn_q_norm;
    TensorView attn_output;
    TensorView post_attention_norm;
    TensorView ffn_norm;
    TensorView ffn_gate;
    TensorView ffn_up;
    TensorView ffn_down;
    TensorView post_ffw_norm;
    TensorView layer_output_scale;
};

// Native Google Gemma 4 Assistant (MTP / NextN) Speculative Drafter on Intel Arc SYCL:
//   - Loads `mtp-gemma-4-*-Q4_0.gguf` (or Q8_0/F16/BF16) directly into USM Device Q4_ARC_G32 (~252 MiB)
//   - Shares target Gemma 4 KV cache (last SWA layer = n_layers-2, last Global layer = n_layers-1)
//     -> ZERO extra KV cache VRAM, ZERO assistant prefill overhead!
//   - Drafts up to `max_draft` candidate tokens autoregressively (~4 ms/token on Arc B390)
//     verified losslessly in one batched forward pass by the 26B target model!
class Gemma4MtpDrafter {
public:
    Gemma4MtpDrafter() = default;

    static Gemma4MtpDrafter load_gguf(
        DeviceContext& ctx,
        const std::string& gguf_path,
        MemoryTracker* tracker = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    const Gemma4MtpConfig& config() const noexcept { return cfg_; }
    std::uint64_t weight_bytes() const noexcept { return weight_bytes_; }

    // Drafts `max_draft` candidate tokens starting from `(seed_token, seed_hidden_dev)`
    // using the target Gemma 4 model's live KV cache (`state`).
    // `seed_hidden_dev` must point to `[backbone_hidden_size]` post-output_norm FP32 in VRAM.
    void draft(
        Qwen35Model& target,
        HybridSequenceState& state,
        std::int32_t seed_token,
        const float* seed_hidden_dev,
        std::size_t max_draft,
        std::vector<std::int32_t>& out_draft,
        std::int32_t eos_token = -1,
        std::int32_t eot_token = -1);

private:
    bool loaded_ = false;
    DeviceContext* ctx_ = nullptr;
    Gemma4MtpConfig cfg_{};
    std::uint64_t weight_bytes_ = 0;

    std::vector<UsmBuffer> weight_buffers_;
    TensorView pre_projection_;
    TensorView post_projection_;
    TensorView output_norm_;
    TensorView output_w_;     // tied assistant token_embd [vocab_size, 1024]
    TensorView rope_freqs_;   // [256] F32 proportional RoPE freqs for global layer
    std::vector<Gemma4MtpLayerWeights> layers_;

    // Pre-allocated zero-alloc GPU scratch buffers (~3 MiB total)
    UsmBuffer xh_buf_;          // Device [2 * backbone_hidden]
    UsmBuffer x_buf_;           // Device [hidden]
    UsmBuffer x_norm_buf_;      // Device [hidden]
    UsmBuffer res_buf_;         // Device [hidden]
    UsmBuffer q_buf_;           // Device [n_q_heads * max_hd]
    UsmBuffer attn_out_buf_;    // Device [n_q_heads * max_hd]
    UsmBuffer ffn_gate_buf_;    // Device [ffn_size]
    UsmBuffer ffn_up_buf_;      // Device [ffn_size]
    UsmBuffer h_next_buf_;      // Device [backbone_hidden]
    UsmBuffer logits_buf_;      // Device [vocab_size]
    UsmBuffer pos_rope_buf_;    // Shared [1] int32 = state.seq_len()
    UsmBuffer pos_kv_buf_;      // Shared [1] int32 = state.seq_len() - 1

    static constexpr std::size_t kFlashMaxSplits = 16;
    UsmBuffer flash_p_out_;
    UsmBuffer flash_p_m_;
    UsmBuffer flash_p_l_;
    kernels::FlashDecodeScratch flash_scratch_{};

    // GPU argmax scratch
    UsmBuffer argmax_blk_max_;  // Device [64]
    UsmBuffer argmax_blk_id_;   // Device [64]
    UsmBuffer argmax_out_max_;  // Shared [1]
    UsmBuffer argmax_out_id_;   // Shared [1]
};

}  // namespace iearc
