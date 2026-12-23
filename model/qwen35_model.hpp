#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "model/gpu_expert_cache.hpp"
#include "model/ple_sidecar.hpp"
#include "model/q4arc_loader.hpp"
#include "runtime/kv_state.hpp"
#include "runtime/sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace iearc {

struct Qwen35Config {
    std::string architecture;
    std::string model_name;
    std::size_t vocab_size = 248320;
    std::size_t n_layers = 32;
    std::size_t hidden_size = 4096;
    std::size_t intermediate_size = 12288;
    std::size_t context_length = 262144;

    // Full Attention (GQA + output gate + partial RoPE)
    std::size_t full_attention_interval = 4;
    std::size_t n_q_heads = 16;
    std::size_t n_kv_heads = 4;
    std::size_t attn_head_dim = 256;
    std::size_t rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;

    // Gated DeltaNet / SSM
    std::size_t ssm_conv_kernel = 4;
    std::size_t ssm_state_size = 128;     // head_dim for Q/K/V in DeltaNet
    std::size_t ssm_group_count = 16;     // n_qk_heads
    std::size_t ssm_time_step_rank = 32;  // n_v_heads
    std::size_t ssm_inner_size = 4096;    // n_v_heads * state_size

    // Mixture-of-Experts (0 = dense Qwen3.5, >0 = Qwen3.5-MoE / Qwen4-MoE)
    std::size_t expert_count = 0;
    std::size_t expert_used_count = 0;
    std::size_t expert_ffn_size = 0;
    std::size_t shared_expert_ffn_size = 0;

    // Qwen4 (qwen4exp) Hyper-Connections (mHC) + Per-Layer Embeddings (PLE / Engram) + QSA Sparse Attention
    std::size_t hc_mult = 0;       // 0 = Qwen3.5 single stream, 4 = Qwen4 4-stream mHC
    std::size_t hc_low_rank = 0;   // 256 for Qwen4-35B-A3B
    bool has_ple = false;
    PleHashConfig ple{};
    std::size_t qsa_kpool = 0;        // 4 for Qwen4-35B-A3B (0 = dense GQA)
    std::size_t qsa_idx_heads = 0;    // 4
    std::size_t qsa_idx_dim = 0;      // 128
    std::size_t qsa_top_k = 0;        // 2048 -> 512 pooled blocks

    // Gemma 4 heterogeneous SWA/Global attention + final logit softcapping
    std::size_t attn_head_dim_swa = 0;   // 256
    std::size_t n_kv_heads_swa = 0;      // 8
    std::size_t rope_dim_swa = 0;        // 256
    float rope_freq_base_swa = 10000.0f;
    std::size_t sliding_window = 0;      // 1024 (Gemma4) / 128 (GPT-OSS)
    float final_logit_softcapping = 0.0f; // 30.0
    std::vector<std::uint8_t> is_swa_layer;

    // YaRN RoPE scaling (GPT-OSS: factor=32, orig_ctx=4096, mscale=1+0.1*ln(32))
    float yarn_factor = 1.0f;
    std::size_t yarn_orig_ctx = 0;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_mscale = 1.0f;

    // DeepSeek2 / GLM-4.7-Flash Multi-Head Latent Attention (MLA) + Sigmoid-Bias MoE
    std::size_t q_lora_rank = 0;          // 768
    std::size_t kv_lora_rank = 0;         // 512
    std::size_t attn_head_dim_mla_k = 0;  // 256 (192 nope + 64 rope)
    std::size_t attn_head_dim_mla_v = 0;  // 256
    std::size_t leading_dense_layers = 0; // 1 (blk.0 is dense FFN)
    std::size_t expert_gating_func = 0;   // 2 = SIGMOID, 1 = SOFTMAX
    float expert_weights_scale = 1.0f;    // 1.8 (GLM-4.7) / 2.5 (Nemotron-3-Nano)
    bool expert_weights_norm = true;
    std::size_t shared_expert_count = 0;  // 1

    // Nemotron-H Hybrid (Mamba-2 SSM + NoPE GQA + ReLU^2 MoE):
    //   0 = MoE/MLP layer, 1 = Attention layer (KV cache), 2 = Mamba-2 SSM layer
    std::vector<std::uint8_t> nemotron_layer_kind;

    bool is_moe() const noexcept { return expert_count > 0; }
    bool is_nemotron_h() const noexcept {
        return architecture == "nemotron_h_moe" || architecture == "nemotron_h";
    }
    bool layer_is_moe(std::size_t layer) const noexcept {
        if (is_nemotron_h()) {
            return is_moe() && layer < nemotron_layer_kind.size() && nemotron_layer_kind[layer] == 0;
        }
        return is_moe() && layer >= leading_dense_layers;
    }
    bool is_qwen4() const noexcept { return hc_mult > 1; }
    bool is_gemma4() const noexcept { return architecture == "gemma4"; }
    bool is_qwen3_moe() const noexcept { return architecture == "qwen3moe"; }
    bool is_gpt_oss() const noexcept { return architecture == "gpt-oss"; }
    bool is_deepseek2() const noexcept { return architecture == "deepseek2"; }
    bool has_qsa() const noexcept { return qsa_kpool > 0 && qsa_idx_heads > 0 && qsa_idx_dim > 0 && qsa_top_k > 0; }

    bool is_full_attention_layer(std::size_t layer) const noexcept {
        if (is_nemotron_h()) {
            return layer < nemotron_layer_kind.size() && nemotron_layer_kind[layer] == 1;
        }
        if (is_gemma4() || is_qwen3_moe() || is_gpt_oss() || is_deepseek2()) return true;
        return ((layer + 1) % full_attention_interval) == 0;
    }

    bool layer_is_swa(std::size_t layer) const noexcept {
        return (is_gemma4() || is_gpt_oss()) && layer < is_swa_layer.size() && is_swa_layer[layer] != 0;
    }

    HybridStateConfig to_state_config(
        std::size_t max_seq_len,
        std::size_t max_prefill_chunk = 512) const noexcept {
        HybridStateConfig sc;
        sc.n_layers = n_layers;
        sc.full_attention_interval = full_attention_interval;
        sc.max_seq_len = max_seq_len;
        sc.n_kv_heads = n_kv_heads;
        sc.attn_head_dim = attn_head_dim;
        sc.ssm_n_v_heads = ssm_time_step_rank;
        sc.ssm_head_dim = ssm_state_size;
        sc.ssm_conv_channels = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;
        sc.ssm_conv_kernel = ssm_conv_kernel;
        if (is_nemotron_h()) {
            sc.layer_kind = nemotron_layer_kind;
            sc.ssm_n_v_heads = ssm_time_step_rank;
            sc.ssm_head_dim = (ssm_time_step_rank > 0) ? (ssm_inner_size / ssm_time_step_rank) : 64;
            sc.ssm_state_size = ssm_state_size;
            sc.ssm_conv_channels = ssm_inner_size + 2 * ssm_group_count * ssm_state_size;
            sc.ssm_conv_kernel = ssm_conv_kernel;
        }
        if (has_ple && hc_mult > 0) {
            sc.ple_conv_channels = hc_mult * hidden_size;
            sc.ple_conv_hist = (ple.conv_kernel - 1) * ple.ngram_size;
        }
        if (has_qsa()) {
            sc.qsa_kpool = qsa_kpool;
            sc.qsa_idx_dim = qsa_idx_dim;
        }
        if (is_qwen3_moe()) {
            sc.full_attention_interval = 1;
        }
        if (is_deepseek2()) {
            sc.is_mla = true;
            sc.full_attention_interval = 1;
            sc.n_kv_heads = 1;
            sc.attn_head_dim = kv_lora_rank + rope_dim;
        }
        if (is_gemma4() || is_gpt_oss()) {
            sc.is_gemma4 = true;  // Enables heterogeneous SWA ring-buffer + Global KV cache
            sc.swa_window = sliding_window;
            // Ring buffer must hold at least `sliding_window + max_prefill_chunk` so writing M
            // tokens in a prefill chunk never overwrites the W-1 history slots needed by token 0!
            sc.swa_ring_size = sliding_window + std::max<std::size_t>(max_prefill_chunk, 512) + 16;
            sc.n_kv_heads_swa = n_kv_heads_swa;
            sc.attn_head_dim_swa = attn_head_dim_swa;
            sc.is_swa_layer = is_swa_layer;
        }
        return sc;
    }
};

class Qwen35Model {
public:
    Qwen35Model(
        DeviceContext& ctx,
        const Q4ArcFile& file,
        std::size_t max_prefill_chunk = 256,
        AllocKind weight_alloc_kind = AllocKind::Device,
        MemoryTracker* tracker = nullptr,
        const std::string& ple_gguf_path = "",
        std::uint64_t device_headroom_bytes = 1200ULL * 1024 * 1024);
    ~Qwen35Model();

    static Qwen35Config parse_config(const Q4ArcFile& file);

    const Qwen35Config& config() const noexcept { return cfg_; }
    std::uint64_t weight_bytes() const noexcept { return weight_bytes_; }
    std::uint64_t active_weight_bytes() const noexcept { return active_weight_bytes_; }
    std::uint64_t device_weight_bytes() const noexcept { return device_weight_bytes_; }
    std::uint64_t mmap_weight_bytes() const noexcept { return mmap_weight_bytes_; }
    std::size_t mmap_moe_layers() const noexcept { return mmap_moe_layers_; }
    std::size_t gpu_expert_cache_slots() const noexcept { return gpu_expert_cache_.num_slots(); }
    std::uint64_t gpu_expert_cache_bytes() const noexcept { return gpu_expert_cache_.pool_bytes(); }
    std::size_t gpu_expert_cache_occupied() const noexcept { return gpu_expert_cache_.occupied_slots(); }
    std::uint64_t gpu_expert_cache_hits() const noexcept { return gpu_expert_cache_.hits(); }
    std::uint64_t gpu_expert_cache_misses() const noexcept { return gpu_expert_cache_.misses(); }
    double gpu_expert_cache_hit_rate() const noexcept { return gpu_expert_cache_.hit_rate(); }
    void reset_gpu_expert_cache_stats() noexcept { gpu_expert_cache_.reset_stats(); }
    std::size_t max_prefill_chunk() const noexcept { return max_prefill_chunk_; }

    // Runs a chunked prefill or single-token decode forward pass and computes logits in VRAM
    // (when `compute_logits == true`). Use `sample_logits()` for fast zero-copy GPU argmax/top-k
    // sampling, or `copy_logits_to_host()` if raw FP32 host logits are needed.
    // If `on_chunk_done` returns false between prefill chunks, aborts early and returns nullptr.
    const float* forward(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        const std::function<bool()>& on_chunk_done = {},
        bool compute_logits = true);

    // Fast GPU Argmax / Threshold-Filtered Candidate Sampler directly on VRAM logits_buf_!
    // Eliminates 1 MB D2H copy + CPU full-vocab scan (~6-8 ms/tok -> <0.15 ms/tok).
    std::int32_t sample_logits(
        Sampler& sampler,
        const std::vector<std::int32_t>* recent_tokens = nullptr,
        std::size_t row = 0);

    // Copies `n_rows * vocab_size` logits from VRAM logits_buf_ into `dst_host` (for --debug/tests).
    void copy_logits_to_host(std::vector<float>& dst_host, std::size_t n_rows = 1);

    // Multimodal chunked prefill: tokens where `is_custom_mask[t] != 0` inject
    // `custom_embd_override + t * hidden_size` directly in place of `token_embd[token_ids[t]]`
    // (while `token_ids[t]` still drives Qwen4 PLE hashing, e.g. 248056 = <|image_pad|>).
    // Optional `mrope_pos_override` provides [n_tokens, 3] (t, h, w) 3D IMRoPE coordinates.
    const float* forward_multimodal(
        const std::int32_t* token_ids,
        const float* custom_embd_override,
        const std::uint8_t* is_custom_mask,
        std::size_t n_tokens,
        HybridSequenceState& state,
        const std::int32_t* mrope_pos_override = nullptr,
        const std::function<bool()>& on_chunk_done = {});

    // Speculative verification forward pass (1 <= n_tokens <= kMaxVerifyTokens):
    // Evaluates all `n_tokens` in ONE batched pass (reading weights once!), records optional
    // per-token SSM/Conv1D checkpoints in `checkpoints`, and returns host-readable logits
    // of shape [n_tokens, vocab_size].
    static constexpr std::size_t kMaxVerifyTokens = 6;  // 1 current + up to 5 draft tokens

    // Returns device pointer to post-output_norm hidden state row [hidden_size] from the
    // most recent forward / forward_verify call (used by Gemma 4 MTP Assistant drafter).
    const float* last_hidden_device(std::size_t row = 0) const noexcept {
        return last_hidden_buf_.valid()
            ? (last_hidden_buf_.as<float>() + row * cfg_.hidden_size)
            : nullptr;
    }

    // Qwen 4 Native MTP (`blk.40`) integration hooks:
    //   - `qwen4_res_hc_device()` exposes pre-hc_head `[M, hc * hidden]` from the latest forward/verify
    //   - `set_qwen4_chunk_callback()` notifies Qwen4MtpDrafter after each chunk of `forward()`
    using Qwen4ChunkHiddenCallback = std::function<void(
        const std::int32_t* chunk_tokens,
        std::size_t chunk_M,
        std::size_t chunk_start_pos,
        const float* res_hc_dev)>;
    void set_qwen4_chunk_callback(Qwen4ChunkHiddenCallback cb) { qwen4_chunk_cb_ = std::move(cb); }
    const float* qwen4_res_hc_device() const noexcept {
        return res_hc_buf_.valid() ? res_hc_buf_.as<float>() : nullptr;
    }
    const TensorView& output_weight() const noexcept { return output_w_; }
    GpuExpertCache& gpu_expert_cache() noexcept { return gpu_expert_cache_; }
    const kernels::MoeGroupedScratch& moe_grouped_scratch() const noexcept { return moe_grouped_scratch_; }
    void embed_tokens_f32(const std::int32_t* token_ids, std::size_t M, float* dst_dev);

    // Looks up a single token embedding and scales by `scale` directly into `dst_dev` [hidden_size].
    void embed_single_token_scaled(std::int32_t token_id, float scale, float* dst_dev);
    const float* forward_verify(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        SpecCheckpointBuffer* checkpoints = nullptr);

private:
    struct LayerWeights {
        bool is_full_attn = false;
        bool moe_mmap_backed = false;  // true if 3D MoE experts stay in zero-copy mmap (0 WDDM VRAM!)

        // Shared norms & Dense FFN (when !is_moe)
        TensorView attn_norm;
        TensorView post_attn_norm;
        TensorView ffn_gate;
        TensorView ffn_up;
        TensorView ffn_down;

        // MoE FFN (when is_moe)
        TensorView ffn_gate_inp;        // [n_experts, hidden] F32 router
        TensorView ffn_gate_exps;       // [n_experts, moe_inter, hidden] Q4_ARC
        TensorView ffn_up_exps;         // [n_experts, moe_inter, hidden] Q4_ARC
        TensorView ffn_down_exps;       // [n_experts, hidden, moe_inter] Q4_ARC
        TensorView ffn_gate_inp_shexp;  // [hidden] F32 shared expert sigmoid gate
        TensorView ffn_gate_shexp;      // [shexp_inter, hidden] Q4_ARC
        TensorView ffn_up_shexp;        // [shexp_inter, hidden] Q4_ARC
        TensorView ffn_down_shexp;      // [hidden, shexp_inter] Q4_ARC

        // Full GQA Attention weights
        TensorView attn_q;       // [n_q_heads * 2 * head_dim, hidden_size]
        TensorView attn_k;       // [n_kv_heads * head_dim, hidden_size]
        TensorView attn_v;       // [n_kv_heads * head_dim, hidden_size]
        TensorView attn_q_norm;  // [head_dim]
        TensorView attn_k_norm;  // [head_dim]
        TensorView attn_output;  // [hidden_size, n_q_heads * head_dim]
        // Optional Qwen4 QSA Sparse Attention Indexer weights (on full-attn layers)
        TensorView indexer_q_proj;  // [qsa_idx_heads * qsa_idx_dim, hidden_size]
        TensorView indexer_k_proj;  // [qsa_idx_dim, hidden_size]
        TensorView indexer_q_norm;  // [qsa_idx_dim] F32
        TensorView indexer_k_norm;  // [qsa_idx_dim] F32

        // Gated DeltaNet / Mamba-2 SSM weights
        TensorView attn_qkv;       // [8192, hidden_size] (Qwen3.5)
        TensorView attn_gate;      // [4096, hidden_size] (Qwen3.5)
        TensorView attn_qkv_gate;  // [12288, hidden_size] (Qwen4 fused)
        TensorView ssm_in;         // [d_in_proj, hidden_size] (Nemotron-H Mamba-2)
        TensorView ssm_conv1d;     // [8192, 4] or [6144, 4]
        TensorView ssm_conv1d_b;   // [6144] F32 (Nemotron-H Mamba-2)
        TensorView ssm_a;          // [32] or [64]
        TensorView ssm_d;          // [64] (Nemotron-H Mamba-2 skip D)
        TensorView ssm_dt_bias;    // [32] or [64]
        TensorView ssm_alpha;      // [32, hidden_size] (Qwen3.5)
        TensorView ssm_beta;       // [32, hidden_size] (Qwen3.5)
        TensorView ssm_beta_alpha; // [64, hidden_size] (Qwen4 fused [beta|alpha])
        TensorView ssm_norm;       // [128] or [8, 512]
        TensorView ssm_out;        // [hidden_size, 4096]

        // Qwen4 mHC 4-stream Hyper-Connection weights
        TensorView hc_attn_norm;         // [hc * hidden] F32
        TensorView hc_attn_down_inject;  // [low_rank + hc, hc * hidden]
        TensorView hc_attn_up;           // [hc * hidden, low_rank]
        TensorView hc_ffn_norm;          // [hc * hidden] F32
        TensorView hc_ffn_down_inject;   // [low_rank + hc, hc * hidden]
        TensorView hc_ffn_up;            // [hc * hidden, low_rank]

        // Qwen4 PLE / Engram block (only on ple_layer, e.g. blk.1)
        bool has_ple = false;
        TensorView ple_key;        // [hc * hidden, hidden]
        TensorView ple_value;      // [hidden, hidden]
        TensorView ple_norm_key;   // [hc * hidden] F32
        TensorView ple_norm_query; // [hc * hidden] F32
        TensorView ple_norm_conv;  // [hc * hidden] F32
        TensorView ple_conv1d;     // [hc * hidden, 4] F32

        // Gemma 4 dual-path FFN/MoE norms & scales
        bool is_swa = false;
        bool has_attn_v = true;
        TensorView ffn_norm;             // [hidden] F32
        TensorView pre_ffw_norm_2;       // [hidden] F32
        TensorView post_ffw_norm_1;      // [hidden] F32
        TensorView post_ffw_norm_2;      // [hidden] F32
        TensorView post_ffw_norm;        // [hidden] F32
        TensorView ffn_gate_inp_scale;   // [hidden] F32
        TensorView ffn_down_exps_scale;  // [n_experts] F32
        TensorView layer_output_scale;   // [1] F32

        // GPT-OSS attention biases, learned sinks, and MoE biases
        TensorView attn_q_bias;          // [n_q_heads * head_dim] F32
        TensorView attn_k_bias;          // [n_kv_heads * head_dim] F32
        TensorView attn_v_bias;          // [n_kv_heads * head_dim] F32
        TensorView attn_output_bias;     // [hidden] F32
        TensorView attn_sinks;           // [n_q_heads] F32
        TensorView ffn_gate_inp_bias;    // [n_experts] F32
        TensorView ffn_gate_exps_bias;   // [n_experts, moe_inter] F32
        TensorView ffn_up_exps_bias;     // [n_experts, moe_inter] F32
        TensorView ffn_down_exps_bias;   // [n_experts, hidden] F32

        // DeepSeek2 / GLM-4.7-Flash MLA & Sigmoid-Bias MoE weights
        TensorView attn_q_a;             // [q_lora_rank, hidden]
        TensorView attn_q_a_norm;        // [q_lora_rank] F32
        TensorView attn_q_b;             // [n_q_heads * head_k_mla, q_lora_rank]
        TensorView attn_kv_a_mqa;        // [kv_lora_rank + rope_dim, hidden]
        TensorView attn_kv_a_norm;       // [kv_lora_rank] F32
        TensorView attn_k_b;             // [n_q_heads, kv_lora_rank, nope_dim]
        TensorView attn_v_b;             // [n_q_heads, head_v_mla, kv_lora_rank]
        TensorView exp_probs_b;          // [n_experts] F32
    };

    void load_tensor(
        const Q4ArcFile& file,
        const std::string& name,
        TensorView& dst,
        AllocKind preferred_kind,
        MemoryTracker* tracker,
        bool is_moe_expert_tensor = false);
    void forward_chunk(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        bool compute_logits,
        bool all_token_logits = false,
        SpecCheckpointBuffer* checkpoints = nullptr,
        const float* custom_embd_override = nullptr,
        const std::uint8_t* is_custom_mask = nullptr,
        const std::int32_t* mrope_pos_override = nullptr);
    void forward_chunk_gemma4(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        bool compute_logits,
        bool all_token_logits);
    void forward_chunk_gpt_oss(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        bool compute_logits,
        bool all_token_logits);
    void forward_chunk_deepseek2(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        bool compute_logits,
        bool all_token_logits);
    void forward_chunk_nemotron_h(
        const std::int32_t* token_ids,
        std::size_t n_tokens,
        HybridSequenceState& state,
        bool compute_logits,
        bool all_token_logits,
        SpecCheckpointBuffer* checkpoints = nullptr);

    DeviceContext& ctx_;
    Qwen35Config cfg_;
    std::size_t max_prefill_chunk_ = 256;
    std::uint64_t weight_bytes_ = 0;
    std::uint64_t active_weight_bytes_ = 0;
    std::uint64_t device_weight_bytes_ = 0;
    std::uint64_t mmap_weight_bytes_ = 0;
    std::uint64_t device_weight_budget_ = 0;
    bool token_embd_mmap_ = false;
    bool has_mmap_moe_ = false;
    std::size_t mmap_moe_layers_ = 0;

    // Owning USM buffers for all weights
    std::vector<UsmBuffer> weight_buffers_;
    TensorView token_embd_;
    TensorView output_norm_;
    TensorView output_w_;
    // Qwen4 final Hyper-Connection head (replaces output_norm_)
    TensorView output_hc_norm_;
    TensorView output_hc_down_;
    TensorView output_hc_up_;
    // Gemma 4 global proportional RoPE inverse frequency divisors ([head_dim/2] F32)
    TensorView rope_freqs_;
    // GPT-OSS precomputed YaRN RoPE inverse frequencies ([rope_dim/2] F32 in USM Device)
    UsmBuffer yarn_inv_freqs_buf_;
    PleSidecarTable ple_sidecar_;
    std::vector<LayerWeights> layers_;

    // Pre-allocated zero-alloc activation scratch buffers (USM Device + Shared for I/O)
    UsmBuffer tok_ids_buf_;     // Shared [max_prefill_chunk] int32
    UsmBuffer pos_buf_;         // Shared [max_prefill_chunk] int32
    UsmBuffer mrope_pos_buf_;   // Shared [max_prefill_chunk * 3] int32 (optional 3D IMRoPE t,h,w)
    UsmBuffer embd_host_buf_;   // Shared [max_prefill_chunk, hidden] for zero-VRAM mmap token_embd
    UsmBuffer x_buf_;           // Device [max_prefill_chunk, hidden]
    UsmBuffer x_norm_buf_;      // Device [max_prefill_chunk, hidden]
    UsmBuffer q_or_qkv_buf_;    // Device [max_prefill_chunk, max(q_gate_dim, ssm_qkv_dim)]
    UsmBuffer qkv_conv_buf_;    // Device [max_prefill_chunk, ssm_qkv_dim]
    UsmBuffer kv_or_z_buf_;     // Device [max_prefill_chunk, max(2*kv_dim, ssm_inner)]
    UsmBuffer alpha_buf_;       // Device [max_prefill_chunk, ssm_n_v_heads]
    UsmBuffer beta_buf_;        // Device [max_prefill_chunk, ssm_n_v_heads]
    UsmBuffer attn_out_buf_;    // Device [max_prefill_chunk, max(n_q_heads*head_dim, ssm_inner)]
    UsmBuffer ffn_gate_buf_;    // Device [max_prefill_chunk, max(intermediate, shexp_inter)]
    UsmBuffer ffn_up_buf_;      // Device [max_prefill_chunk, max(intermediate, shexp_inter)]
    UsmBuffer logits_buf_;      // Device [kMaxVerifyTokens * vocab_size]
    UsmBuffer last_hidden_buf_; // Device [kMaxVerifyTokens * hidden_size] (post-output_norm for MTP)

    // MoE scratch buffers (allocated only when cfg_.is_moe())
    UsmBuffer moe_router_logits_;  // Device [max_prefill_chunk, expert_count]
    UsmBuffer moe_topk_ids_;       // Shared [max_prefill_chunk, top_k]
    UsmBuffer moe_topk_weights_;   // Shared [max_prefill_chunk, top_k] (when mmap MoE) or Device
    UsmBuffer moe_mid_buf_;        // Device [max_prefill_chunk, top_k, expert_ffn_size]
    UsmBuffer moe_shexp_out_;      // Device [max_prefill_chunk, hidden]
    // Tiny VRAM scratch (~16 KiB) for Expert-Grouped MoE Prefill (M >= 8)
    UsmBuffer moe_grp_sorted_mk_;
    UsmBuffer moe_grp_tile_exp_;
    UsmBuffer moe_grp_tile_start_;
    UsmBuffer moe_grp_tile_len_;
    UsmBuffer moe_grp_tile_cnt_;
    kernels::MoeGroupedScratch moe_grouped_scratch_{};
    // Strata-style Dynamic GPU Expert Cache (O(1) LRU USM Device pool for mmap MoE layers)
    GpuExpertCache gpu_expert_cache_;
    // Tiny host staging buffers for fallback CPU execution if GPU cache cannot fit
    std::vector<float> moe_cpu_x_norm_;
    std::vector<float> moe_cpu_out_;
    std::vector<float> moe_cpu_mid_;
    struct CpuMoEPool;
    std::unique_ptr<CpuMoEPool> cpu_moe_pool_;

    // Qwen4 mHC + PLE + fused DeltaNet scratch buffers (allocated only when cfg_.is_qwen4())
    UsmBuffer res_hc_buf_;         // Device [M, hc * hidden]
    UsmBuffer hc_xn_buf_;          // Device [M, hc * hidden]
    UsmBuffer hc_lo_inj_buf_;      // Device [M, low_rank + hc]
    UsmBuffer hc_lo_buf_;          // Device [M, low_rank]
    UsmBuffer hc_inject_buf_;      // Device [M, hc]
    UsmBuffer hc_gate_buf_;        // Device [M, hc * hidden]
    UsmBuffer qkv_gate_buf_;       // Device [M, ssm_qkv_dim + ssm_inner]
    UsmBuffer beta_alpha_buf_;     // Device [M, 2 * ssm_n_v_heads]
    UsmBuffer ple_emb_host_buf_;   // Shared [M, hidden]
    UsmBuffer ple_emb_dev_buf_;    // Device [M, hidden]
    UsmBuffer ple_key_buf_;        // Device [M, hc * hidden]
    UsmBuffer ple_val_buf_;        // Device [M, hidden]
    UsmBuffer ple_gated_buf_;      // Device [M, hc * hidden]
    UsmBuffer ple_normed_buf_;     // Device [M, hc * hidden]
    // Qwen4 QSA Sparse Attention scratch buffers
    UsmBuffer qsa_k_raw_buf_;       // Device [M, qsa_idx_dim]
    UsmBuffer qsa_q_buf_;           // Device [M, qsa_idx_heads * qsa_idx_dim]
    UsmBuffer qsa_scores_buf_;      // Device [M, qsa_scores_max_blocks_] (grown lazily if max_seq > initial)
    std::size_t qsa_scores_max_blocks_ = 0;
    UsmBuffer qsa_sel_blocks_buf_;  // Device [M, qsa_top_k / qsa_kpool] int32
    UsmBuffer qsa_sel_counts_buf_;  // Device [M] int32

    // FlashDecoding Split-KV scratch (+ Gemma 4 residual buffer + DeepSeek2 MLA buffers)
    UsmBuffer gemma_res_buf_;
    UsmBuffer mla_q_a_buf_;
    UsmBuffer mla_q_abs_buf_;
    UsmBuffer mla_attn_lat_buf_;
    static constexpr std::size_t kFlashMaxSplits = 16;
    UsmBuffer flash_p_out_;
    UsmBuffer flash_p_m_;
    UsmBuffer flash_p_l_;
    kernels::FlashDecodeScratch flash_scratch_{};

    // Fast GPU Logit Argmax / Adaptive Histogram Filter scratch buffers (Device atomics only!)
    static constexpr std::size_t kGpuSampleMaxCands = 4096;
    UsmBuffer sample_blk_max_;       // Device [64] float
    UsmBuffer sample_blk_id_;        // Device [64] int32
    UsmBuffer sample_hist_;          // Device [128] uint32
    UsmBuffer sample_dev_cand_vals_; // Device [kGpuSampleMaxCands] float
    UsmBuffer sample_dev_cand_ids_;  // Device [kGpuSampleMaxCands] int32
    UsmBuffer sample_dev_cand_cnt_;  // Device [1] uint32
    UsmBuffer sample_chosen_cut_;    // Device [1] float
    UsmBuffer sample_out_max_;       // Shared [1] float
    UsmBuffer sample_out_argmax_;    // Shared [1] int32
    UsmBuffer sample_cand_count_;    // Shared [1] uint32
    UsmBuffer sample_pen_ids_;       // Shared (resized lazily when penalties active)
    std::size_t sample_pen_cap_ = 0;
    std::vector<std::uint8_t> sample_seen_host_;
    std::vector<float> logits_host_fallback_;
    Qwen4ChunkHiddenCallback qwen4_chunk_cb_;
};

}  // namespace iearc
