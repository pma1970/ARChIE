#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace iearc {

struct HybridStateConfig {
    std::size_t n_layers = 0;
    std::size_t full_attention_interval = 4;  // layer idx % interval == interval - 1 -> full attn
    std::size_t max_seq_len = 8192;

    // Full GQA Attention parameters
    std::size_t n_kv_heads = 4;
    std::size_t attn_head_dim = 256;

    // Gated DeltaNet / Mamba-2 SSM parameters
    std::size_t ssm_n_v_heads = 32;
    std::size_t ssm_head_dim = 128;
    std::size_t ssm_state_size = 0;   // 0 -> defaults to ssm_head_dim (DeltaNet 128x128); Mamba-2 uses 128 with head_dim=64
    std::size_t ssm_conv_channels = 8192;
    std::size_t ssm_conv_kernel = 4;  // stores kernel-1 = 3 history slots

    // Optional per-layer state kind override (Nemotron-H: 0 = MoE/MLP stateless, 1 = Attention KV, 2 = Mamba-2 SSM)
    std::vector<std::uint8_t> layer_kind;

    // Optional Qwen4 PLE dilated conv1d state (0 = disabled, e.g. Qwen 3.5)
    std::size_t ple_conv_channels = 0;  // hc * hidden_size = 8192
    std::size_t ple_conv_hist = 0;      // (conv_kernel - 1) * ngram_size = 9

    // Optional Qwen4 QSA Sparse Attention Indexer caches (0 = disabled)
    std::size_t qsa_kpool = 0;          // 4 for Qwen4-35B-A3B
    std::size_t qsa_idx_dim = 0;        // 128 for Qwen4-35B-A3B

    // Optional DeepSeek2 / GLM-4.7-Flash MLA single-buffer latent KV cache (V is first kv_lora_rank of K!)
    bool is_mla = false;

    // Optional Gemma 4 heterogeneous SWA/Global KV cache (zero SSM layers!)
    bool is_gemma4 = false;
    std::size_t swa_window = 0;         // 1024 for Gemma 4 26B-A4B
    std::size_t swa_ring_size = 0;      // 1040 (1024 + 16 speculative rollback slack)
    std::size_t n_kv_heads_swa = 0;     // 8
    std::size_t attn_head_dim_swa = 0;  // 256
    std::vector<std::uint8_t> is_swa_layer;

    std::size_t effective_ssm_state_size() const noexcept {
        return (ssm_state_size > 0) ? ssm_state_size : ssm_head_dim;
    }

    bool is_full_attention_layer(std::size_t layer) const noexcept {
        if (!layer_kind.empty() && layer < layer_kind.size()) {
            return layer_kind[layer] == 1;
        }
        if (is_gemma4 || is_mla) return true;
        return ((layer + 1) % full_attention_interval) == 0;
    }

    bool is_ssm_layer(std::size_t layer) const noexcept {
        if (!layer_kind.empty() && layer < layer_kind.size()) {
            return layer_kind[layer] == 2;
        }
        return !is_full_attention_layer(layer);
    }

    bool layer_is_swa(std::size_t layer) const noexcept {
        return is_gemma4 && layer < is_swa_layer.size() && is_swa_layer[layer] != 0;
    }

    // Exact USM Device footprint of one HybridSequenceState (KV + QSA + DeltaNet/Mamba2 + Conv + PLE)
    std::uint64_t estimate_state_bytes() const noexcept {
        if (is_mla) {
            return static_cast<std::uint64_t>(n_layers) * max_seq_len * attn_head_dim * sizeof(sycl::half);
        }
        if (is_gemma4) {
            std::uint64_t total = 0;
            const std::uint64_t swa_kv =
                static_cast<std::uint64_t>(swa_ring_size) * n_kv_heads_swa * attn_head_dim_swa * sizeof(sycl::half);
            const std::uint64_t glb_kv =
                static_cast<std::uint64_t>(max_seq_len) * n_kv_heads * attn_head_dim * sizeof(sycl::half);
            for (std::size_t l = 0; l < n_layers; ++l) {
                total += 2ULL * (layer_is_swa(l) ? swa_kv : glb_kv);
            }
            return total;
        }
        std::uint64_t n_attn = 0, n_ssm = 0;
        for (std::size_t l = 0; l < n_layers; ++l) {
            if (is_full_attention_layer(l)) ++n_attn;
            else if (is_ssm_layer(l)) ++n_ssm;
        }
        const std::uint64_t kv_layer =
            static_cast<std::uint64_t>(max_seq_len) * n_kv_heads * attn_head_dim * sizeof(sycl::half);
        const bool has_qsa = (qsa_kpool > 0 && qsa_idx_dim > 0);
        const std::uint64_t qsa_raw =
            has_qsa ? (static_cast<std::uint64_t>(max_seq_len) * qsa_idx_dim * sizeof(sycl::half)) : 0;
        const std::uint64_t qsa_pool =
            has_qsa ? (static_cast<std::uint64_t>(max_seq_len / qsa_kpool) * qsa_idx_dim * sizeof(sycl::half)) : 0;
        const std::uint64_t ssm_layer =
            static_cast<std::uint64_t>(ssm_n_v_heads) * ssm_head_dim * effective_ssm_state_size() * sizeof(float);
        const std::uint64_t conv_layer =
            static_cast<std::uint64_t>(ssm_conv_kernel - 1) * ssm_conv_channels * sizeof(float);
        const std::uint64_t ple_bytes =
            (ple_conv_channels > 0 && ple_conv_hist > 0)
                ? (static_cast<std::uint64_t>(ple_conv_hist) * ple_conv_channels * sizeof(float))
                : 0;
        return n_attn * (2 * kv_layer + qsa_raw + qsa_pool) +
               n_ssm * (ssm_layer + conv_layer) +
               ple_bytes;
    }

    // Exact USM Device footprint of one SpecCheckpointBuffer
    std::uint64_t estimate_spec_checkpoint_bytes(std::size_t max_draft = 4) const noexcept {
        std::uint64_t n_ssm = 0;
        for (std::size_t l = 0; l < n_layers; ++l) {
            if (is_ssm_layer(l)) ++n_ssm;
        }
        const std::uint64_t ssm_layer =
            static_cast<std::uint64_t>(ssm_n_v_heads) * ssm_head_dim * effective_ssm_state_size() * sizeof(float);
        const std::uint64_t conv_layer =
            static_cast<std::uint64_t>(ssm_conv_kernel - 1) * ssm_conv_channels * sizeof(float);
        const std::uint64_t ple_bytes =
            (ple_conv_channels > 0 && ple_conv_hist > 0)
                ? (static_cast<std::uint64_t>(ple_conv_hist) * ple_conv_channels * sizeof(float))
                : 0;
        return static_cast<std::uint64_t>(max_draft) * (n_ssm * (ssm_layer + conv_layer) + ple_bytes);
    }
};

// Holds all GPU-resident state for one active sequence:
//   - FP16 K/V caches for full-attention layers only
//   - FP32 DeltaNet [n_v_heads, head_dim, head_dim] & Conv1D [3, channels] states for SSM layers
class HybridSequenceState {
public:
    HybridSequenceState(
        DeviceContext& ctx,
        const HybridStateConfig& cfg,
        MemoryTracker* tracker = nullptr);

    void clear(sycl::queue& q);

    const HybridStateConfig& config() const noexcept { return cfg_; }
    std::size_t seq_len() const noexcept { return seq_len_; }
    std::int64_t mrope_pos_delta() const noexcept { return mrope_pos_delta_; }
    void set_mrope_pos_delta(std::int64_t delta) noexcept { mrope_pos_delta_ = delta; }
    void set_seq_len(std::size_t len) noexcept {
        seq_len_ = len;
        if (token_history_.size() > len) token_history_.resize(len);
    }
    void advance(std::size_t delta) noexcept { seq_len_ += delta; }
    void append_tokens(const std::int32_t* tokens, std::size_t n) {
        token_history_.insert(token_history_.end(), tokens, tokens + n);
    }
    const std::vector<std::int32_t>& token_history() const noexcept { return token_history_; }

    sycl::half* k_cache(std::size_t layer) noexcept;
    sycl::half* v_cache(std::size_t layer) noexcept;
    sycl::half* qsa_k_raw_cache(std::size_t layer) noexcept;
    sycl::half* qsa_k_pool_cache(std::size_t layer) noexcept;
    std::size_t qsa_max_blocks() const noexcept {
        return (cfg_.qsa_kpool > 0) ? (cfg_.max_seq_len / cfg_.qsa_kpool) : 0;
    }
    float* ssm_state(std::size_t layer) noexcept;
    float* conv_state(std::size_t layer) noexcept;
    float* ple_conv_state() noexcept { return ple_conv_state_.valid() ? ple_conv_state_.as<float>() : nullptr; }

    std::size_t kv_layer_bytes() const noexcept { return kv_layer_bytes_; }
    std::size_t ssm_layer_bytes() const noexcept { return ssm_layer_bytes_; }
    std::size_t conv_layer_bytes() const noexcept { return conv_layer_bytes_; }

    // Copy/restore exact prefix state snapshot (for PrefixStateCache)
    void copy_from(sycl::queue& q, const HybridSequenceState& src, std::size_t prefix_len);

    // Zero-VRAM Host RAM snapshot container for secondary system_prefix slot
    struct HostSnapshot {
        std::size_t seq_len = 0;
        std::int64_t mrope_pos_delta = 0;
        std::vector<std::vector<std::uint8_t>> k_bytes;
        std::vector<std::vector<std::uint8_t>> v_bytes;
        std::vector<std::vector<std::uint8_t>> qsa_raw_bytes;
        std::vector<std::vector<std::uint8_t>> qsa_pool_bytes;
        std::vector<std::vector<std::uint8_t>> ssm_bytes;
        std::vector<std::vector<std::uint8_t>> conv_bytes;
        std::vector<std::uint8_t> ple_conv_bytes;
        std::vector<std::int32_t> token_history;
    };
    void export_to_host(sycl::queue& q, std::size_t prefix_len, HostSnapshot& out) const;
    void import_from_host(sycl::queue& q, const HostSnapshot& src);

private:
    HybridStateConfig cfg_;
    std::size_t seq_len_ = 0;
    std::int64_t mrope_pos_delta_ = 0;

    // Maps global layer index -> compact index inside full_attn or ssm arrays (-1 if N/A)
    std::vector<int> attn_layer_map_;
    std::vector<int> ssm_layer_map_;

    std::size_t kv_layer_bytes_ = 0;
    std::size_t ssm_layer_bytes_ = 0;
    std::size_t conv_layer_bytes_ = 0;

    std::vector<UsmBuffer> k_caches_;
    std::vector<UsmBuffer> v_caches_;
    std::vector<UsmBuffer> qsa_k_raw_caches_;
    std::vector<UsmBuffer> qsa_k_pool_caches_;
    std::vector<UsmBuffer> ssm_states_;
    std::vector<UsmBuffer> conv_states_;
    UsmBuffer ple_conv_state_;
    std::vector<std::int32_t> token_history_;
};

// Dual-Slot Prefix KV + Recurrent State Cache for coding agents (OpenCode / Pi):
//   - Primary Slot (USM Device VRAM): latest full conversation_prefix (e.g. 18K -> 22K -> 28K tokens!)
//     Restores in ~2-4 ms D2D so multi-turn tool-use loops skip 95-99% of prefill!
//     (Pure-attention models like Qwen3-Coder also support partial longest-common-prefix restore!)
//   - Secondary Slot (Host RAM, 0 B extra VRAM!): stable system+tools prefix so starting a brand-new
//     chat session still hits the ~5K system prompt cache in ~5 ms H2D!
class PrefixStateCache {
public:
    PrefixStateCache(
        DeviceContext& ctx,
        const HybridStateConfig& cfg,
        MemoryTracker* tracker = nullptr);

    // Saves full conversation prefix into Primary VRAM slot
    void save(sycl::queue& q, const std::vector<std::int32_t>& prefix_tokens,
              const HybridSequenceState& src);

    // Saves stable system+tools prefix into Secondary Host RAM slot (0 B VRAM; skipped if unchanged)
    void save_system(sycl::queue& q, const std::vector<std::int32_t>& system_tokens,
                     const HybridSequenceState& src);

    // Restores whichever slot (Primary VRAM or Secondary Host) gives the longest valid match
    // strictly shorter than `prompt_tokens.size()` and returns the number of skipped tokens.
    std::size_t try_restore(
        sycl::queue& q,
        const std::vector<std::int32_t>& prompt_tokens,
        HybridSequenceState& dst) const;

    void invalidate() noexcept {
        cached_tokens_.clear();
        sys_cached_tokens_.clear();
    }
    std::size_t cached_len() const noexcept { return cached_tokens_.size(); }
    std::size_t system_cached_len() const noexcept { return sys_cached_tokens_.size(); }

private:
    bool supports_partial_lcp() const noexcept;

    std::vector<std::int32_t> cached_tokens_;
    HybridSequenceState snapshot_;

    std::vector<std::int32_t> sys_cached_tokens_;
    HybridSequenceState::HostSnapshot sys_snapshot_;
};

// Lightweight GPU checkpoint ring for zero-replay speculative decoding rollback on hybrid SSM layers.
// Stores `max_draft` intermediate SSM/Conv1D snapshots (~200 MiB USM Device for max_draft=4 on Qwen3.5-9B).
class SpecCheckpointBuffer {
public:
    SpecCheckpointBuffer(
        DeviceContext& ctx,
        const HybridStateConfig& cfg,
        std::size_t max_draft = 4,
        MemoryTracker* tracker = nullptr);

    std::size_t max_draft() const noexcept { return max_draft_; }
    float* ssm_history(std::size_t layer) noexcept;
    float* conv_history(std::size_t layer) noexcept;
    float* ple_conv_history() noexcept { return ple_conv_history_.valid() ? ple_conv_history_.as<float>() : nullptr; }

    // Restores SSM & Conv1D states captured after token `step_idx` (0 <= step_idx < max_draft)
    // and rewinds `dst.seq_len` to `new_seq_len`.
    void restore_step(
        sycl::queue& q,
        std::size_t step_idx,
        HybridSequenceState& dst,
        std::size_t new_seq_len) const;

private:
    HybridStateConfig cfg_;
    std::size_t max_draft_ = 4;
    std::vector<int> ssm_layer_map_;
    std::size_t ssm_layer_bytes_ = 0;
    std::size_t conv_layer_bytes_ = 0;
    std::size_t ple_conv_bytes_ = 0;
    std::vector<UsmBuffer> ssm_histories_;
    std::vector<UsmBuffer> conv_histories_;
    UsmBuffer ple_conv_history_;
};

}  // namespace iearc
