#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/attention_sycl.hpp"
#include "model/q4arc_loader.hpp"
#include "model/qwen35_model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace iearc {

// Native Qwen 4 Multi-Token Prediction (MTP / NextN `blk.40`) Speculative Drafter on Intel Arc SYCL:
//   - Loads `models/qwen4-35b-a3b.q4mtp` (30 tensors from `blk.40.*`, 64-byte aligned Q4ARC format)
//   - Dense weights (~48 MiB) reside in USM Device VRAM; 3D MoE experts (415 MiB) stay zero-copy mmap
//     and share the target model's `GpuExpertCache` LRU pool (layer index 40 -> 0 B extra MoE VRAM!)
//   - Shares target `token_embd` and `output.weight` LM head (0 B extra VRAM)
//   - Maintains its own compact 1-layer FP16 KV cache (+ optional QSA indexer cache) synchronized
//     with target `res_hc` pre-hc_head hidden states (`[M, 4 * 2048 = 8192]`)
//   - Supports Prefix State Cache snapshot/restore so multi-turn OpenCode/Pi chats stay 100% in sync!
class Qwen4MtpDrafter {
public:
    Qwen4MtpDrafter() = default;

    // Conservative VRAM estimate (dense weights + 64-tok scratch + 1-layer KV + QSA + slack) for WDDM headroom budgeting.
    static std::uint64_t estimate_vram_bytes(std::size_t max_seq_len) noexcept {
        const std::uint64_t dense_and_scratch = 116ULL * 1024ULL * 1024ULL;
        const std::uint64_t kv_bytes = static_cast<std::uint64_t>(max_seq_len) * 2ULL * 256ULL * 2ULL * 2ULL;
        const std::uint64_t qsa_bytes = static_cast<std::uint64_t>(max_seq_len) * 128ULL * 2ULL +
                                        static_cast<std::uint64_t>((max_seq_len + 3) / 4) * 128ULL * 2ULL;
        return dense_and_scratch + kv_bytes + qsa_bytes;
    }

    static Qwen4MtpDrafter load_q4mtp(
        DeviceContext& ctx,
        const std::string& q4mtp_path,
        const Qwen35Model& target,
        std::size_t max_seq_len,
        MemoryTracker* tracker = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    std::size_t seq_len() const noexcept { return seq_len_; }
    std::size_t max_seq_len() const noexcept { return max_seq_len_; }
    std::uint64_t device_weight_bytes() const noexcept { return device_weight_bytes_; }
    std::uint64_t mmap_weight_bytes() const noexcept { return mmap_weight_bytes_; }
    std::uint64_t kv_bytes() const noexcept { return kv_bytes_; }

    // Clears MTP KV state & pending_h for a new conversation/prompt.
    void clear(sycl::queue& q);

    // Dual-slot Prefix State Cache integration (Host RAM snapshots: conversation + system, 0 B extra VRAM!).
    void save_prefix(sycl::queue& q, const std::vector<std::int32_t>& prefix_tokens);
    void save_system_prefix(sycl::queue& q, const std::vector<std::int32_t>& system_tokens);
    bool try_restore_prefix(
        sycl::queue& q,
        const std::vector<std::int32_t>& prompt_tokens,
        std::size_t target_cached_prefix);

    // Synchronizes `blk.40` KV cache and `pending_h_dev_` after a target `forward()` chunk
    // (`chunk_M` tokens at `[start_pos .. start_pos + chunk_M - 1]` with `res_hc_dev [chunk_M, hc*H]`).
    // Skips LMHead computation for minimal prefill overhead (~2.5%).
    void process_target_chunk(
        Qwen35Model& target,
        const std::int32_t* chunk_tokens,
        std::size_t chunk_M,
        std::size_t start_pos,
        const float* res_hc_dev);

    // Synchronizes `blk.40` KV cache and `pending_h_dev_` after target `forward_verify()`:
    //   - Position `verify_start_pos` was already written accurately during step 0 of `draft()`.
    //   - If `n_accepted > 0`, updates positions `[verify_start_pos + 1 .. verify_start_pos + n_accepted]`
    //     using `(draft_tokens[0..n_accepted-1], verify_res_hc_dev[0..n_accepted-1])` (no LMHead).
    //   - Updates `pending_h_dev_ = verify_res_hc_dev[n_accepted]` and `seq_len_ = verify_start_pos + 1 + n_accepted`.
    void on_verify_accept(
        Qwen35Model& target,
        const std::int32_t* draft_tokens,
        std::size_t n_accepted,
        std::size_t verify_start_pos,
        const float* verify_res_hc_dev);

    // Autoregressively drafts up to `max_draft` candidate tokens starting from `(seed_token, pending_h_dev_)`
    // at `pos0 = seq_len_`. Writes exact KV at `pos0` and speculative KV at `pos0 + 1 .. pos0 + max_draft - 1`.
    void draft(
        Qwen35Model& target,
        std::int32_t seed_token,
        std::size_t max_draft,
        std::vector<std::int32_t>& out_draft,
        std::int32_t eos_token = -1,
        std::int32_t eot_token = -1);

private:
    void run_block(
        Qwen35Model& target,
        const std::int32_t* token_ids,
        std::size_t M,
        std::size_t start_pos,
        const float* h_in_dev,
        bool compute_logits);

    bool loaded_ = false;
    DeviceContext* ctx_ = nullptr;
    std::unique_ptr<Q4ArcFile> file_;

    std::size_t mtp_layer_idx_ = 40;
    std::size_t max_seq_len_ = 0;
    std::size_t max_chunk_ = 256;
    std::size_t seq_len_ = 0;
    std::size_t hc_ = 4;
    std::size_t H_ = 2048;
    std::size_t hc_dim_ = 8192;
    std::size_t hc_lr_ = 256;
    std::size_t n_q_heads_ = 16;
    std::size_t n_kv_heads_ = 2;
    std::size_t head_dim_ = 256;
    std::size_t rope_dim_ = 64;
    float rope_base_ = 10000000.0f;
    float rms_eps_ = 1e-6f;
    std::size_t expert_count_ = 256;
    std::size_t expert_used_count_ = 8;
    std::size_t expert_ffn_size_ = 512;
    std::size_t shexp_ffn_size_ = 512;
    std::size_t vocab_size_ = 248320;
    std::size_t qsa_idx_heads_ = 4;
    std::size_t qsa_idx_dim_ = 128;
    std::size_t qsa_top_k_ = 2048;
    std::size_t qsa_kpool_ = 4;

    bool moe_mmap_backed_ = true;
    std::uint64_t device_weight_bytes_ = 0;
    std::uint64_t mmap_weight_bytes_ = 0;
    std::uint64_t kv_bytes_ = 0;

    std::vector<UsmBuffer> weight_buffers_;
    // NextN projection + head
    TensorView enorm_;
    TensorView hnorm_;
    TensorView eh_proj_;
    TensorView hc_head_norm_;
    TensorView hc_head_down_;
    TensorView hc_head_up_;
    // Attention mHC + GQA + QSA
    TensorView hc_attn_norm_;
    TensorView hc_attn_down_inject_;
    TensorView hc_attn_up_;
    TensorView attn_q_;
    TensorView attn_k_;
    TensorView attn_v_;
    TensorView attn_q_norm_;
    TensorView attn_k_norm_;
    TensorView attn_output_;
    TensorView indexer_q_proj_;
    TensorView indexer_k_proj_;
    TensorView indexer_q_norm_;
    TensorView indexer_k_norm_;
    // FFN mHC + MoE + Shared Expert
    TensorView hc_ffn_norm_;
    TensorView hc_ffn_down_inject_;
    TensorView hc_ffn_up_;
    TensorView ffn_gate_inp_;
    TensorView ffn_gate_exps_;
    TensorView ffn_up_exps_;
    TensorView ffn_down_exps_;
    TensorView ffn_gate_inp_shexp_;
    TensorView ffn_gate_shexp_;
    TensorView ffn_up_shexp_;
    TensorView ffn_down_shexp_;

    // 1-layer KV cache + QSA indexer cache
    UsmBuffer k_cache_;
    UsmBuffer v_cache_;
    UsmBuffer qsa_k_raw_cache_;
    UsmBuffer qsa_k_pool_cache_;
    std::size_t qsa_max_blocks_ = 0;

    // Cross-step pending hidden state `h` (target pre-hc_head `res_hc` [hc_dim])
    UsmBuffer pending_h_dev_;
    UsmBuffer h_step_buf_;     // Device [hc_dim] for autoregressive draft chaining
    UsmBuffer h_in_buf_;       // Device [max_chunk_, hc_dim] shifted input h for chunk sync

    // Pre-allocated zero-alloc GPU scratch buffers
    UsmBuffer pos_buf_;          // Shared [max_chunk_]
    UsmBuffer embd_buf_;         // Device [max_chunk_, H]
    UsmBuffer e_norm_buf_;       // Device [max_chunk_, H]
    UsmBuffer h_norm_buf_;       // Device [max_chunk_, hc_dim]
    UsmBuffer eh_in_buf_;        // Device [max_chunk_ * hc, 2 * H]
    UsmBuffer res_hc_buf_;       // Device [max_chunk_, hc_dim]
    UsmBuffer hc_xn_buf_;        // Device [max_chunk_, hc_dim]
    UsmBuffer hc_lo_inj_buf_;    // Device [max_chunk_, hc_lr + hc]
    UsmBuffer hc_lo_buf_;        // Device [max_chunk_, hc_lr]
    UsmBuffer hc_inject_buf_;    // Device [max_chunk_, hc]
    UsmBuffer hc_gate_buf_;      // Device [max_chunk_, hc_dim]
    UsmBuffer x_buf_;            // Device [max_chunk_, H]
    UsmBuffer x_norm_buf_;       // Device [max_chunk_, H]
    UsmBuffer q_buf_;            // Device [max_chunk_, n_q_heads * 2 * head_dim]
    UsmBuffer kv_buf_;           // Device [max_chunk_, 2 * n_kv_heads * head_dim]
    UsmBuffer attn_out_buf_;     // Device [max_chunk_, n_q_heads * head_dim]
    UsmBuffer moe_router_logits_; // Device [max_chunk_, expert_count]
    UsmBuffer moe_topk_ids_;     // Shared [max_chunk_, expert_used_count]
    UsmBuffer moe_topk_weights_; // Device [max_chunk_, expert_used_count]
    UsmBuffer moe_mid_buf_;      // Device [max_chunk_, expert_used_count * expert_ffn_size]
    UsmBuffer shexp_gate_buf_;   // Device [max_chunk_, shexp_ffn_size]
    UsmBuffer shexp_up_buf_;     // Device [max_chunk_, shexp_ffn_size]
    UsmBuffer shexp_out_buf_;    // Device [max_chunk_, H]
    UsmBuffer qsa_k_raw_buf_;    // Device [max_chunk_, qsa_idx_dim]
    UsmBuffer qsa_q_buf_;        // Device [max_chunk_, qsa_idx_heads * qsa_idx_dim]
    UsmBuffer qsa_scores_buf_;   // Device [max_chunk_, qsa_scores_max_blocks_]
    UsmBuffer qsa_sel_blks_buf_; // Device [max_chunk_, n_top_blks]
    UsmBuffer qsa_sel_cnt_buf_;  // Device [max_chunk_]
    std::size_t qsa_scores_max_blocks_ = 0;

    UsmBuffer logits_buf_;       // Device [vocab_size]
    static constexpr std::size_t kFlashMaxSplits = 16;
    UsmBuffer flash_p_out_;
    UsmBuffer flash_p_m_;
    UsmBuffer flash_p_l_;
    kernels::FlashDecodeScratch flash_scratch_{};

    // GPU argmax scratch
    UsmBuffer argmax_blk_max_;
    UsmBuffer argmax_blk_id_;
    UsmBuffer argmax_out_max_;
    UsmBuffer argmax_out_id_;

    // Dual-slot Host-side Prefix State Cache snapshots (0 B VRAM): conversation + system
    struct PrefixSlot {
        std::vector<std::int32_t> tokens;
        std::vector<std::uint16_t> k;
        std::vector<std::uint16_t> v;
        std::vector<std::uint16_t> qsa_raw;
        std::vector<std::uint16_t> qsa_pool;
        std::vector<float> pending_h;
    };
    void save_prefix_slot(sycl::queue& q, const std::vector<std::int32_t>& tokens, PrefixSlot& slot);
    bool try_restore_slot(
        sycl::queue& q,
        const std::vector<std::int32_t>& prompt_tokens,
        std::size_t target_cached_prefix,
        const PrefixSlot& slot);

    PrefixSlot conv_prefix_slot_;
    PrefixSlot sys_prefix_slot_;
};

}  // namespace iearc
