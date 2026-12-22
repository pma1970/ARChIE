#include "model/qwen4_mtp.hpp"

#include "core/log.hpp"
#include "kernels/attention_sycl.hpp"
#include "kernels/gemm_q4_sycl.hpp"
#include "kernels/gemv_q4_sycl.hpp"
#include "kernels/moe_q4_sycl.hpp"
#include "kernels/ops_sycl.hpp"
#include "kernels/qwen4_sycl.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace iearc {

namespace {

sycl::event mtp_linear_f32(
    sycl::queue& q,
    const float* X,
    const TensorView& W,
    float* Y,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const float* residual = nullptr) {
    if (is_q4_dtype(W.dtype)) {
        return kernels::gemm_q4_arc_f32(q, X, W, Y, M, N, K, residual);
    }
    if (is_q8_dtype(W.dtype)) {
        return kernels::gemm_q8_arc_f32(q, X, W, Y, M, N, K, residual);
    }
    if (W.dtype == DType::F16) {
        return kernels::gemm_fp16_f32(q, X, W.ptr<sycl::half>(), Y, M, N, K, residual);
    }
    if (W.dtype == DType::F32) {
        return kernels::gemm_f32(q, X, W.ptr<float>(), Y, M, N, K, residual);
    }
    throw std::runtime_error("Unsupported weight dtype in Qwen4MtpDrafter: " + W.name);
}

// Broadcasts e_norm[M, H] across hc streams and concatenates with h_norm[M, hc, H] -> eh_in[M * hc, 2 * H].
sycl::event eh_concat_broadcast_f32(
    sycl::queue& q,
    const float* e_norm,
    const float* h_norm,
    float* eh_in,
    std::size_t M,
    std::size_t hc,
    std::size_t H) {
    const std::size_t rows = M * hc;
    const std::size_t H4 = H >> 2;
    constexpr std::size_t kWgSize = 256;
    const std::size_t wg_per_row = (H4 + kWgSize - 1) / kWgSize;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(rows, wg_per_row * kWgSize), sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_global_id(0);
                const std::size_t d4 = item.get_global_id(1);
                if (d4 >= H4) return;
                const std::size_t m = row / hc;
                const auto* e4 = reinterpret_cast<const sycl::float4*>(e_norm + m * H);
                const auto* h4 = reinterpret_cast<const sycl::float4*>(h_norm + row * H);
                auto* dst4 = reinterpret_cast<sycl::float4*>(eh_in + row * (2 * H));
                dst4[d4] = e4[d4];
                dst4[H4 + d4] = h4[d4];
            });
    });
}

}  // namespace

Qwen4MtpDrafter Qwen4MtpDrafter::load_q4mtp(
    DeviceContext& ctx,
    const std::string& q4mtp_path,
    const Qwen35Model& target,
    std::size_t max_seq_len,
    MemoryTracker* tracker) {
    ScopedTimer timer("load_qwen4_mtp");
    Qwen4MtpDrafter out;
    out.ctx_ = &ctx;
    out.file_ = std::make_unique<Q4ArcFile>(Q4ArcFile::open(q4mtp_path));

    const Qwen35Config& tcfg = target.config();
    out.mtp_layer_idx_ = tcfg.n_layers;  // blk.40
    out.max_seq_len_ = max_seq_len;
    // Cap internal MTP scratch at 64 tokens (4x smaller VRAM footprint ~20 MiB vs 85 MiB, still hits full DPAS!)
    out.max_chunk_ = std::min<std::size_t>(target.max_prefill_chunk(), 64u);
    out.hc_ = tcfg.hc_mult;
    out.H_ = tcfg.hidden_size;
    out.hc_dim_ = out.hc_ * out.H_;
    out.hc_lr_ = tcfg.hc_low_rank;
    out.n_q_heads_ = tcfg.n_q_heads;
    out.n_kv_heads_ = tcfg.n_kv_heads;
    out.head_dim_ = tcfg.attn_head_dim;
    out.rope_dim_ = tcfg.rope_dim;
    out.rope_base_ = tcfg.rope_freq_base;
    out.rms_eps_ = tcfg.rms_eps;
    out.expert_count_ = tcfg.expert_count;
    out.expert_used_count_ = tcfg.expert_used_count;
    out.expert_ffn_size_ = tcfg.expert_ffn_size;
    out.shexp_ffn_size_ = tcfg.shared_expert_ffn_size;
    out.vocab_size_ = tcfg.vocab_size;
    out.qsa_idx_heads_ = tcfg.qsa_idx_heads;
    out.qsa_idx_dim_ = tcfg.qsa_idx_dim;
    out.qsa_top_k_ = tcfg.qsa_top_k;
    out.qsa_kpool_ = tcfg.qsa_kpool;

    const std::string p = "blk." + std::to_string(out.mtp_layer_idx_) + ".";
    const Q4ArcFile& f = *out.file_;

    auto load_dev = [&](const std::string& name, TensorView& tv) {
        UsmBuffer buf = f.materialize_tensor(name, ctx, tv, AllocKind::Device, tracker);
        out.device_weight_bytes_ += tv.byte_size;
        out.weight_buffers_.push_back(std::move(buf));
    };

    out.weight_buffers_.reserve(32);
    load_dev(p + "nextn.enorm.weight", out.enorm_);
    load_dev(p + "nextn.hnorm.weight", out.hnorm_);
    load_dev(p + "nextn.eh_proj.weight", out.eh_proj_);
    load_dev(p + "nextn.hc_head_norm.weight", out.hc_head_norm_);
    load_dev(p + "nextn.hc_head_down.weight", out.hc_head_down_);
    load_dev(p + "nextn.hc_head_up.weight", out.hc_head_up_);

    load_dev(p + "hc_attn_norm.weight", out.hc_attn_norm_);
    load_dev(p + "hc_attn_down_inject.weight", out.hc_attn_down_inject_);
    load_dev(p + "hc_attn_up.weight", out.hc_attn_up_);
    load_dev(p + "attn_q.weight", out.attn_q_);
    load_dev(p + "attn_k.weight", out.attn_k_);
    load_dev(p + "attn_v.weight", out.attn_v_);
    load_dev(p + "attn_q_norm.weight", out.attn_q_norm_);
    load_dev(p + "attn_k_norm.weight", out.attn_k_norm_);
    load_dev(p + "attn_output.weight", out.attn_output_);

    if (tcfg.has_qsa() && f.has_tensor(p + "indexer.q_proj.weight")) {
        load_dev(p + "indexer.q_proj.weight", out.indexer_q_proj_);
        load_dev(p + "indexer.k_proj.weight", out.indexer_k_proj_);
        load_dev(p + "indexer.q_norm.weight", out.indexer_q_norm_);
        load_dev(p + "indexer.k_norm.weight", out.indexer_k_norm_);
    }

    load_dev(p + "hc_ffn_norm.weight", out.hc_ffn_norm_);
    load_dev(p + "hc_ffn_down_inject.weight", out.hc_ffn_down_inject_);
    load_dev(p + "hc_ffn_up.weight", out.hc_ffn_up_);
    load_dev(p + "ffn_gate_inp.weight", out.ffn_gate_inp_);
    load_dev(p + "ffn_gate_inp_shexp.weight", out.ffn_gate_inp_shexp_);
    load_dev(p + "ffn_gate_shexp.weight", out.ffn_gate_shexp_);
    load_dev(p + "ffn_up_shexp.weight", out.ffn_up_shexp_);
    load_dev(p + "ffn_down_shexp.weight", out.ffn_down_shexp_);

    // 3D MoE experts: share target's GpuExpertCache LRU pool (0 B extra VRAM!) whenever enabled!
    if (target.gpu_expert_cache_slots() > 0) {
        out.moe_mmap_backed_ = true;
        out.ffn_gate_exps_ = f.mmap_tensor(p + "ffn_gate_exps.weight");
        out.ffn_up_exps_ = f.mmap_tensor(p + "ffn_up_exps.weight");
        out.ffn_down_exps_ = f.mmap_tensor(p + "ffn_down_exps.weight");
        out.mmap_weight_bytes_ =
            out.ffn_gate_exps_.byte_size + out.ffn_up_exps_.byte_size + out.ffn_down_exps_.byte_size;
        // Sequentially warm mmap pages into OS RAM cache so first draft has zero NVMe page faults
        volatile std::uint8_t sink = 0;
        for (const TensorView* tv : {&out.ffn_gate_exps_, &out.ffn_up_exps_, &out.ffn_down_exps_}) {
            const auto* p8 = static_cast<const std::uint8_t*>(tv->data);
            for (std::size_t off = 0; off < tv->byte_size; off += 4096) {
                sink ^= p8[off];
            }
        }
        (void)sink;
    } else {
        out.moe_mmap_backed_ = false;
        load_dev(p + "ffn_gate_exps.weight", out.ffn_gate_exps_);
        load_dev(p + "ffn_up_exps.weight", out.ffn_up_exps_);
        load_dev(p + "ffn_down_exps.weight", out.ffn_down_exps_);
    }

    // Allocate 1-layer FP16 KV cache (+ optional QSA indexer cache)
    const std::size_t kv_elems = out.max_seq_len_ * out.n_kv_heads_ * out.head_dim_;
    out.k_cache_ = UsmBuffer::allocate(ctx, kv_elems * sizeof(sycl::half), AllocKind::Device, tracker, "q4mtp_k");
    out.v_cache_ = UsmBuffer::allocate(ctx, kv_elems * sizeof(sycl::half), AllocKind::Device, tracker, "q4mtp_v");
    out.kv_bytes_ = 2ULL * kv_elems * sizeof(sycl::half);
    if (out.indexer_k_proj_.data != nullptr && out.qsa_kpool_ > 0) {
        out.qsa_max_blocks_ = (out.max_seq_len_ + out.qsa_kpool_ - 1) / out.qsa_kpool_;
        const std::size_t raw_b = out.max_seq_len_ * out.qsa_idx_dim_ * sizeof(sycl::half);
        const std::size_t pool_b = out.qsa_max_blocks_ * out.qsa_idx_dim_ * sizeof(sycl::half);
        out.qsa_k_raw_cache_ = UsmBuffer::allocate(ctx, raw_b, AllocKind::Device, tracker, "q4mtp_qsa_raw");
        out.qsa_k_pool_cache_ = UsmBuffer::allocate(ctx, pool_b, AllocKind::Device, tracker, "q4mtp_qsa_pool");
        out.kv_bytes_ += raw_b + pool_b;
    }

    // Allocate compact reusable GPU scratch buffers
    const std::size_t M = out.max_chunk_;
    out.pending_h_dev_ = UsmBuffer::allocate(ctx, out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_pend_h");
    out.h_step_buf_ = UsmBuffer::allocate(ctx, out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_h_step");
    out.h_in_buf_ = UsmBuffer::allocate(ctx, M * out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_h_in");
    out.pos_buf_ = UsmBuffer::allocate(ctx, M * sizeof(std::int32_t), AllocKind::Shared, tracker, "q4mtp_pos");
    out.embd_buf_ = UsmBuffer::allocate(ctx, M * out.H_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_embd");
    out.e_norm_buf_ = UsmBuffer::allocate(ctx, M * out.H_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_enorm");
    out.h_norm_buf_ = UsmBuffer::allocate(ctx, M * out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_hnorm");
    out.eh_in_buf_ = UsmBuffer::allocate(ctx, M * out.hc_ * 2 * out.H_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_eh_in");
    out.res_hc_buf_ = UsmBuffer::allocate(ctx, M * out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_res_hc");
    out.hc_xn_buf_ = UsmBuffer::allocate(ctx, M * out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_hc_xn");
    out.hc_lo_inj_buf_ = UsmBuffer::allocate(ctx, M * (out.hc_lr_ + out.hc_) * sizeof(float), AllocKind::Device, tracker, "q4mtp_hc_li");
    out.hc_lo_buf_ = UsmBuffer::allocate(ctx, M * out.hc_lr_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_hc_lo");
    out.hc_inject_buf_ = UsmBuffer::allocate(ctx, M * out.hc_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_hc_inj");
    out.hc_gate_buf_ = UsmBuffer::allocate(ctx, M * out.hc_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_hc_gate");
    out.x_buf_ = UsmBuffer::allocate(ctx, M * out.H_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_x");
    out.x_norm_buf_ = UsmBuffer::allocate(ctx, M * out.H_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_xn");
    out.q_buf_ = UsmBuffer::allocate(ctx, M * out.n_q_heads_ * 2 * out.head_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_q");
    out.kv_buf_ = UsmBuffer::allocate(ctx, M * 2 * out.n_kv_heads_ * out.head_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_kv");
    out.attn_out_buf_ = UsmBuffer::allocate(ctx, M * out.n_q_heads_ * out.head_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_ao");

    out.moe_router_logits_ = UsmBuffer::allocate(ctx, M * out.expert_count_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_rlog");
    out.moe_topk_ids_ = UsmBuffer::allocate(
        ctx, M * out.expert_used_count_ * sizeof(std::int32_t),
        out.moe_mmap_backed_ ? AllocKind::Shared : AllocKind::Device, tracker, "q4mtp_tids");
    out.moe_topk_weights_ = UsmBuffer::allocate(ctx, M * out.expert_used_count_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_tw");
    out.moe_mid_buf_ = UsmBuffer::allocate(ctx, M * out.expert_used_count_ * out.expert_ffn_size_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_mid");
    out.shexp_gate_buf_ = UsmBuffer::allocate(ctx, M * out.shexp_ffn_size_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_sg");
    out.shexp_up_buf_ = UsmBuffer::allocate(ctx, M * out.shexp_ffn_size_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_su");
    out.shexp_out_buf_ = UsmBuffer::allocate(ctx, M * out.H_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_so");

    if (out.indexer_k_proj_.data != nullptr && out.qsa_kpool_ > 0) {
        const std::size_t n_top_blks = out.qsa_top_k_ / out.qsa_kpool_;
        out.qsa_k_raw_buf_ = UsmBuffer::allocate(ctx, M * out.qsa_idx_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_qkr");
        out.qsa_q_buf_ = UsmBuffer::allocate(ctx, M * out.qsa_idx_heads_ * out.qsa_idx_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_qq");
        out.qsa_scores_max_blocks_ = std::max<std::size_t>(4096, out.qsa_max_blocks_);
        out.qsa_scores_buf_ = UsmBuffer::allocate(ctx, M * out.qsa_scores_max_blocks_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_qsc");
        out.qsa_sel_blks_buf_ = UsmBuffer::allocate(ctx, M * n_top_blks * sizeof(std::int32_t), AllocKind::Device, tracker, "q4mtp_qsb");
        out.qsa_sel_cnt_buf_ = UsmBuffer::allocate(ctx, M * sizeof(std::int32_t), AllocKind::Device, tracker, "q4mtp_qsn");
    }

    out.logits_buf_ = UsmBuffer::allocate(ctx, out.vocab_size_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_logits");

    out.flash_p_out_ = UsmBuffer::allocate(ctx, out.n_q_heads_ * kFlashMaxSplits * out.head_dim_ * sizeof(float), AllocKind::Device, tracker, "q4mtp_fpo");
    out.flash_p_m_ = UsmBuffer::allocate(ctx, out.n_q_heads_ * kFlashMaxSplits * sizeof(float), AllocKind::Device, tracker, "q4mtp_fpm");
    out.flash_p_l_ = UsmBuffer::allocate(ctx, out.n_q_heads_ * kFlashMaxSplits * sizeof(float), AllocKind::Device, tracker, "q4mtp_fpl");
    out.flash_scratch_ = kernels::FlashDecodeScratch{
        out.flash_p_out_.as<float>(), out.flash_p_m_.as<float>(), out.flash_p_l_.as<float>(), kFlashMaxSplits
    };

    out.argmax_blk_max_ = UsmBuffer::allocate(ctx, 64 * sizeof(float), AllocKind::Device, tracker, "q4mtp_am_bm");
    out.argmax_blk_id_ = UsmBuffer::allocate(ctx, 64 * sizeof(std::int32_t), AllocKind::Device, tracker, "q4mtp_am_bi");
    out.argmax_out_max_ = UsmBuffer::allocate(ctx, sizeof(float), AllocKind::Shared, tracker, "q4mtp_am_om");
    out.argmax_out_id_ = UsmBuffer::allocate(ctx, sizeof(std::int32_t), AllocKind::Shared, tracker, "q4mtp_am_oi");

    out.clear(ctx.queue());
    ctx.sync();
    out.loaded_ = true;

    std::ostringstream oss;
    oss << "Loaded Qwen 4 Native MTP (blk." << out.mtp_layer_idx_
        << ", Device=" << format_bytes(out.device_weight_bytes_)
        << ", KV=" << format_bytes(out.kv_bytes_)
        << (out.moe_mmap_backed_
                ? (", MoE=" + format_bytes(out.mmap_weight_bytes_) + " mmap via shared GPU-LRU cache")
                : ", MoE=Device")
        << ") in " << static_cast<int>(timer.elapsed_ms()) << " ms";
    log_msg(LogLevel::Info, "mtp", oss.str());
    return out;
}

void Qwen4MtpDrafter::clear(sycl::queue& q) {
    seq_len_ = 0;
    if (pending_h_dev_.valid()) {
        q.memset(pending_h_dev_.data(), 0, hc_dim_ * sizeof(float));
    }
}

void Qwen4MtpDrafter::save_prefix_slot(
    sycl::queue& q,
    const std::vector<std::int32_t>& prefix_tokens,
    PrefixSlot& slot) {
    if (!loaded_ || prefix_tokens.empty() || seq_len_ != prefix_tokens.size()) {
        return;
    }
    const std::size_t n = prefix_tokens.size();
    const std::size_t kv_elems = n * n_kv_heads_ * head_dim_;
    slot.tokens = prefix_tokens;
    slot.k.resize(kv_elems);
    slot.v.resize(kv_elems);
    slot.pending_h.resize(hc_dim_);
    q.memcpy(slot.k.data(), k_cache_.data(), kv_elems * sizeof(std::uint16_t));
    q.memcpy(slot.v.data(), v_cache_.data(), kv_elems * sizeof(std::uint16_t));
    q.memcpy(slot.pending_h.data(), pending_h_dev_.data(), hc_dim_ * sizeof(float));
    if (qsa_k_raw_cache_.valid() && qsa_k_pool_cache_.valid() && qsa_kpool_ > 0) {
        const std::size_t raw_elems = n * qsa_idx_dim_;
        const std::size_t pool_elems = ((n + qsa_kpool_ - 1) / qsa_kpool_) * qsa_idx_dim_;
        slot.qsa_raw.resize(raw_elems);
        slot.qsa_pool.resize(pool_elems);
        q.memcpy(slot.qsa_raw.data(), qsa_k_raw_cache_.data(), raw_elems * sizeof(std::uint16_t));
        q.memcpy(slot.qsa_pool.data(), qsa_k_pool_cache_.data(), pool_elems * sizeof(std::uint16_t));
    }
    q.wait_and_throw();
}

void Qwen4MtpDrafter::save_prefix(sycl::queue& q, const std::vector<std::int32_t>& prefix_tokens) {
    save_prefix_slot(q, prefix_tokens, conv_prefix_slot_);
}

void Qwen4MtpDrafter::save_system_prefix(sycl::queue& q, const std::vector<std::int32_t>& system_tokens) {
    if (sys_prefix_slot_.tokens == system_tokens) return;
    save_prefix_slot(q, system_tokens, sys_prefix_slot_);
}

bool Qwen4MtpDrafter::try_restore_slot(
    sycl::queue& q,
    const std::vector<std::int32_t>& prompt_tokens,
    std::size_t target_cached_prefix,
    const PrefixSlot& slot) {
    if (!loaded_ || target_cached_prefix == 0 || slot.tokens.size() != target_cached_prefix ||
        prompt_tokens.size() < target_cached_prefix) {
        return false;
    }
    for (std::size_t i = 0; i < target_cached_prefix; ++i) {
        if (prompt_tokens[i] != slot.tokens[i]) return false;
    }
    const std::size_t kv_elems = target_cached_prefix * n_kv_heads_ * head_dim_;
    q.memcpy(k_cache_.data(), slot.k.data(), kv_elems * sizeof(std::uint16_t));
    q.memcpy(v_cache_.data(), slot.v.data(), kv_elems * sizeof(std::uint16_t));
    q.memcpy(pending_h_dev_.data(), slot.pending_h.data(), hc_dim_ * sizeof(float));
    if (qsa_k_raw_cache_.valid() && !slot.qsa_raw.empty()) {
        q.memcpy(qsa_k_raw_cache_.data(), slot.qsa_raw.data(), slot.qsa_raw.size() * sizeof(std::uint16_t));
        q.memcpy(qsa_k_pool_cache_.data(), slot.qsa_pool.data(), slot.qsa_pool.size() * sizeof(std::uint16_t));
    }
    q.wait_and_throw();
    seq_len_ = target_cached_prefix;
    return true;
}

bool Qwen4MtpDrafter::try_restore_prefix(
    sycl::queue& q,
    const std::vector<std::int32_t>& prompt_tokens,
    std::size_t target_cached_prefix) {
    if (try_restore_slot(q, prompt_tokens, target_cached_prefix, conv_prefix_slot_)) {
        return true;
    }
    return try_restore_slot(q, prompt_tokens, target_cached_prefix, sys_prefix_slot_);
}

void Qwen4MtpDrafter::run_block(
    Qwen35Model& target,
    const std::int32_t* token_ids,
    std::size_t M,
    std::size_t start_pos,
    const float* h_in_dev,
    bool compute_logits) {
    if (M == 0 || start_pos + M > max_seq_len_) return;
    sycl::queue& q = ctx_->queue();

    auto* pos_ptr = pos_buf_.as<std::int32_t>();
    for (std::size_t t = 0; t < M; ++t) {
        pos_ptr[t] = static_cast<std::int32_t>(start_pos + t);
    }

    float* embd = embd_buf_.as<float>();
    float* e_norm = e_norm_buf_.as<float>();
    float* h_norm = h_norm_buf_.as<float>();
    float* eh_in = eh_in_buf_.as<float>();
    float* res_hc = res_hc_buf_.as<float>();
    float* hc_xn = hc_xn_buf_.as<float>();
    float* hc_lo_inj = hc_lo_inj_buf_.as<float>();
    float* hc_lo = hc_lo_buf_.as<float>();
    float* hc_inject = hc_inject_buf_.as<float>();
    float* hc_gate = hc_gate_buf_.as<float>();
    float* x = x_buf_.as<float>();
    float* x_norm = x_norm_buf_.as<float>();

    // 1. Shared target token embedding lookup -> embd[M, H]
    target.embed_tokens_f32(token_ids, M, embd);

    // 2. NextN input fusion:
    //    h_norm = RMSNorm(h_in [M, hc*H], blk.40.nextn.hnorm [hc*H])  (single RMS over whole hc*H!)
    //    e_norm = RMSNorm(embd [M, H],    blk.40.nextn.enorm [H])
    //    eh_in[m, s] = [e_norm[m] ; h_norm[m, s]] -> eh_proj -> res_hc[M, hc, H]
    kernels::rmsnorm_f32(q, h_in_dev, hnorm_.ptr<float>(), h_norm, M, hc_dim_, rms_eps_);
    kernels::rmsnorm_f32(q, embd, enorm_.ptr<float>(), e_norm, M, H_, rms_eps_);
    eh_concat_broadcast_f32(q, e_norm, h_norm, eh_in, M, hc_, H_);
    mtp_linear_f32(q, eh_in, eh_proj_, res_hc, M * hc_, H_, 2 * H_);

    auto run_hc_mix = [&](const float* src_hc,
                          const TensorView& w_norm,
                          const TensorView& w_down_inj,
                          const TensorView& w_down_only,
                          const TensorView& w_up,
                          float* out_mixed,
                          float* out_inject,
                          std::size_t cur_m) {
        kernels::hc_grouped_rmsnorm_f32(q, src_hc, w_norm.ptr<float>(), hc_xn, cur_m, hc_, H_, rms_eps_);
        const TensorView& w_dn = (w_down_inj.data != nullptr) ? w_down_inj : w_down_only;
        const bool can_fuse_m1 = (cur_m == 1) &&
            (is_q8_dtype(w_dn.dtype) || is_q4_dtype(w_dn.dtype)) &&
            (is_q8_dtype(w_up.dtype) || is_q4_dtype(w_up.dtype)) &&
            ((hc_dim_ % 128) == 0) && ((hc_lr_ % 128) == 0);
        if (can_fuse_m1) {
            kernels::hc_down_split_silu_m1_f32(
                q, hc_xn, w_dn, hc_lo, (w_down_inj.data != nullptr) ? out_inject : nullptr, hc_lr_, hc_, hc_dim_);
            kernels::hc_up_pre_gate_mean_m1_f32(q, hc_lo, w_up, hc_xn, out_mixed, hc_, H_, hc_lr_);
            return;
        }
        if (w_down_inj.data != nullptr) {
            mtp_linear_f32(q, hc_xn, w_down_inj, hc_lo_inj, cur_m, hc_lr_ + hc_, hc_dim_);
            kernels::hc_split_scale_silu_f32(q, hc_lo_inj, hc_lo, out_inject, cur_m, hc_lr_, hc_);
        } else {
            mtp_linear_f32(q, hc_xn, w_down_only, hc_lo_inj, cur_m, hc_lr_, hc_dim_);
            kernels::hc_split_scale_silu_f32(q, hc_lo_inj, hc_lo, nullptr, cur_m, hc_lr_, hc_);
        }
        mtp_linear_f32(q, hc_lo, w_up, hc_gate, cur_m, hc_dim_, hc_lr_);
        kernels::hc_pre_gate_mean_f32(q, hc_xn, hc_gate, out_mixed, cur_m, hc_, H_);
    };

    // 3. Full GQA Attention with mHC + optional QSA sparse indexer (exact match to blk.39!)
    const std::size_t q_proj_dim = n_q_heads_ * 2 * head_dim_;
    const std::size_t q_stride = 2 * head_dim_;
    const std::size_t kv_dim = n_kv_heads_ * head_dim_;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    run_hc_mix(res_hc, hc_attn_norm_, hc_attn_down_inject_, TensorView{}, hc_attn_up_, x_norm, hc_inject, M);

    float* q_buf = q_buf_.as<float>();
    float* k_buf = kv_buf_.as<float>();
    float* v_buf = k_buf + M * kv_dim;
    float* attn_out = attn_out_buf_.as<float>();

    mtp_linear_f32(q, x_norm, attn_q_, q_buf, M, q_proj_dim, H_);
    mtp_linear_f32(q, x_norm, attn_k_, k_buf, M, kv_dim, H_);
    mtp_linear_f32(q, x_norm, attn_v_, v_buf, M, kv_dim, H_);

    kernels::partial_rope_f32(
        q, q_buf, attn_q_norm_.ptr<float>(), q_buf, pos_ptr,
        M, n_q_heads_, head_dim_, rope_dim_, rope_base_, rms_eps_, 0.0f, q_stride, nullptr);

    kernels::rope_and_kv_write_fp16(
        q, k_buf, v_buf, attn_k_norm_.ptr<float>(),
        k_cache_.as<sycl::half>(), v_cache_.as<sycl::half>(), pos_ptr,
        M, n_kv_heads_, head_dim_, rope_dim_, rope_base_, rms_eps_, 0.0f, nullptr);

    const std::int32_t* qsa_sel_blks = nullptr;
    const std::int32_t* qsa_sel_cnts = nullptr;
    std::size_t qsa_n_top_blks = 0;
    if (indexer_k_proj_.data != nullptr && qsa_k_raw_cache_.valid() && qsa_kpool_ > 0) {
        mtp_linear_f32(q, x_norm, indexer_k_proj_, qsa_k_raw_buf_.as<float>(), M, qsa_idx_dim_, H_);
        kernels::qsa_store_and_pool_k_fp16(
            q, qsa_k_raw_buf_.as<float>(), indexer_k_norm_.ptr<float>(),
            qsa_k_raw_cache_.as<sycl::half>(), qsa_k_pool_cache_.as<sycl::half>(),
            start_pos, M, qsa_idx_dim_, qsa_kpool_, rope_dim_, rope_base_, rms_eps_, 0);
        qsa_n_top_blks = qsa_top_k_ / qsa_kpool_;
        const std::size_t max_vis_blks = (start_pos + M) / qsa_kpool_;
        if (max_vis_blks > qsa_n_top_blks) {
            mtp_linear_f32(q, x_norm, indexer_q_proj_, qsa_q_buf_.as<float>(), M, qsa_idx_heads_ * qsa_idx_dim_, H_);
            kernels::partial_rope_f32(
                q, qsa_q_buf_.as<float>(), indexer_q_norm_.ptr<float>(), qsa_q_buf_.as<float>(), pos_ptr,
                M, qsa_idx_heads_, qsa_idx_dim_, rope_dim_, rope_base_, rms_eps_, 0.0f, qsa_idx_dim_, nullptr);
            kernels::qsa_score_topk_f32(
                q, qsa_q_buf_.as<float>(), qsa_k_pool_cache_.as<sycl::half>(), pos_ptr,
                qsa_scores_buf_.as<float>(), qsa_sel_blks_buf_.as<std::int32_t>(),
                qsa_sel_cnt_buf_.as<std::int32_t>(),
                M, qsa_idx_heads_, qsa_idx_dim_, qsa_kpool_, qsa_scores_max_blocks_, qsa_n_top_blks);
            qsa_sel_blks = qsa_sel_blks_buf_.as<std::int32_t>();
            qsa_sel_cnts = qsa_sel_cnt_buf_.as<std::int32_t>();
        }
    }

    kernels::attention_gqa_causal_f32(
        q, q_buf, q_buf + head_dim_,
        k_cache_.as<sycl::half>(), v_cache_.as<sycl::half>(),
        attn_out, pos_ptr,
        M, n_q_heads_, n_kv_heads_, head_dim_, attn_scale,
        q_stride, q_stride,
        (M == 1) ? &flash_scratch_ : nullptr,
        start_pos + M,
        qsa_sel_blks, qsa_sel_cnts, qsa_n_top_blks, qsa_kpool_);

    mtp_linear_f32(q, attn_out, attn_output_, x, M, H_, n_q_heads_ * head_dim_, nullptr);
    kernels::hc_post_combine_f32(q, res_hc, x, hc_inject, M, hc_, H_);

    // 4. MoE FFN (256x8 routed via shared GpuExpertCache + Shared Expert) with mHC
    run_hc_mix(res_hc, hc_ffn_norm_, hc_ffn_down_inject_, TensorView{}, hc_ffn_up_, x_norm, hc_inject, M);

    kernels::moe_router_topk_f32(
        q, x_norm, ffn_gate_inp_.ptr<float>(),
        moe_topk_ids_.as<std::int32_t>(), moe_topk_weights_.as<float>(),
        M, H_, expert_count_, expert_used_count_, /*norm_topk_prob=*/true,
        moe_router_logits_.as<float>());

    if (moe_mmap_backed_ && target.gpu_expert_cache().enabled()) {
        q.wait_and_throw();
        auto& cache = target.gpu_expert_cache();
        const auto prep = cache.prepare_layer(
            q, mtp_layer_idx_, ffn_gate_exps_, ffn_up_exps_, ffn_down_exps_,
            moe_topk_ids_.as<std::int32_t>(), M, expert_used_count_);
        if (M >= 8 && prep.effective_n_experts <= 2048) {
            kernels::moe_group_tokens_by_expert(
                q, prep.slot_ids, M, expert_used_count_,
                prep.effective_n_experts, target.moe_grouped_scratch());
            kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                q, x_norm, cache.gate_view(), cache.up_view(),
                target.moe_grouped_scratch(), moe_mid_buf_.as<float>(),
                M, expert_used_count_, prep.effective_n_experts, expert_ffn_size_, H_,
                /*use_geglu=*/false);
            kernels::moe_grouped_down_scatter_q4_arc_f32(
                q, moe_mid_buf_.as<float>(), cache.down_view(),
                moe_topk_weights_.as<float>(), target.moe_grouped_scratch(),
                x, M, expert_used_count_, prep.effective_n_experts, H_, expert_ffn_size_, nullptr);
        } else {
            kernels::moe_gate_up_swiglu_q4_arc_f32(
                q, x_norm, cache.gate_view(), cache.up_view(),
                prep.slot_ids, moe_mid_buf_.as<float>(),
                M, expert_used_count_, expert_ffn_size_, H_);
            kernels::moe_down_accumulate_q4_arc_f32(
                q, moe_mid_buf_.as<float>(), cache.down_view(),
                prep.slot_ids, moe_topk_weights_.as<float>(),
                x, M, expert_used_count_, H_, expert_ffn_size_, nullptr);
        }
    } else {
        if (M >= 8 && expert_count_ <= 2048) {
            kernels::moe_group_tokens_by_expert(
                q, moe_topk_ids_.as<std::int32_t>(), M, expert_used_count_,
                expert_count_, target.moe_grouped_scratch());
            kernels::moe_grouped_gate_up_swiglu_q4_arc_f32(
                q, x_norm, ffn_gate_exps_, ffn_up_exps_,
                target.moe_grouped_scratch(), moe_mid_buf_.as<float>(),
                M, expert_used_count_, expert_count_, expert_ffn_size_, H_,
                /*use_geglu=*/false);
            kernels::moe_grouped_down_scatter_q4_arc_f32(
                q, moe_mid_buf_.as<float>(), ffn_down_exps_,
                moe_topk_weights_.as<float>(), target.moe_grouped_scratch(),
                x, M, expert_used_count_, expert_count_, H_, expert_ffn_size_, nullptr);
        } else {
            kernels::moe_gate_up_swiglu_q4_arc_f32(
                q, x_norm, ffn_gate_exps_, ffn_up_exps_,
                moe_topk_ids_.as<std::int32_t>(), moe_mid_buf_.as<float>(),
                M, expert_used_count_, expert_ffn_size_, H_);
            kernels::moe_down_accumulate_q4_arc_f32(
                q, moe_mid_buf_.as<float>(), ffn_down_exps_,
                moe_topk_ids_.as<std::int32_t>(), moe_topk_weights_.as<float>(),
                x, M, expert_used_count_, H_, expert_ffn_size_, nullptr);
        }
    }

    // Shared expert
    if (M <= 8 && is_q8_dtype(ffn_gate_shexp_.dtype) && is_q8_dtype(ffn_up_shexp_.dtype)) {
        kernels::gate_up_swiglu_q8_arc_f32(
            q, x_norm, ffn_gate_shexp_, ffn_up_shexp_, shexp_gate_buf_.as<float>(), M, shexp_ffn_size_, H_);
    } else {
        mtp_linear_f32(q, x_norm, ffn_gate_shexp_, shexp_gate_buf_.as<float>(), M, shexp_ffn_size_, H_);
        mtp_linear_f32(q, x_norm, ffn_up_shexp_, shexp_up_buf_.as<float>(), M, shexp_ffn_size_, H_);
        kernels::swiglu_f32(q, shexp_gate_buf_.as<float>(), shexp_up_buf_.as<float>(), shexp_gate_buf_.as<float>(), M * shexp_ffn_size_);
    }
    mtp_linear_f32(q, shexp_gate_buf_.as<float>(), ffn_down_shexp_, shexp_out_buf_.as<float>(), M, H_, shexp_ffn_size_);
    kernels::moe_add_gated_shared_expert_f32(
        q, x_norm, ffn_gate_inp_shexp_.ptr<float>(), shexp_out_buf_.as<float>(), x, M, H_);

    kernels::hc_post_combine_f32(q, res_hc, x, hc_inject, M, hc_, H_);

    // 5. Optional NextN final mHC head + shared target LM head (ONLY during draft(), M == 1)
    if (compute_logits) {
        const float* res_last = res_hc + (M - 1) * hc_dim_;
        run_hc_mix(res_last, hc_head_norm_, TensorView{}, hc_head_down_, hc_head_up_, x_norm, nullptr, 1);
        mtp_linear_f32(q, x_norm, target.output_weight(), logits_buf_.as<float>(), 1, vocab_size_, H_);
    }
}

void Qwen4MtpDrafter::process_target_chunk(
    Qwen35Model& target,
    const std::int32_t* chunk_tokens,
    std::size_t chunk_M,
    std::size_t start_pos,
    const float* res_hc_dev) {
    if (!loaded_ || chunk_M == 0 || res_hc_dev == nullptr || start_pos + chunk_M > max_seq_len_) {
        return;
    }
    if (start_pos != seq_len_) {
        // Out-of-sync (e.g. skipped prefix): only allow fresh start_pos == 0 to resync cleanly
        if (start_pos == 0) {
            clear(ctx_->queue());
        } else {
            return;
        }
    }
    if (chunk_M > 1) {
        ctx_->sync();
    }
    sycl::queue& q = ctx_->queue();
    float* h_in = h_in_buf_.as<float>();
    const std::size_t row_bytes = hc_dim_ * sizeof(float);

    std::size_t off = 0;
    while (off < chunk_M) {
        const std::size_t sub = std::min(max_chunk_, chunk_M - off);
        const float* sub_res_hc = res_hc_dev + off * hc_dim_;

        // Pair token k with h_{k-1} (k==0 pairs with pending_h_dev_, zeros at start_pos==0)
        q.memcpy(h_in, pending_h_dev_.data(), row_bytes);
        if (sub > 1) {
            q.memcpy(h_in + hc_dim_, sub_res_hc, (sub - 1) * row_bytes);
        }
        // Stash last target hidden row for the next sub-chunk / first draft step
        q.memcpy(pending_h_dev_.data(), sub_res_hc + (sub - 1) * hc_dim_, row_bytes);

        run_block(target, chunk_tokens + off, sub, start_pos + off, h_in, /*compute_logits=*/false);
        off += sub;
        seq_len_ = start_pos + off;
        if (off < chunk_M) {
            ctx_->sync();
        }
    }
}

void Qwen4MtpDrafter::on_verify_accept(
    Qwen35Model& target,
    const std::int32_t* draft_tokens,
    std::size_t n_accepted,
    std::size_t verify_start_pos,
    const float* verify_res_hc_dev) {
    if (!loaded_ || verify_res_hc_dev == nullptr) return;
    sycl::queue& q = ctx_->queue();
    const std::size_t row_bytes = hc_dim_ * sizeof(float);

    // Position `verify_start_pos` already holds the exact `(seed_token, old_pending_h)` KV from draft step 0!
    // For any accepted drafts `0 .. n_accepted - 1`, refresh MTP KV at `verify_start_pos + 1 .. + n_accepted`
    // using the exact target hidden states `verify_res_hc_dev[0 .. n_accepted - 1]`.
    if (n_accepted > 0 && draft_tokens != nullptr) {
        run_block(target, draft_tokens, n_accepted, verify_start_pos + 1, verify_res_hc_dev, /*compute_logits=*/false);
    }
    // Next round's `pending_h` is the target hidden state at the last accepted/seed position (`row = n_accepted`).
    q.memcpy(pending_h_dev_.data(), verify_res_hc_dev + n_accepted * hc_dim_, row_bytes);
    seq_len_ = verify_start_pos + 1 + n_accepted;
}

void Qwen4MtpDrafter::draft(
    Qwen35Model& target,
    std::int32_t seed_token,
    std::size_t max_draft,
    std::vector<std::int32_t>& out_draft,
    std::int32_t eos_token,
    std::int32_t eot_token) {
    out_draft.clear();
    if (!loaded_ || max_draft == 0 || seq_len_ == 0 || seq_len_ + max_draft > max_seq_len_) {
        return;
    }

    sycl::queue& q = ctx_->queue();
    const std::size_t pos0 = seq_len_;
    std::int32_t cur_tok = seed_token;
    const float* cur_h = pending_h_dev_.as<float>();
    const std::size_t row_bytes = hc_dim_ * sizeof(float);

    for (std::size_t step = 0; step < max_draft; ++step) {
        run_block(target, &cur_tok, 1, pos0 + step, cur_h, /*compute_logits=*/true);

        kernels::logits_argmax_and_filter_f32(
            q, logits_buf_.as<float>(), vocab_size_, 0.0f, 0, 0,
            argmax_blk_max_.as<float>(), argmax_blk_id_.as<std::int32_t>(),
            nullptr, nullptr, nullptr, nullptr,
            argmax_out_max_.as<float>(), argmax_out_id_.as<std::int32_t>(),
            nullptr, nullptr);
        q.wait_and_throw();

        const std::int32_t d_tok = argmax_out_id_.as<std::int32_t>()[0];
        out_draft.push_back(d_tok);

        if ((eos_token >= 0 && d_tok == eos_token) || (eot_token >= 0 && d_tok == eot_token)) {
            break;
        }
        if (step + 1 < max_draft) {
            q.memcpy(h_step_buf_.data(), res_hc_buf_.data(), row_bytes);
            cur_h = h_step_buf_.as<float>();
            cur_tok = d_tok;
        }
    }
}

}  // namespace iearc
