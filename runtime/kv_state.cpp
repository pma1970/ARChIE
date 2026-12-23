#include "runtime/kv_state.hpp"
#include "core/log.hpp"

#include <sstream>
#include <stdexcept>

namespace iearc {

HybridSequenceState::HybridSequenceState(
    DeviceContext& ctx,
    const HybridStateConfig& cfg,
    MemoryTracker* tracker)
    : cfg_(cfg),
      attn_layer_map_(cfg.n_layers, -1),
      ssm_layer_map_(cfg.n_layers, -1) {
    kv_layer_bytes_ = cfg_.max_seq_len * cfg_.n_kv_heads * cfg_.attn_head_dim * sizeof(sycl::half);
    ssm_layer_bytes_ = cfg_.ssm_n_v_heads * cfg_.ssm_head_dim * cfg_.effective_ssm_state_size() * sizeof(float);
    conv_layer_bytes_ = (cfg_.ssm_conv_kernel - 1) * cfg_.ssm_conv_channels * sizeof(float);

    const bool has_qsa = (cfg_.qsa_kpool > 0 && cfg_.qsa_idx_dim > 0);
    const std::size_t qsa_raw_bytes =
        has_qsa ? (cfg_.max_seq_len * cfg_.qsa_idx_dim * sizeof(sycl::half)) : 0;
    const std::size_t qsa_pool_bytes =
        has_qsa ? ((cfg_.max_seq_len / cfg_.qsa_kpool) * cfg_.qsa_idx_dim * sizeof(sycl::half)) : 0;

    std::size_t n_attn = 0;
    std::size_t n_ssm = 0;
    std::uint64_t total_kv_bytes = 0;
    const std::size_t swa_kv_bytes = cfg_.is_gemma4
        ? (cfg_.swa_ring_size * cfg_.n_kv_heads_swa * cfg_.attn_head_dim_swa * sizeof(sycl::half))
        : 0;
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_full_attention_layer(l)) {
            attn_layer_map_[l] = static_cast<int>(n_attn++);
            const std::size_t layer_kv = cfg_.layer_is_swa(l) ? swa_kv_bytes : kv_layer_bytes_;
            k_caches_.push_back(UsmBuffer::allocate(
                ctx, layer_kv, AllocKind::Device, tracker, "k_cache_" + std::to_string(l)));
            if (!cfg_.is_mla) {
                v_caches_.push_back(UsmBuffer::allocate(
                    ctx, layer_kv, AllocKind::Device, tracker, "v_cache_" + std::to_string(l)));
                total_kv_bytes += 2ULL * layer_kv;
            } else {
                total_kv_bytes += layer_kv;
            }
            if (has_qsa) {
                qsa_k_raw_caches_.push_back(UsmBuffer::allocate(
                    ctx, qsa_raw_bytes, AllocKind::Device, tracker, "qsa_k_raw_" + std::to_string(l)));
                qsa_k_pool_caches_.push_back(UsmBuffer::allocate(
                    ctx, qsa_pool_bytes, AllocKind::Device, tracker, "qsa_k_pool_" + std::to_string(l)));
                total_kv_bytes += qsa_raw_bytes + qsa_pool_bytes;
            }
        } else if (cfg_.is_ssm_layer(l)) {
            ssm_layer_map_[l] = static_cast<int>(n_ssm++);
            ssm_states_.push_back(UsmBuffer::allocate(
                ctx, ssm_layer_bytes_, AllocKind::Device, tracker, "ssm_state_" + std::to_string(l)));
            conv_states_.push_back(UsmBuffer::allocate(
                ctx, conv_layer_bytes_, AllocKind::Device, tracker, "conv_state_" + std::to_string(l)));
        }
    }

    std::uint64_t ple_bytes = 0;
    if (cfg_.ple_conv_channels > 0 && cfg_.ple_conv_hist > 0) {
        ple_bytes = static_cast<std::uint64_t>(cfg_.ple_conv_hist) * cfg_.ple_conv_channels * sizeof(float);
        ple_conv_state_ = UsmBuffer::allocate(ctx, static_cast<std::size_t>(ple_bytes), AllocKind::Device, tracker, "ple_conv_state");
    }

    const std::uint64_t total_bytes =
        total_kv_bytes +
        static_cast<std::uint64_t>(n_ssm) * (ssm_layer_bytes_ + conv_layer_bytes_) +
        ple_bytes;

    std::ostringstream oss;
    oss << "Allocated HybridSequenceState (" << n_attn << " GQA layers, " << n_ssm
        << " DeltaNet layers, max_seq=" << cfg_.max_seq_len << ", total="
        << format_bytes(total_bytes) << " USM Device)";
    log_msg(LogLevel::Info, "runtime", oss.str());

    clear(ctx.queue());
    ctx.sync();
}

void HybridSequenceState::clear(sycl::queue& q) {
    seq_len_ = 0;
    mrope_pos_delta_ = 0;
    token_history_.clear();
    for (auto& buf : ssm_states_) {
        q.memset(buf.data(), 0, buf.bytes());
    }
    for (auto& buf : conv_states_) {
        q.memset(buf.data(), 0, buf.bytes());
    }
    if (ple_conv_state_.valid()) {
        q.memset(ple_conv_state_.data(), 0, ple_conv_state_.bytes());
    }
}

sycl::half* HybridSequenceState::k_cache(std::size_t layer) noexcept {
    const int idx = attn_layer_map_[layer];
    return (idx >= 0) ? k_caches_[static_cast<std::size_t>(idx)].as<sycl::half>() : nullptr;
}

sycl::half* HybridSequenceState::v_cache(std::size_t layer) noexcept {
    const int idx = attn_layer_map_[layer];
    return (idx >= 0 && static_cast<std::size_t>(idx) < v_caches_.size())
        ? v_caches_[static_cast<std::size_t>(idx)].as<sycl::half>()
        : nullptr;
}

sycl::half* HybridSequenceState::qsa_k_raw_cache(std::size_t layer) noexcept {
    const int idx = attn_layer_map_[layer];
    return (idx >= 0 && static_cast<std::size_t>(idx) < qsa_k_raw_caches_.size())
        ? qsa_k_raw_caches_[static_cast<std::size_t>(idx)].as<sycl::half>()
        : nullptr;
}

sycl::half* HybridSequenceState::qsa_k_pool_cache(std::size_t layer) noexcept {
    const int idx = attn_layer_map_[layer];
    return (idx >= 0 && static_cast<std::size_t>(idx) < qsa_k_pool_caches_.size())
        ? qsa_k_pool_caches_[static_cast<std::size_t>(idx)].as<sycl::half>()
        : nullptr;
}

float* HybridSequenceState::ssm_state(std::size_t layer) noexcept {
    const int idx = ssm_layer_map_[layer];
    return (idx >= 0) ? ssm_states_[static_cast<std::size_t>(idx)].as<float>() : nullptr;
}

float* HybridSequenceState::conv_state(std::size_t layer) noexcept {
    const int idx = ssm_layer_map_[layer];
    return (idx >= 0) ? conv_states_[static_cast<std::size_t>(idx)].as<float>() : nullptr;
}

void HybridSequenceState::copy_from(
    sycl::queue& q,
    const HybridSequenceState& src,
    std::size_t prefix_len) {
    if (prefix_len > cfg_.max_seq_len) {
        throw std::invalid_argument("HybridSequenceState::copy_from exceeds max_seq_len.");
    }
    const std::size_t kv_copy_bytes =
        prefix_len * cfg_.n_kv_heads * cfg_.attn_head_dim * sizeof(sycl::half);
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const int idx = attn_layer_map_[l];
        if (idx < 0) continue;
        const std::size_t i = static_cast<std::size_t>(idx);
        const std::size_t bytes = cfg_.layer_is_swa(l)
            ? std::min(k_caches_[i].bytes(),
                       prefix_len * cfg_.n_kv_heads_swa * cfg_.attn_head_dim_swa * sizeof(sycl::half))
            : kv_copy_bytes;
        if (bytes > 0) {
            q.memcpy(k_caches_[i].data(), src.k_caches_[i].data(), bytes);
            if (i < v_caches_.size() && i < src.v_caches_.size()) {
                q.memcpy(v_caches_[i].data(), src.v_caches_[i].data(), bytes);
            }
        }
    }
    if (!qsa_k_raw_caches_.empty() && !src.qsa_k_raw_caches_.empty() && prefix_len > 0) {
        const std::size_t raw_copy = prefix_len * cfg_.qsa_idx_dim * sizeof(sycl::half);
        const std::size_t pool_copy = (prefix_len / cfg_.qsa_kpool) * cfg_.qsa_idx_dim * sizeof(sycl::half);
        for (std::size_t i = 0; i < qsa_k_raw_caches_.size(); ++i) {
            q.memcpy(qsa_k_raw_caches_[i].data(), src.qsa_k_raw_caches_[i].data(), raw_copy);
            if (pool_copy > 0) {
                q.memcpy(qsa_k_pool_caches_[i].data(), src.qsa_k_pool_caches_[i].data(), pool_copy);
            }
        }
    }
    for (std::size_t i = 0; i < ssm_states_.size(); ++i) {
        q.memcpy(ssm_states_[i].data(), src.ssm_states_[i].data(), ssm_layer_bytes_);
        q.memcpy(conv_states_[i].data(), src.conv_states_[i].data(), conv_layer_bytes_);
    }
    if (ple_conv_state_.valid() && src.ple_conv_state_.valid()) {
        q.memcpy(ple_conv_state_.data(), src.ple_conv_state_.data(), ple_conv_state_.bytes());
    }
    token_history_.assign(
        src.token_history_.begin(),
        src.token_history_.begin() + std::min(prefix_len, src.token_history_.size()));
    seq_len_ = prefix_len;
    mrope_pos_delta_ = src.mrope_pos_delta_;
}

void HybridSequenceState::export_to_host(
    sycl::queue& q,
    std::size_t prefix_len,
    HostSnapshot& out) const {
    if (prefix_len > cfg_.max_seq_len) {
        throw std::invalid_argument("HybridSequenceState::export_to_host exceeds max_seq_len.");
    }
    const std::size_t kv_copy_bytes =
        prefix_len * cfg_.n_kv_heads * cfg_.attn_head_dim * sizeof(sycl::half);
    out.k_bytes.resize(k_caches_.size());
    out.v_bytes.resize(v_caches_.size());
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const int idx = attn_layer_map_[l];
        if (idx < 0) continue;
        const std::size_t i = static_cast<std::size_t>(idx);
        const std::size_t bytes = cfg_.layer_is_swa(l)
            ? std::min(k_caches_[i].bytes(),
                       prefix_len * cfg_.n_kv_heads_swa * cfg_.attn_head_dim_swa * sizeof(sycl::half))
            : kv_copy_bytes;
        out.k_bytes[i].resize(bytes);
        if (i < v_caches_.size()) out.v_bytes[i].resize(bytes);
        if (bytes > 0) {
            q.memcpy(out.k_bytes[i].data(), k_caches_[i].data(), bytes);
            if (i < v_caches_.size()) {
                q.memcpy(out.v_bytes[i].data(), v_caches_[i].data(), bytes);
            }
        }
    }
    out.qsa_raw_bytes.resize(qsa_k_raw_caches_.size());
    out.qsa_pool_bytes.resize(qsa_k_pool_caches_.size());
    if (!qsa_k_raw_caches_.empty() && prefix_len > 0) {
        const std::size_t raw_copy = prefix_len * cfg_.qsa_idx_dim * sizeof(sycl::half);
        const std::size_t pool_copy = (prefix_len / cfg_.qsa_kpool) * cfg_.qsa_idx_dim * sizeof(sycl::half);
        for (std::size_t i = 0; i < qsa_k_raw_caches_.size(); ++i) {
            out.qsa_raw_bytes[i].resize(raw_copy);
            q.memcpy(out.qsa_raw_bytes[i].data(), qsa_k_raw_caches_[i].data(), raw_copy);
            out.qsa_pool_bytes[i].resize(pool_copy);
            if (pool_copy > 0) {
                q.memcpy(out.qsa_pool_bytes[i].data(), qsa_k_pool_caches_[i].data(), pool_copy);
            }
        }
    }
    out.ssm_bytes.resize(ssm_states_.size());
    out.conv_bytes.resize(conv_states_.size());
    for (std::size_t i = 0; i < ssm_states_.size(); ++i) {
        out.ssm_bytes[i].resize(ssm_layer_bytes_);
        out.conv_bytes[i].resize(conv_layer_bytes_);
        q.memcpy(out.ssm_bytes[i].data(), ssm_states_[i].data(), ssm_layer_bytes_);
        q.memcpy(out.conv_bytes[i].data(), conv_states_[i].data(), conv_layer_bytes_);
    }
    if (ple_conv_state_.valid()) {
        out.ple_conv_bytes.resize(ple_conv_state_.bytes());
        q.memcpy(out.ple_conv_bytes.data(), ple_conv_state_.data(), ple_conv_state_.bytes());
    } else {
        out.ple_conv_bytes.clear();
    }
    out.token_history.assign(
        token_history_.begin(),
        token_history_.begin() + std::min(prefix_len, token_history_.size()));
    out.seq_len = prefix_len;
    out.mrope_pos_delta = mrope_pos_delta_;
    q.wait_and_throw();
}

void HybridSequenceState::import_from_host(sycl::queue& q, const HostSnapshot& src) {
    if (src.seq_len > cfg_.max_seq_len) {
        throw std::invalid_argument("HybridSequenceState::import_from_host exceeds max_seq_len.");
    }
    for (std::size_t i = 0; i < k_caches_.size() && i < src.k_bytes.size(); ++i) {
        if (!src.k_bytes[i].empty()) {
            q.memcpy(k_caches_[i].data(), src.k_bytes[i].data(), src.k_bytes[i].size());
            if (i < v_caches_.size() && i < src.v_bytes.size() && !src.v_bytes[i].empty()) {
                q.memcpy(v_caches_[i].data(), src.v_bytes[i].data(), src.v_bytes[i].size());
            }
        }
    }
    for (std::size_t i = 0; i < qsa_k_raw_caches_.size() && i < src.qsa_raw_bytes.size(); ++i) {
        if (!src.qsa_raw_bytes[i].empty()) {
            q.memcpy(qsa_k_raw_caches_[i].data(), src.qsa_raw_bytes[i].data(), src.qsa_raw_bytes[i].size());
        }
        if (!src.qsa_pool_bytes[i].empty()) {
            q.memcpy(qsa_k_pool_caches_[i].data(), src.qsa_pool_bytes[i].data(), src.qsa_pool_bytes[i].size());
        }
    }
    for (std::size_t i = 0; i < ssm_states_.size() && i < src.ssm_bytes.size(); ++i) {
        q.memcpy(ssm_states_[i].data(), src.ssm_bytes[i].data(), ssm_layer_bytes_);
        q.memcpy(conv_states_[i].data(), src.conv_bytes[i].data(), conv_layer_bytes_);
    }
    if (ple_conv_state_.valid() && !src.ple_conv_bytes.empty()) {
        q.memcpy(ple_conv_state_.data(), src.ple_conv_bytes.data(), ple_conv_state_.bytes());
    }
    token_history_ = src.token_history;
    seq_len_ = src.seq_len;
    mrope_pos_delta_ = src.mrope_pos_delta;
    q.wait_and_throw();
}

PrefixStateCache::PrefixStateCache(
    DeviceContext& ctx,
    const HybridStateConfig& cfg,
    MemoryTracker* tracker)
    : snapshot_(ctx, cfg, tracker) {}

bool PrefixStateCache::supports_partial_lcp() const noexcept {
    const auto& cfg = snapshot_.config();
    if (cfg.is_gemma4 || cfg.ple_conv_channels > 0) return false;
    for (std::size_t l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_ssm_layer(l)) return false;
    }
    return true;
}

void PrefixStateCache::save(
    sycl::queue& q,
    const std::vector<std::int32_t>& prefix_tokens,
    const HybridSequenceState& src) {
    if (prefix_tokens.empty() || prefix_tokens.size() > snapshot_.config().max_seq_len) {
        return;
    }
    snapshot_.copy_from(q, src, prefix_tokens.size());
    q.wait_and_throw();
    cached_tokens_ = prefix_tokens;
}

void PrefixStateCache::save_system(
    sycl::queue& q,
    const std::vector<std::int32_t>& system_tokens,
    const HybridSequenceState& src) {
    if (system_tokens.empty() || system_tokens.size() > snapshot_.config().max_seq_len) {
        return;
    }
    if (sys_cached_tokens_ == system_tokens) {
        return;  // Already cached in Host RAM
    }
    src.export_to_host(q, system_tokens.size(), sys_snapshot_);
    sys_cached_tokens_ = system_tokens;
}

std::size_t PrefixStateCache::try_restore(
    sycl::queue& q,
    const std::vector<std::int32_t>& prompt_tokens,
    HybridSequenceState& dst) const {
    if (prompt_tokens.size() <= 1) return 0;

    // 1. Check Primary VRAM slot (conversation_prefix)
    std::size_t conv_match = 0;
    if (!cached_tokens_.empty()) {
        const std::size_t max_cmp = std::min(cached_tokens_.size(), prompt_tokens.size() - 1);
        std::size_t lcp = 0;
        while (lcp < max_cmp && prompt_tokens[lcp] == cached_tokens_[lcp]) {
            ++lcp;
        }
        if (supports_partial_lcp()) {
            conv_match = lcp;
        } else if (lcp == cached_tokens_.size()) {
            conv_match = cached_tokens_.size();
        }
    }

    // 2. Check Secondary Host RAM slot (system_prefix)
    std::size_t sys_match = 0;
    if (!sys_cached_tokens_.empty() && prompt_tokens.size() > sys_cached_tokens_.size()) {
        bool eq = true;
        for (std::size_t i = 0; i < sys_cached_tokens_.size(); ++i) {
            if (prompt_tokens[i] != sys_cached_tokens_[i]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            sys_match = sys_cached_tokens_.size();
        }
    }

    // 3. Restore whichever slot yields the longest valid prefix reuse!
    if (conv_match >= sys_match && conv_match > 0) {
        dst.copy_from(q, snapshot_, conv_match);
        return conv_match;
    }
    if (sys_match > 0) {
        dst.import_from_host(q, sys_snapshot_);
        return sys_match;
    }
    return 0;
}

SpecCheckpointBuffer::SpecCheckpointBuffer(
    DeviceContext& ctx,
    const HybridStateConfig& cfg,
    std::size_t max_draft,
    MemoryTracker* tracker)
    : cfg_(cfg),
      max_draft_(max_draft),
      ssm_layer_map_(cfg.n_layers, -1) {
    ssm_layer_bytes_ = cfg_.ssm_n_v_heads * cfg_.ssm_head_dim * cfg_.effective_ssm_state_size() * sizeof(float);
    conv_layer_bytes_ = (cfg_.ssm_conv_kernel - 1) * cfg_.ssm_conv_channels * sizeof(float);

    std::size_t n_ssm = 0;
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_ssm_layer(l)) {
            ssm_layer_map_[l] = static_cast<int>(n_ssm++);
            ssm_histories_.push_back(UsmBuffer::allocate(
                ctx, max_draft_ * ssm_layer_bytes_, AllocKind::Device, tracker, "spec_ssm_hist"));
            conv_histories_.push_back(UsmBuffer::allocate(
                ctx, max_draft_ * conv_layer_bytes_, AllocKind::Device, tracker, "spec_conv_hist"));
        }
    }

    if (cfg_.ple_conv_channels > 0 && cfg_.ple_conv_hist > 0) {
        ple_conv_bytes_ = cfg_.ple_conv_hist * cfg_.ple_conv_channels * sizeof(float);
        ple_conv_history_ = UsmBuffer::allocate(
            ctx, max_draft_ * ple_conv_bytes_, AllocKind::Device, tracker, "spec_ple_conv_hist");
    }

    const std::uint64_t total =
        static_cast<std::uint64_t>(n_ssm) * max_draft_ * (ssm_layer_bytes_ + conv_layer_bytes_) +
        static_cast<std::uint64_t>(max_draft_) * ple_conv_bytes_;
    std::ostringstream oss;
    oss << "Allocated SpecCheckpointBuffer (max_draft=" << max_draft_ << ", "
        << format_bytes(total) << " USM Device)";
    log_msg(LogLevel::Info, "runtime", oss.str());
}

float* SpecCheckpointBuffer::ssm_history(std::size_t layer) noexcept {
    const int idx = ssm_layer_map_[layer];
    return (idx >= 0) ? ssm_histories_[static_cast<std::size_t>(idx)].as<float>() : nullptr;
}

float* SpecCheckpointBuffer::conv_history(std::size_t layer) noexcept {
    const int idx = ssm_layer_map_[layer];
    return (idx >= 0) ? conv_histories_[static_cast<std::size_t>(idx)].as<float>() : nullptr;
}

void SpecCheckpointBuffer::restore_step(
    sycl::queue& q,
    std::size_t step_idx,
    HybridSequenceState& dst,
    std::size_t new_seq_len) const {
    if (step_idx >= max_draft_) {
        throw std::out_of_range("SpecCheckpointBuffer::restore_step index out of range.");
    }
    for (std::size_t l = 0; l < cfg_.n_layers; ++l) {
        const int idx = ssm_layer_map_[l];
        if (idx >= 0) {
            const auto* ssm_src = ssm_histories_[static_cast<std::size_t>(idx)].as<std::uint8_t>() +
                                  step_idx * ssm_layer_bytes_;
            const auto* conv_src = conv_histories_[static_cast<std::size_t>(idx)].as<std::uint8_t>() +
                                   step_idx * conv_layer_bytes_;
            q.memcpy(dst.ssm_state(l), ssm_src, ssm_layer_bytes_);
            q.memcpy(dst.conv_state(l), conv_src, conv_layer_bytes_);
        }
    }
    if (ple_conv_history_.valid() && dst.ple_conv_state() != nullptr) {
        const auto* ple_src = ple_conv_history_.as<std::uint8_t>() + step_idx * ple_conv_bytes_;
        q.memcpy(dst.ple_conv_state(), ple_src, ple_conv_bytes_);
    }
    dst.set_seq_len(new_seq_len);
}

}  // namespace iearc
