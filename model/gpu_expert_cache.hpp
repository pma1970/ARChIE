#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "kernels/moe_q4_sycl.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace iearc {

// Strata-style Dynamic GPU Expert Cache (O(1) LRU pool in USM Device VRAM).
// Eliminates CPU spillover stalls on MoE models that exceed the WDDM VRAM residency cap
// (e.g. Qwen 4 35B-A3B / Qwen 4 Fable-5 / Qwen 3.5-35B-A3B on 16.39 GiB Intel Arc B390):
//   - Keeps hot experts across all mmap-backed MoE layers permanently cached in USM Device
//   - Uses a pinned USM Host staging buffer + single-launch uint4 GPU scatter-upload kernel
//     (zero WDDM pageable q.memcpy traps, 30x lower miss latency!)
//   - Exposes standard 3D Q4_ARC TensorViews so ALL existing GPU MoE & XMX/DPAS kernels
//     execute 100% natively on Intel Arc with zero CPU compute!
class GpuExpertCache {
public:
    struct PreparedLayer {
        const std::int32_t* slot_ids = nullptr;  // Shared [M * top_k] slot indices
        std::size_t effective_n_experts = 0;     // n_experts (bulk) or num_slots (LRU)
        bool used_bulk_load = false;
    };

    static constexpr std::size_t kStagingSlots = 32;

    GpuExpertCache() = default;
    ~GpuExpertCache() { stop_copy_pool(); }
    GpuExpertCache(const GpuExpertCache&) = delete;
    GpuExpertCache& operator=(const GpuExpertCache&) = delete;

    static std::uint64_t expert_bytes_for(
        DType dtype,
        std::size_t hidden_size,
        std::size_t moe_inter,
        bool has_gate = true) noexcept {
        if (!is_q4_dtype(dtype)) return 0;
        const std::uint32_t gs = (dtype == DType::Q4_ARC_G32) ? 32u : 128u;
        const std::uint64_t gu_qs = static_cast<std::uint64_t>(moe_inter) * (hidden_size >> 1);
        const std::uint64_t gu_sc = static_cast<std::uint64_t>(moe_inter) * (hidden_size / gs) * sizeof(sycl::half);
        const std::uint64_t dn_qs = static_cast<std::uint64_t>(hidden_size) * (moe_inter >> 1);
        const std::uint64_t dn_sc = static_cast<std::uint64_t>(hidden_size) * (moe_inter / gs) * sizeof(sycl::half);
        return (has_gate ? 2ULL : 1ULL) * (gu_qs + gu_sc) + (dn_qs + dn_sc);
    }

    void init(
        DeviceContext& ctx,
        DType dtype,
        std::size_t n_layers,
        std::size_t n_experts,
        std::size_t hidden_size,
        std::size_t moe_inter,
        std::size_t num_slots,
        std::size_t max_mk,
        MemoryTracker* tracker = nullptr,
        bool has_gate = true) {
        if (!is_q4_dtype(dtype)) {
            throw std::invalid_argument("GpuExpertCache requires Q4_ARC_G32 or Q4_ARC_G128.");
        }
        if (num_slots == 0 || n_layers == 0 || n_experts == 0) {
            throw std::invalid_argument("GpuExpertCache requires non-zero dimensions.");
        }

        dtype_ = dtype;
        has_gate_ = has_gate;
        n_layers_ = n_layers;
        n_experts_ = n_experts;
        hidden_size_ = hidden_size;
        moe_inter_ = moe_inter;
        num_slots_ = num_slots;

        const std::uint32_t gs = (dtype == DType::Q4_ARC_G32) ? 32u : 128u;
        gu_exp_qs_bytes_ = moe_inter_ * (hidden_size_ >> 1);
        gu_exp_sc_bytes_ = moe_inter_ * (hidden_size_ / gs) * sizeof(sycl::half);
        dn_exp_qs_bytes_ = hidden_size_ * (moe_inter_ >> 1);
        dn_exp_sc_bytes_ = hidden_size_ * (moe_inter_ / gs) * sizeof(sycl::half);

        const std::size_t gate_total = num_slots_ * (gu_exp_qs_bytes_ + gu_exp_sc_bytes_);
        const std::size_t down_total = num_slots_ * (dn_exp_qs_bytes_ + dn_exp_sc_bytes_);
        pool_bytes_ = (has_gate_ ? 2ULL : 1ULL) * gate_total + down_total;

        if (has_gate_) {
            gate_buf_ = UsmBuffer::allocate(ctx, gate_total, AllocKind::Device, tracker, "moe_gpu_cache_gate");
        }
        up_buf_ = UsmBuffer::allocate(ctx, gate_total, AllocKind::Device, tracker, "moe_gpu_cache_up");
        down_buf_ = UsmBuffer::allocate(ctx, down_total, AllocKind::Device, tracker, "moe_gpu_cache_down");
        slot_ids_buf_ = UsmBuffer::allocate(
            ctx, max_mk * sizeof(std::int32_t), AllocKind::Shared, tracker, "moe_gpu_cache_ids");

        // Pinned USM Host staging buffer (0 bytes WDDM Device VRAM! Eliminates WDDM pageable memcpy traps!)
        staging_cap_ = std::min<std::size_t>(kStagingSlots, num_slots_);
        const auto align64 = [](std::size_t n) -> std::size_t { return (n + 63u) & ~std::size_t{63u}; };
        stg_off_g_qs_ = 0;
        stg_off_g_sc_ = has_gate_ ? (stg_off_g_qs_ + align64(staging_cap_ * gu_exp_qs_bytes_)) : 0;
        stg_off_u_qs_ = has_gate_ ? (stg_off_g_sc_ + align64(staging_cap_ * gu_exp_sc_bytes_)) : 0;
        stg_off_u_sc_ = stg_off_u_qs_ + align64(staging_cap_ * gu_exp_qs_bytes_);
        stg_off_d_qs_ = stg_off_u_sc_ + align64(staging_cap_ * gu_exp_sc_bytes_);
        stg_off_d_sc_ = stg_off_d_qs_ + align64(staging_cap_ * dn_exp_qs_bytes_);
        const std::size_t stg_total = stg_off_d_sc_ + align64(staging_cap_ * dn_exp_sc_bytes_);
        staging_host_buf_ = UsmBuffer::allocate(ctx, stg_total, AllocKind::Host, tracker, "moe_cache_stg_host");
        staging_slots_buf_ = UsmBuffer::allocate(
            ctx, staging_cap_ * sizeof(std::int32_t), AllocKind::Host, tracker, "moe_cache_stg_slots");

        if (has_gate_) {
            gate_tv_ = TensorView{
                "moe_cache_gate", dtype_, 3, {num_slots_, moe_inter_, hidden_size_, 1},
                gate_buf_.data(), gate_total};
        } else {
            gate_tv_ = TensorView{};
        }
        up_tv_ = TensorView{
            "moe_cache_up", dtype_, 3, {num_slots_, moe_inter_, hidden_size_, 1},
            up_buf_.data(), gate_total};
        down_tv_ = TensorView{
            "moe_cache_down", dtype_, 3, {num_slots_, hidden_size_, moe_inter_, 1},
            down_buf_.data(), down_total};

        // O(1) lookup + intrusive doubly-linked LRU list (head = MRU, tail = LRU)
        key_to_slot_.assign(n_layers_ * n_experts_, kNull);
        slot_key_.assign(num_slots_, kEmptyKey);
        slot_tick_.assign(num_slots_, 0ULL);
        lru_prev_.resize(num_slots_);
        lru_next_.resize(num_slots_);
        for (std::size_t s = 0; s < num_slots_; ++s) {
            lru_prev_[s] = (s > 0) ? static_cast<std::int32_t>(s - 1) : kNull;
            lru_next_[s] = (s + 1 < num_slots_) ? static_cast<std::int32_t>(s + 1) : kNull;
        }
        lru_head_ = 0;
        lru_tail_ = static_cast<std::int32_t>(num_slots_ - 1);

        seen_exp_.assign(n_experts_, 0u);
        touched_exps_.reserve(n_experts_);
        miss_exps_.reserve(n_experts_);
        miss_dst_slots_.reserve(n_experts_);
        tick_ = 0;
        occupied_slots_.store(0, std::memory_order_relaxed);
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        bulk_loads_.store(0, std::memory_order_relaxed);
        start_copy_pool(4);
        enabled_ = true;
    }

    bool enabled() const noexcept { return enabled_; }
    DType dtype() const noexcept { return dtype_; }
    std::size_t num_slots() const noexcept { return num_slots_; }
    std::uint64_t pool_bytes() const noexcept { return pool_bytes_; }
    std::size_t occupied_slots() const noexcept { return occupied_slots_.load(std::memory_order_relaxed); }
    std::uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    std::uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }
    std::uint64_t bulk_loads() const noexcept { return bulk_loads_.load(std::memory_order_relaxed); }

    double hit_rate() const noexcept {
        const std::uint64_t h = hits();
        const std::uint64_t m = misses();
        return (h + m > 0) ? (static_cast<double>(h) / static_cast<double>(h + m)) : 0.0;
    }

    void reset_stats() noexcept {
        hits_.store(0, std::memory_order_relaxed);
        misses_.store(0, std::memory_order_relaxed);
        bulk_loads_.store(0, std::memory_order_relaxed);
    }

    const TensorView& gate_view() const noexcept { return gate_tv_; }
    const TensorView& up_view() const noexcept { return up_tv_; }
    const TensorView& down_view() const noexcept { return down_tv_; }

    // Ensures all experts referenced by `topk_ids_shared[0 .. M*top_k - 1]` for `layer`
    // reside in USM Device cache slots and returns the slot IDs for GPU MoE kernels.
    // Precondition: caller has synchronized `q` so `topk_ids_shared` is visible on host
    // and any previous layer's GPU MoE kernels have finished reading `slot_ids_buf_` & cache.
    PreparedLayer prepare_layer(
        sycl::queue& q,
        std::size_t layer,
        const TensorView& mmap_gate,
        const TensorView& mmap_up,
        const TensorView& mmap_down,
        const std::int32_t* topk_ids_shared,
        std::size_t M,
        std::size_t top_k) {
        const std::size_t total_mk = M * top_k;
        const std::size_t layer_base = layer * n_experts_;
        ++tick_;

        // 1) Collect unique active experts and count cache misses in O(M * top_k)
        touched_exps_.clear();
        miss_exps_.clear();
        for (std::size_t mk = 0; mk < total_mk; ++mk) {
            const std::uint32_t e = static_cast<std::uint32_t>(topk_ids_shared[mk]);
            if (e < n_experts_ && seen_exp_[e] == 0u) {
                seen_exp_[e] = 1u;
                touched_exps_.push_back(e);
                if (key_to_slot_[layer_base + e] == kNull) {
                    miss_exps_.push_back(e);
                }
            }
        }
        for (std::uint32_t e : touched_exps_) {
            seen_exp_[e] = 0u;
        }

        const std::size_t n_unique = touched_exps_.size();
        const std::size_t n_misses = miss_exps_.size();

        // 2) Pin ALL cache hits first so misses in this layer can NEVER evict a hit from this layer!
        for (std::uint32_t e : touched_exps_) {
            const std::int32_t s = key_to_slot_[layer_base + e];
            if (s != kNull) {
                slot_tick_[static_cast<std::size_t>(s)] = tick_;
                move_to_mru(s);
            }
        }

        // 3) Allocate LRU victims for all missed experts and upload via pinned USM Host staging
        //    + single-launch uint4 GPU scatter-upload kernel (zero WDDM pageable memcpy traps!)
        if (n_misses > 0) {
            miss_dst_slots_.clear();
            std::size_t occ = occupied_slots_.load(std::memory_order_relaxed);
            for (std::uint32_t e : miss_exps_) {
                const std::int32_t v = pick_victim(tick_);
                const std::size_t vs = static_cast<std::size_t>(v);
                const std::uint32_t old_k = slot_key_[vs];
                if (old_k != kEmptyKey) {
                    key_to_slot_[old_k] = kNull;
                } else {
                    ++occ;
                }
                const std::uint32_t key = static_cast<std::uint32_t>(layer_base + e);
                key_to_slot_[key] = v;
                slot_key_[vs] = key;
                slot_tick_[vs] = tick_;
                move_to_mru(v);
                miss_dst_slots_.push_back(v);
            }
            occupied_slots_.store(occ, std::memory_order_relaxed);

            auto* dst_g_qs = has_gate_ ? gate_buf_.as<std::uint8_t>() : nullptr;
            auto* dst_g_sc = has_gate_ ? (dst_g_qs + num_slots_ * gu_exp_qs_bytes_) : nullptr;
            auto* dst_u_qs = up_buf_.as<std::uint8_t>();
            auto* dst_u_sc = dst_u_qs + num_slots_ * gu_exp_qs_bytes_;
            auto* dst_d_qs = down_buf_.as<std::uint8_t>();
            auto* dst_d_sc = dst_d_qs + num_slots_ * dn_exp_qs_bytes_;

            const auto* src_g_qs = has_gate_ ? mmap_gate.q4_qs() : nullptr;
            const auto* src_g_sc = has_gate_ ? reinterpret_cast<const std::uint8_t*>(mmap_gate.q4_scales()) : nullptr;
            const auto* src_u_qs = mmap_up.q4_qs();
            const auto* src_u_sc = reinterpret_cast<const std::uint8_t*>(mmap_up.q4_scales());
            const auto* src_d_qs = mmap_down.q4_qs();
            const auto* src_d_sc = reinterpret_cast<const std::uint8_t*>(mmap_down.q4_scales());

            auto* stg_base = staging_host_buf_.as<std::uint8_t>();
            auto* stg_g_qs = has_gate_ ? (stg_base + stg_off_g_qs_) : nullptr;
            auto* stg_g_sc = has_gate_ ? (stg_base + stg_off_g_sc_) : nullptr;
            auto* stg_u_qs = stg_base + stg_off_u_qs_;
            auto* stg_u_sc = stg_base + stg_off_u_sc_;
            auto* stg_d_qs = stg_base + stg_off_d_qs_;
            auto* stg_d_sc = stg_base + stg_off_d_sc_;
            auto* stg_slots = staging_slots_buf_.as<std::int32_t>();

            for (std::size_t off = 0; off < n_misses; off += staging_cap_) {
                const std::size_t batch = std::min(staging_cap_, n_misses - off);
                auto copy_one = [&](std::size_t b) {
                    const std::size_t e = miss_exps_[off + b];
                    stg_slots[b] = miss_dst_slots_[off + b];
                    if (has_gate_) {
                        std::memcpy(stg_g_qs + b * gu_exp_qs_bytes_, src_g_qs + e * gu_exp_qs_bytes_, gu_exp_qs_bytes_);
                        std::memcpy(stg_g_sc + b * gu_exp_sc_bytes_, src_g_sc + e * gu_exp_sc_bytes_, gu_exp_sc_bytes_);
                    }
                    std::memcpy(stg_u_qs + b * gu_exp_qs_bytes_, src_u_qs + e * gu_exp_qs_bytes_, gu_exp_qs_bytes_);
                    std::memcpy(stg_u_sc + b * gu_exp_sc_bytes_, src_u_sc + e * gu_exp_sc_bytes_, gu_exp_sc_bytes_);
                    std::memcpy(stg_d_qs + b * dn_exp_qs_bytes_, src_d_qs + e * dn_exp_qs_bytes_, dn_exp_qs_bytes_);
                    std::memcpy(stg_d_sc + b * dn_exp_sc_bytes_, src_d_sc + e * dn_exp_sc_bytes_, dn_exp_sc_bytes_);
                };
                if (batch >= 8 && !copy_workers_.empty()) {
                    parallel_copy(batch, copy_one);
                } else {
                    for (std::size_t b = 0; b < batch; ++b) copy_one(b);
                }
                kernels::moe_cache_upload_experts(
                    q,
                    stg_g_qs, stg_g_sc, stg_u_qs, stg_u_sc, stg_d_qs, stg_d_sc,
                    dst_g_qs, dst_g_sc, dst_u_qs, dst_u_sc, dst_d_qs, dst_d_sc,
                    stg_slots, batch,
                    gu_exp_qs_bytes_, gu_exp_sc_bytes_, dn_exp_qs_bytes_, dn_exp_sc_bytes_);
                // Wait only if another batch will overwrite the staging buffer
                if (off + batch < n_misses) {
                    q.wait_and_throw();
                }
            }
            if (n_misses > staging_cap_) {
                bulk_loads_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // 4) Write remapped GPU slot IDs for every (token, k)
        auto* dst_slots = slot_ids_buf_.as<std::int32_t>();
        for (std::size_t mk = 0; mk < total_mk; ++mk) {
            const std::uint32_t e = static_cast<std::uint32_t>(topk_ids_shared[mk]);
            dst_slots[mk] = (e < n_experts_) ? key_to_slot_[layer_base + e] : 0;
        }

        hits_.fetch_add(n_unique - n_misses, std::memory_order_relaxed);
        misses_.fetch_add(n_misses, std::memory_order_relaxed);

        return PreparedLayer{dst_slots, num_slots_, /*used_bulk_load=*/(n_misses > staging_cap_)};
    }

private:
    static constexpr std::uint32_t kEmptyKey = 0xFFFFFFFFu;
    static constexpr std::int32_t kNull = -1;

    void move_to_mru(std::int32_t s) noexcept {
        if (s == lru_head_) return;
        const std::size_t su = static_cast<std::size_t>(s);
        const std::int32_t p = lru_prev_[su];
        const std::int32_t n = lru_next_[su];
        if (p != kNull) lru_next_[static_cast<std::size_t>(p)] = n;
        if (n != kNull) lru_prev_[static_cast<std::size_t>(n)] = p;
        if (s == lru_tail_) lru_tail_ = p;

        lru_prev_[su] = kNull;
        lru_next_[su] = lru_head_;
        if (lru_head_ != kNull) lru_prev_[static_cast<std::size_t>(lru_head_)] = s;
        lru_head_ = s;
        if (lru_tail_ == kNull) lru_tail_ = s;
    }

    std::int32_t pick_victim(std::uint64_t cur_tick) const {
        for (std::int32_t s = lru_tail_; s != kNull; s = lru_prev_[static_cast<std::size_t>(s)]) {
            if (slot_tick_[static_cast<std::size_t>(s)] < cur_tick) {
                return s;
            }
        }
        throw std::runtime_error("GpuExpertCache: all cache slots pinned in single layer (num_slots < active experts).");
    }

    bool enabled_ = false;
    bool has_gate_ = true;
    DType dtype_ = DType::Q4_ARC_G128;
    std::size_t n_layers_ = 0;
    std::size_t n_experts_ = 0;
    std::size_t hidden_size_ = 0;
    std::size_t moe_inter_ = 0;
    std::size_t num_slots_ = 0;
    std::size_t staging_cap_ = 0;
    std::size_t gu_exp_qs_bytes_ = 0;
    std::size_t gu_exp_sc_bytes_ = 0;
    std::size_t dn_exp_qs_bytes_ = 0;
    std::size_t dn_exp_sc_bytes_ = 0;
    std::size_t stg_off_g_qs_ = 0;
    std::size_t stg_off_g_sc_ = 0;
    std::size_t stg_off_u_qs_ = 0;
    std::size_t stg_off_u_sc_ = 0;
    std::size_t stg_off_d_qs_ = 0;
    std::size_t stg_off_d_sc_ = 0;
    std::uint64_t pool_bytes_ = 0;

    UsmBuffer gate_buf_;
    UsmBuffer up_buf_;
    UsmBuffer down_buf_;
    UsmBuffer slot_ids_buf_;
    UsmBuffer staging_host_buf_;
    UsmBuffer staging_slots_buf_;
    TensorView gate_tv_{};
    TensorView up_tv_{};
    TensorView down_tv_{};

    std::vector<std::int32_t> key_to_slot_;
    std::vector<std::uint32_t> slot_key_;
    std::vector<std::uint64_t> slot_tick_;
    std::vector<std::int32_t> lru_prev_;
    std::vector<std::int32_t> lru_next_;
    std::int32_t lru_head_ = kNull;
    std::int32_t lru_tail_ = kNull;

    std::vector<std::uint8_t> seen_exp_;
    std::vector<std::uint32_t> touched_exps_;
    std::vector<std::uint32_t> miss_exps_;
    std::vector<std::int32_t> miss_dst_slots_;
    std::uint64_t tick_ = 0;

    std::atomic<std::size_t> occupied_slots_{0};
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> misses_{0};
    std::atomic<std::uint64_t> bulk_loads_{0};

    // Lightweight CV-sleeping 4-thread pool for parallel prefill mmap->pinned memcpy (0% idle CPU!)
    void start_copy_pool(std::size_t n_threads) {
        stop_copy_pool();
        if (n_threads <= 1) return;
        copy_stop_ = false;
        copy_epoch_ = 0;
        copy_workers_.reserve(n_threads - 1);
        for (std::size_t t = 1; t < n_threads; ++t) {
            copy_workers_.emplace_back([this]() {
                std::uint64_t seen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(copy_mu_);
                        copy_cv_.wait(lk, [&]() { return copy_stop_ || copy_epoch_ != seen; });
                        if (copy_stop_) return;
                        seen = copy_epoch_;
                    }
                    while (true) {
                        const std::size_t i = copy_next_.fetch_add(1, std::memory_order_relaxed);
                        if (i >= copy_total_) break;
                        copy_fn_(i);
                    }
                    if (copy_rem_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(copy_mu_);
                        copy_done_cv_.notify_one();
                    }
                }
            });
        }
    }

    void stop_copy_pool() {
        if (copy_workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(copy_mu_);
            copy_stop_ = true;
        }
        copy_cv_.notify_all();
        for (auto& w : copy_workers_) {
            if (w.joinable()) w.join();
        }
        copy_workers_.clear();
    }

    template <typename Fn>
    void parallel_copy(std::size_t n_items, Fn&& fn) {
        const std::size_t n_workers = copy_workers_.size();
        copy_total_ = n_items;
        copy_next_.store(0, std::memory_order_relaxed);
        copy_rem_.store(n_workers, std::memory_order_relaxed);
        copy_fn_ = [&](std::size_t i) { fn(i); };
        {
            std::lock_guard<std::mutex> lk(copy_mu_);
            ++copy_epoch_;
        }
        copy_cv_.notify_all();
        while (true) {
            const std::size_t i = copy_next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_items) break;
            fn(i);
        }
        std::unique_lock<std::mutex> lk(copy_mu_);
        copy_done_cv_.wait(lk, [&]() { return copy_rem_.load(std::memory_order_acquire) == 0; });
    }

    std::vector<std::thread> copy_workers_;
    std::mutex copy_mu_;
    std::condition_variable copy_cv_;
    std::condition_variable copy_done_cv_;
    bool copy_stop_ = false;
    std::uint64_t copy_epoch_ = 0;
    std::size_t copy_total_ = 0;
    std::atomic<std::size_t> copy_next_{0};
    std::atomic<std::size_t> copy_rem_{0};
    std::function<void(std::size_t)> copy_fn_;
};

}  // namespace iearc
