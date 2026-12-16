#pragma once

#include "core/device_context.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace iearc {

constexpr std::size_t kCacheLineAlign = 64;

inline constexpr std::size_t align_up(std::size_t value, std::size_t alignment = kCacheLineAlign) {
    return (value + alignment - 1) & ~(alignment - 1);
}

enum class AllocKind : std::uint8_t {
    Shared = 0,    // USM zero-copy CPU+GPU unified memory
    Device = 1,    // USM device-resident allocation
    Host = 2,      // USM pinned host allocation (GPU-accessible over unified bus)
    External = 3,  // Non-owning view (e.g., mmap region)
};

struct MemoryStats {
    std::uint64_t shared_bytes = 0;
    std::uint64_t device_bytes = 0;
    std::uint64_t host_bytes = 0;
    std::uint64_t external_bytes = 0;
    std::uint64_t peak_total_bytes = 0;
    std::uint64_t budget_bytes = 0;

    std::uint64_t total_allocated_bytes() const noexcept {
        return shared_bytes + device_bytes + host_bytes;
    }
};

class MemoryTracker {
public:
    explicit MemoryTracker(std::uint64_t budget_bytes = 0)
        : budget_bytes_(budget_bytes) {}

    void set_budget(std::uint64_t budget_bytes) noexcept {
        budget_bytes_.store(budget_bytes, std::memory_order_relaxed);
    }

    std::uint64_t budget() const noexcept {
        return budget_bytes_.load(std::memory_order_relaxed);
    }

    void record_alloc(AllocKind kind, std::uint64_t bytes, const std::string& tag = "");
    void record_free(AllocKind kind, std::uint64_t bytes);

    MemoryStats snapshot() const noexcept;

private:
    std::atomic<std::uint64_t> shared_bytes_{0};
    std::atomic<std::uint64_t> device_bytes_{0};
    std::atomic<std::uint64_t> host_bytes_{0};
    std::atomic<std::uint64_t> external_bytes_{0};
    std::atomic<std::uint64_t> peak_total_bytes_{0};
    std::atomic<std::uint64_t> budget_bytes_{0};
};

// RAII buffer for 64-byte aligned USM allocations or non-owning external views.
class UsmBuffer {
public:
    UsmBuffer() = default;

    static UsmBuffer allocate(
        DeviceContext& ctx,
        std::size_t bytes,
        AllocKind kind = AllocKind::Shared,
        MemoryTracker* tracker = nullptr,
        const std::string& tag = "",
        std::size_t alignment = kCacheLineAlign);

    static UsmBuffer wrap_external(
        void* ptr,
        std::size_t bytes,
        MemoryTracker* tracker = nullptr);

    ~UsmBuffer();

    UsmBuffer(const UsmBuffer&) = delete;
    UsmBuffer& operator=(const UsmBuffer&) = delete;

    UsmBuffer(UsmBuffer&& other) noexcept;
    UsmBuffer& operator=(UsmBuffer&& other) noexcept;

    void reset() noexcept;

    void* data() noexcept { return ptr_; }
    const void* data() const noexcept { return ptr_; }

    template <typename T>
    T* as() noexcept { return static_cast<T*>(ptr_); }

    template <typename T>
    const T* as() const noexcept { return static_cast<const T*>(ptr_); }

    std::size_t bytes() const noexcept { return bytes_; }
    AllocKind kind() const noexcept { return kind_; }
    bool valid() const noexcept { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
    std::size_t bytes_ = 0;
    AllocKind kind_ = AllocKind::External;
    sycl::queue* queue_ = nullptr;
    MemoryTracker* tracker_ = nullptr;
};

}  // namespace iearc
