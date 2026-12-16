#include "core/memory.hpp"
#include "core/log.hpp"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace iearc {

void MemoryTracker::record_alloc(AllocKind kind, std::uint64_t bytes, const std::string& tag) {
    switch (kind) {
        case AllocKind::Shared:
            shared_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            break;
        case AllocKind::Device:
            device_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            break;
        case AllocKind::Host:
            host_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            break;
        case AllocKind::External:
            external_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            break;
    }

    const std::uint64_t total =
        shared_bytes_.load(std::memory_order_relaxed) +
        device_bytes_.load(std::memory_order_relaxed) +
        host_bytes_.load(std::memory_order_relaxed);

    std::uint64_t cur_peak = peak_total_bytes_.load(std::memory_order_relaxed);
    while (total > cur_peak &&
           !peak_total_bytes_.compare_exchange_weak(cur_peak, total, std::memory_order_relaxed)) {
    }

    const std::uint64_t limit = budget_bytes_.load(std::memory_order_relaxed);
    if (limit > 0 && total > limit) {
        std::ostringstream oss;
        oss << "USM memory budget exceeded (" << format_bytes(total) << " > "
            << format_bytes(limit) << ")";
        if (!tag.empty()) {
            oss << " while allocating '" << tag << "' (" << format_bytes(bytes) << ")";
        }
        log_msg(LogLevel::Warn, "memory", oss.str());
    }
}

void MemoryTracker::record_free(AllocKind kind, std::uint64_t bytes) {
    switch (kind) {
        case AllocKind::Shared:
            shared_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
            break;
        case AllocKind::Device:
            device_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
            break;
        case AllocKind::Host:
            host_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
            break;
        case AllocKind::External:
            external_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
            break;
    }
}

MemoryStats MemoryTracker::snapshot() const noexcept {
    MemoryStats s;
    s.shared_bytes = shared_bytes_.load(std::memory_order_relaxed);
    s.device_bytes = device_bytes_.load(std::memory_order_relaxed);
    s.host_bytes = host_bytes_.load(std::memory_order_relaxed);
    s.external_bytes = external_bytes_.load(std::memory_order_relaxed);
    s.peak_total_bytes = peak_total_bytes_.load(std::memory_order_relaxed);
    s.budget_bytes = budget_bytes_.load(std::memory_order_relaxed);
    return s;
}

UsmBuffer UsmBuffer::allocate(
    DeviceContext& ctx,
    std::size_t bytes,
    AllocKind kind,
    MemoryTracker* tracker,
    const std::string& tag,
    std::size_t alignment) {
    if (bytes == 0) {
        return UsmBuffer{};
    }
    if (kind == AllocKind::External) {
        throw std::invalid_argument("UsmBuffer::allocate cannot use AllocKind::External.");
    }

    const std::size_t aligned_bytes = align_up(bytes, alignment);
    void* ptr = nullptr;
    sycl::queue& q = ctx.queue();

    switch (kind) {
        case AllocKind::Shared:
            ptr = sycl::aligned_alloc_shared(alignment, aligned_bytes, q);
            break;
        case AllocKind::Device:
            ptr = sycl::aligned_alloc_device(alignment, aligned_bytes, q);
            break;
        case AllocKind::Host:
            ptr = sycl::aligned_alloc_host(alignment, aligned_bytes, q);
            break;
        case AllocKind::External:
            break;
    }

    if (!ptr) {
        std::ostringstream oss;
        oss << "USM allocation failed for " << format_bytes(aligned_bytes);
        if (!tag.empty()) {
            oss << " (tag='" << tag << "')";
        }
        throw std::bad_alloc();
    }

    UsmBuffer buf;
    buf.ptr_ = ptr;
    buf.bytes_ = aligned_bytes;
    buf.kind_ = kind;
    buf.queue_ = &q;
    buf.tracker_ = tracker;

    if (tracker) {
        tracker->record_alloc(kind, aligned_bytes, tag);
    }
    return buf;
}

UsmBuffer UsmBuffer::wrap_external(void* ptr, std::size_t bytes, MemoryTracker* tracker) {
    UsmBuffer buf;
    buf.ptr_ = ptr;
    buf.bytes_ = bytes;
    buf.kind_ = AllocKind::External;
    buf.queue_ = nullptr;
    buf.tracker_ = tracker;
    if (tracker && ptr && bytes > 0) {
        tracker->record_alloc(AllocKind::External, bytes);
    }
    return buf;
}

UsmBuffer::~UsmBuffer() {
    reset();
}

UsmBuffer::UsmBuffer(UsmBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      kind_(std::exchange(other.kind_, AllocKind::External)),
      queue_(std::exchange(other.queue_, nullptr)),
      tracker_(std::exchange(other.tracker_, nullptr)) {}

UsmBuffer& UsmBuffer::operator=(UsmBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = std::exchange(other.ptr_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        kind_ = std::exchange(other.kind_, AllocKind::External);
        queue_ = std::exchange(other.queue_, nullptr);
        tracker_ = std::exchange(other.tracker_, nullptr);
    }
    return *this;
}

void UsmBuffer::reset() noexcept {
    if (ptr_) {
        if (kind_ != AllocKind::External && queue_) {
            sycl::free(ptr_, *queue_);
        }
        if (tracker_ && bytes_ > 0) {
            tracker_->record_free(kind_, bytes_);
        }
    }
    ptr_ = nullptr;
    bytes_ = 0;
    kind_ = AllocKind::External;
    queue_ = nullptr;
    tracker_ = nullptr;
}

}  // namespace iearc
