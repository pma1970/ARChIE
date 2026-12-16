#pragma once

#include "core/device_context.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "model/q4arc_format.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace iearc {

class Q4ArcFile {
public:
    Q4ArcFile() = default;
    ~Q4ArcFile();

    Q4ArcFile(const Q4ArcFile&) = delete;
    Q4ArcFile& operator=(const Q4ArcFile&) = delete;

    Q4ArcFile(Q4ArcFile&& other) noexcept;
    Q4ArcFile& operator=(Q4ArcFile&& other) noexcept;

    // Opens a .q4arc file using OS mmap (zero-copy read-only view) and validates header/table.
    static Q4ArcFile open(const std::string& path);

    void close() noexcept;

    bool is_open() const noexcept { return mapped_base_ != nullptr; }
    const Q4ArcHeader& header() const noexcept { return header_; }
    const std::string& metadata_json() const noexcept { return metadata_json_; }
    std::size_t tensor_count() const noexcept { return tensor_order_.size(); }
    const std::vector<std::string>& tensor_names() const noexcept { return tensor_order_; }

    bool has_tensor(std::string_view name) const;
    // Returns a zero-copy TensorView pointing directly into the mmap'd file region (64B aligned).
    const TensorView& mmap_tensor(std::string_view name) const;

    // Materializes a single tensor into a 64B-aligned USM buffer (Shared/Device/Host) and returns
    // both the owning UsmBuffer and an updated TensorView pointing to USM memory.
    UsmBuffer materialize_tensor(
        std::string_view name,
        DeviceContext& ctx,
        TensorView& out_view,
        AllocKind kind = AllocKind::Shared,
        MemoryTracker* tracker = nullptr) const;

private:
    std::string path_;
    Q4ArcHeader header_{};
    std::string metadata_json_;
    std::vector<std::string> tensor_order_;
    std::unordered_map<std::string, TensorView> tensors_;

    // OS mapping state
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
    void* mapped_base_ = nullptr;
    std::size_t mapped_size_ = 0;
};

}  // namespace iearc
