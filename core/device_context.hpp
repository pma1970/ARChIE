#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace iearc {

struct DeviceInfo {
    std::string name;
    std::string vendor;
    std::string backend;
    std::string driver_version;
    std::uint32_t max_compute_units = 0;
    std::uint32_t eu_count = 0;
    std::size_t max_work_group_size = 0;
    std::uint64_t local_mem_size = 0;
    std::uint64_t global_mem_size = 0;
    std::uint64_t max_mem_alloc_size = 0;
    std::vector<std::size_t> sub_group_sizes;
    bool has_fp16 = false;
    bool has_usm_shared = false;
    bool has_usm_device = false;
    bool has_usm_host = false;
    bool has_dpas_fp16 = false;
    bool has_dpas_bf16 = false;
    bool has_dpas_int8 = false;
    bool has_command_graph = false;
};

class DeviceContext {
public:
    explicit DeviceContext(bool enable_profiling = true, bool prefer_level_zero = true);

    sycl::queue& queue() noexcept { return queue_; }
    const sycl::queue& queue() const noexcept { return queue_; }
    const sycl::device& device() const noexcept { return device_; }
    const DeviceInfo& info() const noexcept { return info_; }

    void sync() { queue_.wait_and_throw(); }

    static double event_elapsed_ms(const sycl::event& ev);

private:
    static sycl::device pick_device(bool prefer_level_zero);
    static DeviceInfo query_info(const sycl::device& dev);

    sycl::device device_;
    sycl::queue queue_;
    DeviceInfo info_;
};

}  // namespace iearc
