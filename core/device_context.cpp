#include "core/device_context.hpp"
#include "core/log.hpp"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace iearc {

namespace {

bool env_flag_enabled(const char* name) {
#ifdef _WIN32
    char* val = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&val, &len, name) == 0 && val != nullptr) {
        const bool set = (val[0] != '\0' && val[0] != '0');
        std::free(val);
        return set;
    }
    return false;
#else
    const char* val = std::getenv(name);
    return val != nullptr && val[0] != '\0' && val[0] != '0';
#endif
}

std::string backend_name(sycl::backend b) {
    switch (b) {
        case sycl::backend::ext_oneapi_level_zero: return "level_zero";
        case sycl::backend::opencl:                return "opencl";
        default: {
            std::ostringstream oss;
            oss << b;
            return oss.str();
        }
    }
}

sycl::property_list make_queue_props(const sycl::device& dev, bool enable_profiling, bool& used_imm_cl) {
    used_imm_cl = false;
    const bool is_l0 = (dev.get_backend() == sycl::backend::ext_oneapi_level_zero);
#ifdef SYCL_EXT_INTEL_QUEUE_IMMEDIATE_COMMAND_LIST
    if (is_l0 && !env_flag_enabled("IEARC_NO_IMM_CL")) {
        used_imm_cl = true;
        if (enable_profiling) {
            return sycl::property_list{
                sycl::property::queue::in_order{},
                sycl::property::queue::enable_profiling{},
                sycl::ext::intel::property::queue::immediate_command_list{}
            };
        }
        return sycl::property_list{
            sycl::property::queue::in_order{},
            sycl::ext::intel::property::queue::immediate_command_list{}
        };
    }
#else
    (void)is_l0;
#endif
    if (enable_profiling) {
        return sycl::property_list{
            sycl::property::queue::in_order{},
            sycl::property::queue::enable_profiling{}
        };
    }
    return sycl::property_list{sycl::property::queue::in_order{}};
}

sycl::queue create_queue_with_fallback(const sycl::device& dev, bool enable_profiling, bool& used_imm_cl) {
    try {
        return sycl::queue(dev, make_queue_props(dev, enable_profiling, used_imm_cl));
    } catch (const sycl::exception&) {
        used_imm_cl = false;
        if (enable_profiling) {
            return sycl::queue(dev, sycl::property_list{
                sycl::property::queue::in_order{},
                sycl::property::queue::enable_profiling{}
            });
        }
        return sycl::queue(dev, sycl::property_list{sycl::property::queue::in_order{}});
    }
}

}  // namespace

DeviceContext::DeviceContext(bool enable_profiling, bool prefer_level_zero)
    : device_(pick_device(prefer_level_zero)),
      queue_(device_, sycl::property_list{sycl::property::queue::in_order{}}),
      info_(query_info(device_)) {
    bool used_imm_cl = false;
    queue_ = create_queue_with_fallback(device_, enable_profiling, used_imm_cl);
    std::ostringstream oss;
    oss << "Selected " << info_.name << " [" << info_.backend
        << (used_imm_cl ? ", immediate_cl" : "")
        << ", driver " << info_.driver_version
        << ", " << info_.max_compute_units << " CU, SLM " << format_bytes(info_.local_mem_size)
        << ", GlobalMem " << format_bytes(info_.global_mem_size) << "]";
    log_msg(LogLevel::Info, "device", oss.str());
}

sycl::device DeviceContext::pick_device(bool prefer_level_zero) {
    std::vector<sycl::device> gpus;
    for (const auto& platform : sycl::platform::get_platforms()) {
        for (const auto& dev : platform.get_devices()) {
            if (dev.is_gpu()) {
                gpus.push_back(dev);
            }
        }
    }
    if (gpus.empty()) {
        throw std::runtime_error("No SYCL GPU device found on this system.");
    }
    if (prefer_level_zero) {
        for (const auto& dev : gpus) {
            if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
                return dev;
            }
        }
    }
    return gpus.front();
}

DeviceInfo DeviceContext::query_info(const sycl::device& dev) {
    DeviceInfo info;
    info.name = dev.get_info<sycl::info::device::name>();
    info.vendor = dev.get_info<sycl::info::device::vendor>();
    info.backend = backend_name(dev.get_backend());
    info.driver_version = dev.get_info<sycl::info::device::driver_version>();
    info.max_compute_units = dev.get_info<sycl::info::device::max_compute_units>();
    info.eu_count = info.max_compute_units;
    info.max_work_group_size = dev.get_info<sycl::info::device::max_work_group_size>();
    info.local_mem_size = dev.get_info<sycl::info::device::local_mem_size>();
    info.global_mem_size = dev.get_info<sycl::info::device::global_mem_size>();
    info.max_mem_alloc_size = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    info.sub_group_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();

    info.has_fp16 = dev.has(sycl::aspect::fp16);
    info.has_usm_shared = dev.has(sycl::aspect::usm_shared_allocations);
    info.has_usm_device = dev.has(sycl::aspect::usm_device_allocations);
    info.has_usm_host = dev.has(sycl::aspect::usm_host_allocations);

#ifdef SYCL_EXT_INTEL_DEVICE_INFO
    if (dev.has(sycl::aspect::ext_intel_gpu_eu_count)) {
        info.eu_count = dev.get_info<sycl::ext::intel::info::device::gpu_eu_count>();
    }
#endif

#ifdef SYCL_EXT_ONEAPI_GRAPH
    info.has_command_graph = dev.has(sycl::aspect::ext_oneapi_graph);
#endif

#ifdef SYCL_EXT_ONEAPI_MATRIX
    try {
        const auto combos =
            dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        using mt = sycl::ext::oneapi::experimental::matrix::matrix_type;
        for (const auto& c : combos) {
            if (c.atype == mt::fp16 && c.btype == mt::fp16) info.has_dpas_fp16 = true;
            if (c.atype == mt::bf16 && c.btype == mt::bf16) info.has_dpas_bf16 = true;
            if ((c.atype == mt::sint8 || c.atype == mt::uint8) &&
                (c.btype == mt::sint8 || c.btype == mt::uint8)) {
                info.has_dpas_int8 = true;
            }
        }
    } catch (const sycl::exception&) {
        // Matrix query not supported on this backend
    }
#endif

    return info;
}

double DeviceContext::event_elapsed_ms(const sycl::event& ev) {
    const auto start_ns = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end_ns = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(end_ns - start_ns) * 1e-6;
}

}  // namespace iearc
