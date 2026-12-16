#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string backend_to_string(sycl::backend b) {
    switch (b) {
        case sycl::backend::ext_oneapi_level_zero:
            return "level_zero";
        case sycl::backend::opencl:
            return "opencl";
        default: {
            std::ostringstream oss;
            oss << b;
            return oss.str();
        }
    }
}

std::string local_mem_type_to_string(sycl::info::local_mem_type t) {
    switch (t) {
        case sycl::info::local_mem_type::none:
            return "none";
        case sycl::info::local_mem_type::local:
            return "local (dedicated SLM)";
        case sycl::info::local_mem_type::global:
            return "global (emulated)";
        default:
            return "unknown";
    }
}

std::string format_bytes(std::uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= static_cast<std::uint64_t>(kGiB)) {
        oss << (static_cast<double>(bytes) / kGiB) << " GiB";
    } else if (bytes >= static_cast<std::uint64_t>(kMiB)) {
        oss << (static_cast<double>(bytes) / kMiB) << " MiB";
    } else if (bytes >= static_cast<std::uint64_t>(kKiB)) {
        oss << (static_cast<double>(bytes) / kKiB) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

const char* yes_no(bool v) {
    return v ? "YES" : "NO";
}

#ifdef SYCL_EXT_ONEAPI_MATRIX
std::string matrix_type_to_string(sycl::ext::oneapi::experimental::matrix::matrix_type t) {
    using mt = sycl::ext::oneapi::experimental::matrix::matrix_type;
    switch (t) {
        case mt::bf16:   return "bf16";
        case mt::fp16:   return "fp16";
        case mt::tf32:   return "tf32";
        case mt::fp32:   return "fp32";
        case mt::fp64:   return "fp64";
        case mt::sint8:  return "sint8";
        case mt::uint8:  return "uint8";
        case mt::sint32: return "sint32";
        case mt::uint32: return "uint32";
        default:         return "other";
    }
}
#endif

sycl::device select_target_gpu() {
    std::vector<sycl::device> gpus;
    for (const auto& platform : sycl::platform::get_platforms()) {
        for (const auto& dev : platform.get_devices()) {
            if (dev.is_gpu()) {
                gpus.push_back(dev);
            }
        }
    }

    if (gpus.empty()) {
        throw std::runtime_error("Nessuna GPU SYCL rilevata sul sistema.");
    }

    // Preferisci esplicitamente Intel GPU su backend Level Zero
    for (const auto& dev : gpus) {
        if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
            return dev;
        }
    }
    return gpus.front();
}

void print_all_devices() {
    std::cout << "=== SYCL Platforms & Devices ===\n";
    std::size_t p_idx = 0;
    for (const auto& platform : sycl::platform::get_platforms()) {
        std::cout << "[" << p_idx++ << "] Platform: "
                  << platform.get_info<sycl::info::platform::name>()
                  << " (backend=" << backend_to_string(platform.get_backend()) << ")\n";
        std::size_t d_idx = 0;
        for (const auto& dev : platform.get_devices()) {
            std::cout << "    (" << d_idx++ << ") "
                      << dev.get_info<sycl::info::device::name>()
                      << " | gpu=" << yes_no(dev.is_gpu())
                      << " | driver=" << dev.get_info<sycl::info::device::driver_version>()
                      << "\n";
        }
    }
    std::cout << "\n";
}

void print_device_report(const sycl::device& dev) {
    std::cout << "=== Target GPU Detailed Report ===\n";
    std::cout << "  Name                 : " << dev.get_info<sycl::info::device::name>() << "\n";
    std::cout << "  Vendor               : " << dev.get_info<sycl::info::device::vendor>() << "\n";
    std::cout << "  Backend              : " << backend_to_string(dev.get_backend()) << "\n";
    std::cout << "  Device Version       : " << dev.get_info<sycl::info::device::version>() << "\n";
    std::cout << "  Driver Version       : " << dev.get_info<sycl::info::device::driver_version>() << "\n";

#ifdef SYCL_EXT_ONEAPI_IS_INTEGRATED_GPU
    std::cout << "  Integrated GPU       : "
              << yes_no(dev.has(sycl::aspect::ext_oneapi_is_integrated_gpu)) << "\n";
#endif

    std::cout << "\n[Compute & Execution]\n";
    std::cout << "  Max Compute Units    : " << dev.get_info<sycl::info::device::max_compute_units>() << "\n";
    std::cout << "  Max Work-Group Size  : " << dev.get_info<sycl::info::device::max_work_group_size>() << "\n";
    const auto wi = dev.get_info<sycl::info::device::max_work_item_sizes<3>>();
    std::cout << "  Max Work-Item Sizes  : " << wi[0] << " x " << wi[1] << " x " << wi[2] << "\n";

    const auto sg_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
    std::cout << "  Sub-group Sizes      : ";
    for (std::size_t i = 0; i < sg_sizes.size(); ++i) {
        std::cout << sg_sizes[i] << (i + 1 < sg_sizes.size() ? ", " : "");
    }
    std::cout << "\n";

    std::cout << "  Local Mem (SLM) Size : "
              << format_bytes(dev.get_info<sycl::info::device::local_mem_size>()) << " ("
              << local_mem_type_to_string(dev.get_info<sycl::info::device::local_mem_type>())
              << ")\n";

#ifdef SYCL_EXT_INTEL_DEVICE_INFO
    if (dev.has(sycl::aspect::ext_intel_device_id)) {
        const auto id = dev.get_info<sycl::ext::intel::info::device::device_id>();
        std::cout << "  Intel Device ID      : 0x" << std::hex << id << std::dec << " (" << id << ")\n";
    }
    if (dev.has(sycl::aspect::ext_intel_gpu_eu_count)) {
        std::cout << "  Intel EU Count       : "
                  << dev.get_info<sycl::ext::intel::info::device::gpu_eu_count>() << "\n";
    }
    if (dev.has(sycl::aspect::ext_intel_gpu_eu_simd_width)) {
        std::cout << "  Intel EU SIMD Width  : "
                  << dev.get_info<sycl::ext::intel::info::device::gpu_eu_simd_width>() << "\n";
    }
    if (dev.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu)) {
        std::cout << "  HW Threads / EU      : "
                  << dev.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>() << "\n";
    }
    if (dev.has(sycl::aspect::ext_intel_gpu_slices) &&
        dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice) &&
        dev.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice)) {
        std::cout << "  Xe Topology (S/SS/EU): "
                  << dev.get_info<sycl::ext::intel::info::device::gpu_slices>() << " slices x "
                  << dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>()
                  << " subslices x "
                  << dev.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>()
                  << " EU/subslice\n";
    }
#endif

    std::cout << "\n[Memory & USM]\n";
    std::cout << "  Global Mem Size      : "
              << format_bytes(dev.get_info<sycl::info::device::global_mem_size>()) << "\n";
    std::cout << "  Max Mem Alloc Size   : "
              << format_bytes(dev.get_info<sycl::info::device::max_mem_alloc_size>()) << "\n";

#ifdef SYCL_EXT_INTEL_DEVICE_INFO
    if (dev.has(sycl::aspect::ext_intel_free_memory)) {
        std::cout << "  Free Memory          : "
                  << format_bytes(dev.get_info<sycl::ext::intel::info::device::free_memory>()) << "\n";
    }
    if (dev.has(sycl::aspect::ext_intel_memory_clock_rate)) {
        std::cout << "  Memory Clock Rate    : "
                  << dev.get_info<sycl::ext::intel::info::device::memory_clock_rate>() << " MHz\n";
    }
    if (dev.has(sycl::aspect::ext_intel_memory_bus_width)) {
        std::cout << "  Memory Bus Width     : "
                  << dev.get_info<sycl::ext::intel::info::device::memory_bus_width>() << " bits\n";
    }
#endif

    std::cout << "  USM Device Allocs    : " << yes_no(dev.has(sycl::aspect::usm_device_allocations)) << "\n";
    std::cout << "  USM Host Allocs      : " << yes_no(dev.has(sycl::aspect::usm_host_allocations)) << "\n";
    std::cout << "  USM Shared Allocs    : " << yes_no(dev.has(sycl::aspect::usm_shared_allocations)) << "\n";
    std::cout << "  USM System Allocs    : " << yes_no(dev.has(sycl::aspect::usm_system_allocations)) << "\n";
    std::cout << "  Queue Profiling      : " << yes_no(dev.has(sycl::aspect::queue_profiling)) << "\n";

#ifdef SYCL_EXT_ONEAPI_GRAPH
    std::cout << "  SYCL Command Graph   : " << yes_no(dev.has(sycl::aspect::ext_oneapi_graph)) << "\n";
#endif

    std::cout << "\n[Precision & XMX/DPAS]\n";
    std::cout << "  FP16                 : " << yes_no(dev.has(sycl::aspect::fp16)) << "\n";
    std::cout << "  FP64                 : " << yes_no(dev.has(sycl::aspect::fp64)) << "\n";
    std::cout << "  Atomic64             : " << yes_no(dev.has(sycl::aspect::atomic64)) << "\n";

#ifdef SYCL_EXT_ONEAPI_MATRIX
    bool has_matrix = false;
    try {
        const auto combos =
            dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        has_matrix = !combos.empty();
        std::cout << "  XMX/DPAS Matrix      : " << yes_no(has_matrix)
                  << " (" << combos.size() << " combinations)\n";
        bool has_bf16_dpas = false;
        bool has_fp16_dpas = false;
        bool has_int8_dpas = false;
        for (const auto& c : combos) {
            using mt = sycl::ext::oneapi::experimental::matrix::matrix_type;
            if (c.atype == mt::bf16 && c.btype == mt::bf16) has_bf16_dpas = true;
            if (c.atype == mt::fp16 && c.btype == mt::fp16) has_fp16_dpas = true;
            if ((c.atype == mt::sint8 || c.atype == mt::uint8) &&
                (c.btype == mt::sint8 || c.btype == mt::uint8)) {
                has_int8_dpas = true;
            }
            std::cout << "    - M=" << c.msize << " (max " << c.max_msize << ")"
                      << ", N=" << c.nsize << " (max " << c.max_nsize << ")"
                      << ", K=" << c.ksize << " (max " << c.max_ksize << ")"
                      << " | A=" << matrix_type_to_string(c.atype)
                      << " B=" << matrix_type_to_string(c.btype)
                      << " C=" << matrix_type_to_string(c.ctype)
                      << " D=" << matrix_type_to_string(c.dtype) << "\n";
        }
        std::cout << "  DPAS Summary         : FP16=" << yes_no(has_fp16_dpas)
                  << " | BF16=" << yes_no(has_bf16_dpas)
                  << " | INT8=" << yes_no(has_int8_dpas) << "\n";
    } catch (const sycl::exception& e) {
        std::cout << "  XMX/DPAS Matrix      : query unavailable (" << e.what() << ")\n";
    }
#else
    std::cout << "  XMX/DPAS Matrix      : SYCL_EXT_ONEAPI_MATRIX not defined at compile time\n";
#endif
    std::cout << "\n";
}

bool run_usm_shared_smoke_test(sycl::queue& q) {
    std::cout << "=== Smoke Test 1: USM Shared Zero-Copy + Profiling ===\n";
    constexpr std::size_t kN = 1024 * 1024;  // 1M float (~4 MiB in + 4 MiB out)
    constexpr std::size_t kWgSize = 256;

    float* in = sycl::malloc_shared<float>(kN, q);
    float* out = sycl::malloc_shared<float>(kN, q);
    if (!in || !out) {
        std::cerr << "  [FAIL] malloc_shared returned nullptr\n";
        if (in) sycl::free(in, q);
        if (out) sycl::free(out, q);
        return false;
    }

    for (std::size_t i = 0; i < kN; ++i) {
        in[i] = static_cast<float>(i % 1024) * 0.25f;
        out[i] = 0.0f;
    }

    // Warm-up + timed run
    sycl::event ev;
    for (int iter = 0; iter < 2; ++iter) {
        ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(kN), sycl::range<1>(kWgSize)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t idx = item.get_global_linear_id();
                    out[idx] = in[idx] * 2.0f + 1.0f;
                });
        });
        ev.wait_and_throw();
    }

    float max_err = 0.0f;
    for (std::size_t i = 0; i < kN; ++i) {
        const float expected = in[i] * 2.0f + 1.0f;
        max_err = std::max(max_err, std::fabs(out[i] - expected));
    }

    const auto start_ns = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end_ns = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    const double elapsed_ms = static_cast<double>(end_ns - start_ns) * 1e-6;
    const double bytes_moved = static_cast<double>(kN) * sizeof(float) * 2.0;
    const double gb_s = (elapsed_ms > 0.0) ? (bytes_moved / (elapsed_ms * 1e6)) : 0.0;

    sycl::free(in, q);
    sycl::free(out, q);

    const bool ok = (max_err == 0.0f);
    std::cout << "  Elements             : " << kN << "\n";
    std::cout << "  Kernel Time          : " << std::fixed << std::setprecision(3) << elapsed_ms << " ms\n";
    std::cout << "  Effective Bandwidth  : " << std::fixed << std::setprecision(2) << gb_s << " GB/s\n";
    std::cout << "  Max Abs Error        : " << max_err << " -> [" << (ok ? "PASS" : "FAIL") << "]\n\n";
    return ok;
}

bool run_fp16_slm_smoke_test(sycl::queue& q) {
    std::cout << "=== Smoke Test 2: FP16 + SLM + Sub-group Reduction ===\n";
    if (!q.get_device().has(sycl::aspect::fp16)) {
        std::cout << "  [SKIP] Device does not support FP16\n\n";
        return false;
    }

    constexpr std::size_t kWgSize = 256;
    constexpr std::size_t kVecLen = 4096;

    sycl::half* a = sycl::malloc_shared<sycl::half>(kVecLen, q);
    sycl::half* b = sycl::malloc_shared<sycl::half>(kVecLen, q);
    float* result = sycl::malloc_shared<float>(1, q);
    if (!a || !b || !result) {
        std::cerr << "  [FAIL] malloc_shared returned nullptr\n";
        if (a) sycl::free(a, q);
        if (b) sycl::free(b, q);
        if (result) sycl::free(result, q);
        return false;
    }

    float cpu_ref = 0.0f;
    for (std::size_t i = 0; i < kVecLen; ++i) {
        const float va = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
        const float vb = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
        a[i] = sycl::half(va);
        b[i] = sycl::half(vb);
        cpu_ref += static_cast<float>(a[i]) * static_cast<float>(b[i]);
    }
    result[0] = 0.0f;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(kWgSize), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kWgSize), sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t lid = item.get_local_linear_id();
                float acc = 0.0f;
                for (std::size_t i = lid; i < kVecLen; i += kWgSize) {
                    acc += static_cast<float>(a[i]) * static_cast<float>(b[i]);
                }
                slm[lid] = acc;
                sycl::group_barrier(item.get_group());

                // Riduzione via SLM + work-group reduction
                const float total = sycl::reduce_over_group(item.get_group(), slm[lid], sycl::plus<float>());
                if (lid == 0) {
                    result[0] = total;
                }
            });
    }).wait_and_throw();

    const float gpu_val = result[0];
    const float abs_err = std::fabs(gpu_val - cpu_ref);
    const float rel_err = abs_err / std::max(1e-6f, std::fabs(cpu_ref));
    const bool ok = (abs_err < 1e-3f);

    sycl::free(a, q);
    sycl::free(b, q);
    sycl::free(result, q);

    std::cout << "  CPU FP32 Ref         : " << std::fixed << std::setprecision(6) << cpu_ref << "\n";
    std::cout << "  GPU FP16+SLM Result  : " << gpu_val << "\n";
    std::cout << "  Abs / Rel Error      : " << abs_err << " / " << rel_err
              << " -> [" << (ok ? "PASS" : "FAIL") << "]\n\n";
    return ok;
}

}  // namespace

int main() {
    try {
        print_all_devices();

        const sycl::device dev = select_target_gpu();
        print_device_report(dev);

        sycl::property_list props{
            sycl::property::queue::in_order{},
            sycl::property::queue::enable_profiling{}
        };
        sycl::queue q(dev, props);

        const bool ok1 = run_usm_shared_smoke_test(q);
        const bool ok2 = run_fp16_slm_smoke_test(q);

        if (ok1 && ok2) {
            std::cout << "ALL PHASE-1 CHECKS PASSED.\n";
            return 0;
        }
        std::cerr << "ONE OR MORE PHASE-1 CHECKS FAILED.\n";
        return 1;
    } catch (const sycl::exception& e) {
        std::cerr << "[SYCL EXCEPTION] " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "[STD EXCEPTION] " << e.what() << "\n";
        return 3;
    }
}
