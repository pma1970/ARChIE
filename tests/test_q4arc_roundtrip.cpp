#include "core/device_context.hpp"
#include "core/log.hpp"
#include "core/memory.hpp"
#include "core/tensor.hpp"
#include "model/q4arc_loader.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond, msg)                                                           \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::cerr << "[FAIL] " << msg << " (at " << __FILE__ << ":" << __LINE__  \
                      << ")\n";                                                      \
            return 1;                                                                \
        }                                                                            \
    } while (0)

int test_usm_memory_and_budget(iearc::DeviceContext& ctx) {
    iearc::MemoryTracker tracker(16ULL * 1024 * 1024);  // 16 MiB soft budget
    {
        auto b_shared = iearc::UsmBuffer::allocate(
            ctx, 4096, iearc::AllocKind::Shared, &tracker, "test_shared");
        auto b_device = iearc::UsmBuffer::allocate(
            ctx, 8192, iearc::AllocKind::Device, &tracker, "test_device");
        auto b_host = iearc::UsmBuffer::allocate(
            ctx, 2048, iearc::AllocKind::Host, &tracker, "test_host");

        REQUIRE(b_shared.valid() && b_device.valid() && b_host.valid(), "USM allocations failed");
        REQUIRE((reinterpret_cast<std::uintptr_t>(b_shared.data()) % 64) == 0, "Shared not 64B aligned");
        REQUIRE((reinterpret_cast<std::uintptr_t>(b_device.data()) % 64) == 0, "Device not 64B aligned");
        REQUIRE((reinterpret_cast<std::uintptr_t>(b_host.data()) % 64) == 0, "Host not 64B aligned");

        const auto snap = tracker.snapshot();
        REQUIRE(snap.shared_bytes == 4096, "Shared byte tracking mismatch");
        REQUIRE(snap.device_bytes == 8192, "Device byte tracking mismatch");
        REQUIRE(snap.host_bytes == 2048, "Host byte tracking mismatch");
        REQUIRE(snap.total_allocated_bytes() == 14336, "Total tracked bytes mismatch");
        REQUIRE(snap.peak_total_bytes == 14336, "Peak tracked bytes mismatch");
    }

    const auto after = tracker.snapshot();
    REQUIRE(after.total_allocated_bytes() == 0, "USM memory leak detected in MemoryTracker");
    std::cout << "[PASS] test_usm_memory_and_budget\n";
    return 0;
}

int verify_q4_gpu_dequant(
    iearc::DeviceContext& ctx,
    const iearc::Q4ArcFile& file,
    const std::string& q4_name,
    const std::string& ref_name,
    iearc::DType expected_dtype) {
    iearc::MemoryTracker tracker;

    const auto& mmap_q4 = file.mmap_tensor(q4_name);
    const auto& mmap_ref = file.mmap_tensor(ref_name);

    REQUIRE(mmap_q4.dtype == expected_dtype, "Unexpected Q4 dtype for " + q4_name);
    REQUIRE(mmap_ref.dtype == iearc::DType::F32, "Reference tensor must be F32");
    REQUIRE(mmap_q4.numel() == mmap_ref.numel(), "Element count mismatch between Q4 and ref");
    REQUIRE((reinterpret_cast<std::uintptr_t>(mmap_q4.data) % 64) == 0, "mmap Q4 not 64B aligned");

    // 1. CPU reference dequantization check
    std::vector<float> cpu_deq;
    iearc::dequantize_q4_arc_cpu(mmap_q4, cpu_deq);

    const float* ref_ptr = mmap_ref.ptr<float>();
    float cpu_max_err = 0.0f;
    for (std::size_t i = 0; i < cpu_deq.size(); ++i) {
        cpu_max_err = std::max(cpu_max_err, std::fabs(cpu_deq[i] - ref_ptr[i]));
    }
    REQUIRE(cpu_max_err == 0.0f, "CPU dequantization mismatch vs Python packer ref");

    // 2. Materialize into USM Shared and run SIMD16 SYCL dequantization kernel on Intel Arc GPU
    iearc::TensorView usm_q4{};
    auto q4_buf = file.materialize_tensor(q4_name, ctx, usm_q4, iearc::AllocKind::Shared, &tracker);
    REQUIRE(q4_buf.valid(), "Failed to materialize Q4 tensor to USM Shared");

    const std::size_t n = static_cast<std::size_t>(usm_q4.numel());
    const std::uint32_t gs = iearc::dtype_group_size(usm_q4.dtype);
    auto out_buf = iearc::UsmBuffer::allocate(
        ctx, n * sizeof(float), iearc::AllocKind::Shared, &tracker, "gpu_deq_out");

    const std::uint8_t* qs = usm_q4.q4_qs();
    const sycl::half* scales = usm_q4.q4_scales();
    float* gpu_out = out_buf.as<float>();

    // Each work-item handles 2 weights (lane j and j+16 in a 32-weight sub-block) -> 16 items per sub-block
    const std::size_t n_sub32 = n / 32;
    const std::size_t total_items = n_sub32 * 16;
    const std::size_t wg_size = 64;  // 4 SIMD16 sub-groups per work-group

    ctx.queue().submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_items), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t gid = item.get_global_linear_id();
                const std::size_t sb = gid >> 4;     // / 16
                const std::size_t lane = gid & 15;   // % 16
                const std::size_t grp = (sb * 32) / gs;

                const float sc = static_cast<float>(scales[grp]);
                const std::uint8_t packed = qs[sb * 16 + lane];
                const int q_lo = static_cast<int>(packed & 0x0Fu) - 8;
                const int q_hi = static_cast<int>((packed >> 4) & 0x0Fu) - 8;

                gpu_out[sb * 32 + lane] = static_cast<float>(q_lo) * sc;
                gpu_out[sb * 32 + lane + 16] = static_cast<float>(q_hi) * sc;
            });
    }).wait_and_throw();

    float gpu_max_err = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        gpu_max_err = std::max(gpu_max_err, std::fabs(gpu_out[i] - ref_ptr[i]));
    }
    REQUIRE(gpu_max_err == 0.0f, "GPU SYCL dequantization mismatch vs CPU/packer ref");

    std::cout << "[PASS] verify_q4_gpu_dequant (" << q4_name << ", "
              << iearc::dtype_name(expected_dtype) << ", numel=" << n
              << ", max_err=" << gpu_max_err << ")\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: test_q4arc_roundtrip <fixture.q4arc>\n";
        return 2;
    }

    try {
        iearc::DeviceContext ctx(/*enable_profiling=*/true, /*prefer_level_zero=*/true);

        if (test_usm_memory_and_budget(ctx) != 0) {
            return 1;
        }

        const std::string fixture_path = argv[1];
        auto file = iearc::Q4ArcFile::open(fixture_path);

        REQUIRE(file.is_open(), "Q4ArcFile failed to open");
        REQUIRE(file.header().version == iearc::kQ4ArcVersion, "Header version mismatch");
        REQUIRE(file.header().alignment == 64, "Header alignment mismatch");
        REQUIRE(file.tensor_count() == 6, "Expected 6 tensors in synthetic fixture");
        REQUIRE(file.metadata_json().find("qwen35_fixture") != std::string::npos,
                "Metadata JSON missing expected architecture");

        // Verify F32 & F16 tensors
        const auto& norm = file.mmap_tensor("test.norm.weight");
        REQUIRE(norm.dtype == iearc::DType::F32 && norm.ndim == 1 && norm.shape[0] == 64,
                "F32 norm tensor metadata mismatch");
        REQUIRE(std::fabs(norm.ptr<float>()[10] - 1.10f) < 1e-6f, "F32 norm tensor value mismatch");

        const auto& fp16 = file.mmap_tensor("test.fp16.weight");
        REQUIRE(fp16.dtype == iearc::DType::F16 && fp16.ndim == 2 &&
                    fp16.shape[0] == 32 && fp16.shape[1] == 64,
                "F16 tensor metadata mismatch");

        // Verify Q4_ARC_G32 and Q4_ARC_G128 bit-exact round-trip (Python packer -> mmap -> USM -> Arc GPU)
        if (verify_q4_gpu_dequant(ctx, file, "test.q4_g32.weight", "test.q4_g32.ref_f32",
                                  iearc::DType::Q4_ARC_G32) != 0) {
            return 1;
        }
        if (verify_q4_gpu_dequant(ctx, file, "test.q4_g128.weight", "test.q4_g128.ref_f32",
                                  iearc::DType::Q4_ARC_G128) != 0) {
            return 1;
        }

        std::cout << "ALL PHASE-2 ROUNDTRIP TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 3;
    }
}
