cmake_minimum_required(VERSION 3.24)
project(InferenceEngineARC
    VERSION 0.1.0
    DESCRIPTION "Minimal high-performance C++/SYCL LLM inference engine for Intel Arc GPUs (Qwen 3.5 / Qwen 4)"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(IEARC_ENABLE_AOT "Compile SYCL kernels Ahead-of-Time for the target Intel Arc GPU" OFF)
set(IEARC_AOT_TARGET "ptl-h" CACHE STRING "Target device architecture for SYCL AOT compilation (ocloc device name)")
option(IEARC_BUILD_TESTS "Build unit tests and device verification binaries" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(SyclToolchain)

# ---------------------------------------------------------------------------
# core/: DeviceContext, USM zero-copy allocator, memory budget, tensors
# ---------------------------------------------------------------------------
add_library(iearc_core STATIC
    core/device_context.cpp
    core/memory.cpp
)
target_include_directories(iearc_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iearc_core PUBLIC iearc_sycl_flags)

# ---------------------------------------------------------------------------
# kernels/: Custom Intel Arc SYCL kernels (SIMD16 Q4 GEMV, XMX/DPAS GEMM, GQA, DeltaNet)
# ---------------------------------------------------------------------------
add_library(iearc_kernels STATIC
    kernels/ops_sycl.cpp
    kernels/gemv_q4_sycl.cpp
    kernels/gemm_q4_sycl.cpp
    kernels/attention_sycl.cpp
    kernels/mla_sycl.cpp
    kernels/deltanet_sycl.cpp
    kernels/moe_q4_sycl.cpp
    kernels/mamba2_sycl.cpp
    kernels/qwen4_sycl.cpp
)
target_include_directories(iearc_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iearc_kernels PUBLIC iearc_core)

# ---------------------------------------------------------------------------
# runtime/: Hybrid KV/SSM state, Prefix State Cache, Sampler, Speculative Drafter
# ---------------------------------------------------------------------------
add_library(iearc_runtime STATIC
    runtime/kv_state.cpp
    runtime/sampler.cpp
    runtime/speculative.cpp
)
target_include_directories(iearc_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iearc_runtime PUBLIC iearc_core)

# ---------------------------------------------------------------------------
# model/: .q4arc loader, GPT-2 BPE tokenizer, Qwen 3.5 / Qwen 4 model graphs
# ---------------------------------------------------------------------------
add_library(iearc_model STATIC
    model/q4arc_loader.cpp
    model/ple_sidecar.cpp
    model/tokenizer.cpp
    model/qwen35_model.cpp
    model/gemma4_mtp.cpp
    model/qwen4_mtp.cpp
)
target_include_directories(iearc_model PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iearc_model PUBLIC iearc_core iearc_kernels iearc_runtime)
if(WIN32)
    target_compile_options(iearc_model PRIVATE /arch:AVX2)
endif()

# ---------------------------------------------------------------------------
# vision/: Qwen4 / Qwen3-VL Vision Encoder (zero-VRAM mmap mmproj-F16 + SYCL ViT)
# ---------------------------------------------------------------------------
add_library(iearc_vision STATIC
    vision/vision_kernels.cpp
    vision/qwen_vision.cpp
)
target_include_directories(iearc_vision PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iearc_vision PUBLIC iearc_core iearc_kernels)
if(WIN32)
    target_link_libraries(iearc_vision PUBLIC windowscodecs ole32)
endif()

# ---------------------------------------------------------------------------
# server/: Local OpenAI-compatible HTTP/SSE server (OpenCode & Pi Coding Agent)
# ---------------------------------------------------------------------------
add_library(iearc_server_lib STATIC
    server/stream_parser.cpp
    server/chat_template.cpp
    server/tui_dashboard.cpp
    server/http_server.cpp
)
target_include_directories(iearc_server_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(iearc_server_lib PUBLIC iearc_model iearc_vision)
if(WIN32)
    target_link_libraries(iearc_server_lib PUBLIC ws2_32)
endif()

# ---------------------------------------------------------------------------
# cli/: Device diagnostics + Inference CLI + OpenAI HTTP/SSE Server
# ---------------------------------------------------------------------------
add_executable(sycl_device_check
    cli/sycl_device_check.cpp
)
target_link_libraries(sycl_device_check PRIVATE iearc_sycl_flags)

add_executable(iearc_cli
    cli/iearc_cli.cpp
)
target_link_libraries(iearc_cli PRIVATE iearc_model iearc_vision)

add_executable(iearc_server
    cli/iearc_server.cpp
)
target_link_libraries(iearc_server PRIVATE iearc_server_lib)

# ---------------------------------------------------------------------------
# tests/: CTest unit tests
# ---------------------------------------------------------------------------
if(IEARC_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    add_test(NAME sycl_device_check COMMAND sycl_device_check)

    set(Q4ARC_FIXTURE_PATH "${CMAKE_CURRENT_BINARY_DIR}/test_fixture.q4arc")
    add_custom_command(
        OUTPUT "${Q4ARC_FIXTURE_PATH}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/packer/gguf_to_q4arc.py"
                --generate-test-fixture
                --output "${Q4ARC_FIXTURE_PATH}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/packer/gguf_to_q4arc.py"
        COMMENT "Generating synthetic .q4arc test fixture"
        VERBATIM
    )
    add_custom_target(generate_q4arc_fixture ALL DEPENDS "${Q4ARC_FIXTURE_PATH}")

    add_executable(test_q4arc_roundtrip
        tests/test_q4arc_roundtrip.cpp
    )
    target_link_libraries(test_q4arc_roundtrip PRIVATE iearc_model)
    add_dependencies(test_q4arc_roundtrip generate_q4arc_fixture)
    add_test(NAME test_q4arc_roundtrip COMMAND test_q4arc_roundtrip "${Q4ARC_FIXTURE_PATH}")

    add_executable(test_tokenizer_sampler
        tests/test_tokenizer_sampler.cpp
    )
    target_link_libraries(test_tokenizer_sampler PRIVATE iearc_model)
    add_test(NAME test_tokenizer_sampler COMMAND test_tokenizer_sampler)

    add_executable(test_kernels_3a
        tests/test_kernels_3a.cpp
    )
    target_link_libraries(test_kernels_3a PRIVATE iearc_kernels)
    add_test(NAME test_kernels_3a COMMAND test_kernels_3a)

    add_executable(test_kernels_3b
        tests/test_kernels_3b.cpp
    )
    target_link_libraries(test_kernels_3b PRIVATE iearc_kernels)
    add_test(NAME test_kernels_3b COMMAND test_kernels_3b)

    add_executable(test_stream_parser
        tests/test_stream_parser.cpp
    )
    target_link_libraries(test_stream_parser PRIVATE iearc_server_lib)
    add_test(NAME test_stream_parser COMMAND test_stream_parser)

    add_executable(test_speculative
        tests/test_speculative.cpp
    )
    target_link_libraries(test_speculative PRIVATE iearc_model)
    add_test(NAME test_speculative COMMAND test_speculative)

    add_executable(test_moe
        tests/test_moe.cpp
    )
    target_link_libraries(test_moe PRIVATE iearc_kernels)
    add_test(NAME test_moe COMMAND test_moe)

    add_executable(test_qwen4_kernels
        tests/test_qwen4_kernels.cpp
    )
    target_link_libraries(test_qwen4_kernels PRIVATE iearc_model)
    add_test(NAME test_qwen4_kernels COMMAND test_qwen4_kernels)

    add_executable(test_vision
        tests/test_vision.cpp
    )
    target_link_libraries(test_vision PRIVATE iearc_vision)
    add_test(NAME test_vision COMMAND test_vision)

    add_executable(test_gemma4_kernels
        tests/test_gemma4_kernels.cpp
    )
    target_link_libraries(test_gemma4_kernels PRIVATE iearc_model)
    add_test(NAME test_gemma4_kernels COMMAND test_gemma4_kernels)

    add_executable(test_gpt_oss_kernels
        tests/test_gpt_oss_kernels.cpp
    )
    target_link_libraries(test_gpt_oss_kernels PRIVATE iearc_server_lib)
    add_test(NAME test_gpt_oss_kernels COMMAND test_gpt_oss_kernels)

    add_executable(test_glm4_mla_kernels
        tests/test_glm4_mla_kernels.cpp
    )
    target_link_libraries(test_glm4_mla_kernels PRIVATE iearc_server_lib)
    add_test(NAME test_glm4_mla_kernels COMMAND test_glm4_mla_kernels)

    add_executable(test_nemotron_mamba2_kernels
        tests/test_nemotron_mamba2_kernels.cpp
    )
    target_link_libraries(test_nemotron_mamba2_kernels PRIVATE iearc_model)
    add_test(NAME test_nemotron_mamba2_kernels COMMAND test_nemotron_mamba2_kernels)
endif()
