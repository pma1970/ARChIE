# SyclToolchain.cmake
# Configurazione portabile dei flag SYCL per Intel oneAPI DPC++/C++ (icx / icpx)
# su Windows (driver MSVC-like o Clang-like) e Linux.

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    message(FATAL_ERROR
        "InferenceEngineARC richiede il compilatore Intel oneAPI DPC++/C++ (icx / icpx).\n"
        "Rilevato: CMAKE_CXX_COMPILER_ID='${CMAKE_CXX_COMPILER_ID}' (${CMAKE_CXX_COMPILER}).\n"
        "Su Windows, attiva l'ambiente oneAPI prima di configurare:\n"
        "  call \"C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat\"\n"
        "  cmake --preset windows-sycl-release")
endif()

add_library(iearc_sycl_flags INTERFACE)

# Abilitazione SYCL (compilazione e link)
target_compile_options(iearc_sycl_flags INTERFACE -fsycl)
target_link_options(iearc_sycl_flags INTERFACE -fsycl)

# Warning e flag ottimizzazione adattati al frontend icx (MSVC-like) vs icpx (GNU-like)
if(CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    target_compile_options(iearc_sycl_flags INTERFACE
        /W4
        /EHsc
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:RelWithDebInfo>:/O2>
    )
    target_compile_definitions(iearc_sycl_flags INTERFACE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
    )
else()
    target_compile_options(iearc_sycl_flags INTERFACE
        -Wall
        -Wextra
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O2>
    )
endif()

# Compilazione Ahead-of-Time (AOT) opzionale per Intel Arc B390 (intel_gpu_ptl_h)
if(IEARC_ENABLE_AOT)
    message(STATUS "SYCL AOT compilation abilitata per target: ${IEARC_AOT_TARGET}")
    target_compile_options(iearc_sycl_flags INTERFACE -fsycl-targets=spir64_gen)
    target_link_options(iearc_sycl_flags INTERFACE
        -fsycl-targets=spir64_gen
        "-Xsycl-target-backend=spir64_gen" "-device ${IEARC_AOT_TARGET}"
    )
endif()
