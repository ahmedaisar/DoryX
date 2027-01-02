cmake_minimum_required(VERSION 3.20)

project(DoryX VERSION 0.1.0 LANGUAGES CXX)
option(DORYX_BUILD_TESTS "Build DoryX tests" ON)
option(DORYX_ENABLE_SYCL "Build the Intel SYCL Level Zero backend (requires oneAPI DPC++)" OFF)

add_library(doryx_core
    src/backend.cpp
    src/gguf_reader.cpp
    src/gguf_storage.cpp
    src/gguf_tensor_reader.cpp
    src/gguf_dequantize.cpp
    src/cpu_ops.cpp
    src/dory2_gguf_adapter.cpp
    src/dory2_tensor_inventory.cpp
    src/dory2_execution_plan.cpp)
target_include_directories(doryx_core PUBLIC include)
target_compile_features(doryx_core PUBLIC cxx_std_20)

if(DORYX_ENABLE_SYCL)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        message(FATAL_ERROR "DORYX_ENABLE_SYCL requires the Intel oneAPI DPC++ compiler (IntelLLVM)")
    endif()
    target_sources(doryx_core PRIVATE src/backend_sycl.cpp src/backend_sycl_attention.cpp src/backend_sycl_rope.cpp src/backend_sycl_conv.cpp src/backend_sycl_elementwise.cpp src/backend_sycl_dory2.cpp)
    target_compile_definitions(doryx_core PUBLIC DORYX_ENABLE_SYCL=1)
    target_compile_options(doryx_core PUBLIC -fsycl)
    target_link_options(doryx_core PUBLIC -fsycl)
endif()

add_executable(doryx src/main.cpp)
target_link_libraries(doryx PRIVATE doryx_core)

add_executable(doryx-gguf-inspect tools/gguf_inspect.cpp)
target_link_libraries(doryx-gguf-inspect PRIVATE doryx_core)

if(DORYX_BUILD_TESTS)
    enable_testing()
    add_executable(doryx_tests tests/test_backend.cpp)
    target_link_libraries(doryx_tests PRIVATE doryx_core)
    add_test(NAME doryx_tests COMMAND doryx_tests)

    add_executable(doryx_k_quant_parity_tests tests/test_k_quant_parity.cpp)
    target_link_libraries(doryx_k_quant_parity_tests PRIVATE doryx_core)
    add_test(NAME doryx_k_quant_reference_parity COMMAND doryx_k_quant_parity_tests)

    add_executable(doryx_cpu_ops_tests tests/test_cpu_ops.cpp)
    target_link_libraries(doryx_cpu_ops_tests PRIVATE doryx_core)
    add_test(NAME doryx_cpu_reference_ops COMMAND doryx_cpu_ops_tests)

    add_executable(doryx_execution_plan_tests tests/test_execution_plan.cpp)
    target_link_libraries(doryx_execution_plan_tests PRIVATE doryx_core)
    add_test(NAME doryx_execution_plan COMMAND doryx_execution_plan_tests)
endif()
