# cmake/ada/i8.cmake - Ada port workstream WS-I8: its tests and Ada-only build rules (docs/ada-port/WORKSTREAMS.md).
# Included from CMakeLists.txt in sm_89 builds only.

if(BUILD_TESTING)
  # the int8 head of a window over 8 columns (the Ada GEMM) against each column alone (the GEMV) and the CPU reference;
  # dense_w8a8.cu is compiled in, so the test needs only the int8 product library
  add_executable(w8a8_head_window_test tests/kernels/ada/w8a8_head_window_test.cpp
                 src/models/qwen4exp/kernels/dense_w8a8.cu)
  target_include_directories(w8a8_head_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(w8a8_head_window_test PRIVATE prefill_i8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME w8a8_head_window_test COMMAND w8a8_head_window_test)
  set_tests_properties(w8a8_head_window_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST w8a8_head_window_test APPEND PROPERTY LABELS ada)
  # the int8 GEMM's throughput at the qwen4exp prompt-chunk shapes (a microbenchmark, not a test)
  add_executable(i8_gemm_ada_bench tests/kernels/ada/i8_gemm_ada_bench.cpp)
  target_link_libraries(i8_gemm_ada_bench PRIVATE prefill_i8 ${_gpu_runtime_target})
endif()
