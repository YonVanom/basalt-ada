# cmake/ada/fp4.cmake - Ada port workstream WS-FP4: its tests and Ada-only build rules (docs/ada-port/WORKSTREAMS.md).
# Included from CMakeLists.txt in sm_89 builds only.

if(BUILD_TESTING)
  # the software FP32 -> E2M1 rounding the FP4 quantizers use on sm_89 (src/prefill/ada_e2m1_round.cuh), every float
  add_executable(ada_e2m1_round_test tests/kernels/ada/ada_e2m1_round_test.cu)
  target_include_directories(ada_e2m1_round_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ada_e2m1_round_test PRIVATE ${_gpu_runtime_target})
  basalt_gpu_test(NAME ada_e2m1_round_test COMMAND ada_e2m1_round_test)
  set_tests_properties(ada_e2m1_round_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  set_property(TEST ada_e2m1_round_test APPEND PROPERTY LABELS ada)

  # not a test: the qwen4exp expert layer on MMQ and on the Ada FP4 kernels at 1,024 / 2,048 / 4,096-token chunks
  add_executable(fp4_expert_bench tests/kernels/ada/fp4_expert_bench.cpp)
  target_link_libraries(fp4_expert_bench PRIVATE prefill_fp4 mmq ${_gpu_runtime_target})
  # the W4A16 kernels (moe_fp4_ada.cu) against a double reference, and the same bits in batches of 128 and of 16 experts
  basalt_gpu_test(NAME fp4a_expert_test COMMAND fp4_expert_bench --check)
  set_tests_properties(fp4a_expert_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST fp4a_expert_test APPEND PROPERTY LABELS ada)

  if(BASALT_MODEL_QWEN4EXP)
    # every prompt chunk length (1,536 named) takes the MMQ expert route on sm_89 (prefill/layout.hpp FP4_MIN_TOKENS)
    add_executable(fp4_route_test tests/kernels/ada/fp4_route_test.cpp)
    target_include_directories(fp4_route_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
                               ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(fp4_route_test PRIVATE prefill_fp4 ${_gpu_runtime_target})
    basalt_gpu_test(NAME fp4_route_test COMMAND fp4_route_test)
    set_tests_properties(fp4_route_test PROPERTIES TIMEOUT 60)
    set_property(TEST fp4_route_test APPEND PROPERTY LABELS ada)
  endif()
endif()
