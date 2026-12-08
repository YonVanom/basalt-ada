# cmake/ada/attn.cmake - Ada performance workstream WS-ATTN (docs/ada-port/WORKSTREAMS-perf.md). Included in sm_89 builds only.

if(BUILD_TESTING AND BASALT_MODEL_QWEN4EXP)
  # not a test: one QSA layer's prompt attention and selection over one prompt chunk at contexts of 32k .. 1M cells
  add_executable(qsa_attn_bench tests/kernels/ada/qsa_attn_bench.cpp)
  target_include_directories(qsa_attn_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_attn_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})

  # the union attention with the Ada split-D kernel: bitwise the kernels as ported, FP64 bound, call independence
  add_executable(qsa_union_ada_parity tests/kernels/ada/qsa_union_ada_parity.cpp)
  target_include_directories(qsa_union_ada_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_union_ada_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_union_ada_parity COMMAND qsa_union_ada_parity)
  set_tests_properties(qsa_union_ada_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST qsa_union_ada_parity APPEND PROPERTY LABELS ada)
  basalt_gpu_test(NAME qsa_union_ada_parity_allsplit COMMAND qsa_union_ada_parity allsplit)
  set_tests_properties(qsa_union_ada_parity_allsplit PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST qsa_union_ada_parity_allsplit APPEND PROPERTY LABELS ada)
endif()
