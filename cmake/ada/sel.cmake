# cmake/ada/sel.cmake - Ada performance workstream WS-SEL (docs/ada-port/WORKSTREAMS-perf2.md). Tests only.

if(BUILD_TESTING AND BASALT_MODEL_QWEN4EXP)
  # the prompt selection through group keys: bitwise the scores and ids of the partitioned path, and the reference
  # top-k's ids, at the engine's shapes up to 1M cells
  add_executable(qsa_sel_ada_parity tests/kernels/ada/qsa_sel_ada_parity.cpp)
  target_include_directories(qsa_sel_ada_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(qsa_sel_ada_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME qsa_sel_ada_parity COMMAND qsa_sel_ada_parity)
  set_tests_properties(qsa_sel_ada_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST qsa_sel_ada_parity APPEND PROPERTY LABELS ada)
endif()
