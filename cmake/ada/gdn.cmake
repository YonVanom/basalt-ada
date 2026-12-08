# cmake/ada/gdn.cmake - Ada port workstream WS-GDN: its tests and Ada-only build rules (docs/ada-port/WORKSTREAMS.md).
# Included from CMakeLists.txt in sm_89 builds only.

if(BASALT_MODEL_QWEN4EXP)
  # a T-row verify window against T one-row steps (each committed), bitwise: outputs and recurrent state, on every
  # window path an sm_89 build takes
  add_executable(gdn_window_steps_test tests/kernels/ada/gdn_window_steps_test.cpp)
  target_include_directories(gdn_window_steps_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(gdn_window_steps_test PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME gdn_window_steps_test COMMAND gdn_window_steps_test)
  set_tests_properties(gdn_window_steps_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST gdn_window_steps_test APPEND PROPERTY LABELS ada)

  # dec_gdn_parity at the Qwen4-35B-A3B geometry (hidden 2048, 32 value heads)
  add_executable(dec_gdn_parity_a3b tests/models/qwen4exp/kernels/dec_gdn_parity.cpp)
  target_compile_definitions(dec_gdn_parity_a3b PRIVATE DEC_GDN_PARITY_A3B=1)
  target_include_directories(dec_gdn_parity_a3b PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_gdn_parity_a3b PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME dec_gdn_parity_a3b COMMAND dec_gdn_parity_a3b)
  set_tests_properties(dec_gdn_parity_a3b PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  set_property(TEST dec_gdn_parity_a3b APPEND PROPERTY LABELS ada)

  # gdn_chunk_parity at the Qwen4-35B-A3B geometry (32 value heads), FP32 and BF16 activations
  add_executable(gdn_chunk_parity_a3b tests/models/qwen4exp/prefill/gdn_chunk_parity.cu)
  target_compile_definitions(gdn_chunk_parity_a3b PRIVATE GDN_CHUNK_PARITY_A3B=1)
  target_link_libraries(gdn_chunk_parity_a3b PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  target_include_directories(gdn_chunk_parity_a3b PRIVATE ${CMAKE_SOURCE_DIR}/include)
  basalt_gpu_test(NAME gdn_chunk_parity_a3b COMMAND gdn_chunk_parity_a3b)
  set_tests_properties(gdn_chunk_parity_a3b PROPERTIES TIMEOUT 600)
  set_property(TEST gdn_chunk_parity_a3b APPEND PROPERTY LABELS ada)

  # gdn_seg_split_parity's sm_89 reference: the per-stage verify kernels (no clusters) and a CPU reference
  target_link_libraries(gdn_seg_split_parity PRIVATE model_qwen4exp_kernels)
  target_include_directories(gdn_seg_split_parity PRIVATE ${_gpu_include_directories})

  foreach(_t dec_gdn_parity gdn_seg_split_parity gdn_chunk_parity)
    set_property(TEST ${_t} APPEND PROPERTY LABELS ada)
  endforeach()
endif()
