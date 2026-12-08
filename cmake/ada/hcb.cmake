# cmake/ada/hcb.cmake - Ada performance workstream WS-HCB (docs/ada-port/WORKSTREAMS-perf2.md). Tests only.
#
# hc_window_read_parity: the A3B decode's hyper-connection reads of a window as one hc_fp8_mix_read (fused_gr.cu
# a3b_read_multi, Ada) against the per-token reads (BASALT_HC_WINDOW=token), bit for bit, at the engine's argument
# layouts (verify layer and head reads, the MTP drafter's reads and mixer), and arguments that must take the per-token
# loop; --bench times both per verify window.
if(TARGET model_qwen4exp_kernels)
  add_executable(hc_window_read_parity tests/kernels/ada/hc_window_read_parity.cpp)
  target_include_directories(hc_window_read_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(hc_window_read_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME hc_window_read_parity COMMAND hc_window_read_parity)
  set_tests_properties(hc_window_read_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST hc_window_read_parity APPEND PROPERTY LABELS ada)
endif()
