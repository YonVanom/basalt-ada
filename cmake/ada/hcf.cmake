# cmake/ada/hcf.cmake - Ada performance workstreams on the hyper-connection read: WS-HCF (docs/ada-port/WORKSTREAMS-perf.md)
# and WS-HCS (docs/ada-port/WORKSTREAMS-perf2.md). Included in sm_89 builds only.
#
# WS-HCS: the short read (src/models/qwen4exp/kernels/hc_fp8_mix.cu, Route::Short: no finish_small_down kernel) against
# the four-kernel encoded route, bit for bit (every mode, width, in-place mode, graph replay, beside a kernel holding
# most SMs); --bench times both, alternated. hc_fp8_mix_ref_parity and hc_fp8_mix_parity (cmake/ada/fp8.cmake) cover the
# dispatch, now the short read.
if(TARGET model_qwen4exp_hc_fp8_mix)
  add_executable(hc_fp8_mix_short_parity tests/kernels/ada/hc_fp8_mix_short_parity.cu)
  set_target_properties(hc_fp8_mix_short_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(hc_fp8_mix_short_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(hc_fp8_mix_short_parity PRIVATE model_qwen4exp_hc_fp8_mix $<LINK_ONLY:kernels> ${_gpu_runtime_target})
  basalt_gpu_test(NAME hc_fp8_mix_short_parity COMMAND hc_fp8_mix_short_parity)
  set_tests_properties(hc_fp8_mix_short_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  set_property(TEST hc_fp8_mix_short_parity APPEND PROPERTY LABELS ada)
endif()
