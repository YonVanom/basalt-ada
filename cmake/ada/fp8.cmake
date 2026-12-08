# cmake/ada/fp8.cmake - Ada port workstream WS-FP8: its tests and Ada-only build rules (docs/ada-port/WORKSTREAMS.md).
# Included from CMakeLists.txt in sm_89 builds only.
#
# The block-scaled FP8 kernels' existing parity tests run on the 4090 against their references (the Ada bodies are in the
# sources they test). hc_fused_parity skips with 77 on Ada: the fused read (TMA, mbarriers) is off there.
foreach(_fp8_test hc_fp8_mix_ref_parity hc_fp8_mix_parity hc8_parity hc_fused_parity fp8_a8_gemm_test prefill_hc_up_mix_test)
  if(TEST ${_fp8_test})
    set_property(TEST ${_fp8_test} APPEND PROPERTY LABELS ada)
  endif()
endforeach()
if(TEST hc_fused_parity)
  set_tests_properties(hc_fused_parity PROPERTIES SKIP_RETURN_CODE 77)
endif()
