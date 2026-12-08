# cmake/ada/moe.cmake - Ada performance workstream WS-MOE (docs/ada-port/WORKSTREAMS-perf2.md). Tests only.

# the prompt expert path with the sm_89 MMQ kernel (src/prefill/mmq/mmq_ada.cuh) against llama.cpp's mul_mat_q, bit for
# bit, at qwen4exp's shapes; `moe_mmq_ada_test --bench [tokens...]` times the two (A/B)
add_executable(moe_mmq_ada_test tests/kernels/ada/moe_mmq_ada_test.cpp)
target_link_libraries(moe_mmq_ada_test PRIVATE mmq ${_gpu_runtime_target})
basalt_gpu_test(NAME moe_mmq_ada_test COMMAND moe_mmq_ada_test)
set_tests_properties(moe_mmq_ada_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
set_property(TEST moe_mmq_ada_test APPEND PROPERTY LABELS ada)
