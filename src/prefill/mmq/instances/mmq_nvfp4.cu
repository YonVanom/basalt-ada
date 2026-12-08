// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for NVFP4 (Basalt's tile loader, llama.cpp's per-16-scale dot); the
// pattern of llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/template-instances.
// Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#include "../mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_NVFP4);

#if BASALT_CUDA_CC == 89
// Ada port (WS-MOE): the NVFP4 products whose activation rows come through a row table (mmq.cuh)
bool mul_mat_q_nvfp4_rows_fit(const mmq_args & args) {
    return mul_mat_q_ada_J<GGML_TYPE_NVFP4>(args) != 0;
}

void mul_mat_q_nvfp4_rows(ggml_backend_cuda_context & ctx, const mmq_args & args, const int32_t * y_rows, int64_t ncols_y,
                          cudaStream_t stream) {
    const int J = mul_mat_q_ada_J<GGML_TYPE_NVFP4>(args);
    if (J == 0 || !mmq_ada_on()) {
        GGML_ABORT("mul_mat_q_nvfp4_rows: these arguments need mul_mat_q_ada (J=%d, on=%d)", J, (int) mmq_ada_on());
    }
    mul_mat_q_ada_switch_J<GGML_TYPE_NVFP4>(ctx, args, J, y_rows, ncols_y, stream);
}
#endif
