// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "test_gemm_2.h"

int main()
{
    SRAND(7767517);

    // the flag applies to constant operands; dynamic operands retain every matrix size
    return 0
           || test_gemm_0(1, 1, 1)
           || test_gemm_0(2, 2, 2, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_gemm_0(3, 3, 3, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_gemm_0(4, 4, 4)
           || test_gemm_0(5, 5, 5, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_gemm_0(6, 6, 6, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_gemm_0(7, 7, 7, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_gemm_0(8, 8, 8, TEST_LAYER_DISABLE_GPU_TESTING)
           // constant A / B whose cooperative matrix packing has the same shape as the weight
           || test_gemm_bias(1, 256, 8, RandomMat(256), 1.f, 1.f, 0, 0, 0, 0, 1, 1)
           || test_gemm_bias(4, 1024, 16, RandomMat(1024), 1.f, 1.f, 0, 0, 0, 0, 1, 0)
           || test_gemm_bias(1024, 4, 16, RandomMat(1024), 1.f, 1.f, 1, 0, 0, 1, 0, 0);
}
