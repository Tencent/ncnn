// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_gemm_constantB(int M, int N, int K)
{
    ncnn::ParamDict pd;
    pd.set(3, 1); // transB
    pd.set(5, 1); // constantB
    pd.set(6, 1);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, -1);
    pd.set(12, 1);
    pd.set(13, 1); // fp32 output

    std::vector<ncnn::Mat> weights(1, PerfMat(K, N));
    std::vector<ncnn::Mat> inputs(1, PerfMat(K, M));
    perf_layer("Gemm", pd, weights, inputs, 1, "M=%d N=%d K=%d constantB", M, N, K);
}

int main()
{
    // Odd row counts keep the input in pack1 with automatic packing.
    perf_gemm_constantB(17, 1024, 1024);
    perf_gemm_constantB(127, 3584, 1024);
    perf_gemm_constantB(511, 1024, 3584);

    return 0;
}
