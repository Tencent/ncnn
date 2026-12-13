// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "mat.h"
#include "riscv_usability.h"

namespace ncnn {

#if NCNN_INT8 && __riscv_xsmtvdotii
#include "convolution_im2col_gemm_int8_xsmtvdot.h"

void conv3x3s1_gemm_transB_packed_tile_int8_xsmtvdotii(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end)
{
    conv3x3s1_gemm_transB_packed_tile_int8(AT_tile, BT_tile, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end);
}
#endif // NCNN_INT8 && __riscv_xsmtvdotii

} // namespace ncnn
