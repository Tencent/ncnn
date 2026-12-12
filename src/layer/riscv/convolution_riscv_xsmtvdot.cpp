// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "mat.h"
#include "riscv_usability.h"

namespace ncnn {

#if NCNN_INT8 && NCNN_XSMTVDOT
#include "convolution_im2col_gemm_int8_xsmtvdot.h"

void convolution_im2col_pack_A_tile_int8_xsmtvdot(const Mat& kernel, Mat& AT, int i, int max_ii, int k, int max_kk, int inch, int maxk)
{
    convolution_im2col_pack_A_tile_int8(kernel, AT, i, max_ii, k, max_kk, inch, maxk);
}

void convolution_im2col_input_tile_int8_xsmtvdot(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h)
{
    convolution_im2col_input_tile_int8(bottom_blob, B, j, max_jj, k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);
}

void convolution_gemm_transB_packed_tile_int8_xsmtvdot(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end)
{
    convolution_gemm_transB_packed_tile_int8(AT_tile, BT_tile, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end);
}
#endif // NCNN_INT8 && NCNN_XSMTVDOT

} // namespace ncnn
