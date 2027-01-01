// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "mat.h"

#include "arm_usability.h"

#if __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif // __ARM_FEATURE_SVE

namespace ncnn {

#if NCNN_BF16
#include "convolution_im2col_gemm_bf16s.h"

void convolution_im2col_gemm_transform_kernel_bf16s_bf16(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, int kernel_h, const Option& opt)
{
    convolution_im2col_gemm_transform_kernel_bf16s(kernel, AT, inch, outch, kernel_w, kernel_h, opt);
}

int convolution_im2col_gemm_bf16s_bf16(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, const Mat& bias, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int nT, const Option& opt)
{
    return convolution_im2col_gemm_bf16s(bottom_blob, top_blob, AT, bias, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, nT, opt);
}

namespace Convolution_arm_bf16_utility {
void convolution_im2col_pack_A_tile_bf16(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk)
{
    ncnn::convolution_im2col_pack_A_tile_bf16(A, AT, i, max_ii, k, max_kk);
}

void convolution_gemm_transB_packed_tile_bf16s(const Mat& AT_tile, const Mat& BT_tile, const Mat& CT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end, int use_a53_a55_optimized_kernel)
{
    ncnn::convolution_gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, use_a53_a55_optimized_kernel);
}
} // namespace Convolution_arm_bf16_utility
#endif // NCNN_BF16

} // namespace ncnn
