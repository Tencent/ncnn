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
#include "convolution1d_im2col_gemm_bf16s.h"

void convolution1d_im2col_gemm_transform_kernel_bf16s_bf16(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, int nT, const Option& opt)
{
    convolution1d_im2col_gemm_transform_kernel_bf16s(kernel, AT, inch, outch, kernel_w, nT, opt);
}

int convolution1d_im2col_gemm_bf16s_bf16(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, const Mat& bias, int kernel_w, int dilation_w, int stride_w, int nT, const Option& opt)
{
    return convolution1d_im2col_gemm_bf16s(bottom_blob, top_blob, AT, bias, kernel_w, dilation_w, stride_w, nT, opt);
}
#endif // NCNN_BF16

} // namespace ncnn
