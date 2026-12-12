// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "layer.h"
#include "riscv_activation.h"
#include "riscv_usability.h"

namespace ncnn {

#if NCNN_BF16 && __riscv_zvfbfmin
#include "innerproduct_bf16s.h"

void innerproduct_bf16s_zvfbfmin(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int num_input, int activation_type, const Mat& activation_params, const Option& opt)
{
    innerproduct_bf16s(bottom_blob, top_blob, weight_data_tm, bias_data, num_input, activation_type, activation_params, opt);
}

void innerproduct_transform_kernel_bf16s_zvfbfmin(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, const Option& opt)
{
    innerproduct_transform_kernel_bf16s(weight_data, weight_data_tm, num_input, num_output, opt);
}
#endif // NCNN_BF16 && __riscv_zvfbfmin

} // namespace ncnn
