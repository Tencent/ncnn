// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "layer.h"
#include "riscv_activation.h"
#include "riscv_usability.h"

namespace ncnn {

#if NCNN_BF16 && __riscv_zvfbfwma
#include "innerproduct_bf16s.h"

void innerproduct_bf16s_zvfbfwma(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int num_input, int activation_type, const Mat& activation_params, const Option& opt)
{
    innerproduct_bf16s(bottom_blob, top_blob, weight_data_tm, bias_data, num_input, activation_type, activation_params, opt);
}
#endif // NCNN_BF16 && __riscv_zvfbfwma

} // namespace ncnn
