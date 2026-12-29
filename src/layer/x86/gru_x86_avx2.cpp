// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <string.h>

#include "cpu.h"
#include "layer.h"
#include "mat.h"
#include "x86_activation.h"
#include "x86_usability.h"

namespace ncnn {

#include "gru_fp32.h"

int gru_fp32_avx2(const Mat& bottom_blob, Mat& top_blob, int reverse, const Mat& weight_xc, const Mat& bias_c, const Mat& weight_hc, Mat& hidden_state, const Option& opt)
{
    return gru_fp32(bottom_blob, top_blob, reverse, weight_xc, bias_c, weight_hc, hidden_state, opt);
}

} // namespace ncnn
