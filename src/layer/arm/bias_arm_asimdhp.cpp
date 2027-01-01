// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "bias_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "arm_usability.h"
#endif // __ARM_NEON

#include "cpu.h"

namespace ncnn {

#include "bias_fp16s.h"

int bias_fp16s_asimdhp(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
    return bias_fp16s(bottom_top_blob, bias_data, opt);
}

int bias_fp16sa_asimdhp(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
    return bias_fp16sa(bottom_top_blob, bias_data, opt);
}

} // namespace ncnn
