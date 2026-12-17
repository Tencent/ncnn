// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "arm_usability.h"
#endif // __ARM_NEON

#include "cpu.h"

namespace ncnn {

#include "scale_fp16s.h"

int scale_fp16s_asimdhp(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
    return scale_fp16s(bottom_top_blob, scale_blob, bias_term, bias_data, opt);
}

int scale_fp16sa_asimdhp(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
    return scale_fp16sa(bottom_top_blob, scale_blob, bias_term, bias_data, opt);
}

} // namespace ncnn
