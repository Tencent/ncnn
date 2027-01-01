// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "swiglu_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "arm_usability.h"
#include "swiglu_arm_math.h"
#endif // __ARM_NEON

namespace ncnn {

#include "swiglu_fp16s.h"

int swiglu_fp16s_asimdhp(const Mat& gate, const Mat& up, Mat& top_blob, float sigmoid_scale, float up_offset, float activation_limit, const Option& opt)
{
    return swiglu_fp16s(gate, up, top_blob, sigmoid_scale, up_offset, activation_limit, opt);
}

int swiglu_fp16sa_asimdhp(const Mat& gate, const Mat& up, Mat& top_blob, float sigmoid_scale, float up_offset, float activation_limit, const Option& opt)
{
    return swiglu_fp16sa(gate, up, top_blob, sigmoid_scale, up_offset, activation_limit, opt);
}

} // namespace ncnn
