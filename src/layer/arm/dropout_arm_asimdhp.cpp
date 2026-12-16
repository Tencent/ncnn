// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "dropout_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "arm_usability.h"
#endif // __ARM_NEON

#include "cpu.h"

namespace ncnn {

#include "dropout_fp16s.h"

int dropout_fp16s_asimdhp(Mat& bottom_top_blob, float scale, const Option& opt)
{
    return dropout_fp16s(bottom_top_blob, scale, opt);
}

int dropout_fp16sa_asimdhp(Mat& bottom_top_blob, float scale, const Option& opt)
{
    return dropout_fp16sa(bottom_top_blob, scale, opt);
}

} // namespace ncnn
