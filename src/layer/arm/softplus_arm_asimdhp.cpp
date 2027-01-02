// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "softplus_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "arm_usability.h"
#include "neon_mathfun.h"
#endif // __ARM_NEON

namespace ncnn {

#include "softplus_fp16s.h"

int softplus_fp16s_asimdhp(Mat& bottom_top_blob, const Option& opt)
{
    return softplus_fp16s(bottom_top_blob, opt);
}

} // namespace ncnn
