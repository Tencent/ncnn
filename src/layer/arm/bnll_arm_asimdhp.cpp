// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

#include "bnll_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "arm_usability.h"
#include "neon_mathfun.h"
#endif // __ARM_NEON

namespace ncnn {

#include "bnll_fp16s.h"

int bnll_fp16s_asimdhp(Mat& bottom_top_blob, const Option& opt)
{
    return bnll_fp16s(bottom_top_blob, opt);
}

} // namespace ncnn
