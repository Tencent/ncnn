// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

#include "bnll_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

namespace ncnn {

#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
void bnll_fp16s_asimdhp(__fp16* ptr, int size)
{
    int i = 0;
    for (; i + 7 < size; i += 8)
    {
        float16x8_t _p = vld1q_f16(ptr);
        float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
        float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
        _p0 = bnll_ps(_p0);
        _p1 = bnll_ps(_p1);
        vst1q_f16(ptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
        ptr += 8;
    }
    for (; i + 3 < size; i += 4)
    {
        float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
        _p = bnll_ps(_p);
        vst1_f16(ptr, vcvt_f16_f32(_p));
        ptr += 4;
    }
    for (; i < size; i++)
    {
        float v = (float)*ptr;
        if (v > 0)
            v = v + logf(1.f + expf(-v));
        else
            v = logf(1.f + expf(v));
        *ptr = (__fp16)v;
        ptr++;
    }
}
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

} // namespace ncnn
