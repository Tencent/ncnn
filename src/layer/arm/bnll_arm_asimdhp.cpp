// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

#include "bnll_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

namespace ncnn {

#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
int bnll_fp16s_asimdhp(Mat& bottom_top_blob, const Option& opt)
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    const int nT = std::min(opt.num_threads, std::max(1, (int)((size_t)size * channels / 2048)));
    int sizen = size;
    int nn_size = 1;
    if (channels < nT)
    {
        sizen = (int)alignSize((size + nT - 1) / nT, 16);
        nn_size = (size + sizen - 1) / sizen;
    }

    #pragma omp parallel for num_threads(nT)
    for (int ii = 0; ii < channels * nn_size; ii++)
    {
        int q = ii;
        int offset = 0;
        if (nn_size > 1)
        {
            q = ii / nn_size;
            offset = ii % nn_size * sizen;
        }
        int size1 = std::min(size - offset, sizen);

        __fp16* ptr = bottom_top_blob.channel(q);
        ptr += offset;

        int i = 0;
        float32x4_t _zero = vdupq_n_f32(0.f);
        float32x4_t _one = vdupq_n_f32(1.f);
        for (; i + 7 < size1; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
            float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
            float32x4_t _y0 = log_ps(vaddq_f32(_one, exp_ps(vnegq_f32(vabsq_f32(_p0)))));
            float32x4_t _y1 = log_ps(vaddq_f32(_one, exp_ps(vnegq_f32(vabsq_f32(_p1)))));
            _p0 = vaddq_f32(_y0, vmaxq_f32(_p0, _zero));
            _p1 = vaddq_f32(_y1, vmaxq_f32(_p1, _zero));
            vst1q_f16(ptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
            ptr += 8;
        }
        for (; i + 3 < size1; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            float32x4_t _y = log_ps(vaddq_f32(_one, exp_ps(vnegq_f32(vabsq_f32(_p)))));
            _p = vaddq_f32(_y, vmaxq_f32(_p, _zero));
            vst1_f16(ptr, vcvt_f16_f32(_p));
            ptr += 4;
        }
        for (; i < size1; i++)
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

    return 0;
}
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

} // namespace ncnn
