// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "softplus_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

#if (__ARM_FEATURE_MVE & 2)
#include <arm_mve.h>
#include "mve_mathfun.h"
#endif // (__ARM_FEATURE_MVE & 2)

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
#include "softplus_fp16s.h"
#endif

Softplus_arm::Softplus_arm()
{
#if __ARM_NEON
    support_packing = true;
#if NCNN_ARM82
    support_fp16_storage = cpu_support_arm_asimdhp();
#endif
#endif // __ARM_NEON

#if (__ARM_FEATURE_MVE & 2)
    support_fp16_storage = true;
#endif // (__ARM_FEATURE_MVE & 2)

#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

int Softplus_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2) || NCNN_BF16
    int elembits = bottom_top_blob.elembits();
#endif

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
        return forward_inplace_fp16s(bottom_top_blob, opt);
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blob, opt);
#endif

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float* ptr = bottom_top_blob.channel(q);

#if __ARM_NEON || (__ARM_FEATURE_MVE & 2)
        float32x4_t _zero = vdupq_n_f32(0.f);
#endif // __ARM_NEON || (__ARM_FEATURE_MVE & 2)

        int i = 0;
#if __ARM_NEON
#if __aarch64__
        for (; i + 7 < size; i += 8)
        {
            float32x4_t _p0 = vld1q_f32(ptr);
            float32x4_t _p1 = vld1q_f32(ptr + 4);
            _p0 = logaddexp_ps(_p0, _zero);
            _p1 = logaddexp_ps(_p1, _zero);
            vst1q_f32(ptr, _p0);
            vst1q_f32(ptr + 4, _p1);
            ptr += 8;
        }
#endif // __aarch64__
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vld1q_f32(ptr);
            _p = logaddexp_ps(_p, _zero);
            vst1q_f32(ptr, _p);
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = vld1q_f32(ptr);
            _p = logaddexp_ps(_p, _zero);
            vst1q_p_f32(ptr, _p, _mask);
            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            if (*ptr > 0)
                *ptr = *ptr + logf(1.f + expf(-*ptr));
            else
                *ptr = logf(1.f + expf(*ptr));

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
}

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
int Softplus_arm::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    return softplus_fp16s(bottom_top_blob, opt);
}
#endif // NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)

#if NCNN_BF16
int Softplus_arm::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        unsigned short* ptr = bottom_top_blob.channel(q);

#if __ARM_NEON || (__ARM_FEATURE_MVE & 2)
        float32x4_t _zero = vdupq_n_f32(0.f);
#endif // __ARM_NEON || (__ARM_FEATURE_MVE & 2)

        int i = 0;
#if __ARM_NEON
#if __aarch64__
        for (; i + 7 < size; i += 8)
        {
            uint16x8_t _p = vld1q_u16(ptr);
            float32x4_t _p0 = bfloat2float(vget_low_u16(_p));
            float32x4_t _p1 = bfloat2float(vget_high_u16(_p));
            _p0 = logaddexp_ps(_p0, _zero);
            _p1 = logaddexp_ps(_p1, _zero);
            _p = vcombine_u16(float2bfloat(_p0), float2bfloat(_p1));
            vst1q_u16(ptr, _p);
            ptr += 8;
        }
#endif // __aarch64__
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = bfloat2float(vld1_u16(ptr));
            _p = logaddexp_ps(_p, _zero);
            vst1_u16(ptr, float2bfloat(_p));
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = bfloat2float(vldrhq_u32(ptr));
            _p = logaddexp_ps(_p, _zero);
            vstrhq_p_u32(ptr, float2bfloat(_p), _mask);
            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            float v = bfloat16_to_float32(*ptr);
            if (v > 0)
                v = v + logf(1.f + expf(-v));
            else
                v = logf(1.f + expf(v));
            *ptr = float32_to_bfloat16(v);

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
