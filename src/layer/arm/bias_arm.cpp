// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "bias_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

#if __ARM_FEATURE_MVE
#include <arm_mve.h>
#endif // __ARM_FEATURE_MVE

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
#include "bias_fp16s.h"
#endif

Bias_arm::Bias_arm()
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

#if __ARM_FEATURE_SVE
    if (cpu_arm_sve_vlenb() != 16)
        support_packing = false;
#endif // __ARM_FEATURE_SVE

#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

int Bias_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
    int elembits = bottom_top_blob.elembits();

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_inplace_fp16sa(bottom_top_blob, opt);
        else
            return forward_inplace_fp16s(bottom_top_blob, opt);
    }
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
        const float bias = bias_data[q * elempack];

        int i = 0;
#if __ARM_NEON
        float32x4_t _bias;
        if (elempack == 4 && bottom_top_blob.dims >= 3)
            _bias = vld1q_f32((const float*)bias_data + q * 4);
        else
            _bias = vdupq_n_f32(bias);

        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vld1q_f32(ptr);
            _p = vaddq_f32(_p, _bias);
            vst1q_f32(ptr, _p);

            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = vld1q_f32(ptr);
            _p = vaddq_n_f32(_p, bias);
            vst1q_p_f32(ptr, _p, _mask);
            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            *ptr = *ptr + bias;

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
}

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
int Bias_arm::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    return bias_fp16s(bottom_top_blob, bias_data, opt);
}

int Bias_arm::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    return bias_fp16sa(bottom_top_blob, bias_data, opt);
}
#endif // NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)

#if NCNN_BF16
int Bias_arm::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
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
        const float bias = bias_data[q * elempack];

        int i = 0;
#if __ARM_NEON
        float32x4_t _bias;
        if (elempack == 4 && bottom_top_blob.dims >= 3)
            _bias = vld1q_f32((const float*)bias_data + q * 4);
        else
            _bias = vdupq_n_f32(bias);

        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = bfloat2float(vld1_u16(ptr));
            _p = vaddq_f32(_p, _bias);
            vst1_u16(ptr, float2bfloat(_p));
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = bfloat2float(vldrhq_u32(ptr));
            _p = vaddq_n_f32(_p, bias);
            vstrhq_p_u32(ptr, float2bfloat(_p), _mask);
            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            *ptr = float32_to_bfloat16(bfloat16_to_float32(*ptr) + bias);
            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
