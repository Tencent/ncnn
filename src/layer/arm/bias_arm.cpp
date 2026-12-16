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

namespace ncnn {

#if (__ARM_FEATURE_MVE & 2)
#include "bias_fp16s.h"
#endif // (__ARM_FEATURE_MVE & 2)

Bias_arm::Bias_arm()
{
#if (__ARM_FEATURE_MVE & 2)
    support_fp16_storage = true;
#if NCNN_BF16
    support_bf16_storage = true;
#endif
#endif // (__ARM_FEATURE_MVE & 2)
}

int Bias_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
#if (__ARM_FEATURE_MVE & 2)
    int elembits = bottom_top_blob.elembits();

    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_inplace_fp16sa(bottom_top_blob, opt);
        else
            return forward_inplace_fp16s(bottom_top_blob, opt);
    }

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blob, opt);
#endif
#endif // (__ARM_FEATURE_MVE & 2)

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int size = w * h * d;

    const float* bias_ptr = bias_data;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float* ptr = bottom_top_blob.channel(q);

        float bias = bias_ptr[q];

        int i = 0;
#if __ARM_NEON
        float32x4_t _bias = vdupq_n_f32(bias);
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vld1q_f32(ptr);
            float32x4_t _outp = vaddq_f32(_p, _bias);
            vst1q_f32(ptr, _outp);

            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = vld1q_f32(ptr + i);
            _p = vaddq_n_f32(_p, bias);
            vst1q_p_f32(ptr + i, _p, _mask);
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

#if (__ARM_FEATURE_MVE & 2)
int Bias_arm::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    return bias_fp16s(bottom_top_blob, bias_data, opt);
}

int Bias_arm::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    return bias_fp16sa(bottom_top_blob, bias_data, opt);
}
#endif // (__ARM_FEATURE_MVE & 2)

#if NCNN_BF16 && (__ARM_FEATURE_MVE & 2)
int Bias_arm::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        unsigned short* ptr = bottom_top_blob.channel(q);
        const float bias = bias_data[q];
        for (int i = 0; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = load_bf16(ptr + i);
            _p = vaddq_n_f32(_p, bias);
            store_bf16(ptr + i, _p, _mask);
        }
    }

    return 0;
}
#endif // NCNN_BF16 && (__ARM_FEATURE_MVE & 2)

} // namespace ncnn
