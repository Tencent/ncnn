// Copyright 2026 Tencent
// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int bias_fp16s_asimdhp(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt);
#endif

static int bias_fp16s(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const float* bias = (const float*)bias_data + q * elempack;

        int i = 0;
#if (__ARM_FEATURE_MVE & 2)
        const __fp16 b = bias[0];
        for (; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr);
            _p = vaddq_n_f16(_p, b);
            vst1q_p_f16(ptr, _p, _mask);
            ptr += 8;
        }
#else
        float16x8_t _bias;
        if (elempack == 8 && bottom_top_blob.dims >= 3)
        {
            _bias = vcombine_f16(vcvt_f16_f32(vld1q_f32(bias)), vcvt_f16_f32(vld1q_f32(bias + 4)));
        }
        else if (elempack == 4 && bottom_top_blob.dims >= 3)
        {
            float16x4_t _b = vcvt_f16_f32(vld1q_f32(bias));
            _bias = vcombine_f16(_b, _b);
        }
        else
        {
            _bias = vdupq_n_f16(bias[0]);
        }

        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            _p = vaddq_f16(_p, _bias);
            vst1q_f16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float16x4_t _p = vld1_f16(ptr);
            _p = vadd_f16(_p, vget_low_f16(_bias));
            vst1_f16(ptr, _p);
            ptr += 4;
        }
        for (; i < size; i++)
        {
            *ptr = *ptr + vgetq_lane_f16(_bias, 0);
            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
#else
    return bias_fp16s_asimdhp(bottom_top_blob, bias_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
}
