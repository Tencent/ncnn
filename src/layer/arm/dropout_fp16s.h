// Copyright 2026 Tencent
// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int dropout_fp16s_asimdhp(Mat& bottom_top_blob, float scale, const Option& opt);
#endif

static int dropout_fp16s(Mat& bottom_top_blob, float scale, const Option& opt)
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
        const __fp16 s = scale;

        int i = 0;
#if __ARM_NEON
        float16x8_t _scale = vdupq_n_f16(s);
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            _p = vmulq_f16(_p, _scale);
            vst1q_f16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float16x4_t _p = vld1_f16(ptr);
            _p = vmul_f16(_p, vget_low_f16(_scale));
            vst1_f16(ptr, _p);
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr);
            _p = vmulq_n_f16(_p, s);
            vst1q_p_f16(ptr, _p, _mask);
            ptr += 8;
        }
#else
        for (; i < size; i++)
        {
            *ptr = *ptr * s;
            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
#else
    return dropout_fp16s_asimdhp(bottom_top_blob, scale, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
}
