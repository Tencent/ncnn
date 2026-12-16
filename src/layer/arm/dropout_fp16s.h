// Copyright 2026 Tencent
// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int dropout_fp16s_asimdhp(Mat& bottom_top_blob, float scale, const Option& opt);
int dropout_fp16sa_asimdhp(Mat& bottom_top_blob, float scale, const Option& opt);
#endif

static int dropout_fp16s(Mat& bottom_top_blob, float scale, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

        int i = 0;
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
            float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
            _p0 = vmulq_n_f32(_p0, scale);
            _p1 = vmulq_n_f32(_p1, scale);
            vst1q_f16(ptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            _p = vmulq_n_f32(_p, scale);
            vst1_f16(ptr, vcvt_f16_f32(_p));
            ptr += 4;
        }
        for (; i < size; i++)
        {
            *ptr = (__fp16)((float)*ptr * scale);
            ptr++;
        }
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const float s = scale;
        for (int i = 0; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = load_fp16(ptr + i);
            _p = vmulq_n_f32(_p, s);
            store_fp16(ptr + i, _p, _mask);
        }
    }

    return 0;
#else
    return dropout_fp16s_asimdhp(bottom_top_blob, scale, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}

static int dropout_fp16sa(Mat& bottom_top_blob, float scale, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const __fp16 s = scale;

        int i = 0;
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
        for (; i < size; i++)
        {
            *ptr = *ptr * s;
            ptr++;
        }
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const __fp16 s = scale;
        for (int i = 0; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr + i);
            _p = vmulq_n_f16(_p, s);
            vst1q_p_f16(ptr + i, _p, _mask);
        }
    }

    return 0;
#else
    return dropout_fp16sa_asimdhp(bottom_top_blob, scale, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
