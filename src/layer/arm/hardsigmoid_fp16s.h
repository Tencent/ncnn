// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int hardsigmoid_fp16s_asimdhp(Mat& bottom_top_blob, float alpha, float beta, float lower, float upper, const Option& opt);
int hardsigmoid_fp16sa_asimdhp(Mat& bottom_top_blob, float alpha, float beta, float lower, float upper, const Option& opt);
#endif

static int hardsigmoid_fp16s(Mat& bottom_top_blob, float alpha, float beta, float lower, float upper, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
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

        float32x4_t _zero = vdupq_n_f32(0.f);
        float32x4_t _one = vdupq_n_f32(1.f);
        float32x4_t _alpha = vdupq_n_f32(alpha);
        float32x4_t _beta = vdupq_n_f32(beta);

        int i = 0;
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
            float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
            _p0 = vfmaq_f32(_beta, _p0, _alpha);
            _p1 = vfmaq_f32(_beta, _p1, _alpha);
            _p0 = vmaxq_f32(_p0, _zero);
            _p1 = vmaxq_f32(_p1, _zero);
            _p0 = vminq_f32(_p0, _one);
            _p1 = vminq_f32(_p1, _one);
            _p = vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1));
            vst1q_f16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            _p = vfmaq_f32(_beta, _p, _alpha);
            _p = vmaxq_f32(_p, _zero);
            _p = vminq_f32(_p, _one);
            vst1_f16(ptr, vcvt_f16_f32(_p));
            ptr += 4;
        }
        for (; i < size; i++)
        {
            float v = (float)*ptr;
            if (v < lower)
                v = 0.f;
            else if (v > upper)
                v = 1.f;
            else
                v = v * alpha + beta;
            *ptr = (__fp16)v;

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
        float32x4_t _zero = vdupq_n_f32(0.f);
        float32x4_t _one = vdupq_n_f32(1.f);
        float32x4_t _alpha = vdupq_n_f32(alpha);
        const float b = beta;
        for (int i = 0; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = load_fp16(ptr + i);
            _p = vfmasq_n_f32(_p, _alpha, b);
            _p = vmaxnmq_f32(_p, _zero);
            _p = vminnmq_f32(_p, _one);
            store_fp16(ptr + i, _p, _mask);
        }
    }

    return 0;
#else
    return hardsigmoid_fp16s_asimdhp(bottom_top_blob, alpha, beta, lower, upper, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}

static int hardsigmoid_fp16sa(Mat& bottom_top_blob, float alpha, float beta, float lower, float upper, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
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

        __fp16 alpha_fp16 = (__fp16)alpha;
        __fp16 beta_fp16 = (__fp16)beta;

        float16x8_t _zero = vdupq_n_f16((__fp16)0.f);
        float16x8_t _one = vdupq_n_f16((__fp16)1.f);
        float16x8_t _alpha = vdupq_n_f16(alpha_fp16);
        float16x8_t _beta = vdupq_n_f16(beta_fp16);

        int i = 0;
        for (; i + 31 < size; i += 32)
        {
#if NCNN_GNU_INLINE_ASM
            asm volatile(
                "prfm   pldl1keep, [%0, #512]   \n"
                "ld1    {v0.8h, v1.8h, v2.8h, v3.8h}, [%0] \n"
                "mov    v4.16b, %5.16b          \n"
                "mov    v5.16b, %5.16b          \n"
                "mov    v6.16b, %5.16b          \n"
                "mov    v7.16b, %5.16b          \n"
                "fmla   v4.8h, v0.8h, %4.8h     \n"
                "fmla   v5.8h, v1.8h, %4.8h     \n"
                "fmla   v6.8h, v2.8h, %4.8h     \n"
                "fmla   v7.8h, v3.8h, %4.8h     \n"
                "fmax   v0.8h, v4.8h, %2.8h     \n"
                "fmax   v1.8h, v5.8h, %2.8h     \n"
                "fmax   v2.8h, v6.8h, %2.8h     \n"
                "fmax   v3.8h, v7.8h, %2.8h     \n"
                "fmin   v0.8h, v0.8h, %3.8h     \n"
                "fmin   v1.8h, v1.8h, %3.8h     \n"
                "fmin   v2.8h, v2.8h, %3.8h     \n"
                "fmin   v3.8h, v3.8h, %3.8h     \n"
                "st1    {v0.8h, v1.8h, v2.8h, v3.8h}, [%0], #64 \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_zero),  // %2
                "w"(_one),   // %3
                "w"(_alpha), // %4
                "w"(_beta)   // %5
                : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
#else  // NCNN_GNU_INLINE_ASM
            float16x8_t _p0 = vld1q_f16(ptr);
            float16x8_t _p1 = vld1q_f16(ptr + 8);
            float16x8_t _p2 = vld1q_f16(ptr + 16);
            float16x8_t _p3 = vld1q_f16(ptr + 24);
            _p0 = vfmaq_f16(_beta, _p0, _alpha);
            _p1 = vfmaq_f16(_beta, _p1, _alpha);
            _p2 = vfmaq_f16(_beta, _p2, _alpha);
            _p3 = vfmaq_f16(_beta, _p3, _alpha);
            _p0 = vmaxq_f16(_p0, _zero);
            _p1 = vmaxq_f16(_p1, _zero);
            _p2 = vmaxq_f16(_p2, _zero);
            _p3 = vmaxq_f16(_p3, _zero);
            _p0 = vminq_f16(_p0, _one);
            _p1 = vminq_f16(_p1, _one);
            _p2 = vminq_f16(_p2, _one);
            _p3 = vminq_f16(_p3, _one);
            vst1q_f16(ptr, _p0);
            vst1q_f16(ptr + 8, _p1);
            vst1q_f16(ptr + 16, _p2);
            vst1q_f16(ptr + 24, _p3);
            ptr += 32;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 15 < size; i += 16)
        {
            float16x8_t _p0 = vld1q_f16(ptr);
            float16x8_t _p1 = vld1q_f16(ptr + 8);
            _p0 = vfmaq_f16(_beta, _p0, _alpha);
            _p1 = vfmaq_f16(_beta, _p1, _alpha);
            _p0 = vmaxq_f16(_p0, _zero);
            _p1 = vmaxq_f16(_p1, _zero);
            _p0 = vminq_f16(_p0, _one);
            _p1 = vminq_f16(_p1, _one);
            vst1q_f16(ptr, _p0);
            vst1q_f16(ptr + 8, _p1);
            ptr += 16;
        }
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            _p = vfmaq_f16(_beta, _p, _alpha);
            _p = vmaxq_f16(_p, _zero);
            _p = vminq_f16(_p, _one);
            vst1q_f16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float16x4_t _p = vld1_f16(ptr);
            _p = vfma_f16(vget_low_f16(_beta), _p, vget_low_f16(_alpha));
            _p = vmax_f16(_p, vget_low_f16(_zero));
            _p = vmin_f16(_p, vget_low_f16(_one));
            vst1_f16(ptr, _p);
            ptr += 4;
        }
        for (; i < size; i++)
        {
            __fp16 v = *ptr;
            if (v < (__fp16)lower)
                v = (__fp16)0.f;
            else if (v > (__fp16)upper)
                v = (__fp16)1.f;
            else
                v = v * alpha_fp16 + beta_fp16;
            *ptr = v;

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
        float16x8_t _zero = vdupq_n_f16(0.f);
        float16x8_t _one = vdupq_n_f16(1.f);
        float16x8_t _alpha = vdupq_n_f16(alpha);
        const __fp16 b = beta;
        for (int i = 0; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr + i);
            _p = vfmasq_n_f16(_p, _alpha, b);
            _p = vmaxnmq_f16(_p, _zero);
            _p = vminnmq_f16(_p, _one);
            vst1q_p_f16(ptr + i, _p, _mask);
        }
    }

    return 0;
#else
    return hardsigmoid_fp16sa_asimdhp(bottom_top_blob, alpha, beta, lower, upper, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
