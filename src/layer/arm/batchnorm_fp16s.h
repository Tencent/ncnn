// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int batchnorm_fp16s_asimdhp(Mat& bottom_top_blob, const Mat& a_data, const Mat& b_data, const Option& opt);
int batchnorm_fp16sa_asimdhp(Mat& bottom_top_blob, const Mat& a_data, const Mat& b_data, const Option& opt);
#endif

static int batchnorm_fp16s(Mat& bottom_top_blob, const Mat& a_data, const Mat& b_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
    int dims = bottom_top_blob.dims;

#if __ARM_NEON
    int elempack = bottom_top_blob.elempack;

    if (elempack == 4)
    {
        if (dims == 1)
        {
            int w = bottom_top_blob.w;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < w; i++)
            {
                __fp16* ptr = (__fp16*)bottom_top_blob + i * 4;

                float32x4_t _a = vld1q_f32((const float*)a_data + i * 4);
                float32x4_t _b = vld1q_f32((const float*)b_data + i * 4);

                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
                _p = vfmaq_f32(_a, _p, _b);
                vst1_f16(ptr, vcvt_f16_f32(_p));
            }
        }

        if (dims == 2)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                float32x4_t _a = vld1q_f32((const float*)a_data + i * 4);
                float32x4_t _b = vld1q_f32((const float*)b_data + i * 4);

                __fp16* ptr = bottom_top_blob.row<__fp16>(i);

                for (int j = 0; j < w; j++)
                {
                    float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
                    _p = vfmaq_f32(_a, _p, _b);
                    vst1_f16(ptr, vcvt_f16_f32(_p));

                    ptr += 4;
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                float32x4_t _a = vld1q_f32((const float*)a_data + q * 4);
                float32x4_t _b = vld1q_f32((const float*)b_data + q * 4);

                __fp16* ptr = bottom_top_blob.channel(q);

                for (int i = 0; i < size; i++)
                {
                    float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
                    _p = vfmaq_f32(_a, _p, _b);
                    vst1_f16(ptr, vcvt_f16_f32(_p));

                    ptr += 4;
                }
            }
        }

        return 0;
    }
#endif // __ARM_NEON

    if (dims == 1)
    {
        int w = bottom_top_blob.w;

        __fp16* ptr = bottom_top_blob;

#if (__ARM_FEATURE_MVE & 2)
        const float* a = a_data;
        const float* b = b_data;
        for (int i = 0; i < w; i += 4)
        {
            mve_pred16_t _mask = vctp32q(w - i);
            float32x4_t _p = half2float(vldrhq_u32((const unsigned short*)ptr));
            float32x4_t _a = vld1q_f32(a);
            float32x4_t _b = vld1q_f32(b);
            _p = vfmaq_f32(_a, _p, _b);
            vstrhq_p_u32((unsigned short*)ptr, float2half(_p), _mask);

            ptr += 4;
            a += 4;
            b += 4;
        }
#else
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < w; i++)
        {
            ptr[i] = b_data[i] * (float)ptr[i] + a_data[i];
        }
#endif // (__ARM_FEATURE_MVE & 2)

        return 0;
    }

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = dims == 2 ? h : bottom_top_blob.c;
    int size = dims == 2 ? w : w * h * d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : (__fp16*)bottom_top_blob.channel(q);

        float a = a_data[q];
        float b = b_data[q];

        float32x4_t _b = vdupq_n_f32(b);
        int i = 0;
#if __ARM_NEON
        float32x4_t _a = vdupq_n_f32(a);

        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            _p = vfmaq_f32(_a, _p, _b);
            vst1_f16(ptr, vcvt_f16_f32(_p));

            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = half2float(vldrhq_u32((const unsigned short*)ptr));
            _p = vfmasq_n_f32(_p, _b, a);
            vstrhq_p_u32((unsigned short*)ptr, float2half(_p), _mask);

            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            *ptr = b * (float)*ptr + a;

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
#else
    return batchnorm_fp16s_asimdhp(bottom_top_blob, a_data, b_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
}

static int batchnorm_fp16sa(Mat& bottom_top_blob, const Mat& a_data, const Mat& b_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
    int dims = bottom_top_blob.dims;

#if __ARM_NEON
    int elempack = bottom_top_blob.elempack;

    if (elempack == 8)
    {
        if (dims == 1)
        {
            int w = bottom_top_blob.w;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < w; i++)
            {
                __fp16* ptr = (__fp16*)bottom_top_blob + i * 8;

                float16x8_t _a = vcombine_f16(vcvt_f16_f32(vld1q_f32((const float*)a_data + i * 8)), vcvt_f16_f32(vld1q_f32((const float*)a_data + i * 8 + 4)));
                float16x8_t _b = vcombine_f16(vcvt_f16_f32(vld1q_f32((const float*)b_data + i * 8)), vcvt_f16_f32(vld1q_f32((const float*)b_data + i * 8 + 4)));

                float16x8_t _p = vld1q_f16(ptr);
                _p = vfmaq_f16(_a, _p, _b);
                vst1q_f16(ptr, _p);
            }
        }

        if (dims == 2)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                float16x8_t _a = vcombine_f16(vcvt_f16_f32(vld1q_f32((const float*)a_data + i * 8)), vcvt_f16_f32(vld1q_f32((const float*)a_data + i * 8 + 4)));
                float16x8_t _b = vcombine_f16(vcvt_f16_f32(vld1q_f32((const float*)b_data + i * 8)), vcvt_f16_f32(vld1q_f32((const float*)b_data + i * 8 + 4)));

                __fp16* ptr = bottom_top_blob.row<__fp16>(i);

                for (int j = 0; j < w; j++)
                {
                    float16x8_t _p = vld1q_f16(ptr);
                    _p = vfmaq_f16(_a, _p, _b);
                    vst1q_f16(ptr, _p);

                    ptr += 8;
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                float16x8_t _a = vcombine_f16(vcvt_f16_f32(vld1q_f32((const float*)a_data + q * 8)), vcvt_f16_f32(vld1q_f32((const float*)a_data + q * 8 + 4)));
                float16x8_t _b = vcombine_f16(vcvt_f16_f32(vld1q_f32((const float*)b_data + q * 8)), vcvt_f16_f32(vld1q_f32((const float*)b_data + q * 8 + 4)));

                __fp16* ptr = bottom_top_blob.channel(q);

                for (int i = 0; i < size; i++)
                {
                    float16x8_t _p = vld1q_f16(ptr);
                    _p = vfmaq_f16(_a, _p, _b);
                    vst1q_f16(ptr, _p);

                    ptr += 8;
                }
            }
        }

        return 0;
    }

    if (elempack == 4)
    {
        if (dims == 1)
        {
            int w = bottom_top_blob.w;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < w; i++)
            {
                __fp16* ptr = (__fp16*)bottom_top_blob + i * 4;

                float16x4_t _a = vcvt_f16_f32(vld1q_f32((const float*)a_data + i * 4));
                float16x4_t _b = vcvt_f16_f32(vld1q_f32((const float*)b_data + i * 4));

                float16x4_t _p = vld1_f16(ptr);
                _p = vfma_f16(_a, _p, _b);
                vst1_f16(ptr, _p);
            }
        }

        if (dims == 2)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int i = 0; i < h; i++)
            {
                float16x4_t _a = vcvt_f16_f32(vld1q_f32((const float*)a_data + i * 4));
                float16x4_t _b = vcvt_f16_f32(vld1q_f32((const float*)b_data + i * 4));

                __fp16* ptr = bottom_top_blob.row<__fp16>(i);

                for (int j = 0; j < w; j++)
                {
                    float16x4_t _p = vld1_f16(ptr);
                    _p = vfma_f16(_a, _p, _b);
                    vst1_f16(ptr, _p);

                    ptr += 4;
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;
            int d = bottom_top_blob.d;
            int c = bottom_top_blob.c;
            int size = w * h * d;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < c; q++)
            {
                float16x4_t _a = vcvt_f16_f32(vld1q_f32((const float*)a_data + q * 4));
                float16x4_t _b = vcvt_f16_f32(vld1q_f32((const float*)b_data + q * 4));

                __fp16* ptr = bottom_top_blob.channel(q);

                for (int i = 0; i < size; i++)
                {
                    float16x4_t _p = vld1_f16(ptr);
                    _p = vfma_f16(_a, _p, _b);
                    vst1_f16(ptr, _p);

                    ptr += 4;
                }
            }
        }

        return 0;
    }
#endif // __ARM_NEON

    if (dims == 1)
    {
#if (__ARM_FEATURE_MVE & 2)
        return batchnorm_fp16s(bottom_top_blob, a_data, b_data, opt);
#else
        int w = bottom_top_blob.w;

        __fp16* ptr = bottom_top_blob;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < w; i++)
        {
            ptr[i] = (__fp16)b_data[i] * ptr[i] + (__fp16)a_data[i];
        }

        return 0;
#endif // (__ARM_FEATURE_MVE & 2)
    }

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = dims == 2 ? h : bottom_top_blob.c;
    int size = dims == 2 ? w : w * h * d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : (__fp16*)bottom_top_blob.channel(q);

        __fp16 a = (__fp16)a_data[q];
        __fp16 b = (__fp16)b_data[q];

        int i = 0;
#if __ARM_NEON
        float16x4_t _a = vdup_n_f16(a);
#if defined(_MSC_VER) && !defined(__clang__)
        float16x4_t _b = vcvt_f16_f32(vdupq_n_f32(b_data[q]));
#else
        float16x4_t _b = vdup_n_f16(b);
#endif

        for (; i + 3 < size; i += 4)
        {
            float16x4_t _p = vld1_f16(ptr);
            _p = vfma_f16(_a, _p, _b);
            vst1_f16(ptr, _p);

            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        float16x8_t _b = vdupq_n_f16(b);
        for (; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr);
            _p = vfmasq_n_f16(_p, _b, a);
            vst1q_p_f16(ptr, _p, _mask);

            ptr += 8;
        }
#else
        for (; i < size; i++)
        {
            *ptr = b * *ptr + a;

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
#else
    return batchnorm_fp16sa_asimdhp(bottom_top_blob, a_data, b_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
}
