// Copyright 2026 Tencent
// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int bias_fp16s_asimdhp(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt);
int bias_fp16sa_asimdhp(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt);
#endif

static int bias_fp16s(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const float bias = bias_data[q * elempack];

        int i = 0;
        float32x4_t _bias = elempack == 4 && bottom_top_blob.dims >= 3 ? vld1q_f32((const float*)bias_data + q * 4) : vdupq_n_f32(bias);
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
            float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
            _p0 = vaddq_f32(_p0, _bias);
            _p1 = vaddq_f32(_p1, _bias);
            vst1q_f16(ptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            _p = vaddq_f32(_p, _bias);
            vst1_f16(ptr, vcvt_f16_f32(_p));
            ptr += 4;
        }
        for (; i < size; i++)
        {
            *ptr = (__fp16)((float)*ptr + bias);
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
        const float bias = bias_data[q];
        for (int i = 0; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = load_fp16(ptr + i);
            _p = vaddq_n_f32(_p, bias);
            store_fp16(ptr + i, _p, _mask);
        }
    }

    return 0;
#else
    return bias_fp16s_asimdhp(bottom_top_blob, bias_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}

static int bias_fp16sa(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const float* bias = (const float*)bias_data + q * elempack;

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

        int i = 0;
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
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const __fp16 bias = bias_data[q];
        for (int i = 0; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr + i);
            _p = vaddq_n_f16(_p, bias);
            vst1q_p_f16(ptr + i, _p, _mask);
        }
    }

    return 0;
#else
    return bias_fp16sa_asimdhp(bottom_top_blob, bias_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
