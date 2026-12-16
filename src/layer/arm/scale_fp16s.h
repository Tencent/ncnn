// Copyright 2026 Tencent
// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int scale_fp16s_asimdhp(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt);
int scale_fp16sa_asimdhp(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt);
#endif

static int scale_fp16s(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    const bool scale_16bit = scale_blob.elembits() == 16;
    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;

    if (dims == 1)
    {
        int size = bottom_top_blob.w * elempack;
        __fp16* ptr = bottom_top_blob;

        int i = 0;
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr + i));
            float32x4_t _s = scale_16bit ? vcvt_f32_f16(vld1_f16((const __fp16*)scale_blob + i)) : vld1q_f32((const float*)scale_blob + i);
            if (bias_term)
                _p = vmlaq_f32(vld1q_f32((const float*)bias_data + i), _p, _s);
            else
                _p = vmulq_f32(_p, _s);
            vst1_f16(ptr + i, vcvt_f16_f32(_p));
        }
        for (; i < size; i++)
        {
            float s = scale_16bit ? (float)((const __fp16*)scale_blob)[i] : scale_blob[i];
            float v = (float)ptr[i] * s;
            if (bias_term)
                v += bias_data[i];
            ptr[i] = (__fp16)v;
        }

        return 0;
    }

    int channels = dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    int size = (dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d) * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : (__fp16*)bottom_top_blob.channel(q);

        float s = scale_16bit ? (float)((const __fp16*)scale_blob)[q * elempack] : scale_blob[q * elempack];
        float32x4_t _s;
        if (elempack == 4)
            _s = scale_16bit ? vcvt_f32_f16(vld1_f16((const __fp16*)scale_blob + q * 4)) : vld1q_f32((const float*)scale_blob + q * 4);
        else
            _s = vdupq_n_f32(s);

        if (bias_term)
        {
            const float bias = bias_data[q * elempack];
            int i = 0;
            float32x4_t _bias = elempack == 4 ? vld1q_f32((const float*)bias_data + q * 4) : vdupq_n_f32(bias);
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr + i));
                _p = vmlaq_f32(_bias, _p, _s);
                vst1_f16(ptr + i, vcvt_f16_f32(_p));
            }
            for (; i < size; i++)
            {
                ptr[i] = (__fp16)((float)ptr[i] * s + bias);
            }
        }
        else
        {
            int i = 0;
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr + i));
                _p = vmulq_f32(_p, _s);
                vst1_f16(ptr + i, vcvt_f16_f32(_p));
            }
            for (; i < size; i++)
            {
                ptr[i] = (__fp16)((float)ptr[i] * s);
            }
        }
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    const bool scale_16bit = scale_blob.elembits() == 16;
    int dims = bottom_top_blob.dims;
    if (dims == 1)
    {
        int w = bottom_top_blob.w;
        __fp16* ptr = bottom_top_blob;
        for (int i = 0; i < w; i += 4)
        {
            mve_pred16_t _mask = vctp32q(w - i);
            float32x4_t _p = load_fp16(ptr + i);
            float32x4_t _s = scale_16bit ? load_fp16((const __fp16*)scale_blob + i) : vld1q_z_f32((const float*)scale_blob + i, _mask);
            if (bias_term)
                _p = vfmaq_f32(vld1q_z_f32((const float*)bias_data + i, _mask), _p, _s);
            else
                _p = vmulq_f32(_p, _s);
            store_fp16(ptr + i, _p, _mask);
        }
        return 0;
    }

    int channels = dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    int size = dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float s;
        if (scale_16bit)
            s = ((const __fp16*)scale_blob)[q];
        else
            s = scale_blob[q];

        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : (__fp16*)bottom_top_blob.channel(q);
        if (bias_term)
        {
            float32x4_t _s = vdupq_n_f32(s);
            const float bias = bias_data[q];
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = load_fp16(ptr + i);
                _p = vfmasq_n_f32(_p, _s, bias);
                store_fp16(ptr + i, _p, _mask);
            }
        }
        else
        {
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = load_fp16(ptr + i);
                _p = vmulq_n_f32(_p, s);
                store_fp16(ptr + i, _p, _mask);
            }
        }
    }

    return 0;
#else
    return scale_fp16s_asimdhp(bottom_top_blob, scale_blob, bias_term, bias_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}

static int scale_fp16sa(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    const bool scale_16bit = scale_blob.elembits() == 16;
    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;

    if (dims == 1)
    {
        int size = bottom_top_blob.w * elempack;
        __fp16* ptr = bottom_top_blob;

        int i = 0;
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr + i);
            float16x8_t _s;
            if (scale_16bit)
            {
                _s = vld1q_f16((const __fp16*)scale_blob + i);
            }
            else
            {
                const float* scale = (const float*)scale_blob + i;
                _s = vcombine_f16(vcvt_f16_f32(vld1q_f32(scale)), vcvt_f16_f32(vld1q_f32(scale + 4)));
            }

            if (bias_term)
            {
                const float* bias = (const float*)bias_data + i;
                float16x8_t _bias = vcombine_f16(vcvt_f16_f32(vld1q_f32(bias)), vcvt_f16_f32(vld1q_f32(bias + 4)));
                _p = vfmaq_f16(_bias, _p, _s);
            }
            else
            {
                _p = vmulq_f16(_p, _s);
            }
            vst1q_f16(ptr + i, _p);
        }
        for (; i + 3 < size; i += 4)
        {
            float16x4_t _p = vld1_f16(ptr + i);
            float16x4_t _s = scale_16bit ? vld1_f16((const __fp16*)scale_blob + i) : vcvt_f16_f32(vld1q_f32((const float*)scale_blob + i));
            if (bias_term)
                _p = vfma_f16(vcvt_f16_f32(vld1q_f32((const float*)bias_data + i)), _p, _s);
            else
                _p = vmul_f16(_p, _s);
            vst1_f16(ptr + i, _p);
        }
        for (; i < size; i++)
        {
            float s = scale_16bit ? (float)((const __fp16*)scale_blob)[i] : scale_blob[i];
            float v = (float)ptr[i] * s;
            if (bias_term)
                v += bias_data[i];
            ptr[i] = (__fp16)v;
        }

        return 0;
    }

    int channels = dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    int size = (dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d) * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : (__fp16*)bottom_top_blob.channel(q);

        float16x8_t _s;
        if (elempack == 8)
        {
            if (scale_16bit)
            {
                _s = vld1q_f16((const __fp16*)scale_blob + q * 8);
            }
            else
            {
                const float* scale = (const float*)scale_blob + q * 8;
                _s = vcombine_f16(vcvt_f16_f32(vld1q_f32(scale)), vcvt_f16_f32(vld1q_f32(scale + 4)));
            }
        }
        else if (elempack == 4)
        {
            float16x4_t _s0 = scale_16bit ? vld1_f16((const __fp16*)scale_blob + q * 4) : vcvt_f16_f32(vld1q_f32((const float*)scale_blob + q * 4));
            _s = vcombine_f16(_s0, _s0);
        }
        else
        {
            const __fp16 s = scale_16bit ? ((const __fp16*)scale_blob)[q] : (__fp16)scale_blob[q];
            _s = vdupq_n_f16(s);
        }

        if (bias_term)
        {
            float16x8_t _bias;
            if (elempack == 8)
            {
                const float* bias = (const float*)bias_data + q * 8;
                _bias = vcombine_f16(vcvt_f16_f32(vld1q_f32(bias)), vcvt_f16_f32(vld1q_f32(bias + 4)));
            }
            else if (elempack == 4)
            {
                float16x4_t _b = vcvt_f16_f32(vld1q_f32((const float*)bias_data + q * 4));
                _bias = vcombine_f16(_b, _b);
            }
            else
            {
                _bias = vdupq_n_f16(bias_data[q]);
            }

            int i = 0;
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr + i);
                _p = vfmaq_f16(_bias, _p, _s);
                vst1q_f16(ptr + i, _p);
            }
            for (; i + 3 < size; i += 4)
            {
                float16x4_t _p = vld1_f16(ptr + i);
                _p = vfma_f16(vget_low_f16(_bias), _p, vget_low_f16(_s));
                vst1_f16(ptr + i, _p);
            }
            for (; i < size; i++)
            {
                ptr[i] = ptr[i] * vgetq_lane_f16(_s, 0) + vgetq_lane_f16(_bias, 0);
            }
        }
        else
        {
            int i = 0;
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr + i);
                _p = vmulq_f16(_p, _s);
                vst1q_f16(ptr + i, _p);
            }
            for (; i + 3 < size; i += 4)
            {
                float16x4_t _p = vld1_f16(ptr + i);
                _p = vmul_f16(_p, vget_low_f16(_s));
                vst1_f16(ptr + i, _p);
            }
            for (; i < size; i++)
            {
                ptr[i] = ptr[i] * vgetq_lane_f16(_s, 0);
            }
        }
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    int dims = bottom_top_blob.dims;
    if (dims == 1)
        return scale_fp16s(bottom_top_blob, scale_blob, bias_term, bias_data, opt);

    const bool scale_16bit = scale_blob.elembits() == 16;
    int channels = dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    int size = dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        const __fp16 s = scale_16bit ? ((const __fp16*)scale_blob)[q] : (__fp16)scale_blob[q];

        __fp16* ptr = dims == 2 ? bottom_top_blob.row<__fp16>(q) : (__fp16*)bottom_top_blob.channel(q);
        if (bias_term)
        {
            float16x8_t _s = vdupq_n_f16(s);
            const __fp16 bias = bias_data[q];
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                _p = vfmasq_n_f16(_p, _s, bias);
                vst1q_p_f16(ptr + i, _p, _mask);
            }
        }
        else
        {
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                _p = vmulq_n_f16(_p, s);
                vst1q_p_f16(ptr + i, _p, _mask);
            }
        }
    }

    return 0;
#else
    return scale_fp16sa_asimdhp(bottom_top_blob, scale_blob, bias_term, bias_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
