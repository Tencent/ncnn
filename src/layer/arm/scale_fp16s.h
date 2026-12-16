// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static int scale_fp16s(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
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
            float32x4_t _s = scale_16bit ? load_fp16((const __fp16*)scale_blob + i) : vld1q_f32((const float*)scale_blob + i);
            if (bias_term)
                _p = vfmaq_f32(vld1q_f32((const float*)bias_data + i), _p, _s);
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
}

static int scale_fp16sa(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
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
}
