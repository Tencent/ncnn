// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

#if __ARM_FEATURE_MVE
#include <arm_mve.h>
#endif // __ARM_FEATURE_MVE

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

Scale_arm::Scale_arm()
{
#if __ARM_NEON
    support_packing = true;
#endif // __ARM_NEON

#if (__ARM_FEATURE_MVE & 2)
    support_fp16_storage = true;
#if NCNN_BF16
    support_bf16_storage = true;
#endif
#endif // (__ARM_FEATURE_MVE & 2)

#if __ARM_FEATURE_SVE
    if (cpu_arm_sve_vlenb() != 16)
        support_packing = false;
#endif // __ARM_FEATURE_SVE
}

#if (__ARM_FEATURE_MVE & 2)
template<bool bf16>
static int scale_16s(Mat& bottom_top_blob, const Mat& scale_blob, int bias_term, const Mat& bias_data, const Option& opt)
{
    const bool scale_16bit = scale_blob.elembits() == 16;
    int dims = bottom_top_blob.dims;
    if (dims == 1)
    {
        int w = bottom_top_blob.w;
        unsigned short* ptr = bottom_top_blob;
        for (int i = 0; i < w; i += 4)
        {
            mve_pred16_t _mask = vctp32q(w - i);
            float32x4_t _p = load_16s<bf16>(ptr + i);
            float32x4_t _s = scale_16bit ? load_16s<bf16>((const unsigned short*)scale_blob + i) : vld1q_f32((const float*)scale_blob + i);
            if (bias_term)
                _p = vfmaq_f32(vld1q_f32((const float*)bias_data + i), _p, _s);
            else
                _p = vmulq_f32(_p, _s);
            store_16s<bf16>(ptr + i, _p, _mask);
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
            s = bf16 ? bfloat16_to_float32(((const unsigned short*)scale_blob)[q]) : (float)((const __fp16*)scale_blob)[q];
        else
            s = scale_blob[q];

        if (!bf16 && opt.use_fp16_arithmetic)
        {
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
        else
        {
            unsigned short* ptr = dims == 2 ? bottom_top_blob.row<unsigned short>(q) : (unsigned short*)bottom_top_blob.channel(q);
            if (bias_term)
            {
                float32x4_t _s = vdupq_n_f32(s);
                const float bias = bias_data[q];
                for (int i = 0; i < size; i += 4)
                {
                    mve_pred16_t _mask = vctp32q(size - i);
                    float32x4_t _p = load_16s<bf16>(ptr + i);
                    _p = vfmasq_n_f32(_p, _s, bias);
                    store_16s<bf16>(ptr + i, _p, _mask);
                }
            }
            else
            {
                for (int i = 0; i < size; i += 4)
                {
                    mve_pred16_t _mask = vctp32q(size - i);
                    float32x4_t _p = load_16s<bf16>(ptr + i);
                    _p = vmulq_n_f32(_p, s);
                    store_16s<bf16>(ptr + i, _p, _mask);
                }
            }
        }
    }

    return 0;
}
#endif // (__ARM_FEATURE_MVE & 2)

int Scale_arm::forward_inplace(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    Mat& bottom_top_blob = bottom_top_blobs[0];
    const Mat& scale_blob = bottom_top_blobs[1];

#if (__ARM_FEATURE_MVE & 2)
    int elembits = bottom_top_blob.elembits();
    if (opt.use_fp16_storage && elembits == 16)
        return scale_16s<false>(bottom_top_blob, scale_blob, bias_term, bias_data, opt);
#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return scale_16s<true>(bottom_top_blob, scale_blob, bias_term, bias_data, opt);
#endif
#endif // (__ARM_FEATURE_MVE & 2)

    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;

#if __ARM_NEON
    if (elempack == 4)
    {
        if (dims == 1)
        {
            int w = bottom_top_blob.w;

            const float* scale = scale_blob;
            if (bias_term)
            {
                const float* bias = bias_data;
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < w; i++)
                {
                    float* ptr = (float*)bottom_top_blob + i * 4;

                    float32x4_t _p = vld1q_f32(ptr);
                    float32x4_t _s = vld1q_f32(scale + i * 4);
                    float32x4_t _bias = vld1q_f32(bias + i * 4);
                    _p = vmlaq_f32(_bias, _p, _s);
                    vst1q_f32(ptr, _p);
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < w; i++)
                {
                    float* ptr = (float*)bottom_top_blob + i * 4;

                    float32x4_t _p = vld1q_f32(ptr);
                    float32x4_t _s = vld1q_f32(scale + i * 4);
                    _p = vmulq_f32(_p, _s);
                    vst1q_f32(ptr, _p);
                }
            }
        }

        if (dims == 2)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;

            if (bias_term)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    float* ptr = bottom_top_blob.row(i);
                    float32x4_t _s = vld1q_f32((const float*)scale_blob + i * 4);
                    float32x4_t _bias = vld1q_f32((const float*)bias_data + i * 4);

                    for (int j = 0; j < w; j++)
                    {
                        float32x4_t _p = vld1q_f32(ptr);
                        _p = vmlaq_f32(_bias, _p, _s);
                        vst1q_f32(ptr, _p);

                        ptr += 4;
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < h; i++)
                {
                    float* ptr = bottom_top_blob.row(i);
                    float32x4_t _s = vld1q_f32((const float*)scale_blob + i * 4);

                    for (int j = 0; j < w; j++)
                    {
                        float32x4_t _p = vld1q_f32(ptr);
                        _p = vmulq_f32(_p, _s);
                        vst1q_f32(ptr, _p);

                        ptr += 4;
                    }
                }
            }
        }

        if (dims == 3 || dims == 4)
        {
            int w = bottom_top_blob.w;
            int h = bottom_top_blob.h;
            int d = bottom_top_blob.d;
            int channels = bottom_top_blob.c;
            int size = w * h * d;

            if (bias_term)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    float* ptr = bottom_top_blob.channel(q);
                    float32x4_t _s = vld1q_f32((const float*)scale_blob + q * 4);
                    float32x4_t _bias = vld1q_f32((const float*)bias_data + q * 4);

                    for (int i = 0; i < size; i++)
                    {
                        float32x4_t _p = vld1q_f32(ptr);
                        _p = vmlaq_f32(_bias, _p, _s);
                        vst1q_f32(ptr, _p);

                        ptr += 4;
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    float* ptr = bottom_top_blob.channel(q);
                    float32x4_t _s = vld1q_f32((const float*)scale_blob + q * 4);

                    for (int i = 0; i < size; i++)
                    {
                        float32x4_t _p = vld1q_f32(ptr);
                        _p = vmulq_f32(_p, _s);
                        vst1q_f32(ptr, _p);

                        ptr += 4;
                    }
                }
            }
        }

        return 0;
    }
#endif // __ARM_NEON

    if (dims != 3 && dims != 4)
        return Scale::forward_inplace(bottom_top_blobs, opt);

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int size = w * h * d;

    if (bias_term)
    {
        const float* scale_ptr = scale_blob;
        const float* bias_ptr = bias_data;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            float* ptr = bottom_top_blob.channel(q);

            float s = scale_ptr[q];
            float bias = bias_ptr[q];

            int i = 0;
#if __ARM_NEON
            float32x4_t _s = vdupq_n_f32(s);
            float32x4_t _bias = vdupq_n_f32(bias);
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vld1q_f32(ptr);
                _p = vmlaq_f32(_bias, _p, _s);
                vst1q_f32(ptr, _p);

                ptr += 4;
            }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
            float32x4_t _s = vdupq_n_f32(s);
            for (; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = vld1q_f32(ptr + i);
                _p = vfmasq_n_f32(_p, _s, bias);
                vst1q_p_f32(ptr + i, _p, _mask);
            }
#else
            for (; i < size; i++)
            {
                *ptr = *ptr * s + bias;

                ptr++;
            }
#endif // (__ARM_FEATURE_MVE & 2)
        }
    }
    else
    {
        const float* scale_ptr = scale_blob;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            float* ptr = bottom_top_blob.channel(q);

            float s = scale_ptr[q];

            int i = 0;
#if __ARM_NEON
            float32x4_t _s = vdupq_n_f32(s);
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vld1q_f32(ptr);
                _p = vmulq_f32(_p, _s);
                vst1q_f32(ptr, _p);

                ptr += 4;
            }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
            for (; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = vld1q_f32(ptr + i);
                _p = vmulq_n_f32(_p, s);
                vst1q_p_f32(ptr + i, _p, _mask);
            }
#else
            for (; i < size; i++)
            {
                *ptr *= s;

                ptr++;
            }
#endif // (__ARM_FEATURE_MVE & 2)
        }
    }

    return 0;
}

} // namespace ncnn
