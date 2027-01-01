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

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
#include "scale_fp16s.h"
#endif

Scale_arm::Scale_arm()
{
#if __ARM_NEON
    support_packing = true;
#if NCNN_ARM82
    support_fp16_storage = cpu_support_arm_asimdhp();
#endif
#endif // __ARM_NEON

#if (__ARM_FEATURE_MVE & 2)
    support_fp16_storage = true;
#endif // (__ARM_FEATURE_MVE & 2)

#if __ARM_FEATURE_SVE
    if (cpu_arm_sve_vlenb() != 16)
        support_packing = false;
#endif // __ARM_FEATURE_SVE

#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

int Scale_arm::forward_inplace(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    Mat& bottom_top_blob = bottom_top_blobs[0];
    const Mat& scale_blob = bottom_top_blobs[1];

    int elembits = bottom_top_blob.elembits();

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_inplace_fp16sa(bottom_top_blobs, opt);
        else
            return forward_inplace_fp16s(bottom_top_blobs, opt);
    }
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blobs, opt);
#endif

    int dims = bottom_top_blob.dims;

#if __ARM_NEON
    int elempack = bottom_top_blob.elempack;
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
                float32x4_t _p = vld1q_f32(ptr);
                _p = vfmasq_n_f32(_p, _s, bias);
                vst1q_p_f32(ptr, _p, _mask);

                ptr += 4;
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
                float32x4_t _p = vld1q_f32(ptr);
                _p = vmulq_n_f32(_p, s);
                vst1q_p_f32(ptr, _p, _mask);

                ptr += 4;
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

#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
int Scale_arm::forward_inplace_fp16s(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    return scale_fp16s(bottom_top_blobs[0], bottom_top_blobs[1], bias_term, bias_data, opt);
}

int Scale_arm::forward_inplace_fp16sa(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    return scale_fp16sa(bottom_top_blobs[0], bottom_top_blobs[1], bias_term, bias_data, opt);
}
#endif // NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)

#if NCNN_BF16
int Scale_arm::forward_inplace_bf16s(std::vector<Mat>& bottom_top_blobs, const Option& opt) const
{
    Mat& bottom_top_blob = bottom_top_blobs[0];
    const Mat& scale_blob = bottom_top_blobs[1];

    const bool scale_16bit = scale_blob.elembits() == 16;
    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;

    if (dims == 1)
    {
        int size = bottom_top_blob.w * elempack;
        unsigned short* ptr = bottom_top_blob;

        int i = 0;
#if __ARM_NEON
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = bfloat2float(vld1_u16(ptr));
            float32x4_t _s;
            if (scale_16bit)
                _s = bfloat2float(vld1_u16((const unsigned short*)scale_blob + i));
            else
                _s = vld1q_f32((const float*)scale_blob + i);

            if (bias_term)
                _p = vmlaq_f32(vld1q_f32((const float*)bias_data + i), _p, _s);
            else
                _p = vmulq_f32(_p, _s);
            vst1_u16(ptr, float2bfloat(_p));

            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = bfloat2float(vldrhq_u32(ptr));
            float32x4_t _s;
            if (scale_16bit)
                _s = bfloat2float(vldrhq_u32((const unsigned short*)scale_blob + i));
            else
                _s = vld1q_z_f32((const float*)scale_blob + i, _mask);

            if (bias_term)
                _p = vfmaq_f32(vld1q_z_f32((const float*)bias_data + i, _mask), _p, _s);
            else
                _p = vmulq_f32(_p, _s);
            vstrhq_p_u32(ptr, float2bfloat(_p), _mask);

            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            float s = scale_16bit ? bfloat16_to_float32(((const unsigned short*)scale_blob)[i]) : scale_blob[i];
            float v = bfloat16_to_float32(*ptr) * s;
            if (bias_term)
                v += bias_data[i];
            *ptr = float32_to_bfloat16(v);

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)

        return 0;
    }

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = dims == 2 ? h : bottom_top_blob.c;
    int size = (dims == 2 ? w : w * h * d) * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        unsigned short* ptr = dims == 2 ? bottom_top_blob.row<unsigned short>(q) : (unsigned short*)bottom_top_blob.channel(q);

        float s = scale_16bit ? bfloat16_to_float32(((const unsigned short*)scale_blob)[q * elempack]) : scale_blob[q * elempack];
#if __ARM_NEON
        float32x4_t _s;
        if (elempack == 4)
        {
            if (scale_16bit)
                _s = bfloat2float(vld1_u16((const unsigned short*)scale_blob + q * 4));
            else
                _s = vld1q_f32((const float*)scale_blob + q * 4);
        }
        else
        {
            _s = vdupq_n_f32(s);
        }
#endif // __ARM_NEON

        int i = 0;
        if (bias_term)
        {
            const float bias = bias_data[q * elempack];
#if __ARM_NEON
            float32x4_t _bias = elempack == 4 ? vld1q_f32((const float*)bias_data + q * 4) : vdupq_n_f32(bias);
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = bfloat2float(vld1_u16(ptr));
                _p = vmlaq_f32(_bias, _p, _s);
                vst1_u16(ptr, float2bfloat(_p));

                ptr += 4;
            }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
            float32x4_t _s = vdupq_n_f32(s);
            for (; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = bfloat2float(vldrhq_u32(ptr));
                _p = vfmasq_n_f32(_p, _s, bias);
                vstrhq_p_u32(ptr, float2bfloat(_p), _mask);

                ptr += 4;
            }
#else
            for (; i < size; i++)
            {
                *ptr = float32_to_bfloat16(bfloat16_to_float32(*ptr) * s + bias);

                ptr++;
            }
#endif // (__ARM_FEATURE_MVE & 2)
        }
        else
        {
#if __ARM_NEON
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = bfloat2float(vld1_u16(ptr));
                _p = vmulq_f32(_p, _s);
                vst1_u16(ptr, float2bfloat(_p));

                ptr += 4;
            }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
            for (; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = bfloat2float(vldrhq_u32(ptr));
                _p = vmulq_n_f32(_p, s);
                vstrhq_p_u32(ptr, float2bfloat(_p), _mask);

                ptr += 4;
            }
#else
            for (; i < size; i++)
            {
                *ptr = float32_to_bfloat16(bfloat16_to_float32(*ptr) * s);

                ptr++;
            }
#endif // (__ARM_FEATURE_MVE & 2)
        }
    }

    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
