// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int eltwise_fp16s_asimdhp(const std::vector<Mat>& bottom_blobs, Mat& top_blob, int op_type, const Mat& coeffs, const Option& opt);
int eltwise_fp16sa_asimdhp(const std::vector<Mat>& bottom_blobs, Mat& top_blob, int op_type, const Mat& coeffs, const Option& opt);
#endif

static int eltwise_fp16s(const std::vector<Mat>& bottom_blobs, Mat& top_blob, int op_type, const Mat& coeffs, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    const Mat& bottom_blob = bottom_blobs[0];
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    int elempack = bottom_blob.elempack;
    int size = w * h * d * elempack;

    if (bottom_blobs.size() == 2)
    {
        // fast path without fp32 accumulator
        if (op_type == Eltwise::Operation_PROD)
        {
            const Mat& bottom_blob1 = bottom_blobs[1];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob.channel(q);
                const __fp16* ptr1 = bottom_blob1.channel(q);
                __fp16* outptr = top_blob.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p0 = vld1q_f16(ptr);
                    float16x8_t _p1 = vld1q_f16(ptr + 8);
                    float16x8_t _q0 = vld1q_f16(ptr1);
                    float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                    _p0 = vmulq_f16(_p0, _q0);
                    _p1 = vmulq_f16(_p1, _q1);
                    vst1q_f16(outptr, _p0);
                    vst1q_f16(outptr + 8, _p1);

                    ptr += 16;
                    ptr1 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p = vld1q_f16(ptr);
                    float16x8_t _q = vld1q_f16(ptr1);
                    _p = vmulq_f16(_p, _q);
                    vst1q_f16(outptr, _p);

                    ptr += 8;
                    ptr1 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float16x4_t _p = vld1_f16(ptr);
                    float16x4_t _q = vld1_f16(ptr1);
                    _p = vmul_f16(_p, _q);
                    vst1_f16(outptr, _p);

                    ptr += 4;
                    ptr1 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = *ptr * *ptr1;

                    ptr++;
                    ptr1++;
                    outptr++;
                }
            }
        }
        if (op_type == Eltwise::Operation_SUM)
        {
            if (coeffs.w == 0)
            {
                const Mat& bottom_blob1 = bottom_blobs[1];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);
                    const __fp16* ptr1 = bottom_blob1.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float16x8_t _p0 = vld1q_f16(ptr);
                        float16x8_t _p1 = vld1q_f16(ptr + 8);
                        float16x8_t _q0 = vld1q_f16(ptr1);
                        float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                        _p0 = vaddq_f16(_p0, _q0);
                        _p1 = vaddq_f16(_p1, _q1);
                        vst1q_f16(outptr, _p0);
                        vst1q_f16(outptr + 8, _p1);

                        ptr += 16;
                        ptr1 += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float16x8_t _p = vld1q_f16(ptr);
                        float16x8_t _q = vld1q_f16(ptr1);
                        _p = vaddq_f16(_p, _q);
                        vst1q_f16(outptr, _p);

                        ptr += 8;
                        ptr1 += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float16x4_t _p = vld1_f16(ptr);
                        float16x4_t _q = vld1_f16(ptr1);
                        _p = vadd_f16(_p, _q);
                        vst1_f16(outptr, _p);

                        ptr += 4;
                        ptr1 += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr = *ptr + *ptr1;

                        ptr++;
                        ptr1++;
                        outptr++;
                    }
                }
            }
            else
            {
                const Mat& bottom_blob1 = bottom_blobs[1];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob.channel(q);
                    const __fp16* ptr1 = bottom_blob1.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    const float coeff0 = coeffs[0];
                    const float coeff1 = coeffs[1];
                    float16x8_t _coeff0 = vdupq_n_f16((__fp16)coeff0);
                    float16x8_t _coeff1 = vdupq_n_f16((__fp16)coeff1);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float16x8_t _p0 = vld1q_f16(ptr);
                        float16x8_t _p1 = vld1q_f16(ptr + 8);
                        float16x8_t _q0 = vld1q_f16(ptr1);
                        float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                        _p0 = vmulq_f16(_p0, _coeff0);
                        _p1 = vmulq_f16(_p1, _coeff0);
                        _p0 = vfmaq_f16(_p0, _q0, _coeff1);
                        _p1 = vfmaq_f16(_p1, _q1, _coeff1);
                        vst1q_f16(outptr, _p0);
                        vst1q_f16(outptr + 8, _p1);

                        ptr += 16;
                        ptr1 += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float16x8_t _p = vld1q_f16(ptr);
                        float16x8_t _q = vld1q_f16(ptr1);
                        _p = vmulq_f16(_p, _coeff0);
                        _p = vfmaq_f16(_p, _q, _coeff1);
                        vst1q_f16(outptr, _p);

                        ptr += 8;
                        ptr1 += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float16x4_t _p = vld1_f16(ptr);
                        float16x4_t _q = vld1_f16(ptr1);
                        _p = vmul_f16(_p, vget_low_f16(_coeff0));
                        _p = vfma_f16(_p, _q, vget_low_f16(_coeff1));
                        vst1_f16(outptr, _p);

                        ptr += 4;
                        ptr1 += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr = (__fp16)((float)(*ptr) * coeff0 + (float)(*ptr1) * coeff1);

                        ptr++;
                        ptr1++;
                        outptr++;
                    }
                }
            }
        }
        if (op_type == Eltwise::Operation_MAX)
        {
            // first blob
            const Mat& bottom_blob1 = bottom_blobs[1];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob.channel(q);
                const __fp16* ptr1 = bottom_blob1.channel(q);
                __fp16* outptr = top_blob.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p0 = vld1q_f16(ptr);
                    float16x8_t _p1 = vld1q_f16(ptr + 8);
                    float16x8_t _q0 = vld1q_f16(ptr1);
                    float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                    _p0 = vmaxq_f16(_p0, _q0);
                    _p1 = vmaxq_f16(_p1, _q1);
                    vst1q_f16(outptr, _p0);
                    vst1q_f16(outptr + 8, _p1);

                    ptr += 16;
                    ptr1 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p = vld1q_f16(ptr);
                    float16x8_t _q = vld1q_f16(ptr1);
                    _p = vmaxq_f16(_p, _q);
                    vst1q_f16(outptr, _p);

                    ptr += 8;
                    ptr1 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float16x4_t _p = vld1_f16(ptr);
                    float16x4_t _q = vld1_f16(ptr1);
                    _p = vmax_f16(_p, _q);
                    vst1_f16(outptr, _p);

                    ptr += 4;
                    ptr1 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = std::max(*ptr, *ptr1);

                    ptr++;
                    ptr1++;
                    outptr++;
                }
            }
        }

        return 0;
    }

    Mat top_blob_fp32(w, h, d, channels, (size_t)4u * elempack, elempack, opt.workspace_allocator);
    if (top_blob_fp32.empty())
        return -100;

    if (op_type == Eltwise::Operation_PROD)
    {
        // first blob
        const Mat& bottom_blob1 = bottom_blobs[1];
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const __fp16* ptr = bottom_blob.channel(q);
            const __fp16* ptr1 = bottom_blob1.channel(q);
            float* outptr = top_blob_fp32.channel(q);

            int i = 0;
            for (; i + 15 < size; i += 16)
            {
                float16x8_t _p01 = vld1q_f16(ptr);
                float16x8_t _p23 = vld1q_f16(ptr + 8);
                float16x8_t _q01 = vld1q_f16(ptr1);
                float16x8_t _q23 = vld1q_f16(ptr1 + 8);
                float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                float32x4_t _p2 = vcvt_f32_f16(vget_low_f16(_p23));
                float32x4_t _p3 = vcvt_f32_f16(vget_high_f16(_p23));
                float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                _p0 = vmulq_f32(_p0, _q0);
                _p1 = vmulq_f32(_p1, _q1);
                _p2 = vmulq_f32(_p2, _q2);
                _p3 = vmulq_f32(_p3, _q3);
                vst1q_f32(outptr, _p0);
                vst1q_f32(outptr + 4, _p1);
                vst1q_f32(outptr + 8, _p2);
                vst1q_f32(outptr + 12, _p3);

                ptr += 16;
                ptr1 += 16;
                outptr += 16;
            }
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p01 = vld1q_f16(ptr);
                float16x8_t _q01 = vld1q_f16(ptr1);
                float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                _p0 = vmulq_f32(_p0, _q0);
                _p1 = vmulq_f32(_p1, _q1);
                vst1q_f32(outptr, _p0);
                vst1q_f32(outptr + 4, _p1);

                ptr += 8;
                ptr1 += 8;
                outptr += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
                float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr1));
                _p = vmulq_f32(_p, _q);
                vst1q_f32(outptr, _p);

                ptr += 4;
                ptr1 += 4;
                outptr += 4;
            }
            for (; i < size; i++)
            {
                *outptr = (float)(*ptr) * (float)(*ptr1);

                ptr++;
                ptr1++;
                outptr++;
            }
        }

        size_t b = 2;
        for (; b < bottom_blobs.size() - 1; b++)
        {
            const Mat& bottom_blob1 = bottom_blobs[b];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob1.channel(q);
                float* outptr = top_blob_fp32.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float32x4_t _p0 = vld1q_f32(outptr);
                    float32x4_t _p1 = vld1q_f32(outptr + 4);
                    float32x4_t _p2 = vld1q_f32(outptr + 8);
                    float32x4_t _p3 = vld1q_f32(outptr + 12);
                    float16x8_t _q01 = vld1q_f16(ptr);
                    float16x8_t _q23 = vld1q_f16(ptr + 8);
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                    float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                    _p0 = vmulq_f32(_p0, _q0);
                    _p1 = vmulq_f32(_p1, _q1);
                    _p2 = vmulq_f32(_p2, _q2);
                    _p3 = vmulq_f32(_p3, _q3);
                    vst1q_f32(outptr, _p0);
                    vst1q_f32(outptr + 4, _p1);
                    vst1q_f32(outptr + 8, _p2);
                    vst1q_f32(outptr + 12, _p3);

                    ptr += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float32x4_t _p0 = vld1q_f32(outptr);
                    float32x4_t _p1 = vld1q_f32(outptr + 4);
                    float16x8_t _q01 = vld1q_f16(ptr);
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    _p0 = vmulq_f32(_p0, _q0);
                    _p1 = vmulq_f32(_p1, _q1);
                    vst1q_f32(outptr, _p0);
                    vst1q_f32(outptr + 4, _p1);

                    ptr += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float32x4_t _p = vld1q_f32(outptr);
                    float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr));
                    _p = vmulq_f32(_p, _q);
                    vst1q_f32(outptr, _p);

                    ptr += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr *= (float)(*ptr);

                    ptr++;
                    outptr++;
                }
            }
        }
        for (; b < bottom_blobs.size(); b++)
        {
            const Mat& bottom_blob1 = bottom_blobs[b];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob1.channel(q);
                const float* ptr0 = top_blob_fp32.channel(q);
                __fp16* outptr = top_blob.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float32x4_t _p0 = vld1q_f32(ptr0);
                    float32x4_t _p1 = vld1q_f32(ptr0 + 4);
                    float32x4_t _p2 = vld1q_f32(ptr0 + 8);
                    float32x4_t _p3 = vld1q_f32(ptr0 + 12);
                    float16x8_t _q01 = vld1q_f16(ptr);
                    float16x8_t _q23 = vld1q_f16(ptr + 8);
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                    float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                    _p0 = vmulq_f32(_p0, _q0);
                    _p1 = vmulq_f32(_p1, _q1);
                    _p2 = vmulq_f32(_p2, _q2);
                    _p3 = vmulq_f32(_p3, _q3);
                    vst1q_f16(outptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
                    vst1q_f16(outptr + 8, vcombine_f16(vcvt_f16_f32(_p2), vcvt_f16_f32(_p3)));

                    ptr += 16;
                    ptr0 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float32x4_t _p0 = vld1q_f32(ptr0);
                    float32x4_t _p1 = vld1q_f32(ptr0 + 4);
                    float16x8_t _q01 = vld1q_f16(ptr);
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    _p0 = vmulq_f32(_p0, _q0);
                    _p1 = vmulq_f32(_p1, _q1);
                    vst1q_f16(outptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));

                    ptr += 8;
                    ptr0 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float32x4_t _p = vld1q_f32(ptr0);
                    float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr));
                    _p = vmulq_f32(_p, _q);
                    vst1_f16(outptr, vcvt_f16_f32(_p));

                    ptr += 4;
                    ptr0 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = (__fp16)(*ptr0 * (float)(*ptr));

                    ptr++;
                    ptr0++;
                    outptr++;
                }
            }
        }
    }
    if (op_type == Eltwise::Operation_SUM)
    {
        if (coeffs.w == 0)
        {
            // first blob
            const Mat& bottom_blob1 = bottom_blobs[1];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob.channel(q);
                const __fp16* ptr1 = bottom_blob1.channel(q);
                float* outptr = top_blob_fp32.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p01 = vld1q_f16(ptr);
                    float16x8_t _p23 = vld1q_f16(ptr + 8);
                    float16x8_t _q01 = vld1q_f16(ptr1);
                    float16x8_t _q23 = vld1q_f16(ptr1 + 8);
                    float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                    float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                    float32x4_t _p2 = vcvt_f32_f16(vget_low_f16(_p23));
                    float32x4_t _p3 = vcvt_f32_f16(vget_high_f16(_p23));
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                    float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                    _p0 = vaddq_f32(_p0, _q0);
                    _p1 = vaddq_f32(_p1, _q1);
                    _p2 = vaddq_f32(_p2, _q2);
                    _p3 = vaddq_f32(_p3, _q3);
                    vst1q_f32(outptr, _p0);
                    vst1q_f32(outptr + 4, _p1);
                    vst1q_f32(outptr + 8, _p2);
                    vst1q_f32(outptr + 12, _p3);

                    ptr += 16;
                    ptr1 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p01 = vld1q_f16(ptr);
                    float16x8_t _q01 = vld1q_f16(ptr1);
                    float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                    float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    _p0 = vaddq_f32(_p0, _q0);
                    _p1 = vaddq_f32(_p1, _q1);
                    vst1q_f32(outptr, _p0);
                    vst1q_f32(outptr + 4, _p1);

                    ptr += 8;
                    ptr1 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
                    float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr1));
                    _p = vaddq_f32(_p, _q);
                    vst1q_f32(outptr, _p);

                    ptr += 4;
                    ptr1 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = (float)(*ptr) + (float)(*ptr1);

                    ptr++;
                    ptr1++;
                    outptr++;
                }
            }

            size_t b = 2;
            for (; b < bottom_blobs.size() - 1; b++)
            {
                const Mat& bottom_blob1 = bottom_blobs[b];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob1.channel(q);
                    float* outptr = top_blob_fp32.channel(q);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float32x4_t _p0 = vld1q_f32(outptr);
                        float32x4_t _p1 = vld1q_f32(outptr + 4);
                        float32x4_t _p2 = vld1q_f32(outptr + 8);
                        float32x4_t _p3 = vld1q_f32(outptr + 12);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float16x8_t _q23 = vld1q_f16(ptr + 8);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                        float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                        _p0 = vaddq_f32(_p0, _q0);
                        _p1 = vaddq_f32(_p1, _q1);
                        _p2 = vaddq_f32(_p2, _q2);
                        _p3 = vaddq_f32(_p3, _q3);
                        vst1q_f32(outptr, _p0);
                        vst1q_f32(outptr + 4, _p1);
                        vst1q_f32(outptr + 8, _p2);
                        vst1q_f32(outptr + 12, _p3);

                        ptr += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float32x4_t _p0 = vld1q_f32(outptr);
                        float32x4_t _p1 = vld1q_f32(outptr + 4);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        _p0 = vaddq_f32(_p0, _q0);
                        _p1 = vaddq_f32(_p1, _q1);
                        vst1q_f32(outptr, _p0);
                        vst1q_f32(outptr + 4, _p1);

                        ptr += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float32x4_t _p = vld1q_f32(outptr);
                        float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr));
                        _p = vaddq_f32(_p, _q);
                        vst1q_f32(outptr, _p);

                        ptr += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr += (float)(*ptr);

                        ptr++;
                        outptr++;
                    }
                }
            }
            for (; b < bottom_blobs.size(); b++)
            {
                const Mat& bottom_blob1 = bottom_blobs[b];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob1.channel(q);
                    const float* ptr0 = top_blob_fp32.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float32x4_t _p0 = vld1q_f32(ptr0);
                        float32x4_t _p1 = vld1q_f32(ptr0 + 4);
                        float32x4_t _p2 = vld1q_f32(ptr0 + 8);
                        float32x4_t _p3 = vld1q_f32(ptr0 + 12);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float16x8_t _q23 = vld1q_f16(ptr + 8);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                        float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                        _p0 = vaddq_f32(_p0, _q0);
                        _p1 = vaddq_f32(_p1, _q1);
                        _p2 = vaddq_f32(_p2, _q2);
                        _p3 = vaddq_f32(_p3, _q3);
                        vst1q_f16(outptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
                        vst1q_f16(outptr + 8, vcombine_f16(vcvt_f16_f32(_p2), vcvt_f16_f32(_p3)));

                        ptr += 16;
                        ptr0 += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float32x4_t _p0 = vld1q_f32(ptr0);
                        float32x4_t _p1 = vld1q_f32(ptr0 + 4);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        _p0 = vaddq_f32(_p0, _q0);
                        _p1 = vaddq_f32(_p1, _q1);
                        vst1q_f16(outptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));

                        ptr += 8;
                        ptr0 += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float32x4_t _p = vld1q_f32(ptr0);
                        float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr));
                        _p = vaddq_f32(_p, _q);
                        vst1_f16(outptr, vcvt_f16_f32(_p));

                        ptr += 4;
                        ptr0 += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr = (__fp16)(*ptr0 + (float)(*ptr));

                        ptr++;
                        ptr0++;
                        outptr++;
                    }
                }
            }
        }
        else
        {
            // first blob
            const Mat& bottom_blob1 = bottom_blobs[1];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob.channel(q);
                const __fp16* ptr1 = bottom_blob1.channel(q);
                float* outptr = top_blob_fp32.channel(q);

                const float coeff0 = coeffs[0];
                const float coeff1 = coeffs[1];
                float32x4_t _coeff0 = vdupq_n_f32(coeff0);
                float32x4_t _coeff1 = vdupq_n_f32(coeff1);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p01 = vld1q_f16(ptr);
                    float16x8_t _p23 = vld1q_f16(ptr + 8);
                    float16x8_t _q01 = vld1q_f16(ptr1);
                    float16x8_t _q23 = vld1q_f16(ptr1 + 8);
                    float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                    float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                    float32x4_t _p2 = vcvt_f32_f16(vget_low_f16(_p23));
                    float32x4_t _p3 = vcvt_f32_f16(vget_high_f16(_p23));
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                    float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                    _p0 = vmulq_f32(_p0, _coeff0);
                    _p1 = vmulq_f32(_p1, _coeff0);
                    _p2 = vmulq_f32(_p2, _coeff0);
                    _p3 = vmulq_f32(_p3, _coeff0);
                    _p0 = vfmaq_f32(_p0, _q0, _coeff1);
                    _p1 = vfmaq_f32(_p1, _q1, _coeff1);
                    _p2 = vfmaq_f32(_p2, _q2, _coeff1);
                    _p3 = vfmaq_f32(_p3, _q3, _coeff1);
                    vst1q_f32(outptr, _p0);
                    vst1q_f32(outptr + 4, _p1);
                    vst1q_f32(outptr + 8, _p2);
                    vst1q_f32(outptr + 12, _p3);

                    ptr += 16;
                    ptr1 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p01 = vld1q_f16(ptr);
                    float16x8_t _q01 = vld1q_f16(ptr1);
                    float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                    float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                    float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                    float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                    _p0 = vmulq_f32(_p0, _coeff0);
                    _p1 = vmulq_f32(_p1, _coeff0);
                    _p0 = vfmaq_f32(_p0, _q0, _coeff1);
                    _p1 = vfmaq_f32(_p1, _q1, _coeff1);
                    vst1q_f32(outptr, _p0);
                    vst1q_f32(outptr + 4, _p1);

                    ptr += 8;
                    ptr1 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
                    float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr1));
                    _p = vmulq_f32(_p, _coeff0);
                    _p = vfmaq_f32(_p, _q, _coeff1);
                    vst1q_f32(outptr, _p);

                    ptr += 4;
                    ptr1 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = (float)(*ptr) * coeff0 + (float)(*ptr1) * coeff1;

                    ptr++;
                    ptr1++;
                    outptr++;
                }
            }

            size_t b = 2;
            for (; b < bottom_blobs.size() - 1; b++)
            {
                const Mat& bottom_blob1 = bottom_blobs[b];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob1.channel(q);
                    float* outptr = top_blob_fp32.channel(q);

                    const float coeff = coeffs[b];
                    float32x4_t _coeff = vdupq_n_f32(coeff);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float32x4_t _p0 = vld1q_f32(outptr);
                        float32x4_t _p1 = vld1q_f32(outptr + 4);
                        float32x4_t _p2 = vld1q_f32(outptr + 8);
                        float32x4_t _p3 = vld1q_f32(outptr + 12);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float16x8_t _q23 = vld1q_f16(ptr + 8);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                        float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                        _p0 = vfmaq_f32(_p0, _q0, _coeff);
                        _p1 = vfmaq_f32(_p1, _q1, _coeff);
                        _p2 = vfmaq_f32(_p2, _q2, _coeff);
                        _p3 = vfmaq_f32(_p3, _q3, _coeff);
                        vst1q_f32(outptr, _p0);
                        vst1q_f32(outptr + 4, _p1);
                        vst1q_f32(outptr + 8, _p2);
                        vst1q_f32(outptr + 12, _p3);

                        ptr += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float32x4_t _p0 = vld1q_f32(outptr);
                        float32x4_t _p1 = vld1q_f32(outptr + 4);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        _p0 = vfmaq_f32(_p0, _q0, _coeff);
                        _p1 = vfmaq_f32(_p1, _q1, _coeff);
                        vst1q_f32(outptr, _p0);
                        vst1q_f32(outptr + 4, _p1);

                        ptr += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float32x4_t _p = vld1q_f32(outptr);
                        float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr));
                        _p = vfmaq_f32(_p, _q, _coeff);
                        vst1q_f32(outptr, _p);

                        ptr += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr += (float)(*ptr) * coeff;

                        ptr++;
                        outptr++;
                    }
                }
            }
            for (; b < bottom_blobs.size(); b++)
            {
                const Mat& bottom_blob1 = bottom_blobs[b];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob1.channel(q);
                    const float* ptr0 = top_blob_fp32.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    const float coeff = coeffs[b];
                    float32x4_t _coeff = vdupq_n_f32(coeff);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float32x4_t _p0 = vld1q_f32(ptr0);
                        float32x4_t _p1 = vld1q_f32(ptr0 + 4);
                        float32x4_t _p2 = vld1q_f32(ptr0 + 8);
                        float32x4_t _p3 = vld1q_f32(ptr0 + 12);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float16x8_t _q23 = vld1q_f16(ptr + 8);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        float32x4_t _q2 = vcvt_f32_f16(vget_low_f16(_q23));
                        float32x4_t _q3 = vcvt_f32_f16(vget_high_f16(_q23));
                        _p0 = vfmaq_f32(_p0, _q0, _coeff);
                        _p1 = vfmaq_f32(_p1, _q1, _coeff);
                        _p2 = vfmaq_f32(_p2, _q2, _coeff);
                        _p3 = vfmaq_f32(_p3, _q3, _coeff);
                        vst1q_f16(outptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
                        vst1q_f16(outptr + 8, vcombine_f16(vcvt_f16_f32(_p2), vcvt_f16_f32(_p3)));

                        ptr += 16;
                        ptr0 += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float32x4_t _p0 = vld1q_f32(ptr0);
                        float32x4_t _p1 = vld1q_f32(ptr0 + 4);
                        float16x8_t _q01 = vld1q_f16(ptr);
                        float32x4_t _q0 = vcvt_f32_f16(vget_low_f16(_q01));
                        float32x4_t _q1 = vcvt_f32_f16(vget_high_f16(_q01));
                        _p0 = vfmaq_f32(_p0, _q0, _coeff);
                        _p1 = vfmaq_f32(_p1, _q1, _coeff);
                        vst1q_f16(outptr, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));

                        ptr += 8;
                        ptr0 += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float32x4_t _p = vld1q_f32(ptr0);
                        float32x4_t _q = vcvt_f32_f16(vld1_f16(ptr));
                        _p = vfmaq_f32(_p, _q, _coeff);
                        vst1_f16(outptr, vcvt_f16_f32(_p));

                        ptr += 4;
                        ptr0 += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr = (__fp16)(*ptr0 + (float)(*ptr) * coeff);

                        ptr++;
                        ptr0++;
                        outptr++;
                    }
                }
            }
        }
    }
    if (op_type == Eltwise::Operation_MAX)
    {
        // first blob
        const Mat& bottom_blob1 = bottom_blobs[1];
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const __fp16* ptr = bottom_blob.channel(q);
            const __fp16* ptr1 = bottom_blob1.channel(q);
            __fp16* outptr = top_blob.channel(q);

            int i = 0;
            for (; i + 15 < size; i += 16)
            {
                float16x8_t _p0 = vld1q_f16(ptr);
                float16x8_t _p1 = vld1q_f16(ptr + 8);
                float16x8_t _q0 = vld1q_f16(ptr1);
                float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                _p0 = vmaxq_f16(_p0, _q0);
                _p1 = vmaxq_f16(_p1, _q1);
                vst1q_f16(outptr, _p0);
                vst1q_f16(outptr + 8, _p1);

                ptr += 16;
                ptr1 += 16;
                outptr += 16;
            }
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr);
                float16x8_t _q = vld1q_f16(ptr1);
                _p = vmaxq_f16(_p, _q);
                vst1q_f16(outptr, _p);

                ptr += 8;
                ptr1 += 8;
                outptr += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                float16x4_t _p = vld1_f16(ptr);
                float16x4_t _q = vld1_f16(ptr1);
                _p = vmax_f16(_p, _q);
                vst1_f16(outptr, _p);

                ptr += 4;
                ptr1 += 4;
                outptr += 4;
            }
            for (; i < size; i++)
            {
                *outptr = std::max(*ptr, *ptr1);

                ptr++;
                ptr1++;
                outptr++;
            }
        }

        size_t b = 2;
        for (; b < bottom_blobs.size(); b++)
        {
            const Mat& bottom_blob1 = bottom_blobs[b];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob1.channel(q);
                __fp16* outptr = top_blob.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p0 = vld1q_f16(outptr);
                    float16x8_t _p1 = vld1q_f16(outptr + 8);
                    float16x8_t _q0 = vld1q_f16(ptr);
                    float16x8_t _q1 = vld1q_f16(ptr + 8);
                    _p0 = vmaxq_f16(_p0, _q0);
                    _p1 = vmaxq_f16(_p1, _q1);
                    vst1q_f16(outptr, _p0);
                    vst1q_f16(outptr + 8, _p1);

                    ptr += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p = vld1q_f16(outptr);
                    float16x8_t _q = vld1q_f16(ptr);
                    _p = vmaxq_f16(_p, _q);
                    vst1q_f16(outptr, _p);

                    ptr += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float16x4_t _p = vld1_f16(outptr);
                    float16x4_t _q = vld1_f16(ptr);
                    _p = vmax_f16(_p, _q);
                    vst1_f16(outptr, _p);

                    ptr += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = std::max(*ptr, *outptr);

                    ptr++;
                    outptr++;
                }
            }
        }
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    const int n = (int)bottom_blobs.size();
    const Mat& bottom_blob = bottom_blobs[0];
    const Mat& bottom_blob1 = bottom_blobs[1];
    int channels = bottom_blob.c;
    int size = bottom_blob.w * bottom_blob.h * bottom_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        const __fp16* ptr = bottom_blob.channel(q);
        const __fp16* ptr1 = bottom_blob1.channel(q);
        __fp16* outptr = top_blob.channel(q);
        if (op_type == Eltwise::Operation_PROD)
        {
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = fp162float(vldrhq_u32((const unsigned short*)ptr + i));
                float32x4_t _p1 = fp162float(vldrhq_u32((const unsigned short*)ptr1 + i));
                _p = vmulq_f32(_p, _p1);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float32x4_t _pb = fp162float(vldrhq_u32((const unsigned short*)ptrb + i));
                    _p = vmulq_f32(_p, _pb);
                }
                vstrhq_p_u32((unsigned short*)outptr + i, float2fp16(_p), _mask);
            }
        }
        else if (op_type == Eltwise::Operation_SUM && coeffs.w == 0)
        {
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = fp162float(vldrhq_u32((const unsigned short*)ptr + i));
                float32x4_t _p1 = fp162float(vldrhq_u32((const unsigned short*)ptr1 + i));
                _p = vaddq_f32(_p, _p1);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float32x4_t _pb = fp162float(vldrhq_u32((const unsigned short*)ptrb + i));
                    _p = vaddq_f32(_p, _pb);
                }
                vstrhq_p_u32((unsigned short*)outptr + i, float2fp16(_p), _mask);
            }
        }
        else if (op_type == Eltwise::Operation_SUM)
        {
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = fp162float(vldrhq_u32((const unsigned short*)ptr + i));
                _p = vmulq_n_f32(_p, coeffs[0]);
                float32x4_t _p1 = fp162float(vldrhq_u32((const unsigned short*)ptr1 + i));
                _p = vfmaq_n_f32(_p, _p1, coeffs[1]);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float32x4_t _pb = fp162float(vldrhq_u32((const unsigned short*)ptrb + i));
                    _p = vfmaq_n_f32(_p, _pb, coeffs[b]);
                }
                vstrhq_p_u32((unsigned short*)outptr + i, float2fp16(_p), _mask);
            }
        }
        else if (op_type == Eltwise::Operation_MAX)
        {
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = fp162float(vldrhq_u32((const unsigned short*)ptr + i));
                float32x4_t _p1 = fp162float(vldrhq_u32((const unsigned short*)ptr1 + i));
                _p = vmaxnmq_f32(_p, _p1);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float32x4_t _pb = fp162float(vldrhq_u32((const unsigned short*)ptrb + i));
                    _p = vmaxnmq_f32(_p, _pb);
                }
                vstrhq_p_u32((unsigned short*)outptr + i, float2fp16(_p), _mask);
            }
        }
    }

    return 0;
#else
    return eltwise_fp16s_asimdhp(bottom_blobs, top_blob, op_type, coeffs, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}

static int eltwise_fp16sa(const std::vector<Mat>& bottom_blobs, Mat& top_blob, int op_type, const Mat& coeffs, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    if (bottom_blobs.size() == 2)
    {
        // fast path without fp32 accumulator
        return eltwise_fp16s(bottom_blobs, top_blob, op_type, coeffs, opt);
    }

    if (op_type == Eltwise::Operation_MAX)
    {
        return eltwise_fp16s(bottom_blobs, top_blob, op_type, coeffs, opt);
    }

    const Mat& bottom_blob = bottom_blobs[0];
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    int elempack = bottom_blob.elempack;
    int size = w * h * d * elempack;

    if (op_type == Eltwise::Operation_PROD)
    {
        // first blob
        const Mat& bottom_blob1 = bottom_blobs[1];
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const __fp16* ptr = bottom_blob.channel(q);
            const __fp16* ptr1 = bottom_blob1.channel(q);
            __fp16* outptr = top_blob.channel(q);

            int i = 0;
            for (; i + 15 < size; i += 16)
            {
                float16x8_t _p0 = vld1q_f16(ptr);
                float16x8_t _p1 = vld1q_f16(ptr + 8);
                float16x8_t _q0 = vld1q_f16(ptr1);
                float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                _p0 = vmulq_f16(_p0, _q0);
                _p1 = vmulq_f16(_p1, _q1);
                vst1q_f16(outptr, _p0);
                vst1q_f16(outptr + 8, _p1);

                ptr += 16;
                ptr1 += 16;
                outptr += 16;
            }
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr);
                float16x8_t _q = vld1q_f16(ptr1);
                _p = vmulq_f16(_p, _q);
                vst1q_f16(outptr, _p);

                ptr += 8;
                ptr1 += 8;
                outptr += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                float16x4_t _p = vld1_f16(ptr);
                float16x4_t _q = vld1_f16(ptr1);
                _p = vmul_f16(_p, _q);
                vst1_f16(outptr, _p);

                ptr += 4;
                ptr1 += 4;
                outptr += 4;
            }
            for (; i < size; i++)
            {
                *outptr = *ptr * *ptr1;

                ptr++;
                ptr1++;
                outptr++;
            }
        }

        size_t b = 2;
        for (; b < bottom_blobs.size(); b++)
        {
            const Mat& bottom_blob1 = bottom_blobs[b];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob1.channel(q);
                __fp16* outptr = top_blob.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p0 = vld1q_f16(outptr);
                    float16x8_t _p1 = vld1q_f16(outptr + 8);
                    float16x8_t _q0 = vld1q_f16(ptr);
                    float16x8_t _q1 = vld1q_f16(ptr + 8);
                    _p0 = vmulq_f16(_p0, _q0);
                    _p1 = vmulq_f16(_p1, _q1);
                    vst1q_f16(outptr, _p0);
                    vst1q_f16(outptr + 8, _p1);

                    ptr += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p = vld1q_f16(outptr);
                    float16x8_t _q = vld1q_f16(ptr);
                    _p = vmulq_f16(_p, _q);
                    vst1q_f16(outptr, _p);

                    ptr += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float16x4_t _p = vld1_f16(outptr);
                    float16x4_t _q = vld1_f16(ptr);
                    _p = vmul_f16(_p, _q);
                    vst1_f16(outptr, _p);

                    ptr += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr *= *ptr;

                    ptr++;
                    outptr++;
                }
            }
        }
    }
    if (op_type == Eltwise::Operation_SUM)
    {
        if (coeffs.w == 0)
        {
            // first blob
            const Mat& bottom_blob1 = bottom_blobs[1];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob.channel(q);
                const __fp16* ptr1 = bottom_blob1.channel(q);
                __fp16* outptr = top_blob.channel(q);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p0 = vld1q_f16(ptr);
                    float16x8_t _p1 = vld1q_f16(ptr + 8);
                    float16x8_t _q0 = vld1q_f16(ptr1);
                    float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                    _p0 = vaddq_f16(_p0, _q0);
                    _p1 = vaddq_f16(_p1, _q1);
                    vst1q_f16(outptr, _p0);
                    vst1q_f16(outptr + 8, _p1);

                    ptr += 16;
                    ptr1 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p = vld1q_f16(ptr);
                    float16x8_t _q = vld1q_f16(ptr1);
                    _p = vaddq_f16(_p, _q);
                    vst1q_f16(outptr, _p);

                    ptr += 8;
                    ptr1 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float16x4_t _p = vld1_f16(ptr);
                    float16x4_t _q = vld1_f16(ptr1);
                    _p = vadd_f16(_p, _q);
                    vst1_f16(outptr, _p);

                    ptr += 4;
                    ptr1 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = *ptr + *ptr1;

                    ptr++;
                    ptr1++;
                    outptr++;
                }
            }

            size_t b = 2;
            for (; b < bottom_blobs.size(); b++)
            {
                const Mat& bottom_blob1 = bottom_blobs[b];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob1.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float16x8_t _p0 = vld1q_f16(outptr);
                        float16x8_t _p1 = vld1q_f16(outptr + 8);
                        float16x8_t _q0 = vld1q_f16(ptr);
                        float16x8_t _q1 = vld1q_f16(ptr + 8);
                        _p0 = vaddq_f16(_p0, _q0);
                        _p1 = vaddq_f16(_p1, _q1);
                        vst1q_f16(outptr, _p0);
                        vst1q_f16(outptr + 8, _p1);

                        ptr += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float16x8_t _p = vld1q_f16(outptr);
                        float16x8_t _q = vld1q_f16(ptr);
                        _p = vaddq_f16(_p, _q);
                        vst1q_f16(outptr, _p);

                        ptr += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float16x4_t _p = vld1_f16(outptr);
                        float16x4_t _q = vld1_f16(ptr);
                        _p = vadd_f16(_p, _q);
                        vst1_f16(outptr, _p);

                        ptr += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr += *ptr;

                        ptr++;
                        outptr++;
                    }
                }
            }
        }
        else
        {
            // first blob
            const Mat& bottom_blob1 = bottom_blobs[1];
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const __fp16* ptr = bottom_blob.channel(q);
                const __fp16* ptr1 = bottom_blob1.channel(q);
                __fp16* outptr = top_blob.channel(q);

                const __fp16 coeff0 = (__fp16)coeffs[0];
                const __fp16 coeff1 = (__fp16)coeffs[1];
                float16x8_t _coeff0 = vdupq_n_f16(coeff0);
                float16x8_t _coeff1 = vdupq_n_f16(coeff1);

                int i = 0;
                for (; i + 15 < size; i += 16)
                {
                    float16x8_t _p0 = vld1q_f16(ptr);
                    float16x8_t _p1 = vld1q_f16(ptr + 8);
                    float16x8_t _q0 = vld1q_f16(ptr1);
                    float16x8_t _q1 = vld1q_f16(ptr1 + 8);
                    _p0 = vmulq_f16(_p0, _coeff0);
                    _p1 = vmulq_f16(_p1, _coeff0);
                    _p0 = vfmaq_f16(_p0, _q0, _coeff1);
                    _p1 = vfmaq_f16(_p1, _q1, _coeff1);
                    vst1q_f16(outptr, _p0);
                    vst1q_f16(outptr + 8, _p1);

                    ptr += 16;
                    ptr1 += 16;
                    outptr += 16;
                }
                for (; i + 7 < size; i += 8)
                {
                    float16x8_t _p = vld1q_f16(ptr);
                    float16x8_t _q = vld1q_f16(ptr1);
                    _p = vmulq_f16(_p, _coeff0);
                    _p = vfmaq_f16(_p, _q, _coeff1);
                    vst1q_f16(outptr, _p);

                    ptr += 8;
                    ptr1 += 8;
                    outptr += 8;
                }
                for (; i + 3 < size; i += 4)
                {
                    float16x4_t _p = vld1_f16(ptr);
                    float16x4_t _q = vld1_f16(ptr1);
                    _p = vmul_f16(_p, vget_low_f16(_coeff0));
                    _p = vfma_f16(_p, _q, vget_low_f16(_coeff1));
                    vst1_f16(outptr, _p);

                    ptr += 4;
                    ptr1 += 4;
                    outptr += 4;
                }
                for (; i < size; i++)
                {
                    *outptr = *ptr * coeff0 + *ptr1 * coeff1;

                    ptr++;
                    ptr1++;
                    outptr++;
                }
            }

            size_t b = 2;
            for (; b < bottom_blobs.size(); b++)
            {
                const Mat& bottom_blob1 = bottom_blobs[b];
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int q = 0; q < channels; q++)
                {
                    const __fp16* ptr = bottom_blob1.channel(q);
                    __fp16* outptr = top_blob.channel(q);

                    const __fp16 coeff = (__fp16)coeffs[b];
                    float16x8_t _coeff = vdupq_n_f16(coeff);

                    int i = 0;
                    for (; i + 15 < size; i += 16)
                    {
                        float16x8_t _p0 = vld1q_f16(outptr);
                        float16x8_t _p1 = vld1q_f16(outptr + 8);
                        float16x8_t _q0 = vld1q_f16(ptr);
                        float16x8_t _q1 = vld1q_f16(ptr + 8);
                        _p0 = vfmaq_f16(_p0, _q0, _coeff);
                        _p1 = vfmaq_f16(_p1, _q1, _coeff);
                        vst1q_f16(outptr, _p0);
                        vst1q_f16(outptr + 8, _p1);

                        ptr += 16;
                        outptr += 16;
                    }
                    for (; i + 7 < size; i += 8)
                    {
                        float16x8_t _p = vld1q_f16(outptr);
                        float16x8_t _q = vld1q_f16(ptr);
                        _p = vfmaq_f16(_p, _q, _coeff);
                        vst1q_f16(outptr, _p);

                        ptr += 8;
                        outptr += 8;
                    }
                    for (; i + 3 < size; i += 4)
                    {
                        float16x4_t _p = vld1_f16(outptr);
                        float16x4_t _q = vld1_f16(ptr);
                        _p = vfma_f16(_p, _q, vget_low_f16(_coeff));
                        vst1_f16(outptr, _p);

                        ptr += 4;
                        outptr += 4;
                    }
                    for (; i < size; i++)
                    {
                        *outptr += *ptr * coeff;

                        ptr++;
                        outptr++;
                    }
                }
            }
        }
    }

    return 0;
#elif (__ARM_FEATURE_MVE & 2)
    const int n = (int)bottom_blobs.size();
    const Mat& bottom_blob = bottom_blobs[0];
    const Mat& bottom_blob1 = bottom_blobs[1];
    int channels = bottom_blob.c;
    int size = bottom_blob.w * bottom_blob.h * bottom_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        const __fp16* ptr = bottom_blob.channel(q);
        const __fp16* ptr1 = bottom_blob1.channel(q);
        __fp16* outptr = top_blob.channel(q);
        if (op_type == Eltwise::Operation_PROD)
        {
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                float16x8_t _p1 = vld1q_f16(ptr1 + i);
                _p = vmulq_f16(_p, _p1);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float16x8_t _pb = vld1q_f16(ptrb + i);
                    _p = vmulq_f16(_p, _pb);
                }
                vst1q_p_f16(outptr + i, _p, _mask);
            }
        }
        else if (op_type == Eltwise::Operation_SUM && coeffs.w == 0)
        {
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                float16x8_t _p1 = vld1q_f16(ptr1 + i);
                _p = vaddq_f16(_p, _p1);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float16x8_t _pb = vld1q_f16(ptrb + i);
                    _p = vaddq_f16(_p, _pb);
                }
                vst1q_p_f16(outptr + i, _p, _mask);
            }
        }
        else if (op_type == Eltwise::Operation_SUM)
        {
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                _p = vmulq_n_f16(_p, coeffs[0]);
                float16x8_t _p1 = vld1q_f16(ptr1 + i);
                _p = vfmaq_n_f16(_p, _p1, coeffs[1]);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float16x8_t _pb = vld1q_f16(ptrb + i);
                    _p = vfmaq_n_f16(_p, _pb, coeffs[b]);
                }
                vst1q_p_f16(outptr + i, _p, _mask);
            }
        }
        else if (op_type == Eltwise::Operation_MAX)
        {
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                float16x8_t _p1 = vld1q_f16(ptr1 + i);
                _p = vmaxnmq_f16(_p, _p1);
                for (int b = 2; b < n; b++)
                {
                    const Mat& blob = bottom_blobs[b];
                    const __fp16* ptrb = (const __fp16*)blob + q * blob.cstep;
                    float16x8_t _pb = vld1q_f16(ptrb + i);
                    _p = vmaxnmq_f16(_p, _pb);
                }
                vst1q_p_f16(outptr + i, _p, _mask);
            }
        }
    }

    return 0;
#else
    return eltwise_fp16sa_asimdhp(bottom_blobs, top_blob, op_type, coeffs, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
