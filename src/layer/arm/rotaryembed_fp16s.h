// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_ARM82 && __aarch64__ && !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC
void rotaryembed_fp16s_asimdhp(const Mat& bottom_blob, const Mat& cos_cache, const Mat& sin_cache, Mat& top_blob, int interleaved, const Option& opt);
void rotaryembed_fp16sa_asimdhp(const Mat& bottom_blob, const Mat& cos_cache, const Mat& sin_cache, Mat& top_blob, int interleaved, const Option& opt);
#endif

static void rotaryembed_fp16s(const Mat& bottom_blob, const Mat& cos_cache, const Mat& sin_cache, Mat& top_blob, int interleaved, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM82 && __aarch64__ && !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    if (ncnn::cpu_support_arm_asimdhp())
    {
        rotaryembed_fp16s_asimdhp(bottom_blob, cos_cache, sin_cache, top_blob, interleaved, opt);
        return;
    }
#endif
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

    const int embed_dim = bottom_blob.w;
    const int seqlen = bottom_blob.h;
    const int num_heads = bottom_blob.c;
    const int half = embed_dim / 2;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < num_heads; q++)
    {
        const Mat head = bottom_blob.channel(q);
        Mat out_head = top_blob.channel(q);

        for (int i = 0; i < seqlen; i++)
        {
            const __fp16* cos_ptr = cos_cache.row<const __fp16>(i);
            const __fp16* sin_ptr = sin_cache.row<const __fp16>(i);

            if (interleaved)
            {
                const __fp16* ptr = head.row<const __fp16>(i);
                __fp16* outptr = out_head.row<__fp16>(i);

                int j = 0;
                for (; j + 7 < half; j += 8)
                {
                    float16x8x2_t _p = vld2q_f16(ptr); // _p.val[0]=x0 lanes, _p.val[1]=x1 lanes
                    float32x4_t _x0l = vcvt_f32_f16(vget_low_f16(_p.val[0]));
                    float32x4_t _x0h = vcvt_f32_f16(vget_high_f16(_p.val[0]));
                    float32x4_t _x1l = vcvt_f32_f16(vget_low_f16(_p.val[1]));
                    float32x4_t _x1h = vcvt_f32_f16(vget_high_f16(_p.val[1]));
                    float16x8_t _c8 = vld1q_f16(cos_ptr);
                    float16x8_t _s8 = vld1q_f16(sin_ptr);
                    float32x4_t _cl = vcvt_f32_f16(vget_low_f16(_c8));
                    float32x4_t _ch = vcvt_f32_f16(vget_high_f16(_c8));
                    float32x4_t _sl = vcvt_f32_f16(vget_low_f16(_s8));
                    float32x4_t _sh = vcvt_f32_f16(vget_high_f16(_s8));

                    float16x8x2_t _out;
                    _out.val[0] = vcombine_f16(vcvt_f16_f32(vmlsq_f32(vmulq_f32(_x0l, _cl), _x1l, _sl)), vcvt_f16_f32(vmlsq_f32(vmulq_f32(_x0h, _ch), _x1h, _sh))); // x0*c - x1*s
                    _out.val[1] = vcombine_f16(vcvt_f16_f32(vmlaq_f32(vmulq_f32(_x1l, _cl), _x0l, _sl)), vcvt_f16_f32(vmlaq_f32(vmulq_f32(_x1h, _ch), _x0h, _sh))); // x0*s + x1*c
                    vst2q_f16(outptr, _out);

                    ptr += 16;
                    outptr += 16;
                    cos_ptr += 8;
                    sin_ptr += 8;
                }
                for (; j + 3 < half; j += 4)
                {
                    float16x4x2_t _p = vld2_f16(ptr); // _p.val[0]=x0 lanes, _p.val[1]=x1 lanes
                    float32x4_t _x0 = vcvt_f32_f16(_p.val[0]);
                    float32x4_t _x1 = vcvt_f32_f16(_p.val[1]);
                    float32x4_t _c = vcvt_f32_f16(vld1_f16(cos_ptr));
                    float32x4_t _s = vcvt_f32_f16(vld1_f16(sin_ptr));

                    float16x4x2_t _out;
                    _out.val[0] = vcvt_f16_f32(vmlsq_f32(vmulq_f32(_x0, _c), _x1, _s)); // x0*c - x1*s
                    _out.val[1] = vcvt_f16_f32(vmlaq_f32(vmulq_f32(_x1, _c), _x0, _s)); // x0*s + x1*c
                    vst2_f16(outptr, _out);

                    ptr += 8;
                    outptr += 8;
                    cos_ptr += 4;
                    sin_ptr += 4;
                }
                for (; j < half; j++)
                {
                    const float x0 = (float)ptr[0];
                    const float x1 = (float)ptr[1];
                    const float cos_val = (float)*cos_ptr++;
                    const float sin_val = (float)*sin_ptr++;
                    outptr[0] = (__fp16)(x0 * cos_val - x1 * sin_val);
                    outptr[1] = (__fp16)(x0 * sin_val + x1 * cos_val);
                    ptr += 2;
                    outptr += 2;
                }
            }
            else
            {
                // full-width cache => independent cos/sin per half (2D rope); half-width => reuse.
                const int cw = cos_cache.w == embed_dim ? half : 0;
                const __fp16* ptr0 = head.row<const __fp16>(i);
                const __fp16* ptr1 = ptr0 + half;
                const __fp16* cos_ptr1 = cos_ptr + cw;
                const __fp16* sin_ptr1 = sin_ptr + cw;
                __fp16* outptr0 = out_head.row<__fp16>(i);
                __fp16* outptr1 = outptr0 + half;

                int j = 0;
                for (; j + 7 < half; j += 8)
                {
                    float16x8_t _x08 = vld1q_f16(ptr0);
                    float16x8_t _x18 = vld1q_f16(ptr1);
                    float16x8_t _c8 = vld1q_f16(cos_ptr);
                    float16x8_t _s8 = vld1q_f16(sin_ptr);
                    float16x8_t _c18 = vld1q_f16(cos_ptr1);
                    float16x8_t _s18 = vld1q_f16(sin_ptr1);

                    float32x4_t _x0l = vcvt_f32_f16(vget_low_f16(_x08));
                    float32x4_t _x0h = vcvt_f32_f16(vget_high_f16(_x08));
                    float32x4_t _x1l = vcvt_f32_f16(vget_low_f16(_x18));
                    float32x4_t _x1h = vcvt_f32_f16(vget_high_f16(_x18));
                    float32x4_t _cl = vcvt_f32_f16(vget_low_f16(_c8));
                    float32x4_t _ch = vcvt_f32_f16(vget_high_f16(_c8));
                    float32x4_t _sl = vcvt_f32_f16(vget_low_f16(_s8));
                    float32x4_t _sh = vcvt_f32_f16(vget_high_f16(_s8));
                    float32x4_t _cl1 = vcvt_f32_f16(vget_low_f16(_c18));
                    float32x4_t _ch1 = vcvt_f32_f16(vget_high_f16(_c18));
                    float32x4_t _sl1 = vcvt_f32_f16(vget_low_f16(_s18));
                    float32x4_t _sh1 = vcvt_f32_f16(vget_high_f16(_s18));

                    float32x4_t _y0l = vmlsq_f32(vmulq_f32(_x0l, _cl), _x1l, _sl); // x0*c0 - x1*s0
                    float32x4_t _y0h = vmlsq_f32(vmulq_f32(_x0h, _ch), _x1h, _sh);
                    float32x4_t _y1l = vmlaq_f32(vmulq_f32(_x1l, _cl1), _x0l, _sl1); // x1*c1 + x0*s1
                    float32x4_t _y1h = vmlaq_f32(vmulq_f32(_x1h, _ch1), _x0h, _sh1);

                    vst1q_f16(outptr0, vcombine_f16(vcvt_f16_f32(_y0l), vcvt_f16_f32(_y0h)));
                    vst1q_f16(outptr1, vcombine_f16(vcvt_f16_f32(_y1l), vcvt_f16_f32(_y1h)));

                    ptr0 += 8;
                    ptr1 += 8;
                    cos_ptr += 8;
                    sin_ptr += 8;
                    cos_ptr1 += 8;
                    sin_ptr1 += 8;
                    outptr0 += 8;
                    outptr1 += 8;
                }
                for (; j + 3 < half; j += 4)
                {
                    float32x4_t _x0 = vcvt_f32_f16(vld1_f16(ptr0));
                    float32x4_t _x1 = vcvt_f32_f16(vld1_f16(ptr1));
                    float32x4_t _c0 = vcvt_f32_f16(vld1_f16(cos_ptr));
                    float32x4_t _s0 = vcvt_f32_f16(vld1_f16(sin_ptr));
                    float32x4_t _c1 = vcvt_f32_f16(vld1_f16(cos_ptr1));
                    float32x4_t _s1 = vcvt_f32_f16(vld1_f16(sin_ptr1));

                    float32x4_t _y0 = vmlsq_f32(vmulq_f32(_x0, _c0), _x1, _s0); // x0*c0 - x1*s0
                    float32x4_t _y1 = vmlaq_f32(vmulq_f32(_x1, _c1), _x0, _s1); // x1*c1 + x0*s1

                    vst1_f16(outptr0, vcvt_f16_f32(_y0));
                    vst1_f16(outptr1, vcvt_f16_f32(_y1));

                    ptr0 += 4;
                    ptr1 += 4;
                    cos_ptr += 4;
                    sin_ptr += 4;
                    cos_ptr1 += 4;
                    sin_ptr1 += 4;
                    outptr0 += 4;
                    outptr1 += 4;
                }
                for (; j < half; j++)
                {
                    const float x0 = (float)*ptr0++;
                    const float x1 = (float)*ptr1++;
                    *outptr0++ = (__fp16)(x0 * (float)*cos_ptr++ - x1 * (float)*sin_ptr++);
                    *outptr1++ = (__fp16)(x0 * (float)*sin_ptr1++ + x1 * (float)*cos_ptr1++);
                }
            }
        }
    }

#else
    (void)bottom_blob;
    (void)cos_cache;
    (void)sin_cache;
    (void)top_blob;
    (void)interleaved;
    (void)opt;
#endif
}

static void rotaryembed_fp16sa(const Mat& bottom_blob, const Mat& cos_cache, const Mat& sin_cache, Mat& top_blob, int interleaved, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM82 && __aarch64__ && !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    if (ncnn::cpu_support_arm_asimdhp())
    {
        rotaryembed_fp16sa_asimdhp(bottom_blob, cos_cache, sin_cache, top_blob, interleaved, opt);
        return;
    }
#endif
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

    const int embed_dim = bottom_blob.w;
    const int seqlen = bottom_blob.h;
    const int num_heads = bottom_blob.c;
    const int half = embed_dim / 2;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < num_heads; q++)
    {
        const Mat head = bottom_blob.channel(q);
        Mat out_head = top_blob.channel(q);

        for (int i = 0; i < seqlen; i++)
        {
            const __fp16* cos_ptr = cos_cache.row<const __fp16>(i);
            const __fp16* sin_ptr = sin_cache.row<const __fp16>(i);

            if (interleaved)
            {
                const __fp16* ptr = head.row<const __fp16>(i);
                __fp16* outptr = out_head.row<__fp16>(i);

                int j = 0;
                for (; j + 7 < half; j += 8)
                {
                    float16x8x2_t _p = vld2q_f16(ptr); // _p.val[0]=x0 lanes, _p.val[1]=x1 lanes
                    float16x8_t _c = vld1q_f16(cos_ptr);
                    float16x8_t _s = vld1q_f16(sin_ptr);

                    float16x8x2_t _out;
                    _out.val[0] = vfmsq_f16(vmulq_f16(_p.val[0], _c), _p.val[1], _s); // x0*c - x1*s
                    _out.val[1] = vfmaq_f16(vmulq_f16(_p.val[1], _c), _p.val[0], _s); // x0*s + x1*c
                    vst2q_f16(outptr, _out);

                    ptr += 16;
                    outptr += 16;
                    cos_ptr += 8;
                    sin_ptr += 8;
                }
                for (; j < half; j++)
                {
                    const float x0 = (float)ptr[0];
                    const float x1 = (float)ptr[1];
                    const float cos_val = (float)*cos_ptr++;
                    const float sin_val = (float)*sin_ptr++;
                    outptr[0] = (__fp16)(x0 * cos_val - x1 * sin_val);
                    outptr[1] = (__fp16)(x0 * sin_val + x1 * cos_val);
                    ptr += 2;
                    outptr += 2;
                }
            }
            else
            {
                // full-width cache => independent cos/sin per half (2D rope); half-width => reuse.
                const int cw = cos_cache.w == embed_dim ? half : 0;
                const __fp16* ptr0 = head.row<const __fp16>(i);
                const __fp16* ptr1 = ptr0 + half;
                const __fp16* cos_ptr1 = cos_ptr + cw;
                const __fp16* sin_ptr1 = sin_ptr + cw;
                __fp16* outptr0 = out_head.row<__fp16>(i);
                __fp16* outptr1 = outptr0 + half;

                int j = 0;
                for (; j + 7 < half; j += 8)
                {
                    float16x8_t _x0 = vld1q_f16(ptr0);
                    float16x8_t _x1 = vld1q_f16(ptr1);
                    float16x8_t _c0 = vld1q_f16(cos_ptr);
                    float16x8_t _s0 = vld1q_f16(sin_ptr);
                    float16x8_t _c1 = vld1q_f16(cos_ptr1);
                    float16x8_t _s1 = vld1q_f16(sin_ptr1);

                    float16x8_t _y0 = vfmsq_f16(vmulq_f16(_x0, _c0), _x1, _s0); // x0*c0 - x1*s0
                    float16x8_t _y1 = vfmaq_f16(vmulq_f16(_x1, _c1), _x0, _s1); // x1*c1 + x0*s1

                    vst1q_f16(outptr0, _y0);
                    vst1q_f16(outptr1, _y1);

                    ptr0 += 8;
                    ptr1 += 8;
                    cos_ptr += 8;
                    sin_ptr += 8;
                    cos_ptr1 += 8;
                    sin_ptr1 += 8;
                    outptr0 += 8;
                    outptr1 += 8;
                }
                for (; j < half; j++)
                {
                    const float x0 = (float)*ptr0++;
                    const float x1 = (float)*ptr1++;
                    *outptr0++ = (__fp16)(x0 * (float)*cos_ptr++ - x1 * (float)*sin_ptr++);
                    *outptr1++ = (__fp16)(x0 * (float)*sin_ptr1++ + x1 * (float)*cos_ptr1++);
                }
            }
        }
    }

#else
    (void)bottom_blob;
    (void)cos_cache;
    (void)sin_cache;
    (void)top_blob;
    (void)interleaved;
    (void)opt;
#endif
}
