// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC
int instancenorm_fp16s_asimdhp(Mat& bottom_top_blob, float eps, int affine, const Mat& gamma_data, const Mat& beta_data, const Option& opt);
#endif

static int instancenorm_fp16s(Mat& bottom_top_blob, float eps, int affine, const Mat& gamma_data, const Mat& beta_data, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    const int channels = bottom_top_blob.c;
    const int elempack = bottom_top_blob.elempack;
    const int elemcount = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;
    const int size = elemcount * elempack;
    const int size16 = size / 16 * 16;
    const float inv_elemcount = 1.f / elemcount;
    const int block_size = 1024;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

        // use the first sample as the shift for short channels
        float32x4_t _shift0 = vdupq_n_f32(0.f);
        float32x4_t _shift1 = vdupq_n_f32(0.f);
        float shift = 0.f;
        if (size < block_size)
        {
            if (elempack == 8)
            {
                float16x8_t _p = vld1q_f16(ptr);
                _shift0 = vcvt_f32_f16(vget_low_f16(_p));
                _shift1 = vcvt_f32_f16(vget_high_f16(_p));
            }
            if (elempack == 4)
            {
                _shift0 = vcvt_f32_f16(vld1_f16(ptr));
                _shift1 = _shift0;
            }
            if (elempack == 1)
            {
                shift = (float)ptr[0];
                _shift0 = vdupq_n_f32(shift);
                _shift1 = _shift0;
            }
        }

        float32x4_t _sum0 = vdupq_n_f32(0.f);
        float32x4_t _sum1 = vdupq_n_f32(0.f);
        float sum = 0.f;
        {
            const __fp16* ptr0 = ptr;

            // accumulate in blocks to limit rounding error
            for (int i = 0; i < size16; i += block_size)
            {
                const int max_ii = std::min(size16 - i, block_size);

                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);
                for (int ii = 0; ii < max_ii; ii += 16)
                {
                    float16x8_t _p01 = vld1q_f16(ptr0);
                    float16x8_t _p23 = vld1q_f16(ptr0 + 8);
                    float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                    float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                    float32x4_t _p2 = vcvt_f32_f16(vget_low_f16(_p23));
                    float32x4_t _p3 = vcvt_f32_f16(vget_high_f16(_p23));
                    _s0 = vaddq_f32(_s0, _p0);
                    _s1 = vaddq_f32(_s1, _p1);
                    _s2 = vaddq_f32(_s2, _p2);
                    _s3 = vaddq_f32(_s3, _p3);
                    ptr0 += 16;
                }
                _s0 = vaddq_f32(_s0, _s2);
                _s1 = vaddq_f32(_s1, _s3);

                // use the first block mean to reduce the effect of an outlier at ptr[0]
                if (i == 0 && max_ii == block_size)
                {
                    if (elempack == 8)
                    {
                        _shift0 = vmulq_n_f32(_s0, 8.f / block_size);
                        _shift1 = vmulq_n_f32(_s1, 8.f / block_size);
                    }
                    if (elempack == 4)
                    {
                        _shift0 = vaddq_f32(_s0, _s1);
                        _shift0 = vmulq_n_f32(_shift0, 4.f / block_size);
                        _shift1 = _shift0;
                    }
                    if (elempack == 1)
                    {
                        _shift0 = vaddq_f32(_s0, _s1);
                        shift = vaddvq_f32(_shift0) / block_size;
                        _shift0 = vdupq_n_f32(shift);
                        _shift1 = _shift0;
                    }
                }

                _s0 = vfmsq_n_f32(_s0, _shift0, max_ii / 8);
                _s1 = vfmsq_n_f32(_s1, _shift1, max_ii / 8);
                _sum0 = vaddq_f32(_sum0, _s0);
                _sum1 = vaddq_f32(_sum1, _s1);
            }

            int i = size16;
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr0);
                float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
                float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
                _sum0 = vaddq_f32(_sum0, vsubq_f32(_p0, _shift0));
                _sum1 = vaddq_f32(_sum1, vsubq_f32(_p1, _shift1));
                ptr0 += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr0));
                _sum0 = vaddq_f32(_sum0, vsubq_f32(_p, _shift0));
                ptr0 += 4;
            }
            for (; i < size; i++)
            {
                sum += (float)ptr0[0] - shift;
                ptr0++;
            }
        }

        float32x4_t _mean0 = vdupq_n_f32(0.f);
        float32x4_t _mean1 = vdupq_n_f32(0.f);
        float mean = 0.f;
        if (elempack == 8)
        {
            _mean0 = vfmaq_n_f32(_shift0, _sum0, inv_elemcount);
            _mean1 = vfmaq_n_f32(_shift1, _sum1, inv_elemcount);
        }
        if (elempack == 4)
        {
            _sum0 = vaddq_f32(_sum0, _sum1);

            _mean0 = vfmaq_n_f32(_shift0, _sum0, inv_elemcount);
            _mean1 = _mean0;
        }
        if (elempack == 1)
        {
            _sum0 = vaddq_f32(_sum0, _sum1);
            sum += vaddvq_f32(_sum0);

            mean = shift + sum * inv_elemcount;
            _mean0 = vdupq_n_f32(mean);
            _mean1 = _mean0;
        }

        float32x4_t _sqsum0 = vdupq_n_f32(0.f);
        float32x4_t _sqsum1 = vdupq_n_f32(0.f);
        float sqsum = 0.f;
        {
            const __fp16* ptr0 = ptr;

            for (int i = 0; i < size16; i += block_size)
            {
                const int max_ii = std::min(size16 - i, block_size);

                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);
                for (int ii = 0; ii < max_ii; ii += 16)
                {
                    float16x8_t _p01 = vld1q_f16(ptr0);
                    float16x8_t _p23 = vld1q_f16(ptr0 + 8);
                    float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p01));
                    float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p01));
                    float32x4_t _p2 = vcvt_f32_f16(vget_low_f16(_p23));
                    float32x4_t _p3 = vcvt_f32_f16(vget_high_f16(_p23));
                    _p0 = vsubq_f32(_p0, _mean0);
                    _p1 = vsubq_f32(_p1, _mean1);
                    _p2 = vsubq_f32(_p2, _mean0);
                    _p3 = vsubq_f32(_p3, _mean1);
                    _s0 = vfmaq_f32(_s0, _p0, _p0);
                    _s1 = vfmaq_f32(_s1, _p1, _p1);
                    _s2 = vfmaq_f32(_s2, _p2, _p2);
                    _s3 = vfmaq_f32(_s3, _p3, _p3);
                    ptr0 += 16;
                }
                _sqsum0 = vaddq_f32(_sqsum0, vaddq_f32(_s0, _s2));
                _sqsum1 = vaddq_f32(_sqsum1, vaddq_f32(_s1, _s3));
            }

            int i = size16;
            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr0);
                float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
                float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
                _p0 = vsubq_f32(_p0, _mean0);
                _p1 = vsubq_f32(_p1, _mean1);
                _sqsum0 = vfmaq_f32(_sqsum0, _p0, _p0);
                _sqsum1 = vfmaq_f32(_sqsum1, _p1, _p1);
                ptr0 += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr0));
                _p = vsubq_f32(_p, _mean0);
                _sqsum0 = vfmaq_f32(_sqsum0, _p, _p);
                ptr0 += 4;
            }
            for (; i < size; i++)
            {
                float v = (float)ptr0[0] - mean;
                sqsum += v * v;
                ptr0++;
            }
        }

        float32x4_t _a0 = vdupq_n_f32(0.f);
        float32x4_t _a1 = vdupq_n_f32(0.f);
        float32x4_t _b0 = vdupq_n_f32(0.f);
        float32x4_t _b1 = vdupq_n_f32(0.f);
        float a = 0.f;
        float b = 0.f;
        if (elempack == 8)
        {
            float32x4_t _eps = vdupq_n_f32(eps);
            float32x4_t _var0 = vfmaq_n_f32(_eps, _sqsum0, inv_elemcount);
            float32x4_t _var1 = vfmaq_n_f32(_eps, _sqsum1, inv_elemcount);
            float32x4_t _rsqrt_var0 = vrsqrteq_f32(_var0);
            float32x4_t _rsqrt_var1 = vrsqrteq_f32(_var1);
            _rsqrt_var0 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var0, _rsqrt_var0), _rsqrt_var0), _rsqrt_var0);
            _rsqrt_var1 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var1, _rsqrt_var1), _rsqrt_var1), _rsqrt_var1);
            _a0 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var0, _rsqrt_var0), _rsqrt_var0), _rsqrt_var0);
            _a1 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var1, _rsqrt_var1), _rsqrt_var1), _rsqrt_var1);

            if (affine)
            {
                float32x4_t _gamma0 = vld1q_f32((const float*)gamma_data + q * 8);
                float32x4_t _gamma1 = vld1q_f32((const float*)gamma_data + q * 8 + 4);
                _a0 = vmulq_f32(_a0, _gamma0);
                _a1 = vmulq_f32(_a1, _gamma1);
                _b0 = vld1q_f32((const float*)beta_data + q * 8);
                _b1 = vld1q_f32((const float*)beta_data + q * 8 + 4);
            }
        }
        if (elempack == 4)
        {
            _sqsum0 = vaddq_f32(_sqsum0, _sqsum1);

            float32x4_t _var = vfmaq_n_f32(vdupq_n_f32(eps), _sqsum0, inv_elemcount);
            float32x4_t _rsqrt_var = vrsqrteq_f32(_var);
            _rsqrt_var = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var, _rsqrt_var), _rsqrt_var), _rsqrt_var);
            _a0 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var, _rsqrt_var), _rsqrt_var), _rsqrt_var);

            if (affine)
            {
                float32x4_t _gamma = vld1q_f32((const float*)gamma_data + q * 4);
                _a0 = vmulq_f32(_a0, _gamma);
                _b0 = vld1q_f32((const float*)beta_data + q * 4);
            }
            _a1 = _a0;
            _b1 = _b0;
        }
        if (elempack == 1)
        {
            _sqsum0 = vaddq_f32(_sqsum0, _sqsum1);
            sqsum += vaddvq_f32(_sqsum0);

            a = 1.f / sqrtf(sqsum * inv_elemcount + eps);
            if (affine)
            {
                a *= gamma_data[q];
                b = beta_data[q];
            }
            _a0 = vdupq_n_f32(a);
            _b0 = vdupq_n_f32(b);
            _a1 = _a0;
            _b1 = _b0;
        }

        // subtract the mean before scaling to retain small beta values
        int i = 0;
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
            float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
            _p0 = vsubq_f32(_p0, _mean0);
            _p1 = vsubq_f32(_p1, _mean1);
            _p0 = vfmaq_f32(_b0, _p0, _a0);
            _p1 = vfmaq_f32(_b1, _p1, _a1);
            _p = vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1));
            vst1q_f16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            _p = vsubq_f32(_p, _mean0);
            _p = vfmaq_f32(_b0, _p, _a0);
            vst1_f16(ptr, vcvt_f16_f32(_p));
            ptr += 4;
        }
        for (; i < size; i++)
        {
            float v = (float)ptr[0] - mean;
            ptr[0] = (__fp16)(v * a + b);
            ptr++;
        }
    }

    return 0;
#else
    return instancenorm_fp16s_asimdhp(bottom_top_blob, eps, affine, gamma_data, beta_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
