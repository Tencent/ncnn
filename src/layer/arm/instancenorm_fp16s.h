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
    const float inv_elemcount = 1.f / elemcount;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

        float32x4_t _sum0 = vdupq_n_f32(0.f);
        float32x4_t _sum1 = vdupq_n_f32(0.f);
        float sum = 0.f;
        {
            const __fp16* ptr0 = ptr;

            float32x4_t _sum2 = vdupq_n_f32(0.f);
            float32x4_t _sum3 = vdupq_n_f32(0.f);
            int i = 0;
            for (; i + 15 < size; i += 16)
            {
                float16x8_t _p01 = vld1q_f16(ptr0);
                float16x8_t _p23 = vld1q_f16(ptr0 + 8);
                _sum0 = vaddq_f32(_sum0, vcvt_f32_f16(vget_low_f16(_p01)));
                _sum1 = vaddq_f32(_sum1, vcvt_f32_f16(vget_high_f16(_p01)));
                _sum2 = vaddq_f32(_sum2, vcvt_f32_f16(vget_low_f16(_p23)));
                _sum3 = vaddq_f32(_sum3, vcvt_f32_f16(vget_high_f16(_p23)));
                ptr0 += 16;
            }
            _sum0 = vaddq_f32(_sum0, _sum2);
            _sum1 = vaddq_f32(_sum1, _sum3);

            for (; i + 7 < size; i += 8)
            {
                float16x8_t _p = vld1q_f16(ptr0);
                float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
                float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
                _sum0 = vaddq_f32(_sum0, _p0);
                _sum1 = vaddq_f32(_sum1, _p1);
                ptr0 += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr0));
                _sum0 = vaddq_f32(_sum0, _p);
                ptr0 += 4;
            }
            for (; i < size; i++)
            {
                sum += (float)ptr0[0];
                ptr0++;
            }
        }

        // keep the residual fused when correcting reciprocal rounding
        float32x4_t _elemcount = vdupq_n_f32((float)elemcount);
        float32x4_t _mean0 = vdupq_n_f32(0.f);
        float32x4_t _mean1 = vdupq_n_f32(0.f);
        float mean = 0.f;
        if (elempack == 8)
        {
            _mean0 = vmulq_n_f32(_sum0, inv_elemcount);
            _mean1 = vmulq_n_f32(_sum1, inv_elemcount);
            _mean0 = vfmaq_n_f32(_mean0, vfmsq_f32(_sum0, _mean0, _elemcount), inv_elemcount);
            _mean1 = vfmaq_n_f32(_mean1, vfmsq_f32(_sum1, _mean1, _elemcount), inv_elemcount);
        }
        if (elempack == 4)
        {
            _sum0 = vaddq_f32(_sum0, _sum1);

            _mean0 = vmulq_n_f32(_sum0, inv_elemcount);
            _mean0 = vfmaq_n_f32(_mean0, vfmsq_f32(_sum0, _mean0, _elemcount), inv_elemcount);
            _mean1 = _mean0;
        }
        if (elempack == 1)
        {
            _sum0 = vaddq_f32(_sum0, _sum1);
            sum += vaddvq_f32(_sum0);

            _sum0 = vdupq_n_f32(sum);
            _mean0 = vmulq_n_f32(_sum0, inv_elemcount);
            _mean0 = vfmaq_n_f32(_mean0, vfmsq_f32(_sum0, _mean0, _elemcount), inv_elemcount);
            _mean1 = _mean0;
            mean = vgetq_lane_f32(_mean0, 0);
        }

        float32x4_t _sqsum0 = vdupq_n_f32(0.f);
        float32x4_t _sqsum1 = vdupq_n_f32(0.f);
        float sqsum = 0.f;
        {
            const __fp16* ptr0 = ptr;

            int i = 0;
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
