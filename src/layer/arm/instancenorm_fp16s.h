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
    const int block_size = 1024;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

        // accumulate around a per-channel shift to preserve constant channels
        float32x4_t _shift0 = elempack == 1 ? vdupq_n_f32((float)ptr[0]) : vcvt_f32_f16(vld1_f16(ptr));
        float32x4_t _shift1 = elempack == 8 ? vcvt_f32_f16(vld1_f16(ptr + 4)) : _shift0;

        float32x4_t _sum0 = vdupq_n_f32(0.f);
        float32x4_t _sum1 = vdupq_n_f32(0.f);
        float sum = 0.f;
        {
            const __fp16* ptr0 = ptr;

            int i = 0;
            for (; i + 15 < size;)
            {
                // limit the length of each accumulation chain
                const int n = std::min((size - i) / 16, block_size / 16);
                const int end = i + n * 16;
                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);
                for (; i < end; i += 16)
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

                // use the first full block mean so a single outlier does not bias the shift
                if (i == block_size)
                {
                    if (elempack == 8)
                    {
                        _shift0 = vmulq_n_f32(_s0, 8.f / block_size);
                        _shift1 = vmulq_n_f32(_s1, 8.f / block_size);
                    }
                    else
                    {
                        _shift0 = vaddq_f32(_s0, _s1);
                        if (elempack == 1)
                            _shift0 = vdupq_n_f32(vaddvq_f32(_shift0) / block_size);
                        else
                            _shift0 = vmulq_n_f32(_shift0, 4.f / block_size);
                        _shift1 = _shift0;
                    }
                }

                _sum0 = vaddq_f32(_sum0, vfmsq_n_f32(_s0, _shift0, n * 2));
                _sum1 = vaddq_f32(_sum1, vfmsq_n_f32(_s1, _shift1, n * 2));
            }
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
                sum += (float)ptr0[0] - vgetq_lane_f32(_shift0, 0);
                ptr0++;
            }
        }

        if (elempack != 8)
        {
            _sum0 = vaddq_f32(_sum0, _sum1);
            if (elempack == 1)
                _sum0 = vdupq_n_f32(sum + vaddvq_f32(_sum0));
        }

        float32x4_t _mean0 = vfmaq_n_f32(_shift0, _sum0, inv_elemcount);
        float32x4_t _mean1 = elempack == 8 ? vfmaq_n_f32(_shift1, _sum1, inv_elemcount) : _mean0;

        float32x4_t _sqsum0 = vdupq_n_f32(0.f);
        float32x4_t _sqsum1 = vdupq_n_f32(0.f);
        float sqsum = 0.f;
        {
            const __fp16* ptr0 = ptr;

            int i = 0;
            for (; i + 15 < size;)
            {
                const int n = std::min((size - i) / 16, block_size / 16);
                const int end = i + n * 16;
                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);
                for (; i < end; i += 16)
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
                float v = (float)ptr0[0] - vgetq_lane_f32(_mean0, 0);
                sqsum += v * v;
                ptr0++;
            }
        }

        if (elempack != 8)
        {
            _sqsum0 = vaddq_f32(_sqsum0, _sqsum1);
            if (elempack == 1)
                _sqsum0 = vdupq_n_f32(sqsum + vaddvq_f32(_sqsum0));
        }

        float32x4_t _var0 = vfmaq_n_f32(vdupq_n_f32(eps), _sqsum0, inv_elemcount);
        float32x4_t _a0 = vrsqrteq_f32(_var0);
        _a0 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var0, _a0), _a0), _a0);
        _a0 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var0, _a0), _a0), _a0);
        float32x4_t _b0 = vdupq_n_f32(0.f);
        if (affine)
        {
            float32x4_t _gamma = elempack == 1 ? vdupq_n_f32(gamma_data[q]) : vld1q_f32((const float*)gamma_data + q * elempack);
            _a0 = vmulq_f32(_a0, _gamma);
            _b0 = elempack == 1 ? vdupq_n_f32(beta_data[q]) : vld1q_f32((const float*)beta_data + q * elempack);
        }

        float32x4_t _a1 = _a0;
        float32x4_t _b1 = _b0;
        if (elempack == 8)
        {
            float32x4_t _var1 = vfmaq_n_f32(vdupq_n_f32(eps), _sqsum1, inv_elemcount);
            _a1 = vrsqrteq_f32(_var1);
            _a1 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var1, _a1), _a1), _a1);
            _a1 = vmulq_f32(vrsqrtsq_f32(vmulq_f32(_var1, _a1), _a1), _a1);
            if (affine)
            {
                _a1 = vmulq_f32(_a1, vld1q_f32((const float*)gamma_data + q * 8 + 4));
                _b1 = vld1q_f32((const float*)beta_data + q * 8 + 4);
            }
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
            float v = (float)ptr[0] - vgetq_lane_f32(_mean0, 0);
            ptr[0] = (__fp16)(v * vgetq_lane_f32(_a0, 0) + vgetq_lane_f32(_b0, 0));
            ptr++;
        }
    }

    return 0;
#else
    return instancenorm_fp16s_asimdhp(bottom_top_blob, eps, affine, gamma_data, beta_data, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
}
