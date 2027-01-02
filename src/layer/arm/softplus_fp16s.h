// Copyright 2027 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#if !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC && !(__ARM_FEATURE_MVE & 2)
int softplus_fp16s_asimdhp(Mat& bottom_top_blob, const Option& opt);
#endif

static int softplus_fp16s(Mat& bottom_top_blob, const Option& opt)
{
#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);

        float32x4_t _zero = vdupq_n_f32(0.f);

        int i = 0;
#if __ARM_NEON
        for (; i + 7 < size; i += 8)
        {
            float16x8_t _p = vld1q_f16(ptr);
            float32x4_t _p0 = vcvt_f32_f16(vget_low_f16(_p));
            float32x4_t _p1 = vcvt_f32_f16(vget_high_f16(_p));
            _p0 = logaddexp_ps(_p0, _zero);
            _p1 = logaddexp_ps(_p1, _zero);
            _p = vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1));
            vst1q_f16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vcvt_f32_f16(vld1_f16(ptr));
            _p = logaddexp_ps(_p, _zero);
            vst1_f16(ptr, vcvt_f16_f32(_p));
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = half2float(vldrhq_u32((const unsigned short*)ptr));
            _p = logaddexp_ps(_p, _zero);
            vstrhq_p_u32((unsigned short*)ptr, float2half(_p), _mask);
            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            float v = (float)*ptr;
            if (v > 0)
                v = v + logf(1.f + expf(-v));
            else
                v = logf(1.f + expf(v));
            *ptr = (__fp16)v;

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
#else
    return softplus_fp16s_asimdhp(bottom_top_blob, opt);
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC || (__ARM_FEATURE_MVE & 2)
}
