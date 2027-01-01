// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
void layernorm_fma(float* ptr, const float* gamma_ptr, const float* beta_ptr, float eps, int elemcount, int elempack);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
void layernorm_fma4(float* ptr, const float* gamma_ptr, const float* beta_ptr, float eps, int elemcount, int elempack);
#endif

#include "layernorm_constant.h"

template<int elempack>
static void layernorm_impl(float* ptr, const float* gamma_ptr, const float* beta_ptr, float eps, int elemcount);

static void layernorm(float* ptr, const float* gamma_ptr, const float* beta_ptr, float eps, int elemcount, int elempack)
{
#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma())
    {
        layernorm_fma(ptr, gamma_ptr, beta_ptr, eps, elemcount, elempack);
        return;
    }
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma4())
    {
        layernorm_fma4(ptr, gamma_ptr, beta_ptr, eps, elemcount, elempack);
        return;
    }
#endif

    // Specialize the loops once per row so short rows avoid repeated pack checks.
#if __AVX512F__
    if (elempack == 16)
        return layernorm_impl<16>(ptr, gamma_ptr, beta_ptr, eps, elemcount);
#endif // __AVX512F__
#if __AVX__
    if (elempack == 8)
        return layernorm_impl<8>(ptr, gamma_ptr, beta_ptr, eps, elemcount);
#endif // __AVX__
#if __SSE2__
    if (elempack == 4)
        return layernorm_impl<4>(ptr, gamma_ptr, beta_ptr, eps, elemcount);
#endif // __SSE2__
    if (elempack == 1)
        layernorm_impl<1>(ptr, gamma_ptr, beta_ptr, eps, elemcount);
}

template<int elempack>
static void layernorm_impl(float* ptr, const float* gamma_ptr, const float* beta_ptr, float eps, int elemcount)
{
    if (layernorm_constant(ptr, beta_ptr, eps, elemcount, elempack))
        return;

    const int size = elemcount * elempack;
    const double inv_count = 1.0 / elemcount;

    // Accumulate the mean in double precision. Rounding a long fp32 sum
    // before division can shift the mean even when the result fits in fp32.
#if __SSE2__
#if __AVX__
#if __AVX512F__
    __m512 _mean_avx512 = _mm512_set1_ps(0.f);
#endif // __AVX512F__
    __m256 _mean_avx = _mm256_set1_ps(0.f);
#endif // __AVX__
    __m128 _mean = _mm_set1_ps(0.f);
#endif // __SSE2__
    float mean = 0.f;
    {
        int i = 0;
#if __SSE2__
        __m128d _sum0 = _mm_setzero_pd();
        __m128d _sum1 = _mm_setzero_pd();
#if __AVX__
        __m256d _sum0_avx = _mm256_setzero_pd();
        __m256d _sum1_avx = _mm256_setzero_pd();
#if __AVX512F__
        __m512d _sum0_avx512 = _mm512_setzero_pd();
        __m512d _sum1_avx512 = _mm512_setzero_pd();
        __m512d _sum2_avx512 = _mm512_setzero_pd();
        __m512d _sum3_avx512 = _mm512_setzero_pd();
        for (; i + 31 < size; i += 32)
        {
            _sum0_avx512 = _mm512_add_pd(_sum0_avx512, _mm512_cvtps_pd(_mm256_loadu_ps(ptr + i)));
            _sum1_avx512 = _mm512_add_pd(_sum1_avx512, _mm512_cvtps_pd(_mm256_loadu_ps(ptr + i + 8)));
            _sum2_avx512 = _mm512_add_pd(_sum2_avx512, _mm512_cvtps_pd(_mm256_loadu_ps(ptr + i + 16)));
            _sum3_avx512 = _mm512_add_pd(_sum3_avx512, _mm512_cvtps_pd(_mm256_loadu_ps(ptr + i + 24)));
        }
        for (; i + 15 < size; i += 16)
        {
            _sum0_avx512 = _mm512_add_pd(_sum0_avx512, _mm512_cvtps_pd(_mm256_loadu_ps(ptr + i)));
            _sum1_avx512 = _mm512_add_pd(_sum1_avx512, _mm512_cvtps_pd(_mm256_loadu_ps(ptr + i + 8)));
        }
        _sum0_avx512 = _mm512_add_pd(_sum0_avx512, _sum2_avx512);
        _sum1_avx512 = _mm512_add_pd(_sum1_avx512, _sum3_avx512);
        if (elempack == 16)
        {
            const __m512d _inv_count = _mm512_set1_pd(inv_count);
            __m256 _mean0 = _mm512_cvtpd_ps(_mm512_mul_pd(_sum0_avx512, _inv_count));
            __m256 _mean1 = _mm512_cvtpd_ps(_mm512_mul_pd(_sum1_avx512, _inv_count));
            _mean_avx512 = combine8x2_ps(_mean0, _mean1);
        }
        else
        {
            __m512d _sum = _mm512_add_pd(_sum0_avx512, _sum1_avx512);
            _sum0_avx = _mm512_castpd512_pd256(_sum);
            _sum1_avx = _mm512_extractf64x4_pd(_sum, 1);
        }
#endif // __AVX512F__
        for (; i + 7 < size; i += 8)
        {
            _sum0_avx = _mm256_add_pd(_sum0_avx, _mm256_cvtps_pd(_mm_loadu_ps(ptr + i)));
            _sum1_avx = _mm256_add_pd(_sum1_avx, _mm256_cvtps_pd(_mm_loadu_ps(ptr + i + 4)));
        }
        if (elempack == 8)
        {
            const __m256d _inv_count = _mm256_set1_pd(inv_count);
            __m128 _mean0 = _mm256_cvtpd_ps(_mm256_mul_pd(_sum0_avx, _inv_count));
            __m128 _mean1 = _mm256_cvtpd_ps(_mm256_mul_pd(_sum1_avx, _inv_count));
            _mean_avx = combine4x2_ps(_mean0, _mean1);
#if __AVX512F__
            _mean_avx512 = combine8x2_ps(_mean_avx, _mean_avx);
#endif // __AVX512F__
        }
        if (elempack < 8)
        {
            __m256d _sum = _mm256_add_pd(_sum0_avx, _sum1_avx);
            _sum0 = _mm256_castpd256_pd128(_sum);
            _sum1 = _mm256_extractf128_pd(_sum, 1);
        }
#endif // __AVX__
        for (; i + 3 < size; i += 4)
        {
            __m128 _p = _mm_loadu_ps(ptr + i);
            _sum0 = _mm_add_pd(_sum0, _mm_cvtps_pd(_p));
            _sum1 = _mm_add_pd(_sum1, _mm_cvtps_pd(_mm_movehl_ps(_p, _p)));
        }
        if (elempack == 4)
        {
            const __m128d _inv_count = _mm_set1_pd(inv_count);
            __m128 _mean0 = _mm_cvtpd_ps(_mm_mul_pd(_sum0, _inv_count));
            __m128 _mean1 = _mm_cvtpd_ps(_mm_mul_pd(_sum1, _inv_count));
            _mean = _mm_movelh_ps(_mean0, _mean1);
#if __AVX__
            _mean_avx = combine4x2_ps(_mean, _mean);
#if __AVX512F__
            _mean_avx512 = combine8x2_ps(_mean_avx, _mean_avx);
#endif // __AVX512F__
#endif // __AVX__
        }
#endif // __SSE2__
        if (elempack == 1)
        {
            double sum = 0.0;
#if __SSE2__
            __m128d _sum = _mm_add_pd(_sum0, _sum1);
            sum = _mm_cvtsd_f64(_mm_add_sd(_sum, _mm_unpackhi_pd(_sum, _sum)));
#endif // __SSE2__
            for (; i < size; i++)
                sum += ptr[i];
            mean = (float)(sum * inv_count);
#if __SSE2__
            _mean = _mm_set1_ps(mean);
#if __AVX__
            _mean_avx = combine4x2_ps(_mean, _mean);
#if __AVX512F__
            _mean_avx512 = combine8x2_ps(_mean_avx, _mean_avx);
#endif // __AVX512F__
#endif // __AVX__
#endif // __SSE2__
        }
    }

#if __SSE2__
#if __AVX__
#if __AVX512F__
    __m512 _var_avx512 = _mm512_set1_ps(0.f);
#endif // __AVX512F__
    __m256 _var_avx = _mm256_set1_ps(0.f);
#endif // __AVX__
    __m128 _var = _mm_set1_ps(0.f);
#endif // __SSE2__
    float var = 0.f;
    {
        const float* ptr0 = ptr;

        int i = 0;
#if __SSE2__
#if __AVX__
        // Use four independent sums to avoid a single chain of dependent FMAs.
#if __AVX512F__
        __m512 _sum[4] = {};
        for (; i + 63 < size; i += 64)
        {
            for (int k = 0; k < 4; k++)
            {
                __m512 _p = _mm512_sub_ps(_mm512_loadu_ps(ptr0 + k * 16), _mean_avx512);
                _sum[k] = _mm512_fmadd_ps(_p, _p, _sum[k]);
            }
            ptr0 += 64;
        }
        for (; i + 15 < size; i += 16)
        {
            __m512 _p = _mm512_loadu_ps(ptr0);
            _p = _mm512_sub_ps(_p, _mean_avx512);
            _var_avx512 = _mm512_fmadd_ps(_p, _p, _var_avx512);
            ptr0 += 16;
        }
        __m512 _sum01 = _mm512_add_ps(_sum[0], _sum[1]);
        __m512 _sum23 = _mm512_add_ps(_sum[2], _sum[3]);
        _var_avx512 = _mm512_add_ps(_var_avx512, _mm512_add_ps(_sum01, _sum23));
#else
        __m256 _sum[4] = {};
        for (; i + 31 < size; i += 32)
        {
            for (int k = 0; k < 4; k++)
            {
                __m256 _p = _mm256_sub_ps(_mm256_loadu_ps(ptr0 + k * 8), _mean_avx);
                _sum[k] = _mm256_comp_fmadd_ps(_p, _p, _sum[k]);
            }
            ptr0 += 32;
        }
#endif // __AVX512F__
        for (; i + 7 < size; i += 8)
        {
            __m256 _p = _mm256_loadu_ps(ptr0);
            _p = _mm256_sub_ps(_p, _mean_avx);
            _var_avx = _mm256_comp_fmadd_ps(_p, _p, _var_avx);
            ptr0 += 8;
        }
#if !__AVX512F__
        __m256 _sum01 = _mm256_add_ps(_sum[0], _sum[1]);
        __m256 _sum23 = _mm256_add_ps(_sum[2], _sum[3]);
        _var_avx = _mm256_add_ps(_var_avx, _mm256_add_ps(_sum01, _sum23));
#endif // !__AVX512F__
#endif // __AVX__
        for (; i + 3 < size; i += 4)
        {
            __m128 _p = _mm_loadu_ps(ptr0);
            _p = _mm_sub_ps(_p, _mean);
            _var = _mm_comp_fmadd_ps(_p, _p, _var);
            ptr0 += 4;
        }
#endif // __SSE2__
        for (; i < size; i++)
        {
            float v = ptr0[0] - mean;
            var += v * v;
            ptr0++;
        }
    }

    // Fold the partial sums down to the output packing width.
#if __SSE2__
#if __AVX__
#if __AVX512F__
    if (elempack == 16)
    {
        __m512 _eps = _mm512_set1_ps(eps);
        _var_avx512 = _mm512_mul_ps(_var_avx512, _mm512_set1_ps((float)inv_count));
        _var_avx512 = _mm512_add_ps(_var_avx512, _eps);
        _var_avx512 = _mm512_comp_rsqrt_ps(_var_avx512);
    }
    else
    {
        __m256 _var0 = _mm512_castps512_ps256(_var_avx512);
        __m256 _var1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(_var_avx512), 1));
        _var_avx = _mm256_add_ps(_var_avx, _mm256_add_ps(_var0, _var1));
    }
#endif // __AVX512F__
    if (elempack == 8)
    {
        __m256 _eps = _mm256_set1_ps(eps);
        _var_avx = _mm256_mul_ps(_var_avx, _mm256_set1_ps((float)inv_count));
        _var_avx = _mm256_add_ps(_var_avx, _eps);
        _var_avx = _mm256_comp_rsqrt_ps(_var_avx);
#if __AVX512F__
        _var_avx512 = combine8x2_ps(_var_avx, _var_avx);
#endif // __AVX512F__
    }
    if (elempack < 8)
    {
        __m128 _var0 = _mm256_castps256_ps128(_var_avx);
        __m128 _var1 = _mm256_extractf128_ps(_var_avx, 1);
        _var = _mm_add_ps(_var, _mm_add_ps(_var0, _var1));
    }
#endif // __AVX__
    if (elempack == 4)
    {
        __m128 _eps = _mm_set1_ps(eps);
        _var = _mm_mul_ps(_var, _mm_set1_ps((float)inv_count));
        _var = _mm_add_ps(_var, _eps);
        _var = _mm_comp_rsqrt_ps(_var);
#if __AVX__
        _var_avx = combine4x2_ps(_var, _var);
#if __AVX512F__
        _var_avx512 = combine8x2_ps(_var_avx, _var_avx);
#endif // __AVX512F__
#endif // __AVX__
    }
#endif // __SSE2__
    if (elempack == 1)
    {
#if __SSE2__
        var += _mm_reduce_add_ps(_var);
#endif // __SSE2__

        var = 1.f / sqrtf(var * (float)inv_count + eps);
#if __SSE2__
        _var = _mm_set1_ps(var);
#if __AVX__
        _var_avx = combine4x2_ps(_var, _var);
#if __AVX512F__
        _var_avx512 = combine8x2_ps(_var_avx, _var_avx);
#endif // __AVX512F__
#endif // __AVX__
#endif // __SSE2__
    }

    if (gamma_ptr && beta_ptr)
    {
        int i = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
        if (elempack == 16)
        {
            for (; i + 15 < size; i += 16)
            {
                __m512 _p = _mm512_loadu_ps(ptr);
                __m512 _gamma = _mm512_set1_ps(gamma_ptr[0]);
                __m512 _beta = _mm512_set1_ps(beta_ptr[0]);
                _p = _mm512_mul_ps(_mm512_sub_ps(_p, _mean_avx512), _var_avx512);
                _p = _mm512_fmadd_ps(_p, _gamma, _beta);
                _mm512_storeu_ps(ptr, _p);
                ptr += 16;
                gamma_ptr += 1;
                beta_ptr += 1;
            }
        }
#endif // __AVX512F__
        if (elempack == 8)
        {
#if __AVX512F__
            for (; i + 15 < size; i += 16)
            {
                __m512 _p = _mm512_loadu_ps(ptr);
                __m256 _gamma0 = _mm256_set1_ps(gamma_ptr[0]);
                __m256 _gamma1 = _mm256_set1_ps(gamma_ptr[1]);
                __m512 _gamma = combine8x2_ps(_gamma0, _gamma1);
                __m256 _beta0 = _mm256_set1_ps(beta_ptr[0]);
                __m256 _beta1 = _mm256_set1_ps(beta_ptr[1]);
                __m512 _beta = combine8x2_ps(_beta0, _beta1);
                _p = _mm512_mul_ps(_mm512_sub_ps(_p, _mean_avx512), _var_avx512);
                _p = _mm512_fmadd_ps(_p, _gamma, _beta);
                _mm512_storeu_ps(ptr, _p);
                ptr += 16;
                gamma_ptr += 2;
                beta_ptr += 2;
            }
#endif // __AVX512F__
            for (; i + 7 < size; i += 8)
            {
                __m256 _p = _mm256_loadu_ps(ptr);
                __m256 _gamma = _mm256_set1_ps(gamma_ptr[0]);
                __m256 _beta = _mm256_set1_ps(beta_ptr[0]);
                _p = _mm256_mul_ps(_mm256_sub_ps(_p, _mean_avx), _var_avx);
                _p = _mm256_comp_fmadd_ps(_p, _gamma, _beta);
                _mm256_storeu_ps(ptr, _p);
                ptr += 8;
                gamma_ptr += 1;
                beta_ptr += 1;
            }
        }
#endif // __AVX__
        if (elempack == 4)
        {
#if __AVX__
#if __AVX512F__
            for (; i + 15 < size; i += 16)
            {
                __m512 _p = _mm512_loadu_ps(ptr);
                __m128 _gamma0 = _mm_set1_ps(gamma_ptr[0]);
                __m128 _gamma1 = _mm_set1_ps(gamma_ptr[1]);
                __m128 _gamma2 = _mm_set1_ps(gamma_ptr[2]);
                __m128 _gamma3 = _mm_set1_ps(gamma_ptr[3]);
                __m512 _gamma = combine4x4_ps(_gamma0, _gamma1, _gamma2, _gamma3);
                __m128 _beta0 = _mm_set1_ps(beta_ptr[0]);
                __m128 _beta1 = _mm_set1_ps(beta_ptr[1]);
                __m128 _beta2 = _mm_set1_ps(beta_ptr[2]);
                __m128 _beta3 = _mm_set1_ps(beta_ptr[3]);
                __m512 _beta = combine4x4_ps(_beta0, _beta1, _beta2, _beta3);
                _p = _mm512_mul_ps(_mm512_sub_ps(_p, _mean_avx512), _var_avx512);
                _p = _mm512_fmadd_ps(_p, _gamma, _beta);
                _mm512_storeu_ps(ptr, _p);
                ptr += 16;
                gamma_ptr += 4;
                beta_ptr += 4;
            }
#endif // __AVX512F__
            for (; i + 7 < size; i += 8)
            {
                __m256 _p = _mm256_loadu_ps(ptr);
                __m128 _gamma0 = _mm_set1_ps(gamma_ptr[0]);
                __m128 _gamma1 = _mm_set1_ps(gamma_ptr[1]);
                __m256 _gamma = combine4x2_ps(_gamma0, _gamma1);
                __m128 _beta0 = _mm_set1_ps(beta_ptr[0]);
                __m128 _beta1 = _mm_set1_ps(beta_ptr[1]);
                __m256 _beta = combine4x2_ps(_beta0, _beta1);
                _p = _mm256_mul_ps(_mm256_sub_ps(_p, _mean_avx), _var_avx);
                _p = _mm256_comp_fmadd_ps(_p, _gamma, _beta);
                _mm256_storeu_ps(ptr, _p);
                ptr += 8;
                gamma_ptr += 2;
                beta_ptr += 2;
            }
#endif // __AVX__
            for (; i + 3 < size; i += 4)
            {
                __m128 _p = _mm_loadu_ps(ptr);
                __m128 _gamma = _mm_set1_ps(gamma_ptr[0]);
                __m128 _beta = _mm_set1_ps(beta_ptr[0]);
                _p = _mm_mul_ps(_mm_sub_ps(_p, _mean), _var);
                _p = _mm_comp_fmadd_ps(_p, _gamma, _beta);
                _mm_storeu_ps(ptr, _p);
                ptr += 4;
                gamma_ptr += 1;
                beta_ptr += 1;
            }
        }
        if (elempack == 1)
        {
#if __AVX__
#if __AVX512F__
            for (; i + 15 < size; i += 16)
            {
                __m512 _p = _mm512_loadu_ps(ptr);
                __m512 _gamma = _mm512_loadu_ps(gamma_ptr);
                __m512 _beta = _mm512_loadu_ps(beta_ptr);
                _p = _mm512_mul_ps(_mm512_sub_ps(_p, _mean_avx512), _var_avx512);
                _p = _mm512_fmadd_ps(_p, _gamma, _beta);
                _mm512_storeu_ps(ptr, _p);
                ptr += 16;
                gamma_ptr += 16;
                beta_ptr += 16;
            }
#endif // __AVX512F__
            for (; i + 7 < size; i += 8)
            {
                __m256 _p = _mm256_loadu_ps(ptr);
                __m256 _gamma = _mm256_loadu_ps(gamma_ptr);
                __m256 _beta = _mm256_loadu_ps(beta_ptr);
                _p = _mm256_mul_ps(_mm256_sub_ps(_p, _mean_avx), _var_avx);
                _p = _mm256_comp_fmadd_ps(_p, _gamma, _beta);
                _mm256_storeu_ps(ptr, _p);
                ptr += 8;
                gamma_ptr += 8;
                beta_ptr += 8;
            }
#endif // __AVX__
            for (; i + 3 < size; i += 4)
            {
                __m128 _p = _mm_loadu_ps(ptr);
                __m128 _gamma = _mm_loadu_ps(gamma_ptr);
                __m128 _beta = _mm_loadu_ps(beta_ptr);
                _p = _mm_mul_ps(_mm_sub_ps(_p, _mean), _var);
                _p = _mm_comp_fmadd_ps(_p, _gamma, _beta);
                _mm_storeu_ps(ptr, _p);
                ptr += 4;
                gamma_ptr += 4;
                beta_ptr += 4;
            }
        }
#endif // __SSE2__
        for (; i < size; i++)
        {
            ptr[0] = ((ptr[0] - mean) * var) * gamma_ptr[0] + beta_ptr[0];
            ptr++;
            gamma_ptr++;
            beta_ptr++;
        }
    }
    else
    {
        int i = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
        for (; i + 15 < size; i += 16)
        {
            __m512 _p = _mm512_loadu_ps(ptr);
            _p = _mm512_mul_ps(_mm512_sub_ps(_p, _mean_avx512), _var_avx512);
            _mm512_storeu_ps(ptr, _p);
            ptr += 16;
        }
#endif // __AVX512F__
        for (; i + 7 < size; i += 8)
        {
            __m256 _p = _mm256_loadu_ps(ptr);
            _p = _mm256_mul_ps(_mm256_sub_ps(_p, _mean_avx), _var_avx);
            _mm256_storeu_ps(ptr, _p);
            ptr += 8;
        }
#endif // __AVX__
        for (; i + 3 < size; i += 4)
        {
            __m128 _p = _mm_loadu_ps(ptr);
            _p = _mm_mul_ps(_mm_sub_ps(_p, _mean), _var);
            _mm_storeu_ps(ptr, _p);
            ptr += 4;
        }
#endif // __SSE2__
        for (; i < size; i++)
        {
            ptr[0] = (ptr[0] - mean) * var;
            ptr++;
        }
    }
}
