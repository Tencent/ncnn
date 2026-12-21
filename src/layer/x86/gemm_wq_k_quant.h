// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_AVX512VNNI && __AVX512F__ && !__AVX512VNNI__
void gemm_transB_k_quant_int8_avx512vnni(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int weight_bits, int output_transpose, float alpha, float beta, int nT);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXVNNI && __AVX__ && !__AVX512F__ && !__AVXVNNI__ && !__AVX512VNNI__
void gemm_transB_k_quant_int8_avxvnni(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int weight_bits, int output_transpose, float alpha, float beta, int nT);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVXVNNI__ && !__AVX512VNNI__
void gemm_transB_k_quant_int8_avx2(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int weight_bits, int output_transpose, float alpha, float beta, int nT);
#endif

static inline int dot_k_quant_int8(const signed char* a, const signed char* b, int n)
{
#if __SSE2__
    __m128i _sum = _mm_setzero_si128();
    for (int i = 0; i < n; i += 16)
    {
        __m128i _a = _mm_loadu_si128((const __m128i*)(a + i));
        __m128i _b = _mm_loadu_si128((const __m128i*)(b + i));
#if __SSSE3__
        // only q6_k subblocks have signed codes
        if (n == 16)
        {
            _a = _mm_sign_epi8(_a, _b);
            _b = _mm_abs_epi8(_b);
        }
#if __AVX512VNNI__ || __AVXVNNI__
        _sum = _mm_comp_dpbusd_epi32(_sum, _b, _a);
#else
        __m128i _s = _mm_maddubs_epi16(_b, _a);
        _sum = _mm_add_epi32(_sum, _mm_madd_epi16(_s, _mm_set1_epi16(1)));
#endif
#else // __SSSE3__
        __m128i _al = _mm_srai_epi16(_mm_unpacklo_epi8(_a, _a), 8);
        __m128i _ah = _mm_srai_epi16(_mm_unpackhi_epi8(_a, _a), 8);
        __m128i _bl = _mm_srai_epi16(_mm_unpacklo_epi8(_b, _b), 8);
        __m128i _bh = _mm_srai_epi16(_mm_unpackhi_epi8(_b, _b), 8);
        _sum = _mm_add_epi32(_sum, _mm_madd_epi16(_al, _bl));
        _sum = _mm_add_epi32(_sum, _mm_madd_epi16(_ah, _bh));
#endif
    }
    return _mm_reduce_add_epi32(_sum);
#else
    int sum = 0;
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
#endif
}

static void gemm_transB_k_quant_int8(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int weight_bits, int output_transpose, float alpha, float beta, int nT)
{
#if NCNN_RUNTIME_CPU && NCNN_AVX512VNNI && __AVX512F__ && !__AVX512VNNI__
    if (ncnn::cpu_support_x86_avx512_vnni())
    {
        gemm_transB_k_quant_int8_avx512vnni(A_int8, A_descales, A_sums, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, weight_bits, output_transpose, alpha, beta, nT);
        return;
    }
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXVNNI && __AVX__ && !__AVX512F__ && !__AVXVNNI__ && !__AVX512VNNI__
    if (ncnn::cpu_support_x86_avx_vnni())
    {
        gemm_transB_k_quant_int8_avxvnni(A_int8, A_descales, A_sums, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, weight_bits, output_transpose, alpha, beta, nT);
        return;
    }
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVXVNNI__ && !__AVX512VNNI__
    if (ncnn::cpu_support_x86_avx2())
    {
        gemm_transB_k_quant_int8_avx2(A_int8, A_descales, A_sums, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, weight_bits, output_transpose, alpha, beta, nT);
        return;
    }
#endif

    const int M = A_int8.h;
    const int N = B.h;
    const int K = A_int8.w;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

    #pragma omp parallel for num_threads(nT)
    for (int j = 0; j < N; j++)
    {
        const float* descales = B_descales.row(j);
        for (int i = 0; i < M; i += 8)
        {
            const int max_ii = std::min(M - i, 8);
            float sum[8] = {0.f};
            const unsigned char* ptr = B.row<const unsigned char>(j);
            if (weight_bits == 4)
            {
                const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                for (int k = 0; k < K; k += 32)
                {
                    const int g = k / 256;
                    const float d = descales[g * 2] * scales[0];
                    const float m = descales[g * 2 + 1] * scales[1];
                    scales += 2;

#if __AVX2__
                    __m256i _p = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)ptr));
                    __m256i _b = _mm256_and_si256(_mm256_or_si256(_p, _mm256_slli_epi16(_p, 4)), _mm256_set1_epi8(15));
#else
                    signed char b[32];
#if __SSE2__
                    __m128i _p = _mm_loadu_si128((const __m128i*)ptr);
                    __m128i _lo = _mm_and_si128(_p, _mm_set1_epi8(15));
                    __m128i _hi = _mm_and_si128(_mm_srli_epi16(_p, 4), _mm_set1_epi8(15));
                    _mm_storeu_si128((__m128i*)b, _mm_unpacklo_epi8(_lo, _hi));
                    _mm_storeu_si128((__m128i*)(b + 16), _mm_unpackhi_epi8(_lo, _hi));
#else
                    for (int t = 0; t < 16; t++)
                    {
                        b[t * 2] = ptr[t] & 15;
                        b[t * 2 + 1] = ptr[t] >> 4;
                    }
#endif
#endif // __AVX2__
                    ptr += 16;
                    for (int ii = 0; ii < max_ii; ii++)
                    {
                        const signed char* pA = A_int8.row<const signed char>(i + ii) + k;
                        const int asum = A_sums.row<const int>(i + ii)[k / 32];
#if __AVX2__
                        __m256i _a = _mm256_loadu_si256((const __m256i*)pA);
#if __AVX512VNNI__ || __AVXVNNI__
                        __m256i _s = _mm256_comp_dpbusd_epi32(_mm256_setzero_si256(), _b, _a);
#else
                        __m256i _s = _mm256_madd_epi16(_mm256_maddubs_epi16(_b, _a), _mm256_set1_epi16(1));
#endif
                        const int dot = _mm_reduce_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(_s), _mm256_extracti128_si256(_s, 1)));
#else
                        const int dot = dot_k_quant_int8(pA, b, 32);
#endif
                        sum[ii] += (dot * d - asum * m) * A_descales.row(i + ii)[g];
                    }
                }
            }
            else
            {
                const signed char* scales = B_rel_scales.row<const signed char>(j);
                for (int k = 0; k < K; k += 16)
                {
                    const int g = k / 256;
                    const float d = descales[g] * *scales++;

                    signed char b[16];
                    for (int t = 0; t < 16; t += 4)
                    {
                        const uint32_t v = unpack_int6x4(ptr);
                        b[t] = (signed char)v;
                        b[t + 1] = (signed char)(v >> 8);
                        b[t + 2] = (signed char)(v >> 16);
                        b[t + 3] = (signed char)(v >> 24);
                        ptr += 3;
                    }
                    for (int ii = 0; ii < max_ii; ii++)
                    {
                        const signed char* pA = A_int8.row<const signed char>(i + ii) + k;
                        sum[ii] += dot_k_quant_int8(pA, b, 16) * d * A_descales.row(i + ii)[g];
                    }
                }
            }

            for (int ii = 0; ii < max_ii; ii++)
            {
                float c = 0.f;
                if (broadcast_type_C == 0)
                    c = C[0];
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    c = C[i + ii];
                if (broadcast_type_C == 3)
                    c = C.row(i + ii)[j];
                if (broadcast_type_C == 4)
                    c = C[j];

                const size_t offset = output_transpose ? j * out_hstep + i + ii : (i + ii) * out_hstep + j;
                top_blob[offset] = (sum[ii] + beta * c) * alpha;
            }
        }
    }
}
