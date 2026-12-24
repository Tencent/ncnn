// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_AVX512VNNI && __AVX512F__ && !__AVX512VNNI__
int gemm_BT_x86_k_quant_int8_avx512vnni(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits, int transA, int output_transpose, float alpha, float beta, const Option& opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXVNNI && __AVX__ && !__AVX512F__ && !__AVXVNNI__ && !__AVX512VNNI__
int gemm_BT_x86_k_quant_int8_avxvnni(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits, int transA, int output_transpose, float alpha, float beta, const Option& opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVXVNNI__ && !__AVX512VNNI__
int gemm_BT_x86_k_quant_int8_avx2(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits, int transA, int output_transpose, float alpha, float beta, const Option& opt);
#endif

static inline void unpack_int6x16(const unsigned char* ptr, signed char* outptr)
{
#if __SSSE3__
    __m128i _p = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)ptr), _mm_castps_si128(_mm_load_ss((const float*)(ptr + 8))));
    __m128i _x = _mm_shuffle_epi8(_p, _mm_setr_epi8(0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6));
    __m128i _y = _mm_shuffle_epi8(_p, _mm_setr_epi8(6, 7, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12));
    // move the sign bit of each six-bit code to bit 15
    __m128i _mul = _mm_setr_epi16(1024, 16, 64, 256, 1024, 16, 64, 256);
    _x = _mm_srai_epi16(_mm_mullo_epi16(_x, _mul), 10);
    _y = _mm_srai_epi16(_mm_mullo_epi16(_y, _mul), 10);
    _mm_storeu_si128((__m128i*)outptr, _mm_packs_epi16(_x, _y));
#else
    for (int t = 0; t < 16; t += 4)
    {
        const uint32_t v = unpack_int6x4(ptr);
        outptr[t] = (signed char)v;
        outptr[t + 1] = (signed char)(v >> 8);
        outptr[t + 2] = (signed char)(v >> 16);
        outptr[t + 3] = (signed char)(v >> 24);
        ptr += 3;
    }
#endif // __SSSE3__
}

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

static void quantize_A_tile_k_quant_int8(const Mat& A, Mat& A_int8, Mat& A_descales, Mat& A_sums, int i, int rows, int K, int transA, int weight_bits)
{
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
    for (int r = 0; r < rows; r++)
    {
        for (int k = 0; k < K; k += 256)
        {
            const int max_kk = std::min(K - k, 256);
            float tmp[256];
            const float* ptr = tmp;
            if (transA)
            {
                for (int kk = 0; kk < max_kk; kk++)
                    tmp[kk] = A[(k + kk) * A_hstep + i + r];
            }
            else
            {
                ptr = (const float*)A + (i + r) * A_hstep + k;
            }

            float absmax = 0.f;
            for (int kk = 0; kk < max_kk; kk++)
                absmax = std::max(absmax, fabsf(ptr[kk]));

            const float scale = absmax == 0.f ? 1.f : 127.f / absmax;
            A_descales.row(i)[k / 256 * rows + r] = absmax / 127.f;
            signed char* outptr = A_int8.row<signed char>(i) + k * rows;

            int sum = 0;
            for (int t = 0; t < max_kk; t += 16)
            {
                signed char q[16];
#if __AVX512F__
                __m512 _scale = _mm512_set1_ps(scale);
                __m128i _q = float2int8_avx512(_mm512_mul_ps(_mm512_loadu_ps(ptr + t), _scale));
                _mm_storeu_si128((__m128i*)q, _q);
#elif __AVX__
                __m256 _scale = _mm256_set1_ps(scale);
                __m128i _q = float2int8_avx(_mm256_mul_ps(_mm256_loadu_ps(ptr + t), _scale), _mm256_mul_ps(_mm256_loadu_ps(ptr + t + 8), _scale));
                _mm_storeu_si128((__m128i*)q, _q);
#else
                for (int z = 0; z < 16; z++)
                    q[z] = float2int8(ptr[t + z] * scale);
#endif // __AVX512F__
                if (rows == 1)
                {
                    memcpy(outptr + t, q, 16);
                }
                else
                {
                    for (int z = 0; z < 16; z += 4)
                        memcpy(outptr + (t + z) * rows + r * 4, q + z, 4);
                }
                if (weight_bits == 4)
                {
                    for (int z = 0; z < 16; z++)
                        sum += q[z];
                    if (t % 32 == 16)
                    {
                        A_sums.row<int>(i)[(k + t) / 32 * rows + r] = sum;
                        sum = 0;
                    }
                }
                else if (rows > 1)
                {
                    // unsigned q6 codes are biased by 32 for dpbusd
                    int asum = 0;
                    for (int z = 0; z < 16; z++)
                        asum += q[z];
                    A_sums.row<int>(i)[(k + t) / 16 * rows + r] = asum * 32;
                }
            }
        }
    }
}

static int gemm_BT_x86_k_quant_int8(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits,
                                    int transA, int output_transpose, float alpha, float beta, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_AVX512VNNI && __AVX512F__ && !__AVX512VNNI__
    if (ncnn::cpu_support_x86_avx512_vnni())
    {
        return gemm_BT_x86_k_quant_int8_avx512vnni(A, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, K, weight_bits, transA, output_transpose, alpha, beta, opt);
    }
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXVNNI && __AVX__ && !__AVX512F__ && !__AVXVNNI__ && !__AVX512VNNI__
    if (ncnn::cpu_support_x86_avx_vnni())
    {
        return gemm_BT_x86_k_quant_int8_avxvnni(A, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, K, weight_bits, transA, output_transpose, alpha, beta, opt);
    }
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVXVNNI__ && !__AVX512VNNI__
    if (ncnn::cpu_support_x86_avx2())
    {
        return gemm_BT_x86_k_quant_int8_avx2(A, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, K, weight_bits, transA, output_transpose, alpha, beta, opt);
    }
#endif

#if __AVX512F__
    const int packn = 16;
#elif __AVX2__
    const int packn = 8;
#else
    const int packn = 1;
#endif // __AVX512F__
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int N = B.h;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;
    const int blocks = (K - 1) / 256 + 1;

    Mat A_int8(K, M, (size_t)1u, opt.workspace_allocator);
    Mat A_descales(blocks, M, (size_t)4u, opt.workspace_allocator);
    if (A_int8.empty() || A_descales.empty())
        return -100;

    Mat A_sums;
    if (weight_bits == 4 || (packn > 1 && M >= 4))
    {
        A_sums.create(weight_bits == 4 ? K / 32 : K / 16, M, (size_t)4u, opt.workspace_allocator);
        if (A_sums.empty())
            return -100;
    }

    // interleave activation rows and their scales while quantizing each block
    const int nn_M = (M + packn - 1) / packn;
    const int nT = std::min(opt.num_threads, nn_M);
    #pragma omp parallel for num_threads(nT)
    for (int pp = 0; pp < nn_M; pp++)
    {
        const int i0 = pp * packn;
        const int iend = std::min(i0 + packn, M);
        for (int i = i0; i < iend;)
        {
            const int remain = iend - i;
            const int rows = remain >= 16 ? 16 : remain >= 8 ? 8 : remain >= 4 ? 4 : 1;
            quantize_A_tile_k_quant_int8(A, A_int8, A_descales, A_sums, i, rows, K, transA, weight_bits);
            i += rows;
        }
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int j = 0; j < N; j++)
    {
        for (int i = 0; i < M;)
        {
            const float* descales = B_descales.row(j);
            const unsigned char* ptr = B.row<const unsigned char>(j);
            const signed char* pA = A_int8.row<const signed char>(i);
            const float* pA_descales = A_descales.row(i);
            const int remain = std::min(packn, M - i);
            const int max_ii = remain >= 16 ? 16 : remain >= 8 ? 8 : remain >= 4 ? 4 : 1;
            float sum[16] = {0.f};
#if __AVX512F__
            if (max_ii == 16)
            {
                __m512 _sum = _mm512_setzero_ps();
                if (weight_bits == 4)
                {
                    const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                    for (int k = 0; k < K; k += 32)
                    {
                        const int g = k / 256;
                        const float* ad = pA_descales + g * 16;
                        const float d = descales[g * 2] * scales[0];
                        const float m = descales[g * 2 + 1] * scales[1];
                        scales += 2;
                        signed char b[32];
                        __m256i _p = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)ptr));
                        __m256i _b = _mm256_and_si256(_mm256_or_si256(_p, _mm256_slli_epi16(_p, 4)), _mm256_set1_epi8(15));
                        _mm256_storeu_si256((__m256i*)b, _b);

                        __m512i _dot = _mm512_setzero_si512();
                        for (int t = 0; t < 32; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            __m512i _a = _mm512_loadu_si512((const __m512i*)(pA + t * 16));
                            __m512i _b = _mm512_set1_epi32(v);
#if __AVX512VNNI__
                            _dot = _mm512_dpbusd_epi32(_dot, _b, _a);
#else
                            _dot = _mm512_add_epi32(_dot, _mm512_madd_epi16(_mm512_maddubs_epi16(_b, _a), _mm512_set1_epi16(1)));
#endif // __AVX512VNNI__
                        }
                        const int* sums = A_sums.row<const int>(i) + k / 32 * 16;
                        __m512i _asum = _mm512_loadu_si512((const __m512i*)sums);
                        __m512 _v = _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_dot), _mm512_set1_ps(d)), _mm512_mul_ps(_mm512_cvtepi32_ps(_asum), _mm512_set1_ps(m)));
                        _sum = _mm512_add_ps(_sum, _mm512_mul_ps(_v, _mm512_loadu_ps(ad)));
                        pA += 32 * 16;
                        ptr += 16;
                    }
                }
                else
                {
                    const signed char* scales = B_rel_scales.row<const signed char>(j);
                    for (int k = 0; k < K; k += 16)
                    {
                        const int g = k / 256;
                        const float* ad = pA_descales + g * 16;
                        const float d = descales[g] * *scales++;
                        signed char b[16];
                        unpack_int6x16(ptr, b);
                        _mm_storeu_si128((__m128i*)b, _mm_add_epi8(_mm_loadu_si128((const __m128i*)b), _mm_set1_epi8(32)));

                        __m512i _dot = _mm512_setzero_si512();
                        for (int t = 0; t < 16; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            __m512i _a = _mm512_loadu_si512((const __m512i*)(pA + t * 16));
                            __m512i _b = _mm512_set1_epi32(v);
#if __AVX512VNNI__
                            _dot = _mm512_dpbusd_epi32(_dot, _b, _a);
#else
                            _dot = _mm512_add_epi32(_dot, _mm512_madd_epi16(_mm512_maddubs_epi16(_b, _a), _mm512_set1_epi16(1)));
#endif // __AVX512VNNI__
                        }
                        const int* sums = A_sums.row<const int>(i) + k / 16 * 16;
                        __m512i _asum = _mm512_loadu_si512((const __m512i*)sums);
                        __m512 _v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_dot, _asum)), _mm512_set1_ps(d));
                        _sum = _mm512_add_ps(_sum, _mm512_mul_ps(_v, _mm512_loadu_ps(ad)));
                        pA += 16 * 16;
                        ptr += 12;
                    }
                }
                _mm512_storeu_ps(sum, _sum);
            }
            else
#endif // __AVX512F__
#if __AVX2__
                if (max_ii == 8)
                {
                    __m256 _sum = _mm256_setzero_ps();
                    if (weight_bits == 4)
                    {
                        const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                        for (int k = 0; k < K; k += 32)
                        {
                            const int g = k / 256;
                            const float* ad = pA_descales + g * 8;
                            const float d = descales[g * 2] * scales[0];
                            const float m = descales[g * 2 + 1] * scales[1];
                            scales += 2;
                            signed char b[32];
                            __m256i _p = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)ptr));
                            __m256i _b = _mm256_and_si256(_mm256_or_si256(_p, _mm256_slli_epi16(_p, 4)), _mm256_set1_epi8(15));
                            _mm256_storeu_si256((__m256i*)b, _b);

                            __m256i _dot = _mm256_setzero_si256();
                            for (int t = 0; t < 32; t += 4)
                            {
                                int v;
                                memcpy(&v, b + t, 4);
                                __m256i _a = _mm256_loadu_si256((const __m256i*)(pA + t * 8));
                                __m256i _b = _mm256_set1_epi32(v);
#if __AVXVNNI__ || __AVX512VNNI__
                                _dot = _mm256_comp_dpbusd_epi32(_dot, _b, _a);
#else
                                _dot = _mm256_add_epi32(_dot, _mm256_madd_epi16(_mm256_maddubs_epi16(_b, _a), _mm256_set1_epi16(1)));
#endif // __AVXVNNI__ || __AVX512VNNI__
                            }
                            const int* sums = A_sums.row<const int>(i) + k / 32 * 8;
                            __m256i _asum = _mm256_loadu_si256((const __m256i*)sums);
                            __m256 _v = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_dot), _mm256_set1_ps(d)), _mm256_mul_ps(_mm256_cvtepi32_ps(_asum), _mm256_set1_ps(m)));
                            _sum = _mm256_add_ps(_sum, _mm256_mul_ps(_v, _mm256_loadu_ps(ad)));
                            pA += 32 * 8;
                            ptr += 16;
                        }
                    }
                    else
                    {
                        const signed char* scales = B_rel_scales.row<const signed char>(j);
                        for (int k = 0; k < K; k += 16)
                        {
                            const int g = k / 256;
                            const float* ad = pA_descales + g * 8;
                            const float d = descales[g] * *scales++;
                            signed char b[16];
                            unpack_int6x16(ptr, b);
                            _mm_storeu_si128((__m128i*)b, _mm_add_epi8(_mm_loadu_si128((const __m128i*)b), _mm_set1_epi8(32)));

                            __m256i _dot = _mm256_setzero_si256();
                            for (int t = 0; t < 16; t += 4)
                            {
                                int v;
                                memcpy(&v, b + t, 4);
                                __m256i _a = _mm256_loadu_si256((const __m256i*)(pA + t * 8));
                                __m256i _b = _mm256_set1_epi32(v);
#if __AVXVNNI__ || __AVX512VNNI__
                                _dot = _mm256_comp_dpbusd_epi32(_dot, _b, _a);
#else
                                _dot = _mm256_add_epi32(_dot, _mm256_madd_epi16(_mm256_maddubs_epi16(_b, _a), _mm256_set1_epi16(1)));
#endif // __AVXVNNI__ || __AVX512VNNI__
                            }
                            const int* sums = A_sums.row<const int>(i) + k / 16 * 8;
                            __m256i _asum = _mm256_loadu_si256((const __m256i*)sums);
                            __m256 _v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_dot, _asum)), _mm256_set1_ps(d));
                            _sum = _mm256_add_ps(_sum, _mm256_mul_ps(_v, _mm256_loadu_ps(ad)));
                            pA += 16 * 8;
                            ptr += 12;
                        }
                    }
                    _mm256_storeu_ps(sum, _sum);
                }
                else if (max_ii == 4)
                {
                    __m128 _sum = _mm_setzero_ps();
                    if (weight_bits == 4)
                    {
                        const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                        for (int k = 0; k < K; k += 32)
                        {
                            const int g = k / 256;
                            const float* ad = pA_descales + g * 4;
                            const float d = descales[g * 2] * scales[0];
                            const float m = descales[g * 2 + 1] * scales[1];
                            scales += 2;
                            signed char b[32];
                            __m128i _p = _mm_loadu_si128((const __m128i*)ptr);
                            __m128i _lo = _mm_and_si128(_p, _mm_set1_epi8(15));
                            __m128i _hi = _mm_and_si128(_mm_srli_epi16(_p, 4), _mm_set1_epi8(15));
                            _mm_storeu_si128((__m128i*)b, _mm_unpacklo_epi8(_lo, _hi));
                            _mm_storeu_si128((__m128i*)(b + 16), _mm_unpackhi_epi8(_lo, _hi));

                            __m128i _dot = _mm_setzero_si128();
                            for (int t = 0; t < 32; t += 4)
                            {
                                int v;
                                memcpy(&v, b + t, 4);
                                __m128i _a = _mm_loadu_si128((const __m128i*)(pA + t * 4));
                                __m128i _b = _mm_set1_epi32(v);
#if __AVXVNNI__ || __AVX512VNNI__
                                _dot = _mm_comp_dpbusd_epi32(_dot, _b, _a);
#else
                                _dot = _mm_add_epi32(_dot, _mm_madd_epi16(_mm_maddubs_epi16(_b, _a), _mm_set1_epi16(1)));
#endif // __AVXVNNI__ || __AVX512VNNI__
                            }
                            const int* sums = A_sums.row<const int>(i) + k / 32 * 4;
                            __m128i _asum = _mm_loadu_si128((const __m128i*)sums);
                            __m128 _v = _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(_dot), _mm_set1_ps(d)), _mm_mul_ps(_mm_cvtepi32_ps(_asum), _mm_set1_ps(m)));
                            _sum = _mm_add_ps(_sum, _mm_mul_ps(_v, _mm_loadu_ps(ad)));
                            pA += 32 * 4;
                            ptr += 16;
                        }
                    }
                    else
                    {
                        const signed char* scales = B_rel_scales.row<const signed char>(j);
                        for (int k = 0; k < K; k += 16)
                        {
                            const int g = k / 256;
                            const float* ad = pA_descales + g * 4;
                            const float d = descales[g] * *scales++;
                            signed char b[16];
                            unpack_int6x16(ptr, b);
                            _mm_storeu_si128((__m128i*)b, _mm_add_epi8(_mm_loadu_si128((const __m128i*)b), _mm_set1_epi8(32)));

                            __m128i _dot = _mm_setzero_si128();
                            for (int t = 0; t < 16; t += 4)
                            {
                                int v;
                                memcpy(&v, b + t, 4);
                                __m128i _a = _mm_loadu_si128((const __m128i*)(pA + t * 4));
                                __m128i _b = _mm_set1_epi32(v);
#if __AVXVNNI__ || __AVX512VNNI__
                                _dot = _mm_comp_dpbusd_epi32(_dot, _b, _a);
#else
                                _dot = _mm_add_epi32(_dot, _mm_madd_epi16(_mm_maddubs_epi16(_b, _a), _mm_set1_epi16(1)));
#endif // __AVXVNNI__ || __AVX512VNNI__
                            }
                            const int* sums = A_sums.row<const int>(i) + k / 16 * 4;
                            __m128i _asum = _mm_loadu_si128((const __m128i*)sums);
                            __m128 _v = _mm_mul_ps(_mm_cvtepi32_ps(_mm_sub_epi32(_dot, _asum)), _mm_set1_ps(d));
                            _sum = _mm_add_ps(_sum, _mm_mul_ps(_v, _mm_loadu_ps(ad)));
                            pA += 16 * 4;
                            ptr += 12;
                        }
                    }
                    _mm_storeu_ps(sum, _sum);
                }
                else
#endif // __AVX2__
                {
                    if (weight_bits == 4)
                    {
                        const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                        const int* sums = A_sums.row<const int>(i);
                        for (int k = 0; k < K; k += 256)
                        {
                            const int max_kk = std::min(K - k, 256);

                            // apply the two shared multipliers once per superblock
#if __AVX2__
                            __m256i _sum = _mm256_setzero_si256();
#else
                            int sum_d = 0;
#endif
                            int sum_m = 0;
                            for (int kk = 0; kk < max_kk; kk += 32)
                            {
#if __AVX2__
                                __m256i _p = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)ptr));
                                __m256i _b = _mm256_and_si256(_mm256_or_si256(_p, _mm256_slli_epi16(_p, 4)), _mm256_set1_epi8(15));
                                __m256i _a = _mm256_loadu_si256((const __m256i*)(pA + kk));
#if __AVX512VNNI__ || __AVXVNNI__
                                __m256i _dot = _mm256_comp_dpbusd_epi32(_mm256_setzero_si256(), _b, _a);
                                _sum = _mm256_add_epi32(_sum, _mm256_mullo_epi32(_dot, _mm256_set1_epi32(scales[0])));
#else
                                _sum = _mm256_add_epi32(_sum, _mm256_madd_epi16(_mm256_maddubs_epi16(_b, _a), _mm256_set1_epi16(scales[0])));
#endif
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
                                sum_d += dot_k_quant_int8(pA + kk, b, 32) * scales[0];
#endif // __AVX2__
                                sum_m += sums[kk / 32] * scales[1];
                                scales += 2;
                                ptr += 16;
                            }
#if __AVX2__
                            const int sum_d = _mm_reduce_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(_sum), _mm256_extracti128_si256(_sum, 1)));
#endif // __AVX2__
                            sum[0] += (sum_d * descales[0] - sum_m * descales[1]) * *pA_descales++;
                            descales += 2;
                            pA += max_kk;
                            sums += max_kk / 32;
                        }
                    }
                    else
                    {
                        const signed char* scales = B_rel_scales.row<const signed char>(j);
                        for (int k = 0; k < K; k += 16)
                        {
                            signed char b[16];
                            unpack_int6x16(ptr, b);
                            const float d = descales[k / 256] * *scales++;
                            sum[0] += dot_k_quant_int8(pA + k, b, 16) * d * pA_descales[k / 256];
                            ptr += 12;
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
            i += max_ii;
        }
    }

    return 0;
}
