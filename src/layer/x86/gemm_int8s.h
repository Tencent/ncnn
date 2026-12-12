// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// interleave output columns for each k, one byte per column
// descales follow the same column order for each K block
static void pack_B_tile_int8s(const Mat& B, const Mat& B_descales, Mat& BT, Mat& BT_descales, int j, int max_jj, int K)
{
    int jj = 0;
#if __SSE2__
#if __AVX512F__
    for (; jj + 15 < max_jj; jj += 16)
    {
        unsigned char* pp0 = BT.row<unsigned char>(j + jj);

        for (int jj0 = 0; jj0 < 16; jj0 += 4)
        {
            const unsigned char* p0 = B.row<const unsigned char>(j + jj + jj0);
            const unsigned char* p1 = B.row<const unsigned char>(j + jj + jj0 + 1);
            const unsigned char* p2 = B.row<const unsigned char>(j + jj + jj0 + 2);
            const unsigned char* p3 = B.row<const unsigned char>(j + jj + jj0 + 3);
            unsigned char* pp = pp0 + jj0;

            int kk = 0;
            for (; kk + 7 < K; kk += 8)
            {
                __m128i _p0 = _mm_loadl_epi64((const __m128i*)p0);
                __m128i _p1 = _mm_loadl_epi64((const __m128i*)p1);
                __m128i _p2 = _mm_loadl_epi64((const __m128i*)p2);
                __m128i _p3 = _mm_loadl_epi64((const __m128i*)p3);
                transpose8x4_epi8(_p0, _p1, _p2, _p3);
                _mm_store_ss((float*)pp, _mm_castsi128_ps(_p0));
                _mm_store_ss((float*)(pp + 16 * 1), _mm_castsi128_ps(_mm_srli_si128(_p0, 4)));
                _mm_store_ss((float*)(pp + 16 * 2), _mm_castsi128_ps(_mm_srli_si128(_p0, 8)));
                _mm_store_ss((float*)(pp + 16 * 3), _mm_castsi128_ps(_mm_srli_si128(_p0, 12)));
                _mm_store_ss((float*)(pp + 16 * 4), _mm_castsi128_ps(_p1));
                _mm_store_ss((float*)(pp + 16 * 5), _mm_castsi128_ps(_mm_srli_si128(_p1, 4)));
                _mm_store_ss((float*)(pp + 16 * 6), _mm_castsi128_ps(_mm_srli_si128(_p1, 8)));
                _mm_store_ss((float*)(pp + 16 * 7), _mm_castsi128_ps(_mm_srli_si128(_p1, 12)));

                pp += 128;
                p0 += 8;
                p1 += 8;
                p2 += 8;
                p3 += 8;
            }
            for (; kk < K; kk++)
            {
                pp[0] = *p0++;
                pp[1] = *p1++;
                pp[2] = *p2++;
                pp[3] = *p3++;
                pp += 16;
            }
        }

        float* descales = BT_descales.row(j + jj);
        for (int jj0 = 0; jj0 < 16; jj0++)
        {
            const float* pB_descales = B_descales.row(j + jj + jj0);
            for (int g = 0; g < BT_descales.w; g++)
                descales[(size_t)g * 16 + jj0] = pB_descales[g];
        }
    }
#else  // __AVX512F__
    for (; jj + 11 < max_jj; jj += 12)
    {
        unsigned char* pp0 = BT.row<unsigned char>(j + jj);

        for (int jj0 = 0; jj0 < 12; jj0 += 4)
        {
            const unsigned char* p0 = B.row<const unsigned char>(j + jj + jj0);
            const unsigned char* p1 = B.row<const unsigned char>(j + jj + jj0 + 1);
            const unsigned char* p2 = B.row<const unsigned char>(j + jj + jj0 + 2);
            const unsigned char* p3 = B.row<const unsigned char>(j + jj + jj0 + 3);
            unsigned char* pp = pp0 + jj0;

            int kk = 0;
            for (; kk + 7 < K; kk += 8)
            {
                __m128i _p0 = _mm_loadl_epi64((const __m128i*)p0);
                __m128i _p1 = _mm_loadl_epi64((const __m128i*)p1);
                __m128i _p2 = _mm_loadl_epi64((const __m128i*)p2);
                __m128i _p3 = _mm_loadl_epi64((const __m128i*)p3);
                transpose8x4_epi8(_p0, _p1, _p2, _p3);
                _mm_store_ss((float*)pp, _mm_castsi128_ps(_p0));
                _mm_store_ss((float*)(pp + 12 * 1), _mm_castsi128_ps(_mm_srli_si128(_p0, 4)));
                _mm_store_ss((float*)(pp + 12 * 2), _mm_castsi128_ps(_mm_srli_si128(_p0, 8)));
                _mm_store_ss((float*)(pp + 12 * 3), _mm_castsi128_ps(_mm_srli_si128(_p0, 12)));
                _mm_store_ss((float*)(pp + 12 * 4), _mm_castsi128_ps(_p1));
                _mm_store_ss((float*)(pp + 12 * 5), _mm_castsi128_ps(_mm_srli_si128(_p1, 4)));
                _mm_store_ss((float*)(pp + 12 * 6), _mm_castsi128_ps(_mm_srli_si128(_p1, 8)));
                _mm_store_ss((float*)(pp + 12 * 7), _mm_castsi128_ps(_mm_srli_si128(_p1, 12)));

                pp += 96;
                p0 += 8;
                p1 += 8;
                p2 += 8;
                p3 += 8;
            }
            for (; kk < K; kk++)
            {
                pp[0] = *p0++;
                pp[1] = *p1++;
                pp[2] = *p2++;
                pp[3] = *p3++;
                pp += 12;
            }
        }

        float* descales = BT_descales.row(j + jj);
        for (int jj0 = 0; jj0 < 12; jj0++)
        {
            const float* pB_descales = B_descales.row(j + jj + jj0);
            for (int g = 0; g < BT_descales.w; g++)
                descales[(size_t)g * 12 + jj0] = pB_descales[g];
        }
    }
#endif // __AVX512F__
    for (; jj + 7 < max_jj; jj += 8)
    {
        const unsigned char* p0 = B.row<const unsigned char>(j + jj);
        const unsigned char* p1 = B.row<const unsigned char>(j + jj + 1);
        const unsigned char* p2 = B.row<const unsigned char>(j + jj + 2);
        const unsigned char* p3 = B.row<const unsigned char>(j + jj + 3);
        const unsigned char* p4 = B.row<const unsigned char>(j + jj + 4);
        const unsigned char* p5 = B.row<const unsigned char>(j + jj + 5);
        const unsigned char* p6 = B.row<const unsigned char>(j + jj + 6);
        const unsigned char* p7 = B.row<const unsigned char>(j + jj + 7);
        unsigned char* pp = BT.row<unsigned char>(j + jj);

        int kk = 0;
        for (; kk + 7 < K; kk += 8)
        {
            __m128i _p0 = _mm_loadl_epi64((const __m128i*)p0);
            __m128i _p1 = _mm_loadl_epi64((const __m128i*)p1);
            __m128i _p2 = _mm_loadl_epi64((const __m128i*)p2);
            __m128i _p3 = _mm_loadl_epi64((const __m128i*)p3);
            transpose8x4_epi8(_p0, _p1, _p2, _p3);
            __m128i _p4 = _mm_loadl_epi64((const __m128i*)p4);
            __m128i _p5 = _mm_loadl_epi64((const __m128i*)p5);
            __m128i _p6 = _mm_loadl_epi64((const __m128i*)p6);
            __m128i _p7 = _mm_loadl_epi64((const __m128i*)p7);
            transpose8x4_epi8(_p4, _p5, _p6, _p7);
            _mm_store_si128((__m128i*)pp, _mm_unpacklo_epi32(_p0, _p4));
            _mm_store_si128((__m128i*)(pp + 16), _mm_unpackhi_epi32(_p0, _p4));
            _mm_store_si128((__m128i*)(pp + 32), _mm_unpacklo_epi32(_p1, _p5));
            _mm_store_si128((__m128i*)(pp + 48), _mm_unpackhi_epi32(_p1, _p5));

            pp += 64;
            p0 += 8;
            p1 += 8;
            p2 += 8;
            p3 += 8;
            p4 += 8;
            p5 += 8;
            p6 += 8;
            p7 += 8;
        }
        for (; kk < K; kk++)
        {
            pp[0] = *p0++;
            pp[1] = *p1++;
            pp[2] = *p2++;
            pp[3] = *p3++;
            pp[4] = *p4++;
            pp[5] = *p5++;
            pp[6] = *p6++;
            pp[7] = *p7++;
            pp += 8;
        }

        float* descales = BT_descales.row(j + jj);
        for (int jj0 = 0; jj0 < 8; jj0++)
        {
            const float* pB_descales = B_descales.row(j + jj + jj0);
            for (int g = 0; g < BT_descales.w; g++)
                descales[(size_t)g * 8 + jj0] = pB_descales[g];
        }
    }
    for (; jj + 3 < max_jj; jj += 4)
    {
        const unsigned char* p0 = B.row<const unsigned char>(j + jj);
        const unsigned char* p1 = B.row<const unsigned char>(j + jj + 1);
        const unsigned char* p2 = B.row<const unsigned char>(j + jj + 2);
        const unsigned char* p3 = B.row<const unsigned char>(j + jj + 3);
        unsigned char* pp = BT.row<unsigned char>(j + jj);

        int kk = 0;
        for (; kk + 15 < K; kk += 16)
        {
            __m128i _p0 = _mm_loadu_si128((const __m128i*)p0);
            __m128i _p1 = _mm_loadu_si128((const __m128i*)p1);
            __m128i _p2 = _mm_loadu_si128((const __m128i*)p2);
            __m128i _p3 = _mm_loadu_si128((const __m128i*)p3);
            transpose16x4_epi8(_p0, _p1, _p2, _p3);
            _mm_store_si128((__m128i*)pp, _p0);
            _mm_store_si128((__m128i*)(pp + 16), _p1);
            _mm_store_si128((__m128i*)(pp + 32), _p2);
            _mm_store_si128((__m128i*)(pp + 48), _p3);

            pp += 64;
            p0 += 16;
            p1 += 16;
            p2 += 16;
            p3 += 16;
        }
        for (; kk + 7 < K; kk += 8)
        {
            __m128i _p0 = _mm_loadl_epi64((const __m128i*)p0);
            __m128i _p1 = _mm_loadl_epi64((const __m128i*)p1);
            __m128i _p2 = _mm_loadl_epi64((const __m128i*)p2);
            __m128i _p3 = _mm_loadl_epi64((const __m128i*)p3);
            transpose8x4_epi8(_p0, _p1, _p2, _p3);
            _mm_store_si128((__m128i*)pp, _p0);
            _mm_store_si128((__m128i*)(pp + 16), _p1);

            pp += 32;
            p0 += 8;
            p1 += 8;
            p2 += 8;
            p3 += 8;
        }
        for (; kk < K; kk++)
        {
            pp[0] = *p0++;
            pp[1] = *p1++;
            pp[2] = *p2++;
            pp[3] = *p3++;
            pp += 4;
        }

        float* descales = BT_descales.row(j + jj);
        for (int jj0 = 0; jj0 < 4; jj0++)
        {
            const float* pB_descales = B_descales.row(j + jj + jj0);
            for (int g = 0; g < BT_descales.w; g++)
                descales[(size_t)g * 4 + jj0] = pB_descales[g];
        }
    }
#endif // __SSE2__
    for (; jj + 1 < max_jj; jj += 2)
    {
        const unsigned char* p0 = B.row<const unsigned char>(j + jj);
        const unsigned char* p1 = B.row<const unsigned char>(j + jj + 1);
        unsigned char* pp = BT.row<unsigned char>(j + jj);

        int kk = 0;
        for (; kk + 1 < K; kk += 2)
        {
            pp[0] = p0[0];
            pp[1] = p1[0];
            pp[2] = p0[1];
            pp[3] = p1[1];
            pp += 4;
            p0 += 2;
            p1 += 2;
        }
        for (; kk < K; kk++)
        {
            pp[0] = *p0++;
            pp[1] = *p1++;
            pp += 2;
        }

        float* descales = BT_descales.row(j + jj);
        for (int jj0 = 0; jj0 < 2; jj0++)
        {
            const float* pB_descales = B_descales.row(j + jj + jj0);
            for (int g = 0; g < BT_descales.w; g++)
                descales[(size_t)g * 2 + jj0] = pB_descales[g];
        }
    }
    for (; jj < max_jj; jj++)
    {
        if (BT.data != B.data)
            memcpy(BT.row<unsigned char>(j + jj), B.row<const unsigned char>(j + jj), B.w);

        float* descales = BT_descales.row(j + jj);
        const float* pB_descales = B_descales.row(j + jj);
        for (int g = 0; g < BT_descales.w; g++)
            descales[g] = pB_descales[g];
    }
}

#if __SSE2__
static inline __m128i loadu_epi8_epi32_sse(const unsigned char* p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return cvtepi8_epi32_sse(v);
}

static inline void load_int8x8_to_int32_sse(const unsigned char* p, __m128i& _v0, __m128i& _v1)
{
#if __SSE4_1__
    _v0 = loadu_epi8_epi32_sse(p);
    _v1 = loadu_epi8_epi32_sse(p + 4);
#else
    __m128i _v = _mm_loadl_epi64((const __m128i*)p);
    _v = _mm_unpacklo_epi8(_v, _v);
    _v0 = _mm_srai_epi32(_mm_unpacklo_epi16(_v, _v), 24);
    _v1 = _mm_srai_epi32(_mm_unpackhi_epi16(_v, _v), 24);
#endif
}
#endif // __SSE2__

static void dequantize_B_tile_int8s(const Mat& B, const Mat& B_descales, Mat& BT_tile, int j, int max_jj, int k, int max_kk, int block_size)
{
    const int k_end = k + max_kk;
    const int g0 = k / block_size;
    const int g_end = (k_end - 1) / block_size + 1;

    float* pp = BT_tile;
    int jj = 0;
#if __SSE2__
#if __AVX512F__
    for (; jj + 15 < max_jj; jj += 16)
    {
        const unsigned char* pB = B.row<const unsigned char>(j + jj);
        const float* pB_descales = B_descales.row(j + jj);

        for (int g = g0; g < g_end; g++)
        {
            const int k_block = g * block_size;
            const int k0 = std::max(k, k_block);
            const int max_kk0 = std::min(k_end - k0, block_size - (k0 - k_block));
            const float* descales = pB_descales + (size_t)g * 16;

            const unsigned char* p = pB + (size_t)k0 * 16;
            __m512 _descale = _mm512_load_ps(descales);
            for (int kk = 0; kk < max_kk0; kk++)
            {
                __m128i _v = _mm_load_si128((const __m128i*)p);
                __m512 _f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_v));
                _mm512_store_ps(pp, _mm512_mul_ps(_f, _descale));
                p += 16;
                pp += 16;
            }
        }
    }
#else  // __AVX512F__
    for (; jj + 11 < max_jj; jj += 12)
    {
        const unsigned char* pB = B.row<const unsigned char>(j + jj);
        const float* pB_descales = B_descales.row(j + jj);

        for (int g = g0; g < g_end; g++)
        {
            const int k_block = g * block_size;
            const int k0 = std::max(k, k_block);
            const int max_kk0 = std::min(k_end - k0, block_size - (k0 - k_block));
            const float* descales = pB_descales + (size_t)g * 12;

            const unsigned char* p = pB + (size_t)k0 * 12;
            __m128 _descale0 = _mm_load_ps(descales);
            __m128 _descale1 = _mm_load_ps(descales + 4);
            __m128 _descale2 = _mm_load_ps(descales + 8);
            for (int kk = 0; kk < max_kk0; kk++)
            {
                __m128i _v0;
                __m128i _v1;
                load_int8x8_to_int32_sse(p, _v0, _v1);
                __m128i _v2 = loadu_epi8_epi32_sse(p + 8);
                _mm_store_ps(pp, _mm_mul_ps(_mm_cvtepi32_ps(_v0), _descale0));
                _mm_store_ps(pp + 4, _mm_mul_ps(_mm_cvtepi32_ps(_v1), _descale1));
                _mm_store_ps(pp + 8, _mm_mul_ps(_mm_cvtepi32_ps(_v2), _descale2));
                p += 12;
                pp += 12;
            }
        }
    }
#endif // __AVX512F__
    for (; jj + 7 < max_jj; jj += 8)
    {
        const unsigned char* pB = B.row<const unsigned char>(j + jj);
        const float* pB_descales = B_descales.row(j + jj);

        for (int g = g0; g < g_end; g++)
        {
            const int k_block = g * block_size;
            const int k0 = std::max(k, k_block);
            const int max_kk0 = std::min(k_end - k0, block_size - (k0 - k_block));
            const float* descales = pB_descales + (size_t)g * 8;

            const unsigned char* p = pB + (size_t)k0 * 8;
            __m128 _descale0 = _mm_load_ps(descales);
            __m128 _descale1 = _mm_load_ps(descales + 4);
            for (int kk = 0; kk < max_kk0; kk++)
            {
                __m128i _v0;
                __m128i _v1;
                load_int8x8_to_int32_sse(p, _v0, _v1);
                _mm_store_ps(pp, _mm_mul_ps(_mm_cvtepi32_ps(_v0), _descale0));
                _mm_store_ps(pp + 4, _mm_mul_ps(_mm_cvtepi32_ps(_v1), _descale1));
                p += 8;
                pp += 8;
            }
        }
    }
    for (; jj + 3 < max_jj; jj += 4)
    {
        const unsigned char* pB = B.row<const unsigned char>(j + jj);
        const float* pB_descales = B_descales.row(j + jj);

        for (int g = g0; g < g_end; g++)
        {
            const int k_block = g * block_size;
            const int k0 = std::max(k, k_block);
            const int max_kk0 = std::min(k_end - k0, block_size - (k0 - k_block));
            const float* descales = pB_descales + (size_t)g * 4;

            const unsigned char* p = pB + (size_t)k0 * 4;
            __m128 _descale = _mm_load_ps(descales);
            for (int kk = 0; kk < max_kk0; kk++)
            {
                __m128i _v = loadu_epi8_epi32_sse(p);
                _mm_store_ps(pp, _mm_mul_ps(_mm_cvtepi32_ps(_v), _descale));
                p += 4;
                pp += 4;
            }
        }
    }
#endif // __SSE2__
    for (; jj + 1 < max_jj; jj += 2)
    {
        const unsigned char* pB = B.row<const unsigned char>(j + jj);
        const float* pB_descales = B_descales.row(j + jj);

        for (int g = g0; g < g_end; g++)
        {
            const int k_block = g * block_size;
            const int k0 = std::max(k, k_block);
            const int max_kk0 = std::min(k_end - k0, block_size - (k0 - k_block));
            const float* descales = pB_descales + (size_t)g * 2;

            const signed char* p = (const signed char*)pB + (size_t)k0 * 2;
            for (int kk = 0; kk < max_kk0; kk++)
            {
                pp[0] = p[0] * descales[0];
                pp[1] = p[1] * descales[1];
                p += 2;
                pp += 2;
            }
        }
    }
    for (; jj < max_jj; jj++)
    {
        const unsigned char* pB = B.row<const unsigned char>(j + jj);
        const float* pB_descales = B_descales.row(j + jj);

        for (int g = g0; g < g_end; g++)
        {
            const int k_block = g * block_size;
            const int k0 = std::max(k, k_block);
            const int max_kk0 = std::min(k_end - k0, block_size - (k0 - k_block));
            const float descale = pB_descales[g];

            const signed char* p = (const signed char*)pB + k0;
            for (int kk = 0; kk < max_kk0; kk++)
            {
                pp[0] = p[0] * descale;
                p += 1;
                pp += 1;
            }
        }
    }
}
