// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_AVX512BF16 && __AVX512F__ && !__AVX512BF16__
int sdpa_decode_bf16s_avx512bf16(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXNECONVERT && __AVX__ && !__AVX512F__ && !__AVXNECONVERT__
int sdpa_decode_bf16s_avxneconvert(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVX512BF16__
int sdpa_decode_bf16s_avx2(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
void sdpa_decode_tile_bf16s_fma(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_n, Mat& workspace);
void sdpa_decode_kvcache_small_tile_bf16s_fma(const Mat& query, const Mat& key_cache, const Mat& value_cache, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_n, Mat& workspace);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
void sdpa_decode_tile_bf16s_fma4(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_n, Mat& workspace);
void sdpa_decode_kvcache_small_tile_bf16s_fma4(const Mat& query, const Mat& key_cache, const Mat& value_cache, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_n, Mat& workspace);
#endif

static void sdpa_decode_attention_tile_bf16s(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q, int max_qq, int g, int block_n, Mat& workspace)
{
    const int head_dim = query.w;
    const int value_dim = value.w;
    const int score_workspace_size = max_qq * block_n;
    const int out_workspace_size = max_qq * value_dim;
    const int l_workspace_size = max_qq;

    float* workspace_ptr = workspace;
    Mat scoreT(score_workspace_size, workspace_ptr, 4u);
    Mat outT(out_workspace_size, workspace_ptr + score_workspace_size, 4u);
    Mat lT(l_workspace_size, workspace_ptr + score_workspace_size + out_workspace_size, 4u);
    Mat queryT(head_dim * max_qq, (unsigned short*)(workspace_ptr + score_workspace_size + out_workspace_size + l_workspace_size), 2u);

    const Mat query_heads = query.channel_range(q, max_qq);
    sdpa_pack_query_bf16s(query_heads, queryT, 0, max_qq, query.cstep * query.elempack);

    const Mat mask = attn_mask_blob.c > 1 ? attn_mask_blob.channel(q) : attn_mask_blob;
    const size_t mask_hstep = attn_mask_blob.c > 1 ? attn_mask_blob.cstep : 0;
    const Mat key_head = key.channel(g);
    const Mat value_head = value.channel(g);
    sdpa_attention_tile_bf16s(queryT, key_head, Mat(), value_head, Mat(), Mat(), mask, mask_hstep, 0, scoreT, outT, lT, max_qq, scale);

    Mat top_blob_heads = top_blob.channel_range(q, max_qq);
    sdpa_store_output_tile(outT, lT, top_blob_heads, 0, max_qq, top_blob.cstep * top_blob.elempack);
}

static void sdpa_decode_tile_bf16s(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_n, Mat& workspace)
{
#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma())
    {
        sdpa_decode_tile_bf16s_fma(query, key, value, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_n, workspace);
        return;
    }
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma4())
    {
        sdpa_decode_tile_bf16s_fma4(query, key, value, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_n, workspace);
        return;
    }
#endif

    const int key_seqlen = key.h;
    int qq = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
    for (; qq + 15 < max_qq; qq += 16)
    {
        sdpa_decode_attention_tile_bf16s(query, key, value, attn_mask_blob, top_blob, scale, q0 + qq, 16, g, block_n, workspace);
    }
#endif // __AVX512F__
    for (; qq + 7 < max_qq; qq += 8)
    {
        sdpa_decode_attention_tile_bf16s(query, key, value, attn_mask_blob, top_blob, scale, q0 + qq, 8, g, block_n, workspace);
    }
#endif // __AVX__
    for (; qq + 3 < max_qq; qq += 4)
    {
        sdpa_decode_attention_tile_bf16s(query, key, value, attn_mask_blob, top_blob, scale, q0 + qq, 4, g, block_n, workspace);
    }
#endif // __SSE2__

    for (; qq + 1 < max_qq; qq += 2)
    {
        const int q = q0 + qq;
        const int head_dim = query.w;
        const int value_dim = value.w;
        const unsigned short* query0 = query.channel(q);
        const unsigned short* query1 = query.channel(q + 1);
        const unsigned short* mask0 = attn_mask_blob;
        const unsigned short* mask1 = attn_mask_blob;
        if (attn_mask_blob.c > 1)
        {
            mask0 = attn_mask_blob.channel(q);
            mask1 = attn_mask_blob.channel(q + 1);
        }

        float* score0 = workspace;
        float* score1 = score0 + block_n;
        float* out0 = score1 + block_n;
        float* out1 = out0 + value_dim;

        const Mat key_head = key.channel(g);
        const Mat value_head = value.channel(g);
        float m0 = -FLT_MAX;
        float m1 = -FLT_MAX;
        float l0 = 0.f;
        float l1 = 0.f;

        for (int n = 0; n < key_seqlen; n += block_n)
        {
            const int max_jj = std::min(key_seqlen - n, block_n);
            float block_max0 = -FLT_MAX;
            float block_max1 = -FLT_MAX;
            // qk
            {
                const unsigned short* pK = key_head.row<const unsigned short>(n);
                const unsigned short* maskptr0 = mask0 ? mask0 + n : 0;
                const unsigned short* maskptr1 = mask1 ? mask1 + n : 0;
                float* scoreptr0 = score0;
                float* scoreptr1 = score1;
                for (int j = 0; j < max_jj; j++)
                {
                    const unsigned short* pQ0 = query0;
                    const unsigned short* pQ1 = query1;
                    float sum0 = 0.f;
                    float sum1 = 0.f;
                    int d = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                    __m512 _sum0_avx512 = _mm512_setzero_ps();
                    __m512 _sum1_avx512 = _mm512_setzero_ps();
#if __AVX512BF16__
                    for (; d + 31 < head_dim; d += 32)
                    {
                        const __m512i _k = _mm512_loadu_si512((const __m512i*)pK);
                        _sum0_avx512 = _mm512_dpbf16_ps(_sum0_avx512, (__m512bh)_mm512_loadu_si512((const __m512i*)pQ0), (__m512bh)_k);
                        _sum1_avx512 = _mm512_dpbf16_ps(_sum1_avx512, (__m512bh)_mm512_loadu_si512((const __m512i*)pQ1), (__m512bh)_k);
                        pQ0 += 32;
                        pQ1 += 32;
                        pK += 32;
                    }
#endif // __AVX512BF16__
                    for (; d + 15 < head_dim; d += 16)
                    {
                        const __m512 _k = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pK));
                        _sum0_avx512 = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pQ0)), _k, _sum0_avx512);
                        _sum1_avx512 = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pQ1)), _k, _sum1_avx512);
                        pQ0 += 16;
                        pQ1 += 16;
                        pK += 16;
                    }
                    sum0 += _mm512_comp_reduce_add_ps(_sum0_avx512);
                    sum1 += _mm512_comp_reduce_add_ps(_sum1_avx512);
#endif // __AVX512F__
                    __m256 _sum0_avx = _mm256_setzero_ps();
                    __m256 _sum1_avx = _mm256_setzero_ps();
                    for (; d + 7 < head_dim; d += 8)
                    {
                        const __m256 _k = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pK));
                        _sum0_avx = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)pQ0)), _k, _sum0_avx);
                        _sum1_avx = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)pQ1)), _k, _sum1_avx);
                        pQ0 += 8;
                        pQ1 += 8;
                        pK += 8;
                    }
                    sum0 += _mm256_reduce_add_ps(_sum0_avx);
                    sum1 += _mm256_reduce_add_ps(_sum1_avx);
#endif // __AVX__
                    __m128 _sum0_sse = _mm_setzero_ps();
                    __m128 _sum1_sse = _mm_setzero_ps();
                    for (; d + 3 < head_dim; d += 4)
                    {
                        const __m128 _k = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pK));
                        _sum0_sse = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pQ0)), _k, _sum0_sse);
                        _sum1_sse = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pQ1)), _k, _sum1_sse);
                        pQ0 += 4;
                        pQ1 += 4;
                        pK += 4;
                    }
                    sum0 += _mm_reduce_add_ps(_sum0_sse);
                    sum1 += _mm_reduce_add_ps(_sum1_sse);
#endif // __SSE2__
                    for (; d < head_dim; d++)
                    {
                        const float k = bfloat16_to_float32(*pK++);
                        sum0 += bfloat16_to_float32(*pQ0++) * k;
                        sum1 += bfloat16_to_float32(*pQ1++) * k;
                    }

                    const float s0 = sum0 * scale + (maskptr0 ? bfloat16_to_float32(*maskptr0++) : 0.f);
                    const float s1 = sum1 * scale + (maskptr1 ? bfloat16_to_float32(*maskptr1++) : 0.f);
                    *scoreptr0++ = s0;
                    *scoreptr1++ = s1;
                    block_max0 = std::max(block_max0, s0);
                    block_max1 = std::max(block_max1, s1);
                }
            }

            float alpha0;
            float alpha1;

            sdpa_decode_softmax2(score0, score1, max_jj, block_max0, block_max1, m0, m1, l0, l1, alpha0, alpha1);

            // pv
            {
                const unsigned short* valueptr = value_head.row<const unsigned short>(n);
                float* outptr0 = out0;
                float* outptr1 = out1;
                int d = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                for (; d + 63 < value_dim; d += 64)
                {
                    __m512 _out00 = _mm512_setzero_ps();
                    __m512 _out01 = _mm512_setzero_ps();
                    __m512 _out02 = _mm512_setzero_ps();
                    __m512 _out03 = _mm512_setzero_ps();
                    __m512 _out10 = _mm512_setzero_ps();
                    __m512 _out11 = _mm512_setzero_ps();
                    __m512 _out12 = _mm512_setzero_ps();
                    __m512 _out13 = _mm512_setzero_ps();

                    if (n != 0)
                    {
                        _out00 = _mm512_mul_ps(_mm512_loadu_ps(outptr0), _mm512_set1_ps(alpha0));
                        _out01 = _mm512_mul_ps(_mm512_loadu_ps(outptr0 + 16), _mm512_set1_ps(alpha0));
                        _out02 = _mm512_mul_ps(_mm512_loadu_ps(outptr0 + 32), _mm512_set1_ps(alpha0));
                        _out03 = _mm512_mul_ps(_mm512_loadu_ps(outptr0 + 48), _mm512_set1_ps(alpha0));
                        _out10 = _mm512_mul_ps(_mm512_loadu_ps(outptr1), _mm512_set1_ps(alpha1));
                        _out11 = _mm512_mul_ps(_mm512_loadu_ps(outptr1 + 16), _mm512_set1_ps(alpha1));
                        _out12 = _mm512_mul_ps(_mm512_loadu_ps(outptr1 + 32), _mm512_set1_ps(alpha1));
                        _out13 = _mm512_mul_ps(_mm512_loadu_ps(outptr1 + 48), _mm512_set1_ps(alpha1));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const __m512 _p0 = _mm512_set1_ps(*pS0++);
                        const __m512 _p1 = _mm512_set1_ps(*pS1++);
                        const __m512 _v0 = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pV));
                        _out00 = _mm512_fmadd_ps(_v0, _p0, _out00);
                        _out10 = _mm512_fmadd_ps(_v0, _p1, _out10);
                        const __m512 _v1 = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)(pV + 16)));
                        _out01 = _mm512_fmadd_ps(_v1, _p0, _out01);
                        _out11 = _mm512_fmadd_ps(_v1, _p1, _out11);
                        const __m512 _v2 = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)(pV + 32)));
                        _out02 = _mm512_fmadd_ps(_v2, _p0, _out02);
                        _out12 = _mm512_fmadd_ps(_v2, _p1, _out12);
                        const __m512 _v3 = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)(pV + 48)));
                        _out03 = _mm512_fmadd_ps(_v3, _p0, _out03);
                        _out13 = _mm512_fmadd_ps(_v3, _p1, _out13);
                        pV += value_dim;
                    }
                    _mm512_storeu_ps(outptr0, _out00);
                    _mm512_storeu_ps(outptr0 + 16, _out01);
                    _mm512_storeu_ps(outptr0 + 32, _out02);
                    _mm512_storeu_ps(outptr0 + 48, _out03);
                    _mm512_storeu_ps(outptr1, _out10);
                    _mm512_storeu_ps(outptr1 + 16, _out11);
                    _mm512_storeu_ps(outptr1 + 32, _out12);
                    _mm512_storeu_ps(outptr1 + 48, _out13);
                    outptr0 += 64;
                    outptr1 += 64;
                    valueptr += 64;
                }
                for (; d + 15 < value_dim; d += 16)
                {
                    __m512 _out0 = _mm512_setzero_ps();
                    __m512 _out1 = _mm512_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm512_mul_ps(_mm512_loadu_ps(outptr0), _mm512_set1_ps(alpha0));
                        _out1 = _mm512_mul_ps(_mm512_loadu_ps(outptr1), _mm512_set1_ps(alpha1));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const __m512 _v = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pV));
                        _out0 = _mm512_fmadd_ps(_v, _mm512_set1_ps(*pS0++), _out0);
                        _out1 = _mm512_fmadd_ps(_v, _mm512_set1_ps(*pS1++), _out1);
                        pV += value_dim;
                    }
                    _mm512_storeu_ps(outptr0, _out0);
                    _mm512_storeu_ps(outptr1, _out1);
                    outptr0 += 16;
                    outptr1 += 16;
                    valueptr += 16;
                }
#else
                for (; d + 15 < value_dim; d += 16)
                {
                    __m256 _out00 = _mm256_setzero_ps();
                    __m256 _out01 = _mm256_setzero_ps();
                    __m256 _out10 = _mm256_setzero_ps();
                    __m256 _out11 = _mm256_setzero_ps();

                    if (n != 0)
                    {
                        _out00 = _mm256_mul_ps(_mm256_loadu_ps(outptr0), _mm256_set1_ps(alpha0));
                        _out01 = _mm256_mul_ps(_mm256_loadu_ps(outptr0 + 8), _mm256_set1_ps(alpha0));
                        _out10 = _mm256_mul_ps(_mm256_loadu_ps(outptr1), _mm256_set1_ps(alpha1));
                        _out11 = _mm256_mul_ps(_mm256_loadu_ps(outptr1 + 8), _mm256_set1_ps(alpha1));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const __m256 _p0 = _mm256_set1_ps(*pS0++);
                        const __m256 _p1 = _mm256_set1_ps(*pS1++);
                        const __m256 _v0 = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pV));
                        _out00 = _mm256_comp_fmadd_ps(_v0, _p0, _out00);
                        _out10 = _mm256_comp_fmadd_ps(_v0, _p1, _out10);
                        const __m256 _v1 = bfloat2float_avx(_mm_loadu_si128((const __m128i*)(pV + 8)));
                        _out01 = _mm256_comp_fmadd_ps(_v1, _p0, _out01);
                        _out11 = _mm256_comp_fmadd_ps(_v1, _p1, _out11);
                        pV += value_dim;
                    }
                    _mm256_storeu_ps(outptr0, _out00);
                    _mm256_storeu_ps(outptr0 + 8, _out01);
                    _mm256_storeu_ps(outptr1, _out10);
                    _mm256_storeu_ps(outptr1 + 8, _out11);
                    outptr0 += 16;
                    outptr1 += 16;
                    valueptr += 16;
                }
#endif // __AVX512F__
                for (; d + 7 < value_dim; d += 8)
                {
                    __m256 _out0 = _mm256_setzero_ps();
                    __m256 _out1 = _mm256_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm256_mul_ps(_mm256_loadu_ps(outptr0), _mm256_set1_ps(alpha0));
                        _out1 = _mm256_mul_ps(_mm256_loadu_ps(outptr1), _mm256_set1_ps(alpha1));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const __m256 _v = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pV));
                        _out0 = _mm256_comp_fmadd_ps(_v, _mm256_set1_ps(*pS0++), _out0);
                        _out1 = _mm256_comp_fmadd_ps(_v, _mm256_set1_ps(*pS1++), _out1);
                        pV += value_dim;
                    }
                    _mm256_storeu_ps(outptr0, _out0);
                    _mm256_storeu_ps(outptr1, _out1);
                    outptr0 += 8;
                    outptr1 += 8;
                    valueptr += 8;
                }
#else
                for (; d + 7 < value_dim; d += 8)
                {
                    __m128 _out00 = _mm_setzero_ps();
                    __m128 _out01 = _mm_setzero_ps();
                    __m128 _out10 = _mm_setzero_ps();
                    __m128 _out11 = _mm_setzero_ps();

                    if (n != 0)
                    {
                        _out00 = _mm_mul_ps(_mm_loadu_ps(outptr0), _mm_set1_ps(alpha0));
                        _out01 = _mm_mul_ps(_mm_loadu_ps(outptr0 + 4), _mm_set1_ps(alpha0));
                        _out10 = _mm_mul_ps(_mm_loadu_ps(outptr1), _mm_set1_ps(alpha1));
                        _out11 = _mm_mul_ps(_mm_loadu_ps(outptr1 + 4), _mm_set1_ps(alpha1));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const __m128 _p0 = _mm_set1_ps(*pS0++);
                        const __m128 _p1 = _mm_set1_ps(*pS1++);
                        const __m128 _v0 = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pV));
                        _out00 = _mm_comp_fmadd_ps(_v0, _p0, _out00);
                        _out10 = _mm_comp_fmadd_ps(_v0, _p1, _out10);
                        const __m128 _v1 = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)(pV + 4)));
                        _out01 = _mm_comp_fmadd_ps(_v1, _p0, _out01);
                        _out11 = _mm_comp_fmadd_ps(_v1, _p1, _out11);
                        pV += value_dim;
                    }
                    _mm_storeu_ps(outptr0, _out00);
                    _mm_storeu_ps(outptr0 + 4, _out01);
                    _mm_storeu_ps(outptr1, _out10);
                    _mm_storeu_ps(outptr1 + 4, _out11);
                    outptr0 += 8;
                    outptr1 += 8;
                    valueptr += 8;
                }
#endif // __AVX__
                for (; d + 3 < value_dim; d += 4)
                {
                    __m128 _out0 = _mm_setzero_ps();
                    __m128 _out1 = _mm_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm_mul_ps(_mm_loadu_ps(outptr0), _mm_set1_ps(alpha0));
                        _out1 = _mm_mul_ps(_mm_loadu_ps(outptr1), _mm_set1_ps(alpha1));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const __m128 _v = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pV));
                        _out0 = _mm_comp_fmadd_ps(_v, _mm_set1_ps(*pS0++), _out0);
                        _out1 = _mm_comp_fmadd_ps(_v, _mm_set1_ps(*pS1++), _out1);
                        pV += value_dim;
                    }
                    _mm_storeu_ps(outptr0, _out0);
                    _mm_storeu_ps(outptr1, _out1);
                    outptr0 += 4;
                    outptr1 += 4;
                    valueptr += 4;
                }
#endif // __SSE2__
                for (; d < value_dim; d++)
                {
                    float sum0 = 0.f;
                    float sum1 = 0.f;

                    if (n != 0)
                    {
                        sum0 = *outptr0 * alpha0;
                        sum1 = *outptr1 * alpha1;
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS0 = score0;
                    const float* pS1 = score1;
                    for (int j = 0; j < max_jj; j++)
                    {
                        const float v = bfloat16_to_float32(*pV);
                        sum0 += *pS0++ * v;
                        sum1 += *pS1++ * v;
                        pV += value_dim;
                    }
                    *outptr0++ = sum0;
                    *outptr1++ = sum1;
                    valueptr++;
                }
            }
        }

        sdpa_decode_store_output2(out0, out1, l0, l1, top_blob, q);
    }

    for (; qq < max_qq; qq++)
    {
        const int q = q0 + qq;
        const int head_dim = query.w;
        const int value_dim = value.w;

        const unsigned short* query_ptr = query.channel(q);
        const unsigned short* mask = attn_mask_blob;
        if (attn_mask_blob.c > 1)
            mask = attn_mask_blob.channel(q);

        float* workspace_ptr = workspace;
        float* score = workspace_ptr;
        float* out = workspace_ptr + block_n;

        const Mat key_head = key.channel(g);
        const Mat value_head = value.channel(g);

        float m = -FLT_MAX;
        float l = 0.f;

        for (int n = 0; n < key_seqlen; n += block_n)
        {
            const int max_jj = std::min(key_seqlen - n, block_n);
            float block_max = -FLT_MAX;
            // qk
            {
                const unsigned short* pK = key_head.row<const unsigned short>(n);
                float* pS = score;
                const unsigned short* maskptr = mask ? mask + n : 0;
                for (int j = 0; j < max_jj; j++)
                {
                    const unsigned short* pQ = query_ptr;
                    float sum;
#if __SSE2__
#if __AVX__
#if __AVX512F__
#if __AVX512BF16__
                    __m512 _sum_bf16 = _mm512_setzero_ps();
#endif // __AVX512BF16__
                    __m512 _sum_avx512 = _mm512_setzero_ps();
#endif // __AVX512F__
                    __m256 _sum_avx = _mm256_setzero_ps();
#endif // __AVX__
                    __m128 _sum = _mm_setzero_ps();
#endif // __SSE2__
                    sum = 0.f;

                    int i = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
#if __AVX512BF16__
                    for (; i + 31 < head_dim; i += 32)
                    {
                        __m512i _q = _mm512_loadu_si512((const __m512i*)pQ);
                        __m512i _k = _mm512_loadu_si512((const __m512i*)pK);
                        _sum_bf16 = _mm512_dpbf16_ps(_sum_bf16, (__m512bh)_q, (__m512bh)_k);
                        pQ += 32;
                        pK += 32;
                    }
#endif // __AVX512BF16__
                    for (; i + 15 < head_dim; i += 16)
                    {
                        __m512 _q = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pQ));
                        __m512 _k = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pK));
                        _sum_avx512 = _mm512_fmadd_ps(_q, _k, _sum_avx512);
                        pQ += 16;
                        pK += 16;
                    }
#endif // __AVX512F__
                    for (; i + 7 < head_dim; i += 8)
                    {
                        __m256 _q = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pQ));
                        __m256 _k = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pK));
                        _sum_avx = _mm256_comp_fmadd_ps(_q, _k, _sum_avx);
                        pQ += 8;
                        pK += 8;
                    }
#endif // __AVX__
                    for (; i + 3 < head_dim; i += 4)
                    {
                        __m128 _q = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pQ));
                        __m128 _k = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pK));
                        _sum = _mm_comp_fmadd_ps(_q, _k, _sum);
                        pQ += 4;
                        pK += 4;
                    }
#endif // __SSE2__
                    for (; i < head_dim; i++)
                    {
                        sum += bfloat16_to_float32(*pQ) * bfloat16_to_float32(*pK);
                        pQ++;
                        pK++;
                    }

#if __SSE2__
#if __AVX__
#if __AVX512F__
#if __AVX512BF16__
                    sum += _mm512_comp_reduce_add_ps(_sum_bf16);
#endif // __AVX512BF16__
                    sum += _mm512_comp_reduce_add_ps(_sum_avx512);
#endif // __AVX512F__
                    sum += _mm256_reduce_add_ps(_sum_avx);
#endif // __AVX__
                    sum += _mm_reduce_add_ps(_sum);
#endif // __SSE2__
                    float s = sum * scale;
                    if (maskptr)
                    {
                        s += bfloat16_to_float32(*maskptr);
                        maskptr++;
                    }
                    *pS++ = s;
                    block_max = std::max(block_max, s);
                }
            }

            float alpha;

            // online softmax
            {
                const float m_new = std::max(m, block_max);
                alpha = n == 0 ? 0.f : expf(m - m_new);
                {
#if __SSE2__
#if __AVX__
#if __AVX512F__
                    __m512 _sum_avx512 = _mm512_setzero_ps();
                    __m512 _max_avx512 = _mm512_set1_ps(m_new);
#endif // __AVX512F__
                    __m256 _sum_avx = _mm256_setzero_ps();
                    __m256 _max_avx = _mm256_set1_ps(m_new);
#endif // __AVX__
                    __m128 _sum = _mm_setzero_ps();
                    __m128 _max = _mm_set1_ps(m_new);
#endif // __SSE2__
                    float sum = 0.f;

                    float* pS = score;
                    int i = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                    for (; i + 15 < max_jj; i += 16)
                    {
                        __m512 _p = _mm512_loadu_ps(pS);
                        _p = exp512_ps(_mm512_sub_ps(_p, _max_avx512));
                        _mm512_storeu_ps(pS, _p);
                        pS += 16;
                        _sum_avx512 = _mm512_add_ps(_sum_avx512, _p);
                    }
#endif // __AVX512F__
                    for (; i + 7 < max_jj; i += 8)
                    {
                        __m256 _p = _mm256_loadu_ps(pS);
                        _p = exp256_ps(_mm256_sub_ps(_p, _max_avx));
                        _mm256_storeu_ps(pS, _p);
                        pS += 8;
                        _sum_avx = _mm256_add_ps(_sum_avx, _p);
                    }
#endif // __AVX__
                    for (; i + 3 < max_jj; i += 4)
                    {
                        __m128 _p = _mm_loadu_ps(pS);
                        _p = exp_ps(_mm_sub_ps(_p, _max));
                        _mm_storeu_ps(pS, _p);
                        pS += 4;
                        _sum = _mm_add_ps(_sum, _p);
                    }
#endif // __SSE2__
                    for (; i < max_jj; i++)
                    {
                        *pS = expf(*pS - m_new);
                        sum += *pS;
                        pS++;
                    }

#if __SSE2__
#if __AVX__
#if __AVX512F__
                    sum += _mm512_comp_reduce_add_ps(_sum_avx512);
#endif // __AVX512F__
                    sum += _mm256_reduce_add_ps(_sum_avx);
#endif // __AVX__
                    sum += _mm_reduce_add_ps(_sum);
#endif // __SSE2__

                    l = l * alpha + sum;
                }
                m = m_new;
            }

            // pv
            {
                const unsigned short* value_base = value_head.row<const unsigned short>(n);
                float* outptr = out;
                const unsigned short* valueptr = value_base;
                int d = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                for (; d + 63 < value_dim; d += 64)
                {
                    __m512 _out0 = _mm512_setzero_ps();
                    __m512 _out1 = _mm512_setzero_ps();
                    __m512 _out2 = _mm512_setzero_ps();
                    __m512 _out3 = _mm512_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm512_mul_ps(_mm512_loadu_ps(outptr), _mm512_set1_ps(alpha));
                        _out1 = _mm512_mul_ps(_mm512_loadu_ps(outptr + 16), _mm512_set1_ps(alpha));
                        _out2 = _mm512_mul_ps(_mm512_loadu_ps(outptr + 32), _mm512_set1_ps(alpha));
                        _out3 = _mm512_mul_ps(_mm512_loadu_ps(outptr + 48), _mm512_set1_ps(alpha));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        __m512 _p = _mm512_set1_ps(*pS++);
                        _out0 = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pV)), _p, _out0);
                        _out1 = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)(pV + 16))), _p, _out1);
                        _out2 = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)(pV + 32))), _p, _out2);
                        _out3 = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)(pV + 48))), _p, _out3);
                        pV += value_dim;
                    }
                    _mm512_storeu_ps(outptr, _out0);
                    _mm512_storeu_ps(outptr + 16, _out1);
                    _mm512_storeu_ps(outptr + 32, _out2);
                    _mm512_storeu_ps(outptr + 48, _out3);
                    outptr += 64;
                    valueptr += 64;
                }

                for (; d + 15 < value_dim; d += 16)
                {
                    __m512 _out = n == 0 ? _mm512_setzero_ps() : _mm512_mul_ps(_mm512_loadu_ps(outptr), _mm512_set1_ps(alpha));
                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        _out = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pV)), _mm512_set1_ps(*pS++), _out);
                        pV += value_dim;
                    }
                    _mm512_storeu_ps(outptr, _out);
                    outptr += 16;
                    valueptr += 16;
                }
#else
                for (; d + 15 < value_dim; d += 16)
                {
                    __m256 _out0 = _mm256_setzero_ps();
                    __m256 _out1 = _mm256_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm256_mul_ps(_mm256_loadu_ps(outptr), _mm256_set1_ps(alpha));
                        _out1 = _mm256_mul_ps(_mm256_loadu_ps(outptr + 8), _mm256_set1_ps(alpha));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        __m256 _p = _mm256_set1_ps(*pS++);
                        _out0 = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)pV)), _p, _out0);
                        _out1 = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)(pV + 8))), _p, _out1);
                        pV += value_dim;
                    }
                    _mm256_storeu_ps(outptr, _out0);
                    _mm256_storeu_ps(outptr + 8, _out1);
                    outptr += 16;
                    valueptr += 16;
                }
#endif // __AVX512F__

                for (; d + 7 < value_dim; d += 8)
                {
                    __m256 _out = n == 0 ? _mm256_setzero_ps() : _mm256_mul_ps(_mm256_loadu_ps(outptr), _mm256_set1_ps(alpha));
                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        _out = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)pV)), _mm256_set1_ps(*pS++), _out);
                        pV += value_dim;
                    }
                    _mm256_storeu_ps(outptr, _out);
                    outptr += 8;
                    valueptr += 8;
                }
#else
                for (; d + 7 < value_dim; d += 8)
                {
                    __m128 _out0 = _mm_setzero_ps();
                    __m128 _out1 = _mm_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm_mul_ps(_mm_loadu_ps(outptr), _mm_set1_ps(alpha));
                        _out1 = _mm_mul_ps(_mm_loadu_ps(outptr + 4), _mm_set1_ps(alpha));
                    }

                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        __m128 _p = _mm_set1_ps(*pS++);
                        _out0 = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pV)), _p, _out0);
                        _out1 = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)(pV + 4))), _p, _out1);
                        pV += value_dim;
                    }
                    _mm_storeu_ps(outptr, _out0);
                    _mm_storeu_ps(outptr + 4, _out1);
                    outptr += 8;
                    valueptr += 8;
                }
#endif // __AVX__
                for (; d + 3 < value_dim; d += 4)
                {
                    __m128 _out = n == 0 ? _mm_setzero_ps() : _mm_mul_ps(_mm_loadu_ps(outptr), _mm_set1_ps(alpha));
                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        _out = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pV)), _mm_set1_ps(*pS++), _out);
                        pV += value_dim;
                    }
                    _mm_storeu_ps(outptr, _out);
                    outptr += 4;
                    valueptr += 4;
                }
#endif // __SSE2__
                for (; d < value_dim; d++)
                {
                    float sum = n == 0 ? 0.f : *outptr * alpha;
                    const unsigned short* pV = valueptr;
                    const float* pS = score;
                    for (int j = 0; j < max_jj; j++)
                    {
                        sum += *pS++ * bfloat16_to_float32(*pV);
                        pV += value_dim;
                    }
                    *outptr++ = sum;
                    valueptr++;
                }
            }
        }

        {
            float* output = top_blob.channel(q);
            const float inv_sum = 1.f / l;
            int i = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
            __m512 _inv_sum_avx512 = _mm512_set1_ps(inv_sum);
            for (; i + 15 < value_dim; i += 16)
                _mm512_storeu_ps(output + i, _mm512_mul_ps(_mm512_loadu_ps(out + i), _inv_sum_avx512));
#endif // __AVX512F__
            __m256 _inv_sum_avx = _mm256_set1_ps(inv_sum);
            for (; i + 7 < value_dim; i += 8)
                _mm256_storeu_ps(output + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), _inv_sum_avx));
#endif // __AVX__
            __m128 _inv_sum = _mm_set1_ps(inv_sum);
            for (; i + 3 < value_dim; i += 4)
                _mm_storeu_ps(output + i, _mm_mul_ps(_mm_loadu_ps(out + i), _inv_sum));
#endif // __SSE2__
            for (; i < value_dim; i++)
                output[i] = out[i] * inv_sum;
        }
    }
}

static int sdpa_decode_bf16s(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_AVX512BF16 && __AVX512F__ && !__AVX512BF16__
    if (ncnn::cpu_support_x86_avx512_bf16())
        return sdpa_decode_bf16s_avx512bf16(query, key, value, attn_mask_blob, top_blob, scale, opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXNECONVERT && __AVX__ && !__AVX512F__ && !__AVXNECONVERT__
    if (ncnn::cpu_support_x86_avx_ne_convert())
        return sdpa_decode_bf16s_avxneconvert(query, key, value, attn_mask_blob, top_blob, scale, opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVX512BF16__
    if (ncnn::cpu_support_x86_avx2())
        return sdpa_decode_bf16s_avx2(query, key, value, attn_mask_blob, top_blob, scale, opt);
#endif

    const int num_query_heads = query.c;
    const int num_kv_heads = key.c;
    const int key_seqlen = key.h;
    const int value_dim = value.w;
    const int num_query_heads_per_kv_head = num_query_heads / num_kv_heads;
    const int block_q = sdpa_decode_get_optimal_tile_q(num_query_heads_per_kv_head);
    const int num_qblocks = (num_query_heads_per_kv_head + block_q - 1) / block_q;
    const int num_tasks = num_kv_heads * num_qblocks * query.h;
    const int num_workspaces = std::min(opt.num_threads, num_tasks);
    const int block_n = sdpa_get_optimal_tile_n(query.w, value_dim, key_seqlen, 2, 2, 2, attn_mask_blob.empty() ? 0 : 2, block_q);

    const bool pack_query = block_q >= 4;
    const size_t score_workspace_size = (size_t)block_q * block_n * sizeof(float);
    const size_t output_workspace_size = (size_t)block_q * value_dim * sizeof(float);
    const size_t l_workspace_size = pack_query ? (size_t)block_q * sizeof(float) : 0;
    const size_t query_workspace_size = pack_query ? (size_t)block_q * query.w * sizeof(unsigned short) : 0;
    const size_t workspace_size = alignSize(score_workspace_size + output_workspace_size + l_workspace_size + query_workspace_size, 64);
    Mat workspace((int)(workspace_size / sizeof(float)), 1, num_workspaces, 4u, opt.workspace_allocator);
    if (workspace.empty())
        return -100;

    if (num_tasks == 1)
    {
        sdpa_decode_tile_bf16s(query, key, value, attn_mask_blob, top_blob, scale, 0, num_query_heads, 0, block_n, workspace);
        return 0;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int task_id = 0; task_id < num_tasks; task_id++)
    {
        const int g = task_id / (num_qblocks * query.h);
        const int qblock_id = task_id / query.h % num_qblocks;
        const int q0 = g * num_query_heads_per_kv_head + qblock_id * block_q;
        const int max_qq = std::min(num_query_heads_per_kv_head - qblock_id * block_q, block_q);

        Mat workspace_tile = workspace.channel(num_tasks <= opt.num_threads ? task_id : get_omp_thread_num());
        if (query.h == 1)
        {
            sdpa_decode_tile_bf16s(query, key, value, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_n, workspace_tile);
        }
        else
        {
            const int i = task_id % query.h;
            const Mat query_row = sdpa_decode_row(query, i);
            const Mat mask_row = sdpa_decode_row(attn_mask_blob, i);
            Mat output_row = sdpa_decode_row(top_blob, i);
            sdpa_decode_tile_bf16s(query_row, key, value, mask_row, output_row, scale, q0, max_qq, g, block_n, workspace_tile);
        }
    }

    return 0;
}

static void sdpa_decode_kvcache_small_tile_bf16s(const Mat& query, const Mat& key_cache, const Mat& value_cache, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_n, Mat& workspace)
{
#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma())
    {
        sdpa_decode_kvcache_small_tile_bf16s_fma(query, key_cache, value_cache, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_n, workspace);
        return;
    }
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma4())
    {
        sdpa_decode_kvcache_small_tile_bf16s_fma4(query, key_cache, value_cache, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_n, workspace);
        return;
    }
#endif

    const int head_dim = query.w;
    const int value_dim = value_cache.w;
    const int key_seqlen = key_cache.h;
    const int NR = sdpa_get_panel_width();
    const int score_workspace_size = max_qq * block_n;
    const int out_workspace_size = max_qq * value_dim;
    Mat scoreT = workspace.range(0, score_workspace_size);
    Mat outT = workspace.range(score_workspace_size, out_workspace_size);
    float* scoreT_ptr = scoreT;
    float* outT_ptr = outT;
    const Mat key_cache_head = key_cache.channel(g);
    const Mat value_cache_head = value_cache.channel(g);

    int qq = 0;
    for (; qq + 1 < max_qq; qq += 2)
    {
        const int q = q0 + qq;
        const unsigned short* query_ptr = query.channel(q);
        const size_t query_cstep = query.cstep * query.elempack;
        const unsigned short* mask = attn_mask_blob;
        if (attn_mask_blob.c > 1)
            mask = attn_mask_blob.channel(q);
        const size_t mask_cstep = attn_mask_blob.c > 1 ? attn_mask_blob.cstep : 0;

        float* score0 = scoreT_ptr + (size_t)qq * block_n;
        float* score1 = score0 + block_n;
        float* out0 = outT_ptr + (size_t)qq * value_dim;
        float* out1 = out0 + value_dim;
        float m0 = -FLT_MAX;
        float m1 = -FLT_MAX;
        float l0 = 0.f;
        float l1 = 0.f;

        for (int n = 0; n < key_seqlen; n += block_n)
        {
            const int max_jj = std::min(key_seqlen - n, block_n);
            float block_max0 = -FLT_MAX;
            float block_max1 = -FLT_MAX;

            // qk
            {
                for (int jj = 0; jj < max_jj; jj += NR)
                {
                    const int max_nn = std::min(NR, max_jj - jj);
                    const unsigned short* key_panel = (const unsigned short*)key_cache_head + (size_t)(n + jj) * head_dim;
                    float* scoreptr0 = score0 + jj;
                    float* scoreptr1 = score1 + jj;
                    const unsigned short* maskptr0 = mask ? mask + n + jj : 0;
                    const unsigned short* maskptr1 = maskptr0 ? maskptr0 + mask_cstep : 0;
                    int k = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                    for (; k + 15 < max_nn; k += 16)
                    {
                        __m512 _sum0 = _mm512_setzero_ps();
                        __m512 _sum1 = _mm512_setzero_ps();
                        const unsigned short* pA = query_ptr;
                        const unsigned short* pK = key_panel + k;
                        int d = 0;
#if __AVX512BF16__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m512i _k = _mm512_loadu_si512((const __m512i*)pK);
                            _sum0 = _mm512_dpbf16_ps(_sum0, (__m512bh)_mm512_set1_epi32(sdpa_load_bf16_pair(pA)), (__m512bh)_k);
                            _sum1 = _mm512_dpbf16_ps(_sum1, (__m512bh)_mm512_set1_epi32(sdpa_load_bf16_pair(pA + query_cstep)), (__m512bh)_k);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
                        for (; d < head_dim; d++)
                        {
                            __m512 _k = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pK));
                            _sum0 = _mm512_fmadd_ps(_mm512_set1_ps(bfloat16_to_float32(pA[0])), _k, _sum0);
                            _sum1 = _mm512_fmadd_ps(_mm512_set1_ps(bfloat16_to_float32(pA[query_cstep])), _k, _sum1);
                            pA++;
                            pK += NR;
                        }
                        _sum0 = _mm512_mul_ps(_sum0, _mm512_set1_ps(scale));
                        _sum1 = _mm512_mul_ps(_sum1, _mm512_set1_ps(scale));
                        if (maskptr0)
                        {
                            _sum0 = _mm512_add_ps(_sum0, bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)maskptr0)));
                            _sum1 = _mm512_add_ps(_sum1, bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)maskptr1)));
                            maskptr0 += 16;
                            maskptr1 += 16;
                        }
                        _mm512_storeu_ps(scoreptr0, _sum0);
                        _mm512_storeu_ps(scoreptr1, _sum1);
                        scoreptr0 += 16;
                        scoreptr1 += 16;
                        block_max0 = std::max(block_max0, _mm512_comp_reduce_max_ps(_sum0));
                        block_max1 = std::max(block_max1, _mm512_comp_reduce_max_ps(_sum1));
                    }
#endif // __AVX512F__
                    for (; k + 7 < max_nn; k += 8)
                    {
                        __m256 _sum0 = _mm256_setzero_ps();
                        __m256 _sum1 = _mm256_setzero_ps();
                        const unsigned short* pA = query_ptr;
                        const unsigned short* pK = key_panel + k;
                        int d = 0;
#if __AVX512BF16__
#if _MSC_VER
                        __m256 _sum2 = _mm256_setzero_ps();
                        __m256 _sum3 = _mm256_setzero_ps();
                        __m256i _mask = _mm256_set1_epi32(0xffff0000);
#endif
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m256i _pA0 = _mm256_set1_epi32(sdpa_load_bf16_pair(pA));
                            __m256i _pA1 = _mm256_set1_epi32(sdpa_load_bf16_pair(pA + query_cstep));
                            __m256i _pB = _mm256_loadu_si256((const __m256i*)pK);
#if _MSC_VER
                            // msvc crash here  --- nihui
                            __m256 _pA00 = _mm256_castsi256_ps(_mm256_slli_epi32(_pA0, 16));
                            __m256 _pA10 = _mm256_castsi256_ps(_mm256_slli_epi32(_pA1, 16));
                            __m256 _pB0 = _mm256_castsi256_ps(_mm256_slli_epi32(_pB, 16));
                            __m256 _pA01 = _mm256_castsi256_ps(_mm256_and_si256(_pA0, _mask));
                            __m256 _pA11 = _mm256_castsi256_ps(_mm256_and_si256(_pA1, _mask));
                            __m256 _pB1 = _mm256_castsi256_ps(_mm256_and_si256(_pB, _mask));
                            _sum0 = _mm256_comp_fmadd_ps(_pA00, _pB0, _sum0);
                            _sum1 = _mm256_comp_fmadd_ps(_pA10, _pB0, _sum1);
                            _sum2 = _mm256_comp_fmadd_ps(_pA01, _pB1, _sum2);
                            _sum3 = _mm256_comp_fmadd_ps(_pA11, _pB1, _sum3);
#else
                            _sum0 = _mm256_dpbf16_ps(_sum0, (__m256bh)_pA0, (__m256bh)_pB);
                            _sum1 = _mm256_dpbf16_ps(_sum1, (__m256bh)_pA1, (__m256bh)_pB);
#endif
                            pA += 2;
                            pK += NR * 2;
                        }
#if _MSC_VER
                        _sum0 = _mm256_add_ps(_sum0, _sum2);
                        _sum1 = _mm256_add_ps(_sum1, _sum3);
#endif
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m256 _k0 = _mm256_cvtneebf16_ps((const __m256bh*)pK);
                            __m256 _k1 = _mm256_cvtneobf16_ps((const __m256bh*)pK);
                            _sum0 = _mm256_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA), _k0, _sum0);
                            _sum1 = _mm256_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA + query_cstep), _k0, _sum1);
                            _sum0 = _mm256_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA + 1), _k1, _sum0);
                            _sum1 = _mm256_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA + query_cstep + 1), _k1, _sum1);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            __m256 _k = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pK));
                            _sum0 = _mm256_comp_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA), _k, _sum0);
                            _sum1 = _mm256_comp_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA + query_cstep), _k, _sum1);
                            pA++;
                            pK += NR;
                        }
                        _sum0 = _mm256_mul_ps(_sum0, _mm256_set1_ps(scale));
                        _sum1 = _mm256_mul_ps(_sum1, _mm256_set1_ps(scale));
                        if (maskptr0)
                        {
                            _sum0 = _mm256_add_ps(_sum0, bfloat2float_avx(_mm_loadu_si128((const __m128i*)maskptr0)));
                            _sum1 = _mm256_add_ps(_sum1, bfloat2float_avx(_mm_loadu_si128((const __m128i*)maskptr1)));
                            maskptr0 += 8;
                            maskptr1 += 8;
                        }
                        _mm256_storeu_ps(scoreptr0, _sum0);
                        _mm256_storeu_ps(scoreptr1, _sum1);
                        scoreptr0 += 8;
                        scoreptr1 += 8;
                        block_max0 = std::max(block_max0, _mm256_reduce_max_ps(_sum0));
                        block_max1 = std::max(block_max1, _mm256_reduce_max_ps(_sum1));
                    }
#endif // __AVX__
                    for (; k + 3 < max_nn; k += 4)
                    {
                        __m128 _sum0 = _mm_setzero_ps();
                        __m128 _sum1 = _mm_setzero_ps();
                        const unsigned short* pA = query_ptr;
                        const unsigned short* pK = key_panel + k;
                        int d = 0;
#if __AVX512BF16__
#if _MSC_VER
                        __m128 _sum2 = _mm_setzero_ps();
                        __m128 _sum3 = _mm_setzero_ps();
                        __m128i _mask = _mm_set1_epi32(0xffff0000);
#endif
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128i _pA0 = _mm_set1_epi32(sdpa_load_bf16_pair(pA));
                            __m128i _pA1 = _mm_set1_epi32(sdpa_load_bf16_pair(pA + query_cstep));
                            __m128i _pB = _mm_loadu_si128((const __m128i*)pK);
#if _MSC_VER
                            // msvc crash here  --- nihui
                            __m128 _pA00 = _mm_castsi128_ps(_mm_slli_epi32(_pA0, 16));
                            __m128 _pA10 = _mm_castsi128_ps(_mm_slli_epi32(_pA1, 16));
                            __m128 _pB0 = _mm_castsi128_ps(_mm_slli_epi32(_pB, 16));
                            __m128 _pA01 = _mm_castsi128_ps(_mm_and_si128(_pA0, _mask));
                            __m128 _pA11 = _mm_castsi128_ps(_mm_and_si128(_pA1, _mask));
                            __m128 _pB1 = _mm_castsi128_ps(_mm_and_si128(_pB, _mask));
                            _sum0 = _mm_comp_fmadd_ps(_pA00, _pB0, _sum0);
                            _sum1 = _mm_comp_fmadd_ps(_pA10, _pB0, _sum1);
                            _sum2 = _mm_comp_fmadd_ps(_pA01, _pB1, _sum2);
                            _sum3 = _mm_comp_fmadd_ps(_pA11, _pB1, _sum3);
#else
                            _sum0 = _mm_dpbf16_ps(_sum0, (__m128bh)_pA0, (__m128bh)_pB);
                            _sum1 = _mm_dpbf16_ps(_sum1, (__m128bh)_pA1, (__m128bh)_pB);
#endif
                            pA += 2;
                            pK += NR * 2;
                        }
#if _MSC_VER
                        _sum0 = _mm_add_ps(_sum0, _sum2);
                        _sum1 = _mm_add_ps(_sum1, _sum3);
#endif
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128 _k0 = _mm_cvtneebf16_ps((const __m128bh*)pK);
                            __m128 _k1 = _mm_cvtneobf16_ps((const __m128bh*)pK);
                            _sum0 = _mm_fmadd_ps(_mm_comp_bcstnebf16_ps(pA), _k0, _sum0);
                            _sum1 = _mm_fmadd_ps(_mm_comp_bcstnebf16_ps(pA + query_cstep), _k0, _sum1);
                            _sum0 = _mm_fmadd_ps(_mm_comp_bcstnebf16_ps(pA + 1), _k1, _sum0);
                            _sum1 = _mm_fmadd_ps(_mm_comp_bcstnebf16_ps(pA + query_cstep + 1), _k1, _sum1);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            __m128 _k = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pK));
                            _sum0 = _mm_comp_fmadd_ps(_mm_comp_bcstnebf16_ps(pA), _k, _sum0);
                            _sum1 = _mm_comp_fmadd_ps(_mm_comp_bcstnebf16_ps(pA + query_cstep), _k, _sum1);
                            pA++;
                            pK += NR;
                        }
                        _sum0 = _mm_mul_ps(_sum0, _mm_set1_ps(scale));
                        _sum1 = _mm_mul_ps(_sum1, _mm_set1_ps(scale));
                        if (maskptr0)
                        {
                            _sum0 = _mm_add_ps(_sum0, bfloat2float_sse(_mm_loadl_epi64((const __m128i*)maskptr0)));
                            _sum1 = _mm_add_ps(_sum1, bfloat2float_sse(_mm_loadl_epi64((const __m128i*)maskptr1)));
                            maskptr0 += 4;
                            maskptr1 += 4;
                        }
                        _mm_storeu_ps(scoreptr0, _sum0);
                        _mm_storeu_ps(scoreptr1, _sum1);
                        scoreptr0 += 4;
                        scoreptr1 += 4;
                        block_max0 = std::max(block_max0, _mm_reduce_max_ps(_sum0));
                        block_max1 = std::max(block_max1, _mm_reduce_max_ps(_sum1));
                    }
#endif // __SSE2__
                    for (; k + 1 < max_nn; k += 2)
                    {
                        const unsigned short* pK = key_panel + k;
                        float sum00 = 0.f;
                        float sum01 = 0.f;
                        float sum10 = 0.f;
                        float sum11 = 0.f;
                        const unsigned short* pA = query_ptr;
                        int d = 0;
#if __AVX512BF16__
                        pK = key_panel + k * 2;
                        __m128 _sum = _mm_setzero_ps();
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128i _q0 = _mm_set1_epi32(sdpa_load_bf16_pair(pA));
                            __m128i _q1 = _mm_set1_epi32(sdpa_load_bf16_pair(pA + query_cstep));
                            __m128i _k0 = _mm_set1_epi32(sdpa_load_bf16_pair(pK));
                            __m128i _k1 = _mm_set1_epi32(sdpa_load_bf16_pair(pK + 2));
                            __m128i _q = _mm_unpacklo_epi64(_q0, _q1);
                            __m128i _k = _mm_unpacklo_epi32(_k0, _k1);
                            _sum = _mm_dpbf16_ps(_sum, (__m128bh)_q, (__m128bh)_k);
                            pA += 2;
                            pK += NR * 2;
                        }
                        sum00 = _mm_cvtss_f32(_sum);
                        sum01 = _mm_cvtss_f32(_mm_shuffle_ps(_sum, _sum, _MM_SHUFFLE(1, 1, 1, 1)));
                        sum10 = _mm_cvtss_f32(_mm_movehl_ps(_sum, _sum));
                        sum11 = _mm_cvtss_f32(_mm_shuffle_ps(_sum, _sum, _MM_SHUFFLE(3, 3, 3, 3)));
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            const float q00 = bfloat16_to_float32(pA[0]);
                            const float q01 = bfloat16_to_float32(pA[1]);
                            const float q10 = bfloat16_to_float32(pA[query_cstep]);
                            const float q11 = bfloat16_to_float32(pA[query_cstep + 1]);
                            sum00 += q00 * bfloat16_to_float32(pK[0]) + q01 * bfloat16_to_float32(pK[1]);
                            sum01 += q00 * bfloat16_to_float32(pK[2]) + q01 * bfloat16_to_float32(pK[3]);
                            sum10 += q10 * bfloat16_to_float32(pK[0]) + q11 * bfloat16_to_float32(pK[1]);
                            sum11 += q10 * bfloat16_to_float32(pK[2]) + q11 * bfloat16_to_float32(pK[3]);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            const float k0 = bfloat16_to_float32(pK[0]);
                            const float k1 = bfloat16_to_float32(pK[1]);
                            const float qv0 = bfloat16_to_float32(pA[0]);
                            const float qv1 = bfloat16_to_float32(pA[query_cstep]);
                            sum00 += qv0 * k0;
                            sum01 += qv0 * k1;
                            sum10 += qv1 * k0;
                            sum11 += qv1 * k1;
                            pA++;
                            pK += NR;
                        }
                        sum00 = sum00 * scale + (maskptr0 ? bfloat16_to_float32(maskptr0[0]) : 0.f);
                        sum01 = sum01 * scale + (maskptr0 ? bfloat16_to_float32(maskptr0[1]) : 0.f);
                        sum10 = sum10 * scale + (maskptr1 ? bfloat16_to_float32(maskptr1[0]) : 0.f);
                        sum11 = sum11 * scale + (maskptr1 ? bfloat16_to_float32(maskptr1[1]) : 0.f);
                        scoreptr0[0] = sum00;
                        scoreptr0[1] = sum01;
                        scoreptr1[0] = sum10;
                        scoreptr1[1] = sum11;
                        scoreptr0 += 2;
                        scoreptr1 += 2;
                        if (maskptr0)
                        {
                            maskptr0 += 2;
                            maskptr1 += 2;
                        }
                        block_max0 = std::max(block_max0, std::max(sum00, sum01));
                        block_max1 = std::max(block_max1, std::max(sum10, sum11));
                    }
                    for (; k < max_nn; k++)
                    {
                        const unsigned short* pK = key_panel + k;
                        const unsigned short* pA = query_ptr;
                        float sum0 = 0.f;
                        float sum1 = 0.f;
                        int d = 0;
#if __AVX512BF16__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            sum0 += bfloat16_to_float32(pA[0]) * bfloat16_to_float32(pK[0]);
                            sum0 += bfloat16_to_float32(pA[1]) * bfloat16_to_float32(pK[1]);
                            sum1 += bfloat16_to_float32(pA[query_cstep]) * bfloat16_to_float32(pK[0]);
                            sum1 += bfloat16_to_float32(pA[query_cstep + 1]) * bfloat16_to_float32(pK[1]);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            const float k0 = bfloat16_to_float32(pK[0]);
                            const float k1 = bfloat16_to_float32(pK[1]);
                            sum0 += bfloat16_to_float32(pA[0]) * k0 + bfloat16_to_float32(pA[1]) * k1;
                            sum1 += bfloat16_to_float32(pA[query_cstep]) * k0 + bfloat16_to_float32(pA[query_cstep + 1]) * k1;
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            const float v = bfloat16_to_float32(*pK);
                            sum0 += bfloat16_to_float32(pA[0]) * v;
                            sum1 += bfloat16_to_float32(pA[query_cstep]) * v;
                            pA++;
                            pK += NR;
                        }
                        sum0 = sum0 * scale + (maskptr0 ? bfloat16_to_float32(*maskptr0++) : 0.f);
                        sum1 = sum1 * scale + (maskptr1 ? bfloat16_to_float32(*maskptr1++) : 0.f);
                        *scoreptr0++ = sum0;
                        *scoreptr1++ = sum1;
                        block_max0 = std::max(block_max0, sum0);
                        block_max1 = std::max(block_max1, sum1);
                    }
                }
            }

            float alpha0;
            float alpha1;

            sdpa_decode_softmax2(score0, score1, max_jj, block_max0, block_max1, m0, m1, l0, l1, alpha0, alpha1);

            // pv
            {
                float* outptr0 = out0;
                float* outptr1 = out1;
                int d = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                for (; d + 15 < value_dim; d += 16)
                {
                    __m512 _out0 = _mm512_setzero_ps();
                    __m512 _out1 = _mm512_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm512_mul_ps(_mm512_loadu_ps(outptr0), _mm512_set1_ps(alpha0));
                        _out1 = _mm512_mul_ps(_mm512_loadu_ps(outptr1), _mm512_set1_ps(alpha1));
                    }

                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score0 + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            __m512 _v = bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pV));
                            _out0 = _mm512_fmadd_ps(_v, _mm512_set1_ps(pS[0]), _out0);
                            _out1 = _mm512_fmadd_ps(_v, _mm512_set1_ps(pS[block_n]), _out1);
                            pS++;
                            pV += 16;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    _mm512_storeu_ps(outptr0, _out0);
                    _mm512_storeu_ps(outptr1, _out1);
                    outptr0 += 16;
                    outptr1 += 16;
                }
#endif // __AVX512F__
                for (; d + 7 < value_dim; d += 8)
                {
                    __m256 _out0 = _mm256_setzero_ps();
                    __m256 _out1 = _mm256_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm256_mul_ps(_mm256_loadu_ps(outptr0), _mm256_set1_ps(alpha0));
                        _out1 = _mm256_mul_ps(_mm256_loadu_ps(outptr1), _mm256_set1_ps(alpha1));
                    }

                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score0 + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            __m256 _v = bfloat2float_avx(_mm_loadu_si128((const __m128i*)pV));
                            _out0 = _mm256_comp_fmadd_ps(_v, _mm256_set1_ps(pS[0]), _out0);
                            _out1 = _mm256_comp_fmadd_ps(_v, _mm256_set1_ps(pS[block_n]), _out1);
                            pS++;
                            pV += 8;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    _mm256_storeu_ps(outptr0, _out0);
                    _mm256_storeu_ps(outptr1, _out1);
                    outptr0 += 8;
                    outptr1 += 8;
                }
#endif // __AVX__
                for (; d + 3 < value_dim; d += 4)
                {
                    __m128 _out0 = _mm_setzero_ps();
                    __m128 _out1 = _mm_setzero_ps();

                    if (n != 0)
                    {
                        _out0 = _mm_mul_ps(_mm_loadu_ps(outptr0), _mm_set1_ps(alpha0));
                        _out1 = _mm_mul_ps(_mm_loadu_ps(outptr1), _mm_set1_ps(alpha1));
                    }

                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score0 + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            __m128 _v = bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pV));
                            _out0 = _mm_comp_fmadd_ps(_v, _mm_set1_ps(pS[0]), _out0);
                            _out1 = _mm_comp_fmadd_ps(_v, _mm_set1_ps(pS[block_n]), _out1);
                            pS++;
                            pV += 4;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    _mm_storeu_ps(outptr0, _out0);
                    _mm_storeu_ps(outptr1, _out1);
                    outptr0 += 4;
                    outptr1 += 4;
                }
#endif // __SSE2__
                for (; d + 1 < value_dim; d += 2)
                {
                    float sum00 = 0.f;
                    float sum01 = 0.f;
                    float sum10 = 0.f;
                    float sum11 = 0.f;

                    if (n != 0)
                    {
                        sum00 = outptr0[0] * alpha0;
                        sum01 = outptr0[1] * alpha0;
                        sum10 = outptr1[0] * alpha1;
                        sum11 = outptr1[1] * alpha1;
                    }

                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score0 + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            const float v0 = bfloat16_to_float32(pV[0]);
                            const float v1 = bfloat16_to_float32(pV[1]);
                            sum00 += pS[0] * v0;
                            sum01 += pS[0] * v1;
                            sum10 += pS[block_n] * v0;
                            sum11 += pS[block_n] * v1;
                            pS++;
                            pV += 2;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    outptr0[0] = sum00;
                    outptr0[1] = sum01;
                    outptr1[0] = sum10;
                    outptr1[1] = sum11;
                    outptr0 += 2;
                    outptr1 += 2;
                }
                for (; d < value_dim; d++)
                {
                    float sum0 = 0.f;
                    float sum1 = 0.f;

                    if (n != 0)
                    {
                        sum0 = *outptr0 * alpha0;
                        sum1 = *outptr1 * alpha1;
                    }

                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score0 + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            const float v = bfloat16_to_float32(*pV++);
                            sum0 += pS[0] * v;
                            sum1 += pS[block_n] * v;
                            pS++;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    *outptr0++ = sum0;
                    *outptr1++ = sum1;
                }
            }
        }

        sdpa_decode_store_output2(out0, out1, l0, l1, top_blob, q);
    }

    for (; qq < max_qq; qq++)
    {
        const int q = q0 + qq;
        const unsigned short* query_ptr = query.channel(q);
        const unsigned short* mask = attn_mask_blob;
        if (attn_mask_blob.c > 1)
            mask = attn_mask_blob.channel(q);

        float* score = scoreT_ptr + (size_t)qq * block_n;
        float* out = outT_ptr + (size_t)qq * value_dim;
        float m = -FLT_MAX;
        float l = 0.f;

        for (int n = 0; n < key_seqlen; n += block_n)
        {
            const int max_jj = std::min(key_seqlen - n, block_n);
            float block_max = -FLT_MAX;

            // qk
            {
                for (int jj = 0; jj < max_jj; jj += NR)
                {
                    const int max_nn = std::min(NR, max_jj - jj);
                    const unsigned short* key_panel = (const unsigned short*)key_cache_head + (size_t)(n + jj) * head_dim;
                    float* scoreptr = score + jj;
                    const unsigned short* maskptr = mask ? mask + n + jj : 0;
                    int k = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                    for (; k + 15 < max_nn; k += 16)
                    {
                        const unsigned short* pK = key_panel + k;
                        const unsigned short* pA = query_ptr;
                        __m512 _sum = _mm512_setzero_ps();
                        int d = 0;
#if __AVX512BF16__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m512i _k = _mm512_loadu_si512((const __m512i*)pK);
                            _sum = _mm512_dpbf16_ps(_sum, (__m512bh)_k, (__m512bh)_mm512_set1_epi32(sdpa_load_bf16_pair(pA)));
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
                        for (; d < head_dim; d++)
                        {
                            _sum = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pK)), _mm512_set1_ps(bfloat16_to_float32(*pA++)), _sum);
                            pK += NR;
                        }
                        _sum = _mm512_mul_ps(_sum, _mm512_set1_ps(scale));
                        if (maskptr)
                        {
                            _sum = _mm512_add_ps(_sum, bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)maskptr)));
                            maskptr += 16;
                        }
                        _mm512_storeu_ps(scoreptr, _sum);
                        scoreptr += 16;
                        block_max = std::max(block_max, _mm512_comp_reduce_max_ps(_sum));
                    }
#endif // __AVX512F__
                    for (; k + 7 < max_nn; k += 8)
                    {
                        const unsigned short* pK = key_panel + k;
                        const unsigned short* pA = query_ptr;
                        __m256 _sum = _mm256_setzero_ps();
                        int d = 0;
#if __AVX512BF16__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m256i _k = _mm256_loadu_si256((const __m256i*)pK);
                            _sum = _mm256_dpbf16_ps(_sum, (__m256bh)_k, (__m256bh)_mm256_set1_epi32(sdpa_load_bf16_pair(pA)));
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m256 _k0 = _mm256_cvtneebf16_ps((const __m256bh*)pK);
                            __m256 _k1 = _mm256_cvtneobf16_ps((const __m256bh*)pK);
                            _sum = _mm256_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA), _k0, _sum);
                            _sum = _mm256_fmadd_ps(_mm256_comp_bcstnebf16_ps(pA + 1), _k1, _sum);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            _sum = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)pK)), _mm256_comp_bcstnebf16_ps(pA), _sum);
                            pA++;
                            pK += NR;
                        }
                        _sum = _mm256_mul_ps(_sum, _mm256_set1_ps(scale));
                        if (maskptr)
                        {
                            _sum = _mm256_add_ps(_sum, bfloat2float_avx(_mm_loadu_si128((const __m128i*)maskptr)));
                            maskptr += 8;
                        }
                        _mm256_storeu_ps(scoreptr, _sum);
                        scoreptr += 8;
                        block_max = std::max(block_max, _mm256_reduce_max_ps(_sum));
                    }
#endif // __AVX__
                    for (; k + 3 < max_nn; k += 4)
                    {
                        const unsigned short* pK = key_panel + k;
                        const unsigned short* pA = query_ptr;
                        __m128 _sum = _mm_setzero_ps();
                        int d = 0;
#if __AVX512BF16__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128i _k = _mm_loadu_si128((const __m128i*)pK);
                            _sum = _mm_dpbf16_ps(_sum, (__m128bh)_k, (__m128bh)_mm_set1_epi32(sdpa_load_bf16_pair(pA)));
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128 _k0 = _mm_cvtneebf16_ps((const __m128bh*)pK);
                            __m128 _k1 = _mm_cvtneobf16_ps((const __m128bh*)pK);
                            _sum = _mm_fmadd_ps(_mm_comp_bcstnebf16_ps(pA), _k0, _sum);
                            _sum = _mm_fmadd_ps(_mm_comp_bcstnebf16_ps(pA + 1), _k1, _sum);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            _sum = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pK)), _mm_comp_bcstnebf16_ps(pA), _sum);
                            pA++;
                            pK += NR;
                        }
                        _sum = _mm_mul_ps(_sum, _mm_set1_ps(scale));
                        if (maskptr)
                        {
                            _sum = _mm_add_ps(_sum, bfloat2float_sse(_mm_loadl_epi64((const __m128i*)maskptr)));
                            maskptr += 4;
                        }
                        _mm_storeu_ps(scoreptr, _sum);
                        scoreptr += 4;
                        block_max = std::max(block_max, _mm_reduce_max_ps(_sum));
                    }
#endif // __SSE2__
                    for (; k + 1 < max_nn; k += 2)
                    {
                        const unsigned short* pK = key_panel + k;
                        const unsigned short* pA = query_ptr;
                        float sum0 = 0.f;
                        float sum1 = 0.f;
                        int d = 0;
#if __AVX512BF16__
#if _MSC_VER
                        __m128 _sum2 = _mm_setzero_ps();
                        __m128i _mask = _mm_set1_epi32(0xffff0000);
#endif
                        pK = key_panel + k * 2;
                        __m128 _sum = _mm_setzero_ps();
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128i _q = _mm_set1_epi32(sdpa_load_bf16_pair(pA));
                            __m128i _k0 = _mm_set1_epi32(sdpa_load_bf16_pair(pK));
                            __m128i _k1 = _mm_set1_epi32(sdpa_load_bf16_pair(pK + 2));
                            __m128i _k = _mm_unpacklo_epi32(_k0, _k1);
#if _MSC_VER
                            // msvc crash here  --- nihui
                            __m128 _pA0 = _mm_castsi128_ps(_mm_slli_epi32(_q, 16));
                            __m128 _pB0 = _mm_castsi128_ps(_mm_slli_epi32(_k, 16));
                            __m128 _pA1 = _mm_castsi128_ps(_mm_and_si128(_q, _mask));
                            __m128 _pB1 = _mm_castsi128_ps(_mm_and_si128(_k, _mask));
                            _sum = _mm_comp_fmadd_ps(_pA0, _pB0, _sum);
                            _sum2 = _mm_comp_fmadd_ps(_pA1, _pB1, _sum2);
#else
                            _sum = _mm_dpbf16_ps(_sum, (__m128bh)_q, (__m128bh)_k);
#endif
                            pA += 2;
                            pK += NR * 2;
                        }
#if _MSC_VER
                        _sum = _mm_add_ps(_sum, _sum2);
#endif
                        sum0 = _mm_cvtss_f32(_sum);
                        sum1 = _mm_cvtss_f32(_mm_shuffle_ps(_sum, _sum, _MM_SHUFFLE(1, 1, 1, 1)));
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__
#if __AVXNECONVERT__ && !__AVX512F__
                        pK = key_panel + k * 2;
                        __m128 _sum = _mm_setzero_ps();
                        __m128 _sum2 = _mm_setzero_ps();
                        __m128i _mask = _mm_set1_epi32(0xffff0000);
                        for (; d + 1 < head_dim; d += 2)
                        {
                            __m128i _q = _mm_set1_epi32(sdpa_load_bf16_pair(pA));
                            __m128i _k0 = _mm_set1_epi32(sdpa_load_bf16_pair(pK));
                            __m128i _k1 = _mm_set1_epi32(sdpa_load_bf16_pair(pK + 2));
                            __m128i _k = _mm_unpacklo_epi32(_k0, _k1);
                            __m128 _pA0 = _mm_castsi128_ps(_mm_slli_epi32(_q, 16));
                            __m128 _pB0 = _mm_castsi128_ps(_mm_slli_epi32(_k, 16));
                            __m128 _pA1 = _mm_castsi128_ps(_mm_and_si128(_q, _mask));
                            __m128 _pB1 = _mm_castsi128_ps(_mm_and_si128(_k, _mask));
                            _sum = _mm_comp_fmadd_ps(_pA0, _pB0, _sum);
                            _sum2 = _mm_comp_fmadd_ps(_pA1, _pB1, _sum2);
                            pA += 2;
                            pK += NR * 2;
                        }
                        _sum = _mm_add_ps(_sum, _sum2);
                        sum0 = _mm_cvtss_f32(_sum);
                        sum1 = _mm_cvtss_f32(_mm_shuffle_ps(_sum, _sum, _MM_SHUFFLE(1, 1, 1, 1)));
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVXNECONVERT__ && !__AVX512F__
                        for (; d < head_dim; d++)
                        {
                            const float qv = bfloat16_to_float32(*pA++);
                            sum0 += qv * bfloat16_to_float32(pK[0]);
                            sum1 += qv * bfloat16_to_float32(pK[1]);
                            pK += NR;
                        }
                        sum0 = sum0 * scale + (maskptr ? bfloat16_to_float32(maskptr[0]) : 0.f);
                        sum1 = sum1 * scale + (maskptr ? bfloat16_to_float32(maskptr[1]) : 0.f);
                        scoreptr[0] = sum0;
                        scoreptr[1] = sum1;
                        scoreptr += 2;
                        if (maskptr)
                            maskptr += 2;
                        block_max = std::max(block_max, std::max(sum0, sum1));
                    }
                    for (; k < max_nn; k++)
                    {
                        const unsigned short* pK = key_panel + k;
                        const unsigned short* pA = query_ptr;
                        float sum0 = 0.f;
                        int d = 0;
#if __AVX512BF16__ || (__AVXNECONVERT__ && !__AVX512F__)
                        pK = key_panel + k * 2;
                        for (; d + 1 < head_dim; d += 2)
                        {
                            sum0 += bfloat16_to_float32(pA[0]) * bfloat16_to_float32(pK[0]);
                            sum0 += bfloat16_to_float32(pA[1]) * bfloat16_to_float32(pK[1]);
                            pA += 2;
                            pK += NR * 2;
                        }
                        pK = key_panel + (size_t)d * NR + k;
#endif // __AVX512BF16__ || (__AVXNECONVERT__ && !__AVX512F__)
                        for (; d < head_dim; d++)
                        {
                            sum0 += bfloat16_to_float32(*pA++) * bfloat16_to_float32(*pK);
                            pK += NR;
                        }
                        sum0 = sum0 * scale + (maskptr ? bfloat16_to_float32(*maskptr++) : 0.f);
                        *scoreptr++ = sum0;
                        block_max = std::max(block_max, sum0);
                    }
                }
            }

            float alpha;

            // online softmax
            {
                const float m_new = std::max(m, block_max);
                alpha = n == 0 ? 0.f : expf(m - m_new);

                float sum = 0.f;
                float* scoreptr = score;
                int j = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                __m512 _sum_avx512 = _mm512_setzero_ps();
                __m512 _max_avx512 = _mm512_set1_ps(m_new);
                for (; j + 15 < max_jj; j += 16)
                {
                    __m512 _p = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(scoreptr), _max_avx512));
                    _mm512_storeu_ps(scoreptr, _p);
                    scoreptr += 16;
                    _sum_avx512 = _mm512_add_ps(_sum_avx512, _p);
                }
                sum += _mm512_comp_reduce_add_ps(_sum_avx512);
#endif // __AVX512F__
                __m256 _sum_avx = _mm256_setzero_ps();
                __m256 _max_avx = _mm256_set1_ps(m_new);
                for (; j + 7 < max_jj; j += 8)
                {
                    __m256 _p = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(scoreptr), _max_avx));
                    _mm256_storeu_ps(scoreptr, _p);
                    scoreptr += 8;
                    _sum_avx = _mm256_add_ps(_sum_avx, _p);
                }
                sum += _mm256_reduce_add_ps(_sum_avx);
#endif // __AVX__
                __m128 _sum_sse = _mm_setzero_ps();
                __m128 _max_sse = _mm_set1_ps(m_new);
                for (; j + 3 < max_jj; j += 4)
                {
                    __m128 _p = exp_ps(_mm_sub_ps(_mm_loadu_ps(scoreptr), _max_sse));
                    _mm_storeu_ps(scoreptr, _p);
                    scoreptr += 4;
                    _sum_sse = _mm_add_ps(_sum_sse, _p);
                }
                sum += _mm_reduce_add_ps(_sum_sse);
#endif // __SSE2__
                for (; j < max_jj; j++)
                {
                    *scoreptr = expf(*scoreptr - m_new);
                    sum += *scoreptr++;
                }
                l = l * alpha + sum;
                m = m_new;
            }

            // pv
            {
                float* outptr = out;
                int d = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
                for (; d + 15 < value_dim; d += 16)
                {
                    __m512 _out = n == 0 ? _mm512_setzero_ps() : _mm512_mul_ps(_mm512_loadu_ps(outptr), _mm512_set1_ps(alpha));
                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            _out = _mm512_fmadd_ps(bfloat2float_avx512(_mm256_loadu_si256((const __m256i*)pV)), _mm512_set1_ps(*pS++), _out);
                            pV += 16;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    _mm512_storeu_ps(outptr, _out);
                    outptr += 16;
                }
#endif // __AVX512F__
                for (; d + 7 < value_dim; d += 8)
                {
                    __m256 _out = n == 0 ? _mm256_setzero_ps() : _mm256_mul_ps(_mm256_loadu_ps(outptr), _mm256_set1_ps(alpha));
                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            _out = _mm256_comp_fmadd_ps(bfloat2float_avx(_mm_loadu_si128((const __m128i*)pV)), _mm256_set1_ps(*pS++), _out);
                            pV += 8;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    _mm256_storeu_ps(outptr, _out);
                    outptr += 8;
                }
#endif // __AVX__
                for (; d + 3 < value_dim; d += 4)
                {
                    __m128 _out = n == 0 ? _mm_setzero_ps() : _mm_mul_ps(_mm_loadu_ps(outptr), _mm_set1_ps(alpha));
                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            _out = _mm_comp_fmadd_ps(bfloat2float_sse(_mm_loadl_epi64((const __m128i*)pV)), _mm_set1_ps(*pS++), _out);
                            pV += 4;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    _mm_storeu_ps(outptr, _out);
                    outptr += 4;
                }
#endif // __SSE2__
                for (; d + 1 < value_dim; d += 2)
                {
                    float sum0 = 0.f;
                    float sum1 = 0.f;

                    if (n != 0)
                    {
                        sum0 = outptr[0] * alpha;
                        sum1 = outptr[1] * alpha;
                    }

                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                        {
                            sum0 += *pS * bfloat16_to_float32(pV[0]);
                            sum1 += *pS++ * bfloat16_to_float32(pV[1]);
                            pV += 2;
                        }
                        pV_panel += (size_t)NR * value_dim;
                    }
                    outptr[0] = sum0;
                    outptr[1] = sum1;
                    outptr += 2;
                }
                for (; d < value_dim; d++)
                {
                    float sum0 = n == 0 ? 0.f : *outptr * alpha;
                    const unsigned short* pV_panel = (const unsigned short*)value_cache_head + (size_t)n * value_dim + (size_t)d * NR;
                    for (int jj = 0; jj < max_jj; jj += NR)
                    {
                        const int max_nn = std::min(NR, max_jj - jj);
                        const float* pS = score + jj;
                        const unsigned short* pV = pV_panel;
                        for (int j = 0; j < max_nn; j++)
                            sum0 += *pS++ * bfloat16_to_float32(*pV++);
                        pV_panel += (size_t)NR * value_dim;
                    }
                    *outptr++ = sum0;
                }
            }
        }

        {
            float* output = top_blob.channel(q);
            const float* outptr = out;
            const float inv_sum = 1.f / l;
            int d = 0;
#if __SSE2__
#if __AVX__
#if __AVX512F__
            __m512 _inv_sum_avx512 = _mm512_set1_ps(inv_sum);
            for (; d + 15 < value_dim; d += 16)
            {
                _mm512_storeu_ps(output, _mm512_mul_ps(_mm512_loadu_ps(outptr), _inv_sum_avx512));
                output += 16;
                outptr += 16;
            }
#endif // __AVX512F__
            __m256 _inv_sum_avx = _mm256_set1_ps(inv_sum);
            for (; d + 7 < value_dim; d += 8)
            {
                _mm256_storeu_ps(output, _mm256_mul_ps(_mm256_loadu_ps(outptr), _inv_sum_avx));
                output += 8;
                outptr += 8;
            }
#endif // __AVX__
            __m128 _inv_sum = _mm_set1_ps(inv_sum);
            for (; d + 3 < value_dim; d += 4)
            {
                _mm_storeu_ps(output, _mm_mul_ps(_mm_loadu_ps(outptr), _inv_sum));
                output += 4;
                outptr += 4;
            }
#endif // __SSE2__
            for (; d < value_dim; d++)
                *output++ = *outptr++ * inv_sum;
        }
    }
}

static void sdpa_decode_kvcache_tile_bf16s(const Mat& query, const Mat& key_cache, const Mat& value_cache, const Mat& attn_mask_blob, Mat& top_blob, float scale, int q0, int max_qq, int g, int block_q, int block_n, Mat& workspace)
{
    if (max_qq < 4)
    {
        sdpa_decode_kvcache_small_tile_bf16s(query, key_cache, value_cache, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_n, workspace);
        return;
    }

    const int head_dim = query.w;
    const int value_dim = value_cache.w;
    float* workspace_ptr = workspace;
    Mat scoreT(block_q * block_n, workspace_ptr, 4u);
    Mat outT(block_q * value_dim, workspace_ptr + block_q * block_n, 4u);
    Mat lT(block_q, workspace_ptr + block_q * (block_n + value_dim), 4u);
    unsigned short* workspace_bf16s_ptr = (unsigned short*)(workspace_ptr + block_q * (block_n + value_dim + 1));
    Mat queryT(block_q * head_dim, workspace_bf16s_ptr, 2u);
    unsigned short* mask_workspace = attn_mask_blob.empty() ? 0 : workspace_bf16s_ptr + block_q * head_dim;

    const Mat query_heads = query.channel_range(q0, max_qq);
    sdpa_pack_query_bf16s(query_heads, queryT, 0, max_qq, query.cstep * query.elempack);

    const Mat mask = attn_mask_blob.c > 1 ? attn_mask_blob.channel(q0) : attn_mask_blob;
    const size_t mask_hstep = attn_mask_blob.c > 1 ? attn_mask_blob.cstep : 0;
    const Mat key_cache_head = key_cache.channel(g);
    const Mat value_cache_head = value_cache.channel(g);
    sdpa_attention_tile_bf16s(queryT, Mat(), key_cache_head, Mat(), value_cache_head, Mat(), mask, mask_hstep, mask_workspace, scoreT, outT, lT, max_qq, scale);

    Mat top_blob_heads = top_blob.channel_range(q0, max_qq);
    sdpa_store_output_tile(outT, lT, top_blob_heads, 0, max_qq, top_blob.cstep * top_blob.elempack);
}

static int sdpa_decode_kvcache_bf16s(const Mat& query, const Mat& key_cache, const Mat& value_cache, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt)
{
    const int head_dim = query.w;
    const int value_dim = value_cache.w;
    const int key_seqlen = key_cache.h;
    const int num_query_heads = query.c;
    const int num_kv_heads = key_cache.c;
    const int num_query_heads_per_kv_head = num_query_heads / num_kv_heads;
    const int block_q = sdpa_decode_get_optimal_tile_q(num_query_heads_per_kv_head);
    const int num_qblocks = (num_query_heads_per_kv_head + block_q - 1) / block_q;
    const int num_tasks = num_kv_heads * num_qblocks * query.h;
    const int num_workspaces = std::min(opt.num_threads, num_tasks);
    const int block_n = sdpa_get_optimal_tile_n(head_dim, value_dim, key_seqlen, 2, 2, 2, attn_mask_blob.empty() ? 0 : 2, block_q);

    const bool use_packed_tile = block_q >= 4;
    const size_t score_workspace_size = (size_t)block_q * block_n * sizeof(float);
    const size_t output_workspace_size = (size_t)block_q * value_dim * sizeof(float);
    const size_t l_workspace_size = use_packed_tile ? (size_t)block_q * sizeof(float) : 0;
    const size_t query_workspace_size = use_packed_tile ? (size_t)block_q * head_dim * sizeof(unsigned short) : 0;
    const size_t mask_workspace_size = use_packed_tile && !attn_mask_blob.empty() ? (size_t)block_q * block_n * sizeof(unsigned short) : 0;
    const size_t workspace_size = alignSize(score_workspace_size + output_workspace_size + l_workspace_size + query_workspace_size + mask_workspace_size, 64);
    Mat workspace((int)(workspace_size / sizeof(float)), 1, num_workspaces, 4u, opt.workspace_allocator);
    if (workspace.empty())
        return -100;

    if (num_tasks == 1)
    {
        sdpa_decode_kvcache_tile_bf16s(query, key_cache, value_cache, attn_mask_blob, top_blob, scale, 0, num_query_heads, 0, block_q, block_n, workspace);
        return 0;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int task_id = 0; task_id < num_tasks; task_id++)
    {
        const int g = task_id / (num_qblocks * query.h);
        const int qblock_id = task_id / query.h % num_qblocks;
        const int q0 = g * num_query_heads_per_kv_head + qblock_id * block_q;
        const int max_qq = std::min(num_query_heads_per_kv_head - qblock_id * block_q, block_q);

        Mat workspace_tile = workspace.channel(num_tasks <= opt.num_threads ? task_id : get_omp_thread_num());
        if (query.h == 1)
        {
            sdpa_decode_kvcache_tile_bf16s(query, key_cache, value_cache, attn_mask_blob, top_blob, scale, q0, max_qq, g, block_q, block_n, workspace_tile);
        }
        else
        {
            const int i = task_id % query.h;
            const Mat query_row = sdpa_decode_row(query, i);
            const Mat mask_row = sdpa_decode_row(attn_mask_blob, i);
            Mat output_row = sdpa_decode_row(top_blob, i);
            sdpa_decode_kvcache_tile_bf16s(query_row, key_cache, value_cache, mask_row, output_row, scale, q0, max_qq, g, block_q, block_n, workspace_tile);
        }
    }

    return 0;
}
