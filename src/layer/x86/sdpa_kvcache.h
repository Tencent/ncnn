// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static void sdpa_append_kvcache_token(const Mat& key, const Mat& value, Mat& cached_key, Mat& cached_value, int token_index)
{
    const int NR = sdpa_get_panel_width();
    const int panel_id = token_index / NR;
    const int token_lane = token_index % NR;

    for (int g = 0; g < key.c; g++)
    {
        const float* kptr = key.channel(g);
        float* kpp = (float*)cached_key.channel(g) + (size_t)panel_id * key.w * NR + token_lane;
        int d = 0;
        for (; d + 1 < key.w; d += 2)
        {
            kpp[0] = kptr[0];
            kpp[NR] = kptr[1];
            kptr += 2;
            kpp += NR * 2;
        }
        for (; d < key.w; d++)
        {
            *kpp = *kptr++;
            kpp += NR;
        }

        const float* vptr = value.channel(g);
        float* vpanel = (float*)cached_value.channel(g) + (size_t)panel_id * value.w * NR;
        d = 0;
        float* vpp;
        const float* pV;
#if __SSE2__
#if __AVX__
#if __AVX512F__
        vpp = vpanel + token_lane * 16;
        pV = vptr;
        for (; d + 15 < value.w; d += 16)
        {
            _mm512_storeu_ps(vpp, _mm512_loadu_ps(pV));
            pV += 16;
            vpp += NR * 16;
        }
#endif // __AVX512F__
        vpp = vpanel + (size_t)d * NR + token_lane * 8;
        pV = vptr + d;
        for (; d + 7 < value.w; d += 8)
        {
            _mm256_storeu_ps(vpp, _mm256_loadu_ps(pV));
            pV += 8;
            vpp += NR * 8;
        }
#endif // __AVX__
        vpp = vpanel + (size_t)d * NR + token_lane * 4;
        pV = vptr + d;
        for (; d + 3 < value.w; d += 4)
        {
            _mm_storeu_ps(vpp, _mm_loadu_ps(pV));
            pV += 4;
            vpp += NR * 4;
        }
#endif // __SSE2__
        vpp = vpanel + (size_t)d * NR + token_lane * 2;
        pV = vptr + d;
        for (; d + 1 < value.w; d += 2)
        {
            vpp[0] = pV[0];
            vpp[1] = pV[1];
            pV += 2;
            vpp += NR * 2;
        }
        vpp = vpanel + (size_t)d * NR + token_lane;
        pV = vptr + d;
        for (; d < value.w; d++)
        {
            *vpp = *pV++;
            vpp += NR;
        }
    }
}

#if NCNN_BF16
static void sdpa_append_kvcache_token_bf16s(const Mat& key, const Mat& value, Mat& cached_key, Mat& cached_value, int token_index)
{
    const int NR = sdpa_get_panel_width();
    const int panel_id = token_index / NR;
    const int token_lane = token_index % NR;

    for (int g = 0; g < key.c; g++)
    {
        const unsigned short* kptr = key.channel(g);
        unsigned short* kpanel = (unsigned short*)cached_key.channel(g) + (size_t)panel_id * key.w * NR;
        int d = 0;
        unsigned short* kpp;
#if __AVX512BF16__ || (__AVXNECONVERT__ && !__AVX512F__)
        kpp = kpanel + token_lane * 2;
        for (; d + 1 < key.w; d += 2)
        {
            kpp[0] = kptr[0];
            kpp[1] = kptr[1];
            kptr += 2;
            kpp += NR * 2;
        }
#endif // __AVX512BF16__ || (__AVXNECONVERT__ && !__AVX512F__)
        kpp = kpanel + (size_t)d * NR + token_lane;
        for (; d < key.w; d++)
        {
            *kpp = *kptr++;
            kpp += NR;
        }

        const unsigned short* vptr = value.channel(g);
        unsigned short* vpanel = (unsigned short*)cached_value.channel(g) + (size_t)panel_id * value.w * NR;
        int vd = 0;
        unsigned short* vpp;
        const unsigned short* pV;
#if __SSE2__
#if __AVX__
#if __AVX512F__
        vpp = vpanel + token_lane * 16;
        pV = vptr;
        for (; vd + 15 < value.w; vd += 16)
        {
            _mm256_storeu_si256((__m256i*)vpp, _mm256_loadu_si256((const __m256i*)pV));
            pV += 16;
            vpp += NR * 16;
        }
#endif // __AVX512F__
        vpp = vpanel + (size_t)vd * NR + token_lane * 8;
        pV = vptr + vd;
        for (; vd + 7 < value.w; vd += 8)
        {
            _mm_storeu_si128((__m128i*)vpp, _mm_loadu_si128((const __m128i*)pV));
            pV += 8;
            vpp += NR * 8;
        }
#endif // __AVX__
        vpp = vpanel + (size_t)vd * NR + token_lane * 4;
        pV = vptr + vd;
        for (; vd + 3 < value.w; vd += 4)
        {
            _mm_storel_epi64((__m128i*)vpp, _mm_loadl_epi64((const __m128i*)pV));
            pV += 4;
            vpp += NR * 4;
        }
#endif // __SSE2__
        vpp = vpanel + (size_t)vd * NR + token_lane * 2;
        pV = vptr + vd;
        for (; vd + 1 < value.w; vd += 2)
        {
            vpp[0] = pV[0];
            vpp[1] = pV[1];
            pV += 2;
            vpp += NR * 2;
        }
        vpp = vpanel + (size_t)vd * NR + token_lane;
        pV = vptr + vd;
        for (; vd < value.w; vd++)
        {
            *vpp = *pV++;
            vpp += NR;
        }
    }
}
#endif // NCNN_BF16

static int sdpa_kvcache(const Mat& query, const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt)
{
    const int past_seqlen = cached_key.h - cur_key.h;
    if (cur_key.h == 1)
        sdpa_append_kvcache_token(cur_key, cur_value, cached_key, cached_value, past_seqlen);
    else
        sdpa_pack_kvcache(cur_key, cur_value, cached_key, cached_value, past_seqlen, opt);

    bool decode = query.h == 1;
#if __AVX__ && (defined(__x86_64__) || defined(_M_X64))
    // process short blocks across full vectors of query heads
    const int num_query_heads_per_kv_head = query.c / cached_key.c;
    if (past_seqlen > 0 && query.h <= 4 && num_query_heads_per_kv_head % sdpa_get_panel_width() == 0)
        decode = true;
#endif

    if (decode)
        return sdpa_decode_kvcache(query, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);

    return sdpa_prefill_packed(query, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
}

#if NCNN_BF16
static int sdpa_kvcache_bf16s(const Mat& query, const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_AVX512BF16 && __AVX512F__ && !__AVX512BF16__
    if (ncnn::cpu_support_x86_avx512_bf16())
        return sdpa_kvcache_bf16s_avx512bf16(query, cur_key, cur_value, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXNECONVERT && __AVX__ && !__AVX512F__ && !__AVXNECONVERT__
    if (ncnn::cpu_support_x86_avx_ne_convert())
        return sdpa_kvcache_bf16s_avxneconvert(query, cur_key, cur_value, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVX512BF16__
    if (ncnn::cpu_support_x86_avx2())
        return sdpa_kvcache_bf16s_avx2(query, cur_key, cur_value, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
#endif

    const int past_seqlen = cached_key.h - cur_key.h;
    if (cur_key.h == 1)
        sdpa_append_kvcache_token_bf16s(cur_key, cur_value, cached_key, cached_value, past_seqlen);
    else
        sdpa_pack_kvcache_bf16s(cur_key, cur_value, cached_key, cached_value, past_seqlen, opt);

    bool decode = query.h == 1;
#if __AVX__ && (defined(__x86_64__) || defined(_M_X64))
    // process short blocks across full vectors of query heads
    const int num_query_heads_per_kv_head = query.c / cached_key.c;
    if (past_seqlen > 0 && query.h <= 4 && num_query_heads_per_kv_head % sdpa_get_panel_width() == 0)
        decode = true;
#endif

    if (decode)
        return sdpa_decode_kvcache_bf16s(query, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);

    return sdpa_prefill_packed_bf16s(query, cached_key, cached_value, Mat(), attn_mask_blob, top_blob, scale, opt);
}
#endif // NCNN_BF16
