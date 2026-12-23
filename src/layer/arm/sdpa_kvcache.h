// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// store k as [token / 4][head_dim][4] and keep v in token order
#if __ARM_NEON
static inline void sdpa_pack_key(const float* kptr, float* outptr, int head_dim)
{
    int d = 0;
    for (; d + 3 < head_dim; d += 4)
    {
        float32x4x4_t _k;
        _k.val[0] = vld1q_f32(kptr + d);
        _k.val[1] = vld1q_f32(kptr + head_dim + d);
        _k.val[2] = vld1q_f32(kptr + head_dim * 2 + d);
        _k.val[3] = vld1q_f32(kptr + head_dim * 3 + d);
        vst4q_f32(outptr + d * 4, _k);
    }
    for (; d < head_dim; d++)
    {
        for (int j = 0; j < 4; j++)
            outptr[d * 4 + j] = kptr[j * head_dim + d];
    }
}

static inline void sdpa_pack_key(const unsigned short* kptr, unsigned short* outptr, int head_dim)
{
    int d = 0;
    for (; d + 7 < head_dim; d += 8)
    {
        uint16x8x4_t _k;
        _k.val[0] = vld1q_u16(kptr + d);
        _k.val[1] = vld1q_u16(kptr + head_dim + d);
        _k.val[2] = vld1q_u16(kptr + head_dim * 2 + d);
        _k.val[3] = vld1q_u16(kptr + head_dim * 3 + d);
        vst4q_u16(outptr + d * 4, _k);
    }
    for (; d < head_dim; d++)
    {
        for (int j = 0; j < 4; j++)
            outptr[d * 4 + j] = kptr[j * head_dim + d];
    }
}

template<typename T>
static void sdpa_append_key(const Mat& key, Mat& cache, int past_seqlen)
{
    const int head_dim = key.w;
    const T* kptr = key;
    int j = 0;
    while (j < key.h)
    {
        const int lane = (past_seqlen + j) % 4;
        const int max_jj = std::min(4 - lane, key.h - j);
        T* outptr = cache.row<T>(past_seqlen + j - lane);
        if (max_jj == 4)
        {
            sdpa_pack_key(kptr, outptr, head_dim);
        }
        else if (lane == 0)
        {
            // interleave the tail and pad the unused lanes
            for (int d = 0; d < head_dim; d++)
            {
                outptr[0] = kptr[d];
                outptr[1] = max_jj > 1 ? kptr[head_dim + d] : 0;
                outptr[2] = max_jj > 2 ? kptr[head_dim * 2 + d] : 0;
                outptr[3] = 0;
                outptr += 4;
            }
        }
        else
        {
            // preserve the accepted prefix of the panel
            for (int jj = 0; jj < max_jj; jj++)
            {
                const T* ptr = kptr + jj * head_dim;
                T* p = outptr + lane + jj;
                int d = 0;
                for (; d + 3 < head_dim; d += 4)
                {
                    p[0] = ptr[d];
                    p[4] = ptr[d + 1];
                    p[8] = ptr[d + 2];
                    p[12] = ptr[d + 3];
                    p += 16;
                }
                for (; d < head_dim; d++)
                {
                    p[0] = ptr[d];
                    p += 4;
                }
            }
        }

        j += max_jj;
        kptr += max_jj * head_dim;
    }
}

static inline void sdpa_append_kvcache_packed_head(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int q, int past_seqlen)
{
    Mat key_head = cached_key.channel(q);
    Mat value_head = cached_value.channel(q);
    if (cur_key.elembits() == 32)
        sdpa_append_key<float>(cur_key.channel(q), key_head, past_seqlen);
    else
        sdpa_append_key<unsigned short>(cur_key.channel(q), key_head, past_seqlen);

    memcpy(value_head.row<unsigned char>(past_seqlen), cur_value.channel(q), (size_t)cur_value.w * cur_value.h * cur_value.elemsize);
}

static void sdpa_append_kvcache_packed(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int past_seqlen, const Option& opt)
{
    const int num_kv_heads = cur_key.c;
    if (cur_key.h < 4 || num_kv_heads == 1 || opt.num_threads == 1)
    {
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_packed_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
    else
    {
        const int nT = sdpa_get_num_threads(opt.num_threads, num_kv_heads);
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_packed_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
}
#endif // __ARM_NEON
