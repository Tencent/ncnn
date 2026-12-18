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
        else
        {
            // complete a previous panel or start a new tail
            if (lane == 0)
                memset(outptr, 0, 4 * head_dim * sizeof(T));

            for (int jj = 0; jj < max_jj; jj++)
            {
                for (int d = 0; d < head_dim; d++)
                    outptr[d * 4 + lane + jj] = kptr[jj * head_dim + d];
            }
        }

        j += max_jj;
        kptr += max_jj * head_dim;
    }
}
#endif // __ARM_NEON

static inline void sdpa_append_kvcache_head(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int q, int past_seqlen, bool packed_key)
{
    Mat key_head = cached_key.channel(q);
    Mat value_head = cached_value.channel(q);
#if __ARM_NEON
    if (packed_key)
    {
        if (cur_key.elembits() == 32)
            sdpa_append_key<float>(cur_key.channel(q), key_head, past_seqlen);
        else
            sdpa_append_key<unsigned short>(cur_key.channel(q), key_head, past_seqlen);
    }
    else
#endif // __ARM_NEON
    {
        memcpy(key_head.row<unsigned char>(past_seqlen), cur_key.channel(q), (size_t)cur_key.w * cur_key.h * cur_key.elemsize);
    }
    memcpy(value_head.row<unsigned char>(past_seqlen), cur_value.channel(q), (size_t)cur_value.w * cur_value.h * cur_value.elemsize);
}
