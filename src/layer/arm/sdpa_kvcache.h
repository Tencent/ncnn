// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// store k as [token / 4][head_dim][4] and keep v in token order
#if __ARM_NEON
static void sdpa_append_kvcache_packed_head(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int q, int past_seqlen)
{
    const int head_dim = cur_key.w;

    const Mat key = cur_key.channel(q);
    Mat key_head = cached_key.channel(q);
#if NCNN_ARM82 || NCNN_BF16
    if (cur_key.elembits() == 16)
    {
        const unsigned short* kptr = key;
        int j = 0;
        while (j < key.h)
        {
            const int lane = (past_seqlen + j) % 4;
            const int max_jj = std::min(4 - lane, key.h - j);
            unsigned short* outptr = key_head.row<unsigned short>(past_seqlen + j - lane);
            if (max_jj == 4)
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
                    for (int jj = 0; jj < 4; jj++)
                        outptr[d * 4 + jj] = kptr[jj * head_dim + d];
                }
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
                    const unsigned short* ptr = kptr + jj * head_dim;
                    unsigned short* p = outptr + lane + jj;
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
    else
#endif
    {
        const float* kptr = key;
        int j = 0;
        while (j < key.h)
        {
            const int lane = (past_seqlen + j) % 4;
            const int max_jj = std::min(4 - lane, key.h - j);
            float* outptr = key_head.row<float>(past_seqlen + j - lane);
            if (max_jj == 4)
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
                    for (int jj = 0; jj < 4; jj++)
                        outptr[d * 4 + jj] = kptr[jj * head_dim + d];
                }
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
                    const float* ptr = kptr + jj * head_dim;
                    float* p = outptr + lane + jj;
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

    Mat value_head = cached_value.channel(q);
    memcpy(value_head.row<unsigned char>(past_seqlen), cur_value.channel(q), (size_t)cur_value.w * cur_value.h * cur_value.elemsize);
}

static void sdpa_append_kvcache_packed(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int past_seqlen, const Option& opt)
{
    const int num_kv_heads = cur_key.c;
    const int nT = cur_key.h < 4 || num_kv_heads == 1 ? 1 : sdpa_get_num_threads(opt.num_threads, num_kv_heads);
    if (nT == 1)
    {
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_packed_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
    else
    {
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_packed_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
}
#endif // __ARM_NEON
