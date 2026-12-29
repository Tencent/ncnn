// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// store k as [token / 4][head_dim][4] and keep v in token order
#if __ARM_NEON
static void sdpa_append_kvcache_packed_head(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int q, int past_seqlen)
{
    const int head_dim = cur_key.w;

    const Mat key = cur_key.channel(q);
    Mat key_head = cached_key.channel(q);

    const int lane = past_seqlen % 4;
    int j = 0;
#if NCNN_ARM82 || NCNN_BF16
    if (cur_key.elembits() == 16)
    {
        // fill the previous panel
        if (lane != 0)
        {
            const int max_jj = std::min(4 - lane, key.h);
            for (; j < max_jj; j++)
            {
                const unsigned short* ptr = key.row<unsigned short>(j);
                unsigned short* pp = key_head.row<unsigned short>(past_seqlen - lane) + lane + j;
                int d = 0;
                for (; d + 3 < head_dim; d += 4)
                {
                    pp[0] = ptr[0];
                    pp[4] = ptr[1];
                    pp[8] = ptr[2];
                    pp[12] = ptr[3];
                    pp += 16;
                    ptr += 4;
                }
                for (; d < head_dim; d++)
                {
                    pp[0] = ptr[0];
                    pp += 4;
                    ptr++;
                }
            }
        }

        for (; j + 3 < key.h; j += 4)
        {
            const unsigned short* p0 = key.row<unsigned short>(j);
            const unsigned short* p1 = key.row<unsigned short>(j + 1);
            const unsigned short* p2 = key.row<unsigned short>(j + 2);
            const unsigned short* p3 = key.row<unsigned short>(j + 3);
            unsigned short* pp = key_head.row<unsigned short>(past_seqlen + j);

            int d = 0;
            for (; d + 7 < head_dim; d += 8)
            {
                uint16x8x4_t _k;
                _k.val[0] = vld1q_u16(p0);
                _k.val[1] = vld1q_u16(p1);
                _k.val[2] = vld1q_u16(p2);
                _k.val[3] = vld1q_u16(p3);
                vst4q_u16(pp, _k);
                pp += 32;
                p0 += 8;
                p1 += 8;
                p2 += 8;
                p3 += 8;
            }
            for (; d < head_dim; d++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp[2] = p2[0];
                pp[3] = p3[0];
                pp += 4;
                p0++;
                p1++;
                p2++;
                p3++;
            }
        }

        // pad the last panel
        if (j < key.h)
        {
            const int remain = key.h - j;
            const unsigned short* ptr = key.row<unsigned short>(j);
            unsigned short* pp = key_head.row<unsigned short>(past_seqlen + j);
            for (int d = 0; d < head_dim; d++)
            {
                pp[0] = ptr[0];
                pp[1] = remain > 1 ? ptr[head_dim] : 0;
                pp[2] = remain > 2 ? ptr[head_dim * 2] : 0;
                pp[3] = 0;
                pp += 4;
                ptr++;
            }
        }
    }
    else
#endif
    {
        // fill the previous panel
        if (lane != 0)
        {
            const int max_jj = std::min(4 - lane, key.h);
            for (; j < max_jj; j++)
            {
                const float* ptr = key.row(j);
                float* pp = key_head.row(past_seqlen - lane) + lane + j;
                int d = 0;
                for (; d + 3 < head_dim; d += 4)
                {
                    pp[0] = ptr[0];
                    pp[4] = ptr[1];
                    pp[8] = ptr[2];
                    pp[12] = ptr[3];
                    pp += 16;
                    ptr += 4;
                }
                for (; d < head_dim; d++)
                {
                    pp[0] = ptr[0];
                    pp += 4;
                    ptr++;
                }
            }
        }

        for (; j + 3 < key.h; j += 4)
        {
            const float* p0 = key.row(j);
            const float* p1 = key.row(j + 1);
            const float* p2 = key.row(j + 2);
            const float* p3 = key.row(j + 3);
            float* pp = key_head.row(past_seqlen + j);

            int d = 0;
            for (; d + 3 < head_dim; d += 4)
            {
                float32x4x4_t _k;
                _k.val[0] = vld1q_f32(p0);
                _k.val[1] = vld1q_f32(p1);
                _k.val[2] = vld1q_f32(p2);
                _k.val[3] = vld1q_f32(p3);
                vst4q_f32(pp, _k);
                pp += 16;
                p0 += 4;
                p1 += 4;
                p2 += 4;
                p3 += 4;
            }
            for (; d < head_dim; d++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp[2] = p2[0];
                pp[3] = p3[0];
                pp += 4;
                p0++;
                p1++;
                p2++;
                p3++;
            }
        }

        // pad the last panel
        if (j < key.h)
        {
            const int remain = key.h - j;
            const float* ptr = key.row(j);
            float* pp = key_head.row(past_seqlen + j);
            for (int d = 0; d < head_dim; d++)
            {
                pp[0] = ptr[0];
                pp[1] = remain > 1 ? ptr[head_dim] : 0;
                pp[2] = remain > 2 ? ptr[head_dim * 2] : 0;
                pp[3] = 0;
                pp += 4;
                ptr++;
            }
        }
    }

    Mat value_head = cached_value.channel(q);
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
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_packed_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
}
#endif // __ARM_NEON
