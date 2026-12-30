// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// one query row
// qptr[head_dim] is already multiplied by scale
// workspace: score[TILE_N] out[value_dim]
static void sdpa_attention_tile_1_bf16s(const float* qptr, const Mat& key_head, const Mat& value_head, const unsigned short* maskptr, float* outptr, int TILE_N, float* score, float* out, bool packed_key)
{
    const int head_dim = key_head.w;
    const int value_dim = value_head.w;
    const int key_seqlen = key_head.h;

    float m = -FLT_MAX;
    float l = 0.f;

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk
        float block_max = -FLT_MAX;
        {
            const unsigned short* kptr = key_head.row<const unsigned short>(n);
            const unsigned short* mptr = maskptr ? maskptr + n : 0;

            int j = 0;
#if __ARM_NEON
            float32x4_t _max = vdupq_n_f32(-FLT_MAX);
            if (packed_key)
            {
#if __aarch64__
                for (; j + 7 < max_jj; j += 8)
                {
                    const unsigned short* pK0 = kptr + (size_t)j * head_dim;
                    const unsigned short* pK1 = pK0 + head_dim * 4;

                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);
                    float32x4_t _s2 = vdupq_n_f32(0.f);
                    float32x4_t _s3 = vdupq_n_f32(0.f);
                    float32x4_t _s4 = vdupq_n_f32(0.f);
                    float32x4_t _s5 = vdupq_n_f32(0.f);
                    float32x4_t _s6 = vdupq_n_f32(0.f);
                    float32x4_t _s7 = vdupq_n_f32(0.f);
                    int d = 0;
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _q = vld1q_f32(qptr + d);
                        uint16x8_t _k0 = vld1q_u16(pK0);
                        uint16x8_t _k1 = vld1q_u16(pK0 + 8);
                        uint16x8_t _k2 = vld1q_u16(pK1);
                        uint16x8_t _k3 = vld1q_u16(pK1 + 8);
                        _s0 = vfmaq_laneq_f32(_s0, bfloat2float(vget_low_u16(_k0)), _q, 0);
                        _s1 = vfmaq_laneq_f32(_s1, bfloat2float(vget_high_u16(_k0)), _q, 1);
                        _s2 = vfmaq_laneq_f32(_s2, bfloat2float(vget_low_u16(_k1)), _q, 2);
                        _s3 = vfmaq_laneq_f32(_s3, bfloat2float(vget_high_u16(_k1)), _q, 3);
                        _s4 = vfmaq_laneq_f32(_s4, bfloat2float(vget_low_u16(_k2)), _q, 0);
                        _s5 = vfmaq_laneq_f32(_s5, bfloat2float(vget_high_u16(_k2)), _q, 1);
                        _s6 = vfmaq_laneq_f32(_s6, bfloat2float(vget_low_u16(_k3)), _q, 2);
                        _s7 = vfmaq_laneq_f32(_s7, bfloat2float(vget_high_u16(_k3)), _q, 3);
                        pK0 += 16;
                        pK1 += 16;
                    }
                    for (; d < head_dim; d++)
                    {
                        float32x4_t _q = vld1q_dup_f32(qptr + d);
                        _s0 = vfmaq_f32(_s0, bfloat2float(vld1_u16(pK0)), _q);
                        _s4 = vfmaq_f32(_s4, bfloat2float(vld1_u16(pK1)), _q);
                        pK0 += 4;
                        pK1 += 4;
                    }

                    float32x4_t _r0 = vaddq_f32(vaddq_f32(_s0, _s1), vaddq_f32(_s2, _s3));
                    float32x4_t _r1 = vaddq_f32(vaddq_f32(_s4, _s5), vaddq_f32(_s6, _s7));
                    if (mptr)
                    {
                        uint16x8_t _mask = vld1q_u16(mptr + j);
                        _r0 = vaddq_f32(_r0, bfloat2float(vget_low_u16(_mask)));
                        _r1 = vaddq_f32(_r1, bfloat2float(vget_high_u16(_mask)));
                    }
                    vst1q_f32(score + j, _r0);
                    vst1q_f32(score + j + 4, _r1);
                    _max = vmaxq_f32(_max, vmaxq_f32(_r0, _r1));
                }
#endif // __aarch64__
                for (; j < max_jj; j += 4)
                {
                    const unsigned short* pK = kptr + (size_t)j * head_dim;
                    const float* pQ = qptr;
                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);
                    float32x4_t _s2 = vdupq_n_f32(0.f);
                    float32x4_t _s3 = vdupq_n_f32(0.f);
                    int d = 0;
                    for (; d + 3 < head_dim; d += 4)
                    {
                        uint16x8_t _k0 = vld1q_u16(pK);
                        uint16x8_t _k1 = vld1q_u16(pK + 8);
                        float32x4_t _q = vld1q_f32(pQ);
#if __aarch64__
                        _s0 = vfmaq_laneq_f32(_s0, bfloat2float(vget_low_u16(_k0)), _q, 0);
                        _s1 = vfmaq_laneq_f32(_s1, bfloat2float(vget_high_u16(_k0)), _q, 1);
                        _s2 = vfmaq_laneq_f32(_s2, bfloat2float(vget_low_u16(_k1)), _q, 2);
                        _s3 = vfmaq_laneq_f32(_s3, bfloat2float(vget_high_u16(_k1)), _q, 3);
#else
                        _s0 = vmlaq_lane_f32(_s0, bfloat2float(vget_low_u16(_k0)), vget_low_f32(_q), 0);
                        _s1 = vmlaq_lane_f32(_s1, bfloat2float(vget_high_u16(_k0)), vget_low_f32(_q), 1);
                        _s2 = vmlaq_lane_f32(_s2, bfloat2float(vget_low_u16(_k1)), vget_high_f32(_q), 0);
                        _s3 = vmlaq_lane_f32(_s3, bfloat2float(vget_high_u16(_k1)), vget_high_f32(_q), 1);
#endif
                        pQ += 4;
                        pK += 16;
                    }
                    for (; d < head_dim; d++)
                    {
#if __aarch64__
                        _s0 = vfmaq_f32(_s0, bfloat2float(vld1_u16(pK)), vld1q_dup_f32(pQ));
#else
                        _s0 = vmlaq_f32(_s0, bfloat2float(vld1_u16(pK)), vld1q_dup_f32(pQ));
#endif
                        pQ++;
                        pK += 4;
                    }
                    float32x4_t _r = vaddq_f32(vaddq_f32(_s0, _s1), vaddq_f32(_s2, _s3));
                    if (j + 3 < max_jj)
                    {
                        if (mptr)
                            _r = vaddq_f32(_r, bfloat2float(vld1_u16(mptr + j)));
                        vst1q_f32(score + j, _r);
                        _max = vmaxq_f32(_max, _r);
                    }
                    else
                    {
                        vst1q_f32(score + j, _r);
                        for (int jj = j; jj < max_jj; jj++)
                        {
                            if (mptr)
                                score[jj] += bfloat16_to_float32(mptr[jj]);
                            _max = vmaxq_f32(_max, vdupq_n_f32(score[jj]));
                        }
                    }
                }
            }
#if __aarch64__
            for (; j + 7 < max_jj; j += 8)
            {
                const unsigned short* k0 = kptr + (size_t)j * head_dim;
                const unsigned short* k1 = k0 + head_dim;
                const unsigned short* k2 = k1 + head_dim;
                const unsigned short* k3 = k2 + head_dim;
                const unsigned short* k4 = k3 + head_dim;
                const unsigned short* k5 = k4 + head_dim;
                const unsigned short* k6 = k5 + head_dim;
                const unsigned short* k7 = k6 + head_dim;

                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);
                float32x4_t _s4 = vdupq_n_f32(0.f);
                float32x4_t _s5 = vdupq_n_f32(0.f);
                float32x4_t _s6 = vdupq_n_f32(0.f);
                float32x4_t _s7 = vdupq_n_f32(0.f);

                int d = 0;
                for (; d + 7 < head_dim; d += 8)
                {
                    float32x4_t _q0 = vld1q_f32(qptr + d);
                    float32x4_t _q1 = vld1q_f32(qptr + d + 4);
                    uint16x8_t _k0 = vld1q_u16(k0 + d);
                    uint16x8_t _k1 = vld1q_u16(k1 + d);
                    uint16x8_t _k2 = vld1q_u16(k2 + d);
                    uint16x8_t _k3 = vld1q_u16(k3 + d);
                    uint16x8_t _k4 = vld1q_u16(k4 + d);
                    uint16x8_t _k5 = vld1q_u16(k5 + d);
                    uint16x8_t _k6 = vld1q_u16(k6 + d);
                    uint16x8_t _k7 = vld1q_u16(k7 + d);
                    _s0 = vfmaq_f32(_s0, _q0, bfloat2float(vget_low_u16(_k0)));
                    _s1 = vfmaq_f32(_s1, _q0, bfloat2float(vget_low_u16(_k1)));
                    _s2 = vfmaq_f32(_s2, _q0, bfloat2float(vget_low_u16(_k2)));
                    _s3 = vfmaq_f32(_s3, _q0, bfloat2float(vget_low_u16(_k3)));
                    _s4 = vfmaq_f32(_s4, _q0, bfloat2float(vget_low_u16(_k4)));
                    _s5 = vfmaq_f32(_s5, _q0, bfloat2float(vget_low_u16(_k5)));
                    _s6 = vfmaq_f32(_s6, _q0, bfloat2float(vget_low_u16(_k6)));
                    _s7 = vfmaq_f32(_s7, _q0, bfloat2float(vget_low_u16(_k7)));
                    _s0 = vfmaq_f32(_s0, _q1, bfloat2float(vget_high_u16(_k0)));
                    _s1 = vfmaq_f32(_s1, _q1, bfloat2float(vget_high_u16(_k1)));
                    _s2 = vfmaq_f32(_s2, _q1, bfloat2float(vget_high_u16(_k2)));
                    _s3 = vfmaq_f32(_s3, _q1, bfloat2float(vget_high_u16(_k3)));
                    _s4 = vfmaq_f32(_s4, _q1, bfloat2float(vget_high_u16(_k4)));
                    _s5 = vfmaq_f32(_s5, _q1, bfloat2float(vget_high_u16(_k5)));
                    _s6 = vfmaq_f32(_s6, _q1, bfloat2float(vget_high_u16(_k6)));
                    _s7 = vfmaq_f32(_s7, _q1, bfloat2float(vget_high_u16(_k7)));
                }
                for (; d + 3 < head_dim; d += 4)
                {
                    float32x4_t _q = vld1q_f32(qptr + d);
                    _s0 = vfmaq_f32(_s0, _q, bfloat2float(vld1_u16(k0 + d)));
                    _s1 = vfmaq_f32(_s1, _q, bfloat2float(vld1_u16(k1 + d)));
                    _s2 = vfmaq_f32(_s2, _q, bfloat2float(vld1_u16(k2 + d)));
                    _s3 = vfmaq_f32(_s3, _q, bfloat2float(vld1_u16(k3 + d)));
                    _s4 = vfmaq_f32(_s4, _q, bfloat2float(vld1_u16(k4 + d)));
                    _s5 = vfmaq_f32(_s5, _q, bfloat2float(vld1_u16(k5 + d)));
                    _s6 = vfmaq_f32(_s6, _q, bfloat2float(vld1_u16(k6 + d)));
                    _s7 = vfmaq_f32(_s7, _q, bfloat2float(vld1_u16(k7 + d)));
                }

                float32x4_t _r0 = sdpa_hadd4(_s0, _s1, _s2, _s3);
                float32x4_t _r1 = sdpa_hadd4(_s4, _s5, _s6, _s7);

                if (d < head_dim)
                {
                    float tail[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    for (; d < head_dim; d++)
                    {
                        const float q = qptr[d];
                        tail[0] += q * bfloat16_to_float32(k0[d]);
                        tail[1] += q * bfloat16_to_float32(k1[d]);
                        tail[2] += q * bfloat16_to_float32(k2[d]);
                        tail[3] += q * bfloat16_to_float32(k3[d]);
                        tail[4] += q * bfloat16_to_float32(k4[d]);
                        tail[5] += q * bfloat16_to_float32(k5[d]);
                        tail[6] += q * bfloat16_to_float32(k6[d]);
                        tail[7] += q * bfloat16_to_float32(k7[d]);
                    }
                    _r0 = vaddq_f32(_r0, vld1q_f32(tail));
                    _r1 = vaddq_f32(_r1, vld1q_f32(tail + 4));
                }

                if (mptr)
                {
                    _r0 = vaddq_f32(_r0, bfloat2float(vld1_u16(mptr + j)));
                    _r1 = vaddq_f32(_r1, bfloat2float(vld1_u16(mptr + j + 4)));
                }

                vst1q_f32(score + j, _r0);
                vst1q_f32(score + j + 4, _r1);
                _max = vmaxq_f32(_max, vmaxq_f32(_r0, _r1));
            }
#endif // __aarch64__
            for (; j + 3 < max_jj; j += 4)
            {
                const unsigned short* k0 = kptr + (size_t)j * head_dim;
                const unsigned short* k1 = k0 + head_dim;
                const unsigned short* k2 = k1 + head_dim;
                const unsigned short* k3 = k2 + head_dim;

                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);

                int d = 0;
#if __aarch64__
                for (; d + 7 < head_dim; d += 8)
                {
                    float32x4_t _q0 = vld1q_f32(qptr + d);
                    float32x4_t _q1 = vld1q_f32(qptr + d + 4);
                    uint16x8_t _k0 = vld1q_u16(k0 + d);
                    uint16x8_t _k1 = vld1q_u16(k1 + d);
                    uint16x8_t _k2 = vld1q_u16(k2 + d);
                    uint16x8_t _k3 = vld1q_u16(k3 + d);
                    _s0 = vfmaq_f32(_s0, _q0, bfloat2float(vget_low_u16(_k0)));
                    _s1 = vfmaq_f32(_s1, _q0, bfloat2float(vget_low_u16(_k1)));
                    _s2 = vfmaq_f32(_s2, _q0, bfloat2float(vget_low_u16(_k2)));
                    _s3 = vfmaq_f32(_s3, _q0, bfloat2float(vget_low_u16(_k3)));
                    _s0 = vfmaq_f32(_s0, _q1, bfloat2float(vget_high_u16(_k0)));
                    _s1 = vfmaq_f32(_s1, _q1, bfloat2float(vget_high_u16(_k1)));
                    _s2 = vfmaq_f32(_s2, _q1, bfloat2float(vget_high_u16(_k2)));
                    _s3 = vfmaq_f32(_s3, _q1, bfloat2float(vget_high_u16(_k3)));
                }
#endif // __aarch64__
                for (; d + 3 < head_dim; d += 4)
                {
                    float32x4_t _q = vld1q_f32(qptr + d);
#if __aarch64__
                    _s0 = vfmaq_f32(_s0, _q, bfloat2float(vld1_u16(k0 + d)));
                    _s1 = vfmaq_f32(_s1, _q, bfloat2float(vld1_u16(k1 + d)));
                    _s2 = vfmaq_f32(_s2, _q, bfloat2float(vld1_u16(k2 + d)));
                    _s3 = vfmaq_f32(_s3, _q, bfloat2float(vld1_u16(k3 + d)));
#else
                    _s0 = vmlaq_f32(_s0, _q, bfloat2float(vld1_u16(k0 + d)));
                    _s1 = vmlaq_f32(_s1, _q, bfloat2float(vld1_u16(k1 + d)));
                    _s2 = vmlaq_f32(_s2, _q, bfloat2float(vld1_u16(k2 + d)));
                    _s3 = vmlaq_f32(_s3, _q, bfloat2float(vld1_u16(k3 + d)));
#endif
                }

                float32x4_t _r = sdpa_hadd4(_s0, _s1, _s2, _s3);

                if (d < head_dim)
                {
                    float tail[4] = {0.f, 0.f, 0.f, 0.f};
                    for (; d < head_dim; d++)
                    {
                        const float q = qptr[d];
                        tail[0] += q * bfloat16_to_float32(k0[d]);
                        tail[1] += q * bfloat16_to_float32(k1[d]);
                        tail[2] += q * bfloat16_to_float32(k2[d]);
                        tail[3] += q * bfloat16_to_float32(k3[d]);
                    }
                    _r = vaddq_f32(_r, vld1q_f32(tail));
                }

                if (mptr)
                    _r = vaddq_f32(_r, bfloat2float(vld1_u16(mptr + j)));

                vst1q_f32(score + j, _r);
                _max = vmaxq_f32(_max, _r);
            }
            block_max = sdpa_reduce_max(_max);
#else
            (void)packed_key;
#endif // __ARM_NEON
            for (; j < max_jj; j++)
            {
                const unsigned short* k0 = kptr + (size_t)j * head_dim;

                float sum = 0.f;
                int d = 0;
#if __ARM_NEON
                float32x4_t _s = vdupq_n_f32(0.f);
                for (; d + 3 < head_dim; d += 4)
                {
#if __aarch64__
                    _s = vfmaq_f32(_s, vld1q_f32(qptr + d), bfloat2float(vld1_u16(k0 + d)));
#else
                    _s = vmlaq_f32(_s, vld1q_f32(qptr + d), bfloat2float(vld1_u16(k0 + d)));
#endif
                }
                sum = sdpa_reduce_add(_s);
#endif // __ARM_NEON
                for (; d < head_dim; d++)
                {
                    sum += qptr[d] * bfloat16_to_float32(k0[d]);
                }

                if (mptr)
                    sum += bfloat16_to_float32(mptr[j]);

                score[j] = sum;
                block_max = std::max(block_max, sum);
            }
        }

        // online softmax
        const float alpha = sdpa_online_softmax(score, n, max_jj, block_max, m, l);

        // pv
        {
            const unsigned short* vptr = value_head.row<const unsigned short>(n);

            int d = 0;
#if __ARM_NEON
            float32x4_t _alpha = vdupq_n_f32(alpha);
#if __aarch64__
            for (; d + 63 < value_dim; d += 64)
            {
                float32x4_t _o0 = vdupq_n_f32(0.f);
                float32x4_t _o1 = vdupq_n_f32(0.f);
                float32x4_t _o2 = vdupq_n_f32(0.f);
                float32x4_t _o3 = vdupq_n_f32(0.f);
                float32x4_t _o4 = vdupq_n_f32(0.f);
                float32x4_t _o5 = vdupq_n_f32(0.f);
                float32x4_t _o6 = vdupq_n_f32(0.f);
                float32x4_t _o7 = vdupq_n_f32(0.f);
                float32x4_t _o8 = vdupq_n_f32(0.f);
                float32x4_t _o9 = vdupq_n_f32(0.f);
                float32x4_t _oa = vdupq_n_f32(0.f);
                float32x4_t _ob = vdupq_n_f32(0.f);
                float32x4_t _oc = vdupq_n_f32(0.f);
                float32x4_t _od = vdupq_n_f32(0.f);
                float32x4_t _oe = vdupq_n_f32(0.f);
                float32x4_t _of = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o0 = vmulq_f32(vld1q_f32(out + d), _alpha);
                    _o1 = vmulq_f32(vld1q_f32(out + d + 4), _alpha);
                    _o2 = vmulq_f32(vld1q_f32(out + d + 8), _alpha);
                    _o3 = vmulq_f32(vld1q_f32(out + d + 12), _alpha);
                    _o4 = vmulq_f32(vld1q_f32(out + d + 16), _alpha);
                    _o5 = vmulq_f32(vld1q_f32(out + d + 20), _alpha);
                    _o6 = vmulq_f32(vld1q_f32(out + d + 24), _alpha);
                    _o7 = vmulq_f32(vld1q_f32(out + d + 28), _alpha);
                    _o8 = vmulq_f32(vld1q_f32(out + d + 32), _alpha);
                    _o9 = vmulq_f32(vld1q_f32(out + d + 36), _alpha);
                    _oa = vmulq_f32(vld1q_f32(out + d + 40), _alpha);
                    _ob = vmulq_f32(vld1q_f32(out + d + 44), _alpha);
                    _oc = vmulq_f32(vld1q_f32(out + d + 48), _alpha);
                    _od = vmulq_f32(vld1q_f32(out + d + 52), _alpha);
                    _oe = vmulq_f32(vld1q_f32(out + d + 56), _alpha);
                    _of = vmulq_f32(vld1q_f32(out + d + 60), _alpha);
                }

                const unsigned short* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_dup_f32(score + j);
                    uint16x8_t _v01 = vld1q_u16(pV);
                    uint16x8_t _v23 = vld1q_u16(pV + 8);
                    uint16x8_t _v45 = vld1q_u16(pV + 16);
                    uint16x8_t _v67 = vld1q_u16(pV + 24);
                    uint16x8_t _v89 = vld1q_u16(pV + 32);
                    uint16x8_t _vab = vld1q_u16(pV + 40);
                    uint16x8_t _vcd = vld1q_u16(pV + 48);
                    uint16x8_t _vef = vld1q_u16(pV + 56);
                    _o0 = vfmaq_f32(_o0, bfloat2float(vget_low_u16(_v01)), _p);
                    _o1 = vfmaq_f32(_o1, bfloat2float(vget_high_u16(_v01)), _p);
                    _o2 = vfmaq_f32(_o2, bfloat2float(vget_low_u16(_v23)), _p);
                    _o3 = vfmaq_f32(_o3, bfloat2float(vget_high_u16(_v23)), _p);
                    _o4 = vfmaq_f32(_o4, bfloat2float(vget_low_u16(_v45)), _p);
                    _o5 = vfmaq_f32(_o5, bfloat2float(vget_high_u16(_v45)), _p);
                    _o6 = vfmaq_f32(_o6, bfloat2float(vget_low_u16(_v67)), _p);
                    _o7 = vfmaq_f32(_o7, bfloat2float(vget_high_u16(_v67)), _p);
                    _o8 = vfmaq_f32(_o8, bfloat2float(vget_low_u16(_v89)), _p);
                    _o9 = vfmaq_f32(_o9, bfloat2float(vget_high_u16(_v89)), _p);
                    _oa = vfmaq_f32(_oa, bfloat2float(vget_low_u16(_vab)), _p);
                    _ob = vfmaq_f32(_ob, bfloat2float(vget_high_u16(_vab)), _p);
                    _oc = vfmaq_f32(_oc, bfloat2float(vget_low_u16(_vcd)), _p);
                    _od = vfmaq_f32(_od, bfloat2float(vget_high_u16(_vcd)), _p);
                    _oe = vfmaq_f32(_oe, bfloat2float(vget_low_u16(_vef)), _p);
                    _of = vfmaq_f32(_of, bfloat2float(vget_high_u16(_vef)), _p);
                    pV += value_dim;
                }

                vst1q_f32(out + d, _o0);
                vst1q_f32(out + d + 4, _o1);
                vst1q_f32(out + d + 8, _o2);
                vst1q_f32(out + d + 12, _o3);
                vst1q_f32(out + d + 16, _o4);
                vst1q_f32(out + d + 20, _o5);
                vst1q_f32(out + d + 24, _o6);
                vst1q_f32(out + d + 28, _o7);
                vst1q_f32(out + d + 32, _o8);
                vst1q_f32(out + d + 36, _o9);
                vst1q_f32(out + d + 40, _oa);
                vst1q_f32(out + d + 44, _ob);
                vst1q_f32(out + d + 48, _oc);
                vst1q_f32(out + d + 52, _od);
                vst1q_f32(out + d + 56, _oe);
                vst1q_f32(out + d + 60, _of);
            }
#endif // __aarch64__
            for (; d + 15 < value_dim; d += 16)
            {
                float32x4_t _o0 = vdupq_n_f32(0.f);
                float32x4_t _o1 = vdupq_n_f32(0.f);
                float32x4_t _o2 = vdupq_n_f32(0.f);
                float32x4_t _o3 = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o0 = vmulq_f32(vld1q_f32(out + d), _alpha);
                    _o1 = vmulq_f32(vld1q_f32(out + d + 4), _alpha);
                    _o2 = vmulq_f32(vld1q_f32(out + d + 8), _alpha);
                    _o3 = vmulq_f32(vld1q_f32(out + d + 12), _alpha);
                }

                const unsigned short* pV = vptr + d;
                int j = 0;
#if __aarch64__
                for (; j + 3 < max_jj; j += 4)
                {
                    float32x4_t _p = vld1q_f32(score + j);

                    uint16x8_t _v01 = vld1q_u16(pV);
                    uint16x8_t _v23 = vld1q_u16(pV + 8);
                    _o0 = vfmaq_laneq_f32(_o0, bfloat2float(vget_low_u16(_v01)), _p, 0);
                    _o1 = vfmaq_laneq_f32(_o1, bfloat2float(vget_high_u16(_v01)), _p, 0);
                    _o2 = vfmaq_laneq_f32(_o2, bfloat2float(vget_low_u16(_v23)), _p, 0);
                    _o3 = vfmaq_laneq_f32(_o3, bfloat2float(vget_high_u16(_v23)), _p, 0);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v23 = vld1q_u16(pV + 8);
                    _o0 = vfmaq_laneq_f32(_o0, bfloat2float(vget_low_u16(_v01)), _p, 1);
                    _o1 = vfmaq_laneq_f32(_o1, bfloat2float(vget_high_u16(_v01)), _p, 1);
                    _o2 = vfmaq_laneq_f32(_o2, bfloat2float(vget_low_u16(_v23)), _p, 1);
                    _o3 = vfmaq_laneq_f32(_o3, bfloat2float(vget_high_u16(_v23)), _p, 1);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v23 = vld1q_u16(pV + 8);
                    _o0 = vfmaq_laneq_f32(_o0, bfloat2float(vget_low_u16(_v01)), _p, 2);
                    _o1 = vfmaq_laneq_f32(_o1, bfloat2float(vget_high_u16(_v01)), _p, 2);
                    _o2 = vfmaq_laneq_f32(_o2, bfloat2float(vget_low_u16(_v23)), _p, 2);
                    _o3 = vfmaq_laneq_f32(_o3, bfloat2float(vget_high_u16(_v23)), _p, 2);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v23 = vld1q_u16(pV + 8);
                    _o0 = vfmaq_laneq_f32(_o0, bfloat2float(vget_low_u16(_v01)), _p, 3);
                    _o1 = vfmaq_laneq_f32(_o1, bfloat2float(vget_high_u16(_v01)), _p, 3);
                    _o2 = vfmaq_laneq_f32(_o2, bfloat2float(vget_low_u16(_v23)), _p, 3);
                    _o3 = vfmaq_laneq_f32(_o3, bfloat2float(vget_high_u16(_v23)), _p, 3);
                    pV += value_dim;
                }
#endif // __aarch64__
                for (; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_dup_f32(score + j);
                    uint16x8_t _v01 = vld1q_u16(pV);
                    uint16x8_t _v23 = vld1q_u16(pV + 8);
                    float32x4_t _v0 = bfloat2float(vget_low_u16(_v01));
                    float32x4_t _v1 = bfloat2float(vget_high_u16(_v01));
                    float32x4_t _v2 = bfloat2float(vget_low_u16(_v23));
                    float32x4_t _v3 = bfloat2float(vget_high_u16(_v23));
#if __aarch64__
                    _o0 = vfmaq_f32(_o0, _v0, _p);
                    _o1 = vfmaq_f32(_o1, _v1, _p);
                    _o2 = vfmaq_f32(_o2, _v2, _p);
                    _o3 = vfmaq_f32(_o3, _v3, _p);
#else
                    _o0 = vmlaq_f32(_o0, _v0, _p);
                    _o1 = vmlaq_f32(_o1, _v1, _p);
                    _o2 = vmlaq_f32(_o2, _v2, _p);
                    _o3 = vmlaq_f32(_o3, _v3, _p);
#endif
                    pV += value_dim;
                }

                vst1q_f32(out + d, _o0);
                vst1q_f32(out + d + 4, _o1);
                vst1q_f32(out + d + 8, _o2);
                vst1q_f32(out + d + 12, _o3);
            }
            for (; d + 3 < value_dim; d += 4)
            {
                float32x4_t _o = n == 0 ? vdupq_n_f32(0.f) : vmulq_f32(vld1q_f32(out + d), _alpha);

                const unsigned short* pV = vptr + d;
                int j = 0;
#if __aarch64__
                for (; j + 3 < max_jj; j += 4)
                {
                    float32x4_t _p = vld1q_f32(score + j);
                    _o = vfmaq_laneq_f32(_o, bfloat2float(vld1_u16(pV)), _p, 0);
                    pV += value_dim;
                    _o = vfmaq_laneq_f32(_o, bfloat2float(vld1_u16(pV)), _p, 1);
                    pV += value_dim;
                    _o = vfmaq_laneq_f32(_o, bfloat2float(vld1_u16(pV)), _p, 2);
                    pV += value_dim;
                    _o = vfmaq_laneq_f32(_o, bfloat2float(vld1_u16(pV)), _p, 3);
                    pV += value_dim;
                }
#endif // __aarch64__
                for (; j < max_jj; j++)
                {
#if __aarch64__
                    _o = vfmaq_f32(_o, bfloat2float(vld1_u16(pV)), vld1q_dup_f32(score + j));
#else
                    _o = vmlaq_f32(_o, bfloat2float(vld1_u16(pV)), vld1q_dup_f32(score + j));
#endif
                    pV += value_dim;
                }

                vst1q_f32(out + d, _o);
            }
#endif // __ARM_NEON
            for (; d < value_dim; d++)
            {
                float o = n == 0 ? 0.f : out[d] * alpha;

                const unsigned short* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    o += score[j] * bfloat16_to_float32(*pV);
                    pV += value_dim;
                }

                out[d] = o;
            }
        }
    }

    sdpa_normalize_output(out, outptr, value_dim, l);
}

#if __ARM_NEON
// two query rows sharing one kv head
// keep q, scores and output in row order
static void sdpa_attention_tile_2_bf16s(const float* qptr, const Mat& key_head, const Mat& value_head, const unsigned short* const* maskptrs, float* const* outptrs, int TILE_N, float* score, float* out, bool packed_key)
{
    const int head_dim = key_head.w;
    const int value_dim = value_head.w;
    const int key_seqlen = key_head.h;

    const float* q0 = qptr;
    const float* q1 = qptr + head_dim;
    float* score0 = score;
    float* score1 = score + TILE_N;
    float* out0 = out;
    float* out1 = out + value_dim;

    float m0 = -FLT_MAX;
    float m1 = -FLT_MAX;
    float l0 = 0.f;
    float l1 = 0.f;

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk
        float block_max0;
        float block_max1;
        {
            const unsigned short* kptr = key_head.row<const unsigned short>(n);
            float32x4_t _max0 = vdupq_n_f32(-FLT_MAX);
            float32x4_t _max1 = vdupq_n_f32(-FLT_MAX);
            const int nn_j = packed_key ? (max_jj + 3) / 4 : max_jj / 4;
            int j = 0;
#if __aarch64__
            if (packed_key)
            {
                for (; j + 7 < max_jj; j += 8)
                {
                    const unsigned short* pK0 = kptr + (size_t)j * head_dim;
                    const unsigned short* pK1 = pK0 + head_dim * 4;

                    float32x4_t _s00 = vdupq_n_f32(0.f);
                    float32x4_t _s01 = vdupq_n_f32(0.f);
                    float32x4_t _s02 = vdupq_n_f32(0.f);
                    float32x4_t _s03 = vdupq_n_f32(0.f);
                    float32x4_t _s10 = vdupq_n_f32(0.f);
                    float32x4_t _s11 = vdupq_n_f32(0.f);
                    float32x4_t _s12 = vdupq_n_f32(0.f);
                    float32x4_t _s13 = vdupq_n_f32(0.f);
                    int d = 0;
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _q0 = vld1q_f32(q0 + d);
                        float32x4_t _q1 = vld1q_f32(q1 + d);
                        uint16x8_t _k00 = vld1q_u16(pK0);
                        float32x4_t _k0 = bfloat2float(vget_low_u16(_k00));
                        float32x4_t _k1 = bfloat2float(vget_high_u16(_k00));
                        uint16x8_t _k01 = vld1q_u16(pK0 + 8);
                        float32x4_t _k2 = bfloat2float(vget_low_u16(_k01));
                        float32x4_t _k3 = bfloat2float(vget_high_u16(_k01));
                        uint16x8_t _k10 = vld1q_u16(pK1);
                        float32x4_t _k4 = bfloat2float(vget_low_u16(_k10));
                        float32x4_t _k5 = bfloat2float(vget_high_u16(_k10));
                        uint16x8_t _k11 = vld1q_u16(pK1 + 8);
                        float32x4_t _k6 = bfloat2float(vget_low_u16(_k11));
                        float32x4_t _k7 = bfloat2float(vget_high_u16(_k11));
                        _s00 = vfmaq_laneq_f32(_s00, _k0, _q0, 0);
                        _s10 = vfmaq_laneq_f32(_s10, _k0, _q1, 0);
                        _s01 = vfmaq_laneq_f32(_s01, _k1, _q0, 1);
                        _s11 = vfmaq_laneq_f32(_s11, _k1, _q1, 1);
                        _s02 = vfmaq_laneq_f32(_s02, _k4, _q0, 0);
                        _s12 = vfmaq_laneq_f32(_s12, _k4, _q1, 0);
                        _s03 = vfmaq_laneq_f32(_s03, _k5, _q0, 1);
                        _s13 = vfmaq_laneq_f32(_s13, _k5, _q1, 1);
                        _s00 = vfmaq_laneq_f32(_s00, _k2, _q0, 2);
                        _s10 = vfmaq_laneq_f32(_s10, _k2, _q1, 2);
                        _s01 = vfmaq_laneq_f32(_s01, _k3, _q0, 3);
                        _s11 = vfmaq_laneq_f32(_s11, _k3, _q1, 3);
                        _s02 = vfmaq_laneq_f32(_s02, _k6, _q0, 2);
                        _s12 = vfmaq_laneq_f32(_s12, _k6, _q1, 2);
                        _s03 = vfmaq_laneq_f32(_s03, _k7, _q0, 3);
                        _s13 = vfmaq_laneq_f32(_s13, _k7, _q1, 3);
                        pK0 += 16;
                        pK1 += 16;
                    }
                    for (; d + 1 < head_dim; d += 2)
                    {
                        float32x2_t _q0 = vld1_f32(q0 + d);
                        float32x2_t _q1 = vld1_f32(q1 + d);
                        uint16x8_t _k0 = vld1q_u16(pK0);
                        float32x4_t _k00 = bfloat2float(vget_low_u16(_k0));
                        float32x4_t _k01 = bfloat2float(vget_high_u16(_k0));
                        uint16x8_t _k1 = vld1q_u16(pK1);
                        float32x4_t _k10 = bfloat2float(vget_low_u16(_k1));
                        float32x4_t _k11 = bfloat2float(vget_high_u16(_k1));
                        _s00 = vfmaq_lane_f32(_s00, _k00, _q0, 0);
                        _s10 = vfmaq_lane_f32(_s10, _k00, _q1, 0);
                        _s01 = vfmaq_lane_f32(_s01, _k01, _q0, 1);
                        _s11 = vfmaq_lane_f32(_s11, _k01, _q1, 1);
                        _s02 = vfmaq_lane_f32(_s02, _k10, _q0, 0);
                        _s12 = vfmaq_lane_f32(_s12, _k10, _q1, 0);
                        _s03 = vfmaq_lane_f32(_s03, _k11, _q0, 1);
                        _s13 = vfmaq_lane_f32(_s13, _k11, _q1, 1);
                        pK0 += 8;
                        pK1 += 8;
                    }
                    if (d < head_dim)
                    {
                        float32x4_t _q0 = vld1q_dup_f32(q0 + d);
                        float32x4_t _q1 = vld1q_dup_f32(q1 + d);
                        float32x4_t _k0 = bfloat2float(vld1_u16(pK0));
                        float32x4_t _k1 = bfloat2float(vld1_u16(pK1));
                        _s00 = vfmaq_f32(_s00, _k0, _q0);
                        _s10 = vfmaq_f32(_s10, _k0, _q1);
                        _s02 = vfmaq_f32(_s02, _k1, _q0);
                        _s12 = vfmaq_f32(_s12, _k1, _q1);
                    }

                    float32x4_t _r00 = vaddq_f32(_s00, _s01);
                    float32x4_t _r01 = vaddq_f32(_s02, _s03);
                    float32x4_t _r10 = vaddq_f32(_s10, _s11);
                    float32x4_t _r11 = vaddq_f32(_s12, _s13);
                    if (maskptrs[0])
                    {
                        uint16x8_t _mask0 = vld1q_u16(maskptrs[0] + n + j);
                        uint16x8_t _mask1 = vld1q_u16(maskptrs[1] + n + j);
                        _r00 = vaddq_f32(_r00, bfloat2float(vget_low_u16(_mask0)));
                        _r01 = vaddq_f32(_r01, bfloat2float(vget_high_u16(_mask0)));
                        _r10 = vaddq_f32(_r10, bfloat2float(vget_low_u16(_mask1)));
                        _r11 = vaddq_f32(_r11, bfloat2float(vget_high_u16(_mask1)));
                    }
                    vst1q_f32(score0 + j, _r00);
                    vst1q_f32(score0 + j + 4, _r01);
                    vst1q_f32(score1 + j, _r10);
                    vst1q_f32(score1 + j + 4, _r11);
                    _max0 = vmaxq_f32(_max0, vmaxq_f32(_r00, _r01));
                    _max1 = vmaxq_f32(_max1, vmaxq_f32(_r10, _r11));
                }
            }
#endif // __aarch64__
            for (; j < nn_j * 4; j += 4)
            {
                const unsigned short* pK = kptr + (size_t)j * head_dim;
                float32x4_t _r0;
                float32x4_t _r1;
                if (packed_key)
                {
                    float32x4_t _s00 = vdupq_n_f32(0.f);
                    float32x4_t _s01 = vdupq_n_f32(0.f);
                    float32x4_t _s10 = vdupq_n_f32(0.f);
                    float32x4_t _s11 = vdupq_n_f32(0.f);
                    int d = 0;
                    for (; d + 1 < head_dim; d += 2)
                    {
                        float32x2_t _q0 = vld1_f32(q0 + d);
                        float32x2_t _q1 = vld1_f32(q1 + d);
                        uint16x8_t _k = vld1q_u16(pK);
                        float32x4_t _k0 = bfloat2float(vget_low_u16(_k));
                        float32x4_t _k1 = bfloat2float(vget_high_u16(_k));
#if __aarch64__
                        _s00 = vfmaq_lane_f32(_s00, _k0, _q0, 0);
                        _s10 = vfmaq_lane_f32(_s10, _k0, _q1, 0);
                        _s01 = vfmaq_lane_f32(_s01, _k1, _q0, 1);
                        _s11 = vfmaq_lane_f32(_s11, _k1, _q1, 1);
#else
                        _s00 = vmlaq_lane_f32(_s00, _k0, _q0, 0);
                        _s10 = vmlaq_lane_f32(_s10, _k0, _q1, 0);
                        _s01 = vmlaq_lane_f32(_s01, _k1, _q0, 1);
                        _s11 = vmlaq_lane_f32(_s11, _k1, _q1, 1);
#endif
                        pK += 8;
                    }
                    if (d < head_dim)
                    {
                        float32x4_t _k = bfloat2float(vld1_u16(pK));
#if __aarch64__
                        _s00 = vfmaq_f32(_s00, _k, vld1q_dup_f32(q0 + d));
                        _s10 = vfmaq_f32(_s10, _k, vld1q_dup_f32(q1 + d));
#else
                        _s00 = vmlaq_f32(_s00, _k, vld1q_dup_f32(q0 + d));
                        _s10 = vmlaq_f32(_s10, _k, vld1q_dup_f32(q1 + d));
#endif
                    }
                    _r0 = vaddq_f32(_s00, _s01);
                    _r1 = vaddq_f32(_s10, _s11);
                }
                else
                {
                    const unsigned short* k0 = pK;
                    const unsigned short* k1 = k0 + head_dim;
                    const unsigned short* k2 = k1 + head_dim;
                    const unsigned short* k3 = k2 + head_dim;

                    int d = 0;
#if __aarch64__
                    float32x4_t _s00 = vdupq_n_f32(0.f);
                    float32x4_t _s01 = vdupq_n_f32(0.f);
                    float32x4_t _s02 = vdupq_n_f32(0.f);
                    float32x4_t _s03 = vdupq_n_f32(0.f);
                    float32x4_t _s10 = vdupq_n_f32(0.f);
                    float32x4_t _s11 = vdupq_n_f32(0.f);
                    float32x4_t _s12 = vdupq_n_f32(0.f);
                    float32x4_t _s13 = vdupq_n_f32(0.f);
                    for (; d + 7 < head_dim; d += 8)
                    {
                        uint16x8_t _k0 = vld1q_u16(k0 + d);
                        uint16x8_t _k1 = vld1q_u16(k1 + d);
                        uint16x8_t _k2 = vld1q_u16(k2 + d);
                        uint16x8_t _k3 = vld1q_u16(k3 + d);
                        float32x4_t _q00 = vld1q_f32(q0 + d);
                        float32x4_t _q10 = vld1q_f32(q1 + d);
                        float32x4_t _k00 = bfloat2float(vget_low_u16(_k0));
                        float32x4_t _k10 = bfloat2float(vget_low_u16(_k1));
                        float32x4_t _k20 = bfloat2float(vget_low_u16(_k2));
                        float32x4_t _k30 = bfloat2float(vget_low_u16(_k3));
                        _s00 = vfmaq_f32(_s00, _q00, _k00);
                        _s10 = vfmaq_f32(_s10, _q10, _k00);
                        _s01 = vfmaq_f32(_s01, _q00, _k10);
                        _s11 = vfmaq_f32(_s11, _q10, _k10);
                        _s02 = vfmaq_f32(_s02, _q00, _k20);
                        _s12 = vfmaq_f32(_s12, _q10, _k20);
                        _s03 = vfmaq_f32(_s03, _q00, _k30);
                        _s13 = vfmaq_f32(_s13, _q10, _k30);
                        float32x4_t _q01 = vld1q_f32(q0 + d + 4);
                        float32x4_t _q11 = vld1q_f32(q1 + d + 4);
                        float32x4_t _k01 = bfloat2float(vget_high_u16(_k0));
                        float32x4_t _k11 = bfloat2float(vget_high_u16(_k1));
                        float32x4_t _k21 = bfloat2float(vget_high_u16(_k2));
                        float32x4_t _k31 = bfloat2float(vget_high_u16(_k3));
                        _s00 = vfmaq_f32(_s00, _q01, _k01);
                        _s10 = vfmaq_f32(_s10, _q11, _k01);
                        _s01 = vfmaq_f32(_s01, _q01, _k11);
                        _s11 = vfmaq_f32(_s11, _q11, _k11);
                        _s02 = vfmaq_f32(_s02, _q01, _k21);
                        _s12 = vfmaq_f32(_s12, _q11, _k21);
                        _s03 = vfmaq_f32(_s03, _q01, _k31);
                        _s13 = vfmaq_f32(_s13, _q11, _k31);
                    }
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _q0 = vld1q_f32(q0 + d);
                        float32x4_t _q1 = vld1q_f32(q1 + d);
                        float32x4_t _k0 = bfloat2float(vld1_u16(k0 + d));
                        float32x4_t _k1 = bfloat2float(vld1_u16(k1 + d));
                        float32x4_t _k2 = bfloat2float(vld1_u16(k2 + d));
                        float32x4_t _k3 = bfloat2float(vld1_u16(k3 + d));
                        _s00 = vfmaq_f32(_s00, _q0, _k0);
                        _s10 = vfmaq_f32(_s10, _q1, _k0);
                        _s01 = vfmaq_f32(_s01, _q0, _k1);
                        _s11 = vfmaq_f32(_s11, _q1, _k1);
                        _s02 = vfmaq_f32(_s02, _q0, _k2);
                        _s12 = vfmaq_f32(_s12, _q1, _k2);
                        _s03 = vfmaq_f32(_s03, _q0, _k3);
                        _s13 = vfmaq_f32(_s13, _q1, _k3);
                    }
                    _r0 = sdpa_hadd4(_s00, _s01, _s02, _s03);
                    _r1 = sdpa_hadd4(_s10, _s11, _s12, _s13);
#else
                    _r0 = vdupq_n_f32(0.f);
                    _r1 = vdupq_n_f32(0.f);
                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _k0 = bfloat2float(vld1_u16(k0 + d));
                        float32x4_t _k1 = bfloat2float(vld1_u16(k1 + d));
                        float32x4_t _k2 = bfloat2float(vld1_u16(k2 + d));
                        float32x4_t _k3 = bfloat2float(vld1_u16(k3 + d));
                        transpose4x4_ps(_k0, _k1, _k2, _k3);
                        float32x4_t _q0 = vld1q_f32(q0 + d);
                        float32x4_t _q1 = vld1q_f32(q1 + d);
                        _r0 = vmlaq_lane_f32(_r0, _k0, vget_low_f32(_q0), 0);
                        _r1 = vmlaq_lane_f32(_r1, _k0, vget_low_f32(_q1), 0);
                        _s0 = vmlaq_lane_f32(_s0, _k1, vget_low_f32(_q0), 1);
                        _s1 = vmlaq_lane_f32(_s1, _k1, vget_low_f32(_q1), 1);
                        _r0 = vmlaq_lane_f32(_r0, _k2, vget_high_f32(_q0), 0);
                        _r1 = vmlaq_lane_f32(_r1, _k2, vget_high_f32(_q1), 0);
                        _s0 = vmlaq_lane_f32(_s0, _k3, vget_high_f32(_q0), 1);
                        _s1 = vmlaq_lane_f32(_s1, _k3, vget_high_f32(_q1), 1);
                    }
                    _r0 = vaddq_f32(_r0, _s0);
                    _r1 = vaddq_f32(_r1, _s1);
#endif // __aarch64__
                    for (; d < head_dim; d++)
                    {
                        float tail[4] = {bfloat16_to_float32(k0[d]), bfloat16_to_float32(k1[d]), bfloat16_to_float32(k2[d]), bfloat16_to_float32(k3[d])};
                        float32x4_t _k = vld1q_f32(tail);
#if __aarch64__
                        _r0 = vfmaq_f32(_r0, _k, vld1q_dup_f32(q0 + d));
                        _r1 = vfmaq_f32(_r1, _k, vld1q_dup_f32(q1 + d));
#else
                        _r0 = vmlaq_f32(_r0, _k, vld1q_dup_f32(q0 + d));
                        _r1 = vmlaq_f32(_r1, _k, vld1q_dup_f32(q1 + d));
#endif
                    }
                }

                if (j + 3 < max_jj)
                {
                    if (maskptrs[0])
                    {
                        _r0 = vaddq_f32(_r0, bfloat2float(vld1_u16(maskptrs[0] + n + j)));
                        _r1 = vaddq_f32(_r1, bfloat2float(vld1_u16(maskptrs[1] + n + j)));
                    }
                    vst1q_f32(score0 + j, _r0);
                    vst1q_f32(score1 + j, _r1);
                    _max0 = vmaxq_f32(_max0, _r0);
                    _max1 = vmaxq_f32(_max1, _r1);
                }
                else
                {
                    // the last packed panel may contain fewer than four keys
                    vst1q_f32(score0 + j, _r0);
                    vst1q_f32(score1 + j, _r1);
                    for (int jj = j; jj < max_jj; jj++)
                    {
                        if (maskptrs[0])
                        {
                            score0[jj] += bfloat16_to_float32(maskptrs[0][n + jj]);
                            score1[jj] += bfloat16_to_float32(maskptrs[1][n + jj]);
                        }
                        _max0 = vmaxq_f32(_max0, vdupq_n_f32(score0[jj]));
                        _max1 = vmaxq_f32(_max1, vdupq_n_f32(score1[jj]));
                    }
                }
            }

            block_max0 = sdpa_reduce_max(_max0);
            block_max1 = sdpa_reduce_max(_max1);
            for (; j < max_jj; j++)
            {
                const unsigned short* pK = kptr + (size_t)j * head_dim;
                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                int d = 0;
                for (; d + 3 < head_dim; d += 4)
                {
                    float32x4_t _k = bfloat2float(vld1_u16(pK));
#if __aarch64__
                    _s0 = vfmaq_f32(_s0, vld1q_f32(q0 + d), _k);
                    _s1 = vfmaq_f32(_s1, vld1q_f32(q1 + d), _k);
#else
                    _s0 = vmlaq_f32(_s0, vld1q_f32(q0 + d), _k);
                    _s1 = vmlaq_f32(_s1, vld1q_f32(q1 + d), _k);
#endif
                    pK += 4;
                }
                float sum0 = sdpa_reduce_add(_s0);
                float sum1 = sdpa_reduce_add(_s1);
                for (; d < head_dim; d++)
                {
                    const float k = bfloat16_to_float32(*pK);
                    sum0 += q0[d] * k;
                    sum1 += q1[d] * k;
                    pK++;
                }
                if (maskptrs[0])
                {
                    sum0 += bfloat16_to_float32(maskptrs[0][n + j]);
                    sum1 += bfloat16_to_float32(maskptrs[1][n + j]);
                }

                score0[j] = sum0;
                score1[j] = sum1;
                block_max0 = std::max(block_max0, sum0);
                block_max1 = std::max(block_max1, sum1);
            }
        }

        // online softmax
        const float alpha0 = sdpa_online_softmax(score0, n, max_jj, block_max0, m0, l0);
        const float alpha1 = sdpa_online_softmax(score1, n, max_jj, block_max1, m1, l1);

        // pv
        {
            const unsigned short* vptr = value_head.row<const unsigned short>(n);
            int d = 0;
#if __aarch64__
            for (; d + 15 < value_dim; d += 16)
            {
                float32x4_t _o00 = vdupq_n_f32(0.f);
                float32x4_t _o01 = vdupq_n_f32(0.f);
                float32x4_t _o02 = vdupq_n_f32(0.f);
                float32x4_t _o03 = vdupq_n_f32(0.f);
                float32x4_t _o10 = vdupq_n_f32(0.f);
                float32x4_t _o11 = vdupq_n_f32(0.f);
                float32x4_t _o12 = vdupq_n_f32(0.f);
                float32x4_t _o13 = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o00 = vmulq_n_f32(vld1q_f32(out0 + d), alpha0);
                    _o01 = vmulq_n_f32(vld1q_f32(out0 + d + 4), alpha0);
                    _o02 = vmulq_n_f32(vld1q_f32(out0 + d + 8), alpha0);
                    _o03 = vmulq_n_f32(vld1q_f32(out0 + d + 12), alpha0);
                    _o10 = vmulq_n_f32(vld1q_f32(out1 + d), alpha1);
                    _o11 = vmulq_n_f32(vld1q_f32(out1 + d + 4), alpha1);
                    _o12 = vmulq_n_f32(vld1q_f32(out1 + d + 8), alpha1);
                    _o13 = vmulq_n_f32(vld1q_f32(out1 + d + 12), alpha1);
                }

                const unsigned short* pV = vptr + d;
                int j = 0;
                for (; j + 3 < max_jj; j += 4)
                {
                    float32x4_t _p0 = vld1q_f32(score0 + j);
                    float32x4_t _p1 = vld1q_f32(score1 + j);

                    uint16x8_t _v01 = vld1q_u16(pV);
                    uint16x8_t _v23 = vld1q_u16(pV + 8);
                    float32x4_t _v0 = bfloat2float(vget_low_u16(_v01));
                    float32x4_t _v1 = bfloat2float(vget_high_u16(_v01));
                    float32x4_t _v2 = bfloat2float(vget_low_u16(_v23));
                    float32x4_t _v3 = bfloat2float(vget_high_u16(_v23));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 0);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 0);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 0);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 0);
                    _o02 = vfmaq_laneq_f32(_o02, _v2, _p0, 0);
                    _o12 = vfmaq_laneq_f32(_o12, _v2, _p1, 0);
                    _o03 = vfmaq_laneq_f32(_o03, _v3, _p0, 0);
                    _o13 = vfmaq_laneq_f32(_o13, _v3, _p1, 0);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v23 = vld1q_u16(pV + 8);
                    _v0 = bfloat2float(vget_low_u16(_v01));
                    _v1 = bfloat2float(vget_high_u16(_v01));
                    _v2 = bfloat2float(vget_low_u16(_v23));
                    _v3 = bfloat2float(vget_high_u16(_v23));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 1);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 1);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 1);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 1);
                    _o02 = vfmaq_laneq_f32(_o02, _v2, _p0, 1);
                    _o12 = vfmaq_laneq_f32(_o12, _v2, _p1, 1);
                    _o03 = vfmaq_laneq_f32(_o03, _v3, _p0, 1);
                    _o13 = vfmaq_laneq_f32(_o13, _v3, _p1, 1);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v23 = vld1q_u16(pV + 8);
                    _v0 = bfloat2float(vget_low_u16(_v01));
                    _v1 = bfloat2float(vget_high_u16(_v01));
                    _v2 = bfloat2float(vget_low_u16(_v23));
                    _v3 = bfloat2float(vget_high_u16(_v23));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 2);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 2);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 2);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 2);
                    _o02 = vfmaq_laneq_f32(_o02, _v2, _p0, 2);
                    _o12 = vfmaq_laneq_f32(_o12, _v2, _p1, 2);
                    _o03 = vfmaq_laneq_f32(_o03, _v3, _p0, 2);
                    _o13 = vfmaq_laneq_f32(_o13, _v3, _p1, 2);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v23 = vld1q_u16(pV + 8);
                    _v0 = bfloat2float(vget_low_u16(_v01));
                    _v1 = bfloat2float(vget_high_u16(_v01));
                    _v2 = bfloat2float(vget_low_u16(_v23));
                    _v3 = bfloat2float(vget_high_u16(_v23));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 3);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 3);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 3);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 3);
                    _o02 = vfmaq_laneq_f32(_o02, _v2, _p0, 3);
                    _o12 = vfmaq_laneq_f32(_o12, _v2, _p1, 3);
                    _o03 = vfmaq_laneq_f32(_o03, _v3, _p0, 3);
                    _o13 = vfmaq_laneq_f32(_o13, _v3, _p1, 3);
                    pV += value_dim;
                }
                for (; j < max_jj; j++)
                {
                    float32x4_t _p0 = vld1q_dup_f32(score0 + j);
                    float32x4_t _p1 = vld1q_dup_f32(score1 + j);
                    uint16x8_t _v01 = vld1q_u16(pV);
                    uint16x8_t _v23 = vld1q_u16(pV + 8);
                    float32x4_t _v0 = bfloat2float(vget_low_u16(_v01));
                    float32x4_t _v1 = bfloat2float(vget_high_u16(_v01));
                    float32x4_t _v2 = bfloat2float(vget_low_u16(_v23));
                    float32x4_t _v3 = bfloat2float(vget_high_u16(_v23));
                    _o00 = vfmaq_f32(_o00, _v0, _p0);
                    _o10 = vfmaq_f32(_o10, _v0, _p1);
                    _o01 = vfmaq_f32(_o01, _v1, _p0);
                    _o11 = vfmaq_f32(_o11, _v1, _p1);
                    _o02 = vfmaq_f32(_o02, _v2, _p0);
                    _o12 = vfmaq_f32(_o12, _v2, _p1);
                    _o03 = vfmaq_f32(_o03, _v3, _p0);
                    _o13 = vfmaq_f32(_o13, _v3, _p1);
                    pV += value_dim;
                }

                vst1q_f32(out0 + d, _o00);
                vst1q_f32(out0 + d + 4, _o01);
                vst1q_f32(out0 + d + 8, _o02);
                vst1q_f32(out0 + d + 12, _o03);
                vst1q_f32(out1 + d, _o10);
                vst1q_f32(out1 + d + 4, _o11);
                vst1q_f32(out1 + d + 8, _o12);
                vst1q_f32(out1 + d + 12, _o13);
            }
#endif // __aarch64__
            for (; d + 7 < value_dim; d += 8)
            {
                float32x4_t _o00 = vdupq_n_f32(0.f);
                float32x4_t _o01 = vdupq_n_f32(0.f);
                float32x4_t _o10 = vdupq_n_f32(0.f);
                float32x4_t _o11 = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o00 = vmulq_n_f32(vld1q_f32(out0 + d), alpha0);
                    _o01 = vmulq_n_f32(vld1q_f32(out0 + d + 4), alpha0);
                    _o10 = vmulq_n_f32(vld1q_f32(out1 + d), alpha1);
                    _o11 = vmulq_n_f32(vld1q_f32(out1 + d + 4), alpha1);
                }

                const unsigned short* pV = vptr + d;
                int j = 0;
#if __aarch64__
                for (; j + 3 < max_jj; j += 4)
                {
                    float32x4_t _p0 = vld1q_f32(score0 + j);
                    float32x4_t _p1 = vld1q_f32(score1 + j);

                    uint16x8_t _v01 = vld1q_u16(pV);
                    float32x4_t _v0 = bfloat2float(vget_low_u16(_v01));
                    float32x4_t _v1 = bfloat2float(vget_high_u16(_v01));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 0);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 0);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 0);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 0);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v0 = bfloat2float(vget_low_u16(_v01));
                    _v1 = bfloat2float(vget_high_u16(_v01));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 1);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 1);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 1);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 1);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v0 = bfloat2float(vget_low_u16(_v01));
                    _v1 = bfloat2float(vget_high_u16(_v01));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 2);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 2);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 2);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 2);
                    pV += value_dim;

                    _v01 = vld1q_u16(pV);
                    _v0 = bfloat2float(vget_low_u16(_v01));
                    _v1 = bfloat2float(vget_high_u16(_v01));
                    _o00 = vfmaq_laneq_f32(_o00, _v0, _p0, 3);
                    _o10 = vfmaq_laneq_f32(_o10, _v0, _p1, 3);
                    _o01 = vfmaq_laneq_f32(_o01, _v1, _p0, 3);
                    _o11 = vfmaq_laneq_f32(_o11, _v1, _p1, 3);
                    pV += value_dim;
                }
#endif // __aarch64__
                for (; j < max_jj; j++)
                {
                    float32x4_t _p0 = vld1q_dup_f32(score0 + j);
                    float32x4_t _p1 = vld1q_dup_f32(score1 + j);
                    uint16x8_t _v01 = vld1q_u16(pV);
                    float32x4_t _v0 = bfloat2float(vget_low_u16(_v01));
                    float32x4_t _v1 = bfloat2float(vget_high_u16(_v01));
#if __aarch64__
                    _o00 = vfmaq_f32(_o00, _v0, _p0);
                    _o10 = vfmaq_f32(_o10, _v0, _p1);
                    _o01 = vfmaq_f32(_o01, _v1, _p0);
                    _o11 = vfmaq_f32(_o11, _v1, _p1);
#else
                    _o00 = vmlaq_f32(_o00, _v0, _p0);
                    _o10 = vmlaq_f32(_o10, _v0, _p1);
                    _o01 = vmlaq_f32(_o01, _v1, _p0);
                    _o11 = vmlaq_f32(_o11, _v1, _p1);
#endif
                    pV += value_dim;
                }

                vst1q_f32(out0 + d, _o00);
                vst1q_f32(out0 + d + 4, _o01);
                vst1q_f32(out1 + d, _o10);
                vst1q_f32(out1 + d + 4, _o11);
            }
            for (; d + 3 < value_dim; d += 4)
            {
                float32x4_t _o0 = vdupq_n_f32(0.f);
                float32x4_t _o1 = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o0 = vmulq_n_f32(vld1q_f32(out0 + d), alpha0);
                    _o1 = vmulq_n_f32(vld1q_f32(out1 + d), alpha1);
                }

                const unsigned short* pV = vptr + d;
                int j = 0;
#if __aarch64__
                for (; j + 3 < max_jj; j += 4)
                {
                    float32x4_t _p0 = vld1q_f32(score0 + j);
                    float32x4_t _p1 = vld1q_f32(score1 + j);
                    float32x4_t _v = bfloat2float(vld1_u16(pV));
                    _o0 = vfmaq_laneq_f32(_o0, _v, _p0, 0);
                    _o1 = vfmaq_laneq_f32(_o1, _v, _p1, 0);
                    pV += value_dim;
                    _v = bfloat2float(vld1_u16(pV));
                    _o0 = vfmaq_laneq_f32(_o0, _v, _p0, 1);
                    _o1 = vfmaq_laneq_f32(_o1, _v, _p1, 1);
                    pV += value_dim;
                    _v = bfloat2float(vld1_u16(pV));
                    _o0 = vfmaq_laneq_f32(_o0, _v, _p0, 2);
                    _o1 = vfmaq_laneq_f32(_o1, _v, _p1, 2);
                    pV += value_dim;
                    _v = bfloat2float(vld1_u16(pV));
                    _o0 = vfmaq_laneq_f32(_o0, _v, _p0, 3);
                    _o1 = vfmaq_laneq_f32(_o1, _v, _p1, 3);
                    pV += value_dim;
                }
#endif // __aarch64__
                for (; j < max_jj; j++)
                {
                    float32x4_t _v = bfloat2float(vld1_u16(pV));
#if __aarch64__
                    _o0 = vfmaq_f32(_o0, _v, vld1q_dup_f32(score0 + j));
                    _o1 = vfmaq_f32(_o1, _v, vld1q_dup_f32(score1 + j));
#else
                    _o0 = vmlaq_f32(_o0, _v, vld1q_dup_f32(score0 + j));
                    _o1 = vmlaq_f32(_o1, _v, vld1q_dup_f32(score1 + j));
#endif
                    pV += value_dim;
                }

                vst1q_f32(out0 + d, _o0);
                vst1q_f32(out1 + d, _o1);
            }
            for (; d < value_dim; d++)
            {
                float o0 = n == 0 ? 0.f : out0[d] * alpha0;
                float o1 = n == 0 ? 0.f : out1[d] * alpha1;
                const unsigned short* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    const float v = bfloat16_to_float32(*pV);
                    o0 += score0[j] * v;
                    o1 += score1[j] * v;
                    pV += value_dim;
                }
                out0[d] = o0;
                out1[d] = o1;
            }
        }
    }

    sdpa_normalize_output(out0, outptrs[0], value_dim, l0);
    sdpa_normalize_output(out1, outptrs[1], value_dim, l1);
}

// four query rows sharing one kv head
// qT[head_dim][4] is already multiplied by scale
// maskptrs[4] are per query mask rows, or all null
// workspace: scoreT[TILE_N][4] outT[value_dim][4]
static void sdpa_attention_tile_4_bf16s(const float* qT, const Mat& key_head, const Mat& value_head, const unsigned short* const* maskptrs, float* const* outptrs, int TILE_N, float* scoreT, float* outT, bool packed_key, int max_ii)
{
    const int head_dim = key_head.w;
    const int value_dim = value_head.w;
    const int key_seqlen = key_head.h;

    const bool mask_shared = maskptrs[0] == maskptrs[1] && maskptrs[0] == maskptrs[2] && maskptrs[0] == maskptrs[3];
    float32x4_t _m = vdupq_n_f32(-FLT_MAX);
    float32x4_t _l = vdupq_n_f32(0.f);

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk, scoreT[j][4]
        float32x4_t _block_max = vdupq_n_f32(-FLT_MAX);
        {
            const unsigned short* kptr = key_head.row<const unsigned short>(n);

            int j = 0;
#if __aarch64__
            if (packed_key)
            {
                for (; j + 7 < max_jj; j += 8)
                {
                    const float* pQ = qT;
                    const unsigned short* pK0 = kptr + (size_t)j * head_dim;
                    const unsigned short* pK1 = pK0 + head_dim * 4;

                    float32x4_t _r0 = vdupq_n_f32(0.f);
                    float32x4_t _r1 = vdupq_n_f32(0.f);
                    float32x4_t _r2 = vdupq_n_f32(0.f);
                    float32x4_t _r3 = vdupq_n_f32(0.f);
                    float32x4_t _r4 = vdupq_n_f32(0.f);
                    float32x4_t _r5 = vdupq_n_f32(0.f);
                    float32x4_t _r6 = vdupq_n_f32(0.f);
                    float32x4_t _r7 = vdupq_n_f32(0.f);
                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);
                    float32x4_t _s2 = vdupq_n_f32(0.f);
                    float32x4_t _s3 = vdupq_n_f32(0.f);
                    float32x4_t _s4 = vdupq_n_f32(0.f);
                    float32x4_t _s5 = vdupq_n_f32(0.f);
                    float32x4_t _s6 = vdupq_n_f32(0.f);
                    float32x4_t _s7 = vdupq_n_f32(0.f);
                    int d = 0;
                    for (; d + 1 < head_dim; d += 2)
                    {
                        float32x4_t _q0 = vld1q_f32(pQ);
                        float32x4_t _q1 = vld1q_f32(pQ + 4);
                        uint16x8_t _k0 = vld1q_u16(pK0);
                        float32x4_t _k00 = bfloat2float(vget_low_u16(_k0));
                        float32x4_t _k01 = bfloat2float(vget_high_u16(_k0));
                        uint16x8_t _k1 = vld1q_u16(pK1);
                        float32x4_t _k10 = bfloat2float(vget_low_u16(_k1));
                        float32x4_t _k11 = bfloat2float(vget_high_u16(_k1));
                        _r0 = vfmaq_laneq_f32(_r0, _q0, _k00, 0);
                        _r1 = vfmaq_laneq_f32(_r1, _q0, _k00, 1);
                        _r2 = vfmaq_laneq_f32(_r2, _q0, _k00, 2);
                        _r3 = vfmaq_laneq_f32(_r3, _q0, _k00, 3);
                        _r4 = vfmaq_laneq_f32(_r4, _q0, _k10, 0);
                        _r5 = vfmaq_laneq_f32(_r5, _q0, _k10, 1);
                        _r6 = vfmaq_laneq_f32(_r6, _q0, _k10, 2);
                        _r7 = vfmaq_laneq_f32(_r7, _q0, _k10, 3);
                        _s0 = vfmaq_laneq_f32(_s0, _q1, _k01, 0);
                        _s1 = vfmaq_laneq_f32(_s1, _q1, _k01, 1);
                        _s2 = vfmaq_laneq_f32(_s2, _q1, _k01, 2);
                        _s3 = vfmaq_laneq_f32(_s3, _q1, _k01, 3);
                        _s4 = vfmaq_laneq_f32(_s4, _q1, _k11, 0);
                        _s5 = vfmaq_laneq_f32(_s5, _q1, _k11, 1);
                        _s6 = vfmaq_laneq_f32(_s6, _q1, _k11, 2);
                        _s7 = vfmaq_laneq_f32(_s7, _q1, _k11, 3);
                        pQ += 8;
                        pK0 += 8;
                        pK1 += 8;
                    }
                    _r0 = vaddq_f32(_r0, _s0);
                    _r1 = vaddq_f32(_r1, _s1);
                    _r2 = vaddq_f32(_r2, _s2);
                    _r3 = vaddq_f32(_r3, _s3);
                    _r4 = vaddq_f32(_r4, _s4);
                    _r5 = vaddq_f32(_r5, _s5);
                    _r6 = vaddq_f32(_r6, _s6);
                    _r7 = vaddq_f32(_r7, _s7);
                    if (d < head_dim)
                    {
                        float32x4_t _q = vld1q_f32(pQ);
                        float32x4_t _k0 = bfloat2float(vld1_u16(pK0));
                        float32x4_t _k1 = bfloat2float(vld1_u16(pK1));
                        _r0 = vfmaq_laneq_f32(_r0, _q, _k0, 0);
                        _r1 = vfmaq_laneq_f32(_r1, _q, _k0, 1);
                        _r2 = vfmaq_laneq_f32(_r2, _q, _k0, 2);
                        _r3 = vfmaq_laneq_f32(_r3, _q, _k0, 3);
                        _r4 = vfmaq_laneq_f32(_r4, _q, _k1, 0);
                        _r5 = vfmaq_laneq_f32(_r5, _q, _k1, 1);
                        _r6 = vfmaq_laneq_f32(_r6, _q, _k1, 2);
                        _r7 = vfmaq_laneq_f32(_r7, _q, _k1, 3);
                    }

                    if (maskptrs[0])
                    {
                        const int jn = n + j;
                        if (mask_shared)
                        {
                            uint16x8_t _m = vld1q_u16(maskptrs[0] + jn);
                            float32x4_t _m0 = bfloat2float(vget_low_u16(_m));
                            float32x4_t _m1 = bfloat2float(vget_high_u16(_m));
                            _r0 = vaddq_f32(_r0, vdupq_laneq_f32(_m0, 0));
                            _r1 = vaddq_f32(_r1, vdupq_laneq_f32(_m0, 1));
                            _r2 = vaddq_f32(_r2, vdupq_laneq_f32(_m0, 2));
                            _r3 = vaddq_f32(_r3, vdupq_laneq_f32(_m0, 3));
                            _r4 = vaddq_f32(_r4, vdupq_laneq_f32(_m1, 0));
                            _r5 = vaddq_f32(_r5, vdupq_laneq_f32(_m1, 1));
                            _r6 = vaddq_f32(_r6, vdupq_laneq_f32(_m1, 2));
                            _r7 = vaddq_f32(_r7, vdupq_laneq_f32(_m1, 3));
                        }
                        else
                        {
                            uint16x8_t _m0 = vld1q_u16(maskptrs[0] + jn);
                            float32x4_t _m00 = bfloat2float(vget_low_u16(_m0));
                            float32x4_t _m01 = bfloat2float(vget_high_u16(_m0));
                            uint16x8_t _m1 = vld1q_u16(maskptrs[1] + jn);
                            float32x4_t _m10 = bfloat2float(vget_low_u16(_m1));
                            float32x4_t _m11 = bfloat2float(vget_high_u16(_m1));
                            uint16x8_t _m2 = vld1q_u16(maskptrs[2] + jn);
                            float32x4_t _m20 = bfloat2float(vget_low_u16(_m2));
                            float32x4_t _m21 = bfloat2float(vget_high_u16(_m2));
                            uint16x8_t _m3 = vld1q_u16(maskptrs[3] + jn);
                            float32x4_t _m30 = bfloat2float(vget_low_u16(_m3));
                            float32x4_t _m31 = bfloat2float(vget_high_u16(_m3));
                            transpose4x4_ps(_m00, _m10, _m20, _m30);
                            transpose4x4_ps(_m01, _m11, _m21, _m31);
                            _r0 = vaddq_f32(_r0, _m00);
                            _r1 = vaddq_f32(_r1, _m10);
                            _r2 = vaddq_f32(_r2, _m20);
                            _r3 = vaddq_f32(_r3, _m30);
                            _r4 = vaddq_f32(_r4, _m01);
                            _r5 = vaddq_f32(_r5, _m11);
                            _r6 = vaddq_f32(_r6, _m21);
                            _r7 = vaddq_f32(_r7, _m31);
                        }
                    }
                    vst1q_f32(scoreT + j * 4, _r0);
                    vst1q_f32(scoreT + j * 4 + 4, _r1);
                    vst1q_f32(scoreT + j * 4 + 8, _r2);
                    vst1q_f32(scoreT + j * 4 + 12, _r3);
                    vst1q_f32(scoreT + j * 4 + 16, _r4);
                    vst1q_f32(scoreT + j * 4 + 20, _r5);
                    vst1q_f32(scoreT + j * 4 + 24, _r6);
                    vst1q_f32(scoreT + j * 4 + 28, _r7);
                    _block_max = vmaxq_f32(_block_max, vmaxq_f32(vmaxq_f32(_r0, _r1), vmaxq_f32(_r2, _r3)));
                    _block_max = vmaxq_f32(_block_max, vmaxq_f32(vmaxq_f32(_r4, _r5), vmaxq_f32(_r6, _r7)));
                }
            }
#endif // __aarch64__
            const int nn_j = packed_key ? (max_jj + 3) / 4 : max_jj / 4;
            for (; j < nn_j * 4; j += 4)
            {
                float32x4_t _r0;
                float32x4_t _r1;
                float32x4_t _r2;
                float32x4_t _r3;
                if (packed_key)
                {
                    const unsigned short* pK = kptr + (size_t)j * head_dim;
                    const float* pQ = qT;
                    _r0 = vdupq_n_f32(0.f);
                    _r1 = vdupq_n_f32(0.f);
                    _r2 = vdupq_n_f32(0.f);
                    _r3 = vdupq_n_f32(0.f);
                    int d = 0;
#if __aarch64__
                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);
                    float32x4_t _s2 = vdupq_n_f32(0.f);
                    float32x4_t _s3 = vdupq_n_f32(0.f);
                    for (; d + 1 < head_dim; d += 2)
                    {
                        float32x4_t _q0 = vld1q_f32(pQ);
                        float32x4_t _q1 = vld1q_f32(pQ + 4);
                        uint16x8_t _k = vld1q_u16(pK);
                        float32x4_t _k0 = bfloat2float(vget_low_u16(_k));
                        float32x4_t _k1 = bfloat2float(vget_high_u16(_k));
                        _r0 = vfmaq_laneq_f32(_r0, _q0, _k0, 0);
                        _r1 = vfmaq_laneq_f32(_r1, _q0, _k0, 1);
                        _r2 = vfmaq_laneq_f32(_r2, _q0, _k0, 2);
                        _r3 = vfmaq_laneq_f32(_r3, _q0, _k0, 3);
                        _s0 = vfmaq_laneq_f32(_s0, _q1, _k1, 0);
                        _s1 = vfmaq_laneq_f32(_s1, _q1, _k1, 1);
                        _s2 = vfmaq_laneq_f32(_s2, _q1, _k1, 2);
                        _s3 = vfmaq_laneq_f32(_s3, _q1, _k1, 3);
                        pQ += 8;
                        pK += 8;
                    }
                    _r0 = vaddq_f32(_r0, _s0);
                    _r1 = vaddq_f32(_r1, _s1);
                    _r2 = vaddq_f32(_r2, _s2);
                    _r3 = vaddq_f32(_r3, _s3);
#endif // __aarch64__
                    for (; d < head_dim; d++)
                    {
                        float32x4_t _q = vld1q_f32(pQ);
                        float32x4_t _k = bfloat2float(vld1_u16(pK));
#if __aarch64__
                        _r0 = vfmaq_laneq_f32(_r0, _q, _k, 0);
                        _r1 = vfmaq_laneq_f32(_r1, _q, _k, 1);
                        _r2 = vfmaq_laneq_f32(_r2, _q, _k, 2);
                        _r3 = vfmaq_laneq_f32(_r3, _q, _k, 3);
#else
                        _r0 = vmlaq_lane_f32(_r0, _q, vget_low_f32(_k), 0);
                        _r1 = vmlaq_lane_f32(_r1, _q, vget_low_f32(_k), 1);
                        _r2 = vmlaq_lane_f32(_r2, _q, vget_high_f32(_k), 0);
                        _r3 = vmlaq_lane_f32(_r3, _q, vget_high_f32(_k), 1);
#endif
                        pQ += 4;
                        pK += 4;
                    }
                }
                else
                {
                    const unsigned short* k0 = kptr + (size_t)j * head_dim;
                    const unsigned short* k1 = k0 + head_dim;
                    const unsigned short* k2 = k1 + head_dim;
                    const unsigned short* k3 = k2 + head_dim;

                    const float* pQ = qT;
                    int d = 0;
#if __aarch64__
                    // two accumulators per key for more independent fma chains
                    float32x4_t _s00 = vdupq_n_f32(0.f);
                    float32x4_t _s01 = vdupq_n_f32(0.f);
                    float32x4_t _s10 = vdupq_n_f32(0.f);
                    float32x4_t _s11 = vdupq_n_f32(0.f);
                    float32x4_t _s20 = vdupq_n_f32(0.f);
                    float32x4_t _s21 = vdupq_n_f32(0.f);
                    float32x4_t _s30 = vdupq_n_f32(0.f);
                    float32x4_t _s31 = vdupq_n_f32(0.f);

                    for (; d + 7 < head_dim; d += 8)
                    {
                        uint16x8_t _k0 = vld1q_u16(k0 + d);
                        uint16x8_t _k1 = vld1q_u16(k1 + d);
                        uint16x8_t _k2 = vld1q_u16(k2 + d);
                        uint16x8_t _k3 = vld1q_u16(k3 + d);
                        float32x4_t _q0 = vld1q_f32(pQ);
                        float32x4_t _q1 = vld1q_f32(pQ + 4);
                        float32x4_t _q2 = vld1q_f32(pQ + 8);
                        float32x4_t _q3 = vld1q_f32(pQ + 12);
                        float32x4_t _k00 = bfloat2float(vget_low_u16(_k0));
                        float32x4_t _k10 = bfloat2float(vget_low_u16(_k1));
                        float32x4_t _k20 = bfloat2float(vget_low_u16(_k2));
                        float32x4_t _k30 = bfloat2float(vget_low_u16(_k3));
                        _s00 = vfmaq_laneq_f32(_s00, _q0, _k00, 0);
                        _s10 = vfmaq_laneq_f32(_s10, _q0, _k10, 0);
                        _s20 = vfmaq_laneq_f32(_s20, _q0, _k20, 0);
                        _s30 = vfmaq_laneq_f32(_s30, _q0, _k30, 0);
                        _s01 = vfmaq_laneq_f32(_s01, _q1, _k00, 1);
                        _s11 = vfmaq_laneq_f32(_s11, _q1, _k10, 1);
                        _s21 = vfmaq_laneq_f32(_s21, _q1, _k20, 1);
                        _s31 = vfmaq_laneq_f32(_s31, _q1, _k30, 1);
                        _s00 = vfmaq_laneq_f32(_s00, _q2, _k00, 2);
                        _s10 = vfmaq_laneq_f32(_s10, _q2, _k10, 2);
                        _s20 = vfmaq_laneq_f32(_s20, _q2, _k20, 2);
                        _s30 = vfmaq_laneq_f32(_s30, _q2, _k30, 2);
                        _s01 = vfmaq_laneq_f32(_s01, _q3, _k00, 3);
                        _s11 = vfmaq_laneq_f32(_s11, _q3, _k10, 3);
                        _s21 = vfmaq_laneq_f32(_s21, _q3, _k20, 3);
                        _s31 = vfmaq_laneq_f32(_s31, _q3, _k30, 3);
                        float32x4_t _q4 = vld1q_f32(pQ + 16);
                        float32x4_t _q5 = vld1q_f32(pQ + 20);
                        float32x4_t _q6 = vld1q_f32(pQ + 24);
                        float32x4_t _q7 = vld1q_f32(pQ + 28);
                        float32x4_t _k01 = bfloat2float(vget_high_u16(_k0));
                        float32x4_t _k11 = bfloat2float(vget_high_u16(_k1));
                        float32x4_t _k21 = bfloat2float(vget_high_u16(_k2));
                        float32x4_t _k31 = bfloat2float(vget_high_u16(_k3));
                        _s00 = vfmaq_laneq_f32(_s00, _q4, _k01, 0);
                        _s10 = vfmaq_laneq_f32(_s10, _q4, _k11, 0);
                        _s20 = vfmaq_laneq_f32(_s20, _q4, _k21, 0);
                        _s30 = vfmaq_laneq_f32(_s30, _q4, _k31, 0);
                        _s01 = vfmaq_laneq_f32(_s01, _q5, _k01, 1);
                        _s11 = vfmaq_laneq_f32(_s11, _q5, _k11, 1);
                        _s21 = vfmaq_laneq_f32(_s21, _q5, _k21, 1);
                        _s31 = vfmaq_laneq_f32(_s31, _q5, _k31, 1);
                        _s00 = vfmaq_laneq_f32(_s00, _q6, _k01, 2);
                        _s10 = vfmaq_laneq_f32(_s10, _q6, _k11, 2);
                        _s20 = vfmaq_laneq_f32(_s20, _q6, _k21, 2);
                        _s30 = vfmaq_laneq_f32(_s30, _q6, _k31, 2);
                        _s01 = vfmaq_laneq_f32(_s01, _q7, _k01, 3);
                        _s11 = vfmaq_laneq_f32(_s11, _q7, _k11, 3);
                        _s21 = vfmaq_laneq_f32(_s21, _q7, _k21, 3);
                        _s31 = vfmaq_laneq_f32(_s31, _q7, _k31, 3);
                        pQ += 32;
                    }
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _q0 = vld1q_f32(pQ);
                        float32x4_t _q1 = vld1q_f32(pQ + 4);
                        float32x4_t _q2 = vld1q_f32(pQ + 8);
                        float32x4_t _q3 = vld1q_f32(pQ + 12);
                        float32x4_t _k0 = bfloat2float(vld1_u16(k0 + d));
                        float32x4_t _k1 = bfloat2float(vld1_u16(k1 + d));
                        float32x4_t _k2 = bfloat2float(vld1_u16(k2 + d));
                        float32x4_t _k3 = bfloat2float(vld1_u16(k3 + d));
                        _s00 = vfmaq_laneq_f32(_s00, _q0, _k0, 0);
                        _s10 = vfmaq_laneq_f32(_s10, _q0, _k1, 0);
                        _s20 = vfmaq_laneq_f32(_s20, _q0, _k2, 0);
                        _s30 = vfmaq_laneq_f32(_s30, _q0, _k3, 0);
                        _s01 = vfmaq_laneq_f32(_s01, _q1, _k0, 1);
                        _s11 = vfmaq_laneq_f32(_s11, _q1, _k1, 1);
                        _s21 = vfmaq_laneq_f32(_s21, _q1, _k2, 1);
                        _s31 = vfmaq_laneq_f32(_s31, _q1, _k3, 1);
                        _s00 = vfmaq_laneq_f32(_s00, _q2, _k0, 2);
                        _s10 = vfmaq_laneq_f32(_s10, _q2, _k1, 2);
                        _s20 = vfmaq_laneq_f32(_s20, _q2, _k2, 2);
                        _s30 = vfmaq_laneq_f32(_s30, _q2, _k3, 2);
                        _s01 = vfmaq_laneq_f32(_s01, _q3, _k0, 3);
                        _s11 = vfmaq_laneq_f32(_s11, _q3, _k1, 3);
                        _s21 = vfmaq_laneq_f32(_s21, _q3, _k2, 3);
                        _s31 = vfmaq_laneq_f32(_s31, _q3, _k3, 3);
                        pQ += 16;
                    }
                    for (; d < head_dim; d++)
                    {
                        float32x4_t _q = vld1q_f32(pQ);
                        _s00 = vfmaq_n_f32(_s00, _q, bfloat16_to_float32(k0[d]));
                        _s10 = vfmaq_n_f32(_s10, _q, bfloat16_to_float32(k1[d]));
                        _s20 = vfmaq_n_f32(_s20, _q, bfloat16_to_float32(k2[d]));
                        _s30 = vfmaq_n_f32(_s30, _q, bfloat16_to_float32(k3[d]));
                        pQ += 4;
                    }

                    _r0 = vaddq_f32(_s00, _s01);
                    _r1 = vaddq_f32(_s10, _s11);
                    _r2 = vaddq_f32(_s20, _s21);
                    _r3 = vaddq_f32(_s30, _s31);
#else
                    _r0 = vdupq_n_f32(0.f);
                    _r1 = vdupq_n_f32(0.f);
                    _r2 = vdupq_n_f32(0.f);
                    _r3 = vdupq_n_f32(0.f);
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _k0 = bfloat2float(vld1_u16(k0 + d));
                        float32x4_t _k1 = bfloat2float(vld1_u16(k1 + d));
                        float32x4_t _k2 = bfloat2float(vld1_u16(k2 + d));
                        float32x4_t _k3 = bfloat2float(vld1_u16(k3 + d));
                        float32x4_t _q0 = vld1q_f32(pQ);
                        _r0 = vmlaq_lane_f32(_r0, _q0, vget_low_f32(_k0), 0);
                        _r1 = vmlaq_lane_f32(_r1, _q0, vget_low_f32(_k1), 0);
                        _r2 = vmlaq_lane_f32(_r2, _q0, vget_low_f32(_k2), 0);
                        _r3 = vmlaq_lane_f32(_r3, _q0, vget_low_f32(_k3), 0);
                        float32x4_t _q1 = vld1q_f32(pQ + 4);
                        _r0 = vmlaq_lane_f32(_r0, _q1, vget_low_f32(_k0), 1);
                        _r1 = vmlaq_lane_f32(_r1, _q1, vget_low_f32(_k1), 1);
                        _r2 = vmlaq_lane_f32(_r2, _q1, vget_low_f32(_k2), 1);
                        _r3 = vmlaq_lane_f32(_r3, _q1, vget_low_f32(_k3), 1);
                        float32x4_t _q2 = vld1q_f32(pQ + 8);
                        _r0 = vmlaq_lane_f32(_r0, _q2, vget_high_f32(_k0), 0);
                        _r1 = vmlaq_lane_f32(_r1, _q2, vget_high_f32(_k1), 0);
                        _r2 = vmlaq_lane_f32(_r2, _q2, vget_high_f32(_k2), 0);
                        _r3 = vmlaq_lane_f32(_r3, _q2, vget_high_f32(_k3), 0);
                        float32x4_t _q3 = vld1q_f32(pQ + 12);
                        _r0 = vmlaq_lane_f32(_r0, _q3, vget_high_f32(_k0), 1);
                        _r1 = vmlaq_lane_f32(_r1, _q3, vget_high_f32(_k1), 1);
                        _r2 = vmlaq_lane_f32(_r2, _q3, vget_high_f32(_k2), 1);
                        _r3 = vmlaq_lane_f32(_r3, _q3, vget_high_f32(_k3), 1);
                        pQ += 16;
                    }
                    for (; d < head_dim; d++)
                    {
                        float32x4_t _q = vld1q_f32(pQ);
                        _r0 = vmlaq_f32(_r0, _q, vdupq_n_f32(bfloat16_to_float32(k0[d])));
                        _r1 = vmlaq_f32(_r1, _q, vdupq_n_f32(bfloat16_to_float32(k1[d])));
                        _r2 = vmlaq_f32(_r2, _q, vdupq_n_f32(bfloat16_to_float32(k2[d])));
                        _r3 = vmlaq_f32(_r3, _q, vdupq_n_f32(bfloat16_to_float32(k3[d])));
                        pQ += 4;
                    }
#endif // __aarch64__
                }

                if (j + 3 >= max_jj)
                {
                    // apply the mask only to valid keys in the last packed panel
                    vst1q_f32(scoreT + j * 4, _r0);
                    vst1q_f32(scoreT + j * 4 + 4, _r1);
                    vst1q_f32(scoreT + j * 4 + 8, _r2);
                    break;
                }

                if (maskptrs[0])
                {
                    const int jn = n + j;
                    if (mask_shared)
                    {
                        float32x4_t _mask = bfloat2float(vld1_u16(maskptrs[0] + jn));
                        _r0 = vaddq_f32(_r0, vdupq_lane_f32(vget_low_f32(_mask), 0));
                        _r1 = vaddq_f32(_r1, vdupq_lane_f32(vget_low_f32(_mask), 1));
                        _r2 = vaddq_f32(_r2, vdupq_lane_f32(vget_high_f32(_mask), 0));
                        _r3 = vaddq_f32(_r3, vdupq_lane_f32(vget_high_f32(_mask), 1));
                    }
                    else
                    {
                        // transpose four mask rows across four keys
                        float32x4_t _m0 = bfloat2float(vld1_u16(maskptrs[0] + jn));
                        float32x4_t _m1 = bfloat2float(vld1_u16(maskptrs[1] + jn));
                        float32x4_t _m2 = bfloat2float(vld1_u16(maskptrs[2] + jn));
                        float32x4_t _m3 = bfloat2float(vld1_u16(maskptrs[3] + jn));
                        transpose4x4_ps(_m0, _m1, _m2, _m3);
                        _r0 = vaddq_f32(_r0, _m0);
                        _r1 = vaddq_f32(_r1, _m1);
                        _r2 = vaddq_f32(_r2, _m2);
                        _r3 = vaddq_f32(_r3, _m3);
                    }
                }

                vst1q_f32(scoreT + j * 4, _r0);
                vst1q_f32(scoreT + j * 4 + 4, _r1);
                vst1q_f32(scoreT + j * 4 + 8, _r2);
                vst1q_f32(scoreT + j * 4 + 12, _r3);
                _block_max = vmaxq_f32(_block_max, vmaxq_f32(vmaxq_f32(_r0, _r1), vmaxq_f32(_r2, _r3)));
            }
            for (; j < max_jj; j++)
            {
                float32x4_t _r;
                if (packed_key)
                {
                    _r = vld1q_f32(scoreT + j * 4);
                }
                else
                {
                    const unsigned short* k0 = kptr + (size_t)j * head_dim;
                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);

                    const float* pQ = qT;
                    int d = 0;
                    for (; d + 1 < head_dim; d += 2)
                    {
#if __aarch64__
                        _s0 = vfmaq_f32(_s0, vld1q_f32(pQ), vdupq_n_f32(bfloat16_to_float32(k0[d])));
                        _s1 = vfmaq_f32(_s1, vld1q_f32(pQ + 4), vdupq_n_f32(bfloat16_to_float32(k0[d + 1])));
#else
                        _s0 = vmlaq_f32(_s0, vld1q_f32(pQ), vdupq_n_f32(bfloat16_to_float32(k0[d])));
                        _s1 = vmlaq_f32(_s1, vld1q_f32(pQ + 4), vdupq_n_f32(bfloat16_to_float32(k0[d + 1])));
#endif
                        pQ += 8;
                    }
                    for (; d < head_dim; d++)
                    {
#if __aarch64__
                        _s0 = vfmaq_f32(_s0, vld1q_f32(pQ), vdupq_n_f32(bfloat16_to_float32(k0[d])));
#else
                        _s0 = vmlaq_f32(_s0, vld1q_f32(pQ), vdupq_n_f32(bfloat16_to_float32(k0[d])));
#endif
                        pQ += 4;
                    }

                    _r = vaddq_f32(_s0, _s1);
                }

                if (maskptrs[0])
                {
                    const int jn = n + j;
                    if (mask_shared)
                    {
                        _r = vaddq_f32(_r, vdupq_n_f32(bfloat16_to_float32(maskptrs[0][jn])));
                    }
                    else
                    {
                        float mask[4] = {bfloat16_to_float32(maskptrs[0][jn]), bfloat16_to_float32(maskptrs[1][jn]), bfloat16_to_float32(maskptrs[2][jn]), bfloat16_to_float32(maskptrs[3][jn])};
                        _r = vaddq_f32(_r, vld1q_f32(mask));
                    }
                }

                vst1q_f32(scoreT + j * 4, _r);
                _block_max = vmaxq_f32(_block_max, _r);
            }
        }

        // online softmax, all four rows at once
        float32x4_t _alpha;
        {
            float32x4_t _m_new = vmaxq_f32(_m, _block_max);

            if (n == 0)
                _alpha = vdupq_n_f32(0.f);
            else
                _alpha = exp_ps(vsubq_f32(_m, _m_new));

            float32x4_t _sum = vdupq_n_f32(0.f);
            int j = 0;
#if __aarch64__
            for (; j + 1 < max_jj; j += 2)
            {
                float32x4_t _p0 = exp_ps(vsubq_f32(vld1q_f32(scoreT + j * 4), _m_new));
                float32x4_t _p1 = exp_ps(vsubq_f32(vld1q_f32(scoreT + j * 4 + 4), _m_new));
                vst1q_f32(scoreT + j * 4, _p0);
                vst1q_f32(scoreT + j * 4 + 4, _p1);
                _sum = vaddq_f32(_sum, _p0);
                _sum = vaddq_f32(_sum, _p1);
            }
#endif // __aarch64__
            for (; j < max_jj; j++)
            {
                float32x4_t _p = exp_ps(vsubq_f32(vld1q_f32(scoreT + j * 4), _m_new));
                vst1q_f32(scoreT + j * 4, _p);
                _sum = vaddq_f32(_sum, _p);
            }

#if __aarch64__
            _l = vfmaq_f32(_sum, _l, _alpha);
#else
            _l = vmlaq_f32(_sum, _l, _alpha);
#endif
            _m = _m_new;
        }

        // pv, outT[d][4]
        {
            const unsigned short* vptr = value_head.row<const unsigned short>(n);

            int d = 0;
#if __aarch64__
            for (; d + 15 < value_dim; d += 16)
            {
                float* pO = outT + d * 4;
                float32x4_t _o0 = vdupq_n_f32(0.f);
                float32x4_t _o1 = vdupq_n_f32(0.f);
                float32x4_t _o2 = vdupq_n_f32(0.f);
                float32x4_t _o3 = vdupq_n_f32(0.f);
                float32x4_t _o4 = vdupq_n_f32(0.f);
                float32x4_t _o5 = vdupq_n_f32(0.f);
                float32x4_t _o6 = vdupq_n_f32(0.f);
                float32x4_t _o7 = vdupq_n_f32(0.f);
                float32x4_t _o8 = vdupq_n_f32(0.f);
                float32x4_t _o9 = vdupq_n_f32(0.f);
                float32x4_t _oa = vdupq_n_f32(0.f);
                float32x4_t _ob = vdupq_n_f32(0.f);
                float32x4_t _oc = vdupq_n_f32(0.f);
                float32x4_t _od = vdupq_n_f32(0.f);
                float32x4_t _oe = vdupq_n_f32(0.f);
                float32x4_t _of = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o0 = vmulq_f32(vld1q_f32(pO), _alpha);
                    _o1 = vmulq_f32(vld1q_f32(pO + 4), _alpha);
                    _o2 = vmulq_f32(vld1q_f32(pO + 8), _alpha);
                    _o3 = vmulq_f32(vld1q_f32(pO + 12), _alpha);
                    _o4 = vmulq_f32(vld1q_f32(pO + 16), _alpha);
                    _o5 = vmulq_f32(vld1q_f32(pO + 20), _alpha);
                    _o6 = vmulq_f32(vld1q_f32(pO + 24), _alpha);
                    _o7 = vmulq_f32(vld1q_f32(pO + 28), _alpha);
                    _o8 = vmulq_f32(vld1q_f32(pO + 32), _alpha);
                    _o9 = vmulq_f32(vld1q_f32(pO + 36), _alpha);
                    _oa = vmulq_f32(vld1q_f32(pO + 40), _alpha);
                    _ob = vmulq_f32(vld1q_f32(pO + 44), _alpha);
                    _oc = vmulq_f32(vld1q_f32(pO + 48), _alpha);
                    _od = vmulq_f32(vld1q_f32(pO + 52), _alpha);
                    _oe = vmulq_f32(vld1q_f32(pO + 56), _alpha);
                    _of = vmulq_f32(vld1q_f32(pO + 60), _alpha);
                }

                const unsigned short* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_f32(scoreT + j * 4);
                    uint16x8_t _v01 = vld1q_u16(pV);
                    uint16x8_t _v23 = vld1q_u16(pV + 8);
                    float32x4_t _v0 = bfloat2float(vget_low_u16(_v01));
                    float32x4_t _v1 = bfloat2float(vget_high_u16(_v01));
                    float32x4_t _v2 = bfloat2float(vget_low_u16(_v23));
                    float32x4_t _v3 = bfloat2float(vget_high_u16(_v23));
                    _o0 = vfmaq_laneq_f32(_o0, _p, _v0, 0);
                    _o1 = vfmaq_laneq_f32(_o1, _p, _v0, 1);
                    _o2 = vfmaq_laneq_f32(_o2, _p, _v0, 2);
                    _o3 = vfmaq_laneq_f32(_o3, _p, _v0, 3);
                    _o4 = vfmaq_laneq_f32(_o4, _p, _v1, 0);
                    _o5 = vfmaq_laneq_f32(_o5, _p, _v1, 1);
                    _o6 = vfmaq_laneq_f32(_o6, _p, _v1, 2);
                    _o7 = vfmaq_laneq_f32(_o7, _p, _v1, 3);
                    _o8 = vfmaq_laneq_f32(_o8, _p, _v2, 0);
                    _o9 = vfmaq_laneq_f32(_o9, _p, _v2, 1);
                    _oa = vfmaq_laneq_f32(_oa, _p, _v2, 2);
                    _ob = vfmaq_laneq_f32(_ob, _p, _v2, 3);
                    _oc = vfmaq_laneq_f32(_oc, _p, _v3, 0);
                    _od = vfmaq_laneq_f32(_od, _p, _v3, 1);
                    _oe = vfmaq_laneq_f32(_oe, _p, _v3, 2);
                    _of = vfmaq_laneq_f32(_of, _p, _v3, 3);
                    pV += value_dim;
                }

                vst1q_f32(pO, _o0);
                vst1q_f32(pO + 4, _o1);
                vst1q_f32(pO + 8, _o2);
                vst1q_f32(pO + 12, _o3);
                vst1q_f32(pO + 16, _o4);
                vst1q_f32(pO + 20, _o5);
                vst1q_f32(pO + 24, _o6);
                vst1q_f32(pO + 28, _o7);
                vst1q_f32(pO + 32, _o8);
                vst1q_f32(pO + 36, _o9);
                vst1q_f32(pO + 40, _oa);
                vst1q_f32(pO + 44, _ob);
                vst1q_f32(pO + 48, _oc);
                vst1q_f32(pO + 52, _od);
                vst1q_f32(pO + 56, _oe);
                vst1q_f32(pO + 60, _of);
            }
#endif // __aarch64__
            for (; d + 3 < value_dim; d += 4)
            {
                float* pO = outT + d * 4;
                float32x4_t _o0 = vdupq_n_f32(0.f);
                float32x4_t _o1 = vdupq_n_f32(0.f);
                float32x4_t _o2 = vdupq_n_f32(0.f);
                float32x4_t _o3 = vdupq_n_f32(0.f);

                if (n != 0)
                {
                    _o0 = vmulq_f32(vld1q_f32(pO), _alpha);
                    _o1 = vmulq_f32(vld1q_f32(pO + 4), _alpha);
                    _o2 = vmulq_f32(vld1q_f32(pO + 8), _alpha);
                    _o3 = vmulq_f32(vld1q_f32(pO + 12), _alpha);
                }

                const unsigned short* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_f32(scoreT + j * 4);
                    float32x4_t _v = bfloat2float(vld1_u16(pV));
#if __aarch64__
                    _o0 = vfmaq_laneq_f32(_o0, _p, _v, 0);
                    _o1 = vfmaq_laneq_f32(_o1, _p, _v, 1);
                    _o2 = vfmaq_laneq_f32(_o2, _p, _v, 2);
                    _o3 = vfmaq_laneq_f32(_o3, _p, _v, 3);
#else
                    _o0 = vmlaq_lane_f32(_o0, _p, vget_low_f32(_v), 0);
                    _o1 = vmlaq_lane_f32(_o1, _p, vget_low_f32(_v), 1);
                    _o2 = vmlaq_lane_f32(_o2, _p, vget_high_f32(_v), 0);
                    _o3 = vmlaq_lane_f32(_o3, _p, vget_high_f32(_v), 1);
#endif
                    pV += value_dim;
                }

                vst1q_f32(pO, _o0);
                vst1q_f32(pO + 4, _o1);
                vst1q_f32(pO + 8, _o2);
                vst1q_f32(pO + 12, _o3);
            }
            for (; d < value_dim; d++)
            {
                float* pO = outT + d * 4;
                float32x4_t _o = n == 0 ? vdupq_n_f32(0.f) : vmulq_f32(vld1q_f32(pO), _alpha);

                const unsigned short* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
#if __aarch64__
                    _o = vfmaq_f32(_o, vld1q_f32(scoreT + j * 4), vdupq_n_f32(bfloat16_to_float32(*pV)));
#else
                    _o = vmlaq_f32(_o, vld1q_f32(scoreT + j * 4), vdupq_n_f32(bfloat16_to_float32(*pV)));
#endif
                    pV += value_dim;
                }

                vst1q_f32(pO, _o);
            }
        }
    }

    // outT[d][4] / l -> out[4][value_dim]
    float32x4_t _inv_l = div_ps(vdupq_n_f32(1.f), _l);

    int d = 0;
    for (; d + 3 < value_dim; d += 4)
    {
        float32x4_t _r0 = vmulq_f32(vld1q_f32(outT + d * 4), _inv_l);
        float32x4_t _r1 = vmulq_f32(vld1q_f32(outT + d * 4 + 4), _inv_l);
        float32x4_t _r2 = vmulq_f32(vld1q_f32(outT + d * 4 + 8), _inv_l);
        float32x4_t _r3 = vmulq_f32(vld1q_f32(outT + d * 4 + 12), _inv_l);
        transpose4x4_ps(_r0, _r1, _r2, _r3);
        vst1q_f32(outptrs[0] + d, _r0);
        vst1q_f32(outptrs[1] + d, _r1);
        vst1q_f32(outptrs[2] + d, _r2);
        if (max_ii == 4)
            vst1q_f32(outptrs[3] + d, _r3);
    }
    for (; d < value_dim; d++)
    {
        float tmp[4];
        vst1q_f32(tmp, vmulq_f32(vld1q_f32(outT + d * 4), _inv_l));
        for (int h = 0; h < max_ii; h++)
        {
            outptrs[h][d] = tmp[h];
        }
    }
}
#endif // __ARM_NEON

static inline void sdpa_attention_tile_bf16s(const Mat& query, const Mat& key_head, const Mat& value_head, const Mat& attn_mask_blob, Mat& top_blob, float scale, bool packed_key, int q0, int i, int max_ii, int TILE_N, float* qbuf)
{
    const int head_dim = query.w;
    const int TILE_M = max_ii <= 2 ? max_ii : 4;
    float* score = qbuf + TILE_M * head_dim;
    float* out = score + TILE_M * TILE_N;

    // prefill shares kv across tokens, decode shares kv across query heads
    const unsigned short* qptrs[4];
    const unsigned short* maskptrs[4];
    float* outptrs[4];
    for (int ii = 0; ii < max_ii; ii++)
    {
        const int q = q0 + (i + ii) / query.h;
        const int y = (i + ii) % query.h;
        qptrs[ii] = query.channel(q).row<const unsigned short>(y);
        outptrs[ii] = top_blob.channel(q).row(y);

        maskptrs[ii] = 0;
        if (!attn_mask_blob.empty())
        {
            const int mask_q = attn_mask_blob.c == 1 ? 0 : q;
            const int mask_y = attn_mask_blob.h == 1 ? 0 : y;
            maskptrs[ii] = attn_mask_blob.channel(mask_q).row<const unsigned short>(mask_y);
        }
    }

    if (max_ii <= 2)
    {
        for (int ii = 0; ii < max_ii; ii++)
        {
            const unsigned short* ptr = qptrs[ii];
            float* pQ = qbuf + ii * head_dim;
            int d = 0;
#if __ARM_NEON
            for (; d + 7 < head_dim; d += 8)
            {
                uint16x8_t _p = vld1q_u16(ptr + d);
                float32x4_t _q0 = vmulq_n_f32(bfloat2float(vget_low_u16(_p)), scale);
                float32x4_t _q1 = vmulq_n_f32(bfloat2float(vget_high_u16(_p)), scale);
                vst1q_f32(pQ + d, _q0);
                vst1q_f32(pQ + d + 4, _q1);
            }
            for (; d + 3 < head_dim; d += 4)
            {
                float32x4_t _q = bfloat2float(vld1_u16(ptr + d));
                _q = vmulq_n_f32(_q, scale);
                vst1q_f32(pQ + d, _q);
            }
#endif // __ARM_NEON
            for (; d < head_dim; d++)
                pQ[d] = bfloat16_to_float32(ptr[d]) * scale;
        }

#if __ARM_NEON
        if (max_ii == 2)
            sdpa_attention_tile_2_bf16s(qbuf, key_head, value_head, maskptrs, outptrs, TILE_N, score, out, packed_key);
        else
#endif // __ARM_NEON
            sdpa_attention_tile_1_bf16s(qbuf, key_head, value_head, maskptrs[0], outptrs[0], TILE_N, score, out, packed_key);
        return;
    }

#if __ARM_NEON
    for (int ii = max_ii; ii < 4; ii++)
    {
        qptrs[ii] = qptrs[0];
        maskptrs[ii] = maskptrs[0];
    }

    int d = 0;
#if __aarch64__
    for (; d + 7 < head_dim; d += 8)
    {
        uint16x8_t _p0 = vld1q_u16(qptrs[0] + d);
        uint16x8_t _p1 = vld1q_u16(qptrs[1] + d);
        uint16x8_t _p2 = vld1q_u16(qptrs[2] + d);
        uint16x8_t _p3 = vld1q_u16(qptrs[3] + d);
        float32x4_t _q0 = vmulq_n_f32(bfloat2float(vget_low_u16(_p0)), scale);
        float32x4_t _q1 = vmulq_n_f32(bfloat2float(vget_low_u16(_p1)), scale);
        float32x4_t _q2 = vmulq_n_f32(bfloat2float(vget_low_u16(_p2)), scale);
        float32x4_t _q3 = vmulq_n_f32(bfloat2float(vget_low_u16(_p3)), scale);
        float32x4_t _q4 = vmulq_n_f32(bfloat2float(vget_high_u16(_p0)), scale);
        float32x4_t _q5 = vmulq_n_f32(bfloat2float(vget_high_u16(_p1)), scale);
        float32x4_t _q6 = vmulq_n_f32(bfloat2float(vget_high_u16(_p2)), scale);
        float32x4_t _q7 = vmulq_n_f32(bfloat2float(vget_high_u16(_p3)), scale);
        transpose4x4_ps(_q0, _q1, _q2, _q3);
        transpose4x4_ps(_q4, _q5, _q6, _q7);
        vst1q_f32(qbuf + d * 4, _q0);
        vst1q_f32(qbuf + d * 4 + 4, _q1);
        vst1q_f32(qbuf + d * 4 + 8, _q2);
        vst1q_f32(qbuf + d * 4 + 12, _q3);
        vst1q_f32(qbuf + d * 4 + 16, _q4);
        vst1q_f32(qbuf + d * 4 + 20, _q5);
        vst1q_f32(qbuf + d * 4 + 24, _q6);
        vst1q_f32(qbuf + d * 4 + 28, _q7);
    }
#endif // __aarch64__
    for (; d + 3 < head_dim; d += 4)
    {
        float32x4_t _q0 = vmulq_n_f32(bfloat2float(vld1_u16(qptrs[0] + d)), scale);
        float32x4_t _q1 = vmulq_n_f32(bfloat2float(vld1_u16(qptrs[1] + d)), scale);
        float32x4_t _q2 = vmulq_n_f32(bfloat2float(vld1_u16(qptrs[2] + d)), scale);
        float32x4_t _q3 = vmulq_n_f32(bfloat2float(vld1_u16(qptrs[3] + d)), scale);
        transpose4x4_ps(_q0, _q1, _q2, _q3);
        vst1q_f32(qbuf + d * 4, _q0);
        vst1q_f32(qbuf + d * 4 + 4, _q1);
        vst1q_f32(qbuf + d * 4 + 8, _q2);
        vst1q_f32(qbuf + d * 4 + 12, _q3);
    }
    for (; d < head_dim; d++)
    {
        for (int ii = 0; ii < 4; ii++)
            qbuf[d * 4 + ii] = bfloat16_to_float32(qptrs[ii][d]) * scale;
    }

    sdpa_attention_tile_4_bf16s(qbuf, key_head, value_head, maskptrs, outptrs, TILE_N, score, out, packed_key, max_ii);
#endif // __ARM_NEON
}
