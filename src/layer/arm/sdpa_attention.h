// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// process up to four query rows sharing one kv head
// keep the running maximum, sum and output in fp32 across key tiles

static inline float sdpa_cvt(float v)
{
    return v;
}

static inline void sdpa_store1(float* p, float v)
{
    *p = v;
}

#if __ARM_NEON
static inline float32x4_t sdpa_load4(const float* p)
{
    return vld1q_f32(p);
}

static inline float32x4_t sdpa_load4_dup(const float* p)
{
    return vld1q_dup_f32(p);
}

static inline void sdpa_store4(float* p, float32x4_t _v)
{
    vst1q_f32(p, _v);
}

static inline float32x4_t sdpa_fmaq(float32x4_t _c, float32x4_t _a, float32x4_t _b)
{
#if __aarch64__
    return vfmaq_f32(_c, _a, _b);
#else
    return vmlaq_f32(_c, _a, _b);
#endif
}

// [sum(_a0), sum(_a1), sum(_a2), sum(_a3)]
static inline float32x4_t sdpa_hadd4(float32x4_t _a0, float32x4_t _a1, float32x4_t _a2, float32x4_t _a3)
{
#if __aarch64__
    return vpaddq_f32(vpaddq_f32(_a0, _a1), vpaddq_f32(_a2, _a3));
#else
    transpose4x4_ps(_a0, _a1, _a2, _a3);
    return vaddq_f32(vaddq_f32(_a0, _a1), vaddq_f32(_a2, _a3));
#endif
}

static inline float sdpa_reduce_max(float32x4_t _v)
{
#if __aarch64__
    return vmaxvq_f32(_v);
#else
    float32x2_t _m = vmax_f32(vget_low_f32(_v), vget_high_f32(_v));
    _m = vpmax_f32(_m, _m);
    return vget_lane_f32(_m, 0);
#endif
}

static inline float sdpa_reduce_add(float32x4_t _v)
{
#if __aarch64__
    return vaddvq_f32(_v);
#else
    float32x2_t _s = vadd_f32(vget_low_f32(_v), vget_high_f32(_v));
    _s = vpadd_f32(_s, _s);
    return vget_lane_f32(_s, 0);
#endif
}
#endif // __ARM_NEON

static int sdpa_get_optimal_tile_n(int value_dim, int key_seqlen, int elemsize)
{
    // keep one block of values in l1 across the pv loops
    const int value_block_size = 32 * 1024;
    int TILE_N = value_block_size / (value_dim * elemsize);
    TILE_N = std::max(8, std::min(TILE_N, 512)) / 8 * 8;

    if (key_seqlen > 0)
    {
        // spread keys evenly over the blocks
        const int num_blocks = (key_seqlen + TILE_N - 1) / TILE_N;
        TILE_N = (key_seqlen + num_blocks - 1) / num_blocks;
        TILE_N = (TILE_N + 7) / 8 * 8;
    }

    return TILE_N;
}

template<typename T>
static const T* sdpa_get_mask_ptr(const Mat& attn_mask_blob, int q, int i, int key_seqlen)
{
    if (attn_mask_blob.empty())
        return 0;

    // a uniform offset across keys cancels in softmax
    if (attn_mask_blob.w == 1 || (attn_mask_blob.dims == 1 && attn_mask_blob.w != key_seqlen))
        return 0;

    if (attn_mask_blob.h == 1)
        i = 0;

    if (attn_mask_blob.c > 1)
        return attn_mask_blob.channel(q).row<const T>(i);

    return attn_mask_blob.row<const T>(i);
}

static inline float sdpa_online_softmax(float* score, int n, int max_jj, float block_max, float& m, float& l)
{
    const float m_new = std::max(m, block_max);
    float alpha = 1.f;
    if (n == 0)
        alpha = 0.f;
    else if (block_max > m)
        alpha = expf(m - block_max);

    float sum = 0.f;
    int j = 0;
#if __ARM_NEON
    float32x4_t _m_new = vdupq_n_f32(m_new);
    float32x4_t _sum = vdupq_n_f32(0.f);
    for (; j + 3 < max_jj; j += 4)
    {
        float32x4_t _p = exp_ps(vsubq_f32(vld1q_f32(score + j), _m_new));
        vst1q_f32(score + j, _p);
        _sum = vaddq_f32(_sum, _p);
    }
    sum = sdpa_reduce_add(_sum);
#endif // __ARM_NEON
    for (; j < max_jj; j++)
    {
        score[j] = expf(score[j] - m_new);
        sum += score[j];
    }

    l = l * alpha + sum;
    m = m_new;

    return alpha;
}

template<typename TO>
static inline void sdpa_normalize_output(const float* out, TO* outptr, int value_dim, float l)
{
    const float inv_l = 1.f / l;

    int d = 0;
#if __ARM_NEON
    float32x4_t _inv_l = vdupq_n_f32(inv_l);
    for (; d + 3 < value_dim; d += 4)
    {
        sdpa_store4(outptr + d, vmulq_f32(vld1q_f32(out + d), _inv_l));
    }
#endif // __ARM_NEON
    for (; d < value_dim; d++)
    {
        sdpa_store1(outptr + d, out[d] * inv_l);
    }
}

// one query row
// qptr[head_dim] is already multiplied by scale
// workspace: score[TILE_N] out[value_dim]
template<typename T, typename TO>
static void sdpa_attention_tile_1(const float* qptr, const Mat& key_head, const Mat& value_head, const T* maskptr, TO* outptr, int TILE_N, float* score, float* out, bool packed_key)
{
    const int head_dim = key_head.w;
    const int value_dim = value_head.w;
    const int key_seqlen = key_head.h;

    float m = -FLT_MAX;
    float l = 0.f;
    memset(out, 0, value_dim * sizeof(float));

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk
        float block_max = -FLT_MAX;
        {
            const T* kptr = key_head.row<const T>(n);
            const T* mptr = maskptr ? maskptr + n : 0;

            int j = 0;
#if __ARM_NEON
            float32x4_t _max = vdupq_n_f32(-FLT_MAX);
            if (packed_key)
            {
                for (; j < max_jj; j += 4)
                {
                    const T* pK = kptr + (size_t)j * head_dim;
                    const float* pQ = qptr;
                    float32x4_t _s0 = vdupq_n_f32(0.f);
                    float32x4_t _s1 = vdupq_n_f32(0.f);
                    float32x4_t _s2 = vdupq_n_f32(0.f);
                    float32x4_t _s3 = vdupq_n_f32(0.f);
                    int d = 0;
                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _q = vld1q_f32(pQ);
#if __aarch64__
                        _s0 = vfmaq_laneq_f32(_s0, sdpa_load4(pK), _q, 0);
                        _s1 = vfmaq_laneq_f32(_s1, sdpa_load4(pK + 4), _q, 1);
                        _s2 = vfmaq_laneq_f32(_s2, sdpa_load4(pK + 8), _q, 2);
                        _s3 = vfmaq_laneq_f32(_s3, sdpa_load4(pK + 12), _q, 3);
#else
                        _s0 = vmlaq_lane_f32(_s0, sdpa_load4(pK), vget_low_f32(_q), 0);
                        _s1 = vmlaq_lane_f32(_s1, sdpa_load4(pK + 4), vget_low_f32(_q), 1);
                        _s2 = vmlaq_lane_f32(_s2, sdpa_load4(pK + 8), vget_high_f32(_q), 0);
                        _s3 = vmlaq_lane_f32(_s3, sdpa_load4(pK + 12), vget_high_f32(_q), 1);
#endif
                        pQ += 4;
                        pK += 16;
                    }
                    for (; d < head_dim; d++)
                    {
                        _s0 = sdpa_fmaq(_s0, sdpa_load4(pK), vld1q_dup_f32(pQ));
                        pQ++;
                        pK += 4;
                    }
                    float32x4_t _r = vaddq_f32(vaddq_f32(_s0, _s1), vaddq_f32(_s2, _s3));
                    if (j + 3 < max_jj)
                    {
                        if (mptr)
                            _r = vaddq_f32(_r, sdpa_load4(mptr + j));
                        vst1q_f32(score + j, _r);
                        _max = vmaxq_f32(_max, _r);
                    }
                    else
                    {
                        vst1q_f32(score + j, _r);
                        for (int jj = j; jj < max_jj; jj++)
                        {
                            if (mptr)
                                score[jj] += sdpa_cvt(mptr[jj]);
                            _max = vmaxq_f32(_max, vdupq_n_f32(score[jj]));
                        }
                    }
                }
            }
#if __aarch64__
            for (; j + 7 < max_jj; j += 8)
            {
                const T* k0 = kptr + (size_t)j * head_dim;
                const T* k1 = k0 + head_dim;
                const T* k2 = k1 + head_dim;
                const T* k3 = k2 + head_dim;
                const T* k4 = k3 + head_dim;
                const T* k5 = k4 + head_dim;
                const T* k6 = k5 + head_dim;
                const T* k7 = k6 + head_dim;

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
                    _s0 = vfmaq_f32(_s0, _q, sdpa_load4(k0 + d));
                    _s1 = vfmaq_f32(_s1, _q, sdpa_load4(k1 + d));
                    _s2 = vfmaq_f32(_s2, _q, sdpa_load4(k2 + d));
                    _s3 = vfmaq_f32(_s3, _q, sdpa_load4(k3 + d));
                    _s4 = vfmaq_f32(_s4, _q, sdpa_load4(k4 + d));
                    _s5 = vfmaq_f32(_s5, _q, sdpa_load4(k5 + d));
                    _s6 = vfmaq_f32(_s6, _q, sdpa_load4(k6 + d));
                    _s7 = vfmaq_f32(_s7, _q, sdpa_load4(k7 + d));
                }

                float32x4_t _r0 = sdpa_hadd4(_s0, _s1, _s2, _s3);
                float32x4_t _r1 = sdpa_hadd4(_s4, _s5, _s6, _s7);

                if (d < head_dim)
                {
                    float tail[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    for (; d < head_dim; d++)
                    {
                        const float q = qptr[d];
                        tail[0] += q * sdpa_cvt(k0[d]);
                        tail[1] += q * sdpa_cvt(k1[d]);
                        tail[2] += q * sdpa_cvt(k2[d]);
                        tail[3] += q * sdpa_cvt(k3[d]);
                        tail[4] += q * sdpa_cvt(k4[d]);
                        tail[5] += q * sdpa_cvt(k5[d]);
                        tail[6] += q * sdpa_cvt(k6[d]);
                        tail[7] += q * sdpa_cvt(k7[d]);
                    }
                    _r0 = vaddq_f32(_r0, vld1q_f32(tail));
                    _r1 = vaddq_f32(_r1, vld1q_f32(tail + 4));
                }

                if (mptr)
                {
                    _r0 = vaddq_f32(_r0, sdpa_load4(mptr + j));
                    _r1 = vaddq_f32(_r1, sdpa_load4(mptr + j + 4));
                }

                vst1q_f32(score + j, _r0);
                vst1q_f32(score + j + 4, _r1);
                _max = vmaxq_f32(_max, vmaxq_f32(_r0, _r1));
            }
#endif // __aarch64__
            for (; j + 3 < max_jj; j += 4)
            {
                const T* k0 = kptr + (size_t)j * head_dim;
                const T* k1 = k0 + head_dim;
                const T* k2 = k1 + head_dim;
                const T* k3 = k2 + head_dim;

                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);
                float32x4_t _s2 = vdupq_n_f32(0.f);
                float32x4_t _s3 = vdupq_n_f32(0.f);

                int d = 0;
                for (; d + 3 < head_dim; d += 4)
                {
                    float32x4_t _q = vld1q_f32(qptr + d);
                    _s0 = sdpa_fmaq(_s0, _q, sdpa_load4(k0 + d));
                    _s1 = sdpa_fmaq(_s1, _q, sdpa_load4(k1 + d));
                    _s2 = sdpa_fmaq(_s2, _q, sdpa_load4(k2 + d));
                    _s3 = sdpa_fmaq(_s3, _q, sdpa_load4(k3 + d));
                }

                float32x4_t _r = sdpa_hadd4(_s0, _s1, _s2, _s3);

                if (d < head_dim)
                {
                    float tail[4] = {0.f, 0.f, 0.f, 0.f};
                    for (; d < head_dim; d++)
                    {
                        const float q = qptr[d];
                        tail[0] += q * sdpa_cvt(k0[d]);
                        tail[1] += q * sdpa_cvt(k1[d]);
                        tail[2] += q * sdpa_cvt(k2[d]);
                        tail[3] += q * sdpa_cvt(k3[d]);
                    }
                    _r = vaddq_f32(_r, vld1q_f32(tail));
                }

                if (mptr)
                    _r = vaddq_f32(_r, sdpa_load4(mptr + j));

                vst1q_f32(score + j, _r);
                _max = vmaxq_f32(_max, _r);
            }
            block_max = sdpa_reduce_max(_max);
#else
            (void)packed_key;
#endif // __ARM_NEON
            for (; j < max_jj; j++)
            {
                const T* k0 = kptr + (size_t)j * head_dim;

                float sum = 0.f;
                int d = 0;
#if __ARM_NEON
                float32x4_t _s = vdupq_n_f32(0.f);
                for (; d + 3 < head_dim; d += 4)
                {
                    _s = sdpa_fmaq(_s, vld1q_f32(qptr + d), sdpa_load4(k0 + d));
                }
                sum = sdpa_reduce_add(_s);
#endif // __ARM_NEON
                for (; d < head_dim; d++)
                {
                    sum += qptr[d] * sdpa_cvt(k0[d]);
                }

                if (mptr)
                    sum += sdpa_cvt(mptr[j]);

                score[j] = sum;
                block_max = std::max(block_max, sum);
            }
        }

        // online softmax
        const float alpha = sdpa_online_softmax(score, n, max_jj, block_max, m, l);

        // pv
        {
            const T* vptr = value_head.row<const T>(n);

            int d = 0;
#if __ARM_NEON
            float32x4_t _alpha = vdupq_n_f32(alpha);
#if __aarch64__
            for (; d + 63 < value_dim; d += 64)
            {
                float32x4_t _o0 = vmulq_f32(vld1q_f32(out + d), _alpha);
                float32x4_t _o1 = vmulq_f32(vld1q_f32(out + d + 4), _alpha);
                float32x4_t _o2 = vmulq_f32(vld1q_f32(out + d + 8), _alpha);
                float32x4_t _o3 = vmulq_f32(vld1q_f32(out + d + 12), _alpha);
                float32x4_t _o4 = vmulq_f32(vld1q_f32(out + d + 16), _alpha);
                float32x4_t _o5 = vmulq_f32(vld1q_f32(out + d + 20), _alpha);
                float32x4_t _o6 = vmulq_f32(vld1q_f32(out + d + 24), _alpha);
                float32x4_t _o7 = vmulq_f32(vld1q_f32(out + d + 28), _alpha);
                float32x4_t _o8 = vmulq_f32(vld1q_f32(out + d + 32), _alpha);
                float32x4_t _o9 = vmulq_f32(vld1q_f32(out + d + 36), _alpha);
                float32x4_t _oa = vmulq_f32(vld1q_f32(out + d + 40), _alpha);
                float32x4_t _ob = vmulq_f32(vld1q_f32(out + d + 44), _alpha);
                float32x4_t _oc = vmulq_f32(vld1q_f32(out + d + 48), _alpha);
                float32x4_t _od = vmulq_f32(vld1q_f32(out + d + 52), _alpha);
                float32x4_t _oe = vmulq_f32(vld1q_f32(out + d + 56), _alpha);
                float32x4_t _of = vmulq_f32(vld1q_f32(out + d + 60), _alpha);

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_dup_f32(score + j);
                    _o0 = vfmaq_f32(_o0, sdpa_load4(pV), _p);
                    _o1 = vfmaq_f32(_o1, sdpa_load4(pV + 4), _p);
                    _o2 = vfmaq_f32(_o2, sdpa_load4(pV + 8), _p);
                    _o3 = vfmaq_f32(_o3, sdpa_load4(pV + 12), _p);
                    _o4 = vfmaq_f32(_o4, sdpa_load4(pV + 16), _p);
                    _o5 = vfmaq_f32(_o5, sdpa_load4(pV + 20), _p);
                    _o6 = vfmaq_f32(_o6, sdpa_load4(pV + 24), _p);
                    _o7 = vfmaq_f32(_o7, sdpa_load4(pV + 28), _p);
                    _o8 = vfmaq_f32(_o8, sdpa_load4(pV + 32), _p);
                    _o9 = vfmaq_f32(_o9, sdpa_load4(pV + 36), _p);
                    _oa = vfmaq_f32(_oa, sdpa_load4(pV + 40), _p);
                    _ob = vfmaq_f32(_ob, sdpa_load4(pV + 44), _p);
                    _oc = vfmaq_f32(_oc, sdpa_load4(pV + 48), _p);
                    _od = vfmaq_f32(_od, sdpa_load4(pV + 52), _p);
                    _oe = vfmaq_f32(_oe, sdpa_load4(pV + 56), _p);
                    _of = vfmaq_f32(_of, sdpa_load4(pV + 60), _p);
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
                float32x4_t _o0 = vmulq_f32(vld1q_f32(out + d), _alpha);
                float32x4_t _o1 = vmulq_f32(vld1q_f32(out + d + 4), _alpha);
                float32x4_t _o2 = vmulq_f32(vld1q_f32(out + d + 8), _alpha);
                float32x4_t _o3 = vmulq_f32(vld1q_f32(out + d + 12), _alpha);

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_dup_f32(score + j);
                    _o0 = sdpa_fmaq(_o0, sdpa_load4(pV), _p);
                    _o1 = sdpa_fmaq(_o1, sdpa_load4(pV + 4), _p);
                    _o2 = sdpa_fmaq(_o2, sdpa_load4(pV + 8), _p);
                    _o3 = sdpa_fmaq(_o3, sdpa_load4(pV + 12), _p);
                    pV += value_dim;
                }

                vst1q_f32(out + d, _o0);
                vst1q_f32(out + d + 4, _o1);
                vst1q_f32(out + d + 8, _o2);
                vst1q_f32(out + d + 12, _o3);
            }
            for (; d + 3 < value_dim; d += 4)
            {
                float32x4_t _o = vmulq_f32(vld1q_f32(out + d), _alpha);

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    _o = sdpa_fmaq(_o, sdpa_load4(pV), vld1q_dup_f32(score + j));
                    pV += value_dim;
                }

                vst1q_f32(out + d, _o);
            }
#endif // __ARM_NEON
            for (; d < value_dim; d++)
            {
                float o = out[d] * alpha;

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    o += score[j] * sdpa_cvt(*pV);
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
template<typename T, typename TO>
static void sdpa_attention_tile_2(const float* qptr, const Mat& key_head, const Mat& value_head, const T* const* maskptrs, TO* const* outptrs, int TILE_N, float* score, float* out, bool packed_key)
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
    memset(out, 0, value_dim * 2 * sizeof(float));

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk
        const T* kptr = key_head.row<const T>(n);
        float32x4_t _max0 = vdupq_n_f32(-FLT_MAX);
        float32x4_t _max1 = vdupq_n_f32(-FLT_MAX);
        const int nn_j = packed_key ? (max_jj + 3) / 4 : max_jj / 4;
        int j = 0;
        for (; j < nn_j * 4; j += 4)
        {
            const T* pK = kptr + (size_t)j * head_dim;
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
                    float32x4_t _k0 = sdpa_load4(pK);
                    float32x4_t _k1 = sdpa_load4(pK + 4);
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
                    float32x4_t _k = sdpa_load4(pK);
                    _s00 = sdpa_fmaq(_s00, _k, vld1q_dup_f32(q0 + d));
                    _s10 = sdpa_fmaq(_s10, _k, vld1q_dup_f32(q1 + d));
                }
                _r0 = vaddq_f32(_s00, _s01);
                _r1 = vaddq_f32(_s10, _s11);
            }
            else
            {
                const T* k0 = pK;
                const T* k1 = k0 + head_dim;
                const T* k2 = k1 + head_dim;
                const T* k3 = k2 + head_dim;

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
                for (; d + 3 < head_dim; d += 4)
                {
                    float32x4_t _q0 = vld1q_f32(q0 + d);
                    float32x4_t _q1 = vld1q_f32(q1 + d);
                    float32x4_t _k0 = sdpa_load4(k0 + d);
                    float32x4_t _k1 = sdpa_load4(k1 + d);
                    float32x4_t _k2 = sdpa_load4(k2 + d);
                    float32x4_t _k3 = sdpa_load4(k3 + d);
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
                    float32x4_t _k0 = sdpa_load4(k0 + d);
                    float32x4_t _k1 = sdpa_load4(k1 + d);
                    float32x4_t _k2 = sdpa_load4(k2 + d);
                    float32x4_t _k3 = sdpa_load4(k3 + d);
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
                    float tail[4] = {sdpa_cvt(k0[d]), sdpa_cvt(k1[d]), sdpa_cvt(k2[d]), sdpa_cvt(k3[d])};
                    float32x4_t _k = vld1q_f32(tail);
                    _r0 = sdpa_fmaq(_r0, _k, vld1q_dup_f32(q0 + d));
                    _r1 = sdpa_fmaq(_r1, _k, vld1q_dup_f32(q1 + d));
                }
            }

            if (j + 3 < max_jj)
            {
                if (maskptrs[0])
                {
                    _r0 = vaddq_f32(_r0, sdpa_load4(maskptrs[0] + n + j));
                    _r1 = vaddq_f32(_r1, sdpa_load4(maskptrs[1] + n + j));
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
                        score0[jj] += sdpa_cvt(maskptrs[0][n + jj]);
                        score1[jj] += sdpa_cvt(maskptrs[1][n + jj]);
                    }
                    _max0 = vmaxq_f32(_max0, vdupq_n_f32(score0[jj]));
                    _max1 = vmaxq_f32(_max1, vdupq_n_f32(score1[jj]));
                }
            }
        }

        float block_max0 = sdpa_reduce_max(_max0);
        float block_max1 = sdpa_reduce_max(_max1);
        for (; j < max_jj; j++)
        {
            const T* pK = kptr + (size_t)j * head_dim;
            float32x4_t _s0 = vdupq_n_f32(0.f);
            float32x4_t _s1 = vdupq_n_f32(0.f);
            int d = 0;
            for (; d + 3 < head_dim; d += 4)
            {
                float32x4_t _k = sdpa_load4(pK);
                _s0 = sdpa_fmaq(_s0, vld1q_f32(q0 + d), _k);
                _s1 = sdpa_fmaq(_s1, vld1q_f32(q1 + d), _k);
                pK += 4;
            }
            float sum0 = sdpa_reduce_add(_s0);
            float sum1 = sdpa_reduce_add(_s1);
            for (; d < head_dim; d++)
            {
                const float k = sdpa_cvt(*pK);
                sum0 += q0[d] * k;
                sum1 += q1[d] * k;
                pK++;
            }
            if (maskptrs[0])
            {
                sum0 += sdpa_cvt(maskptrs[0][n + j]);
                sum1 += sdpa_cvt(maskptrs[1][n + j]);
            }

            score0[j] = sum0;
            score1[j] = sum1;
            block_max0 = std::max(block_max0, sum0);
            block_max1 = std::max(block_max1, sum1);
        }

        // online softmax
        const float alpha0 = sdpa_online_softmax(score0, n, max_jj, block_max0, m0, l0);
        const float alpha1 = sdpa_online_softmax(score1, n, max_jj, block_max1, m1, l1);

        // pv
        const T* vptr = value_head.row<const T>(n);
        int d = 0;
#if __aarch64__
        for (; d + 15 < value_dim; d += 16)
        {
            float32x4_t _o00 = vmulq_n_f32(vld1q_f32(out0 + d), alpha0);
            float32x4_t _o01 = vmulq_n_f32(vld1q_f32(out0 + d + 4), alpha0);
            float32x4_t _o02 = vmulq_n_f32(vld1q_f32(out0 + d + 8), alpha0);
            float32x4_t _o03 = vmulq_n_f32(vld1q_f32(out0 + d + 12), alpha0);
            float32x4_t _o10 = vmulq_n_f32(vld1q_f32(out1 + d), alpha1);
            float32x4_t _o11 = vmulq_n_f32(vld1q_f32(out1 + d + 4), alpha1);
            float32x4_t _o12 = vmulq_n_f32(vld1q_f32(out1 + d + 8), alpha1);
            float32x4_t _o13 = vmulq_n_f32(vld1q_f32(out1 + d + 12), alpha1);

            const T* pV = vptr + d;
            for (int jj = 0; jj < max_jj; jj++)
            {
                float32x4_t _p0 = vld1q_dup_f32(score0 + jj);
                float32x4_t _p1 = vld1q_dup_f32(score1 + jj);
                float32x4_t _v0 = sdpa_load4(pV);
                float32x4_t _v1 = sdpa_load4(pV + 4);
                float32x4_t _v2 = sdpa_load4(pV + 8);
                float32x4_t _v3 = sdpa_load4(pV + 12);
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
            float32x4_t _o00 = vmulq_n_f32(vld1q_f32(out0 + d), alpha0);
            float32x4_t _o01 = vmulq_n_f32(vld1q_f32(out0 + d + 4), alpha0);
            float32x4_t _o10 = vmulq_n_f32(vld1q_f32(out1 + d), alpha1);
            float32x4_t _o11 = vmulq_n_f32(vld1q_f32(out1 + d + 4), alpha1);

            const T* pV = vptr + d;
            for (int jj = 0; jj < max_jj; jj++)
            {
                float32x4_t _p0 = vld1q_dup_f32(score0 + jj);
                float32x4_t _p1 = vld1q_dup_f32(score1 + jj);
                float32x4_t _v0 = sdpa_load4(pV);
                float32x4_t _v1 = sdpa_load4(pV + 4);
                _o00 = sdpa_fmaq(_o00, _v0, _p0);
                _o10 = sdpa_fmaq(_o10, _v0, _p1);
                _o01 = sdpa_fmaq(_o01, _v1, _p0);
                _o11 = sdpa_fmaq(_o11, _v1, _p1);
                pV += value_dim;
            }

            vst1q_f32(out0 + d, _o00);
            vst1q_f32(out0 + d + 4, _o01);
            vst1q_f32(out1 + d, _o10);
            vst1q_f32(out1 + d + 4, _o11);
        }
        for (; d + 3 < value_dim; d += 4)
        {
            float32x4_t _o0 = vmulq_n_f32(vld1q_f32(out0 + d), alpha0);
            float32x4_t _o1 = vmulq_n_f32(vld1q_f32(out1 + d), alpha1);

            const T* pV = vptr + d;
            for (int jj = 0; jj < max_jj; jj++)
            {
                float32x4_t _v = sdpa_load4(pV);
                _o0 = sdpa_fmaq(_o0, _v, vld1q_dup_f32(score0 + jj));
                _o1 = sdpa_fmaq(_o1, _v, vld1q_dup_f32(score1 + jj));
                pV += value_dim;
            }

            vst1q_f32(out0 + d, _o0);
            vst1q_f32(out1 + d, _o1);
        }
        for (; d < value_dim; d++)
        {
            float o0 = out0[d] * alpha0;
            float o1 = out1[d] * alpha1;
            const T* pV = vptr + d;
            for (int jj = 0; jj < max_jj; jj++)
            {
                const float v = sdpa_cvt(*pV);
                o0 += score0[jj] * v;
                o1 += score1[jj] * v;
                pV += value_dim;
            }
            out0[d] = o0;
            out1[d] = o1;
        }
    }

    sdpa_normalize_output(out0, outptrs[0], value_dim, l0);
    sdpa_normalize_output(out1, outptrs[1], value_dim, l1);
}

// four query rows sharing one kv head
// qT[head_dim][4] is already multiplied by scale
// maskptrs[4] are per query mask rows, or all null
// workspace: scoreT[TILE_N][4] outT[value_dim][4]
template<typename T, typename TO>
static void sdpa_attention_tile_4(const float* qT, const Mat& key_head, const Mat& value_head, const T* const* maskptrs, TO* const* outptrs, int TILE_N, float* scoreT, float* outT, bool packed_key, int max_ii)
{
    const int head_dim = key_head.w;
    const int value_dim = value_head.w;
    const int key_seqlen = key_head.h;

    const bool mask_shared = maskptrs[0] == maskptrs[1] && maskptrs[0] == maskptrs[2] && maskptrs[0] == maskptrs[3];
    float32x4_t _m = vdupq_n_f32(-FLT_MAX);
    float32x4_t _l = vdupq_n_f32(0.f);
    memset(outT, 0, value_dim * 4 * sizeof(float));

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk, scoreT[j][4]
        float32x4_t _block_max = vdupq_n_f32(-FLT_MAX);
        {
            const T* kptr = key_head.row<const T>(n);

            int j = 0;
            for (; j + 3 < max_jj; j += 4)
            {
                float32x4_t _r0;
                float32x4_t _r1;
                float32x4_t _r2;
                float32x4_t _r3;
                if (packed_key)
                {
                    const T* pK = kptr + (size_t)j * head_dim;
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
                        float32x4_t _k0 = sdpa_load4(pK);
                        float32x4_t _k1 = sdpa_load4(pK + 4);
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
                        float32x4_t _k = sdpa_load4(pK);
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
                    const T* k0 = kptr + (size_t)j * head_dim;
                    const T* k1 = k0 + head_dim;
                    const T* k2 = k1 + head_dim;
                    const T* k3 = k2 + head_dim;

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

                    for (; d + 3 < head_dim; d += 4)
                    {
                        float32x4_t _q0 = vld1q_f32(pQ);
                        float32x4_t _q1 = vld1q_f32(pQ + 4);
                        float32x4_t _q2 = vld1q_f32(pQ + 8);
                        float32x4_t _q3 = vld1q_f32(pQ + 12);
                        float32x4_t _k0 = sdpa_load4(k0 + d);
                        float32x4_t _k1 = sdpa_load4(k1 + d);
                        float32x4_t _k2 = sdpa_load4(k2 + d);
                        float32x4_t _k3 = sdpa_load4(k3 + d);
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
                        _s00 = vfmaq_n_f32(_s00, _q, sdpa_cvt(k0[d]));
                        _s10 = vfmaq_n_f32(_s10, _q, sdpa_cvt(k1[d]));
                        _s20 = vfmaq_n_f32(_s20, _q, sdpa_cvt(k2[d]));
                        _s30 = vfmaq_n_f32(_s30, _q, sdpa_cvt(k3[d]));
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
                        float32x4_t _k0 = sdpa_load4(k0 + d);
                        float32x4_t _k1 = sdpa_load4(k1 + d);
                        float32x4_t _k2 = sdpa_load4(k2 + d);
                        float32x4_t _k3 = sdpa_load4(k3 + d);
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
                        _r0 = vmlaq_f32(_r0, _q, sdpa_load4_dup(k0 + d));
                        _r1 = vmlaq_f32(_r1, _q, sdpa_load4_dup(k1 + d));
                        _r2 = vmlaq_f32(_r2, _q, sdpa_load4_dup(k2 + d));
                        _r3 = vmlaq_f32(_r3, _q, sdpa_load4_dup(k3 + d));
                        pQ += 4;
                    }
#endif // __aarch64__
                }

                if (maskptrs[0])
                {
                    const int jn = n + j;
                    if (mask_shared)
                    {
                        if (sizeof(T) == 2)
                        {
                            float32x4_t _mask = sdpa_load4(maskptrs[0] + jn);
                            _r0 = vaddq_f32(_r0, vdupq_lane_f32(vget_low_f32(_mask), 0));
                            _r1 = vaddq_f32(_r1, vdupq_lane_f32(vget_low_f32(_mask), 1));
                            _r2 = vaddq_f32(_r2, vdupq_lane_f32(vget_high_f32(_mask), 0));
                            _r3 = vaddq_f32(_r3, vdupq_lane_f32(vget_high_f32(_mask), 1));
                        }
                        else
                        {
                            _r0 = vaddq_f32(_r0, sdpa_load4_dup(maskptrs[0] + jn));
                            _r1 = vaddq_f32(_r1, sdpa_load4_dup(maskptrs[0] + jn + 1));
                            _r2 = vaddq_f32(_r2, sdpa_load4_dup(maskptrs[0] + jn + 2));
                            _r3 = vaddq_f32(_r3, sdpa_load4_dup(maskptrs[0] + jn + 3));
                        }
                    }
                    else
                    {
                        // transpose four mask rows across four keys
                        float32x4_t _m0 = sdpa_load4(maskptrs[0] + jn);
                        float32x4_t _m1 = sdpa_load4(maskptrs[1] + jn);
                        float32x4_t _m2 = sdpa_load4(maskptrs[2] + jn);
                        float32x4_t _m3 = sdpa_load4(maskptrs[3] + jn);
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
                const int kstep = packed_key ? 4 : 1;
                const T* k0 = packed_key ? kptr + (size_t)(j / 4 * 4) * head_dim + j % 4 : kptr + (size_t)j * head_dim;

                float32x4_t _s0 = vdupq_n_f32(0.f);
                float32x4_t _s1 = vdupq_n_f32(0.f);

                const float* pQ = qT;
                int d = 0;
                for (; d + 1 < head_dim; d += 2)
                {
                    _s0 = sdpa_fmaq(_s0, vld1q_f32(pQ), sdpa_load4_dup(k0 + d * kstep));
                    _s1 = sdpa_fmaq(_s1, vld1q_f32(pQ + 4), sdpa_load4_dup(k0 + (d + 1) * kstep));
                    pQ += 8;
                }
                for (; d < head_dim; d++)
                {
                    _s0 = sdpa_fmaq(_s0, vld1q_f32(pQ), sdpa_load4_dup(k0 + d * kstep));
                    pQ += 4;
                }

                float32x4_t _r = vaddq_f32(_s0, _s1);

                if (maskptrs[0])
                {
                    const int jn = n + j;
                    if (mask_shared)
                    {
                        _r = vaddq_f32(_r, sdpa_load4_dup(maskptrs[0] + jn));
                    }
                    else
                    {
                        float mask[4] = {sdpa_cvt(maskptrs[0][jn]), sdpa_cvt(maskptrs[1][jn]), sdpa_cvt(maskptrs[2][jn]), sdpa_cvt(maskptrs[3][jn])};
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
            for (int j = 0; j < max_jj; j++)
            {
                float32x4_t _p = exp_ps(vsubq_f32(vld1q_f32(scoreT + j * 4), _m_new));
                vst1q_f32(scoreT + j * 4, _p);
                _sum = vaddq_f32(_sum, _p);
            }

            _l = sdpa_fmaq(_sum, _l, _alpha);
            _m = _m_new;
        }

        // pv, outT[d][4]
        {
            const T* vptr = value_head.row<const T>(n);

            int d = 0;
#if __aarch64__
            for (; d + 15 < value_dim; d += 16)
            {
                float* pO = outT + d * 4;
                float32x4_t _o0 = vmulq_f32(vld1q_f32(pO), _alpha);
                float32x4_t _o1 = vmulq_f32(vld1q_f32(pO + 4), _alpha);
                float32x4_t _o2 = vmulq_f32(vld1q_f32(pO + 8), _alpha);
                float32x4_t _o3 = vmulq_f32(vld1q_f32(pO + 12), _alpha);
                float32x4_t _o4 = vmulq_f32(vld1q_f32(pO + 16), _alpha);
                float32x4_t _o5 = vmulq_f32(vld1q_f32(pO + 20), _alpha);
                float32x4_t _o6 = vmulq_f32(vld1q_f32(pO + 24), _alpha);
                float32x4_t _o7 = vmulq_f32(vld1q_f32(pO + 28), _alpha);
                float32x4_t _o8 = vmulq_f32(vld1q_f32(pO + 32), _alpha);
                float32x4_t _o9 = vmulq_f32(vld1q_f32(pO + 36), _alpha);
                float32x4_t _oa = vmulq_f32(vld1q_f32(pO + 40), _alpha);
                float32x4_t _ob = vmulq_f32(vld1q_f32(pO + 44), _alpha);
                float32x4_t _oc = vmulq_f32(vld1q_f32(pO + 48), _alpha);
                float32x4_t _od = vmulq_f32(vld1q_f32(pO + 52), _alpha);
                float32x4_t _oe = vmulq_f32(vld1q_f32(pO + 56), _alpha);
                float32x4_t _of = vmulq_f32(vld1q_f32(pO + 60), _alpha);

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_f32(scoreT + j * 4);
                    float32x4_t _v0 = sdpa_load4(pV);
                    float32x4_t _v1 = sdpa_load4(pV + 4);
                    float32x4_t _v2 = sdpa_load4(pV + 8);
                    float32x4_t _v3 = sdpa_load4(pV + 12);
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
                float32x4_t _o0 = vmulq_f32(vld1q_f32(pO), _alpha);
                float32x4_t _o1 = vmulq_f32(vld1q_f32(pO + 4), _alpha);
                float32x4_t _o2 = vmulq_f32(vld1q_f32(pO + 8), _alpha);
                float32x4_t _o3 = vmulq_f32(vld1q_f32(pO + 12), _alpha);

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    float32x4_t _p = vld1q_f32(scoreT + j * 4);
                    float32x4_t _v = sdpa_load4(pV);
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
                float32x4_t _o = vmulq_f32(vld1q_f32(pO), _alpha);

                const T* pV = vptr + d;
                for (int j = 0; j < max_jj; j++)
                {
                    _o = sdpa_fmaq(_o, vld1q_f32(scoreT + j * 4), sdpa_load4_dup(pV));
                    pV += value_dim;
                }

                vst1q_f32(pO, _o);
            }
        }
    }

    // outT[d][4] / l -> out[4][value_dim]
    float inv_l[4];
    float l[4];
    vst1q_f32(l, _l);
    for (int h = 0; h < max_ii; h++)
    {
        inv_l[h] = 1.f / l[h];
    }

    int d = 0;
    for (; d + 3 < value_dim; d += 4)
    {
        float32x4_t _r0 = vld1q_f32(outT + d * 4);
        float32x4_t _r1 = vld1q_f32(outT + d * 4 + 4);
        float32x4_t _r2 = vld1q_f32(outT + d * 4 + 8);
        float32x4_t _r3 = vld1q_f32(outT + d * 4 + 12);
        transpose4x4_ps(_r0, _r1, _r2, _r3);
        sdpa_store4(outptrs[0] + d, vmulq_n_f32(_r0, inv_l[0]));
        sdpa_store4(outptrs[1] + d, vmulq_n_f32(_r1, inv_l[1]));
        sdpa_store4(outptrs[2] + d, vmulq_n_f32(_r2, inv_l[2]));
        if (max_ii == 4)
            sdpa_store4(outptrs[3] + d, vmulq_n_f32(_r3, inv_l[3]));
    }
    for (; d < value_dim; d++)
    {
        for (int h = 0; h < max_ii; h++)
        {
            sdpa_store1(outptrs[h] + d, outT[d * 4 + h] * inv_l[h]);
        }
    }
}
#endif // __ARM_NEON

template<typename T, typename TO>
static void sdpa_attention_tile(const Mat& query, const Mat& key_head, const Mat& value_head, const Mat& attn_mask_blob, Mat& top_blob, float scale, bool packed_key, int q0, int i, int max_ii, int TILE_N, float* qbuf)
{
    const int head_dim = query.w;
    const int TILE_M = max_ii <= 2 ? max_ii : 4;
    float* score = qbuf + TILE_M * head_dim;
    float* out = score + TILE_M * TILE_N;

    // prefill shares kv across tokens, decode shares kv across query heads
    const T* qptrs[4];
    const T* maskptrs[4];
    TO* outptrs[4];
    for (int ii = 0; ii < max_ii; ii++)
    {
        const int q = q0 + (i + ii) / query.h;
        const int y = (i + ii) % query.h;
        qptrs[ii] = query.channel(q).row<const T>(y);
        maskptrs[ii] = sdpa_get_mask_ptr<T>(attn_mask_blob, q, y, key_head.h);
        outptrs[ii] = top_blob.channel(q).row<TO>(y);
    }

    if (max_ii <= 2)
    {
        for (int ii = 0; ii < max_ii; ii++)
        {
            const T* ptr = qptrs[ii];
            float* pQ = qbuf + ii * head_dim;
            int d = 0;
#if __ARM_NEON
            for (; d + 3 < head_dim; d += 4)
            {
                float32x4_t _q = sdpa_load4(ptr + d);
                _q = vmulq_n_f32(_q, scale);
                vst1q_f32(pQ + d, _q);
            }
#endif // __ARM_NEON
            for (; d < head_dim; d++)
                pQ[d] = sdpa_cvt(ptr[d]) * scale;
        }

#if __ARM_NEON
        if (max_ii == 2)
            sdpa_attention_tile_2<T, TO>(qbuf, key_head, value_head, maskptrs, outptrs, TILE_N, score, out, packed_key);
        else
#endif // __ARM_NEON
            sdpa_attention_tile_1<T, TO>(qbuf, key_head, value_head, maskptrs[0], outptrs[0], TILE_N, score, out, packed_key);
        return;
    }

#if __ARM_NEON
    for (int ii = max_ii; ii < 4; ii++)
    {
        qptrs[ii] = qptrs[0];
        maskptrs[ii] = maskptrs[0];
    }

    int d = 0;
    for (; d + 3 < head_dim; d += 4)
    {
        float32x4_t _q0 = vmulq_n_f32(sdpa_load4(qptrs[0] + d), scale);
        float32x4_t _q1 = vmulq_n_f32(sdpa_load4(qptrs[1] + d), scale);
        float32x4_t _q2 = vmulq_n_f32(sdpa_load4(qptrs[2] + d), scale);
        float32x4_t _q3 = vmulq_n_f32(sdpa_load4(qptrs[3] + d), scale);
        transpose4x4_ps(_q0, _q1, _q2, _q3);
        vst1q_f32(qbuf + d * 4, _q0);
        vst1q_f32(qbuf + d * 4 + 4, _q1);
        vst1q_f32(qbuf + d * 4 + 8, _q2);
        vst1q_f32(qbuf + d * 4 + 12, _q3);
    }
    for (; d < head_dim; d++)
    {
        for (int ii = 0; ii < 4; ii++)
            qbuf[d * 4 + ii] = sdpa_cvt(qptrs[ii][d]) * scale;
    }

    sdpa_attention_tile_4<T, TO>(qbuf, key_head, value_head, maskptrs, outptrs, TILE_N, score, out, packed_key, max_ii);
#endif // __ARM_NEON
}

template<typename T, typename TO>
static int sdpa_attention(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, bool packed_key, const Option& opt)
{
    const int head_dim = query.w;
    const int value_dim = value.w;
    const int num_query_heads_per_kv_head = query.c / key.c;
    const int rows = num_query_heads_per_kv_head * query.h;
#if __ARM_NEON
    const int TILE_M = rows == 1 ? 1 : rows == 2 ? 2 : 4;
#else
    const int TILE_M = 1;
#endif
    const int nn_i = (rows + TILE_M - 1) / TILE_M;
    const int num_tasks = key.c * nn_i;
    const int nT = query.h == 1 ? sdpa_get_num_threads(opt.num_threads, num_tasks) : std::min(opt.num_threads, num_tasks);
    const int num_workspaces = std::min(nT, num_tasks);
    const int TILE_N = sdpa_get_optimal_tile_n(value_dim, key.h, sizeof(T));

    // scaled query, scores and output accumulator
    Mat workspace(TILE_M * (head_dim + TILE_N + value_dim), 1, num_workspaces, 4u, opt.workspace_allocator);
    if (workspace.empty())
        return -100;

    if (num_tasks == 1)
    {
        sdpa_attention_tile<T, TO>(query, key.channel(0), value.channel(0), attn_mask_blob, top_blob, scale, packed_key, 0, 0, rows, TILE_N, workspace);
        return 0;
    }

    #pragma omp parallel for num_threads(nT)
    for (int task_id = 0; task_id < num_tasks; task_id++)
    {
        const int g = task_id / nn_i;
        const int i = task_id % nn_i * TILE_M;
        const int max_ii = std::min(rows - i, TILE_M);

        float* qbuf = workspace.channel(num_tasks <= nT ? task_id : get_omp_thread_num());
        sdpa_attention_tile<T, TO>(query, key.channel(g), value.channel(g), attn_mask_blob, top_blob, scale, packed_key, g * num_query_heads_per_kv_head, i, max_ii, TILE_N, qbuf);
    }

    return 0;
}
