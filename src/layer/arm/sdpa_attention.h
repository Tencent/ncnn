// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// process up to four query rows sharing one kv head
// keep the running maximum, sum and output in fp32 across key tiles

#if __ARM_NEON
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
#if __aarch64__
    for (; j + 7 < max_jj; j += 8)
    {
        float32x4_t _p0 = exp_ps(vsubq_f32(vld1q_f32(score + j), _m_new));
        float32x4_t _p1 = exp_ps(vsubq_f32(vld1q_f32(score + j + 4), _m_new));
        vst1q_f32(score + j, _p0);
        vst1q_f32(score + j + 4, _p1);
        _sum = vaddq_f32(_sum, _p0);
        _sum = vaddq_f32(_sum, _p1);
    }
#endif // __aarch64__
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

static inline void sdpa_normalize_output(const float* out, float* outptr, int value_dim, float l)
{
    const float inv_l = 1.f / l;

    int d = 0;
#if __ARM_NEON
    float32x4_t _inv_l = vdupq_n_f32(inv_l);
    for (; d + 3 < value_dim; d += 4)
    {
        vst1q_f32(outptr + d, vmulq_f32(vld1q_f32(out + d), _inv_l));
    }
#endif // __ARM_NEON
    for (; d < value_dim; d++)
    {
        outptr[d] = out[d] * inv_l;
    }
}
