// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// eight query rows, fp16 products and fp32 accumulation across blocks
static bool sdpa_attention_tile_8_fp16sa(const __fp16* const* qptrs, const Mat& key_head, const Mat& value_head, const __fp16* const* maskptrs, __fp16* const* outptrs, float scale, bool packed_key, int TILE_N, int max_ii, float* workspace)
{
    const int head_dim = key_head.w;
    const int value_dim = value_head.w;
    const int key_seqlen = key_head.h;

    __fp16* qT = (__fp16*)workspace;
    float* scoreT = workspace + head_dim * 4;
    __fp16* pT = (__fp16*)(scoreT + TILE_N * 8);
    float* outT = scoreT + TILE_N * 12;

    // qT[head_dim][8]
    {
        int d = 0;
        for (; d + 7 < head_dim; d += 8)
        {
            float16x8_t _q0 = vld1q_f16(qptrs[0] + d);
            float16x8_t _q1 = vld1q_f16(qptrs[1] + d);
            float16x8_t _q2 = vld1q_f16(qptrs[2] + d);
            float16x8_t _q3 = vld1q_f16(qptrs[3] + d);
            float16x8_t _q4 = vld1q_f16(qptrs[4] + d);
            float16x8_t _q5 = vld1q_f16(qptrs[5] + d);
            float16x8_t _q6 = vld1q_f16(qptrs[6] + d);
            float16x8_t _q7 = vld1q_f16(qptrs[7] + d);
            transpose8x8_ph(_q0, _q1, _q2, _q3, _q4, _q5, _q6, _q7);
            vst1q_f16(qT + d * 8, _q0);
            vst1q_f16(qT + d * 8 + 8, _q1);
            vst1q_f16(qT + d * 8 + 16, _q2);
            vst1q_f16(qT + d * 8 + 24, _q3);
            vst1q_f16(qT + d * 8 + 32, _q4);
            vst1q_f16(qT + d * 8 + 40, _q5);
            vst1q_f16(qT + d * 8 + 48, _q6);
            vst1q_f16(qT + d * 8 + 56, _q7);
        }
        for (; d < head_dim; d++)
        {
            for (int ii = 0; ii < 8; ii++)
                qT[d * 8 + ii] = qptrs[ii][d];
        }
    }

    const bool mask_shared = maskptrs[0] == maskptrs[1] && maskptrs[0] == maskptrs[2] && maskptrs[0] == maskptrs[3]
                             && maskptrs[0] == maskptrs[4] && maskptrs[0] == maskptrs[5] && maskptrs[0] == maskptrs[6] && maskptrs[0] == maskptrs[7];
    float32x4_t _m0 = vdupq_n_f32(-FLT_MAX);
    float32x4_t _m1 = vdupq_n_f32(-FLT_MAX);
    float32x4_t _l0 = vdupq_n_f32(0.f);
    float32x4_t _l1 = vdupq_n_f32(0.f);

    for (int n = 0; n < key_seqlen; n += TILE_N)
    {
        const int max_jj = std::min(key_seqlen - n, TILE_N);

        // qk, accumulate 32 dimensions at a time
        {
            const __fp16* kptr = key_head.row<const __fp16>(n);

            for (int k = 0; k < head_dim; k += 32)
            {
                const int max_kk = std::min(head_dim - k, 32);
                int j = 0;
                for (; j + 7 < max_jj; j += 8)
                {
                    const __fp16* pQ = qT + k * 8;
                    const __fp16* pK = kptr + (size_t)j * head_dim;

                    float16x8_t _sum0 = vdupq_n_f16(0.f);
                    float16x8_t _sum1 = vdupq_n_f16(0.f);
                    float16x8_t _sum2 = vdupq_n_f16(0.f);
                    float16x8_t _sum3 = vdupq_n_f16(0.f);
                    float16x8_t _sum4 = vdupq_n_f16(0.f);
                    float16x8_t _sum5 = vdupq_n_f16(0.f);
                    float16x8_t _sum6 = vdupq_n_f16(0.f);
                    float16x8_t _sum7 = vdupq_n_f16(0.f);

                    if (packed_key)
                    {
                        const __fp16* pK0 = pK + k * 4;
                        const __fp16* pK1 = pK0 + head_dim * 4;
                        int d = 0;
                        for (; d + 1 < max_kk; d += 2)
                        {
                            float16x8_t _q0 = vld1q_f16(pQ);
                            float16x8_t _q1 = vld1q_f16(pQ + 8);
                            float16x8_t _k0 = vld1q_f16(pK0);
                            float16x8_t _k1 = vld1q_f16(pK1);
                            // gcc emits a dup for each nonzero lane
#if NCNN_GNU_INLINE_ASM && !__clang__
                            asm volatile(
                                "fmla   %0.8h, %8.8h, %10.h[0]  \n"
                                "fmla   %1.8h, %8.8h, %10.h[1]  \n"
                                "fmla   %2.8h, %8.8h, %10.h[2]  \n"
                                "fmla   %3.8h, %8.8h, %10.h[3]  \n"
                                "fmla   %4.8h, %8.8h, %11.h[0]  \n"
                                "fmla   %5.8h, %8.8h, %11.h[1]  \n"
                                "fmla   %6.8h, %8.8h, %11.h[2]  \n"
                                "fmla   %7.8h, %8.8h, %11.h[3]  \n"
                                "fmla   %0.8h, %9.8h, %10.h[4]  \n"
                                "fmla   %1.8h, %9.8h, %10.h[5]  \n"
                                "fmla   %2.8h, %9.8h, %10.h[6]  \n"
                                "fmla   %3.8h, %9.8h, %10.h[7]  \n"
                                "fmla   %4.8h, %9.8h, %11.h[4]  \n"
                                "fmla   %5.8h, %9.8h, %11.h[5]  \n"
                                "fmla   %6.8h, %9.8h, %11.h[6]  \n"
                                "fmla   %7.8h, %9.8h, %11.h[7]  \n"
                                : "+&w"(_sum0), "+&w"(_sum1), "+&w"(_sum2), "+&w"(_sum3),
                                  "+&w"(_sum4), "+&w"(_sum5), "+&w"(_sum6), "+&w"(_sum7)
                                : "w"(_q0), "w"(_q1), "x"(_k0), "x"(_k1));
#else
                            _sum0 = vfmaq_laneq_f16(_sum0, _q0, _k0, 0);
                            _sum1 = vfmaq_laneq_f16(_sum1, _q0, _k0, 1);
                            _sum2 = vfmaq_laneq_f16(_sum2, _q0, _k0, 2);
                            _sum3 = vfmaq_laneq_f16(_sum3, _q0, _k0, 3);
                            _sum4 = vfmaq_laneq_f16(_sum4, _q0, _k1, 0);
                            _sum5 = vfmaq_laneq_f16(_sum5, _q0, _k1, 1);
                            _sum6 = vfmaq_laneq_f16(_sum6, _q0, _k1, 2);
                            _sum7 = vfmaq_laneq_f16(_sum7, _q0, _k1, 3);
                            _sum0 = vfmaq_laneq_f16(_sum0, _q1, _k0, 4);
                            _sum1 = vfmaq_laneq_f16(_sum1, _q1, _k0, 5);
                            _sum2 = vfmaq_laneq_f16(_sum2, _q1, _k0, 6);
                            _sum3 = vfmaq_laneq_f16(_sum3, _q1, _k0, 7);
                            _sum4 = vfmaq_laneq_f16(_sum4, _q1, _k1, 4);
                            _sum5 = vfmaq_laneq_f16(_sum5, _q1, _k1, 5);
                            _sum6 = vfmaq_laneq_f16(_sum6, _q1, _k1, 6);
                            _sum7 = vfmaq_laneq_f16(_sum7, _q1, _k1, 7);
#endif // NCNN_GNU_INLINE_ASM
                            pQ += 16;
                            pK0 += 8;
                            pK1 += 8;
                        }
                        if (d < max_kk)
                        {
                            float16x8_t _q = vld1q_f16(pQ);
                            float16x4_t _k0 = vld1_f16(pK0);
                            float16x4_t _k1 = vld1_f16(pK1);
                            _sum0 = vfmaq_lane_f16(_sum0, _q, _k0, 0);
                            _sum1 = vfmaq_lane_f16(_sum1, _q, _k0, 1);
                            _sum2 = vfmaq_lane_f16(_sum2, _q, _k0, 2);
                            _sum3 = vfmaq_lane_f16(_sum3, _q, _k0, 3);
                            _sum4 = vfmaq_lane_f16(_sum4, _q, _k1, 0);
                            _sum5 = vfmaq_lane_f16(_sum5, _q, _k1, 1);
                            _sum6 = vfmaq_lane_f16(_sum6, _q, _k1, 2);
                            _sum7 = vfmaq_lane_f16(_sum7, _q, _k1, 3);
                        }
                    }
                    else
                    {
                        pK += k;
                        int d = 0;
                        for (; d + 3 < max_kk; d += 4)
                        {
                            float16x8_t _q0 = vld1q_f16(pQ);
                            float16x8_t _q1 = vld1q_f16(pQ + 8);
                            float16x8_t _q2 = vld1q_f16(pQ + 16);
                            float16x8_t _q3 = vld1q_f16(pQ + 24);
                            float16x4_t _k0 = vld1_f16(pK);
                            float16x4_t _k1 = vld1_f16(pK + head_dim);
                            float16x4_t _k2 = vld1_f16(pK + 2 * head_dim);
                            float16x4_t _k3 = vld1_f16(pK + 3 * head_dim);
                            float16x4_t _k4 = vld1_f16(pK + 4 * head_dim);
                            float16x4_t _k5 = vld1_f16(pK + 5 * head_dim);
                            float16x4_t _k6 = vld1_f16(pK + 6 * head_dim);
                            float16x4_t _k7 = vld1_f16(pK + 7 * head_dim);
#if NCNN_GNU_INLINE_ASM && !__clang__
                            asm volatile(
                                "fmla   %0.8h, %8.8h, %12.h[0]  \n"
                                "fmla   %1.8h, %8.8h, %13.h[0]  \n"
                                "fmla   %2.8h, %8.8h, %14.h[0]  \n"
                                "fmla   %3.8h, %8.8h, %15.h[0]  \n"
                                "fmla   %4.8h, %8.8h, %16.h[0]  \n"
                                "fmla   %5.8h, %8.8h, %17.h[0]  \n"
                                "fmla   %6.8h, %8.8h, %18.h[0]  \n"
                                "fmla   %7.8h, %8.8h, %19.h[0]  \n"
                                "fmla   %0.8h, %9.8h, %12.h[1]  \n"
                                "fmla   %1.8h, %9.8h, %13.h[1]  \n"
                                "fmla   %2.8h, %9.8h, %14.h[1]  \n"
                                "fmla   %3.8h, %9.8h, %15.h[1]  \n"
                                "fmla   %4.8h, %9.8h, %16.h[1]  \n"
                                "fmla   %5.8h, %9.8h, %17.h[1]  \n"
                                "fmla   %6.8h, %9.8h, %18.h[1]  \n"
                                "fmla   %7.8h, %9.8h, %19.h[1]  \n"
                                "fmla   %0.8h, %10.8h, %12.h[2]  \n"
                                "fmla   %1.8h, %10.8h, %13.h[2]  \n"
                                "fmla   %2.8h, %10.8h, %14.h[2]  \n"
                                "fmla   %3.8h, %10.8h, %15.h[2]  \n"
                                "fmla   %4.8h, %10.8h, %16.h[2]  \n"
                                "fmla   %5.8h, %10.8h, %17.h[2]  \n"
                                "fmla   %6.8h, %10.8h, %18.h[2]  \n"
                                "fmla   %7.8h, %10.8h, %19.h[2]  \n"
                                "fmla   %0.8h, %11.8h, %12.h[3]  \n"
                                "fmla   %1.8h, %11.8h, %13.h[3]  \n"
                                "fmla   %2.8h, %11.8h, %14.h[3]  \n"
                                "fmla   %3.8h, %11.8h, %15.h[3]  \n"
                                "fmla   %4.8h, %11.8h, %16.h[3]  \n"
                                "fmla   %5.8h, %11.8h, %17.h[3]  \n"
                                "fmla   %6.8h, %11.8h, %18.h[3]  \n"
                                "fmla   %7.8h, %11.8h, %19.h[3]  \n"
                                : "+&w"(_sum0), "+&w"(_sum1), "+&w"(_sum2), "+&w"(_sum3),
                                  "+&w"(_sum4), "+&w"(_sum5), "+&w"(_sum6), "+&w"(_sum7)
                                : "w"(_q0), "w"(_q1), "w"(_q2), "w"(_q3),
                                  "x"(_k0), "x"(_k1), "x"(_k2), "x"(_k3),
                                  "x"(_k4), "x"(_k5), "x"(_k6), "x"(_k7));
#else
                            _sum0 = vfmaq_lane_f16(_sum0, _q0, _k0, 0);
                            _sum1 = vfmaq_lane_f16(_sum1, _q0, _k1, 0);
                            _sum2 = vfmaq_lane_f16(_sum2, _q0, _k2, 0);
                            _sum3 = vfmaq_lane_f16(_sum3, _q0, _k3, 0);
                            _sum4 = vfmaq_lane_f16(_sum4, _q0, _k4, 0);
                            _sum5 = vfmaq_lane_f16(_sum5, _q0, _k5, 0);
                            _sum6 = vfmaq_lane_f16(_sum6, _q0, _k6, 0);
                            _sum7 = vfmaq_lane_f16(_sum7, _q0, _k7, 0);
                            _sum0 = vfmaq_lane_f16(_sum0, _q1, _k0, 1);
                            _sum1 = vfmaq_lane_f16(_sum1, _q1, _k1, 1);
                            _sum2 = vfmaq_lane_f16(_sum2, _q1, _k2, 1);
                            _sum3 = vfmaq_lane_f16(_sum3, _q1, _k3, 1);
                            _sum4 = vfmaq_lane_f16(_sum4, _q1, _k4, 1);
                            _sum5 = vfmaq_lane_f16(_sum5, _q1, _k5, 1);
                            _sum6 = vfmaq_lane_f16(_sum6, _q1, _k6, 1);
                            _sum7 = vfmaq_lane_f16(_sum7, _q1, _k7, 1);
                            _sum0 = vfmaq_lane_f16(_sum0, _q2, _k0, 2);
                            _sum1 = vfmaq_lane_f16(_sum1, _q2, _k1, 2);
                            _sum2 = vfmaq_lane_f16(_sum2, _q2, _k2, 2);
                            _sum3 = vfmaq_lane_f16(_sum3, _q2, _k3, 2);
                            _sum4 = vfmaq_lane_f16(_sum4, _q2, _k4, 2);
                            _sum5 = vfmaq_lane_f16(_sum5, _q2, _k5, 2);
                            _sum6 = vfmaq_lane_f16(_sum6, _q2, _k6, 2);
                            _sum7 = vfmaq_lane_f16(_sum7, _q2, _k7, 2);
                            _sum0 = vfmaq_lane_f16(_sum0, _q3, _k0, 3);
                            _sum1 = vfmaq_lane_f16(_sum1, _q3, _k1, 3);
                            _sum2 = vfmaq_lane_f16(_sum2, _q3, _k2, 3);
                            _sum3 = vfmaq_lane_f16(_sum3, _q3, _k3, 3);
                            _sum4 = vfmaq_lane_f16(_sum4, _q3, _k4, 3);
                            _sum5 = vfmaq_lane_f16(_sum5, _q3, _k5, 3);
                            _sum6 = vfmaq_lane_f16(_sum6, _q3, _k6, 3);
                            _sum7 = vfmaq_lane_f16(_sum7, _q3, _k7, 3);
#endif // NCNN_GNU_INLINE_ASM
                            pQ += 32;
                            pK += 4;
                        }
                        for (; d < max_kk; d++)
                        {
                            float16x8_t _q = vld1q_f16(pQ);
                            _sum0 = vfmaq_n_f16(_sum0, _q, pK[0]);
                            _sum1 = vfmaq_n_f16(_sum1, _q, pK[head_dim]);
                            _sum2 = vfmaq_n_f16(_sum2, _q, pK[2 * head_dim]);
                            _sum3 = vfmaq_n_f16(_sum3, _q, pK[3 * head_dim]);
                            _sum4 = vfmaq_n_f16(_sum4, _q, pK[4 * head_dim]);
                            _sum5 = vfmaq_n_f16(_sum5, _q, pK[5 * head_dim]);
                            _sum6 = vfmaq_n_f16(_sum6, _q, pK[6 * head_dim]);
                            _sum7 = vfmaq_n_f16(_sum7, _q, pK[7 * head_dim]);
                            pQ += 8;
                            pK++;
                        }
                    }

                    float* ptr = scoreT + j * 8;
                    float32x4_t _s0 = vcvt_f32_f16(vget_low_f16(_sum0));
                    float32x4_t _s1 = vcvt_f32_f16(vget_high_f16(_sum0));
                    float32x4_t _s2 = vcvt_f32_f16(vget_low_f16(_sum1));
                    float32x4_t _s3 = vcvt_f32_f16(vget_high_f16(_sum1));
                    float32x4_t _s4 = vcvt_f32_f16(vget_low_f16(_sum2));
                    float32x4_t _s5 = vcvt_f32_f16(vget_high_f16(_sum2));
                    float32x4_t _s6 = vcvt_f32_f16(vget_low_f16(_sum3));
                    float32x4_t _s7 = vcvt_f32_f16(vget_high_f16(_sum3));
                    float32x4_t _s8 = vcvt_f32_f16(vget_low_f16(_sum4));
                    float32x4_t _s9 = vcvt_f32_f16(vget_high_f16(_sum4));
                    float32x4_t _s10 = vcvt_f32_f16(vget_low_f16(_sum5));
                    float32x4_t _s11 = vcvt_f32_f16(vget_high_f16(_sum5));
                    float32x4_t _s12 = vcvt_f32_f16(vget_low_f16(_sum6));
                    float32x4_t _s13 = vcvt_f32_f16(vget_high_f16(_sum6));
                    float32x4_t _s14 = vcvt_f32_f16(vget_low_f16(_sum7));
                    float32x4_t _s15 = vcvt_f32_f16(vget_high_f16(_sum7));
                    if (k != 0)
                    {
                        _s0 = vaddq_f32(_s0, vld1q_f32(ptr));
                        _s1 = vaddq_f32(_s1, vld1q_f32(ptr + 4));
                        _s2 = vaddq_f32(_s2, vld1q_f32(ptr + 8));
                        _s3 = vaddq_f32(_s3, vld1q_f32(ptr + 12));
                        _s4 = vaddq_f32(_s4, vld1q_f32(ptr + 16));
                        _s5 = vaddq_f32(_s5, vld1q_f32(ptr + 20));
                        _s6 = vaddq_f32(_s6, vld1q_f32(ptr + 24));
                        _s7 = vaddq_f32(_s7, vld1q_f32(ptr + 28));
                        _s8 = vaddq_f32(_s8, vld1q_f32(ptr + 32));
                        _s9 = vaddq_f32(_s9, vld1q_f32(ptr + 36));
                        _s10 = vaddq_f32(_s10, vld1q_f32(ptr + 40));
                        _s11 = vaddq_f32(_s11, vld1q_f32(ptr + 44));
                        _s12 = vaddq_f32(_s12, vld1q_f32(ptr + 48));
                        _s13 = vaddq_f32(_s13, vld1q_f32(ptr + 52));
                        _s14 = vaddq_f32(_s14, vld1q_f32(ptr + 56));
                        _s15 = vaddq_f32(_s15, vld1q_f32(ptr + 60));
                    }
                    vst1q_f32(ptr, _s0);
                    vst1q_f32(ptr + 4, _s1);
                    vst1q_f32(ptr + 8, _s2);
                    vst1q_f32(ptr + 12, _s3);
                    vst1q_f32(ptr + 16, _s4);
                    vst1q_f32(ptr + 20, _s5);
                    vst1q_f32(ptr + 24, _s6);
                    vst1q_f32(ptr + 28, _s7);
                    vst1q_f32(ptr + 32, _s8);
                    vst1q_f32(ptr + 36, _s9);
                    vst1q_f32(ptr + 40, _s10);
                    vst1q_f32(ptr + 44, _s11);
                    vst1q_f32(ptr + 48, _s12);
                    vst1q_f32(ptr + 52, _s13);
                    vst1q_f32(ptr + 56, _s14);
                    vst1q_f32(ptr + 60, _s15);
                }
                for (; j < max_jj; j++)
                {
                    const __fp16* pQ = qT + k * 8;
                    const __fp16* pK = packed_key ? kptr + (size_t)(j / 4) * 4 * head_dim + k * 4 + j % 4 : kptr + (size_t)j * head_dim + k;
                    const int kstep = packed_key ? 4 : 1;
                    float16x8_t _sum0 = vdupq_n_f16(0.f);
                    for (int d = 0; d < max_kk; d++)
                    {
                        _sum0 = vfmaq_n_f16(_sum0, vld1q_f16(pQ), pK[d * kstep]);
                        pQ += 8;
                    }

                    float* ptr = scoreT + j * 8;
                    float32x4_t _s0 = vcvt_f32_f16(vget_low_f16(_sum0));
                    float32x4_t _s1 = vcvt_f32_f16(vget_high_f16(_sum0));
                    if (k != 0)
                    {
                        _s0 = vaddq_f32(_s0, vld1q_f32(ptr));
                        _s1 = vaddq_f32(_s1, vld1q_f32(ptr + 4));
                    }
                    vst1q_f32(ptr, _s0);
                    vst1q_f32(ptr + 4, _s1);
                }
            }
        }

        // transpose the mask into the probability buffer
        if (!mask_shared)
        {
            int j = 0;
            for (; j + 7 < max_jj; j += 8)
            {
                float16x8_t _r0 = vld1q_f16(maskptrs[0] + n + j);
                float16x8_t _r1 = vld1q_f16(maskptrs[1] + n + j);
                float16x8_t _r2 = vld1q_f16(maskptrs[2] + n + j);
                float16x8_t _r3 = vld1q_f16(maskptrs[3] + n + j);
                float16x8_t _r4 = vld1q_f16(maskptrs[4] + n + j);
                float16x8_t _r5 = vld1q_f16(maskptrs[5] + n + j);
                float16x8_t _r6 = vld1q_f16(maskptrs[6] + n + j);
                float16x8_t _r7 = vld1q_f16(maskptrs[7] + n + j);
                transpose8x8_ph(_r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7);
                vst1q_f16(pT + j * 8, _r0);
                vst1q_f16(pT + j * 8 + 8, _r1);
                vst1q_f16(pT + j * 8 + 16, _r2);
                vst1q_f16(pT + j * 8 + 24, _r3);
                vst1q_f16(pT + j * 8 + 32, _r4);
                vst1q_f16(pT + j * 8 + 40, _r5);
                vst1q_f16(pT + j * 8 + 48, _r6);
                vst1q_f16(pT + j * 8 + 56, _r7);
            }
            for (; j < max_jj; j++)
            {
                for (int ii = 0; ii < 8; ii++)
                    pT[j * 8 + ii] = maskptrs[ii][n + j];
            }
        }

        // online softmax
        float32x4_t _alpha0;
        float32x4_t _alpha1;
        float32x4_t _beta0;
        float32x4_t _beta1;
        {
            float32x4_t _block_max0 = vdupq_n_f32(-FLT_MAX);
            float32x4_t _block_max1 = vdupq_n_f32(-FLT_MAX);
            uint32x4_t _valid = vdupq_n_u32(-1);
            for (int j = 0; j < max_jj; j++)
            {
                float* ptr = scoreT + j * 8;
                float32x4_t _s0 = vmulq_n_f32(vld1q_f32(ptr), scale);
                float32x4_t _s1 = vmulq_n_f32(vld1q_f32(ptr + 4), scale);
                _valid = vandq_u32(_valid, vcaleq_f32(_s0, vdupq_n_f32(FLT_MAX)));
                _valid = vandq_u32(_valid, vcaleq_f32(_s1, vdupq_n_f32(FLT_MAX)));
                if (maskptrs[0])
                {
                    float16x8_t _mask = mask_shared ? vld1q_dup_f16(maskptrs[0] + n + j) : vld1q_f16(pT + j * 8);
                    _s0 = vaddq_f32(_s0, vcvt_f32_f16(vget_low_f16(_mask)));
                    _s1 = vaddq_f32(_s1, vcvt_f32_f16(vget_high_f16(_mask)));
                }
                vst1q_f32(ptr, _s0);
                vst1q_f32(ptr + 4, _s1);
                _block_max0 = vmaxq_f32(_block_max0, _s0);
                _block_max1 = vmaxq_f32(_block_max1, _s1);
            }

            // retry with fp32 accumulation if the fp16 dot products overflowed
            if (!vminvq_u32(_valid))
                return false;

            // use the local maximum to keep small probabilities in range

            float32x4_t _sum0 = vdupq_n_f32(0.f);
            float32x4_t _sum1 = vdupq_n_f32(0.f);
            for (int j = 0; j < max_jj; j++)
            {
                const float* ptr = scoreT + j * 8;
                float32x4_t _p0 = exp_ps(vsubq_f32(vld1q_f32(ptr), _block_max0));
                float32x4_t _p1 = exp_ps(vsubq_f32(vld1q_f32(ptr + 4), _block_max1));
                _sum0 = vaddq_f32(_sum0, _p0);
                _sum1 = vaddq_f32(_sum1, _p1);

                vst1q_f16(pT + j * 8, vcombine_f16(vcvt_f16_f32(_p0), vcvt_f16_f32(_p1)));
            }

            if (n == 0)
            {
                _alpha0 = vdupq_n_f32(0.f);
                _alpha1 = vdupq_n_f32(0.f);
                _beta0 = vdupq_n_f32(1.f);
                _beta1 = vdupq_n_f32(1.f);
                _l0 = _sum0;
                _l1 = _sum1;
                _m0 = _block_max0;
                _m1 = _block_max1;
            }
            else
            {
                float32x4_t _m_new0 = vmaxq_f32(_m0, _block_max0);
                float32x4_t _m_new1 = vmaxq_f32(_m1, _block_max1);

                // only the block with the smaller maximum needs rescaling
                float32x4_t _r0 = exp_ps(vnegq_f32(vabdq_f32(_m0, _block_max0)));
                float32x4_t _r1 = exp_ps(vnegq_f32(vabdq_f32(_m1, _block_max1)));
                uint32x4_t _gt0 = vcgtq_f32(_block_max0, _m0);
                uint32x4_t _gt1 = vcgtq_f32(_block_max1, _m1);
                _alpha0 = vbslq_f32(_gt0, _r0, vdupq_n_f32(1.f));
                _alpha1 = vbslq_f32(_gt1, _r1, vdupq_n_f32(1.f));
                _beta0 = vbslq_f32(_gt0, vdupq_n_f32(1.f), _r0);
                _beta1 = vbslq_f32(_gt1, vdupq_n_f32(1.f), _r1);
                _l0 = vfmaq_f32(vmulq_f32(_sum0, _beta0), _l0, _alpha0);
                _l1 = vfmaq_f32(vmulq_f32(_sum1, _beta1), _l1, _alpha1);
                _m0 = _m_new0;
                _m1 = _m_new1;
            }
        }

        // pv, outT[value_dim][8]
        {
            const __fp16* vptr = value_head.row<const __fp16>(n);
            for (int k = 0; k < max_jj; k += 32)
            {
                const int max_kk = std::min(max_jj - k, 32);
                int d = 0;
                for (; d + 7 < value_dim; d += 8)
                {
                    const __fp16* pP = pT + k * 8;
                    const __fp16* pV = vptr + (size_t)k * value_dim + d;
                    float16x8_t _sum0 = vdupq_n_f16(0.f);
                    float16x8_t _sum1 = vdupq_n_f16(0.f);
                    float16x8_t _sum2 = vdupq_n_f16(0.f);
                    float16x8_t _sum3 = vdupq_n_f16(0.f);
                    float16x8_t _sum4 = vdupq_n_f16(0.f);
                    float16x8_t _sum5 = vdupq_n_f16(0.f);
                    float16x8_t _sum6 = vdupq_n_f16(0.f);
                    float16x8_t _sum7 = vdupq_n_f16(0.f);
                    int j = 0;
                    for (; j + 1 < max_kk; j += 2)
                    {
                        float16x8_t _p0 = vld1q_f16(pP);
                        float16x8_t _p1 = vld1q_f16(pP + 8);
                        float16x8_t _v0 = vld1q_f16(pV);
                        float16x8_t _v1 = vld1q_f16(pV + value_dim);
#if NCNN_GNU_INLINE_ASM && !__clang__
                        asm volatile(
                            "fmla   %0.8h, %8.8h, %10.h[0]  \n"
                            "fmla   %1.8h, %8.8h, %10.h[1]  \n"
                            "fmla   %2.8h, %8.8h, %10.h[2]  \n"
                            "fmla   %3.8h, %8.8h, %10.h[3]  \n"
                            "fmla   %4.8h, %8.8h, %10.h[4]  \n"
                            "fmla   %5.8h, %8.8h, %10.h[5]  \n"
                            "fmla   %6.8h, %8.8h, %10.h[6]  \n"
                            "fmla   %7.8h, %8.8h, %10.h[7]  \n"
                            "fmla   %0.8h, %9.8h, %11.h[0]  \n"
                            "fmla   %1.8h, %9.8h, %11.h[1]  \n"
                            "fmla   %2.8h, %9.8h, %11.h[2]  \n"
                            "fmla   %3.8h, %9.8h, %11.h[3]  \n"
                            "fmla   %4.8h, %9.8h, %11.h[4]  \n"
                            "fmla   %5.8h, %9.8h, %11.h[5]  \n"
                            "fmla   %6.8h, %9.8h, %11.h[6]  \n"
                            "fmla   %7.8h, %9.8h, %11.h[7]  \n"
                            : "+&w"(_sum0), "+&w"(_sum1), "+&w"(_sum2), "+&w"(_sum3),
                              "+&w"(_sum4), "+&w"(_sum5), "+&w"(_sum6), "+&w"(_sum7)
                            : "w"(_p0), "w"(_p1), "x"(_v0), "x"(_v1));
#else
                        _sum0 = vfmaq_laneq_f16(_sum0, _p0, _v0, 0);
                        _sum1 = vfmaq_laneq_f16(_sum1, _p0, _v0, 1);
                        _sum2 = vfmaq_laneq_f16(_sum2, _p0, _v0, 2);
                        _sum3 = vfmaq_laneq_f16(_sum3, _p0, _v0, 3);
                        _sum4 = vfmaq_laneq_f16(_sum4, _p0, _v0, 4);
                        _sum5 = vfmaq_laneq_f16(_sum5, _p0, _v0, 5);
                        _sum6 = vfmaq_laneq_f16(_sum6, _p0, _v0, 6);
                        _sum7 = vfmaq_laneq_f16(_sum7, _p0, _v0, 7);
                        _sum0 = vfmaq_laneq_f16(_sum0, _p1, _v1, 0);
                        _sum1 = vfmaq_laneq_f16(_sum1, _p1, _v1, 1);
                        _sum2 = vfmaq_laneq_f16(_sum2, _p1, _v1, 2);
                        _sum3 = vfmaq_laneq_f16(_sum3, _p1, _v1, 3);
                        _sum4 = vfmaq_laneq_f16(_sum4, _p1, _v1, 4);
                        _sum5 = vfmaq_laneq_f16(_sum5, _p1, _v1, 5);
                        _sum6 = vfmaq_laneq_f16(_sum6, _p1, _v1, 6);
                        _sum7 = vfmaq_laneq_f16(_sum7, _p1, _v1, 7);
#endif // NCNN_GNU_INLINE_ASM
                        pP += 16;
                        pV += value_dim * 2;
                    }
                    if (j < max_kk)
                    {
                        float16x8_t _p = vld1q_f16(pP);
                        float16x8_t _v = vld1q_f16(pV);
                        _sum0 = vfmaq_laneq_f16(_sum0, _p, _v, 0);
                        _sum1 = vfmaq_laneq_f16(_sum1, _p, _v, 1);
                        _sum2 = vfmaq_laneq_f16(_sum2, _p, _v, 2);
                        _sum3 = vfmaq_laneq_f16(_sum3, _p, _v, 3);
                        _sum4 = vfmaq_laneq_f16(_sum4, _p, _v, 4);
                        _sum5 = vfmaq_laneq_f16(_sum5, _p, _v, 5);
                        _sum6 = vfmaq_laneq_f16(_sum6, _p, _v, 6);
                        _sum7 = vfmaq_laneq_f16(_sum7, _p, _v, 7);
                    }

                    float* ptr = outT + d * 8;
                    float32x4_t _s0 = vcvt_f32_f16(vget_low_f16(_sum0));
                    float32x4_t _s1 = vcvt_f32_f16(vget_high_f16(_sum0));
                    float32x4_t _s2 = vcvt_f32_f16(vget_low_f16(_sum1));
                    float32x4_t _s3 = vcvt_f32_f16(vget_high_f16(_sum1));
                    float32x4_t _s4 = vcvt_f32_f16(vget_low_f16(_sum2));
                    float32x4_t _s5 = vcvt_f32_f16(vget_high_f16(_sum2));
                    float32x4_t _s6 = vcvt_f32_f16(vget_low_f16(_sum3));
                    float32x4_t _s7 = vcvt_f32_f16(vget_high_f16(_sum3));
                    float32x4_t _s8 = vcvt_f32_f16(vget_low_f16(_sum4));
                    float32x4_t _s9 = vcvt_f32_f16(vget_high_f16(_sum4));
                    float32x4_t _s10 = vcvt_f32_f16(vget_low_f16(_sum5));
                    float32x4_t _s11 = vcvt_f32_f16(vget_high_f16(_sum5));
                    float32x4_t _s12 = vcvt_f32_f16(vget_low_f16(_sum6));
                    float32x4_t _s13 = vcvt_f32_f16(vget_high_f16(_sum6));
                    float32x4_t _s14 = vcvt_f32_f16(vget_low_f16(_sum7));
                    float32x4_t _s15 = vcvt_f32_f16(vget_high_f16(_sum7));
                    if (n != 0 || k != 0)
                    {
                        _s0 = vfmaq_f32(vmulq_f32(_s0, _beta0), vld1q_f32(ptr), _alpha0);
                        _s1 = vfmaq_f32(vmulq_f32(_s1, _beta1), vld1q_f32(ptr + 4), _alpha1);
                        _s2 = vfmaq_f32(vmulq_f32(_s2, _beta0), vld1q_f32(ptr + 8), _alpha0);
                        _s3 = vfmaq_f32(vmulq_f32(_s3, _beta1), vld1q_f32(ptr + 12), _alpha1);
                        _s4 = vfmaq_f32(vmulq_f32(_s4, _beta0), vld1q_f32(ptr + 16), _alpha0);
                        _s5 = vfmaq_f32(vmulq_f32(_s5, _beta1), vld1q_f32(ptr + 20), _alpha1);
                        _s6 = vfmaq_f32(vmulq_f32(_s6, _beta0), vld1q_f32(ptr + 24), _alpha0);
                        _s7 = vfmaq_f32(vmulq_f32(_s7, _beta1), vld1q_f32(ptr + 28), _alpha1);
                        _s8 = vfmaq_f32(vmulq_f32(_s8, _beta0), vld1q_f32(ptr + 32), _alpha0);
                        _s9 = vfmaq_f32(vmulq_f32(_s9, _beta1), vld1q_f32(ptr + 36), _alpha1);
                        _s10 = vfmaq_f32(vmulq_f32(_s10, _beta0), vld1q_f32(ptr + 40), _alpha0);
                        _s11 = vfmaq_f32(vmulq_f32(_s11, _beta1), vld1q_f32(ptr + 44), _alpha1);
                        _s12 = vfmaq_f32(vmulq_f32(_s12, _beta0), vld1q_f32(ptr + 48), _alpha0);
                        _s13 = vfmaq_f32(vmulq_f32(_s13, _beta1), vld1q_f32(ptr + 52), _alpha1);
                        _s14 = vfmaq_f32(vmulq_f32(_s14, _beta0), vld1q_f32(ptr + 56), _alpha0);
                        _s15 = vfmaq_f32(vmulq_f32(_s15, _beta1), vld1q_f32(ptr + 60), _alpha1);
                    }
                    vst1q_f32(ptr, _s0);
                    vst1q_f32(ptr + 4, _s1);
                    vst1q_f32(ptr + 8, _s2);
                    vst1q_f32(ptr + 12, _s3);
                    vst1q_f32(ptr + 16, _s4);
                    vst1q_f32(ptr + 20, _s5);
                    vst1q_f32(ptr + 24, _s6);
                    vst1q_f32(ptr + 28, _s7);
                    vst1q_f32(ptr + 32, _s8);
                    vst1q_f32(ptr + 36, _s9);
                    vst1q_f32(ptr + 40, _s10);
                    vst1q_f32(ptr + 44, _s11);
                    vst1q_f32(ptr + 48, _s12);
                    vst1q_f32(ptr + 52, _s13);
                    vst1q_f32(ptr + 56, _s14);
                    vst1q_f32(ptr + 60, _s15);
                }
                for (; d < value_dim; d++)
                {
                    const __fp16* pP = pT + k * 8;
                    const __fp16* pV = vptr + (size_t)k * value_dim + d;
                    float16x8_t _sum0 = vdupq_n_f16(0.f);
                    for (int j = 0; j < max_kk; j++)
                    {
                        _sum0 = vfmaq_n_f16(_sum0, vld1q_f16(pP), pV[j * value_dim]);
                        pP += 8;
                    }

                    float* ptr = outT + d * 8;
                    float32x4_t _s0 = vcvt_f32_f16(vget_low_f16(_sum0));
                    float32x4_t _s1 = vcvt_f32_f16(vget_high_f16(_sum0));
                    if (n != 0 || k != 0)
                    {
                        _s0 = vfmaq_f32(vmulq_f32(_s0, _beta0), vld1q_f32(ptr), _alpha0);
                        _s1 = vfmaq_f32(vmulq_f32(_s1, _beta1), vld1q_f32(ptr + 4), _alpha1);
                    }
                    vst1q_f32(ptr, _s0);
                    vst1q_f32(ptr + 4, _s1);
                }

                _alpha0 = vdupq_n_f32(1.f);
                _alpha1 = vdupq_n_f32(1.f);
            }
        }
    }

    // normalize and transpose, check for overflow in the fp16 pv sums
    uint16x8_t _valid = vdupq_n_u16(65535);
    const float16x8_t _limit = vdupq_n_f16(65504.f);
    float32x4_t _inv_l0 = vdivq_f32(vdupq_n_f32(1.f), _l0);
    float32x4_t _inv_l1 = vdivq_f32(vdupq_n_f32(1.f), _l1);
    int d = 0;
    for (; d + 7 < value_dim; d += 8)
    {
        const float* ptr = outT + d * 8;
        float16x8_t _r0 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 4), _inv_l1)));
        float16x8_t _r1 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 8), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 12), _inv_l1)));
        float16x8_t _r2 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 16), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 20), _inv_l1)));
        float16x8_t _r3 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 24), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 28), _inv_l1)));
        float16x8_t _r4 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 32), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 36), _inv_l1)));
        float16x8_t _r5 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 40), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 44), _inv_l1)));
        float16x8_t _r6 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 48), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 52), _inv_l1)));
        float16x8_t _r7 = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 56), _inv_l0)), vcvt_f16_f32(vmulq_f32(vld1q_f32(ptr + 60), _inv_l1)));
        _valid = vandq_u16(_valid, vcaleq_f16(_r0, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r1, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r2, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r3, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r4, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r5, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r6, _limit));
        _valid = vandq_u16(_valid, vcaleq_f16(_r7, _limit));
        transpose8x8_ph(_r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7);
        vst1q_f16(outptrs[0] + d, _r0);
        vst1q_f16(outptrs[1] + d, _r1);
        vst1q_f16(outptrs[2] + d, _r2);
        vst1q_f16(outptrs[3] + d, _r3);
        vst1q_f16(outptrs[4] + d, _r4);
        if (max_ii > 5)
            vst1q_f16(outptrs[5] + d, _r5);
        if (max_ii > 6)
            vst1q_f16(outptrs[6] + d, _r6);
        if (max_ii > 7)
            vst1q_f16(outptrs[7] + d, _r7);
    }
    for (; d < value_dim; d++)
    {
        const float* ptr = outT + d * 8;
        float32x4_t _r0 = vmulq_f32(vld1q_f32(ptr), _inv_l0);
        float32x4_t _r1 = vmulq_f32(vld1q_f32(ptr + 4), _inv_l1);
        float16x8_t _r = vcombine_f16(vcvt_f16_f32(_r0), vcvt_f16_f32(_r1));
        _valid = vandq_u16(_valid, vcaleq_f16(_r, _limit));
        __fp16 tmp[8];
        vst1q_f16(tmp, _r);
        for (int ii = 0; ii < max_ii; ii++)
            outptrs[ii][d] = tmp[ii];
    }

    return vminvq_u16(_valid) != 0;
}
