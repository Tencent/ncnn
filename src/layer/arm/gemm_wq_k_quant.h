// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_ARM82DOT && __aarch64__ && !__ARM_FEATURE_DOTPROD
void gemm_transB_k_quant_int8_asimddp(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int j, int M, int K, int weight_bits, int output_transpose, float alpha, float beta);
#endif

static inline void unpack_int6x16(const unsigned char* ptr, signed char* outptr)
{
#if __ARM_NEON
    static const uint8_t index[32] = {0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12};
    static const int16_t mul[8] = {1024, 16, 64, 256, 1024, 16, 64, 256};
    uint8x8x2_t _p;
    _p.val[0] = vld1_u8(ptr);
    _p.val[1] = vreinterpret_u8_u32(vld1_dup_u32((const unsigned int*)(ptr + 8)));
    int16x8_t _x = vreinterpretq_s16_u8(vcombine_u8(vtbl2_u8(_p, vld1_u8(index)), vtbl2_u8(_p, vld1_u8(index + 8))));
    int16x8_t _y = vreinterpretq_s16_u8(vcombine_u8(vtbl2_u8(_p, vld1_u8(index + 16)), vtbl2_u8(_p, vld1_u8(index + 24))));
    int16x8_t _mul = vld1q_s16(mul);
    _x = vshrq_n_s16(vmulq_s16(_x, _mul), 10);
    _y = vshrq_n_s16(vmulq_s16(_y, _mul), 10);
    vst1q_s8(outptr, vcombine_s8(vmovn_s16(_x), vmovn_s16(_y)));
#else
    for (int t = 0; t < 16; t += 4)
    {
        const uint32_t v = unpack_int6x4(ptr);
        outptr[t] = (signed char)v;
        outptr[t + 1] = (signed char)(v >> 8);
        outptr[t + 2] = (signed char)(v >> 16);
        outptr[t + 3] = (signed char)(v >> 24);
        ptr += 3;
    }
#endif // __ARM_NEON
}

static inline int dot_k_quant_int8(const signed char* a, const signed char* b, int n)
{
#if __ARM_NEON
    int32x4_t _sum = vdupq_n_s32(0);
    for (int i = 0; i < n; i += 16)
    {
        int8x16_t _a = vld1q_s8(a + i);
        int8x16_t _b = vld1q_s8(b + i);
#if __ARM_FEATURE_DOTPROD
        _sum = vdotq_s32(_sum, _a, _b);
#else
        int16x8_t _s = vmull_s8(vget_low_s8(_a), vget_low_s8(_b));
        _s = vmlal_s8(_s, vget_high_s8(_a), vget_high_s8(_b));
        _sum = vpadalq_s16(_sum, _s);
#endif
    }
#if __aarch64__
    return vaddvq_s32(_sum);
#else
    int32x2_t _s = vadd_s32(vget_low_s32(_sum), vget_high_s32(_sum));
    return vget_lane_s32(vpadd_s32(_s, _s), 0);
#endif
#else
    int sum = 0;
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
#endif
}

static void quantize_A_tile_k_quant_int8(const Mat& A, Mat& A_int8, Mat& A_descales, Mat& A_sums, int i, int rows, int K, int transA, int weight_bits)
{
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
    for (int r = 0; r < rows; r++)
    {
        for (int k = 0; k < K; k += 256)
        {
            const int max_kk = std::min(K - k, 256);
            float tmp[256];
            const float* ptr = tmp;
            if (transA)
            {
                for (int kk = 0; kk < max_kk; kk++)
                    tmp[kk] = A[(k + kk) * A_hstep + i + r];
            }
            else
            {
                ptr = (const float*)A + (i + r) * A_hstep + k;
            }

            float absmax = 0.f;
#if __ARM_NEON
            float32x4_t _absmax = vdupq_n_f32(0.f);
            for (int kk = 0; kk < max_kk; kk += 4)
                _absmax = vmaxq_f32(_absmax, vabsq_f32(vld1q_f32(ptr + kk)));
#if __aarch64__
            absmax = vmaxvq_f32(_absmax);
#else
            float32x2_t _max = vmax_f32(vget_low_f32(_absmax), vget_high_f32(_absmax));
            absmax = vget_lane_f32(vpmax_f32(_max, _max), 0);
#endif
#else
            for (int kk = 0; kk < max_kk; kk++)
                absmax = std::max(absmax, fabsf(ptr[kk]));
#endif // __ARM_NEON

            const float scale = absmax <= 3.7322e-37f ? 0.f : 127.f / absmax;
            A_descales.row(i)[k / 256 * rows + r] = absmax / 127.f;
            signed char* outptr = A_int8.row<signed char>(i) + k * rows;

            int sum = 0;
            for (int t = 0; t < max_kk; t += 16)
            {
                signed char q[16];
#if __ARM_NEON
                float32x4_t _v0 = vmulq_n_f32(vld1q_f32(ptr + t), scale);
                float32x4_t _v1 = vmulq_n_f32(vld1q_f32(ptr + t + 4), scale);
                float32x4_t _v2 = vmulq_n_f32(vld1q_f32(ptr + t + 8), scale);
                float32x4_t _v3 = vmulq_n_f32(vld1q_f32(ptr + t + 12), scale);
                vst1_s8(q, float2int8(_v0, _v1));
                vst1_s8(q + 8, float2int8(_v2, _v3));
#else
                for (int z = 0; z < 16; z++)
                    q[z] = float2int8(ptr[t + z] * scale);
#endif // __ARM_NEON
                if (rows == 1)
                {
                    memcpy(outptr + t, q, 16);
                }
                else
                {
                    for (int z = 0; z < 16; z += 4)
                        memcpy(outptr + (t + z) * rows + r * 4, q + z, 4);
                }
                if (weight_bits == 4)
                {
#if __ARM_NEON
                    int32x4_t _s = vpaddlq_s16(vpaddlq_s8(vld1q_s8(q)));
#if __aarch64__
                    sum += vaddvq_s32(_s);
#else
                    int32x2_t _s2 = vadd_s32(vget_low_s32(_s), vget_high_s32(_s));
                    sum += vget_lane_s32(vpadd_s32(_s2, _s2), 0);
#endif
#else
                    for (int z = 0; z < 16; z++)
                        sum += q[z];
#endif
                    if (t % 32 == 16)
                    {
                        A_sums.row<int>(i)[(k + t) / 32 * rows + r] = sum;
                        sum = 0;
                    }
                }
            }
        }
    }
}

static inline void unpack_output_k_quant_int8(const float* sum, const Mat& C, Mat& top_blob, int broadcast_type_C, int i, int max_ii, int j, int output_transpose, float alpha, float beta)
{
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;
    for (int ii = 0; ii < max_ii; ii++)
    {
        float c = 0.f;
        if (broadcast_type_C == 0)
            c = C[0];
        if (broadcast_type_C == 1 || broadcast_type_C == 2)
            c = C[i + ii];
        if (broadcast_type_C == 3)
            c = C.row(i + ii)[j];
        if (broadcast_type_C == 4)
            c = C[j];

        const size_t offset = output_transpose ? j * out_hstep + i + ii : (i + ii) * out_hstep + j;
        top_blob[offset] = (sum[ii] + beta * c) * alpha;
    }
}

static void gemm_transB_k_quant_int8(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int j, int M, int K, int weight_bits, int output_transpose, float alpha, float beta)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM82DOT && __aarch64__ && !__ARM_FEATURE_DOTPROD
    if (ncnn::cpu_support_arm_asimddp())
    {
        gemm_transB_k_quant_int8_asimddp(A_int8, A_descales, A_sums, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, j, M, K, weight_bits, output_transpose, alpha, beta);
        return;
    }
#endif

    int i = 0;
#if __ARM_NEON
    for (; i + 3 < M; i += 4)
    {
        const float* descales = B_descales.row(j);
        const unsigned char* ptr = B.row<const unsigned char>(j);
        const signed char* pA = A_int8.row<const signed char>(i);
        const float* pA_descales = A_descales.row(i);
        float sum[4];

        float32x4_t _sum = vdupq_n_f32(0.f);
        if (weight_bits == 4)
        {
            const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
            for (int k = 0; k < K; k += 32)
            {
                const int g = k / 256;
                const float* ad = pA_descales + g * 4;
                const float d = descales[g * 2] * scales[0];
                const float m = descales[g * 2 + 1] * scales[1];
                scales += 2;
                signed char b[32];
                uint8x16_t _p = vld1q_u8(ptr);
                uint8x16_t _lo = vandq_u8(_p, vdupq_n_u8(15));
                uint8x16_t _hi = vshrq_n_u8(_p, 4);
                uint8x16x2_t _b = vzipq_u8(_lo, _hi);
                vst1q_u8((unsigned char*)b, _b.val[0]);
                vst1q_u8((unsigned char*)b + 16, _b.val[1]);

                int32x4_t _dot = vdupq_n_s32(0);
                for (int t = 0; t < 32; t += 4)
                {
                    int v;
                    memcpy(&v, b + t, 4);
                    int8x16_t _a = vld1q_s8(pA + t * 4);
                    int8x16_t _b = vreinterpretq_s8_s32(vdupq_n_s32(v));
#if __ARM_FEATURE_DOTPROD
                    _dot = vdotq_s32(_dot, _a, _b);
#else
                    int16x8_t _s0 = vmull_s8(vget_low_s8(_a), vget_low_s8(_b));
                    int16x8_t _s1 = vmull_s8(vget_high_s8(_a), vget_high_s8(_b));
                    int32x4_t _p0 = vpaddlq_s16(_s0);
                    int32x4_t _p1 = vpaddlq_s16(_s1);
                    _dot = vaddq_s32(_dot, vcombine_s32(vpadd_s32(vget_low_s32(_p0), vget_high_s32(_p0)), vpadd_s32(vget_low_s32(_p1), vget_high_s32(_p1))));
#endif // __ARM_FEATURE_DOTPROD
                }
                const int* sums = A_sums.row<const int>(i) + k / 32 * 4;
                int32x4_t _asum = vld1q_s32(sums);
                float32x4_t _v = vsubq_f32(vmulq_n_f32(vcvtq_f32_s32(_dot), d), vmulq_n_f32(vcvtq_f32_s32(_asum), m));
                _sum = vmlaq_f32(_sum, _v, vld1q_f32(ad));
                pA += 32 * 4;
                ptr += 16;
            }
        }
        else
        {
            const signed char* scales = B_rel_scales.row<const signed char>(j);
            for (int k = 0; k < K; k += 16)
            {
                const int g = k / 256;
                const float* ad = pA_descales + g * 4;
                const float d = descales[g] * *scales++;
                signed char b[16];
                unpack_int6x16(ptr, b);

                int32x4_t _dot = vdupq_n_s32(0);
                for (int t = 0; t < 16; t += 4)
                {
                    int v;
                    memcpy(&v, b + t, 4);
                    int8x16_t _a = vld1q_s8(pA + t * 4);
                    int8x16_t _b = vreinterpretq_s8_s32(vdupq_n_s32(v));
#if __ARM_FEATURE_DOTPROD
                    _dot = vdotq_s32(_dot, _a, _b);
#else
                    int16x8_t _s0 = vmull_s8(vget_low_s8(_a), vget_low_s8(_b));
                    int16x8_t _s1 = vmull_s8(vget_high_s8(_a), vget_high_s8(_b));
                    int32x4_t _p0 = vpaddlq_s16(_s0);
                    int32x4_t _p1 = vpaddlq_s16(_s1);
                    _dot = vaddq_s32(_dot, vcombine_s32(vpadd_s32(vget_low_s32(_p0), vget_high_s32(_p0)), vpadd_s32(vget_low_s32(_p1), vget_high_s32(_p1))));
#endif // __ARM_FEATURE_DOTPROD
                }
                float32x4_t _v = vmulq_n_f32(vcvtq_f32_s32(_dot), d);
                _sum = vmlaq_f32(_sum, _v, vld1q_f32(ad));
                pA += 16 * 4;
                ptr += 12;
            }
        }
        vst1q_f32(sum, _sum);

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 4, j, output_transpose, alpha, beta);
    }
    for (; i + 1 < M; i += 2)
    {
        const float* descales = B_descales.row(j);
        const unsigned char* ptr = B.row<const unsigned char>(j);
        const signed char* pA0 = A_int8.row<const signed char>(i);
        const signed char* pA1 = A_int8.row<const signed char>(i + 1);
        const float* pA_descales0 = A_descales.row(i);
        const float* pA_descales1 = A_descales.row(i + 1);
        float sum[2] = {0.f};

        if (weight_bits == 4)
        {
            const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
            const int* sums0 = A_sums.row<const int>(i);
            const int* sums1 = A_sums.row<const int>(i + 1);
            for (int k = 0; k < K; k += 256)
            {
                const int max_kk = std::min(K - k, 256);
                int32x4_t _sum0 = vdupq_n_s32(0);
                int sum_m0 = 0;
                int32x4_t _sum1 = vdupq_n_s32(0);
                int sum_m1 = 0;
                for (int kk = 0; kk < max_kk; kk += 32)
                {
                    uint8x16_t _p = vld1q_u8(ptr);
                    uint8x16x2_t _b = vzipq_u8(vandq_u8(_p, vdupq_n_u8(15)), vshrq_n_u8(_p, 4));
                    int8x16_t _b0 = vreinterpretq_s8_u8(_b.val[0]);
                    int8x16_t _b1 = vreinterpretq_s8_u8(_b.val[1]);
                    int8x16_t _a00 = vld1q_s8(pA0 + kk);
                    int8x16_t _a01 = vld1q_s8(pA0 + kk + 16);
#if __ARM_FEATURE_DOTPROD
                    int32x4_t _dot0 = vdotq_s32(vdupq_n_s32(0), _a00, _b0);
                    _dot0 = vdotq_s32(_dot0, _a01, _b1);
#else
                    int16x8_t _s0 = vmull_s8(vget_low_s8(_a00), vget_low_s8(_b0));
                    _s0 = vmlal_s8(_s0, vget_high_s8(_a00), vget_high_s8(_b0));
                    _s0 = vmlal_s8(_s0, vget_low_s8(_a01), vget_low_s8(_b1));
                    _s0 = vmlal_s8(_s0, vget_high_s8(_a01), vget_high_s8(_b1));
                    int32x4_t _dot0 = vpaddlq_s16(_s0);
#endif
                    _sum0 = vmlaq_n_s32(_sum0, _dot0, scales[0]);
                    sum_m0 += sums0[kk / 32] * scales[1];
                    int8x16_t _a10 = vld1q_s8(pA1 + kk);
                    int8x16_t _a11 = vld1q_s8(pA1 + kk + 16);
#if __ARM_FEATURE_DOTPROD
                    int32x4_t _dot1 = vdotq_s32(vdupq_n_s32(0), _a10, _b0);
                    _dot1 = vdotq_s32(_dot1, _a11, _b1);
#else
                    int16x8_t _s1 = vmull_s8(vget_low_s8(_a10), vget_low_s8(_b0));
                    _s1 = vmlal_s8(_s1, vget_high_s8(_a10), vget_high_s8(_b0));
                    _s1 = vmlal_s8(_s1, vget_low_s8(_a11), vget_low_s8(_b1));
                    _s1 = vmlal_s8(_s1, vget_high_s8(_a11), vget_high_s8(_b1));
                    int32x4_t _dot1 = vpaddlq_s16(_s1);
#endif
                    _sum1 = vmlaq_n_s32(_sum1, _dot1, scales[0]);
                    sum_m1 += sums1[kk / 32] * scales[1];
                    scales += 2;
                    ptr += 16;
                }
#if __aarch64__
                const int sum_d0 = vaddvq_s32(_sum0);
                const int sum_d1 = vaddvq_s32(_sum1);
#else
                int32x2_t _s0 = vadd_s32(vget_low_s32(_sum0), vget_high_s32(_sum0));
                const int sum_d0 = vget_lane_s32(vpadd_s32(_s0, _s0), 0);
                int32x2_t _s1 = vadd_s32(vget_low_s32(_sum1), vget_high_s32(_sum1));
                const int sum_d1 = vget_lane_s32(vpadd_s32(_s1, _s1), 0);
#endif
                sum[0] += (sum_d0 * descales[0] - sum_m0 * descales[1]) * *pA_descales0++;
                pA0 += max_kk;
                sums0 += max_kk / 32;
                sum[1] += (sum_d1 * descales[0] - sum_m1 * descales[1]) * *pA_descales1++;
                pA1 += max_kk;
                sums1 += max_kk / 32;
                descales += 2;
            }
        }
        else
        {
            const signed char* scales = B_rel_scales.row<const signed char>(j);
            for (int k = 0; k < K; k += 256)
            {
                const int max_kk = std::min(K - k, 256);
                int32x4_t _sum0 = vdupq_n_s32(0);
                int32x4_t _sum1 = vdupq_n_s32(0);
                for (int kk = 0; kk < max_kk; kk += 16)
                {
                    signed char b[16];
                    unpack_int6x16(ptr, b);
                    int8x16_t _b = vld1q_s8(b);
                    const int scale = *scales++;
                    int8x16_t _a0 = vld1q_s8(pA0 + kk);
#if __ARM_FEATURE_DOTPROD
                    int32x4_t _dot0 = vdotq_s32(vdupq_n_s32(0), _a0, _b);
#else
                    int16x8_t _s0 = vmull_s8(vget_low_s8(_a0), vget_low_s8(_b));
                    _s0 = vmlal_s8(_s0, vget_high_s8(_a0), vget_high_s8(_b));
                    int32x4_t _dot0 = vpaddlq_s16(_s0);
#endif
                    _sum0 = vmlaq_n_s32(_sum0, _dot0, scale);
                    int8x16_t _a1 = vld1q_s8(pA1 + kk);
#if __ARM_FEATURE_DOTPROD
                    int32x4_t _dot1 = vdotq_s32(vdupq_n_s32(0), _a1, _b);
#else
                    int16x8_t _s1 = vmull_s8(vget_low_s8(_a1), vget_low_s8(_b));
                    _s1 = vmlal_s8(_s1, vget_high_s8(_a1), vget_high_s8(_b));
                    int32x4_t _dot1 = vpaddlq_s16(_s1);
#endif
                    _sum1 = vmlaq_n_s32(_sum1, _dot1, scale);
                    ptr += 12;
                }
#if __aarch64__
                const int sum_d0 = vaddvq_s32(_sum0);
                const int sum_d1 = vaddvq_s32(_sum1);
#else
                int32x2_t _s0 = vadd_s32(vget_low_s32(_sum0), vget_high_s32(_sum0));
                const int sum_d0 = vget_lane_s32(vpadd_s32(_s0, _s0), 0);
                int32x2_t _s1 = vadd_s32(vget_low_s32(_sum1), vget_high_s32(_sum1));
                const int sum_d1 = vget_lane_s32(vpadd_s32(_s1, _s1), 0);
#endif
                sum[0] += sum_d0 * descales[0] * *pA_descales0++;
                pA0 += max_kk;
                sum[1] += sum_d1 * descales[0] * *pA_descales1++;
                pA1 += max_kk;
                descales++;
            }
        }

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 2, j, output_transpose, alpha, beta);
    }
#endif // __ARM_NEON
    for (; i < M; i++)
    {
        const float* descales = B_descales.row(j);
        const unsigned char* ptr = B.row<const unsigned char>(j);
        const signed char* pA = A_int8.row<const signed char>(i);
        const float* pA_descales = A_descales.row(i);
        float sum[1] = {0.f};

        if (weight_bits == 4)
        {
            const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
            const int* sums = A_sums.row<const int>(i);
            for (int k = 0; k < K; k += 256)
            {
                const int max_kk = std::min(K - k, 256);

                // apply the two shared multipliers once per superblock
#if __ARM_NEON
#if __ARM_FEATURE_DOTPROD
                int32x4_t _sum = vdupq_n_s32(0);
#else
                int sum_d = 0;
#endif // __ARM_FEATURE_DOTPROD
                int sum_m = 0;
                for (int kk = 0; kk < max_kk; kk += 32)
                {
                    signed char b[32];
                    uint8x16_t _p = vld1q_u8(ptr);
                    uint8x16_t _lo = vandq_u8(_p, vdupq_n_u8(15));
                    uint8x16_t _hi = vshrq_n_u8(_p, 4);
                    uint8x16x2_t _b = vzipq_u8(_lo, _hi);
                    vst1q_u8((unsigned char*)b, _b.val[0]);
                    vst1q_u8((unsigned char*)b + 16, _b.val[1]);
#if __ARM_FEATURE_DOTPROD
                    int32x4_t _dot = vdotq_s32(vdupq_n_s32(0), vld1q_s8(pA + kk), vld1q_s8(b));
                    _dot = vdotq_s32(_dot, vld1q_s8(pA + kk + 16), vld1q_s8(b + 16));
                    _sum = vmlaq_n_s32(_sum, _dot, scales[0]);
#else
                    sum_d += dot_k_quant_int8(pA + kk, b, 32) * scales[0];
#endif // __ARM_FEATURE_DOTPROD
                    sum_m += sums[kk / 32] * scales[1];
                    scales += 2;
                    ptr += 16;
                }
#if __ARM_FEATURE_DOTPROD
#if __aarch64__
                const int sum_d = vaddvq_s32(_sum);
#else
                int32x2_t _s = vadd_s32(vget_low_s32(_sum), vget_high_s32(_sum));
                const int sum_d = vget_lane_s32(vpadd_s32(_s, _s), 0);
#endif
#endif // __ARM_FEATURE_DOTPROD
#else
                int sum_d = 0;
                int sum_m = 0;
                for (int kk = 0; kk < max_kk; kk += 32)
                {
                    int dot = 0;
                    for (int t = 0; t < 16; t++)
                    {
                        dot += pA[kk + t * 2] * (ptr[t] & 15);
                        dot += pA[kk + t * 2 + 1] * (ptr[t] >> 4);
                    }
                    sum_d += dot * scales[0];
                    sum_m += sums[kk / 32] * scales[1];
                    scales += 2;
                    ptr += 16;
                }
#endif // __ARM_NEON
                sum[0] += (sum_d * descales[0] - sum_m * descales[1]) * *pA_descales++;
                descales += 2;
                pA += max_kk;
                sums += max_kk / 32;
            }
        }
        else
        {
            const signed char* scales = B_rel_scales.row<const signed char>(j);
            for (int k = 0; k < K; k += 256)
            {
                const int max_kk = std::min(K - k, 256);
#if __ARM_NEON
                int32x4_t _sum = vdupq_n_s32(0);
#else
                int sum_d = 0;
#endif
                for (int kk = 0; kk < max_kk; kk += 16)
                {
                    signed char b[16];
                    unpack_int6x16(ptr, b);
#if __ARM_NEON
                    int8x16_t _b = vld1q_s8(b);
                    const int scale = *scales++;
                    int8x16_t _a = vld1q_s8(pA + kk);
#if __ARM_FEATURE_DOTPROD
                    int32x4_t _dot = vdotq_s32(vdupq_n_s32(0), _a, _b);
#else
                    int16x8_t _s = vmull_s8(vget_low_s8(_a), vget_low_s8(_b));
                    _s = vmlal_s8(_s, vget_high_s8(_a), vget_high_s8(_b));
                    int32x4_t _dot = vpaddlq_s16(_s);
#endif
                    _sum = vmlaq_n_s32(_sum, _dot, scale);
#else
                    int dot = 0;
                    for (int t = 0; t < 16; t++)
                        dot += pA[kk + t] * b[t];
                    sum_d += dot * *scales++;
#endif
                    ptr += 12;
                }
#if __ARM_NEON
#if __aarch64__
                const int sum_d = vaddvq_s32(_sum);
#else
                int32x2_t _s = vadd_s32(vget_low_s32(_sum), vget_high_s32(_sum));
                const int sum_d = vget_lane_s32(vpadd_s32(_s, _s), 0);
#endif
#endif
                sum[0] += sum_d * descales[0] * *pA_descales++;
                pA += max_kk;
                descales++;
            }
        }

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 1, j, output_transpose, alpha, beta);
    }
}
