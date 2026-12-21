// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_ARM82DOT && __aarch64__ && !__ARM_FEATURE_DOTPROD
void gemm_transB_k_quant_int8_asimddp(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int weight_bits, int output_transpose, float alpha, float beta, int nT);
#endif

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

static void gemm_transB_k_quant_int8(const Mat& A_int8, const Mat& A_descales, const Mat& A_sums, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int weight_bits, int output_transpose, float alpha, float beta, int nT)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM82DOT && __aarch64__ && !__ARM_FEATURE_DOTPROD
    if (ncnn::cpu_support_arm_asimddp())
    {
        gemm_transB_k_quant_int8_asimddp(A_int8, A_descales, A_sums, B, B_descales, B_rel_scales, C, top_blob, broadcast_type_C, weight_bits, output_transpose, alpha, beta, nT);
        return;
    }
#endif

    const int M = A_int8.h;
    const int N = B.h;
    const int K = A_int8.w;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

    #pragma omp parallel for num_threads(nT)
    for (int j = 0; j < N; j++)
    {
        const float* descales = B_descales.row(j);
        for (int i = 0; i < M; i += 8)
        {
            const int max_ii = std::min(M - i, 8);
            float sum[8] = {0.f};
            const unsigned char* ptr = B.row<const unsigned char>(j);
            if (weight_bits == 4)
            {
                const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                for (int k = 0; k < K; k += 32)
                {
                    const int g = k / 256;
                    const float d = descales[g * 2] * scales[0];
                    const float m = descales[g * 2 + 1] * scales[1];
                    scales += 2;

                    signed char b[32];
#if __ARM_NEON
                    uint8x16_t _p = vld1q_u8(ptr);
                    uint8x16_t _lo = vandq_u8(_p, vdupq_n_u8(15));
                    uint8x16_t _hi = vshrq_n_u8(_p, 4);
                    uint8x16x2_t _b = vzipq_u8(_lo, _hi);
                    vst1q_u8((unsigned char*)b, _b.val[0]);
                    vst1q_u8((unsigned char*)b + 16, _b.val[1]);
#else
                    for (int t = 0; t < 16; t++)
                    {
                        b[t * 2] = ptr[t] & 15;
                        b[t * 2 + 1] = ptr[t] >> 4;
                    }
#endif
                    ptr += 16;
                    for (int ii = 0; ii < max_ii; ii++)
                    {
                        const signed char* pA = A_int8.row<const signed char>(i + ii) + k;
                        const int asum = A_sums.row<const int>(i + ii)[k / 32];
                        sum[ii] += (dot_k_quant_int8(pA, b, 32) * d - asum * m) * A_descales.row(i + ii)[g];
                    }
                }
            }
            else
            {
                const signed char* scales = B_rel_scales.row<const signed char>(j);
                for (int k = 0; k < K; k += 16)
                {
                    const int g = k / 256;
                    const float d = descales[g] * *scales++;

                    signed char b[16];
                    for (int t = 0; t < 16; t += 4)
                    {
                        const uint32_t v = unpack_int6x4(ptr);
                        b[t] = (signed char)v;
                        b[t + 1] = (signed char)(v >> 8);
                        b[t + 2] = (signed char)(v >> 16);
                        b[t + 3] = (signed char)(v >> 24);
                        ptr += 3;
                    }
                    for (int ii = 0; ii < max_ii; ii++)
                    {
                        const signed char* pA = A_int8.row<const signed char>(i + ii) + k;
                        sum[ii] += dot_k_quant_int8(pA, b, 16) * d * A_descales.row(i + ii)[g];
                    }
                }
            }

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
    }
}
