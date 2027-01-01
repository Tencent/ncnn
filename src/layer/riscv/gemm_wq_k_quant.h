// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static inline void unpack_int6x16(const unsigned char* ptr, signed char* outptr)
{
#if __riscv_vector
    const size_t vl = 16;
    vuint8m1_t _p = __riscv_vle8_v_u8m1(ptr, 12);
    vuint8m1_t _bit = __riscv_vmul_vx_u8m1(__riscv_vid_v_u8m1(vl), 6, vl);
    vuint8m1_t _idx = __riscv_vsrl_vx_u8m1(_bit, 3, vl);
    vuint8m1_t _shift = __riscv_vand_vx_u8m1(_bit, 7, vl);
    vuint8m1_t _lo = __riscv_vrgather_vv_u8m1(_p, _idx, vl);
    vuint8m1_t _hi = __riscv_vrgather_vv_u8m1(_p, __riscv_vadd_vx_u8m1(_idx, 1, vl), vl);
    vuint8m1_t _q = __riscv_vor_vv_u8m1(__riscv_vsrl_vv_u8m1(_lo, _shift, vl), __riscv_vsll_vv_u8m1(_hi, __riscv_vrsub_vx_u8m1(_shift, 8, vl), vl), vl);
    _q = __riscv_vmerge_vvm_u8m1(_q, _lo, __riscv_vmseq_vx_u8m1_b8(_shift, 0, vl), vl);
    __riscv_vse8_v_i8m1(outptr, __riscv_vsra_vx_i8m1(__riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsll_vx_u8m1(_q, 2, vl)), 2, vl), vl);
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
#endif // __riscv_vector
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
#if __riscv_vector
            vfloat32m4_t _absmax = __riscv_vfmv_v_f_f32m4(0.f, 16);
            for (int kk = 0; kk < max_kk; kk += 16)
                _absmax = __riscv_vfmax_vv_f32m4(_absmax, __riscv_vfabs_v_f32m4(__riscv_vle32_v_f32m4(ptr + kk, 16), 16), 16);
            absmax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(_absmax, __riscv_vfmv_s_f_f32m1(0.f, 1), 16));
#else
            for (int kk = 0; kk < max_kk; kk++)
                absmax = std::max(absmax, fabsf(ptr[kk]));
#endif // __riscv_vector

            const float scale = absmax <= 3.7322e-37f ? 0.f : 127.f / absmax;
            A_descales.row(i)[k / 256 * rows + r] = absmax / 127.f;
            signed char* outptr = A_int8.row<signed char>(i) + k * rows;

#if __riscv_vector
            vint8m1_t _q0 = __riscv_vmv_v_x_i8m1(0, 16);
#else
            int sum = 0;
#endif
            for (int t = 0; t < max_kk; t += 16)
            {
#if __riscv_vector
                vfloat32m4_t _v = __riscv_vle32_v_f32m4(ptr + t, 16);
                vint8m1_t _q = float2int8(__riscv_vfmul_vf_f32m4(_v, scale, 16), 16);
                if (rows == 1)
                    __riscv_vse8_v_i8m1(outptr + t, _q, 16);
                else
                    __riscv_vsse8_v_i8m1(outptr + t * rows + r, rows, _q, 16);
#else
                signed char* q = outptr + t;
                for (int z = 0; z < 16; z++)
                    q[z] = float2int8(ptr[t + z] * scale);
#endif // __riscv_vector
                if (weight_bits == 4)
                {
#if __riscv_vector
                    if (t % 32 == 0)
                    {
                        _q0 = _q;
                    }
                    else
                    {
                        vint16m2_t _s = __riscv_vwadd_vv_i16m2(_q0, _q, 16);
                        vint32m1_t _sum = __riscv_vwredsum_vs_i16m2_i32m1(_s, __riscv_vmv_v_x_i32m1(0, 1), 16);
                        A_sums.row<int>(i)[(k + t) / 32 * rows + r] = __riscv_vmv_x_s_i32m1_i32(_sum);
                    }
#else
                    for (int z = 0; z < 16; z++)
                        sum += q[z];
                    if (t % 32 == 16)
                    {
                        A_sums.row<int>(i)[(k + t) / 32 * rows + r] = sum;
                        sum = 0;
                    }
#endif // __riscv_vector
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
    int i = 0;
#if __riscv_vector
    const int packn = std::min(16, csrr_vlenb() / 4);
    for (; i + 1 < M; i += packn)
    {
        const int max_ii = std::min(M - i, packn);
        const float* descales = B_descales.row(j);
        const unsigned char* ptr = B.row<const unsigned char>(j);
        const signed char* pA = A_int8.row<const signed char>(i);
        const float* pA_descales = A_descales.row(i);
        float sum[16];

        const size_t vl = __riscv_vsetvl_e32m1(max_ii);
        vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
        if (weight_bits == 4)
        {
            const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
            for (int k = 0; k < K; k += 32)
            {
                const int g = k / 256;
                const float* ad = pA_descales + g * max_ii;
                const float d = descales[g * 2] * scales[0];
                const float m = descales[g * 2 + 1] * scales[1];
                scales += 2;

                vint32m1_t _dot = __riscv_vmv_v_x_i32m1(0, vl);
                for (int t = 0; t < 32; t += 2)
                {
                    const int v = ptr[t / 2];
                    vint32m1_t _a0 = load_int8_i32m1(pA + t * max_ii, vl);
                    vint32m1_t _a1 = load_int8_i32m1(pA + (t + 1) * max_ii, vl);
                    _dot = __riscv_vmacc_vx_i32m1(_dot, v & 15, _a0, vl);
                    _dot = __riscv_vmacc_vx_i32m1(_dot, v >> 4, _a1, vl);
                }
                const int* sums = A_sums.row<const int>(i) + k / 32 * max_ii;
                vint32m1_t _asum = __riscv_vle32_v_i32m1(sums, vl);
                vfloat32m1_t _v = __riscv_vfsub_vv_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(_dot, vl), d, vl), __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(_asum, vl), m, vl), vl);
                _sum = __riscv_vfmacc_vv_f32m1(_sum, _v, __riscv_vle32_v_f32m1(ad, vl), vl);
                pA += 32 * max_ii;
                ptr += 16;
            }
        }
        else
        {
            const signed char* scales = B_rel_scales.row<const signed char>(j);
            for (int k = 0; k < K; k += 16)
            {
                const int g = k / 256;
                const float* ad = pA_descales + g * max_ii;
                const float d = descales[g] * *scales++;
                signed char b[16];
                unpack_int6x16(ptr, b);

                vint32m1_t _dot = __riscv_vmv_v_x_i32m1(0, vl);
                for (int t = 0; t < 16; t++)
                {
                    const int v = b[t];
                    vint32m1_t _a = load_int8_i32m1(pA + t * max_ii, vl);
                    _dot = __riscv_vmacc_vx_i32m1(_dot, v, _a, vl);
                }
                vfloat32m1_t _v = __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(_dot, vl), d, vl);
                _sum = __riscv_vfmacc_vv_f32m1(_sum, _v, __riscv_vle32_v_f32m1(ad, vl), vl);
                pA += 16 * max_ii;
                ptr += 12;
            }
        }
        __riscv_vse32_v_f32m1(sum, _sum, vl);

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, max_ii, j, output_transpose, alpha, beta);
    }
#endif // __riscv_vector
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
#if __riscv_vector
                const size_t vl = __riscv_vsetvl_e8m2(32);
                vint32m8_t _sum = __riscv_vmv_v_x_i32m8(0, vl);
                int sum_m = 0;
                for (int kk = 0; kk < max_kk; kk += 32)
                {
                    vuint8m1_t _p = __riscv_vle8_v_u8m1(ptr, 16);
                    vuint16m2_t _p16 = __riscv_vwaddu_vx_u16m2(_p, 0, 16);
                    vuint16m2_t _b = __riscv_vor_vv_u16m2(__riscv_vand_vx_u16m2(_p16, 15, 16), __riscv_vsll_vx_u16m2(__riscv_vand_vx_u16m2(_p16, 240, 16), 4, 16), 16);
                    vint16m4_t _dot = __riscv_vwmul_vv_i16m4(__riscv_vle8_v_i8m2(pA + kk, vl), __riscv_vreinterpret_v_u8m2_i8m2(__riscv_vreinterpret_v_u16m2_u8m2(_b)), vl);
                    _sum = __riscv_vwmacc_vx_i32m8(_sum, scales[0], _dot, vl);
                    sum_m += sums[kk / 32] * scales[1];
                    scales += 2;
                    ptr += 16;
                }
                vint32m1_t _zero = __riscv_vmv_v_x_i32m1(0, 1);
                const int sum_d = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m8_i32m1(_sum, _zero, vl));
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
#endif // __riscv_vector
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
#if __riscv_vector
                vint32m4_t _sum = __riscv_vmv_v_x_i32m4(0, 16);
#else
                int sum_d = 0;
#endif
                for (int kk = 0; kk < max_kk; kk += 16)
                {
                    signed char b[16];
                    unpack_int6x16(ptr, b);
#if __riscv_vector
                    vint8m1_t _b = __riscv_vle8_v_i8m1(b, 16);
                    vint8m1_t _a = __riscv_vle8_v_i8m1(pA + kk, 16);
                    vint16m2_t _dot = __riscv_vwmul_vv_i16m2(_a, _b, 16);
                    _sum = __riscv_vwmacc_vx_i32m4(_sum, *scales++, _dot, 16);
#else
                    int dot = 0;
                    for (int t = 0; t < 16; t++)
                        dot += pA[kk + t] * b[t];
                    sum_d += dot * *scales++;
#endif
                    ptr += 12;
                }
#if __riscv_vector
                const int sum_d = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m4_i32m1(_sum, __riscv_vmv_v_x_i32m1(0, 1), 16));
#endif
                sum[0] += sum_d * descales[0] * *pA_descales++;
                pA += max_kk;
                descales++;
            }
        }

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 1, j, output_transpose, alpha, beta);
    }
}
