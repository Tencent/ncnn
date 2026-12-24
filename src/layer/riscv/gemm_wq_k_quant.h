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

static inline int dot_k_quant_int8(const signed char* a, const signed char* b, int n)
{
#if __riscv_vector
    const size_t vl = __riscv_vsetvl_e8m2(n);
    vint8m2_t _a = __riscv_vle8_v_i8m2(a, vl);
    vint8m2_t _b = __riscv_vle8_v_i8m2(b, vl);
    vint16m4_t _s = __riscv_vwmul_vv_i16m4(_a, _b, vl);
    vint32m1_t _zero = __riscv_vmv_v_x_i32m1(0, 1);
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vwredsum_vs_i16m4_i32m1(_s, _zero, vl));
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
            for (int kk = 0; kk < max_kk; kk++)
                absmax = std::max(absmax, fabsf(ptr[kk]));

            const float scale = absmax == 0.f ? 1.f : 127.f / absmax;
            A_descales.row(i)[k / 256 * rows + r] = absmax / 127.f;
            signed char* outptr = A_int8.row<signed char>(i) + k * rows;

            int sum = 0;
            for (int t = 0; t < max_kk; t += 16)
            {
                signed char q[16];
#if __riscv_vector
                vfloat32m4_t _v = __riscv_vle32_v_f32m4(ptr + t, 16);
                __riscv_vse8_v_i8m1(q, float2int8(__riscv_vfmul_vf_f32m4(_v, scale, 16), 16), 16);
#else
                for (int z = 0; z < 16; z++)
                    q[z] = float2int8(ptr[t + z] * scale);
#endif // __riscv_vector
#if __riscv_vector
                __riscv_vsse8_v_i8m1(outptr + t * rows + r, rows, __riscv_vle8_v_i8m1(q, 16), 16);
#else
                memcpy(outptr + t, q, 16);
#endif // __riscv_vector
                if (weight_bits == 4)
                {
                    for (int z = 0; z < 16; z++)
                        sum += q[z];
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

static int gemm_BT_riscv_k_quant_int8(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits,
                                      int transA, int output_transpose, float alpha, float beta, const Option& opt)
{
#if __riscv_vector
    const int packn = std::min(16, csrr_vlenb() / 4);
#else
    const int packn = 1;
#endif // __riscv_vector
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int N = B.h;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;
    const int blocks = (K - 1) / 256 + 1;

    Mat A_int8(K, M, (size_t)1u, opt.workspace_allocator);
    Mat A_descales(blocks, M, (size_t)4u, opt.workspace_allocator);
    if (A_int8.empty() || A_descales.empty())
        return -100;

    Mat A_sums;
    if (weight_bits == 4)
    {
        A_sums.create(K / 32, M, (size_t)4u, opt.workspace_allocator);
        if (A_sums.empty())
            return -100;
    }

    // interleave activation rows and their scales while quantizing each block
    const int nn_M = (M + packn - 1) / packn;
    const int nT = std::min(opt.num_threads, nn_M);
    #pragma omp parallel for num_threads(nT)
    for (int pp = 0; pp < nn_M; pp++)
    {
        const int i0 = pp * packn;
        const int iend = std::min(i0 + packn, M);
        for (int i = i0; i < iend;)
        {
            const int rows = i + packn <= iend ? packn : 1;
            quantize_A_tile_k_quant_int8(A, A_int8, A_descales, A_sums, i, rows, K, transA, weight_bits);
            i += rows;
        }
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int j = 0; j < N; j++)
    {
        for (int i = 0; i < M;)
        {
            const float* descales = B_descales.row(j);
            const unsigned char* ptr = B.row<const unsigned char>(j);
            const signed char* pA = A_int8.row<const signed char>(i);
            const float* pA_descales = A_descales.row(i);
            const int max_ii = i + packn <= M ? packn : 1;
            float sum[16];
#if __riscv_vector
            if (max_ii == packn)
            {
                const size_t vl = __riscv_vsetvl_e32m1(packn);
                vfloat32m1_t _sum = __riscv_vfmv_v_f_f32m1(0.f, vl);
                if (weight_bits == 4)
                {
                    const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
                    for (int k = 0; k < K; k += 32)
                    {
                        const int g = k / 256;
                        const float* ad = pA_descales + g * packn;
                        const float d = descales[g * 2] * scales[0];
                        const float m = descales[g * 2 + 1] * scales[1];
                        scales += 2;

                        vint32m1_t _dot = __riscv_vmv_v_x_i32m1(0, vl);
                        for (int t = 0; t < 32; t++)
                        {
                            const int v = (ptr[t / 2] >> (t % 2 * 4)) & 15;
                            vint32m1_t _a = load_int8_i32m1(pA + t * packn, vl);
                            _dot = __riscv_vmacc_vx_i32m1(_dot, v, _a, vl);
                        }
                        const int* sums = A_sums.row<const int>(i) + k / 32 * packn;
                        vint32m1_t _asum = __riscv_vle32_v_i32m1(sums, vl);
                        vfloat32m1_t _v = __riscv_vfsub_vv_f32m1(__riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(_dot, vl), d, vl), __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(_asum, vl), m, vl), vl);
                        _sum = __riscv_vfmacc_vv_f32m1(_sum, _v, __riscv_vle32_v_f32m1(ad, vl), vl);
                        pA += 32 * packn;
                        ptr += 16;
                    }
                }
                else
                {
                    const signed char* scales = B_rel_scales.row<const signed char>(j);
                    for (int k = 0; k < K; k += 16)
                    {
                        const int g = k / 256;
                        const float* ad = pA_descales + g * packn;
                        const float d = descales[g] * *scales++;
                        signed char b[16];
                        unpack_int6x16(ptr, b);

                        vint32m1_t _dot = __riscv_vmv_v_x_i32m1(0, vl);
                        for (int t = 0; t < 16; t++)
                        {
                            const int v = b[t];
                            vint32m1_t _a = load_int8_i32m1(pA + t * packn, vl);
                            _dot = __riscv_vmacc_vx_i32m1(_dot, v, _a, vl);
                        }
                        vfloat32m1_t _v = __riscv_vfmul_vf_f32m1(__riscv_vfcvt_f_x_v_f32m1(_dot, vl), d, vl);
                        _sum = __riscv_vfmacc_vv_f32m1(_sum, _v, __riscv_vle32_v_f32m1(ad, vl), vl);
                        pA += 16 * packn;
                        ptr += 12;
                    }
                }
                __riscv_vse32_v_f32m1(sum, _sum, vl);
            }
            else
#endif // __riscv_vector
            {
                sum[0] = 0.f;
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
                    for (int k = 0; k < K; k += 16)
                    {
                        signed char b[16];
                        unpack_int6x16(ptr, b);
                        const float d = descales[k / 256] * *scales++;
                        sum[0] += dot_k_quant_int8(pA + k, b, 16) * d * pA_descales[k / 256];
                        ptr += 12;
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
            i += max_ii;
        }
    }

    return 0;
}
