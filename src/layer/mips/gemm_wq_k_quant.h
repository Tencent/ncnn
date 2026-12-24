// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static inline void unpack_int6x16(const unsigned char* ptr, signed char* outptr)
{
#if __mips_msa
    static const unsigned char index[32] = {0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12};
    static const short mul[8] = {1024, 16, 64, 256, 1024, 16, 64, 256};
    v16i8 _p = __msa_fill_b(0);
    memcpy(&_p, ptr, 12);
    v16i8 _i0 = __msa_ld_b((void*)index, 0);
    v16i8 _i1 = __msa_ld_b((void*)index, 16);
#if __mips_mxu2
    v8i16 _x = (v8i16)_mx128_shufv(_p, _p, __msa_slli_b(_i0, 1));
    v8i16 _y = (v8i16)_mx128_shufv(_p, _p, __msa_slli_b(_i1, 1));
#else
    v8i16 _x = (v8i16)__msa_vshf_b(_i0, _p, _p);
    v8i16 _y = (v8i16)__msa_vshf_b(_i1, _p, _p);
#endif // __mips_mxu2
    v8i16 _mul = (v8i16)__msa_ld_h((void*)mul, 0);
    _x = __msa_srai_h(__msa_mulv_h(_x, _mul), 10);
    _y = __msa_srai_h(__msa_mulv_h(_y, _mul), 10);
    __msa_st_b(__msa_pckev_b((v16i8)_y, (v16i8)_x), outptr, 0);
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
#endif // __mips_msa
}

static inline int dot_k_quant_int8(const signed char* a, const signed char* b, int n)
{
#if __mips_msa
    v4i32 _sum = __msa_fill_w(0);
    for (int i = 0; i < n; i += 16)
    {
        v16i8 _a = __msa_ld_b((void*)(a + i), 0);
        v16i8 _b = __msa_ld_b((void*)(b + i), 0);
        _sum = __msa_dpadd_s_w(_sum, __msa_dotp_s_h(_a, _b), __msa_fill_h(1));
    }
    return __msa_reduce_add_w(_sum);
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
#if __mips_msa
                v4f32 _scale = __msa_fill_w_f32(scale);
                for (int z = 0; z < 16; z += 8)
                {
                    v4f32 _v0 = __msa_fmul_w((v4f32)__msa_ld_w((void*)(ptr + t + z), 0), _scale);
                    v4f32 _v1 = __msa_fmul_w((v4f32)__msa_ld_w((void*)(ptr + t + z), 16), _scale);
                    int64_t v = float2int8(_v0, _v1);
                    memcpy(q + z, &v, 8);
                }
#else
                for (int z = 0; z < 16; z++)
                    q[z] = float2int8(ptr[t + z] * scale);
#endif // __mips_msa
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

static int gemm_BT_mips_k_quant_int8(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits,
                                     int transA, int output_transpose, float alpha, float beta, const Option& opt)
{
#if __mips_msa
    const int packn = 4;
#else
    const int packn = 1;
#endif // __mips_msa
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
            float sum[4];
#if __mips_msa
            if (max_ii == packn)
            {
                v4f32 _sum = __msa_fill_w_f32(0.f);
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
                        signed char b[32];
                        v16i8 _p = __msa_ld_b((void*)ptr, 0);
                        v16i8 _lo = (v16i8)__msa_andi_b((v16u8)_p, 15);
                        v16i8 _hi = __msa_srli_b(_p, 4);
                        __msa_st_b(__msa_ilvr_b(_hi, _lo), b, 0);
                        __msa_st_b(__msa_ilvl_b(_hi, _lo), b, 16);

                        v4i32 _dot = __msa_fill_w(0);
                        for (int t = 0; t < 32; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            v16i8 _a = __msa_ld_b((void*)(pA + t * packn), 0);
                            v16i8 _b = (v16i8)__msa_fill_w(v);
                            _dot = __msa_dpadd_s_w(_dot, __msa_dotp_s_h(_a, _b), __msa_fill_h(1));
                        }
                        const int* sums = A_sums.row<const int>(i) + k / 32 * packn;
                        v4i32 _asum = __msa_ld_w((void*)sums, 0);
                        v4f32 _v = __msa_fsub_w(__msa_fmul_w(__msa_ffint_s_w(_dot), __msa_fill_w_f32(d)), __msa_fmul_w(__msa_ffint_s_w(_asum), __msa_fill_w_f32(m)));
                        _sum = __msa_fmadd_w(_sum, _v, (v4f32)__msa_ld_w((void*)ad, 0));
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

                        v4i32 _dot = __msa_fill_w(0);
                        for (int t = 0; t < 16; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            v16i8 _a = __msa_ld_b((void*)(pA + t * packn), 0);
                            v16i8 _b = (v16i8)__msa_fill_w(v);
                            _dot = __msa_dpadd_s_w(_dot, __msa_dotp_s_h(_a, _b), __msa_fill_h(1));
                        }
                        v4f32 _v = __msa_fmul_w(__msa_ffint_s_w(_dot), __msa_fill_w_f32(d));
                        _sum = __msa_fmadd_w(_sum, _v, (v4f32)__msa_ld_w((void*)ad, 0));
                        pA += 16 * packn;
                        ptr += 12;
                    }
                }
                __msa_st_w((v4i32)_sum, sum, 0);
            }
            else
#endif // __mips_msa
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
#if __mips_msa
                        v4i32 _sum = __msa_fill_w(0);
                        int sum_m = 0;
                        for (int kk = 0; kk < max_kk; kk += 32)
                        {
                            signed char b[32];
                            v16i8 _p = __msa_ld_b((void*)ptr, 0);
                            v16i8 _lo = (v16i8)__msa_andi_b((v16u8)_p, 15);
                            v16i8 _hi = __msa_srli_b(_p, 4);
                            __msa_st_b(__msa_ilvr_b(_hi, _lo), b, 0);
                            __msa_st_b(__msa_ilvl_b(_hi, _lo), b, 16);
                            v8i16 _dot0 = __msa_dotp_s_h(__msa_ld_b((void*)(pA + kk), 0), __msa_ld_b(b, 0));
                            v8i16 _dot1 = __msa_dotp_s_h(__msa_ld_b((void*)(pA + kk + 16), 0), __msa_ld_b(b, 16));
                            _sum = __msa_dpadd_s_w(_sum, __msa_addv_h(_dot0, _dot1), __msa_fill_h(scales[0]));
                            sum_m += sums[kk / 32] * scales[1];
                            scales += 2;
                            ptr += 16;
                        }
                        const int sum_d = __msa_reduce_add_w(_sum);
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
#endif // __mips_msa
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
