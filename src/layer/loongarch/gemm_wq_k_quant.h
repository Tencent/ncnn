// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static inline void unpack_int6x16(const unsigned char* ptr, signed char* outptr)
{
#if __loongarch_sx
    static const unsigned char index[32] = {0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12};
    static const short mul[8] = {1024, 16, 64, 256, 1024, 16, 64, 256};
    __m128i _p = __lsx_vldi(0);
    memcpy(&_p, ptr, 12);
    __m128i _x = __lsx_vshuf_b(_p, _p, __lsx_vld(index, 0));
    __m128i _y = __lsx_vshuf_b(_p, _p, __lsx_vld(index, 16));
    __m128i _mul = __lsx_vld(mul, 0);
    _x = __lsx_vsrai_h(__lsx_vmul_h(_x, _mul), 10);
    _y = __lsx_vsrai_h(__lsx_vmul_h(_y, _mul), 10);
    __lsx_vst(__lsx_vpickev_b(_y, _x), outptr, 0);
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
#endif // __loongarch_sx
}

static inline int dot_k_quant_int8(const signed char* a, const signed char* b, int n)
{
#if __loongarch_sx
    __m128i _sum = __lsx_vreplgr2vr_w(0);
    for (int i = 0; i < n; i += 16)
    {
        __m128i _a = __lsx_vld(a + i, 0);
        __m128i _b = __lsx_vld(b + i, 0);
        __m128i _s = __lsx_vmulwev_h_b(_a, _b);
        _s = __lsx_vmaddwod_h_b(_s, _a, _b);
        _sum = __lsx_vadd_w(_sum, __lsx_vhaddw_w_h(_s, _s));
    }
    return __lsx_reduce_add_w(_sum);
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
#if __loongarch_sx
                __m128 _scale = __lsx_vreplfr2vr_s(scale);
                for (int z = 0; z < 16; z += 8)
                {
                    __m128 _v0 = __lsx_vfmul_s((__m128)__lsx_vld(ptr + t + z, 0), _scale);
                    __m128 _v1 = __lsx_vfmul_s((__m128)__lsx_vld(ptr + t + z, 16), _scale);
                    int64_t v = float2int8(_v0, _v1);
                    memcpy(q + z, &v, 8);
                }
#else
                for (int z = 0; z < 16; z++)
                    q[z] = float2int8(ptr[t + z] * scale);
#endif // __loongarch_sx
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

static int gemm_BT_loongarch_k_quant_int8(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits,
        int transA, int output_transpose, float alpha, float beta, const Option& opt)
{
#if __loongarch_asx
    const int packn = 8;
#elif __loongarch_sx
    const int packn = 4;
#else
    const int packn = 1;
#endif // __loongarch_sx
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
            float sum[8];
#if __loongarch_sx
            if (max_ii == packn)
            {
#if __loongarch_asx
                __m256 _sum = (__m256)__lasx_xvldi(0);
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
                        __m128i _p = __lsx_vld(ptr, 0);
                        __m128i _lo = __lsx_vandi_b(_p, 15);
                        __m128i _hi = __lsx_vsrli_b(_p, 4);
                        __lsx_vst(__lsx_vilvl_b(_hi, _lo), b, 0);
                        __lsx_vst(__lsx_vilvh_b(_hi, _lo), b, 16);

                        __m256i _dot = __lasx_xvldi(0);
                        for (int t = 0; t < 32; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            __m256i _a = __lasx_xvld(pA + t * packn, 0);
                            __m256i _b = __lasx_xvreplgr2vr_w(v);
                            __m256i _s = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(_a, _b), _a, _b);
                            _dot = __lasx_xvadd_w(_dot, __lasx_xvhaddw_w_h(_s, _s));
                        }
                        const int* sums = A_sums.row<const int>(i) + k / 32 * packn;
                        __m256i _asum = __lasx_xvld(sums, 0);
                        __m256 _v = __lasx_xvfsub_s(__lasx_xvfmul_s(__lasx_xvffint_s_w(_dot), __lasx_xvreplfr2vr_s(d)), __lasx_xvfmul_s(__lasx_xvffint_s_w(_asum), __lasx_xvreplfr2vr_s(m)));
                        _sum = __lasx_xvfmadd_s(_v, (__m256)__lasx_xvld(ad, 0), _sum);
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

                        __m256i _dot = __lasx_xvldi(0);
                        for (int t = 0; t < 16; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            __m256i _a = __lasx_xvld(pA + t * packn, 0);
                            __m256i _b = __lasx_xvreplgr2vr_w(v);
                            __m256i _s = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(_a, _b), _a, _b);
                            _dot = __lasx_xvadd_w(_dot, __lasx_xvhaddw_w_h(_s, _s));
                        }
                        __m256 _v = __lasx_xvfmul_s(__lasx_xvffint_s_w(_dot), __lasx_xvreplfr2vr_s(d));
                        _sum = __lasx_xvfmadd_s(_v, (__m256)__lasx_xvld(ad, 0), _sum);
                        pA += 16 * packn;
                        ptr += 12;
                    }
                }
                __lasx_xvst((__m256i)_sum, sum, 0);
#else
                __m128 _sum = (__m128)__lsx_vldi(0);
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
                        __m128i _p = __lsx_vld(ptr, 0);
                        __m128i _lo = __lsx_vandi_b(_p, 15);
                        __m128i _hi = __lsx_vsrli_b(_p, 4);
                        __lsx_vst(__lsx_vilvl_b(_hi, _lo), b, 0);
                        __lsx_vst(__lsx_vilvh_b(_hi, _lo), b, 16);

                        __m128i _dot = __lsx_vldi(0);
                        for (int t = 0; t < 32; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            __m128i _a = __lsx_vld(pA + t * packn, 0);
                            __m128i _b = __lsx_vreplgr2vr_w(v);
                            __m128i _s = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a, _b), _a, _b);
                            _dot = __lsx_vadd_w(_dot, __lsx_vhaddw_w_h(_s, _s));
                        }
                        const int* sums = A_sums.row<const int>(i) + k / 32 * packn;
                        __m128i _asum = __lsx_vld(sums, 0);
                        __m128 _v = __lsx_vfsub_s(__lsx_vfmul_s(__lsx_vffint_s_w(_dot), __lsx_vreplfr2vr_s(d)), __lsx_vfmul_s(__lsx_vffint_s_w(_asum), __lsx_vreplfr2vr_s(m)));
                        _sum = __lsx_vfmadd_s(_v, (__m128)__lsx_vld(ad, 0), _sum);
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

                        __m128i _dot = __lsx_vldi(0);
                        for (int t = 0; t < 16; t += 4)
                        {
                            int v;
                            memcpy(&v, b + t, 4);
                            __m128i _a = __lsx_vld(pA + t * packn, 0);
                            __m128i _b = __lsx_vreplgr2vr_w(v);
                            __m128i _s = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a, _b), _a, _b);
                            _dot = __lsx_vadd_w(_dot, __lsx_vhaddw_w_h(_s, _s));
                        }
                        __m128 _v = __lsx_vfmul_s(__lsx_vffint_s_w(_dot), __lsx_vreplfr2vr_s(d));
                        _sum = __lsx_vfmadd_s(_v, (__m128)__lsx_vld(ad, 0), _sum);
                        pA += 16 * packn;
                        ptr += 12;
                    }
                }
                __lsx_vst((__m128i)_sum, sum, 0);
#endif // __loongarch_asx
            }
            else
#endif // __loongarch_sx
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
#if __loongarch_sx
#if __loongarch_asx
                        __m256i _sum = __lasx_xvldi(0);
#else
                        int sum_d = 0;
#endif // __loongarch_asx
                        int sum_m = 0;
                        for (int kk = 0; kk < max_kk; kk += 32)
                        {
                            signed char b[32];
                            __m128i _p = __lsx_vld(ptr, 0);
                            __m128i _lo = __lsx_vandi_b(_p, 15);
                            __m128i _hi = __lsx_vsrli_b(_p, 4);
                            __lsx_vst(__lsx_vilvl_b(_hi, _lo), b, 0);
                            __lsx_vst(__lsx_vilvh_b(_hi, _lo), b, 16);
#if __loongarch_asx
                            __m256i _a = __lasx_xvld(pA + kk, 0);
                            __m256i _b = __lasx_xvld(b, 0);
                            __m256i _s = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(_a, _b), _a, _b);
                            _sum = __lasx_xvmadd_w(_sum, __lasx_xvhaddw_w_h(_s, _s), __lasx_xvreplgr2vr_w(scales[0]));
#else
                            sum_d += dot_k_quant_int8(pA + kk, b, 32) * scales[0];
#endif // __loongarch_asx
                            sum_m += sums[kk / 32] * scales[1];
                            scales += 2;
                            ptr += 16;
                        }
#if __loongarch_asx
                        const int sum_d = __lasx_reduce_add_w(_sum);
#endif // __loongarch_asx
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
#endif // __loongarch_sx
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
