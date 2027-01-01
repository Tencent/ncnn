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
#if __loongarch_asx
            const __m256i _abs_mask = __lasx_xvreplgr2vr_w(0x7fffffff);
            __m256 _absmax = (__m256)__lasx_xvldi(0);
            for (int kk = 0; kk < max_kk; kk += 8)
                _absmax = __lasx_xvfmax_s(_absmax, (__m256)__lasx_xvand_v(__lasx_xvld(ptr + kk, 0), _abs_mask));
            absmax = __lasx_reduce_fmax_s(_absmax);
#elif __loongarch_sx
            const __m128i _abs_mask = __lsx_vreplgr2vr_w(0x7fffffff);
            __m128 _absmax = (__m128)__lsx_vldi(0);
            for (int kk = 0; kk < max_kk; kk += 4)
                _absmax = __lsx_vfmax_s(_absmax, (__m128)__lsx_vand_v(__lsx_vld(ptr + kk, 0), _abs_mask));
            absmax = __lsx_reduce_fmax_s(_absmax);
#else
            for (int kk = 0; kk < max_kk; kk++)
                absmax = std::max(absmax, fabsf(ptr[kk]));
#endif // __loongarch_asx

            const float scale = absmax <= 3.7322e-37f ? 0.f : 127.f / absmax;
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
#if __loongarch_sx
                    __m128i _q = __lsx_vld(q, 0);
                    __m128i _s = __lsx_vhaddw_h_b(_q, _q);
                    sum += __lsx_reduce_add_w(__lsx_vhaddw_w_h(_s, _s));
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
    int i = 0;
#if __loongarch_asx
    for (; i + 7 < M; i += 8)
    {
        const float* descales = B_descales.row(j);
        const unsigned char* ptr = B.row<const unsigned char>(j);
        const signed char* pA = A_int8.row<const signed char>(i);
        const float* pA_descales = A_descales.row(i);
        float sum[8];

        __m256 _sum = (__m256)__lasx_xvldi(0);
        if (weight_bits == 4)
        {
            const unsigned char* scales = B_rel_scales.row<const unsigned char>(j);
            for (int k = 0; k < K; k += 32)
            {
                const int g = k / 256;
                const float* ad = pA_descales + g * 8;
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
                    __m256i _a = __lasx_xvld(pA + t * 8, 0);
                    __m256i _b = __lasx_xvreplgr2vr_w(v);
                    __m256i _s = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(_a, _b), _a, _b);
                    _dot = __lasx_xvadd_w(_dot, __lasx_xvhaddw_w_h(_s, _s));
                }
                const int* sums = A_sums.row<const int>(i) + k / 32 * 8;
                __m256i _asum = __lasx_xvld(sums, 0);
                __m256 _v = __lasx_xvfsub_s(__lasx_xvfmul_s(__lasx_xvffint_s_w(_dot), __lasx_xvreplfr2vr_s(d)), __lasx_xvfmul_s(__lasx_xvffint_s_w(_asum), __lasx_xvreplfr2vr_s(m)));
                _sum = __lasx_xvfmadd_s(_v, (__m256)__lasx_xvld(ad, 0), _sum);
                pA += 32 * 8;
                ptr += 16;
            }
        }
        else
        {
            const signed char* scales = B_rel_scales.row<const signed char>(j);
            for (int k = 0; k < K; k += 16)
            {
                const int g = k / 256;
                const float* ad = pA_descales + g * 8;
                const float d = descales[g] * *scales++;
                signed char b[16];
                unpack_int6x16(ptr, b);

                __m256i _dot = __lasx_xvldi(0);
                for (int t = 0; t < 16; t += 4)
                {
                    int v;
                    memcpy(&v, b + t, 4);
                    __m256i _a = __lasx_xvld(pA + t * 8, 0);
                    __m256i _b = __lasx_xvreplgr2vr_w(v);
                    __m256i _s = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(_a, _b), _a, _b);
                    _dot = __lasx_xvadd_w(_dot, __lasx_xvhaddw_w_h(_s, _s));
                }
                __m256 _v = __lasx_xvfmul_s(__lasx_xvffint_s_w(_dot), __lasx_xvreplfr2vr_s(d));
                _sum = __lasx_xvfmadd_s(_v, (__m256)__lasx_xvld(ad, 0), _sum);
                pA += 16 * 8;
                ptr += 12;
            }
        }
        __lasx_xvst((__m256i)_sum, sum, 0);

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 8, j, output_transpose, alpha, beta);
    }
#endif // __loongarch_asx
#if __loongarch_sx
    for (; i + 3 < M; i += 4)
    {
        const float* descales = B_descales.row(j);
        const unsigned char* ptr = B.row<const unsigned char>(j);
        const signed char* pA = A_int8.row<const signed char>(i);
        const float* pA_descales = A_descales.row(i);
        float sum[4];

        __m128 _sum = (__m128)__lsx_vldi(0);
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
                    __m128i _a = __lsx_vld(pA + t * 4, 0);
                    __m128i _b = __lsx_vreplgr2vr_w(v);
                    __m128i _s = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a, _b), _a, _b);
                    _dot = __lsx_vadd_w(_dot, __lsx_vhaddw_w_h(_s, _s));
                }
                const int* sums = A_sums.row<const int>(i) + k / 32 * 4;
                __m128i _asum = __lsx_vld(sums, 0);
                __m128 _v = __lsx_vfsub_s(__lsx_vfmul_s(__lsx_vffint_s_w(_dot), __lsx_vreplfr2vr_s(d)), __lsx_vfmul_s(__lsx_vffint_s_w(_asum), __lsx_vreplfr2vr_s(m)));
                _sum = __lsx_vfmadd_s(_v, (__m128)__lsx_vld(ad, 0), _sum);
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

                __m128i _dot = __lsx_vldi(0);
                for (int t = 0; t < 16; t += 4)
                {
                    int v;
                    memcpy(&v, b + t, 4);
                    __m128i _a = __lsx_vld(pA + t * 4, 0);
                    __m128i _b = __lsx_vreplgr2vr_w(v);
                    __m128i _s = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a, _b), _a, _b);
                    _dot = __lsx_vadd_w(_dot, __lsx_vhaddw_w_h(_s, _s));
                }
                __m128 _v = __lsx_vfmul_s(__lsx_vffint_s_w(_dot), __lsx_vreplfr2vr_s(d));
                _sum = __lsx_vfmadd_s(_v, (__m128)__lsx_vld(ad, 0), _sum);
                pA += 16 * 4;
                ptr += 12;
            }
        }
        __lsx_vst((__m128i)_sum, sum, 0);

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
                __m128i _sum0 = __lsx_vldi(0);
                int sum_m0 = 0;
                __m128i _sum1 = __lsx_vldi(0);
                int sum_m1 = 0;
                for (int kk = 0; kk < max_kk; kk += 32)
                {
                    __m128i _p = __lsx_vld(ptr, 0);
                    __m128i _lo = __lsx_vandi_b(_p, 15);
                    __m128i _hi = __lsx_vsrli_b(_p, 4);
                    __m128i _b0 = __lsx_vilvl_b(_hi, _lo);
                    __m128i _b1 = __lsx_vilvh_b(_hi, _lo);
                    __m128i _a00 = __lsx_vld(pA0 + kk, 0);
                    __m128i _a01 = __lsx_vld(pA0 + kk, 16);
                    __m128i _s0 = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a00, _b0), _a00, _b0);
                    _s0 = __lsx_vmaddwod_h_b(__lsx_vmaddwev_h_b(_s0, _a01, _b1), _a01, _b1);
                    _sum0 = __lsx_vmadd_w(_sum0, __lsx_vhaddw_w_h(_s0, _s0), __lsx_vreplgr2vr_w(scales[0]));
                    sum_m0 += sums0[kk / 32] * scales[1];
                    __m128i _a10 = __lsx_vld(pA1 + kk, 0);
                    __m128i _a11 = __lsx_vld(pA1 + kk, 16);
                    __m128i _s1 = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a10, _b0), _a10, _b0);
                    _s1 = __lsx_vmaddwod_h_b(__lsx_vmaddwev_h_b(_s1, _a11, _b1), _a11, _b1);
                    _sum1 = __lsx_vmadd_w(_sum1, __lsx_vhaddw_w_h(_s1, _s1), __lsx_vreplgr2vr_w(scales[0]));
                    sum_m1 += sums1[kk / 32] * scales[1];
                    scales += 2;
                    ptr += 16;
                }
                const int sum_d0 = __lsx_reduce_add_w(_sum0);
                const int sum_d1 = __lsx_reduce_add_w(_sum1);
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
                __m128i _sum0 = __lsx_vldi(0);
                __m128i _sum1 = __lsx_vldi(0);
                for (int kk = 0; kk < max_kk; kk += 16)
                {
                    signed char b[16];
                    unpack_int6x16(ptr, b);
                    __m128i _b = __lsx_vld(b, 0);
                    __m128i _scale = __lsx_vreplgr2vr_w(*scales++);
                    __m128i _a0 = __lsx_vld(pA0 + kk, 0);
                    __m128i _s0 = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a0, _b), _a0, _b);
                    _sum0 = __lsx_vmadd_w(_sum0, __lsx_vhaddw_w_h(_s0, _s0), _scale);
                    __m128i _a1 = __lsx_vld(pA1 + kk, 0);
                    __m128i _s1 = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a1, _b), _a1, _b);
                    _sum1 = __lsx_vmadd_w(_sum1, __lsx_vhaddw_w_h(_s1, _s1), _scale);
                    ptr += 12;
                }
                const int sum_d0 = __lsx_reduce_add_w(_sum0);
                const int sum_d1 = __lsx_reduce_add_w(_sum1);
                sum[0] += sum_d0 * descales[0] * *pA_descales0++;
                pA0 += max_kk;
                sum[1] += sum_d1 * descales[0] * *pA_descales1++;
                pA1 += max_kk;
                descales++;
            }
        }

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 2, j, output_transpose, alpha, beta);
    }
#endif // __loongarch_sx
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
            for (int k = 0; k < K; k += 256)
            {
                const int max_kk = std::min(K - k, 256);
#if __loongarch_sx
                __m128i _sum = __lsx_vldi(0);
#else
                int sum_d = 0;
#endif
                for (int kk = 0; kk < max_kk; kk += 16)
                {
                    signed char b[16];
                    unpack_int6x16(ptr, b);
#if __loongarch_sx
                    __m128i _b = __lsx_vld(b, 0);
                    __m128i _scale = __lsx_vreplgr2vr_w(*scales++);
                    __m128i _a = __lsx_vld(pA + kk, 0);
                    __m128i _s = __lsx_vmaddwod_h_b(__lsx_vmulwev_h_b(_a, _b), _a, _b);
                    _sum = __lsx_vmadd_w(_sum, __lsx_vhaddw_w_h(_s, _s), _scale);
#else
                    int dot = 0;
                    for (int t = 0; t < 16; t++)
                        dot += pA[kk + t] * b[t];
                    sum_d += dot * *scales++;
#endif
                    ptr += 12;
                }
#if __loongarch_sx
                const int sum_d = __lsx_reduce_add_w(_sum);
#endif
                sum[0] += sum_d * descales[0] * *pA_descales++;
                pA += max_kk;
                descales++;
            }
        }

        unpack_output_k_quant_int8(sum, C, top_blob, broadcast_type_C, i, 1, j, output_transpose, alpha, beta);
    }
}
