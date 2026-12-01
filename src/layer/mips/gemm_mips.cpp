// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_mips.h"

#if __mips_msa
#include <msa.h>
#endif // __mips_msa
#include "mips_usability.h"
#if __mips_loongson_mmi
#include "loongson_mmi.h"
#endif // __mips_loongson_mmi

#include "cpu.h"

namespace ncnn {

#if NCNN_BF16
#include "gemm_bf16s.h"
#endif

#if NCNN_INT8
#include "gemm_int8.h"
#endif

Gemm_mips::Gemm_mips()
{
#if __mips_msa
    support_packing = true;
#endif // __mips_msa

#if NCNN_BF16
    support_bf16_storage = true;
#endif

    nT = 0;
#if NCNN_WEIGHT_QUANT
    BT_data_panel_width = 0;
#endif
}

static int resolve_broadcast_type_C(const Mat& C, int M, int N)
{
    int broadcast_type_C = 0;

    if (C.dims == 1 && C.w == 1)
        broadcast_type_C = 0;
    if (C.dims == 1 && C.w * C.elempack == M)
        broadcast_type_C = 1;
    if (C.dims == 1 && C.w * C.elempack == N)
        broadcast_type_C = 4;
    if (C.dims == 2 && C.w == 1 && C.h * C.elempack == M)
        broadcast_type_C = 2;
    if (C.dims == 2 && C.w == N && C.h * C.elempack == M)
        broadcast_type_C = 3;
    if (C.dims == 2 && C.w == N && C.h * C.elempack == 1)
        broadcast_type_C = 4;

    return broadcast_type_C;
}

static void pack_A_tile(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk)
{
#if __mips_msa
    const int elempack = A.elempack;
#endif
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;

    float* pp = AT;

    int ii = 0;
#if __mips_msa
    for (; ii + 7 < max_ii; ii += 8)
    {
        if (elempack == 8)
        {
            const int i_pack = (i + ii) / 8;
            const float* p0 = (const float*)A + (size_t)i_pack * A_hstep * 8 + k * 8;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + 32);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                __msa_st_w(__msa_ld_w(p0 + 4, 0), pp + 4, 0);
                pp += 8;
                p0 += 8;
            }
        }
        if (elempack == 4)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k * 4;
            const float* p1 = (const float*)A + (i + ii + 4) * A_hstep + k * 4;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + 16);
                __builtin_prefetch(p1 + 16);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                __msa_st_w(__msa_ld_w(p1, 0), pp + 4, 0);
                pp += 8;
                p0 += 4;
                p1 += 4;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k;
            const float* p1 = (const float*)A + (i + ii + 1) * A_hstep + k;
            const float* p2 = (const float*)A + (i + ii + 2) * A_hstep + k;
            const float* p3 = (const float*)A + (i + ii + 3) * A_hstep + k;
            const float* p4 = (const float*)A + (i + ii + 4) * A_hstep + k;
            const float* p5 = (const float*)A + (i + ii + 5) * A_hstep + k;
            const float* p6 = (const float*)A + (i + ii + 6) * A_hstep + k;
            const float* p7 = (const float*)A + (i + ii + 7) * A_hstep + k;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + 16);
                __builtin_prefetch(p1 + 16);
                __builtin_prefetch(p2 + 16);
                __builtin_prefetch(p3 + 16);
                __builtin_prefetch(p4 + 16);
                __builtin_prefetch(p5 + 16);
                __builtin_prefetch(p6 + 16);
                __builtin_prefetch(p7 + 16);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p1, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p2, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p3, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                v4f32 _r4 = (v4f32)__msa_ld_w(p4, 0);
                v4f32 _r5 = (v4f32)__msa_ld_w(p5, 0);
                v4f32 _r6 = (v4f32)__msa_ld_w(p6, 0);
                v4f32 _r7 = (v4f32)__msa_ld_w(p7, 0);
                transpose4x4_ps(_r4, _r5, _r6, _r7);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r4, pp + 4, 0);
                __msa_st_w((v4i32)_r1, pp + 8, 0);
                __msa_st_w((v4i32)_r5, pp + 12, 0);
                __msa_st_w((v4i32)_r2, pp + 16, 0);
                __msa_st_w((v4i32)_r6, pp + 20, 0);
                __msa_st_w((v4i32)_r3, pp + 24, 0);
                __msa_st_w((v4i32)_r7, pp + 28, 0);
                pp += 32;
                p0 += 4;
                p1 += 4;
                p2 += 4;
                p3 += 4;
                p4 += 4;
                p5 += 4;
                p6 += 4;
                p7 += 4;
            }
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp[2] = p2[0];
                pp[3] = p3[0];
                pp[4] = p4[0];
                pp[5] = p5[0];
                pp[6] = p6[0];
                pp[7] = p7[0];
                pp += 8;
                p0++;
                p1++;
                p2++;
                p3++;
                p4++;
                p5++;
                p6++;
                p7++;
            }
        }
    }
#endif // __mips_msa

#if __mips_msa
    for (; ii + 3 < max_ii; ii += 4)
    {
        if (elempack == 4)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k * 4;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + 16);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                pp += 4;
                p0 += 4;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k;
            const float* p1 = (const float*)A + (i + ii + 1) * A_hstep + k;
            const float* p2 = (const float*)A + (i + ii + 2) * A_hstep + k;
            const float* p3 = (const float*)A + (i + ii + 3) * A_hstep + k;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + 16);
                __builtin_prefetch(p1 + 16);
                __builtin_prefetch(p2 + 16);
                __builtin_prefetch(p3 + 16);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p1, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p2, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p3, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r1, pp + 4, 0);
                __msa_st_w((v4i32)_r2, pp + 8, 0);
                __msa_st_w((v4i32)_r3, pp + 12, 0);
                pp += 16;
                p0 += 4;
                p1 += 4;
                p2 += 4;
                p3 += 4;
            }
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp[2] = p2[0];
                pp[3] = p3[0];
                pp += 4;
                p0++;
                p1++;
                p2++;
                p3++;
            }
        }
    }
#endif // __mips_msa

    for (; ii + 1 < max_ii; ii += 2)
    {
        const float* p0 = (const float*)A + (i + ii) * A_hstep + k;
        const float* p1 = (const float*)A + (i + ii + 1) * A_hstep + k;

        for (int kk = 0; kk < max_kk; kk++)
        {
            pp[0] = p0[0];
            pp[1] = p1[0];
            pp += 2;
            p0++;
            p1++;
        }
    }

    for (; ii < max_ii; ii += 1)
    {
        const float* p0 = (const float*)A + (i + ii) * A_hstep + k;

        int kk = 0;
#if __mips_msa
        for (; kk + 3 < max_kk; kk += 4)
        {
            __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
            pp += 4;
            p0 += 4;
        }
#endif // __mips_msa
        for (; kk < max_kk; kk++)
        {
            pp[0] = p0[0];
            pp += 1;
            p0++;
        }
    }
}

static void transpose_pack_A_tile(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk)
{
    const int elempack = A.elempack;
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;

    float* pp = AT;

    int ii = 0;
#if __mips_msa
    for (; ii + 7 < max_ii; ii += 8)
    {
        if (elempack == 4)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + A_hstep * 4);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p0 + 4, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p0 + 8, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p0 + 12, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                v4f32 _r4 = (v4f32)__msa_ld_w(p0 + 16, 0);
                v4f32 _r5 = (v4f32)__msa_ld_w(p0 + 20, 0);
                v4f32 _r6 = (v4f32)__msa_ld_w(p0 + 24, 0);
                v4f32 _r7 = (v4f32)__msa_ld_w(p0 + 28, 0);
                transpose4x4_ps(_r4, _r5, _r6, _r7);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r4, pp + 4, 0);
                __msa_st_w((v4i32)_r1, pp + 8, 0);
                __msa_st_w((v4i32)_r5, pp + 12, 0);
                __msa_st_w((v4i32)_r2, pp + 16, 0);
                __msa_st_w((v4i32)_r6, pp + 20, 0);
                __msa_st_w((v4i32)_r3, pp + 24, 0);
                __msa_st_w((v4i32)_r7, pp + 28, 0);
                pp += 32;
                p0 += A_hstep * 4;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + A_hstep);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                __msa_st_w(__msa_ld_w(p0 + 4, 0), pp + 4, 0);
                pp += 8;
                p0 += A_hstep;
            }
        }
    }
#endif // __mips_msa

#if __mips_msa
    for (; ii + 3 < max_ii; ii += 4)
    {
        if (elempack == 4)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + A_hstep * 4);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p0 + 4, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p0 + 8, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p0 + 12, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r1, pp + 4, 0);
                __msa_st_w((v4i32)_r2, pp + 8, 0);
                __msa_st_w((v4i32)_r3, pp + 12, 0);
                pp += 16;
                p0 += A_hstep * 4;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + A_hstep);
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp[2] = p0[2];
                pp[3] = p0[3];
                pp += 4;
                p0 += A_hstep;
            }
        }
    }
#endif // __mips_msa

    for (; ii + 1 < max_ii; ii += 2)
    {
#if __mips_msa
        if (elempack == 4)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + A_hstep * 4);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p0 + 4, 0);
                float tmp0[4];
                float tmp1[4];
                __msa_st_w((v4i32)_r0, tmp0, 0);
                __msa_st_w((v4i32)_r1, tmp1, 0);
                pp[0] = tmp0[0];
                pp[1] = tmp1[0];
                pp[2] = tmp0[1];
                pp[3] = tmp1[1];
                pp[4] = tmp0[2];
                pp[5] = tmp1[2];
                pp[6] = tmp0[3];
                pp[7] = tmp1[3];
                pp += 8;
                p0 += A_hstep * 4;
            }
        }
#endif // __mips_msa
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + A_hstep);
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp += 2;
                p0 += A_hstep;
            }
        }
    }

    for (; ii < max_ii; ii += 1)
    {
#if __mips_msa
        if (elempack == 4)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * 4;

            for (int kk = 0; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + A_hstep * 4);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                pp += 4;
                p0 += A_hstep * 4;
            }
        }
#endif // __mips_msa
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + A_hstep);
                pp[0] = p0[0];
                pp += 1;
                p0 += A_hstep;
            }
        }
    }
}

static void pack_B_tile(const Mat& B, Mat& BT, int j, int max_jj, int k, int max_kk)
{
    const int elempack = B.elempack;
    const size_t B_hstep = B.dims == 3 ? B.cstep : (size_t)B.w;

    float* pp = BT;

    int jj = 0;
#if __mips_msa
    for (; jj + 7 < max_jj; jj += 8)
    {
        if (elempack == 4)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k * 4;
            const float* p1 = (const float*)B + (j + jj + 4) * B_hstep + k * 4;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + 16);
                __builtin_prefetch(p1 + 16);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                __msa_st_w(__msa_ld_w(p1, 0), pp + 4, 0);
                pp += 8;
                p0 += 4;
                p1 += 4;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;
            const float* p1 = (const float*)B + (j + jj + 1) * B_hstep + k;
            const float* p2 = (const float*)B + (j + jj + 2) * B_hstep + k;
            const float* p3 = (const float*)B + (j + jj + 3) * B_hstep + k;
            const float* p4 = (const float*)B + (j + jj + 4) * B_hstep + k;
            const float* p5 = (const float*)B + (j + jj + 5) * B_hstep + k;
            const float* p6 = (const float*)B + (j + jj + 6) * B_hstep + k;
            const float* p7 = (const float*)B + (j + jj + 7) * B_hstep + k;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + 16);
                __builtin_prefetch(p1 + 16);
                __builtin_prefetch(p2 + 16);
                __builtin_prefetch(p3 + 16);
                __builtin_prefetch(p4 + 16);
                __builtin_prefetch(p5 + 16);
                __builtin_prefetch(p6 + 16);
                __builtin_prefetch(p7 + 16);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p1, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p2, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p3, 0);
                v4f32 _r4 = (v4f32)__msa_ld_w(p4, 0);
                v4f32 _r5 = (v4f32)__msa_ld_w(p5, 0);
                v4f32 _r6 = (v4f32)__msa_ld_w(p6, 0);
                v4f32 _r7 = (v4f32)__msa_ld_w(p7, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                transpose4x4_ps(_r4, _r5, _r6, _r7);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r4, pp + 4, 0);
                __msa_st_w((v4i32)_r1, pp + 8, 0);
                __msa_st_w((v4i32)_r5, pp + 12, 0);
                __msa_st_w((v4i32)_r2, pp + 16, 0);
                __msa_st_w((v4i32)_r6, pp + 20, 0);
                __msa_st_w((v4i32)_r3, pp + 24, 0);
                __msa_st_w((v4i32)_r7, pp + 28, 0);
                pp += 32;
                p0 += 4;
                p1 += 4;
                p2 += 4;
                p3 += 4;
                p4 += 4;
                p5 += 4;
                p6 += 4;
                p7 += 4;
            }
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp[2] = p2[0];
                pp[3] = p3[0];
                pp[4] = p4[0];
                pp[5] = p5[0];
                pp[6] = p6[0];
                pp[7] = p7[0];
                pp += 8;
                p0++;
                p1++;
                p2++;
                p3++;
                p4++;
                p5++;
                p6++;
                p7++;
            }
        }
    }
#endif // __mips_msa
    for (; jj + 3 < max_jj; jj += 4)
    {
#if __mips_msa
        if (elempack == 4)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k * 4;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + 16);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                pp += 4;
                p0 += 4;
            }
        }
#endif // __mips_msa
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;
            const float* p1 = (const float*)B + (j + jj + 1) * B_hstep + k;
            const float* p2 = (const float*)B + (j + jj + 2) * B_hstep + k;
            const float* p3 = (const float*)B + (j + jj + 3) * B_hstep + k;

            int kk = 0;
#if __mips_msa
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + 16);
                __builtin_prefetch(p1 + 16);
                __builtin_prefetch(p2 + 16);
                __builtin_prefetch(p3 + 16);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p1, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p2, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p3, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r1, pp + 4, 0);
                __msa_st_w((v4i32)_r2, pp + 8, 0);
                __msa_st_w((v4i32)_r3, pp + 12, 0);
                pp += 16;
                p0 += 4;
                p1 += 4;
                p2 += 4;
                p3 += 4;
            }
#endif // __mips_msa
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp[2] = p2[0];
                pp[3] = p3[0];
                pp += 4;
                p0++;
                p1++;
                p2++;
                p3++;
            }
        }
    }

    for (; jj + 1 < max_jj; jj += 2)
    {
        const float* p0 = (const float*)B + (j + jj) * B_hstep + k;
        const float* p1 = (const float*)B + (j + jj + 1) * B_hstep + k;

        for (int kk = 0; kk < max_kk; kk++)
        {
            pp[0] = p0[0];
            pp[1] = p1[0];
            pp += 2;
            p0++;
            p1++;
        }
    }

    for (; jj < max_jj; jj += 1)
    {
        const float* p0 = (const float*)B + (j + jj) * B_hstep + k;

        int kk = 0;
#if __mips_msa
        for (; kk + 3 < max_kk; kk += 4)
        {
            __builtin_prefetch(p0 + 16);
            __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
            pp += 4;
            p0 += 4;
        }
#endif // __mips_msa
        for (; kk < max_kk; kk++)
        {
            pp[0] = p0[0];
            pp += 1;
            p0++;
        }
    }
}

static void transpose_pack_B_tile(const Mat& B, Mat& BT, int j, int max_jj, int k, int max_kk)
{
    const int elempack = B.elempack;
    const size_t B_hstep = B.dims == 3 ? B.cstep : (size_t)B.w;

    float* pp = BT;

    int jj = 0;
#if __mips_msa
    for (; jj + 7 < max_jj; jj += 8)
    {
        if (elempack == 4)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + B_hstep * 4);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p0 + 4, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p0 + 8, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p0 + 12, 0);
                v4f32 _r4 = (v4f32)__msa_ld_w(p0 + 16, 0);
                v4f32 _r5 = (v4f32)__msa_ld_w(p0 + 20, 0);
                v4f32 _r6 = (v4f32)__msa_ld_w(p0 + 24, 0);
                v4f32 _r7 = (v4f32)__msa_ld_w(p0 + 28, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                transpose4x4_ps(_r4, _r5, _r6, _r7);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r4, pp + 4, 0);
                __msa_st_w((v4i32)_r1, pp + 8, 0);
                __msa_st_w((v4i32)_r5, pp + 12, 0);
                __msa_st_w((v4i32)_r2, pp + 16, 0);
                __msa_st_w((v4i32)_r6, pp + 20, 0);
                __msa_st_w((v4i32)_r3, pp + 24, 0);
                __msa_st_w((v4i32)_r7, pp + 28, 0);
                pp += 32;
                p0 += B_hstep * 4;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + B_hstep);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                __msa_st_w(__msa_ld_w(p0 + 4, 0), pp + 4, 0);
                pp += 8;
                p0 += B_hstep;
            }
        }
    }
#endif // __mips_msa
    for (; jj + 3 < max_jj; jj += 4)
    {
#if __mips_msa
        if (elempack == 4)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + B_hstep * 4);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p0 + 4, 0);
                v4f32 _r2 = (v4f32)__msa_ld_w(p0 + 8, 0);
                v4f32 _r3 = (v4f32)__msa_ld_w(p0 + 12, 0);
                transpose4x4_ps(_r0, _r1, _r2, _r3);
                __msa_st_w((v4i32)_r0, pp, 0);
                __msa_st_w((v4i32)_r1, pp + 4, 0);
                __msa_st_w((v4i32)_r2, pp + 8, 0);
                __msa_st_w((v4i32)_r3, pp + 12, 0);
                pp += 16;
                p0 += B_hstep * 4;
            }
        }
#endif // __mips_msa
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + B_hstep);
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp[2] = p0[2];
                pp[3] = p0[3];
                pp += 4;
                p0 += B_hstep;
            }
        }
    }

    for (; jj + 1 < max_jj; jj += 2)
    {
#if __mips_msa
        if (elempack == 4)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + B_hstep * 4);
                v4f32 _r0 = (v4f32)__msa_ld_w(p0, 0);
                v4f32 _r1 = (v4f32)__msa_ld_w(p0 + 4, 0);
                float tmp0[4];
                float tmp1[4];
                __msa_st_w((v4i32)_r0, tmp0, 0);
                __msa_st_w((v4i32)_r1, tmp1, 0);
                pp[0] = tmp0[0];
                pp[1] = tmp1[0];
                pp[2] = tmp0[1];
                pp[3] = tmp1[1];
                pp[4] = tmp0[2];
                pp[5] = tmp1[2];
                pp[6] = tmp0[3];
                pp[7] = tmp1[3];
                pp += 8;
                p0 += B_hstep * 4;
            }
        }
#endif // __mips_msa
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + B_hstep);
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp += 2;
                p0 += B_hstep;
            }
        }
    }

    for (; jj < max_jj; jj += 1)
    {
#if __mips_msa
        if (elempack == 4)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * 4;

            int kk = 0;
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(p0 + B_hstep * 4);
                __msa_st_w(__msa_ld_w(p0, 0), pp, 0);
                pp += 4;
                p0 += B_hstep * 4;
            }
        }
#endif // __mips_msa
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(p0 + B_hstep);
                pp[0] = p0[0];
                pp += 1;
                p0 += B_hstep;
            }
        }
    }
}

static void unpack_output_tile(const Mat& topT, const Mat& C, Mat& top_blob, int broadcast_type_C, int i, int max_ii, int j, int max_jj, float alpha, float beta, int output_transpose, int output_elemtype)
{
    const int out_elempack = top_blob.elempack;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

    const float* pp = topT;

    const float* pC = C;

    int ii = 0;
#if __mips_msa
    for (; ii + 7 < max_ii; ii += 8)
    {
        unsigned short* p0;
        float* p0f;
        if (output_transpose)
        {
            p0 = (unsigned short*)top_blob + j * out_hstep + (i + ii) * out_elempack;
            p0f = (float*)top_blob + j * out_hstep + (i + ii) * out_elempack;
        }
        else
        {
            p0 = (unsigned short*)top_blob + (i + ii) * out_hstep + j * out_elempack;
            p0f = (float*)top_blob + (i + ii) * out_hstep + j * out_elempack;
        }

        const float* pC0 = pC;
        if (pC0)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC0 = (const float*)C + (i + ii);
            }
            if (broadcast_type_C == 3)
            {
                pC += max_jj * 8;
            }
            if (broadcast_type_C == 4)
            {
                pC0 = (const float*)C + j;
            }
        }

        v4f32 _valpha = __msa_fill_w_f32(alpha);

        int jj = 0;
        for (; jj + 7 < max_jj; jj += 8)
        {
            v4f32 _sum00 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum01 = (v4f32)__msa_ld_w(pp + 4, 0);
            v4f32 _sum10 = (v4f32)__msa_ld_w(pp + 8, 0);
            v4f32 _sum11 = (v4f32)__msa_ld_w(pp + 12, 0);
            v4f32 _sum20 = (v4f32)__msa_ld_w(pp + 16, 0);
            v4f32 _sum21 = (v4f32)__msa_ld_w(pp + 20, 0);
            v4f32 _sum30 = (v4f32)__msa_ld_w(pp + 24, 0);
            v4f32 _sum31 = (v4f32)__msa_ld_w(pp + 28, 0);
            v4f32 _sum40 = (v4f32)__msa_ld_w(pp + 32, 0);
            v4f32 _sum41 = (v4f32)__msa_ld_w(pp + 36, 0);
            v4f32 _sum50 = (v4f32)__msa_ld_w(pp + 40, 0);
            v4f32 _sum51 = (v4f32)__msa_ld_w(pp + 44, 0);
            v4f32 _sum60 = (v4f32)__msa_ld_w(pp + 48, 0);
            v4f32 _sum61 = (v4f32)__msa_ld_w(pp + 52, 0);
            v4f32 _sum70 = (v4f32)__msa_ld_w(pp + 56, 0);
            v4f32 _sum71 = (v4f32)__msa_ld_w(pp + 60, 0);
            pp += 64;

            _sum10 = (v4f32)__msa_shf_w((v4i32)_sum10, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum30 = (v4f32)__msa_shf_w((v4i32)_sum30, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum30, (v4i32)_sum00);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum30, (v4i32)_sum00);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum10, (v4i32)_sum20);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum10, (v4i32)_sum20);
                _sum00 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum10 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum20 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum30 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum10 = (v4f32)__msa_shf_w((v4i32)_sum10, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum30 = (v4f32)__msa_shf_w((v4i32)_sum30, _MSA_SHUFFLE(2, 1, 0, 3));

            _sum50 = (v4f32)__msa_shf_w((v4i32)_sum50, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum70 = (v4f32)__msa_shf_w((v4i32)_sum70, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum70, (v4i32)_sum40);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum70, (v4i32)_sum40);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum50, (v4i32)_sum60);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum50, (v4i32)_sum60);
                _sum40 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum50 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum60 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum70 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum50 = (v4f32)__msa_shf_w((v4i32)_sum50, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum70 = (v4f32)__msa_shf_w((v4i32)_sum70, _MSA_SHUFFLE(2, 1, 0, 3));

            _sum11 = (v4f32)__msa_shf_w((v4i32)_sum11, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum31 = (v4f32)__msa_shf_w((v4i32)_sum31, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum31, (v4i32)_sum01);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum31, (v4i32)_sum01);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum11, (v4i32)_sum21);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum11, (v4i32)_sum21);
                _sum01 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum11 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum21 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum31 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum11 = (v4f32)__msa_shf_w((v4i32)_sum11, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum31 = (v4f32)__msa_shf_w((v4i32)_sum31, _MSA_SHUFFLE(2, 1, 0, 3));

            _sum51 = (v4f32)__msa_shf_w((v4i32)_sum51, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum71 = (v4f32)__msa_shf_w((v4i32)_sum71, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum71, (v4i32)_sum41);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum71, (v4i32)_sum41);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum51, (v4i32)_sum61);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum51, (v4i32)_sum61);
                _sum41 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum51 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum61 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum71 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum51 = (v4f32)__msa_shf_w((v4i32)_sum51, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum71 = (v4f32)__msa_shf_w((v4i32)_sum71, _MSA_SHUFFLE(2, 1, 0, 3));

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum00 = __msa_fadd_w(_sum00, _c);
                    _sum01 = __msa_fadd_w(_sum01, _c);
                    _sum10 = __msa_fadd_w(_sum10, _c);
                    _sum11 = __msa_fadd_w(_sum11, _c);
                    _sum20 = __msa_fadd_w(_sum20, _c);
                    _sum21 = __msa_fadd_w(_sum21, _c);
                    _sum30 = __msa_fadd_w(_sum30, _c);
                    _sum31 = __msa_fadd_w(_sum31, _c);
                    _sum40 = __msa_fadd_w(_sum40, _c);
                    _sum41 = __msa_fadd_w(_sum41, _c);
                    _sum50 = __msa_fadd_w(_sum50, _c);
                    _sum51 = __msa_fadd_w(_sum51, _c);
                    _sum60 = __msa_fadd_w(_sum60, _c);
                    _sum61 = __msa_fadd_w(_sum61, _c);
                    _sum70 = __msa_fadd_w(_sum70, _c);
                    _sum71 = __msa_fadd_w(_sum71, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    v4f32 _c0 = __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta);
                    v4f32 _c1 = __msa_fmul_w((v4f32)__msa_ld_w(pC0 + 4, 0), _beta);
                    _sum00 = __msa_fadd_w(_sum00, _c0);
                    _sum01 = __msa_fadd_w(_sum01, _c1);
                    _sum10 = __msa_fadd_w(_sum10, _c0);
                    _sum11 = __msa_fadd_w(_sum11, _c1);
                    _sum20 = __msa_fadd_w(_sum20, _c0);
                    _sum21 = __msa_fadd_w(_sum21, _c1);
                    _sum30 = __msa_fadd_w(_sum30, _c0);
                    _sum31 = __msa_fadd_w(_sum31, _c1);
                    _sum40 = __msa_fadd_w(_sum40, _c0);
                    _sum41 = __msa_fadd_w(_sum41, _c1);
                    _sum50 = __msa_fadd_w(_sum50, _c0);
                    _sum51 = __msa_fadd_w(_sum51, _c1);
                    _sum60 = __msa_fadd_w(_sum60, _c0);
                    _sum61 = __msa_fadd_w(_sum61, _c1);
                    _sum70 = __msa_fadd_w(_sum70, _c0);
                    _sum71 = __msa_fadd_w(_sum71, _c1);
                }
                if (broadcast_type_C == 3)
                {
                    _sum00 = __ncnn_msa_fmadd_w(_sum00, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum01 = __ncnn_msa_fmadd_w(_sum01, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    _sum10 = __ncnn_msa_fmadd_w(_sum10, _beta, (v4f32)__msa_ld_w(pC0 + 8, 0));
                    _sum11 = __ncnn_msa_fmadd_w(_sum11, _beta, (v4f32)__msa_ld_w(pC0 + 12, 0));
                    _sum20 = __ncnn_msa_fmadd_w(_sum20, _beta, (v4f32)__msa_ld_w(pC0 + 16, 0));
                    _sum21 = __ncnn_msa_fmadd_w(_sum21, _beta, (v4f32)__msa_ld_w(pC0 + 20, 0));
                    _sum30 = __ncnn_msa_fmadd_w(_sum30, _beta, (v4f32)__msa_ld_w(pC0 + 24, 0));
                    _sum31 = __ncnn_msa_fmadd_w(_sum31, _beta, (v4f32)__msa_ld_w(pC0 + 28, 0));
                    _sum40 = __ncnn_msa_fmadd_w(_sum40, _beta, (v4f32)__msa_ld_w(pC0 + 32, 0));
                    _sum41 = __ncnn_msa_fmadd_w(_sum41, _beta, (v4f32)__msa_ld_w(pC0 + 36, 0));
                    _sum50 = __ncnn_msa_fmadd_w(_sum50, _beta, (v4f32)__msa_ld_w(pC0 + 40, 0));
                    _sum51 = __ncnn_msa_fmadd_w(_sum51, _beta, (v4f32)__msa_ld_w(pC0 + 44, 0));
                    _sum60 = __ncnn_msa_fmadd_w(_sum60, _beta, (v4f32)__msa_ld_w(pC0 + 48, 0));
                    _sum61 = __ncnn_msa_fmadd_w(_sum61, _beta, (v4f32)__msa_ld_w(pC0 + 52, 0));
                    _sum70 = __ncnn_msa_fmadd_w(_sum70, _beta, (v4f32)__msa_ld_w(pC0 + 56, 0));
                    _sum71 = __ncnn_msa_fmadd_w(_sum71, _beta, (v4f32)__msa_ld_w(pC0 + 60, 0));
                    pC0 += 64;
                }
                if (broadcast_type_C == 4)
                {
                    v4f32 _c0 = __msa_fill_w_f32(pC0[0]);
                    v4f32 _c1 = __msa_fill_w_f32(pC0[1]);
                    v4f32 _c2 = __msa_fill_w_f32(pC0[2]);
                    v4f32 _c3 = __msa_fill_w_f32(pC0[3]);
                    v4f32 _c4 = __msa_fill_w_f32(pC0[4]);
                    v4f32 _c5 = __msa_fill_w_f32(pC0[5]);
                    v4f32 _c6 = __msa_fill_w_f32(pC0[6]);
                    v4f32 _c7 = __msa_fill_w_f32(pC0[7]);
                    _sum00 = __ncnn_msa_fmadd_w(_sum00, _beta, _c0);
                    _sum01 = __ncnn_msa_fmadd_w(_sum01, _beta, _c0);
                    _sum10 = __ncnn_msa_fmadd_w(_sum10, _beta, _c1);
                    _sum11 = __ncnn_msa_fmadd_w(_sum11, _beta, _c1);
                    _sum20 = __ncnn_msa_fmadd_w(_sum20, _beta, _c2);
                    _sum21 = __ncnn_msa_fmadd_w(_sum21, _beta, _c2);
                    _sum30 = __ncnn_msa_fmadd_w(_sum30, _beta, _c3);
                    _sum31 = __ncnn_msa_fmadd_w(_sum31, _beta, _c3);
                    _sum40 = __ncnn_msa_fmadd_w(_sum40, _beta, _c4);
                    _sum41 = __ncnn_msa_fmadd_w(_sum41, _beta, _c4);
                    _sum50 = __ncnn_msa_fmadd_w(_sum50, _beta, _c5);
                    _sum51 = __ncnn_msa_fmadd_w(_sum51, _beta, _c5);
                    _sum60 = __ncnn_msa_fmadd_w(_sum60, _beta, _c6);
                    _sum61 = __ncnn_msa_fmadd_w(_sum61, _beta, _c6);
                    _sum70 = __ncnn_msa_fmadd_w(_sum70, _beta, _c7);
                    _sum71 = __ncnn_msa_fmadd_w(_sum71, _beta, _c7);
                    pC0 += 8;
                }
            }

            _sum00 = __msa_fmul_w(_sum00, _valpha);
            _sum01 = __msa_fmul_w(_sum01, _valpha);
            _sum10 = __msa_fmul_w(_sum10, _valpha);
            _sum11 = __msa_fmul_w(_sum11, _valpha);
            _sum20 = __msa_fmul_w(_sum20, _valpha);
            _sum21 = __msa_fmul_w(_sum21, _valpha);
            _sum30 = __msa_fmul_w(_sum30, _valpha);
            _sum31 = __msa_fmul_w(_sum31, _valpha);
            _sum40 = __msa_fmul_w(_sum40, _valpha);
            _sum41 = __msa_fmul_w(_sum41, _valpha);
            _sum50 = __msa_fmul_w(_sum50, _valpha);
            _sum51 = __msa_fmul_w(_sum51, _valpha);
            _sum60 = __msa_fmul_w(_sum60, _valpha);
            _sum61 = __msa_fmul_w(_sum61, _valpha);
            _sum70 = __msa_fmul_w(_sum70, _valpha);
            _sum71 = __msa_fmul_w(_sum71, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    if (out_elempack == 4)
                    {
                        float* p1f = p0f + out_hstep * 4;

                        v4f32 _r0 = _sum00;
                        v4f32 _r1 = _sum10;
                        v4f32 _r2 = _sum20;
                        v4f32 _r3 = _sum30;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        v4f32 _r4 = _sum01;
                        v4f32 _r5 = _sum11;
                        v4f32 _r6 = _sum21;
                        v4f32 _r7 = _sum31;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);
                        v4f32 _r8 = _sum40;
                        v4f32 _r9 = _sum50;
                        v4f32 _ra = _sum60;
                        v4f32 _rb = _sum70;
                        transpose4x4_ps(_r8, _r9, _ra, _rb);
                        v4f32 _rc = _sum41;
                        v4f32 _rd = _sum51;
                        v4f32 _re = _sum61;
                        v4f32 _rf = _sum71;
                        transpose4x4_ps(_rc, _rd, _re, _rf);

                        __msa_st_w((v4i32)_r0, p0f, 0);
                        __msa_st_w((v4i32)_r1, p0f + 4, 0);
                        __msa_st_w((v4i32)_r2, p0f + 8, 0);
                        __msa_st_w((v4i32)_r3, p0f + 12, 0);
                        __msa_st_w((v4i32)_r4, p0f + 16, 0);
                        __msa_st_w((v4i32)_r5, p0f + 20, 0);
                        __msa_st_w((v4i32)_r6, p0f + 24, 0);
                        __msa_st_w((v4i32)_r7, p0f + 28, 0);
                        __msa_st_w((v4i32)_r8, p1f, 0);
                        __msa_st_w((v4i32)_r9, p1f + 4, 0);
                        __msa_st_w((v4i32)_ra, p1f + 8, 0);
                        __msa_st_w((v4i32)_rb, p1f + 12, 0);
                        __msa_st_w((v4i32)_rc, p1f + 16, 0);
                        __msa_st_w((v4i32)_rd, p1f + 20, 0);
                        __msa_st_w((v4i32)_re, p1f + 24, 0);
                        __msa_st_w((v4i32)_rf, p1f + 28, 0);
                    }
                    if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum00, p0f, 0);
                        __msa_st_w((v4i32)_sum01, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum10, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum11, p0f + out_hstep + 4, 0);
                        __msa_st_w((v4i32)_sum20, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_sum21, p0f + out_hstep * 2 + 4, 0);
                        __msa_st_w((v4i32)_sum30, p0f + out_hstep * 3, 0);
                        __msa_st_w((v4i32)_sum31, p0f + out_hstep * 3 + 4, 0);
                        __msa_st_w((v4i32)_sum40, p0f + out_hstep * 4, 0);
                        __msa_st_w((v4i32)_sum41, p0f + out_hstep * 4 + 4, 0);
                        __msa_st_w((v4i32)_sum50, p0f + out_hstep * 5, 0);
                        __msa_st_w((v4i32)_sum51, p0f + out_hstep * 5 + 4, 0);
                        __msa_st_w((v4i32)_sum60, p0f + out_hstep * 6, 0);
                        __msa_st_w((v4i32)_sum61, p0f + out_hstep * 6 + 4, 0);
                        __msa_st_w((v4i32)_sum70, p0f + out_hstep * 7, 0);
                        __msa_st_w((v4i32)_sum71, p0f + out_hstep * 7 + 4, 0);
                    }
                    p0f += out_hstep * 8;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        float* p1f = p0f + out_hstep * 4;
                        __msa_st_w((v4i32)_sum00, p0f, 0);
                        __msa_st_w((v4i32)_sum01, p1f, 0);
                        __msa_st_w((v4i32)_sum10, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum11, p1f + 4, 0);
                        __msa_st_w((v4i32)_sum20, p0f + 8, 0);
                        __msa_st_w((v4i32)_sum21, p1f + 8, 0);
                        __msa_st_w((v4i32)_sum30, p0f + 12, 0);
                        __msa_st_w((v4i32)_sum31, p1f + 12, 0);
                        __msa_st_w((v4i32)_sum40, p0f + 16, 0);
                        __msa_st_w((v4i32)_sum41, p1f + 16, 0);
                        __msa_st_w((v4i32)_sum50, p0f + 20, 0);
                        __msa_st_w((v4i32)_sum51, p1f + 20, 0);
                        __msa_st_w((v4i32)_sum60, p0f + 24, 0);
                        __msa_st_w((v4i32)_sum61, p1f + 24, 0);
                        __msa_st_w((v4i32)_sum70, p0f + 28, 0);
                        __msa_st_w((v4i32)_sum71, p1f + 28, 0);
                        p0f += 32;
                    }
                    if (out_elempack == 1)
                    {
                        v4f32 _r0 = _sum00;
                        v4f32 _r1 = _sum10;
                        v4f32 _r2 = _sum20;
                        v4f32 _r3 = _sum30;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        v4f32 _r4 = _sum40;
                        v4f32 _r5 = _sum50;
                        v4f32 _r6 = _sum60;
                        v4f32 _r7 = _sum70;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);
                        v4f32 _r8 = _sum01;
                        v4f32 _r9 = _sum11;
                        v4f32 _ra = _sum21;
                        v4f32 _rb = _sum31;
                        transpose4x4_ps(_r8, _r9, _ra, _rb);
                        v4f32 _rc = _sum41;
                        v4f32 _rd = _sum51;
                        v4f32 _re = _sum61;
                        v4f32 _rf = _sum71;
                        transpose4x4_ps(_rc, _rd, _re, _rf);

                        __msa_st_w((v4i32)_r0, p0f, 0);
                        __msa_st_w((v4i32)_r4, p0f + 4, 0);
                        __msa_st_w((v4i32)_r1, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_r5, p0f + out_hstep + 4, 0);
                        __msa_st_w((v4i32)_r2, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_r6, p0f + out_hstep * 2 + 4, 0);
                        __msa_st_w((v4i32)_r3, p0f + out_hstep * 3, 0);
                        __msa_st_w((v4i32)_r7, p0f + out_hstep * 3 + 4, 0);
                        __msa_st_w((v4i32)_r8, p0f + out_hstep * 4, 0);
                        __msa_st_w((v4i32)_rc, p0f + out_hstep * 4 + 4, 0);
                        __msa_st_w((v4i32)_r9, p0f + out_hstep * 5, 0);
                        __msa_st_w((v4i32)_rd, p0f + out_hstep * 5 + 4, 0);
                        __msa_st_w((v4i32)_ra, p0f + out_hstep * 6, 0);
                        __msa_st_w((v4i32)_re, p0f + out_hstep * 6 + 4, 0);
                        __msa_st_w((v4i32)_rb, p0f + out_hstep * 7, 0);
                        __msa_st_w((v4i32)_rf, p0f + out_hstep * 7 + 4, 0);
                        p0f += 8;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    if (out_elempack == 8)
                    {
                        v4f32 _r0 = _sum00;
                        v4f32 _r1 = _sum10;
                        v4f32 _r2 = _sum20;
                        v4f32 _r3 = _sum30;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        v4f32 _r4 = _sum40;
                        v4f32 _r5 = _sum50;
                        v4f32 _r6 = _sum60;
                        v4f32 _r7 = _sum70;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);

                        __msa_st_w(float2bfloat_msa(_r0, _r4), p0, 0);
                        __msa_st_w(float2bfloat_msa(_r1, _r5), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_r2, _r6), p0 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_r3, _r7), p0 + 24, 0);

                        _r0 = _sum01;
                        _r1 = _sum11;
                        _r2 = _sum21;
                        _r3 = _sum31;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        _r4 = _sum41;
                        _r5 = _sum51;
                        _r6 = _sum61;
                        _r7 = _sum71;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);

                        __msa_st_w(float2bfloat_msa(_r0, _r4), p0 + 32, 0);
                        __msa_st_w(float2bfloat_msa(_r1, _r5), p0 + 40, 0);
                        __msa_st_w(float2bfloat_msa(_r2, _r6), p0 + 48, 0);
                        __msa_st_w(float2bfloat_msa(_r3, _r7), p0 + 56, 0);
                    }
                    if (out_elempack == 4)
                    {
                        unsigned short* p1 = p0 + out_hstep * 4;

                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum00, _sum20);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum10, _sum30);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p0, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p0 + 8, 0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum01, _sum21);
                        _bf13 = (v8i16)float2bfloat_msa(_sum11, _sum31);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p0 + 16, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p0 + 24, 0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum40, _sum60);
                        _bf13 = (v8i16)float2bfloat_msa(_sum50, _sum70);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p1, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p1 + 8, 0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum41, _sum61);
                        _bf13 = (v8i16)float2bfloat_msa(_sum51, _sum71);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p1 + 16, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p1 + 24, 0);
                    }
                    if (out_elempack == 1)
                    {
                        __msa_st_w(float2bfloat_msa(_sum00, _sum01), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum10, _sum11), p0 + out_hstep, 0);
                        __msa_st_w(float2bfloat_msa(_sum20, _sum21), p0 + out_hstep * 2, 0);
                        __msa_st_w(float2bfloat_msa(_sum30, _sum31), p0 + out_hstep * 3, 0);
                        __msa_st_w(float2bfloat_msa(_sum40, _sum41), p0 + out_hstep * 4, 0);
                        __msa_st_w(float2bfloat_msa(_sum50, _sum51), p0 + out_hstep * 5, 0);
                        __msa_st_w(float2bfloat_msa(_sum60, _sum61), p0 + out_hstep * 6, 0);
                        __msa_st_w(float2bfloat_msa(_sum70, _sum71), p0 + out_hstep * 7, 0);
                    }
                    p0 += out_hstep * 8;
                }
                else
                {
                    if (out_elempack == 8)
                    {
                        __msa_st_w(float2bfloat_msa(_sum00, _sum01), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum10, _sum11), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_sum20, _sum21), p0 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_sum30, _sum31), p0 + 24, 0);
                        __msa_st_w(float2bfloat_msa(_sum40, _sum41), p0 + 32, 0);
                        __msa_st_w(float2bfloat_msa(_sum50, _sum51), p0 + 40, 0);
                        __msa_st_w(float2bfloat_msa(_sum60, _sum61), p0 + 48, 0);
                        __msa_st_w(float2bfloat_msa(_sum70, _sum71), p0 + 56, 0);
                        p0 += 64;
                    }
                    if (out_elempack == 4)
                    {
                        unsigned short* p1 = p0 + out_hstep * 4;
                        __msa_st_w(float2bfloat_msa(_sum00, _sum10), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum20, _sum30), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_sum40, _sum50), p0 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_sum60, _sum70), p0 + 24, 0);
                        __msa_st_w(float2bfloat_msa(_sum01, _sum11), p1, 0);
                        __msa_st_w(float2bfloat_msa(_sum21, _sum31), p1 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_sum41, _sum51), p1 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_sum61, _sum71), p1 + 24, 0);
                        p0 += 32;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum00, _sum20);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum10, _sum30);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d0 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d1 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum40, _sum60);
                        _bf13 = (v8i16)float2bfloat_msa(_sum50, _sum70);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d2 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d3 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        __msa_st_w((v4i32)__msa_ilvr_d((v2i64)_d2, (v2i64)_d0), p0, 0);
                        __msa_st_w((v4i32)__msa_ilvl_d((v2i64)_d2, (v2i64)_d0), p0 + out_hstep, 0);
                        __msa_st_w((v4i32)__msa_ilvr_d((v2i64)_d3, (v2i64)_d1), p0 + out_hstep * 2, 0);
                        __msa_st_w((v4i32)__msa_ilvl_d((v2i64)_d3, (v2i64)_d1), p0 + out_hstep * 3, 0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum01, _sum21);
                        _bf13 = (v8i16)float2bfloat_msa(_sum11, _sum31);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        _d0 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        _d1 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum41, _sum61);
                        _bf13 = (v8i16)float2bfloat_msa(_sum51, _sum71);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        _d2 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        _d3 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        __msa_st_w((v4i32)__msa_ilvr_d((v2i64)_d2, (v2i64)_d0), p0 + out_hstep * 4, 0);
                        __msa_st_w((v4i32)__msa_ilvl_d((v2i64)_d2, (v2i64)_d0), p0 + out_hstep * 5, 0);
                        __msa_st_w((v4i32)__msa_ilvr_d((v2i64)_d3, (v2i64)_d1), p0 + out_hstep * 6, 0);
                        __msa_st_w((v4i32)__msa_ilvl_d((v2i64)_d3, (v2i64)_d1), p0 + out_hstep * 7, 0);
                        p0 += 8;
                    }
                }
            }
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            v4f32 _sum00 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum01 = (v4f32)__msa_ld_w(pp + 4, 0);
            v4f32 _sum10 = (v4f32)__msa_ld_w(pp + 8, 0);
            v4f32 _sum11 = (v4f32)__msa_ld_w(pp + 12, 0);
            v4f32 _sum20 = (v4f32)__msa_ld_w(pp + 16, 0);
            v4f32 _sum21 = (v4f32)__msa_ld_w(pp + 20, 0);
            v4f32 _sum30 = (v4f32)__msa_ld_w(pp + 24, 0);
            v4f32 _sum31 = (v4f32)__msa_ld_w(pp + 28, 0);
            pp += 32;

            _sum10 = (v4f32)__msa_shf_w((v4i32)_sum10, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum30 = (v4f32)__msa_shf_w((v4i32)_sum30, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum30, (v4i32)_sum00);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum30, (v4i32)_sum00);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum10, (v4i32)_sum20);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum10, (v4i32)_sum20);
                _sum00 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum10 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum20 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum30 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum10 = (v4f32)__msa_shf_w((v4i32)_sum10, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum30 = (v4f32)__msa_shf_w((v4i32)_sum30, _MSA_SHUFFLE(2, 1, 0, 3));

            _sum11 = (v4f32)__msa_shf_w((v4i32)_sum11, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum31 = (v4f32)__msa_shf_w((v4i32)_sum31, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum31, (v4i32)_sum01);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum31, (v4i32)_sum01);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum11, (v4i32)_sum21);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum11, (v4i32)_sum21);
                _sum01 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum11 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum21 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum31 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum11 = (v4f32)__msa_shf_w((v4i32)_sum11, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum31 = (v4f32)__msa_shf_w((v4i32)_sum31, _MSA_SHUFFLE(2, 1, 0, 3));

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum00 = __msa_fadd_w(_sum00, _c);
                    _sum01 = __msa_fadd_w(_sum01, _c);
                    _sum10 = __msa_fadd_w(_sum10, _c);
                    _sum11 = __msa_fadd_w(_sum11, _c);
                    _sum20 = __msa_fadd_w(_sum20, _c);
                    _sum21 = __msa_fadd_w(_sum21, _c);
                    _sum30 = __msa_fadd_w(_sum30, _c);
                    _sum31 = __msa_fadd_w(_sum31, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    v4f32 _c0 = __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta);
                    v4f32 _c1 = __msa_fmul_w((v4f32)__msa_ld_w(pC0 + 4, 0), _beta);
                    _sum00 = __msa_fadd_w(_sum00, _c0);
                    _sum01 = __msa_fadd_w(_sum01, _c1);
                    _sum10 = __msa_fadd_w(_sum10, _c0);
                    _sum11 = __msa_fadd_w(_sum11, _c1);
                    _sum20 = __msa_fadd_w(_sum20, _c0);
                    _sum21 = __msa_fadd_w(_sum21, _c1);
                    _sum30 = __msa_fadd_w(_sum30, _c0);
                    _sum31 = __msa_fadd_w(_sum31, _c1);
                }
                if (broadcast_type_C == 3)
                {
                    _sum00 = __ncnn_msa_fmadd_w(_sum00, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum01 = __ncnn_msa_fmadd_w(_sum01, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    _sum10 = __ncnn_msa_fmadd_w(_sum10, _beta, (v4f32)__msa_ld_w(pC0 + 8, 0));
                    _sum11 = __ncnn_msa_fmadd_w(_sum11, _beta, (v4f32)__msa_ld_w(pC0 + 12, 0));
                    _sum20 = __ncnn_msa_fmadd_w(_sum20, _beta, (v4f32)__msa_ld_w(pC0 + 16, 0));
                    _sum21 = __ncnn_msa_fmadd_w(_sum21, _beta, (v4f32)__msa_ld_w(pC0 + 20, 0));
                    _sum30 = __ncnn_msa_fmadd_w(_sum30, _beta, (v4f32)__msa_ld_w(pC0 + 24, 0));
                    _sum31 = __ncnn_msa_fmadd_w(_sum31, _beta, (v4f32)__msa_ld_w(pC0 + 28, 0));
                    pC0 += 32;
                }
                if (broadcast_type_C == 4)
                {
                    v4f32 _c0 = __msa_fill_w_f32(pC0[0]);
                    v4f32 _c1 = __msa_fill_w_f32(pC0[1]);
                    v4f32 _c2 = __msa_fill_w_f32(pC0[2]);
                    v4f32 _c3 = __msa_fill_w_f32(pC0[3]);
                    _sum00 = __ncnn_msa_fmadd_w(_sum00, _beta, _c0);
                    _sum01 = __ncnn_msa_fmadd_w(_sum01, _beta, _c0);
                    _sum10 = __ncnn_msa_fmadd_w(_sum10, _beta, _c1);
                    _sum11 = __ncnn_msa_fmadd_w(_sum11, _beta, _c1);
                    _sum20 = __ncnn_msa_fmadd_w(_sum20, _beta, _c2);
                    _sum21 = __ncnn_msa_fmadd_w(_sum21, _beta, _c2);
                    _sum30 = __ncnn_msa_fmadd_w(_sum30, _beta, _c3);
                    _sum31 = __ncnn_msa_fmadd_w(_sum31, _beta, _c3);
                    pC0 += 4;
                }
            }

            _sum00 = __msa_fmul_w(_sum00, _valpha);
            _sum01 = __msa_fmul_w(_sum01, _valpha);
            _sum10 = __msa_fmul_w(_sum10, _valpha);
            _sum11 = __msa_fmul_w(_sum11, _valpha);
            _sum20 = __msa_fmul_w(_sum20, _valpha);
            _sum21 = __msa_fmul_w(_sum21, _valpha);
            _sum30 = __msa_fmul_w(_sum30, _valpha);
            _sum31 = __msa_fmul_w(_sum31, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    if (out_elempack == 4)
                    {
                        v4f32 _r0 = _sum00;
                        v4f32 _r1 = _sum10;
                        v4f32 _r2 = _sum20;
                        v4f32 _r3 = _sum30;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        v4f32 _r4 = _sum01;
                        v4f32 _r5 = _sum11;
                        v4f32 _r6 = _sum21;
                        v4f32 _r7 = _sum31;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);

                        __msa_st_w((v4i32)_r0, p0f, 0);
                        __msa_st_w((v4i32)_r1, p0f + 4, 0);
                        __msa_st_w((v4i32)_r2, p0f + 8, 0);
                        __msa_st_w((v4i32)_r3, p0f + 12, 0);
                        __msa_st_w((v4i32)_r4, p0f + 16, 0);
                        __msa_st_w((v4i32)_r5, p0f + 20, 0);
                        __msa_st_w((v4i32)_r6, p0f + 24, 0);
                        __msa_st_w((v4i32)_r7, p0f + 28, 0);
                    }
                    if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum00, p0f, 0);
                        __msa_st_w((v4i32)_sum01, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum10, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum11, p0f + out_hstep + 4, 0);
                        __msa_st_w((v4i32)_sum20, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_sum21, p0f + out_hstep * 2 + 4, 0);
                        __msa_st_w((v4i32)_sum30, p0f + out_hstep * 3, 0);
                        __msa_st_w((v4i32)_sum31, p0f + out_hstep * 3 + 4, 0);
                    }
                    p0f += out_hstep * 4;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        float* p1f = p0f + out_hstep * 4;
                        __msa_st_w((v4i32)_sum00, p0f, 0);
                        __msa_st_w((v4i32)_sum01, p1f, 0);
                        __msa_st_w((v4i32)_sum10, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum11, p1f + 4, 0);
                        __msa_st_w((v4i32)_sum20, p0f + 8, 0);
                        __msa_st_w((v4i32)_sum21, p1f + 8, 0);
                        __msa_st_w((v4i32)_sum30, p0f + 12, 0);
                        __msa_st_w((v4i32)_sum31, p1f + 12, 0);
                        p0f += 16;
                    }
                    if (out_elempack == 1)
                    {
                        v4f32 _r0 = _sum00;
                        v4f32 _r1 = _sum10;
                        v4f32 _r2 = _sum20;
                        v4f32 _r3 = _sum30;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        v4f32 _r4 = _sum01;
                        v4f32 _r5 = _sum11;
                        v4f32 _r6 = _sum21;
                        v4f32 _r7 = _sum31;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);

                        __msa_st_w((v4i32)_r0, p0f, 0);
                        __msa_st_w((v4i32)_r1, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_r2, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_r3, p0f + out_hstep * 3, 0);
                        __msa_st_w((v4i32)_r4, p0f + out_hstep * 4, 0);
                        __msa_st_w((v4i32)_r5, p0f + out_hstep * 5, 0);
                        __msa_st_w((v4i32)_r6, p0f + out_hstep * 6, 0);
                        __msa_st_w((v4i32)_r7, p0f + out_hstep * 7, 0);
                        p0f += 4;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    if (out_elempack == 4)
                    {
                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum00, _sum20);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum10, _sum30);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p0, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p0 + 8, 0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum01, _sum21);
                        _bf13 = (v8i16)float2bfloat_msa(_sum11, _sum31);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p0 + 16, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p0 + 24, 0);
                    }
                    if (out_elempack == 1)
                    {
                        __msa_st_w(float2bfloat_msa(_sum00, _sum01), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum10, _sum11), p0 + out_hstep, 0);
                        __msa_st_w(float2bfloat_msa(_sum20, _sum21), p0 + out_hstep * 2, 0);
                        __msa_st_w(float2bfloat_msa(_sum30, _sum31), p0 + out_hstep * 3, 0);
                    }
                    p0 += out_hstep * 4;
                }
                else
                {
                    if (out_elempack == 8)
                    {
                        __msa_st_w(float2bfloat_msa(_sum00, _sum01), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum10, _sum11), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_sum20, _sum21), p0 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_sum30, _sum31), p0 + 24, 0);
                        p0 += 32;
                    }
                    if (out_elempack == 4)
                    {
                        unsigned short* p1 = p0 + out_hstep * 4;
                        __msa_st_w(float2bfloat_msa(_sum00, _sum10), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum20, _sum30), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_sum01, _sum11), p1, 0);
                        __msa_st_w(float2bfloat_msa(_sum21, _sum31), p1 + 8, 0);
                        p0 += 16;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum00, _sum20);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum10, _sum30);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d0 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d1 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum01, _sum21);
                        _bf13 = (v8i16)float2bfloat_msa(_sum11, _sum31);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d2 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d3 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        int64_t v0 = __msa_copy_s_d((v2i64)_d0, 0);
                        int64_t v1 = __msa_copy_s_d((v2i64)_d0, 1);
                        int64_t v2 = __msa_copy_s_d((v2i64)_d1, 0);
                        int64_t v3 = __msa_copy_s_d((v2i64)_d1, 1);
                        int64_t v4 = __msa_copy_s_d((v2i64)_d2, 0);
                        int64_t v5 = __msa_copy_s_d((v2i64)_d2, 1);
                        int64_t v6 = __msa_copy_s_d((v2i64)_d3, 0);
                        int64_t v7 = __msa_copy_s_d((v2i64)_d3, 1);
                        memcpy(p0, &v0, 8);
                        memcpy(p0 + out_hstep, &v1, 8);
                        memcpy(p0 + out_hstep * 2, &v2, 8);
                        memcpy(p0 + out_hstep * 3, &v3, 8);
                        memcpy(p0 + out_hstep * 4, &v4, 8);
                        memcpy(p0 + out_hstep * 5, &v5, 8);
                        memcpy(p0 + out_hstep * 6, &v6, 8);
                        memcpy(p0 + out_hstep * 7, &v7, 8);
                        p0 += 4;
                    }
                }
            }
        }
        for (; jj + 1 < max_jj; jj += 2)
        {
            v4f32 _sum00 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum01 = (v4f32)__msa_ld_w(pp + 4, 0);
            v4f32 _sum10 = (v4f32)__msa_ld_w(pp + 8, 0);
            v4f32 _sum11 = (v4f32)__msa_ld_w(pp + 12, 0);
            pp += 16;

            {
                v4f32 _tmp0 = (v4f32)__msa_shf_w((v4i32)_sum00, _MSA_SHUFFLE(3, 1, 2, 0));
                v4f32 _tmp1 = (v4f32)__msa_shf_w((v4i32)_sum10, _MSA_SHUFFLE(0, 2, 3, 1));
                _sum00 = (v4f32)__msa_ilvr_w((v4i32)_tmp1, (v4i32)_tmp0);
                _sum10 = (v4f32)__msa_ilvl_w((v4i32)_tmp1, (v4i32)_tmp0);
                _sum10 = (v4f32)__msa_shf_w((v4i32)_sum10, _MSA_SHUFFLE(2, 1, 0, 3));
            }
            {
                v4f32 _tmp0 = (v4f32)__msa_shf_w((v4i32)_sum01, _MSA_SHUFFLE(3, 1, 2, 0));
                v4f32 _tmp1 = (v4f32)__msa_shf_w((v4i32)_sum11, _MSA_SHUFFLE(0, 2, 3, 1));
                _sum01 = (v4f32)__msa_ilvr_w((v4i32)_tmp1, (v4i32)_tmp0);
                _sum11 = (v4f32)__msa_ilvl_w((v4i32)_tmp1, (v4i32)_tmp0);
                _sum11 = (v4f32)__msa_shf_w((v4i32)_sum11, _MSA_SHUFFLE(2, 1, 0, 3));
            }

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum00 = __msa_fadd_w(_sum00, _c);
                    _sum01 = __msa_fadd_w(_sum01, _c);
                    _sum10 = __msa_fadd_w(_sum10, _c);
                    _sum11 = __msa_fadd_w(_sum11, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    v4f32 _c0 = __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta);
                    v4f32 _c1 = __msa_fmul_w((v4f32)__msa_ld_w(pC0 + 4, 0), _beta);
                    _sum00 = __msa_fadd_w(_sum00, _c0);
                    _sum01 = __msa_fadd_w(_sum01, _c1);
                    _sum10 = __msa_fadd_w(_sum10, _c0);
                    _sum11 = __msa_fadd_w(_sum11, _c1);
                }
                if (broadcast_type_C == 3)
                {
                    _sum00 = __ncnn_msa_fmadd_w(_sum00, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum01 = __ncnn_msa_fmadd_w(_sum01, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    _sum10 = __ncnn_msa_fmadd_w(_sum10, _beta, (v4f32)__msa_ld_w(pC0 + 8, 0));
                    _sum11 = __ncnn_msa_fmadd_w(_sum11, _beta, (v4f32)__msa_ld_w(pC0 + 12, 0));
                    pC0 += 16;
                }
                if (broadcast_type_C == 4)
                {
                    v4f32 _c0 = __msa_fill_w_f32(pC0[0]);
                    v4f32 _c1 = __msa_fill_w_f32(pC0[1]);
                    _sum00 = __ncnn_msa_fmadd_w(_sum00, _beta, _c0);
                    _sum01 = __ncnn_msa_fmadd_w(_sum01, _beta, _c0);
                    _sum10 = __ncnn_msa_fmadd_w(_sum10, _beta, _c1);
                    _sum11 = __ncnn_msa_fmadd_w(_sum11, _beta, _c1);
                    pC0 += 2;
                }
            }

            _sum00 = __msa_fmul_w(_sum00, _valpha);
            _sum01 = __msa_fmul_w(_sum01, _valpha);
            _sum10 = __msa_fmul_w(_sum10, _valpha);
            _sum11 = __msa_fmul_w(_sum11, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum00, p0f, 0);
                        __msa_st_w((v4i32)_sum01, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum10, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum11, p0f + out_hstep + 4, 0);
                    }
                    p0f += out_hstep * 2;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        float* p1f = p0f + out_hstep * 4;
                        __msa_st_w((v4i32)_sum00, p0f, 0);
                        __msa_st_w((v4i32)_sum01, p1f, 0);
                        __msa_st_w((v4i32)_sum10, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum11, p1f + 4, 0);
                        p0f += 8;
                    }
                    if (out_elempack == 1)
                    {
                        uint64_t v0 = (uint32_t)__msa_copy_s_w((v4i32)_sum00, 0) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum10, 0) << 32);
                        uint64_t v1 = (uint32_t)__msa_copy_s_w((v4i32)_sum00, 1) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum10, 1) << 32);
                        uint64_t v2 = (uint32_t)__msa_copy_s_w((v4i32)_sum00, 2) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum10, 2) << 32);
                        uint64_t v3 = (uint32_t)__msa_copy_s_w((v4i32)_sum00, 3) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum10, 3) << 32);
                        uint64_t v4 = (uint32_t)__msa_copy_s_w((v4i32)_sum01, 0) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum11, 0) << 32);
                        uint64_t v5 = (uint32_t)__msa_copy_s_w((v4i32)_sum01, 1) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum11, 1) << 32);
                        uint64_t v6 = (uint32_t)__msa_copy_s_w((v4i32)_sum01, 2) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum11, 2) << 32);
                        uint64_t v7 = (uint32_t)__msa_copy_s_w((v4i32)_sum01, 3) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum11, 3) << 32);
                        memcpy(p0f, &v0, 8);
                        memcpy(p0f + out_hstep, &v1, 8);
                        memcpy(p0f + out_hstep * 2, &v2, 8);
                        memcpy(p0f + out_hstep * 3, &v3, 8);
                        memcpy(p0f + out_hstep * 4, &v4, 8);
                        memcpy(p0f + out_hstep * 5, &v5, 8);
                        memcpy(p0f + out_hstep * 6, &v6, 8);
                        memcpy(p0f + out_hstep * 7, &v7, 8);
                        p0f += 2;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        __msa_st_w(float2bfloat_msa(_sum00, _sum01), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum10, _sum11), p0 + out_hstep, 0);
                    }
                    p0 += out_hstep * 2;
                }
                else
                {
                    if (out_elempack == 8)
                    {
                        __msa_st_w(float2bfloat_msa(_sum00, _sum01), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum10, _sum11), p0 + 8, 0);
                        p0 += 16;
                    }
                    if (out_elempack == 4)
                    {
                        unsigned short* p1 = p0 + out_hstep * 4;
                        __msa_st_w(float2bfloat_msa(_sum00, _sum10), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum01, _sum11), p1, 0);
                        p0 += 8;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf0 = (v8i16)float2bfloat_msa(_sum00);
                        v8i16 _bf1 = (v8i16)float2bfloat_msa(_sum10);
                        v8i16 _bf2 = (v8i16)float2bfloat_msa(_sum01);
                        v8i16 _bf3 = (v8i16)float2bfloat_msa(_sum11);
                        uint32_t v0 = (unsigned short)__msa_copy_s_h(_bf0, 0) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 0) << 16);
                        uint32_t v1 = (unsigned short)__msa_copy_s_h(_bf0, 1) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 1) << 16);
                        uint32_t v2 = (unsigned short)__msa_copy_s_h(_bf0, 2) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 2) << 16);
                        uint32_t v3 = (unsigned short)__msa_copy_s_h(_bf0, 3) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 3) << 16);
                        uint32_t v4 = (unsigned short)__msa_copy_s_h(_bf2, 0) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf3, 0) << 16);
                        uint32_t v5 = (unsigned short)__msa_copy_s_h(_bf2, 1) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf3, 1) << 16);
                        uint32_t v6 = (unsigned short)__msa_copy_s_h(_bf2, 2) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf3, 2) << 16);
                        uint32_t v7 = (unsigned short)__msa_copy_s_h(_bf2, 3) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf3, 3) << 16);
                        memcpy(p0, &v0, 4);
                        memcpy(p0 + out_hstep, &v1, 4);
                        memcpy(p0 + out_hstep * 2, &v2, 4);
                        memcpy(p0 + out_hstep * 3, &v3, 4);
                        memcpy(p0 + out_hstep * 4, &v4, 4);
                        memcpy(p0 + out_hstep * 5, &v5, 4);
                        memcpy(p0 + out_hstep * 6, &v6, 4);
                        memcpy(p0 + out_hstep * 7, &v7, 4);
                        p0 += 2;
                    }
                }
            }
        }
        for (; jj < max_jj; jj += 1)
        {
            v4f32 _sum0 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum1 = (v4f32)__msa_ld_w(pp + 4, 0);
            pp += 8;

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    _sum0 = __msa_fadd_w(_sum0, __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta));
                    _sum1 = __msa_fadd_w(_sum1, __msa_fmul_w((v4f32)__msa_ld_w(pC0 + 4, 0), _beta));
                }
                if (broadcast_type_C == 3)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    pC0 += 8;
                }
                if (broadcast_type_C == 4)
                {
                    v4f32 _c = __msa_fill_w_f32(pC0[0]);
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, _c);
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, _c);
                    pC0 += 1;
                }
            }

            _sum0 = __msa_fmul_w(_sum0, _valpha);
            _sum1 = __msa_fmul_w(_sum1, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + 4, 0);
                    }
                    p0f += out_hstep;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        float* p1f = p0f + out_hstep * 4;
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p1f, 0);
                        p0f += 4;
                    }
                    if (out_elempack == 1)
                    {
                        uint32_t v0 = __msa_copy_s_w((v4i32)_sum0, 0);
                        uint32_t v1 = __msa_copy_s_w((v4i32)_sum0, 1);
                        uint32_t v2 = __msa_copy_s_w((v4i32)_sum0, 2);
                        uint32_t v3 = __msa_copy_s_w((v4i32)_sum0, 3);
                        uint32_t v4 = __msa_copy_s_w((v4i32)_sum1, 0);
                        uint32_t v5 = __msa_copy_s_w((v4i32)_sum1, 1);
                        uint32_t v6 = __msa_copy_s_w((v4i32)_sum1, 2);
                        uint32_t v7 = __msa_copy_s_w((v4i32)_sum1, 3);
                        memcpy(p0f, &v0, 4);
                        memcpy(p0f + out_hstep, &v1, 4);
                        memcpy(p0f + out_hstep * 2, &v2, 4);
                        memcpy(p0f + out_hstep * 3, &v3, 4);
                        memcpy(p0f + out_hstep * 4, &v4, 4);
                        memcpy(p0f + out_hstep * 5, &v5, 4);
                        memcpy(p0f + out_hstep * 6, &v6, 4);
                        memcpy(p0f + out_hstep * 7, &v7, 4);
                        p0f++;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        __msa_st_w(float2bfloat_msa(_sum0, _sum1), p0, 0);
                    }
                    p0 += out_hstep;
                }
                else
                {
                    if (out_elempack == 8)
                    {
                        __msa_st_w(float2bfloat_msa(_sum0, _sum1), p0, 0);
                        p0 += 8;
                    }
                    if (out_elempack == 4)
                    {
                        unsigned short* p1 = p0 + out_hstep * 4;
                        v4i32 _bf0 = float2bfloat_msa(_sum0);
                        v4i32 _bf1 = float2bfloat_msa(_sum1);
                        int64_t v0 = __msa_copy_s_d((v2i64)_bf0, 0);
                        int64_t v1 = __msa_copy_s_d((v2i64)_bf1, 0);
                        memcpy(p0, &v0, 8);
                        memcpy(p1, &v1, 8);
                        p0 += 4;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf0 = (v8i16)float2bfloat_msa(_sum0);
                        v8i16 _bf1 = (v8i16)float2bfloat_msa(_sum1);
                        p0[0] = (unsigned short)__msa_copy_s_h(_bf0, 0);
                        p0[out_hstep] = (unsigned short)__msa_copy_s_h(_bf0, 1);
                        p0[out_hstep * 2] = (unsigned short)__msa_copy_s_h(_bf0, 2);
                        p0[out_hstep * 3] = (unsigned short)__msa_copy_s_h(_bf0, 3);
                        p0[out_hstep * 4] = (unsigned short)__msa_copy_s_h(_bf1, 0);
                        p0[out_hstep * 5] = (unsigned short)__msa_copy_s_h(_bf1, 1);
                        p0[out_hstep * 6] = (unsigned short)__msa_copy_s_h(_bf1, 2);
                        p0[out_hstep * 7] = (unsigned short)__msa_copy_s_h(_bf1, 3);
                        p0++;
                    }
                }
            }
        }
        if (broadcast_type_C == 3)
        {
            pC = pC0;
        }
    }
    for (; ii + 3 < max_ii; ii += 4)
    {
        unsigned short* p0;
        float* p0f;
        if (output_transpose)
        {
            p0 = (unsigned short*)top_blob + j * out_hstep + (i + ii) * out_elempack;
            p0f = (float*)top_blob + j * out_hstep + (i + ii) * out_elempack;
        }
        else
        {
            p0 = (unsigned short*)top_blob + (i + ii) * out_hstep + j * out_elempack;
            p0f = (float*)top_blob + (i + ii) * out_hstep + j * out_elempack;
        }

        const float* pC0 = pC;
        if (pC0)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC0 = (const float*)C + (i + ii);
            }
            if (broadcast_type_C == 4)
            {
                pC0 = (const float*)C + j;
            }
        }

        v4f32 _valpha = __msa_fill_w_f32(alpha);

        int jj = 0;
        for (; jj + 7 < max_jj; jj += 8)
        {
            v4f32 _sum0 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum1 = (v4f32)__msa_ld_w(pp + 4, 0);
            v4f32 _sum2 = (v4f32)__msa_ld_w(pp + 4 * 2, 0);
            v4f32 _sum3 = (v4f32)__msa_ld_w(pp + 4 * 3, 0);
            v4f32 _sum4 = (v4f32)__msa_ld_w(pp + 4 * 4, 0);
            v4f32 _sum5 = (v4f32)__msa_ld_w(pp + 4 * 5, 0);
            v4f32 _sum6 = (v4f32)__msa_ld_w(pp + 4 * 6, 0);
            v4f32 _sum7 = (v4f32)__msa_ld_w(pp + 4 * 7, 0);
            pp += 32;

            _sum1 = (v4f32)__msa_shf_w((v4i32)_sum1, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum3 = (v4f32)__msa_shf_w((v4i32)_sum3, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum3, (v4i32)_sum0);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum3, (v4i32)_sum0);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum1, (v4i32)_sum2);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum1, (v4i32)_sum2);
                _sum0 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum1 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum2 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum3 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum1 = (v4f32)__msa_shf_w((v4i32)_sum1, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum3 = (v4f32)__msa_shf_w((v4i32)_sum3, _MSA_SHUFFLE(2, 1, 0, 3));

            _sum5 = (v4f32)__msa_shf_w((v4i32)_sum5, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum7 = (v4f32)__msa_shf_w((v4i32)_sum7, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum7, (v4i32)_sum4);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum7, (v4i32)_sum4);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum5, (v4i32)_sum6);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum5, (v4i32)_sum6);
                _sum4 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum5 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum6 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum7 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum5 = (v4f32)__msa_shf_w((v4i32)_sum5, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum7 = (v4f32)__msa_shf_w((v4i32)_sum7, _MSA_SHUFFLE(2, 1, 0, 3));

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                    _sum2 = __msa_fadd_w(_sum2, _c);
                    _sum3 = __msa_fadd_w(_sum3, _c);
                    _sum4 = __msa_fadd_w(_sum4, _c);
                    _sum5 = __msa_fadd_w(_sum5, _c);
                    _sum6 = __msa_fadd_w(_sum6, _c);
                    _sum7 = __msa_fadd_w(_sum7, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    v4f32 _c = __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                    _sum2 = __msa_fadd_w(_sum2, _c);
                    _sum3 = __msa_fadd_w(_sum3, _c);
                    _sum4 = __msa_fadd_w(_sum4, _c);
                    _sum5 = __msa_fadd_w(_sum5, _c);
                    _sum6 = __msa_fadd_w(_sum6, _c);
                    _sum7 = __msa_fadd_w(_sum7, _c);
                }
                if (broadcast_type_C == 3)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    _sum2 = __ncnn_msa_fmadd_w(_sum2, _beta, (v4f32)__msa_ld_w(pC0 + 8, 0));
                    _sum3 = __ncnn_msa_fmadd_w(_sum3, _beta, (v4f32)__msa_ld_w(pC0 + 12, 0));
                    _sum4 = __ncnn_msa_fmadd_w(_sum4, _beta, (v4f32)__msa_ld_w(pC0 + 16, 0));
                    _sum5 = __ncnn_msa_fmadd_w(_sum5, _beta, (v4f32)__msa_ld_w(pC0 + 20, 0));
                    _sum6 = __ncnn_msa_fmadd_w(_sum6, _beta, (v4f32)__msa_ld_w(pC0 + 24, 0));
                    _sum7 = __ncnn_msa_fmadd_w(_sum7, _beta, (v4f32)__msa_ld_w(pC0 + 28, 0));
                    pC0 += 32;
                }
                if (broadcast_type_C == 4)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, __msa_fill_w_f32(pC0[0]));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, __msa_fill_w_f32(pC0[1]));
                    _sum2 = __ncnn_msa_fmadd_w(_sum2, _beta, __msa_fill_w_f32(pC0[2]));
                    _sum3 = __ncnn_msa_fmadd_w(_sum3, _beta, __msa_fill_w_f32(pC0[3]));
                    _sum4 = __ncnn_msa_fmadd_w(_sum4, _beta, __msa_fill_w_f32(pC0[4]));
                    _sum5 = __ncnn_msa_fmadd_w(_sum5, _beta, __msa_fill_w_f32(pC0[5]));
                    _sum6 = __ncnn_msa_fmadd_w(_sum6, _beta, __msa_fill_w_f32(pC0[6]));
                    _sum7 = __ncnn_msa_fmadd_w(_sum7, _beta, __msa_fill_w_f32(pC0[7]));
                    pC0 += 8;
                }
            }

            _sum0 = __msa_fmul_w(_sum0, _valpha);
            _sum1 = __msa_fmul_w(_sum1, _valpha);
            _sum2 = __msa_fmul_w(_sum2, _valpha);
            _sum3 = __msa_fmul_w(_sum3, _valpha);
            _sum4 = __msa_fmul_w(_sum4, _valpha);
            _sum5 = __msa_fmul_w(_sum5, _valpha);
            _sum6 = __msa_fmul_w(_sum6, _valpha);
            _sum7 = __msa_fmul_w(_sum7, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    if (out_elempack == 4)
                    {
                        float* p1f = p0f + out_hstep * 4;

                        transpose4x4_ps(_sum0, _sum1, _sum2, _sum3);
                        transpose4x4_ps(_sum4, _sum5, _sum6, _sum7);

                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum2, p0f + 8, 0);
                        __msa_st_w((v4i32)_sum3, p0f + 12, 0);
                        __msa_st_w((v4i32)_sum4, p1f, 0);
                        __msa_st_w((v4i32)_sum5, p1f + 4, 0);
                        __msa_st_w((v4i32)_sum6, p1f + 8, 0);
                        __msa_st_w((v4i32)_sum7, p1f + 12, 0);
                    }
                    if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum2, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_sum3, p0f + out_hstep * 3, 0);
                        __msa_st_w((v4i32)_sum4, p0f + out_hstep * 4, 0);
                        __msa_st_w((v4i32)_sum5, p0f + out_hstep * 5, 0);
                        __msa_st_w((v4i32)_sum6, p0f + out_hstep * 6, 0);
                        __msa_st_w((v4i32)_sum7, p0f + out_hstep * 7, 0);
                    }
                    p0f += out_hstep * 8;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum2, p0f + 8, 0);
                        __msa_st_w((v4i32)_sum3, p0f + 12, 0);
                        __msa_st_w((v4i32)_sum4, p0f + 16, 0);
                        __msa_st_w((v4i32)_sum5, p0f + 20, 0);
                        __msa_st_w((v4i32)_sum6, p0f + 24, 0);
                        __msa_st_w((v4i32)_sum7, p0f + 28, 0);
                        p0f += 32;
                    }
                    if (out_elempack == 1)
                    {
                        transpose4x4_ps(_sum0, _sum1, _sum2, _sum3);
                        transpose4x4_ps(_sum4, _sum5, _sum6, _sum7);
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum4, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum1, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum5, p0f + out_hstep + 4, 0);
                        __msa_st_w((v4i32)_sum2, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_sum6, p0f + out_hstep * 2 + 4, 0);
                        __msa_st_w((v4i32)_sum3, p0f + out_hstep * 3, 0);
                        __msa_st_w((v4i32)_sum7, p0f + out_hstep * 3 + 4, 0);
                        p0f += 8;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    if (out_elempack == 8)
                    {
                        v4f32 _r0 = _sum0;
                        v4f32 _r1 = _sum1;
                        v4f32 _r2 = _sum2;
                        v4f32 _r3 = _sum3;
                        transpose4x4_ps(_r0, _r1, _r2, _r3);
                        v4f32 _r4 = _sum4;
                        v4f32 _r5 = _sum5;
                        v4f32 _r6 = _sum6;
                        v4f32 _r7 = _sum7;
                        transpose4x4_ps(_r4, _r5, _r6, _r7);

                        __msa_st_w(float2bfloat_msa(_r0, _r4), p0, 0);
                        __msa_st_w(float2bfloat_msa(_r1, _r5), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_r2, _r6), p0 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_r3, _r7), p0 + 24, 0);
                    }
                    if (out_elempack == 4)
                    {
                        unsigned short* p1 = p0 + out_hstep * 4;

                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum0, _sum2);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum1, _sum3);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p0, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p0 + 8, 0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum4, _sum6);
                        _bf13 = (v8i16)float2bfloat_msa(_sum5, _sum7);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p1, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p1 + 8, 0);
                    }
                    if (out_elempack == 1)
                    {
                        v4i32 _bf04 = float2bfloat_msa(_sum0, _sum4);
                        v4i32 _bf15 = float2bfloat_msa(_sum1, _sum5);
                        v4i32 _bf26 = float2bfloat_msa(_sum2, _sum6);
                        v4i32 _bf37 = float2bfloat_msa(_sum3, _sum7);
                        int64_t v0 = __msa_copy_s_d((v2i64)_bf04, 0);
                        int64_t v1 = __msa_copy_s_d((v2i64)_bf15, 0);
                        int64_t v2 = __msa_copy_s_d((v2i64)_bf26, 0);
                        int64_t v3 = __msa_copy_s_d((v2i64)_bf37, 0);
                        int64_t v4 = __msa_copy_s_d((v2i64)_bf04, 1);
                        int64_t v5 = __msa_copy_s_d((v2i64)_bf15, 1);
                        int64_t v6 = __msa_copy_s_d((v2i64)_bf26, 1);
                        int64_t v7 = __msa_copy_s_d((v2i64)_bf37, 1);
                        memcpy(p0, &v0, 8);
                        memcpy(p0 + out_hstep, &v1, 8);
                        memcpy(p0 + out_hstep * 2, &v2, 8);
                        memcpy(p0 + out_hstep * 3, &v3, 8);
                        memcpy(p0 + out_hstep * 4, &v4, 8);
                        memcpy(p0 + out_hstep * 5, &v5, 8);
                        memcpy(p0 + out_hstep * 6, &v6, 8);
                        memcpy(p0 + out_hstep * 7, &v7, 8);
                    }
                    p0 += out_hstep * 8;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w(float2bfloat_msa(_sum0, _sum1), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum2, _sum3), p0 + 8, 0);
                        __msa_st_w(float2bfloat_msa(_sum4, _sum5), p0 + 16, 0);
                        __msa_st_w(float2bfloat_msa(_sum6, _sum7), p0 + 24, 0);
                        p0 += 32;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum0, _sum2);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum1, _sum3);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d0 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d1 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        _bf02 = (v8i16)float2bfloat_msa(_sum4, _sum6);
                        _bf13 = (v8i16)float2bfloat_msa(_sum5, _sum7);
                        _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d2 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d3 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);

                        __msa_st_w((v4i32)__msa_ilvr_d((v2i64)_d2, (v2i64)_d0), p0, 0);
                        __msa_st_w((v4i32)__msa_ilvl_d((v2i64)_d2, (v2i64)_d0), p0 + out_hstep, 0);
                        __msa_st_w((v4i32)__msa_ilvr_d((v2i64)_d3, (v2i64)_d1), p0 + out_hstep * 2, 0);
                        __msa_st_w((v4i32)__msa_ilvl_d((v2i64)_d3, (v2i64)_d1), p0 + out_hstep * 3, 0);
                        p0 += 8;
                    }
                }
            }
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            v4f32 _sum0 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum1 = (v4f32)__msa_ld_w(pp + 4, 0);
            v4f32 _sum2 = (v4f32)__msa_ld_w(pp + 8, 0);
            v4f32 _sum3 = (v4f32)__msa_ld_w(pp + 12, 0);
            pp += 16;

            _sum1 = (v4f32)__msa_shf_w((v4i32)_sum1, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum3 = (v4f32)__msa_shf_w((v4i32)_sum3, _MSA_SHUFFLE(2, 1, 0, 3));
            {
                v4f32 _tmp0 = (v4f32)__msa_ilvr_w((v4i32)_sum3, (v4i32)_sum0);
                v4f32 _tmp1 = (v4f32)__msa_ilvl_w((v4i32)_sum3, (v4i32)_sum0);
                v4f32 _tmp2 = (v4f32)__msa_ilvr_w((v4i32)_sum1, (v4i32)_sum2);
                v4f32 _tmp3 = (v4f32)__msa_ilvl_w((v4i32)_sum1, (v4i32)_sum2);
                _sum0 = (v4f32)__msa_ilvr_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum1 = (v4f32)__msa_ilvl_d((v2i64)_tmp2, (v2i64)_tmp0);
                _sum2 = (v4f32)__msa_ilvr_d((v2i64)_tmp1, (v2i64)_tmp3);
                _sum3 = (v4f32)__msa_ilvl_d((v2i64)_tmp1, (v2i64)_tmp3);
            }
            _sum1 = (v4f32)__msa_shf_w((v4i32)_sum1, _MSA_SHUFFLE(2, 1, 0, 3));
            _sum3 = (v4f32)__msa_shf_w((v4i32)_sum3, _MSA_SHUFFLE(2, 1, 0, 3));

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                    _sum2 = __msa_fadd_w(_sum2, _c);
                    _sum3 = __msa_fadd_w(_sum3, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    v4f32 _c = __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                    _sum2 = __msa_fadd_w(_sum2, _c);
                    _sum3 = __msa_fadd_w(_sum3, _c);
                }
                if (broadcast_type_C == 3)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    _sum2 = __ncnn_msa_fmadd_w(_sum2, _beta, (v4f32)__msa_ld_w(pC0 + 8, 0));
                    _sum3 = __ncnn_msa_fmadd_w(_sum3, _beta, (v4f32)__msa_ld_w(pC0 + 12, 0));
                    pC0 += 16;
                }
                if (broadcast_type_C == 4)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, __msa_fill_w_f32(pC0[0]));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, __msa_fill_w_f32(pC0[1]));
                    _sum2 = __ncnn_msa_fmadd_w(_sum2, _beta, __msa_fill_w_f32(pC0[2]));
                    _sum3 = __ncnn_msa_fmadd_w(_sum3, _beta, __msa_fill_w_f32(pC0[3]));
                    pC0 += 4;
                }
            }

            _sum0 = __msa_fmul_w(_sum0, _valpha);
            _sum1 = __msa_fmul_w(_sum1, _valpha);
            _sum2 = __msa_fmul_w(_sum2, _valpha);
            _sum3 = __msa_fmul_w(_sum3, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    if (out_elempack == 4)
                    {
                        transpose4x4_ps(_sum0, _sum1, _sum2, _sum3);
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum2, p0f + 8, 0);
                        __msa_st_w((v4i32)_sum3, p0f + 12, 0);
                    }
                    if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum2, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_sum3, p0f + out_hstep * 3, 0);
                    }
                    p0f += out_hstep * 4;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + 4, 0);
                        __msa_st_w((v4i32)_sum2, p0f + 8, 0);
                        __msa_st_w((v4i32)_sum3, p0f + 12, 0);
                        p0f += 16;
                    }
                    if (out_elempack == 1)
                    {
                        transpose4x4_ps(_sum0, _sum1, _sum2, _sum3);
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + out_hstep, 0);
                        __msa_st_w((v4i32)_sum2, p0f + out_hstep * 2, 0);
                        __msa_st_w((v4i32)_sum3, p0f + out_hstep * 3, 0);
                        p0f += 4;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    if (out_elempack == 4)
                    {
                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum0, _sum2);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum1, _sum3);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        __msa_st_w((v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0), p0, 0);
                        __msa_st_w((v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0), p0 + 8, 0);
                    }
                    if (out_elempack == 1)
                    {
                        v4i32 _bf02 = float2bfloat_msa(_sum0, _sum2);
                        v4i32 _bf13 = float2bfloat_msa(_sum1, _sum3);
                        int64_t v0 = __msa_copy_s_d((v2i64)_bf02, 0);
                        int64_t v1 = __msa_copy_s_d((v2i64)_bf13, 0);
                        int64_t v2 = __msa_copy_s_d((v2i64)_bf02, 1);
                        int64_t v3 = __msa_copy_s_d((v2i64)_bf13, 1);
                        memcpy(p0, &v0, 8);
                        memcpy(p0 + out_hstep, &v1, 8);
                        memcpy(p0 + out_hstep * 2, &v2, 8);
                        memcpy(p0 + out_hstep * 3, &v3, 8);
                    }
                    p0 += out_hstep * 4;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w(float2bfloat_msa(_sum0, _sum1), p0, 0);
                        __msa_st_w(float2bfloat_msa(_sum2, _sum3), p0 + 8, 0);
                        p0 += 16;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf02 = (v8i16)float2bfloat_msa(_sum0, _sum2);
                        v8i16 _bf13 = (v8i16)float2bfloat_msa(_sum1, _sum3);
                        v8i16 _t0 = (v8i16)__msa_ilvr_h(_bf13, _bf02);
                        v8i16 _t1 = (v8i16)__msa_ilvl_h(_bf13, _bf02);
                        v4i32 _d0 = (v4i32)__msa_ilvr_w((v4i32)_t1, (v4i32)_t0);
                        v4i32 _d1 = (v4i32)__msa_ilvl_w((v4i32)_t1, (v4i32)_t0);
                        int64_t v0 = __msa_copy_s_d((v2i64)_d0, 0);
                        int64_t v1 = __msa_copy_s_d((v2i64)_d0, 1);
                        int64_t v2 = __msa_copy_s_d((v2i64)_d1, 0);
                        int64_t v3 = __msa_copy_s_d((v2i64)_d1, 1);
                        memcpy(p0, &v0, 8);
                        memcpy(p0 + out_hstep, &v1, 8);
                        memcpy(p0 + out_hstep * 2, &v2, 8);
                        memcpy(p0 + out_hstep * 3, &v3, 8);
                        p0 += 4;
                    }
                }
            }
        }
        for (; jj + 1 < max_jj; jj += 2)
        {
            v4f32 _sum0 = (v4f32)__msa_ld_w(pp, 0);
            v4f32 _sum1 = (v4f32)__msa_ld_w(pp + 4, 0);
            pp += 8;

            {
                v4f32 _tmp0 = (v4f32)__msa_shf_w((v4i32)_sum0, _MSA_SHUFFLE(3, 1, 2, 0));
                v4f32 _tmp1 = (v4f32)__msa_shf_w((v4i32)_sum1, _MSA_SHUFFLE(0, 2, 3, 1));
                _sum0 = (v4f32)__msa_ilvr_w((v4i32)_tmp1, (v4i32)_tmp0);
                _sum1 = (v4f32)__msa_ilvl_w((v4i32)_tmp1, (v4i32)_tmp0);
                _sum1 = (v4f32)__msa_shf_w((v4i32)_sum1, _MSA_SHUFFLE(2, 1, 0, 3));
            }

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    v4f32 _c = __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    v4f32 _c = __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta);
                    _sum0 = __msa_fadd_w(_sum0, _c);
                    _sum1 = __msa_fadd_w(_sum1, _c);
                }
                if (broadcast_type_C == 3)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, (v4f32)__msa_ld_w(pC0 + 4, 0));
                    pC0 += 8;
                }
                if (broadcast_type_C == 4)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, __msa_fill_w_f32(pC0[0]));
                    _sum1 = __ncnn_msa_fmadd_w(_sum1, _beta, __msa_fill_w_f32(pC0[1]));
                    pC0 += 2;
                }
            }

            _sum0 = __msa_fmul_w(_sum0, _valpha);
            _sum1 = __msa_fmul_w(_sum1, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + out_hstep, 0);
                    }
                    p0f += out_hstep * 2;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        __msa_st_w((v4i32)_sum1, p0f + 4, 0);
                        p0f += 8;
                    }
                    if (out_elempack == 1)
                    {
                        uint64_t v0 = (uint32_t)__msa_copy_s_w((v4i32)_sum0, 0) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum1, 0) << 32);
                        uint64_t v1 = (uint32_t)__msa_copy_s_w((v4i32)_sum0, 1) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum1, 1) << 32);
                        uint64_t v2 = (uint32_t)__msa_copy_s_w((v4i32)_sum0, 2) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum1, 2) << 32);
                        uint64_t v3 = (uint32_t)__msa_copy_s_w((v4i32)_sum0, 3) | ((uint64_t)(uint32_t)__msa_copy_s_w((v4i32)_sum1, 3) << 32);
                        memcpy(p0f, &v0, 8);
                        memcpy(p0f + out_hstep, &v1, 8);
                        memcpy(p0f + out_hstep * 2, &v2, 8);
                        memcpy(p0f + out_hstep * 3, &v3, 8);
                        p0f += 2;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        v4i32 _bf = float2bfloat_msa(_sum0, _sum1);
                        int64_t v0 = __msa_copy_s_d((v2i64)_bf, 0);
                        int64_t v1 = __msa_copy_s_d((v2i64)_bf, 1);
                        memcpy(p0, &v0, 8);
                        memcpy(p0 + out_hstep, &v1, 8);
                    }
                    p0 += out_hstep * 2;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w(float2bfloat_msa(_sum0, _sum1), p0, 0);
                        p0 += 8;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf0 = (v8i16)float2bfloat_msa(_sum0);
                        v8i16 _bf1 = (v8i16)float2bfloat_msa(_sum1);
                        uint32_t v0 = (unsigned short)__msa_copy_s_h(_bf0, 0) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 0) << 16);
                        uint32_t v1 = (unsigned short)__msa_copy_s_h(_bf0, 1) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 1) << 16);
                        uint32_t v2 = (unsigned short)__msa_copy_s_h(_bf0, 2) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 2) << 16);
                        uint32_t v3 = (unsigned short)__msa_copy_s_h(_bf0, 3) | ((uint32_t)(unsigned short)__msa_copy_s_h(_bf1, 3) << 16);
                        memcpy(p0, &v0, 4);
                        memcpy(p0 + out_hstep, &v1, 4);
                        memcpy(p0 + out_hstep * 2, &v2, 4);
                        memcpy(p0 + out_hstep * 3, &v3, 4);
                        p0 += 2;
                    }
                }
            }
        }
        for (; jj < max_jj; jj += 1)
        {
            v4f32 _sum0 = (v4f32)__msa_ld_w(pp, 0);
            pp += 4;

            if (pC0)
            {
                v4f32 _beta = __msa_fill_w_f32(beta);
                if (broadcast_type_C == 0)
                {
                    _sum0 = __msa_fadd_w(_sum0, __msa_fmul_w(__msa_fill_w_f32(pC0[0]), _beta));
                }
                if (broadcast_type_C == 1 || broadcast_type_C == 2)
                {
                    _sum0 = __msa_fadd_w(_sum0, __msa_fmul_w((v4f32)__msa_ld_w(pC0, 0), _beta));
                }
                if (broadcast_type_C == 3)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, (v4f32)__msa_ld_w(pC0, 0));
                    pC0 += 4;
                }
                if (broadcast_type_C == 4)
                {
                    _sum0 = __ncnn_msa_fmadd_w(_sum0, _beta, __msa_fill_w_f32(pC0[0]));
                    pC0 += 1;
                }
            }

            _sum0 = __msa_fmul_w(_sum0, _valpha);

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                    }
                    p0f += out_hstep;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        __msa_st_w((v4i32)_sum0, p0f, 0);
                        p0f += 4;
                    }
                    if (out_elempack == 1)
                    {
                        uint32_t v0 = __msa_copy_s_w((v4i32)_sum0, 0);
                        uint32_t v1 = __msa_copy_s_w((v4i32)_sum0, 1);
                        uint32_t v2 = __msa_copy_s_w((v4i32)_sum0, 2);
                        uint32_t v3 = __msa_copy_s_w((v4i32)_sum0, 3);
                        memcpy(p0f, &v0, 4);
                        memcpy(p0f + out_hstep, &v1, 4);
                        memcpy(p0f + out_hstep * 2, &v2, 4);
                        memcpy(p0f + out_hstep * 3, &v3, 4);
                        p0f++;
                    }
                }
            }
            else
            {
                if (output_transpose)
                {
                    // if (out_elempack == 1)
                    {
                        v4i32 _bf = float2bfloat_msa(_sum0);
                        int64_t v = __msa_copy_s_d((v2i64)_bf, 0);
                        memcpy(p0, &v, 8);
                    }
                    p0 += out_hstep;
                }
                else
                {
                    if (out_elempack == 4)
                    {
                        v4i32 _bf = float2bfloat_msa(_sum0);
                        int64_t v = __msa_copy_s_d((v2i64)_bf, 0);
                        memcpy(p0, &v, 8);
                        p0 += 4;
                    }
                    if (out_elempack == 1)
                    {
                        v8i16 _bf = (v8i16)float2bfloat_msa(_sum0);
                        p0[0] = (unsigned short)__msa_copy_s_h(_bf, 0);
                        p0[out_hstep] = (unsigned short)__msa_copy_s_h(_bf, 1);
                        p0[out_hstep * 2] = (unsigned short)__msa_copy_s_h(_bf, 2);
                        p0[out_hstep * 3] = (unsigned short)__msa_copy_s_h(_bf, 3);
                        p0++;
                    }
                }
            }
        }
        if (broadcast_type_C == 3)
        {
            pC = pC0;
        }
    }
#endif // __mips_msa
    for (; ii + 1 < max_ii; ii += 2)
    {
        unsigned short* p0;
        float* p0f;
        if (output_transpose)
        {
            p0 = (unsigned short*)top_blob + j * out_hstep + (i + ii) * out_elempack;
            p0f = (float*)top_blob + j * out_hstep + (i + ii) * out_elempack;
        }
        else
        {
            p0 = (unsigned short*)top_blob + (i + ii) * out_hstep + j * out_elempack;
            p0f = (float*)top_blob + (i + ii) * out_hstep + j * out_elempack;
        }

        const float* pC0 = pC;
        if (pC0)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC0 = (const float*)C + (i + ii);
            }
            if (broadcast_type_C == 4)
            {
                pC0 = (const float*)C + j;
            }
        }

        int jj = 0;
        for (; jj < max_jj;)
        {
            const int nn = output_transpose ? out_elempack : 1;

            for (int q = 0; q < nn; q++)
            {
                float sum0 = pp[0];
                float sum1 = pp[1];
                pp += 2;

                if (pC0)
                {
                    if (broadcast_type_C == 0)
                    {
                        sum0 += pC0[0] * beta;
                        sum1 += pC0[0] * beta;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        sum0 += pC0[0] * beta;
                        sum1 += pC0[1] * beta;
                    }
                    if (broadcast_type_C == 3)
                    {
                        sum0 += pC0[0] * beta;
                        sum1 += pC0[1] * beta;
                        pC0 += 2;
                    }
                    if (broadcast_type_C == 4)
                    {
                        sum0 += pC0[0] * beta;
                        sum1 += pC0[0] * beta;
                        pC0 += 1;
                    }
                }

                sum0 *= alpha;
                sum1 *= alpha;

                if (output_elemtype == 1)
                {
                    if (output_transpose)
                    {
                        if (out_elempack == 4)
                        {
                            p0f[q] = sum0;
                            p0f[q + 4] = sum1;
                        }
                        if (out_elempack == 1)
                        {
                            p0f[0] = sum0;
                            p0f[1] = sum1;
                        }
                    }
                    else
                    {
                        // if (out_elempack == 1)
                        {
                            p0f[0] = sum0;
                            p0f[out_hstep] = sum1;
                        }
                    }
                }
                else
                {
                    if (output_transpose)
                    {
                        if (out_elempack == 8)
                        {
                            p0[q] = float32_to_bfloat16(sum0);
                            p0[q + 8] = float32_to_bfloat16(sum1);
                        }
                        if (out_elempack == 4)
                        {
                            p0[q] = float32_to_bfloat16(sum0);
                            p0[q + 4] = float32_to_bfloat16(sum1);
                        }
                        if (out_elempack == 1)
                        {
                            p0[0] = float32_to_bfloat16(sum0);
                            p0[1] = float32_to_bfloat16(sum1);
                        }
                    }
                    else
                    {
                        // if (out_elempack == 1)
                        {
                            p0[0] = float32_to_bfloat16(sum0);
                            p0[out_hstep] = float32_to_bfloat16(sum1);
                        }
                    }
                }
            }

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    p0f += out_hstep * out_elempack;
                    jj += out_elempack;
                }
                else
                {
                    p0f += 1;
                    jj += 1;
                }
            }
            else
            {
                if (output_transpose)
                {
                    p0 += out_hstep * out_elempack;
                    jj += out_elempack;
                }
                else
                {
                    p0 += 1;
                    jj += 1;
                }
            }
        }
        if (broadcast_type_C == 3)
        {
            pC = pC0;
        }
    }
    for (; ii < max_ii; ii++)
    {
        unsigned short* p0;
        float* p0f;
        if (output_transpose)
        {
            p0 = (unsigned short*)top_blob + j * out_hstep + (i + ii) * out_elempack;
            p0f = (float*)top_blob + j * out_hstep + (i + ii) * out_elempack;
        }
        else
        {
            // if (out_elempack == 1)
            {
                p0 = (unsigned short*)top_blob + (i + ii) * out_hstep + j;
                p0f = (float*)top_blob + (i + ii) * out_hstep + j;
            }
        }

        const float* pC0 = pC;
        if (pC0)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC0 = (const float*)C + (i + ii);
            }
            if (broadcast_type_C == 4)
            {
                pC0 = (const float*)C + j;
            }
        }

        int jj = 0;
        for (; jj < max_jj;)
        {
            const int nn = output_transpose ? out_elempack : 1;

            for (int q = 0; q < nn; q++)
            {
                float sum = pp[0];
                pp += 1;

                if (pC0)
                {
                    if (broadcast_type_C == 0)
                    {
                        sum += pC0[0] * beta;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        sum += pC0[0] * beta;
                    }
                    if (broadcast_type_C == 3)
                    {
                        sum += pC0[0] * beta;
                        pC0 += 1;
                    }
                    if (broadcast_type_C == 4)
                    {
                        sum += pC0[0] * beta;
                        pC0 += 1;
                    }
                }

                sum *= alpha;

                if (output_elemtype == 1)
                {
                    if (output_transpose)
                    {
                        if (out_elempack == 4)
                        {
                            p0f[q] = sum;
                        }
                        if (out_elempack == 1)
                        {
                            p0f[0] = sum;
                        }
                    }
                    else
                    {
                        // if (out_elempack == 1)
                        {
                            p0f[0] = sum;
                        }
                    }
                }
                else
                {
                    if (output_transpose)
                    {
                        if (out_elempack == 8)
                        {
                            p0[q] = float32_to_bfloat16(sum);
                        }
                        if (out_elempack == 4)
                        {
                            p0[q] = float32_to_bfloat16(sum);
                        }
                        if (out_elempack == 1)
                        {
                            p0[0] = float32_to_bfloat16(sum);
                        }
                    }
                    else
                    {
                        // if (out_elempack == 1)
                        {
                            p0[0] = float32_to_bfloat16(sum);
                        }
                    }
                }
            }

            if (output_elemtype == 1)
            {
                if (output_transpose)
                {
                    p0f += out_hstep * out_elempack;
                    jj += out_elempack;
                }
                else
                {
                    p0f += 1;
                    jj += 1;
                }
            }
            else
            {
                if (output_transpose)
                {
                    p0 += out_hstep * out_elempack;
                    jj += out_elempack;
                }
                else
                {
                    p0 += 1;
                    jj += 1;
                }
            }
        }
        if (broadcast_type_C == 3)
        {
            pC = pC0;
        }
    }
}
static void gemm_transB_packed_tile(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, int max_ii, int max_jj, int k, int max_kk)
{
    const float* pAT = AT_tile;
    const float* pBT = BT_tile;
    float* outptr = topT_tile;

    int ii = 0;
#if __mips_msa
    for (; ii + 7 < max_ii; ii += 8)
    {
        const float* pB = pBT;

        int jj = 0;
        for (; jj + 7 < max_jj; jj += 8)
        {
            v4f32 _sum00;
            v4f32 _sum01;
            v4f32 _sum10;
            v4f32 _sum11;
            v4f32 _sum20;
            v4f32 _sum21;
            v4f32 _sum30;
            v4f32 _sum31;
            v4f32 _sum40;
            v4f32 _sum41;
            v4f32 _sum50;
            v4f32 _sum51;
            v4f32 _sum60;
            v4f32 _sum61;
            v4f32 _sum70;
            v4f32 _sum71;

            if (k == 0)
            {
                _sum00 = (v4f32)__msa_fill_w(0);
                _sum01 = (v4f32)__msa_fill_w(0);
                _sum10 = (v4f32)__msa_fill_w(0);
                _sum11 = (v4f32)__msa_fill_w(0);
                _sum20 = (v4f32)__msa_fill_w(0);
                _sum21 = (v4f32)__msa_fill_w(0);
                _sum30 = (v4f32)__msa_fill_w(0);
                _sum31 = (v4f32)__msa_fill_w(0);
                _sum40 = (v4f32)__msa_fill_w(0);
                _sum41 = (v4f32)__msa_fill_w(0);
                _sum50 = (v4f32)__msa_fill_w(0);
                _sum51 = (v4f32)__msa_fill_w(0);
                _sum60 = (v4f32)__msa_fill_w(0);
                _sum61 = (v4f32)__msa_fill_w(0);
                _sum70 = (v4f32)__msa_fill_w(0);
                _sum71 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum00 = (v4f32)__msa_ld_w(outptr, 0);
                _sum01 = (v4f32)__msa_ld_w(outptr + 4, 0);
                _sum10 = (v4f32)__msa_ld_w(outptr + 8, 0);
                _sum11 = (v4f32)__msa_ld_w(outptr + 12, 0);
                _sum20 = (v4f32)__msa_ld_w(outptr + 16, 0);
                _sum21 = (v4f32)__msa_ld_w(outptr + 20, 0);
                _sum30 = (v4f32)__msa_ld_w(outptr + 24, 0);
                _sum31 = (v4f32)__msa_ld_w(outptr + 28, 0);
                _sum40 = (v4f32)__msa_ld_w(outptr + 32, 0);
                _sum41 = (v4f32)__msa_ld_w(outptr + 36, 0);
                _sum50 = (v4f32)__msa_ld_w(outptr + 40, 0);
                _sum51 = (v4f32)__msa_ld_w(outptr + 44, 0);
                _sum60 = (v4f32)__msa_ld_w(outptr + 48, 0);
                _sum61 = (v4f32)__msa_ld_w(outptr + 52, 0);
                _sum70 = (v4f32)__msa_ld_w(outptr + 56, 0);
                _sum71 = (v4f32)__msa_ld_w(outptr + 60, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 16);
                v4f32 _pA0 = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA1 = (v4f32)__msa_ld_w(pA + 4, 0);
                v4f32 _pA0r = (v4f32)__msa_shf_w((v4i32)_pA0, _MSA_SHUFFLE(1, 0, 3, 2));
                v4f32 _pA1r = (v4f32)__msa_shf_w((v4i32)_pA1, _MSA_SHUFFLE(1, 0, 3, 2));
                v4f32 _pB0 = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_ld_w(pB + 4, 0);
                v4f32 _pB0r = (v4f32)__msa_shf_w((v4i32)_pB0, _MSA_SHUFFLE(0, 3, 2, 1));
                v4f32 _pB1r = (v4f32)__msa_shf_w((v4i32)_pB1, _MSA_SHUFFLE(0, 3, 2, 1));

                _sum00 = __ncnn_msa_fmadd_w(_sum00, _pA0, _pB0);
                _sum10 = __ncnn_msa_fmadd_w(_sum10, _pA0, _pB0r);
                _sum20 = __ncnn_msa_fmadd_w(_sum20, _pA0r, _pB0);
                _sum30 = __ncnn_msa_fmadd_w(_sum30, _pA0r, _pB0r);
                _sum40 = __ncnn_msa_fmadd_w(_sum40, _pA0, _pB1);
                _sum50 = __ncnn_msa_fmadd_w(_sum50, _pA0, _pB1r);
                _sum60 = __ncnn_msa_fmadd_w(_sum60, _pA0r, _pB1);
                _sum70 = __ncnn_msa_fmadd_w(_sum70, _pA0r, _pB1r);
                _sum01 = __ncnn_msa_fmadd_w(_sum01, _pA1, _pB0);
                _sum11 = __ncnn_msa_fmadd_w(_sum11, _pA1, _pB0r);
                _sum21 = __ncnn_msa_fmadd_w(_sum21, _pA1r, _pB0);
                _sum31 = __ncnn_msa_fmadd_w(_sum31, _pA1r, _pB0r);
                _sum41 = __ncnn_msa_fmadd_w(_sum41, _pA1, _pB1);
                _sum51 = __ncnn_msa_fmadd_w(_sum51, _pA1, _pB1r);
                _sum61 = __ncnn_msa_fmadd_w(_sum61, _pA1r, _pB1);
                _sum71 = __ncnn_msa_fmadd_w(_sum71, _pA1r, _pB1r);
                pA += 8;
                pB += 8;
            }

            __msa_st_w((v4i32)_sum00, outptr, 0);
            __msa_st_w((v4i32)_sum01, outptr + 4, 0);
            __msa_st_w((v4i32)_sum10, outptr + 8, 0);
            __msa_st_w((v4i32)_sum11, outptr + 12, 0);
            __msa_st_w((v4i32)_sum20, outptr + 16, 0);
            __msa_st_w((v4i32)_sum21, outptr + 20, 0);
            __msa_st_w((v4i32)_sum30, outptr + 24, 0);
            __msa_st_w((v4i32)_sum31, outptr + 28, 0);
            __msa_st_w((v4i32)_sum40, outptr + 32, 0);
            __msa_st_w((v4i32)_sum41, outptr + 36, 0);
            __msa_st_w((v4i32)_sum50, outptr + 40, 0);
            __msa_st_w((v4i32)_sum51, outptr + 44, 0);
            __msa_st_w((v4i32)_sum60, outptr + 48, 0);
            __msa_st_w((v4i32)_sum61, outptr + 52, 0);
            __msa_st_w((v4i32)_sum70, outptr + 56, 0);
            __msa_st_w((v4i32)_sum71, outptr + 60, 0);

            outptr += 64;
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            v4f32 _sum00;
            v4f32 _sum01;
            v4f32 _sum10;
            v4f32 _sum11;
            v4f32 _sum20;
            v4f32 _sum21;
            v4f32 _sum30;
            v4f32 _sum31;

            if (k == 0)
            {
                _sum00 = (v4f32)__msa_fill_w(0);
                _sum01 = (v4f32)__msa_fill_w(0);
                _sum10 = (v4f32)__msa_fill_w(0);
                _sum11 = (v4f32)__msa_fill_w(0);
                _sum20 = (v4f32)__msa_fill_w(0);
                _sum21 = (v4f32)__msa_fill_w(0);
                _sum30 = (v4f32)__msa_fill_w(0);
                _sum31 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum00 = (v4f32)__msa_ld_w(outptr, 0);
                _sum01 = (v4f32)__msa_ld_w(outptr + 4, 0);
                _sum10 = (v4f32)__msa_ld_w(outptr + 8, 0);
                _sum11 = (v4f32)__msa_ld_w(outptr + 12, 0);
                _sum20 = (v4f32)__msa_ld_w(outptr + 16, 0);
                _sum21 = (v4f32)__msa_ld_w(outptr + 20, 0);
                _sum30 = (v4f32)__msa_ld_w(outptr + 24, 0);
                _sum31 = (v4f32)__msa_ld_w(outptr + 28, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 16);
                v4f32 _pA0 = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA1 = (v4f32)__msa_ld_w(pA + 4, 0);
                v4f32 _pA0r = (v4f32)__msa_shf_w((v4i32)_pA0, _MSA_SHUFFLE(1, 0, 3, 2));
                v4f32 _pA1r = (v4f32)__msa_shf_w((v4i32)_pA1, _MSA_SHUFFLE(1, 0, 3, 2));
                v4f32 _pB = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_shf_w((v4i32)_pB, _MSA_SHUFFLE(0, 3, 2, 1));

                _sum00 = __ncnn_msa_fmadd_w(_sum00, _pA0, _pB);
                _sum10 = __ncnn_msa_fmadd_w(_sum10, _pA0, _pB1);
                _sum20 = __ncnn_msa_fmadd_w(_sum20, _pA0r, _pB);
                _sum30 = __ncnn_msa_fmadd_w(_sum30, _pA0r, _pB1);
                _sum01 = __ncnn_msa_fmadd_w(_sum01, _pA1, _pB);
                _sum11 = __ncnn_msa_fmadd_w(_sum11, _pA1, _pB1);
                _sum21 = __ncnn_msa_fmadd_w(_sum21, _pA1r, _pB);
                _sum31 = __ncnn_msa_fmadd_w(_sum31, _pA1r, _pB1);
                pA += 8;
                pB += 4;
            }

            __msa_st_w((v4i32)_sum00, outptr, 0);
            __msa_st_w((v4i32)_sum01, outptr + 4, 0);
            __msa_st_w((v4i32)_sum10, outptr + 8, 0);
            __msa_st_w((v4i32)_sum11, outptr + 12, 0);
            __msa_st_w((v4i32)_sum20, outptr + 16, 0);
            __msa_st_w((v4i32)_sum21, outptr + 20, 0);
            __msa_st_w((v4i32)_sum30, outptr + 24, 0);
            __msa_st_w((v4i32)_sum31, outptr + 28, 0);

            outptr += 32;
        }

        for (; jj + 1 < max_jj; jj += 2)
        {
            v4f32 _sum00;
            v4f32 _sum01;
            v4f32 _sum10;
            v4f32 _sum11;

            if (k == 0)
            {
                _sum00 = (v4f32)__msa_fill_w(0);
                _sum01 = (v4f32)__msa_fill_w(0);
                _sum10 = (v4f32)__msa_fill_w(0);
                _sum11 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum00 = (v4f32)__msa_ld_w(outptr, 0);
                _sum01 = (v4f32)__msa_ld_w(outptr + 4, 0);
                _sum10 = (v4f32)__msa_ld_w(outptr + 8, 0);
                _sum11 = (v4f32)__msa_ld_w(outptr + 12, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 8);
                v4f32 _pA0 = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA1 = (v4f32)__msa_ld_w(pA + 4, 0);
                v4f32 _pB = (v4f32)__msa_fill_d_ptr(pB);
                v4f32 _pB1 = (v4f32)__msa_shf_w((v4i32)_pB, _MSA_SHUFFLE(2, 3, 0, 1));

                _sum00 = __ncnn_msa_fmadd_w(_sum00, _pA0, _pB);
                _sum10 = __ncnn_msa_fmadd_w(_sum10, _pA0, _pB1);
                _sum01 = __ncnn_msa_fmadd_w(_sum01, _pA1, _pB);
                _sum11 = __ncnn_msa_fmadd_w(_sum11, _pA1, _pB1);
                pA += 8;
                pB += 2;
            }

            __msa_st_w((v4i32)_sum00, outptr, 0);
            __msa_st_w((v4i32)_sum01, outptr + 4, 0);
            __msa_st_w((v4i32)_sum10, outptr + 8, 0);
            __msa_st_w((v4i32)_sum11, outptr + 12, 0);

            outptr += 16;
        }

        for (; jj < max_jj; jj += 1)
        {
            v4f32 _sum00;
            v4f32 _sum01;

            if (k == 0)
            {
                _sum00 = (v4f32)__msa_fill_w(0);
                _sum01 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum00 = (v4f32)__msa_ld_w(outptr, 0);
                _sum01 = (v4f32)__msa_ld_w(outptr + 4, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 4);
                v4f32 _pA0 = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA1 = (v4f32)__msa_ld_w(pA + 4, 0);
                _sum00 = __ncnn_msa_fmadd_w(_sum00, _pA0, __msa_fill_w_f32(pB[0]));
                _sum01 = __ncnn_msa_fmadd_w(_sum01, _pA1, __msa_fill_w_f32(pB[0]));
                pA += 8;
                pB += 1;
            }

            __msa_st_w((v4i32)_sum00, outptr, 0);
            __msa_st_w((v4i32)_sum01, outptr + 4, 0);

            outptr += 8;
        }

        pAT += max_kk * 8;
    }
#endif // __mips_msa

#if __mips_msa
    for (; ii + 3 < max_ii; ii += 4)
    {
        const float* pB = pBT;

        int jj = 0;
        for (; jj + 7 < max_jj; jj += 8)
        {
            v4f32 _sum0;
            v4f32 _sum1;
            v4f32 _sum2;
            v4f32 _sum3;
            v4f32 _sum4;
            v4f32 _sum5;
            v4f32 _sum6;
            v4f32 _sum7;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
                _sum1 = (v4f32)__msa_fill_w(0);
                _sum2 = (v4f32)__msa_fill_w(0);
                _sum3 = (v4f32)__msa_fill_w(0);
                _sum4 = (v4f32)__msa_fill_w(0);
                _sum5 = (v4f32)__msa_fill_w(0);
                _sum6 = (v4f32)__msa_fill_w(0);
                _sum7 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
                _sum1 = (v4f32)__msa_ld_w(outptr + 4, 0);
                _sum2 = (v4f32)__msa_ld_w(outptr + 8, 0);
                _sum3 = (v4f32)__msa_ld_w(outptr + 12, 0);
                _sum4 = (v4f32)__msa_ld_w(outptr + 16, 0);
                _sum5 = (v4f32)__msa_ld_w(outptr + 20, 0);
                _sum6 = (v4f32)__msa_ld_w(outptr + 24, 0);
                _sum7 = (v4f32)__msa_ld_w(outptr + 28, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 16);
                v4f32 _pA = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA1 = (v4f32)__msa_shf_w((v4i32)_pA, _MSA_SHUFFLE(1, 0, 3, 2));
                v4f32 _pB0 = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_ld_w(pB + 4, 0);
                v4f32 _pB0r = (v4f32)__msa_shf_w((v4i32)_pB0, _MSA_SHUFFLE(0, 3, 2, 1));
                v4f32 _pB1r = (v4f32)__msa_shf_w((v4i32)_pB1, _MSA_SHUFFLE(0, 3, 2, 1));

                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB0);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA, _pB0r);
                _sum2 = __ncnn_msa_fmadd_w(_sum2, _pA1, _pB0);
                _sum3 = __ncnn_msa_fmadd_w(_sum3, _pA1, _pB0r);
                _sum4 = __ncnn_msa_fmadd_w(_sum4, _pA, _pB1);
                _sum5 = __ncnn_msa_fmadd_w(_sum5, _pA, _pB1r);
                _sum6 = __ncnn_msa_fmadd_w(_sum6, _pA1, _pB1);
                _sum7 = __ncnn_msa_fmadd_w(_sum7, _pA1, _pB1r);
                pA += 4;
                pB += 8;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
            __msa_st_w((v4i32)_sum1, outptr + 4, 0);
            __msa_st_w((v4i32)_sum2, outptr + 8, 0);
            __msa_st_w((v4i32)_sum3, outptr + 12, 0);
            __msa_st_w((v4i32)_sum4, outptr + 16, 0);
            __msa_st_w((v4i32)_sum5, outptr + 20, 0);
            __msa_st_w((v4i32)_sum6, outptr + 24, 0);
            __msa_st_w((v4i32)_sum7, outptr + 28, 0);

            outptr += 32;
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            v4f32 _sum0;
            v4f32 _sum1;
            v4f32 _sum2;
            v4f32 _sum3;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
                _sum1 = (v4f32)__msa_fill_w(0);
                _sum2 = (v4f32)__msa_fill_w(0);
                _sum3 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
                _sum1 = (v4f32)__msa_ld_w(outptr + 4, 0);
                _sum2 = (v4f32)__msa_ld_w(outptr + 8, 0);
                _sum3 = (v4f32)__msa_ld_w(outptr + 12, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 16);
                v4f32 _pA = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA1 = (v4f32)__msa_shf_w((v4i32)_pA, _MSA_SHUFFLE(1, 0, 3, 2));
                v4f32 _pB = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_shf_w((v4i32)_pB, _MSA_SHUFFLE(0, 3, 2, 1));

                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA, _pB1);
                _sum2 = __ncnn_msa_fmadd_w(_sum2, _pA1, _pB);
                _sum3 = __ncnn_msa_fmadd_w(_sum3, _pA1, _pB1);
                pA += 4;
                pB += 4;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
            __msa_st_w((v4i32)_sum1, outptr + 4, 0);
            __msa_st_w((v4i32)_sum2, outptr + 8, 0);
            __msa_st_w((v4i32)_sum3, outptr + 12, 0);

            outptr += 16;
        }

        for (; jj + 1 < max_jj; jj += 2)
        {
            v4f32 _sum0;
            v4f32 _sum1;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
                _sum1 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
                _sum1 = (v4f32)__msa_ld_w(outptr + 4, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 8);
                v4f32 _pA = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pB = (v4f32)__msa_fill_d_ptr(pB);
                v4f32 _pB1 = (v4f32)__msa_shf_w((v4i32)_pB, _MSA_SHUFFLE(2, 3, 0, 1));

                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA, _pB1);
                pA += 4;
                pB += 2;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
            __msa_st_w((v4i32)_sum1, outptr + 4, 0);

            outptr += 8;
        }

        for (; jj < max_jj; jj += 1)
        {
            v4f32 _sum0;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                __builtin_prefetch(pA + 16);
                __builtin_prefetch(pB + 4);
                v4f32 _pA = (v4f32)__msa_ld_w(pA, 0);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, __msa_fill_w_f32(pB[0]));
                pA += 4;
                pB += 1;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);

            outptr += 4;
        }

        pAT += max_kk * 4;
    }
#endif // __mips_msa

    for (; ii + 1 < max_ii; ii += 2)
    {
        const float* pB = pBT;

        int jj = 0;
#if __mips_msa
        for (; jj + 7 < max_jj; jj += 8)
        {
            v4f32 _sum0;
            v4f32 _sum1;
            v4f32 _sum2;
            v4f32 _sum3;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
                _sum1 = (v4f32)__msa_fill_w(0);
                _sum2 = (v4f32)__msa_fill_w(0);
                _sum3 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
                _sum1 = (v4f32)__msa_ld_w(outptr + 4, 0);
                _sum2 = (v4f32)__msa_ld_w(outptr + 8, 0);
                _sum3 = (v4f32)__msa_ld_w(outptr + 12, 0);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk + 1 < max_kk; kk += 2)
            {
                __builtin_prefetch(pB + 32);
                v4f32 _pA = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA0 = (v4f32)__msa_ilvr_d((v2i64)_pA, (v2i64)_pA);
                v4f32 _pA1 = (v4f32)__msa_ilvl_d((v2i64)_pA, (v2i64)_pA);
                v4f32 _pB0 = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_ld_w(pB + 4, 0);
                v4f32 _pB2 = (v4f32)__msa_ld_w(pB + 8, 0);
                v4f32 _pB3 = (v4f32)__msa_ld_w(pB + 12, 0);
                v4f32 _pB01 = (v4f32)__msa_ilvr_w((v4i32)_pB0, (v4i32)_pB0);
                v4f32 _pB23 = (v4f32)__msa_ilvl_w((v4i32)_pB0, (v4i32)_pB0);
                v4f32 _pB45 = (v4f32)__msa_ilvr_w((v4i32)_pB1, (v4i32)_pB1);
                v4f32 _pB67 = (v4f32)__msa_ilvl_w((v4i32)_pB1, (v4i32)_pB1);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA0, _pB01);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA0, _pB23);
                _sum2 = __ncnn_msa_fmadd_w(_sum2, _pA0, _pB45);
                _sum3 = __ncnn_msa_fmadd_w(_sum3, _pA0, _pB67);
                _pB01 = (v4f32)__msa_ilvr_w((v4i32)_pB2, (v4i32)_pB2);
                _pB23 = (v4f32)__msa_ilvl_w((v4i32)_pB2, (v4i32)_pB2);
                _pB45 = (v4f32)__msa_ilvr_w((v4i32)_pB3, (v4i32)_pB3);
                _pB67 = (v4f32)__msa_ilvl_w((v4i32)_pB3, (v4i32)_pB3);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA1, _pB01);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA1, _pB23);
                _sum2 = __ncnn_msa_fmadd_w(_sum2, _pA1, _pB45);
                _sum3 = __ncnn_msa_fmadd_w(_sum3, _pA1, _pB67);
                pA += 4;
                pB += 16;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
            __msa_st_w((v4i32)_sum1, outptr + 4, 0);
            __msa_st_w((v4i32)_sum2, outptr + 8, 0);
            __msa_st_w((v4i32)_sum3, outptr + 12, 0);

            for (; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                const float a1 = pA[1];
                outptr[0] += a0 * pB[0];
                outptr[1] += a1 * pB[0];
                outptr[2] += a0 * pB[1];
                outptr[3] += a1 * pB[1];
                outptr[4] += a0 * pB[2];
                outptr[5] += a1 * pB[2];
                outptr[6] += a0 * pB[3];
                outptr[7] += a1 * pB[3];
                outptr[8] += a0 * pB[4];
                outptr[9] += a1 * pB[4];
                outptr[10] += a0 * pB[5];
                outptr[11] += a1 * pB[5];
                outptr[12] += a0 * pB[6];
                outptr[13] += a1 * pB[6];
                outptr[14] += a0 * pB[7];
                outptr[15] += a1 * pB[7];
                pA += 2;
                pB += 8;
            }

            outptr += 16;
        }
#endif // __mips_msa

        for (; jj + 3 < max_jj; jj += 4)
        {
#if __mips_msa
            v4f32 _sum0;
            v4f32 _sum1;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
                _sum1 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
                _sum1 = (v4f32)__msa_ld_w(outptr + 4, 0);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk + 1 < max_kk; kk += 2)
            {
                __builtin_prefetch(pB + 16);
                v4f32 _pA = (v4f32)__msa_ld_w(pA, 0);
                v4f32 _pA0 = (v4f32)__msa_ilvr_d((v2i64)_pA, (v2i64)_pA);
                v4f32 _pA1 = (v4f32)__msa_ilvl_d((v2i64)_pA, (v2i64)_pA);
                v4f32 _pB0 = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_ld_w(pB + 4, 0);
                v4f32 _pB01 = (v4f32)__msa_ilvr_w((v4i32)_pB0, (v4i32)_pB0);
                v4f32 _pB23 = (v4f32)__msa_ilvl_w((v4i32)_pB0, (v4i32)_pB0);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA0, _pB01);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA0, _pB23);
                _pB01 = (v4f32)__msa_ilvr_w((v4i32)_pB1, (v4i32)_pB1);
                _pB23 = (v4f32)__msa_ilvl_w((v4i32)_pB1, (v4i32)_pB1);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA1, _pB01);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA1, _pB23);
                pA += 4;
                pB += 8;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
            __msa_st_w((v4i32)_sum1, outptr + 4, 0);

            for (; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                const float a1 = pA[1];
                outptr[0] += a0 * pB[0];
                outptr[1] += a1 * pB[0];
                outptr[2] += a0 * pB[1];
                outptr[3] += a1 * pB[1];
                outptr[4] += a0 * pB[2];
                outptr[5] += a1 * pB[2];
                outptr[6] += a0 * pB[3];
                outptr[7] += a1 * pB[3];
                pA += 2;
                pB += 4;
            }
#else
            float sum00;
            float sum01;
            float sum10;
            float sum11;
            float sum20;
            float sum21;
            float sum30;
            float sum31;

            if (k == 0)
            {
                sum00 = 0.f;
                sum01 = 0.f;
                sum10 = 0.f;
                sum11 = 0.f;
                sum20 = 0.f;
                sum21 = 0.f;
                sum30 = 0.f;
                sum31 = 0.f;
            }
            else
            {
                sum00 = outptr[0];
                sum01 = outptr[1];
                sum10 = outptr[2];
                sum11 = outptr[3];
                sum20 = outptr[4];
                sum21 = outptr[5];
                sum30 = outptr[6];
                sum31 = outptr[7];
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                const float a1 = pA[1];
                sum00 += a0 * pB[0];
                sum01 += a1 * pB[0];
                sum10 += a0 * pB[1];
                sum11 += a1 * pB[1];
                sum20 += a0 * pB[2];
                sum21 += a1 * pB[2];
                sum30 += a0 * pB[3];
                sum31 += a1 * pB[3];
                pA += 2;
                pB += 4;
            }

            outptr[0] = sum00;
            outptr[1] = sum01;
            outptr[2] = sum10;
            outptr[3] = sum11;
            outptr[4] = sum20;
            outptr[5] = sum21;
            outptr[6] = sum30;
            outptr[7] = sum31;
#endif // __mips_msa

            outptr += 8;
        }

        for (; jj + 1 < max_jj; jj += 2)
        {
            float sum00;
            float sum01;
            float sum10;
            float sum11;

            if (k == 0)
            {
                sum00 = 0.f;
                sum01 = 0.f;
                sum10 = 0.f;
                sum11 = 0.f;
            }
            else
            {
                sum00 = outptr[0];
                sum01 = outptr[1];
                sum10 = outptr[2];
                sum11 = outptr[3];
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                const float a1 = pA[1];
                sum00 += a0 * pB[0];
                sum01 += a1 * pB[0];
                sum10 += a0 * pB[1];
                sum11 += a1 * pB[1];
                pA += 2;
                pB += 2;
            }

            outptr[0] = sum00;
            outptr[1] = sum01;
            outptr[2] = sum10;
            outptr[3] = sum11;

            outptr += 4;
        }

        for (; jj < max_jj; jj += 1)
        {
            float sum0;
            float sum1;

            if (k == 0)
            {
                sum0 = 0.f;
                sum1 = 0.f;
            }
            else
            {
                sum0 = outptr[0];
                sum1 = outptr[1];
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                const float a1 = pA[1];
                sum0 += a0 * pB[0];
                sum1 += a1 * pB[0];
                pA += 2;
                pB += 1;
            }

            outptr[0] = sum0;
            outptr[1] = sum1;

            outptr += 2;
        }

        pAT += max_kk * 2;
    }

    for (; ii < max_ii; ii += 1)
    {
        const float* pB = pBT;

        int jj = 0;
#if __mips_msa
        for (; jj + 7 < max_jj; jj += 8)
        {
            v4f32 _sum0;
            v4f32 _sum8;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
                _sum8 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
                _sum8 = (v4f32)__msa_ld_w(outptr + 4, 0);
            }

            const float* pA = pAT;
            int kk = 0;
            v4f32 _sum1 = (v4f32)__msa_fill_w(0);
            v4f32 _sum2 = (v4f32)__msa_fill_w(0);
            v4f32 _sum3 = (v4f32)__msa_fill_w(0);
            v4f32 _sum9 = (v4f32)__msa_fill_w(0);
            v4f32 _suma = (v4f32)__msa_fill_w(0);
            v4f32 _sumb = (v4f32)__msa_fill_w(0);
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(pB + 64);
                v4f32 _pA = __msa_fill_w_f32(pA[0]);
                v4f32 _pB0 = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_ld_w(pB + 4, 0);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB0);
                _sum8 = __ncnn_msa_fmadd_w(_sum8, _pA, _pB1);

                _pA = __msa_fill_w_f32(pA[1]);
                _pB0 = (v4f32)__msa_ld_w(pB + 8, 0);
                _pB1 = (v4f32)__msa_ld_w(pB + 12, 0);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA, _pB0);
                _sum9 = __ncnn_msa_fmadd_w(_sum9, _pA, _pB1);

                _pA = __msa_fill_w_f32(pA[2]);
                _pB0 = (v4f32)__msa_ld_w(pB + 16, 0);
                _pB1 = (v4f32)__msa_ld_w(pB + 20, 0);
                _sum2 = __ncnn_msa_fmadd_w(_sum2, _pA, _pB0);
                _suma = __ncnn_msa_fmadd_w(_suma, _pA, _pB1);

                _pA = __msa_fill_w_f32(pA[3]);
                _pB0 = (v4f32)__msa_ld_w(pB + 24, 0);
                _pB1 = (v4f32)__msa_ld_w(pB + 28, 0);
                _sum3 = __ncnn_msa_fmadd_w(_sum3, _pA, _pB0);
                _sumb = __ncnn_msa_fmadd_w(_sumb, _pA, _pB1);

                pA += 4;
                pB += 32;
            }
            _sum0 = __msa_fadd_w(_sum0, _sum1);
            _sum2 = __msa_fadd_w(_sum2, _sum3);
            _sum0 = __msa_fadd_w(_sum0, _sum2);
            _sum8 = __msa_fadd_w(_sum8, _sum9);
            _suma = __msa_fadd_w(_suma, _sumb);
            _sum8 = __msa_fadd_w(_sum8, _suma);
            for (; kk < max_kk; kk++)
            {
                v4f32 _pA = __msa_fill_w_f32(pA[0]);
                v4f32 _pB0 = (v4f32)__msa_ld_w(pB, 0);
                v4f32 _pB1 = (v4f32)__msa_ld_w(pB + 4, 0);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB0);
                _sum8 = __ncnn_msa_fmadd_w(_sum8, _pA, _pB1);
                pA += 1;
                pB += 8;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
            __msa_st_w((v4i32)_sum8, outptr + 4, 0);

            outptr += 8;
        }
#endif // __mips_msa

        for (; jj + 3 < max_jj; jj += 4)
        {
#if __mips_msa
            v4f32 _sum0;

            if (k == 0)
            {
                _sum0 = (v4f32)__msa_fill_w(0);
            }
            else
            {
                _sum0 = (v4f32)__msa_ld_w(outptr, 0);
            }

            const float* pA = pAT;
            int kk = 0;
            v4f32 _sum1 = (v4f32)__msa_fill_w(0);
            v4f32 _sum2 = (v4f32)__msa_fill_w(0);
            v4f32 _sum3 = (v4f32)__msa_fill_w(0);
            for (; kk + 3 < max_kk; kk += 4)
            {
                __builtin_prefetch(pB + 32);
                v4f32 _pA = __msa_fill_w_f32(pA[0]);
                v4f32 _pB = (v4f32)__msa_ld_w(pB, 0);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB);

                _pA = __msa_fill_w_f32(pA[1]);
                _pB = (v4f32)__msa_ld_w(pB + 4, 0);
                _sum1 = __ncnn_msa_fmadd_w(_sum1, _pA, _pB);

                _pA = __msa_fill_w_f32(pA[2]);
                _pB = (v4f32)__msa_ld_w(pB + 8, 0);
                _sum2 = __ncnn_msa_fmadd_w(_sum2, _pA, _pB);

                _pA = __msa_fill_w_f32(pA[3]);
                _pB = (v4f32)__msa_ld_w(pB + 12, 0);
                _sum3 = __ncnn_msa_fmadd_w(_sum3, _pA, _pB);

                pA += 4;
                pB += 16;
            }
            _sum0 = __msa_fadd_w(_sum0, _sum1);
            _sum2 = __msa_fadd_w(_sum2, _sum3);
            _sum0 = __msa_fadd_w(_sum0, _sum2);
            for (; kk < max_kk; kk++)
            {
                v4f32 _pA = __msa_fill_w_f32(pA[0]);
                v4f32 _pB = (v4f32)__msa_ld_w(pB, 0);
                _sum0 = __ncnn_msa_fmadd_w(_sum0, _pA, _pB);
                pA += 1;
                pB += 4;
            }

            __msa_st_w((v4i32)_sum0, outptr, 0);
#else
            float sum0;
            float sum1;
            float sum2;
            float sum3;

            if (k == 0)
            {
                sum0 = 0.f;
                sum1 = 0.f;
                sum2 = 0.f;
                sum3 = 0.f;
            }
            else
            {
                sum0 = outptr[0];
                sum1 = outptr[1];
                sum2 = outptr[2];
                sum3 = outptr[3];
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                sum0 += a0 * pB[0];
                sum1 += a0 * pB[1];
                sum2 += a0 * pB[2];
                sum3 += a0 * pB[3];
                pA += 1;
                pB += 4;
            }

            outptr[0] = sum0;
            outptr[1] = sum1;
            outptr[2] = sum2;
            outptr[3] = sum3;
#endif // __mips_msa

            outptr += 4;
        }

        for (; jj + 1 < max_jj; jj += 2)
        {
            float sum0;
            float sum1;

            if (k == 0)
            {
                sum0 = 0.f;
                sum1 = 0.f;
            }
            else
            {
                sum0 = outptr[0];
                sum1 = outptr[1];
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                const float a0 = pA[0];
                sum0 += a0 * pB[0];
                sum1 += a0 * pB[1];
                pA += 1;
                pB += 2;
            }

            outptr[0] = sum0;
            outptr[1] = sum1;

            outptr += 2;
        }

        for (; jj < max_jj; jj += 1)
        {
            float sum0;

            if (k == 0)
            {
                sum0 = 0.f;
            }
            else
            {
                sum0 = outptr[0];
            }

            const float* pA = pAT;
            for (int kk = 0; kk < max_kk; kk++)
            {
                sum0 += pA[0] * pB[0];
                pA += 1;
                pB += 1;
            }

            outptr[0] = sum0;

            outptr += 1;
        }

        pAT += max_kk;
    }
}

static void get_optimal_tile_mnk(int M, int N, int K, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int& TILE_M, int& TILE_N, int& TILE_K, int nT)
{
    const size_t l2_cache_size = get_cpu_level2_cache_size();

    if (nT == 0)
        nT = get_physical_big_cpu_count();

    int tile_size = (int)sqrtf((float)l2_cache_size / 3 / sizeof(float));

#if __mips_msa
    TILE_M = std::max(8, tile_size / 8 * 8);
    TILE_N = std::max(8, tile_size / 8 * 8);
    TILE_K = std::max(4, tile_size / 4 * 4);
#else
    TILE_M = std::max(2, tile_size / 2 * 2);
    TILE_N = std::max(4, tile_size / 4 * 4);
    TILE_K = std::max(2, tile_size / 2 * 2);
#endif

    if (K > 0)
    {
        int nn_K = (K + TILE_K - 1) / TILE_K;
#if __mips_msa
        TILE_K = std::min(TILE_K, ((K + nn_K - 1) / nn_K + 3) / 4 * 4);
#else
        TILE_K = std::min(TILE_K, ((K + nn_K - 1) / nn_K + 1) / 2 * 2);
#endif

        if (nn_K == 1)
        {
            tile_size = (int)((float)l2_cache_size / 2 / sizeof(float) / TILE_K);
#if __mips_msa
            TILE_M = std::max(8, tile_size / 8 * 8);
            TILE_N = std::max(8, tile_size / 8 * 8);
#else
            TILE_M = std::max(2, tile_size / 2 * 2);
            TILE_N = std::max(4, tile_size / 4 * 4);
#endif
        }
    }

    TILE_M *= std::min(nT, get_physical_cpu_count());

    if (M > 0)
    {
        int nn_M = (M + TILE_M - 1) / TILE_M;
#if __mips_msa
        TILE_M = std::min(TILE_M, ((M + nn_M - 1) / nn_M + 7) / 8 * 8);
#else
        TILE_M = std::min(TILE_M, ((M + nn_M - 1) / nn_M + 1) / 2 * 2);
#endif
    }

    if (N > 0)
    {
        int nn_N = (N + TILE_N - 1) / TILE_N;
#if __mips_msa
        TILE_N = std::min(TILE_N, ((N + nn_N - 1) / nn_N + 7) / 8 * 8);
#else
        TILE_N = std::min(TILE_N, ((N + nn_N - 1) / nn_N + 3) / 4 * 4);
#endif
    }

    if (nT > 1)
    {
#if __mips_msa
        TILE_M = std::min(TILE_M, (std::max(1, TILE_M / nT) + 7) / 8 * 8);
#else
        TILE_M = std::min(TILE_M, (std::max(1, TILE_M / nT) + 1) / 2 * 2);
#endif
    }

#if __mips_msa
    if (constant_TILE_M > 0)
        TILE_M = (constant_TILE_M + 7) / 8 * 8;
    if (constant_TILE_N > 0)
        TILE_N = (constant_TILE_N + 7) / 8 * 8;
    if (constant_TILE_K > 0)
        TILE_K = (constant_TILE_K + 3) / 4 * 4;
#else
    if (constant_TILE_M > 0)
        TILE_M = (constant_TILE_M + 1) / 2 * 2;
    if (constant_TILE_N > 0)
        TILE_N = (constant_TILE_N + 3) / 4 * 4;
    if (constant_TILE_K > 0)
        TILE_K = (constant_TILE_K + 1) / 2 * 2;
#endif
}

static int gemm_mips(const Mat& A, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int transA, int transB, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    int TILE_M;
    int TILE_N;
    int TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, nn_K, nn_N, 4u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;
    #pragma omp parallel for num_threads(nT)
    for (int ppjk = 0; ppjk < nn_NK; ppjk++)
    {
        const int ppj = ppjk / nn_K;
        const int ppk = ppjk % nn_K;

        const int j = ppj * TILE_N;
        const int k = ppk * TILE_K;

        const int max_jj = std::min(N - j, TILE_N);
        const int max_kk = std::min(K - k, TILE_K);

        Mat BT_tile = BT.channel(ppj).row_range(ppk, 1);

        if (transB)
            pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
        else
            transpose_pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
    }

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, nn_K, nn_M, 4u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(nT)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min(M - i, TILE_M);
            const int max_kk = std::min(K - k, TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            if (transA)
                transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
            else
                pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
        }

        const int nn_MN = nn_M * nn_N;
        #pragma omp parallel for num_threads(nT)
        for (int ppij = 0; ppij < nn_MN; ppij++)
        {
            const int ppi = ppij / nn_N;
            const int ppj = ppij % nn_N;

            const int i = ppi * TILE_M;
            const int j = ppj * TILE_N;

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min(N - j, TILE_N);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
            {
                CT_tile = CT.channel(get_omp_thread_num());
                pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
            }

            const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min(K - k, TILE_K);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
            }

            unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, 1.f, 1.f, output_transpose, 1);
        }
    }
    else
    {
        Mat ATX(TILE_K * TILE_M, nn_K, nT, 4u, opt.workspace_allocator);
        if (ATX.empty())
            return -100;

        #pragma omp parallel for num_threads(nT)
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            const int i = ppi * TILE_M;

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
                CT_tile = CT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min(N - j, TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
                }

                const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);
                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                            transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                        else
                            pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                    }

                    gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
                }

                unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, 1.f, 1.f, output_transpose, 1);
            }
        }
    }

    return 0;
}

static int gemm_AT_mips(const Mat& AT, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int K, int transB, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    int TILE_M;
    int TILE_N;
    int TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, nn_K, nn_N, 4u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;
    #pragma omp parallel for num_threads(nT)
    for (int ppjk = 0; ppjk < nn_NK; ppjk++)
    {
        const int ppj = ppjk / nn_K;
        const int ppk = ppjk % nn_K;

        const int j = ppj * TILE_N;
        const int k = ppk * TILE_K;

        const int max_jj = std::min(N - j, TILE_N);
        const int max_kk = std::min(K - k, TILE_K);

        Mat BT_tile = BT.channel(ppj).row_range(ppk, 1);

        if (transB)
            pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
        else
            transpose_pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
    }

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    const int nn_MN = nn_M * nn_N;
    #pragma omp parallel for num_threads(nT)
    for (int ppij = 0; ppij < nn_MN; ppij++)
    {
        const int ppi = ppij / nn_N;
        const int ppj = ppij % nn_N;

        const int i = ppi * TILE_M;
        const int j = ppj * TILE_N;

        const int max_ii = std::min(M - i, TILE_M);
        const int max_jj = std::min(N - j, TILE_N);

        Mat topT_tile = topT.channel(get_omp_thread_num());
        Mat CT_tile;
        if (broadcast_type_C == 3)
        {
            CT_tile = CT.channel(get_omp_thread_num());
            pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
        }

        const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min(K - k, TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
        }

        unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, 1.f, 1.f, output_transpose, 1);
    }

    return 0;
}

static int gemm_BT_mips(const Mat& A, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K, int transA, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;

    int TILE_M;
    int TILE_N;
    int TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, nn_K, nn_M, 4u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(nT)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min(M - i, TILE_M);
            const int max_kk = std::min(K - k, TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            if (transA)
                transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
            else
                pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
        }

        const int nn_MN = nn_M * nn_N;
        #pragma omp parallel for num_threads(nT)
        for (int ppij = 0; ppij < nn_MN; ppij++)
        {
            const int ppi = ppij / nn_N;
            const int ppj = ppij % nn_N;

            const int i = ppi * TILE_M;
            const int j = ppj * TILE_N;

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min(N - j, TILE_N);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
            {
                CT_tile = CT.channel(get_omp_thread_num());
                pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
            }

            const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min(K - k, TILE_K);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
            }

            unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, 1.f, 1.f, output_transpose, 1);
        }
    }
    else
    {
        Mat ATX(TILE_K * TILE_M, nn_K, nT, 4u, opt.workspace_allocator);
        if (ATX.empty())
            return -100;

        #pragma omp parallel for num_threads(nT)
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            const int i = ppi * TILE_M;

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
                CT_tile = CT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min(N - j, TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
                }

                const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);
                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                            transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                        else
                            pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                    }

                    gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
                }

                unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, 1.f, 1.f, output_transpose, 1);
            }
        }
    }

    return 0;
}

static int gemm_AT_BT_mips(const Mat& AT, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int N, int K, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    int TILE_M;
    int TILE_N;
    int TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    const int nn_MN = nn_M * nn_N;
    #pragma omp parallel for num_threads(nT)
    for (int ppij = 0; ppij < nn_MN; ppij++)
    {
        const int ppi = ppij / nn_N;
        const int ppj = ppij % nn_N;

        const int i = ppi * TILE_M;
        const int j = ppj * TILE_N;

        const int max_ii = std::min(M - i, TILE_M);
        const int max_jj = std::min(N - j, TILE_N);

        Mat topT_tile = topT.channel(get_omp_thread_num());
        Mat CT_tile;
        if (broadcast_type_C == 3)
        {
            CT_tile = CT.channel(get_omp_thread_num());
            pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
        }

        const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min(K - k, TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
        }

        unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, 1.f, 1.f, output_transpose, 1);
    }

    return 0;
}

int Gemm_mips::create_pipeline(const Option& opt)
{
    const bool weight_int8 = quantize_term >= 900 && quantize_term <= 902;

    if (!weight_int8)
    {
        AT_data.release();
        BT_data.release();
        CT_data.release();
        nT = 0;
    }

    if (weight_int8 || weight_block_quantize)
    {
#if NCNN_WEIGHT_QUANT
        if (weight_int8 && opt.use_int8_inference && quantize_term != 901)
            return create_pipeline_int8sa(opt);

        if (weight_block_quantize && weight_block_quantize_bits == 8)
            return create_pipeline_int8sa(opt);

        if (weight_block_quantize_has_input_scale)
            return 0;

        if (weight_block_quantize_bits == 4)
            return create_pipeline_int4s(opt);

        if (weight_block_quantize_bits == 6)
            return create_pipeline_int6s(opt);

        return create_pipeline_int8s(opt);
#else
        return 0;
#endif // NCNN_WEIGHT_QUANT
    }

#if NCNN_INT8
    if (quantize_term)
    {
        return create_pipeline_int8(opt);
    }
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage)
        return create_pipeline_bf16s(opt);
#endif

    if (constantA)
    {
        const int M = constantM;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk(M, 0, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_M = (M + TILE_M - 1) / TILE_M;
        const int nn_K = (K + TILE_K - 1) / TILE_K;

        AT_data.create(TILE_K * TILE_M, nn_K, nn_M, 4u, (Allocator*)0);
        if (AT_data.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_kk = std::min((K - k), TILE_K);

            Mat AT_tile = AT_data.channel(i / TILE_M).row_range(k / TILE_K, 1);

            if (transA)
            {
                transpose_pack_A_tile(A_data, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile(A_data, AT_tile, i, max_ii, k, max_kk);
            }
        }
    }

    if (constantB)
    {
        const int N = constantN;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_N = (N + TILE_N - 1) / TILE_N;
        const int nn_K = (K + TILE_K - 1) / TILE_K;

        BT_data.create(TILE_K * TILE_N, nn_K, nn_N, 4u, (Allocator*)0);
        if (BT_data.empty())
            return -100;

        const int nn_NK = nn_N * nn_K;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppjk = 0; ppjk < nn_NK; ppjk++)
        {
            const int ppj = ppjk / nn_K;
            const int ppk = ppjk % nn_K;

            const int j = ppj * TILE_N;
            const int k = ppk * TILE_K;

            const int max_jj = std::min((N - j), TILE_N);
            const int max_kk = std::min((K - k), TILE_K);

            Mat BT_tile = BT_data.channel(j / TILE_N).row_range(k / TILE_K, 1);

            if (transB)
            {
                pack_B_tile(B_data, BT_tile, j, max_jj, k, max_kk);
            }
            else
            {
                transpose_pack_B_tile(B_data, BT_tile, j, max_jj, k, max_kk);
            }
        }
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        CT_data = C_data;

#if __mips_msa
        if (constant_broadcast_type_C == 3 && opt.use_packing_layout)
        {
            int C_elempack = constantM % 8 == 0 ? 8 : constantM % 4 == 0 ? 4 : 1;
            convert_packing(C_data, CT_data, C_elempack, opt);
            if (CT_data.empty())
                return -100;
        }
#endif // __mips_msa

        // pre-multiply C with beta
        if (beta != 1.f)
        {
            Mat C2;
            C2.create_like(CT_data);
            if (C2.empty())
                return -100;

            const int size = CT_data.total() * CT_data.elempack;
            for (int i = 0; i < size; i++)
            {
                C2[i] = CT_data[i] * beta;
            }

            CT_data = C2;
        }
    }

    if (constantA || constantB || constantC)
    {
        nT = opt.num_threads;
    }

    return 0;
}

int Gemm_mips::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    if (quantize_term >= 900 && quantize_term <= 902)
    {
#if NCNN_WEIGHT_QUANT
        if (!BT_data_wq_int8.empty())
            return forward_int8sa(bottom_blobs, top_blobs, opt);
        return forward_weight_quantized(bottom_blobs, top_blobs, opt);
#endif
        return Gemm::forward(bottom_blobs, top_blobs, opt);
    }

    if (weight_block_quantize)
    {
#if NCNN_WEIGHT_QUANT
        if (weight_block_quantize_bits == 8)
            return forward_int8sa(bottom_blobs, top_blobs, opt);
        if (!weight_block_quantize_has_input_scale)
            return forward_weight_quantized(bottom_blobs, top_blobs, opt);
#endif

        return Gemm::forward(bottom_blobs, top_blobs, opt);
    }

#if NCNN_INT8
    if (quantize_term)
    {
        return forward_int8(bottom_blobs, top_blobs, opt);
    }
#endif

    const Mat& bottom_blob = bottom_blobs.empty() ? AT_data : bottom_blobs[0];
    int elembits = bottom_blob.elembits();

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_bf16s(bottom_blobs, top_blobs, opt);
#endif

    int M;
    int N;
    if (constantA && constantB)
    {
        M = constantM;
        N = constantN;
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        M = constantM;
        N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
        N = constantN;
    }
    else
    {
        const Mat& A = bottom_blobs[0];
        const Mat& B = bottom_blobs[1];
        M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
        N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;
    }

    Mat C;
    int broadcast_type_C = 0;
    if (constantC)
    {
        C = CT_data;
        broadcast_type_C = constant_broadcast_type_C;
    }
    else
    {
        if (constantA && constantB)
        {
            C = bottom_blobs.size() == 1 ? bottom_blobs[0] : Mat();
        }
        else if (constantA)
        {
            C = bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
        }
        else if (constantB)
        {
            C = bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
        }
        else
        {
            C = bottom_blobs.size() == 3 ? bottom_blobs[2] : Mat();
        }

        if (!C.empty())
        {
            broadcast_type_C = resolve_broadcast_type_C(C, M, N);

            // pre-multiply C with beta
            if (beta != 1.f)
            {
                Mat C2;
                C2.create_like(C, opt.workspace_allocator);
                if (C2.empty())
                    return -100;

                const int size = C.total() * C.elempack;
                for (int i = 0; i < size; i++)
                {
                    C2[i] = C[i] * beta;
                }

                C = C2;
            }
        }
    }

    int out_elempack = 1;
#if __mips_msa
    if (opt.use_packing_layout)
    {
        int outh = output_transpose ? N : M;
        out_elempack = outh % 4 == 0 ? 4 : 1;
    }
#endif // __mips_msa
    if (output_elempack)
        out_elempack = output_elempack;
    size_t out_elemsize = 4u * out_elempack;

    Mat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(M, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(N, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    if (top_blob.empty())
        return -100;

    int _nT = nT ? nT : opt.num_threads;
    if (nT != 0 && opt.num_threads != nT)
    {
        // force num_threads the same as in create_pipeline
        // so we could use pre-packed A/B from the same tile config
        NCNN_LOGE("opt.num_threads %d changed, gemm will use load-time value %d", opt.num_threads, nT);
    }

    int ret = 0;
    if (constantA && constantB)
    {
        ret = gemm_AT_BT_mips(AT_data, BT_data, C, top_blob, broadcast_type_C, constantM, constantN, constantK, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        ret = gemm_AT_mips(AT_data, B, C, top_blob, broadcast_type_C, constantM, constantK, transB, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        ret = gemm_BT_mips(A, BT_data, C, top_blob, broadcast_type_C, constantN, constantK, transA, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else
    {
        const Mat& A = bottom_blobs[0];
        const Mat& B = bottom_blobs[1];
        ret = gemm_mips(A, B, C, top_blob, broadcast_type_C, transA, transB, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    if (ret != 0)
        return ret;

    // multiply top_blob with alpha
    if (alpha != 1.f)
    {
        const int size = top_blob.total() * out_elempack;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < size; i++)
        {
            top_blob[i] *= alpha;
        }
    }

    return 0;
}

#if NCNN_INT8
int Gemm_mips::create_pipeline_int8(const Option& opt)
{
#if __mips_msa
    support_packing = true;
#else
    support_packing = false;
#endif
    support_bf16_storage = false;

    if (constantA)
    {
        const int M = constantM;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk_int8(M, 0, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_M = (M + TILE_M - 1) / TILE_M;
        const int nn_K = (K + TILE_K - 1) / TILE_K;

        AT_data.create(TILE_K * TILE_M, nn_K, nn_M, 1u, (Allocator*)0);
        if (AT_data.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min(M - i, TILE_M);
            const int max_kk = std::min(K - k, TILE_K);

            Mat AT_tile = AT_data.channel(ppi).row_range(ppk, 1);

            if (transA)
                transpose_pack_A_tile_int8(A_data, AT_tile, i, max_ii, k, max_kk);
            else
                pack_A_tile_int8(A_data, AT_tile, i, max_ii, k, max_kk);
        }

        if (opt.lightmode)
            A_data.release();
    }

    if (constantB)
    {
        const int N = constantN;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk_int8(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_N = (N + TILE_N - 1) / TILE_N;
        const int nn_K = (K + TILE_K - 1) / TILE_K;

        BT_data.create(TILE_K * TILE_N, nn_K, nn_N, 1u, (Allocator*)0);
        if (BT_data.empty())
            return -100;

        const int nn_NK = nn_N * nn_K;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppjk = 0; ppjk < nn_NK; ppjk++)
        {
            const int ppj = ppjk / nn_K;
            const int ppk = ppjk % nn_K;

            const int j = ppj * TILE_N;
            const int k = ppk * TILE_K;

            const int max_jj = std::min(N - j, TILE_N);
            const int max_kk = std::min(K - k, TILE_K);

            Mat BT_tile = BT_data.channel(ppj).row_range(ppk, 1);

            if (transB)
                pack_B_tile_int8(B_data, BT_tile, j, max_jj, k, max_kk);
            else
                transpose_pack_B_tile_int8(B_data, BT_tile, j, max_jj, k, max_kk);
        }

        if (opt.lightmode)
            B_data.release();
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        CT_data = C_data;

        if (opt.lightmode)
            C_data.release();
    }

    if (constantA || constantB || constantC)
    {
        nT = opt.num_threads;
    }

    return 0;
}

int Gemm_mips::forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    int M;
    int N;
    if (constantA && constantB)
    {
        M = constantM;
        N = constantN;
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        M = constantM;
        N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
        N = constantN;
    }
    else
    {
        const Mat& A = bottom_blobs[0];
        const Mat& B = bottom_blobs[1];
        M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
        N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;
    }

    Mat C;
    int broadcast_type_C = 0;
    if (constantC)
    {
        C = CT_data;
        broadcast_type_C = constant_broadcast_type_C;
    }
    else
    {
        if (constantA && constantB)
            C = bottom_blobs.size() == 1 ? bottom_blobs[0] : Mat();
        else if (constantA || constantB)
            C = bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
        else
            C = bottom_blobs.size() == 3 ? bottom_blobs[2] : Mat();

        if (!C.empty())
            broadcast_type_C = resolve_broadcast_type_C(C, M, N);
    }

    int out_elempack = 1;
#if __mips_msa
    if (opt.use_packing_layout)
    {
        int outh = output_transpose ? N : M;
        out_elempack = outh % 4 == 0 ? 4 : 1;
    }
#endif // __mips_msa

    if (output_elempack)
        out_elempack = output_elempack;
    size_t out_elemsize = 4u * out_elempack;

    Mat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(M, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(N, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    if (top_blob.empty())
        return -100;

    int _nT = nT ? nT : opt.num_threads;
    if (nT != 0 && opt.num_threads != nT)
    {
        NCNN_LOGE("opt.num_threads %d changed, gemm will use load-time value %d", opt.num_threads, nT);
    }

    int ret = 0;
    if (constantA && constantB)
    {
        ret = gemm_AT_BT_mips_int8(AT_data, A_data_int8_scales, BT_data, B_data_int8_scale, C, top_blob, broadcast_type_C, constantM, constantN, constantK, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        ret = gemm_AT_mips_int8(AT_data, A_data_int8_scales, B, C, top_blob, broadcast_type_C, constantM, constantK, transB, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        ret = gemm_BT_mips_int8(A, BT_data, B_data_int8_scale, C, top_blob, broadcast_type_C, constantN, constantK, transA, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else
    {
        const Mat& A = bottom_blobs[0];
        const Mat& B = bottom_blobs[1];
        ret = gemm_mips_int8(A, B, C, top_blob, broadcast_type_C, transA, transB, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }

    return ret;
}

#endif

namespace Gemm_mips_utility {
#if NCNN_INT8
void pack_A_tile_int8(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk)
{
    ncnn::pack_A_tile_int8(A, AT, i, max_ii, k, max_kk);
}

void gemm_transB_packed_tile_int8(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, int i, int max_ii, int j, int max_jj, int k, int max_kk)
{
    ncnn::gemm_transB_packed_tile_int8(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
}
#endif
} // namespace Gemm_mips_utility

#if NCNN_BF16
int Gemm_mips::create_pipeline_bf16s(const Option& opt)
{
    if (constantA)
    {
        const int M = constantM;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk_bf16(M, 0, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_M = (M + TILE_M - 1) / TILE_M;
        const int nn_K = (K + TILE_K - 1) / TILE_K;

        // cast A_data fp32 to bf16
        Mat A_data_bf16;
        cast_float32_to_bfloat16(A_data, A_data_bf16, opt);

        AT_data.create(TILE_K * TILE_M, nn_K, nn_M, 2u, (Allocator*)0);
        if (AT_data.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_kk = std::min((K - k), TILE_K);

            Mat AT_tile = AT_data.channel(i / TILE_M).row_range(k / TILE_K, 1);

            if (transA)
            {
                transpose_pack_A_tile_bf16(A_data_bf16, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile_bf16(A_data_bf16, AT_tile, i, max_ii, k, max_kk);
            }
        }
    }

    if (constantB)
    {
        const int N = constantN;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk_bf16(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_N = (N + TILE_N - 1) / TILE_N;
        const int nn_K = (K + TILE_K - 1) / TILE_K;

        // cast B_data fp32 to bf16
        Mat B_data_bf16;
        cast_float32_to_bfloat16(B_data, B_data_bf16, opt);

        BT_data.create(TILE_K * TILE_N, nn_K, nn_N, 2u, (Allocator*)0);
        if (BT_data.empty())
            return -100;

        const int nn_NK = nn_N * nn_K;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppjk = 0; ppjk < nn_NK; ppjk++)
        {
            const int ppj = ppjk / nn_K;
            const int ppk = ppjk % nn_K;

            const int j = ppj * TILE_N;
            const int k = ppk * TILE_K;

            const int max_jj = std::min((N - j), TILE_N);
            const int max_kk = std::min((K - k), TILE_K);

            Mat BT_tile = BT_data.channel(j / TILE_N).row_range(k / TILE_K, 1);

            if (transB)
            {
                pack_B_tile_bf16(B_data_bf16, BT_tile, j, max_jj, k, max_kk);
            }
            else
            {
                transpose_pack_B_tile_bf16(B_data_bf16, BT_tile, j, max_jj, k, max_kk);
            }
        }
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        CT_data = C_data;

#if __mips_msa
        if (constant_broadcast_type_C == 3 && opt.use_packing_layout)
        {
            int C_elempack = constantM % 8 == 0 ? 8 : constantM % 4 == 0 ? 4 : 1;
            convert_packing(C_data, CT_data, C_elempack, opt);
            if (CT_data.empty())
                return -100;
        }
#endif // __mips_msa
    }

    if (constantA || constantB || constantC)
    {
        nT = opt.num_threads;
    }

    return 0;
}

static int gemm_AT_BT_mips_bf16s(const Mat& AT, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int N, int K, int output_transpose, float alpha, float beta, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, int output_elemtype, const Option& opt)
{
    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    const int nn_MN = nn_M * nn_N;
    #pragma omp parallel for num_threads(nT)
    for (int ppij = 0; ppij < nn_MN; ppij++)
    {
        const int ppi = ppij / nn_N;
        const int ppj = ppij % nn_N;

        const int i = ppi * TILE_M;
        const int j = ppj * TILE_N;

        const int max_ii = std::min((M - i), TILE_M);
        const int max_jj = std::min((N - j), TILE_N);

        Mat topT_tile = topT.channel(get_omp_thread_num());
        Mat CT_tile;
        if (broadcast_type_C == 3)
        {
            CT_tile = CT.channel(get_omp_thread_num());
            pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
        }

        const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min((K - k), TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
        }

        unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, output_elemtype);
    }

    return 0;
}

static int gemm_AT_mips_bf16s(const Mat& AT, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int K, int transB, int output_transpose, float alpha, float beta, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, int output_elemtype, const Option& opt)
{
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, nn_K, nn_N, 2u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;
    #pragma omp parallel for num_threads(nT)
    for (int ppjk = 0; ppjk < nn_NK; ppjk++)
    {
        const int ppj = ppjk / nn_K;
        const int ppk = ppjk % nn_K;

        const int j = ppj * TILE_N;
        const int k = ppk * TILE_K;

        const int max_jj = std::min((N - j), TILE_N);
        const int max_kk = std::min((K - k), TILE_K);

        Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

        if (transB)
        {
            pack_B_tile_bf16(B, BT_tile, j, max_jj, k, max_kk);
        }
        else
        {
            transpose_pack_B_tile_bf16(B, BT_tile, j, max_jj, k, max_kk);
        }
    }

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    const int nn_MN = nn_M * nn_N;
    #pragma omp parallel for num_threads(nT)
    for (int ppij = 0; ppij < nn_MN; ppij++)
    {
        const int ppi = ppij / nn_N;
        const int ppj = ppij % nn_N;

        const int i = ppi * TILE_M;
        const int j = ppj * TILE_N;

        const int max_ii = std::min((M - i), TILE_M);
        const int max_jj = std::min((N - j), TILE_N);

        Mat topT_tile = topT.channel(get_omp_thread_num());
        Mat CT_tile;
        if (broadcast_type_C == 3)
        {
            CT_tile = CT.channel(get_omp_thread_num());
            pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
        }

        const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min((K - k), TILE_K);

            // AT is pre-packed bf16
            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
        }

        unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, output_elemtype);
    }

    return 0;
}

static int gemm_BT_mips_bf16s(const Mat& A, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K, int transA, int output_transpose, float alpha, float beta, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, int output_elemtype, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, nn_K, nn_M, 2u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(nT)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_kk = std::min((K - k), TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            if (transA)
            {
                transpose_pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
            }
        }

        const int nn_MN = nn_M * nn_N;
        #pragma omp parallel for num_threads(nT)
        for (int ppij = 0; ppij < nn_MN; ppij++)
        {
            const int ppi = ppij / nn_N;
            const int ppj = ppij % nn_N;

            const int i = ppi * TILE_M;
            const int j = ppj * TILE_N;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min((N - j), TILE_N);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
            {
                CT_tile = CT.channel(get_omp_thread_num());
                pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
            }

            const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
            }

            unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, output_elemtype);
        }
    }
    else
    {
        Mat ATX(TILE_K * TILE_M, nn_K, nT, 2u, opt.workspace_allocator);
        if (ATX.empty())
            return -100;

        #pragma omp parallel for num_threads(nT)
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            const int i = ppi * TILE_M;

            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
                CT_tile = CT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
                }

                const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);

                    // BT is pre-packed bf16
                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                        {
                            transpose_pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                        else
                        {
                            pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                    }

                    gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
                }

                unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, output_elemtype);
            }
        }
    }

    return 0;
}

static int gemm_mips_bf16s(const Mat& A, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int transA, int transB, int output_transpose, float alpha, float beta, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, int output_elemtype, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, nn_K, nn_N, 2u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;
    #pragma omp parallel for num_threads(nT)
    for (int ppjk = 0; ppjk < nn_NK; ppjk++)
    {
        const int ppj = ppjk / nn_K;
        const int ppk = ppjk % nn_K;

        const int j = ppj * TILE_N;
        const int k = ppk * TILE_K;

        const int max_jj = std::min((N - j), TILE_N);
        const int max_kk = std::min((K - k), TILE_K);

        Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

        if (transB)
        {
            pack_B_tile_bf16(B, BT_tile, j, max_jj, k, max_kk);
        }
        else
        {
            transpose_pack_B_tile_bf16(B, BT_tile, j, max_jj, k, max_kk);
        }
    }

    Mat topT(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, nn_K, nn_M, 2u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(nT)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_kk = std::min((K - k), TILE_K);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            if (transA)
            {
                transpose_pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
            }
        }

        const int nn_MN = nn_M * nn_N;
        #pragma omp parallel for num_threads(nT)
        for (int ppij = 0; ppij < nn_MN; ppij++)
        {
            const int ppi = ppij / nn_N;
            const int ppj = ppij % nn_N;

            const int i = ppi * TILE_M;
            const int j = ppj * TILE_N;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min((N - j), TILE_N);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
            {
                CT_tile = CT.channel(get_omp_thread_num());
                pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
            }

            const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);
                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
            }

            unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, output_elemtype);
        }
    }
    else
    {
        Mat ATX(TILE_K * TILE_M, nn_K, nT, 2u, opt.workspace_allocator);
        if (ATX.empty())
            return -100;

        #pragma omp parallel for num_threads(nT)
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            const int i = ppi * TILE_M;

            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);

            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat CT_tile;
            if (broadcast_type_C == 3)
                CT_tile = CT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);
                }

                const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);
                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                        {
                            transpose_pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                        else
                        {
                            pack_A_tile_bf16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                    }

                    gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
                }

                unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, output_elemtype);
            }
        }
    }

    return 0;
}

int Gemm_mips::forward_bf16s(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& A_input = constantA ? A_data : bottom_blobs[0];
    const Mat& B_input = constantB ? B_data : constantA ? bottom_blobs[0] : bottom_blobs[1];

    int M;
    int N;
    if (constantA && constantB)
    {
        M = constantM;
        N = constantN;
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        M = constantM;
        N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
        N = constantN;
    }
    else
    {
        M = transA ? A_input.w : (A_input.dims == 3 ? A_input.c : A_input.h) * A_input.elempack;
        N = transB ? (B_input.dims == 3 ? B_input.c : B_input.h) * B_input.elempack : B_input.w;
    }

    Mat C;
    int broadcast_type_C = 0;
    if (constantC)
    {
        C = !CT_data.empty() ? CT_data : C_data;
        broadcast_type_C = constant_broadcast_type_C;
    }
    else
    {
        if (constantA && constantB)
            C = bottom_blobs.size() == 1 ? bottom_blobs[0] : Mat();
        else if (constantA || constantB)
            C = bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
        else
            C = bottom_blobs.size() == 3 ? bottom_blobs[2] : Mat();

        if (!C.empty())
        {
            broadcast_type_C = resolve_broadcast_type_C(C, M, N);

            if (C.elembits() == 16)
            {
                Option opt_cast = opt;
                opt_cast.blob_allocator = opt.workspace_allocator;

                Mat C_fp32;
                cast_bfloat16_to_float32(C, C_fp32, opt_cast);
                if (C_fp32.empty())
                    return -100;
                C = C_fp32;
            }
        }
    }

    int out_elempack = 1;
#if __mips_msa
    if (opt.use_packing_layout)
    {
        const int outh = output_transpose ? N : M;
        if (output_elemtype == 1)
            out_elempack = outh % 4 == 0 ? 4 : 1;
        else
            out_elempack = outh % 8 == 0 ? 8 : outh % 4 == 0 ? 4 : 1;
    }
#endif
    if (output_elempack)
        out_elempack = output_elempack;

    size_t out_elemsize = (output_elemtype == 1 ? 4u : 2u) * out_elempack;

    Mat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(M, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(N, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    if (top_blob.empty())
        return -100;

    const int _nT = nT ? nT : opt.num_threads;
    if (nT != 0 && opt.num_threads != nT)
    {
        NCNN_LOGE("opt.num_threads %d changed, gemm will use load-time value %d", opt.num_threads, nT);
    }

    int ret = 0;
    if (constantA && constantB)
    {
        ret = gemm_AT_BT_mips_bf16s(AT_data, BT_data, C, top_blob, broadcast_type_C, constantM, constantN, constantK, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, output_elemtype, opt);
    }
    else if (constantA)
    {
        ret = gemm_AT_mips_bf16s(AT_data, B_input, C, top_blob, broadcast_type_C, constantM, constantK, transB, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, output_elemtype, opt);
    }
    else if (constantB)
    {
        ret = gemm_BT_mips_bf16s(A_input, BT_data, C, top_blob, broadcast_type_C, constantN, constantK, transA, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, output_elemtype, opt);
    }
    else
    {
        ret = gemm_mips_bf16s(A_input, B_input, C, top_blob, broadcast_type_C, transA, transB, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, output_elemtype, opt);
    }
    if (ret != 0)
        return ret;

    return 0;
}
#endif

#if NCNN_WEIGHT_QUANT
#if NCNN_BF16
#include "gemm_wq_int8_bf16s.h"
#endif
#include "gemm_wq_int8.h"

struct gemm_mips_wq_int8_omp_args
{
    int TILE_M;
    int TILE_N;
    int TILE_K;
    int block_size;
    int broadcast_type_C;
    int transA;
    int output_transpose;
    float alpha;
    float beta;
    int output_elemtype;
};

static int gemm_BT_mips_wq_int8(const Mat& A, const Mat& BT, const Mat& BT_descales, const Mat& input_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K, int block_size, int transA, int output_transpose, float alpha, float beta, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, int output_elemtype, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int block_count = (K + block_size - 1) / block_size;
    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_wq_int8(M, N, K, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int TILE_M0 = TILE_M;
    const int TILE_N0 = TILE_N;
    const int c_elempack = C.elempack;
    const int out_elempack = top_blob.elempack;
    const int m_elempack = std::max(transA ? 1 : A.elempack, std::max(broadcast_type_C == 3 ? c_elempack : 1, output_transpose ? 1 : out_elempack));
    const int n_elempack = output_transpose ? out_elempack : 1;
    while (TILE_M % m_elempack != 0)
        TILE_M += TILE_M0;
    while (TILE_N % n_elempack != 0)
        TILE_N += TILE_N0;

    const int mr = std::min(M, TILE_M);
    const int nr = std::min(N, TILE_N);
    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat topT(mr * nr, 1, nT, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    const struct gemm_mips_wq_int8_omp_args args = {TILE_M, TILE_N, TILE_K, block_size, broadcast_type_C, transA, output_transpose, alpha, beta, output_elemtype};

    if (nT > nn_M)
    {
        Mat AT(mr, K, nn_M, 1u, opt.workspace_allocator);
        Mat AT_descales(mr, block_count, nn_M, 4u, opt.workspace_allocator);
        if (AT.empty() || AT_descales.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(nT)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            // shadowed variable for less openmp task args
            const int TILE_M = args.TILE_M;
            const int TILE_K = args.TILE_K;
            const int block_size = args.block_size;
            const int transA = args.transA;

            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;
            const int max_ii = std::min(M - i, TILE_M);
            const int max_kk = std::min(K - k, TILE_K);
            const int local_block_count = (max_kk + block_size - 1) / block_size;

            Mat AT_channel = AT.channel(ppi);
            Mat AT_descales_channel = AT_descales.channel(ppi);
            Mat AT_tile(max_kk, max_ii, AT_channel.row<signed char>(k), (size_t)1u);
            Mat AT_descales_tile(local_block_count, max_ii, AT_descales_channel.row<float>(k / block_size), (size_t)4u);

            if (transA)
                transpose_quantize_A_tile_wq_int8(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
            else
                quantize_A_tile_wq_int8(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
        }

        const int nn_MN = nn_M * nn_N;
        #pragma omp parallel for num_threads(nT)
        for (int ppij = 0; ppij < nn_MN; ppij++)
        {
            // shadowed variable for less openmp task args
            const int TILE_M = args.TILE_M;
            const int TILE_N = args.TILE_N;
            const int TILE_K = args.TILE_K;
            const int block_size = args.block_size;
            const int broadcast_type_C = args.broadcast_type_C;
            const int output_transpose = args.output_transpose;
            const float alpha = args.alpha;
            const float beta = args.beta;
            const int output_elemtype = args.output_elemtype;

            const int ppi = ppij / nn_N;
            const int ppj = ppij % nn_N;

            const int i = ppi * TILE_M;
            const int j = ppj * TILE_N;
            const int max_ii = std::min(M - i, TILE_M);
            const int max_jj = std::min(N - j, TILE_N);

            Mat BT_tile = BT.row_range(j, max_jj);
            Mat BT_descales_tile = BT_descales.row_range(j, max_jj);
            Mat topT_tile = topT.channel(get_omp_thread_num());
            Mat AT_channel = AT.channel(ppi);
            Mat AT_descales_channel = AT_descales.channel(ppi);

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min(K - k, TILE_K);
                const int local_block_count = (max_kk + block_size - 1) / block_size;

                Mat AT_tile(max_kk, max_ii, AT_channel.row<signed char>(k), (size_t)1u);
                Mat AT_descales_tile(local_block_count, max_ii, AT_descales_channel.row<float>(k / block_size), (size_t)4u);

                gemm_transB_packed_tile_wq_int8(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, k, max_kk, K, block_size);
            }

            unpack_output_tile_wq_int8(topT_tile, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_elemtype, output_transpose);
        }
    }
    else
    {
        Mat ATX(mr, K, nT, 1u, opt.workspace_allocator);
        Mat ATX_descales(mr, block_count, nT, 4u, opt.workspace_allocator);
        if (ATX.empty() || ATX_descales.empty())
            return -100;

        #pragma omp parallel for num_threads(nT)
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            // shadowed variable for less openmp task args
            const int TILE_M = args.TILE_M;
            const int TILE_N = args.TILE_N;
            const int TILE_K = args.TILE_K;
            const int block_size = args.block_size;
            const int broadcast_type_C = args.broadcast_type_C;
            const int transA = args.transA;
            const int output_transpose = args.output_transpose;
            const float alpha = args.alpha;
            const float beta = args.beta;
            const int output_elemtype = args.output_elemtype;

            const int i = ppi * TILE_M;
            const int max_ii = std::min(M - i, TILE_M);

            Mat ATX_tile = ATX.channel(get_omp_thread_num());
            Mat ATX_descales_tile = ATX_descales.channel(get_omp_thread_num());
            Mat topT_tile = topT.channel(get_omp_thread_num());

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min(K - k, TILE_K);
                const int local_block_count = (max_kk + block_size - 1) / block_size;

                Mat AT_tile(max_kk, max_ii, ATX_tile.row<signed char>(k), (size_t)1u);
                Mat AT_descales_tile(local_block_count, max_ii, ATX_descales_tile.row<float>(k / block_size), (size_t)4u);

                if (transA)
                    transpose_quantize_A_tile_wq_int8(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
                else
                    quantize_A_tile_wq_int8(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
            }

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min(N - j, TILE_N);

                Mat BT_tile = BT.row_range(j, max_jj);
                Mat BT_descales_tile = BT_descales.row_range(j, max_jj);

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min(K - k, TILE_K);
                    const int local_block_count = (max_kk + block_size - 1) / block_size;

                    Mat AT_tile(max_kk, max_ii, ATX_tile.row<signed char>(k), (size_t)1u);
                    Mat AT_descales_tile(local_block_count, max_ii, ATX_descales_tile.row<float>(k / block_size), (size_t)4u);

                    gemm_transB_packed_tile_wq_int8(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, k, max_kk, K, block_size);
                }

                unpack_output_tile_wq_int8(topT_tile, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_elemtype, output_transpose);
            }
        }
    }

    return 0;
}

static int rotate_A_convrot(const Mat& A, Mat& A_rotated, int M, int K, int transA, int group, const Option& opt)
{
    A_rotated.create(K, M, 4u, opt.workspace_allocator);
    if (A_rotated.empty())
        return -100;

    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
    const float* ptrA = A;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int i = 0; i < M; i++)
    {
        float* ptr = A_rotated.row(i);
        if (transA)
        {
            for (int k = 0; k < K; k++)
                ptr[k] = ptrA[k * A_hstep + i];
        }
        else
        {
            memcpy(ptr, ptrA + i * A_hstep, K * sizeof(float));
        }

#if __mips_msa
        const v4f32 _half = __msa_fill_w_f32(0.5f);

        for (int k = 0; k < K; k += 4)
        {
            v4f32 _a = (v4f32)__msa_ld_w(ptr + k, 0);
            v4f32 _sum = __msa_fadd_w(_a, (v4f32)__msa_shf_w((v4i32)_a, _MSA_SHUFFLE(2, 3, 0, 1)));
            _sum = __msa_fmul_w(__msa_fadd_w(_sum, (v4f32)__msa_shf_w((v4i32)_sum, _MSA_SHUFFLE(1, 0, 3, 2))), _half);
            _sum = __msa_fsub_w(_sum, (v4f32)__msa_shf_w((v4i32)_a, _MSA_SHUFFLE(0, 1, 2, 3)));
            __msa_st_w((v4i32)_sum, ptr + k, 0);
        }

        for (int stride = 4; stride < group; stride *= 4)
        {
            for (int k = 0; k < K; k += stride * 4)
            {
                for (int kk = 0; kk < stride; kk += 4)
                {
                    float* p = ptr + k + kk;
                    v4f32 _a = (v4f32)__msa_ld_w(p, 0);
                    v4f32 _b = (v4f32)__msa_ld_w(p + stride, 0);
                    v4f32 _c = (v4f32)__msa_ld_w(p + stride * 2, 0);
                    v4f32 _d = (v4f32)__msa_ld_w(p + stride * 3, 0);
                    v4f32 _sum = __msa_fmul_w(__msa_fadd_w(__msa_fadd_w(_a, _b), __msa_fadd_w(_c, _d)), _half);
                    __msa_st_w((v4i32)__msa_fsub_w(_sum, _d), p, 0);
                    __msa_st_w((v4i32)__msa_fsub_w(_sum, _c), p + stride, 0);
                    __msa_st_w((v4i32)__msa_fsub_w(_sum, _b), p + stride * 2, 0);
                    __msa_st_w((v4i32)__msa_fsub_w(_sum, _a), p + stride * 3, 0);
                }
            }
        }
#else
        for (int k = 0; k < K; k += group)
        {
            float* pg = ptr + k;
            for (int stride = 1; stride < group; stride *= 4)
            {
                for (int i = 0; i < group; i += stride * 4)
                {
                    for (int j = 0; j < stride; j++)
                    {
                        float* v = pg + i + j;
                        const float a = v[0];
                        const float b = v[stride];
                        const float c = v[stride * 2];
                        const float d = v[stride * 3];
                        const float sum = (a + b + c + d) * 0.5f;
                        v[0] = sum - d;
                        v[stride] = sum - c;
                        v[stride * 2] = sum - b;
                        v[stride * 3] = sum - a;
                    }
                }
            }
        }
#endif // __mips_msa
    }

    return 0;
}

#include "gemm_int4s.h"
#include "gemm_int6s.h"
#include "gemm_int8s.h"

int Gemm_mips::create_pipeline_int4s(const Option& opt)
{
    const int N = constantN;
    const int K = constantK;

    int TILE_N = N;
    if (constant_TILE_N > 0)
    {
        int TILE_M, TILE_K;
        get_optimal_tile_mnk(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);
        TILE_N = std::min(TILE_N, N);
    }

#if __mips_msa
    int panel_width = 8;
#else
    int panel_width = 4;
#endif
    if (panel_width > 8 && TILE_N < panel_width)
        panel_width = 8;
    if (panel_width > 4 && TILE_N < panel_width)
        panel_width = 4;
    if (panel_width > 2 && TILE_N < panel_width)
        panel_width = 2;
    if (TILE_N < panel_width)
        panel_width = 1;

    Mat BT;
    if (panel_width == 1)
        BT = B_data;
    else
        BT.create(B_data.w, N, (size_t)1u);
    Mat BT_descales(B_data_quantize_scales.w, N);
    if (BT.empty() || BT_descales.empty())
        return -100;

    // Use one packed B block per job when the N tile boundaries allow it.
    if (TILE_N == N || TILE_N % panel_width == 0)
        TILE_N = panel_width;

    const int nn_N = (N - 1) / TILE_N + 1;
    const int nn_j = (TILE_N - 1) / panel_width + 1;

    #pragma omp parallel for collapse(2) num_threads(opt.num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        for (int ppjj = 0; ppjj < nn_j; ppjj++)
        {
            const int j = ppj * TILE_N;
            const int jj = ppjj * panel_width;
            const int max_jj = std::min(std::min(N - j, TILE_N) - jj, panel_width);
            if (max_jj > 0)
                pack_B_tile_int4s(B_data, B_data_quantize_scales, BT, BT_descales, j + jj, max_jj, K);
        }
    }

    BT_data_quantized = BT;
    BT_data_quantized_descales = BT_descales;
    BT_data_panel_width = panel_width;
    if (opt.lightmode)
    {
        B_data.release();
        B_data_quantize_scales.release();
    }

    return 0;
}

int Gemm_mips::create_pipeline_int6s(const Option& opt)
{
    const int N = constantN;
    const int K = constantK;

    int TILE_N = N;
    if (constant_TILE_N > 0)
    {
        int TILE_M, TILE_K;
        get_optimal_tile_mnk(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);
        TILE_N = std::min(TILE_N, N);
    }

#if __mips_msa
    int panel_width = 8;
#else
    int panel_width = 4;
#endif
    if (panel_width > 8 && TILE_N < panel_width)
        panel_width = 8;
    if (panel_width > 4 && TILE_N < panel_width)
        panel_width = 4;
    if (panel_width > 2 && TILE_N < panel_width)
        panel_width = 2;
    if (TILE_N < panel_width)
        panel_width = 1;

    Mat BT;
    if (panel_width == 1)
        BT = B_data;
    else
        BT.create(B_data.w, N, (size_t)1u);
    Mat BT_descales(B_data_quantize_scales.w, N);
    if (BT.empty() || BT_descales.empty())
        return -100;

    // Use one packed B block per job when the N tile boundaries allow it.
    if (TILE_N == N || TILE_N % panel_width == 0)
        TILE_N = panel_width;

    const int nn_N = (N - 1) / TILE_N + 1;
    const int nn_j = (TILE_N - 1) / panel_width + 1;

    #pragma omp parallel for collapse(2) num_threads(opt.num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        for (int ppjj = 0; ppjj < nn_j; ppjj++)
        {
            const int j = ppj * TILE_N;
            const int jj = ppjj * panel_width;
            const int max_jj = std::min(std::min(N - j, TILE_N) - jj, panel_width);
            if (max_jj > 0)
                pack_B_tile_int6s(B_data, B_data_quantize_scales, BT, BT_descales, j + jj, max_jj, K);
        }
    }

    BT_data_quantized = BT;
    BT_data_quantized_descales = BT_descales;
    BT_data_panel_width = panel_width;
    if (opt.lightmode)
    {
        B_data.release();
        B_data_quantize_scales.release();
    }

    return 0;
}

int Gemm_mips::create_pipeline_int8s(const Option& opt)
{
    const int N = constantN;
    const int K = constantK;

    int TILE_N = N;
    if (constant_TILE_N > 0)
    {
        int TILE_M, TILE_K;
        get_optimal_tile_mnk(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);
        TILE_N = std::min(TILE_N, N);
    }

#if __mips_msa
    int panel_width = 8;
#else
    int panel_width = 4;
#endif
    if (panel_width > 8 && TILE_N < panel_width)
        panel_width = 8;
    if (panel_width > 4 && TILE_N < panel_width)
        panel_width = 4;
    if (panel_width > 2 && TILE_N < panel_width)
        panel_width = 2;
    if (TILE_N < panel_width)
        panel_width = 1;

    Mat B_descales;
    if (get_weight_int8_descales(B_descales) != 0)
        return -100;

    Mat BT;
    if (panel_width == 1)
        BT = B_data;
    else
        BT.create(B_data.w, N, (size_t)1u);
    Mat BT_descales(B_descales.w, N);
    if (BT.empty() || BT_descales.empty())
        return -100;

    // Use one packed B block per job when the N tile boundaries allow it.
    if (TILE_N == N || TILE_N % panel_width == 0)
        TILE_N = panel_width;

    const int nn_N = (N - 1) / TILE_N + 1;
    const int nn_j = (TILE_N - 1) / panel_width + 1;

    #pragma omp parallel for collapse(2) num_threads(opt.num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        for (int ppjj = 0; ppjj < nn_j; ppjj++)
        {
            const int j = ppj * TILE_N;
            const int jj = ppjj * panel_width;
            const int max_jj = std::min(std::min(N - j, TILE_N) - jj, panel_width);
            if (max_jj > 0)
                pack_B_tile_int8s(B_data, B_descales, BT, BT_descales, j + jj, max_jj, K);
        }
    }

    BT_data_quantized = BT;
    BT_data_quantized_descales = BT_descales;
    BT_data_panel_width = panel_width;
    if (opt.lightmode)
    {
        B_data.release();
        B_data_descales.release();
    }

    return 0;
}

int Gemm_mips::forward_weight_quantized(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    if (!BT_data_panel_width)
        return Gemm::forward(bottom_blobs, top_blobs, opt);

    if (bottom_blobs.empty() || top_blobs.empty())
        return -1;

    const Mat& A0 = bottom_blobs[0];
    if (A0.empty() || A0.dims > 3 || (A0.dims == 3 && A0.h != 1) || A0.elempack != 1 || A0.elemsize != 4u)
        return -1;

    const int M = transA ? A0.w : A0.dims == 3 ? A0.c : A0.h;
    const int K = transA ? (A0.dims == 3 ? A0.c : A0.h) : A0.w;
    const int N = constantN;
    const int block_size = weight_block_quantize_block_size;
    const int panel_width = BT_data_panel_width;
    const Mat& weights = BT_data_quantized;
    const Mat& scales = BT_data_quantized_descales;
    if (M <= 0 || K != constantK || (!weight_block_quantize && constantM > 0 && M != constantM))
        return -1;

    Mat C;
    const int broadcast_type_C = get_weight_quantize_broadcast_type_C(bottom_blobs, C, M);
    if (!C.empty() && (broadcast_type_C < 0 || C.elemsize != 4u || C.elempack != 1))
        return -1;

    Mat A_rotated;
    if (weight_int8_rotation)
    {
        int ret = rotate_A_convrot(A0, A_rotated, M, K, transA, weight_int8_rotation, opt);
        if (ret != 0)
            return ret;
    }
    const Mat& A = A_rotated.empty() ? A0 : A_rotated;
    const int transA_wq = A_rotated.empty() ? transA : 0;

    const int outw = output_transpose ? M : N;
    const int outh = output_transpose ? N : M;
    Mat& top_blob = top_blobs[0];
    if (output_N1M)
        top_blob.create(outw, 1, outh, (size_t)4u, opt.blob_allocator);
    else
        top_blob.create(outw, outh, (size_t)4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const int nT = opt.num_threads;
    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    if (constant_TILE_N <= 0)
        TILE_N = std::max(panel_width, TILE_N / panel_width * panel_width);

    const int nn_M = (M - 1) / TILE_M + 1;
    if (constant_TILE_N <= 0 && nT > nn_M && (N - 1) / TILE_N + 1 < nT)
    {
        const int tile_n = (N - 1) / nT + 1;
        TILE_N = std::min(TILE_N, (tile_n + panel_width - 1) / panel_width * panel_width);
    }
    const int nr = std::min(N, TILE_N);
    const int nn_N = (N - 1) / TILE_N + 1;
    const int nn_K = (K - 1) / TILE_K + 1;
    const int num_threads = std::min(nT, nn_N);
    const int mr = std::min(M, TILE_M);
    const int kr = std::min(K, TILE_K);

    Mat AT(mr * kr, nn_K, nn_M, 4u, opt.workspace_allocator);
    Mat BT(nr * kr, 1, num_threads, 4u, opt.workspace_allocator);
    if (AT.empty() || BT.empty())
        return -100;

    Mat topT(nr * mr, nn_M, num_threads, 4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    Mat CT;
    if (broadcast_type_C == 3)
    {
        CT.create(nr * mr, 1, num_threads, 4u, opt.workspace_allocator);
        if (CT.empty())
            return -100;
    }

    const int nn_MK = nn_M * nn_K;
    #pragma omp parallel for num_threads(nT)
    for (int ppik = 0; ppik < nn_MK; ppik++)
    {
        const int ppi = ppik / nn_K;
        const int ppk = ppik % nn_K;
        const int i = ppi * TILE_M;
        const int k = ppk * TILE_K;
        const int max_ii = std::min(M - i, TILE_M);
        const int max_kk = std::min(K - k, TILE_K);

        Mat AT_tile = AT.channel(ppi).row_range(ppk, 1);
        if (transA_wq)
            transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
        else
            pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
    }

    #pragma omp parallel for num_threads(num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        const int j = ppj * TILE_N;
        const int max_jj = std::min(N - j, TILE_N);
        const int tid = get_omp_thread_num();
        Mat BT_tile = BT.channel(tid);
        Mat topT_tiles = topT.channel(tid);
        Mat CT_tile;
        if (broadcast_type_C == 3)
            CT_tile = CT.channel(tid);

        for (int ppk = 0; ppk < nn_K; ppk++)
        {
            const int k = ppk * TILE_K;
            const int max_kk = std::min(K - k, TILE_K);
            const bool k_end = ppk + 1 == nn_K;

            if (weight_block_quantize_bits == 4)
                dequantize_B_tile_int4s(weights, scales, BT_tile, j, max_jj, k, max_kk, block_size);
            else if (weight_block_quantize_bits == 6)
                dequantize_B_tile_int6s(weights, scales, BT_tile, j, max_jj, k, max_kk, block_size);
            else
                dequantize_B_tile_int8s(weights, scales, BT_tile, j, max_jj, k, max_kk, block_size);

            for (int ppi = 0; ppi < nn_M; ppi++)
            {
                const int i = ppi * TILE_M;
                const int max_ii = std::min(M - i, TILE_M);
                Mat AT_tile = AT.channel(ppi).row_range(ppk, 1);
                Mat topT_tile = topT_tiles.row_range(ppi, 1);
                gemm_transB_packed_tile(AT_tile, BT_tile, topT_tile, max_ii, max_jj, k, max_kk);
                if (k_end)
                {
                    if (broadcast_type_C == 3)
                        pack_A_tile(C, CT_tile, i, max_ii, j, max_jj);

                    const Mat& C_tile = broadcast_type_C == 3 ? CT_tile : C;
                    unpack_output_tile(topT_tile, C_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose, 1);
                }
            }
        }
    }

    if (output_elempack > 1)
    {
        Mat top_blob_packed;
        convert_packing(top_blob, top_blob_packed, output_elempack, opt);
        if (top_blob_packed.empty())
            return -100;
        top_blob = top_blob_packed;
    }

    return 0;
}

int Gemm_mips::create_pipeline_int8sa(const Option& opt)
{
    const int N = constantN;
    const int K = constantK;
    const int block_size = weight_block_quantize_block_size;
    const int block_count = (K + block_size - 1) / block_size;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_wq_int8(0, N, K, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

    BT_data_wq_int8.create(K, N, (size_t)1u, (Allocator*)0);
    if (BT_data_wq_int8.empty())
        return -100;

    BT_data_wq_int8_descales.create(block_count, N, (size_t)4u, (Allocator*)0);
    if (BT_data_wq_int8_descales.empty())
        return -100;

    Mat B_scales = B_data_quantize_scales;
    if (!weight_block_quantize && get_weight_int8_descales(B_scales) != 0)
        return -100;

    const int nn_N = (N + TILE_N - 1) / TILE_N;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        const int j = ppj * TILE_N;
        const int max_jj = std::min(N - j, TILE_N);

        Mat BT_tile = BT_data_wq_int8.row_range(j, max_jj);
        Mat BT_descales_tile = BT_data_wq_int8_descales.row_range(j, max_jj);

        pack_B_tile_wq_int8(B_data, B_scales, BT_tile, BT_descales_tile, j, max_jj, K, block_size);
        if (weight_block_quantize)
        {
            float* ptr = BT_descales_tile;
            const size_t count = BT_descales_tile.total();
            for (size_t g = 0; g < count; g++)
                ptr[g] = 1.f / ptr[g];
        }
    }

    if (opt.lightmode)
    {
        B_data.release();
        B_data_quantize_scales.release();
        B_data_descales.release();
    }

    return 0;
}

int Gemm_mips::forward_int8sa(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    if (bottom_blobs.empty() || top_blobs.empty())
        return -1;

    const Mat& A = bottom_blobs[0];
    const bool use_bf16_storage = support_bf16_storage && opt.use_bf16_storage;

    const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;
    const int block_size = weight_block_quantize_block_size;

    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int N = constantN;
    // Legacy block-quantized models may carry a traced constantM, so only the 900-902 modes require it.
    if (A.empty() || K != constantK || M <= 0 || (!weight_block_quantize && constantM > 0 && M != constantM))
        return -1;

    Mat C;
    int broadcast_type_C = 0;
    if (constantC)
    {
        C = C_data;
        broadcast_type_C = constant_broadcast_type_C;
    }
    else
    {
        if (bottom_blobs.size() == 2)
            C = bottom_blobs[1];

        if (!C.empty())
            broadcast_type_C = resolve_broadcast_type_C(C, M, N);
    }

    Mat C_fp32;
    if (!constantC && !C.empty() && C.elembits() == 16)
    {
        Option opt_cast = opt;
        opt_cast.blob_allocator = opt.workspace_allocator;

#if __mips_msa
        if (C.elempack == 8)
        {
            Mat C_packed;
            convert_packing(C, C_packed, 4, opt_cast);
            if (C_packed.empty())
                return -100;

            C = C_packed;
        }
#endif // __mips_msa

        cast_bfloat16_to_float32(C, C_fp32, opt_cast);
        if (C_fp32.empty())
            return -100;

        C = C_fp32;
    }

    const int output_elemtype = this->output_elemtype == 1 || !use_bf16_storage ? 1 : 3;

    int out_elempack = 1;
#if __mips_msa
    if (opt.use_packing_layout && support_packing)
    {
        const int outh = output_transpose ? N : M;
        if (output_elemtype == 1)
            out_elempack = outh % 4 == 0 ? 4 : 1;
        else
            out_elempack = outh % 8 == 0 ? 8 : outh % 4 == 0 ? 4 : 1;
    }
#endif // __mips_msa
    if (output_elempack)
        out_elempack = output_elempack;
    if ((output_transpose ? N : M) % out_elempack != 0)
        return -1;

    const size_t out_elemsize = (output_elemtype == 1 ? 4u : 2u) * out_elempack;

    Mat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(M, N / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
        else
            top_blob.create(N, M / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    }
    if (top_blob.empty())
        return -100;

    Mat A_rotated;
    if (weight_int8_rotation)
    {
        if (A.elempack != 1 || A.elemsize != 4u || A.dims > 3 || (A.dims == 3 && A.h != 1))
            return -1;

        int ret = rotate_A_convrot(A, A_rotated, M, K, transA, weight_int8_rotation, opt);
        if (ret != 0)
            return ret;
    }

    return gemm_BT_mips_wq_int8(A_rotated.empty() ? A : A_rotated, BT_data_wq_int8, BT_data_wq_int8_descales, B_data_input_scales, C, top_blob, broadcast_type_C, N, K, block_size,
                                weight_int8_rotation ? 0 : transA, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, opt.num_threads, output_elemtype, opt);
}
#endif // NCNN_WEIGHT_QUANT

} // namespace ncnn
