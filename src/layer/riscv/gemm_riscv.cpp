// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

#include "cpu.h"

namespace ncnn {

#if NCNN_BF16
#include "gemm_bf16s_fp16s.h"
#include "gemm_bf16s.h"
#endif

Gemm_riscv::Gemm_riscv()
{
#if __riscv_vector
    support_packing = true;
#endif // __riscv_vector
#if NCNN_ZFH
#if __riscv_vector
    support_fp16_storage = cpu_support_riscv_zvfh();
#else
    support_fp16_storage = cpu_support_riscv_zfh();
#endif
#endif
#if NCNN_BF16
    support_bf16_storage = true;
#endif
    one_blob_only = false;
    support_inplace = false;

    nT = 0;
}

static void pack_A_tile(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#endif

    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;

    // NCNN_LOGE("pack_A_tile %d", elempack);

    float* pp = AT;

    int ii = 0;
#if __riscv_vector
    const int elempack = A.elempack;

    for (; ii + (packn - 1) < max_ii; ii += packn)
    {
        if (elempack == packn)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k * packn;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                pp += packn;
                p0 += packn;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0, A_hstep * sizeof(float), vl), vl);
                pp += packn;
                p0++;
            }
        }
    }
#endif // __riscv_vector
    for (; ii + 1 < max_ii; ii += 2)
    {
        // if (elempack == 1)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k;
            const float* p1 = (const float*)A + (i + ii + 1) * A_hstep + k;

            int kk = 0;
#if __riscv_vector
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(p0, vl);
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(p1, vl);
                __riscv_vsseg2e32_v_f32m1x2(pp, __riscv_vcreate_v_f32m1x2(v0, v1), vl);
                pp += packn * 2;
                p0 += packn;
                p1 += packn;
            }
#endif // __riscv_vector
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp += 2;
                p0++;
                p1++;
            }
        }
    }
    for (; ii < max_ii; ii += 1)
    {
        // if (elempack == 1)
        {
            const float* p0 = (const float*)A + (i + ii) * A_hstep + k;

            int kk = 0;
#if __riscv_vector
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                pp += packn;
                p0 += packn;
            }
#endif // __riscv_vector
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp += 1;
                p0++;
            }
        }
    }
}

static void transpose_pack_A_tile(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
#endif

    const int elempack = A.elempack;
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;

    // NCNN_LOGE("transpose_pack_A_tile %d", elempack);

    float* pp = AT;

    int ii = 0;
#if __riscv_vector
    for (; ii + (packn - 1) < max_ii; ii += packn)
    {
        if (elempack == packn)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * packn;

            int kk = 0;
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                // transposeNxN
                for (int l = 0; l < packn; l++)
                {
                    __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0 + l, packn * sizeof(float), vl), vl);
                    pp += packn;
                }
                p0 += A_hstep * packn;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                pp += packn;
                p0 += A_hstep;
            }
        }
    }
#endif // __riscv_vector
    for (; ii + 1 < max_ii; ii += 2)
    {
#if __riscv_vector
        if (elempack == packn)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * packn;

            int kk = 0;
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(p0, vl);
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(p0 + packn, vl);
                __riscv_vsseg2e32_v_f32m1x2(pp, __riscv_vcreate_v_f32m1x2(v0, v1), vl);
                pp += packn * 2;
                p0 += A_hstep * packn;
            }
        }
#endif // __riscv_vector
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp += 2;
                p0 += A_hstep;
            }
        }
    }
    for (; ii < max_ii; ii += 1)
    {
#if __riscv_vector
        if (elempack == packn)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii) * packn;

            int kk = 0;
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                pp += packn;
                p0 += A_hstep * packn;
            }
        }
#endif // __riscv_vector
        if (elempack == 1)
        {
            const float* p0 = (const float*)A + k * A_hstep + (i + ii);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp += 1;
                p0 += A_hstep;
            }
        }
    }
}

static void pack_B_tile(const Mat& B, Mat& BT, int j, int max_jj, int k, int max_kk)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
    const size_t vl16 = __riscv_vsetvl_e32m4(16);
    const size_t vl8 = __riscv_vsetvl_e32m2(8);
    const size_t vl4 = __riscv_vsetvl_e32m1(4);
#endif

    const int elempack = B.elempack;
    const size_t B_hstep = B.dims == 3 ? B.cstep : (size_t)B.w;

    // NCNN_LOGE("pack_B_tile %d", elempack);

    float* pp = BT;

    int jj = 0;
#if __riscv_vector
    for (; jj + 15 < max_jj; jj += 16)
    {
        if (elempack == packn)
        {
            const int q = (j + jj) / packn * packn;
            const int r = (j + jj) % packn;
            const float* p0 = (const float*)B + q * B_hstep + k * packn + r;

            if (packn >= 16)
            {
                for (int kk = 0; kk < max_kk; kk++)
                {
                    __riscv_vse32_v_f32m4(pp, __riscv_vle32_v_f32m4(p0, vl16), vl16);
                    pp += 16;
                    p0 += packn;
                }
            }
            if (packn == 8)
            {
                const float* p1 = (const float*)B + (q + 8) * B_hstep + k * 8;

                for (int kk = 0; kk < max_kk; kk++)
                {
                    __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                    __riscv_vse32_v_f32m1(pp + 8, __riscv_vle32_v_f32m1(p1, vl), vl);
                    pp += 16;
                    p0 += 8;
                    p1 += 8;
                }
            }
            if (packn == 4)
            {
                const float* p1 = (const float*)B + (q + 4) * B_hstep + k * 4;
                const float* p2 = (const float*)B + (q + 8) * B_hstep + k * 4;
                const float* p3 = (const float*)B + (q + 12) * B_hstep + k * 4;

                for (int kk = 0; kk < max_kk; kk++)
                {
                    __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                    __riscv_vse32_v_f32m1(pp + 4, __riscv_vle32_v_f32m1(p1, vl), vl);
                    __riscv_vse32_v_f32m1(pp + 8, __riscv_vle32_v_f32m1(p2, vl), vl);
                    __riscv_vse32_v_f32m1(pp + 12, __riscv_vle32_v_f32m1(p3, vl), vl);
                    pp += 16;
                    p0 += 4;
                    p1 += 4;
                    p2 += 4;
                    p3 += 4;
                }
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m4(pp, __riscv_vlse32_v_f32m4(p0, B_hstep * sizeof(float), vl16), vl16);
                pp += 16;
                p0++;
            }
        }
    }
    for (; jj + 7 < max_jj; jj += 8)
    {
        if (elempack == packn)
        {
            const int q = (j + jj) / packn * packn;
            const int r = (j + jj) % packn;
            const float* p0 = (const float*)B + q * B_hstep + k * packn + r;

            if (packn >= 8)
            {
                for (int kk = 0; kk < max_kk; kk++)
                {
                    __riscv_vse32_v_f32m2(pp, __riscv_vle32_v_f32m2(p0, vl8), vl8);
                    pp += 8;
                    p0 += packn;
                }
            }
            if (packn == 4)
            {
                const float* p1 = (const float*)B + (q + 4) * B_hstep + k * 4;

                for (int kk = 0; kk < max_kk; kk++)
                {
                    __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                    __riscv_vse32_v_f32m1(pp + 4, __riscv_vle32_v_f32m1(p1, vl), vl);
                    pp += 8;
                    p0 += 4;
                    p1 += 4;
                }
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m2(pp, __riscv_vlse32_v_f32m2(p0, B_hstep * sizeof(float), vl8), vl8);
                pp += 8;
                p0++;
            }
        }
    }
    for (; jj + 3 < max_jj; jj += 4)
    {
        if (elempack == packn)
        {
            const int q = (j + jj) / packn * packn;
            const int r = (j + jj) % packn;
            const float* p0 = (const float*)B + q * B_hstep + k * packn + r;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl4), vl4);
                pp += 4;
                p0 += packn;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0, B_hstep * sizeof(float), vl4), vl4);
                pp += 4;
                p0++;
            }
        }
    }
#endif // __riscv_vector
    for (; jj + 1 < max_jj; jj += 2)
    {
#if __riscv_vector
        if (elempack == packn)
        {
            const int q = (j + jj) / packn * packn;
            const int r = (j + jj) % packn;
            const float* p0 = (const float*)B + q * B_hstep + k * packn + r;

            for (int kk = 0; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp += 2;
                p0 += packn;
            }
        }
#endif // __riscv_vector
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;
            const float* p1 = (const float*)B + (j + jj + 1) * B_hstep + k;

            int kk = 0;
#if __riscv_vector
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(p0, vl);
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(p1, vl);
                __riscv_vsseg2e32_v_f32m1x2(pp, __riscv_vcreate_v_f32m1x2(v0, v1), vl);
                pp += packn * 2;
                p0 += packn;
                p1 += packn;
            }
#endif // __riscv_vector
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p1[0];
                pp += 2;
                p0++;
                p1++;
            }
        }
    }
    for (; jj < max_jj; jj += 1)
    {
#if __riscv_vector
        if (elempack == packn)
        {
            const int q = (j + jj) / packn * packn;
            const int r = (j + jj) % packn;
            const float* p0 = (const float*)B + q * B_hstep + k * packn + r;

            for (int kk = 0; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp += 1;
                p0 += packn;
            }
        }
#endif // __riscv_vector
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + (j + jj) * B_hstep + k;

            int kk = 0;
#if __riscv_vector
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                pp += packn;
                p0 += packn;
            }
#endif // __riscv_vector
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp += 1;
                p0++;
            }
        }
    }
}

static void transpose_pack_B_tile(const Mat& B, Mat& BT, int j, int max_jj, int k, int max_kk)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
    const size_t vl16 = __riscv_vsetvl_e32m4(16);
    const size_t vl8 = __riscv_vsetvl_e32m2(8);
    const size_t vl4 = __riscv_vsetvl_e32m1(4);
#endif

    const int elempack = B.elempack;
    const size_t B_hstep = B.dims == 3 ? B.cstep : (size_t)B.w;

    // NCNN_LOGE("transpose_pack_B_tile %d", elempack);

    float* pp = BT;

    int jj = 0;
#if __riscv_vector
    for (; jj + 15 < max_jj; jj += 16)
    {
        if (elempack == packn)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * packn;

            if (packn >= 16)
            {
                int kk = 0;
                for (; kk + (packn - 1) < max_kk; kk += packn)
                {
                    // transposeNx16
                    for (int l = 0; l < packn; l++)
                    {
                        __riscv_vse32_v_f32m4(pp, __riscv_vlse32_v_f32m4(p0 + l, packn * sizeof(float), vl16), vl16);
                        pp += 16;
                    }
                    p0 += B_hstep * packn;
                }
            }
            if (packn == 8)
            {
                const float* p1 = p0 + 8 * 8;

                int kk = 0;
                for (; kk + 7 < max_kk; kk += 8)
                {
                    // transpose8x8 + transpose8x8
                    for (int l = 0; l < 8; l++)
                    {
                        __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0 + l, 8 * sizeof(float), vl), vl);
                        __riscv_vse32_v_f32m1(pp + 8, __riscv_vlse32_v_f32m1(p1 + l, 8 * sizeof(float), vl), vl);
                        pp += 16;
                    }
                    p0 += B_hstep * 8;
                    p1 += B_hstep * 8;
                }
            }
            if (packn == 4)
            {
                const float* p1 = p0 + 4 * 4;
                const float* p2 = p0 + 8 * 4;
                const float* p3 = p0 + 12 * 4;

                int kk = 0;
                for (; kk + 3 < max_kk; kk += 4)
                {
                    // transpose4x4 + transpose4x4 + transpose4x4 + transpose4x4
                    for (int l = 0; l < 4; l++)
                    {
                        __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0 + l, 4 * sizeof(float), vl), vl);
                        __riscv_vse32_v_f32m1(pp + 4, __riscv_vlse32_v_f32m1(p1 + l, 4 * sizeof(float), vl), vl);
                        __riscv_vse32_v_f32m1(pp + 8, __riscv_vlse32_v_f32m1(p2 + l, 4 * sizeof(float), vl), vl);
                        __riscv_vse32_v_f32m1(pp + 12, __riscv_vlse32_v_f32m1(p3 + l, 4 * sizeof(float), vl), vl);
                        pp += 16;
                    }
                    p0 += B_hstep * 4;
                    p1 += B_hstep * 4;
                    p2 += B_hstep * 4;
                    p3 += B_hstep * 4;
                }
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            for (int kk = 0; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m4(pp, __riscv_vle32_v_f32m4(p0, vl16), vl16);
                pp += 16;
                p0 += B_hstep;
            }
        }
    }
    for (; jj + 7 < max_jj; jj += 8)
    {
        if (elempack == packn)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * packn;

            if (packn >= 8)
            {
                int kk = 0;
                for (; kk + (packn - 1) < max_kk; kk += packn)
                {
                    // transposeNx8
                    for (int l = 0; l < packn; l++)
                    {
                        __riscv_vse32_v_f32m2(pp, __riscv_vlse32_v_f32m2(p0 + l, packn * sizeof(float), vl8), vl8);
                        pp += 8;
                    }
                    p0 += B_hstep * packn;
                }
            }
            if (packn == 4)
            {
                const float* p1 = p0 + 4 * 4;

                int kk = 0;
                for (; kk + 3 < max_kk; kk += 4)
                {
                    // transpose4x4 + transpose4x4
                    for (int l = 0; l < 4; l++)
                    {
                        __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0 + l, 4 * sizeof(float), vl), vl);
                        __riscv_vse32_v_f32m1(pp + 4, __riscv_vlse32_v_f32m1(p1 + l, 4 * sizeof(float), vl), vl);
                        pp += 8;
                    }
                    p0 += B_hstep * 4;
                    p1 += B_hstep * 4;
                }
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m2(pp, __riscv_vle32_v_f32m2(p0, vl8), vl8);
                pp += 8;
                p0 += B_hstep;
            }
        }
    }
    for (; jj + 3 < max_jj; jj += 4)
    {
        if (elempack == packn)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * packn;

            int kk = 0;
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                // transposeNx4
                for (int l = 0; l < packn; l++)
                {
                    __riscv_vse32_v_f32m1(pp, __riscv_vlse32_v_f32m1(p0 + l, packn * sizeof(float), vl4), vl4);
                    pp += 4;
                }
                p0 += B_hstep * packn;
            }
        }
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl4), vl4);
                pp += 4;
                p0 += B_hstep;
            }
        }
    }
#endif // __riscv_vector
    for (; jj + 1 < max_jj; jj += 2)
    {
#if __riscv_vector
        if (elempack == packn)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * packn;

            int kk = 0;
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(p0, vl);
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(p0 + packn, vl);
                __riscv_vsseg2e32_v_f32m1x2(pp, __riscv_vcreate_v_f32m1x2(v0, v1), vl);
                pp += packn * 2;
                p0 += B_hstep * packn;
            }
        }
#endif // __riscv_vector
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp += 2;
                p0 += B_hstep;
            }
        }
    }
    for (; jj < max_jj; jj += 1)
    {
#if __riscv_vector
        if (elempack == packn)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj) * packn;

            int kk = 0;
            for (; kk + (packn - 1) < max_kk; kk += packn)
            {
                __riscv_vse32_v_f32m1(pp, __riscv_vle32_v_f32m1(p0, vl), vl);
                pp += packn;
                p0 += B_hstep * packn;
            }
        }
#endif // __riscv_vector
        if (elempack == 1)
        {
            const float* p0 = (const float*)B + k * B_hstep + (j + jj);

            int kk = 0;
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp += 1;
                p0 += B_hstep;
            }
        }
    }
}

static void transpose_unpack_output_tile(const Mat& topT, Mat& top_blob, int i, int max_ii, int j, int max_jj)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
    const size_t vl16 = __riscv_vsetvl_e32m4(16);
    const size_t vl8 = __riscv_vsetvl_e32m2(8);
    const size_t vl4 = __riscv_vsetvl_e32m1(4);
#endif

#if __riscv_vector
    const int out_elempack = top_blob.elempack;
#endif
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

    // NCNN_LOGE("transpose_unpack_output_tile %d", out_elempack);

    const float* pp = topT;

    int ii = 0;
#if __riscv_vector
    for (; ii + (packn - 1) < max_ii; ii += packn)
    {
        if (out_elempack == packn)
        {
            int jj = 0;

            const int r0 = j % packn;
            if (r0 != 0)
            {
                const int nn = std::min(packn - r0, max_jj);
                float* p0 = (float*)top_blob + (j / packn * packn) * out_hstep + r0 + (i + ii) * packn;

                for (; jj < nn; jj++)
                {
                    __riscv_vsse32_v_f32m1(p0, packn * sizeof(float), __riscv_vle32_v_f32m1(pp, vl), vl);
                    pp += packn;
                    p0++;
                }
            }

            float* p0 = (float*)top_blob + (j + jj) * out_hstep + (i + ii) * packn;

            for (; jj + (packn - 1) < max_jj; jj += packn)
            {
                // transposeNxN
                for (int l = 0; l < packn; l++)
                {
                    __riscv_vsse32_v_f32m1(p0 + l, packn * sizeof(float), __riscv_vle32_v_f32m1(pp, vl), vl);
                    pp += packn;
                }

                p0 += out_hstep * packn;
            }

            for (; jj < max_jj; jj++)
            {
                __riscv_vsse32_v_f32m1(p0, packn * sizeof(float), __riscv_vle32_v_f32m1(pp, vl), vl);
                pp += packn;
                p0++;
            }
        }
        if (out_elempack == 1)
        {
            float* p0 = (float*)top_blob + j * out_hstep + (i + ii);

            for (int jj = 0; jj < max_jj; jj += 1)
            {
                __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl), vl);
                pp += packn;
                p0 += out_hstep;
            }
        }
    }
#endif // __riscv_vector
    for (; ii + 1 < max_ii; ii += 2)
    {
#if __riscv_vector
        if (out_elempack == packn)
        {
            int jj = 0;

            for (; jj + 15 < max_jj; jj += 16)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                if (packn == 4)
                {
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl4), vl4);
                    __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 16, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 4, vl4), vl4);
                    __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 20, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 8, vl4), vl4);
                    __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 24, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 12, vl4), vl4);
                    __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 28, vl4), vl4);
                }
                if (packn == 8)
                {
                    __riscv_vse32_v_f32m2(p0, __riscv_vle32_v_f32m2(pp, vl8), vl8);
                    __riscv_vse32_v_f32m2(p0 + packn, __riscv_vle32_v_f32m2(pp + 16, vl8), vl8);
                    p0 += out_hstep * 8;
                    __riscv_vse32_v_f32m2(p0, __riscv_vle32_v_f32m2(pp + 8, vl8), vl8);
                    __riscv_vse32_v_f32m2(p0 + packn, __riscv_vle32_v_f32m2(pp + 24, vl8), vl8);
                }
                if (packn >= 16)
                {
                    __riscv_vse32_v_f32m4(p0, __riscv_vle32_v_f32m4(pp, vl16), vl16);
                    __riscv_vse32_v_f32m4(p0 + packn, __riscv_vle32_v_f32m4(pp + 16, vl16), vl16);
                }
                pp += 16 * 2;
            }
            for (; jj + 7 < max_jj; jj += 8)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                if (packn == 4)
                {
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl4), vl4);
                    __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 8, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 4, vl4), vl4);
                    __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 12, vl4), vl4);
                }
                if (packn >= 8)
                {
                    __riscv_vse32_v_f32m2(p0, __riscv_vle32_v_f32m2(pp, vl8), vl8);
                    __riscv_vse32_v_f32m2(p0 + packn, __riscv_vle32_v_f32m2(pp + 8, vl8), vl8);
                }
                pp += 8 * 2;
            }
            for (; jj + 3 < max_jj; jj += 4)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl4), vl4);
                __riscv_vse32_v_f32m1(p0 + packn, __riscv_vle32_v_f32m1(pp + 4, vl4), vl4);
                pp += 4 * 2;
            }
            for (; jj + 1 < max_jj; jj += 2)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                p0[0] = pp[0];
                p0[1] = pp[1];
                p0[packn] = pp[2];
                p0[packn + 1] = pp[3];
                pp += 2 * 2;
            }
            for (; jj < max_jj; jj += 1)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                p0[0] = pp[0];
                p0[packn] = pp[1];
                pp += 2;
            }
        }
        if (out_elempack == 1)
#endif // __riscv_vector
        {
            float* p0 = (float*)top_blob + j * out_hstep + (i + ii);

            int jj = 0;
#if __riscv_vector
            for (; jj + 15 < max_jj; jj += 16)
            {
                __riscv_vsse32_v_f32m4(p0, out_hstep * sizeof(float), __riscv_vle32_v_f32m4(pp, vl16), vl16);
                __riscv_vsse32_v_f32m4(p0 + 1, out_hstep * sizeof(float), __riscv_vle32_v_f32m4(pp + 16, vl16), vl16);
                pp += 16 * 2;
                p0 += out_hstep * 16;
            }
            for (; jj + 7 < max_jj; jj += 8)
            {
                __riscv_vsse32_v_f32m2(p0, out_hstep * sizeof(float), __riscv_vle32_v_f32m2(pp, vl8), vl8);
                __riscv_vsse32_v_f32m2(p0 + 1, out_hstep * sizeof(float), __riscv_vle32_v_f32m2(pp + 8, vl8), vl8);
                pp += 8 * 2;
                p0 += out_hstep * 8;
            }
            for (; jj + 3 < max_jj; jj += 4)
            {
                __riscv_vsse32_v_f32m1(p0, out_hstep * sizeof(float), __riscv_vle32_v_f32m1(pp, vl4), vl4);
                __riscv_vsse32_v_f32m1(p0 + 1, out_hstep * sizeof(float), __riscv_vle32_v_f32m1(pp + 4, vl4), vl4);
                pp += 4 * 2;
                p0 += out_hstep * 4;
            }
#endif // __riscv_vector
            for (; jj + 1 < max_jj; jj += 2)
            {
                p0[0] = pp[0];
                p0[out_hstep] = pp[1];
                p0[1] = pp[2];
                p0[out_hstep + 1] = pp[3];
                pp += 2 * 2;
                p0 += out_hstep * 2;
            }
            for (; jj < max_jj; jj += 1)
            {
                p0[0] = pp[0];
                p0[1] = pp[1];
                pp += 2;
                p0 += out_hstep;
            }
        }
    }
    for (; ii < max_ii; ii += 1)
    {
#if __riscv_vector
        if (out_elempack == packn)
        {
            int jj = 0;

            for (; jj + 15 < max_jj; jj += 16)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                if (packn == 4)
                {
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 4, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 8, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 12, vl4), vl4);
                }
                if (packn == 8)
                {
                    __riscv_vse32_v_f32m2(p0, __riscv_vle32_v_f32m2(pp, vl8), vl8);
                    p0 += out_hstep * 8;
                    __riscv_vse32_v_f32m2(p0, __riscv_vle32_v_f32m2(pp + 8, vl8), vl8);
                }
                if (packn >= 16)
                {
                    __riscv_vse32_v_f32m4(p0, __riscv_vle32_v_f32m4(pp, vl16), vl16);
                }
                pp += 16;
            }
            for (; jj + 7 < max_jj; jj += 8)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                if (packn == 4)
                {
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl4), vl4);
                    p0 += out_hstep * 4;
                    __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp + 4, vl4), vl4);
                }
                if (packn >= 8)
                {
                    __riscv_vse32_v_f32m2(p0, __riscv_vle32_v_f32m2(pp, vl8), vl8);
                }
                pp += 8;
            }
            for (; jj + 3 < max_jj; jj += 4)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                __riscv_vse32_v_f32m1(p0, __riscv_vle32_v_f32m1(pp, vl4), vl4);
                pp += 4;
            }
            for (; jj < max_jj; jj += 1)
            {
                const int out_j = j + jj;
                float* p0 = (float*)top_blob + (out_j / packn * packn) * out_hstep + out_j % packn + (i + ii) * packn;
                p0[0] = pp[0];
                pp += 1;
            }
        }
        if (out_elempack == 1)
#endif // __riscv_vector
        {
            float* p0 = (float*)top_blob + j * out_hstep + (i + ii);

            int jj = 0;
#if __riscv_vector
            for (; jj + 15 < max_jj; jj += 16)
            {
                __riscv_vsse32_v_f32m4(p0, out_hstep * sizeof(float), __riscv_vle32_v_f32m4(pp, vl16), vl16);
                pp += 16;
                p0 += out_hstep * 16;
            }
            for (; jj + 7 < max_jj; jj += 8)
            {
                __riscv_vsse32_v_f32m2(p0, out_hstep * sizeof(float), __riscv_vle32_v_f32m2(pp, vl8), vl8);
                pp += 8;
                p0 += out_hstep * 8;
            }
            for (; jj + 3 < max_jj; jj += 4)
            {
                __riscv_vsse32_v_f32m1(p0, out_hstep * sizeof(float), __riscv_vle32_v_f32m1(pp, vl4), vl4);
                pp += 4;
                p0 += out_hstep * 4;
            }
#endif // __riscv_vector
            for (; jj < max_jj; jj += 1)
            {
                p0[0] = pp[0];
                pp += 1;
                p0 += out_hstep;
            }
        }
    }
}

static void gemm_transB_packed_tile(const Mat& AT_tile, const Mat& BT_tile, const Mat& CT_tile, Mat& topT_tile, Mat& top_blob, int broadcast_type_C, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end)
{
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const size_t vl = __riscv_vsetvl_e32m1(packn);
    const size_t vl16 = __riscv_vsetvl_e32m4(16);
    const size_t vl8 = __riscv_vsetvl_e32m2(8);
    const size_t vl4 = __riscv_vsetvl_e32m1(4);
#endif

#if __riscv_vector
    const int out_elempack = top_blob.elempack;
#endif
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

    const float* pAT = AT_tile;
    const float* pBT = BT_tile;
    const float* pC = CT_tile;

    float* outptr = topT_tile;

    int ii = 0;
#if __riscv_vector
    for (; ii + (packn - 1) < max_ii; ii += packn)
    {
        float* outptr0 = (float*)top_blob + (i + ii) * out_hstep + j * out_elempack;

        const float* pB = pBT;

        if (pC)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC = (const float*)CT_tile + i + ii;
            }
            if (broadcast_type_C == 4)
            {
                pC = (const float*)CT_tile + j;
            }
        }

        int jj = 0;
        for (; jj + 15 < max_jj; jj += 16)
        {
            vfloat32m1_t _sum0;
            vfloat32m1_t _sum1;
            vfloat32m1_t _sum2;
            vfloat32m1_t _sum3;
            vfloat32m1_t _sum4;
            vfloat32m1_t _sum5;
            vfloat32m1_t _sum6;
            vfloat32m1_t _sum7;
            vfloat32m1_t _sum8;
            vfloat32m1_t _sum9;
            vfloat32m1_t _suma;
            vfloat32m1_t _sumb;
            vfloat32m1_t _sumc;
            vfloat32m1_t _sumd;
            vfloat32m1_t _sume;
            vfloat32m1_t _sumf;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = _sum0;
                        _sum2 = _sum0;
                        _sum3 = _sum0;
                        _sum4 = _sum0;
                        _sum5 = _sum0;
                        _sum6 = _sum0;
                        _sum7 = _sum0;
                        _sum8 = _sum0;
                        _sum9 = _sum0;
                        _suma = _sum0;
                        _sumb = _sum0;
                        _sumc = _sum0;
                        _sumd = _sum0;
                        _sume = _sum0;
                        _sumf = _sum0;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = _sum0;
                        _sum2 = _sum0;
                        _sum3 = _sum0;
                        _sum4 = _sum0;
                        _sum5 = _sum0;
                        _sum6 = _sum0;
                        _sum7 = _sum0;
                        _sum8 = _sum0;
                        _sum9 = _sum0;
                        _suma = _sum0;
                        _sumb = _sum0;
                        _sumc = _sum0;
                        _sumd = _sum0;
                        _sume = _sum0;
                        _sumf = _sum0;
                    }
                    if (broadcast_type_C == 3)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = __riscv_vle32_v_f32m1(pC + packn, vl);
                        _sum2 = __riscv_vle32_v_f32m1(pC + packn * 2, vl);
                        _sum3 = __riscv_vle32_v_f32m1(pC + packn * 3, vl);
                        _sum4 = __riscv_vle32_v_f32m1(pC + packn * 4, vl);
                        _sum5 = __riscv_vle32_v_f32m1(pC + packn * 5, vl);
                        _sum6 = __riscv_vle32_v_f32m1(pC + packn * 6, vl);
                        _sum7 = __riscv_vle32_v_f32m1(pC + packn * 7, vl);
                        _sum8 = __riscv_vle32_v_f32m1(pC + packn * 8, vl);
                        _sum9 = __riscv_vle32_v_f32m1(pC + packn * 9, vl);
                        _suma = __riscv_vle32_v_f32m1(pC + packn * 10, vl);
                        _sumb = __riscv_vle32_v_f32m1(pC + packn * 11, vl);
                        _sumc = __riscv_vle32_v_f32m1(pC + packn * 12, vl);
                        _sumd = __riscv_vle32_v_f32m1(pC + packn * 13, vl);
                        _sume = __riscv_vle32_v_f32m1(pC + packn * 14, vl);
                        _sumf = __riscv_vle32_v_f32m1(pC + packn * 15, vl);
                        pC += packn * 16;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[1], vl);
                        _sum2 = __riscv_vfmv_v_f_f32m1(pC[2], vl);
                        _sum3 = __riscv_vfmv_v_f_f32m1(pC[3], vl);
                        _sum4 = __riscv_vfmv_v_f_f32m1(pC[4], vl);
                        _sum5 = __riscv_vfmv_v_f_f32m1(pC[5], vl);
                        _sum6 = __riscv_vfmv_v_f_f32m1(pC[6], vl);
                        _sum7 = __riscv_vfmv_v_f_f32m1(pC[7], vl);
                        _sum8 = __riscv_vfmv_v_f_f32m1(pC[8], vl);
                        _sum9 = __riscv_vfmv_v_f_f32m1(pC[9], vl);
                        _suma = __riscv_vfmv_v_f_f32m1(pC[10], vl);
                        _sumb = __riscv_vfmv_v_f_f32m1(pC[11], vl);
                        _sumc = __riscv_vfmv_v_f_f32m1(pC[12], vl);
                        _sumd = __riscv_vfmv_v_f_f32m1(pC[13], vl);
                        _sume = __riscv_vfmv_v_f_f32m1(pC[14], vl);
                        _sumf = __riscv_vfmv_v_f_f32m1(pC[15], vl);
                        pC += 16;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum2 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum3 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum4 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum5 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum6 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum7 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum8 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum9 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _suma = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sumb = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sumc = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sumd = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sume = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sumf = __riscv_vfmv_v_f_f32m1(0.f, vl);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m1(outptr, vl);
                _sum1 = __riscv_vle32_v_f32m1(outptr + packn, vl);
                _sum2 = __riscv_vle32_v_f32m1(outptr + packn * 2, vl);
                _sum3 = __riscv_vle32_v_f32m1(outptr + packn * 3, vl);
                _sum4 = __riscv_vle32_v_f32m1(outptr + packn * 4, vl);
                _sum5 = __riscv_vle32_v_f32m1(outptr + packn * 5, vl);
                _sum6 = __riscv_vle32_v_f32m1(outptr + packn * 6, vl);
                _sum7 = __riscv_vle32_v_f32m1(outptr + packn * 7, vl);
                _sum8 = __riscv_vle32_v_f32m1(outptr + packn * 8, vl);
                _sum9 = __riscv_vle32_v_f32m1(outptr + packn * 9, vl);
                _suma = __riscv_vle32_v_f32m1(outptr + packn * 10, vl);
                _sumb = __riscv_vle32_v_f32m1(outptr + packn * 11, vl);
                _sumc = __riscv_vle32_v_f32m1(outptr + packn * 12, vl);
                _sumd = __riscv_vle32_v_f32m1(outptr + packn * 13, vl);
                _sume = __riscv_vle32_v_f32m1(outptr + packn * 14, vl);
                _sumf = __riscv_vle32_v_f32m1(outptr + packn * 15, vl);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pA = __riscv_vle32_v_f32m1(pA, vl);
                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, pB[0], _pA, vl);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, pB[1], _pA, vl);
                _sum2 = __riscv_vfmacc_vf_f32m1(_sum2, pB[2], _pA, vl);
                _sum3 = __riscv_vfmacc_vf_f32m1(_sum3, pB[3], _pA, vl);
                _sum4 = __riscv_vfmacc_vf_f32m1(_sum4, pB[4], _pA, vl);
                _sum5 = __riscv_vfmacc_vf_f32m1(_sum5, pB[5], _pA, vl);
                _sum6 = __riscv_vfmacc_vf_f32m1(_sum6, pB[6], _pA, vl);
                _sum7 = __riscv_vfmacc_vf_f32m1(_sum7, pB[7], _pA, vl);
                _sum8 = __riscv_vfmacc_vf_f32m1(_sum8, pB[8], _pA, vl);
                _sum9 = __riscv_vfmacc_vf_f32m1(_sum9, pB[9], _pA, vl);
                _suma = __riscv_vfmacc_vf_f32m1(_suma, pB[10], _pA, vl);
                _sumb = __riscv_vfmacc_vf_f32m1(_sumb, pB[11], _pA, vl);
                _sumc = __riscv_vfmacc_vf_f32m1(_sumc, pB[12], _pA, vl);
                _sumd = __riscv_vfmacc_vf_f32m1(_sumd, pB[13], _pA, vl);
                _sume = __riscv_vfmacc_vf_f32m1(_sume, pB[14], _pA, vl);
                _sumf = __riscv_vfmacc_vf_f32m1(_sumf, pB[15], _pA, vl);
                pA += packn;
                pB += 16;
            }

            if (k_end)
            {
                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum0, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 3, _sum3, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 4, _sum4, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 5, _sum5, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 6, _sum6, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 7, _sum7, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 8, _sum8, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 9, _sum9, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 10, _suma, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 11, _sumb, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 12, _sumc, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 13, _sumd, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 14, _sume, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 15, _sumf, vl);
                    outptr0 += packn * 16;
                }
                if (out_elempack == 1)
                {
                    __riscv_vsse32_v_f32m1(outptr0, out_hstep * sizeof(float), _sum0, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 1, out_hstep * sizeof(float), _sum1, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 2, out_hstep * sizeof(float), _sum2, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 3, out_hstep * sizeof(float), _sum3, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 4, out_hstep * sizeof(float), _sum4, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 5, out_hstep * sizeof(float), _sum5, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 6, out_hstep * sizeof(float), _sum6, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 7, out_hstep * sizeof(float), _sum7, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 8, out_hstep * sizeof(float), _sum8, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 9, out_hstep * sizeof(float), _sum9, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 10, out_hstep * sizeof(float), _suma, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 11, out_hstep * sizeof(float), _sumb, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 12, out_hstep * sizeof(float), _sumc, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 13, out_hstep * sizeof(float), _sumd, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 14, out_hstep * sizeof(float), _sume, vl);
                    __riscv_vsse32_v_f32m1(outptr0 + 15, out_hstep * sizeof(float), _sumf, vl);
                    outptr0 += 16;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum0, vl);
                __riscv_vse32_v_f32m1(outptr + packn, _sum1, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 2, _sum2, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 3, _sum3, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 4, _sum4, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 5, _sum5, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 6, _sum6, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 7, _sum7, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 8, _sum8, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 9, _sum9, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 10, _suma, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 11, _sumb, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 12, _sumc, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 13, _sumd, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 14, _sume, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 15, _sumf, vl);
            }

            outptr += packn * 16;
        }
        for (; jj + 7 < max_jj; jj += 8)
        {
            vfloat32m1_t _sum0;
            vfloat32m1_t _sum1;
            vfloat32m1_t _sum2;
            vfloat32m1_t _sum3;
            vfloat32m1_t _sum4;
            vfloat32m1_t _sum5;
            vfloat32m1_t _sum6;
            vfloat32m1_t _sum7;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = _sum0;
                        _sum2 = _sum0;
                        _sum3 = _sum0;
                        _sum4 = _sum0;
                        _sum5 = _sum0;
                        _sum6 = _sum0;
                        _sum7 = _sum0;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = _sum0;
                        _sum2 = _sum0;
                        _sum3 = _sum0;
                        _sum4 = _sum0;
                        _sum5 = _sum0;
                        _sum6 = _sum0;
                        _sum7 = _sum0;
                    }
                    if (broadcast_type_C == 3)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = __riscv_vle32_v_f32m1(pC + packn, vl);
                        _sum2 = __riscv_vle32_v_f32m1(pC + packn * 2, vl);
                        _sum3 = __riscv_vle32_v_f32m1(pC + packn * 3, vl);
                        _sum4 = __riscv_vle32_v_f32m1(pC + packn * 4, vl);
                        _sum5 = __riscv_vle32_v_f32m1(pC + packn * 5, vl);
                        _sum6 = __riscv_vle32_v_f32m1(pC + packn * 6, vl);
                        _sum7 = __riscv_vle32_v_f32m1(pC + packn * 7, vl);
                        pC += packn * 8;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[1], vl);
                        _sum2 = __riscv_vfmv_v_f_f32m1(pC[2], vl);
                        _sum3 = __riscv_vfmv_v_f_f32m1(pC[3], vl);
                        _sum4 = __riscv_vfmv_v_f_f32m1(pC[4], vl);
                        _sum5 = __riscv_vfmv_v_f_f32m1(pC[5], vl);
                        _sum6 = __riscv_vfmv_v_f_f32m1(pC[6], vl);
                        _sum7 = __riscv_vfmv_v_f_f32m1(pC[7], vl);
                        pC += 8;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum2 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum3 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum4 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum5 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum6 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum7 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m1(outptr, vl);
                _sum1 = __riscv_vle32_v_f32m1(outptr + packn, vl);
                _sum2 = __riscv_vle32_v_f32m1(outptr + packn * 2, vl);
                _sum3 = __riscv_vle32_v_f32m1(outptr + packn * 3, vl);
                _sum4 = __riscv_vle32_v_f32m1(outptr + packn * 4, vl);
                _sum5 = __riscv_vle32_v_f32m1(outptr + packn * 5, vl);
                _sum6 = __riscv_vle32_v_f32m1(outptr + packn * 6, vl);
                _sum7 = __riscv_vle32_v_f32m1(outptr + packn * 7, vl);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pA = __riscv_vle32_v_f32m1(pA, vl);
                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, pB[0], _pA, vl);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, pB[1], _pA, vl);
                _sum2 = __riscv_vfmacc_vf_f32m1(_sum2, pB[2], _pA, vl);
                _sum3 = __riscv_vfmacc_vf_f32m1(_sum3, pB[3], _pA, vl);
                _sum4 = __riscv_vfmacc_vf_f32m1(_sum4, pB[4], _pA, vl);
                _sum5 = __riscv_vfmacc_vf_f32m1(_sum5, pB[5], _pA, vl);
                _sum6 = __riscv_vfmacc_vf_f32m1(_sum6, pB[6], _pA, vl);
                _sum7 = __riscv_vfmacc_vf_f32m1(_sum7, pB[7], _pA, vl);
                pA += packn;
                pB += 8;
            }

            if (k_end)
            {
                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum0, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 3, _sum3, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 4, _sum4, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 5, _sum5, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 6, _sum6, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 7, _sum7, vl);
                    outptr0 += packn * 8;
                }
                if (out_elempack == 1)
                {
                    vfloat32m1x8_t _sum = __riscv_vcreate_v_f32m1x8(_sum0, _sum1, _sum2, _sum3, _sum4, _sum5, _sum6, _sum7);
                    __riscv_vssseg8e32_v_f32m1x8(outptr0, out_hstep * sizeof(float), _sum, vl);
                    outptr0 += 8;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum0, vl);
                __riscv_vse32_v_f32m1(outptr + packn, _sum1, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 2, _sum2, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 3, _sum3, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 4, _sum4, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 5, _sum5, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 6, _sum6, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 7, _sum7, vl);
            }

            outptr += packn * 8;
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            vfloat32m1_t _sum0;
            vfloat32m1_t _sum1;
            vfloat32m1_t _sum2;
            vfloat32m1_t _sum3;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = _sum0;
                        _sum2 = _sum0;
                        _sum3 = _sum0;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = _sum0;
                        _sum2 = _sum0;
                        _sum3 = _sum0;
                    }
                    if (broadcast_type_C == 3)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = __riscv_vle32_v_f32m1(pC + packn, vl);
                        _sum2 = __riscv_vle32_v_f32m1(pC + packn * 2, vl);
                        _sum3 = __riscv_vle32_v_f32m1(pC + packn * 3, vl);
                        pC += packn * 4;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[1], vl);
                        _sum2 = __riscv_vfmv_v_f_f32m1(pC[2], vl);
                        _sum3 = __riscv_vfmv_v_f_f32m1(pC[3], vl);
                        pC += 4;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum2 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum3 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m1(outptr, vl);
                _sum1 = __riscv_vle32_v_f32m1(outptr + packn, vl);
                _sum2 = __riscv_vle32_v_f32m1(outptr + packn * 2, vl);
                _sum3 = __riscv_vle32_v_f32m1(outptr + packn * 3, vl);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pA = __riscv_vle32_v_f32m1(pA, vl);
                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, pB[0], _pA, vl);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, pB[1], _pA, vl);
                _sum2 = __riscv_vfmacc_vf_f32m1(_sum2, pB[2], _pA, vl);
                _sum3 = __riscv_vfmacc_vf_f32m1(_sum3, pB[3], _pA, vl);
                pA += packn;
                pB += 4;
            }

            if (k_end)
            {
                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum0, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn, _sum1, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 2, _sum2, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn * 3, _sum3, vl);
                    outptr0 += packn * 4;
                }
                if (out_elempack == 1)
                {
                    vfloat32m1x4_t _sum = __riscv_vcreate_v_f32m1x4(_sum0, _sum1, _sum2, _sum3);
                    __riscv_vssseg4e32_v_f32m1x4(outptr0, out_hstep * sizeof(float), _sum, vl);
                    outptr0 += 4;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum0, vl);
                __riscv_vse32_v_f32m1(outptr + packn, _sum1, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 2, _sum2, vl);
                __riscv_vse32_v_f32m1(outptr + packn * 3, _sum3, vl);
            }

            outptr += packn * 4;
        }
        for (; jj + 1 < max_jj; jj += 2)
        {
            vfloat32m1_t _sum0;
            vfloat32m1_t _sum1;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = _sum0;
                    }
                    if (broadcast_type_C == 3)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        _sum1 = __riscv_vle32_v_f32m1(pC + packn, vl);
                        pC += packn * 2;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[1], vl);
                        pC += 2;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                    _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m1(outptr, vl);
                _sum1 = __riscv_vle32_v_f32m1(outptr + packn, vl);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pA = __riscv_vle32_v_f32m1(pA, vl);

                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, pB[0], _pA, vl);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, pB[1], _pA, vl);

                pA += packn;
                pB += 2;
            }

            if (k_end)
            {
                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum0, vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn, _sum1, vl);
                    outptr0 += packn * 2;
                }
                if (out_elempack == 1)
                {
                    vfloat32m1x2_t _sum = __riscv_vcreate_v_f32m1x2(_sum0, _sum1);
                    __riscv_vssseg2e32_v_f32m1x2(outptr0, out_hstep * sizeof(float), _sum, vl);
                    outptr0 += 2;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum0, vl);
                __riscv_vse32_v_f32m1(outptr + packn, _sum1, vl);
            }

            outptr += packn * 2;
        }
        for (; jj < max_jj; jj += 1)
        {
            vfloat32m1_t _sum0;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                    }
                    if (broadcast_type_C == 3)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl);
                        pC += packn;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl);
                        pC += 1;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m1(outptr, vl);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pA = __riscv_vle32_v_f32m1(pA, vl);
                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, pB[0], _pA, vl);

                pA += packn;
                pB += 1;
            }

            if (k_end)
            {
                if (out_elempack == packn)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum0, vl);
                    outptr0 += packn;
                }
                if (out_elempack == 1)
                {
                    __riscv_vsse32_v_f32m1(outptr0, out_hstep * sizeof(float), _sum0, vl);
                    outptr0++;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum0, vl);
            }

            outptr += packn;
        }

        pAT += max_kk * packn;
    }
#endif // __riscv_vector
    for (; ii + 1 < max_ii; ii += 2)
    {
        float* outptr0 = (float*)top_blob + (i + ii) * out_hstep + j;

        const float* pB = pBT;

        if (pC)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC = (const float*)CT_tile + i + ii;
            }
            if (broadcast_type_C == 4)
            {
                pC = (const float*)CT_tile + j;
            }
        }

        int jj = 0;
#if __riscv_vector
        for (; jj + 15 < max_jj; jj += 16)
        {
            vfloat32m4_t _sum0;
            vfloat32m4_t _sum1;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m4(pC[0], vl16);
                        _sum1 = _sum0;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m4(pC[0], vl16);
                        _sum1 = __riscv_vfmv_v_f_f32m4(pC[1], vl16);
                    }
                    if (broadcast_type_C == 3)
                    {
                        vfloat32m4x2_t _s0 = __riscv_vlseg2e32_v_f32m4x2(pC, vl16);
                        _sum0 = __riscv_vget_v_f32m4x2_f32m4(_s0, 0);
                        _sum1 = __riscv_vget_v_f32m4x2_f32m4(_s0, 1);
                        pC += 16 * 2;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vle32_v_f32m4(pC, vl16);
                        _sum1 = _sum0;
                        pC += 16;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m4(0.f, vl16);
                    _sum1 = __riscv_vfmv_v_f_f32m4(0.f, vl16);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m4(outptr, vl16);
                _sum1 = __riscv_vle32_v_f32m4(outptr + 16, vl16);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m4_t _pB = __riscv_vle32_v_f32m4(pB, vl16);

                _sum0 = __riscv_vfmacc_vf_f32m4(_sum0, pA[0], _pB, vl16);
                _sum1 = __riscv_vfmacc_vf_f32m4(_sum1, pA[1], _pB, vl16);

                pA += 2;
                pB += 16;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    __riscv_vse32_v_f32m4(outptr0, _sum0, vl16);
                    __riscv_vse32_v_f32m4(outptr0 + out_hstep, _sum1, vl16);
                    outptr0 += 16;
                }
            }
            else
            {
                __riscv_vse32_v_f32m4(outptr, _sum0, vl16);
                __riscv_vse32_v_f32m4(outptr + 16, _sum1, vl16);
            }

            outptr += 16 * 2;
        }
        for (; jj + 7 < max_jj; jj += 8)
        {
            vfloat32m2_t _sum0;
            vfloat32m2_t _sum1;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m2(pC[0], vl8);
                        _sum1 = _sum0;
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m2(pC[0], vl8);
                        _sum1 = __riscv_vfmv_v_f_f32m2(pC[1], vl8);
                    }
                    if (broadcast_type_C == 3)
                    {
                        vfloat32m2x2_t _s0 = __riscv_vlseg2e32_v_f32m2x2(pC, vl8);
                        _sum0 = __riscv_vget_v_f32m2x2_f32m2(_s0, 0);
                        _sum1 = __riscv_vget_v_f32m2x2_f32m2(_s0, 1);
                        pC += 8 * 2;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vle32_v_f32m2(pC, vl8);
                        _sum1 = _sum0;
                        pC += 8;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m2(0.f, vl8);
                    _sum1 = __riscv_vfmv_v_f_f32m2(0.f, vl8);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m2(outptr, vl8);
                _sum1 = __riscv_vle32_v_f32m2(outptr + 8, vl8);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m2_t _pB = __riscv_vle32_v_f32m2(pB, vl8);

                _sum0 = __riscv_vfmacc_vf_f32m2(_sum0, pA[0], _pB, vl8);
                _sum1 = __riscv_vfmacc_vf_f32m2(_sum1, pA[1], _pB, vl8);

                pA += 2;
                pB += 8;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    __riscv_vse32_v_f32m2(outptr0, _sum0, vl8);
                    __riscv_vse32_v_f32m2(outptr0 + out_hstep, _sum1, vl8);
                    outptr0 += 8;
                }
            }
            else
            {
                __riscv_vse32_v_f32m2(outptr, _sum0, vl8);
                __riscv_vse32_v_f32m2(outptr + 8, _sum1, vl8);
            }

            outptr += 8 * 2;
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            vfloat32m1_t _sum0;
            vfloat32m1_t _sum1;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl4);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[0], vl4);
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum0 = __riscv_vfmv_v_f_f32m1(pC[0], vl4);
                        _sum1 = __riscv_vfmv_v_f_f32m1(pC[1], vl4);
                    }
                    if (broadcast_type_C == 3)
                    {
                        vfloat32m1x2_t _s0 = __riscv_vlseg2e32_v_f32m1x2(pC, vl4);
                        _sum0 = __riscv_vget_v_f32m1x2_f32m1(_s0, 0);
                        _sum1 = __riscv_vget_v_f32m1x2_f32m1(_s0, 1);
                        pC += 4 * 2;
                    }
                    if (broadcast_type_C == 4)
                    {
                        _sum0 = __riscv_vle32_v_f32m1(pC, vl4);
                        _sum1 = _sum0;
                        pC += 4;
                    }
                }
                else
                {
                    _sum0 = __riscv_vfmv_v_f_f32m1(0.f, vl4);
                    _sum1 = __riscv_vfmv_v_f_f32m1(0.f, vl4);
                }
            }
            else
            {
                _sum0 = __riscv_vle32_v_f32m1(outptr, vl4);
                _sum1 = __riscv_vle32_v_f32m1(outptr + 4, vl4);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pB = __riscv_vle32_v_f32m1(pB, vl4);

                _sum0 = __riscv_vfmacc_vf_f32m1(_sum0, pA[0], _pB, vl4);
                _sum1 = __riscv_vfmacc_vf_f32m1(_sum1, pA[1], _pB, vl4);

                pA += 2;
                pB += 4;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum0, vl4);
                    __riscv_vse32_v_f32m1(outptr0 + out_hstep, _sum1, vl4);
                    outptr0 += 4;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum0, vl4);
                __riscv_vse32_v_f32m1(outptr + 4, _sum1, vl4);
            }

            outptr += 4 * 2;
        }
#endif // __riscv_vector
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

                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        sum00 = pC[0];
                        sum01 = pC[0];
                        sum10 = pC[0];
                        sum11 = pC[0];
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        sum00 = pC[0];
                        sum01 = pC[1];
                        sum10 = pC[0];
                        sum11 = pC[1];
                    }
                    if (broadcast_type_C == 3)
                    {
                        sum00 = pC[0];
                        sum01 = pC[1];
                        sum10 = pC[2];
                        sum11 = pC[3];
                        pC += 4;
                    }
                    if (broadcast_type_C == 4)
                    {
                        sum00 = pC[0];
                        sum01 = pC[0];
                        sum10 = pC[1];
                        sum11 = pC[1];
                        pC += 2;
                    }
                }
            }
            else
            {
                sum00 = outptr[0];
                sum10 = outptr[1];
                sum01 = outptr[2];
                sum11 = outptr[3];
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                sum00 += pA[0] * pB[0];
                sum01 += pA[1] * pB[0];
                sum10 += pA[0] * pB[1];
                sum11 += pA[1] * pB[1];
                pA += 2;
                pB += 2;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    outptr0[0] = sum00;
                    outptr0[1] = sum10;
                    outptr0[out_hstep] = sum01;
                    outptr0[out_hstep + 1] = sum11;
                    outptr0 += 2;
                }
            }
            else
            {
                outptr[0] = sum00;
                outptr[1] = sum10;
                outptr[2] = sum01;
                outptr[3] = sum11;
            }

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

                if (pC)
                {
                    if (broadcast_type_C == 0)
                    {
                        sum0 = pC[0];
                        sum1 = pC[0];
                    }
                    if (broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        sum0 = pC[0];
                        sum1 = pC[1];
                    }
                    if (broadcast_type_C == 3)
                    {
                        sum0 = pC[0];
                        sum1 = pC[1];
                        pC += 2;
                    }
                    if (broadcast_type_C == 4)
                    {
                        sum0 = pC[0];
                        sum1 = pC[0];
                        pC += 1;
                    }
                }
            }
            else
            {
                sum0 = outptr[0];
                sum1 = outptr[1];
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                sum0 += pA[0] * pB[0];
                sum1 += pA[1] * pB[0];
                pA += 2;
                pB += 1;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    outptr0[0] = sum0;
                    outptr0[out_hstep] = sum1;
                    outptr0++;
                }
            }
            else
            {
                outptr[0] = sum0;
                outptr[1] = sum1;
            }

            outptr += 2;
        }

        pAT += max_kk * 2;
    }
    for (; ii < max_ii; ii += 1)
    {
        float* outptr0 = (float*)top_blob + (i + ii) * out_hstep + j;

        const float* pB = pBT;

        if (pC)
        {
            if (broadcast_type_C == 1 || broadcast_type_C == 2)
            {
                pC = (const float*)CT_tile + i + ii;
            }
            if (broadcast_type_C == 4)
            {
                pC = (const float*)CT_tile + j;
            }
        }

        int jj = 0;
#if __riscv_vector
        for (; jj + 15 < max_jj; jj += 16)
        {
            vfloat32m4_t _sum;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0 || broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum = __riscv_vfmv_v_f_f32m4(pC[0], vl16);
                    }
                    if (broadcast_type_C == 3 || broadcast_type_C == 4)
                    {
                        _sum = __riscv_vle32_v_f32m4(pC, vl16);
                        pC += 16;
                    }
                }
                else
                {
                    _sum = __riscv_vfmv_v_f_f32m4(0.f, vl16);
                }
            }
            else
            {
                _sum = __riscv_vle32_v_f32m4(outptr, vl16);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m4_t _pB = __riscv_vle32_v_f32m4(pB, vl16);

                _sum = __riscv_vfmacc_vf_f32m4(_sum, pA[0], _pB, vl16);

                pA += 1;
                pB += 16;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    __riscv_vse32_v_f32m4(outptr0, _sum, vl16);
                    outptr0 += 16;
                }
            }
            else
            {
                __riscv_vse32_v_f32m4(outptr, _sum, vl16);
            }

            outptr += 16;
        }
        for (; jj + 7 < max_jj; jj += 8)
        {
            vfloat32m2_t _sum;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0 || broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum = __riscv_vfmv_v_f_f32m2(pC[0], vl8);
                    }
                    if (broadcast_type_C == 3 || broadcast_type_C == 4)
                    {
                        _sum = __riscv_vle32_v_f32m2(pC, vl8);
                        pC += 8;
                    }
                }
                else
                {
                    _sum = __riscv_vfmv_v_f_f32m2(0.f, vl8);
                }
            }
            else
            {
                _sum = __riscv_vle32_v_f32m2(outptr, vl8);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m2_t _pB = __riscv_vle32_v_f32m2(pB, vl8);

                _sum = __riscv_vfmacc_vf_f32m2(_sum, pA[0], _pB, vl8);

                pA += 1;
                pB += 8;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    __riscv_vse32_v_f32m2(outptr0, _sum, vl8);
                    outptr0 += 8;
                }
            }
            else
            {
                __riscv_vse32_v_f32m2(outptr, _sum, vl8);
            }

            outptr += 8;
        }
        for (; jj + 3 < max_jj; jj += 4)
        {
            vfloat32m1_t _sum;

            if (k == 0)
            {
                if (pC)
                {
                    if (broadcast_type_C == 0 || broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        _sum = __riscv_vfmv_v_f_f32m1(pC[0], vl4);
                    }
                    if (broadcast_type_C == 3 || broadcast_type_C == 4)
                    {
                        _sum = __riscv_vle32_v_f32m1(pC, vl4);
                        pC += 4;
                    }
                }
                else
                {
                    _sum = __riscv_vfmv_v_f_f32m1(0.f, vl4);
                }
            }
            else
            {
                _sum = __riscv_vle32_v_f32m1(outptr, vl4);
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                vfloat32m1_t _pB = __riscv_vle32_v_f32m1(pB, vl4);

                _sum = __riscv_vfmacc_vf_f32m1(_sum, pA[0], _pB, vl4);

                pA += 1;
                pB += 4;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    __riscv_vse32_v_f32m1(outptr0, _sum, vl4);
                    outptr0 += 4;
                }
            }
            else
            {
                __riscv_vse32_v_f32m1(outptr, _sum, vl4);
            }

            outptr += 4;
        }
#endif // __riscv_vector
        for (; jj + 1 < max_jj; jj += 2)
        {
            float sum0;
            float sum1;

            if (k == 0)
            {
                sum0 = 0.f;
                sum1 = 0.f;

                if (pC)
                {
                    if (broadcast_type_C == 0 || broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        sum0 = pC[0];
                        sum1 = pC[0];
                    }
                    if (broadcast_type_C == 3 || broadcast_type_C == 4)
                    {
                        sum0 = pC[0];
                        sum1 = pC[1];
                        pC += 2;
                    }
                }
            }
            else
            {
                sum0 = outptr[0];
                sum1 = outptr[1];
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                sum0 += pA[0] * pB[0];
                sum1 += pA[0] * pB[1];

                pA += 1;
                pB += 2;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    outptr0[0] = sum0;
                    outptr0[1] = sum1;
                    outptr0 += 2;
                }
            }
            else
            {
                outptr[0] = sum0;
                outptr[1] = sum1;
            }

            outptr += 2;
        }
        for (; jj < max_jj; jj += 1)
        {
            float sum;

            if (k == 0)
            {
                sum = 0.f;

                if (pC)
                {
                    if (broadcast_type_C == 0 || broadcast_type_C == 1 || broadcast_type_C == 2)
                    {
                        sum = pC[0];
                    }
                    if (broadcast_type_C == 3 || broadcast_type_C == 4)
                    {
                        sum = pC[0];
                        pC += 1;
                    }
                }
            }
            else
            {
                sum = outptr[0];
            }

            const float* pA = pAT;
            int kk = 0;
            for (; kk < max_kk; kk += 1)
            {
                sum += pA[0] * pB[0];
                pA += 1;
                pB += 1;
            }

            if (k_end)
            {
                // if (out_elempack == 1)
                {
                    outptr0[0] = sum;
                    outptr0++;
                }
            }
            else
            {
                outptr[0] = sum;
            }

            outptr += 1;
        }

        pAT += max_kk;
    }
}

static void get_optimal_tile_mnk(int M, int N, int K, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int& TILE_M, int& TILE_N, int& TILE_K, int nT)
{
    // resolve optimal tile size from cache size
    const size_t l2_cache_size = get_cpu_level2_cache_size();

    if (nT == 0)
        nT = get_physical_big_cpu_count();

    int tile_size = (int)sqrtf((float)l2_cache_size / 3 / sizeof(float));

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    const int packn_n = 16;
#else
    const int packn = 4;
    const int packn_n = 4;
#endif

    TILE_M = std::max(packn, tile_size / packn * packn);
    TILE_N = std::max(packn_n, tile_size / packn_n * packn_n);
    TILE_K = std::max(packn, tile_size / packn * packn);

    if (K > 0)
    {
        int nn_K = (K + TILE_K - 1) / TILE_K;
        TILE_K = std::min(TILE_K, ((K + nn_K - 1) / nn_K + (packn - 1)) / packn * packn);

        if (nn_K == 1)
        {
            tile_size = (int)((float)l2_cache_size / 2 / sizeof(float) / TILE_K);
            TILE_M = std::max(packn, tile_size / packn * packn);
            TILE_N = std::max(packn_n, tile_size / packn_n * packn_n);
        }
    }

    TILE_M *= std::min(nT, get_physical_cpu_count());

    if (M > 0)
    {
        int nn_M = (M + TILE_M - 1) / TILE_M;
        TILE_M = std::min(TILE_M, ((M + nn_M - 1) / nn_M + (packn - 1)) / packn * packn);
    }

    if (N > 0)
    {
        int nn_N = (N + TILE_N - 1) / TILE_N;
        TILE_N = std::min(TILE_N, ((N + nn_N - 1) / nn_N + (packn_n - 1)) / packn_n * packn_n);
    }

    if (nT > 1)
    {
        TILE_M = std::min(TILE_M, (std::max(1, TILE_M / nT) + (packn - 1)) / packn * packn);
    }

    // always take constant TILE_M/N/K value when provided
    if (constant_TILE_M > 0)
    {
        TILE_M = (constant_TILE_M + (packn - 1)) / packn * packn;
    }

    if (constant_TILE_N > 0)
    {
        TILE_N = (constant_TILE_N + (packn_n - 1)) / packn_n * packn_n;
    }

    if (constant_TILE_K > 0)
    {
        TILE_K = (constant_TILE_K + (packn - 1)) / packn * packn;
    }
}

static int gemm_riscv(const Mat& A, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int transA, int transB, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;

    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);
    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;
    int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, (K + TILE_K - 1) / TILE_K, (N + TILE_N - 1) / TILE_N, 4u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;

    // pack B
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
            pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
        }
        else
        {
            transpose_pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
        }
    }

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, (M + TILE_M - 1) / TILE_M, 4u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;

        // pack A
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
                transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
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

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min((N - j), TILE_N);

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
                topT_tile = topT.channel(get_omp_thread_num());

            if (broadcast_type_C == 3)
            {
                pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);
            }

            const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                bool k_end = !output_transpose && k + TILE_K >= K;
                gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end);
            }

            if (output_transpose)
            {
                transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
            }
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

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
                topT_tile = topT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);
                }

                const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);

                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                        {
                            transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                        }
                        else
                        {
                            pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                        }
                    }

                    bool k_end = !output_transpose && k + TILE_K >= K;
                    gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end);
                }

                if (output_transpose)
                {
                    transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
                }
            }
        }
    }

    return 0;
}

static int gemm_AT_riscv(const Mat& AT, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int K, int transB, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;
    int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, (K + TILE_K - 1) / TILE_K, (N + TILE_N - 1) / TILE_N, 4u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;

    // pack B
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
            pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
        }
        else
        {
            transpose_pack_B_tile(B, BT_tile, j, max_jj, k, max_kk);
        }
    }

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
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

        Mat topT_tile;
        if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
            topT_tile = topT.channel(get_omp_thread_num());

        if (broadcast_type_C == 3)
        {
            pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);
        }

        const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min((K - k), TILE_K);

            // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);
            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            bool k_end = !output_transpose && k + TILE_K >= K;
            gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end);
        }

        if (output_transpose)
        {
            transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
        }
    }

    return 0;
}

static int gemm_BT_riscv(const Mat& A, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K, int transA, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;
    int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, (M + TILE_M - 1) / TILE_M, 4u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;

        // pack A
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
                transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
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

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min((N - j), TILE_N);

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
                topT_tile = topT.channel(get_omp_thread_num());

            if (broadcast_type_C == 3)
            {
                pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);
            }

            const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                bool k_end = !output_transpose && k + TILE_K >= K;

                gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end);
            }

            if (output_transpose)
            {
                transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
            }
        }
    }
    else
    {
        Mat ATX(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, nT, 4u, opt.workspace_allocator);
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

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
                topT_tile = topT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);
                }

                const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);

                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                        {
                            transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                        }
                        else
                        {
                            pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
                        }
                    }

                    bool k_end = !output_transpose && k + TILE_K >= K;

                    gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end);
                }

                if (output_transpose)
                {
                    transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
                }
            }
        }
    }

    return 0;
}

static int gemm_AT_BT_riscv(const Mat& AT, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int N, int K, int output_transpose, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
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

        Mat topT_tile;
        if (K > TILE_K || broadcast_type_C == 3 || output_transpose)
            topT_tile = topT.channel(get_omp_thread_num());

        if (broadcast_type_C == 3)
        {
            pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);
        }

        const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min((K - k), TILE_K);

            // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            bool k_end = !output_transpose && k + TILE_K >= K;

            gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end);
        }

        if (output_transpose)
        {
            transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
        }
    }

    return 0;
}

int Gemm_riscv::create_pipeline(const Option& opt)
{
#if NCNN_WEIGHT_QUANT
    if (is_k_quant() || weight_group_size)
    {
        // keep the codes packed and decode one tile at a time
        CT_data = C_data;
        BT_data = B_data;
        BT_data_descales = B_data_descales;
        if (weight_group_size && !weight_scale_fp32)
        {
            // one table of 16 levels for each fp8 e4m3 scale
            BT_data_codebook.create(16, 256, (size_t)1u);
            if (BT_data_codebook.empty())
                return -100;

            for (int g = 0; g < 256; g++)
            {
                const int e = (g >> 3) & 15;
                const int m = g & 7;
                const float v = e == 0 ? m * (1.f / 512) : (8 + m) * (1 << e) * (1.f / 1024);
                const float scale = g & 128 ? -v : v;
                signed char* ptr = BT_data_codebook.row<signed char>(g);
                for (int i = 0; i < 16; i++)
                    ptr[i] = (signed char)nearbyintf(std::max(-127.f, std::min(127.f, B_data_codebook[i] * scale)));
            }
        }
        else
        {
            BT_data_codebook = B_data_codebook;
        }

        if (opt.lightmode)
        {
            B_data.release();
            B_data_descales.release();
            B_data_codebook.release();
        }

        return 0;
    }

    if (weight_bits)
    {
        support_bf16_storage = false;

        if (use_wq_int8(opt))
            return create_pipeline_wq_int8(opt);

        return create_pipeline_wq_fp32(opt);
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    if (quantize_term)
    {
        support_packing = false;
        support_fp16_storage = false;
        support_bf16_storage = false;
        return 0;
    }
#endif

#if NCNN_ZFH
    if (support_fp16_storage && opt.use_fp16_storage)
    {
        if (opt.use_fp16_arithmetic)
            return create_pipeline_fp16sa(opt);

        return create_pipeline_fp16s(opt);
    }
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage)
    {
        return create_pipeline_bf16s(opt);
    }
#endif

    if (constantA)
    {
        const int M = constantM;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk(M, 0, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_M = (M + TILE_M - 1) / TILE_M;

        AT_data.create(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, (M + TILE_M - 1) / TILE_M, 4u, (Allocator*)0);
        if (AT_data.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppj = 0; ppj < nn_M; ppj++)
        {
            const int i = ppj * TILE_M;

            for (int k = 0; k < K; k += TILE_K)
            {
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

        if (opt.lightmode)
            A_data.release();
    }

    if (constantB)
    {
        const int N = constantN;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_N = (N + TILE_N - 1) / TILE_N;

        BT_data.create(TILE_K * TILE_N, (K + TILE_K - 1) / TILE_K, (N + TILE_N - 1) / TILE_N, 4u, (Allocator*)0);
        if (BT_data.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppj = 0; ppj < nn_N; ppj++)
        {
            const int j = ppj * TILE_N;

            for (int k = 0; k < K; k += TILE_K)
            {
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

        if (opt.lightmode)
            B_data.release();
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        CT_data = C_data;

#if __riscv_vector
        const int packn = csrr_vlenb() / 4;

        if (constant_broadcast_type_C == 3 && opt.use_packing_layout)
        {
            int C_elempack = constantM % packn == 0 ? packn : 1;
            convert_packing(C_data, CT_data, C_elempack, opt);
            if (CT_data.empty())
                return -100;
        }
#endif // __riscv_vector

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

        if (opt.lightmode)
            C_data.release();
    }

    if (constantA || constantB || constantC)
    {
        nT = opt.num_threads;
    }

    return 0;
}

int Gemm_riscv::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
#if NCNN_WEIGHT_QUANT
    if (weight_bits)
    {
        if (use_wq_int8(opt))
            return forward_wq_int8(bottom_blobs, top_blobs, opt);

        return forward_wq_fp32(bottom_blobs, top_blobs, opt);
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    if (quantize_term)
    {
        return Gemm::forward_int8(bottom_blobs, top_blobs, opt);
    }
#endif

#if NCNN_ZFH || NCNN_BF16
    const Mat& bottom_blob = constantA ? AT_data : bottom_blobs[0];
    int elembits = bottom_blob.elembits();
#endif
#if NCNN_ZFH
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_fp16sa(bottom_blobs, top_blobs, opt);

        return forward_fp16s(bottom_blobs, top_blobs, opt);
    }
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
    {
        return forward_bf16s(bottom_blobs, top_blobs, opt);
    }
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
            if (C.dims == 1 && C.w == 1)
            {
                // scalar
                broadcast_type_C = 0;
            }
            if (C.dims == 1 && C.w * C.elempack == M)
            {
                // M
                // auto broadcast from h to w is the ncnn-style convention
                broadcast_type_C = 1;
            }
            if (C.dims == 1 && C.w * C.elempack == N)
            {
                // N
                broadcast_type_C = 4;
            }
            if (C.dims == 2 && C.w == 1 && C.h * C.elempack == M)
            {
                // Mx1
                broadcast_type_C = 2;
            }
            if (C.dims == 2 && C.w == N && C.h * C.elempack == M)
            {
                // MxN
                broadcast_type_C = 3;
            }
            if (C.dims == 2 && C.w == N && C.h * C.elempack == 1)
            {
                // 1xN
                broadcast_type_C = 4;
            }

            // pre-multiply C with beta
            if (beta != 1.f)
            {
                Mat CT_data;
                CT_data.create_like(C, opt.workspace_allocator);
                if (CT_data.empty())
                    return -100;

                const int size = C.total() * C.elempack;
                for (int i = 0; i < size; i++)
                {
                    CT_data[i] = C[i] * beta;
                }

                C = CT_data;
            }
        }
    }

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#endif

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        int outh = output_transpose ? N : M;
        out_elempack = outh % packn == 0 ? packn : 1;
    }
#endif // __riscv_vector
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
        ret = gemm_AT_BT_riscv(AT_data, BT_data, C, top_blob, broadcast_type_C, constantM, constantN, constantK, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        ret = gemm_AT_riscv(AT_data, B, C, top_blob, broadcast_type_C, constantM, constantK, transB, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        ret = gemm_BT_riscv(A, BT_data, C, top_blob, broadcast_type_C, constantN, constantK, transA, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else
    {
        const Mat& A = bottom_blobs[0];
        const Mat& B = bottom_blobs[1];
        ret = gemm_riscv(A, B, C, top_blob, broadcast_type_C, transA, transB, output_transpose, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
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

#if NCNN_WEIGHT_QUANT
#include "gemm_wq_int8.h"
#include "gemm_wq_int4.h"
#include "gemm_int4s.h"
#include "gemm_int6s.h"
#include "gemm_int8s.h"

static void convrot_A_tile(const Mat& A, Mat& A_tile, int i, int max_ii, int k, int max_kk, int transA, int group)
{
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
    const float* ptrA = (const float*)A + (transA ? k * A_hstep + i : i * A_hstep + k);

    for (int ii = 0; ii < max_ii; ii++)
    {
        float* ptr = A_tile.row(ii);
        if (transA)
        {
#if __riscv_vector
            for (int kk = 0; kk < max_kk;)
            {
                const size_t vl = __riscv_vsetvl_e32m1(max_kk - kk);
                vfloat32m1_t _a = __riscv_vlse32_v_f32m1(ptrA + kk * A_hstep + ii, A_hstep * sizeof(float), vl);
                __riscv_vse32_v_f32m1(ptr + kk, _a, vl);
                kk += vl;
            }
#else
            for (int kk = 0; kk < max_kk; kk++)
                ptr[kk] = ptrA[kk * A_hstep + ii];
#endif // __riscv_vector
        }

        const float* src = transA ? ptr : ptrA + ii * A_hstep;
        for (int kk = 0; kk < max_kk; kk += 4)
        {
            const float a = src[kk];
            const float b = src[kk + 1];
            const float c = src[kk + 2];
            const float d = src[kk + 3];
            const float sum = (a + b + c + d) * 0.5f;
            ptr[kk] = sum - d;
            ptr[kk + 1] = sum - c;
            ptr[kk + 2] = sum - b;
            ptr[kk + 3] = sum - a;
        }

#if __riscv_vector
        for (int stride = 4; stride < group; stride *= 4)
        {
            for (int kk = 0; kk < max_kk; kk += stride * 4)
            {
                for (int j = 0; j < stride;)
                {
                    const size_t vl = __riscv_vsetvl_e32m1(stride - j);
                    float* p = ptr + kk + j;
                    vfloat32m1_t _a = __riscv_vle32_v_f32m1(p, vl);
                    vfloat32m1_t _b = __riscv_vle32_v_f32m1(p + stride, vl);
                    vfloat32m1_t _c = __riscv_vle32_v_f32m1(p + stride * 2, vl);
                    vfloat32m1_t _d = __riscv_vle32_v_f32m1(p + stride * 3, vl);
                    vfloat32m1_t _sum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(_a, _b, vl), __riscv_vfadd_vv_f32m1(_c, _d, vl), vl);
                    _sum = __riscv_vfmul_vf_f32m1(_sum, 0.5f, vl);
                    __riscv_vse32_v_f32m1(p, __riscv_vfsub_vv_f32m1(_sum, _d, vl), vl);
                    __riscv_vse32_v_f32m1(p + stride, __riscv_vfsub_vv_f32m1(_sum, _c, vl), vl);
                    __riscv_vse32_v_f32m1(p + stride * 2, __riscv_vfsub_vv_f32m1(_sum, _b, vl), vl);
                    __riscv_vse32_v_f32m1(p + stride * 3, __riscv_vfsub_vv_f32m1(_sum, _a, vl), vl);
                    j += vl;
                }
            }
        }
#else
        for (int stride = 4; stride < group; stride *= 4)
        {
            for (int kk = 0; kk < max_kk; kk += stride * 4)
            {
                for (int j = 0; j < stride; j++)
                {
                    float* p = ptr + kk + j;
                    const float a = p[0];
                    const float b = p[stride];
                    const float c = p[stride * 2];
                    const float d = p[stride * 3];
                    const float sum = (a + b + c + d) * 0.5f;
                    p[0] = sum - d;
                    p[stride] = sum - c;
                    p[stride * 2] = sum - b;
                    p[stride * 3] = sum - a;
                }
            }
        }
#endif // __riscv_vector
    }
}

static void get_optimal_tile_mnk_wq_fp32(int M, int N, int K, int block_size, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int& TILE_M, int& TILE_N, int& TILE_K, int nT)
{
    get_optimal_tile_mnk(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    if (constant_TILE_K == 0 && block_size < K)
        TILE_K = std::max(block_size, TILE_K / block_size * block_size);

    // keep N tiles aligned with the packed B columns
    const int max_jj = constant_TILE_N > 0 ? std::min(TILE_N, N) : N;
    int tile_n = std::min(max_jj, 2);
#if __riscv_vector
    if (max_jj >= 4)
        tile_n = 4;
    if (max_jj >= 8)
        tile_n = 8;
    if (max_jj >= 16)
        tile_n = 16;
#endif // __riscv_vector

    if (M == 0)
    {
        // keep fixed N tile boundaries when packing B with a tail
        TILE_N = max_jj == N || max_jj % tile_n == 0 ? tile_n : max_jj;
        return;
    }

    if (constant_TILE_N > 0)
        return;

    TILE_N = std::max(tile_n, TILE_N / tile_n * tile_n);
    if ((N + TILE_N - 1) / TILE_N < nT)
    {
        const int n_per_thread = (N + nT - 1) / nT;
        TILE_N = std::min(TILE_N, (n_per_thread + tile_n - 1) / tile_n * tile_n);
    }
}

int Gemm_riscv::create_pipeline_wq_fp32(const Option& opt)
{
    const int N = constantN;
    const int K = constantK;
    const int block_size = weight_block_size ? weight_block_size : K;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_wq_fp32(0, N, K, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

    const int block_count = (K - 1) / block_size + 1;
    BT_data.create(B_data.w, N, (size_t)1u);
    BT_data_descales.create(block_count, N);
    if (BT_data.empty() || BT_data_descales.empty())
    {
        // reset the shape so create() can retry after allocation failure
        BT_data.release();
        BT_data_descales.release();
        return -100;
    }

    const Mat& B_scales = weight_scale_type == 0 ? B_data_quantize_scales : B_data_descales;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        const int j = ppj * TILE_N;
        const int max_jj = std::min(N - j, TILE_N);

        if (weight_bits == 4)
            pack_B_tile_int4s(B_data, B_scales, BT_data, BT_data_descales, j, max_jj, K, weight_scale_type);
        else if (weight_bits == 6)
            pack_B_tile_int6s(B_data, B_scales, BT_data, BT_data_descales, j, max_jj, K);
        else
            pack_B_tile_int8s(B_data, B_scales, BT_data, BT_data_descales, j, max_jj, K, weight_scale_type);
    }

    // pre-multiply constant C with beta
    if (constantC && constant_broadcast_type_C != -1)
    {
        if (beta == 1.f)
        {
            CT_data = C_data;
        }
        else
        {
            Mat C2;
            C2.create_like(C_data);
            if (C2.empty())
                return -100;

            const int size = C_data.w * C_data.h;
            for (int i = 0; i < size; i++)
                C2[i] = C_data[i] * beta;

            CT_data = C2;
        }

        if (opt.lightmode)
            C_data.release();
    }

    if (opt.lightmode)
    {
        B_data.release();
        B_data_quantize_scales.release();
        B_data_descales.release();
    }

    return 0;
}

static inline void unpack_B_codebook(const unsigned char* ptr, const Mat& rel_scales, const Mat& codebook, signed char* outptr, int j, int k, int size, int group_size)
{
    while (size > 0)
    {
        const int g = k / group_size;
        const int n = std::min(size, group_size - k % group_size);
        if (rel_scales.elemsize == 1u)
        {
            const signed char* table = codebook.row<const signed char>(rel_scales.row<const unsigned char>(j)[g]);
            int i = 0;
#if __riscv_vector
            for (; i + 15 < n; i += 16)
            {
                const size_t vl = 16;
                vuint8m1_t _index = __riscv_vsrl_vx_u8m1(__riscv_vreinterpret_v_i8m1_u8m1(load_int4(ptr, vl)), 4, vl);
                vint8m1_t _table = __riscv_vle8_v_i8m1(table, vl);
                __riscv_vse8_v_i8m1(outptr, __riscv_vrgather_vv_i8m1(_table, _index, vl), vl);
                ptr += 8;
                outptr += 16;
            }
#endif
            for (; i < n; i += 2)
            {
                const int v = *ptr++;
                *outptr++ = table[v & 15];
                *outptr++ = table[v >> 4];
            }
        }
        else
        {
            const float scale = rel_scales.row(j)[g];
            for (int i = 0; i < n; i += 2)
            {
                const int v = *ptr++;
                *outptr++ = (signed char)nearbyintf(std::max(-127.f, std::min(127.f, codebook[v & 15] * scale)));
                *outptr++ = (signed char)nearbyintf(std::max(-127.f, std::min(127.f, codebook[v >> 4] * scale)));
            }
        }
        k += n;
        size -= n;
    }
}

static void dequantize_B_tile_wq(const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& codebook, Mat& B_tile, int j, int max_jj, int k, int max_kk, int K, int weight_bits)
{
    for (int jj = 0; jj < max_jj; jj++)
    {
        const unsigned char* ptr = B.row<const unsigned char>(j + jj) + (size_t)k * weight_bits / 8;
        const float* descales = B_descales.row(j + jj);
        float* outptr = B_tile.row(jj);
        if (!codebook.empty())
        {
            const int group_size = K / B_rel_scales.w;
            for (int kk = 0; kk < max_kk; kk += 256)
            {
                const int size = std::min(256, max_kk - kk);
                signed char b[256];
                unpack_B_codebook(ptr + kk / 2, B_rel_scales, codebook, b, j + jj, k + kk, size, group_size);
                for (int t = 0; t < size; t++)
                    outptr[kk + t] = b[t] * descales[0];
            }
        }
        else if (weight_bits == 4)
        {
            const unsigned char* scales = B_rel_scales.row<const unsigned char>(j + jj) + k / 16;
            for (int kk = 0; kk < max_kk; kk += 32)
            {
                const int g = (k + kk) / 256;
                const float d = descales[g * 2] * scales[0];
                const float m = descales[g * 2 + 1] * scales[1];
                scales += 2;
                for (int t = 0; t < 32; t += 2)
                {
                    const int v = *ptr++;
                    outptr[t] = (v & 15) * d - m;
                    outptr[t + 1] = (v >> 4) * d - m;
                }
                outptr += 32;
            }
        }
        else
        {
            const signed char* scales = B_rel_scales.row<const signed char>(j + jj) + k / 16;
            for (int kk = 0; kk < max_kk; kk += 16)
            {
                const float d = descales[(k + kk) / 256] * *scales++;
                for (int t = 0; t < 16; t += 4)
                {
                    const uint32_t v = unpack_int6x4(ptr);
                    outptr[t] = (signed char)v * d;
                    outptr[t + 1] = (signed char)(v >> 8) * d;
                    outptr[t + 2] = (signed char)(v >> 16) * d;
                    outptr[t + 3] = (signed char)(v >> 24) * d;
                    ptr += 3;
                }
                outptr += 16;
            }
        }
    }
}

static int gemm_BT_riscv_wq_fp32(const Mat& A, const Mat& BT, const Mat& BT_descales, const Mat& B_rel_scales, const Mat& codebook, const Mat& input_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K,
                                 int transA, int rotation, int output_transpose, float alpha, int weight_bits, int block_size, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int nT = opt.num_threads;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_wq_fp32(M, N, K, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    if (!B_rel_scales.empty())
    {
        const int group = rotation ? std::max(16, rotation) : block_size;
        TILE_K = std::max(group, TILE_K / group * group);
    }
    else if (rotation)
        TILE_K = std::max(rotation, TILE_K / rotation * rotation);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;
    const int nT_B = std::min(nT, nn_N);

    const int tile_m = std::min(M, TILE_M);
    const int tile_n = std::min(N, TILE_N);
    const int tile_k = std::min(K, TILE_K);
    Mat AT(tile_m * tile_k, nn_K, nn_M, (size_t)4u, opt.workspace_allocator);
    Mat BT_dequantized(tile_n * tile_k, 1, nT_B, (size_t)4u, opt.workspace_allocator);
    Mat B_unpacked;
    if (!B_rel_scales.empty())
    {
        B_unpacked.create((int)tile_k, (int)tile_n, nT_B, (size_t)4u, opt.workspace_allocator);
        if (B_unpacked.empty())
            return -100;
    }
    if (AT.empty() || BT_dequantized.empty())
        return -100;

    const bool need_topT = nn_K > 1 || broadcast_type_C == 3 || output_transpose;
    Mat topT;
    if (need_topT)
    {
        topT.create(tile_n * tile_m, nn_K == 1 ? 1 : nn_M, nT_B, (size_t)4u, opt.workspace_allocator);
        if (topT.empty())
            return -100;
    }

    const int nn_MK = nn_M * nn_K;
    const int nT_A = nn_MK < nT ? 1 : nT;
    const float* scales = input_scales;
    Mat A_tiles;
    if (rotation || scales)
    {
        A_tiles.create(tile_k, tile_m, nT_A, (size_t)4u, opt.workspace_allocator);
        if (A_tiles.empty())
            return -100;
    }

    #pragma omp parallel for num_threads(nT_A)
    for (int ppik = 0; ppik < nn_MK; ppik++)
    {
        const int ppi = ppik / nn_K;
        const int ppk = ppik % nn_K;
        const int i = ppi * TILE_M;
        const int k = ppk * TILE_K;
        const int max_ii = std::min(M - i, TILE_M);
        const int max_kk = std::min(K - k, TILE_K);

        Mat AT_tile = AT.channel(ppi).row_range(ppk, 1);

        if (rotation || scales)
        {
            Mat A_tile = A_tiles.channel(get_omp_thread_num());
            if (rotation)
            {
                convrot_A_tile(A, A_tile, i, max_ii, k, max_kk, transA, rotation);
            }
            else
            {
                const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
                const size_t A_mstep = transA ? 1 : A_hstep;
                const size_t A_kstep = transA ? A_hstep : 1;
                const float* ptrA = (const float*)A + i * A_mstep + k * A_kstep;
                for (int ii = 0; ii < max_ii; ii++)
                {
                    const float* ptr = ptrA + ii * A_mstep;
                    float* outptr = A_tile.row(ii);
                    for (int kk = 0; kk < max_kk; kk++)
                        outptr[kk] = ptr[kk * A_kstep] * scales[k + kk];
                }
            }
            pack_A_tile(A_tile, AT_tile, 0, max_ii, 0, max_kk);
            continue;
        }

        if (transA)
            transpose_pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
        else
            pack_A_tile(A, AT_tile, i, max_ii, k, max_kk);
    }

    #pragma omp parallel for num_threads(nT_B)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        const int j = ppj * TILE_N;
        const int max_jj = std::min(N - j, TILE_N);
        const int tid = get_omp_thread_num();
        Mat BT_tile = BT_dequantized.channel(tid);
        Mat topT_tiles;
        if (need_topT)
            topT_tiles = topT.channel(tid);

        for (int ppk = 0; ppk < nn_K; ppk++)
        {
            const int k = ppk * TILE_K;
            const int max_kk = std::min(K - k, TILE_K);
            const bool k_end = ppk + 1 == nn_K;

            if (!B_rel_scales.empty())
            {
                Mat B_tile = B_unpacked.channel(tid);
                dequantize_B_tile_wq(BT, BT_descales, B_rel_scales, codebook, B_tile, j, max_jj, k, max_kk, K, weight_bits);
                pack_B_tile(B_tile, BT_tile, 0, max_jj, 0, max_kk);
            }
            else if (weight_bits == 4)
                dequantize_B_tile_int4s(BT, BT_descales, BT_tile, j, max_jj, k, max_kk, block_size);
            else if (weight_bits == 6)
                dequantize_B_tile_int6s(BT, BT_descales, BT_tile, j, max_jj, k, max_kk, block_size);
            else
                dequantize_B_tile_int8s(BT, BT_descales, BT_tile, j, max_jj, k, max_kk, block_size);

            for (int ppi = 0; ppi < nn_M; ppi++)
            {
                const int i = ppi * TILE_M;
                const int max_ii = std::min(M - i, TILE_M);
                Mat AT_tile = AT.channel(ppi).row_range(ppk, 1);
                Mat topT_tile;
                if (need_topT)
                    topT_tile = topT_tiles.row_range(nn_K == 1 ? 0 : ppi, 1);
                if (broadcast_type_C == 3 && k == 0)
                    pack_A_tile(C, topT_tile, i, max_ii, j, max_jj);

                const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;
                gemm_transB_packed_tile(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, i, max_ii, j, max_jj, k, max_kk, k_end && !output_transpose);
                if (output_transpose && k_end)
                    transpose_unpack_output_tile(topT_tile, top_blob, i, max_ii, j, max_jj);
            }
        }
    }

    if (alpha != 1.f)
    {
        #pragma omp parallel for num_threads(nT)
        for (int i = 0; i < top_blob.h * top_blob.c; i++)
        {
            float* ptr = top_blob.dims == 3 ? top_blob.channel(i) : top_blob.row(i);
            for (int j = 0; j < top_blob.w * top_blob.elempack; j++)
                ptr[j] *= alpha;
        }
    }

    return 0;
}

int Gemm_riscv::forward_wq_fp32(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& A = bottom_blobs[0];
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int N = constantN;
    const int K = constantK;
    const int block_size = weight_block_size ? weight_block_size : K;

    Mat C = constantC ? CT_data : bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
    const int broadcast_type_C = resolve_broadcast_type_C(C, M, N);

    if ((!constantC || !B_data_rel_scales.empty()) && broadcast_type_C != -1 && beta != 1.f)
    {
        Mat C2;
        C2.create_like(C, opt.workspace_allocator);
        if (C2.empty())
            return -100;

        const int size = C.w * C.h;
        for (int i = 0; i < size; i++)
            C2[i] = C[i] * beta;

        C = C2;
    }

    const int outw = output_transpose ? M : N;
    const int outh = output_transpose ? N : M;
    // the tile kernels write pack1 or packn, other packings are converted afterwards
    // B_data may be released after packing, so the reference Gemm cannot be used as a fallback here
    int out_elempack = 1;
#if __riscv_vector
    const int packn_fp32 = csrr_vlenb() / 4;
    if (output_elempack == packn_fp32 && outh % output_elempack == 0)
        out_elempack = output_elempack;
#endif // __riscv_vector
    const bool repack_output = output_elempack > 1 && outh % output_elempack == 0 && out_elempack != output_elempack;
    Allocator* out_allocator = repack_output ? opt.workspace_allocator : opt.blob_allocator;
    const size_t out_elemsize = 4u * out_elempack;

    Mat& top_blob = top_blobs[0];
    if (output_N1M)
        top_blob.create(outw, 1, outh / out_elempack, out_elemsize, out_elempack, out_allocator);
    else
        top_blob.create(outw, outh / out_elempack, out_elemsize, out_elempack, out_allocator);
    if (top_blob.empty())
        return -100;

    int ret = gemm_BT_riscv_wq_fp32(A, BT_data, BT_data_descales, B_data_rel_scales, BT_data_codebook, B_data_input_scales, C, top_blob, broadcast_type_C, N, K, transA, weight_rotation, output_transpose, alpha,
                                    weight_bits, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, opt);
    if (ret != 0)
        return ret;

    if (repack_output)
    {
        Mat top_blob_packed;
        convert_packing(top_blob, top_blob_packed, output_elempack, opt);
        if (top_blob_packed.empty())
            return -100;
        top_blob = top_blob_packed;
    }

    return 0;
}

int Gemm_riscv::create_pipeline_wq_int8(const Option& opt)
{
    const int N = constantN;
    const int K = constantK;
    const int block_size = weight_block_size ? weight_block_size : K;
    const int block_count = (K - 1) / block_size + 1;

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_wq_int8(0, N, K, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

    BT_data.create(B_data.w, N, (size_t)1u);
    BT_data_descales.create(block_count, N);
    if (BT_data.empty() || BT_data_descales.empty())
    {
        // reset the shape so create() can retry after allocation failure
        BT_data.release();
        BT_data_descales.release();
        return -100;
    }

    const Mat& B_scales = weight_scale_type == 0 ? B_data_quantize_scales : B_data_descales;

    const int nn_N = (N + TILE_N - 1) / TILE_N;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        const int j = ppj * TILE_N;
        const int max_jj = std::min(N - j, TILE_N);

        Mat BT_tile = BT_data.row_range(j, max_jj);
        Mat BT_descales_tile = BT_data_descales.row_range(j, max_jj);

        if (weight_bits == 4)
            pack_B_tile_wq_int4(B_data, B_scales, BT_tile, BT_descales_tile, j, max_jj, K, block_size, weight_scale_type);
        else
            pack_B_tile_wq_int8(B_data, B_scales, BT_tile, BT_descales_tile, j, max_jj, K, block_size, weight_scale_type);
    }

    if (opt.lightmode)
    {
        B_data.release();
        B_data_quantize_scales.release();
        B_data_descales.release();
    }

    return 0;
}

static void quantize_A_tile_wq_int8_riscv(const Mat& A, Mat& AT_tile, Mat& AT_descales_tile, int i, int max_ii, int k, int max_kk, int block_size, const Mat& input_scales)
{
#if NCNN_ZFH
    if (A.elembits() == 16)
    {
        Gemm_riscv::quantize_A_tile_wq_int8_fp16s(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
        return;
    }
#endif // NCNN_ZFH

    quantize_A_tile_wq_int8(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
}

static void transpose_quantize_A_tile_wq_int8_riscv(const Mat& A, Mat& AT_tile, Mat& AT_descales_tile, int i, int max_ii, int k, int max_kk, int block_size, const Mat& input_scales)
{
#if NCNN_ZFH
    if (A.elembits() == 16)
    {
        Gemm_riscv::transpose_quantize_A_tile_wq_int8_fp16s(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
        return;
    }
#endif // NCNN_ZFH

    transpose_quantize_A_tile_wq_int8(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
}

static void unpack_output_tile_wq_int8_riscv(const Mat& topT, const Mat& C, Mat& top_blob, int broadcast_type_C, int i, int max_ii, int j, int max_jj, float alpha, float beta, int output_elemtype, int output_transpose)
{
#if NCNN_ZFH
    if (output_elemtype == 2)
    {
        Gemm_riscv::unpack_output_tile_wq_int8_fp16s(topT, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_transpose);
        return;
    }
#else
    (void)output_elemtype;
#endif // NCNN_ZFH

    unpack_output_tile_wq_int8(topT, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, 1, output_transpose);
}

static void convrot_quantize_A_tile_wq_int8(const Mat& A, Mat& A_tile, Mat& AT_tile, Mat& AT_descales_tile, int i, int max_ii, int transA, int rotation)
{
    // channel-wise quantization uses one descale for the whole row
    const int K = A_tile.w;
    for (int ii = 0; ii < max_ii; ii += A_tile.h)
    {
        const int max_ii0 = std::min(A_tile.h, max_ii - ii);
        convrot_A_tile(A, A_tile, i + ii, max_ii0, 0, K, transA, rotation);

        Mat AT = AT_tile.row_range(ii, max_ii0);
        Mat AT_descales = AT_descales_tile.row_range(ii, max_ii0);
        quantize_A_tile_wq_int8(A_tile, AT, AT_descales, 0, max_ii0, 0, K, K, Mat());
    }
}

static int gemm_BT_riscv_wq_int8(const Mat& A, const Mat& BT, const Mat& BT_descales, const Mat& input_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K, int block_size, int weight_bits, int transA, int rotation, int output_transpose, float alpha, float beta, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int output_elemtype, const Option& opt)
{
    const int nT = opt.num_threads;
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int block_count = BT_descales.w;
    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_wq_int8(M, N, K, block_size, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    const int c_elempack = C.elempack;
    const int out_elempack = top_blob.elempack;
    const int m_elempack = std::max(transA ? 1 : A.elempack, std::max(broadcast_type_C == 3 ? c_elempack : 1, output_transpose ? 1 : out_elempack));
    const int n_elempack = output_transpose ? out_elempack : 1;
    TILE_M = (TILE_M + m_elempack - 1) / m_elempack * m_elempack;
    TILE_N = (TILE_N + n_elempack - 1) / n_elempack * n_elempack;

    const int tile_m = std::min(M, TILE_M);
    const int tile_n = std::min(N, TILE_N);
    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat A_rotated;
    if (rotation)
    {
#if __riscv_vector
        const int packn = csrr_vlenb() / 4;
#else
        const int packn = 2;
#endif
        A_rotated.create(K, std::min(tile_m, packn), std::min(nT, nn_M), (size_t)4u, opt.workspace_allocator);
        if (A_rotated.empty())
            return -100;
    }

    Mat topT(tile_m * tile_n, 1, nT, (size_t)4u, opt.workspace_allocator);
    if (topT.empty())
        return -100;

    if (nT > nn_M)
    {
        Mat AT(tile_m, K, nn_M, (size_t)1u, opt.workspace_allocator);
        Mat AT_descales(tile_m, block_count, nn_M, (size_t)4u, opt.workspace_allocator);
        if (AT.empty() || AT_descales.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;
        #pragma omp parallel for num_threads(nT)
        for (int ppik = 0; ppik < nn_MK; ppik++)
        {
            const int ppi = ppik / nn_K;
            const int ppk = ppik % nn_K;

            const int i = ppi * TILE_M;
            const int k = ppk * TILE_K;

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min(M - i, TILE_M);
            const int max_kk = std::min(K - k, TILE_K);
            const int local_block_count = (max_kk + block_size - 1) / block_size;

            Mat AT_channel = AT.channel(ppi);
            Mat AT_descales_channel = AT_descales.channel(ppi);
            Mat AT_tile(max_kk, max_ii, AT_channel.row<signed char>(k), (size_t)1u);
            Mat AT_descales_tile(local_block_count, max_ii, AT_descales_channel.row<float>(k / block_size), (size_t)4u);
            if (rotation)
            {
                Mat A_tile = A_rotated.channel(ppi);
                convrot_quantize_A_tile_wq_int8(A, A_tile, AT_tile, AT_descales_tile, i, max_ii, transA, rotation);
            }
            else if (transA)
                transpose_quantize_A_tile_wq_int8_riscv(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
            else
                quantize_A_tile_wq_int8_riscv(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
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

                if (weight_bits == 4)
                    gemm_transB_packed_tile_wq_int4(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, k, max_kk, block_size);
                else
                    gemm_transB_packed_tile_wq_int8(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, k, max_kk, block_size);
            }

            unpack_output_tile_wq_int8_riscv(topT_tile, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_elemtype, output_transpose);
        }
    }
    else
    {
        Mat ATX(tile_m, K, nT, (size_t)1u, opt.workspace_allocator);
        Mat ATX_descales(tile_m, block_count, nT, (size_t)4u, opt.workspace_allocator);
        if (ATX.empty() || ATX_descales.empty())
            return -100;

        #pragma omp parallel for num_threads(nT)
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            const int i = ppi * TILE_M;

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min(M - i, TILE_M);

            const int tid = get_omp_thread_num();
            Mat ATX_tile = ATX.channel(tid);
            Mat ATX_descales_tile = ATX_descales.channel(tid);
            Mat topT_tile = topT.channel(tid);

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min(K - k, TILE_K);
                const int local_block_count = (max_kk + block_size - 1) / block_size;

                Mat AT_tile(max_kk, max_ii, ATX_tile.row<signed char>(k), (size_t)1u);
                Mat AT_descales_tile(local_block_count, max_ii, ATX_descales_tile.row<float>(k / block_size), (size_t)4u);
                if (rotation)
                {
                    Mat A_tile = A_rotated.channel(tid);
                    convrot_quantize_A_tile_wq_int8(A, A_tile, AT_tile, AT_descales_tile, i, max_ii, transA, rotation);
                }
                else if (transA)
                    transpose_quantize_A_tile_wq_int8_riscv(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
                else
                    quantize_A_tile_wq_int8_riscv(A, AT_tile, AT_descales_tile, i, max_ii, k, max_kk, block_size, input_scales);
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

                    if (weight_bits == 4)
                        gemm_transB_packed_tile_wq_int4(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, k, max_kk, block_size);
                    else
                        gemm_transB_packed_tile_wq_int8(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, k, max_kk, block_size);
                }

                unpack_output_tile_wq_int8_riscv(topT_tile, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, output_elemtype, output_transpose);
            }
        }
    }

    return 0;
}

static int gemm_BT_riscv_codebook_int8(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& codebook, const Mat& C, Mat& top_blob, int broadcast_type_C, int K,
                                       int transA, int rotation, int output_transpose, float alpha, float beta, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int N = B.h;
    const int group_size = K / B_rel_scales.w;
    const int TILE_M = 8;
    const int TILE_N = 8;
    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nT_A = nn_M < opt.num_threads ? 1 : opt.num_threads;
    const int nT_B = std::min(opt.num_threads, nn_N);

    Mat AT(K, TILE_M, nn_M, (size_t)1u, opt.workspace_allocator);
    Mat AT_descales(1, TILE_M, nn_M, (size_t)4u, opt.workspace_allocator);
    Mat A_rotated(K, TILE_M, nT_A, (size_t)4u, opt.workspace_allocator);
    if (AT.empty() || AT_descales.empty() || A_rotated.empty())
        return -100;

    #pragma omp parallel for num_threads(nT_A)
    for (int ppi = 0; ppi < nn_M; ppi++)
    {
        const int i = ppi * TILE_M;
        const int max_ii = std::min(TILE_M, M - i);
        Mat A_tile = A_rotated.channel(get_omp_thread_num());
        Mat AT_tile = AT.channel(ppi);
        Mat AT_descales_tile = AT_descales.channel(ppi);
        convrot_quantize_A_tile_wq_int8(A, A_tile, AT_tile, AT_descales_tile, i, max_ii, transA, rotation);
    }

    // decode and pack each panel once for all M tiles
    Mat B_int8(K, TILE_N, nT_B, (size_t)1u, opt.workspace_allocator);
    Mat BT(K, TILE_N, nT_B, (size_t)1u, opt.workspace_allocator);
    Mat BT_descales(1, TILE_N, nT_B, (size_t)4u, opt.workspace_allocator);
    Mat topT(TILE_M * TILE_N, 1, nT_B, (size_t)4u, opt.workspace_allocator);
    if (B_int8.empty() || BT.empty() || BT_descales.empty() || topT.empty())
        return -100;

    #pragma omp parallel for num_threads(nT_B)
    for (int ppj = 0; ppj < nn_N; ppj++)
    {
        const int j = ppj * TILE_N;
        const int max_jj = std::min(TILE_N, N - j);
        const int tid = get_omp_thread_num();
        Mat B_tile = B_int8.channel(tid);
        for (int jj = 0; jj < max_jj; jj++)
        {
            const unsigned char* ptr = B.row<const unsigned char>(j + jj);
            signed char* outptr = B_tile.row<signed char>(jj);
            unpack_B_codebook(ptr, B_rel_scales, codebook, outptr, j + jj, 0, K, group_size);
        }

        Mat BT_tile = BT.channel(tid);
        Mat BT_descales_tile = BT_descales.channel(tid);
        pack_B_tile_wq_int8(B_tile, B_descales.row_range(j, max_jj), BT_tile, BT_descales_tile, 0, max_jj, K, K, 1);

        Mat topT_tile = topT.channel(tid);
        for (int ppi = 0; ppi < nn_M; ppi++)
        {
            const int i = ppi * TILE_M;
            const int max_ii = std::min(TILE_M, M - i);
            Mat AT_tile = AT.channel(ppi);
            Mat AT_descales_tile = AT_descales.channel(ppi);
            gemm_transB_packed_tile_wq_int8(AT_tile, AT_descales_tile, BT_tile, BT_descales_tile, topT_tile, max_ii, max_jj, 0, K, K);
            unpack_output_tile_wq_int8_riscv(topT_tile, C, top_blob, broadcast_type_C, i, max_ii, j, max_jj, alpha, beta, 1, output_transpose);
        }
    }

    return 0;
}

static inline int dot_qk_int8(const signed char* a, const signed char* b, int n)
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

static int gemm_BT_riscv_qk_int8(const Mat& A, const Mat& B, const Mat& B_descales, const Mat& B_rel_scales, const Mat& C, Mat& top_blob, int broadcast_type_C, int K, int weight_bits,
                                 int transA, int output_transpose, float alpha, float beta, const Option& opt)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int N = B.h;
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;
    const int blocks = (K + 255) / 256;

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

    const int nT = M < opt.num_threads ? 1 : opt.num_threads;
    #pragma omp parallel for num_threads(nT)
    for (int i = 0; i < M; i++)
    {
        signed char* outptr = A_int8.row<signed char>(i);
        float* descales = A_descales.row(i);
        for (int k = 0; k < K; k += 256)
        {
            const int max_kk = std::min(K - k, 256);
            float tmp[256];
            const float* ptr = tmp;
            if (transA)
            {
                for (int kk = 0; kk < max_kk; kk++)
                    tmp[kk] = A[(k + kk) * A_hstep + i];
            }
            else
            {
                ptr = (const float*)A + i * A_hstep + k;
            }

            float absmax = 0.f;
            for (int kk = 0; kk < max_kk; kk++)
                absmax = std::max(absmax, fabsf(ptr[kk]));

            const float scale = absmax == 0.f ? 1.f : 127.f / absmax;
            for (int kk = 0; kk < max_kk; kk++)
                outptr[k + kk] = float2int8(ptr[kk] * scale);

            *descales++ = absmax / 127.f;
        }

        // the minimum term is shared by all output channels
        if (weight_bits == 4)
        {
            int* sums = A_sums.row<int>(i);
            for (int k = 0; k < K; k += 32)
            {
                int sum = 0;
                for (int kk = 0; kk < 32; kk++)
                    sum += outptr[k + kk];
                *sums++ = sum;
            }
        }
    }

    #pragma omp parallel for num_threads(opt.num_threads)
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
#if __riscv_vector
                    const size_t vl = 16;
                    vuint8m1_t _p = __riscv_vle8_v_u8m1(ptr, vl);
                    vuint8m1_t _lo = __riscv_vand_vx_u8m1(_p, 15, vl);
                    vuint8m1_t _hi = __riscv_vsrl_vx_u8m1(_p, 4, vl);
                    __riscv_vsse8_v_u8m1((unsigned char*)b, 2, _lo, vl);
                    __riscv_vsse8_v_u8m1((unsigned char*)b + 1, 2, _hi, vl);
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
                        sum[ii] += (dot_qk_int8(pA, b, 32) * d - asum * m) * A_descales.row(i + ii)[g];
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
                        sum[ii] += dot_qk_int8(pA, b, 16) * d * A_descales.row(i + ii)[g];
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

    return 0;
}

int Gemm_riscv::forward_wq_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& A = bottom_blobs[0];
    const bool use_fp16_storage = support_fp16_storage && opt.use_fp16_storage;

#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
#if NCNN_ZFH
    const int packn_fp16 = csrr_vlenb() / 2;
#endif // NCNN_ZFH
#endif // __riscv_vector

    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int N = constantN;
    const int K = constantK;
    const int block_size = weight_block_size ? weight_block_size : K;

    Mat C = constantC ? C_data : bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
    const int broadcast_type_C = resolve_broadcast_type_C(C, M, N);

    Mat C_fp32;
    if (!constantC && C.elembits() == 16)
    {
        Option opt_cast = opt;
        opt_cast.blob_allocator = opt.workspace_allocator;

#if NCNN_ZFH
#if __riscv_vector
        if (C.elempack == packn_fp16)
        {
            Mat C_packed;
            convert_packing(C, C_packed, packn, opt_cast);
            if (C_packed.empty())
                return -100;
            C = C_packed;
        }
#endif // __riscv_vector
#endif // NCNN_ZFH

        cast_float16_to_float32(C, C_fp32, opt_cast);
        if (C_fp32.empty())
            return -100;
        C = C_fp32;
    }

    const int output_elemtype = this->output_elemtype == 0 && use_fp16_storage ? 2 : 1;
    const int outh = output_transpose ? N : M;
    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout && support_packing)
    {
#if NCNN_ZFH
        if (output_elemtype == 2)
            out_elempack = outh % packn_fp16 == 0 ? packn_fp16 : 1;
        else
#endif // NCNN_ZFH
            out_elempack = outh % packn == 0 ? packn : 1;
    }
#endif // __riscv_vector

    bool repack_output = false;
    if (output_elempack)
    {
        out_elempack = outh % output_elempack == 0 ? output_elempack : 1;
#if __riscv_vector && NCNN_ZFH
        const bool native_pack = out_elempack == 1 || out_elempack == (output_elemtype == 2 ? packn_fp16 : packn);
#elif __riscv_vector
        const bool native_pack = out_elempack == 1 || out_elempack == packn;
#else
        const bool native_pack = out_elempack == 1;
#endif
        if (!native_pack || (out_elempack != 1 && !B_data_rel_scales.empty()))
        {
            out_elempack = 1;
            repack_output = true;
        }
    }
    Allocator* out_allocator = repack_output ? opt.workspace_allocator : opt.blob_allocator;

    const size_t out_elemsize = (output_elemtype == 2 ? 2u : 4u) * out_elempack;

    Mat& top_blob = top_blobs[0];
    const int outw = output_transpose ? M : N;
    if (output_N1M)
        top_blob.create(outw, 1, outh / out_elempack, out_elemsize, out_elempack, out_allocator);
    else
        top_blob.create(outw, outh / out_elempack, out_elemsize, out_elempack, out_allocator);
    if (top_blob.empty())
        return -100;

    int ret;
    if (is_k_quant())
        ret = gemm_BT_riscv_qk_int8(A, BT_data, BT_data_descales, B_data_rel_scales, C, top_blob, broadcast_type_C, K, weight_bits, transA, output_transpose, alpha, beta, opt);
    else if (weight_group_size)
        ret = gemm_BT_riscv_codebook_int8(A, BT_data, BT_data_descales, B_data_rel_scales, BT_data_codebook, C, top_blob, broadcast_type_C, K, transA, weight_rotation, output_transpose, alpha, beta, opt);
    else
        ret = gemm_BT_riscv_wq_int8(A, BT_data, BT_data_descales, B_data_input_scales, C, top_blob, broadcast_type_C, N, K, block_size, weight_bits,
                                    transA, weight_rotation, output_transpose, alpha, beta, constant_TILE_M, constant_TILE_N, constant_TILE_K, output_elemtype, opt);
    if (ret != 0)
        return ret;

    if (repack_output)
    {
        Mat top_blob_packed;
        convert_packing(top_blob, top_blob_packed, output_elempack, opt);
        if (top_blob_packed.empty())
            return -100;
        top_blob = top_blob_packed;
    }

    return 0;
}
#endif // NCNN_WEIGHT_QUANT

#if NCNN_BF16
static int gemm_riscv_bf16s(const Mat& A, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int transA, int transB, int output_transpose, float alpha, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    bool unpack_output = output_transpose || top_blob.elembits() == 32;
#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
    unpack_output = unpack_output || (top_blob.elempack != 1 && top_blob.elempack != packn);
#endif

    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
    const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;
    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16s_fp16s(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;
    int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, (K + TILE_K - 1) / TILE_K, (N + TILE_N - 1) / TILE_N, 2u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;

    // pack B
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
            pack_B_tile_bf16_fp16(B, BT_tile, j, max_jj, k, max_kk);
        }
        else
        {
            transpose_pack_B_tile_bf16_fp16(B, BT_tile, j, max_jj, k, max_kk);
        }
    }

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, (M + TILE_M - 1) / TILE_M, 2u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;

        // pack A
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
                transpose_pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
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

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min((N - j), TILE_N);

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
                topT_tile = topT.channel(get_omp_thread_num());

            if (broadcast_type_C == 3)
            {
                pack_C_tile_fp32(C, topT_tile, i, max_ii, j, max_jj);
            }

            const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;
            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                bool k_end = !unpack_output && k + TILE_K >= K;
                float _alpha = k + TILE_K >= K ? alpha : 1.f;

                gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, _alpha, i, max_ii, j, max_jj, k, max_kk, k_end);
            }

            if (unpack_output)
            {
                unpack_output_tile_bf16s(topT_tile, top_blob, i, max_ii, j, max_jj, output_transpose);
            }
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

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
                topT_tile = topT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);
                if (broadcast_type_C == 3)
                {
                    pack_C_tile_fp32(C, topT_tile, i, max_ii, j, max_jj);
                }

                const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;
                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);

                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                        {
                            transpose_pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                        else
                        {
                            pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                    }

                    bool k_end = !unpack_output && k + TILE_K >= K;
                    float _alpha = k + TILE_K >= K ? alpha : 1.f;

                    gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, _alpha, i, max_ii, j, max_jj, k, max_kk, k_end);
                }

                if (unpack_output)
                {
                    unpack_output_tile_bf16s(topT_tile, top_blob, i, max_ii, j, max_jj, output_transpose);
                }
            }
        }
    }

    return 0;
}

static int gemm_AT_riscv_bf16s(const Mat& AT, const Mat& B, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int K, int transB, int output_transpose, float alpha, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    bool unpack_output = output_transpose || top_blob.elembits() == 32;
#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
    unpack_output = unpack_output || (top_blob.elempack != 1 && top_blob.elempack != packn);
#endif

    const int N = transB ? (B.dims == 3 ? B.c : B.h) * B.elempack : B.w;

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16s_fp16s(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;
    int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, (K + TILE_K - 1) / TILE_K, (N + TILE_N - 1) / TILE_N, 2u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;

    // pack B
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
            pack_B_tile_bf16_fp16(B, BT_tile, j, max_jj, k, max_kk);
        }
        else
        {
            transpose_pack_B_tile_bf16_fp16(B, BT_tile, j, max_jj, k, max_kk);
        }
    }

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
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

        Mat topT_tile;
        if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
            topT_tile = topT.channel(get_omp_thread_num());

        if (broadcast_type_C == 3)
        {
            pack_C_tile_fp32(C, topT_tile, i, max_ii, j, max_jj);
        }

        const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min((K - k), TILE_K);

            // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            bool k_end = !unpack_output && k + TILE_K >= K;
            float _alpha = k + TILE_K >= K ? alpha : 1.f;

            gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, _alpha, i, max_ii, j, max_jj, k, max_kk, k_end);
        }

        if (unpack_output)
        {
            unpack_output_tile_bf16s(topT_tile, top_blob, i, max_ii, j, max_jj, output_transpose);
        }
    }

    return 0;
}

static int gemm_BT_riscv_bf16s(const Mat& A, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int N, int K, int transA, int output_transpose, float alpha, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    bool unpack_output = output_transpose || top_blob.elembits() == 32;
#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
    unpack_output = unpack_output || (top_blob.elempack != 1 && top_blob.elempack != packn);
#endif

    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16s_fp16s(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;
    int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
            return -100;
    }

    if (nT > nn_M)
    {
        Mat AT(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, (M + TILE_M - 1) / TILE_M, 2u, opt.workspace_allocator);
        if (AT.empty())
            return -100;

        const int nn_MK = nn_M * nn_K;

        // pack A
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
                transpose_pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
            }
            else
            {
                pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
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

            // shadowed variable for less openmp task args
            const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h) * A.elempack;
            const int K = transA ? (A.dims == 3 ? A.c : A.h) * A.elempack : A.w;

            const int max_ii = std::min((M - i), TILE_M);
            const int max_jj = std::min((N - j), TILE_N);

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
                topT_tile = topT.channel(get_omp_thread_num());

            if (broadcast_type_C == 3)
            {
                pack_C_tile_fp32(C, topT_tile, i, max_ii, j, max_jj);
            }

            const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min((K - k), TILE_K);

                // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

                Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                bool k_end = !unpack_output && k + TILE_K >= K;
                float _alpha = k + TILE_K >= K ? alpha : 1.f;

                gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, _alpha, i, max_ii, j, max_jj, k, max_kk, k_end);
            }

            if (unpack_output)
            {
                unpack_output_tile_bf16s(topT_tile, top_blob, i, max_ii, j, max_jj, output_transpose);
            }
        }
    }
    else
    {
        Mat ATX(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, nT, 2u, opt.workspace_allocator);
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

            Mat topT_tile;
            if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
                topT_tile = topT.channel(get_omp_thread_num());

            for (int j = 0; j < N; j += TILE_N)
            {
                const int max_jj = std::min((N - j), TILE_N);

                if (broadcast_type_C == 3)
                {
                    pack_C_tile_fp32(C, topT_tile, i, max_ii, j, max_jj);
                }

                const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

                for (int k = 0; k < K; k += TILE_K)
                {
                    const int max_kk = std::min((K - k), TILE_K);

                    // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

                    Mat AT_tile = ATX.channel(get_omp_thread_num()).row_range(k / TILE_K, 1);

                    Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

                    if (j == 0)
                    {
                        if (transA)
                        {
                            transpose_pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                        else
                        {
                            pack_A_tile_bf16_fp16(A, AT_tile, i, max_ii, k, max_kk);
                        }
                    }

                    bool k_end = !unpack_output && k + TILE_K >= K;
                    float _alpha = k + TILE_K >= K ? alpha : 1.f;

                    gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, _alpha, i, max_ii, j, max_jj, k, max_kk, k_end);
                }

                if (unpack_output)
                {
                    unpack_output_tile_bf16s(topT_tile, top_blob, i, max_ii, j, max_jj, output_transpose);
                }
            }
        }
    }

    return 0;
}

static int gemm_AT_BT_riscv_bf16s(const Mat& AT, const Mat& BT, const Mat& C, Mat& top_blob, int broadcast_type_C, int M, int N, int K, int output_transpose, float alpha, int constant_TILE_M, int constant_TILE_N, int constant_TILE_K, int nT, const Option& opt)
{
    bool unpack_output = output_transpose || top_blob.elembits() == 32;
#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
    unpack_output = unpack_output || (top_blob.elempack != 1 && top_blob.elempack != packn);
#endif

    // NCNN_LOGE("M/N/K = %d %d %d", M, N, K);

    int TILE_M, TILE_N, TILE_K;
    get_optimal_tile_mnk_bf16s_fp16s(M, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, nT);

    // NCNN_LOGE("TILE M/N/K = %d %d %d", TILE_M, TILE_N, TILE_K);

    int nn_M = (M + TILE_M - 1) / TILE_M;
    int nn_N = (N + TILE_N - 1) / TILE_N;

    Mat topT;
    if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
    {
        topT.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT.empty())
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

        Mat topT_tile;
        if (K > TILE_K || broadcast_type_C == 3 || unpack_output)
            topT_tile = topT.channel(get_omp_thread_num());

        if (broadcast_type_C == 3)
        {
            pack_C_tile_fp32(C, topT_tile, i, max_ii, j, max_jj);
        }

        const Mat& CT_tile = broadcast_type_C == 3 ? topT_tile : C;

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min((K - k), TILE_K);

            // NCNN_LOGE("max_ii/jj/kk = %d %d %d", max_ii, max_jj, max_kk);

            Mat AT_tile = AT.channel(i / TILE_M).row_range(k / TILE_K, 1);

            Mat BT_tile = BT.channel(j / TILE_N).row_range(k / TILE_K, 1);

            bool k_end = !unpack_output && k + TILE_K >= K;
            float _alpha = k + TILE_K >= K ? alpha : 1.f;

            gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, CT_tile, topT_tile, top_blob, broadcast_type_C, _alpha, i, max_ii, j, max_jj, k, max_kk, k_end);
        }

        if (unpack_output)
        {
            unpack_output_tile_bf16s(topT_tile, top_blob, i, max_ii, j, max_jj, output_transpose);
        }
    }

    return 0;
}

int Gemm_riscv::create_pipeline_bf16s(const Option& opt)
{
    if (constantA)
    {
        const int M = constantM;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk_bf16s_fp16s(M, 0, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_M = (M + TILE_M - 1) / TILE_M;

        AT_data.create(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, (M + TILE_M - 1) / TILE_M, 2u, (Allocator*)0);
        if (AT_data.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppj = 0; ppj < nn_M; ppj++)
        {
            const int i = ppj * TILE_M;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_ii = std::min((M - i), TILE_M);
                const int max_kk = std::min((K - k), TILE_K);

                Mat AT_tile = AT_data.channel(i / TILE_M).row_range(k / TILE_K, 1);

                if (transA)
                {
                    transpose_pack_A_tile_fp32_to_bf16(A_data, AT_tile, i, max_ii, k, max_kk);
                }
                else
                {
                    pack_A_tile_fp32_to_bf16(A_data, AT_tile, i, max_ii, k, max_kk);
                }
            }
        }

        if (opt.lightmode)
            A_data.release();
    }

    if (constantB)
    {
        const int N = constantN;
        const int K = constantK;

        int TILE_M, TILE_N, TILE_K;
        get_optimal_tile_mnk_bf16s_fp16s(0, N, K, constant_TILE_M, constant_TILE_N, constant_TILE_K, TILE_M, TILE_N, TILE_K, opt.num_threads);

        const int nn_N = (N + TILE_N - 1) / TILE_N;

        BT_data.create(TILE_K * TILE_N, (K + TILE_K - 1) / TILE_K, (N + TILE_N - 1) / TILE_N, 2u, (Allocator*)0);
        if (BT_data.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int ppj = 0; ppj < nn_N; ppj++)
        {
            const int j = ppj * TILE_N;

            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_jj = std::min((N - j), TILE_N);
                const int max_kk = std::min((K - k), TILE_K);

                Mat BT_tile = BT_data.channel(j / TILE_N).row_range(k / TILE_K, 1);

                if (transB)
                {
                    pack_B_tile_fp32_to_bf16(B_data, BT_tile, j, max_jj, k, max_kk);
                }
                else
                {
                    transpose_pack_B_tile_fp32_to_bf16(B_data, BT_tile, j, max_jj, k, max_kk);
                }
            }
        }

        if (opt.lightmode)
            B_data.release();
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        CT_data = C_data;

#if __riscv_vector
        const int packn = csrr_vlenb() / 2;

        if (constant_broadcast_type_C == 3 && opt.use_packing_layout)
        {
            int C_elempack = constantM % packn == 0 ? packn : 1;
            convert_packing(C_data, CT_data, C_elempack, opt);
            if (CT_data.empty())
                return -100;
        }
#endif // __riscv_vector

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

        if (opt.lightmode)
            C_data.release();
    }

    if (constantA || constantB || constantC)
    {
        nT = opt.num_threads;
    }

    return 0;
}

int Gemm_riscv::forward_bf16s(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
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
            if (C.dims == 1 && C.w == 1)
            {
                // scalar
                broadcast_type_C = 0;
            }
            if (C.dims == 1 && C.w * C.elempack == M)
            {
                // M
                // auto broadcast from h to w is the ncnn-style convention
                broadcast_type_C = 1;
            }
            if (C.dims == 1 && C.w * C.elempack == N)
            {
                // N
                broadcast_type_C = 4;
            }
            if (C.dims == 2 && C.w == 1 && C.h * C.elempack == M)
            {
                // Mx1
                broadcast_type_C = 2;
            }
            if (C.dims == 2 && C.w == N && C.h * C.elempack == M)
            {
                // MxN
                broadcast_type_C = 3;
            }
            if (C.dims == 2 && C.w == N && C.h * C.elempack == 1)
            {
                // 1xN
                broadcast_type_C = 4;
            }

            // cast to fp32
            if (C.elembits() == 16)
            {
                Option opt_cast = opt;
                opt_cast.blob_allocator = opt.workspace_allocator;

                Mat CT_data;
                cast_bfloat16_to_float32(C, CT_data, opt_cast);
                C = CT_data;
                if (C.empty())
                    return -100;
            }

            // pre-multiply C with beta
            if (beta != 1.f)
            {
                Mat CT_data;
                CT_data.create_like(C, opt.workspace_allocator);
                if (CT_data.empty())
                    return -100;

                const int size = C.total() * C.elempack;
                for (int i = 0; i < size; i++)
                {
                    CT_data[i] = C[i] * beta;
                }

                C = CT_data;
            }
        }
    }

#if __riscv_vector
    const int packn = csrr_vlenb() / (output_elemtype == 1 ? 4 : 2);
#endif

    int out_elempack = 1;
#if __riscv_vector
    if (opt.use_packing_layout)
    {
        int outh = output_transpose ? N : M;
        out_elempack = outh % packn == 0 ? packn : 1;
    }
#endif // __riscv_vector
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
        ret = gemm_AT_BT_riscv_bf16s(AT_data, BT_data, C, top_blob, broadcast_type_C, constantM, constantN, constantK, output_transpose, alpha, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantA)
    {
        const Mat& B = bottom_blobs[0];
        ret = gemm_AT_riscv_bf16s(AT_data, B, C, top_blob, broadcast_type_C, constantM, constantK, transB, output_transpose, alpha, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else if (constantB)
    {
        const Mat& A = bottom_blobs[0];
        ret = gemm_BT_riscv_bf16s(A, BT_data, C, top_blob, broadcast_type_C, constantN, constantK, transA, output_transpose, alpha, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }
    else
    {
        const Mat& A = bottom_blobs[0];
        const Mat& B = bottom_blobs[1];
        ret = gemm_riscv_bf16s(A, B, C, top_blob, broadcast_type_C, transA, transB, output_transpose, alpha, constant_TILE_M, constant_TILE_N, constant_TILE_K, _nT, opt);
    }

    return ret;
}
#endif // NCNN_BF16

} // namespace ncnn
