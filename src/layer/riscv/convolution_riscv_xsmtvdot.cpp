// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "mat.h"
#include <riscv_vector.h>

namespace ncnn {

#if NCNN_INT8 && NCNN_XSMTVDOT
// pack eight output channels with eight input channels per dot product
int convolution_im2col_gemm_transform_kernel_int8_xsmtvdot(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, int kernel_h, const Option& opt)
{
    const int maxk = kernel_w * kernel_h;
    const int nn = (inch + 7) / 8 * maxk;
    AT.create(64 * nn, (outch + 7) / 8, (size_t)1u, 1);
    if (AT.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int pp = 0; pp < (outch + 7) / 8; pp++)
    {
        const int p = pp * 8;
        signed char* g00 = AT.row<signed char>(pp);

        for (int q = 0; q < inch; q += 8)
        {
            const int max_qq = std::min(8, inch - q);
            for (int k = 0; k < maxk; k++)
            {
                const signed char* kptr = (const signed char*)kernel + ((size_t)p * inch + q) * maxk + k;
                // interleave pairs so vsseg2e64 writes pack8 directly
                static const int order[8] = {0, 1, 4, 5, 2, 3, 6, 7};
                for (int i = 0; i < 8; i++)
                {
                    const int ii = order[i];
                    if (p + ii >= outch || max_qq < 8)
                        memset(g00, 0, 8);
                    if (p + ii < outch)
                    {
                        vint8m1_t _w = __riscv_vlse8_v_i8m1(kptr + (size_t)ii * inch * maxk, maxk, max_qq);
                        __riscv_vse8_v_i8m1(g00, _w, max_qq);
                    }
                    g00 += 8;
                }
            }
        }
    }

    return 0;
}

static inline vint8m1_t load_input_int8(const signed char* ptr, int stride_w, size_t vl)
{
    return stride_w == 1 ? __riscv_vle8_v_i8m1(ptr, vl) : __riscv_vlse8_v_i8m1(ptr, stride_w, vl);
}

static void convolution_im2col_input_tile_int8_xsmtvdot(const Mat& bottom_blob, signed char* pp, int j, int max_jj, int outw, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w,
                                                        int stride_h)
{
    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;
    const int maxk = kernel_w * kernel_h;

    // gather a row at a time when the tile crosses an output row
    int jj = 0;
    while (jj < max_jj)
    {
        const int dy = (j + jj) / outw;
        const int dx = (j + jj) % outw;
        const int size = maxk == 1 && stride_w == 1 && stride_h == 1 ? max_jj : std::min(max_jj - jj, outw - dx);
        const size_t offset = (size_t)dy * stride_h * w + dx * stride_w;

        if (elempack == 32)
        {
            for (int q = 0; q < bottom_blob.c; q++)
            {
                const signed char* img = bottom_blob.channel(q);
                for (int u = 0; u < kernel_h; u++)
                {
                    for (int v = 0; v < kernel_w; v++)
                    {
                        const signed char* sptr = img + (offset + u * dilation_h * w + v * dilation_w) * 32;
                        signed char* ptr = pp + (q * 4 * maxk + u * kernel_w + v) * 128 + jj * 8;
                        for (int i = 0; i < size; i += 8)
                        {
                            const int vl = std::min(size - i, 8);
                            vint64m2x4_t _p;
                            if (stride_w == 1)
                                _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr + i * 4, vl);
                            else
                                _p = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr + i * 4 * stride_w, stride_w * 32, vl);
                            __riscv_vse64_v_i64m2((int64_t*)(ptr + 0 * maxk * 128) + i, __riscv_vget_v_i64m2x4_i64m2(_p, 0), vl);
                            __riscv_vse64_v_i64m2((int64_t*)(ptr + 1 * maxk * 128) + i, __riscv_vget_v_i64m2x4_i64m2(_p, 1), vl);
                            __riscv_vse64_v_i64m2((int64_t*)(ptr + 2 * maxk * 128) + i, __riscv_vget_v_i64m2x4_i64m2(_p, 2), vl);
                            __riscv_vse64_v_i64m2((int64_t*)(ptr + 3 * maxk * 128) + i, __riscv_vget_v_i64m2x4_i64m2(_p, 3), vl);
                        }
                    }
                }
            }
        }
        else
        {
            const size_t cstep = bottom_blob.cstep;
            for (int q = 0; q < inch; q += 8)
            {
                for (int u = 0; u < kernel_h; u++)
                {
                    for (int v = 0; v < kernel_w; v++)
                    {
                        signed char* ptr = pp + (q / 8 * maxk + u * kernel_w + v) * 128 + jj * 8;
                        const size_t pos = offset + u * dilation_h * w + v * dilation_w;
                        if (elempack == 1 && q + 7 < inch)
                        {
                            const signed char* img = bottom_blob.channel(q);
                            const signed char* sptr = img + pos;
                            vint8m1_t _p0 = load_input_int8(sptr, stride_w, size);
                            vint8m1_t _p1 = load_input_int8(sptr + cstep, stride_w, size);
                            vint8m1_t _p2 = load_input_int8(sptr + cstep * 2, stride_w, size);
                            vint8m1_t _p3 = load_input_int8(sptr + cstep * 3, stride_w, size);
                            vint8m1_t _p4 = load_input_int8(sptr + cstep * 4, stride_w, size);
                            vint8m1_t _p5 = load_input_int8(sptr + cstep * 5, stride_w, size);
                            vint8m1_t _p6 = load_input_int8(sptr + cstep * 6, stride_w, size);
                            vint8m1_t _p7 = load_input_int8(sptr + cstep * 7, stride_w, size);
                            __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), size);
                        }
                        else
                        {
                            const int max_qq = std::min(inch - q, 8);
                            if (max_qq < 8)
                                memset(ptr, 0, size * 8);
                            for (int i = 0; i < max_qq; i++)
                            {
                                const signed char* img = bottom_blob.channel((q + i) / elempack);
                                const signed char* sptr = img + pos * elempack + (q + i) % elempack;
                                vint8m1_t _p = load_input_int8(sptr, stride_w * elempack, size);
                                __riscv_vsse8_v_i8m1(ptr + i, 8, _p, size);
                            }
                        }
                    }
                }
            }
        }
        jj += size;
    }
}

static inline void convolution_gemm_transB_packed_tile_int8_xsmtvdot(const signed char* pA, const signed char* pB, int* outptr, int nn, int k)
{
    asm volatile(
        "beqz       %4, 1f                      \n"
        "vsetvli    t0, zero, e64, m2, ta, ma   \n"
        "vlseg2e64.v v8, (%3)                   \n"
        "addi       %3, %3, 128                 \n"
        "vlseg2e64.v v12, (%3)                  \n"
        "addi       %3, %3, 128                 \n"
        "vlseg2e64.v v16, (%3)                  \n"
        "addi       %3, %3, 128                 \n"
        "vlseg2e64.v v20, (%3)                  \n"
        "addi       %3, %3, -384                \n"
        "j          2f                          \n"
        "1:                                     \n"
        "vsetvli    t0, zero, e32, m8, ta, ma   \n"
        "vmv.v.i    v8, 0                       \n"
        "vmv.v.i    v16, 0                      \n"
        "2:                                     \n"
        "vsetvli    t0, zero, e8, m1, ta, ma    \n"
        "0:                                     \n"
        "vl4re8.v   v0, (%1)                    \n"
        "vl2re8.v   v4, (%0)                    \n"
        "addi       %1, %1, 128                 \n"
        "addi       %0, %0, 64                  \n"
        "smt.vmadot v8, v0, v4                  \n"
        "smt.vmadot v10, v0, v5                 \n"
        "smt.vmadot v12, v1, v4                 \n"
        "smt.vmadot v14, v1, v5                 \n"
        "smt.vmadot v16, v2, v4                 \n"
        "smt.vmadot v18, v2, v5                 \n"
        "smt.vmadot v20, v3, v4                 \n"
        "smt.vmadot v22, v3, v5                 \n"
        "addi       %2, %2, -1                  \n"
        "bnez       %2, 0b                      \n"
        "vsetvli    t0, zero, e64, m2, ta, ma   \n"
        "vsseg2e64.v v8, (%3)                   \n"
        "addi       %3, %3, 128                 \n"
        "vsseg2e64.v v12, (%3)                  \n"
        "addi       %3, %3, 128                 \n"
        "vsseg2e64.v v16, (%3)                  \n"
        "addi       %3, %3, 128                 \n"
        "vsseg2e64.v v20, (%3)                  \n"
        : "+&r"(pA), "+&r"(pB), "+&r"(nn), "+&r"(outptr)
        : "r"(k)
        : "memory", "t0", "vl", "vtype",
        "v0", "v1", "v2", "v3", "v4", "v5",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

int convolution_im2col_gemm_int8_xsmtvdot(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h,
                                          const Option& opt)
{
    const int M = top_blob.c * top_blob.elempack;
    const int N = top_blob.w * top_blob.h;
    const int nn = AT.w / 64;

    // reuse 16 kb of input and 8 kb of weights per k tile
    const int TILE_K = 128;

    const int nn_M = (M + 7) / 8;
    const int nn_N = (N + 15) / 16;
    const int nn_Mgroup = std::min(nn_M, (opt.num_threads + nn_N - 1) / nn_N);
    const int num_threads = std::min(opt.num_threads, nn_Mgroup * nn_N);

    Mat BT_tileX(128 * nn, 1, num_threads, (size_t)1u, 1, opt.workspace_allocator);
    if (BT_tileX.empty())
        return -100;

    #pragma omp parallel for num_threads(num_threads)
    for (int ppij = 0; ppij < nn_Mgroup * nn_N; ppij++)
    {
        const int j = ppij / nn_Mgroup * 16;
        const int max_jj = std::min(16, N - j);
        const int group = ppij % nn_Mgroup;
        const int ppi_start = nn_M * group / nn_Mgroup;
        const int ppi_end = nn_M * (group + 1) / nn_Mgroup;

        signed char* pB = BT_tileX.channel(get_omp_thread_num());
        if (max_jj < 16)
            memset(pB, 0, 128 * nn);
        convolution_im2col_input_tile_int8_xsmtvdot(bottom_blob, pB, j, max_jj, top_blob.w, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);

        if (top_blob.elempack == 8 && max_jj == 16)
        {
            for (int k = 0; k < nn; k += TILE_K)
            {
                const int max_kk = std::min(nn - k, TILE_K);
                for (int ppi = ppi_start; ppi < ppi_end; ppi++)
                {
                    const signed char* pA = AT.row<const signed char>(ppi);
                    int* outptr = top_blob.channel(ppi);
                    convolution_gemm_transB_packed_tile_int8_xsmtvdot(pA + k * 64, pB + k * 128, outptr + j * 8, max_kk, k);
                }
            }
        }
        else
        {
            for (int ppi = ppi_start; ppi < ppi_end; ppi++)
            {
                const signed char* pA = AT.row<const signed char>(ppi);
                int tmp[16 * 8];
                convolution_gemm_transB_packed_tile_int8_xsmtvdot(pA, pB, tmp, nn, 0);

                if (top_blob.elempack == 8)
                {
                    int* outptr = top_blob.channel(ppi);
                    memcpy(outptr + j * 8, tmp, max_jj * 8 * sizeof(int));
                }
                else
                {
                    const int max_ii = std::min(8, M - ppi * 8);
                    for (int ii = 0; ii < max_ii; ii++)
                    {
                        int* outptr = top_blob.channel(ppi * 8 + ii);
                        vint32m2_t _sum = __riscv_vlse32_v_i32m2(tmp + ii, 8 * sizeof(int), max_jj);
                        __riscv_vse32_v_i32m2(outptr + j, _sum, max_jj);
                    }
                }
            }
        }
    }

    return 0;
}
#endif // NCNN_INT8 && NCNN_XSMTVDOT

} // namespace ncnn
