// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "mat.h"
#include <riscv_vector.h>

namespace ncnn {

#if NCNN_INT8 && NCNN_XSMTVDOT
int convolution_im2col_gemm_transform_kernel_int8_xsmtvdot(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, int kernel_h, const Option& opt)
{
    const int maxk = kernel_w * kernel_h;
    const int M = outch;
    const int K = (inch + 7) / 8 * 8 * maxk;

    const int TILE_M = 8;
    const int nn_M = (M + TILE_M - 1) / TILE_M;

    AT.create(TILE_M * K, nn_M, (size_t)1u, 1);
    if (AT.empty())
        return -100;

    // src = kw-kh-inch-outch
    // dst = 8i-8o-kw-kh-inch/8-outch/8 with zero padding
    // interleave output pairs for vsseg2e64
    static const int order[8] = {0, 1, 4, 5, 2, 3, 6, 7};

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ppi = 0; ppi < nn_M; ppi++)
    {
        const int i = ppi * TILE_M;
        const int max_ii = std::min(M - i, TILE_M);
        signed char* pp = AT.row<signed char>(ppi);

        for (int q = 0; q < inch; q += 8)
        {
            const int max_qq = std::min(8, inch - q);
            for (int k = 0; k < maxk; k++)
            {
                const signed char* kptr = (const signed char*)kernel + ((size_t)i * inch + q) * maxk + k;
                for (int ii = 0; ii < TILE_M; ii++)
                {
                    const int p = order[ii];
                    if (p >= max_ii || max_qq < 8)
                        memset(pp, 0, 8);
                    if (p < max_ii)
                    {
                        vint8m1_t _w = __riscv_vlse8_v_i8m1(kptr + (size_t)p * inch * maxk, maxk, max_qq);
                        __riscv_vse8_v_i8m1(pp, _w, max_qq);
                    }
                    pp += 8;
                }
            }
        }
    }

    return 0;
}

static inline vint8m1_t convolution_im2col_load_int8(const signed char* ptr, int stride, size_t vl)
{
    return stride == 1 ? __riscv_vle8_v_i8m1(ptr, vl) : __riscv_vlse8_v_i8m1(ptr, stride, vl);
}

static inline void convolution_im2col_input_tile_int8_impl(const Mat& bottom_blob, signed char* pp, size_t offset, int size, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w)
{
    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;
    const int maxk = kernel_w * kernel_h;

    // 16 spatial positions with 8 input channels per dot product
    const int hstep = 16 * 8;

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
                    int64_t* ptr = (int64_t*)(pp + (q * 4 * maxk + u * kernel_w + v) * hstep);
                    for (int i = 0; i < size; i += 8)
                    {
                        const size_t vl = std::min(size - i, 8);
                        vint64m2x4_t _p;
                        if (stride_w == 1)
                            _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr + i * 4, vl);
                        else
                            _p = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr + i * 4 * stride_w, stride_w * 32, vl);

                        __riscv_vse64_v_i64m2(ptr + 0 * maxk * 16 + i, __riscv_vget_v_i64m2x4_i64m2(_p, 0), vl);
                        __riscv_vse64_v_i64m2(ptr + 1 * maxk * 16 + i, __riscv_vget_v_i64m2x4_i64m2(_p, 1), vl);
                        __riscv_vse64_v_i64m2(ptr + 2 * maxk * 16 + i, __riscv_vget_v_i64m2x4_i64m2(_p, 2), vl);
                        __riscv_vse64_v_i64m2(ptr + 3 * maxk * 16 + i, __riscv_vget_v_i64m2x4_i64m2(_p, 3), vl);
                    }
                }
            }
        }
        return;
    }

    int q = 0;
    if (elempack == 1)
    {
        const size_t cstep = bottom_blob.cstep;
        for (; q + 7 < inch; q += 8)
        {
            const signed char* img = bottom_blob.channel(q);
            for (int u = 0; u < kernel_h; u++)
            {
                for (int v = 0; v < kernel_w; v++)
                {
                    const signed char* sptr = img + offset + u * dilation_h * w + v * dilation_w;
                    signed char* ptr = pp + (q / 8 * maxk + u * kernel_w + v) * hstep;
                    vint8m1_t _p0 = convolution_im2col_load_int8(sptr, stride_w, size);
                    vint8m1_t _p1 = convolution_im2col_load_int8(sptr + cstep, stride_w, size);
                    vint8m1_t _p2 = convolution_im2col_load_int8(sptr + cstep * 2, stride_w, size);
                    vint8m1_t _p3 = convolution_im2col_load_int8(sptr + cstep * 3, stride_w, size);
                    vint8m1_t _p4 = convolution_im2col_load_int8(sptr + cstep * 4, stride_w, size);
                    vint8m1_t _p5 = convolution_im2col_load_int8(sptr + cstep * 5, stride_w, size);
                    vint8m1_t _p6 = convolution_im2col_load_int8(sptr + cstep * 6, stride_w, size);
                    vint8m1_t _p7 = convolution_im2col_load_int8(sptr + cstep * 7, stride_w, size);
                    __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), size);
                }
            }
        }
    }

    for (; q < inch; q++)
    {
        const signed char* img = bottom_blob.channel(q / elempack);
        for (int u = 0; u < kernel_h; u++)
        {
            for (int v = 0; v < kernel_w; v++)
            {
                const signed char* sptr = img + (offset + u * dilation_h * w + v * dilation_w) * elempack + q % elempack;
                signed char* ptr = pp + (q / 8 * maxk + u * kernel_w + v) * hstep;
                vint8m1_t _p = convolution_im2col_load_int8(sptr, stride_w * elempack, size);
                __riscv_vsse8_v_i8m1(ptr + q % 8, 8, _p, size);
            }
        }
    }
}

static void convolution_im2col_input_tile_int8_xsmtvdot(const Mat& bottom_blob, signed char* pp, int j, int max_jj, int outw, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w,
        int stride_h)
{
    if (kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1)
    {
        convolution_im2col_input_tile_int8_impl(bottom_blob, pp, j, max_jj, 1, 1, 1, 1, 1);
        return;
    }

    int jj = 0;
    while (jj < max_jj)
    {
        const int dy = (j + jj) / outw;
        const int dx = (j + jj) % outw;
        const int size = std::min(max_jj - jj, outw - dx);
        const size_t offset = (size_t)dy * stride_h * bottom_blob.w + dx * stride_w;
        convolution_im2col_input_tile_int8_impl(bottom_blob, pp + jj * 8, offset, size, kernel_w, kernel_h, dilation_w, dilation_h, stride_w);
        jj += size;
    }
}

static inline void convolution_gemm_transB_packed_tile_int8_xsmtvdot(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
{
    int nn = max_kk / 8;

    // 8x16
    // v0-v3 input, v4-v5 weight, v8-v23 sum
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
        : "+&r"(pA),    // %0
        "+&r"(pB),    // %1
        "+&r"(nn),    // %2
        "+&r"(outptr) // %3
        : "r"(k)        // %4
        : "memory", "t0", "vl", "vtype",
        "v0", "v1", "v2", "v3", "v4", "v5",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
        "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

int convolution_im2col_gemm_int8_xsmtvdot(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h,
        const Option& opt)
{
    const int maxk = kernel_w * kernel_h;
    const int inch = bottom_blob.c * bottom_blob.elempack;
    const int M = top_blob.c * top_blob.elempack;
    const int N = top_blob.w * top_blob.h;
    const int K = (inch + 7) / 8 * 8 * maxk;

    const int TILE_M = 8;
    const int TILE_N = 16;
    const int TILE_K = 1024;

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_Mgroup = std::min(nn_M, (opt.num_threads + nn_N - 1) / nn_N);
    const int nn_MN = nn_Mgroup * nn_N;
    const int num_threads = std::min(opt.num_threads, nn_MN);

    Mat BT_tileX(TILE_N * K, 1, num_threads, (size_t)1u, 1, opt.workspace_allocator);
    if (BT_tileX.empty())
        return -100;

    #pragma omp parallel for num_threads(num_threads)
    for (int ppij = 0; ppij < nn_MN; ppij++)
    {
        const int ppj = ppij / nn_Mgroup;
        const int ppi_group = ppij % nn_Mgroup;
        const int ppi_start = nn_M * ppi_group / nn_Mgroup;
        const int ppi_end = nn_M * (ppi_group + 1) / nn_Mgroup;
        const int j = ppj * TILE_N;
        const int max_jj = std::min(N - j, TILE_N);

        signed char* pB = BT_tileX.channel(get_omp_thread_num());
        if (max_jj < TILE_N)
            memset(pB, 0, TILE_N * K);
        else if (inch % 8 != 0)
            memset(pB + TILE_N * (K - 8 * maxk), 0, TILE_N * 8 * maxk);

        convolution_im2col_input_tile_int8_xsmtvdot(bottom_blob, pB, j, max_jj, top_blob.w, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);

        if (top_blob.elempack == 8 && max_jj == TILE_N)
        {
            for (int k = 0; k < K; k += TILE_K)
            {
                const int max_kk = std::min(K - k, TILE_K);
                for (int ppi = ppi_start; ppi < ppi_end; ppi++)
                {
                    const signed char* pA = AT.row<const signed char>(ppi);
                    int* outptr = top_blob.channel(ppi);
                    convolution_gemm_transB_packed_tile_int8_xsmtvdot(pA + k * TILE_M, pB + k * TILE_N, outptr + j * 8, k, max_kk);
                }
            }
        }
        else
        {
            for (int ppi = ppi_start; ppi < ppi_end; ppi++)
            {
                const signed char* pA = AT.row<const signed char>(ppi);
                int tmp[TILE_M * TILE_N];
                convolution_gemm_transB_packed_tile_int8_xsmtvdot(pA, pB, tmp, 0, K);

                if (top_blob.elempack == 8)
                {
                    int* outptr = top_blob.channel(ppi);
                    memcpy(outptr + j * 8, tmp, max_jj * 8 * sizeof(int));
                }
                else
                {
                    const int i = ppi * TILE_M;
                    const int max_ii = std::min(M - i, TILE_M);
                    for (int ii = 0; ii < max_ii; ii++)
                    {
                        int* outptr = top_blob.channel(i + ii);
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
