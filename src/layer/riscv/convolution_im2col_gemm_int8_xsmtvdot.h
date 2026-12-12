// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static inline vint8m1_t convolution_im2col_load_int8(const signed char* ptr, int stride, size_t vl)
{
    return stride == 1 ? __riscv_vle8_v_i8m1(ptr, vl) : __riscv_vlse8_v_i8m1(ptr, stride, vl);
}

static void convolution_im2col_pack_A_tile_int8(const Mat& kernel, Mat& AT, int i, int max_ii, int k, int max_kk, int inch, int maxk)
{
    const signed char* kernel_ptr = kernel;
    signed char* pp = AT;
    const int q_start = k / maxk;
    const int q_end = std::min(inch, (k + max_kk) / maxk);
    const size_t K = (size_t)inch * maxk;

    const int mm = (max_ii + 3) / 4 * 4;

    // interleave output pairs for vsseg2e64
    int ii = 0;
    for (; ii + 7 < mm; ii += 8)
    {
        int q = q_start;
        if (ii + 7 < max_ii)
        {
            for (; q + 7 < q_end; q += 8)
            {
                const signed char* pA = kernel_ptr + (size_t)(i + ii) * K + q * maxk;
                for (int kk = 0; kk < maxk; kk++)
                {
                    vint8m1_t _p0 = convolution_im2col_load_int8(pA + 0 * K, maxk, 8);
                    vint8m1_t _p1 = convolution_im2col_load_int8(pA + 1 * K, maxk, 8);
                    vint8m1_t _p2 = convolution_im2col_load_int8(pA + 2 * K, maxk, 8);
                    vint8m1_t _p3 = convolution_im2col_load_int8(pA + 3 * K, maxk, 8);
                    vint8m1_t _p4 = convolution_im2col_load_int8(pA + 4 * K, maxk, 8);
                    vint8m1_t _p5 = convolution_im2col_load_int8(pA + 5 * K, maxk, 8);
                    vint8m1_t _p6 = convolution_im2col_load_int8(pA + 6 * K, maxk, 8);
                    vint8m1_t _p7 = convolution_im2col_load_int8(pA + 7 * K, maxk, 8);

                    __riscv_vse8_v_i8m1(pp + 0, _p0, 8);
                    __riscv_vse8_v_i8m1(pp + 8, _p1, 8);
                    __riscv_vse8_v_i8m1(pp + 16, _p4, 8);
                    __riscv_vse8_v_i8m1(pp + 24, _p5, 8);
                    __riscv_vse8_v_i8m1(pp + 32, _p2, 8);
                    __riscv_vse8_v_i8m1(pp + 40, _p3, 8);
                    __riscv_vse8_v_i8m1(pp + 48, _p6, 8);
                    __riscv_vse8_v_i8m1(pp + 56, _p7, 8);

                    pA++;
                    pp += 64;
                }
            }
        }

        for (; q < q_end; q += 8)
        {
            const int max_qq = std::min(q_end - q, 8);
            const signed char* pA = kernel_ptr + (size_t)(i + ii) * K + q * maxk;
            for (int kk = 0; kk < maxk; kk++)
            {
                static const int order[8] = {0, 1, 4, 5, 2, 3, 6, 7};
                memset(pp, 0, 64);
                for (int p = 0; p < std::min(8, max_ii - ii); p++)
                {
                    vint8m1_t _p = convolution_im2col_load_int8(pA + p * K, maxk, max_qq);
                    __riscv_vse8_v_i8m1(pp + order[p] * 8, _p, max_qq);
                }

                pA++;
                pp += 64;
            }
        }
    }

    for (; ii + 3 < mm; ii += 4)
    {
        const int max_iii = max_ii - ii;
        for (int q = q_start; q < q_end; q += 8)
        {
            const int max_qq = std::min(q_end - q, 8);
            const signed char* pA = kernel_ptr + (size_t)(i + ii) * K + q * maxk;
            for (int kk = 0; kk < maxk; kk++)
            {
                if (max_iii < 4 || max_qq < 8)
                    memset(pp, 0, 32);

                for (int p = 0; p < max_iii; p++)
                {
                    vint8m1_t _p = convolution_im2col_load_int8(pA + p * K, maxk, max_qq);
                    __riscv_vse8_v_i8m1(pp + p * 8, _p, max_qq);
                }

                pA++;
                pp += 32;
            }
        }
    }
}

static inline void convolution_im2col_pack32_int8(const signed char* sptr, signed char* pp, int size, int stride, int hstep)
{
    int64_t* ptr = (int64_t*)pp;
    for (int i = 0; i < size; i += 8)
    {
        const size_t vl = std::min(size - i, 8);
        vint64m2x4_t _p;
        if (stride == 1)
            _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr + i * 4, vl);
        else
            _p = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr + i * 4 * stride, stride * 32, vl);

        __riscv_vse64_v_i64m2(ptr + 0 * hstep + i, __riscv_vget_v_i64m2x4_i64m2(_p, 0), vl);
        __riscv_vse64_v_i64m2(ptr + 1 * hstep + i, __riscv_vget_v_i64m2x4_i64m2(_p, 1), vl);
        __riscv_vse64_v_i64m2(ptr + 2 * hstep + i, __riscv_vget_v_i64m2x4_i64m2(_p, 2), vl);
        __riscv_vse64_v_i64m2(ptr + 3 * hstep + i, __riscv_vget_v_i64m2x4_i64m2(_p, 3), vl);
    }
}

static inline void convolution_im2col_pack1_int8(const signed char* sptr, signed char* pp, int size, int stride, size_t cstep)
{
    vint8m1_t _p0 = convolution_im2col_load_int8(sptr, stride, size);
    vint8m1_t _p1 = convolution_im2col_load_int8(sptr + cstep, stride, size);
    vint8m1_t _p2 = convolution_im2col_load_int8(sptr + cstep * 2, stride, size);
    vint8m1_t _p3 = convolution_im2col_load_int8(sptr + cstep * 3, stride, size);
    vint8m1_t _p4 = convolution_im2col_load_int8(sptr + cstep * 4, stride, size);
    vint8m1_t _p5 = convolution_im2col_load_int8(sptr + cstep * 5, stride, size);
    vint8m1_t _p6 = convolution_im2col_load_int8(sptr + cstep * 6, stride, size);
    vint8m1_t _p7 = convolution_im2col_load_int8(sptr + cstep * 7, stride, size);
    __riscv_vsseg8e8_v_i8m1x8(pp, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), size);
}

template<int N>
static inline void convolution_im2col_input_tile_conv1x1s1d1_int8(const Mat& bottom_blob, signed char* pp, int j, int max_jj, int k, int max_kk)
{
    const int elempack = bottom_blob.elempack;
    const int q_end = std::min(bottom_blob.c * elempack, k + max_kk);

    if (elempack == 32)
    {
        for (int q = k; q < q_end; q += 32)
        {
            const signed char* sptr = bottom_blob.channel(q / 32);
            convolution_im2col_pack32_int8(sptr + j * 32, pp, max_jj, 1, N);
            pp += N * 32;
        }
        return;
    }

    int q = k;
    if (elempack == 1)
    {
        for (; q + 7 < q_end; q += 8)
        {
            const signed char* sptr = bottom_blob.channel(q);
            convolution_im2col_pack1_int8(sptr + j, pp, max_jj, 1, bottom_blob.cstep);
            pp += N * 8;
        }
    }

    for (; q < q_end; q++)
    {
        const signed char* sptr = bottom_blob.channel(q / elempack);
        vint8m1_t _p = convolution_im2col_load_int8(sptr + j * elempack + q % elempack, elempack, max_jj);
        __riscv_vsse8_v_i8m1(pp + q % 8, 8, _p, max_jj);
        if (q % 8 == 7)
            pp += N * 8;
    }
}

template<int N>
static inline void convolution_im2col_input_tile_int8(const Mat& bottom_blob, signed char* pp, int j, int max_jj, int k, int max_kk, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h)
{
    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;
    const int maxk = kernel_w * kernel_h;

    if (max_jj < N)
        memset(pp, 0, N * max_kk);
    else if (inch % 8 != 0 && k + max_kk >= inch * maxk)
        memset(pp + N * (max_kk - 8 * maxk), 0, N * 8 * maxk);

    if (kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1)
    {
        convolution_im2col_input_tile_conv1x1s1d1_int8<N>(bottom_blob, pp, j, max_jj, k, max_kk);
        return;
    }

    const int outw = (w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const int q_start = k / maxk;
    const int q_end = std::min(inch, (k + max_kk) / maxk);

    int jj = 0;
    while (jj < max_jj)
    {
        const int dy = (j + jj) / outw;
        const int dx = (j + jj) % outw;
        const int size = std::min(max_jj - jj, outw - dx);
        const size_t offset = (size_t)dy * stride_h * w + dx * stride_w;

        int q = q_start;
        if (elempack == 32)
        {
            for (; q < q_end; q += 32)
            {
                const signed char* img = bottom_blob.channel(q / 32);
                for (int u = 0; u < kernel_h; u++)
                {
                    for (int v = 0; v < kernel_w; v++)
                    {
                        const signed char* sptr = img + (offset + u * dilation_h * w + v * dilation_w) * 32;
                        signed char* ptr = pp + ((q - q_start) * maxk + (u * kernel_w + v) * 8) * N + jj * 8;
                        convolution_im2col_pack32_int8(sptr, ptr, size, stride_w, maxk * N);
                    }
                }
            }
        }
        if (elempack == 1)
        {
            for (; q + 7 < q_end; q += 8)
            {
                const signed char* img = bottom_blob.channel(q);
                for (int u = 0; u < kernel_h; u++)
                {
                    for (int v = 0; v < kernel_w; v++)
                    {
                        const signed char* sptr = img + offset + u * dilation_h * w + v * dilation_w;
                        signed char* ptr = pp + ((q - q_start) * maxk + (u * kernel_w + v) * 8) * N + jj * 8;
                        convolution_im2col_pack1_int8(sptr, ptr, size, stride_w, bottom_blob.cstep);
                    }
                }
            }
        }

        for (; q < q_end; q++)
        {
            const signed char* img = bottom_blob.channel(q / elempack);
            for (int u = 0; u < kernel_h; u++)
            {
                for (int v = 0; v < kernel_w; v++)
                {
                    const signed char* sptr = img + (offset + u * dilation_h * w + v * dilation_w) * elempack + q % elempack;
                    signed char* ptr = pp + ((q - q_start) / 8 * maxk + u * kernel_w + v) * N * 8 + jj * 8;
                    vint8m1_t _p = convolution_im2col_load_int8(sptr, stride_w * elempack, size);
                    __riscv_vsse8_v_i8m1(ptr + q % 8, 8, _p, size);
                }
            }
        }

        jj += size;
    }
}

static void convolution_im2col_input_tile_int8(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h)
{
    signed char* pp = B;
    const int nn = (max_jj + 3) / 4 * 4;

    int jj = 0;
    for (; jj + 15 < nn; jj += 16)
    {
        convolution_im2col_input_tile_int8<16>(bottom_blob, pp, j + jj, std::min(16, max_jj - jj), k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);
        pp += 16 * max_kk;
    }
    for (; jj + 7 < nn; jj += 8)
    {
        convolution_im2col_input_tile_int8<8>(bottom_blob, pp, j + jj, std::min(8, max_jj - jj), k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);
        pp += 8 * max_kk;
    }
    for (; jj + 3 < nn; jj += 4)
    {
        convolution_im2col_input_tile_int8<4>(bottom_blob, pp, j + jj, std::min(4, max_jj - jj), k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);
        pp += 4 * max_kk;
    }
}

static inline void convolution_gemm_transB_packed_tile_8x16_int8(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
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

static inline void convolution_gemm_transB_packed_tile_8x8_int8(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
{
    int nn = max_kk / 8;

    // 8x8
    asm volatile(
        "beqz       %4, 1f                      \n"
        "vsetvli    t0, zero, e64, m2, ta, ma   \n"
        "vlseg2e64.v v8, (%3)                   \n"
        "addi       %3, %3, 128                 \n"
        "vlseg2e64.v v12, (%3)                  \n"
        "addi       %3, %3, -128                \n"
        "j          2f                          \n"
        "1:                                     \n"
        "vsetvli    t0, zero, e32, m8, ta, ma   \n"
        "vmv.v.i    v8, 0                       \n"
        "2:                                     \n"
        "vsetvli    t0, zero, e8, m1, ta, ma    \n"
        "0:                                     \n"
        "vl2re8.v   v0, (%1)                    \n"
        "vl2re8.v   v4, (%0)                    \n"
        "addi       %1, %1, 64                  \n"
        "addi       %0, %0, 64                  \n"
        "smt.vmadot v8, v0, v4                  \n"
        "smt.vmadot v10, v0, v5                 \n"
        "smt.vmadot v12, v1, v4                 \n"
        "smt.vmadot v14, v1, v5                 \n"
        "addi       %2, %2, -1                  \n"
        "bnez       %2, 0b                      \n"
        "vsetvli    t0, zero, e64, m2, ta, ma   \n"
        "vsseg2e64.v v8, (%3)                   \n"
        "addi       %3, %3, 128                 \n"
        "vsseg2e64.v v12, (%3)                  \n"
        : "+&r"(pA),    // %0
        "+&r"(pB),    // %1
        "+&r"(nn),    // %2
        "+&r"(outptr) // %3
        : "r"(k)        // %4
        : "memory", "t0", "vl", "vtype",
        "v0", "v1", "v4", "v5",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}

static inline void convolution_gemm_transB_packed_tile_8x4_int8(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
{
    int nn = max_kk / 8;

    // 8x4
    asm volatile(
        "beqz       %4, 1f                      \n"
        "vsetvli    t0, zero, e64, m2, ta, ma   \n"
        "vlseg2e64.v v8, (%3)                   \n"
        "j          2f                          \n"
        "1:                                     \n"
        "vsetvli    t0, zero, e32, m4, ta, ma   \n"
        "vmv.v.i    v8, 0                       \n"
        "2:                                     \n"
        "vsetvli    t0, zero, e8, m1, ta, ma    \n"
        "0:                                     \n"
        "vl1re8.v   v0, (%1)                    \n"
        "vl2re8.v   v4, (%0)                    \n"
        "addi       %1, %1, 32                  \n"
        "addi       %0, %0, 64                  \n"
        "smt.vmadot v8, v0, v4                  \n"
        "smt.vmadot v10, v0, v5                 \n"
        "addi       %2, %2, -1                  \n"
        "bnez       %2, 0b                      \n"
        "vsetvli    t0, zero, e64, m2, ta, ma   \n"
        "vsseg2e64.v v8, (%3)                   \n"
        : "+&r"(pA),    // %0
        "+&r"(pB),    // %1
        "+&r"(nn),    // %2
        "+&r"(outptr) // %3
        : "r"(k)        // %4
        : "memory", "t0", "vl", "vtype",
        "v0", "v4", "v5",
        "v8", "v9", "v10", "v11");
}

static inline void convolution_gemm_transB_packed_tile_4x16_int8(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
{
    int nn = max_kk / 8;

    // 4x16
    asm volatile(
        "beqz       %4, 1f                      \n"
        "vl8re32.v  v8, (%3)                    \n"
        "j          2f                          \n"
        "1:                                     \n"
        "vsetvli    t0, zero, e32, m8, ta, ma   \n"
        "vmv.v.i    v8, 0                       \n"
        "2:                                     \n"
        "vsetvli    t0, zero, e8, m1, ta, ma    \n"
        "0:                                     \n"
        "vl4re8.v   v0, (%1)                    \n"
        "vl1re8.v   v4, (%0)                    \n"
        "addi       %1, %1, 128                 \n"
        "addi       %0, %0, 32                  \n"
        "smt.vmadot v8, v0, v4                  \n"
        "smt.vmadot v10, v1, v4                 \n"
        "smt.vmadot v12, v2, v4                 \n"
        "smt.vmadot v14, v3, v4                 \n"
        "addi       %2, %2, -1                  \n"
        "bnez       %2, 0b                      \n"
        "vs8r.v     v8, (%3)                    \n"
        : "+&r"(pA),    // %0
        "+&r"(pB),    // %1
        "+&r"(nn),    // %2
        "+&r"(outptr) // %3
        : "r"(k)        // %4
        : "memory", "t0", "vl", "vtype",
        "v0", "v1", "v2", "v3", "v4",
        "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}

static inline void convolution_gemm_transB_packed_tile_4x8_int8(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
{
    int nn = max_kk / 8;

    // 4x8
    asm volatile(
        "beqz       %4, 1f                      \n"
        "vl4re32.v  v8, (%3)                    \n"
        "j          2f                          \n"
        "1:                                     \n"
        "vsetvli    t0, zero, e32, m4, ta, ma   \n"
        "vmv.v.i    v8, 0                       \n"
        "2:                                     \n"
        "vsetvli    t0, zero, e8, m1, ta, ma    \n"
        "0:                                     \n"
        "vl2re8.v   v0, (%1)                    \n"
        "vl1re8.v   v4, (%0)                    \n"
        "addi       %1, %1, 64                  \n"
        "addi       %0, %0, 32                  \n"
        "smt.vmadot v8, v0, v4                  \n"
        "smt.vmadot v10, v1, v4                 \n"
        "addi       %2, %2, -1                  \n"
        "bnez       %2, 0b                      \n"
        "vs4r.v     v8, (%3)                    \n"
        : "+&r"(pA),    // %0
        "+&r"(pB),    // %1
        "+&r"(nn),    // %2
        "+&r"(outptr) // %3
        : "r"(k)        // %4
        : "memory", "t0", "vl", "vtype",
        "v0", "v1", "v4",
        "v8", "v9", "v10", "v11");
}

static inline void convolution_gemm_transB_packed_tile_4x4_int8(const signed char* pA, const signed char* pB, int* outptr, int k, int max_kk)
{
    int nn = max_kk / 8;

    // 4x4, use two independent accumulators
    asm volatile(
        "vsetvli    t0, zero, e32, m2, ta, ma   \n"
        "beqz       %4, 1f                      \n"
        "vl2re32.v  v8, (%3)                    \n"
        "j          2f                          \n"
        "1:                                     \n"
        "vmv.v.i    v8, 0                       \n"
        "2:                                     \n"
        "vmv.v.i    v10, 0                      \n"
        "vsetvli    t0, zero, e8, m1, ta, ma    \n"
        "andi       t0, %2, 1                   \n"
        "srli       %2, %2, 1                   \n"
        "beqz       %2, 3f                      \n"
        "0:                                     \n"
        "vl2re8.v   v0, (%1)                    \n"
        "vl2re8.v   v4, (%0)                    \n"
        "addi       %1, %1, 64                  \n"
        "addi       %0, %0, 64                  \n"
        "smt.vmadot v8, v0, v4                  \n"
        "smt.vmadot v10, v1, v5                 \n"
        "addi       %2, %2, -1                  \n"
        "bnez       %2, 0b                      \n"
        "3:                                     \n"
        "beqz       t0, 4f                      \n"
        "vl1re8.v   v0, (%1)                    \n"
        "vl1re8.v   v4, (%0)                    \n"
        "smt.vmadot v8, v0, v4                  \n"
        "4:                                     \n"
        "vsetvli    t0, zero, e32, m2, ta, ma   \n"
        "vadd.vv    v8, v8, v10                 \n"
        "vs2r.v     v8, (%3)                    \n"
        : "+&r"(pA),    // %0
        "+&r"(pB),    // %1
        "+&r"(nn),    // %2
        "+&r"(outptr) // %3
        : "r"(k)        // %4
        : "memory", "t0", "vl", "vtype",
        "v0", "v1", "v4", "v5",
        "v8", "v9", "v10", "v11");
}

template<int M, int N>
static inline void convolution_gemm_transB_packed_tile_int8(const signed char* pA, const signed char* pB, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end, int offset)
{
    int tmp[M * N];
    int* outptr;
    if (top_blob.elempack == 8 && max_jj == N)
    {
        outptr = top_blob.channel(i / 8);
        outptr += j * 8;
    }
    else
    {
        outptr = k == 0 && k_end ? tmp : (int*)topT_tile + offset;
    }

    if (M == 8 && N == 16)
        convolution_gemm_transB_packed_tile_8x16_int8(pA, pB, outptr, k, max_kk);
    else if (M == 8 && N == 8)
        convolution_gemm_transB_packed_tile_8x8_int8(pA, pB, outptr, k, max_kk);
    else if (M == 8 && N == 4)
        convolution_gemm_transB_packed_tile_8x4_int8(pA, pB, outptr, k, max_kk);
    else if (M == 4 && N == 16)
        convolution_gemm_transB_packed_tile_4x16_int8(pA, pB, outptr, k, max_kk);
    else if (M == 4 && N == 8)
        convolution_gemm_transB_packed_tile_4x8_int8(pA, pB, outptr, k, max_kk);
    else if (M == 4 && N == 4)
        convolution_gemm_transB_packed_tile_4x4_int8(pA, pB, outptr, k, max_kk);

    if (!k_end)
        return;

    if (top_blob.elempack == 8)
    {
        if (max_jj < N)
        {
            int* ptr = top_blob.channel(i / 8);
            memcpy(ptr + j * 8, outptr, max_jj * 8 * sizeof(int));
        }
    }
    else
    {
        for (int p = 0; p < max_ii; p++)
        {
            int* ptr = top_blob.channel(i + p);
            vint32m2_t _sum = __riscv_vlse32_v_i32m2(outptr + p, M * sizeof(int), max_jj);
            __riscv_vse32_v_i32m2(ptr + j, _sum, max_jj);
        }
    }
}

static void convolution_gemm_transB_packed_tile_int8(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end)
{
    const signed char* pA = AT_tile;
    const int mm = (max_ii + 3) / 4 * 4;
    const int nn = (max_jj + 3) / 4 * 4;

    int ii = 0;
    for (; ii + 7 < mm; ii += 8)
    {
        const signed char* pB = BT_tile;

        int jj = 0;
        for (; jj + 15 < nn; jj += 16)
        {
            convolution_gemm_transB_packed_tile_int8<8, 16>(pA, pB, topT_tile, top_blob, i + ii, std::min(8, max_ii - ii), j + jj, std::min(16, max_jj - jj), k, max_kk, k_end, ii * nn + jj * 8);
            pB += 16 * max_kk;
        }
        for (; jj + 7 < nn; jj += 8)
        {
            convolution_gemm_transB_packed_tile_int8<8, 8>(pA, pB, topT_tile, top_blob, i + ii, std::min(8, max_ii - ii), j + jj, std::min(8, max_jj - jj), k, max_kk, k_end, ii * nn + jj * 8);
            pB += 8 * max_kk;
        }
        for (; jj + 3 < nn; jj += 4)
        {
            convolution_gemm_transB_packed_tile_int8<8, 4>(pA, pB, topT_tile, top_blob, i + ii, std::min(8, max_ii - ii), j + jj, std::min(4, max_jj - jj), k, max_kk, k_end, ii * nn + jj * 8);
            pB += 4 * max_kk;
        }

        pA += 8 * max_kk;
    }
    for (; ii + 3 < mm; ii += 4)
    {
        const signed char* pB = BT_tile;

        int jj = 0;
        for (; jj + 15 < nn; jj += 16)
        {
            convolution_gemm_transB_packed_tile_int8<4, 16>(pA, pB, topT_tile, top_blob, i + ii, std::min(4, max_ii - ii), j + jj, std::min(16, max_jj - jj), k, max_kk, k_end, ii * nn + jj * 4);
            pB += 16 * max_kk;
        }
        for (; jj + 7 < nn; jj += 8)
        {
            convolution_gemm_transB_packed_tile_int8<4, 8>(pA, pB, topT_tile, top_blob, i + ii, std::min(4, max_ii - ii), j + jj, std::min(8, max_jj - jj), k, max_kk, k_end, ii * nn + jj * 4);
            pB += 8 * max_kk;
        }
        for (; jj + 3 < nn; jj += 4)
        {
            convolution_gemm_transB_packed_tile_int8<4, 4>(pA, pB, topT_tile, top_blob, i + ii, std::min(4, max_ii - ii), j + jj, std::min(4, max_jj - jj), k, max_kk, k_end, ii * nn + jj * 4);
            pB += 4 * max_kk;
        }

        pA += 4 * max_kk;
    }
}
