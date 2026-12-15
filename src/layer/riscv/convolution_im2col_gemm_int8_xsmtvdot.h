// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_XSMTVDOTII && !__riscv_xsmtvdotii
void convolution_gemm_transB_slide_tile_int8_xsmtvdotii(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end, int kernel_w, int rowstep);
#endif

static void convolution_im2col_pack_A_tile_int8(const Mat& kernel, Mat& AT, int i, int max_ii, int k, int max_kk, int inch, int maxk)
{
    const signed char* kernel_ptr = kernel;
    signed char* pp = AT;
    const int q_start = k / maxk;
    const int q_end = std::min(inch, (k + max_kk) / maxk);
    const size_t A_hstep = (size_t)inch * maxk;
    const int max_ii_padded = (max_ii + 3) / 4 * 4;

    // interleave output channels for vsseg2e64
    // from 0 1 2 3 4 5 6 7
    // to   0 1 4 5 2 3 6 7
    int ii = 0;
    for (; ii + 7 < max_ii_padded; ii += 8)
    {
        const int outch = std::min(8, max_ii - ii);
        for (int q = q_start; q < q_end; q += 8)
        {
            const size_t vl = std::min(8, q_end - q);
            const signed char* pA = kernel_ptr + (size_t)(i + ii) * A_hstep + q * maxk;

            for (int kk = 0; kk < maxk; kk++)
            {
                vint8m1_t _p0;
                vint8m1_t _p1;
                vint8m1_t _p2;
                vint8m1_t _p3;
                vint8m1_t _p4;
                vint8m1_t _p5;
                vint8m1_t _p6;
                vint8m1_t _p7;
                if (maxk == 1)
                {
                    _p0 = __riscv_vle8_v_i8m1(pA, vl);
                    _p1 = __riscv_vle8_v_i8m1(pA + A_hstep, vl);
                    _p2 = __riscv_vle8_v_i8m1(pA + A_hstep * 2, vl);
                    _p3 = __riscv_vle8_v_i8m1(pA + A_hstep * 3, vl);
                    _p4 = __riscv_vle8_v_i8m1(pA + A_hstep * 4, vl);
                    _p5 = outch > 5 ? __riscv_vle8_v_i8m1(pA + A_hstep * 5, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p6 = outch > 6 ? __riscv_vle8_v_i8m1(pA + A_hstep * 6, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p7 = outch > 7 ? __riscv_vle8_v_i8m1(pA + A_hstep * 7, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                }
                else
                {
                    _p0 = __riscv_vlse8_v_i8m1(pA, maxk, vl);
                    _p1 = __riscv_vlse8_v_i8m1(pA + A_hstep, maxk, vl);
                    _p2 = __riscv_vlse8_v_i8m1(pA + A_hstep * 2, maxk, vl);
                    _p3 = __riscv_vlse8_v_i8m1(pA + A_hstep * 3, maxk, vl);
                    _p4 = __riscv_vlse8_v_i8m1(pA + A_hstep * 4, maxk, vl);
                    _p5 = outch > 5 ? __riscv_vlse8_v_i8m1(pA + A_hstep * 5, maxk, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p6 = outch > 6 ? __riscv_vlse8_v_i8m1(pA + A_hstep * 6, maxk, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p7 = outch > 7 ? __riscv_vlse8_v_i8m1(pA + A_hstep * 7, maxk, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                }

                if (vl < 8)
                    memset(pp, 0, 8 * 8);

                __riscv_vse8_v_i8m1(pp + 0, _p0, vl);
                __riscv_vse8_v_i8m1(pp + 8, _p1, vl);
                __riscv_vse8_v_i8m1(pp + 16, _p4, vl);
                __riscv_vse8_v_i8m1(pp + 24, _p5, vl);
                __riscv_vse8_v_i8m1(pp + 32, _p2, vl);
                __riscv_vse8_v_i8m1(pp + 40, _p3, vl);
                __riscv_vse8_v_i8m1(pp + 48, _p6, vl);
                __riscv_vse8_v_i8m1(pp + 56, _p7, vl);

                pA++;
                pp += 8 * 8;
            }
        }
    }
    for (; ii + 3 < max_ii_padded; ii += 4)
    {
        const int outch = std::min(4, max_ii - ii);
        for (int q = q_start; q < q_end; q += 8)
        {
            const size_t vl = std::min(8, q_end - q);
            const signed char* pA = kernel_ptr + (size_t)(i + ii) * A_hstep + q * maxk;

            for (int kk = 0; kk < maxk; kk++)
            {
                vint8m1_t _p0;
                vint8m1_t _p1;
                vint8m1_t _p2;
                vint8m1_t _p3;
                if (maxk == 1)
                {
                    _p0 = __riscv_vle8_v_i8m1(pA, vl);
                    _p1 = outch > 1 ? __riscv_vle8_v_i8m1(pA + A_hstep, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p2 = outch > 2 ? __riscv_vle8_v_i8m1(pA + A_hstep * 2, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p3 = outch > 3 ? __riscv_vle8_v_i8m1(pA + A_hstep * 3, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                }
                else
                {
                    _p0 = __riscv_vlse8_v_i8m1(pA, maxk, vl);
                    _p1 = outch > 1 ? __riscv_vlse8_v_i8m1(pA + A_hstep, maxk, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p2 = outch > 2 ? __riscv_vlse8_v_i8m1(pA + A_hstep * 2, maxk, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                    _p3 = outch > 3 ? __riscv_vlse8_v_i8m1(pA + A_hstep * 3, maxk, vl) : __riscv_vmv_v_x_i8m1(0, vl);
                }

                if (vl < 8)
                    memset(pp, 0, 4 * 8);

                __riscv_vse8_v_i8m1(pp + 0, _p0, vl);
                __riscv_vse8_v_i8m1(pp + 8, _p1, vl);
                __riscv_vse8_v_i8m1(pp + 16, _p2, vl);
                __riscv_vse8_v_i8m1(pp + 24, _p3, vl);

                pA++;
                pp += 4 * 8;
            }
        }
    }
}

static inline void unpack_output_tile_int32(const int* ptr, int* outptr, size_t out_hstep, int max_ii, int max_jj, int stride)
{
    for (int ii = 0; ii < max_ii; ii++)
    {
        vint32m2_t _sum = __riscv_vlse32_v_i32m2(ptr + ii, stride * sizeof(int), max_jj);
        __riscv_vse32_v_i32m2(outptr + ii * out_hstep, _sum, max_jj);
    }
}

static void convolution_gemm_transB_packed_tile_int8(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end, const int* space_ofs)
{
    const int out_elempack = top_blob.elempack;
    const size_t out_hstep = top_blob.cstep;

    const signed char* pAT = AT_tile;
    const signed char* pBT = BT_tile;
    const int B_hstep = space_ofs ? 8 : max_kk;

    const bool use_topT = !topT_tile.empty();
    int tmp[8 * 16];
    int* outptr = use_topT ? (int*)topT_tile : tmp;

    // smt.vmadot computes four output channels and four positions at a time
    const int max_ii_padded = (max_ii + 3) / 4 * 4;
    const int max_jj_padded = (max_jj + 3) / 4 * 4;

    int ii = 0;
    for (; ii + 7 < max_ii_padded; ii += 8)
    {
        int* outptr0 = (int*)top_blob + (i + ii) * out_hstep + (size_t)j * out_elempack;

        const int outch = std::min(8, max_ii - ii);

        int jj = 0;
        for (; jj + 15 < max_jj_padded; jj += 16)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * B_hstep;
            const int size = std::min(16, max_jj - jj);
            int* ptr = out_elempack == 8 && size == 16 ? outptr0 : outptr;
            int nn_kk = max_kk / 8;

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
                "bnez       %5, 4f                      \n"

                "3:                                     \n"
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
                "bnez       %2, 3b                      \n"
                "j          6f                          \n"

                "4:                                     \n"
                "mv         t1, %5                      \n"
                "5:                                     \n"
                "lw         t0, (t1)                    \n"
                "vl2re8.v   v4, (%0)                    \n"
                "add        t0, t0, %1                  \n"
                "vl4re8.v   v0, (t0)                    \n"
                "addi       t1, t1, 4                   \n"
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
                "bnez       %2, 5b                      \n"

                "6:                                     \n"
                "vsetvli    t0, zero, e64, m2, ta, ma   \n"
                "vsseg2e64.v v8, (%3)                   \n"
                "addi       %3, %3, 128                 \n"
                "vsseg2e64.v v12, (%3)                  \n"
                "addi       %3, %3, 128                 \n"
                "vsseg2e64.v v16, (%3)                  \n"
                "addi       %3, %3, 128                 \n"
                "vsseg2e64.v v20, (%3)                  \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk),  // %2
                "+&r"(ptr)     // %3
                : "r"(k),        // %4
                "r"(space_ofs) // %5
                : "memory", "t0", "t1", "vl", "vtype",
                "v0", "v1", "v2", "v3", "v4", "v5",
                "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");

            if (k_end)
            {
                if (out_elempack == 8 && size < 16)
                    memcpy(outptr0, outptr, size * 8 * sizeof(int));
                if (out_elempack == 1)
                    unpack_output_tile_int32(outptr, outptr0, out_hstep, outch, size, 8);
            }

            if (use_topT)
                outptr += 8 * 16;
            outptr0 += size * out_elempack;
        }
        for (; jj + 7 < max_jj_padded; jj += 8)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * B_hstep;
            const int size = std::min(8, max_jj - jj);
            int* ptr = out_elempack == 8 && size == 8 ? outptr0 : outptr;
            int nn_kk = max_kk / 8;

            // 8x8
            // v0-v1 input, v4-v5 weight, v8-v15 sum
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
                "bnez       %5, 4f                      \n"

                "3:                                     \n"
                "vl2re8.v   v0, (%1)                    \n"
                "vl2re8.v   v4, (%0)                    \n"
                "addi       %1, %1, 64                  \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v0, v5                 \n"
                "smt.vmadot v12, v1, v4                 \n"
                "smt.vmadot v14, v1, v5                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 3b                      \n"
                "j          6f                          \n"

                "4:                                     \n"
                "mv         t1, %5                      \n"
                "5:                                     \n"
                "lw         t0, (t1)                    \n"
                "vl2re8.v   v4, (%0)                    \n"
                "add        t0, t0, %1                  \n"
                "vl2re8.v   v0, (t0)                    \n"
                "addi       t1, t1, 4                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v0, v5                 \n"
                "smt.vmadot v12, v1, v4                 \n"
                "smt.vmadot v14, v1, v5                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 5b                      \n"

                "6:                                     \n"
                "vsetvli    t0, zero, e64, m2, ta, ma   \n"
                "vsseg2e64.v v8, (%3)                   \n"
                "addi       %3, %3, 128                 \n"
                "vsseg2e64.v v12, (%3)                  \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk),  // %2
                "+&r"(ptr)     // %3
                : "r"(k),        // %4
                "r"(space_ofs) // %5
                : "memory", "t0", "t1", "vl", "vtype",
                "v0", "v1", "v4", "v5",
                "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");

            if (k_end)
            {
                if (out_elempack == 8 && size < 8)
                    memcpy(outptr0, outptr, size * 8 * sizeof(int));
                if (out_elempack == 1)
                    unpack_output_tile_int32(outptr, outptr0, out_hstep, outch, size, 8);
            }

            if (use_topT)
                outptr += 8 * 8;
            outptr0 += size * out_elempack;
        }
        for (; jj + 3 < max_jj_padded; jj += 4)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * B_hstep;
            const int size = std::min(4, max_jj - jj);
            int* ptr = out_elempack == 8 && size == 4 ? outptr0 : outptr;
            int nn_kk = max_kk / 8;

            // 8x4
            // v0 input, v4-v5 weight, v8-v11 sum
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
                "bnez       %5, 4f                      \n"

                "3:                                     \n"
                "vl1re8.v   v0, (%1)                    \n"
                "vl2re8.v   v4, (%0)                    \n"
                "addi       %1, %1, 32                  \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v0, v5                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 3b                      \n"
                "j          6f                          \n"

                "4:                                     \n"
                "mv         t1, %5                      \n"
                "5:                                     \n"
                "lw         t0, (t1)                    \n"
                "vl2re8.v   v4, (%0)                    \n"
                "add        t0, t0, %1                  \n"
                "vl1re8.v   v0, (t0)                    \n"
                "addi       t1, t1, 4                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v0, v5                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 5b                      \n"

                "6:                                     \n"
                "vsetvli    t0, zero, e64, m2, ta, ma   \n"
                "vsseg2e64.v v8, (%3)                   \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk),  // %2
                "+&r"(ptr)     // %3
                : "r"(k),        // %4
                "r"(space_ofs) // %5
                : "memory", "t0", "t1", "vl", "vtype",
                "v0", "v4", "v5",
                "v8", "v9", "v10", "v11");

            if (k_end)
            {
                if (out_elempack == 8 && size < 4)
                    memcpy(outptr0, outptr, size * 8 * sizeof(int));
                if (out_elempack == 1)
                    unpack_output_tile_int32(outptr, outptr0, out_hstep, outch, size, 8);
            }

            if (use_topT)
                outptr += 8 * 4;
        }

        pAT += 8 * max_kk;
    }
    for (; ii + 3 < max_ii_padded; ii += 4)
    {
        int* outptr0 = (int*)top_blob + (i + ii) * out_hstep + (size_t)j * out_elempack;

        const int outch = std::min(4, max_ii - ii);

        int jj = 0;
        for (; jj + 15 < max_jj_padded; jj += 16)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * B_hstep;
            const int size = std::min(16, max_jj - jj);
            int nn_kk = max_kk / 8;

            // 4x16
            // v0-v3 input, v4 weight, v8-v15 sum
            asm volatile(
                "beqz       %4, 1f                      \n"
                "vl8re32.v  v8, (%3)                    \n"
                "j          2f                          \n"

                "1:                                     \n"
                "vsetvli    t0, zero, e32, m8, ta, ma   \n"
                "vmv.v.i    v8, 0                       \n"

                "2:                                     \n"
                "vsetvli    t0, zero, e8, m1, ta, ma    \n"
                "bnez       %5, 4f                      \n"

                "3:                                     \n"
                "vl4re8.v   v0, (%1)                    \n"
                "vl1re8.v   v4, (%0)                    \n"
                "addi       %1, %1, 128                 \n"
                "addi       %0, %0, 32                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v1, v4                 \n"
                "smt.vmadot v12, v2, v4                 \n"
                "smt.vmadot v14, v3, v4                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 3b                      \n"
                "j          6f                          \n"

                "4:                                     \n"
                "mv         t1, %5                      \n"
                "5:                                     \n"
                "lw         t0, (t1)                    \n"
                "vl1re8.v   v4, (%0)                    \n"
                "add        t0, t0, %1                  \n"
                "vl4re8.v   v0, (t0)                    \n"
                "addi       t1, t1, 4                   \n"
                "addi       %0, %0, 32                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v1, v4                 \n"
                "smt.vmadot v12, v2, v4                 \n"
                "smt.vmadot v14, v3, v4                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 5b                      \n"

                "6:                                     \n"
                "vs8r.v     v8, (%3)                    \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk)   // %2
                : "r"(outptr),   // %3
                "r"(k),        // %4
                "r"(space_ofs) // %5
                : "memory", "t0", "t1", "vl", "vtype",
                "v0", "v1", "v2", "v3", "v4",
                "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");

            if (k_end)
                unpack_output_tile_int32(outptr, outptr0, out_hstep, outch, size, 4);

            if (use_topT)
                outptr += 4 * 16;
            outptr0 += size * out_elempack;
        }
        for (; jj + 7 < max_jj_padded; jj += 8)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * B_hstep;
            const int size = std::min(8, max_jj - jj);
            int nn_kk = max_kk / 8;

            // 4x8
            // v0-v1 input, v4 weight, v8-v11 sum
            asm volatile(
                "beqz       %4, 1f                      \n"
                "vl4re32.v  v8, (%3)                    \n"
                "j          2f                          \n"

                "1:                                     \n"
                "vsetvli    t0, zero, e32, m4, ta, ma   \n"
                "vmv.v.i    v8, 0                       \n"

                "2:                                     \n"
                "vsetvli    t0, zero, e8, m1, ta, ma    \n"
                "bnez       %5, 4f                      \n"

                "3:                                     \n"
                "vl2re8.v   v0, (%1)                    \n"
                "vl1re8.v   v4, (%0)                    \n"
                "addi       %1, %1, 64                  \n"
                "addi       %0, %0, 32                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v1, v4                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 3b                      \n"
                "j          6f                          \n"

                "4:                                     \n"
                "mv         t1, %5                      \n"
                "5:                                     \n"
                "lw         t0, (t1)                    \n"
                "vl1re8.v   v4, (%0)                    \n"
                "add        t0, t0, %1                  \n"
                "vl2re8.v   v0, (t0)                    \n"
                "addi       t1, t1, 4                   \n"
                "addi       %0, %0, 32                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v1, v4                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 5b                      \n"

                "6:                                     \n"
                "vs4r.v     v8, (%3)                    \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk)   // %2
                : "r"(outptr),   // %3
                "r"(k),        // %4
                "r"(space_ofs) // %5
                : "memory", "t0", "t1", "vl", "vtype",
                "v0", "v1", "v4",
                "v8", "v9", "v10", "v11");

            if (k_end)
                unpack_output_tile_int32(outptr, outptr0, out_hstep, outch, size, 4);

            if (use_topT)
                outptr += 4 * 8;
            outptr0 += size * out_elempack;
        }
        for (; jj + 3 < max_jj_padded; jj += 4)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * B_hstep;
            const int size = std::min(4, max_jj - jj);
            int nn_kk = max_kk / 8;

            // 4x4
            // v0-v1 input, v4-v5 weight, v8-v9 and v10-v11 sum
            asm volatile(
                "vsetvli    t0, zero, e32, m2, ta, ma   \n"
                "beqz       %4, 1f                      \n"
                "vl2re32.v  v8, (%3)                    \n"
                "j          2f                          \n"

                "1:                                     \n"
                "vmv.v.i    v8, 0                       \n"

                "2:                                     \n"
                "bnez       %5, 6f                      \n"
                "vmv.v.i    v10, 0                      \n"
                "vsetvli    t0, zero, e8, m1, ta, ma    \n"
                "andi       t0, %2, 1                   \n"
                "srli       %2, %2, 1                   \n"
                "beqz       %2, 4f                      \n"

                "3:                                     \n"
                "vl2re8.v   v0, (%1)                    \n"
                "vl2re8.v   v4, (%0)                    \n"
                "addi       %1, %1, 64                  \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "smt.vmadot v10, v1, v5                 \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 3b                      \n"

                "4:                                     \n"
                "beqz       t0, 5f                      \n"
                "vl1re8.v   v0, (%1)                    \n"
                "vl1re8.v   v4, (%0)                    \n"
                "smt.vmadot v8, v0, v4                  \n"

                "5:                                     \n"
                "vsetvli    t0, zero, e32, m2, ta, ma   \n"
                "vadd.vv    v8, v8, v10                 \n"
                "j          8f                          \n"

                "6:                                     \n"
                "vsetvli    t0, zero, e8, m1, ta, ma    \n"
                "mv         t1, %5                      \n"
                "7:                                     \n"
                "lw         t0, (t1)                    \n"
                "vl1re8.v   v4, (%0)                    \n"
                "add        t0, t0, %1                  \n"
                "vl1re8.v   v0, (t0)                    \n"
                "addi       t1, t1, 4                   \n"
                "addi       %0, %0, 32                  \n"
                "smt.vmadot v8, v0, v4                  \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 7b                      \n"

                "8:                                     \n"
                "vs2r.v     v8, (%3)                    \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk)   // %2
                : "r"(outptr),   // %3
                "r"(k),        // %4
                "r"(space_ofs) // %5
                : "memory", "t0", "t1", "vl", "vtype",
                "v0", "v1", "v4", "v5",
                "v8", "v9", "v10", "v11");

            if (k_end)
                unpack_output_tile_int32(outptr, outptr0, out_hstep, outch, size, 4);
        }

        pAT += 4 * max_kk;
    }
}

#if NCNN_XSMTVDOTII && __riscv_xsmtvdotii
static void convolution_gemm_transB_slide_tile_int8(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end, int kernel_w, int rowstep)
{
    const int out_elempack = top_blob.elempack;
    const size_t out_hstep = top_blob.cstep;

    const signed char* pAT = AT_tile;
    const signed char* pBT = BT_tile;

    const bool use_topT = !topT_tile.empty();
    int tmp[8 * 16];
    int* outptr = use_topT ? (int*)topT_tile : tmp;

    const int max_jj_padded = (max_jj + 3) / 4 * 4;

    // advance past the last group of four kernel columns
    const int tailstep = (rowstep - (kernel_w - 1) / 4 * 4) * 8;

    for (int ii = 0; ii < max_ii; ii += 8)
    {
        int* outptr0 = (int*)top_blob + (i + ii) * out_hstep + (size_t)j * out_elempack;

        int jj = 0;
        for (; jj + 15 < max_jj_padded; jj += 16)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * 8;
            const int size = std::min(16, max_jj - jj);
            int* ptr = out_elempack == 8 && size == 16 ? outptr0 : outptr;
            int nn_kk = max_kk / 8 / kernel_w;

            // 8x16
            // use even register pairs for the sliding windows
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
                "mv         t2, %6                      \n"
                "3:                                     \n"
                "vl4re8.v   v0, (%1)                    \n"
                "vl2re8.v   v24, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v24                 \n"
                "smt.vmadot v10, v0, v25                \n"
                "smt.vmadot v12, v1, v24                \n"
                "smt.vmadot v14, v1, v25                \n"
                "smt.vmadot v16, v2, v24                \n"
                "smt.vmadot v18, v2, v25                \n"
                "smt.vmadot v20, v3, v24                \n"
                "smt.vmadot v22, v3, v25                \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "addi       t1, %1, 128                 \n"
                "vl1re8.v   v5, (t1)                    \n"
                "vmv1r.v    v6, v1                      \n"
                "vmv1r.v    v7, v2                      \n"
                "vmv1r.v    v4, v3                      \n"
                "vl2re8.v   v26, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot1 v8, v0, v26                \n"
                "smt.vmadot1 v10, v0, v27               \n"
                "smt.vmadot1 v12, v6, v26               \n"
                "smt.vmadot1 v14, v6, v27               \n"
                "smt.vmadot1 v16, v2, v26               \n"
                "smt.vmadot1 v18, v2, v27               \n"
                "smt.vmadot1 v20, v4, v26               \n"
                "smt.vmadot1 v22, v4, v27               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "vl2re8.v   v28, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot2 v8, v0, v28                \n"
                "smt.vmadot2 v10, v0, v29               \n"
                "smt.vmadot2 v12, v6, v28               \n"
                "smt.vmadot2 v14, v6, v29               \n"
                "smt.vmadot2 v16, v2, v28               \n"
                "smt.vmadot2 v18, v2, v29               \n"
                "smt.vmadot2 v20, v4, v28               \n"
                "smt.vmadot2 v22, v4, v29               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "vl2re8.v   v30, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot3 v8, v0, v30                \n"
                "smt.vmadot3 v10, v0, v31               \n"
                "smt.vmadot3 v12, v6, v30               \n"
                "smt.vmadot3 v14, v6, v31               \n"
                "smt.vmadot3 v16, v2, v30               \n"
                "smt.vmadot3 v18, v2, v31               \n"
                "smt.vmadot3 v20, v4, v30               \n"
                "smt.vmadot3 v22, v4, v31               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "addi       %1, %1, 32                  \n"
                "j          3b                          \n"

                "4:                                     \n"
                "add        %1, %1, %5                  \n"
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

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk),  // %2
                "+&r"(ptr)     // %3
                : "r"(k),        // %4
                "r"(tailstep), // %5
                "r"(kernel_w)  // %6
                : "memory", "t0", "t1", "t2", "vl", "vtype",
                "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

            if (k_end)
            {
                if (out_elempack == 8 && size < 16)
                    memcpy(outptr0, outptr, size * 8 * sizeof(int));
                if (out_elempack == 1)
                    unpack_output_tile_int32(outptr, outptr0, out_hstep, 8, size, 8);
            }

            if (use_topT)
                outptr += 8 * 16;
            outptr0 += size * out_elempack;
        }
        for (; jj + 7 < max_jj_padded; jj += 8)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * 8;
            const int size = std::min(8, max_jj - jj);
            int* ptr = out_elempack == 8 && size == 8 ? outptr0 : outptr;
            int nn_kk = max_kk / 8 / kernel_w;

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
                "mv         t2, %6                      \n"
                "3:                                     \n"
                "vl2re8.v   v0, (%1)                    \n"
                "vl2re8.v   v24, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v24                 \n"
                "smt.vmadot v10, v0, v25                \n"
                "smt.vmadot v12, v1, v24                \n"
                "smt.vmadot v14, v1, v25                \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "addi       t1, %1, 64                  \n"
                "vl1re8.v   v3, (t1)                    \n"
                "vmv1r.v    v2, v1                      \n"
                "vl2re8.v   v26, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot1 v8, v0, v26                \n"
                "smt.vmadot1 v10, v0, v27               \n"
                "smt.vmadot1 v12, v2, v26               \n"
                "smt.vmadot1 v14, v2, v27               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "vl2re8.v   v28, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot2 v8, v0, v28                \n"
                "smt.vmadot2 v10, v0, v29               \n"
                "smt.vmadot2 v12, v2, v28               \n"
                "smt.vmadot2 v14, v2, v29               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "vl2re8.v   v30, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot3 v8, v0, v30                \n"
                "smt.vmadot3 v10, v0, v31               \n"
                "smt.vmadot3 v12, v2, v30               \n"
                "smt.vmadot3 v14, v2, v31               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "addi       %1, %1, 32                  \n"
                "j          3b                          \n"

                "4:                                     \n"
                "add        %1, %1, %5                  \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 0b                      \n"

                "vsetvli    t0, zero, e64, m2, ta, ma   \n"
                "vsseg2e64.v v8, (%3)                   \n"
                "addi       %3, %3, 128                 \n"
                "vsseg2e64.v v12, (%3)                  \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk),  // %2
                "+&r"(ptr)     // %3
                : "r"(k),        // %4
                "r"(tailstep), // %5
                "r"(kernel_w)  // %6
                : "memory", "t0", "t1", "t2", "vl", "vtype",
                "v0", "v1", "v2", "v3",
                "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

            if (k_end)
            {
                if (out_elempack == 8 && size < 8)
                    memcpy(outptr0, outptr, size * 8 * sizeof(int));
                if (out_elempack == 1)
                    unpack_output_tile_int32(outptr, outptr0, out_hstep, 8, size, 8);
            }

            if (use_topT)
                outptr += 8 * 8;
            outptr0 += size * out_elempack;
        }
        for (; jj + 3 < max_jj_padded; jj += 4)
        {
            const signed char* pA = pAT;
            const signed char* pB = pBT + jj * 8;
            const int size = std::min(4, max_jj - jj);
            int* ptr = out_elempack == 8 && size == 4 ? outptr0 : outptr;
            int nn_kk = max_kk / 8 / kernel_w;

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
                "mv         t2, %6                      \n"
                "3:                                     \n"
                "vl1re8.v   v0, (%1)                    \n"

                "vl2re8.v   v24, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot v8, v0, v24                 \n"
                "smt.vmadot v10, v0, v25                \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "addi       t1, %1, 32                  \n"
                "vl1re8.v   v1, (t1)                    \n"
                "vl2re8.v   v26, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot1 v8, v0, v26                \n"
                "smt.vmadot1 v10, v0, v27               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "vl2re8.v   v28, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot2 v8, v0, v28                \n"
                "smt.vmadot2 v10, v0, v29               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "vl2re8.v   v30, (%0)                   \n"
                "addi       %0, %0, 64                  \n"
                "smt.vmadot3 v8, v0, v30                \n"
                "smt.vmadot3 v10, v0, v31               \n"
                "addi       t2, t2, -1                  \n"
                "beqz       t2, 4f                      \n"

                "addi       %1, %1, 32                  \n"
                "j          3b                          \n"

                "4:                                     \n"
                "add        %1, %1, %5                  \n"
                "addi       %2, %2, -1                  \n"
                "bnez       %2, 0b                      \n"

                "vsetvli    t0, zero, e64, m2, ta, ma   \n"
                "vsseg2e64.v v8, (%3)                   \n"

                : "+&r"(pA),     // %0
                "+&r"(pB),     // %1
                "+&r"(nn_kk),  // %2
                "+&r"(ptr)     // %3
                : "r"(k),        // %4
                "r"(tailstep), // %5
                "r"(kernel_w)  // %6
                : "memory", "t0", "t1", "t2", "vl", "vtype",
                "v0", "v1",
                "v8", "v9", "v10", "v11",
                "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");

            if (k_end)
            {
                if (out_elempack == 8 && size < 4)
                    memcpy(outptr0, outptr, size * 8 * sizeof(int));
                if (out_elempack == 1)
                    unpack_output_tile_int32(outptr, outptr0, out_hstep, 8, size, 8);
            }

            if (use_topT)
                outptr += 8 * 4;
        }

        pAT += 8 * max_kk;
    }
}
#endif // NCNN_XSMTVDOTII && __riscv_xsmtvdotii

static void convolution_im2col_gemm_get_optimal_tile_mk_int8(int M, int K, int maxk, int& TILE_M, int& TILE_K)
{
    // solve K
    {
        // target 2048 weights per output channel and keep pack32 channels intact
        const int align = 32 * maxk;
        TILE_K = std::max(1, 2048 / align) * align;
        const int nn_K = (K + TILE_K - 1) / TILE_K;
        TILE_K = std::min(TILE_K, ((K + nn_K - 1) / nn_K + align - 1) / align * align);
    }

    // solve M
    const int nn_M = (M + 31) / 32;
    TILE_M = ((M + nn_M - 1) / nn_M + 7) / 8 * 8;
}

static void convolution_im2col_input_tile_conv1x1s1d1_int8(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk)
{
    const int elempack = bottom_blob.elempack;
    const size_t cstep = bottom_blob.cstep;
    const int q_end = std::min(bottom_blob.c * elempack, k + max_kk);

    // interleave eight input channels at each spatial position
    signed char* pp = B;
    const int max_jj_padded = (max_jj + 3) / 4 * 4;

    int jj = 0;
    for (; jj + 15 < max_jj_padded; jj += 16)
    {
        const int size = std::min(16, max_jj - jj);
        if (size < 16)
            memset(pp, 0, 16 * max_kk);
        else if (q_end % 8 != 0)
            memset(pp + 16 * (max_kk - 8), 0, 16 * 8);

        signed char* ptr = pp;
        int q = k;
        if (elempack == 32)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(k / 32) + (size_t)(j + jj) * 32;

            for (; q < q_end; q += 32)
            {
                vint64m2x4_t _p0 = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)p0, 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 0, __riscv_vget_v_i64m2x4_i64m2(_p0, 0), 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 16, __riscv_vget_v_i64m2x4_i64m2(_p0, 1), 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 32, __riscv_vget_v_i64m2x4_i64m2(_p0, 2), 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 48, __riscv_vget_v_i64m2x4_i64m2(_p0, 3), 8);

                vint64m2x4_t _p1 = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)p0 + 32, size - 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 8, __riscv_vget_v_i64m2x4_i64m2(_p1, 0), size - 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 24, __riscv_vget_v_i64m2x4_i64m2(_p1, 1), size - 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 40, __riscv_vget_v_i64m2x4_i64m2(_p1, 2), size - 8);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 56, __riscv_vget_v_i64m2x4_i64m2(_p1, 3), size - 8);

                p0 += cstep * 32;
                ptr += 16 * 32;
            }
        }
        if (elempack == 1)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(k) + j + jj;

            for (; q + 7 < q_end; q += 8)
            {
                vint8m1_t _p0 = __riscv_vle8_v_i8m1(p0, size);
                vint8m1_t _p1 = __riscv_vle8_v_i8m1(p0 + cstep, size);
                vint8m1_t _p2 = __riscv_vle8_v_i8m1(p0 + cstep * 2, size);
                vint8m1_t _p3 = __riscv_vle8_v_i8m1(p0 + cstep * 3, size);
                vint8m1_t _p4 = __riscv_vle8_v_i8m1(p0 + cstep * 4, size);
                vint8m1_t _p5 = __riscv_vle8_v_i8m1(p0 + cstep * 5, size);
                vint8m1_t _p6 = __riscv_vle8_v_i8m1(p0 + cstep * 6, size);
                vint8m1_t _p7 = __riscv_vle8_v_i8m1(p0 + cstep * 7, size);
                __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), size);

                p0 += cstep * 8;
                ptr += 16 * 8;
            }
        }
        for (; q < q_end; q++)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(q / elempack) + (size_t)(j + jj) * elempack + q % elempack;
            vint8m1_t _p;
            if (elempack == 1)
                _p = __riscv_vle8_v_i8m1(p0, size);
            else
                _p = __riscv_vlse8_v_i8m1(p0, elempack, size);
            __riscv_vsse8_v_i8m1(ptr + q % 8, 8, _p, size);
            if (q % 8 == 7)
                ptr += 16 * 8;
        }

        pp += 16 * max_kk;
    }
    for (; jj + 7 < max_jj_padded; jj += 8)
    {
        const int size = std::min(8, max_jj - jj);
        if (size < 8)
            memset(pp, 0, 8 * max_kk);
        else if (q_end % 8 != 0)
            memset(pp + 8 * (max_kk - 8), 0, 8 * 8);

        signed char* ptr = pp;
        int q = k;
        if (elempack == 32)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(k / 32) + (size_t)(j + jj) * 32;

            for (; q < q_end; q += 32)
            {
                vint64m2x4_t _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)p0, size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 0, __riscv_vget_v_i64m2x4_i64m2(_p, 0), size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 8, __riscv_vget_v_i64m2x4_i64m2(_p, 1), size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 16, __riscv_vget_v_i64m2x4_i64m2(_p, 2), size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 24, __riscv_vget_v_i64m2x4_i64m2(_p, 3), size);

                p0 += cstep * 32;
                ptr += 8 * 32;
            }
        }
        if (elempack == 1)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(k) + j + jj;

            for (; q + 7 < q_end; q += 8)
            {
                vint8m1_t _p0 = __riscv_vle8_v_i8m1(p0, size);
                vint8m1_t _p1 = __riscv_vle8_v_i8m1(p0 + cstep, size);
                vint8m1_t _p2 = __riscv_vle8_v_i8m1(p0 + cstep * 2, size);
                vint8m1_t _p3 = __riscv_vle8_v_i8m1(p0 + cstep * 3, size);
                vint8m1_t _p4 = __riscv_vle8_v_i8m1(p0 + cstep * 4, size);
                vint8m1_t _p5 = __riscv_vle8_v_i8m1(p0 + cstep * 5, size);
                vint8m1_t _p6 = __riscv_vle8_v_i8m1(p0 + cstep * 6, size);
                vint8m1_t _p7 = __riscv_vle8_v_i8m1(p0 + cstep * 7, size);
                __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), size);

                p0 += cstep * 8;
                ptr += 8 * 8;
            }
        }
        for (; q < q_end; q++)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(q / elempack) + (size_t)(j + jj) * elempack + q % elempack;
            vint8m1_t _p;
            if (elempack == 1)
                _p = __riscv_vle8_v_i8m1(p0, size);
            else
                _p = __riscv_vlse8_v_i8m1(p0, elempack, size);
            __riscv_vsse8_v_i8m1(ptr + q % 8, 8, _p, size);
            if (q % 8 == 7)
                ptr += 8 * 8;
        }

        pp += 8 * max_kk;
    }
    for (; jj + 3 < max_jj_padded; jj += 4)
    {
        const int size = std::min(4, max_jj - jj);
        if (size < 4)
            memset(pp, 0, 4 * max_kk);
        else if (q_end % 8 != 0)
            memset(pp + 4 * (max_kk - 8), 0, 4 * 8);

        signed char* ptr = pp;
        int q = k;
        if (elempack == 32)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(k / 32) + (size_t)(j + jj) * 32;

            for (; q < q_end; q += 32)
            {
                vint64m2x4_t _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)p0, size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 0, __riscv_vget_v_i64m2x4_i64m2(_p, 0), size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 4, __riscv_vget_v_i64m2x4_i64m2(_p, 1), size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 8, __riscv_vget_v_i64m2x4_i64m2(_p, 2), size);
                __riscv_vse64_v_i64m2((int64_t*)ptr + 12, __riscv_vget_v_i64m2x4_i64m2(_p, 3), size);

                p0 += cstep * 32;
                ptr += 4 * 32;
            }
        }
        if (elempack == 1)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(k) + j + jj;

            for (; q + 7 < q_end; q += 8)
            {
                vint8m1_t _p0 = __riscv_vle8_v_i8m1(p0, size);
                vint8m1_t _p1 = __riscv_vle8_v_i8m1(p0 + cstep, size);
                vint8m1_t _p2 = __riscv_vle8_v_i8m1(p0 + cstep * 2, size);
                vint8m1_t _p3 = __riscv_vle8_v_i8m1(p0 + cstep * 3, size);
                vint8m1_t _p4 = __riscv_vle8_v_i8m1(p0 + cstep * 4, size);
                vint8m1_t _p5 = __riscv_vle8_v_i8m1(p0 + cstep * 5, size);
                vint8m1_t _p6 = __riscv_vle8_v_i8m1(p0 + cstep * 6, size);
                vint8m1_t _p7 = __riscv_vle8_v_i8m1(p0 + cstep * 7, size);
                __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), size);

                p0 += cstep * 8;
                ptr += 4 * 8;
            }
        }
        for (; q < q_end; q++)
        {
            const signed char* p0 = (const signed char*)bottom_blob.channel(q / elempack) + (size_t)(j + jj) * elempack + q % elempack;
            vint8m1_t _p;
            if (elempack == 1)
                _p = __riscv_vle8_v_i8m1(p0, size);
            else
                _p = __riscv_vlse8_v_i8m1(p0, elempack, size);
            __riscv_vsse8_v_i8m1(ptr + q % 8, 8, _p, size);
            if (q % 8 == 7)
                ptr += 4 * 8;
        }

        pp += 4 * max_kk;
    }
}

static void convolution_im2col_input_tile_compact_int8(const Mat& bottom_blob, Mat& B, int x, int y, int max_jj, int k, int max_kk, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int groups, int step, int rowstep)
{
    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const int maxk = kernel_w * kernel_h;
    const int q_start = k / maxk;
    const int q_end = std::min(bottom_blob.c * elempack, (k + max_kk) / maxk);
    const size_t cstep = bottom_blob.cstep;
    const size_t hstep = (size_t)kernel_h * groups * rowstep;

    // stride 2 dilation 1
    // k0  0 2 4 6 8
    // k1  1 3 5 7 9
    // k2    2 4 6 8 10
    signed char* pp = B;
    for (int u = 0; u < kernel_h; u++)
    {
        for (int v = 0; v < groups; v++)
        {
            const size_t offset = (size_t)(y * stride_h + u * dilation_h) * w + x * stride_w + v * dilation_w;
            const int size = max_jj + (kernel_w - 1 - v) / groups * step;

            int q = q_start;
            if (elempack == 32)
            {
                const signed char* img = bottom_blob.channel(q_start / 32);
                for (; q < q_end; q += 32)
                {
                    signed char* ptr = pp + (q - q_start) * hstep;
                    const int64_t* sptr = (const int64_t*)img + offset * 4;
                    for (int i = 0; i < size; i += 8)
                    {
                        const size_t vl = std::min(8, size - i);
                        vint64m2x4_t _p;
                        if (stride_w == 1)
                            _p = __riscv_vlseg4e64_v_i64m2x4(sptr + i * 4, vl);
                        else
                            _p = __riscv_vlsseg4e64_v_i64m2x4(sptr + (size_t)i * stride_w * 4, (size_t)stride_w * 32, vl);
                        __riscv_vse64_v_i64m2((int64_t*)ptr + i, __riscv_vget_v_i64m2x4_i64m2(_p, 0), vl);
                        __riscv_vse64_v_i64m2((int64_t*)ptr + hstep + i, __riscv_vget_v_i64m2x4_i64m2(_p, 1), vl);
                        __riscv_vse64_v_i64m2((int64_t*)ptr + hstep * 2 + i, __riscv_vget_v_i64m2x4_i64m2(_p, 2), vl);
                        __riscv_vse64_v_i64m2((int64_t*)ptr + hstep * 3 + i, __riscv_vget_v_i64m2x4_i64m2(_p, 3), vl);
                    }
                    img += cstep * 32;
                }
            }
            if (elempack == 1)
            {
                const signed char* img = bottom_blob.channel(q_start);
                for (; q + 7 < q_end; q += 8)
                {
                    signed char* ptr = pp + (q - q_start) * hstep;
                    for (int i = 0; i < size; i += 32)
                    {
                        const signed char* sptr = img + offset + (size_t)i * stride_w;
                        const size_t vl = std::min(32, size - i);
                        vint8m1_t _p0;
                        vint8m1_t _p1;
                        vint8m1_t _p2;
                        vint8m1_t _p3;
                        vint8m1_t _p4;
                        vint8m1_t _p5;
                        vint8m1_t _p6;
                        vint8m1_t _p7;
                        if (stride_w == 1)
                        {
                            _p0 = __riscv_vle8_v_i8m1(sptr, vl);
                            _p1 = __riscv_vle8_v_i8m1(sptr + cstep, vl);
                            _p2 = __riscv_vle8_v_i8m1(sptr + cstep * 2, vl);
                            _p3 = __riscv_vle8_v_i8m1(sptr + cstep * 3, vl);
                            _p4 = __riscv_vle8_v_i8m1(sptr + cstep * 4, vl);
                            _p5 = __riscv_vle8_v_i8m1(sptr + cstep * 5, vl);
                            _p6 = __riscv_vle8_v_i8m1(sptr + cstep * 6, vl);
                            _p7 = __riscv_vle8_v_i8m1(sptr + cstep * 7, vl);
                        }
                        else
                        {
                            _p0 = __riscv_vlse8_v_i8m1(sptr, stride_w, vl);
                            _p1 = __riscv_vlse8_v_i8m1(sptr + cstep, stride_w, vl);
                            _p2 = __riscv_vlse8_v_i8m1(sptr + cstep * 2, stride_w, vl);
                            _p3 = __riscv_vlse8_v_i8m1(sptr + cstep * 3, stride_w, vl);
                            _p4 = __riscv_vlse8_v_i8m1(sptr + cstep * 4, stride_w, vl);
                            _p5 = __riscv_vlse8_v_i8m1(sptr + cstep * 5, stride_w, vl);
                            _p6 = __riscv_vlse8_v_i8m1(sptr + cstep * 6, stride_w, vl);
                            _p7 = __riscv_vlse8_v_i8m1(sptr + cstep * 7, stride_w, vl);
                        }
                        __riscv_vsseg8e8_v_i8m1x8(ptr + i * 8, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);
                    }
                    img += cstep * 8;
                }
            }
            if (q < q_end)
            {
                signed char* ptr = pp + (q - q_start) * hstep;
                memset(ptr, 0, size * 8);
                for (; q < q_end; q++)
                {
                    const signed char* img = bottom_blob.channel(q);
                    for (int i = 0; i < size; i += 32)
                    {
                        const signed char* sptr = img + offset + (size_t)i * stride_w;
                        const size_t vl = std::min(32, size - i);
                        vint8m1_t _p;
                        if (stride_w == 1)
                            _p = __riscv_vle8_v_i8m1(sptr, vl);
                        else
                            _p = __riscv_vlse8_v_i8m1(sptr, stride_w, vl);
                        __riscv_vsse8_v_i8m1(ptr + i * 8 + q % 8, 8, _p, vl);
                    }
                }
            }

            pp += rowstep * 8;
        }
    }
}

static void convolution_im2col_input_tile_int8(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h)
{
    if (kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1)
    {
        convolution_im2col_input_tile_conv1x1s1d1_int8(bottom_blob, B, j, max_jj, k, max_kk);
        return;
    }

    const int w = bottom_blob.w;
    const int elempack = bottom_blob.elempack;
    const size_t cstep = bottom_blob.cstep;
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int outw = (w - kernel_extent_w) / stride_w + 1;
    const int maxk = kernel_w * kernel_h;
    const int q_start = k / maxk;
    const int q_end = std::min(bottom_blob.c * elempack, (k + max_kk) / maxk);

    // interleave eight input channels at each spatial position
    signed char* pp = B;
    const int max_jj_padded = (max_jj + 3) / 4 * 4;

    int jj = 0;
    for (; jj + 15 < max_jj_padded; jj += 16)
    {
        const int size = std::min(16, max_jj - jj);
        if (size < 16)
            memset(pp, 0, 16 * max_kk);
        else if (q_end % 8 != 0)
            memset(pp + 16 * (max_kk - 8 * maxk), 0, 16 * 8 * maxk);

        int dy = (j + jj) / outw;
        int dx = (j + jj) % outw;
        int x = 0;
        while (x < size)
        {
            const size_t vl = std::min(size - x, outw - dx);
            const size_t offset = (size_t)dy * stride_h * w + dx * stride_w;

            int q = q_start;
            if (elempack == 32)
            {
                const signed char* img = bottom_blob.channel(q_start / 32);
                for (; q < q_end; q += 32)
                {
                    signed char* ptr = pp + (q - q_start) * maxk * 16 + x * 8;
                    for (int u = 0; u < kernel_h; u++)
                    {
                        const signed char* sptr = img + (offset + (size_t)u * dilation_h * w) * 32;
                        for (int v = 0; v < kernel_w; v++)
                        {
                            const size_t vl0 = std::min(vl, (size_t)8);
                            vint64m2x4_t _p0;
                            if (stride_w == 1)
                                _p0 = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr, vl0);
                            else
                                _p0 = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr, stride_w * 32, vl0);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 0 * maxk * 16, __riscv_vget_v_i64m2x4_i64m2(_p0, 0), vl0);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 1 * maxk * 16, __riscv_vget_v_i64m2x4_i64m2(_p0, 1), vl0);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 2 * maxk * 16, __riscv_vget_v_i64m2x4_i64m2(_p0, 2), vl0);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 3 * maxk * 16, __riscv_vget_v_i64m2x4_i64m2(_p0, 3), vl0);

                            if (vl > 8)
                            {
                                const size_t vl1 = vl - 8;
                                vint64m2x4_t _p1;
                                if (stride_w == 1)
                                    _p1 = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr + 32, vl1);
                                else
                                    _p1 = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr + 32 * stride_w, stride_w * 32, vl1);
                                __riscv_vse64_v_i64m2((int64_t*)ptr + 0 * maxk * 16 + 8, __riscv_vget_v_i64m2x4_i64m2(_p1, 0), vl1);
                                __riscv_vse64_v_i64m2((int64_t*)ptr + 1 * maxk * 16 + 8, __riscv_vget_v_i64m2x4_i64m2(_p1, 1), vl1);
                                __riscv_vse64_v_i64m2((int64_t*)ptr + 2 * maxk * 16 + 8, __riscv_vget_v_i64m2x4_i64m2(_p1, 2), vl1);
                                __riscv_vse64_v_i64m2((int64_t*)ptr + 3 * maxk * 16 + 8, __riscv_vget_v_i64m2x4_i64m2(_p1, 3), vl1);
                            }

                            sptr += dilation_w * 32;
                            ptr += 16 * 8;
                        }
                    }
                    img += cstep * 32;
                }
            }
            if (elempack == 1)
            {
                const signed char* img = bottom_blob.channel(q_start);
                for (; q + 7 < q_end; q += 8)
                {
                    signed char* ptr = pp + (q - q_start) * maxk * 16 + x * 8;
                    for (int u = 0; u < kernel_h; u++)
                    {
                        const signed char* sptr = img + offset + (size_t)u * dilation_h * w;
                        for (int v = 0; v < kernel_w; v++)
                        {
                            vint8m1_t _p0;
                            vint8m1_t _p1;
                            vint8m1_t _p2;
                            vint8m1_t _p3;
                            vint8m1_t _p4;
                            vint8m1_t _p5;
                            vint8m1_t _p6;
                            vint8m1_t _p7;
                            if (stride_w == 1)
                            {
                                _p0 = __riscv_vle8_v_i8m1(sptr, vl);
                                _p1 = __riscv_vle8_v_i8m1(sptr + cstep, vl);
                                _p2 = __riscv_vle8_v_i8m1(sptr + cstep * 2, vl);
                                _p3 = __riscv_vle8_v_i8m1(sptr + cstep * 3, vl);
                                _p4 = __riscv_vle8_v_i8m1(sptr + cstep * 4, vl);
                                _p5 = __riscv_vle8_v_i8m1(sptr + cstep * 5, vl);
                                _p6 = __riscv_vle8_v_i8m1(sptr + cstep * 6, vl);
                                _p7 = __riscv_vle8_v_i8m1(sptr + cstep * 7, vl);
                            }
                            else
                            {
                                _p0 = __riscv_vlse8_v_i8m1(sptr, stride_w, vl);
                                _p1 = __riscv_vlse8_v_i8m1(sptr + cstep, stride_w, vl);
                                _p2 = __riscv_vlse8_v_i8m1(sptr + cstep * 2, stride_w, vl);
                                _p3 = __riscv_vlse8_v_i8m1(sptr + cstep * 3, stride_w, vl);
                                _p4 = __riscv_vlse8_v_i8m1(sptr + cstep * 4, stride_w, vl);
                                _p5 = __riscv_vlse8_v_i8m1(sptr + cstep * 5, stride_w, vl);
                                _p6 = __riscv_vlse8_v_i8m1(sptr + cstep * 6, stride_w, vl);
                                _p7 = __riscv_vlse8_v_i8m1(sptr + cstep * 7, stride_w, vl);
                            }

                            __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                            sptr += dilation_w;
                            ptr += 16 * 8;
                        }
                    }
                    img += cstep * 8;
                }
            }
            for (; q < q_end; q++)
            {
                const signed char* img = bottom_blob.channel(q / elempack);
                signed char* ptr = pp + (q - q_start) / 8 * maxk * 16 * 8 + x * 8 + q % 8;
                for (int u = 0; u < kernel_h; u++)
                {
                    const signed char* sptr = img + (offset + (size_t)u * dilation_h * w) * elempack + q % elempack;
                    for (int v = 0; v < kernel_w; v++)
                    {
                        vint8m1_t _p;
                        if (stride_w == 1 && elempack == 1)
                            _p = __riscv_vle8_v_i8m1(sptr, vl);
                        else
                            _p = __riscv_vlse8_v_i8m1(sptr, stride_w * elempack, vl);
                        __riscv_vsse8_v_i8m1(ptr, 8, _p, vl);

                        sptr += dilation_w * elempack;
                        ptr += 16 * 8;
                    }
                }
            }

            x += vl;
            dx = 0;
            dy++;
        }

        pp += 16 * max_kk;
    }
    for (; jj + 7 < max_jj_padded; jj += 8)
    {
        const int size = std::min(8, max_jj - jj);
        if (size < 8)
            memset(pp, 0, 8 * max_kk);
        else if (q_end % 8 != 0)
            memset(pp + 8 * (max_kk - 8 * maxk), 0, 8 * 8 * maxk);

        int dy = (j + jj) / outw;
        int dx = (j + jj) % outw;
        int x = 0;
        while (x < size)
        {
            const size_t vl = std::min(size - x, outw - dx);
            const size_t offset = (size_t)dy * stride_h * w + dx * stride_w;

            int q = q_start;
            if (elempack == 32)
            {
                const signed char* img = bottom_blob.channel(q_start / 32);
                for (; q < q_end; q += 32)
                {
                    signed char* ptr = pp + (q - q_start) * maxk * 8 + x * 8;
                    for (int u = 0; u < kernel_h; u++)
                    {
                        const signed char* sptr = img + (offset + (size_t)u * dilation_h * w) * 32;
                        for (int v = 0; v < kernel_w; v++)
                        {
                            vint64m2x4_t _p;
                            if (stride_w == 1)
                                _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr, vl);
                            else
                                _p = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr, stride_w * 32, vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 0 * maxk * 8, __riscv_vget_v_i64m2x4_i64m2(_p, 0), vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 1 * maxk * 8, __riscv_vget_v_i64m2x4_i64m2(_p, 1), vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 2 * maxk * 8, __riscv_vget_v_i64m2x4_i64m2(_p, 2), vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 3 * maxk * 8, __riscv_vget_v_i64m2x4_i64m2(_p, 3), vl);

                            sptr += dilation_w * 32;
                            ptr += 8 * 8;
                        }
                    }
                    img += cstep * 32;
                }
            }
            if (elempack == 1)
            {
                const signed char* img = bottom_blob.channel(q_start);
                for (; q + 7 < q_end; q += 8)
                {
                    signed char* ptr = pp + (q - q_start) * maxk * 8 + x * 8;
                    for (int u = 0; u < kernel_h; u++)
                    {
                        const signed char* sptr = img + offset + (size_t)u * dilation_h * w;
                        for (int v = 0; v < kernel_w; v++)
                        {
                            vint8m1_t _p0;
                            vint8m1_t _p1;
                            vint8m1_t _p2;
                            vint8m1_t _p3;
                            vint8m1_t _p4;
                            vint8m1_t _p5;
                            vint8m1_t _p6;
                            vint8m1_t _p7;
                            if (stride_w == 1)
                            {
                                _p0 = __riscv_vle8_v_i8m1(sptr, vl);
                                _p1 = __riscv_vle8_v_i8m1(sptr + cstep, vl);
                                _p2 = __riscv_vle8_v_i8m1(sptr + cstep * 2, vl);
                                _p3 = __riscv_vle8_v_i8m1(sptr + cstep * 3, vl);
                                _p4 = __riscv_vle8_v_i8m1(sptr + cstep * 4, vl);
                                _p5 = __riscv_vle8_v_i8m1(sptr + cstep * 5, vl);
                                _p6 = __riscv_vle8_v_i8m1(sptr + cstep * 6, vl);
                                _p7 = __riscv_vle8_v_i8m1(sptr + cstep * 7, vl);
                            }
                            else
                            {
                                _p0 = __riscv_vlse8_v_i8m1(sptr, stride_w, vl);
                                _p1 = __riscv_vlse8_v_i8m1(sptr + cstep, stride_w, vl);
                                _p2 = __riscv_vlse8_v_i8m1(sptr + cstep * 2, stride_w, vl);
                                _p3 = __riscv_vlse8_v_i8m1(sptr + cstep * 3, stride_w, vl);
                                _p4 = __riscv_vlse8_v_i8m1(sptr + cstep * 4, stride_w, vl);
                                _p5 = __riscv_vlse8_v_i8m1(sptr + cstep * 5, stride_w, vl);
                                _p6 = __riscv_vlse8_v_i8m1(sptr + cstep * 6, stride_w, vl);
                                _p7 = __riscv_vlse8_v_i8m1(sptr + cstep * 7, stride_w, vl);
                            }

                            __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                            sptr += dilation_w;
                            ptr += 8 * 8;
                        }
                    }
                    img += cstep * 8;
                }
            }
            for (; q < q_end; q++)
            {
                const signed char* img = bottom_blob.channel(q / elempack);
                signed char* ptr = pp + (q - q_start) / 8 * maxk * 8 * 8 + x * 8 + q % 8;
                for (int u = 0; u < kernel_h; u++)
                {
                    const signed char* sptr = img + (offset + (size_t)u * dilation_h * w) * elempack + q % elempack;
                    for (int v = 0; v < kernel_w; v++)
                    {
                        vint8m1_t _p;
                        if (stride_w == 1 && elempack == 1)
                            _p = __riscv_vle8_v_i8m1(sptr, vl);
                        else
                            _p = __riscv_vlse8_v_i8m1(sptr, stride_w * elempack, vl);
                        __riscv_vsse8_v_i8m1(ptr, 8, _p, vl);

                        sptr += dilation_w * elempack;
                        ptr += 8 * 8;
                    }
                }
            }

            x += vl;
            dx = 0;
            dy++;
        }

        pp += 8 * max_kk;
    }
    for (; jj + 3 < max_jj_padded; jj += 4)
    {
        const int size = std::min(4, max_jj - jj);
        if (size < 4)
            memset(pp, 0, 4 * max_kk);
        else if (q_end % 8 != 0)
            memset(pp + 4 * (max_kk - 8 * maxk), 0, 4 * 8 * maxk);

        int dy = (j + jj) / outw;
        int dx = (j + jj) % outw;
        int x = 0;
        while (x < size)
        {
            const size_t vl = std::min(size - x, outw - dx);
            const size_t offset = (size_t)dy * stride_h * w + dx * stride_w;

            int q = q_start;
            if (elempack == 32)
            {
                const signed char* img = bottom_blob.channel(q_start / 32);
                for (; q < q_end; q += 32)
                {
                    signed char* ptr = pp + (q - q_start) * maxk * 4 + x * 8;
                    for (int u = 0; u < kernel_h; u++)
                    {
                        const signed char* sptr = img + (offset + (size_t)u * dilation_h * w) * 32;
                        for (int v = 0; v < kernel_w; v++)
                        {
                            vint64m2x4_t _p;
                            if (stride_w == 1)
                                _p = __riscv_vlseg4e64_v_i64m2x4((const int64_t*)sptr, vl);
                            else
                                _p = __riscv_vlsseg4e64_v_i64m2x4((const int64_t*)sptr, stride_w * 32, vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 0 * maxk * 4, __riscv_vget_v_i64m2x4_i64m2(_p, 0), vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 1 * maxk * 4, __riscv_vget_v_i64m2x4_i64m2(_p, 1), vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 2 * maxk * 4, __riscv_vget_v_i64m2x4_i64m2(_p, 2), vl);
                            __riscv_vse64_v_i64m2((int64_t*)ptr + 3 * maxk * 4, __riscv_vget_v_i64m2x4_i64m2(_p, 3), vl);

                            sptr += dilation_w * 32;
                            ptr += 4 * 8;
                        }
                    }
                    img += cstep * 32;
                }
            }
            if (elempack == 1)
            {
                const signed char* img = bottom_blob.channel(q_start);
                for (; q + 7 < q_end; q += 8)
                {
                    signed char* ptr = pp + (q - q_start) * maxk * 4 + x * 8;
                    for (int u = 0; u < kernel_h; u++)
                    {
                        const signed char* sptr = img + offset + (size_t)u * dilation_h * w;
                        for (int v = 0; v < kernel_w; v++)
                        {
                            vint8m1_t _p0;
                            vint8m1_t _p1;
                            vint8m1_t _p2;
                            vint8m1_t _p3;
                            vint8m1_t _p4;
                            vint8m1_t _p5;
                            vint8m1_t _p6;
                            vint8m1_t _p7;
                            if (stride_w == 1)
                            {
                                _p0 = __riscv_vle8_v_i8m1(sptr, vl);
                                _p1 = __riscv_vle8_v_i8m1(sptr + cstep, vl);
                                _p2 = __riscv_vle8_v_i8m1(sptr + cstep * 2, vl);
                                _p3 = __riscv_vle8_v_i8m1(sptr + cstep * 3, vl);
                                _p4 = __riscv_vle8_v_i8m1(sptr + cstep * 4, vl);
                                _p5 = __riscv_vle8_v_i8m1(sptr + cstep * 5, vl);
                                _p6 = __riscv_vle8_v_i8m1(sptr + cstep * 6, vl);
                                _p7 = __riscv_vle8_v_i8m1(sptr + cstep * 7, vl);
                            }
                            else
                            {
                                _p0 = __riscv_vlse8_v_i8m1(sptr, stride_w, vl);
                                _p1 = __riscv_vlse8_v_i8m1(sptr + cstep, stride_w, vl);
                                _p2 = __riscv_vlse8_v_i8m1(sptr + cstep * 2, stride_w, vl);
                                _p3 = __riscv_vlse8_v_i8m1(sptr + cstep * 3, stride_w, vl);
                                _p4 = __riscv_vlse8_v_i8m1(sptr + cstep * 4, stride_w, vl);
                                _p5 = __riscv_vlse8_v_i8m1(sptr + cstep * 5, stride_w, vl);
                                _p6 = __riscv_vlse8_v_i8m1(sptr + cstep * 6, stride_w, vl);
                                _p7 = __riscv_vlse8_v_i8m1(sptr + cstep * 7, stride_w, vl);
                            }

                            __riscv_vsseg8e8_v_i8m1x8(ptr, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                            sptr += dilation_w;
                            ptr += 4 * 8;
                        }
                    }
                    img += cstep * 8;
                }
            }
            for (; q < q_end; q++)
            {
                const signed char* img = bottom_blob.channel(q / elempack);
                signed char* ptr = pp + (q - q_start) / 8 * maxk * 4 * 8 + x * 8 + q % 8;
                for (int u = 0; u < kernel_h; u++)
                {
                    const signed char* sptr = img + (offset + (size_t)u * dilation_h * w) * elempack + q % elempack;
                    for (int v = 0; v < kernel_w; v++)
                    {
                        vint8m1_t _p;
                        if (stride_w == 1 && elempack == 1)
                            _p = __riscv_vle8_v_i8m1(sptr, vl);
                        else
                            _p = __riscv_vlse8_v_i8m1(sptr, stride_w * elempack, vl);
                        __riscv_vsse8_v_i8m1(ptr, 8, _p, vl);

                        sptr += dilation_w * elempack;
                        ptr += 4 * 8;
                    }
                }
            }

            x += vl;
            dx = 0;
            dy++;
        }

        pp += 4 * max_kk;
    }
}

static int convolution_im2col_gemm_transform_kernel_int8(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, int kernel_h, const Option& opt)
{
    const int M = outch;
    const int maxk = kernel_w * kernel_h;
    const int K = (inch + 7) / 8 * 8 * maxk;

    int TILE_M, TILE_K;
    convolution_im2col_gemm_get_optimal_tile_mk_int8(M, K, maxk, TILE_M, TILE_K);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_K = (K + TILE_K - 1) / TILE_K;
    AT.create(TILE_M * TILE_K, nn_K, nn_M, (size_t)1u, 1);
    if (AT.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ppi = 0; ppi < nn_M; ppi++)
    {
        const int i = ppi * TILE_M;
        const int max_ii = std::min(M - i, TILE_M);

        for (int ppk = 0; ppk < nn_K; ppk++)
        {
            const int k = ppk * TILE_K;
            const int max_kk = std::min(K - k, TILE_K);
            Mat AT_tile = AT.channel(ppi).row_range(ppk, 1);
            convolution_im2col_pack_A_tile_int8(kernel, AT_tile, i, max_ii, k, max_kk, inch, maxk);
        }
    }

    return 0;
}

static int convolution_im2col_gemm_int8(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int nT, const Option& opt)
{
    const int outw = top_blob.w;
    const int outh = top_blob.h;
    const int elempack = bottom_blob.elempack;
    const int inch = bottom_blob.c * elempack;
    const int maxk = kernel_w * kernel_h;

    const int M = top_blob.c * top_blob.elempack;
    const int N = outw * outh;
    const int K = (inch + 7) / 8 * 8 * maxk;

    int TILE_M, TILE_K;
    convolution_im2col_gemm_get_optimal_tile_mk_int8(M, K, maxk, TILE_M, TILE_K);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    // solve N
    int TILE_N = K <= 512 ? 64 : K <= 4096 ? 32 : 16;
    int groups = 1;
    int step = 1;
    int rowstep = 0;
    bool use_compact = false;

    if (kernel_w > 1)
    {
        if (elempack == 32)
        {
            const int min_width = nn_K > 1 && kernel_w <= 3 ? 32 : 16;
            use_compact = outw >= min_width && outw % 4 == 0;
        }
        if (elempack == 1)
            use_compact = outw >= 8;
    }

    if (use_compact)
    {
        int gcd = stride_w;
        int b = dilation_w;
        while (b != 0)
        {
            const int r = gcd % b;
            gcd = b;
            b = r;
        }

        groups = stride_w / gcd;
        step = dilation_w / gcd;

        // keep each compact tile within one output row
        int tile_w = TILE_N * 2;
        if (nn_M < nT)
        {
            while (tile_w > 16 && (outw + tile_w - 1) / tile_w * outh < nT)
                tile_w /= 2;
        }

        tile_w = std::min(tile_w, (outw + 3) / 4 * 4);
        const int extra = (kernel_w - 1) / groups * step;
        rowstep = tile_w + (extra + 3) / 4 * 4;
        use_compact = (size_t)groups * rowstep < (size_t)kernel_w * tile_w;
        if (use_compact)
            TILE_N = tile_w;
    }

    if (!use_compact)
    {
        if (nn_M < nT)
        {
            while (TILE_N > 16 && (N + TILE_N - 1) / TILE_N < nT)
                TILE_N /= 2;
        }
        TILE_N = std::min(TILE_N, (N + 3) / 4 * 4);
    }

    const int nn_w = (outw + TILE_N - 1) / TILE_N;
    const int nn_N = use_compact ? nn_w * outh : (N + TILE_N - 1) / TILE_N;
    const size_t bt_tile_size = use_compact ? (size_t)TILE_K / kernel_w * groups * rowstep : (size_t)TILE_K * TILE_N;

#if NCNN_XSMTVDOTII && __riscv_xsmtvdotii
    const bool use_slide = use_compact && stride_w == dilation_w && M % 8 == 0;
#elif NCNN_RUNTIME_CPU && NCNN_XSMTVDOTII
    const bool use_slide = use_compact && stride_w == dilation_w && M % 8 == 0 && cpu_support_riscv_xsmtvdotii();
#else
    const bool use_slide = false;
#endif

    // kernel offsets
    std::vector<int> _space_ofs;
    int* space_ofs = 0;
    if (use_compact && !use_slide)
    {
        _space_ofs.resize(TILE_K / 8);
        space_ofs = &_space_ofs[0];
        int base = 0;
        for (int kk = 0; kk < TILE_K / 8; kk += kernel_w)
        {
            for (int v = 0; v < groups; v++)
            {
                int offset = base;
                for (int x = v; x < kernel_w; x += groups)
                {
                    space_ofs[kk + x] = offset * 8;
                    offset += step;
                }
                base += rowstep;
            }
        }
    }

    // share each im2col tile across output channels
    const bool use_topT = nn_K > 1 && (top_blob.elempack != 8 || (use_compact ? outw : N) % 4 != 0);
    int nn_Mgroup = std::min(nn_M, (nT + nn_N - 1) / nn_N);
    if (use_topT)
    {
        // limit the partial sums per thread
        const size_t l2_cache_size = std::max(16384, (int)get_cpu_level2_cache_size());
        const size_t topT_tile_size = (size_t)TILE_M * TILE_N * sizeof(int);
        const size_t topT_budget = l2_cache_size > bt_tile_size ? l2_cache_size - bt_tile_size : 0;
        const int max_M_tiles = std::max(1, (int)(topT_budget / topT_tile_size));
        nn_Mgroup = std::max(nn_Mgroup, (nn_M + max_M_tiles - 1) / max_M_tiles);
    }
    const int nn_MN = nn_Mgroup * nn_N;
    const int num_threads = std::min(nT, nn_MN);

    Mat BT_tileX((int)bt_tile_size, 1, num_threads, (size_t)1u, 1, opt.workspace_allocator);
    if (BT_tileX.empty())
        return -100;

    Mat topT_tileX;
    if (use_topT)
    {
        const int nn_M_per_group = (nn_M + nn_Mgroup - 1) / nn_Mgroup;
        topT_tileX.create(TILE_M * TILE_N, nn_M_per_group, num_threads, (size_t)4u, 1, opt.workspace_allocator);
        if (topT_tileX.empty())
            return -100;
    }

    #pragma omp parallel for num_threads(num_threads)
    for (int ppij = 0; ppij < nn_MN; ppij++)
    {
        const int ppj = ppij / nn_Mgroup;
        const int ppi_group = ppij % nn_Mgroup;
        const int ppi_start = nn_M * ppi_group / nn_Mgroup;
        const int ppi_end = nn_M * (ppi_group + 1) / nn_Mgroup;

        const int dy = use_compact ? ppj / nn_w : 0;
        const int dx = (ppj - dy * nn_w) * TILE_N;
        const int j = dy * outw + dx;
        const int max_jj = std::min((use_compact ? outw : N) - dx, TILE_N);

        const int tid = get_omp_thread_num();
        Mat BT_tile = BT_tileX.channel(tid);

        for (int ppk = 0; ppk < nn_K; ppk++)
        {
            const int k = ppk * TILE_K;
            const int max_kk = std::min(K - k, TILE_K);

            // im2col
            if (use_compact)
                convolution_im2col_input_tile_compact_int8(bottom_blob, BT_tile, dx, dy, max_jj, k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, groups, step, rowstep);
            else
                convolution_im2col_input_tile_int8(bottom_blob, BT_tile, j, max_jj, k, max_kk, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h);

            // gemm
            for (int ppi = ppi_start; ppi < ppi_end; ppi++)
            {
                const int i = ppi * TILE_M;
                const int max_ii = std::min(M - i, TILE_M);
                const Mat AT_tile = AT.channel(ppi).row_range(ppk, 1);
                Mat topT_tile;
                if (use_topT)
                    topT_tile = topT_tileX.channel(tid).row_range(ppi - ppi_start, 1);

                const bool k_end = ppk + 1 == nn_K;
#if NCNN_XSMTVDOTII
                if (use_slide)
                {
#if __riscv_xsmtvdotii
                    convolution_gemm_transB_slide_tile_int8(AT_tile, BT_tile, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, kernel_w, rowstep);
#elif NCNN_RUNTIME_CPU
                    convolution_gemm_transB_slide_tile_int8_xsmtvdotii(AT_tile, BT_tile, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, kernel_w, rowstep);
#endif
                }
                else
#endif
                {
                    convolution_gemm_transB_packed_tile_int8(AT_tile, BT_tile, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, space_ofs);
                }
            }
        }
    }

    return 0;
}
