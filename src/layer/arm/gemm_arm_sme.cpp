// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_arm.h"
#include "cpu.h"

#include <limits.h>
#include <string.h>

#include <arm_neon.h>
#include <arm_sme.h>

namespace ncnn {

// Each SME outer product consumes a pair of adjacent K values per row.
// Transpose pairs as 32-bit units.
static void pack_A_fp16s_sme(const Mat& A, unsigned short* dst, int i, int rows)
{
    const int K = A.w;
    int r = 0;
    for (; r + 3 < rows; r += 4)
    {
        const unsigned short* p = A.row<unsigned short>(i + r);
        for (int k = 0; k < K; k += 8)
        {
            const uint32x4_t a = vreinterpretq_u32_u16(vld1q_u16(p + k));
            const uint32x4_t b = vreinterpretq_u32_u16(vld1q_u16(p + K + k));
            const uint32x4_t c = vreinterpretq_u32_u16(vld1q_u16(p + 2 * K + k));
            const uint32x4_t d = vreinterpretq_u32_u16(vld1q_u16(p + 3 * K + k));
            const uint32x4x2_t ab = vzipq_u32(a, b);
            const uint32x4x2_t cd = vzipq_u32(c, d);
            unsigned short* out = dst + k * 32 + r * 2;
            vst1q_u16(out, vreinterpretq_u16_u32(vcombine_u32(vget_low_u32(ab.val[0]), vget_low_u32(cd.val[0]))));
            vst1q_u16(out + 64, vreinterpretq_u16_u32(vcombine_u32(vget_high_u32(ab.val[0]), vget_high_u32(cd.val[0]))));
            vst1q_u16(out + 128, vreinterpretq_u16_u32(vcombine_u32(vget_low_u32(ab.val[1]), vget_low_u32(cd.val[1]))));
            vst1q_u16(out + 192, vreinterpretq_u16_u32(vcombine_u32(vget_high_u32(ab.val[1]), vget_high_u32(cd.val[1]))));
        }
    }
    for (; r < rows; r++)
    {
        const unsigned short* p = A.row<unsigned short>(i + r);
        for (int k = 0; k < K; k += 2)
        {
            dst[k * 32 + r * 2] = p[k];
            dst[k * 32 + r * 2 + 1] = p[k + 1];
        }
    }
}

// Reuse the AArch64 fp16s 12/8/4-column BT layout. Interleave adjacent
// K values for just one 32-column stripe per worker, shared across M.
static void pack_B_fp16s_sme(const unsigned short* b, unsigned short* dst, int start, int cols, int K, int tile_n, int tile_k)
{
    const int end = std::min(start + 32, cols);
    if (end - start != 32)
        memset(dst, 0, K * 64u);
    for (int k = 0; k < K; k += tile_k)
    {
        const int kk = std::min(tile_k, K - k);
        for (int j = start; j < end; j += 4)
        {
            const int g = j / 12 * 12;
            const int nr = std::min(12, cols - g);
            const unsigned short* p = b + (size_t)k * tile_n + (size_t)g * kk + (j - g);
            unsigned short* d = dst + k * 32 + (j - start) * 2;
            for (int x = 0; x < kk; x += 2)
            {
                const unsigned short* ptr = p + (size_t)x * nr;
                uint16x4x2_t v;
                v.val[0] = vld1_u16(ptr);
                v.val[1] = vld1_u16(ptr + nr);
                vst2_u16(d + x * 32, v);
            }
        }
    }
}

// Four 16x16 FP32 tiles cover the 32x32 result. Accumulate all K
// before storing, including when the original weights span many tiles.
__arm_new("za") __arm_locally_streaming static void gemm_panel_fp16s_sme(const unsigned short* a, const unsigned short* b, float* out, int M, int cols, int N, int K)
{
    const svbool_t all = svptrue_b16();
    const svbool_t pc = svwhilelt_b32(0, cols);
    const svbool_t pc1 = svwhilelt_b32(16, cols);
    for (int i = 0; i < M; i += 32)
    {
        svzero_za();
        const unsigned short* pA = a + (size_t)i * K;
        const unsigned short* pB = b;
        for (int x = 0; x < K; x += 2)
        {
            svfloat16_t a0 = svreinterpret_f16_u16(svld1_u16(all, pA));
            svfloat16_t a1 = svreinterpret_f16_u16(svld1_u16(all, pA + 32));
            svfloat16_t b0 = svreinterpret_f16_u16(svld1_u16(all, pB));
            svfloat16_t b1 = svreinterpret_f16_u16(svld1_u16(all, pB + 32));
            svmopa_za32_f16_m(0, all, all, a0, b0);
            svmopa_za32_f16_m(1, all, all, a0, b1);
            svmopa_za32_f16_m(2, all, all, a1, b0);
            svmopa_za32_f16_m(3, all, all, a1, b1);
            pA += 64;
            pB += 64;
        }
        for (int r = 0; r < 16 && r + i < M; r++)
        {
            float* d = out + (size_t)(r + i) * N;
            svst1_hor_za32(0, r, pc, d);
            if (cols > 16)
                svst1_hor_za32(1, r, pc1, d + 16);
            if (r + i + 16 < M)
            {
                svst1_hor_za32(2, r, pc, d + (size_t)16 * N);
                if (cols > 16)
                    svst1_hor_za32(3, r, pc1, d + (size_t)16 * N + 16);
            }
        }
    }
}

int gemm_BT_fp16s_sme(const Mat& A, const Mat& BT, Mat& output, int tile_n, int tile_k, int threads, const Option& opt)
{
    const int M = A.h;
    const int K = A.w;
    const int N = output.w;
    if (svcntsw() != 16 || K > INT_MAX / 64 || M > INT_MAX - 32 || N > INT_MAX - 32)
        return 1;

    const int panels = (M - 1) / 32 + 1;
    Mat AT(32 * K, panels, (size_t)2u, opt.workspace_allocator);
    Mat tmp(32 * K, threads, (size_t)2u, opt.workspace_allocator);
    if (AT.empty() || tmp.empty())
        return 1;

    #pragma omp parallel for num_threads(threads)
    for (int i = 0; i < panels; i++)
    {
        unsigned short* dst = AT.row<unsigned short>(i);
        const int rows = std::min(32, M - i * 32);
        if (rows != 32)
            memset(dst, 0, 32 * K * 2u);
        pack_A_fp16s_sme(A, dst, i * 32, rows);
    }

    int unsupported = 0;
    const int tiles = (N - 1) / tile_n + 1;
    const int stripes = (std::min(tile_n, N) - 1) / 32 + 1;
    #pragma omp parallel for num_threads(threads)
    for (int t = 0; t < tiles * stripes; t++)
    {
        const int i = t % stripes * 32;
        const int j = t / stripes;
        const int cols = std::min(tile_n, N - j * tile_n);
        if (i >= cols)
            continue;

        // A worker can have a different streaming vector length. Fall
        // back to the original kernel for the entire result in that case.
        if (svcntsw() != 16)
        {
            #pragma omp atomic write
            unsupported = 1;
            continue;
        }

        unsigned short* tmp_b = tmp.row<unsigned short>(get_omp_thread_num());
        pack_B_fp16s_sme(BT.channel(j), tmp_b, i, cols, K, tile_n, tile_k);
        gemm_panel_fp16s_sme(AT, tmp_b, output.row(0) + j * tile_n + i, M, std::min(cols - i, 32), N, K);
    }
    return unsupported;
}

} // namespace ncnn
