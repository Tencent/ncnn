// Copyright 2023 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_ARM84BF16 && __aarch64__ && !__ARM_FEATURE_BF16_VECTOR_ARITHMETIC
void convolution1d_im2col_gemm_transform_kernel_bf16s_bf16(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, const Option& opt);
int convolution1d_im2col_gemm_bf16s_bf16(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, const Mat& bias, int kernel_w, int dilation_w, int stride_w, int nT, const Option& opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_ARM84BF16 && __aarch64__ && __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
namespace Convolution_arm_bf16_utility {
#else
namespace Convolution_arm_utility {
#endif
void convolution_im2col_pack_A_tile_bf16(const Mat& A, Mat& AT, int i, int max_ii, int k, int max_kk);
void convolution_gemm_transB_packed_tile_bf16s(const Mat& AT_tile, const Mat& BT_tile, const Mat& CT_tile, Mat& topT_tile, Mat& top_blob, int i, int max_ii, int j, int max_jj, int k, int max_kk, bool k_end, int use_a53_a55_optimized_kernel);
}

static void convolution1d_im2col_input_tile_conv1s1_bf16(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk)
{
    const int elempack = bottom_blob.elempack;
    const size_t hstep = bottom_blob.w;

    const unsigned short* ptr = (const unsigned short*)bottom_blob + k * hstep + j * elempack;
    unsigned short* pp = B;

    int jj = 0;
#if __ARM_NEON
#if __aarch64__
    for (; jj + 11 < max_jj; jj += 12)
    {
        const unsigned short* p0 = ptr + jj * elempack;

        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                vst1q_u16(pp, vld1q_u16(p0));
                vst1q_u16(pp + 8, vld1q_u16(p0 + 8));
                vst1q_u16(pp + 16, vld1q_u16(p0 + 16));
                vst1q_u16(pp + 24, vld1q_u16(p0 + 24));
                vst1q_u16(pp + 32, vld1q_u16(p0 + 32));
                vst1q_u16(pp + 40, vld1q_u16(p0 + 40));
#else // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                uint16x8x4_t _r0 = vld4q_u16(p0);
                uint16x4x4_t _r1 = vld4_u16(p0 + 32);
                vst1q_u16(pp, _r0.val[0]);
                vst1_u16(pp + 8, _r1.val[0]);
                vst1q_u16(pp + 12, _r0.val[1]);
                vst1_u16(pp + 20, _r1.val[1]);
                vst1q_u16(pp + 24, _r0.val[2]);
                vst1_u16(pp + 32, _r1.val[2]);
                vst1q_u16(pp + 36, _r0.val[3]);
                vst1_u16(pp + 44, _r1.val[3]);
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                pp += 48;
                p0 += hstep * 4;
            }
        }

        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                uint16x8x4_t _r0;
                _r0.val[0] = vld1q_u16(p0);
                _r0.val[1] = vld1q_u16(p0 + hstep);
                _r0.val[2] = vld1q_u16(p0 + hstep * 2);
                _r0.val[3] = vld1q_u16(p0 + hstep * 3);
                vst4q_u16(pp, _r0);

                uint16x4x4_t _r1;
                _r1.val[0] = vld1_u16(p0 + 8);
                _r1.val[1] = vld1_u16(p0 + hstep + 8);
                _r1.val[2] = vld1_u16(p0 + hstep * 2 + 8);
                _r1.val[3] = vld1_u16(p0 + hstep * 3 + 8);
                vst4_u16(pp + 32, _r1);
                pp += 48;
                p0 += hstep * 4;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                uint16x8x2_t _r0;
                _r0.val[0] = vld1q_u16(p0);
                _r0.val[1] = vld1q_u16(p0 + hstep);
                vst2q_u16(pp, _r0);

                uint16x4x2_t _r1;
                _r1.val[0] = vld1_u16(p0 + 8);
                _r1.val[1] = vld1_u16(p0 + hstep + 8);
                vst2_u16(pp + 16, _r1);
                pp += 24;
                p0 += hstep * 2;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                vst1q_u16(pp, vld1q_u16(p0));
                vst1_u16(pp + 8, vld1_u16(p0 + 8));
                pp += 12;
                p0 += hstep;
            }
        }
    }
#endif // __aarch64__
    for (; jj + 7 < max_jj; jj += 8)
    {
        const unsigned short* p0 = ptr + jj * elempack;

        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                vst1q_u16(pp, vld1q_u16(p0));
                vst1q_u16(pp + 8, vld1q_u16(p0 + 8));
                vst1q_u16(pp + 16, vld1q_u16(p0 + 16));
                vst1q_u16(pp + 24, vld1q_u16(p0 + 24));
#else // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                uint16x8x4_t _r0 = vld4q_u16(p0);
                vst1q_u16(pp, _r0.val[0]);
                vst1q_u16(pp + 8, _r0.val[1]);
                vst1q_u16(pp + 16, _r0.val[2]);
                vst1q_u16(pp + 24, _r0.val[3]);
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                pp += 32;
                p0 += hstep * 4;
            }
        }

        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                uint16x8x4_t _r0;
                _r0.val[0] = vld1q_u16(p0);
                _r0.val[1] = vld1q_u16(p0 + hstep);
                _r0.val[2] = vld1q_u16(p0 + hstep * 2);
                _r0.val[3] = vld1q_u16(p0 + hstep * 3);
                vst4q_u16(pp, _r0);
                pp += 32;
                p0 += hstep * 4;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                uint16x8x2_t _r0;
                _r0.val[0] = vld1q_u16(p0);
                _r0.val[1] = vld1q_u16(p0 + hstep);
                vst2q_u16(pp, _r0);
                pp += 16;
                p0 += hstep * 2;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                vst1q_u16(pp, vld1q_u16(p0));
                pp += 8;
                p0 += hstep;
            }
        }
    }
    for (; jj + 3 < max_jj; jj += 4)
    {
        const unsigned short* p0 = ptr + jj * elempack;

        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                vst1q_u16(pp, vld1q_u16(p0));
                vst1q_u16(pp + 8, vld1q_u16(p0 + 8));
#else // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                uint16x4x4_t _r0 = vld4_u16(p0);
                vst1_u16(pp, _r0.val[0]);
                vst1_u16(pp + 4, _r0.val[1]);
                vst1_u16(pp + 8, _r0.val[2]);
                vst1_u16(pp + 12, _r0.val[3]);
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                pp += 16;
                p0 += hstep * 4;
            }
        }

        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                uint16x4x4_t _r0;
                _r0.val[0] = vld1_u16(p0);
                _r0.val[1] = vld1_u16(p0 + hstep);
                _r0.val[2] = vld1_u16(p0 + hstep * 2);
                _r0.val[3] = vld1_u16(p0 + hstep * 3);
                vst4_u16(pp, _r0);
                pp += 16;
                p0 += hstep * 4;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                uint16x4x2_t _r0;
                _r0.val[0] = vld1_u16(p0);
                _r0.val[1] = vld1_u16(p0 + hstep);
                vst2_u16(pp, _r0);
                pp += 8;
                p0 += hstep * 2;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                vst1_u16(pp, vld1_u16(p0));
                pp += 4;
                p0 += hstep;
            }
        }
    }
#endif // __ARM_NEON
    for (; jj + 1 < max_jj; jj += 2)
    {
        const unsigned short* p0 = ptr + jj * elempack;

#if __ARM_NEON
        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                vst1q_u16(pp, vld1q_u16(p0));
#else
                uint16x4x2_t _r0;
                _r0.val[0] = vld1_u16(p0);
                _r0.val[1] = vld1_u16(p0 + 4);
                vst2_u16(pp, _r0);
#endif
                pp += 8;
                p0 += hstep * 4;
            }
        }
#endif // __ARM_NEON
        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                pp[0] = p0[0];
                pp[1] = p0[hstep];
                pp[2] = p0[hstep * 2];
                pp[3] = p0[hstep * 3];
                pp[4] = p0[1];
                pp[5] = p0[hstep + 1];
                pp[6] = p0[hstep * 2 + 1];
                pp[7] = p0[hstep * 3 + 1];
                pp += 8;
                p0 += hstep * 4;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                pp[0] = p0[0];
                pp[1] = p0[hstep];
                pp[2] = p0[1];
                pp[3] = p0[hstep + 1];
                pp += 4;
                p0 += hstep * 2;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp[1] = p0[1];
                pp += 2;
                p0 += hstep;
            }
        }
    }
    for (; jj < max_jj; jj++)
    {
        const unsigned short* p0 = ptr + jj * elempack;

#if __ARM_NEON
        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
                vst1_u16(pp, vld1_u16(p0));
                pp += 4;
                p0 += hstep * 4;
            }
        }
#endif // __ARM_NEON
        if (elempack == 1)
        {
            for (int kk = 0; kk < max_kk; kk++)
            {
                pp[0] = p0[0];
                pp += 1;
                p0 += hstep;
            }
        }
    }
}

static void convolution1d_im2col_input_tile_bf16(const Mat& bottom_blob, Mat& B, int j, int max_jj, int k, int max_kk, int kernel_w, int dilation_w, int stride_w)
{
    if (kernel_w == 1 && stride_w == 1)
    {
        convolution1d_im2col_input_tile_conv1s1_bf16(bottom_blob, B, j, max_jj, k, max_kk);
        return;
    }

    const int elempack = bottom_blob.elempack;
    const size_t hstep = bottom_blob.w;

    const int kk0 = elempack == 4 ? k / 4 : k;
    const int p0 = kk0 / kernel_w;
    const int u0 = kk0 % kernel_w;

    unsigned short* pp = B;

    int jj = 0;
#if __ARM_NEON
    // vld2 reads one extra element for pack1 stride 2
    const unsigned short* end = (const unsigned short*)bottom_blob + hstep * bottom_blob.h;
#if __aarch64__
    for (; jj + 11 < max_jj; jj += 12)
    {
        const unsigned short* ptr = (const unsigned short*)bottom_blob + (j + jj) * stride_w * elempack;
        int p = p0;
        int u = u0;

        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
                const unsigned short* sptr = ptr + (p * hstep + u * dilation_w) * 4;
                if (stride_w == 1)
                {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    vst1q_u16(pp, vld1q_u16(sptr));
                    vst1q_u16(pp + 8, vld1q_u16(sptr + 8));
                    vst1q_u16(pp + 16, vld1q_u16(sptr + 16));
                    vst1q_u16(pp + 24, vld1q_u16(sptr + 24));
                    vst1q_u16(pp + 32, vld1q_u16(sptr + 32));
                    vst1q_u16(pp + 40, vld1q_u16(sptr + 40));
#else // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    uint16x8x4_t _r0 = vld4q_u16(sptr);
                    uint16x4x4_t _r1 = vld4_u16(sptr + 32);
                    vst1q_u16(pp, _r0.val[0]);
                    vst1_u16(pp + 8, _r1.val[0]);
                    vst1q_u16(pp + 12, _r0.val[1]);
                    vst1_u16(pp + 20, _r1.val[1]);
                    vst1q_u16(pp + 24, _r0.val[2]);
                    vst1_u16(pp + 32, _r1.val[2]);
                    vst1q_u16(pp + 36, _r0.val[3]);
                    vst1_u16(pp + 44, _r1.val[3]);
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                }
                else
                {
                    uint16x4_t _r0 = vld1_u16(sptr);
                    uint16x4_t _r1 = vld1_u16(sptr + stride_w * 4);
                    uint16x4_t _r2 = vld1_u16(sptr + stride_w * 8);
                    uint16x4_t _r3 = vld1_u16(sptr + stride_w * 12);
                    uint16x4_t _r4 = vld1_u16(sptr + stride_w * 16);
                    uint16x4_t _r5 = vld1_u16(sptr + stride_w * 20);
                    uint16x4_t _r6 = vld1_u16(sptr + stride_w * 24);
                    uint16x4_t _r7 = vld1_u16(sptr + stride_w * 28);
                    uint16x4_t _r8 = vld1_u16(sptr + stride_w * 32);
                    uint16x4_t _r9 = vld1_u16(sptr + stride_w * 36);
                    uint16x4_t _ra = vld1_u16(sptr + stride_w * 40);
                    uint16x4_t _rb = vld1_u16(sptr + stride_w * 44);
#if !__ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    transpose4x12_u16(_r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7, _r8, _r9, _ra, _rb);
#endif
                    vst1q_u16(pp, vcombine_u16(_r0, _r1));
                    vst1q_u16(pp + 8, vcombine_u16(_r2, _r3));
                    vst1q_u16(pp + 16, vcombine_u16(_r4, _r5));
                    vst1q_u16(pp + 24, vcombine_u16(_r6, _r7));
                    vst1q_u16(pp + 32, vcombine_u16(_r8, _r9));
                    vst1q_u16(pp + 40, vcombine_u16(_ra, _rb));
                }
                pp += 48;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }

        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                const unsigned short* sptr[4];
                for (int i = 0; i < 4; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                if (stride_w == 1)
                {
                    uint16x8x4_t _r0;
                    _r0.val[0] = vld1q_u16(sptr[0]);
                    _r0.val[1] = vld1q_u16(sptr[1]);
                    _r0.val[2] = vld1q_u16(sptr[2]);
                    _r0.val[3] = vld1q_u16(sptr[3]);
                    vst4q_u16(pp, _r0);

                    uint16x4x4_t _r1;
                    _r1.val[0] = vld1_u16(sptr[0] + 8);
                    _r1.val[1] = vld1_u16(sptr[1] + 8);
                    _r1.val[2] = vld1_u16(sptr[2] + 8);
                    _r1.val[3] = vld1_u16(sptr[3] + 8);
                    vst4_u16(pp + 32, _r1);
                }
                else if (stride_w == 2 && sptr[3] + 23 < end)
                {
                    uint16x8x4_t _r0;
                    _r0.val[0] = vld2q_u16(sptr[0]).val[0];
                    _r0.val[1] = vld2q_u16(sptr[1]).val[0];
                    _r0.val[2] = vld2q_u16(sptr[2]).val[0];
                    _r0.val[3] = vld2q_u16(sptr[3]).val[0];
                    vst4q_u16(pp, _r0);

                    uint16x4x4_t _r1;
                    _r1.val[0] = vld2_u16(sptr[0] + 16).val[0];
                    _r1.val[1] = vld2_u16(sptr[1] + 16).val[0];
                    _r1.val[2] = vld2_u16(sptr[2] + 16).val[0];
                    _r1.val[3] = vld2_u16(sptr[3] + 16).val[0];
                    vst4_u16(pp + 32, _r1);
                }
                else
                {
                    for (int x = 0; x < 12; x++)
                    {
                        pp[x * 4] = sptr[0][x * stride_w];
                        pp[x * 4 + 1] = sptr[1][x * stride_w];
                        pp[x * 4 + 2] = sptr[2][x * stride_w];
                        pp[x * 4 + 3] = sptr[3][x * stride_w];
                    }
                }
                pp += 48;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                const unsigned short* sptr[2];
                for (int i = 0; i < 2; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                if (stride_w == 1)
                {
                    uint16x8x2_t _r0;
                    _r0.val[0] = vld1q_u16(sptr[0]);
                    _r0.val[1] = vld1q_u16(sptr[1]);
                    vst2q_u16(pp, _r0);

                    uint16x4x2_t _r1;
                    _r1.val[0] = vld1_u16(sptr[0] + 8);
                    _r1.val[1] = vld1_u16(sptr[1] + 8);
                    vst2_u16(pp + 16, _r1);
                }
                else if (stride_w == 2 && sptr[1] + 23 < end)
                {
                    uint16x8x2_t _r0;
                    _r0.val[0] = vld2q_u16(sptr[0]).val[0];
                    _r0.val[1] = vld2q_u16(sptr[1]).val[0];
                    vst2q_u16(pp, _r0);

                    uint16x4x2_t _r1;
                    _r1.val[0] = vld2_u16(sptr[0] + 16).val[0];
                    _r1.val[1] = vld2_u16(sptr[1] + 16).val[0];
                    vst2_u16(pp + 16, _r1);
                }
                else
                {
                    for (int x = 0; x < 12; x++)
                    {
                        pp[x * 2] = sptr[0][x * stride_w];
                        pp[x * 2 + 1] = sptr[1][x * stride_w];
                    }
                }
                pp += 24;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                const unsigned short* sptr = ptr + p * hstep + u * dilation_w;
                if (stride_w == 1)
                {
                    vst1q_u16(pp, vld1q_u16(sptr));
                    vst1_u16(pp + 8, vld1_u16(sptr + 8));
                }
                else if (stride_w == 2 && sptr + 23 < end)
                {
                    vst1q_u16(pp, vld2q_u16(sptr).val[0]);
                    vst1_u16(pp + 8, vld2_u16(sptr + 16).val[0]);
                }
                else
                {
                    for (int x = 0; x < 12; x++)
                        pp[x] = sptr[x * stride_w];
                }
                pp += 12;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }
    }
#endif // __aarch64__
    for (; jj + 7 < max_jj; jj += 8)
    {
        const unsigned short* ptr = (const unsigned short*)bottom_blob + (j + jj) * stride_w * elempack;
        int p = p0;
        int u = u0;

        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
                const unsigned short* sptr = ptr + (p * hstep + u * dilation_w) * 4;
                if (stride_w == 1)
                {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    vst1q_u16(pp, vld1q_u16(sptr));
                    vst1q_u16(pp + 8, vld1q_u16(sptr + 8));
                    vst1q_u16(pp + 16, vld1q_u16(sptr + 16));
                    vst1q_u16(pp + 24, vld1q_u16(sptr + 24));
#else // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    uint16x8x4_t _r0 = vld4q_u16(sptr);
                    vst1q_u16(pp, _r0.val[0]);
                    vst1q_u16(pp + 8, _r0.val[1]);
                    vst1q_u16(pp + 16, _r0.val[2]);
                    vst1q_u16(pp + 24, _r0.val[3]);
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                }
                else
                {
                    uint16x4_t _r0 = vld1_u16(sptr);
                    uint16x4_t _r1 = vld1_u16(sptr + stride_w * 4);
                    uint16x4_t _r2 = vld1_u16(sptr + stride_w * 8);
                    uint16x4_t _r3 = vld1_u16(sptr + stride_w * 12);
                    uint16x4_t _r4 = vld1_u16(sptr + stride_w * 16);
                    uint16x4_t _r5 = vld1_u16(sptr + stride_w * 20);
                    uint16x4_t _r6 = vld1_u16(sptr + stride_w * 24);
                    uint16x4_t _r7 = vld1_u16(sptr + stride_w * 28);
#if !__ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    transpose4x8_u16(_r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7);
#endif
                    vst1q_u16(pp, vcombine_u16(_r0, _r1));
                    vst1q_u16(pp + 8, vcombine_u16(_r2, _r3));
                    vst1q_u16(pp + 16, vcombine_u16(_r4, _r5));
                    vst1q_u16(pp + 24, vcombine_u16(_r6, _r7));
                }
                pp += 32;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }

        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                const unsigned short* sptr[4];
                for (int i = 0; i < 4; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                if (stride_w == 1)
                {
                    uint16x8x4_t _r0;
                    _r0.val[0] = vld1q_u16(sptr[0]);
                    _r0.val[1] = vld1q_u16(sptr[1]);
                    _r0.val[2] = vld1q_u16(sptr[2]);
                    _r0.val[3] = vld1q_u16(sptr[3]);
                    vst4q_u16(pp, _r0);
                }
                else if (stride_w == 2 && sptr[3] + 15 < end)
                {
                    uint16x8x4_t _r0;
                    _r0.val[0] = vld2q_u16(sptr[0]).val[0];
                    _r0.val[1] = vld2q_u16(sptr[1]).val[0];
                    _r0.val[2] = vld2q_u16(sptr[2]).val[0];
                    _r0.val[3] = vld2q_u16(sptr[3]).val[0];
                    vst4q_u16(pp, _r0);
                }
                else
                {
                    for (int x = 0; x < 8; x++)
                    {
                        pp[x * 4] = sptr[0][x * stride_w];
                        pp[x * 4 + 1] = sptr[1][x * stride_w];
                        pp[x * 4 + 2] = sptr[2][x * stride_w];
                        pp[x * 4 + 3] = sptr[3][x * stride_w];
                    }
                }
                pp += 32;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                const unsigned short* sptr[2];
                for (int i = 0; i < 2; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                if (stride_w == 1)
                {
                    uint16x8x2_t _r0;
                    _r0.val[0] = vld1q_u16(sptr[0]);
                    _r0.val[1] = vld1q_u16(sptr[1]);
                    vst2q_u16(pp, _r0);
                }
                else if (stride_w == 2 && sptr[1] + 15 < end)
                {
                    uint16x8x2_t _r0;
                    _r0.val[0] = vld2q_u16(sptr[0]).val[0];
                    _r0.val[1] = vld2q_u16(sptr[1]).val[0];
                    vst2q_u16(pp, _r0);
                }
                else
                {
                    for (int x = 0; x < 8; x++)
                    {
                        pp[x * 2] = sptr[0][x * stride_w];
                        pp[x * 2 + 1] = sptr[1][x * stride_w];
                    }
                }
                pp += 16;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                const unsigned short* sptr = ptr + p * hstep + u * dilation_w;
                if (stride_w == 1)
                {
                    vst1q_u16(pp, vld1q_u16(sptr));
                }
                else if (stride_w == 2 && sptr + 15 < end)
                {
                    vst1q_u16(pp, vld2q_u16(sptr).val[0]);
                }
                else
                {
                    for (int x = 0; x < 8; x++)
                        pp[x] = sptr[x * stride_w];
                }
                pp += 8;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }
    }
    for (; jj + 3 < max_jj; jj += 4)
    {
        const unsigned short* ptr = (const unsigned short*)bottom_blob + (j + jj) * stride_w * elempack;
        int p = p0;
        int u = u0;

        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
                const unsigned short* sptr = ptr + (p * hstep + u * dilation_w) * 4;
                if (stride_w == 1)
                {
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    vst1q_u16(pp, vld1q_u16(sptr));
                    vst1q_u16(pp + 8, vld1q_u16(sptr + 8));
#else // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    uint16x4x4_t _r0 = vld4_u16(sptr);
                    vst1_u16(pp, _r0.val[0]);
                    vst1_u16(pp + 4, _r0.val[1]);
                    vst1_u16(pp + 8, _r0.val[2]);
                    vst1_u16(pp + 12, _r0.val[3]);
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                }
                else
                {
                    uint16x4_t _r0 = vld1_u16(sptr);
                    uint16x4_t _r1 = vld1_u16(sptr + stride_w * 4);
                    uint16x4_t _r2 = vld1_u16(sptr + stride_w * 8);
                    uint16x4_t _r3 = vld1_u16(sptr + stride_w * 12);
#if !__ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                    transpose4x4_u16(_r0, _r1, _r2, _r3);
#endif
                    vst1q_u16(pp, vcombine_u16(_r0, _r1));
                    vst1q_u16(pp + 8, vcombine_u16(_r2, _r3));
                }
                pp += 16;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }

        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                const unsigned short* sptr[4];
                for (int i = 0; i < 4; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                if (stride_w == 1)
                {
                    uint16x4x4_t _r0;
                    _r0.val[0] = vld1_u16(sptr[0]);
                    _r0.val[1] = vld1_u16(sptr[1]);
                    _r0.val[2] = vld1_u16(sptr[2]);
                    _r0.val[3] = vld1_u16(sptr[3]);
                    vst4_u16(pp, _r0);
                }
                else if (stride_w == 2 && sptr[3] + 7 < end)
                {
                    uint16x4x4_t _r0;
                    _r0.val[0] = vld2_u16(sptr[0]).val[0];
                    _r0.val[1] = vld2_u16(sptr[1]).val[0];
                    _r0.val[2] = vld2_u16(sptr[2]).val[0];
                    _r0.val[3] = vld2_u16(sptr[3]).val[0];
                    vst4_u16(pp, _r0);
                }
                else
                {
                    for (int x = 0; x < 4; x++)
                    {
                        pp[x * 4] = sptr[0][x * stride_w];
                        pp[x * 4 + 1] = sptr[1][x * stride_w];
                        pp[x * 4 + 2] = sptr[2][x * stride_w];
                        pp[x * 4 + 3] = sptr[3][x * stride_w];
                    }
                }
                pp += 16;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                const unsigned short* sptr[2];
                for (int i = 0; i < 2; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                if (stride_w == 1)
                {
                    uint16x4x2_t _r0;
                    _r0.val[0] = vld1_u16(sptr[0]);
                    _r0.val[1] = vld1_u16(sptr[1]);
                    vst2_u16(pp, _r0);
                }
                else if (stride_w == 2 && sptr[1] + 7 < end)
                {
                    uint16x4x2_t _r0;
                    _r0.val[0] = vld2_u16(sptr[0]).val[0];
                    _r0.val[1] = vld2_u16(sptr[1]).val[0];
                    vst2_u16(pp, _r0);
                }
                else
                {
                    for (int x = 0; x < 4; x++)
                    {
                        pp[x * 2] = sptr[0][x * stride_w];
                        pp[x * 2 + 1] = sptr[1][x * stride_w];
                    }
                }
                pp += 8;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                const unsigned short* sptr = ptr + p * hstep + u * dilation_w;
                if (stride_w == 1)
                {
                    vst1_u16(pp, vld1_u16(sptr));
                }
                else if (stride_w == 2 && sptr + 7 < end)
                {
                    vst1_u16(pp, vld2_u16(sptr).val[0]);
                }
                else
                {
                    for (int x = 0; x < 4; x++)
                        pp[x] = sptr[x * stride_w];
                }
                pp += 4;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }
    }
#endif // __ARM_NEON
    for (; jj + 1 < max_jj; jj += 2)
    {
        const unsigned short* ptr = (const unsigned short*)bottom_blob + (j + jj) * stride_w * elempack;
        int p = p0;
        int u = u0;

#if __ARM_NEON
        if (elempack == 4)
        {
            for (int kk = 0; kk < max_kk; kk += 4)
            {
                const unsigned short* sptr = ptr + (p * hstep + u * dilation_w) * 4;
                uint16x4x2_t _r;
                _r.val[0] = vld1_u16(sptr);
                _r.val[1] = vld1_u16(sptr + stride_w * 4);
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
                vst1q_u16(pp, vcombine_u16(_r.val[0], _r.val[1]));
#else
                vst2_u16(pp, _r);
#endif
                pp += 8;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }
#endif // __ARM_NEON
        if (elempack == 1)
        {
            int kk = 0;
#if __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk + 3 < max_kk; kk += 4)
            {
                const unsigned short* sptr[4];
                for (int i = 0; i < 4; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                pp[0] = sptr[0][0];
                pp[1] = sptr[1][0];
                pp[2] = sptr[2][0];
                pp[3] = sptr[3][0];
                pp[4] = sptr[0][stride_w];
                pp[5] = sptr[1][stride_w];
                pp[6] = sptr[2][stride_w];
                pp[7] = sptr[3][stride_w];
                pp += 8;
            }
            for (; kk + 1 < max_kk; kk += 2)
            {
                const unsigned short* sptr[2];
                for (int i = 0; i < 2; i++)
                {
                    sptr[i] = ptr + p * hstep + u * dilation_w;
                    u++;
                    if (u == kernel_w)
                    {
                        u = 0;
                        p++;
                    }
                }

                pp[0] = sptr[0][0];
                pp[1] = sptr[1][0];
                pp[2] = sptr[0][stride_w];
                pp[3] = sptr[1][stride_w];
                pp += 4;
            }
#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            for (; kk < max_kk; kk++)
            {
                const unsigned short* sptr = ptr + p * hstep + u * dilation_w;
                pp[0] = sptr[0];
                pp[1] = sptr[stride_w];
                pp += 2;

                u++;
                if (u == kernel_w)
                {
                    u = 0;
                    p++;
                }
            }
        }
    }
    for (; jj < max_jj; jj++)
    {
        const unsigned short* ptr = (const unsigned short*)bottom_blob + (j + jj) * stride_w * elempack;
        int p = p0;
        int u = u0;

        for (int kk = 0; kk < max_kk; kk += elempack)
        {
            const unsigned short* sptr = ptr + (p * hstep + u * dilation_w) * elempack;
#if __ARM_NEON
            if (elempack == 4)
            {
                vst1_u16(pp, vld1_u16(sptr));
                pp += 4;
            }
#endif // __ARM_NEON
            if (elempack == 1)
            {
                pp[0] = sptr[0];
                pp += 1;
            }

            u++;
            if (u == kernel_w)
            {
                u = 0;
                p++;
            }
        }
    }
}

static void convolution1d_im2col_gemm_get_optimal_tile_mnk_bf16s(int M, int N, int K, int& TILE_M, int& TILE_N, int& TILE_K, int nT)
{
    const int l2_cache_size_bf16 = (int)(get_cpu_level2_cache_size() / sizeof(unsigned short));

#if __aarch64__
    const int block_m = 8;
    const int block_n = 12;
#elif __ARM_NEON
    const int block_m = 4;
    const int block_n = 8;
#else
    const int block_m = 2;
    const int block_n = 2;
#endif

    // solve M
    {
        int nn_M = (M + block_m * 4 - 1) / (block_m * 4);
        nn_M = (nn_M + nT - 1) / nT * nT;
        TILE_M = ((M + nn_M - 1) / nn_M + block_m - 1) / block_m * block_m;
    }

    // solve K
    {
        // try not to split K
        TILE_K = (K + block_m - 1) / block_m * block_m;
        const int max_tile_m = l2_cache_size_bf16 / TILE_K - block_n;
        if (max_tile_m >= block_m)
        {
            TILE_M = std::min(TILE_M, max_tile_m / block_m * block_m);
        }
        else
        {
            const int tile_size = (l2_cache_size_bf16 - TILE_M * block_n * 2) / (TILE_M + block_n);
            TILE_K = std::max(block_m, tile_size / block_m * block_m);

            const int nn_K = (K + TILE_K - 1) / TILE_K;
            TILE_K = ((K + nn_K - 1) / nn_K + block_m - 1) / block_m * block_m;
        }
    }

    // solve N
    if (N > 0)
    {
        const int tile_size = (l2_cache_size_bf16 - TILE_M * TILE_K) / (TILE_K + (K > TILE_K ? TILE_M * 2 : 0));
        TILE_N = std::max(block_n, tile_size / block_n * block_n);

        const int nn_N = (N + TILE_N - 1) / TILE_N;
        TILE_N = std::min(N, ((N + nn_N - 1) / nn_N + block_n - 1) / block_n * block_n);
    }
}

static void convolution1d_im2col_gemm_transform_kernel_bf16s(const Mat& kernel, Mat& AT, int inch, int outch, int kernel_w, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM84BF16 && __aarch64__ && !__ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if (ncnn::cpu_support_arm_bf16())
    {
        convolution1d_im2col_gemm_transform_kernel_bf16s_bf16(kernel, AT, inch, outch, kernel_w, opt);
        return;
    }
#endif

    const int M = outch;
    const int K = inch * kernel_w;

    int TILE_M, TILE_N, TILE_K;
    convolution1d_im2col_gemm_get_optimal_tile_mnk_bf16s(M, 0, K, TILE_M, TILE_N, TILE_K, opt.num_threads);

    const int nn_M = (M + TILE_M - 1) / TILE_M;

    int elempack = 1;
#if __ARM_NEON
    if (opt.use_packing_layout)
    {
        elempack = inch % 4 == 0 ? 4 : 1;
    }
#endif // __ARM_NEON
#if __ARM_FEATURE_SVE
    // TODO use native vlen packing
    if (svcntb() != 16)
        elempack = 1;
#endif // __ARM_FEATURE_SVE

    // kw-inch-outch to pa-kw-inch/pa-outch
    Mat A_data(K, outch, (size_t)2u);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < outch; q++)
    {
        const float* kptr = (const float*)kernel + q * K;
        unsigned short* g00 = A_data.row<unsigned short>(q);

        if (kernel_w == 1 || elempack == 1)
        {
            int i = 0;
#if __ARM_FEATURE_SVE
            const int packn = svcntw();
            for (; i < K; i += packn)
            {
                const svbool_t _pg = svwhilelt_b32((unsigned int)i, (unsigned int)K);
                svuint32_t _p = svreinterpret_u32_f32(svld1_f32(_pg, kptr + i));
                _p = svlsr_n_u32_x(_pg, svadd_n_u32_x(_pg, _p, 0x8000), 16);
                svst1h_u32(_pg, g00 + i, _p);
            }
#elif __ARM_NEON
            for (; i + 7 < K; i += 8)
            {
                uint16x4_t _v0 = float2bfloat(vld1q_f32(kptr + i));
                uint16x4_t _v1 = float2bfloat(vld1q_f32(kptr + i + 4));
                vst1q_u16(g00 + i, vcombine_u16(_v0, _v1));
            }
            for (; i + 3 < K; i += 4)
            {
                vst1_u16(g00 + i, float2bfloat(vld1q_f32(kptr + i)));
            }
#endif
            for (; i < K; i++)
            {
                g00[i] = float32_to_bfloat16(kptr[i]);
            }
        }
        else
        {
            for (int p = 0; p < inch; p += 4)
            {
                const float* k0 = kptr + p * kernel_w;
                const float* k1 = k0 + kernel_w;
                const float* k2 = k1 + kernel_w;
                const float* k3 = k2 + kernel_w;

                int k = 0;
#if __ARM_NEON
                if (kernel_w == 3)
                {
                    float32x4x3_t _r = vld3q_f32(k0);
                    vst1_u16(g00, float2bfloat(_r.val[0]));
                    vst1_u16(g00 + 4, float2bfloat(_r.val[1]));
                    vst1_u16(g00 + 8, float2bfloat(_r.val[2]));
                    g00 += 12;
                    k = 3;
                }
                for (; k + 3 < kernel_w; k += 4)
                {
                    uint16x4x4_t _r;
                    _r.val[0] = float2bfloat(vld1q_f32(k0 + k));
                    _r.val[1] = float2bfloat(vld1q_f32(k1 + k));
                    _r.val[2] = float2bfloat(vld1q_f32(k2 + k));
                    _r.val[3] = float2bfloat(vld1q_f32(k3 + k));
                    vst4_u16(g00, _r);
                    g00 += 16;
                }
#endif // __ARM_NEON
                for (; k < kernel_w; k++)
                {
                    g00[0] = float32_to_bfloat16(k0[k]);
                    g00[1] = float32_to_bfloat16(k1[k]);
                    g00[2] = float32_to_bfloat16(k2[k]);
                    g00[3] = float32_to_bfloat16(k3[k]);
                    g00 += 4;
                }
            }
        }
    }

    AT.create(TILE_K * TILE_M, (K + TILE_K - 1) / TILE_K, nn_M, (size_t)2u);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ppi = 0; ppi < nn_M; ppi++)
    {
        const int i = ppi * TILE_M;

        const int max_ii = std::min(M - i, TILE_M);

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min(K - k, TILE_K);

            Mat AT_tile = AT.channel(ppi).row_range(k / TILE_K, 1);

#if NCNN_RUNTIME_CPU && NCNN_ARM84BF16 && __aarch64__ && __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            Convolution_arm_bf16_utility::convolution_im2col_pack_A_tile_bf16(A_data, AT_tile, i, max_ii, k, max_kk);
#else
            Convolution_arm_utility::convolution_im2col_pack_A_tile_bf16(A_data, AT_tile, i, max_ii, k, max_kk);
#endif
        }
    }
}

static int convolution1d_im2col_gemm_bf16s(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, const Mat& bias, int kernel_w, int dilation_w, int stride_w, int nT, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM84BF16 && __aarch64__ && !__ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if (ncnn::cpu_support_arm_bf16())
    {
        return convolution1d_im2col_gemm_bf16s_bf16(bottom_blob, top_blob, AT, bias, kernel_w, dilation_w, stride_w, nT, opt);
    }
#endif

    const int M = top_blob.h * top_blob.elempack;
    const int N = top_blob.w;
    const int K = bottom_blob.h * bottom_blob.elempack * kernel_w;

    int TILE_M, TILE_N, TILE_K;
    convolution1d_im2col_gemm_get_optimal_tile_mnk_bf16s(M, N, K, TILE_M, TILE_N, TILE_K, nT);

    const int nn_M = (M + TILE_M - 1) / TILE_M;
    const int nn_N = (N + TILE_N - 1) / TILE_N;
    const int nn_K = (K + TILE_K - 1) / TILE_K;

    Mat BT(TILE_K * TILE_N, nn_K, nn_N, 2u, opt.workspace_allocator);
    if (BT.empty())
        return -100;

    const int nn_NK = nn_N * nn_K;
    if (nn_NK == 1)
    {
        convolution1d_im2col_input_tile_bf16(bottom_blob, BT, 0, N, 0, K, kernel_w, dilation_w, stride_w);
    }
    else
    {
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

            convolution1d_im2col_input_tile_bf16(bottom_blob, BT_tile, j, max_jj, k, max_kk, kernel_w, dilation_w, stride_w);
        }
    }

    Mat topT_tileX;
    if (K > TILE_K)
    {
        topT_tileX.create(TILE_N * TILE_M, 1, nT, 4u, opt.workspace_allocator);
        if (topT_tileX.empty())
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

        Mat topT_tile;
        if (K > TILE_K)
            topT_tile = topT_tileX.channel(get_omp_thread_num());

        for (int k = 0; k < K; k += TILE_K)
        {
            const int max_kk = std::min(K - k, TILE_K);

            const Mat AT_tile = AT.channel(ppi).row_range(k / TILE_K, 1);
            const Mat BT_tile = BT.channel(ppj).row_range(k / TILE_K, 1);

            bool k_end = k + TILE_K >= K;

#if NCNN_RUNTIME_CPU && NCNN_ARM84BF16 && __aarch64__ && __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
            Convolution_arm_bf16_utility::convolution_gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, bias, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, opt.use_a53_a55_optimized_kernel);
#else
            Convolution_arm_utility::convolution_gemm_transB_packed_tile_bf16s(AT_tile, BT_tile, bias, topT_tile, top_blob, i, max_ii, j, max_jj, k, max_kk, k_end, opt.use_a53_a55_optimized_kernel);
#endif
        }
    }

    return 0;
}
