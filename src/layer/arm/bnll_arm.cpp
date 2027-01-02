// Copyright 2026 <pchar.cn> futz12
// SPDX-License-Identifier: BSD-3-Clause

#include "bnll_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

BNLL_arm::BNLL_arm()
{
#if __ARM_NEON
    support_packing = true;
#if NCNN_ARM82
    support_fp16_storage = cpu_support_arm_asimdhp();
#endif
#endif // __ARM_NEON

#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

static void bnll(float* ptr, int size)
{
    int i = 0;
#if __ARM_NEON
#if __aarch64__
    for (; i + 7 < size; i += 8)
    {
        float32x4_t _p0 = vld1q_f32(ptr);
        float32x4_t _p1 = vld1q_f32(ptr + 4);
        _p0 = bnll_ps(_p0);
        _p1 = bnll_ps(_p1);
        vst1q_f32(ptr, _p0);
        vst1q_f32(ptr + 4, _p1);
        ptr += 8;
    }
#endif // __aarch64__
    for (; i + 3 < size; i += 4)
    {
        float32x4_t _p = vld1q_f32(ptr);
        _p = bnll_ps(_p);
        vst1q_f32(ptr, _p);
        ptr += 4;
    }
#endif // __ARM_NEON
    for (; i < size; i++)
    {
        if (*ptr > 0)
            *ptr = *ptr + logf(1.f + expf(-*ptr));
        else
            *ptr = logf(1.f + expf(*ptr));
        ptr++;
    }
}

int BNLL_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
#if NCNN_ARM82 || NCNN_BF16
    int elembits = bottom_top_blob.elembits();
#endif

#if NCNN_ARM82
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
        return forward_inplace_fp16s(bottom_top_blob, opt);
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blob, opt);
#endif

    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * bottom_top_blob.elempack;
    const int nT = (size_t)size * channels >= 4096 ? opt.num_threads : 1;

    if (channels >= nT)
    {
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < channels; q++)
        {
            float* ptr = bottom_top_blob.channel(q);
            bnll(ptr, size);
        }
    }
    else
    {
        const int sizen = (int)alignSize((size + nT - 1) / nT, 16);
        const int nn_size = (size + sizen - 1) / sizen;

        #pragma omp parallel for num_threads(nT)
        for (int ii = 0; ii < channels * nn_size; ii++)
        {
            const int q = ii / nn_size;
            const int i = ii % nn_size * sizen;
            const int size1 = std::min(sizen, size - i);

            float* ptr = bottom_top_blob.channel(q);
            bnll(ptr + i, size1);
        }
    }

    return 0;
}

#if NCNN_ARM82
void bnll_fp16s_asimdhp(__fp16* ptr, int size);

int BNLL_arm::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * bottom_top_blob.elempack;
    const int nT = (size_t)size * channels >= 4096 ? opt.num_threads : 1;

    if (channels >= nT)
    {
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < channels; q++)
        {
            __fp16* ptr = bottom_top_blob.channel(q);
            bnll_fp16s_asimdhp(ptr, size);
        }
    }
    else
    {
        const int sizen = (int)alignSize((size + nT - 1) / nT, 16);
        const int nn_size = (size + sizen - 1) / sizen;

        #pragma omp parallel for num_threads(nT)
        for (int ii = 0; ii < channels * nn_size; ii++)
        {
            const int q = ii / nn_size;
            const int i = ii % nn_size * sizen;
            const int size1 = std::min(sizen, size - i);

            __fp16* ptr = bottom_top_blob.channel(q);
            bnll_fp16s_asimdhp(ptr + i, size1);
        }
    }

    return 0;
}
#endif // NCNN_ARM82

#if NCNN_BF16
static void bnll_bf16s(unsigned short* ptr, int size)
{
    int i = 0;
#if __ARM_NEON
#if __aarch64__
    for (; i + 7 < size; i += 8)
    {
        uint16x8_t _p = vld1q_u16(ptr);
        float32x4_t _p0 = bfloat2float(vget_low_u16(_p));
        float32x4_t _p1 = bfloat2float(vget_high_u16(_p));
        _p0 = bnll_ps(_p0);
        _p1 = bnll_ps(_p1);
        vst1q_u16(ptr, vcombine_u16(float2bfloat(_p0), float2bfloat(_p1)));
        ptr += 8;
    }
#endif // __aarch64__
    for (; i + 3 < size; i += 4)
    {
        float32x4_t _p = bfloat2float(vld1_u16(ptr));
        _p = bnll_ps(_p);
        vst1_u16(ptr, float2bfloat(_p));
        ptr += 4;
    }
#endif // __ARM_NEON
    for (; i < size; i++)
    {
        float v = bfloat16_to_float32(*ptr);
        if (v > 0)
            v = v + logf(1.f + expf(-v));
        else
            v = logf(1.f + expf(v));
        *ptr = float32_to_bfloat16(v);
        ptr++;
    }
}

int BNLL_arm::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d * bottom_top_blob.elempack;
    const int nT = (size_t)size * channels >= 4096 ? opt.num_threads : 1;

    if (channels >= nT)
    {
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < channels; q++)
        {
            unsigned short* ptr = bottom_top_blob.channel(q);
            bnll_bf16s(ptr, size);
        }
    }
    else
    {
        const int sizen = (int)alignSize((size + nT - 1) / nT, 16);
        const int nn_size = (size + sizen - 1) / sizen;

        #pragma omp parallel for num_threads(nT)
        for (int ii = 0; ii < channels * nn_size; ii++)
        {
            const int q = ii / nn_size;
            const int i = ii % nn_size * sizen;
            const int size1 = std::min(sizen, size - i);

            unsigned short* ptr = bottom_top_blob.channel(q);
            bnll_bf16s(ptr + i, size1);
        }
    }

    return 0;
}
#endif // NCNN_BF16

} // namespace ncnn
