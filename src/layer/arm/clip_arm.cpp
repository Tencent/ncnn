// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "clip_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

#if __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif // __ARM_FEATURE_SVE

#if __ARM_FEATURE_MVE
#include <arm_mve.h>
#endif // __ARM_FEATURE_MVE

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

#if NCNN_ARM82
#include "clip_fp16s.h"
#endif

Clip_arm::Clip_arm()
{
#if __ARM_NEON
    support_packing = true;
#if __ARM_FEATURE_SVE
    support_any_packing = true;
#endif // __ARM_FEATURE_SVE
#if NCNN_ARM82
    support_fp16_storage = cpu_support_arm_asimdhp();
#endif
#endif // __ARM_NEON

#if (__ARM_FEATURE_MVE & 2)
    support_fp16_storage = true;
#endif // (__ARM_FEATURE_MVE & 2)

#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

#if (__ARM_FEATURE_MVE & 2)
template<bool bf16>
static int clip_16s(Mat& bottom_top_blob, float min, float max, const Option& opt)
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        if (!bf16)
        {
            __fp16* ptr = bottom_top_blob.channel(q);
            float16x8_t _min = vdupq_n_f16(min);
            float16x8_t _max = vdupq_n_f16(max);
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                _p = vmaxnmq_f16(_p, _min);
                _p = vminnmq_f16(_p, _max);
                vst1q_p_f16(ptr + i, _p, _mask);
            }
        }
        else
        {
            unsigned short* ptr = bottom_top_blob.channel(q);
            float32x4_t _min = vdupq_n_f32(min);
            float32x4_t _max = vdupq_n_f32(max);
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = load_16s<bf16>(ptr + i);
                _p = vmaxnmq_f32(_p, _min);
                _p = vminnmq_f32(_p, _max);
                store_16s<bf16>(ptr + i, _p, _mask);
            }
        }
    }

    return 0;
}
#endif // (__ARM_FEATURE_MVE & 2)

int Clip_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
    int elembits = bottom_top_blob.elembits();

#if (__ARM_FEATURE_MVE & 2)
    if (opt.use_fp16_storage && elembits == 16)
        return clip_16s<false>(bottom_top_blob, min, max, opt);
#elif NCNN_ARM82
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
        return forward_inplace_fp16s(bottom_top_blob, opt);
#endif

#if NCNN_BF16
    if (opt.use_bf16_storage && elembits == 16)
        return forward_inplace_bf16s(bottom_top_blob, opt);
#endif

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float* ptr = bottom_top_blob.channel(q);

        int i = 0;
#if __ARM_FEATURE_SVE
        const int packn = svcntw();
        const svbool_t _pg = svptrue_b32();
        const svfloat32_t _min = svdup_n_f32(min);
        const svfloat32_t _max = svdup_n_f32(max);
        for (; i + packn * 4 <= size; i += packn * 4)
        {
            svfloat32_t _p0 = svld1_f32(_pg, ptr);
            svfloat32_t _p1 = svld1_f32(_pg, ptr + packn);
            svfloat32_t _p2 = svld1_f32(_pg, ptr + packn * 2);
            svfloat32_t _p3 = svld1_f32(_pg, ptr + packn * 3);
            _p0 = svmax_f32_x(_pg, _p0, _min);
            _p1 = svmax_f32_x(_pg, _p1, _min);
            _p2 = svmax_f32_x(_pg, _p2, _min);
            _p3 = svmax_f32_x(_pg, _p3, _min);
            _p0 = svmin_f32_x(_pg, _p0, _max);
            _p1 = svmin_f32_x(_pg, _p1, _max);
            _p2 = svmin_f32_x(_pg, _p2, _max);
            _p3 = svmin_f32_x(_pg, _p3, _max);
            svst1_f32(_pg, ptr, _p0);
            svst1_f32(_pg, ptr + packn, _p1);
            svst1_f32(_pg, ptr + packn * 2, _p2);
            svst1_f32(_pg, ptr + packn * 3, _p3);
            ptr += packn * 4;
        }
        for (; i + packn <= size; i += packn)
        {
            svfloat32_t _p = svld1_f32(_pg, ptr);
            _p = svmax_f32_x(_pg, _p, _min);
            _p = svmin_f32_x(_pg, _p, _max);
            svst1_f32(_pg, ptr, _p);
            ptr += packn;
        }
        if (i < size)
        {
            const svbool_t _pg1 = svwhilelt_b32((unsigned int)i, (unsigned int)size);
            svfloat32_t _p = svld1_f32(_pg1, ptr);
            _p = svmax_f32_x(_pg1, _p, _min);
            _p = svmin_f32_x(_pg1, _p, _max);
            svst1_f32(_pg1, ptr, _p);
        }
#else // __ARM_FEATURE_SVE
#if __ARM_NEON
        float32x4_t _min = vdupq_n_f32(min);
        float32x4_t _max = vdupq_n_f32(max);
        for (; i + 15 < size; i += 16)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "prfm   pldl1keep, [%0, #512]   \n"
                "ld1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0] \n"
                "fmax   v0.4s, v0.4s, %2.4s     \n"
                "fmax   v1.4s, v1.4s, %2.4s     \n"
                "fmax   v2.4s, v2.4s, %2.4s     \n"
                "fmax   v3.4s, v3.4s, %2.4s     \n"
                "fmin   v0.4s, v0.4s, %3.4s     \n"
                "fmin   v1.4s, v1.4s, %3.4s     \n"
                "fmin   v2.4s, v2.4s, %3.4s     \n"
                "fmin   v3.4s, v3.4s, %3.4s     \n"
                "st1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0], #64 \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_min), // %2
                "w"(_max)  // %3
                : "memory", "v0", "v1", "v2", "v3");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #512]      \n"
                "vldm       %0, {d0-d7}     \n"
                "vmax.f32   q0, q0, %q2     \n"
                "vmax.f32   q1, q1, %q2     \n"
                "vmax.f32   q2, q2, %q2     \n"
                "vmax.f32   q3, q3, %q2     \n"
                "vmin.f32   q0, q0, %q3     \n"
                "vmin.f32   q1, q1, %q3     \n"
                "vmin.f32   q2, q2, %q3     \n"
                "vmin.f32   q3, q3, %q3     \n"
                "vstm       %0!, {d0-d7}    \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_min), // %2
                "w"(_max)  // %3
                : "memory", "q0", "q1", "q2", "q3");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            float32x4_t _p0 = vld1q_f32(ptr);
            float32x4_t _p1 = vld1q_f32(ptr + 4);
            float32x4_t _p2 = vld1q_f32(ptr + 8);
            float32x4_t _p3 = vld1q_f32(ptr + 12);
            _p0 = vmaxq_f32(_p0, _min);
            _p1 = vmaxq_f32(_p1, _min);
            _p2 = vmaxq_f32(_p2, _min);
            _p3 = vmaxq_f32(_p3, _min);
            _p0 = vminq_f32(_p0, _max);
            _p1 = vminq_f32(_p1, _max);
            _p2 = vminq_f32(_p2, _max);
            _p3 = vminq_f32(_p3, _max);
            vst1q_f32(ptr, _p0);
            vst1q_f32(ptr + 4, _p1);
            vst1q_f32(ptr + 8, _p2);
            vst1q_f32(ptr + 12, _p3);
            ptr += 16;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 7 < size; i += 8)
        {
            float32x4_t _p0 = vld1q_f32(ptr);
            float32x4_t _p1 = vld1q_f32(ptr + 4);
            _p0 = vmaxq_f32(_p0, _min);
            _p1 = vmaxq_f32(_p1, _min);
            _p0 = vminq_f32(_p0, _max);
            _p1 = vminq_f32(_p1, _max);
            vst1q_f32(ptr, _p0);
            vst1q_f32(ptr + 4, _p1);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vld1q_f32(ptr);
            _p = vmaxq_f32(_p, _min);
            _p = vminq_f32(_p, _max);
            vst1q_f32(ptr, _p);
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        float32x4_t _min = vdupq_n_f32(min);
        float32x4_t _max = vdupq_n_f32(max);
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = vld1q_f32(ptr + i);
            _p = vmaxnmq_f32(_p, _min);
            _p = vminnmq_f32(_p, _max);
            vst1q_p_f32(ptr + i, _p, _mask);
        }
#else
        for (; i < size; i++)
        {
            if (*ptr < min)
                *ptr = min;

            if (*ptr > max)
                *ptr = max;

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
#endif // __ARM_FEATURE_SVE
    }

    return 0;
}

#if NCNN_ARM82
int Clip_arm::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    return clip_fp16s(bottom_top_blob, min, max, opt);
}
#endif // NCNN_ARM82

#if NCNN_BF16
int Clip_arm::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
#if (__ARM_FEATURE_MVE & 2)
    return clip_16s<true>(bottom_top_blob, min, max, opt);
#else
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        unsigned short* ptr = bottom_top_blob.channel(q);

        int i = 0;
#if __ARM_FEATURE_SVE
        const int packn = svcnth();
        const svbool_t _pg16 = svptrue_b16();
        const svbool_t _pg32 = svptrue_b32();
        const svfloat32_t _min = svdup_n_f32(min);
        const svfloat32_t _max = svdup_n_f32(max);
        for (; i + packn <= size; i += packn)
        {
            svuint16_t _p = svld1_u16(_pg16, ptr);
            svuint32_t _p0 = svlsl_n_u32_x(_pg32, svunpklo_u32(_p), 16);
            svuint32_t _p1 = svlsl_n_u32_x(_pg32, svunpkhi_u32(_p), 16);
            svfloat32_t _p0f = svreinterpret_f32_u32(_p0);
            svfloat32_t _p1f = svreinterpret_f32_u32(_p1);
            _p0f = svmax_f32_x(_pg32, _p0f, _min);
            _p1f = svmax_f32_x(_pg32, _p1f, _min);
            _p0f = svmin_f32_x(_pg32, _p0f, _max);
            _p1f = svmin_f32_x(_pg32, _p1f, _max);
            _p0 = svlsr_n_u32_x(_pg32, svadd_n_u32_x(_pg32, svreinterpret_u32_f32(_p0f), 0x8000), 16);
            _p1 = svlsr_n_u32_x(_pg32, svadd_n_u32_x(_pg32, svreinterpret_u32_f32(_p1f), 0x8000), 16);
            _p = svuzp1_u16(svreinterpret_u16_u32(_p0), svreinterpret_u16_u32(_p1));
            svst1_u16(_pg16, ptr, _p);
            ptr += packn;
        }
        if (i < size)
        {
            const svbool_t _pg1 = svwhilelt_b16((unsigned int)i, (unsigned int)size);
            svuint16_t _p = svld1_u16(_pg1, ptr);
            svuint32_t _p0 = svlsl_n_u32_x(_pg32, svunpklo_u32(_p), 16);
            svuint32_t _p1 = svlsl_n_u32_x(_pg32, svunpkhi_u32(_p), 16);
            svfloat32_t _p0f = svreinterpret_f32_u32(_p0);
            svfloat32_t _p1f = svreinterpret_f32_u32(_p1);
            _p0f = svmax_f32_x(_pg32, _p0f, _min);
            _p1f = svmax_f32_x(_pg32, _p1f, _min);
            _p0f = svmin_f32_x(_pg32, _p0f, _max);
            _p1f = svmin_f32_x(_pg32, _p1f, _max);
            _p0 = svlsr_n_u32_x(_pg32, svadd_n_u32_x(_pg32, svreinterpret_u32_f32(_p0f), 0x8000), 16);
            _p1 = svlsr_n_u32_x(_pg32, svadd_n_u32_x(_pg32, svreinterpret_u32_f32(_p1f), 0x8000), 16);
            _p = svuzp1_u16(svreinterpret_u16_u32(_p0), svreinterpret_u16_u32(_p1));
            svst1_u16(_pg1, ptr, _p);
        }
#else // __ARM_FEATURE_SVE
#if __ARM_NEON
        float32x4_t _min = vdupq_n_f32(min);
        float32x4_t _max = vdupq_n_f32(max);
        for (; i + 15 < size; i += 16)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "prfm   pldl1keep, [%0, #256]   \n"
                "ld1    {v0.4h, v1.4h, v2.4h, v3.4h}, [%0] \n"
                "shll   v0.4s, v0.4h, #16       \n"
                "shll   v1.4s, v1.4h, #16       \n"
                "shll   v2.4s, v2.4h, #16       \n"
                "shll   v3.4s, v3.4h, #16       \n"
                "fmax   v0.4s, v0.4s, %2.4s     \n"
                "fmax   v1.4s, v1.4s, %2.4s     \n"
                "fmax   v2.4s, v2.4s, %2.4s     \n"
                "fmax   v3.4s, v3.4s, %2.4s     \n"
                "fmin   v0.4s, v0.4s, %3.4s     \n"
                "fmin   v1.4s, v1.4s, %3.4s     \n"
                "fmin   v2.4s, v2.4s, %3.4s     \n"
                "fmin   v3.4s, v3.4s, %3.4s     \n"
                "rshrn  v0.4h, v0.4s, #16       \n"
                "rshrn  v1.4h, v1.4s, #16       \n"
                "rshrn  v2.4h, v2.4s, #16       \n"
                "rshrn  v3.4h, v3.4s, #16       \n"
                "st1    {v0.4h, v1.4h, v2.4h, v3.4h}, [%0], #32 \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_min), // %2
                "w"(_max)  // %3
                : "memory", "v0", "v1", "v2", "v3");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #256]      \n"
                "vld1.u16   {d4-d7}, [%0]   \n"
                "vshll.u16  q0, d4, #16     \n"
                "vshll.u16  q1, d5, #16     \n"
                "vshll.u16  q2, d6, #16     \n"
                "vshll.u16  q3, d7, #16     \n"
                "vmax.f32   q0, q0, %q2     \n"
                "vmax.f32   q1, q1, %q2     \n"
                "vmax.f32   q2, q2, %q2     \n"
                "vmax.f32   q3, q3, %q2     \n"
                "vmin.f32   q0, q0, %q3     \n"
                "vmin.f32   q1, q1, %q3     \n"
                "vmin.f32   q2, q2, %q3     \n"
                "vmin.f32   q3, q3, %q3     \n"
                "vrshrn.u32 d0, q0, #16     \n"
                "vrshrn.u32 d1, q1, #16     \n"
                "vrshrn.u32 d2, q2, #16     \n"
                "vrshrn.u32 d3, q3, #16     \n"
                "vst1.u16   {d0-d3}, [%0]!  \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_min), // %2
                "w"(_max)  // %3
                : "memory", "q0", "q1", "q2", "q3");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            uint16x8_t _p = vld1q_u16(ptr);
            uint16x8_t _q = vld1q_u16(ptr + 8);
            float32x4_t _p0 = bfloat2float(vget_low_u16(_p));
            float32x4_t _p1 = bfloat2float(vget_high_u16(_p));
            float32x4_t _p2 = bfloat2float(vget_low_u16(_q));
            float32x4_t _p3 = bfloat2float(vget_high_u16(_q));
            _p0 = vmaxq_f32(_p0, _min);
            _p1 = vmaxq_f32(_p1, _min);
            _p2 = vmaxq_f32(_p2, _min);
            _p3 = vmaxq_f32(_p3, _min);
            _p0 = vminq_f32(_p0, _max);
            _p1 = vminq_f32(_p1, _max);
            _p2 = vminq_f32(_p2, _max);
            _p3 = vminq_f32(_p3, _max);
            _p = vcombine_u16(float2bfloat(_p0), float2bfloat(_p1));
            _q = vcombine_u16(float2bfloat(_p2), float2bfloat(_p3));
            vst1q_u16(ptr, _p);
            vst1q_u16(ptr + 8, _q);
            ptr += 16;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 7 < size; i += 8)
        {
            uint16x8_t _p = vld1q_u16(ptr);
            float32x4_t _p0 = bfloat2float(vget_low_u16(_p));
            float32x4_t _p1 = bfloat2float(vget_high_u16(_p));
            _p0 = vmaxq_f32(_p0, _min);
            _p1 = vmaxq_f32(_p1, _min);
            _p0 = vminq_f32(_p0, _max);
            _p1 = vminq_f32(_p1, _max);
            _p = vcombine_u16(float2bfloat(_p0), float2bfloat(_p1));
            vst1q_u16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = bfloat2float(vld1_u16(ptr));
            _p = vmaxq_f32(_p, _min);
            _p = vminq_f32(_p, _max);
            vst1_u16(ptr, float2bfloat(_p));
            ptr += 4;
        }
#endif // __ARM_NEON
        for (; i < size; i++)
        {
            float v = bfloat16_to_float32(*ptr);
            if (v < min)
                v = min;

            if (v > max)
                v = max;

            *ptr = float32_to_bfloat16(v);
            ptr++;
        }
#endif // __ARM_FEATURE_SVE
    }

    return 0;
#endif // (__ARM_FEATURE_MVE & 2)
}
#endif // NCNN_BF16

} // namespace ncnn
