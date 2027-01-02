// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "absval_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

#if __ARM_FEATURE_MVE
#include <arm_mve.h>
#endif // __ARM_FEATURE_MVE

namespace ncnn {

AbsVal_arm::AbsVal_arm()
{
#if __ARM_NEON
    support_packing = true;
#endif // __ARM_NEON

#if __ARM_NEON || __ARM_FEATURE_MVE
    support_fp16_storage = true;
#endif // __ARM_NEON || __ARM_FEATURE_MVE
#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

int AbsVal_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
    int elembits = bottom_top_blob.elembits();

    if (elembits == 16)
        return forward_inplace_bf16s_fp16s(bottom_top_blob, opt);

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
#if __ARM_NEON
        for (; i + 15 < size; i += 16)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "prfm   pldl1keep, [%0, #512]   \n"
                "ld1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0] \n"
                "fabs   v0.4s, v0.4s            \n"
                "fabs   v1.4s, v1.4s            \n"
                "fabs   v2.4s, v2.4s            \n"
                "fabs   v3.4s, v3.4s            \n"
                "st1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0], #64 \n"
                : "=r"(ptr) // %0
                : "0"(ptr)
                : "memory", "v0", "v1", "v2", "v3");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #512]      \n"
                "vldm       %0, {d0-d7}     \n"
                "vabs.f32   q0, q0          \n"
                "vabs.f32   q1, q1          \n"
                "vabs.f32   q2, q2          \n"
                "vabs.f32   q3, q3          \n"
                "vstm       %0!, {d0-d7}    \n"
                : "=r"(ptr) // %0
                : "0"(ptr)
                : "memory", "q0", "q1", "q2", "q3");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            float32x4_t _p0 = vld1q_f32(ptr);
            float32x4_t _p1 = vld1q_f32(ptr + 4);
            float32x4_t _p2 = vld1q_f32(ptr + 8);
            float32x4_t _p3 = vld1q_f32(ptr + 12);
            _p0 = vabsq_f32(_p0);
            _p1 = vabsq_f32(_p1);
            _p2 = vabsq_f32(_p2);
            _p3 = vabsq_f32(_p3);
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
            _p0 = vabsq_f32(_p0);
            _p1 = vabsq_f32(_p1);
            vst1q_f32(ptr, _p0);
            vst1q_f32(ptr + 4, _p1);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vld1q_f32(ptr);
            _p = vabsq_f32(_p);
            vst1q_f32(ptr, _p);
            ptr += 4;
        }
#endif // __ARM_NEON
#if __ARM_FEATURE_MVE
        uint32x4_t _abs_mask = vdupq_n_u32(0x7fffffff);
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            uint32x4_t _p = vld1q_u32((const uint32_t*)ptr);
            _p = vandq_u32(_p, _abs_mask);
            vst1q_p_u32((uint32_t*)ptr, _p, _mask);
            ptr += 4;
        }
#else
        for (; i < size; i++)
        {
            *ptr = *ptr > 0 ? *ptr : -*ptr;

            ptr++;
        }
#endif // __ARM_FEATURE_MVE
    }

    return 0;
}

int AbsVal_arm::forward_inplace_bf16s_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int elempack = bottom_top_blob.elempack;
    int size = w * h * d * elempack;

    // fp16 and bf16 share the sign bit
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        unsigned short* ptr = bottom_top_blob.channel(q);

        int i = 0;
#if __ARM_NEON || __ARM_FEATURE_MVE
        uint16x8_t _abs_mask = vdupq_n_u16(0x7fff);
#endif // __ARM_NEON || __ARM_FEATURE_MVE
#if __ARM_NEON
        for (; i + 7 < size; i += 8)
        {
            uint16x8_t _p = vld1q_u16(ptr);
            _p = vandq_u16(_p, _abs_mask);
            vst1q_u16(ptr, _p);
            ptr += 8;
        }
#endif // __ARM_NEON
#if __ARM_FEATURE_MVE
        for (; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            uint16x8_t _p = vld1q_z_u16(ptr, _mask);
            _p = vandq_u16(_p, _abs_mask);
            vst1q_p_u16(ptr, _p, _mask);
            ptr += 8;
        }
#else
        for (; i < size; i++)
        {
            *ptr &= 0x7fff;
            ptr++;
        }
#endif // __ARM_FEATURE_MVE
    }

    return 0;
}

} // namespace ncnn
