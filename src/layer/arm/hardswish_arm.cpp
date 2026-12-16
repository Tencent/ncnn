// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "hardswish_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

#if __ARM_FEATURE_MVE
#include <arm_mve.h>
#endif // __ARM_FEATURE_MVE

#include "arm_usability.h"
#include "cpu.h"

#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#include "neon_mathfun_fp16s.h"
#endif

namespace ncnn {

#if NCNN_ARM82
#include "hardswish_fp16s.h"
#endif

HardSwish_arm::HardSwish_arm()
{
#if __ARM_NEON
    support_packing = true;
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
static int hardswish_16s(Mat& bottom_top_blob, float alpha, float beta, const Option& opt)
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        if (!bf16 && opt.use_fp16_arithmetic)
        {
            __fp16* ptr = bottom_top_blob.channel(q);
            float16x8_t _zero = vdupq_n_f16(0.f);
            float16x8_t _one = vdupq_n_f16(1.f);
            const __fp16 a = alpha;
            float16x8_t _beta = vdupq_n_f16(beta);
            for (int i = 0; i < size; i += 8)
            {
                mve_pred16_t _mask = vctp16q(size - i);
                float16x8_t _p = vld1q_f16(ptr + i);
                float16x8_t _ans = vfmaq_n_f16(_beta, _p, a);
                _ans = vmaxnmq_f16(_ans, _zero);
                _ans = vminnmq_f16(_ans, _one);
                _p = vmulq_f16(_p, _ans);
                vst1q_p_f16(ptr + i, _p, _mask);
            }
        }
        else
        {
            unsigned short* ptr = bottom_top_blob.channel(q);
            float32x4_t _zero = vdupq_n_f32(0.f);
            float32x4_t _one = vdupq_n_f32(1.f);
            const float a = alpha;
            float32x4_t _beta = vdupq_n_f32(beta);
            for (int i = 0; i < size; i += 4)
            {
                mve_pred16_t _mask = vctp32q(size - i);
                float32x4_t _p = load_16s<bf16>(ptr + i);
                float32x4_t _ans = vfmaq_n_f32(_beta, _p, a);
                _ans = vmaxnmq_f32(_ans, _zero);
                _ans = vminnmq_f32(_ans, _one);
                _p = vmulq_f32(_p, _ans);
                store_16s<bf16>(ptr + i, _p, _mask);
            }
        }
    }

    return 0;
}
#endif // (__ARM_FEATURE_MVE & 2)

int HardSwish_arm::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
    int elembits = bottom_top_blob.elembits();

#if (__ARM_FEATURE_MVE & 2)
    if (opt.use_fp16_storage && elembits == 16)
        return hardswish_16s<false>(bottom_top_blob, alpha, beta, opt);
#elif NCNN_ARM82
    if (support_fp16_storage && opt.use_fp16_storage && elembits == 16)
    {
        if (opt.use_fp16_arithmetic)
            return forward_inplace_fp16sa(bottom_top_blob, opt);
        else
            return forward_inplace_fp16s(bottom_top_blob, opt);
    }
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
#if __ARM_NEON
        float32x4_t _zero = vdupq_n_f32(0.f);
        float32x4_t _one = vdupq_n_f32(1.f);
        float32x4_t _alpha = vdupq_n_f32(alpha);
        float32x4_t _beta = vdupq_n_f32(beta);
        for (; i + 15 < size; i += 16)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "prfm   pldl1keep, [%0, #512]   \n"
                "ld1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0] \n"
                "mov    v4.16b, %5.16b          \n"
                "mov    v5.16b, %5.16b          \n"
                "mov    v6.16b, %5.16b          \n"
                "mov    v7.16b, %5.16b          \n"
                "fmla   v4.4s, v0.4s, %4.4s     \n"
                "fmla   v5.4s, v1.4s, %4.4s     \n"
                "fmla   v6.4s, v2.4s, %4.4s     \n"
                "fmla   v7.4s, v3.4s, %4.4s     \n"
                "fmax   v4.4s, v4.4s, %2.4s     \n"
                "fmax   v5.4s, v5.4s, %2.4s     \n"
                "fmax   v6.4s, v6.4s, %2.4s     \n"
                "fmax   v7.4s, v7.4s, %2.4s     \n"
                "fmin   v4.4s, v4.4s, %3.4s     \n"
                "fmin   v5.4s, v5.4s, %3.4s     \n"
                "fmin   v6.4s, v6.4s, %3.4s     \n"
                "fmin   v7.4s, v7.4s, %3.4s     \n"
                "fmul   v0.4s, v4.4s, v0.4s     \n"
                "fmul   v1.4s, v5.4s, v1.4s     \n"
                "fmul   v2.4s, v6.4s, v2.4s     \n"
                "fmul   v3.4s, v7.4s, v3.4s     \n"
                "st1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0], #64 \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_zero),  // %2
                "w"(_one),   // %3
                "w"(_alpha), // %4
                "w"(_beta)   // %5
                : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #512]      \n"
                "vldm       %0, {d0-d7}     \n"
                "vmov       q4, %q5         \n"
                "vmov       q5, %q5         \n"
                "vmov       q6, %q5         \n"
                "vmov       q7, %q5         \n"
                "vmla.f32   q4, q0, %q4     \n"
                "vmla.f32   q5, q1, %q4     \n"
                "vmla.f32   q6, q2, %q4     \n"
                "vmla.f32   q7, q3, %q4     \n"
                "vmax.f32   q4, q4, %q2     \n"
                "vmax.f32   q5, q5, %q2     \n"
                "vmax.f32   q6, q6, %q2     \n"
                "vmax.f32   q7, q7, %q2     \n"
                "vmin.f32   q4, q4, %q3     \n"
                "vmin.f32   q5, q5, %q3     \n"
                "vmin.f32   q6, q6, %q3     \n"
                "vmin.f32   q7, q7, %q3     \n"
                "vmul.f32   q0, q4, q0      \n"
                "vmul.f32   q1, q5, q1      \n"
                "vmul.f32   q2, q6, q2      \n"
                "vmul.f32   q3, q7, q3      \n"
                "vstm       %0!, {d0-d7}    \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_zero),  // %2
                "w"(_one),   // %3
                "w"(_alpha), // %4
                "w"(_beta)   // %5
                : "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            float32x4_t _p0 = vld1q_f32(ptr);
            float32x4_t _p1 = vld1q_f32(ptr + 4);
            float32x4_t _p2 = vld1q_f32(ptr + 8);
            float32x4_t _p3 = vld1q_f32(ptr + 12);
            float32x4_t _ans0 = vmlaq_f32(_beta, _p0, _alpha);
            float32x4_t _ans1 = vmlaq_f32(_beta, _p1, _alpha);
            float32x4_t _ans2 = vmlaq_f32(_beta, _p2, _alpha);
            float32x4_t _ans3 = vmlaq_f32(_beta, _p3, _alpha);
            _ans0 = vmaxq_f32(_ans0, _zero);
            _ans1 = vmaxq_f32(_ans1, _zero);
            _ans2 = vmaxq_f32(_ans2, _zero);
            _ans3 = vmaxq_f32(_ans3, _zero);
            _ans0 = vminq_f32(_ans0, _one);
            _ans1 = vminq_f32(_ans1, _one);
            _ans2 = vminq_f32(_ans2, _one);
            _ans3 = vminq_f32(_ans3, _one);
            _p0 = vmulq_f32(_ans0, _p0);
            _p1 = vmulq_f32(_ans1, _p1);
            _p2 = vmulq_f32(_ans2, _p2);
            _p3 = vmulq_f32(_ans3, _p3);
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
            float32x4_t _ans0 = vmlaq_f32(_beta, _p0, _alpha);
            float32x4_t _ans1 = vmlaq_f32(_beta, _p1, _alpha);
            _ans0 = vmaxq_f32(_ans0, _zero);
            _ans1 = vmaxq_f32(_ans1, _zero);
            _ans0 = vminq_f32(_ans0, _one);
            _ans1 = vminq_f32(_ans1, _one);
            _p0 = vmulq_f32(_ans0, _p0);
            _p1 = vmulq_f32(_ans1, _p1);
            vst1q_f32(ptr, _p0);
            vst1q_f32(ptr + 4, _p1);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = vld1q_f32(ptr);
            float32x4_t _ans = vmlaq_f32(_beta, _p, _alpha);
            _ans = vmaxq_f32(_ans, _zero);
            _ans = vminq_f32(_ans, _one);
            _p = vmulq_f32(_ans, _p);
            vst1q_f32(ptr, _p);
            ptr += 4;
        }
#endif // __ARM_NEON
#if (__ARM_FEATURE_MVE & 2)
        float32x4_t _zero = vdupq_n_f32(0.f);
        float32x4_t _one = vdupq_n_f32(1.f);
        const float a = alpha;
        float32x4_t _beta = vdupq_n_f32(beta);
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = vld1q_f32(ptr + i);
            float32x4_t _ans = vfmaq_n_f32(_beta, _p, a);
            _ans = vmaxnmq_f32(_ans, _zero);
            _ans = vminnmq_f32(_ans, _one);
            _p = vmulq_f32(_ans, _p);
            vst1q_p_f32(ptr + i, _p, _mask);
        }
#else
        for (; i < size; i++)
        {
            if (*ptr < lower)
                *ptr = 0.f;
            else if (*ptr > upper)
                ;
            else
                *ptr = *ptr * (*ptr * alpha + beta);

            ptr++;
        }
#endif // (__ARM_FEATURE_MVE & 2)
    }

    return 0;
}

#if NCNN_ARM82
int HardSwish_arm::forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const
{
    return hardswish_fp16s(bottom_top_blob, alpha, beta, lower, upper, opt);
}

int HardSwish_arm::forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const
{
    return hardswish_fp16sa(bottom_top_blob, alpha, beta, lower, upper, opt);
}
#endif // NCNN_ARM82

#if NCNN_BF16
int HardSwish_arm::forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const
{
#if (__ARM_FEATURE_MVE & 2)
    return hardswish_16s<true>(bottom_top_blob, alpha, beta, opt);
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
#if __ARM_NEON
        float32x4_t _zero = vdupq_n_f32(0.f);
        float32x4_t _one = vdupq_n_f32(1.f);
        float32x4_t _alpha = vdupq_n_f32(alpha);
        float32x4_t _beta = vdupq_n_f32(beta);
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
                "mov    v4.16b, %5.16b          \n"
                "mov    v5.16b, %5.16b          \n"
                "mov    v6.16b, %5.16b          \n"
                "mov    v7.16b, %5.16b          \n"
                "fmla   v4.4s, v0.4s, %4.4s     \n"
                "fmla   v5.4s, v1.4s, %4.4s     \n"
                "fmla   v6.4s, v2.4s, %4.4s     \n"
                "fmla   v7.4s, v3.4s, %4.4s     \n"
                "fmax   v4.4s, v4.4s, %2.4s     \n"
                "fmax   v5.4s, v5.4s, %2.4s     \n"
                "fmax   v6.4s, v6.4s, %2.4s     \n"
                "fmax   v7.4s, v7.4s, %2.4s     \n"
                "fmin   v4.4s, v4.4s, %3.4s     \n"
                "fmin   v5.4s, v5.4s, %3.4s     \n"
                "fmin   v6.4s, v6.4s, %3.4s     \n"
                "fmin   v7.4s, v7.4s, %3.4s     \n"
                "fmul   v0.4s, v4.4s, v0.4s     \n"
                "fmul   v1.4s, v5.4s, v1.4s     \n"
                "fmul   v2.4s, v6.4s, v2.4s     \n"
                "fmul   v3.4s, v7.4s, v3.4s     \n"
                "rshrn  v0.4h, v0.4s, #16       \n"
                "rshrn  v1.4h, v1.4s, #16       \n"
                "rshrn  v2.4h, v2.4s, #16       \n"
                "rshrn  v3.4h, v3.4s, #16       \n"
                "st1    {v0.4h, v1.4h, v2.4h, v3.4h}, [%0], #32 \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_zero),  // %2
                "w"(_one),   // %3
                "w"(_alpha), // %4
                "w"(_beta)   // %5
                : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #256]      \n"
                "vld1.u16   {d4-d7}, [%0]   \n"
                "vshll.u16  q0, d4, #16     \n"
                "vshll.u16  q1, d5, #16     \n"
                "vshll.u16  q2, d6, #16     \n"
                "vshll.u16  q3, d7, #16     \n"
                "vmov       q4, %q5         \n"
                "vmov       q5, %q5         \n"
                "vmov       q6, %q5         \n"
                "vmov       q7, %q5         \n"
                "vmla.f32   q4, q0, %q4     \n"
                "vmla.f32   q5, q1, %q4     \n"
                "vmla.f32   q6, q2, %q4     \n"
                "vmla.f32   q7, q3, %q4     \n"
                "vmax.f32   q4, q4, %q2     \n"
                "vmax.f32   q5, q5, %q2     \n"
                "vmax.f32   q6, q6, %q2     \n"
                "vmax.f32   q7, q7, %q2     \n"
                "vmin.f32   q4, q4, %q3     \n"
                "vmin.f32   q5, q5, %q3     \n"
                "vmin.f32   q6, q6, %q3     \n"
                "vmin.f32   q7, q7, %q3     \n"
                "vmul.f32   q0, q4, q0      \n"
                "vmul.f32   q1, q5, q1      \n"
                "vmul.f32   q2, q6, q2      \n"
                "vmul.f32   q3, q7, q3      \n"
                "vrshrn.u32 d0, q0, #16     \n"
                "vrshrn.u32 d1, q1, #16     \n"
                "vrshrn.u32 d2, q2, #16     \n"
                "vrshrn.u32 d3, q3, #16     \n"
                "vst1.u16   {d0-d3}, [%0]!  \n"
                : "=r"(ptr) // %0
                : "0"(ptr),
                "w"(_zero),  // %2
                "w"(_one),   // %3
                "w"(_alpha), // %4
                "w"(_beta)   // %5
                : "memory", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            uint16x8_t _p = vld1q_u16(ptr);
            uint16x8_t _q = vld1q_u16(ptr + 8);
            float32x4_t _p0 = bfloat2float(vget_low_u16(_p));
            float32x4_t _p1 = bfloat2float(vget_high_u16(_p));
            float32x4_t _p2 = bfloat2float(vget_low_u16(_q));
            float32x4_t _p3 = bfloat2float(vget_high_u16(_q));
            float32x4_t _ans0 = vmlaq_f32(_beta, _p0, _alpha);
            float32x4_t _ans1 = vmlaq_f32(_beta, _p1, _alpha);
            float32x4_t _ans2 = vmlaq_f32(_beta, _p2, _alpha);
            float32x4_t _ans3 = vmlaq_f32(_beta, _p3, _alpha);
            _ans0 = vmaxq_f32(_ans0, _zero);
            _ans1 = vmaxq_f32(_ans1, _zero);
            _ans2 = vmaxq_f32(_ans2, _zero);
            _ans3 = vmaxq_f32(_ans3, _zero);
            _ans0 = vminq_f32(_ans0, _one);
            _ans1 = vminq_f32(_ans1, _one);
            _ans2 = vminq_f32(_ans2, _one);
            _ans3 = vminq_f32(_ans3, _one);
            _p0 = vmulq_f32(_ans0, _p0);
            _p1 = vmulq_f32(_ans1, _p1);
            _p2 = vmulq_f32(_ans2, _p2);
            _p3 = vmulq_f32(_ans3, _p3);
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
            float32x4_t _ans0 = vmlaq_f32(_beta, _p0, _alpha);
            float32x4_t _ans1 = vmlaq_f32(_beta, _p1, _alpha);
            _ans0 = vmaxq_f32(_ans0, _zero);
            _ans1 = vmaxq_f32(_ans1, _zero);
            _ans0 = vminq_f32(_ans0, _one);
            _ans1 = vminq_f32(_ans1, _one);
            _p0 = vmulq_f32(_ans0, _p0);
            _p1 = vmulq_f32(_ans1, _p1);
            _p = vcombine_u16(float2bfloat(_p0), float2bfloat(_p1));
            vst1q_u16(ptr, _p);
            ptr += 8;
        }
        for (; i + 3 < size; i += 4)
        {
            float32x4_t _p = bfloat2float(vld1_u16(ptr));
            float32x4_t _ans = vmlaq_f32(_beta, _p, _alpha);
            _ans = vmaxq_f32(_ans, _zero);
            _ans = vminq_f32(_ans, _one);
            _p = vmulq_f32(_ans, _p);
            vst1_u16(ptr, float2bfloat(_p));
            ptr += 4;
        }
#endif // __ARM_NEON
        for (; i < size; i++)
        {
            float v = bfloat16_to_float32(*ptr);
            if (v < lower)
                v = 0.f;
            else if (v > upper)
                ;
            else
                v = v * (v * alpha + beta);
            *ptr = float32_to_bfloat16(v);

            ptr++;
        }
    }

    return 0;
#endif // (__ARM_FEATURE_MVE & 2)
}
#endif // NCNN_BF16

} // namespace ncnn
