// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_VFPV4 && __ARM_NEON && !(__ARM_FP & 2)
void cast_fp32_to_fp16_vfpv4(const Mat& bottom_blob, Mat& top_blob, const Option& opt);
void cast_fp16_to_fp32_vfpv4(const Mat& bottom_blob, Mat& top_blob, const Option& opt);
#endif

static void cast_fp32_to_fp16(const Mat& bottom_blob, Mat& top_blob, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_VFPV4 && __ARM_NEON && !(__ARM_FP & 2)
    if (ncnn::cpu_support_arm_vfpv4())
    {
        cast_fp32_to_fp16_vfpv4(bottom_blob, top_blob, opt);
        return;
    }
#endif

    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;
    const int batch = bottom_blob.n;

    const int size = w * h * d * elempack;

    const int total_bc = batch * channels;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int bc = 0; bc < total_bc; bc++)
    {
        int b = bc / channels;
        int q = bc % channels;
        const float* ptr = bottom_blob.batch(b).channel(q);
        unsigned short* outptr = top_blob.batch(b).channel(q);

        int i = 0;
#if __ARM_FEATURE_SVE
        const int packn_h = svcnth();
        const int packn_w = svcntw();
        const svbool_t _pg32 = svptrue_b32();
        const svbool_t _pg16 = svptrue_b16();
        for (; i + packn_h <= size; i += packn_h)
        {
            svfloat32_t _p0 = svld1_f32(_pg32, ptr + i);
            svfloat32_t _p1 = svld1_f32(_pg32, ptr + i + packn_w);
            svfloat16_t _p0_fp16 = svcvt_f16_f32_x(_pg32, _p0);
            svfloat16_t _p1_fp16 = svcvt_f16_f32_x(_pg32, _p1);
            svst1_f16(_pg16, (__fp16*)outptr + i, svuzp1_f16(_p0_fp16, _p1_fp16));
        }
        for (; i < size; i += packn_w)
        {
            const svbool_t _pg = svwhilelt_b32((unsigned int)i, (unsigned int)size);
            svfloat32_t _p = svld1_f32(_pg, ptr + i);
            svfloat16_t _p_fp16 = svcvt_f16_f32_x(_pg, _p);
            svst1h_u32(_pg, outptr + i, svreinterpret_u32_f16(_p_fp16));
        }
#elif (__ARM_FEATURE_MVE & 2)
        float16x8_t _h = vdupq_n_f16(0.f);
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = vld1q_z_f32(ptr + i, _mask);
            _h = vcvtbq_f16_f32(_h, _p);
            vstrhq_p_u32(outptr + i, vreinterpretq_u32_f16(_h), _mask);
        }
#elif __ARM_NEON && (__ARM_FP & 2)
        for (; i + 15 < size; i += 16)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "prfm   pldl1keep, [%0, #512]       \n"
                "ld1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%0], #64 \n"
                "fcvtn  v0.4h, v0.4s                \n"
                "fcvtn  v1.4h, v1.4s                \n"
                "fcvtn  v2.4h, v2.4s                \n"
                "fcvtn  v3.4h, v3.4s                \n"
                "st1    {v0.4h, v1.4h, v2.4h, v3.4h}, [%1], #32 \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "v0", "v1", "v2", "v3");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #512]      \n"
                "vldm       %0!, {d0-d7}    \n"
                "vcvt.f16.f32 d0, q0        \n"
                "vcvt.f16.f32 d1, q1        \n"
                "vcvt.f16.f32 d2, q2        \n"
                "vcvt.f16.f32 d3, q3        \n"
                "vst1.u16   {d0-d3}, [%1]!  \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "q0", "q1", "q2", "q3");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            float32x4_t _p0_fp32 = vld1q_f32(ptr);
            float32x4_t _p1_fp32 = vld1q_f32(ptr + 4);
            float32x4_t _p2_fp32 = vld1q_f32(ptr + 8);
            float32x4_t _p3_fp32 = vld1q_f32(ptr + 12);
            uint16x4_t _p0_fp16 = (uint16x4_t)vcvt_f16_f32(_p0_fp32);
            uint16x4_t _p1_fp16 = (uint16x4_t)vcvt_f16_f32(_p1_fp32);
            uint16x4_t _p2_fp16 = (uint16x4_t)vcvt_f16_f32(_p2_fp32);
            uint16x4_t _p3_fp16 = (uint16x4_t)vcvt_f16_f32(_p3_fp32);
            uint16x8_t _p_fp16 = vcombine_u16(_p0_fp16, _p1_fp16);
            uint16x8_t _q_fp16 = vcombine_u16(_p2_fp16, _p3_fp16);
            vst1q_u16(outptr, _p_fp16);
            vst1q_u16(outptr + 8, _q_fp16);
            ptr += 16;
            outptr += 16;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 7 < size; i += 8)
        {
#if NCNN_GNU_INLINE_ASM
            // This is originally implemented with neon fp16 intrinsics.
            // In the new version of gcc, __ARM_FP16_FORMAT_IEEE or __ARM_FP16_FORMAT_ALTERNATIVE needs to be defined to use the float16x4_t type.
            // That leads to compiler error when compiled with -mfpu=neon-vfpv4 but without -mfp16-format=ieee flag.
            // We could add more macro conditions to differentiate between old and new versions, but that's pretty ugly!
            // Just use all inline assembly here ~
            //          --- nihui
#if __aarch64__
            asm volatile(
                "ld1    {v0.4s, v1.4s}, [%0], #32   \n"
                "fcvtn  v0.4h, v0.4s                \n"
                "fcvtn  v1.4h, v1.4s                \n"
                "st1    {v0.4h, v1.4h}, [%1], #16   \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "v0", "v1");
#else  // __aarch64__
            asm volatile(
                "vld1.f32   {d0-d3}, [%0]!  \n"
                "vcvt.f16.f32 d0, q0        \n"
                "vcvt.f16.f32 d1, q1        \n"
                "vst1.u16   {d0-d1}, [%1]!  \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "q0", "q1");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            float32x4_t _p0_fp32 = vld1q_f32(ptr);
            float32x4_t _p1_fp32 = vld1q_f32(ptr + 4);
            uint16x4_t _p0_fp16 = (uint16x4_t)vcvt_f16_f32(_p0_fp32);
            uint16x4_t _p1_fp16 = (uint16x4_t)vcvt_f16_f32(_p1_fp32);
            uint16x8_t _p_fp16 = vcombine_u16(_p0_fp16, _p1_fp16);
            vst1q_u16(outptr, _p_fp16);
            ptr += 8;
            outptr += 8;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 3 < size; i += 4)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "ld1    {v0.4s}, [%0], #16  \n"
                "fcvtn  v0.4h, v0.4s        \n"
                "st1    {v0.4h}, [%1], #8   \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "v0");
#else  // __aarch64__
            asm volatile(
                "vld1.f32   {d0-d1}, [%0]!  \n"
                "vcvt.f16.f32 d0, q0        \n"
                "vst1.u16   {d0}, [%1]!     \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "q0");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            float32x4_t _p_fp32 = vld1q_f32(ptr);
            uint16x4_t _p_fp16 = (uint16x4_t)vcvt_f16_f32(_p_fp32);
            vst1_u16(outptr, _p_fp16);
            ptr += 4;
            outptr += 4;
#endif // NCNN_GNU_INLINE_ASM
        }
#endif // __ARM_FEATURE_SVE
        for (; i < size; i++)
        {
            *outptr++ = float32_to_float16(*ptr++);
        }
    }
}

static void cast_fp16_to_fp32(const Mat& bottom_blob, Mat& top_blob, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_VFPV4 && __ARM_NEON && !(__ARM_FP & 2)
    if (ncnn::cpu_support_arm_vfpv4())
    {
        cast_fp16_to_fp32_vfpv4(bottom_blob, top_blob, opt);
        return;
    }
#endif

    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;
    const int batch = bottom_blob.n;

    const int size = w * h * d * elempack;

    const int total_bc = batch * channels;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int bc = 0; bc < total_bc; bc++)
    {
        int b = bc / channels;
        int q = bc % channels;
        const unsigned short* ptr = bottom_blob.batch(b).channel(q);
        float* outptr = top_blob.batch(b).channel(q);

        int i = 0;
#if __ARM_FEATURE_SVE
        const int packn_h = svcnth();
        const int packn_w = svcntw();
        const svbool_t _pg32 = svptrue_b32();
        const svbool_t _pg16 = svptrue_b16();
        const svfloat16_t _zero = svdup_n_f16(0.f);
        for (; i + packn_h <= size; i += packn_h)
        {
            svfloat16_t _p_fp16 = svld1_f16(_pg16, (const __fp16*)ptr + i);
            svfloat32_t _p0 = svcvt_f32_f16_x(_pg32, svzip1_f16(_p_fp16, _zero));
            svfloat32_t _p1 = svcvt_f32_f16_x(_pg32, svzip2_f16(_p_fp16, _zero));
            svst1_f32(_pg32, outptr + i, _p0);
            svst1_f32(_pg32, outptr + i + packn_w, _p1);
        }
        for (; i < size; i += packn_w)
        {
            const svbool_t _pg = svwhilelt_b32((unsigned int)i, (unsigned int)size);
            svfloat16_t _p_fp16 = svreinterpret_f16_u32(svld1uh_u32(_pg, ptr + i));
            svfloat32_t _p = svcvt_f32_f16_x(_pg, _p_fp16);
            svst1_f32(_pg, outptr + i, _p);
        }
#elif (__ARM_FEATURE_MVE & 2)
        for (; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            uint32x4_t _p = vldrhq_z_u32(ptr + i, _mask);
            float32x4_t _f = vcvtbq_f32_f16(vreinterpretq_f16_u32(_p));
            vst1q_p_f32(outptr + i, _f, _mask);
        }
#elif __ARM_NEON && (__ARM_FP & 2)
        for (; i + 15 < size; i += 16)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "prfm   pldl1keep, [%0, #256]       \n"
                "ld1    {v0.4h, v1.4h, v2.4h, v3.4h}, [%0], #32 \n"
                "fcvtl  v0.4s, v0.4h                \n"
                "fcvtl  v1.4s, v1.4h                \n"
                "fcvtl  v2.4s, v2.4h                \n"
                "fcvtl  v3.4s, v3.4h                \n"
                "st1    {v0.4s, v1.4s, v2.4s, v3.4s}, [%1], #64 \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "v0", "v1", "v2", "v3");
#else  // __aarch64__
            asm volatile(
                "pld        [%0, #256]      \n"
                "vld1.u16   {d4-d7}, [%0]!  \n"
                "vcvt.f32.f16 q0, d4        \n"
                "vcvt.f32.f16 q1, d5        \n"
                "vcvt.f32.f16 q2, d6        \n"
                "vcvt.f32.f16 q3, d7        \n"
                "vstm       %1!, {d0-d7}    \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "q0", "q1", "q2", "q3");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            uint16x8_t _p_fp16 = vld1q_u16(ptr);
            uint16x8_t _q_fp16 = vld1q_u16(ptr + 8);
            float32x4_t _p0_fp32 = vcvt_f32_f16((float16x4_t)vget_low_u16(_p_fp16));
            float32x4_t _p1_fp32 = vcvt_f32_f16((float16x4_t)vget_high_u16(_p_fp16));
            float32x4_t _p2_fp32 = vcvt_f32_f16((float16x4_t)vget_low_u16(_q_fp16));
            float32x4_t _p3_fp32 = vcvt_f32_f16((float16x4_t)vget_high_u16(_q_fp16));
            vst1q_f32(outptr, _p0_fp32);
            vst1q_f32(outptr + 4, _p1_fp32);
            vst1q_f32(outptr + 8, _p2_fp32);
            vst1q_f32(outptr + 12, _p3_fp32);
            ptr += 16;
            outptr += 16;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 7 < size; i += 8)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "ld1    {v0.4h, v1.4h}, [%0], #16   \n"
                "fcvtl  v0.4s, v0.4h                \n"
                "fcvtl  v1.4s, v1.4h                \n"
                "st1    {v0.4s, v1.4s}, [%1], #32   \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "v0", "v1");
#else  // __aarch64__
            asm volatile(
                "vld1.u16   {d4-d5}, [%0]!  \n"
                "vcvt.f32.f16 q0, d4        \n"
                "vcvt.f32.f16 q1, d5        \n"
                "vst1.f32   {d0-d3}, [%1]!  \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "q0", "q1", "q2");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            uint16x8_t _p_fp16 = vld1q_u16(ptr);
            float32x4_t _p0_fp32 = vcvt_f32_f16((float16x4_t)vget_low_u16(_p_fp16));
            float32x4_t _p1_fp32 = vcvt_f32_f16((float16x4_t)vget_high_u16(_p_fp16));
            vst1q_f32(outptr, _p0_fp32);
            vst1q_f32(outptr + 4, _p1_fp32);
            ptr += 8;
            outptr += 8;
#endif // NCNN_GNU_INLINE_ASM
        }
        for (; i + 3 < size; i += 4)
        {
#if NCNN_GNU_INLINE_ASM
#if __aarch64__
            asm volatile(
                "ld1    {v0.4h}, [%0], #8   \n"
                "fcvtl  v0.4s, v0.4h        \n"
                "st1    {v0.4s}, [%1], #16  \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "v0");
#else  // __aarch64__
            asm volatile(
                "vld1.u16   {d2}, [%0]!     \n"
                "vcvt.f32.f16 q0, d2        \n"
                "vst1.f32   {d0-d1}, [%1]!  \n"
                : "=r"(ptr),   // %0
                "=r"(outptr) // %1
                : "0"(ptr),
                "1"(outptr)
                : "memory", "q0", "q1");
#endif // __aarch64__
#else  // NCNN_GNU_INLINE_ASM
            uint16x4_t _p_fp16 = vld1_u16(ptr);
            float32x4_t _p_fp32 = vcvt_f32_f16((float16x4_t)_p_fp16);
            vst1q_f32(outptr, _p_fp32);
            ptr += 4;
            outptr += 4;
#endif // NCNN_GNU_INLINE_ASM
        }
#endif // __ARM_FEATURE_SVE
        for (; i < size; i++)
        {
            *outptr++ = float16_to_float32(*ptr++);
        }
    }
}
