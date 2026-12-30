// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef RVV_MATHFUN_FP16S_H
#define RVV_MATHFUN_FP16S_H

#include <riscv_vector.h>

#define c_inv_mant_mask_f16 -31745 // ~0x7c00u
#define c_cephes_SQRTHF     0.707106781186547524
#define c_cephes_log_p0     7.0376836292E-2
#define c_cephes_log_p1     -1.1514610310E-1
#define c_cephes_log_p2     1.1676998740E-1
#define c_cephes_log_p3     -1.2420140846E-1
#define c_cephes_log_p4     +1.4249322787E-1
#define c_cephes_log_p5     -1.6668057665E-1
#define c_cephes_log_p6     +2.0000714765E-1
#define c_cephes_log_p7     -2.4999993993E-1
#define c_cephes_log_p8     +3.3333331174E-1
#define c_cephes_log_q1     -2.12194440e-4
#define c_cephes_log_q2     0.693359375

#define _RVV_FLOAT16_LOG_OP(LMUL, MLEN)                                                                                           \
    static inline vfloat16m##LMUL##_t log_ps(vfloat16m##LMUL##_t x, size_t vl)                                                    \
    {                                                                                                                             \
        x = __riscv_vfmax_vf_f16m##LMUL(x, (__fp16)0.f, vl); /* force flush to zero on denormal values */                         \
        vbool##MLEN##_t invalid_mask = __riscv_vmfle_vf_f16m##LMUL##_b##MLEN(x, (__fp16)0.f, vl);                                 \
                                                                                                                                  \
        vint16m##LMUL##_t ux = __riscv_vreinterpret_v_f16m##LMUL##_i16m##LMUL(x);                                                 \
                                                                                                                                  \
        vint16m##LMUL##_t emm0 = __riscv_vsra_vx_i16m##LMUL(ux, 10, vl);                                                          \
                                                                                                                                  \
        /* keep only the fractional part */                                                                                       \
        ux = __riscv_vand_vx_i16m##LMUL(ux, c_inv_mant_mask_f16, vl);                                                             \
        ux = __riscv_vor_vx_i16m##LMUL(ux, 14336 /* reinterpret_cast<short>((__fp16)0.5) */, vl);                                 \
        x = __riscv_vreinterpret_v_i16m##LMUL##_f16m##LMUL(ux);                                                                   \
                                                                                                                                  \
        emm0 = __riscv_vsub_vx_i16m##LMUL(emm0, 0xf, vl);                                                                         \
        vfloat16m##LMUL##_t e = __riscv_vfcvt_f_x_v_f16m##LMUL(emm0, vl);                                                         \
                                                                                                                                  \
        e = __riscv_vfadd_vf_f16m##LMUL(e, (__fp16)1.f, vl);                                                                      \
                                                                                                                                  \
        /* part2:                      */                                                                                         \
        /*     if( x < SQRTHF ) {      */                                                                                         \
        /*       e -= 1;               */                                                                                         \
        /*       x = x + x - 1.0;      */                                                                                         \
        /*     } else { x = x - 1.0; } */                                                                                         \
        vbool##MLEN##_t mask = __riscv_vmflt_vf_f16m##LMUL##_b##MLEN(x, (__fp16)c_cephes_SQRTHF, vl);                             \
        x = __riscv_vfadd_vv_f16m##LMUL##_mu(mask, x, x, x, vl);                                                                  \
        x = __riscv_vfsub_vf_f16m##LMUL(x, (__fp16)1.f, vl);                                                                      \
        e = __riscv_vfsub_vf_f16m##LMUL##_mu(mask, e, e, (__fp16)1.f, vl);                                                        \
                                                                                                                                  \
        vfloat16m##LMUL##_t z = __riscv_vfmul_vv_f16m##LMUL(x, x, vl);                                                            \
                                                                                                                                  \
        vfloat16m##LMUL##_t y = __riscv_vfmul_vf_f16m##LMUL(x, (__fp16)c_cephes_log_p0, vl);                                      \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p1, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p2, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p3, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p4, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p5, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p6, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p7, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_log_p8, vl);                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                                \
                                                                                                                                  \
        y = __riscv_vfmul_vv_f16m##LMUL(y, z, vl);                                                                                \
                                                                                                                                  \
        vfloat16m##LMUL##_t tmp = __riscv_vfmul_vf_f16m##LMUL(e, (__fp16)c_cephes_log_q1, vl);                                    \
        y = __riscv_vfadd_vv_f16m##LMUL(y, tmp, vl);                                                                              \
                                                                                                                                  \
        tmp = __riscv_vfmul_vf_f16m##LMUL(z, (__fp16)0.5f, vl);                                                                   \
        y = __riscv_vfsub_vv_f16m##LMUL(y, tmp, vl);                                                                              \
                                                                                                                                  \
        tmp = __riscv_vfmul_vf_f16m##LMUL(e, (__fp16)c_cephes_log_q2, vl);                                                        \
        x = __riscv_vfadd_vv_f16m##LMUL(x, y, vl);                                                                                \
        x = __riscv_vfadd_vv_f16m##LMUL(x, tmp, vl);                                                                              \
        /* negative arg will be NAN */                                                                                            \
        vuint16m##LMUL##_t xtmp = __riscv_vreinterpret_v_f16m##LMUL##_u16m##LMUL(x);                                              \
        x = __riscv_vreinterpret_v_u16m##LMUL##_f16m##LMUL(__riscv_vor_vx_u16m##LMUL##_mu(invalid_mask, xtmp, xtmp, 0xffff, vl)); \
        return x;                                                                                                                 \
    }

_RVV_FLOAT16_LOG_OP(1, 16)
_RVV_FLOAT16_LOG_OP(2, 8)
_RVV_FLOAT16_LOG_OP(4, 4)
_RVV_FLOAT16_LOG_OP(8, 2)

#define c_exp_hi_f16 10.7421875f
#define c_exp_lo_f16 -10.7421875f

#define c_cephes_LOG2EF 1.44269504088896341
#define c_cephes_exp_C1 0.693359375
#define c_cephes_exp_C2 -2.12194440e-4

#define c_cephes_exp_p0 1.9875691500E-4
#define c_cephes_exp_p1 1.3981999507E-3
#define c_cephes_exp_p2 8.3334519073E-3
#define c_cephes_exp_p3 4.1665795894E-2
#define c_cephes_exp_p4 1.6666665459E-1
#define c_cephes_exp_p5 5.0000001201E-1

#if __riscv_xtheadvector
#define _NCNN_VFCVT_X_F_FP16_RNE(LMUL, x, vl)  __riscv_vfcvt_x_f_v_i16m##LMUL((x), (vl))
#define _NCNN_VFCVT_RTZ_XU_F_FP16(LMUL, x, vl) __riscv_vfcvt_xu_f_v_u16m##LMUL((x), (vl))
#else
#define _NCNN_VFCVT_X_F_FP16_RNE(LMUL, x, vl)  __riscv_vfcvt_x_f_v_i16m##LMUL##_rm((x), __RISCV_FRM_RNE, (vl))
#define _NCNN_VFCVT_RTZ_XU_F_FP16(LMUL, x, vl) __riscv_vfcvt_rtz_xu_f_v_u16m##LMUL((x), (vl))
#endif

#define _RVV_FLOAT16_EXP_OP(LMUL, MLEN)                                                                                   \
    static inline vfloat16m##LMUL##_t exp_ps(vfloat16m##LMUL##_t x, size_t vl)                                            \
    {                                                                                                                     \
        vfloat16m##LMUL##_t tmp, fx;                                                                                      \
                                                                                                                          \
        x = __riscv_vfmin_vf_f16m##LMUL(x, (__fp16)c_exp_hi_f16, vl);                                                     \
        x = __riscv_vfmax_vf_f16m##LMUL(x, (__fp16)c_exp_lo_f16, vl);                                                     \
                                                                                                                          \
        /* express exp(x) as exp(g + n*log(2)) */                                                                         \
        fx = __riscv_vfmacc_vf_f16m##LMUL(__riscv_vfmv_v_f_f16m##LMUL((__fp16)0.5f, vl), (__fp16)c_cephes_LOG2EF, x, vl); \
                                                                                                                          \
        /* perform a floorf */                                                                                            \
        tmp = __riscv_vfcvt_f_x_v_f16m##LMUL(_NCNN_VFCVT_X_F_FP16_RNE(LMUL, fx, vl), vl);                                 \
                                                                                                                          \
        /* if greater, substract 1 */                                                                                     \
        vbool##MLEN##_t mask = __riscv_vmfgt_vv_f16m##LMUL##_b##MLEN(tmp, fx, vl);                                        \
        fx = __riscv_vfsub_vf_f16m##LMUL##_mu(mask, tmp, tmp, (__fp16)1.f, vl);                                           \
                                                                                                                          \
        tmp = __riscv_vfmul_vf_f16m##LMUL(fx, (__fp16)c_cephes_exp_C1, vl);                                               \
        vfloat16m##LMUL##_t z = __riscv_vfmul_vf_f16m##LMUL(fx, (__fp16)c_cephes_exp_C2, vl);                             \
        x = __riscv_vfsub_vv_f16m##LMUL(x, tmp, vl);                                                                      \
        x = __riscv_vfsub_vv_f16m##LMUL(x, z, vl);                                                                        \
                                                                                                                          \
        vfloat16m##LMUL##_t y = __riscv_vfmul_vf_f16m##LMUL(x, (__fp16)c_cephes_exp_p0, vl);                              \
        z = __riscv_vfmul_vv_f16m##LMUL(x, x, vl);                                                                        \
                                                                                                                          \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_exp_p1, vl);                                                  \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                        \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_exp_p2, vl);                                                  \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                        \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_exp_p3, vl);                                                  \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                        \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_exp_p4, vl);                                                  \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x, vl);                                                                        \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_cephes_exp_p5, vl);                                                  \
                                                                                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, z, vl);                                                                        \
        y = __riscv_vfadd_vv_f16m##LMUL(y, x, vl);                                                                        \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)1.f, vl);                                                              \
                                                                                                                          \
        /* build 2^n */                                                                                                   \
        vint16m##LMUL##_t mm = _NCNN_VFCVT_X_F_FP16_RNE(LMUL, fx, vl);                                                    \
        mm = __riscv_vadd_vx_i16m##LMUL(mm, 0xf, vl);                                                                     \
        mm = __riscv_vsll_vx_i16m##LMUL(mm, 10, vl);                                                                      \
        vfloat16m##LMUL##_t pow2n = __riscv_vreinterpret_v_i16m##LMUL##_f16m##LMUL(mm);                                   \
                                                                                                                          \
        y = __riscv_vfmul_vv_f16m##LMUL(y, pow2n, vl);                                                                    \
        return y;                                                                                                         \
    }

_RVV_FLOAT16_EXP_OP(1, 16)
_RVV_FLOAT16_EXP_OP(2, 8)
_RVV_FLOAT16_EXP_OP(4, 4)
_RVV_FLOAT16_EXP_OP(8, 2)

#define c_minus_cephes_DP1 -0.78515625
#define c_minus_cephes_DP2 -2.4187564849853515625e-4
#define c_minus_cephes_DP3 -3.77489497744594108e-8
#define c_sincof_p0        -1.9515295891E-4
#define c_sincof_p1        8.3321608736E-3
#define c_sincof_p2        -1.6666654611E-1
#define c_coscof_p0        2.443315711809948E-005
#define c_coscof_p1        -1.388731625493765E-003
#define c_coscof_p2        4.166664568298827E-002
#define c_cephes_FOPI      1.27323954473516 // 4 / M_PI

#define _RVV_FLOAT16_SINCOS_OP(LMUL, MLEN)                                                                                                                  \
    static inline void sincos_ps(vfloat16m##LMUL##_t x, vfloat16m##LMUL##_t* ysin, vfloat16m##LMUL##_t* ycos, size_t vl)                                    \
    {                                                                                                                                                       \
        /* any x */                                                                                                                                         \
        vfloat16m##LMUL##_t xmm1, xmm2, xmm3, y;                                                                                                            \
                                                                                                                                                            \
        vuint16m##LMUL##_t emm2;                                                                                                                            \
                                                                                                                                                            \
        vbool##MLEN##_t sign_mask_sin, sign_mask_cos;                                                                                                       \
        sign_mask_sin = __riscv_vmflt_vf_f16m##LMUL##_b##MLEN(x, (__fp16)0.f, vl);                                                                          \
        x = __riscv_vfsgnj_vf_f16m##LMUL(x, (__fp16)1.f, vl);                                                                                               \
                                                                                                                                                            \
        /* scale by 4/Pi */                                                                                                                                 \
        y = __riscv_vfmul_vf_f16m##LMUL(x, (__fp16)c_cephes_FOPI, vl);                                                                                      \
                                                                                                                                                            \
        /* store the integer part of y in mm0 */                                                                                                            \
        emm2 = _NCNN_VFCVT_RTZ_XU_F_FP16(LMUL, y, vl);                                                                                                      \
        /* j=(j+1) & (~1) (see the cephes sources) */                                                                                                       \
        emm2 = __riscv_vadd_vx_u16m##LMUL(emm2, 1, vl);                                                                                                     \
        emm2 = __riscv_vand_vx_u16m##LMUL(emm2, ~1, vl);                                                                                                    \
        y = __riscv_vfcvt_f_xu_v_f16m##LMUL(emm2, vl);                                                                                                      \
                                                                                                                                                            \
        /* get the polynom selection mask              */                                                                                                   \
        /*     there is one polynom for 0 <= x <= Pi/4 */                                                                                                   \
        /*     and another one for Pi/4<x<=Pi/2        */                                                                                                   \
        /*                                             */                                                                                                   \
        /*     Both branches will be computed.         */                                                                                                   \
        vbool##MLEN##_t poly_mask = __riscv_vmsne_vx_u16m##LMUL##_b##MLEN(__riscv_vand_vx_u16m##LMUL(emm2, 2, vl), 0, vl);                                  \
                                                                                                                                                            \
        /* The magic pass: "Extended precision modular arithmetic" */                                                                                       \
        /*     x = ((x - y * DP1) - y * DP2) - y * DP3;            */                                                                                       \
        xmm1 = __riscv_vfmul_vf_f16m##LMUL(y, (__fp16)c_minus_cephes_DP1, vl);                                                                              \
        xmm2 = __riscv_vfmul_vf_f16m##LMUL(y, (__fp16)c_minus_cephes_DP2, vl);                                                                              \
        xmm3 = __riscv_vfmul_vf_f16m##LMUL(y, (__fp16)c_minus_cephes_DP3, vl);                                                                              \
        x = __riscv_vfadd_vv_f16m##LMUL(x, xmm1, vl);                                                                                                       \
        x = __riscv_vfadd_vv_f16m##LMUL(x, xmm2, vl);                                                                                                       \
        x = __riscv_vfadd_vv_f16m##LMUL(x, xmm3, vl);                                                                                                       \
                                                                                                                                                            \
        sign_mask_sin = __riscv_vmxor_mm_b##MLEN(sign_mask_sin, __riscv_vmsne_vx_u16m##LMUL##_b##MLEN(__riscv_vand_vx_u16m##LMUL(emm2, 4, vl), 0, vl), vl); \
        sign_mask_cos = __riscv_vmsne_vx_u16m##LMUL##_b##MLEN(__riscv_vand_vx_u16m##LMUL(__riscv_vsub_vx_u16m##LMUL(emm2, 2, vl), 4, vl), 0, vl);           \
                                                                                                                                                            \
        /* Evaluate the first polynom  (0 <= x <= Pi/4) in y1, */                                                                                           \
        /*     and the second polynom  (Pi/4 <= x <= 0) in y2  */                                                                                           \
        vfloat16m##LMUL##_t z = __riscv_vfmul_vv_f16m##LMUL(x, x, vl);                                                                                      \
        vfloat16m##LMUL##_t y1, y2;                                                                                                                         \
                                                                                                                                                            \
        y1 = __riscv_vfmul_vf_f16m##LMUL(z, (__fp16)c_coscof_p0, vl);                                                                                       \
        y2 = __riscv_vfmul_vf_f16m##LMUL(z, (__fp16)c_sincof_p0, vl);                                                                                       \
        y1 = __riscv_vfadd_vf_f16m##LMUL(y1, (__fp16)c_coscof_p1, vl);                                                                                      \
        y2 = __riscv_vfadd_vf_f16m##LMUL(y2, (__fp16)c_sincof_p1, vl);                                                                                      \
        y1 = __riscv_vfmul_vv_f16m##LMUL(y1, z, vl);                                                                                                        \
        y2 = __riscv_vfmul_vv_f16m##LMUL(y2, z, vl);                                                                                                        \
        y1 = __riscv_vfadd_vf_f16m##LMUL(y1, (__fp16)c_coscof_p2, vl);                                                                                      \
        y2 = __riscv_vfadd_vf_f16m##LMUL(y2, (__fp16)c_sincof_p2, vl);                                                                                      \
        y1 = __riscv_vfmul_vv_f16m##LMUL(y1, z, vl);                                                                                                        \
        y2 = __riscv_vfmul_vv_f16m##LMUL(y2, z, vl);                                                                                                        \
        y1 = __riscv_vfmul_vv_f16m##LMUL(y1, z, vl);                                                                                                        \
        y2 = __riscv_vfmul_vv_f16m##LMUL(y2, x, vl);                                                                                                        \
        y1 = __riscv_vfsub_vv_f16m##LMUL(y1, __riscv_vfmul_vf_f16m##LMUL(z, (__fp16)0.5f, vl), vl);                                                         \
        y2 = __riscv_vfadd_vv_f16m##LMUL(y2, x, vl);                                                                                                        \
        y1 = __riscv_vfadd_vf_f16m##LMUL(y1, (__fp16)1.f, vl);                                                                                              \
                                                                                                                                                            \
        /* select the correct result from the two polynoms */                                                                                               \
        vfloat16m##LMUL##_t ys = __riscv_vmerge_vvm_f16m##LMUL(y2, y1, poly_mask, vl);                                                                      \
        vfloat16m##LMUL##_t yc = __riscv_vmerge_vvm_f16m##LMUL(y1, y2, poly_mask, vl);                                                                      \
        *ysin = __riscv_vmerge_vvm_f16m##LMUL(ys, __riscv_vfneg_v_f16m##LMUL(ys, vl), sign_mask_sin, vl);                                                   \
        *ycos = __riscv_vmerge_vvm_f16m##LMUL(__riscv_vfneg_v_f16m##LMUL(yc, vl), yc, sign_mask_cos, vl);                                                   \
    }

_RVV_FLOAT16_SINCOS_OP(1, 16)
_RVV_FLOAT16_SINCOS_OP(2, 8)
_RVV_FLOAT16_SINCOS_OP(4, 4)
_RVV_FLOAT16_SINCOS_OP(8, 2)

#define _RVV_FLOAT16_SIN_OP(LMUL, MLEN)                                        \
    static inline vfloat16m##LMUL##_t sin_ps(vfloat16m##LMUL##_t x, size_t vl) \
    {                                                                          \
        vfloat16m##LMUL##_t ysin, ycos;                                        \
        sincos_ps(x, &ysin, &ycos, vl);                                        \
        return ysin;                                                           \
    }

_RVV_FLOAT16_SIN_OP(1, 16)
_RVV_FLOAT16_SIN_OP(2, 8)
_RVV_FLOAT16_SIN_OP(4, 4)
_RVV_FLOAT16_SIN_OP(8, 2)

#define _RVV_FLOAT16_COS_OP(LMUL, MLEN)                                        \
    static inline vfloat16m##LMUL##_t cos_ps(vfloat16m##LMUL##_t x, size_t vl) \
    {                                                                          \
        vfloat16m##LMUL##_t ysin, ycos;                                        \
        sincos_ps(x, &ysin, &ycos, vl);                                        \
        return ycos;                                                           \
    }

_RVV_FLOAT16_COS_OP(1, 16)
_RVV_FLOAT16_COS_OP(2, 8)
_RVV_FLOAT16_COS_OP(4, 4)
_RVV_FLOAT16_COS_OP(8, 2)

#define c_tanh_f16_tiny 1e-4f
// tanh(4.5) = 0.99975 already rounds to 1.0 in half precision,
// so anything outside [-4.5, 4.5] is -/+1.0f
#define c_tanh_f16_hi 4.5f
// tanh(x) ~= x * P(x^2) / Q(x^2), rational approximation fitted on [0, 4.5] for half precision.
// The single precision coefficients used by the fp32 tanh_ps cannot be represented in fp16:
// alpha_9 alpha_11 alpha_13 underflow to zero and alpha_7 becomes subnormal,
// which makes the approximation saturate at ~1.044 instead of 1.0.
// All coefficients below are exactly representable in fp16 and stay in the normal range.
// The monomial coefficients of the numerator polynomial (odd).
#define c_tanh_f16_alpha_1 1.f
#define c_tanh_f16_alpha_3 0.1038818359375f
#define c_tanh_f16_alpha_5 0.0007195472717285156f
// The monomial coefficients of the denominator polynomial (even).
#define c_tanh_f16_beta_0 1.f
#define c_tanh_f16_beta_2 0.43701171875f
#define c_tanh_f16_beta_4 0.0132904052734375f

#define _RVV_FLOAT16_TANH_OP(LMUL, MLEN)                                                                    \
    static inline vfloat16m##LMUL##_t tanh_ps(vfloat16m##LMUL##_t x, size_t vl)                             \
    {                                                                                                       \
        vfloat16m##LMUL##_t x2 = __riscv_vfsgnj_vf_f16m##LMUL(x, (__fp16)1.f, vl);                          \
                                                                                                            \
        vbool##MLEN##_t tiny_mask = __riscv_vmfge_vf_f16m##LMUL##_b##MLEN(x2, (__fp16)c_tanh_f16_tiny, vl); \
                                                                                                            \
        /* anything outside the range [-4.5, 4.5] is -/+1.0f in half precision. */                          \
        vbool##MLEN##_t sat_mask = __riscv_vmfge_vf_f16m##LMUL##_b##MLEN(x2, (__fp16)c_tanh_f16_hi, vl);    \
                                                                                                            \
        /* clamp the inputs so that x**2 does not overflow. */                                              \
        x2 = __riscv_vfmin_vf_f16m##LMUL(x2, (__fp16)c_tanh_f16_hi, vl);                                    \
                                                                                                            \
        /* since the polynomials are odd/even, we need x**2. */                                             \
        vfloat16m##LMUL##_t z = __riscv_vfmul_vv_f16m##LMUL(x2, x2, vl);                                    \
                                                                                                            \
        /* evaluate the numerator polynomial y. */                                                          \
        vfloat16m##LMUL##_t y = __riscv_vfmul_vf_f16m##LMUL(z, (__fp16)c_tanh_f16_alpha_5, vl);             \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_tanh_f16_alpha_3, vl);                                 \
        y = __riscv_vfmul_vv_f16m##LMUL(y, z, vl);                                                          \
        y = __riscv_vfadd_vf_f16m##LMUL(y, (__fp16)c_tanh_f16_alpha_1, vl);                                 \
        y = __riscv_vfmul_vv_f16m##LMUL(y, x2, vl);                                                         \
                                                                                                            \
        /* evaluate the denominator polynomial w. */                                                        \
        vfloat16m##LMUL##_t w = __riscv_vfmul_vf_f16m##LMUL(z, (__fp16)c_tanh_f16_beta_4, vl);              \
        w = __riscv_vfadd_vf_f16m##LMUL(w, (__fp16)c_tanh_f16_beta_2, vl);                                  \
        w = __riscv_vfmul_vv_f16m##LMUL(w, z, vl);                                                          \
        w = __riscv_vfadd_vf_f16m##LMUL(w, (__fp16)c_tanh_f16_beta_0, vl);                                  \
                                                                                                            \
        /* divide the numerator by the denominator. */                                                      \
        y = __riscv_vfdiv_vv_f16m##LMUL(y, w, vl);                                                          \
                                                                                                            \
        /* the approximation must never exceed 1.0f, and saturate beyond the fitted range. */               \
        y = __riscv_vfmin_vf_f16m##LMUL(y, (__fp16)1.f, vl);                                                \
        y = __riscv_vfmerge_vfm_f16m##LMUL(y, (__fp16)1.f, sat_mask, vl);                                   \
                                                                                                            \
        /* reinstate the sign.  */                                                                          \
        y = __riscv_vfsgnj_vv_f16m##LMUL(y, x, vl);                                                         \
                                                                                                            \
        /* when the argument is very small in magnitude it's more accurate to just return it. */            \
        y = __riscv_vmerge_vvm_f16m##LMUL(x, y, tiny_mask, vl);                                             \
                                                                                                            \
        return y;                                                                                           \
    }

_RVV_FLOAT16_TANH_OP(1, 16)
_RVV_FLOAT16_TANH_OP(2, 8)
_RVV_FLOAT16_TANH_OP(4, 4)
_RVV_FLOAT16_TANH_OP(8, 2)

#define _RVV_FLOAT16_POW_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t pow_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                 \
        /* pow(x, m) = exp(m * log(x)) */                                                             \
        return exp_ps(__riscv_vfmul_vv_f16m##LMUL(b, log_ps(a, vl), vl), vl);                         \
    }

_RVV_FLOAT16_POW_OP(1, 16)
_RVV_FLOAT16_POW_OP(2, 8)
_RVV_FLOAT16_POW_OP(4, 4)
_RVV_FLOAT16_POW_OP(8, 2)

#if __riscv_xtheadvector
#define _RVV_FLOAT16_SIGMOID_OP(LMUL, MLEN)                                                  \
    static inline vfloat16m##LMUL##_t sigmoid_ps(vfloat16m##LMUL##_t _v, size_t vl)          \
    {                                                                                        \
        _v = __riscv_vfneg_v_f16m##LMUL(_v, vl);                                             \
        _v = exp_ps(_v, vl);                                                                 \
        _v = __riscv_vfadd_vf_f16m##LMUL(_v, (__fp16)1.f, vl);                               \
        vfloat16m##LMUL##_t _reciprocal = __riscv_vfrdiv_vf_f16m##LMUL(_v, (__fp16)1.f, vl); \
        return _reciprocal;                                                                  \
    }
#else // __riscv_xtheadvector
#define _RVV_FLOAT16_SIGMOID_OP(LMUL, MLEN)                                                                                                                                \
    static inline vfloat16m##LMUL##_t sigmoid_ps(vfloat16m##LMUL##_t _v, size_t vl)                                                                                        \
    {                                                                                                                                                                      \
        _v = __riscv_vfneg_v_f16m##LMUL(_v, vl);                                                                                                                           \
        _v = exp_ps(_v, vl);                                                                                                                                               \
        _v = __riscv_vfadd_vf_f16m##LMUL(_v, (__fp16)1.f, vl);                                                                                                             \
        vfloat16m##LMUL##_t _reciprocal = __riscv_vfrec7_v_f16m##LMUL(_v, vl);                                                                                             \
        _reciprocal = __riscv_vfmul_vv_f16m##LMUL(__riscv_vfrsub_vf_f16m##LMUL(__riscv_vfmul_vv_f16m##LMUL(_v, _reciprocal, vl), (__fp16)2.f, vl), _reciprocal, vl);       \
        /* _reciprocal = __riscv_vfmul_vv_f16m##LMUL(__riscv_vfrsub_vf_f16m##LMUL(__riscv_vfmul_vv_f16m##LMUL(_v, _reciprocal, vl), (__fp16)2.f, vl), _reciprocal, vl); */ \
        return _reciprocal;                                                                                                                                                \
    }
#endif // __riscv_xtheadvector

_RVV_FLOAT16_SIGMOID_OP(1, 16)
_RVV_FLOAT16_SIGMOID_OP(2, 8)
_RVV_FLOAT16_SIGMOID_OP(4, 4)
_RVV_FLOAT16_SIGMOID_OP(8, 2)

//TODO rvv optimize
#define _RVV_FLOAT16_ATAN2_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t atan2_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                   \
        std::vector<__fp16> tmpx(vl);                                                                   \
        std::vector<__fp16> tmpy(vl);                                                                   \
        __riscv_vse16_v_f16m##LMUL(tmpx.data(), a, vl);                                                 \
        __riscv_vse16_v_f16m##LMUL(tmpy.data(), b, vl);                                                 \
        for (size_t i = 0; i < vl; i++)                                                                 \
        {                                                                                               \
            tmpx[i] = (__fp16)atan2f((float)tmpx[i], (float)tmpy[i]);                                   \
        }                                                                                               \
        return __riscv_vle16_v_f16m##LMUL(tmpx.data(), vl);                                             \
    }

_RVV_FLOAT16_ATAN2_OP(1, 16)
_RVV_FLOAT16_ATAN2_OP(2, 8)
_RVV_FLOAT16_ATAN2_OP(4, 4)
_RVV_FLOAT16_ATAN2_OP(8, 2)

#define c_erf_threshold_f16 0.927734375f

#define _RVV_FLOAT16_ERF_OP(LMUL, MLEN)                                                                                                                                                               \
    static inline vfloat16m##LMUL##_t erf_ps(vfloat16m##LMUL##_t a, size_t vl)                                                                                                                        \
    {                                                                                                                                                                                                 \
        vfloat16m##LMUL##_t t = __riscv_vfsgnj_vf_f16m##LMUL(a, (__fp16)1.f, vl);                                                                                                                     \
        vfloat16m##LMUL##_t s = __riscv_vfmul_vv_f16m##LMUL(a, a, vl);                                                                                                                                \
                                                                                                                                                                                                      \
        vbool##MLEN##_t large_mask = __riscv_vmfgt_vf_f16m##LMUL##_b##MLEN(t, (__fp16)c_erf_threshold_f16, vl);                                                                                       \
                                                                                                                                                                                                      \
        vfloat16m##LMUL##_t r_large, r_small;                                                                                                                                                         \
                                                                                                                                                                                                      \
        {                                                                                                                                                                                             \
            r_large = __riscv_vfmv_v_f_f16m##LMUL((__fp16)3.83197126e-4f, vl);                                                                                                                        \
            r_large = __riscv_vfmadd_vf_f16m##LMUL(t, (__fp16)-1.72853470e-5f, r_large, vl);                                                                                                          \
            vfloat16m##LMUL##_t u = __riscv_vfmv_v_f_f16m##LMUL((__fp16)2.42546219e-2f, vl);                                                                                                          \
            u = __riscv_vfmadd_vf_f16m##LMUL(t, (__fp16)-3.88396438e-3f, u, vl);                                                                                                                      \
            r_large = __riscv_vfmadd_vv_f16m##LMUL(r_large, s, u, vl);                                                                                                                                \
            r_large = __riscv_vfmadd_vv_f16m##LMUL(r_large, t, __riscv_vfmv_v_f_f16m##LMUL((__fp16)-1.06777877e-1f, vl), vl);                                                                         \
            r_large = __riscv_vfmadd_vv_f16m##LMUL(r_large, t, __riscv_vfmv_v_f_f16m##LMUL((__fp16)-6.34846687e-1f, vl), vl);                                                                         \
            r_large = __riscv_vfmadd_vv_f16m##LMUL(r_large, t, __riscv_vfmv_v_f_f16m##LMUL((__fp16)-1.28717512e-1f, vl), vl);                                                                         \
            vfloat16m##LMUL##_t neg_t = __riscv_vfneg_v_f16m##LMUL(t, vl);                                                                                                                            \
            r_large = __riscv_vfmadd_vv_f16m##LMUL(r_large, t, neg_t, vl);                                                                                                                            \
            r_large = __riscv_vfsub_vf_f16m##LMUL(exp_ps(r_large, vl), (__fp16)1.f, vl);                                                                                                              \
            vuint16m##LMUL##_t sign_mask = __riscv_vmv_v_x_u16m##LMUL(0x8000, vl);                                                                                                                    \
            vuint16m##LMUL##_t a_sign = __riscv_vand_vv_u16m##LMUL(__riscv_vreinterpret_v_f16m##LMUL##_u16m##LMUL(a), sign_mask, vl);                                                                 \
            r_large = __riscv_vreinterpret_v_u16m##LMUL##_f16m##LMUL(__riscv_vor_vv_u16m##LMUL(__riscv_vreinterpret_v_f16m##LMUL##_u16m##LMUL(__riscv_vfabs_v_f16m##LMUL(r_large, vl)), a_sign, vl)); \
        }                                                                                                                                                                                             \
                                                                                                                                                                                                      \
        {                                                                                                                                                                                             \
            r_small = __riscv_vfmv_v_f_f16m##LMUL((__fp16)-5.96761703e-4f, vl);                                                                                                                       \
            r_small = __riscv_vfmadd_vv_f16m##LMUL(r_small, s, __riscv_vfmv_v_f_f16m##LMUL((__fp16)4.99119423e-3f, vl), vl);                                                                          \
            r_small = __riscv_vfmadd_vv_f16m##LMUL(r_small, s, __riscv_vfmv_v_f_f16m##LMUL((__fp16)-2.67681349e-2f, vl), vl);                                                                         \
            r_small = __riscv_vfmadd_vv_f16m##LMUL(r_small, s, __riscv_vfmv_v_f_f16m##LMUL((__fp16)1.12819925e-1f, vl), vl);                                                                          \
            r_small = __riscv_vfmadd_vv_f16m##LMUL(r_small, s, __riscv_vfmv_v_f_f16m##LMUL((__fp16)-3.76125336e-1f, vl), vl);                                                                         \
            r_small = __riscv_vfmadd_vv_f16m##LMUL(r_small, s, __riscv_vfmv_v_f_f16m##LMUL((__fp16)1.28379166e-1f, vl), vl);                                                                          \
            r_small = __riscv_vfmadd_vv_f16m##LMUL(r_small, a, a, vl);                                                                                                                                \
        }                                                                                                                                                                                             \
                                                                                                                                                                                                      \
        return __riscv_vmerge_vvm_f16m##LMUL(r_small, r_large, large_mask, vl);                                                                                                                       \
    }

_RVV_FLOAT16_ERF_OP(1, 16)
_RVV_FLOAT16_ERF_OP(2, 8)
_RVV_FLOAT16_ERF_OP(4, 4)
_RVV_FLOAT16_ERF_OP(8, 2)

/* fmod(a,b) = a - trunc(a/b)*b  (trunc toward 0) */
#if __riscv_xtheadvector
// simulate trunc with floor positives and ceil negative
// xi = round(x)
// floorx = xi - (xi > x)
// ceilx = xi + (xi < x)
// truncx = x >= 0 ? floorx : ceilx
#define _RVV_FLOAT16_FMOD_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t fmod_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                  \
        vfloat16m##LMUL##_t q = __riscv_vfdiv_vv_f16m##LMUL(a, b, vl);                                 \
        vint16m##LMUL##_t qi = __riscv_vfcvt_x_f_v_i16m##LMUL(q, vl);                                  \
        vfloat16m##LMUL##_t qf = __riscv_vfcvt_f_x_v_f16m##LMUL(qi, vl);                               \
        vbool##MLEN##_t _floormask = __riscv_vmfgt_vv_f16m##LMUL##_b##MLEN(qf, q, vl);                 \
        vint16m##LMUL##_t _floorx = __riscv_vsub_vx_i16m##LMUL##_mu(_floormask, qi, qi, 1, vl);        \
        vbool##MLEN##_t _ceilmask = __riscv_vmflt_vv_f16m##LMUL##_b##MLEN(qf, q, vl);                  \
        vint16m##LMUL##_t _ceilx = __riscv_vadd_vx_i16m##LMUL##_mu(_ceilmask, qi, qi, 1, vl);          \
        vbool##MLEN##_t _negative = __riscv_vmflt_vf_f16m##LMUL##_b##MLEN(q, (__fp16)0.f, vl);         \
        vint16m##LMUL##_t trunc_qi = __riscv_vmerge_vvm_i16m##LMUL(_floorx, _ceilx, _negative, vl);    \
        vfloat16m##LMUL##_t trunc_q = __riscv_vfcvt_f_x_v_f16m##LMUL(trunc_qi, vl);                    \
        return __riscv_vfsub_vv_f16m##LMUL(a, __riscv_vfmul_vv_f16m##LMUL(trunc_q, b, vl), vl);        \
    }
#else
#define _RVV_FLOAT16_FMOD_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t fmod_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                  \
        vfloat16m##LMUL##_t q = __riscv_vfdiv_vv_f16m##LMUL(a, b, vl);                                 \
        vint16m##LMUL##_t qi = __riscv_vfcvt_rtz_x_f_v_i16m##LMUL(q, vl);                              \
        vfloat16m##LMUL##_t qf = __riscv_vfcvt_f_x_v_f16m##LMUL(qi, vl);                               \
        return __riscv_vfsub_vv_f16m##LMUL(a, __riscv_vfmul_vv_f16m##LMUL(qf, b, vl), vl);             \
    }
#endif

_RVV_FLOAT16_FMOD_OP(1, 16)
_RVV_FLOAT16_FMOD_OP(2, 8)
_RVV_FLOAT16_FMOD_OP(4, 4)
_RVV_FLOAT16_FMOD_OP(8, 2)

/* round to nearest, ties to even (banker's rounding) */
#define _RVV_FLOAT16_ROUND_OP(LMUL, MLEN)                                                                           \
    static inline vfloat16m##LMUL##_t round_ps(vfloat16m##LMUL##_t x, size_t vl)                                    \
    {                                                                                                               \
        vfloat16m##LMUL##_t absx = __riscv_vfsgnjx_vv_f16m##LMUL(x, x, vl);                                         \
        vfloat16m##LMUL##_t half = __riscv_vfmv_v_f_f16m##LMUL((__fp16)0.5f, vl);                                   \
        vint16m##LMUL##_t xi = _NCNN_VFCVT_X_F_FP16_RNE(LMUL, absx, vl);                                            \
        vfloat16m##LMUL##_t xf = __riscv_vfcvt_f_x_v_f16m##LMUL(xi, vl);                                            \
        vfloat16m##LMUL##_t diff = __riscv_vfsub_vv_f16m##LMUL(absx, xf, vl);                                       \
        vbool##MLEN##_t diff_gt_half = __riscv_vmfgt_vv_f16m##LMUL##_b##MLEN(diff, half, vl);                       \
        vbool##MLEN##_t diff_eq_half = __riscv_vmfeq_vv_f16m##LMUL##_b##MLEN(diff, half, vl);                       \
        vint16m##LMUL##_t one_i = __riscv_vmv_v_x_i16m##LMUL(1, vl);                                                \
        vint16m##LMUL##_t xi_and_1 = __riscv_vand_vv_i16m##LMUL(xi, one_i, vl);                                     \
        vbool##MLEN##_t is_odd = __riscv_vmsne_vx_i16m##LMUL##_b##MLEN(xi_and_1, 0, vl);                            \
        vbool##MLEN##_t round_up = __riscv_vmor_mm_b##MLEN(diff_gt_half,                                            \
                                                           __riscv_vmand_mm_b##MLEN(diff_eq_half, is_odd, vl), vl); \
        vfloat16m##LMUL##_t one = __riscv_vfmv_v_f_f16m##LMUL((__fp16)1.f, vl);                                     \
        vfloat16m##LMUL##_t rounded = __riscv_vfadd_vv_f16m##LMUL##_mu(round_up, xf, xf, one, vl);                  \
        return __riscv_vfsgnj_vv_f16m##LMUL(rounded, x, vl);                                                        \
    }

_RVV_FLOAT16_ROUND_OP(1, 16)
_RVV_FLOAT16_ROUND_OP(2, 8)
_RVV_FLOAT16_ROUND_OP(4, 4)
_RVV_FLOAT16_ROUND_OP(8, 2)

/* logaddexp(a,b) = max(a,b) + log1p(exp(min(a,b) - max(a,b))) */
#define _RVV_FLOAT16_LOGADDEXP_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t logaddexp_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                       \
        vfloat16m##LMUL##_t max_xy = __riscv_vfmax_vv_f16m##LMUL(a, b, vl);                                 \
        vfloat16m##LMUL##_t min_xy = __riscv_vfmin_vv_f16m##LMUL(a, b, vl);                                 \
        vfloat16m##LMUL##_t diff = __riscv_vfsub_vv_f16m##LMUL(min_xy, max_xy, vl);                         \
        vfloat16m##LMUL##_t exp_diff = exp_ps(diff, vl);                                                    \
        vfloat16m##LMUL##_t one = __riscv_vfmv_v_f_f16m##LMUL((__fp16)1.f, vl);                             \
        vfloat16m##LMUL##_t one_plus_exp = __riscv_vfadd_vv_f16m##LMUL(one, exp_diff, vl);                  \
        vfloat16m##LMUL##_t log_result = log_ps(one_plus_exp, vl);                                          \
        return __riscv_vfadd_vv_f16m##LMUL(max_xy, log_result, vl);                                         \
    }

_RVV_FLOAT16_LOGADDEXP_OP(1, 16)
_RVV_FLOAT16_LOGADDEXP_OP(2, 8)
_RVV_FLOAT16_LOGADDEXP_OP(4, 4)
_RVV_FLOAT16_LOGADDEXP_OP(8, 2)

#define _RVV_FLOAT16_ABS_OP(LMUL, MLEN)                                        \
    static inline vfloat16m##LMUL##_t abs_ps(vfloat16m##LMUL##_t x, size_t vl) \
    {                                                                          \
        return __riscv_vfsgnjx_vv_f16m##LMUL(x, x, vl);                        \
    }

_RVV_FLOAT16_ABS_OP(1, 16)
_RVV_FLOAT16_ABS_OP(2, 8)
_RVV_FLOAT16_ABS_OP(4, 4)
_RVV_FLOAT16_ABS_OP(8, 2)

#define _RVV_FLOAT16_EXPM1_OP(LMUL, MLEN)                                        \
    static inline vfloat16m##LMUL##_t expm1_ps(vfloat16m##LMUL##_t x, size_t vl) \
    {                                                                            \
        return __riscv_vfsub_vf_f16m##LMUL(exp_ps(x, vl), (__fp16)1.f, vl);      \
    }

_RVV_FLOAT16_EXPM1_OP(1, 16)
_RVV_FLOAT16_EXPM1_OP(2, 8)
_RVV_FLOAT16_EXPM1_OP(4, 4)
_RVV_FLOAT16_EXPM1_OP(8, 2)

#define _RVV_FLOAT16_LOG1P_OP(LMUL, MLEN)                                        \
    static inline vfloat16m##LMUL##_t log1p_ps(vfloat16m##LMUL##_t x, size_t vl) \
    {                                                                            \
        return log_ps(__riscv_vfadd_vf_f16m##LMUL(x, (__fp16)1.f, vl), vl);      \
    }

_RVV_FLOAT16_LOG1P_OP(1, 16)
_RVV_FLOAT16_LOG1P_OP(2, 8)
_RVV_FLOAT16_LOG1P_OP(4, 4)
_RVV_FLOAT16_LOG1P_OP(8, 2)

#define _RVV_FLOAT16_SINH_OP(LMUL, MLEN)                                                          \
    static inline vfloat16m##LMUL##_t sinh_ps(vfloat16m##LMUL##_t x, size_t vl)                   \
    {                                                                                             \
        vfloat16m##LMUL##_t expm1_x = expm1_ps(x, vl);                                            \
        vfloat16m##LMUL##_t expm1_neg_x = expm1_ps(__riscv_vfneg_v_f16m##LMUL(x, vl), vl);        \
        return __riscv_vfmul_vf_f16m##LMUL(__riscv_vfsub_vv_f16m##LMUL(expm1_x, expm1_neg_x, vl), \
                                           (__fp16)0.5f, vl);                                     \
    }

_RVV_FLOAT16_SINH_OP(1, 16)
_RVV_FLOAT16_SINH_OP(2, 8)
_RVV_FLOAT16_SINH_OP(4, 4)
_RVV_FLOAT16_SINH_OP(8, 2)

#define _RVV_FLOAT16_ASINH_OP(LMUL, MLEN)                                                                           \
    static inline vfloat16m##LMUL##_t asinh_ps(vfloat16m##LMUL##_t x, size_t vl)                                    \
    {                                                                                                               \
        vfloat16m##LMUL##_t ax = abs_ps(x, vl);                                                                     \
        vfloat16m##LMUL##_t x2 = __riscv_vfmul_vv_f16m##LMUL(ax, ax, vl);                                           \
        vfloat16m##LMUL##_t y = log_ps(                                                                             \
            __riscv_vfadd_vv_f16m##LMUL(                                                                            \
                ax,                                                                                                 \
                __riscv_vfsqrt_v_f16m##LMUL(__riscv_vfadd_vf_f16m##LMUL(x2, (__fp16)1.f, vl), vl), vl),             \
            vl);                                                                                                    \
        vfloat16m##LMUL##_t y_large = __riscv_vfadd_vf_f16m##LMUL(log_ps(ax, vl), (__fp16)0.6931471805599453f, vl); \
        vbool##MLEN##_t mask = __riscv_vmfgt_vf_f16m##LMUL##_b##MLEN(ax, (__fp16)128.f, vl);                        \
        y = __riscv_vmerge_vvm_f16m##LMUL(y, y_large, mask, vl);                                                    \
        return __riscv_vfsgnj_vv_f16m##LMUL(y, x, vl);                                                              \
    }

_RVV_FLOAT16_ASINH_OP(1, 16)
_RVV_FLOAT16_ASINH_OP(2, 8)
_RVV_FLOAT16_ASINH_OP(4, 4)
_RVV_FLOAT16_ASINH_OP(8, 2)

#define _RVV_FLOAT16_COSH_OP(LMUL, MLEN)                                                      \
    static inline vfloat16m##LMUL##_t cosh_ps(vfloat16m##LMUL##_t x, size_t vl)               \
    {                                                                                         \
        vfloat16m##LMUL##_t exp_x = exp_ps(x, vl);                                            \
        vfloat16m##LMUL##_t exp_neg_x = exp_ps(__riscv_vfneg_v_f16m##LMUL(x, vl), vl);        \
        return __riscv_vfmul_vf_f16m##LMUL(__riscv_vfadd_vv_f16m##LMUL(exp_x, exp_neg_x, vl), \
                                           (__fp16)0.5f, vl);                                 \
    }

_RVV_FLOAT16_COSH_OP(1, 16)
_RVV_FLOAT16_COSH_OP(2, 8)
_RVV_FLOAT16_COSH_OP(4, 4)
_RVV_FLOAT16_COSH_OP(8, 2)

#define _RVV_FLOAT16_ACOSH_OP(LMUL, MLEN)                                                                          \
    static inline vfloat16m##LMUL##_t acosh_ps(vfloat16m##LMUL##_t x, size_t vl)                                   \
    {                                                                                                              \
        vfloat16m##LMUL##_t one = __riscv_vfmv_v_f_f16m##LMUL((__fp16)1.f, vl);                                    \
        vfloat16m##LMUL##_t y = log_ps(                                                                            \
            __riscv_vfadd_vv_f16m##LMUL(                                                                           \
                x,                                                                                                 \
                __riscv_vfmul_vv_f16m##LMUL(                                                                       \
                    __riscv_vfsqrt_v_f16m##LMUL(__riscv_vfsub_vv_f16m##LMUL(x, one, vl), vl),                      \
                    __riscv_vfsqrt_v_f16m##LMUL(__riscv_vfadd_vv_f16m##LMUL(x, one, vl), vl), vl),                 \
                vl),                                                                                               \
            vl);                                                                                                   \
        vfloat16m##LMUL##_t y_large = __riscv_vfadd_vf_f16m##LMUL(log_ps(x, vl), (__fp16)0.6931471805599453f, vl); \
        vbool##MLEN##_t mask = __riscv_vmfgt_vf_f16m##LMUL##_b##MLEN(x, (__fp16)32768.f, vl);                      \
        return __riscv_vmerge_vvm_f16m##LMUL(y, y_large, mask, vl);                                                \
    }

_RVV_FLOAT16_ACOSH_OP(1, 16)
_RVV_FLOAT16_ACOSH_OP(2, 8)
_RVV_FLOAT16_ACOSH_OP(4, 4)
_RVV_FLOAT16_ACOSH_OP(8, 2)

#define _RVV_FLOAT16_ATANH_OP(LMUL, MLEN)                                                                        \
    static inline vfloat16m##LMUL##_t atanh_ps(vfloat16m##LMUL##_t x, size_t vl)                                 \
    {                                                                                                            \
        vfloat16m##LMUL##_t log_pos = log1p_ps(x, vl);                                                           \
        vfloat16m##LMUL##_t log_neg = log1p_ps(__riscv_vfneg_v_f16m##LMUL(x, vl), vl);                           \
        return __riscv_vfmul_vf_f16m##LMUL(__riscv_vfsub_vv_f16m##LMUL(log_pos, log_neg, vl), (__fp16)0.5f, vl); \
    }

_RVV_FLOAT16_ATANH_OP(1, 16)
_RVV_FLOAT16_ATANH_OP(2, 8)
_RVV_FLOAT16_ATANH_OP(4, 4)
_RVV_FLOAT16_ATANH_OP(8, 2)

/* floor */
#define _RVV_FLOAT16_FLOOR_OP(LMUL, MLEN)                                               \
    static inline vfloat16m##LMUL##_t floor_ps(vfloat16m##LMUL##_t x, size_t vl)        \
    {                                                                                   \
        vint16m##LMUL##_t xi = _NCNN_VFCVT_X_F_FP16_RNE(LMUL, x, vl);                   \
        vfloat16m##LMUL##_t xf = __riscv_vfcvt_f_x_v_f16m##LMUL(xi, vl);                \
        vbool##MLEN##_t need_adjust = __riscv_vmfgt_vv_f16m##LMUL##_b##MLEN(xf, x, vl); \
        vfloat16m##LMUL##_t one = __riscv_vfmv_v_f_f16m##LMUL((__fp16)1.f, vl);         \
        return __riscv_vfsub_vv_f16m##LMUL##_mu(need_adjust, xf, xf, one, vl);          \
    }

_RVV_FLOAT16_FLOOR_OP(1, 16)
_RVV_FLOAT16_FLOOR_OP(2, 8)
_RVV_FLOAT16_FLOOR_OP(4, 4)
_RVV_FLOAT16_FLOOR_OP(8, 2)

#define _RVV_FLOAT16_FLOOR_DIVIDE_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t floor_divide_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                          \
        vfloat16m##LMUL##_t q = __riscv_vfdiv_vv_f16m##LMUL(a, b, vl);                                         \
        return floor_ps(q, vl);                                                                                \
    }

_RVV_FLOAT16_FLOOR_DIVIDE_OP(1, 16)
_RVV_FLOAT16_FLOOR_DIVIDE_OP(2, 8)
_RVV_FLOAT16_FLOOR_DIVIDE_OP(4, 4)
_RVV_FLOAT16_FLOOR_DIVIDE_OP(8, 2)

/* remainder(a,b) = a - round(a/b) * b */
#define _RVV_FLOAT16_REMAINDER_OP(LMUL, MLEN)                                                               \
    static inline vfloat16m##LMUL##_t remainder_ps(vfloat16m##LMUL##_t a, vfloat16m##LMUL##_t b, size_t vl) \
    {                                                                                                       \
        vfloat16m##LMUL##_t q = __riscv_vfdiv_vv_f16m##LMUL(a, b, vl);                                      \
        vfloat16m##LMUL##_t rq = round_ps(q, vl);                                                           \
        return __riscv_vfsub_vv_f16m##LMUL(a, __riscv_vfmul_vv_f16m##LMUL(rq, b, vl), vl);                  \
    }

_RVV_FLOAT16_REMAINDER_OP(1, 16)
_RVV_FLOAT16_REMAINDER_OP(2, 8)
_RVV_FLOAT16_REMAINDER_OP(4, 4)
_RVV_FLOAT16_REMAINDER_OP(8, 2)

#endif // RVV_MATHFUN_FP16S_H
