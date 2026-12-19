// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef MSA_MXU2_H
#define MSA_MXU2_H

#if __mips_mxu2
#include <mxu2.h>

#include "platform.h"

// msa intrinsics for mxu2
#define __msa_ld_b(p, i)    ((v16i8)_mx128_lu1q((void*)(p), (i)))
#define __msa_ld_h(p, i)    ((v8i16)_mx128_lu1q((void*)(p), (i)))
#define __msa_ld_w(p, i)    ((v4i32)_mx128_lu1q((void*)(p), (i)))
#define __msa_st_b(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))
#define __msa_st_h(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))
#define __msa_st_w(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))

#define __msa_fill_b    _mx128_mfcpu_b
#define __msa_fill_h(v) (__builtin_constant_p(v) && (int)(v) >= -16384 && (int)(v) <= 16383 ? _mx128_li_h((int)(v)) : _mx128_mfcpu_h(v))
#define __msa_fill_w(v) (__builtin_constant_p(v) && (int)(v) >= -16384 && (int)(v) <= 16383 ? _mx128_li_w((int)(v)) : _mx128_mfcpu_w(v))
#define __msa_fill_d    _mx128_mfcpu_d

#define __msa_addv_h         _mx128_add_h
#define __msa_addv_w         _mx128_add_w
#define __msa_subv_h         _mx128_sub_h
#define __msa_subv_w         _mx128_sub_w
#define __msa_mulv_h         _mx128_mul_h
#define __msa_mulv_w         _mx128_mul_w
#define __msa_maddv_b        _mx128_madd_b
#define __msa_maddv_h        _mx128_madd_h
#define __msa_maddv_w        _mx128_madd_w
#define __msa_maddv_d        _mx128_madd_d
#define __msa_msubv_b        _mx128_msub_b
#define __msa_msubv_h        _mx128_msub_h
#define __msa_msubv_w        _mx128_msub_w
#define __msa_msubv_d        _mx128_msub_d
#define __msa_max_s_h        _mx128_maxs_h
#define __msa_maxi_s_h(a, i) _mx128_maxs_h((a), _mx128_li_h(i))
#define __msa_sat_s_h        _mx128_sats_h
#define __msa_sat_s_w        _mx128_sats_w
#define __msa_dotp_s_h       _mx128_dotps_h
#define __msa_dotp_s_w       _mx128_dotps_w
#define __msa_dpadd_s_w      _mx128_dadds_w

#define __msa_and_v(a, b)        ((v16u8)_mx128_andv((v16i8)(a), (v16i8)(b)))
#define __msa_andi_b(a, i)       ((v16u8)_mx128_andv((v16i8)(a), _mx128_li_b((signed char)(i))))
#define __msa_or_v(a, b)         ((v16u8)_mx128_orv((v16i8)(a), (v16i8)(b)))
#define __msa_xor_v(a, b)        ((v16u8)_mx128_xorv((v16i8)(a), (v16i8)(b)))
#define __msa_bsel_v(mask, a, b) ((v16u8)_mx128_bselv((v16i8)(a), (v16i8)(b), (v16i8)(mask)))
#define __msa_bclri_w(a, i)      ((v4u32)_mx128_andv((v16i8)(a), (v16i8)__msa_fill_w(~(1u << (i)))))
#define __msa_bnegi_w(a, i)      ((v4u32)_mx128_xorv((v16i8)(a), (v16i8)__msa_fill_w(1u << (i))))

#define __msa_binsli_w(a, b, i) ((v4u32)_mx128_bselv((v16i8)(a), (v16i8)(b), (v16i8)__msa_fill_w(~0u << (31 - (i)))))

#define __msa_ceqi_w(a, i)   ((i) == 0 ? _mx128_ceqz_w(a) : _mx128_ceq_w((a), _mx128_li_w(i)))
#define __msa_clti_s_b(a, i) ((i) == 0 ? _mx128_cltz_b(a) : _mx128_clts_b((a), _mx128_li_b(i)))
#define __msa_clti_s_h(a, i) ((i) == 0 ? _mx128_cltz_h(a) : _mx128_clts_h((a), _mx128_li_h(i)))

#define __msa_slli_b  _mx128_slli_b
#define __msa_slli_w  _mx128_slli_w
#define __msa_srli_b  _mx128_srli_b
#define __msa_srli_w  _mx128_srli_w
#define __msa_srlri_w _mx128_srlri_w
#define __msa_srai_b  _mx128_srai_b
#define __msa_srai_h  _mx128_srai_h
#define __msa_srai_w  _mx128_srai_w

#define __msa_ffint_s_w   _mx128_vcvtssw
#define __msa_ftint_s_w   _mx128_vcvtsws
#define __msa_ftrunc_s_w  _mx128_vtruncsws
#define __msa_fadd_w      _mx128_fadd_w
#define __msa_fsub_w      _mx128_fsub_w
#define __msa_fmul_w      _mx128_fmul_w
#define __msa_fdiv_w      _mx128_fdiv_w
#define __msa_fmax_w      _mx128_fmax_w
#define __msa_fmin_w      _mx128_fmin_w
#define __msa_fsqrt_w     _mx128_fsqrt_w
#define __msa_fmadd_w     _mx128_fmadd_w
#define __msa_fmadd_d     _mx128_fmadd_d
#define __msa_fmsub_w     _mx128_fmsub_w
#define __msa_fmsub_d     _mx128_fmsub_d
#define __msa_fclt_w      _mx128_fclt_w
#define __msa_fcle_w      _mx128_fcle_w
#define __msa_fceq_w      _mx128_fceq_w
#define __msa_frint_w(a)  ((v4f32)_mx128_vcvtrws(a))
#define __msa_frcp_w(a)   _mx128_fdiv_w(_mx128_mffpu_w(1.f), (a))
#define __msa_frsqrt_w(a) _mx128_fdiv_w(_mx128_mffpu_w(1.f), _mx128_fsqrt_w(a))

static NCNN_FORCEINLINE v4i32 __msa_fcne_w(v4f32 a, v4f32 b)
{
    v16i8 eq = (v16i8)_mx128_fceq_w(a, b);
    return (v4i32)_mx128_norv(eq, eq);
}

#define __msa_insert_h(v, i, val) _mx128_insfcpu_h((v), (i), (val))
#define __msa_insert_w(v, i, val) _mx128_insfcpu_w((v), (i), (val))
#define __msa_copy_s_h(v, i)      _mx128_mtcpus_h((v), (i))
#define __msa_copy_s_w(v, i)      _mx128_mtcpus_w((v), (i))
#define __msa_copy_s_d(v, i)      _mx128_mtcpus_d((v), (i))
#define __msa_splati_w(v, i)      _mx128_repi_w((v), (i))

// shufv selects byte i from b with 2*i and from a with 2*i+1.
#define __msa_ilvr_b(a, b)  ((v16i8)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}))
#define __msa_ilvr_h(a, b)  ((v8i16)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15}))
#define __msa_ilvr_w(a, b)  ((v4i32)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15}))
#define __msa_ilvr_d(a, b)  ((v2i64)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15}))
#define __msa_ilvl_b(a, b)  ((v16i8)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}))
#define __msa_ilvl_h(a, b)  ((v8i16)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 17, 19, 20, 22, 21, 23, 24, 26, 25, 27, 28, 30, 29, 31}))
#define __msa_ilvl_w(a, b)  ((v4i32)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 20, 22, 17, 19, 21, 23, 24, 26, 28, 30, 25, 27, 29, 31}))
#define __msa_ilvl_d(a, b)  ((v2i64)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31}))
#define __msa_pckev_b(a, b) ((v16i8)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29}))
#define __msa_pckev_h(a, b) ((v8i16)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 8, 10, 16, 18, 24, 26, 1, 3, 9, 11, 17, 19, 25, 27}))
#define __msa_pckev_w(a, b) ((v4i32)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 16, 18, 20, 22, 1, 3, 5, 7, 17, 19, 21, 23}))
#define __msa_pckod_h(a, b) ((v8i16)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){4, 6, 12, 14, 20, 22, 28, 30, 5, 7, 13, 15, 21, 23, 29, 31}))
#define __msa_pckod_w(a, b) ((v4i32)_mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){8, 10, 12, 14, 24, 26, 28, 30, 9, 11, 13, 15, 25, 27, 29, 31}))

template<int imm>
static NCNN_FORCEINLINE v4i32 __ncnn_mxu2_shf_w(v4i32 a)
{
    const int x = (imm & 3) * 8;
    const int y = ((imm >> 2) & 3) * 8;
    const int z = ((imm >> 4) & 3) * 8;
    const int w = ((imm >> 6) & 3) * 8;
    const v16i8 mask = {x, x + 2, x + 4, x + 6, y, y + 2, y + 4, y + 6, z, z + 2, z + 4, z + 6, w, w + 2, w + 4, w + 6};
    return (v4i32)_mx128_shufv((v16i8)a, (v16i8)a, mask);
}
#define __msa_shf_w(a, imm) __ncnn_mxu2_shf_w<imm>((v4i32)(a))

template<int imm>
static NCNN_FORCEINLINE v8i16 __ncnn_mxu2_shf_h(v8i16 a)
{
    const int x = (imm & 3) * 4;
    const int y = ((imm >> 2) & 3) * 4;
    const int z = ((imm >> 4) & 3) * 4;
    const int w = ((imm >> 6) & 3) * 4;
    const v16i8 mask = {x, x + 2, y, y + 2, z, z + 2, w, w + 2, x + 16, x + 18, y + 16, y + 18, z + 16, z + 18, w + 16, w + 18};
    return (v8i16)_mx128_shufv((v16i8)a, (v16i8)a, mask);
}
#define __msa_shf_h(a, imm) __ncnn_mxu2_shf_h<imm>((v8i16)(a))

static NCNN_FORCEINLINE v16i8 __ncnn_mxu2_sldi_b(v16i8 a, v16i8 b, int shift)
{
    const v16i8 index = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
    const v16i8 offset = index + (signed char)(shift * 2);
    return _mx128_shufv(a, b, (offset & 31) | (offset >> 5));
}
#define __msa_sldi_b(a, b, shift) __ncnn_mxu2_sldi_b((v16i8)(a), (v16i8)(b), (shift))

// MXU2 converts even and odd halfwords, MSA converts the low and high halves.
static NCNN_FORCEINLINE v8i16 __ncnn_mxu2_interleave_h(v8i16 a)
{
    const v16i8 mask = {0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30};
    return (v8i16)_mx128_shufv((v16i8)a, (v16i8)a, mask);
}

static NCNN_FORCEINLINE v8i16 __ncnn_mxu2_fexdo_h(v4f32 a, v4f32 b)
{
    v8i16 h = _mx128_vcvths(a, b);
    const v16i8 mask = {0, 2, 8, 10, 16, 18, 24, 26, 4, 6, 12, 14, 20, 22, 28, 30};
    return (v8i16)_mx128_shufv((v16i8)h, (v16i8)h, mask);
}

#define __msa_fexupl_w(a)   _mx128_vcvtosh(__ncnn_mxu2_interleave_h((v8i16)(a)))
#define __msa_fexupr_w(a)   _mx128_vcvtesh(__ncnn_mxu2_interleave_h((v8i16)(a)))
#define __msa_fexdo_h(a, b) __ncnn_mxu2_fexdo_h((v4f32)(a), (v4f32)(b))

#endif // __mips_mxu2

#endif // MSA_MXU2_H
