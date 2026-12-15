// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef MIPS_MXU2_FIX_H
#define MIPS_MXU2_FIX_H

#if __mips_mxu2
#include <mxu2.h>

// MSA is a source-level interface here; MXU2 never executes MSA instructions.
// Select this header before the compiler's <msa.h>.
#define v4i32_w v4i32

// MXU2 load/store offsets, like MSA offsets, are measured in bytes.
#define __msa_ld_b(p, i)    (v16i8) _mx128_lu1q((void*)(p), (i))
#define __msa_ld_h(p, i)    (v8i16) _mx128_lu1q((void*)(p), (i))
#define __msa_ld_w(p, i)    (v4i32) _mx128_lu1q((void*)(p), (i))
#define __msa_ld_d(p, i)    (v2i64) _mx128_lu1q((void*)(p), (i))
#define __msa_st_b(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))
#define __msa_st_h(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))
#define __msa_st_w(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))
#define __msa_st_d(v, p, i) _mx128_su1q((v16i8)(v), (void*)(p), (i))

#define __msa_fill_b _mx128_mfcpu_b
#define __msa_fill_h _mx128_mfcpu_h
#define __msa_fill_w _mx128_mfcpu_w
#define __msa_fill_d _mx128_mfcpu_d

#define __msa_addv_b               _mx128_add_b
#define __msa_addv_h               _mx128_add_h
#define __msa_addv_w               _mx128_add_w
#define __msa_addv_d               _mx128_add_d
#define __msa_subv_b               _mx128_sub_b
#define __msa_subv_h               _mx128_sub_h
#define __msa_subv_w               _mx128_sub_w
#define __msa_subv_d               _mx128_sub_d
#define __msa_mulv_b               _mx128_mul_b
#define __msa_mulv_h               _mx128_mul_h
#define __msa_mulv_w               _mx128_mul_w
#define __msa_mulv_d               _mx128_mul_d
#define __msa_maddv_b              _mx128_madd_b
#define __msa_maddv_h              _mx128_madd_h
#define __msa_maddv_w              _mx128_madd_w
#define __msa_maddv_d              _mx128_madd_d
#define __msa_msubv_b              _mx128_msub_b
#define __msa_msubv_h              _mx128_msub_h
#define __msa_msubv_w              _mx128_msub_w
#define __msa_msubv_d              _mx128_msub_d
#define __msa_max_s_h              _mx128_maxs_h
#define __msa_maxi_s_h(a, i)       _mx128_maxs_h((a), _mx128_mfcpu_h(i))
#define __msa_sat_s_h              _mx128_sats_h
#define __msa_sat_s_w              _mx128_sats_w
#define __msa_dotp_s_h             _mx128_dotps_h
#define __msa_dotp_s_w             _mx128_dotps_w
#define __msa_dpadd_s_w            _mx128_dadds_w

#define __msa_and_v(a, b)        (v16u8) _mx128_andv((v16i8)(a), (v16i8)(b))
#define __msa_or_v(a, b)         (v16u8) _mx128_orv((v16i8)(a), (v16i8)(b))
#define __msa_xor_v(a, b)        (v16u8) _mx128_xorv((v16i8)(a), (v16i8)(b))
#define __msa_bsel_v(mask, a, b) (v16u8) _mx128_bselv((v16i8)(a), (v16i8)(b), (v16i8)(mask))
#define __msa_bclri_w(a, i)      (v4u32) _mx128_andv((v16i8)(a), (v16i8)_mx128_mfcpu_w(~(1u << (i))))
#define __msa_bnegi_w(a, i)      (v4u32) _mx128_xorv((v16i8)(a), (v16i8)_mx128_mfcpu_w(1u << (i)))

#define __msa_binsli_w(a, b, i)  (v4u32) _mx128_bselv((v16i8)(a), (v16i8)(b), (v16i8)_mx128_mfcpu_w(~0u << (31 - (i))))

#define __msa_ceqi_w(a, i)   _mx128_ceq_w((a), _mx128_mfcpu_w(i))
#define __msa_clti_s_b(a, i) _mx128_clts_b((a), _mx128_mfcpu_b(i))
#define __msa_clti_s_h(a, i) _mx128_clts_h((a), _mx128_mfcpu_h(i))

#define __msa_sll_h   _mx128_sll_h
#define __msa_sll_w   _mx128_sll_w
#define __msa_slli_h  _mx128_slli_h
#define __msa_slli_w  _mx128_slli_w
#define __msa_srl_h   _mx128_srl_h
#define __msa_srl_w   _mx128_srl_w
#define __msa_srli_h  _mx128_srli_h
#define __msa_srli_w  _mx128_srli_w
#define __msa_srlri_w _mx128_srlri_w
#define __msa_srai_b  _mx128_srai_b
#define __msa_srai_h  _mx128_srai_h
#define __msa_srai_w  _mx128_srai_w

#define __msa_ffint_s_w    _mx128_vcvtssw
#define __msa_ftint_s_w    _mx128_vcvtsws
#define __msa_ftrunc_s_w   _mx128_vtruncsws
#define __msa_fadd_w       _mx128_fadd_w
#define __msa_fsub_w       _mx128_fsub_w
#define __msa_fmul_w       _mx128_fmul_w
#define __msa_fdiv_w       _mx128_fdiv_w
#define __msa_fmax_w       _mx128_fmax_w
#define __msa_fmin_w       _mx128_fmin_w
#define __msa_fsqrt_w      _mx128_fsqrt_w
#define __msa_fmadd_w      _mx128_fmadd_w
#define __msa_fmadd_d      _mx128_fmadd_d
#define __msa_fmsub_w      _mx128_fmsub_w
#define __msa_fmsub_d      _mx128_fmsub_d
#define __msa_fclt_w       _mx128_fclt_w
#define __msa_fcle_w       _mx128_fcle_w
#define __msa_fceq_w       _mx128_fceq_w
#define __msa_fslt_w       _mx128_fclt_w
#define __msa_fsle_w       _mx128_fcle_w
#define __msa_frint_w(a)   (v4f32) _mx128_vcvtrws(a)
#define __msa_frcp_w(a)    _mx128_fdiv_w(_mx128_mffpu_w(1.f), (a))
#define __msa_frsqrt_w(a)  _mx128_fdiv_w(_mx128_mffpu_w(1.f), _mx128_fsqrt_w(a))
#define __msa_fcne_w(a, b) (v4i32) _mx128_andv((v16i8)_mx128_fcor_w((a), (b)), _mx128_norv((v16i8)_mx128_fceq_w((a), (b)), (v16i8)_mx128_fceq_w((a), (b))))

#define __msa_insert_h(v, i, val) _mx128_insfcpu_h((v), (i), (val))
#define __msa_insert_w(v, i, val) _mx128_insfcpu_w((v), (i), (val))
#define __msa_copy_s_h(v, i)      _mx128_mtcpus_h((v), (i))
#define __msa_copy_s_w(v, i)      _mx128_mtcpus_w((v), (i))
#define __msa_copy_s_d(v, i)      _mx128_mtcpus_d((v), (i))
#define __msa_splati_w(v, i)      _mx128_repi_w((v), (i))

// shufv selects byte i from b with 2*i and from a with 2*i+1.
#define __msa_ilvr_b(a, b)  (v16i8) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})
#define __msa_ilvr_h(a, b)  (v8i16) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15})
#define __msa_ilvr_w(a, b)  (v4i32) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15})
#define __msa_ilvr_d(a, b)  (v2i64) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15})
#define __msa_ilvl_b(a, b)  (v16i8) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31})
#define __msa_ilvl_h(a, b)  (v8i16) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 17, 19, 20, 22, 21, 23, 24, 26, 25, 27, 28, 30, 29, 31})
#define __msa_ilvl_w(a, b)  (v4i32) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 20, 22, 17, 19, 21, 23, 24, 26, 28, 30, 25, 27, 29, 31})
#define __msa_ilvl_d(a, b)  (v2i64) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31})
#define __msa_ilvev_b(a, b) (v16i8) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29})
#define __msa_ilvev_h(a, b) (v8i16) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 1, 3, 8, 10, 9, 11, 16, 18, 17, 19, 24, 26, 25, 27})
#define __msa_ilvev_w(a, b) (v4i32) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 1, 3, 5, 7, 16, 18, 20, 22, 17, 19, 21, 23})
#define __msa_ilvev_d(a, b) (v2i64) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15})
#define __msa_ilvod_b(a, b) (v16i8) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31})
#define __msa_ilvod_h(a, b) (v8i16) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){4, 6, 5, 7, 12, 14, 13, 15, 20, 22, 21, 23, 28, 30, 29, 31})
#define __msa_ilvod_w(a, b) (v4i32) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){8, 10, 12, 14, 9, 11, 13, 15, 24, 26, 28, 30, 25, 27, 29, 31})
#define __msa_ilvod_d(a, b) (v2i64) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31})
#define __msa_pckev_b(a, b) (v16i8) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29})
#define __msa_pckev_h(a, b) (v8i16) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 8, 10, 16, 18, 24, 26, 1, 3, 9, 11, 17, 19, 25, 27})
#define __msa_pckev_w(a, b) (v4i32) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 16, 18, 20, 22, 1, 3, 5, 7, 17, 19, 21, 23})
#define __msa_pckev_d(a, b) (v2i64) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15})
#define __msa_pckod_b(a, b) (v16i8) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31})
#define __msa_pckod_h(a, b) (v8i16) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){4, 6, 12, 14, 20, 22, 28, 30, 5, 7, 13, 15, 21, 23, 29, 31})
#define __msa_pckod_w(a, b) (v4i32) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){8, 10, 12, 14, 24, 26, 28, 30, 9, 11, 13, 15, 25, 27, 29, 31})
#define __msa_pckod_d(a, b) (v2i64) _mx128_shufv((v16i8)(a), (v16i8)(b), (v16i8){16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31})

template<int imm>
static inline v4i32 ncnn_mxu2_shf_w(v4i32 a)
{
    const int x = (imm & 3) * 8;
    const int y = ((imm >> 2) & 3) * 8;
    const int z = ((imm >> 4) & 3) * 8;
    const int w = ((imm >> 6) & 3) * 8;
    const v16i8 mask = {x, x + 2, x + 4, x + 6, y, y + 2, y + 4, y + 6, z, z + 2, z + 4, z + 6, w, w + 2, w + 4, w + 6};
    return (v4i32)_mx128_shufv((v16i8)a, (v16i8)a, mask);
}
#define __msa_shf_w(a, imm) ncnn_mxu2_shf_w<imm>((v4i32)(a))

template<int imm>
static inline v8i16 ncnn_mxu2_shf_h(v8i16 a)
{
    const int x = (imm & 3) * 4;
    const int y = ((imm >> 2) & 3) * 4;
    const int z = ((imm >> 4) & 3) * 4;
    const int w = ((imm >> 6) & 3) * 4;
    const v16i8 mask = {x, x + 2, y, y + 2, z, z + 2, w, w + 2, x + 16, x + 18, y + 16, y + 18, z + 16, z + 18, w + 16, w + 18};
    return (v8i16)_mx128_shufv((v16i8)a, (v16i8)a, mask);
}
#define __msa_shf_h(a, imm) ncnn_mxu2_shf_h<imm>((v8i16)(a))

static inline v16i8 ncnn_mxu2_sldi_b(v16i8 a, v16i8 b, int shift)
{
    const v16i8 index = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
    const v16i8 offset = index + (signed char)(shift * 2);
    return _mx128_shufv(a, b, offset | (offset >> 5));
}
#define __msa_sldi_b(a, b, shift) ncnn_mxu2_sldi_b((v16i8)(a), (v16i8)(b), (shift))

static inline v4i32 ncnn_mxu2_vshf_w(v4i32 mask, v4i32 a, v4i32 b)
{
    v4i32 r;
    for (int i = 0; i < 4; i++)
    {
        unsigned int j = (unsigned int)mask[i] & 7u;
        r[i] = (mask[i] & 0xc0) ? 0 : j < 4 ? b[j] : a[j - 4];
    }
    return r;
}
#define __msa_vshf_w(mask, a, b) ncnn_mxu2_vshf_w((v4i32)(mask), (v4i32)(a), (v4i32)(b))

static inline v8i16 ncnn_mxu2_vshf_h(v8i16 mask, v8i16 a, v8i16 b)
{
    v8i16 r;
    for (int i = 0; i < 8; i++)
    {
        unsigned int j = (unsigned short)mask[i] & 15u;
        r[i] = (mask[i] & 0xc0) ? 0 : j < 8 ? b[j] : a[j - 8];
    }
    return r;
}
#define __msa_vshf_h(mask, a, b) ncnn_mxu2_vshf_h((v8i16)(mask), (v8i16)(a), (v8i16)(b))

// MXU2 converts even and odd halfwords, MSA converts the low and high halves.
static inline v8i16 ncnn_mxu2_interleave_h(v8i16 a)
{
    const v16i8 mask = {0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30};
    return (v8i16)_mx128_shufv((v16i8)a, (v16i8)a, mask);
}

static inline v8i16 ncnn_mxu2_fexdo_h(v4f32 a, v4f32 b)
{
    v8i16 h = _mx128_vcvths(a, b);
    const v16i8 mask = {0, 2, 8, 10, 16, 18, 24, 26, 4, 6, 12, 14, 20, 22, 28, 30};
    return (v8i16)_mx128_shufv((v16i8)h, (v16i8)h, mask);
}

#define __msa_fexupl_w(a)   _mx128_vcvtosh(ncnn_mxu2_interleave_h((v8i16)(a)))
#define __msa_fexupr_w(a)   _mx128_vcvtesh(ncnn_mxu2_interleave_h((v8i16)(a)))
#define __msa_fexdo_h(a, b) ncnn_mxu2_fexdo_h((v4f32)(a), (v4f32)(b))

#endif // __mips_mxu2

#endif // MIPS_MXU2_FIX_H
