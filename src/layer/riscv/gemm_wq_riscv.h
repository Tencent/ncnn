// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GEMM_WQ_RISCV_H
#define LAYER_GEMM_WQ_RISCV_H

#include "layer/gemm_wq.h"

static inline void pack_B_tile_descales_riscv(const Mat& B_scales, float* pd, int j, int max_jj, int weight_scale_type)
{
#if __riscv_vector
    if (weight_scale_type == 0 && max_jj >= 4 && max_jj <= (int)csrr_vlenb() / 4)
    {
        const size_t vl = __riscv_vsetvl_e32m1(max_jj);
        const float* ptr = B_scales.row(j);
        for (int g = 0; g < B_scales.w; g++)
        {
            vfloat32m1_t _scale = __riscv_vlse32_v_f32m1(ptr + g, (ptrdiff_t)B_scales.w * sizeof(float), vl);
            __riscv_vse32_v_f32m1(pd, __riscv_vfrdiv_vf_f32m1(_scale, 1.f, vl), vl);
            pd += max_jj;
        }
        return;
    }
#endif // __riscv_vector
    pack_B_tile_descales(B_scales, pd, j, max_jj, weight_scale_type);
}

#endif // LAYER_GEMM_WQ_RISCV_H
