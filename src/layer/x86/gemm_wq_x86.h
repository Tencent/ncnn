// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GEMM_WQ_X86_H
#define LAYER_GEMM_WQ_X86_H

#include "layer/gemm_wq.h"

static inline void pack_B_tile_descales_x86(const Mat& B_scales, float* pd, int j, int max_jj, int weight_scale_type)
{
#if __AVX2__
    if (weight_scale_type == 0 && max_jj == 8)
    {
        __m256i _index = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(B_scales.w));
        const float* ptr = B_scales.row(j);
        for (int g = 0; g < B_scales.w; g++)
        {
            __m256 _scale = _mm256_i32gather_ps(ptr + g, _index, sizeof(float));
            _mm256_storeu_ps(pd, _mm256_div_ps(_mm256_set1_ps(1.f), _scale));
            pd += 8;
        }
        return;
    }
    if (weight_scale_type == 0 && max_jj == 4)
    {
        __m128i _index = _mm_mullo_epi32(_mm_setr_epi32(0, 1, 2, 3), _mm_set1_epi32(B_scales.w));
        const float* ptr = B_scales.row(j);
        for (int g = 0; g < B_scales.w; g++)
        {
            __m128 _scale = _mm_i32gather_ps(ptr + g, _index, sizeof(float));
            _mm_store_ps(pd, _mm_div_ps(_mm_set1_ps(1.f), _scale));
            pd += 4;
        }
        return;
    }
#endif // __AVX2__
    pack_B_tile_descales(B_scales, pd, j, max_jj, weight_scale_type);
}

#endif // LAYER_GEMM_WQ_X86_H
