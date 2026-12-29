// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_arm.h"

#include <float.h>

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#include "sdpa_attention.h"
#include "sdpa_attention_fp16s.h"

int sdpa_attention_fp16s_asimdhp(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, bool packed_key, const Option& opt)
{
    const float _scale = scale == 0.f ? 1.f / sqrtf(query.w) : scale;

    const int head_dim = query.w;
    const int value_dim = value.w;
    const int num_heads_per_group = query.c / key.c;
    const int rows = num_heads_per_group * query.h;
    const int TILE_M = rows == 1 ? 1 : rows == 2 ? 2 : 4;
    const int nn_i = (rows + TILE_M - 1) / TILE_M;
    const int num_tasks = key.c * nn_i;
    const int nT = query.h == 1 ? sdpa_get_num_threads(opt.num_threads, num_tasks) : std::min(opt.num_threads, num_tasks);
    const int num_workspaces = std::min(nT, num_tasks);
    const int TILE_N = sdpa_get_optimal_tile_n(value_dim, key.h, 2);

    // scaled query, scores and output accumulator
    Mat workspace(TILE_M * (head_dim + TILE_N + value_dim), 1, num_workspaces, 4u, opt.workspace_allocator);
    if (workspace.empty())
        return -100;

    if (num_tasks == 1)
    {
        sdpa_attention_tile_fp16s(query, key.channel(0), value.channel(0), attn_mask_blob, top_blob, _scale, packed_key, 0, 0, rows, TILE_N, workspace);
        return 0;
    }

    #pragma omp parallel for num_threads(nT)
    for (int task_id = 0; task_id < num_tasks; task_id++)
    {
        const int g = task_id / nn_i;
        const int i = task_id % nn_i * TILE_M;
        const int max_ii = std::min(rows - i, TILE_M);

        float* qbuf = workspace.channel(num_tasks <= nT ? task_id : get_omp_thread_num());
        sdpa_attention_tile_fp16s(query, key.channel(g), value.channel(g), attn_mask_blob, top_blob, _scale, packed_key, g * num_heads_per_group, i, max_ii, TILE_N, qbuf);
    }

    return 0;
}
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

} // namespace ncnn
