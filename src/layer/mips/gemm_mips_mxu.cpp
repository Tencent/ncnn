// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cpu.h"
#include "mat.h"
#include "mips_usability.h"

namespace ncnn {

#if NCNN_INT8
#include "gemm_int8.h"

void gemm_transB_packed_tile_int8_mxu(const Mat& AT_tile, const Mat& BT_tile, Mat& topT_tile, int i, int max_ii, int j, int max_jj, int k, int max_kk)
{
    gemm_transB_packed_tile_int8(AT_tile, BT_tile, topT_tile, i, max_ii, j, max_jj, k, max_kk);
}
#endif // NCNN_INT8

} // namespace ncnn
