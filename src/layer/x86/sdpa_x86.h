// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_SDPA_X86_H
#define LAYER_SDPA_X86_H

#include "sdpa.h"

namespace ncnn {

class SDPA_x86 : public SDPA
{
public:
    SDPA_x86();

#if NCNN_INT8
    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);
#endif

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

protected:
    int create_or_grow_kvcache_packed(const Mat& cache, Mat& new_cache, const Mat& cur, int new_seqlen, const Option& opt) const;

#if NCNN_INT8
    int forward_int8(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, const Option& opt) const;

public:
    Layer* qk_gemm;
    Layer* qkv_gemm;

    Layer* qk_softmax;
#endif // NCNN_INT8
};

} // namespace ncnn

#endif // LAYER_SDPA_X86_H
