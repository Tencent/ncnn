// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_SDPA_ARM_H
#define LAYER_SDPA_ARM_H

#include "sdpa.h"

namespace ncnn {

class SDPA_arm : public SDPA
{
public:
    SDPA_arm();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

#if NCNN_ARM82
protected:
    int forward_fp16s(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, bool packed_key, const Option& opt) const;
#endif // NCNN_ARM82

public:
    Layer* qk_gemm;
    Layer* qkv_gemm;
    Layer* qk_softmax;
};

} // namespace ncnn

#endif // LAYER_SDPA_ARM_H
