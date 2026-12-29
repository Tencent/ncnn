// Copyright 2023 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_MULTIHEADATTENTION_VULKAN_H
#define LAYER_MULTIHEADATTENTION_VULKAN_H

#include "multiheadattention.h"
#include "pipeline.h"

#include <memory>

namespace ncnn {

class MultiHeadAttention_vulkan : public MultiHeadAttention
{
public:
    MultiHeadAttention_vulkan();

    virtual int load_param(const ParamDict& pd);

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using MultiHeadAttention::forward;
    virtual int forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const;

protected:
    int create_or_grow_kvcache(const VkMat& cache, VkMat& new_cache, int new_seqlen, int num_kv_head, int head_dim, size_t elemsize, int elempack, VkCompute& cmd, const Option& opt) const;

    bool use_mha_kvcache_opt;

public:
    Layer* q_gemm;
    Layer* k_gemm;
    Layer* v_gemm;
    Layer* o_gemm;

    Layer* qk_softmax;

    // [0] pack1->pack1, [1] pack4->pack4, [2] pack1to4, [3] pack4to1
    std::unique_ptr<Pipeline> pipeline_multiheadattention_qk_cross[4];
    std::unique_ptr<Pipeline> pipeline_multiheadattention_qkv_cross[4];

    // [0] copy, [1] append (fused K+V), [2] qk, [3] qkv
    std::unique_ptr<Pipeline> pipeline_mha_kv[4];
};

} // namespace ncnn

#endif // LAYER_MULTIHEADATTENTION_VULKAN_H
