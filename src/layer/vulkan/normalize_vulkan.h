// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_NORMALIZE_VULKAN_H
#define LAYER_NORMALIZE_VULKAN_H

#include "normalize.h"
#include "pipeline.h"

#include <memory>

namespace ncnn {

class Normalize_vulkan : public Normalize
{
public:
    Normalize_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using Normalize::forward_inplace;
    virtual int forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const;

protected:
    int forward_legacy(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const;

public:
    VkMat scale_data_gpu;

    // fused pipeline for the configured across_spatial/across_channel mode, indexed by [elempack == 4]
    std::unique_ptr<Pipeline> pipeline_fused[2];

    // legacy fallback pipelines, indexed by [elempack == 4]
    std::unique_ptr<Pipeline> pipeline_normalize_reduce_sum4_fp16_to_fp32[2];
    std::unique_ptr<Pipeline> pipeline_normalize_reduce_sum4_fp32[2][2];
    std::unique_ptr<Pipeline> pipeline_normalize_coeffs[2];
    std::unique_ptr<Pipeline> pipeline_normalize_norm[2];

    int scale_term_cached;
    float scale_data_0_cached;
};

} // namespace ncnn

#endif // LAYER_NORMALIZE_VULKAN_H
