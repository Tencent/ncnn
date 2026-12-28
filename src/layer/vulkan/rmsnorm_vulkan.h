// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_RMSNORM_VULKAN_H
#define LAYER_RMSNORM_VULKAN_H

#include "rmsnorm.h"
#include "pipeline.h"

#include <memory>

namespace ncnn {

class RMSNorm_vulkan : public RMSNorm
{
public:
    RMSNorm_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using RMSNorm::forward_inplace;
    virtual int forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const;

public:
    VkMat gamma_data_gpu;

    // single-pass pipelines indexed by [elempack == 4]
    std::unique_ptr<Pipeline> pipeline_rmsnorm[2];
    std::unique_ptr<Pipeline> pipeline_rmsnorm_cached[2];
    // 2-stage reduce pipelines indexed by [elempack == 4][stage]
    std::unique_ptr<Pipeline> pipeline_rmsnorm_reduce[2][2];
    // register-cache bucket (0, 4, 8, 16 or 32) compiled for each elempack
    int cached_k[2];

protected:
    bool use_subgroup_pipeline;
    int single_local_size_x;
    int reduce_size_x;
};

} // namespace ncnn

#endif // LAYER_RMSNORM_VULKAN_H
