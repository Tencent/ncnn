// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GROUPNORM_VULKAN_H
#define LAYER_GROUPNORM_VULKAN_H

#include "groupnorm.h"

namespace ncnn {

class GroupNorm_vulkan : public GroupNorm
{
public:
    GroupNorm_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using GroupNorm::forward_inplace;
    virtual int forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const;

public:
    VkMat gamma_data_gpu;
    VkMat beta_data_gpu;

    Pipeline* pipeline_groupnorm;
    Pipeline* pipeline_groupnorm_reduce[2];
    Pipeline* pipeline_groupnorm_reduce_pack4[2];
    Pipeline* pipeline_groupnorm_pack4;
    Pipeline* pipeline_groupnorm_tile_pack4[2];
    Pipeline* pipeline_groupnorm_apply_stats;
    Pipeline* pipeline_groupnorm_apply_stats_pack4;
    Pipeline* pipeline_groupnorm_apply_stats_vec4;
};

} // namespace ncnn

#endif // LAYER_GROUPNORM_VULKAN_H
