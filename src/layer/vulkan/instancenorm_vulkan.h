// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INSTANCENORM_VULKAN_H
#define LAYER_INSTANCENORM_VULKAN_H

#include "instancenorm.h"

namespace ncnn {

class InstanceNorm_vulkan : public InstanceNorm
{
public:
    InstanceNorm_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using InstanceNorm::forward_inplace;
    virtual int forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const;

public:
    VkMat gamma_data_gpu;
    VkMat beta_data_gpu;

    Pipeline* pipeline_instancenorm;
    Pipeline* pipeline_instancenorm_reduce;
    Pipeline* pipeline_instancenorm_reduce_pack4;
    Pipeline* pipeline_instancenorm_pack4;
    Pipeline* pipeline_instancenorm_short_pack4;
    Pipeline* pipeline_instancenorm_short_pack1;
    Pipeline* pipeline_instancenorm_per_subgroup;
    Pipeline* pipeline_instancenorm_per_subgroup_pack4;
    Pipeline* pipeline_instancenorm_apply_stats;
    Pipeline* pipeline_instancenorm_apply_stats_pack4;
    Pipeline* pipeline_instancenorm_apply_stats_vec4;
};

} // namespace ncnn

#endif // LAYER_INSTANCENORM_VULKAN_H
