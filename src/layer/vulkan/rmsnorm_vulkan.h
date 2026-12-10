// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_RMSNORM_VULKAN_H
#define LAYER_RMSNORM_VULKAN_H

#include "rmsnorm.h"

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

    Pipeline* pipeline_rmsnorm;
    Pipeline* pipeline_rmsnorm_reduce[3];
    Pipeline* pipeline_rmsnorm_reduce_pack4[3];
    Pipeline* pipeline_rmsnorm_reduce_vec4[3];
    Pipeline* pipeline_rmsnorm_pack4;
    Pipeline* pipeline_rmsnorm_short_pack4;
    Pipeline* pipeline_rmsnorm_cached;
    Pipeline* pipeline_rmsnorm_cached_pack4;
};

} // namespace ncnn

#endif // LAYER_RMSNORM_VULKAN_H
