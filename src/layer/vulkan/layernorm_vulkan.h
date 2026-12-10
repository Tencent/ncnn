// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_LAYERNORM_VULKAN_H
#define LAYER_LAYERNORM_VULKAN_H

#include "layernorm.h"

namespace ncnn {

class LayerNorm_vulkan : public LayerNorm
{
public:
    LayerNorm_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using LayerNorm::forward_inplace;
    virtual int forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const;

public:
    VkMat gamma_data_gpu;
    VkMat beta_data_gpu;

    Pipeline* pipeline_layernorm;
    Pipeline* pipeline_layernorm_reduce[3];
    Pipeline* pipeline_layernorm_reduce_pack4[3];
    Pipeline* pipeline_layernorm_reduce_vec4[3];
    Pipeline* pipeline_layernorm_pack4;
    Pipeline* pipeline_layernorm_short_pack4;
};

} // namespace ncnn

#endif // LAYER_LAYERNORM_VULKAN_H
