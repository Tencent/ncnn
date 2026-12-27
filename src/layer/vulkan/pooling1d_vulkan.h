// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_POOLING1D_VULKAN_H
#define LAYER_POOLING1D_VULKAN_H

#include "pooling1d.h"

namespace ncnn {

class Pooling1D_vulkan : public Pooling1D
{
public:
    Pooling1D_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    using Pooling1D::forward;
    virtual int forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;

public:
    Pipeline* pipeline_pooling1d;
    Pipeline* pipeline_pooling1d_pack4;
    Pipeline* pipeline_pooling1d_global;
    Pipeline* pipeline_pooling1d_global_pack4;
};

} // namespace ncnn

#endif // LAYER_POOLING1D_VULKAN_H
