// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_EXPANDDIMS_VULKAN_H
#define LAYER_EXPANDDIMS_VULKAN_H

#include "expanddims.h"

namespace ncnn {

class ExpandDims_vulkan : public ExpandDims
{
public:
    ExpandDims_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    using ExpandDims::forward;
    virtual int forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;

public:
    Pipeline* pipeline_expanddims;
};

} // namespace ncnn

#endif // LAYER_EXPANDDIMS_VULKAN_H
