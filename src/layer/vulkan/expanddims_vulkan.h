// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_EXPANDDIMS_VULKAN_H
#define LAYER_EXPANDDIMS_VULKAN_H

#include "expanddims.h"
#include "pipeline.h"

#include <memory>

namespace ncnn {

class ExpandDims_vulkan : public ExpandDims
{
public:
    ExpandDims_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    using ExpandDims::forward;
    virtual int forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;
    virtual int forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const;

public:
    std::unique_ptr<Pipeline> pipeline_expanddims;
    std::unique_ptr<Pipeline> pipeline_expanddims_int8;
};

} // namespace ncnn

#endif // LAYER_EXPANDDIMS_VULKAN_H
