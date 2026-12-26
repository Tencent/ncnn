// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_DECONVOLUTIONDEPTHWISE1D_VULKAN_H
#define LAYER_DECONVOLUTIONDEPTHWISE1D_VULKAN_H

#include "deconvolutiondepthwise1d.h"

namespace ncnn {

class DeconvolutionDepthWise1D_vulkan : public DeconvolutionDepthWise1D
{
public:
    DeconvolutionDepthWise1D_vulkan();

    virtual int load_param(const ParamDict& pd);

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using DeconvolutionDepthWise1D::forward;
    virtual int forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;

public:
    Mat weight_data_packed;

    VkMat weight_data_gpu;
    VkMat bias_data_gpu;

    Pipeline* pipeline_deconvolutiondepthwise1d;
    int out_elempack_g;
};

} // namespace ncnn

#endif // LAYER_DECONVOLUTIONDEPTHWISE1D_VULKAN_H
