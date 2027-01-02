// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_MATMUL_VULKAN_H
#define LAYER_MATMUL_VULKAN_H

#include "matmul.h"

namespace ncnn {

class MatMul_vulkan : public MatMul
{
public:
    MatMul_vulkan();

    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    using MatMul::forward;
    virtual int forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const;

public:
    Pipeline* pipeline_matmul;
    Pipeline* pipeline_matmul_small;
    Pipeline* pipeline_matmul_cm;
    int coopmat_M;
    int coopmat_N;
    int coopmat_K;
    int coopmat_subgroup_size;
};

} // namespace ncnn

#endif // LAYER_MATMUL_VULKAN_H
