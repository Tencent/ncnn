// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Scale_vulkan::Scale_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_scale = 0;
    pipeline_scale_pack4 = 0;
}

int Scale_vulkan::create_pipeline(const Option& opt)
{
    // shape dims and extents come from runtime push constants; keep pipeline set shape-independent
    const int scale_spec = scale_data_size == -233 ? 0 : bias_term;

    std::vector<vk_specialization_type> specializations(1 + 5);
    specializations[0].i = scale_spec;
    for (int i = 1; i < 6; i++)
        specializations[i].i = 0;

    // pack1
    pipeline_scale = new Pipeline(vkdev);
    pipeline_scale->set_optimal_local_size_xyz(32, 1, 1);
    pipeline_scale->create(LayerShaderType::scale, opt, specializations);

    // pack4
    pipeline_scale_pack4 = new Pipeline(vkdev);
    pipeline_scale_pack4->set_optimal_local_size_xyz(32, 1, 1);
    pipeline_scale_pack4->create(LayerShaderType::scale_pack4, opt, specializations);

    return 0;
}

int Scale_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_scale;
    pipeline_scale = 0;

    delete pipeline_scale_pack4;
    pipeline_scale_pack4 = 0;

    return 0;
}

int Scale_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (scale_data_size == -233)
        return 0;

    cmd.record_upload(scale_data, scale_data_gpu, opt);

    if (bias_term)
    {
        cmd.record_upload(bias_data, bias_data_gpu, opt);
    }

    if (opt.lightmode)
    {
        scale_data.release();
        bias_data.release();
    }

    return 0;
}

int Scale_vulkan::forward_inplace(std::vector<VkMat>& bottom_top_blobs, VkCompute& cmd, const Option& /*opt*/) const
{
    VkMat& bottom_top_blob = bottom_top_blobs[0];
    const VkMat& scale_blob = bottom_top_blobs[1];

    int elempack = bottom_top_blob.elempack;

    std::vector<VkMat> bindings(3);
    bindings[0] = bottom_top_blob;
    bindings[1] = scale_blob;
    bindings[2] = bias_data_gpu;

    std::vector<vk_constant_type> constants(5);
    constants[0].i = std::min(3, bottom_top_blob.dims);
    constants[1].i = bottom_top_blob.w;
    constants[2].i = bottom_top_blob.h * bottom_top_blob.d;
    constants[3].i = bottom_top_blob.c;
    constants[4].i = bottom_top_blob.cstep;

    const Pipeline* pipeline = elempack == 4 ? pipeline_scale_pack4 : pipeline_scale;

    cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);

    return 0;
}

int Scale_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    std::vector<VkMat> bottom_top_blobs(2);
    bottom_top_blobs[0] = bottom_top_blob;
    bottom_top_blobs[1] = scale_data_gpu;

    return forward_inplace(bottom_top_blobs, cmd, opt);
}

} // namespace ncnn
