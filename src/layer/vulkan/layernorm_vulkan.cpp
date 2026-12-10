// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "layernorm_vulkan.h"

#include "layer_shader_type.h"
#include "normalization_tiled.h"

namespace ncnn {

LayerNorm_vulkan::LayerNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_layernorm = 0;
    pipeline_normalization_tiled = 0;
    pipeline_layernorm_pack4 = 0;
}

int LayerNorm_vulkan::create_pipeline(const Option& opt)
{
    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool use_subgroup_ops = opt.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                  && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops;

    Option opt_pipeline = opt;
    opt_pipeline.use_subgroup_ops = use_subgroup_ops;

    // the affine extent belongs to the model. Choose enough lanes for its
    // weights, then let each invocation traverse the runtime extent
    int local_size_x = std::min(std::max(subgroup_size, 8), 128);
    const bool legacy_adreno = vkdev->info.vendor_id() == 0x5143 && !vkdev->info.queryMaintenance4Features().maintenance4;
    // older Adreno drivers can produce incorrect cross-subgroup sums
    if (!legacy_adreno || !use_subgroup_ops)
    {
        while (local_size_x < affine_size && local_size_x < 128)
            local_size_x = std::min(local_size_x * 2, 128);
    }

    // the emulated limit assumes full subgroups and cannot bound shared memory indexing
    const uint32_t max_subgroups = vkdev->info.support_subgroup_size_control() ? vkdev->info.max_compute_workgroup_subgroups() : 0;

    {
        pipeline_layernorm = new Pipeline(vkdev);
        pipeline_layernorm->set_local_size_xyz(local_size_x, 1, 1);

        std::vector<vk_specialization_type> specializations(use_subgroup_ops ? 4 : 3);
        specializations[0].i = affine;
        specializations[1].f = eps;
        specializations[2].i = pipeline_layernorm->local_size_x();
        if (use_subgroup_ops)
            specializations[3].i = max_subgroups ? std::min(max_subgroups, pipeline_layernorm->local_size_x()) : pipeline_layernorm->local_size_x();

        int ret = pipeline_layernorm->create(LayerShaderType::layernorm, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    {
        pipeline_layernorm_pack4 = new Pipeline(vkdev);
        pipeline_layernorm_pack4->set_local_size_xyz(local_size_x, 1, 1);

        std::vector<vk_specialization_type> specializations(use_subgroup_ops ? 5 : 3);
        specializations[0].i = affine;
        specializations[1].f = eps;
        specializations[2].i = pipeline_layernorm_pack4->local_size_x();
        if (use_subgroup_ops)
        {
            specializations[3].i = max_subgroups ? std::min(max_subgroups, pipeline_layernorm_pack4->local_size_x()) : pipeline_layernorm_pack4->local_size_x();
            // broadcast one vector result when repeated shared-memory loads cost more
            specializations[4].i = vkdev->info.prefer_shader_local_memory() ? 1 : 0;
        }

        int ret = pipeline_layernorm_pack4->create(LayerShaderType::layernorm_pack4, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    return create_normalization_tiled(pipeline_normalization_tiled, vkdev, opt, TiledLayerNorm, affine, eps);
}

int LayerNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_normalization_tiled;
    pipeline_normalization_tiled = 0;

    delete pipeline_layernorm;
    pipeline_layernorm = 0;

    delete pipeline_layernorm_pack4;
    pipeline_layernorm_pack4 = 0;

    return 0;
}

int LayerNorm_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (affine == 0)
        return 0;

    cmd.record_upload(gamma_data, gamma_data_gpu, opt);

    cmd.record_upload(beta_data, beta_data_gpu, opt);

    return 0;
}

int LayerNorm_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    // treat 1d blob as unpacked layout
    const int dims = bottom_top_blob.dims;
    const int w = dims == 1 ? bottom_top_blob.w * bottom_top_blob.elempack : bottom_top_blob.w;
    const int h = bottom_top_blob.h * bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const int elempack = dims == 1 ? 1 : bottom_top_blob.elempack;
    const size_t cstep = dims == 1 ? bottom_top_blob.cstep * bottom_top_blob.elempack : bottom_top_blob.cstep;

    if (affine_size == 0 || bottom_top_blob.empty())
        return 0;

    int group_size;
    int num_groups_per_channel;
    if (dims == 1)
    {
        // (w)
        group_size = w;
        num_groups_per_channel = 1;
    }
    else if (dims == 2)
    {
        // (w, h)
        group_size = w;
        num_groups_per_channel = h;
    }
    else
    {
        if (affine_size == w)
        {
            group_size = w;
            num_groups_per_channel = h;
        }
        else if (dims == 4 && affine_size == w * bottom_top_blob.h)
        {
            group_size = affine_size;
            num_groups_per_channel = bottom_top_blob.d;
        }
        else
        {
            group_size = w * h;
            num_groups_per_channel = 1;
        }
    }

    if (elempack == 1 && record_normalization_tiled(pipeline_normalization_tiled, vkdev, bottom_top_blob, gamma_data_gpu, beta_data_gpu, group_size,
                                                  (int)cstep, num_groups_per_channel * channels, num_groups_per_channel, 1, cmd, opt))
        return 0;

    const Pipeline* pipeline = elempack == 4 ? pipeline_layernorm_pack4 : pipeline_layernorm;

    std::vector<VkMat> bindings(3);
    bindings[0] = bottom_top_blob;
    bindings[1] = gamma_data_gpu;
    bindings[2] = beta_data_gpu;

    std::vector<vk_constant_type> constants(2);
    constants[0].i = group_size;
    constants[1].i = (int)cstep;

    VkMat dispatcher;
    dispatcher.w = pipeline->local_size_x();
    dispatcher.h = num_groups_per_channel;
    dispatcher.c = channels;

    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
