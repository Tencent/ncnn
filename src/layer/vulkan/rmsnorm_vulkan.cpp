// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_vulkan.h"
#include "layer_shader_type.h"
#include "normalization_tiled.h"

namespace ncnn {

RMSNorm_vulkan::RMSNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_rmsnorm = 0;
    pipeline_normalization_tiled = 0;
    pipeline_rmsnorm_pack4 = 0;
    pipeline_rmsnorm_cached = 0;
    pipeline_rmsnorm_cached_pack4 = 0;
}

int RMSNorm_vulkan::create_pipeline(const Option& opt)
{
    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool use_subgroup_ops = opt.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                  && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops;

    Option opt_pipeline = opt;
    opt_pipeline.use_subgroup_ops = use_subgroup_ops;

    int local_size_x = subgroup_size;
    if (!use_subgroup_ops)
    {
        local_size_x = std::min(std::max(subgroup_size, 8), 128);
        while (local_size_x < affine_size && local_size_x < 128)
            local_size_x = std::min(local_size_x * 2, 128);
    }

    std::vector<vk_specialization_type> specializations(4);
    specializations[0].i = affine;
    specializations[1].f = eps;
    specializations[2].i = 0;

    pipeline_rmsnorm = new Pipeline(vkdev);
    if (use_subgroup_ops)
        pipeline_rmsnorm->set_subgroup_size(subgroup_size);
    pipeline_rmsnorm->set_local_size_xyz(local_size_x, 1, 1);
    specializations[3].i = pipeline_rmsnorm->local_size_x();
    int ret = pipeline_rmsnorm->create(LayerShaderType::rmsnorm, opt_pipeline, specializations);
    if (ret != 0)
        return ret;

    pipeline_rmsnorm_pack4 = new Pipeline(vkdev);
    if (use_subgroup_ops)
        pipeline_rmsnorm_pack4->set_subgroup_size(subgroup_size);
    pipeline_rmsnorm_pack4->set_local_size_xyz(local_size_x, 1, 1);
    specializations[3].i = pipeline_rmsnorm_pack4->local_size_x();
    ret = pipeline_rmsnorm_pack4->create(LayerShaderType::rmsnorm_pack4, opt_pipeline, specializations);
    if (ret != 0)
        return ret;

    specializations[2].i = 1;

    pipeline_rmsnorm_cached = new Pipeline(vkdev);
    if (use_subgroup_ops)
        pipeline_rmsnorm_cached->set_subgroup_size(subgroup_size);
    pipeline_rmsnorm_cached->set_local_size_xyz(local_size_x, 1, 1);
    specializations[3].i = pipeline_rmsnorm_cached->local_size_x();
    ret = pipeline_rmsnorm_cached->create(LayerShaderType::rmsnorm, opt_pipeline, specializations);
    if (ret != 0)
        return ret;

    pipeline_rmsnorm_cached_pack4 = new Pipeline(vkdev);
    if (use_subgroup_ops)
        pipeline_rmsnorm_cached_pack4->set_subgroup_size(subgroup_size);
    pipeline_rmsnorm_cached_pack4->set_local_size_xyz(local_size_x, 1, 1);
    specializations[3].i = pipeline_rmsnorm_cached_pack4->local_size_x();
    ret = pipeline_rmsnorm_cached_pack4->create(LayerShaderType::rmsnorm_pack4, opt_pipeline, specializations);
    if (ret != 0)
        return ret;

    return create_normalization_tiled(pipeline_normalization_tiled, vkdev, opt, TiledRMSNorm, affine, eps);
}

int RMSNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_normalization_tiled;
    pipeline_normalization_tiled = 0;

    delete pipeline_rmsnorm;
    pipeline_rmsnorm = 0;

    delete pipeline_rmsnorm_pack4;
    pipeline_rmsnorm_pack4 = 0;

    delete pipeline_rmsnorm_cached;
    pipeline_rmsnorm_cached = 0;

    delete pipeline_rmsnorm_cached_pack4;
    pipeline_rmsnorm_cached_pack4 = 0;

    return 0;
}

int RMSNorm_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (affine == 0) return 0;
    cmd.record_upload(gamma_data, gamma_data_gpu, opt);
    return 0;
}

int RMSNorm_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    // Same 1D unpacking logic and cstep/elempack handling as LayerNorm (see LN for reference).
    const int dims = bottom_top_blob.dims;
    const int w = dims == 1 ? bottom_top_blob.w * bottom_top_blob.elempack : bottom_top_blob.w;
    const int h = bottom_top_blob.h * bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const int elempack = dims == 1 ? 1 : bottom_top_blob.elempack;
    const size_t cstep = dims == 1 ? bottom_top_blob.cstep * bottom_top_blob.elempack : bottom_top_blob.cstep;

    if (affine_size == 0 || bottom_top_blob.empty())
        return 0;

    int group_size = 0;
    int num_groups_per_channel = 0;

    if (dims == 1)
    {
        group_size = w;
        num_groups_per_channel = 1;
    }
    else if (dims == 2)
    {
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

    if (elempack == 1 && record_normalization_tiled(pipeline_normalization_tiled, vkdev, bottom_top_blob, gamma_data_gpu, VkMat(), group_size,
                                                  (int)cstep, num_groups_per_channel * channels, num_groups_per_channel, 1, cmd, opt))
        return 0;

    const Pipeline* pipeline = elempack == 4 ? pipeline_rmsnorm_pack4 : pipeline_rmsnorm;
    const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    // cache a row when two loads per lane cover its complete storage words
    const int values_per_word = packed_words ? 2 : 1;
    const int values_per_lane = 2 * values_per_word;
    if (group_size <= (int)pipeline->local_size_x() * values_per_lane && group_size >= values_per_word)
        pipeline = elempack == 4 ? pipeline_rmsnorm_cached_pack4 : pipeline_rmsnorm_cached;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_top_blob;
    bindings[1] = gamma_data_gpu;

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
