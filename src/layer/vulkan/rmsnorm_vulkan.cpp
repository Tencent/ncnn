// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

RMSNorm_vulkan::RMSNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_rmsnorm = 0;
    pipeline_rmsnorm_reduce = 0;
    pipeline_rmsnorm_reduce_pack4 = 0;
    pipeline_rmsnorm_reduce_vec4 = 0;
    pipeline_rmsnorm_pack4 = 0;
    pipeline_rmsnorm_short_pack4 = 0;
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

    if (!use_subgroup_ops)
    {
        specializations[2].i = 0;
        specializations[3].i = 1;

        pipeline_rmsnorm_short_pack4 = new Pipeline(vkdev);
        pipeline_rmsnorm_short_pack4->set_optimal_local_size_xyz(1, subgroup_size, 1);
        ret = pipeline_rmsnorm_short_pack4->create(LayerShaderType::rmsnorm_pack4, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    const int reduce_size_x = vkdev->info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, subgroup_size));
    {
        std::vector<vk_specialization_type> specializations(3);
        specializations[0].i = affine;
        specializations[1].f = eps;

        pipeline_rmsnorm_reduce = new Pipeline(vkdev);
        pipeline_rmsnorm_reduce->set_local_size_xyz(reduce_size_x, 1, 1);
        specializations[2].i = pipeline_rmsnorm_reduce->local_size_x();
        ret = pipeline_rmsnorm_reduce->create(LayerShaderType::rmsnorm_reduce, opt, specializations);
        if (ret != 0)
            return ret;
    }
    {
        std::vector<vk_specialization_type> specializations(4);
        specializations[0].i = affine;
        specializations[1].f = eps;
        specializations[3].i = 0;

        pipeline_rmsnorm_reduce_pack4 = new Pipeline(vkdev);
        pipeline_rmsnorm_reduce_pack4->set_local_size_xyz(reduce_size_x, 1, 1);
        specializations[2].i = pipeline_rmsnorm_reduce_pack4->local_size_x();
        ret = pipeline_rmsnorm_reduce_pack4->create(LayerShaderType::rmsnorm_reduce_pack4, opt, specializations);
        if (ret != 0)
            return ret;
    }
    {
        std::vector<vk_specialization_type> specializations(4);
        specializations[0].i = affine;
        specializations[1].f = eps;
        specializations[3].i = 1;

        pipeline_rmsnorm_reduce_vec4 = new Pipeline(vkdev);
        pipeline_rmsnorm_reduce_vec4->set_local_size_xyz(reduce_size_x, 1, 1);
        specializations[2].i = pipeline_rmsnorm_reduce_vec4->local_size_x();
        ret = pipeline_rmsnorm_reduce_vec4->create(LayerShaderType::rmsnorm_reduce_pack4, opt, specializations);
        if (ret != 0)
            return ret;
    }

    return 0;
}

int RMSNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_rmsnorm_reduce;
    pipeline_rmsnorm_reduce = 0;

    delete pipeline_rmsnorm_reduce_pack4;
    pipeline_rmsnorm_reduce_pack4 = 0;

    delete pipeline_rmsnorm_reduce_vec4;
    pipeline_rmsnorm_reduce_vec4 = 0;

    delete pipeline_rmsnorm;
    pipeline_rmsnorm = 0;

    delete pipeline_rmsnorm_short_pack4;
    pipeline_rmsnorm_short_pack4 = 0;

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
    if (affine == 0)
        return 0;

    cmd.record_upload(gamma_data, gamma_data_gpu, opt);

    return 0;
}

int RMSNorm_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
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

    const Pipeline* pipeline_reduce = elempack == 4 ? pipeline_rmsnorm_reduce_pack4 : pipeline_rmsnorm_reduce;
    const int tile_size = pipeline_reduce->local_size_x() * 8;
    const int wave = std::max(2u, vkdev->info.min_subgroup_size());
    const size_t groups = (size_t)num_groups_per_channel * channels;
    // scalar rows may start inside a vector, so budget for the largest covered span
    const int vec4_width = group_size / 4 + (group_size % 4 == 0 ? 0 : (group_size % 4 + 6) / 4);
    const int vec4_tiles = (vec4_width - 1) / tile_size + 1;
    const bool vec4_rows = elempack == 1 && cstep % 4 == 0
                           && vec4_tiles > 1 && groups * vec4_tiles >= (size_t)wave;
    if (vec4_rows)
        pipeline_reduce = pipeline_rmsnorm_reduce_vec4;
    const int tiles = vec4_rows ? vec4_tiles : (group_size - 1) / tile_size + 1;
    const int stats_pack = vec4_rows ? 4 : elempack;
    if ((vec4_rows || tiles >= wave) && groups < (size_t)wave && tiles <= INT_MAX / (int)pipeline_reduce->local_size_x()
            && bottom_top_blob.total() <= (size_t)INT_MAX / bottom_top_blob.elempack)
    {
        const bool packed_words = !vec4_rows && elempack == 1 && !opt.use_bf16_storage
                                  && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                      : opt.use_fp16_packed && !opt.use_fp16_storage);
        const int rows = (int)groups;
        const int total = (channels - 1) * (int)cstep + num_groups_per_channel * group_size;
        std::vector<VkMat> bindings(4);
        bindings[0] = bottom_top_blob;
        bindings[2].create(rows * tiles, 4u * stats_pack, stats_pack, opt.workspace_vkallocator);
        bindings[3].create(rows, 4u * stats_pack, stats_pack, opt.workspace_vkallocator);
        if (!bindings[2].empty() && !bindings[3].empty())
        {
            std::vector<vk_constant_type> constants(6);
            constants[0].i = group_size;
            constants[1].i = (int)cstep;
            constants[2].i = num_groups_per_channel;
            constants[3].i = tiles;
            constants[4].i = total;
            constants[5].i = 0;

            VkMat dispatcher;
            dispatcher.w = tiles * pipeline_reduce->local_size_x();
            dispatcher.h = rows;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_reduce, bindings, constants, dispatcher);

            constants[5].i = 1;
            dispatcher.w = pipeline_reduce->local_size_x();
            cmd.record_pipeline(pipeline_reduce, bindings, constants, dispatcher);

            bindings[1] = gamma_data_gpu;
            constants[5].i = 2;
            dispatcher.w = packed_words ? (total - 1) / 2 + 1 : tiles * pipeline_reduce->local_size_x();
            dispatcher.h = packed_words ? 1 : rows;
            cmd.record_pipeline(pipeline_reduce, bindings, constants, dispatcher);
            return 0;
        }
    }

    const Pipeline* pipeline = elempack == 4 ? pipeline_rmsnorm_pack4 : pipeline_rmsnorm;
    const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    // cache a row when two loads per lane cover its complete storage words
    const int values_per_word = packed_words ? 2 : 1;
    const int values_per_lane = 2 * values_per_word;
    if (group_size <= (int)pipeline->local_size_x() * values_per_lane && group_size >= values_per_word)
        pipeline = elempack == 4 ? pipeline_rmsnorm_cached_pack4 : pipeline_rmsnorm_cached;

    // batch independent rows across channels when most reduction lanes would be idle
    const bool short_rows = elempack == 4 && pipeline_rmsnorm_short_pack4
                            && group_size <= (int)pipeline_rmsnorm_pack4->local_size_x() / 4 && groups <= (size_t)INT_MAX;
    if (short_rows)
        pipeline = pipeline_rmsnorm_short_pack4;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_top_blob;
    bindings[1] = gamma_data_gpu;

    // keep at least a channel of rows per batch when it fits
    const int batch = short_rows ? std::min((int)pipeline->local_size_y(), std::max(num_groups_per_channel, ((int)groups - 1) / 4 + 1)) : 1;
    std::vector<vk_constant_type> constants(5);
    constants[0].i = group_size;
    constants[1].i = (int)cstep;
    constants[2].i = num_groups_per_channel;
    constants[3].i = channels;
    constants[4].i = batch;

    VkMat dispatcher;
    dispatcher.w = pipeline->local_size_x();
    dispatcher.h = short_rows ? (((int)groups - 1) / batch) * pipeline->local_size_y() + 1 : num_groups_per_channel;
    dispatcher.c = short_rows ? 1 : channels;

    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    return 0;
}

} // namespace ncnn
