// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "groupnorm_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

GroupNorm_vulkan::GroupNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_groupnorm = 0;
    for (int stage = 0; stage < 2; stage++)
    {
        pipeline_groupnorm_reduce[stage] = 0;
        pipeline_groupnorm_reduce_pack4[stage] = 0;
    }
    pipeline_groupnorm_pack4 = 0;
    pipeline_groupnorm_tile_pack4[0] = 0;
    pipeline_groupnorm_tile_pack4[1] = 0;
    pipeline_groupnorm_apply_stats = 0;
    pipeline_groupnorm_apply_stats_pack4 = 0;
    pipeline_groupnorm_apply_stats_vec4 = 0;
}

int GroupNorm_vulkan::create_pipeline(const Option& opt)
{
    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool use_subgroup_ops = opt.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                  && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops;

    Option opt_pipeline = opt;
    opt_pipeline.use_subgroup_ops = use_subgroup_ops;

    uint32_t max_threads = std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations());
    if (use_subgroup_ops)
        max_threads = std::min(max_threads, (uint32_t)subgroup_size * vkdev->info.max_compute_workgroup_subgroups());
    const int target_threads = vkdev->info.prefer_shader_local_memory() ? 128 : 64;
    const int local_size_x = std::max(subgroup_size, max_threads >= (uint32_t)target_threads ? target_threads : subgroup_size);

    {
        pipeline_groupnorm = new Pipeline(vkdev);
        pipeline_groupnorm->set_local_size_xyz(local_size_x, 1, 1);

        std::vector<vk_specialization_type> specializations(3);
        specializations[0].f = eps;
        specializations[1].i = affine;
        specializations[2].i = pipeline_groupnorm->local_size_x();

        int ret = pipeline_groupnorm->create(LayerShaderType::groupnorm, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    {
        pipeline_groupnorm_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_pack4->set_local_size_xyz(local_size_x, 1, 1);

        std::vector<vk_specialization_type> specializations(3);
        specializations[0].f = eps;
        specializations[1].i = affine;
        specializations[2].i = pipeline_groupnorm_pack4->local_size_x();

        int ret = pipeline_groupnorm_pack4->create(LayerShaderType::groupnorm_pack4, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    if (group > 0 && group < (int)vkdev->info.min_subgroup_size() && channels / group % 4 == 0)
    {
        for (int i = 0; i < 2; i++)
        {
            Pipeline* pipeline = new Pipeline(vkdev);
            pipeline->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].f = eps;
            specializations[1].i = pipeline->local_size_x();
            specializations[2].i = i;

            int ret = pipeline->create(LayerShaderType::groupnorm_tile_pack4, opt_pipeline, specializations);
            pipeline_groupnorm_tile_pack4[i] = pipeline;
            if (ret != 0)
                return ret;
        }
    }

    {
        std::vector<vk_specialization_type> specializations(2);
        specializations[0].i = affine;

        pipeline_groupnorm_apply_stats = new Pipeline(vkdev);
        pipeline_groupnorm_apply_stats->set_optimal_local_size_xyz(64, 1, 1);
        specializations[1].i = pipeline_groupnorm_apply_stats->local_size_x();
        int ret = pipeline_groupnorm_apply_stats->create(LayerShaderType::groupnorm_apply_stats, opt, specializations);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_apply_stats_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_apply_stats_pack4->set_optimal_local_size_xyz(64, 1, 1);
        specializations[1].i = pipeline_groupnorm_apply_stats_pack4->local_size_x();
        ret = pipeline_groupnorm_apply_stats_pack4->create(LayerShaderType::groupnorm_apply_stats_pack4, opt, specializations);
        if (ret != 0)
            return ret;
    }
    {
        std::vector<vk_specialization_type> specializations(1);
        specializations[0].i = affine;

        pipeline_groupnorm_apply_stats_vec4 = new Pipeline(vkdev);
        pipeline_groupnorm_apply_stats_vec4->set_optimal_local_size_xyz(64, 1, 1);
        int ret = pipeline_groupnorm_apply_stats_vec4->create(LayerShaderType::groupnorm_apply_stats_vec4, opt, specializations);
        if (ret != 0)
            return ret;
    }

    const int reduce_size_x = vkdev->info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, subgroup_size));
    if (group > 0 && group < (int)vkdev->info.min_subgroup_size())
    {
        for (int stage = 0; stage < 2; stage++)
        {
            std::vector<vk_specialization_type> specializations(3);
            specializations[0].f = eps;
            specializations[2].i = stage;

            pipeline_groupnorm_reduce[stage] = new Pipeline(vkdev);
            pipeline_groupnorm_reduce[stage]->set_local_size_xyz(reduce_size_x, 1, 1);
            specializations[1].i = pipeline_groupnorm_reduce[stage]->local_size_x();
            int ret = pipeline_groupnorm_reduce[stage]->create(LayerShaderType::groupnorm_reduce, opt, specializations);
            if (ret != 0)
                return ret;
        }
    }
    if (group > 0 && group < (int)vkdev->info.min_subgroup_size() && channels / group % 4 != 0)
    {
        for (int stage = 0; stage < 2; stage++)
        {
            std::vector<vk_specialization_type> specializations(3);
            specializations[0].f = eps;
            specializations[2].i = stage;

            pipeline_groupnorm_reduce_pack4[stage] = new Pipeline(vkdev);
            pipeline_groupnorm_reduce_pack4[stage]->set_local_size_xyz(reduce_size_x, 1, 1);
            specializations[1].i = pipeline_groupnorm_reduce_pack4[stage]->local_size_x();
            int ret = pipeline_groupnorm_reduce_pack4[stage]->create(LayerShaderType::groupnorm_reduce_pack4, opt, specializations);
            if (ret != 0)
                return ret;
        }
    }

    return 0;
}

int GroupNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    for (int stage = 0; stage < 2; stage++)
    {
        delete pipeline_groupnorm_reduce[stage];
        pipeline_groupnorm_reduce[stage] = 0;

        delete pipeline_groupnorm_reduce_pack4[stage];
        pipeline_groupnorm_reduce_pack4[stage] = 0;
    }

    delete pipeline_groupnorm;
    pipeline_groupnorm = 0;
    delete pipeline_groupnorm_pack4;
    pipeline_groupnorm_pack4 = 0;

    delete pipeline_groupnorm_tile_pack4[0];
    pipeline_groupnorm_tile_pack4[0] = 0;
    delete pipeline_groupnorm_tile_pack4[1];
    pipeline_groupnorm_tile_pack4[1] = 0;

    delete pipeline_groupnorm_apply_stats;
    pipeline_groupnorm_apply_stats = 0;
    delete pipeline_groupnorm_apply_stats_pack4;
    pipeline_groupnorm_apply_stats_pack4 = 0;
    delete pipeline_groupnorm_apply_stats_vec4;
    pipeline_groupnorm_apply_stats_vec4 = 0;

    return 0;
}

int GroupNorm_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (affine == 0)
        return 0;

    cmd.record_upload(gamma_data, gamma_data_gpu, opt);

    cmd.record_upload(beta_data, beta_data_gpu, opt);

    return 0;
}

int GroupNorm_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    int dims = bottom_top_blob.dims;
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h * bottom_top_blob.d;
    int c = bottom_top_blob.c;
    int size = w * h;
    int elempack = bottom_top_blob.elempack;
    int cstep = bottom_top_blob.cstep;

    // for dims=1/2, VkMat has c=1; channels are stored in w (dims=1) or h (dims=2)
    // remap to a virtual 3D view where channels are along c axis
    int c_virtual = c;       // packed channel count for shaders
    int size_virtual = size; // spatial size per channel for area computation
    int cstep_virtual = cstep;
    if (dims == 1)
    {
        // VkMat: w=channels/elempack, h=1, c=1
        c_virtual = w;
        size_virtual = 1;
        cstep_virtual = 1;
    }
    else if (dims == 2)
    {
        // VkMat: w=spatial, h=channels/elempack, c=1
        c_virtual = h;
        size_virtual = w;
        cstep_virtual = w;
    }

    int channels_g = channels / group;

    const Pipeline* const* pipeline_reduce = elempack == 4 ? pipeline_groupnorm_reduce_pack4 : pipeline_groupnorm_reduce;
    const int spatial_tile_size = pipeline_reduce[0] ? pipeline_reduce[0]->local_size_x() * 8 : 1;
    const int spatial_tiles = (size_virtual - 1) / spatial_tile_size + 1;
    const int wave = std::max(2u, vkdev->info.min_subgroup_size());
    VkMat partials;
    if (pipeline_reduce[0] && group < wave && spatial_tiles > 1
            && (size_t)spatial_tiles * channels_g >= (size_t)wave
            && spatial_tiles <= INT_MAX / (int)pipeline_reduce[0]->local_size_x()
            && (size_t)c_virtual * spatial_tiles <= (size_t)INT_MAX
            && bottom_top_blob.total() <= (size_t)INT_MAX / elempack)
        partials.create(spatial_tiles * c_virtual, 16u * (elempack == 4 ? 3 : 1), 4, opt.workspace_vkallocator);
    const bool split = !partials.empty();

    const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_pack4 : pipeline_groupnorm;
    const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    // split the statistics when model groups alone cannot keep the subgroups
    // busy and the spatial plane contains multiple tiles
    const Pipeline* pipeline_tile = elempack == 4 ? pipeline_groupnorm_tile_pack4[0] : 0;
    const int tile_size = pipeline_tile ? pipeline_tile->local_size_x() * 8 : 1;
    const int tiles = (size_virtual - 1) / tile_size + 1;
    const int packs_per_group = channels_g / 4;
    // amortize the merge and application over full tiles; a wide subgroup
    // needs proportionally more work to beat the fused dispatch
    const uint32_t subgroup_ratio = vkdev->info.subgroup_size() / vkdev->info.min_subgroup_size();
    const size_t full_tiles_per_group = (size_t)size_virtual * packs_per_group / tile_size;
    const bool tiled = pipeline_tile && tiles > 1 && full_tiles_per_group > subgroup_ratio
                       && tiles <= INT_MAX / (int)pipeline_tile->local_size_x()
                       && (size_t)tiles * c_virtual <= (size_t)INT_MAX;

    // wide discrete subgroups benefit from avoiding a separate apply dispatch
    // with other configurations, the model's group count bounds parallel writeback
    const bool wide_subgroups = vkdev->info.prefer_shader_local_memory() && vkdev->info.subgroup_size() >= 64;
    const bool parallel_groups = group >= (int)vkdev->info.min_subgroup_size();
    const bool fused = !split && !tiled && (channels_g == elempack || wide_subgroups || parallel_groups) && (!packed_words || cstep_virtual % 2 == 0)
                       && (elempack == 1 || channels_g % 4 == 0);

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_top_blob;
    if (fused)
    {
        bindings[1] = gamma_data_gpu;
        bindings[2] = beta_data_gpu;
    }
    else
    {
        bindings[3].create(group * 3, 4u, 1, opt.workspace_vkallocator);
        if (bindings[3].empty())
            return -100;
    }

    std::vector<vk_constant_type> constants(4);
    constants[0].i = size_virtual;
    constants[1].i = cstep_virtual;
    constants[2].i = channels_g;
    constants[3].i = fused ? 1 : 0;

    VkMat dispatcher;
    dispatcher.c = 1;
    if (split)
    {
        std::vector<VkMat> reduce_bindings(3);
        reduce_bindings[0] = bottom_top_blob;
        reduce_bindings[1] = partials;
        reduce_bindings[2] = bindings[3];

        std::vector<vk_constant_type> reduce_constants(4);
        reduce_constants[0].i = size_virtual;
        reduce_constants[1].i = cstep_virtual;
        reduce_constants[2].i = spatial_tiles;
        reduce_constants[3].i = channels_g;
        dispatcher.w = spatial_tiles * pipeline_reduce[0]->local_size_x();
        dispatcher.h = c_virtual;
        cmd.record_pipeline(pipeline_reduce[0], reduce_bindings, reduce_constants, dispatcher);

        dispatcher.w = pipeline_reduce[1]->local_size_x();
        dispatcher.h = group;
        cmd.record_pipeline(pipeline_reduce[1], reduce_bindings, reduce_constants, dispatcher);
    }
    else if (tiled)
    {
        std::vector<VkMat> tile_bindings(3);
        tile_bindings[0] = bottom_top_blob;
        tile_bindings[1].create(tiles * c_virtual, 16u, 4, opt.workspace_vkallocator);
        tile_bindings[2] = bindings[3];
        if (tile_bindings[1].empty())
            return -100;

        std::vector<vk_constant_type> tile_constants(5);
        tile_constants[0].i = size_virtual;
        tile_constants[1].i = cstep_virtual;
        tile_constants[2].i = tile_size;
        tile_constants[3].i = tiles;
        tile_constants[4].i = packs_per_group;

        dispatcher.w = tiles * pipeline_tile->local_size_x();
        dispatcher.h = c_virtual;
        cmd.record_pipeline(pipeline_tile, tile_bindings, tile_constants, dispatcher);

        dispatcher.w = pipeline_groupnorm_tile_pack4[1]->local_size_x();
        dispatcher.h = group;
        cmd.record_pipeline(pipeline_groupnorm_tile_pack4[1], tile_bindings, tile_constants, dispatcher);
    }
    else
    {
        dispatcher.w = pipeline->local_size_x();
        dispatcher.h = group;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }

    if (!fused)
    {
        // a padded channel can be written in complete vectors
        const bool vec4_spatial = split && elempack == 1 && cstep_virtual % 4 == 0 && size_virtual <= cstep_virtual;
        const Pipeline* pipeline_apply = vec4_spatial ? pipeline_groupnorm_apply_stats_vec4
                                         : elempack == 4 ? pipeline_groupnorm_apply_stats_pack4
                                         : pipeline_groupnorm_apply_stats;
        const int batch = !vec4_spatial && !packed_words && (split || tiled) ? 8 : 1;
        std::vector<vk_constant_type> apply_constants(5);
        apply_constants[0].i = vec4_spatial ? (size_virtual - 1) / 4 + 1 : size_virtual;
        apply_constants[1].i = vec4_spatial ? cstep_virtual / 4 : cstep_virtual;
        apply_constants[2].i = c_virtual;
        apply_constants[3].i = channels_g;
        apply_constants[4].i = vec4_spatial ? size_virtual : batch;

        dispatcher.w = (apply_constants[0].i - 1) / batch + 1;
        dispatcher.h = 1;
        dispatcher.c = c_virtual;
        const bool packed_apply = packed_words && !vec4_spatial;
        if (packed_apply)
            dispatcher.w = (size_virtual + 1) / 2;
        if (packed_apply && cstep_virtual % 2 != 0)
        {
            dispatcher.w = (size_virtual * c_virtual + 1) / 2;
            dispatcher.c = 1;
        }
        bindings[1] = gamma_data_gpu;
        bindings[2] = beta_data_gpu;
        cmd.record_pipeline(pipeline_apply, bindings, apply_constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
