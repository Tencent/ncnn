// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

InstanceNorm_vulkan::InstanceNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_instancenorm = 0;
    for (int stage = 0; stage < 2; stage++)
    {
        pipeline_instancenorm_reduce[stage] = 0;
        pipeline_instancenorm_reduce_pack4[stage] = 0;
    }
    pipeline_instancenorm_pack4 = 0;
    pipeline_instancenorm_short = 0;
    pipeline_instancenorm_short_pack4 = 0;
    pipeline_instancenorm_per_subgroup = 0;
    pipeline_instancenorm_per_subgroup_pack4 = 0;
    pipeline_instancenorm_apply_stats = 0;
    pipeline_instancenorm_apply_stats_pack4 = 0;
    pipeline_instancenorm_apply_stats_vec4 = 0;
}

int InstanceNorm_vulkan::create_pipeline(const Option& opt)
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
        pipeline_instancenorm = new Pipeline(vkdev);
        pipeline_instancenorm->set_local_size_xyz(local_size_x, 1, 1);

        std::vector<vk_specialization_type> specializations(use_subgroup_ops ? 4 : 3);
        specializations[0].f = eps;
        specializations[1].i = affine;
        specializations[2].i = pipeline_instancenorm->local_size_x();
        if (use_subgroup_ops)
            specializations[3].i = 0;

        int ret = pipeline_instancenorm->create(LayerShaderType::instancenorm, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    {
        pipeline_instancenorm_pack4 = new Pipeline(vkdev);
        pipeline_instancenorm_pack4->set_local_size_xyz(local_size_x, 1, 1);

        std::vector<vk_specialization_type> specializations(use_subgroup_ops ? 4 : 3);
        specializations[0].f = eps;
        specializations[1].i = affine;
        specializations[2].i = pipeline_instancenorm_pack4->local_size_x();
        if (use_subgroup_ops)
            specializations[3].i = 0;

        int ret = pipeline_instancenorm_pack4->create(LayerShaderType::instancenorm_pack4, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    const int subgroup_count = local_size_x / subgroup_size;
    const bool use_independent_subgroups = use_subgroup_ops && subgroup_count > 1 && (support_subgroup_ops & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
    if (use_independent_subgroups)
    {
        {
            pipeline_instancenorm_per_subgroup = new Pipeline(vkdev);
            pipeline_instancenorm_per_subgroup->set_local_size_xyz(subgroup_size, subgroup_count, 1);

            std::vector<vk_specialization_type> specializations(4);
            specializations[0].f = eps;
            specializations[1].i = affine;
            specializations[2].i = pipeline_instancenorm_per_subgroup->local_size_x();
            specializations[3].i = pipeline_instancenorm_per_subgroup->local_size_y();

            int ret = pipeline_instancenorm_per_subgroup->create(LayerShaderType::instancenorm, opt_pipeline, specializations);
            if (ret != 0)
                return ret;
        }

        {
            pipeline_instancenorm_per_subgroup_pack4 = new Pipeline(vkdev);
            pipeline_instancenorm_per_subgroup_pack4->set_local_size_xyz(subgroup_size, subgroup_count, 1);

            std::vector<vk_specialization_type> specializations(4);
            specializations[0].f = eps;
            specializations[1].i = affine;
            specializations[2].i = pipeline_instancenorm_per_subgroup_pack4->local_size_x();
            specializations[3].i = pipeline_instancenorm_per_subgroup_pack4->local_size_y();

            int ret = pipeline_instancenorm_per_subgroup_pack4->create(LayerShaderType::instancenorm_pack4, opt_pipeline, specializations);
            if (ret != 0)
                return ret;
        }
    }

    {
        std::vector<vk_specialization_type> specializations(2);
        specializations[0].i = affine;

        pipeline_instancenorm_apply_stats = new Pipeline(vkdev);
        pipeline_instancenorm_apply_stats->set_optimal_local_size_xyz(64, 1, 1);
        specializations[1].i = pipeline_instancenorm_apply_stats->local_size_x();
        int ret = pipeline_instancenorm_apply_stats->create(LayerShaderType::instancenorm_apply_stats, opt, specializations);
        if (ret != 0)
            return ret;

        pipeline_instancenorm_apply_stats_pack4 = new Pipeline(vkdev);
        pipeline_instancenorm_apply_stats_pack4->set_optimal_local_size_xyz(64, 1, 1);
        specializations[1].i = pipeline_instancenorm_apply_stats_pack4->local_size_x();
        ret = pipeline_instancenorm_apply_stats_pack4->create(LayerShaderType::instancenorm_apply_stats_pack4, opt, specializations);
        if (ret != 0)
            return ret;
    }

    {
        std::vector<vk_specialization_type> specializations(1);
        specializations[0].i = affine;

        pipeline_instancenorm_apply_stats_vec4 = new Pipeline(vkdev);
        pipeline_instancenorm_apply_stats_vec4->set_optimal_local_size_xyz(64, 1, 1);
        int ret = pipeline_instancenorm_apply_stats_vec4->create(LayerShaderType::instancenorm_apply_stats_vec4, opt, specializations);
        if (ret != 0)
            return ret;
    }

    if (!use_subgroup_ops)
    {
        std::vector<vk_specialization_type> specializations(3);
        specializations[0].f = eps;
        specializations[1].i = affine;
        specializations[2].i = 1;

        pipeline_instancenorm_short = new Pipeline(vkdev);
        pipeline_instancenorm_short->set_optimal_local_size_xyz(1, subgroup_size, 1);
        int ret = pipeline_instancenorm_short->create(LayerShaderType::instancenorm, opt_pipeline, specializations);
        if (ret != 0)
            return ret;

        pipeline_instancenorm_short_pack4 = new Pipeline(vkdev);
        pipeline_instancenorm_short_pack4->set_optimal_local_size_xyz(1, subgroup_size, 1);
        ret = pipeline_instancenorm_short_pack4->create(LayerShaderType::instancenorm_pack4, opt_pipeline, specializations);
        if (ret != 0)
            return ret;
    }

    const int reduce_size_x = vkdev->info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, subgroup_size));
    std::vector<vk_specialization_type> specializations(3);
    specializations[0].f = eps;
    for (int stage = 0; stage < 2; stage++)
    {
        specializations[2].i = stage;
        {
            pipeline_instancenorm_reduce[stage] = new Pipeline(vkdev);
            pipeline_instancenorm_reduce[stage]->set_local_size_xyz(reduce_size_x, 1, 1);
            specializations[1].i = pipeline_instancenorm_reduce[stage]->local_size_x();
            int ret = pipeline_instancenorm_reduce[stage]->create(LayerShaderType::instancenorm_reduce, opt, specializations);
            if (ret != 0)
                return ret;
        }
        {
            pipeline_instancenorm_reduce_pack4[stage] = new Pipeline(vkdev);
            pipeline_instancenorm_reduce_pack4[stage]->set_local_size_xyz(reduce_size_x, 1, 1);
            specializations[1].i = pipeline_instancenorm_reduce_pack4[stage]->local_size_x();
            int ret = pipeline_instancenorm_reduce_pack4[stage]->create(LayerShaderType::instancenorm_reduce_pack4, opt, specializations);
            if (ret != 0)
                return ret;
        }
    }

    return 0;
}

int InstanceNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    for (int stage = 0; stage < 2; stage++)
    {
        delete pipeline_instancenorm_reduce[stage];
        pipeline_instancenorm_reduce[stage] = 0;

        delete pipeline_instancenorm_reduce_pack4[stage];
        pipeline_instancenorm_reduce_pack4[stage] = 0;
    }

    delete pipeline_instancenorm;
    pipeline_instancenorm = 0;
    delete pipeline_instancenorm_short;
    pipeline_instancenorm_short = 0;

    delete pipeline_instancenorm_short_pack4;
    pipeline_instancenorm_short_pack4 = 0;

    delete pipeline_instancenorm_pack4;
    pipeline_instancenorm_pack4 = 0;

    delete pipeline_instancenorm_per_subgroup;
    pipeline_instancenorm_per_subgroup = 0;
    delete pipeline_instancenorm_per_subgroup_pack4;
    pipeline_instancenorm_per_subgroup_pack4 = 0;

    delete pipeline_instancenorm_apply_stats;
    pipeline_instancenorm_apply_stats = 0;
    delete pipeline_instancenorm_apply_stats_pack4;
    pipeline_instancenorm_apply_stats_pack4 = 0;
    delete pipeline_instancenorm_apply_stats_vec4;
    pipeline_instancenorm_apply_stats_vec4 = 0;

    return 0;
}

int InstanceNorm_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (affine == 0)
        return 0;

    cmd.record_upload(gamma_data, gamma_data_gpu, opt);

    cmd.record_upload(beta_data, beta_data_gpu, opt);

    return 0;
}

int InstanceNorm_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h * bottom_top_blob.d;
    int c = bottom_top_blob.c;
    int size = w * h;
    int elempack = bottom_top_blob.elempack;

    const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_pack4 : pipeline_instancenorm;
    const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    const Pipeline* const* pipeline_reduce = elempack == 4 ? pipeline_instancenorm_reduce_pack4 : pipeline_instancenorm_reduce;
    const int spatial_tile_size = pipeline_reduce[0] ? pipeline_reduce[0]->local_size_x() * 8 : 1;
    const int spatial_tiles = (size - 1) / spatial_tile_size + 1;
    const int wave = std::max(2u, vkdev->info.min_subgroup_size());
    VkMat partials;
    if (pipeline_reduce[0] && c < wave && spatial_tiles >= wave
            && spatial_tiles <= INT_MAX / (int)pipeline_reduce[0]->local_size_x()
            && (size_t)c * spatial_tiles <= (size_t)INT_MAX
            && bottom_top_blob.total() <= (size_t)INT_MAX / elempack)
        partials.create(spatial_tiles * c, 16u * (elempack == 4 ? 3 : 1), 4, opt.workspace_vkallocator);
    const bool split = !partials.empty();

    // fusing is safe when a workgroup owns every storage word it updates
    const bool fused = !split && (!packed_words || bottom_top_blob.cstep % 2 == 0);

    const Pipeline* pipeline_per_subgroup = elempack == 4 ? pipeline_instancenorm_per_subgroup_pack4 : pipeline_instancenorm_per_subgroup;
    int channel_batch = 1;
    if (fused && pipeline_per_subgroup)
    {
        const int lanes = pipeline_per_subgroup->local_size_x();
        const int subgroups = pipeline_per_subgroup->local_size_y();
        const int words = packed_words ? (size + 1) / 2 : size;
        const int tiles = (words - 1) / lanes + 1;
        // distribute independent channels when fewer subgroups are needed
        // per channel; for software-packed words, keep enough workgroups
        // to cover each iteration of the unpacking loop
        const int waves = packed_words ? tiles : 1;
        if (tiles < subgroups && c / subgroups / lanes >= waves)
        {
            channel_batch = subgroups;
            pipeline = pipeline_per_subgroup;
        }
    }

    const Pipeline* pipeline_short = elempack == 4 ? pipeline_instancenorm_short_pack4 : pipeline_instancenorm_short;
    if (fused && pipeline_short && size <= (int)pipeline->local_size_x() / 4)
    {
        pipeline = pipeline_short;
        channel_batch = pipeline->local_size_y();
    }

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_top_blob;
    if (fused)
    {
        bindings[1] = gamma_data_gpu;
        bindings[2] = beta_data_gpu;
    }
    if (!fused)
    {
        bindings[3].create(c * 3, 4u * elempack, elempack, opt.workspace_vkallocator);
        if (bindings[3].empty())
            return -100;
    }

    std::vector<vk_constant_type> constants(4);
    constants[0].i = size;
    constants[1].i = (int)bottom_top_blob.cstep;
    constants[2].i = fused ? 1 : 0;
    constants[3].i = c;

    VkMat dispatcher;
    dispatcher.w = pipeline->local_size_x();
    dispatcher.h = (c - 1) / channel_batch + 1;
    dispatcher.h *= pipeline->local_size_y();
    dispatcher.c = 1;
    if (split)
    {
        std::vector<VkMat> reduce_bindings(3);
        reduce_bindings[0] = bottom_top_blob;
        reduce_bindings[1] = partials;
        reduce_bindings[2] = bindings[3];

        std::vector<vk_constant_type> reduce_constants(3);
        reduce_constants[0].i = size;
        reduce_constants[1].i = (int)bottom_top_blob.cstep;
        reduce_constants[2].i = spatial_tiles;
        dispatcher.w = spatial_tiles * pipeline_reduce[0]->local_size_x();
        dispatcher.h = c;
        cmd.record_pipeline(pipeline_reduce[0], reduce_bindings, reduce_constants, dispatcher);

        dispatcher.w = pipeline_reduce[1]->local_size_x();
        dispatcher.h = c;
        cmd.record_pipeline(pipeline_reduce[1], reduce_bindings, reduce_constants, dispatcher);
    }
    else
    {
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }

    if (!fused)
    {
        // a padded channel can be written in complete vectors
        const bool vec4_spatial = split && elempack == 1 && (int)bottom_top_blob.cstep % 4 == 0 && size <= (int)bottom_top_blob.cstep;
        const Pipeline* pipeline_apply = vec4_spatial ? pipeline_instancenorm_apply_stats_vec4
                                         : elempack == 4 ? pipeline_instancenorm_apply_stats_pack4
                                         : pipeline_instancenorm_apply_stats;
        const int batch = !vec4_spatial && !packed_words && split ? 8 : 1;
        std::vector<vk_constant_type> apply_constants(4);
        apply_constants[0].i = vec4_spatial ? (size - 1) / 4 + 1 : size;
        apply_constants[1].i = vec4_spatial ? (int)bottom_top_blob.cstep / 4 : (int)bottom_top_blob.cstep;
        apply_constants[2].i = c;
        apply_constants[3].i = vec4_spatial ? size : batch;

        dispatcher.w = (apply_constants[0].i - 1) / batch + 1;
        dispatcher.h = 1;
        dispatcher.c = c;
        const bool packed_apply = packed_words && !vec4_spatial;
        if (packed_apply)
            dispatcher.w = (size + 1) / 2;
        if (packed_apply && bottom_top_blob.cstep % 2 != 0)
        {
            dispatcher.w = (size * c + 1) / 2;
            dispatcher.c = 1;
        }
        bindings[1] = gamma_data_gpu;
        bindings[2] = beta_data_gpu;
        cmd.record_pipeline(pipeline_apply, bindings, apply_constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
