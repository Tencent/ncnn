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

    pipeline_groupnorm_reduce_sum4_fp16_to_fp32 = 0;
    pipeline_groupnorm_reduce_sum4_fp32[0] = 0;
    pipeline_groupnorm_reduce_sum4_fp32[1] = 0;
    pipeline_groupnorm_reduce_mean = 0;
    pipeline_groupnorm_sub_mean_square = 0;
    pipeline_groupnorm_coeffs = 0;
    pipeline_groupnorm_norm = 0;

    pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4 = 0;
    pipeline_groupnorm_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_groupnorm_reduce_sum4_fp32_pack4[1] = 0;
    pipeline_groupnorm_reduce_mean_pack4 = 0;
    pipeline_groupnorm_sub_mean_square_pack4 = 0;
    pipeline_groupnorm_coeffs_pack4 = 0;
    pipeline_groupnorm_norm_pack4 = 0;

    pipeline_groupnorm_subgroup = 0;
    pipeline_groupnorm_subgroup_pack4 = 0;
    pipeline_groupnorm_tile_pack4[0] = 0;
    pipeline_groupnorm_tile_pack4[1] = 0;
    pipeline_groupnorm_apply_stats = 0;
    pipeline_groupnorm_apply_stats_pack4 = 0;
}

int GroupNorm_vulkan::create_pipeline(const Option& opt)
{
    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool use_subgroup_ops = opt.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                  && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops;
    if (use_subgroup_ops)
    {
        const uint32_t max_threads = std::min(std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations()),
                                              subgroup_size * vkdev->info.max_compute_workgroup_subgroups());
        const int target_threads = vkdev->info.prefer_shader_local_memory() ? 128 : 64;
        const int local_size_x = std::max(subgroup_size, max_threads >= (uint32_t)target_threads ? target_threads : subgroup_size);

        {
            pipeline_groupnorm_subgroup = new Pipeline(vkdev);
            pipeline_groupnorm_subgroup->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].f = eps;
            specializations[1].i = affine;
            specializations[2].i = pipeline_groupnorm_subgroup->local_size_x();

            int ret = pipeline_groupnorm_subgroup->create(LayerShaderType::groupnorm_subgroup, opt, specializations);
            if (ret != 0)
                return ret;
        }

        {
            pipeline_groupnorm_subgroup_pack4 = new Pipeline(vkdev);
            pipeline_groupnorm_subgroup_pack4->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].f = eps;
            specializations[1].i = affine;
            specializations[2].i = pipeline_groupnorm_subgroup_pack4->local_size_x();

            int ret = pipeline_groupnorm_subgroup_pack4->create(LayerShaderType::groupnorm_subgroup_pack4, opt, specializations);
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

                int ret = pipeline->create(LayerShaderType::groupnorm_tile_pack4, opt, specializations);
                pipeline_groupnorm_tile_pack4[i] = pipeline;
                if (ret != 0)
                    return ret;
            }
        }

        {
            std::vector<vk_specialization_type> specializations(1);
            specializations[0].i = affine;

            pipeline_groupnorm_apply_stats = new Pipeline(vkdev);
            pipeline_groupnorm_apply_stats->set_optimal_local_size_xyz(64, 1, 1);
            int ret = pipeline_groupnorm_apply_stats->create(LayerShaderType::groupnorm_apply_stats, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_groupnorm_apply_stats_pack4 = new Pipeline(vkdev);
            pipeline_groupnorm_apply_stats_pack4->set_optimal_local_size_xyz(64, 1, 1);
            ret = pipeline_groupnorm_apply_stats_pack4->create(LayerShaderType::groupnorm_apply_stats_pack4, opt, specializations);
            if (ret != 0)
                return ret;
        }

        return 0;
    }

    // Shape parameters come from the VkMat at dispatch time.
    const std::vector<vk_specialization_type> empty;
    const std::vector<vk_specialization_type> mean(4);
    const std::vector<vk_specialization_type> variance(10);
    const std::vector<vk_specialization_type> norm(5);
    std::vector<vk_specialization_type> coeffs(4);
    coeffs[0].f = eps;
    coeffs[1].i = affine;
    coeffs[3].i = channels / group;

    // pack1
    {
        pipeline_groupnorm_reduce_sum4_fp16_to_fp32 = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_sum4_fp16_to_fp32->set_optimal_local_size_xyz(16, 1, 4);
        int ret = pipeline_groupnorm_reduce_sum4_fp16_to_fp32->create(LayerShaderType::groupnorm_reduce_sum4_fp16_to_fp32, opt, empty);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_reduce_sum4_fp32[0] = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_sum4_fp32[0]->set_optimal_local_size_xyz(16, 1, 4);
        ret = pipeline_groupnorm_reduce_sum4_fp32[0]->create(LayerShaderType::groupnorm_reduce_sum4_fp32, opt, empty);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_reduce_sum4_fp32[1] = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_sum4_fp32[1]->set_optimal_local_size_xyz(16, 1, 4);
        ret = pipeline_groupnorm_reduce_sum4_fp32[1]->create(LayerShaderType::groupnorm_reduce_sum4_fp32, opt, empty);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_reduce_mean = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_mean->set_optimal_local_size_xyz(64, 1, 1);
        ret = pipeline_groupnorm_reduce_mean->create(LayerShaderType::groupnorm_reduce_mean, opt, mean);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_sub_mean_square = new Pipeline(vkdev);
        pipeline_groupnorm_sub_mean_square->set_optimal_local_size_xyz(4, 4, 4);
        ret = pipeline_groupnorm_sub_mean_square->create(LayerShaderType::groupnorm_sub_mean_square, opt, variance);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_coeffs = new Pipeline(vkdev);
        pipeline_groupnorm_coeffs->set_optimal_local_size_xyz(64, 1, 1);
        ret = pipeline_groupnorm_coeffs->create(LayerShaderType::groupnorm_coeffs, opt, coeffs);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_norm = new Pipeline(vkdev);
        pipeline_groupnorm_norm->set_optimal_local_size_xyz(4, 4, 4);
        ret = pipeline_groupnorm_norm->create(LayerShaderType::groupnorm_norm, opt, norm);
        if (ret != 0)
            return ret;
    }

    // pack4
    {
        pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4->set_optimal_local_size_xyz(16, 1, 4);
        int ret = pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4->create(LayerShaderType::groupnorm_reduce_sum4_fp16_to_fp32_pack4, opt, empty);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_reduce_sum4_fp32_pack4[0] = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_sum4_fp32_pack4[0]->set_optimal_local_size_xyz(16, 1, 4);
        ret = pipeline_groupnorm_reduce_sum4_fp32_pack4[0]->create(LayerShaderType::groupnorm_reduce_sum4_fp32_pack4, opt, empty);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_reduce_sum4_fp32_pack4[1] = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_sum4_fp32_pack4[1]->set_optimal_local_size_xyz(16, 1, 4);
        ret = pipeline_groupnorm_reduce_sum4_fp32_pack4[1]->create(LayerShaderType::groupnorm_reduce_sum4_fp32_pack4, opt, empty);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_reduce_mean_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_reduce_mean_pack4->set_optimal_local_size_xyz(64, 1, 1);
        ret = pipeline_groupnorm_reduce_mean_pack4->create(LayerShaderType::groupnorm_reduce_mean_pack4, opt, mean);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_sub_mean_square_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_sub_mean_square_pack4->set_optimal_local_size_xyz(4, 4, 4);
        ret = pipeline_groupnorm_sub_mean_square_pack4->create(LayerShaderType::groupnorm_sub_mean_square_pack4, opt, variance);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_coeffs_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_coeffs_pack4->set_optimal_local_size_xyz(64, 1, 1);
        ret = pipeline_groupnorm_coeffs_pack4->create(LayerShaderType::groupnorm_coeffs_pack4, opt, coeffs);
        if (ret != 0)
            return ret;

        pipeline_groupnorm_norm_pack4 = new Pipeline(vkdev);
        pipeline_groupnorm_norm_pack4->set_optimal_local_size_xyz(4, 4, 4);
        ret = pipeline_groupnorm_norm_pack4->create(LayerShaderType::groupnorm_norm_pack4, opt, norm);
        if (ret != 0)
            return ret;
    }

    return 0;
}

int GroupNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_groupnorm_reduce_sum4_fp16_to_fp32;
    pipeline_groupnorm_reduce_sum4_fp16_to_fp32 = 0;

    delete pipeline_groupnorm_reduce_sum4_fp32[0];
    pipeline_groupnorm_reduce_sum4_fp32[0] = 0;
    delete pipeline_groupnorm_reduce_sum4_fp32[1];
    pipeline_groupnorm_reduce_sum4_fp32[1] = 0;

    delete pipeline_groupnorm_reduce_mean;
    pipeline_groupnorm_reduce_mean = 0;

    delete pipeline_groupnorm_sub_mean_square;
    pipeline_groupnorm_sub_mean_square = 0;

    delete pipeline_groupnorm_coeffs;
    pipeline_groupnorm_coeffs = 0;

    delete pipeline_groupnorm_norm;
    pipeline_groupnorm_norm = 0;

    delete pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4;
    pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4 = 0;

    delete pipeline_groupnorm_reduce_sum4_fp32_pack4[0];
    pipeline_groupnorm_reduce_sum4_fp32_pack4[0] = 0;
    delete pipeline_groupnorm_reduce_sum4_fp32_pack4[1];
    pipeline_groupnorm_reduce_sum4_fp32_pack4[1] = 0;

    delete pipeline_groupnorm_reduce_mean_pack4;
    pipeline_groupnorm_reduce_mean_pack4 = 0;

    delete pipeline_groupnorm_sub_mean_square_pack4;
    pipeline_groupnorm_sub_mean_square_pack4 = 0;

    delete pipeline_groupnorm_coeffs_pack4;
    pipeline_groupnorm_coeffs_pack4 = 0;

    delete pipeline_groupnorm_norm_pack4;
    pipeline_groupnorm_norm_pack4 = 0;

    delete pipeline_groupnorm_subgroup;
    pipeline_groupnorm_subgroup = 0;
    delete pipeline_groupnorm_subgroup_pack4;
    pipeline_groupnorm_subgroup_pack4 = 0;

    delete pipeline_groupnorm_tile_pack4[0];
    pipeline_groupnorm_tile_pack4[0] = 0;
    delete pipeline_groupnorm_tile_pack4[1];
    pipeline_groupnorm_tile_pack4[1] = 0;

    delete pipeline_groupnorm_apply_stats;
    pipeline_groupnorm_apply_stats = 0;
    delete pipeline_groupnorm_apply_stats_pack4;
    pipeline_groupnorm_apply_stats_pack4 = 0;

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
    size_t elemsize = bottom_top_blob.elemsize;
    int elempack = bottom_top_blob.elempack;
    int cstep = bottom_top_blob.cstep;

    // For dims=1/2, VkMat has c=1. Channels are stored in w (dims=1) or h (dims=2).
    // Remap to a virtual 3D view where channels are along c axis.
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

    const Pipeline* pipeline_subgroup = elempack == 4 ? pipeline_groupnorm_subgroup_pack4 : pipeline_groupnorm_subgroup;
    if (pipeline_subgroup)
    {
        const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                                  && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                      : opt.use_fp16_packed && !opt.use_fp16_storage);
        // Split the statistics when model groups alone cannot keep the subgroups
        // busy and the spatial plane contains multiple tiles.
        const Pipeline* pipeline_tile = elempack == 4 ? pipeline_groupnorm_tile_pack4[0] : 0;
        const int tile_size = pipeline_tile ? pipeline_tile->local_size_x() * 8 : 1;
        const int tiles = (size_virtual - 1) / tile_size + 1;
        const int packs_per_group = channels_g / 4;
        // Amortize the merge and application over full tiles. A wide subgroup
        // needs proportionally more work to beat the fused dispatch.
        const uint32_t subgroup_ratio = vkdev->info.subgroup_size() / vkdev->info.min_subgroup_size();
        const size_t full_tiles_per_group = (size_t)size_virtual * packs_per_group / tile_size;
        const bool tiled = pipeline_tile && tiles > 1 && full_tiles_per_group > subgroup_ratio
                           && tiles <= INT_MAX / (int)pipeline_tile->local_size_x()
                           && (uint32_t)tiles <= vkdev->info.max_workgroup_count_x()
                           && (uint32_t)c_virtual <= vkdev->info.max_workgroup_count_y()
                           && (size_t)tiles * c_virtual <= (size_t)INT_MAX;

        // Wide discrete subgroups benefit from avoiding a separate apply dispatch.
        // With other configurations, the model's group count bounds parallel writeback.
        const bool wide_subgroups = vkdev->info.prefer_shader_local_memory() && vkdev->info.subgroup_size() >= 64;
        const bool parallel_groups = group >= (int)vkdev->info.min_subgroup_size();
        const bool fused = !tiled && (channels_g == elempack || wide_subgroups || parallel_groups) && (!packed_words || cstep_virtual % 2 == 0)
                           && (elempack == 1 || channels_g % 4 == 0);

        std::vector<VkMat> bindings(4);
        bindings[0] = bottom_top_blob;
        bindings[1] = gamma_data_gpu;
        bindings[2] = beta_data_gpu;
        if (!fused)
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
        if (tiled)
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
            dispatcher.w = pipeline_subgroup->local_size_x();
            dispatcher.h = group;
            cmd.record_pipeline(pipeline_subgroup, bindings, constants, dispatcher);
        }

        if (!fused)
        {
            const Pipeline* pipeline_apply = elempack == 4 ? pipeline_groupnorm_apply_stats_pack4 : pipeline_groupnorm_apply_stats;
            std::vector<vk_constant_type> apply_constants(4);
            apply_constants[0].i = size_virtual;
            apply_constants[1].i = cstep_virtual;
            apply_constants[2].i = c_virtual;
            apply_constants[3].i = channels_g;

            dispatcher.w = size_virtual;
            dispatcher.h = 1;
            dispatcher.c = c_virtual;
            if (packed_words)
                dispatcher.w = (size_virtual + 1) / 2;
            if (packed_words && cstep_virtual % 2 != 0)
            {
                dispatcher.w = (size_virtual * c_virtual + 1) / 2;
                dispatcher.c = 1;
            }
            cmd.record_pipeline(pipeline_apply, bindings, apply_constants, dispatcher);
        }
        return 0;
    }

    // mean and var - one float per group
    VkMat mean_workspace(group, 4u, 1, opt.workspace_vkallocator);
    VkMat var_workspace(group, 4u, 1, opt.workspace_vkallocator);

    {
        // mean
        {
            // reduce sum per channel first
            VkMat sum_workspace;
            {
                int reduced_w = (size_virtual + 3) / 4;
                int reduced_c = c_virtual;

                sum_workspace.create(reduced_w, 1, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);
                {
                    std::vector<VkMat> bindings(2);
                    bindings[0] = bottom_top_blob;
                    bindings[1] = sum_workspace;

                    std::vector<vk_constant_type> constants(8);
                    constants[0].i = size_virtual;
                    constants[1].i = 1;
                    constants[2].i = c_virtual;
                    constants[3].i = cstep_virtual;
                    constants[4].i = sum_workspace.w;
                    constants[5].i = 1;
                    constants[6].i = sum_workspace.c;
                    constants[7].i = sum_workspace.cstep;

                    const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_reduce_sum4_fp16_to_fp32_pack4 : pipeline_groupnorm_reduce_sum4_fp16_to_fp32;

                    cmd.record_pipeline(pipeline, bindings, constants, sum_workspace);
                }
            }

            int pb = 0;
            while (sum_workspace.w > 4)
            {
                int reduced_w = (sum_workspace.w + 3) / 4;
                int reduced_c = sum_workspace.c;

                VkMat sum_workspace_reduced;
                sum_workspace_reduced.create(reduced_w, 1, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);

                {
                    std::vector<VkMat> bindings(2);
                    bindings[0] = sum_workspace;
                    bindings[1] = sum_workspace_reduced;

                    std::vector<vk_constant_type> constants(8);
                    constants[0].i = sum_workspace.w;
                    constants[1].i = 1;
                    constants[2].i = sum_workspace.c;
                    constants[3].i = sum_workspace.cstep;
                    constants[4].i = sum_workspace_reduced.w;
                    constants[5].i = 1;
                    constants[6].i = sum_workspace_reduced.c;
                    constants[7].i = sum_workspace_reduced.cstep;

                    const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_reduce_sum4_fp32_pack4[pb % 2] : pipeline_groupnorm_reduce_sum4_fp32[pb % 2];

                    cmd.record_pipeline(pipeline, bindings, constants, sum_workspace_reduced);

                    pb++;
                }

                sum_workspace = sum_workspace_reduced;
            }

            // reduce mean across channels within each group
            {
                std::vector<VkMat> bindings(2);
                bindings[0] = sum_workspace;
                bindings[1] = mean_workspace;

                std::vector<vk_constant_type> constants(7);
                constants[0].i = sum_workspace.w;
                constants[1].i = 1;
                constants[2].i = sum_workspace.c;
                constants[3].i = sum_workspace.cstep;
                constants[4].f = (float)(channels_g * size_virtual);
                constants[5].i = group;
                constants[6].i = channels_g;

                const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_reduce_mean_pack4 : pipeline_groupnorm_reduce_mean;

                cmd.record_pipeline(pipeline, bindings, constants, mean_workspace);
            }
        }

        // var
        {
            // sub mean and square
            VkMat square_workspace;
            if (dims == 1 || dims == 2)
            {
                square_workspace.create(size_virtual, 1, c_virtual, 4u * elempack, elempack, opt.workspace_vkallocator);
            }
            else
            {
                square_workspace.create(w, h, c, 4u * elempack, elempack, opt.workspace_vkallocator);
            }
            {
                std::vector<VkMat> bindings(3);
                bindings[0] = bottom_top_blob;
                bindings[1] = mean_workspace;
                bindings[2] = square_workspace;

                std::vector<vk_constant_type> constants(11);
                if (dims == 1 || dims == 2)
                {
                    constants[0].i = 3;
                    constants[1].i = size_virtual;
                    constants[2].i = 1;
                    constants[3].i = c_virtual;
                    constants[4].i = cstep_virtual;
                }
                else
                {
                    constants[0].i = std::min(3, dims);
                    constants[1].i = w;
                    constants[2].i = h;
                    constants[3].i = c;
                    constants[4].i = cstep;
                }
                constants[5].i = square_workspace.dims;
                constants[6].i = square_workspace.w;
                constants[7].i = square_workspace.h;
                constants[8].i = square_workspace.c;
                constants[9].i = square_workspace.cstep;
                constants[10].i = channels_g;

                const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_sub_mean_square_pack4 : pipeline_groupnorm_sub_mean_square;

                cmd.record_pipeline(pipeline, bindings, constants, square_workspace);
            }

            // reduce square
            VkMat sqsum_workspace = square_workspace;
            sqsum_workspace.w = sqsum_workspace.w * sqsum_workspace.h;
            sqsum_workspace.h = 1;

            int pb = 0;
            while (sqsum_workspace.w > 4)
            {
                int reduced_w = (sqsum_workspace.w + 3) / 4;
                int reduced_c = sqsum_workspace.c;

                VkMat sqsum_workspace_reduced;
                sqsum_workspace_reduced.create(reduced_w, 1, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);

                {
                    std::vector<VkMat> bindings(2);
                    bindings[0] = sqsum_workspace;
                    bindings[1] = sqsum_workspace_reduced;

                    std::vector<vk_constant_type> constants(8);
                    constants[0].i = sqsum_workspace.w;
                    constants[1].i = 1;
                    constants[2].i = sqsum_workspace.c;
                    constants[3].i = sqsum_workspace.cstep;
                    constants[4].i = sqsum_workspace_reduced.w;
                    constants[5].i = 1;
                    constants[6].i = sqsum_workspace_reduced.c;
                    constants[7].i = sqsum_workspace_reduced.cstep;

                    const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_reduce_sum4_fp32_pack4[pb % 2] : pipeline_groupnorm_reduce_sum4_fp32[pb % 2];

                    cmd.record_pipeline(pipeline, bindings, constants, sqsum_workspace_reduced);

                    pb++;
                }

                sqsum_workspace = sqsum_workspace_reduced;
            }

            // reduce var across channels within each group
            {
                std::vector<VkMat> bindings(2);
                bindings[0] = sqsum_workspace;
                bindings[1] = var_workspace;

                std::vector<vk_constant_type> constants(7);
                constants[0].i = sqsum_workspace.w;
                constants[1].i = 1;
                constants[2].i = sqsum_workspace.c;
                constants[3].i = sqsum_workspace.cstep;
                constants[4].f = (float)(channels_g * size_virtual);
                constants[5].i = group;
                constants[6].i = channels_g;

                const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_reduce_mean_pack4 : pipeline_groupnorm_reduce_mean;

                cmd.record_pipeline(pipeline, bindings, constants, var_workspace);
            }
        }
    }

    // coeffs - per channel
    VkMat coeffs_workspace;
    coeffs_workspace.create(c_virtual, elemsize * 2, elempack * 2, opt.workspace_vkallocator);
    {
        std::vector<VkMat> bindings(5);
        bindings[0] = coeffs_workspace;
        bindings[1] = mean_workspace;
        bindings[2] = var_workspace;
        bindings[3] = gamma_data_gpu;
        bindings[4] = beta_data_gpu;

        std::vector<vk_constant_type> constants(1);
        constants[0].i = c_virtual;

        const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_coeffs_pack4 : pipeline_groupnorm_coeffs;

        cmd.record_pipeline(pipeline, bindings, constants, coeffs_workspace);
    }

    // norm
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = coeffs_workspace;

        std::vector<vk_constant_type> constants(5);
        if (dims == 1 || dims == 2)
        {
            constants[0].i = 3;
            constants[1].i = size_virtual;
            constants[2].i = 1;
            constants[3].i = c_virtual;
            constants[4].i = cstep_virtual;
        }
        else
        {
            constants[0].i = std::min(3, dims);
            constants[1].i = w;
            constants[2].i = h;
            constants[3].i = c;
            constants[4].i = cstep;
        }

        const Pipeline* pipeline = elempack == 4 ? pipeline_groupnorm_norm_pack4 : pipeline_groupnorm_norm;

        VkMat dispatcher = bottom_top_blob;
        if (dims == 1)
        {
            dispatcher.w = size_virtual;
            dispatcher.h = 1;
            dispatcher.c = c_virtual;
        }
        else if (dims == 2)
        {
            dispatcher.w = size_virtual;
            dispatcher.h = 1;
            dispatcher.c = c_virtual;
        }
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
