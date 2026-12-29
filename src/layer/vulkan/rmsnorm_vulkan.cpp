// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>
#include <utility>

namespace ncnn {

RMSNorm_vulkan::RMSNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    for (int i = 0; i < 2; i++)
    {
        cached_k[i] = 0;
    }
    use_subgroup_pipeline = false;
    single_local_size_x = 64;
    reduce_size_x = 128;
}

int RMSNorm_vulkan::create_pipeline(const Option& opt)
{
    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool use_subgroup_ops = opt.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                  && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops;
    use_subgroup_pipeline = use_subgroup_ops;

    const bool use_rmsnorm_opt = resolve_vulkan_variant_mode(opt.use_vulkan_tiled_decode, "NCNN_VULKAN_ENABLE_RMSNORM_OPT", "NCNN_VULKAN_DISABLE_RMSNORM_OPT");

    const bool legacy_adreno = vkdev->info.vendor_id() == 0x5143 && !vkdev->info.queryMaintenance4Features().maintenance4;

    int local_size_x = 0;
    if (use_rmsnorm_opt)
    {
        local_size_x = std::min(std::max(subgroup_size, 8), 128);
        if (!legacy_adreno || !use_subgroup_ops)
        {
            while (local_size_x < affine_size && local_size_x < 128)
                local_size_x = std::min(local_size_x * 2, 128);
        }
    }
    else
    {
        local_size_x = use_subgroup_ops ? subgroup_size : 64;
        local_size_x = std::min(std::max(local_size_x, 8), 128);
    }
    single_local_size_x = local_size_x;
    reduce_size_x = vkdev->info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, subgroup_size));

    Option opt_pipeline = opt;
    opt_pipeline.use_subgroup_ops = use_subgroup_ops;

    static const int k_cands[4] = {4, 8, 16, 32};
    const int max_k = vkdev->info.prefer_shader_local_memory() ? 32 : 16;

    for (int elempack_idx = 0; elempack_idx < 2; elempack_idx++)
    {
        const int elempack = elempack_idx == 0 ? 1 : 4;
        const int single_shader = elempack_idx == 0 ? LayerShaderType::rmsnorm : LayerShaderType::rmsnorm_pack4;
        const int reduce_shader = elempack_idx == 0 ? LayerShaderType::rmsnorm_reduce : LayerShaderType::rmsnorm_reduce_pack4;

        const int packed_values_per_iter = elempack == 1 && !opt.use_bf16_storage
                                           && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                               : opt.use_fp16_packed && !opt.use_fp16_storage) ? 2 : 1;
        const int min_elements = packed_values_per_iter == 2 ? 2 : 1;

        int cache_k = 0;
        if (use_rmsnorm_opt && affine_size > single_local_size_x * packed_values_per_iter && affine_size >= min_elements)
        {
            for (int i = 0; i < 4; i++)
            {
                if (k_cands[i] <= max_k && affine_size <= single_local_size_x * k_cands[i] * packed_values_per_iter)
                {
                    cache_k = k_cands[i];
                    break;
                }
            }
        }

        // general single-pass pipeline, cache_k = 0
        {
            std::unique_ptr<Pipeline> pipeline(new Pipeline(vkdev));
            if (use_subgroup_pipeline)
                pipeline->set_subgroup_size(subgroup_size);
            pipeline->set_local_size_xyz(single_local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(4);
            specializations[0].i = affine;
            specializations[1].f = eps;
            specializations[2].i = 0;
            specializations[3].i = (int)pipeline->local_size_x();

            int ret = pipeline->create(single_shader, opt_pipeline, specializations);
            if (ret != 0)
            {
                pipeline.reset();
                return ret;
            }
            pipeline_rmsnorm[elempack_idx] = std::move(pipeline);
        }

        // register-cached single-pass pipeline for the affine bucket
        cached_k[elempack_idx] = 0;
        pipeline_rmsnorm_cached[elempack_idx].reset();
        if (use_rmsnorm_opt && cache_k > 0)
        {
            std::unique_ptr<Pipeline> pipeline(new Pipeline(vkdev));
            if (use_subgroup_pipeline)
                pipeline->set_subgroup_size(subgroup_size);
            pipeline->set_local_size_xyz(single_local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(4);
            specializations[0].i = affine;
            specializations[1].f = eps;
            specializations[2].i = cache_k;
            specializations[3].i = (int)pipeline->local_size_x();

            int ret = pipeline->create(single_shader, opt_pipeline, specializations);
            if (ret != 0)
            {
                pipeline.reset();
            }
            else
            {
                pipeline_rmsnorm_cached[elempack_idx] = std::move(pipeline);
                cached_k[elempack_idx] = cache_k;
            }
        }

        for (int stage = 0; stage < 4; stage++)
        {
            pipeline_rmsnorm_reduce[elempack_idx][stage].reset();
            if (!use_rmsnorm_opt)
                continue;

            std::unique_ptr<Pipeline> pipeline(new Pipeline(vkdev));
            pipeline->set_local_size_xyz(reduce_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(4);
            specializations[0].i = affine;
            specializations[1].f = eps;
            specializations[2].i = (int)pipeline->local_size_x();
            specializations[3].i = stage;

            int ret = pipeline->create(reduce_shader, opt_pipeline, specializations);
            if (ret != 0)
            {
                pipeline.reset();
                return ret;
            }
            pipeline_rmsnorm_reduce[elempack_idx][stage] = std::move(pipeline);
        }
    }

    return 0;
}

int RMSNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    for (int i = 0; i < 2; i++)
    {
        pipeline_rmsnorm[i].reset();
        pipeline_rmsnorm_cached[i].reset();
        for (int s = 0; s < 4; s++)
            pipeline_rmsnorm_reduce[i][s].reset();
    }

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

    if (elempack != 1 && elempack != 4)
        return -1;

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

    const int elempack_idx = elempack == 4 ? 1 : 0;
    const int packed_values_per_iter = elempack == 1 && !opt.use_bf16_storage
                                       && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                           : opt.use_fp16_packed && !opt.use_fp16_storage) ? 2 : 1;

    // split reduce (tile partials + fused final merge & apply for small tile counts,
    // or tile partials + once-per-row merge + apply for large tile counts) with subgroup reductions
    const Pipeline* pipeline_reduce0 = pipeline_rmsnorm_reduce[elempack_idx][0].get();
    const Pipeline* pipeline_reduce1 = pipeline_rmsnorm_reduce[elempack_idx][1].get();
    const Pipeline* pipeline_reduce2 = pipeline_rmsnorm_reduce[elempack_idx][2].get();
    const Pipeline* pipeline_reduce3 = pipeline_rmsnorm_reduce[elempack_idx][3].get();
    const int reduce_ls = reduce_size_x;
    const int tile_size = reduce_ls * 8;
    const int wave = std::max(2u, vkdev->info.min_subgroup_size());
    const size_t groups = (size_t)num_groups_per_channel * channels;
    const int tiles = (group_size - 1) / tile_size + 1;
    const int max_tiles = (int)std::min<uint32_t>(vkdev->info.max_workgroup_count_x(), (uint32_t)(INT_MAX / reduce_ls));
    const int max_fused_tiles = 64;
    const bool use_fused = tiles <= max_fused_tiles;
    if (pipeline_reduce0 && (use_fused ? pipeline_reduce1 != 0 : (pipeline_reduce2 && pipeline_reduce3))
            && tiles >= wave && groups < (size_t)wave && tiles <= max_tiles
            && bottom_top_blob.total() <= (size_t)INT_MAX / bottom_top_blob.elempack)
    {
        const int rows = (int)groups;
        const int total = (channels - 1) * (int)cstep + num_groups_per_channel * group_size;
        std::vector<VkMat> bindings(4);
        bindings[0] = bottom_top_blob;
        bindings[1] = gamma_data_gpu;
        bindings[2].create(rows * tiles, 4u * elempack, elempack, opt.workspace_vkallocator);
        bindings[3].create(rows, 4u * elempack, elempack, opt.workspace_vkallocator);
        if (bindings[2].empty() || bindings[3].empty())
            return -100;

        std::vector<vk_constant_type> constants(5);
        constants[0].i = group_size;
        constants[1].i = (int)cstep;
        constants[2].i = num_groups_per_channel;
        constants[3].i = tiles;
        constants[4].i = total;

        VkMat dispatcher;
        dispatcher.w = tiles * (int)pipeline_reduce0->local_size_x();
        dispatcher.h = rows;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_reduce0, bindings, constants, dispatcher);

        if (use_fused)
        {
            dispatcher.w = tiles * (int)pipeline_reduce1->local_size_x();
            dispatcher.h = rows;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_reduce1, bindings, constants, dispatcher);
        }
        else
        {
            dispatcher.w = (int)pipeline_reduce2->local_size_x();
            dispatcher.h = rows;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_reduce2, bindings, constants, dispatcher);

            dispatcher.w = tiles * (int)pipeline_reduce3->local_size_x();
            dispatcher.h = rows;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_reduce3, bindings, constants, dispatcher);
        }
        return 0;
    }

    // single workgroup per row with register-cached buckets when the row fits in K iterations per lane
    const Pipeline* pipeline = pipeline_rmsnorm[elempack_idx].get();
    const int ls = single_local_size_x;
    const int min_elements = packed_values_per_iter == 2 ? 2 : 1;
    if (pipeline && cached_k[elempack_idx] > 0 && pipeline_rmsnorm_cached[elempack_idx]
            && group_size > ls * packed_values_per_iter && group_size >= min_elements
            && group_size <= ls * cached_k[elempack_idx] * packed_values_per_iter)
    {
        pipeline = pipeline_rmsnorm_cached[elempack_idx].get();
    }
    if (!pipeline)
        return -1;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_top_blob;
    bindings[1] = gamma_data_gpu;

    std::vector<vk_constant_type> constants(2);
    constants[0].i = group_size;
    constants[1].i = (int)cstep;

    VkMat dispatcher;
    dispatcher.w = (int)pipeline->local_size_x();
    dispatcher.h = num_groups_per_channel;
    dispatcher.c = channels;

    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    return 0;
}

} // namespace ncnn
