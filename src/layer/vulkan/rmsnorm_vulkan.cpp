// Copyright 2025 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_vulkan.h"
#include "layer_shader_type.h"

namespace ncnn {

RMSNorm_vulkan::RMSNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    // pack1
    pipeline_rmsnorm_square = 0;
    pipeline_rmsnorm_reduce_sum4_fp16_to_fp32 = 0;
    pipeline_rmsnorm_reduce_sum4_fp32[0] = 0;
    pipeline_rmsnorm_reduce_sum4_fp32[1] = 0;
    pipeline_rmsnorm_reduce_mean = 0;
    pipeline_rmsnorm_coeffs = 0;
    pipeline_rmsnorm_norm = 0;

    // pack4
    pipeline_rmsnorm_square_pack4 = 0;
    pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4 = 0;
    pipeline_rmsnorm_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_rmsnorm_reduce_sum4_fp32_pack4[1] = 0;
    pipeline_rmsnorm_reduce_mean_pack4 = 0;
    pipeline_rmsnorm_coeffs_pack4 = 0;
    pipeline_rmsnorm_norm_pack4 = 0;

    // subgroup
    pipeline_rmsnorm_subgroup = 0;
    pipeline_rmsnorm_subgroup_pack4 = 0;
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
    if (use_subgroup_ops)
    {
        std::vector<vk_specialization_type> specializations(3);
        specializations[0].i = affine;
        specializations[1].f = eps;
        specializations[2].i = 0;

        pipeline_rmsnorm_subgroup = new Pipeline(vkdev);
        pipeline_rmsnorm_subgroup->set_subgroup_size(subgroup_size);
        pipeline_rmsnorm_subgroup->set_local_size_xyz(subgroup_size, 1, 1);
        int ret = pipeline_rmsnorm_subgroup->create(LayerShaderType::rmsnorm_subgroup, opt, specializations);
        if (ret != 0)
            return ret;

        pipeline_rmsnorm_subgroup_pack4 = new Pipeline(vkdev);
        pipeline_rmsnorm_subgroup_pack4->set_subgroup_size(subgroup_size);
        pipeline_rmsnorm_subgroup_pack4->set_local_size_xyz(subgroup_size, 1, 1);
        ret = pipeline_rmsnorm_subgroup_pack4->create(LayerShaderType::rmsnorm_subgroup_pack4, opt, specializations);
        if (ret != 0)
            return ret;

        specializations[2].i = 1;

        pipeline_rmsnorm_cached = new Pipeline(vkdev);
        pipeline_rmsnorm_cached->set_subgroup_size(subgroup_size);
        pipeline_rmsnorm_cached->set_local_size_xyz(subgroup_size, 1, 1);
        ret = pipeline_rmsnorm_cached->create(LayerShaderType::rmsnorm_subgroup, opt, specializations);
        if (ret != 0)
            return ret;

        pipeline_rmsnorm_cached_pack4 = new Pipeline(vkdev);
        pipeline_rmsnorm_cached_pack4->set_subgroup_size(subgroup_size);
        pipeline_rmsnorm_cached_pack4->set_local_size_xyz(subgroup_size, 1, 1);
        ret = pipeline_rmsnorm_cached_pack4->create(LayerShaderType::rmsnorm_subgroup_pack4, opt, specializations);
        if (ret != 0)
            return ret;
    }
    else
    {
        // Reuse the LN reduce_sum4 / reduce_mean size and local workgroup configuration [from LN code].
        // square: only compute x^2; coeffs: a = 1 / sqrt(rms + eps); norm: v = v * a; (if affine: v *= gamma)
        {
            pipeline_rmsnorm_square = new Pipeline(vkdev);
            pipeline_rmsnorm_square->set_optimal_local_size_xyz(8, 8, 1);
            int ret = pipeline_rmsnorm_square->create(LayerShaderType::rmsnorm_square, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_square_pack4 = new Pipeline(vkdev);
            pipeline_rmsnorm_square_pack4->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_square_pack4->create(LayerShaderType::rmsnorm_square_pack4, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;
        }
        {
            // Same as LN's reduce_sum4 (first pass fp16->fp32, then iterative fp32 passes alternating between two pipelines) and reduce_mean (see LN).
            pipeline_rmsnorm_reduce_sum4_fp16_to_fp32 = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_sum4_fp16_to_fp32->set_optimal_local_size_xyz(16, 4, 1);
            int ret = pipeline_rmsnorm_reduce_sum4_fp16_to_fp32->create(LayerShaderType::layernorm_reduce_sum4_fp16_to_fp32, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_sum4_fp32[0] = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_sum4_fp32[0]->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_reduce_sum4_fp32[0]->create(LayerShaderType::layernorm_reduce_sum4_fp32, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_sum4_fp32[1] = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_sum4_fp32[1]->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_reduce_sum4_fp32[1]->create(LayerShaderType::layernorm_reduce_sum4_fp32, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4 = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4->set_optimal_local_size_xyz(16, 4, 1);
            ret = pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4->create(LayerShaderType::layernorm_reduce_sum4_fp16_to_fp32_pack4, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_sum4_fp32_pack4[0] = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_sum4_fp32_pack4[0]->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_reduce_sum4_fp32_pack4[0]->create(LayerShaderType::layernorm_reduce_sum4_fp32_pack4, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_sum4_fp32_pack4[1] = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_sum4_fp32_pack4[1]->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_reduce_sum4_fp32_pack4[1]->create(LayerShaderType::layernorm_reduce_sum4_fp32_pack4, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_mean = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_mean->set_optimal_local_size_xyz(1, 8, 8);
            ret = pipeline_rmsnorm_reduce_mean->create(LayerShaderType::layernorm_reduce_mean, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_reduce_mean_pack4 = new Pipeline(vkdev);
            pipeline_rmsnorm_reduce_mean_pack4->set_optimal_local_size_xyz(1, 8, 8);
            ret = pipeline_rmsnorm_reduce_mean_pack4->create(LayerShaderType::layernorm_reduce_mean_pack4, opt, std::vector<vk_specialization_type>());
            if (ret != 0)
                return ret;
        }

        {
            // coeffs: only eps is used as a specialization constant
            std::vector<vk_specialization_type> specializations(1);
            specializations[0].f = eps;

            pipeline_rmsnorm_coeffs = new Pipeline(vkdev);
            pipeline_rmsnorm_coeffs->set_optimal_local_size_xyz(8, 8, 1);
            int ret = pipeline_rmsnorm_coeffs->create(LayerShaderType::rmsnorm_coeffs, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_coeffs_pack4 = new Pipeline(vkdev);
            pipeline_rmsnorm_coeffs_pack4->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_coeffs_pack4->create(LayerShaderType::rmsnorm_coeffs_pack4, opt, specializations);
            if (ret != 0)
                return ret;
        }
        {
            std::vector<vk_specialization_type> specializations(1);
            specializations[0].i = affine;

            pipeline_rmsnorm_norm = new Pipeline(vkdev);
            pipeline_rmsnorm_norm->set_optimal_local_size_xyz(8, 8, 1);
            int ret = pipeline_rmsnorm_norm->create(LayerShaderType::rmsnorm_norm, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_rmsnorm_norm_pack4 = new Pipeline(vkdev);
            pipeline_rmsnorm_norm_pack4->set_optimal_local_size_xyz(8, 8, 1);
            ret = pipeline_rmsnorm_norm_pack4->create(LayerShaderType::rmsnorm_norm_pack4, opt, specializations);
            if (ret != 0)
                return ret;
        }
    }

    return 0;
}

int RMSNorm_vulkan::destroy_pipeline(const Option&)
{
    // pack1
    delete pipeline_rmsnorm_square;
    delete pipeline_rmsnorm_reduce_sum4_fp16_to_fp32;
    delete pipeline_rmsnorm_reduce_sum4_fp32[0];
    delete pipeline_rmsnorm_reduce_sum4_fp32[1];
    delete pipeline_rmsnorm_reduce_mean;
    delete pipeline_rmsnorm_coeffs;
    delete pipeline_rmsnorm_norm;
    pipeline_rmsnorm_square = 0;
    pipeline_rmsnorm_reduce_sum4_fp16_to_fp32 = 0;
    pipeline_rmsnorm_reduce_sum4_fp32[0] = 0;
    pipeline_rmsnorm_reduce_sum4_fp32[1] = 0;
    pipeline_rmsnorm_reduce_mean = 0;
    pipeline_rmsnorm_coeffs = 0;
    pipeline_rmsnorm_norm = 0;

    // pack4
    delete pipeline_rmsnorm_square_pack4;
    delete pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4;
    delete pipeline_rmsnorm_reduce_sum4_fp32_pack4[0];
    delete pipeline_rmsnorm_reduce_sum4_fp32_pack4[1];
    delete pipeline_rmsnorm_reduce_mean_pack4;
    delete pipeline_rmsnorm_coeffs_pack4;
    delete pipeline_rmsnorm_norm_pack4;
    pipeline_rmsnorm_square_pack4 = 0;
    pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4 = 0;
    pipeline_rmsnorm_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_rmsnorm_reduce_sum4_fp32_pack4[1] = 0;
    pipeline_rmsnorm_reduce_mean_pack4 = 0;
    pipeline_rmsnorm_coeffs_pack4 = 0;
    pipeline_rmsnorm_norm_pack4 = 0;

    delete pipeline_rmsnorm_subgroup;
    pipeline_rmsnorm_subgroup = 0;
    delete pipeline_rmsnorm_subgroup_pack4;
    pipeline_rmsnorm_subgroup_pack4 = 0;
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
    const size_t elemsize = dims == 1 ? bottom_top_blob.elemsize * bottom_top_blob.elempack : bottom_top_blob.elemsize;
    const int elempack = dims == 1 ? 1 : bottom_top_blob.elempack;
    const size_t cstep = dims == 1 ? bottom_top_blob.cstep * bottom_top_blob.elempack : bottom_top_blob.cstep;

    if (affine_size == 0)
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

    const Pipeline* pipeline = elempack == 4 ? pipeline_rmsnorm_subgroup_pack4 : pipeline_rmsnorm_subgroup;
    if (pipeline)
    {
        const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                                  && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                      : opt.use_fp16_packed && !opt.use_fp16_storage);
        // Cache a row when two loads per lane cover its complete storage words.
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

    int num_groups_total = num_groups_per_channel * channels;
    VkMat rms_workspace(num_groups_total, 4u * elempack, elempack, opt.workspace_vkallocator);

    {
        // 1) x -> x^2
        VkMat square_workspace(w, h, channels, elemsize, elempack, opt.workspace_vkallocator);
        {
            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_top_blob;
            bindings[1] = square_workspace;

            std::vector<vk_constant_type> constants(4);
            constants[0].i = w;
            constants[1].i = h;
            constants[2].i = channels;
            constants[3].i = cstep;

            const Pipeline* pipe_sq = elempack == 4 ? pipeline_rmsnorm_square_pack4 : pipeline_rmsnorm_square;

            cmd.record_pipeline(pipe_sq, bindings, constants, square_workspace);
        }

        // 2) reduce sum4 (square) -> ... -> mean
        {
            int reduced_w = (group_size + 3) / 4;
            VkMat sqsum_workspace;
            sqsum_workspace.create(reduced_w, num_groups_per_channel, channels, 4u * elempack, elempack, opt.workspace_vkallocator);

            {
                std::vector<VkMat> bindings(2);
                bindings[0] = square_workspace;
                bindings[1] = sqsum_workspace;

                std::vector<vk_constant_type> constants(8);
                constants[0].i = group_size;
                constants[1].i = num_groups_per_channel;
                constants[2].i = channels;
                constants[3].i = square_workspace.cstep;
                constants[4].i = reduced_w;
                constants[5].i = num_groups_per_channel;
                constants[6].i = channels;
                constants[7].i = sqsum_workspace.cstep;

                VkMat dispatcher;
                dispatcher.w = reduced_w;
                dispatcher.h = num_groups_per_channel;
                dispatcher.c = channels;
                const Pipeline* p_reduce = elempack == 4 ? pipeline_rmsnorm_reduce_sum4_fp16_to_fp32_pack4
                                           : pipeline_rmsnorm_reduce_sum4_fp16_to_fp32;
                cmd.record_pipeline(p_reduce, bindings, constants, dispatcher);
            }
            int pb = 1;
            while (sqsum_workspace.w > 1)
            {
                int current_w = sqsum_workspace.w;
                reduced_w = (current_w + 3) / 4;

                VkMat sqsum_reduced;
                sqsum_reduced.create(reduced_w, num_groups_per_channel, channels, 4u * elempack, elempack, opt.workspace_vkallocator);

                std::vector<VkMat> bindings(2);
                bindings[0] = sqsum_workspace;
                bindings[1] = sqsum_reduced;

                std::vector<vk_constant_type> constants(8);
                constants[0].i = current_w;
                constants[1].i = num_groups_per_channel;
                constants[2].i = channels;
                constants[3].i = sqsum_workspace.cstep;
                constants[4].i = reduced_w;
                constants[5].i = num_groups_per_channel;
                constants[6].i = channels;
                constants[7].i = sqsum_reduced.cstep;

                VkMat dispatcher;
                dispatcher.w = reduced_w;
                dispatcher.h = num_groups_per_channel;
                dispatcher.c = channels;
                const Pipeline* p_iter = elempack == 4 ? pipeline_rmsnorm_reduce_sum4_fp32_pack4[pb % 2]
                                         : pipeline_rmsnorm_reduce_sum4_fp32[pb % 2];
                cmd.record_pipeline(p_iter, bindings, constants, dispatcher);
                pb++;
                sqsum_workspace = sqsum_reduced;
            }

            {
                std::vector<VkMat> bindings(2);
                bindings[0] = sqsum_workspace;
                bindings[1] = rms_workspace;

                std::vector<vk_constant_type> constants(5);
                constants[0].i = sqsum_workspace.w;
                constants[1].i = num_groups_per_channel;
                constants[2].i = channels;
                constants[3].i = sqsum_workspace.cstep;
                constants[4].f = (float)group_size;

                VkMat dispatcher;
                dispatcher.w = 1;
                dispatcher.h = num_groups_per_channel;
                dispatcher.c = channels;
                const Pipeline* p_mean = elempack == 4 ? pipeline_rmsnorm_reduce_mean_pack4 : pipeline_rmsnorm_reduce_mean;
                cmd.record_pipeline(p_mean, bindings, constants, dispatcher);
            }
        }
    }

    // 3) coeffs (a) from rms
    VkMat coeffs_workspace(num_groups_total, 4u * elempack, elempack, opt.workspace_vkallocator); // only a, no b
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = coeffs_workspace;
        bindings[1] = rms_workspace;

        std::vector<vk_constant_type> constants(2);
        constants[0].i = num_groups_per_channel;
        constants[1].i = channels;

        VkMat dispatcher;
        dispatcher.w = 1;
        dispatcher.h = num_groups_per_channel;
        dispatcher.c = channels;
        const Pipeline* p_coeffs = elempack == 4 ? pipeline_rmsnorm_coeffs_pack4 : pipeline_rmsnorm_coeffs;
        cmd.record_pipeline(p_coeffs, bindings, constants, dispatcher);
    }

    // 4) norm: v = v * a; (affine? v *= gamma)
    {
        std::vector<VkMat> bindings(3);
        bindings[0] = bottom_top_blob;
        bindings[1] = coeffs_workspace;
        bindings[2] = gamma_data_gpu;

        std::vector<vk_constant_type> constants(5);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = channels;
        constants[3].i = cstep;
        constants[4].i = group_size;

        const Pipeline* p_norm = elempack == 4 ? pipeline_rmsnorm_norm_pack4 : pipeline_rmsnorm_norm;

        VkMat dispatcher;
        dispatcher.w = w;
        dispatcher.h = h;
        dispatcher.c = channels;
        cmd.record_pipeline(p_norm, bindings, constants, dispatcher);
    }
    return 0;
}

} // namespace ncnn
