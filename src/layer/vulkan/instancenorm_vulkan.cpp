// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

InstanceNorm_vulkan::InstanceNorm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_instancenorm_reduce_sum4_fp16_to_fp32 = 0;
    pipeline_instancenorm_reduce_sum4_fp32[0] = 0;
    pipeline_instancenorm_reduce_sum4_fp32[1] = 0;
    pipeline_instancenorm_reduce_mean = 0;
    pipeline_instancenorm_sub_mean_square = 0;
    pipeline_instancenorm_coeffs = 0;
    pipeline_instancenorm_norm = 0;

    pipeline_instancenorm_reduce_sum4_fp16_to_fp32_pack4 = 0;
    pipeline_instancenorm_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_instancenorm_reduce_sum4_fp32_pack4[1] = 0;
    pipeline_instancenorm_reduce_mean_pack4 = 0;
    pipeline_instancenorm_sub_mean_square_pack4 = 0;
    pipeline_instancenorm_coeffs_pack4 = 0;
    pipeline_instancenorm_norm_pack4 = 0;

    pipeline_instancenorm_reduce_subgroup = 0;
    pipeline_instancenorm_reduce_subgroup_pack4 = 0;
    pipeline_instancenorm_reduce_subgroups = 0;
    pipeline_instancenorm_reduce_subgroups_pack4 = 0;
    pipeline_instancenorm_apply_stats = 0;
    pipeline_instancenorm_apply_stats_pack4 = 0;
}

int InstanceNorm_vulkan::create_pipeline(const Option& opt)
{
    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    bool use_subgroup_ops = opt.use_subgroup_ops && ((support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops);
    if (subgroup_size < 4 || subgroup_size > 128)
    {
        // sanitize wired subgroup_size
        use_subgroup_ops = false;
    }
    if (use_subgroup_ops)
    {
        const uint32_t max_threads = std::min(std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations()),
                                              subgroup_size * vkdev->info.max_compute_workgroup_subgroups());
        const int target_threads = vkdev->info.prefer_shader_local_memory() ? 128 : 64;
        const int local_size_x = std::max(subgroup_size, max_threads >= (uint32_t)target_threads ? target_threads : subgroup_size);

        std::vector<vk_specialization_type> specializations(4);
        specializations[0].f = eps;
        specializations[1].i = affine;

        const int subgroup_count = local_size_x / subgroup_size;
        const bool use_independent_subgroups = subgroup_count > 1 && (support_subgroup_ops & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
        Pipeline** pipelines[] = {&pipeline_instancenorm_reduce_subgroup, &pipeline_instancenorm_reduce_subgroup_pack4,
                                  &pipeline_instancenorm_reduce_subgroups, &pipeline_instancenorm_reduce_subgroups_pack4
                                 };
        for (int i = 0; i < (use_independent_subgroups ? 4 : 2); i++)
        {
            Pipeline* pipeline = new Pipeline(vkdev);
            *pipelines[i] = pipeline;
            if (i < 2)
                pipeline->set_local_size_xyz(local_size_x, 1, 1);
            else
                pipeline->set_local_size_xyz(subgroup_size, subgroup_count, 1);
            specializations[2].i = pipeline->local_size_x();
            specializations[3].i = i < 2 ? 0 : pipeline->local_size_y();
            const int ret = pipeline->create(i % 2 == 0 ? LayerShaderType::instancenorm_reduce_subgroup : LayerShaderType::instancenorm_reduce_subgroup_pack4,
                                             opt, specializations);
            if (ret != 0)
                return ret;
        }

        specializations.resize(1);
        specializations[0].i = affine;

        pipeline_instancenorm_apply_stats = new Pipeline(vkdev);
        pipeline_instancenorm_apply_stats->set_optimal_local_size_xyz(64, 1, 1);
        int ret = pipeline_instancenorm_apply_stats->create(LayerShaderType::instancenorm_apply_stats, opt, specializations);
        if (ret != 0)
            return ret;

        pipeline_instancenorm_apply_stats_pack4 = new Pipeline(vkdev);
        pipeline_instancenorm_apply_stats_pack4->set_optimal_local_size_xyz(64, 1, 1);
        return pipeline_instancenorm_apply_stats_pack4->create(LayerShaderType::instancenorm_apply_stats_pack4, opt, specializations);
    }

    // Shape parameters come from the VkMat at dispatch time.
    const std::vector<vk_specialization_type> empty;
    const std::vector<vk_specialization_type> mean(4);
    const std::vector<vk_specialization_type> variance(10);
    const std::vector<vk_specialization_type> norm(5);
    std::vector<vk_specialization_type> coeffs(3);
    coeffs[0].f = eps;
    coeffs[1].i = affine;

    Pipeline** pipelines[2][7] = {
        {   &pipeline_instancenorm_reduce_sum4_fp16_to_fp32,
            &pipeline_instancenorm_reduce_sum4_fp32[0],
            &pipeline_instancenorm_reduce_sum4_fp32[1],
            &pipeline_instancenorm_reduce_mean,
            &pipeline_instancenorm_sub_mean_square,
            &pipeline_instancenorm_coeffs,
            &pipeline_instancenorm_norm
        },
        {   &pipeline_instancenorm_reduce_sum4_fp16_to_fp32_pack4,
            &pipeline_instancenorm_reduce_sum4_fp32_pack4[0],
            &pipeline_instancenorm_reduce_sum4_fp32_pack4[1],
            &pipeline_instancenorm_reduce_mean_pack4,
            &pipeline_instancenorm_sub_mean_square_pack4,
            &pipeline_instancenorm_coeffs_pack4,
            &pipeline_instancenorm_norm_pack4
        },
    };
    const int shader_types[2][7] = {
        {   LayerShaderType::instancenorm_reduce_sum4_fp16_to_fp32,
            LayerShaderType::instancenorm_reduce_sum4_fp32,
            LayerShaderType::instancenorm_reduce_sum4_fp32,
            LayerShaderType::instancenorm_reduce_mean,
            LayerShaderType::instancenorm_sub_mean_square,
            LayerShaderType::instancenorm_coeffs,
            LayerShaderType::instancenorm_norm
        },
        {   LayerShaderType::instancenorm_reduce_sum4_fp16_to_fp32_pack4,
            LayerShaderType::instancenorm_reduce_sum4_fp32_pack4,
            LayerShaderType::instancenorm_reduce_sum4_fp32_pack4,
            LayerShaderType::instancenorm_reduce_mean_pack4,
            LayerShaderType::instancenorm_sub_mean_square_pack4,
            LayerShaderType::instancenorm_coeffs_pack4,
            LayerShaderType::instancenorm_norm_pack4
        },
    };
    const std::vector<vk_specialization_type>* specializations[7] = {&empty, &empty, &empty, &mean, &variance, &coeffs, &norm};
    const int local_sizes[7][3] = {{16, 1, 4}, {16, 1, 4}, {16, 1, 4}, {64, 1, 1}, {4, 4, 4}, {64, 1, 1}, {4, 4, 4}};

    for (int pack = 0; pack < 2; pack++)
    {
        for (int i = 0; i < 7; i++)
        {
            Pipeline* pipeline = new Pipeline(vkdev);
            *pipelines[pack][i] = pipeline;
            pipeline->set_optimal_local_size_xyz(local_sizes[i][0], local_sizes[i][1], local_sizes[i][2]);
            const int ret = pipeline->create(shader_types[pack][i], opt, *specializations[i]);
            if (ret != 0)
                return ret;
        }
    }

    return 0;
}

int InstanceNorm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_instancenorm_reduce_sum4_fp16_to_fp32;
    pipeline_instancenorm_reduce_sum4_fp16_to_fp32 = 0;

    delete pipeline_instancenorm_reduce_sum4_fp32[0];
    delete pipeline_instancenorm_reduce_sum4_fp32[1];
    pipeline_instancenorm_reduce_sum4_fp32[0] = 0;
    pipeline_instancenorm_reduce_sum4_fp32[1] = 0;

    delete pipeline_instancenorm_reduce_mean;
    pipeline_instancenorm_reduce_mean = 0;

    delete pipeline_instancenorm_sub_mean_square;
    pipeline_instancenorm_sub_mean_square = 0;

    delete pipeline_instancenorm_coeffs;
    pipeline_instancenorm_coeffs = 0;

    delete pipeline_instancenorm_norm;
    pipeline_instancenorm_norm = 0;

    delete pipeline_instancenorm_reduce_sum4_fp16_to_fp32_pack4;
    pipeline_instancenorm_reduce_sum4_fp16_to_fp32_pack4 = 0;

    delete pipeline_instancenorm_reduce_sum4_fp32_pack4[0];
    delete pipeline_instancenorm_reduce_sum4_fp32_pack4[1];
    pipeline_instancenorm_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_instancenorm_reduce_sum4_fp32_pack4[1] = 0;

    delete pipeline_instancenorm_reduce_mean_pack4;
    pipeline_instancenorm_reduce_mean_pack4 = 0;

    delete pipeline_instancenorm_sub_mean_square_pack4;
    pipeline_instancenorm_sub_mean_square_pack4 = 0;

    delete pipeline_instancenorm_coeffs_pack4;
    pipeline_instancenorm_coeffs_pack4 = 0;

    delete pipeline_instancenorm_norm_pack4;
    pipeline_instancenorm_norm_pack4 = 0;

    delete pipeline_instancenorm_apply_stats;
    pipeline_instancenorm_apply_stats = 0;
    delete pipeline_instancenorm_apply_stats_pack4;
    pipeline_instancenorm_apply_stats_pack4 = 0;

    delete pipeline_instancenorm_reduce_subgroup;
    pipeline_instancenorm_reduce_subgroup = 0;
    delete pipeline_instancenorm_reduce_subgroup_pack4;
    delete pipeline_instancenorm_reduce_subgroups;
    delete pipeline_instancenorm_reduce_subgroups_pack4;
    pipeline_instancenorm_reduce_subgroup_pack4 = 0;
    pipeline_instancenorm_reduce_subgroups = 0;
    pipeline_instancenorm_reduce_subgroups_pack4 = 0;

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
    size_t elemsize = bottom_top_blob.elemsize;
    int elempack = bottom_top_blob.elempack;

    const Pipeline* pipeline_reduce = elempack == 4 ? pipeline_instancenorm_reduce_subgroup_pack4 : pipeline_instancenorm_reduce_subgroup;
    if (pipeline_reduce)
    {
        const int spatial_size = size;
        const int channel_stride = (int)bottom_top_blob.cstep;
        const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                                  && (opt.use_bf16_packed ? !vkdev->info.query16BitStorageFeatures().storageBuffer16BitAccess
                                      : opt.use_fp16_packed && !opt.use_fp16_storage);
        // Fusing is safe when a workgroup owns every storage word it updates.
        const bool fused = !packed_words || channel_stride % 2 == 0;

        const Pipeline* subgroup_pipeline = elempack == 4 ? pipeline_instancenorm_reduce_subgroups_pack4 : pipeline_instancenorm_reduce_subgroups;
        int channel_batch = 1;
        if (fused && subgroup_pipeline)
        {
            const int lanes = subgroup_pipeline->local_size_x();
            const int subgroups = subgroup_pipeline->local_size_y();
            const int words = packed_words ? (spatial_size + 1) / 2 : spatial_size;
            const int tiles = (words - 1) / lanes + 1;
            // Distribute independent channels when fewer subgroups are needed
            // per channel. For software-packed words, keep enough workgroups
            // to cover each iteration of the unpacking loop.
            const int waves = packed_words ? tiles : 1;
            if (tiles < subgroups && c / subgroups / lanes >= waves)
            {
                channel_batch = subgroups;
                pipeline_reduce = subgroup_pipeline;
            }
        }

        std::vector<VkMat> bindings(4);
        bindings[0] = bottom_top_blob;
        bindings[1] = gamma_data_gpu;
        bindings[2] = beta_data_gpu;
        if (!fused)
        {
            bindings[3].create(c * 3, 4u * elempack, elempack, opt.workspace_vkallocator);
            if (bindings[3].empty())
                return -100;
        }

        std::vector<vk_constant_type> constants(5);
        constants[0].i = spatial_size;
        constants[1].i = channel_stride;
        constants[2].i = 1;
        constants[3].i = fused ? 1 : 0;
        constants[4].i = c;

        VkMat dispatcher;
        dispatcher.w = pipeline_reduce->local_size_x();
        dispatcher.h = (c - 1) / channel_batch + 1;
        dispatcher.h *= pipeline_reduce->local_size_y();
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_reduce, bindings, constants, dispatcher);

        if (!fused)
        {
            const Pipeline* pipeline_apply = elempack == 4 ? pipeline_instancenorm_apply_stats_pack4 : pipeline_instancenorm_apply_stats;
            constants.resize(4);
            constants[2].i = c;
            constants[3].i = 1;
            dispatcher.w = spatial_size;
            dispatcher.h = 1;
            dispatcher.c = c;
            if (packed_words)
                dispatcher.w = (spatial_size + 1) / 2;
            if (packed_words && channel_stride % 2 != 0)
            {
                dispatcher.w = (spatial_size * c + 1) / 2;
                dispatcher.c = 1;
            }
            cmd.record_pipeline(pipeline_apply, bindings, constants, dispatcher);
        }
        return 0;
    }

    // mean and var
    VkMat mean_workspace(c, 4u * elempack, elempack, opt.workspace_vkallocator);
    VkMat var_workspace(c, 4u * elempack, elempack, opt.workspace_vkallocator);

    {
        // mean
        {
            // reduce sum
            VkMat sum_workspace;
            {
                int reduced_w = (size + 3) / 4;
                int reduced_h = 1;
                int reduced_c = bottom_top_blob.c;

                sum_workspace.create(reduced_w, reduced_h, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);
                {
                    std::vector<VkMat> bindings(2);
                    bindings[0] = bottom_top_blob;
                    bindings[1] = sum_workspace;

                    std::vector<vk_constant_type> constants(8);
                    constants[0].i = size;
                    constants[1].i = 1;
                    constants[2].i = bottom_top_blob.c;
                    constants[3].i = bottom_top_blob.cstep;
                    constants[4].i = sum_workspace.w;
                    constants[5].i = 1;
                    constants[6].i = sum_workspace.c;
                    constants[7].i = sum_workspace.cstep;

                    const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_reduce_sum4_fp16_to_fp32_pack4 : pipeline_instancenorm_reduce_sum4_fp16_to_fp32;

                    cmd.record_pipeline(pipeline, bindings, constants, sum_workspace);
                }
            }

            int pb = 0;
            while (sum_workspace.w > 4)
            {
                int reduced_w = (sum_workspace.w + 3) / 4;
                int reduced_h = 1;
                int reduced_c = sum_workspace.c;

                VkMat sum_workspace_reduced;
                sum_workspace_reduced.create(reduced_w, reduced_h, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);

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

                    const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_reduce_sum4_fp32_pack4[pb % 2] : pipeline_instancenorm_reduce_sum4_fp32[pb % 2];

                    cmd.record_pipeline(pipeline, bindings, constants, sum_workspace_reduced);

                    pb++;
                }

                sum_workspace = sum_workspace_reduced;
            }

            {
                std::vector<VkMat> bindings(2);
                bindings[0] = sum_workspace;
                bindings[1] = mean_workspace;

                std::vector<vk_constant_type> constants(5);
                constants[0].i = sum_workspace.w;
                constants[1].i = 1;
                constants[2].i = sum_workspace.c;
                constants[3].i = sum_workspace.cstep;
                constants[4].f = size;

                const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_reduce_mean_pack4 : pipeline_instancenorm_reduce_mean;

                cmd.record_pipeline(pipeline, bindings, constants, mean_workspace);
            }
        }

        // var
        {
            // sub mean and square
            VkMat square_workspace;
            square_workspace.create(w, h, c, 4u * elempack, elempack, opt.workspace_vkallocator);
            {
                std::vector<VkMat> bindings(3);
                bindings[0] = bottom_top_blob;
                bindings[1] = mean_workspace;
                bindings[2] = square_workspace;

                std::vector<vk_constant_type> constants(10);
                constants[0].i = std::min(3, bottom_top_blob.dims);
                constants[1].i = bottom_top_blob.w;
                constants[2].i = h;
                constants[3].i = bottom_top_blob.c;
                constants[4].i = bottom_top_blob.cstep;
                constants[5].i = square_workspace.dims;
                constants[6].i = square_workspace.w;
                constants[7].i = square_workspace.h;
                constants[8].i = square_workspace.c;
                constants[9].i = square_workspace.cstep;

                const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_sub_mean_square_pack4 : pipeline_instancenorm_sub_mean_square;

                cmd.record_pipeline(pipeline, bindings, constants, square_workspace);
            }

            // reduce square
            VkMat sqsum_workspace;
            {
                int reduced_w = (size + 3) / 4;
                int reduced_h = 1;
                int reduced_c = square_workspace.c;

                sqsum_workspace.create(reduced_w, reduced_h, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);

                {
                    std::vector<VkMat> bindings(2);
                    bindings[0] = square_workspace;
                    bindings[1] = sqsum_workspace;

                    std::vector<vk_constant_type> constants(8);
                    constants[0].i = size;
                    constants[1].i = 1;
                    constants[2].i = square_workspace.c;
                    constants[3].i = square_workspace.cstep;
                    constants[4].i = sqsum_workspace.w;
                    constants[5].i = 1;
                    constants[6].i = sqsum_workspace.c;
                    constants[7].i = sqsum_workspace.cstep;

                    const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_reduce_sum4_fp32_pack4[0] : pipeline_instancenorm_reduce_sum4_fp32[0];

                    cmd.record_pipeline(pipeline, bindings, constants, sqsum_workspace);
                }
            }

            int pb = 1;
            while (sqsum_workspace.w > 4)
            {
                int reduced_w = (sqsum_workspace.w + 3) / 4;
                int reduced_h = 1;
                int reduced_c = sqsum_workspace.c;

                VkMat sqsum_workspace_reduced;
                sqsum_workspace_reduced.create(reduced_w, reduced_h, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);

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

                    const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_reduce_sum4_fp32_pack4[pb % 2] : pipeline_instancenorm_reduce_sum4_fp32[pb % 2];

                    cmd.record_pipeline(pipeline, bindings, constants, sqsum_workspace_reduced);

                    pb++;
                }

                sqsum_workspace = sqsum_workspace_reduced;
            }

            {
                std::vector<VkMat> bindings(2);
                bindings[0] = sqsum_workspace;
                bindings[1] = var_workspace;

                std::vector<vk_constant_type> constants(5);
                constants[0].i = sqsum_workspace.w;
                constants[1].i = 1;
                constants[2].i = sqsum_workspace.c;
                constants[3].i = sqsum_workspace.cstep;
                constants[4].f = size;

                const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_reduce_mean_pack4 : pipeline_instancenorm_reduce_mean;

                cmd.record_pipeline(pipeline, bindings, constants, var_workspace);
            }
        }
    }

    // coeffs
    VkMat coeffs_workspace;
    coeffs_workspace.create(c, elemsize * 2, elempack * 2, opt.workspace_vkallocator);
    {
        std::vector<VkMat> bindings(5);
        bindings[0] = coeffs_workspace;
        bindings[1] = mean_workspace;
        bindings[2] = var_workspace;
        bindings[3] = gamma_data_gpu;
        bindings[4] = beta_data_gpu;

        std::vector<vk_constant_type> constants(1);
        constants[0].i = c;

        const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_coeffs_pack4 : pipeline_instancenorm_coeffs;

        cmd.record_pipeline(pipeline, bindings, constants, coeffs_workspace);
    }

    // norm
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = coeffs_workspace;

        std::vector<vk_constant_type> constants(5);
        constants[0].i = std::min(3, bottom_top_blob.dims);
        constants[1].i = bottom_top_blob.w;
        constants[2].i = h;
        constants[3].i = bottom_top_blob.c;
        constants[4].i = bottom_top_blob.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_instancenorm_norm_pack4 : pipeline_instancenorm_norm;

        cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);
    }

    return 0;
}

} // namespace ncnn
