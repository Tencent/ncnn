// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Normalize_vulkan::Normalize_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_normalize_reduce_sum4_fp16_to_fp32 = 0;
    pipeline_normalize_reduce_sum4_fp32[0] = 0;
    pipeline_normalize_reduce_sum4_fp32[1] = 0;
    pipeline_normalize_coeffs = 0;
    pipeline_normalize_norm = 0;

    pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4 = 0;
    pipeline_normalize_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_normalize_reduce_sum4_fp32_pack4[1] = 0;
    pipeline_normalize_coeffs_pack4 = 0;
    pipeline_normalize_norm_pack4 = 0;
}

int Normalize_vulkan::create_pipeline(const Option& opt)
{
    if (!across_spatial && !across_channel)
        return 0;

    const Mat& shape = top_shapes.empty() ? Mat() : top_shapes[0];

    {
        std::vector<vk_specialization_type> specializations(2);
        specializations[0].i = across_spatial;
        specializations[1].i = across_channel;

        Mat local_size_xyz; // TODO select by across_channel / across_spatial

        // pack1
        if (shape.dims == 0 || shape.elempack == 1)
        {
            pipeline_normalize_reduce_sum4_fp16_to_fp32 = new Pipeline(vkdev);
            pipeline_normalize_reduce_sum4_fp16_to_fp32->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_reduce_sum4_fp16_to_fp32->create(LayerShaderType::normalize_reduce_sum4_fp16_to_fp32, opt, specializations);

            pipeline_normalize_reduce_sum4_fp32[0] = new Pipeline(vkdev);
            pipeline_normalize_reduce_sum4_fp32[0]->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_reduce_sum4_fp32[0]->create(LayerShaderType::normalize_reduce_sum4_fp32, opt, specializations);
            pipeline_normalize_reduce_sum4_fp32[1] = new Pipeline(vkdev);
            pipeline_normalize_reduce_sum4_fp32[1]->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_reduce_sum4_fp32[1]->create(LayerShaderType::normalize_reduce_sum4_fp32, opt, specializations);
        }

        // pack4
        if (shape.dims == 0 || shape.elempack == 4)
        {
            pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4 = new Pipeline(vkdev);
            pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4->create(LayerShaderType::normalize_reduce_sum4_fp16_to_fp32_pack4, opt, specializations);

            pipeline_normalize_reduce_sum4_fp32_pack4[0] = new Pipeline(vkdev);
            pipeline_normalize_reduce_sum4_fp32_pack4[0]->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_reduce_sum4_fp32_pack4[0]->create(LayerShaderType::normalize_reduce_sum4_fp32_pack4, opt, specializations);
            pipeline_normalize_reduce_sum4_fp32_pack4[1] = new Pipeline(vkdev);
            pipeline_normalize_reduce_sum4_fp32_pack4[1]->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_reduce_sum4_fp32_pack4[1]->create(LayerShaderType::normalize_reduce_sum4_fp32_pack4, opt, specializations);
        }
    }

    {
        int coeffs_size = 0;
        if (across_spatial && across_channel)
            coeffs_size = 1;
        else if (shape.dims != 0)
            coeffs_size = across_spatial ? shape.c : shape.w * shape.h * shape.d;

        std::vector<vk_specialization_type> specializations(4 + 2);
        specializations[0].i = across_spatial;
        specializations[1].i = across_channel;
        specializations[2].f = eps;
        specializations[3].i = eps_mode;
        specializations[4 + 0].i = shape.dims;
        specializations[4 + 1].i = coeffs_size;

        Mat local_size_xyz(coeffs_size ? std::min(64, coeffs_size) : 64, 1, 1, (void*)0);

        if (shape.dims == 0 || shape.elempack == 1)
        {
            pipeline_normalize_coeffs = new Pipeline(vkdev);
            pipeline_normalize_coeffs->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_coeffs->create(LayerShaderType::normalize_coeffs, opt, specializations);
        }

        if (shape.dims == 0 || shape.elempack == 4)
        {
            pipeline_normalize_coeffs_pack4 = new Pipeline(vkdev);
            pipeline_normalize_coeffs_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_coeffs_pack4->create(LayerShaderType::normalize_coeffs_pack4, opt, specializations);
        }
    }

    {
        const bool shared = channel_shared || scale_data_size == 1;

        std::vector<vk_specialization_type> specializations(5 + 5);
        specializations[0].i = across_spatial;
        specializations[1].i = across_channel;
        specializations[2].i = shared;
        specializations[3].i = (shared && scale_data[0] == 1.f) ? 0 : 1;
        specializations[4].f = shared ? scale_data[0] : 1.f;
        specializations[5 + 0].i = std::min(3, shape.dims);
        specializations[5 + 1].i = shape.w;
        specializations[5 + 2].i = shape.h * shape.d;
        specializations[5 + 3].i = shape.c;
        specializations[5 + 4].i = shape.cstep;

        Mat local_size_xyz;
        if (shape.dims != 0)
        {
            local_size_xyz.w = std::min(4, shape.w);
            local_size_xyz.h = std::min(4, shape.h * shape.d);
            local_size_xyz.c = std::min(4, shape.c);
        }

        if (shape.dims == 0 || shape.elempack == 1)
        {
            pipeline_normalize_norm = new Pipeline(vkdev);
            pipeline_normalize_norm->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_norm->create(LayerShaderType::normalize_norm, opt, specializations);
        }

        if (shape.dims == 0 || shape.elempack == 4)
        {
            pipeline_normalize_norm_pack4 = new Pipeline(vkdev);
            pipeline_normalize_norm_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_normalize_norm_pack4->create(LayerShaderType::normalize_norm_pack4, opt, specializations);
        }
    }

    return 0;
}

int Normalize_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_normalize_reduce_sum4_fp16_to_fp32;
    pipeline_normalize_reduce_sum4_fp16_to_fp32 = 0;

    delete pipeline_normalize_reduce_sum4_fp32[0];
    delete pipeline_normalize_reduce_sum4_fp32[1];
    pipeline_normalize_reduce_sum4_fp32[0] = 0;
    pipeline_normalize_reduce_sum4_fp32[1] = 0;

    delete pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4;
    pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4 = 0;

    delete pipeline_normalize_reduce_sum4_fp32_pack4[0];
    delete pipeline_normalize_reduce_sum4_fp32_pack4[1];
    pipeline_normalize_reduce_sum4_fp32_pack4[0] = 0;
    pipeline_normalize_reduce_sum4_fp32_pack4[1] = 0;

    delete pipeline_normalize_coeffs;
    pipeline_normalize_coeffs = 0;

    delete pipeline_normalize_coeffs_pack4;
    pipeline_normalize_coeffs_pack4 = 0;

    delete pipeline_normalize_norm;
    pipeline_normalize_norm = 0;

    delete pipeline_normalize_norm_pack4;
    pipeline_normalize_norm_pack4 = 0;

    return 0;
}

int Normalize_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (!across_spatial && !across_channel)
        return 0;

    if (!channel_shared && scale_data_size > 1)
    {
        cmd.record_upload(scale_data, scale_data_gpu, opt);

        if (opt.lightmode)
            scale_data.release();
    }

    return 0;
}

int Normalize_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    if (!across_spatial && !across_channel)
        return 0;

    int h = bottom_top_blob.h * bottom_top_blob.d;
    int elempack = bottom_top_blob.elempack;

    // reduce square sum
    VkMat sqsum_workspace = bottom_top_blob;
    {
        const Pipeline* pipeline = elempack == 4 ? pipeline_normalize_reduce_sum4_fp16_to_fp32_pack4 : pipeline_normalize_reduce_sum4_fp16_to_fp32;
        int pb = 0;
        for (;;)
        {
            int size = sqsum_workspace.w * sqsum_workspace.h * sqsum_workspace.d;
            int reduced_w = size;
            int reduced_c = sqsum_workspace.c;

            if (across_spatial && across_channel)
            {
                reduced_w = (size + 1) / 2;
                reduced_c = (sqsum_workspace.c + 1) / 2;
            }
            else if (across_spatial)
            {
                reduced_w = (size + 3) / 4;
            }
            else // across_channel
            {
                reduced_c = (sqsum_workspace.c + 3) / 4;
            }

            // store the final sums contiguously for in-place coeffs
            const bool last = (!across_spatial || reduced_w == 1) && (!across_channel || reduced_c == 1);
            VkMat sqsum_workspace_reduced;
            if (last)
                sqsum_workspace_reduced.create(reduced_w * reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);
            else
                sqsum_workspace_reduced.create(reduced_w, 1, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);
            if (sqsum_workspace_reduced.empty())
                return -100;

            std::vector<VkMat> bindings(2);
            bindings[0] = sqsum_workspace;
            bindings[1] = sqsum_workspace_reduced;

            std::vector<vk_constant_type> constants(8);
            constants[0].i = size;
            constants[1].i = 1;
            constants[2].i = sqsum_workspace.c;
            constants[3].i = sqsum_workspace.cstep;
            constants[4].i = reduced_w;
            constants[5].i = 1;
            constants[6].i = reduced_c;
            constants[7].i = last ? reduced_w : sqsum_workspace_reduced.cstep;

            VkMat dispatcher;
            dispatcher.w = reduced_w;
            dispatcher.h = 1;
            dispatcher.c = reduced_c;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

            sqsum_workspace = sqsum_workspace_reduced;
            if (last)
                break;

            pipeline = elempack == 4 ? pipeline_normalize_reduce_sum4_fp32_pack4[pb % 2] : pipeline_normalize_reduce_sum4_fp32[pb % 2];
            pb++;
        }
    }

    // compute coeffs in-place
    {
        std::vector<VkMat> bindings(1);
        bindings[0] = sqsum_workspace;

        std::vector<vk_constant_type> constants(2);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = sqsum_workspace.w;

        const Pipeline* pipeline = elempack == 4 ? pipeline_normalize_coeffs_pack4 : pipeline_normalize_coeffs;

        cmd.record_pipeline(pipeline, bindings, constants, sqsum_workspace);
    }

    // norm
    {
        std::vector<VkMat> bindings(3);
        bindings[0] = bottom_top_blob;
        bindings[1] = sqsum_workspace;
        bindings[2] = scale_data_gpu;

        std::vector<vk_constant_type> constants(5);
        constants[0].i = std::min(3, bottom_top_blob.dims);
        constants[1].i = bottom_top_blob.w;
        constants[2].i = h;
        constants[3].i = bottom_top_blob.c;
        constants[4].i = bottom_top_blob.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_normalize_norm_pack4 : pipeline_normalize_norm;

        cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);
    }

    return 0;
}

} // namespace ncnn
