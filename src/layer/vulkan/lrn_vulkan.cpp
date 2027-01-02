// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "lrn_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

LRN_vulkan::LRN_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_lrn_square_pad = 0;
    pipeline_lrn_norm = 0;
    pipeline_lrn_square_pad_across_channel_pack4 = 0;
    pipeline_lrn_norm_across_channel_pack4 = 0;
    pipeline_lrn_square_pad_within_channel_pack4 = 0;
    pipeline_lrn_norm_within_channel_pack4 = 0;
}

int LRN_vulkan::create_pipeline(const Option& opt)
{
    const Mat& shape = top_shapes.empty() ? Mat() : top_shapes[0];

    Mat workspace_shape;
    if (shape.dims != 0)
    {
        if (region_type == NormRegion_ACROSS_CHANNELS)
        {
            int h = shape.dims == 4 ? shape.h * shape.d : shape.h;
            workspace_shape = Mat(shape.w, h, shape.c * shape.elempack + local_size - 1, (void*)0);
        }
        else if (region_type == NormRegion_WITHIN_CHANNEL)
        {
            if (shape.dims == 4)
                workspace_shape = Mat(shape.w + local_size - 1, shape.h + local_size - 1, shape.d + local_size - 1, shape.c, (void*)0, shape.elempack * 4u, shape.elempack);
            else
                workspace_shape = Mat(shape.w + local_size - 1, shape.h + local_size - 1, shape.c, (void*)0, shape.elempack * 4u, shape.elempack);
        }
    }

    {
        int pad = local_size / 2;

        std::vector<vk_specialization_type> specializations(3 + 12);
        specializations[0].i = region_type;
        specializations[1].i = pad;
        specializations[2].i = local_size - pad - 1;
        specializations[3 + 0].i = shape.dims;
        specializations[3 + 1].i = shape.w;
        specializations[3 + 2].i = shape.h;
        specializations[3 + 3].i = shape.d;
        specializations[3 + 4].i = shape.c;
        specializations[3 + 5].i = shape.cstep;
        specializations[3 + 6].i = workspace_shape.dims;
        specializations[3 + 7].i = workspace_shape.w;
        specializations[3 + 8].i = workspace_shape.h;
        specializations[3 + 9].i = workspace_shape.d;
        specializations[3 + 10].i = workspace_shape.c;
        specializations[3 + 11].i = workspace_shape.cstep;

        Mat local_size_xyz;
        if (workspace_shape.dims != 0)
        {
            local_size_xyz.w = std::min(4, workspace_shape.w);
            local_size_xyz.h = std::min(4, workspace_shape.h * workspace_shape.d);
            local_size_xyz.c = std::min(4, workspace_shape.c);
        }

        // pack1
        if (shape.dims == 0 || shape.elempack == 1)
        {
            pipeline_lrn_square_pad = new Pipeline(vkdev);
            pipeline_lrn_square_pad->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_lrn_square_pad->create(LayerShaderType::lrn_square_pad, opt, specializations);
        }

        // pack4
        if (region_type == 0 && (shape.dims == 0 || shape.elempack == 4))
        {
            pipeline_lrn_square_pad_across_channel_pack4 = new Pipeline(vkdev);
            pipeline_lrn_square_pad_across_channel_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_lrn_square_pad_across_channel_pack4->create(LayerShaderType::lrn_square_pad_across_channel_pack4, opt, specializations);
        }
        if (region_type == 1 && (shape.dims == 0 || shape.elempack == 4))
        {
            pipeline_lrn_square_pad_within_channel_pack4 = new Pipeline(vkdev);
            pipeline_lrn_square_pad_within_channel_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_lrn_square_pad_within_channel_pack4->create(LayerShaderType::lrn_square_pad_within_channel_pack4, opt, specializations);
        }
    }

    {
        std::vector<vk_specialization_type> specializations(5 + 12);
        specializations[0].i = region_type;
        specializations[1].i = local_size;
        specializations[2].f = alpha;
        specializations[3].f = beta;
        specializations[4].f = bias;
        specializations[5 + 0].i = workspace_shape.dims;
        specializations[5 + 1].i = workspace_shape.w;
        specializations[5 + 2].i = workspace_shape.h;
        specializations[5 + 3].i = workspace_shape.d;
        specializations[5 + 4].i = workspace_shape.c;
        specializations[5 + 5].i = workspace_shape.cstep;
        specializations[5 + 6].i = shape.dims;
        specializations[5 + 7].i = shape.w;
        specializations[5 + 8].i = shape.h;
        specializations[5 + 9].i = shape.d;
        specializations[5 + 10].i = shape.c;
        specializations[5 + 11].i = shape.cstep;

        Mat local_size_xyz;
        if (shape.dims != 0)
        {
            local_size_xyz.w = std::min(4, shape.w);
            local_size_xyz.h = std::min(4, shape.h * shape.d);
            local_size_xyz.c = std::min(4, shape.c);
        }

        // pack1
        if (shape.dims == 0 || shape.elempack == 1)
        {
            pipeline_lrn_norm = new Pipeline(vkdev);
            pipeline_lrn_norm->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_lrn_norm->create(LayerShaderType::lrn_norm, opt, specializations);
        }

        // pack4
        if (region_type == 0 && (shape.dims == 0 || shape.elempack == 4))
        {
            pipeline_lrn_norm_across_channel_pack4 = new Pipeline(vkdev);
            pipeline_lrn_norm_across_channel_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_lrn_norm_across_channel_pack4->create(LayerShaderType::lrn_norm_across_channel_pack4, opt, specializations);
        }
        if (region_type == 1 && (shape.dims == 0 || shape.elempack == 4))
        {
            pipeline_lrn_norm_within_channel_pack4 = new Pipeline(vkdev);
            pipeline_lrn_norm_within_channel_pack4->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_lrn_norm_within_channel_pack4->create(LayerShaderType::lrn_norm_within_channel_pack4, opt, specializations);
        }
    }

    return 0;
}

int LRN_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_lrn_square_pad;
    pipeline_lrn_square_pad = 0;

    delete pipeline_lrn_norm;
    pipeline_lrn_norm = 0;

    delete pipeline_lrn_square_pad_across_channel_pack4;
    pipeline_lrn_square_pad_across_channel_pack4 = 0;

    delete pipeline_lrn_norm_across_channel_pack4;
    pipeline_lrn_norm_across_channel_pack4 = 0;

    delete pipeline_lrn_square_pad_within_channel_pack4;
    pipeline_lrn_square_pad_within_channel_pack4 = 0;

    delete pipeline_lrn_norm_within_channel_pack4;
    pipeline_lrn_norm_within_channel_pack4 = 0;

    return 0;
}

int LRN_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int dims = bottom_top_blob.dims;
    int elempack = bottom_top_blob.elempack;

    VkMat square_workspace;

    if (region_type == NormRegion_ACROSS_CHANNELS)
    {
        // always create scalar square workspace blob for norm across channel
        int h_flat = dims == 4 ? h * d : h;
        square_workspace.create(w, h_flat, channels * elempack + local_size - 1, 4u, 1, opt.workspace_vkallocator);
    }
    else if (region_type == NormRegion_WITHIN_CHANNEL)
    {
        if (dims == 4)
            square_workspace.create(w + local_size - 1, h + local_size - 1, d + local_size - 1, channels, elempack * 4u, elempack, opt.workspace_vkallocator);
        else
            square_workspace.create(w + local_size - 1, h + local_size - 1, channels, elempack * 4u, elempack, opt.workspace_vkallocator);
    }

    // square pad
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = square_workspace;

        std::vector<vk_constant_type> constants(12);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = bottom_top_blob.w;
        constants[2].i = bottom_top_blob.h;
        constants[3].i = bottom_top_blob.d;
        constants[4].i = bottom_top_blob.c;
        constants[5].i = bottom_top_blob.cstep;
        constants[6].i = square_workspace.dims;
        constants[7].i = square_workspace.w;
        constants[8].i = square_workspace.h;
        constants[9].i = square_workspace.d;
        constants[10].i = square_workspace.c;
        constants[11].i = square_workspace.cstep;

        const Pipeline* pipeline = 0;
        if (elempack == 4)
        {
            if (region_type == 0) pipeline = pipeline_lrn_square_pad_across_channel_pack4;
            if (region_type == 1) pipeline = pipeline_lrn_square_pad_within_channel_pack4;
        }
        else
        {
            pipeline = pipeline_lrn_square_pad;
        }

        cmd.record_pipeline(pipeline, bindings, constants, square_workspace);
    }

    // norm
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = square_workspace;
        bindings[1] = bottom_top_blob;

        std::vector<vk_constant_type> constants(12);
        constants[0].i = square_workspace.dims;
        constants[1].i = square_workspace.w;
        constants[2].i = square_workspace.h;
        constants[3].i = square_workspace.d;
        constants[4].i = square_workspace.c;
        constants[5].i = square_workspace.cstep;
        constants[6].i = bottom_top_blob.dims;
        constants[7].i = bottom_top_blob.w;
        constants[8].i = bottom_top_blob.h;
        constants[9].i = bottom_top_blob.d;
        constants[10].i = bottom_top_blob.c;
        constants[11].i = bottom_top_blob.cstep;

        const Pipeline* pipeline = 0;
        if (elempack == 4)
        {
            if (region_type == 0) pipeline = pipeline_lrn_norm_across_channel_pack4;
            if (region_type == 1) pipeline = pipeline_lrn_norm_within_channel_pack4;
        }
        else
        {
            pipeline = pipeline_lrn_norm;
        }

        cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);
    }

    return 0;
}

} // namespace ncnn
