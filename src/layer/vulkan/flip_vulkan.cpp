// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "flip_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Flip_vulkan::Flip_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_flip = 0;
    pipeline_flip_pack4 = 0;
}

int Flip_vulkan::create_pipeline(const Option& opt)
{
    if (axes.empty())
        return 0;

    const Mat& shape = bottom_shapes.empty() ? Mat() : bottom_shapes[0];

    std::vector<vk_specialization_type> specializations(0);

    Mat local_size_xyz;
    if (shape.dims == 1)
    {
        local_size_xyz.w = std::min(64, shape.w);
        local_size_xyz.h = 1;
        local_size_xyz.c = 1;
    }
    if (shape.dims == 2)
    {
        local_size_xyz.w = std::min(8, shape.w);
        local_size_xyz.h = std::min(8, shape.h);
        local_size_xyz.c = 1;
    }
    if (shape.dims >= 3)
    {
        local_size_xyz.w = std::min(4, shape.w);
        local_size_xyz.h = std::min(4, shape.h * shape.d);
        local_size_xyz.c = std::min(4, shape.c);
    }

    // pack1
    if (shape.dims == 0 || shape.elempack == 1)
    {
        pipeline_flip = new Pipeline(vkdev);
        pipeline_flip->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_flip->create(LayerShaderType::flip, opt, specializations);
    }

    // pack4
    if (shape.dims == 0 || shape.elempack == 4)
    {
        pipeline_flip_pack4 = new Pipeline(vkdev);
        pipeline_flip_pack4->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_flip_pack4->create(LayerShaderType::flip_pack4, opt, specializations);
    }

    return 0;
}

int Flip_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_flip;
    pipeline_flip = 0;

    delete pipeline_flip_pack4;
    pipeline_flip_pack4 = 0;

    return 0;
}

int Flip_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    if (axes.empty())
    {
        top_blob = bottom_blob;
        return 0;
    }

    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;

    int axes_flag[4] = {0};
    {
        const int* axes_ptr = axes;
        for (int i = 0; i < axes.w; i++)
        {
            int axis = axes_ptr[i];
            // handle negative axis
            if (axis < 0)
                axis += dims;
            if (axis < 0 || axis >= dims)
                return -1;

            axes_flag[axis] = 1;
        }
    }

    top_blob.create_like(bottom_blob, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    const int elempack = bottom_blob.elempack;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;

    std::vector<vk_constant_type> constants(elempack == 4 ? 10 : 9);
    constants[0].i = w;
    constants[1].i = h;
    constants[2].i = d;
    constants[3].i = channels;
    constants[4].i = bottom_blob.cstep;
    constants[5].i = axes_flag[dims - 1];
    constants[6].i = dims >= 2 ? axes_flag[dims - 2] : 0;
    constants[7].i = dims == 4 ? axes_flag[1] : 0;
    constants[8].i = dims >= 3 ? axes_flag[0] : 0;

    // axis 0 is always packed
    if (elempack == 4)
        constants[9].i = axes_flag[0];

    const Pipeline* pipeline = elempack == 4 ? pipeline_flip_pack4 : pipeline_flip;

    cmd.record_pipeline(pipeline, bindings, constants, top_blob);

    return 0;
}

} // namespace ncnn
