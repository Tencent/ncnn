// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "glu_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

GLU_vulkan::GLU_vulkan()
{
    support_vulkan = true;
    // pack1 input keeps axis splitting along non-pack and pack axes uniform without cross-lane gathers
    support_vulkan_packing = false;

    if (is_vulkan_env_flag_enabled("NCNN_VULKAN_DISABLE_SHAPE_OPS"))
        support_vulkan = false;
}

int GLU_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations;

    pipeline_glu.reset(new Pipeline(vkdev));
    pipeline_glu->set_optimal_local_size_xyz(32, 1, 1);
    if (pipeline_glu->create(LayerShaderType::glu, opt, specializations) != 0)
    {
        pipeline_glu.reset();
        return -1;
    }

    return 0;
}

int GLU_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    pipeline_glu.reset();

    return 0;
}

int GLU_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    VkMat bottom_pack1;
    if (bottom_blob.elempack != 1)
    {
        Option opt_pack1 = opt;
        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;

        vkdev->convert_packing(bottom_blob, bottom_pack1, 1, cmd, opt_pack1);
        if (bottom_pack1.empty())
            return -100;
    }
    else
    {
        bottom_pack1 = bottom_blob;
    }

    const int dims = bottom_pack1.dims;
    const int w = bottom_pack1.w;
    const int h = bottom_pack1.h;
    const int d = bottom_pack1.d;
    const int channels = bottom_pack1.c;
    const size_t scalar_elemsize = bottom_pack1.elemsize;

    int positive_axis = axis < 0 ? dims + axis : axis;

    int outw = w;
    int outh = h;
    int outd = d;
    int outc = channels;
    int offset = 0;

    if (dims == 1)
    {
        outw = w / 2;
        offset = outw;
    }
    else if (dims == 2)
    {
        if (positive_axis == 0)
        {
            outh = h / 2;
            offset = outh * w;
        }
        else if (positive_axis == 1)
        {
            outw = w / 2;
            offset = outw;
        }
        else
        {
            return -100;
        }
    }
    else if (dims == 3)
    {
        if (positive_axis == 0)
        {
            outc = channels / 2;
            offset = (int)(outc * bottom_pack1.cstep);
        }
        else if (positive_axis == 1)
        {
            outh = h / 2;
            offset = outh * w;
        }
        else if (positive_axis == 2)
        {
            outw = w / 2;
            offset = outw;
        }
        else
        {
            return -100;
        }
    }
    else if (dims == 4)
    {
        if (positive_axis == 0)
        {
            outc = channels / 2;
            offset = (int)(outc * bottom_pack1.cstep);
        }
        else if (positive_axis == 1)
        {
            outd = d / 2;
            offset = outd * h * w;
        }
        else if (positive_axis == 2)
        {
            outh = h / 2;
            offset = outh * w;
        }
        else if (positive_axis == 3)
        {
            outw = w / 2;
            offset = outw;
        }
        else
        {
            return -100;
        }
    }
    else
    {
        return -100;
    }

    if (dims == 1)
        top_blob.create(outw, scalar_elemsize, 1, opt.blob_vkallocator);
    if (dims == 2)
        top_blob.create(outw, outh, scalar_elemsize, 1, opt.blob_vkallocator);
    if (dims == 3)
        top_blob.create(outw, outh, outc, scalar_elemsize, 1, opt.blob_vkallocator);
    if (dims == 4)
        top_blob.create(outw, outh, outd, outc, scalar_elemsize, 1, opt.blob_vkallocator);

    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_pack1;
    bindings[1] = top_blob;

    std::vector<vk_constant_type> constants(10);
    constants[0].i = dims;
    constants[1].i = top_blob.w;
    constants[2].i = top_blob.h;
    constants[3].i = top_blob.d;
    constants[4].i = top_blob.c;
    constants[5].i = (int)top_blob.cstep;
    constants[6].i = bottom_pack1.w;
    constants[7].i = bottom_pack1.h;
    constants[8].i = (int)bottom_pack1.cstep;
    constants[9].i = offset;

    VkMat dispatcher;
    dispatcher.w = top_blob.w;
    dispatcher.h = top_blob.h * top_blob.d;
    dispatcher.d = 1;
    dispatcher.c = top_blob.c;

    cmd.record_pipeline(pipeline_glu.get(), bindings, constants, dispatcher);
    return 0;
}

int GLU_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    return forward(bottom_blobs[0], top_blobs[0], cmd, opt);
}

} // namespace ncnn
