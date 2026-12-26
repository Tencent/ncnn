// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "glu_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

GLU_vulkan::GLU_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_glu = 0;
}

int GLU_vulkan::create_pipeline(const Option& opt)
{
    const int local_size_x = std::max(16, (int)vkdev->info.subgroup_size());

    std::vector<vk_specialization_type> specializations;
    pipeline_glu = new Pipeline(vkdev);
    pipeline_glu->set_optimal_local_size_xyz(local_size_x, 1, 1);
    pipeline_glu->create(LayerShaderType::glu, opt, specializations);

    return 0;
}

int GLU_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_glu;
    pipeline_glu = 0;

    return 0;
}

int GLU_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int positive_axis = dims == 1 ? 0 : (axis < 0 ? dims + axis : axis);
    if (positive_axis < 0 || positive_axis >= dims)
        return -100;

    const Mat shape = bottom_blob.shape();
    const int outw = positive_axis == dims - 1 ? shape.w / 2 : shape.w;
    const int outh = positive_axis == dims - 2 ? shape.h / 2 : shape.h;
    const int outd = dims == 4 && positive_axis == 1 ? shape.d / 2 : shape.d;
    const int outc = dims >= 3 && positive_axis == 0 ? shape.c / 2 : shape.c;

    const int elempack = bottom_blob.elempack;
    const int outchannels = dims == 1 ? outw : dims == 2 ? outh : outc;
    const int out_elempack = outchannels % 4 == 0 ? 4 : 1;
    const size_t out_elemsize = bottom_blob.elemsize / elempack * out_elempack;

    if (dims == 1)
        top_blob.create(outw / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (dims == 2)
        top_blob.create(outw, outh / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (dims == 3)
        top_blob.create(outw, outh, outc / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (dims == 4)
        top_blob.create(outw, outh, outd, outc / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    const int outsize = dims == 1 ? 1 : dims == 2 ? outw : outw * outh * outd;
    const int stride = dims == 1 ? 1 : dims == 2 ? shape.w : (int)bottom_blob.cstep;
    const int outstride = dims <= 2 ? outsize : (int)top_blob.cstep;

    // A spatial split skips the gate and any odd trailing element in each block.
    int block = 0;
    int skip = 0;
    if (positive_axis != 0)
    {
        const int inner = positive_axis == dims - 1 ? 1 : positive_axis == dims - 2 ? outw : outw * outh;
        const int extent = positive_axis == dims - 1 ? shape.w : positive_axis == dims - 2 ? shape.h : shape.d;
        block = extent / 2 * inner;
        skip = extent * inner - block;
    }

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[1] = bottom_blob;
    bindings[2] = top_blob;
    bindings[3] = top_blob;

    std::vector<vk_constant_type> constants(9);
    constants[0].i = outsize;
    constants[1].i = outchannels;
    constants[2].i = stride;
    constants[3].i = outstride;
    constants[4].i = block;
    constants[5].i = skip;
    constants[6].i = positive_axis == 0 ? outchannels / elempack * stride : block;
    constants[7].i = elempack;
    constants[8].i = out_elempack;

    VkMat dispatcher;
    dispatcher.w = outsize * (outchannels / out_elempack);
    dispatcher.h = 1;
    dispatcher.c = 1;

    cmd.record_pipeline(pipeline_glu, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
