// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "expanddims_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

ExpandDims_vulkan::ExpandDims_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_expanddims = 0;
}

int ExpandDims_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations(0);

    pipeline_expanddims = new Pipeline(vkdev);
    pipeline_expanddims->set_optimal_local_size_xyz(64, 1, 1);
    return pipeline_expanddims->create(LayerShaderType::expanddims, opt, specializations);
}

int ExpandDims_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_expanddims;
    pipeline_expanddims = 0;

    return 0;
}

int ExpandDims_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int outdims = dims + axes.w;
    if (axes.empty() || outdims > 4)
    {
        top_blob = bottom_blob;
        return 0;
    }

    const int* axes_ptr = axes;
    bool expand[4] = {false};
    for (int i = 0; i < axes.w; i++)
    {
        int axis = axes_ptr[i];
        if (axis < 0)
            axis += outdims;
        if (axis >= 0 && axis < outdims)
            expand[outdims - 1 - axis] = true;
    }

    const Mat shape = bottom_blob.shape();
    const int sizes[4] = {shape.w, shape.h, shape.c, 1};
    int out_sizes[4] = {1, 1, 1, 1};
    int j = 0;
    for (int i = 0; i < outdims; i++)
    {
        if (!expand[i])
            out_sizes[i] = sizes[j++];
    }
    if (j == outdims)
    {
        top_blob = bottom_blob;
        return 0;
    }

    const int elempack = bottom_blob.elempack;
    const int out_elempack = out_sizes[outdims - 1] % 4 == 0 ? 4 : 1;
    const size_t out_elemsize = bottom_blob.elemsize / elempack * out_elempack;
    out_sizes[outdims - 1] /= out_elempack;

    const int outw = out_sizes[0];
    const int outh = out_sizes[1];
    const int outd = outdims == 4 ? out_sizes[2] : 1;
    const int outc = outdims >= 3 ? out_sizes[outdims - 1] : 1;
    const size_t outcstep = alignSize((size_t)outw * outh * outd * out_elemsize, 16) / out_elemsize;

    // Inserting singleton axes preserves the contiguous span of each input row or channel.
    const int size = dims == 1 ? 1 : dims == 2 ? shape.w : shape.w * shape.h;
    const int stride = bottom_blob.c == 1 ? size : (int)bottom_blob.cstep;
    const int outstride = outc == 1 ? size : (int)outcstep;
    if (stride == outstride && (elempack == out_elempack || size == 1))
    {
        top_blob = bottom_blob;
        top_blob.dims = outdims;
        top_blob.w = outw;
        top_blob.h = outh;
        top_blob.d = outd;
        top_blob.c = outc;
        top_blob.cstep = outcstep;
        top_blob.elemsize = out_elemsize;
        top_blob.elempack = out_elempack;
#if NCNN_BATCH
        top_blob.nstep = bottom_blob.nstep * bottom_blob.elemsize / out_elemsize;
#endif
        return 0;
    }

    if (outdims == 2)
        top_blob.create(outw, outh, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (outdims == 3)
        top_blob.create(outw, outh, outc, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (outdims == 4)
        top_blob.create(outw, outh, outd, outc, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[1] = bottom_blob;
    bindings[2] = top_blob;
    bindings[3] = top_blob;

    const int count = shape.w * shape.h * shape.c / std::max(elempack, out_elempack);

    std::vector<vk_constant_type> constants(6);
    constants[0].i = count;
    constants[1].i = size;
    constants[2].i = stride;
    constants[3].i = outstride;
    constants[4].i = elempack;
    constants[5].i = out_elempack;

    VkMat dispatcher;
    dispatcher.w = count;
    dispatcher.h = 1;
    dispatcher.c = 1;

    cmd.record_pipeline(pipeline_expanddims, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
