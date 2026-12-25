// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "squeeze_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Squeeze_vulkan::Squeeze_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_squeeze = 0;
}

int Squeeze_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations(0);

    pipeline_squeeze = new Pipeline(vkdev);
    pipeline_squeeze->set_optimal_local_size_xyz(64, 1, 1);
    return pipeline_squeeze->create(LayerShaderType::squeeze, opt, specializations);
}

int Squeeze_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_squeeze;
    pipeline_squeeze = 0;

    return 0;
}

int Squeeze_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const Mat shape = bottom_blob.shape();
    const int sizes[4] = {shape.w, shape.h, dims == 3 ? shape.c : shape.d, shape.c};

    bool squeeze[4] = {false};
    if (axes.empty())
    {
        squeeze[0] = squeeze_w;
        squeeze[1] = squeeze_h;
        squeeze[2] = dims == 3 ? squeeze_c : squeeze_d;
        squeeze[3] = squeeze_c;
    }
    else
    {
        const int* axes_ptr = axes;
        for (int i = 0; i < axes.w; i++)
        {
            int axis = axes_ptr[i];
            if (axis < 0)
                axis += dims;
            if (axis >= 0 && axis < dims)
                squeeze[dims - 1 - axis] = true;
        }
    }

    int out_sizes[4] = {1, 1, 1, 1};
    int outdims = 0;
    for (int i = 0; i < dims; i++)
    {
        if (!squeeze[i] || sizes[i] != 1)
            out_sizes[outdims++] = sizes[i];
    }
    if (outdims == 0)
        outdims = 1;

    if (outdims == dims)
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
    const int outc = out_sizes[2];
    const size_t outcstep = alignSize((size_t)outw * outh * out_elemsize, 16) / out_elemsize;

    // A squeezed channel can become a row without the original channel padding.
    const int size = outdims == 1 ? 1 : outdims == 2 ? outw : outw * outh;
    const int stride = bottom_blob.c == 1 ? size : (int)bottom_blob.cstep;
    const int outstride = outc == 1 ? size : (int)outcstep;
    if (stride == outstride && (elempack == out_elempack || size == 1))
    {
        top_blob = bottom_blob;
        top_blob.dims = outdims;
        top_blob.w = outw;
        top_blob.h = outh;
        top_blob.d = 1;
        top_blob.c = outc;
        top_blob.cstep = outcstep;
        top_blob.elemsize = out_elemsize;
        top_blob.elempack = out_elempack;
#if NCNN_BATCH
        top_blob.nstep = bottom_blob.nstep * bottom_blob.elemsize / out_elemsize;
#endif
        return 0;
    }

    if (outdims == 1)
        top_blob.create(outw, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (outdims == 2)
        top_blob.create(outw, outh, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (outdims == 3)
        top_blob.create(outw, outh, outc, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[1] = bottom_blob;
    bindings[2] = top_blob;
    bindings[3] = top_blob;

    const int count = outw * outh * outc;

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

    cmd.record_pipeline(pipeline_squeeze, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
