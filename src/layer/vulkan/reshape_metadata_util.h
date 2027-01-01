// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_RESHAPE_METADATA_UTIL_H
#define LAYER_RESHAPE_METADATA_UTIL_H

#include "layer.h"
#include "allocator.h"
#include "gpu.h"

namespace ncnn {

// Shared helpers for metadata-only reshape layers (Squeeze / ExpandDims).
// Zero-copy path is taken only when an exact pack-index and lane stride proof holds;
// otherwise a single pack1 gather/copy dispatch reproduces Mat::reshape semantics on GPU.
struct ReshapeMetadataPlan
{
    int outdims;
    int out_w_s;
    int out_h_s;
    int out_d_s;
    int out_c_s;

    // mapping for zero-copy proof (input axis <-> output axis, -1 for inserted/dropped)
    bool mapping_valid;
    int out_to_in[4];
    int in_to_out[4];
};

static inline size_t metadata_aligned_cstep(int dims, int w, int h, int d, size_t elemsize)
{
    if (dims == 1)
        return alignSize((size_t)w * elemsize, 16) / elemsize;
    if (dims == 2)
        return alignSize((size_t)w * h * elemsize, 16) / elemsize;
    return alignSize((size_t)w * h * d * elemsize, 16) / elemsize;
}

// strides of linear pack index (in units of packs, i.e. sfpvec4 elements)
// with respect to (q_pack along axis0, scalar coord of axis1, scalar coord of axis2, scalar coord of axis3)
static inline void metadata_pack_strides(int dims, int w, int h, size_t cstep, size_t strides[4])
{
    strides[0] = 0;
    strides[1] = 0;
    strides[2] = 0;
    strides[3] = 0;
    if (dims == 1)
    {
        // pack_index = x_pack; axis0 coordinate here is x_pack itself
        strides[0] = 1;
    }
    else if (dims == 2)
    {
        // pack_index = y_pack * w + x
        strides[0] = (size_t)w;
        strides[1] = 1;
    }
    else if (dims == 3)
    {
        // pack_index = q_pack * cstep + y * w + x
        strides[0] = cstep;
        strides[1] = (size_t)w;
        strides[2] = 1;
    }
    else
    {
        // pack_index = q_pack * cstep + (z * h + y) * w + x
        strides[0] = cstep;
        strides[1] = (size_t)h * w;
        strides[2] = (size_t)w;
        strides[3] = 1;
    }
}

static inline int metadata_pack_axis_count(int dims, int w, int h, int c)
{
    if (dims == 1) return w;
    if (dims == 2) return h;
    return c;
}

static inline int try_metadata_zero_copy(const VkMat& bottom_blob, const ReshapeMetadataPlan& plan, VkMat& top_blob)
{
    if (!plan.mapping_valid)
        return 0;

    const int elempack = bottom_blob.elempack;
    const size_t scalar_elemsize = bottom_blob.elemsize / elempack;

    const int pack_axis_scalar_size = plan.outdims == 1 ? plan.out_w_s : (plan.outdims == 2 ? plan.out_h_s : plan.out_c_s);
    if (pack_axis_scalar_size % elempack != 0)
        return 0;

    const int out_elempack = elempack;
    const size_t out_elemsize = scalar_elemsize * out_elempack;

    int outw = plan.out_w_s;
    int outh = plan.out_h_s;
    int outd = plan.out_d_s;
    int outc = plan.out_c_s;
    if (plan.outdims == 1) outw /= out_elempack;
    if (plan.outdims == 2) outh /= out_elempack;
    if (plan.outdims == 3 || plan.outdims == 4) outc /= out_elempack;

    const size_t out_cstep = metadata_aligned_cstep(plan.outdims, outw, outh, outd, out_elemsize);

    // output axis0 must come from input axis0 with the same pack size and packing
    if (plan.out_to_in[0] != 0 || plan.in_to_out[0] != 0)
        return 0;

    size_t in_strides[4];
    size_t out_strides[4];
    metadata_pack_strides(bottom_blob.dims, bottom_blob.w, bottom_blob.h, bottom_blob.cstep, in_strides);
    metadata_pack_strides(plan.outdims, outw, outh, out_cstep, out_strides);

    const int in_pack_axis_count = metadata_pack_axis_count(bottom_blob.dims, bottom_blob.w, bottom_blob.h, bottom_blob.c);
    const int out_pack_axis_count = metadata_pack_axis_count(plan.outdims, outw, outh, outc);
    if (in_pack_axis_count != out_pack_axis_count)
        return 0;

    // axis0 q_pack stride (lane coordinate is identical because axis0 scalar coord and elempack match)
    if (in_pack_axis_count > 1 && in_strides[0] != out_strides[0])
        return 0;

    // non-axis0 axes: only non-unit extents constrain offsets
    for (int k = 1; k < bottom_blob.dims; k++)
    {
        int in_extent = bottom_blob.w;
        if (bottom_blob.dims == 2)
            in_extent = (k == 1) ? bottom_blob.w : bottom_blob.h;
        else if (bottom_blob.dims == 3)
            in_extent = (k == 1) ? bottom_blob.h : bottom_blob.w;
        else if (bottom_blob.dims == 4)
            in_extent = (k == 1) ? bottom_blob.d : ((k == 2) ? bottom_blob.h : bottom_blob.w);

        const int j = plan.in_to_out[k];
        if (j < 0)
        {
            if (in_extent != 1)
                return 0;
            continue;
        }

        if (in_extent > 1 && in_strides[k] != out_strides[j])
            return 0;
    }

    // per-batch pack span must stay inside bottom's allocated span (also keeps downstream flat vec4 loops in-bounds)
    if (out_cstep * (size_t)outc > bottom_blob.cstep * (size_t)bottom_blob.c)
        return 0;

    top_blob = bottom_blob;
    top_blob.dims = plan.outdims;
    top_blob.w = outw;
    top_blob.h = outh;
    top_blob.d = outd;
    top_blob.c = outc;
    top_blob.cstep = out_cstep;
    top_blob.elemsize = out_elemsize;
    top_blob.elempack = out_elempack;
    return 1;
}

static inline int record_metadata_fallback(VkCompute& cmd, const Pipeline* pipeline, const VulkanDevice* vkdev, const VkMat& bottom_blob, const ReshapeMetadataPlan& plan, VkMat& top_blob, const Option& opt, const Pipeline* pipeline_int8 = 0)
{
    const size_t scalar_elemsize = bottom_blob.elemsize / bottom_blob.elempack;

    const Pipeline* use_pipeline = 0;
    if (scalar_elemsize == 1)
    {
        // 1-byte elements must use sint8 / i8buffer_* pipelines; sfp would write 2x/4x past top_blob
        use_pipeline = pipeline_int8;
    }
    else if (scalar_elemsize == 2 || scalar_elemsize == 4)
    {
        use_pipeline = pipeline;
    }

    if (!use_pipeline)
        return -1;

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

    if (bottom_pack1.elempack != 1 || bottom_pack1.elemsize != scalar_elemsize)
        return -1;

    const int out_elempack = 1;
    if (plan.outdims == 1)
        top_blob.create(plan.out_w_s, scalar_elemsize, out_elempack, opt.blob_vkallocator);
    if (plan.outdims == 2)
        top_blob.create(plan.out_w_s, plan.out_h_s, scalar_elemsize, out_elempack, opt.blob_vkallocator);
    if (plan.outdims == 3)
        top_blob.create(plan.out_w_s, plan.out_h_s, plan.out_c_s, scalar_elemsize, out_elempack, opt.blob_vkallocator);
    if (plan.outdims == 4)
        top_blob.create(plan.out_w_s, plan.out_h_s, plan.out_d_s, plan.out_c_s, scalar_elemsize, out_elempack, opt.blob_vkallocator);

    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_pack1;
    bindings[1] = top_blob;

    size_t in_inner = 1;
    if (bottom_pack1.dims == 1) in_inner = (size_t)bottom_pack1.w;
    if (bottom_pack1.dims == 2) in_inner = (size_t)bottom_pack1.w * bottom_pack1.h;
    if (bottom_pack1.dims == 3) in_inner = (size_t)bottom_pack1.h * bottom_pack1.w;
    if (bottom_pack1.dims == 4) in_inner = (size_t)bottom_pack1.d * bottom_pack1.h * bottom_pack1.w;

    std::vector<vk_constant_type> constants(8);
    constants[0].i = plan.outdims;
    constants[1].i = top_blob.w;
    constants[2].i = top_blob.h;
    constants[3].i = top_blob.d;
    constants[4].i = top_blob.c;
    constants[5].i = (int)top_blob.cstep;
    constants[6].i = (int)in_inner;
    constants[7].i = (int)bottom_pack1.cstep;

    VkMat dispatcher;
    dispatcher.w = top_blob.w;
    dispatcher.h = top_blob.h * top_blob.d;
    dispatcher.d = 1;
    dispatcher.c = top_blob.c;

    cmd.record_pipeline(use_pipeline, bindings, constants, dispatcher);
    return 0;
}

} // namespace ncnn

#endif // LAYER_RESHAPE_METADATA_UTIL_H
