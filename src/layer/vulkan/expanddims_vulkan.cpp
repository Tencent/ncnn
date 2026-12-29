// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "expanddims_vulkan.h"

#include "layer_shader_type.h"
#include "reshape_metadata_util.h"

namespace ncnn {

ExpandDims_vulkan::ExpandDims_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    if (is_vulkan_env_flag_enabled("NCNN_VULKAN_DISABLE_SHAPE_OPS"))
        support_vulkan = false;
}

int ExpandDims_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations;

    pipeline_expanddims.reset(new Pipeline(vkdev));
    pipeline_expanddims->set_optimal_local_size_xyz(4, 4, 4);
    if (pipeline_expanddims->create(LayerShaderType::expanddims, opt, specializations) != 0)
    {
        pipeline_expanddims.reset();
        return -1;
    }

    // int8 metadata fallback gather; leave null on failure so float paths still work and fallback returns -1
    pipeline_expanddims_int8.reset(new Pipeline(vkdev));
    pipeline_expanddims_int8->set_optimal_local_size_xyz(4, 4, 4);
    if (pipeline_expanddims_int8->create(LayerShaderType::expanddims_int8, opt, specializations) != 0)
    {
        pipeline_expanddims_int8.reset();
    }

    return 0;
}

int ExpandDims_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    pipeline_expanddims.reset();
    pipeline_expanddims_int8.reset();

    return 0;
}

int ExpandDims_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int elempack = bottom_blob.elempack;
    if (dims < 1 || dims > 4 || elempack < 1)
        return -1;

    // scalar extents corresponding to unpacked Mat::w/h/c
    const int w = bottom_blob.w * (dims == 1 ? elempack : 1);
    const int h = dims >= 2 ? bottom_blob.h * (dims == 2 ? elempack : 1) : 1;
    const int channels = dims >= 3 ? bottom_blob.c * elempack : 1;

    const int outdims = dims + axes.w;

    bool expand_w = false;
    bool expand_h = false;
    bool expand_d = false;
    bool expand_c = false;

    bool is_insert[4] = {false, false, false, false};
    {
        const int* axes_ptr = axes;
        for (int i = 0; i < axes.w; i++)
        {
            int axis = axes_ptr[i];
            if (axis < 0)
                axis = outdims + axis;

            if (outdims == 2)
            {
                if (axis == 0) expand_h = true;
                if (axis == 1) expand_w = true;
            }
            if (outdims == 3)
            {
                if (axis == 0) expand_c = true;
                if (axis == 1) expand_h = true;
                if (axis == 2) expand_w = true;
            }
            if (outdims == 4)
            {
                if (axis == 0) expand_c = true;
                if (axis == 1) expand_d = true;
                if (axis == 2) expand_h = true;
                if (axis == 3) expand_w = true;
            }

            if (axis >= 0 && axis < outdims && axis < 4)
                is_insert[axis] = true;
        }
    }

    ReshapeMetadataPlan plan = {};
    plan.outdims = dims;
    plan.out_w_s = w;
    plan.out_h_s = h;
    plan.out_d_s = bottom_blob.d;
    plan.out_c_s = channels;
    bool matched = true;
    if (outdims == 2)
    {
        if (expand_w)
        {
            plan.outdims = 2;
            plan.out_w_s = 1;
            plan.out_h_s = w;
        }
        else if (expand_h)
        {
            plan.outdims = 2;
            plan.out_w_s = w;
            plan.out_h_s = 1;
        }
        else matched = false;
    }
    else if (outdims == 3)
    {
        if (expand_w && expand_h)
        {
            plan.outdims = 3;
            plan.out_w_s = 1;
            plan.out_h_s = 1;
            plan.out_c_s = w;
        }
        else if (expand_w && expand_c)
        {
            plan.outdims = 3;
            plan.out_w_s = 1;
            plan.out_h_s = w;
            plan.out_c_s = 1;
        }
        else if (expand_h && expand_c)
        {
            plan.outdims = 3;
            plan.out_w_s = w;
            plan.out_h_s = 1;
            plan.out_c_s = 1;
        }
        else if (expand_w)
        {
            plan.outdims = 3;
            plan.out_w_s = 1;
            plan.out_h_s = w;
            plan.out_c_s = h;
        }
        else if (expand_h)
        {
            plan.outdims = 3;
            plan.out_w_s = w;
            plan.out_h_s = 1;
            plan.out_c_s = h;
        }
        else if (expand_c)
        {
            plan.outdims = 3;
            plan.out_w_s = w;
            plan.out_h_s = h;
            plan.out_c_s = 1;
        }
        else matched = false;
    }
    else if (outdims == 4)
    {
        if (expand_w && expand_h && expand_d)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = 1;
            plan.out_d_s = 1;
            plan.out_c_s = w;
        }
        else if (expand_w && expand_h && expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = 1;
            plan.out_d_s = w;
            plan.out_c_s = 1;
        }
        else if (expand_w && expand_d && expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = w;
            plan.out_d_s = 1;
            plan.out_c_s = 1;
        }
        else if (expand_h && expand_d && expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = 1;
            plan.out_d_s = 1;
            plan.out_c_s = 1;
        }
        else if (expand_w && expand_h)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = 1;
            plan.out_d_s = w;
            plan.out_c_s = h;
        }
        else if (expand_w && expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = w;
            plan.out_d_s = h;
            plan.out_c_s = 1;
        }
        else if (expand_d && expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = h;
            plan.out_d_s = 1;
            plan.out_c_s = 1;
        }
        else if (expand_w && expand_d)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = w;
            plan.out_d_s = 1;
            plan.out_c_s = h;
        }
        else if (expand_h && expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = 1;
            plan.out_d_s = h;
            plan.out_c_s = 1;
        }
        else if (expand_h && expand_d)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = 1;
            plan.out_d_s = 1;
            plan.out_c_s = h;
        }
        else if (expand_w)
        {
            plan.outdims = 4;
            plan.out_w_s = 1;
            plan.out_h_s = w;
            plan.out_d_s = h;
            plan.out_c_s = channels;
        }
        else if (expand_h)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = 1;
            plan.out_d_s = h;
            plan.out_c_s = channels;
        }
        else if (expand_d)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = h;
            plan.out_d_s = 1;
            plan.out_c_s = channels;
        }
        else if (expand_c)
        {
            plan.outdims = 4;
            plan.out_w_s = w;
            plan.out_h_s = h;
            plan.out_d_s = channels;
            plan.out_c_s = 1;
        }
        else matched = false;
    }
    else
    {
        matched = false;
    }

    if (!matched)
    {
        // matches CPU fallback top_blob = bottom_blob
        top_blob = bottom_blob;
        return 0;
    }

    plan.out_d_s = plan.outdims == 4 ? plan.out_d_s : 1;
    // build candidate axis mapping by insertion for clean distinct in-range axes, then cross-check against CPU shape
    for (int i = 0; i < 4; i++)
    {
        plan.out_to_in[i] = -1;
        plan.in_to_out[i] = -1;
    }
    int in_seq_size[4] = {1, 1, 1, 1};
    if (dims == 1) in_seq_size[0] = w;
    if (dims == 2) { in_seq_size[0] = h; in_seq_size[1] = w; }
    if (dims == 3) { in_seq_size[0] = channels; in_seq_size[1] = h; in_seq_size[2] = w; }
    if (dims == 4) { in_seq_size[0] = channels; in_seq_size[1] = bottom_blob.d; in_seq_size[2] = h; in_seq_size[3] = w; }

    int cand_size[4] = {1, 1, 1, 1};
    int cand_out_to_in[4] = {-1, -1, -1, -1};
    int cand_in_to_out[4] = {-1, -1, -1, -1};
    int out_pos = 0;
    int in_pos = 0;
    bool can_map = plan.outdims <= 4 && outdims == plan.outdims;
    for (int p = 0; p < outdims && p < 4; p++)
    {
        if (is_insert[p])
        {
            cand_out_to_in[out_pos] = -1;
        }
        else if (in_pos < dims)
        {
            cand_size[out_pos] = in_seq_size[in_pos];
            cand_out_to_in[out_pos] = in_pos;
            cand_in_to_out[in_pos] = out_pos;
            in_pos++;
        }
        else
        {
            can_map = false;
        }
        out_pos++;
    }
    if (in_pos != dims)
        can_map = false;

    int cw = 1, ch = 1, cd = 1, cc = 1;
    if (outdims == 1) cw = cand_size[0];
    else if (outdims == 2) { ch = cand_size[0]; cw = cand_size[1]; }
    else if (outdims == 3) { cc = cand_size[0]; ch = cand_size[1]; cw = cand_size[2]; }
    else if (outdims == 4) { cc = cand_size[0]; cd = cand_size[1]; ch = cand_size[2]; cw = cand_size[3]; }

    if (!can_map || cw != plan.out_w_s || ch != plan.out_h_s || cd != plan.out_d_s || cc != plan.out_c_s)
    {
        plan.mapping_valid = false;
    }
    else
    {
        plan.mapping_valid = true;
        for (int i = 0; i < 4; i++)
        {
            plan.out_to_in[i] = cand_out_to_in[i];
            plan.in_to_out[i] = cand_in_to_out[i];
        }
    }

    if (try_metadata_zero_copy(bottom_blob, plan, top_blob))
        return 0;

    return record_metadata_fallback(cmd, pipeline_expanddims.get(), vkdev, bottom_blob, plan, top_blob, opt, pipeline_expanddims_int8.get());
}

int ExpandDims_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    return forward(bottom_blobs[0], top_blobs[0], cmd, opt);
}

} // namespace ncnn
