// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "squeeze_vulkan.h"

#include "layer_shader_type.h"
#include "reshape_metadata_util.h"

namespace ncnn {

Squeeze_vulkan::Squeeze_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    if (is_vulkan_env_flag_enabled("NCNN_VULKAN_DISABLE_SHAPE_OPS"))
        support_vulkan = false;
}

int Squeeze_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations;

    pipeline_squeeze.reset(new Pipeline(vkdev));
    pipeline_squeeze->set_optimal_local_size_xyz(4, 4, 4);
    if (pipeline_squeeze->create(LayerShaderType::squeeze, opt, specializations) != 0)
    {
        pipeline_squeeze.reset();
        return -1;
    }

    // int8 metadata fallback gather; leave null on failure so float paths still work and fallback returns -1
    pipeline_squeeze_int8.reset(new Pipeline(vkdev));
    pipeline_squeeze_int8->set_optimal_local_size_xyz(4, 4, 4);
    if (pipeline_squeeze_int8->create(LayerShaderType::squeeze_int8, opt, specializations) != 0)
    {
        pipeline_squeeze_int8.reset();
    }

    return 0;
}

int Squeeze_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    pipeline_squeeze.reset();
    pipeline_squeeze_int8.reset();

    return 0;
}

int Squeeze_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int elempack = bottom_blob.elempack;
    if (dims < 1 || dims > 4 || elempack < 1)
        return -1;

    // scalar extents corresponding to unpacked Mat::w/h/d/c
    const int w = bottom_blob.w * (dims == 1 ? elempack : 1);
    const int h = dims >= 2 ? bottom_blob.h * (dims == 2 ? elempack : 1) : 1;
    const int d = bottom_blob.d;
    const int channels = dims >= 3 ? bottom_blob.c * elempack : 1;

    bool _squeeze_w = false;
    bool _squeeze_h = false;
    bool _squeeze_d = false;
    bool _squeeze_c = false;

    if (axes.empty())
    {
        _squeeze_w = w == 1 && squeeze_w;
        _squeeze_h = h == 1 && squeeze_h;
        _squeeze_d = d == 1 && squeeze_d;
        _squeeze_c = channels == 1 && squeeze_c;
    }
    else
    {
        const int* axes_ptr = axes;
        for (int i = 0; i < axes.w; i++)
        {
            int axis = axes_ptr[i];
            if (axis < 0)
                axis = dims + axis;

            if (dims == 1 && axis == 0)
                _squeeze_w = w == 1;
            if (dims == 2 && axis == 0)
                _squeeze_h = h == 1;
            if (dims == 2 && axis == 1)
                _squeeze_w = w == 1;
            if (dims == 3 && axis == 0)
                _squeeze_c = channels == 1;
            if (dims == 3 && axis == 1)
                _squeeze_h = h == 1;
            if (dims == 3 && axis == 2)
                _squeeze_w = w == 1;
            if (dims == 4 && axis == 0)
                _squeeze_c = channels == 1;
            if (dims == 4 && axis == 1)
                _squeeze_d = d == 1;
            if (dims == 4 && axis == 2)
                _squeeze_h = h == 1;
            if (dims == 4 && axis == 3)
                _squeeze_w = w == 1;
        }
    }

    // ncnn logical axis sequence: [w] / [h,w] / [c,h,w] / [c,d,h,w]
    int in_seq_size[4] = {1, 1, 1, 1};
    bool sq[4] = {false, false, false, false};
    if (dims == 1)
    {
        in_seq_size[0] = w;
        sq[0] = _squeeze_w;
    }
    else if (dims == 2)
    {
        in_seq_size[0] = h;
        in_seq_size[1] = w;
        sq[0] = _squeeze_h;
        sq[1] = _squeeze_w;
    }
    else if (dims == 3)
    {
        in_seq_size[0] = channels;
        in_seq_size[1] = h;
        in_seq_size[2] = w;
        sq[0] = _squeeze_c;
        sq[1] = _squeeze_h;
        sq[2] = _squeeze_w;
    }
    else
    {
        in_seq_size[0] = channels;
        in_seq_size[1] = d;
        in_seq_size[2] = h;
        in_seq_size[3] = w;
        sq[0] = _squeeze_c;
        sq[1] = _squeeze_d;
        sq[2] = _squeeze_h;
        sq[3] = _squeeze_w;
    }

    ReshapeMetadataPlan plan = {};
    for (int i = 0; i < 4; i++)
    {
        plan.out_to_in[i] = -1;
        plan.in_to_out[i] = -1;
    }
    plan.mapping_valid = true;

    int out_seq_size[4] = {1, 1, 1, 1};
    int outdims = 0;
    for (int k = 0; k < dims; k++)
    {
        if (sq[k])
            continue;

        out_seq_size[outdims] = in_seq_size[k];
        plan.out_to_in[outdims] = k;
        plan.in_to_out[k] = outdims;
        outdims++;
    }
    if (outdims == 0)
    {
        outdims = 1;
        out_seq_size[0] = 1;
        plan.out_to_in[0] = -1;
    }

    plan.outdims = outdims;
    plan.out_w_s = 1;
    plan.out_h_s = 1;
    plan.out_d_s = 1;
    plan.out_c_s = 1;
    if (outdims == 1)
    {
        plan.out_w_s = out_seq_size[0];
    }
    else if (outdims == 2)
    {
        plan.out_h_s = out_seq_size[0];
        plan.out_w_s = out_seq_size[1];
    }
    else if (outdims == 3)
    {
        plan.out_c_s = out_seq_size[0];
        plan.out_h_s = out_seq_size[1];
        plan.out_w_s = out_seq_size[2];
    }
    else
    {
        plan.out_c_s = out_seq_size[0];
        plan.out_d_s = out_seq_size[1];
        plan.out_h_s = out_seq_size[2];
        plan.out_w_s = out_seq_size[3];
    }

    if (try_metadata_zero_copy(bottom_blob, plan, top_blob))
        return 0;

    return record_metadata_fallback(cmd, pipeline_squeeze.get(), vkdev, bottom_blob, plan, top_blob, opt, pipeline_squeeze_int8.get());
}

int Squeeze_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    return forward(bottom_blobs[0], top_blobs[0], cmd, opt);
}

} // namespace ncnn
