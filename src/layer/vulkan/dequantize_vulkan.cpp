// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "dequantize_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Dequantize_vulkan::Dequantize_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_dequantize = 0;
    pipeline_dequantize_pack4 = 0;
}

int Dequantize_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations(4 + 3);
    specializations[0].i = scale_data_size;
    specializations[1].f = 0.f; // push scale_value
    specializations[2].i = bias_data_size;
    specializations[3].f = 0.f; // push bias_value
    // zero shape-derived strides so psc reads push constants
    specializations[4 + 0].u32 = 0;
    specializations[4 + 1].u32 = 0;
    specializations[4 + 2].u32 = 0;

    const int local_size_x = std::max(16, (int)vkdev->info.subgroup_size());

    pipeline_dequantize = new Pipeline(vkdev);
    pipeline_dequantize->set_optimal_local_size_xyz(local_size_x, 1, 1);
    if (pipeline_dequantize->create(LayerShaderType::dequantize, opt, specializations) != 0)
    {
        destroy_pipeline(opt);
        return -1;
    }

    pipeline_dequantize_pack4 = new Pipeline(vkdev);
    pipeline_dequantize_pack4->set_optimal_local_size_xyz(local_size_x, 1, 1);
    if (pipeline_dequantize_pack4->create(LayerShaderType::dequantize_pack4, opt, specializations) != 0)
    {
        destroy_pipeline(opt);
        return -1;
    }

    return 0;
}

int Dequantize_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_dequantize;
    pipeline_dequantize = 0;

    delete pipeline_dequantize_pack4;
    pipeline_dequantize_pack4 = 0;

    return 0;
}

int Dequantize_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (scale_data_size > 1)
    {
        cmd.record_upload(scale_data, scale_data_gpu, opt);
    }

    if (bias_data_size > 1)
    {
        cmd.record_upload(bias_data, bias_data_gpu, opt);
    }

    return 0;
}

int Dequantize_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;

    size_t out_elemsize;
    if (opt.use_fp16_storage || opt.use_fp16_packed || opt.use_bf16_storage || opt.use_bf16_packed)
    {
        out_elemsize = elempack * 2u;
    }
    else
    {
        out_elemsize = elempack * 4u;
    }

    if (dims == 1)
        top_blob.create(w, out_elemsize, elempack, opt.blob_vkallocator);
    if (dims == 2)
        top_blob.create(w, h, out_elemsize, elempack, opt.blob_vkallocator);
    if (dims == 3)
        top_blob.create(w, h, channels, out_elemsize, elempack, opt.blob_vkallocator);
    if (dims == 4)
        top_blob.create(w, h, d, channels, out_elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    size_t c = 0;
    size_t in_stride = 0;
    size_t out_stride = 0;
    if (dims == 1)
    {
        c = 1;
        in_stride = bottom_blob.w;
        out_stride = top_blob.w;
    }
    if (dims == 2)
    {
        c = bottom_blob.h;
        in_stride = bottom_blob.w;
        out_stride = top_blob.w;
    }
    if (dims == 3 || dims == 4)
    {
        c = bottom_blob.c;
        in_stride = bottom_blob.cstep;
        out_stride = top_blob.cstep;
    }

    std::vector<vk_constant_type> constants(5);
    constants[0].u32 = (uint32_t)c;
    constants[1].u32 = (uint32_t)in_stride;
    constants[2].u32 = (uint32_t)out_stride;
    constants[3].f = scale_data_size == 1 ? scale_data[0] : 1.f;
    constants[4].f = bias_data_size == 1 ? bias_data[0] : 0.f;

    VkMat dispatcher;
    dispatcher.h = (int)c;
    dispatcher.c = 1;

    if (elempack == 4)
    {
        dispatcher.w = (int)in_stride;
        std::vector<VkMat> bindings_pack4(4);
        bindings_pack4[0] = bottom_blob;
        bindings_pack4[1] = top_blob;
        bindings_pack4[2] = scale_data_gpu;
        bindings_pack4[3] = bias_data_gpu;
        cmd.record_pipeline(pipeline_dequantize_pack4, bindings_pack4, constants, dispatcher);
    }
    else
    {
        dispatcher.w = (int)((in_stride + 3) / 4);
        std::vector<VkMat> bindings(6);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;
        bindings[2] = scale_data_gpu;
        bindings[3] = bias_data_gpu;
        bindings[4] = bottom_blob;
        bindings[5] = top_blob;
        cmd.record_pipeline(pipeline_dequantize, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
