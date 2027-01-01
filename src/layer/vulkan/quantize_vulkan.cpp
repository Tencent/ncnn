// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "quantize_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Quantize_vulkan::Quantize_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_quantize = 0;
    pipeline_quantize_pack4 = 0;
}

int Quantize_vulkan::create_pipeline(const Option& opt)
{
    const bool use_quant_vec = resolve_vulkan_variant_mode(opt.use_vulkan_dynamic_packing, "NCNN_VULKAN_ENABLE_QUANT_VEC", "NCNN_VULKAN_DISABLE_QUANT_VEC");

    std::vector<vk_specialization_type> specializations(2 + 3);
    specializations[0].i = scale_data_size;
    specializations[1].f = 0.f;
    specializations[2 + 0].u32 = 0;
    specializations[2 + 1].u32 = 0;
    specializations[2 + 2].u32 = 0;

    if (!use_quant_vec)
    {
        const Mat& shape = bottom_shapes.empty() ? Mat() : bottom_shapes[0];
        const Mat& out_shape = top_shapes.empty() ? Mat() : top_shapes[0];
        const int dims = shape.dims;

        if (dims != 0 && out_shape.dims != 0)
        {
            const size_t out_elemsize = shape.elempack * 1u; // int8

            Mat out_shape_packed;
            if (dims == 1) out_shape_packed = Mat(out_shape.w, (void*)0, out_elemsize, shape.elempack);
            if (dims == 2) out_shape_packed = Mat(out_shape.w, out_shape.h, (void*)0, out_elemsize, shape.elempack);
            if (dims == 3) out_shape_packed = Mat(out_shape.w, out_shape.h, out_shape.c, (void*)0, out_elemsize, shape.elempack);
            if (dims == 4) out_shape_packed = Mat(out_shape.w, out_shape.h, out_shape.d, out_shape.c, (void*)0, out_elemsize, shape.elempack);

            size_t c = 0;
            size_t in_stride = 0;
            size_t out_stride = 0;
            if (dims == 1)
            {
                c = 1;
                in_stride = shape.w;
                out_stride = out_shape_packed.w;
            }
            if (dims == 2)
            {
                c = shape.h;
                in_stride = shape.w;
                out_stride = out_shape_packed.w;
            }
            if (dims == 3 || dims == 4)
            {
                c = shape.c;
                in_stride = shape.cstep;
                out_stride = out_shape_packed.cstep;
            }

            specializations[1].f = scale_data_size == 1 ? scale_data[0] : 1.f;
            specializations[2 + 0].u32 = (uint32_t)c;
            specializations[2 + 1].u32 = (uint32_t)in_stride;
            specializations[2 + 2].u32 = (uint32_t)out_stride;
        }
    }

    const int local_size_x = std::max(16, (int)vkdev->info.subgroup_size());

    // create both pack1 and pack4 pipelines so runtime elempack never mismatches shape hints
    pipeline_quantize = new Pipeline(vkdev);
    pipeline_quantize->set_optimal_local_size_xyz(local_size_x, 1, 1);
    if (pipeline_quantize->create(LayerShaderType::quantize, opt, specializations) != 0)
    {
        destroy_pipeline(opt);
        return -1;
    }

    pipeline_quantize_pack4 = new Pipeline(vkdev);
    pipeline_quantize_pack4->set_optimal_local_size_xyz(local_size_x, 1, 1);
    if (pipeline_quantize_pack4->create(LayerShaderType::quantize_pack4, opt, specializations) != 0)
    {
        destroy_pipeline(opt);
        return -1;
    }

    return 0;
}

int Quantize_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_quantize;
    pipeline_quantize = 0;

    delete pipeline_quantize_pack4;
    pipeline_quantize_pack4 = 0;

    return 0;
}

int Quantize_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (scale_data_size > 1)
    {
        cmd.record_upload(scale_data, scale_data_gpu, opt);
    }

    return 0;
}

int Quantize_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;

    const size_t out_elemsize = 1u * elempack;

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

    std::vector<VkMat> bindings(5);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;
    bindings[2] = scale_data_gpu;
    bindings[3] = top_blob;
    bindings[4] = bottom_blob;

    std::vector<vk_constant_type> constants(4);
    constants[0].u32 = (uint32_t)c;
    constants[1].u32 = (uint32_t)in_stride;
    constants[2].u32 = (uint32_t)out_stride;
    constants[3].f = scale_data_size == 1 ? scale_data[0] : 1.f;

    VkMat dispatcher;
    if (elempack == 4)
    {
        dispatcher.w = (int)in_stride;
        std::vector<VkMat> bindings_pack4(3);
        bindings_pack4[0] = bottom_blob;
        bindings_pack4[1] = top_blob;
        bindings_pack4[2] = scale_data_gpu;
        dispatcher.h = (int)c;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_quantize_pack4, bindings_pack4, constants, dispatcher);
    }
    else
    {
        dispatcher.w = (int)((in_stride + 3) / 4);
        dispatcher.h = (int)c;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_quantize, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
