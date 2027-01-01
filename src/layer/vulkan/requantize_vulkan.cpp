// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "requantize_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

Requantize_vulkan::Requantize_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_requantize = 0;
    pipeline_requantize_pack4 = 0;
}

int Requantize_vulkan::create_pipeline(const Option& opt)
{
    const bool use_quant_vec = resolve_vulkan_variant_mode(opt.use_vulkan_dynamic_packing, "NCNN_VULKAN_ENABLE_QUANT_VEC", "NCNN_VULKAN_DISABLE_QUANT_VEC");

    std::vector<vk_specialization_type> specializations(9 + 3);
    specializations[0].i = scale_in_data_size;
    specializations[1].f = 0.f;
    specializations[2].i = scale_out_data_size;
    specializations[3].f = 0.f;
    specializations[4].i = bias_data_size;
    specializations[5].f = 0.f;
    specializations[6].i = activation_type;
    specializations[7].f = 0.f;
    specializations[8].f = 0.f;
    specializations[9 + 0].u32 = 0;
    specializations[9 + 1].u32 = 0;
    specializations[9 + 2].u32 = 0;

    if (!use_quant_vec)
    {
        const Mat& shape = bottom_shapes.empty() ? Mat() : bottom_shapes[0];
        const Mat& out_shape = top_shapes.empty() ? Mat() : top_shapes[0];
        const int dims = shape.dims;

        if (dims != 0 && out_shape.dims != 0)
        {
            const size_t elemsize = shape.elempack * 4u;
            const size_t out_elemsize = out_shape.elempack * 1u;

            Mat shape_packed;
            if (dims == 1) shape_packed = Mat(shape.w, (void*)0, elemsize, shape.elempack);
            if (dims == 2) shape_packed = Mat(shape.w, shape.h, (void*)0, elemsize, shape.elempack);
            if (dims == 3) shape_packed = Mat(shape.w, shape.h, shape.c, (void*)0, elemsize, shape.elempack);
            if (dims == 4) shape_packed = Mat(shape.w, shape.h, shape.d, shape.c, (void*)0, elemsize, shape.elempack);

            Mat out_shape_packed;
            if (dims == 1) out_shape_packed = Mat(out_shape.w, (void*)0, out_elemsize, out_shape.elempack);
            if (dims == 2) out_shape_packed = Mat(out_shape.w, out_shape.h, (void*)0, out_elemsize, out_shape.elempack);
            if (dims == 3) out_shape_packed = Mat(out_shape.w, out_shape.h, out_shape.c, (void*)0, out_elemsize, out_shape.elempack);
            if (dims == 4) out_shape_packed = Mat(out_shape.w, out_shape.h, out_shape.d, out_shape.c, (void*)0, out_elemsize, out_shape.elempack);

            size_t c = 0;
            size_t in_stride = 0;
            size_t out_stride = 0;
            if (dims == 1)
            {
                c = 1;
                in_stride = shape_packed.w;
                out_stride = out_shape_packed.w;
            }
            if (dims == 2)
            {
                c = shape_packed.h;
                in_stride = shape_packed.w;
                out_stride = out_shape_packed.w;
            }
            if (dims == 3 || dims == 4)
            {
                c = shape_packed.c;
                in_stride = shape_packed.cstep;
                out_stride = out_shape_packed.cstep;
            }

            specializations[1].f = scale_in_data_size == 1 ? scale_in_data[0] : 1.f;
            specializations[3].f = scale_out_data_size == 1 ? scale_out_data[0] : 1.f;
            specializations[5].f = bias_data_size == 1 ? bias_data[0] : 0.f;
            specializations[7].f = activation_params.w >= 1 ? activation_params[0] : 0.f;
            specializations[8].f = activation_params.w == 2 ? activation_params[1] : 0.f;
            specializations[9 + 0].u32 = (uint32_t)c;
            specializations[9 + 1].u32 = (uint32_t)in_stride;
            specializations[9 + 2].u32 = (uint32_t)out_stride;
        }
    }

    const int local_size_x = std::max(16, (int)vkdev->info.subgroup_size());

    pipeline_requantize = new Pipeline(vkdev);
    pipeline_requantize->set_optimal_local_size_xyz(local_size_x, 1, 1);
    if (pipeline_requantize->create(LayerShaderType::requantize, opt, specializations) != 0)
    {
        destroy_pipeline(opt);
        return -1;
    }

    pipeline_requantize_pack4 = new Pipeline(vkdev);
    pipeline_requantize_pack4->set_optimal_local_size_xyz(local_size_x, 1, 1);
    if (pipeline_requantize_pack4->create(LayerShaderType::requantize_pack4, opt, specializations) != 0)
    {
        destroy_pipeline(opt);
        return -1;
    }

    return 0;
}

int Requantize_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_requantize;
    pipeline_requantize = 0;

    delete pipeline_requantize_pack4;
    pipeline_requantize_pack4 = 0;

    return 0;
}

int Requantize_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (scale_in_data_size > 1)
    {
        cmd.record_upload(scale_in_data, scale_in_data_gpu, opt);
    }

    if (scale_out_data_size > 1)
    {
        cmd.record_upload(scale_out_data, scale_out_data_gpu, opt);
    }

    if (bias_data_size > 1)
    {
        cmd.record_upload(bias_data, bias_data_gpu, opt);
    }

    return 0;
}

int Requantize_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;

    size_t out_elemsize = 1u * elempack;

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

    std::vector<vk_constant_type> constants(8);
    constants[0].u32 = (uint32_t)c;
    constants[1].u32 = (uint32_t)in_stride;
    constants[2].u32 = (uint32_t)out_stride;
    constants[3].f = scale_in_data_size == 1 ? scale_in_data[0] : 1.f;
    constants[4].f = scale_out_data_size == 1 ? scale_out_data[0] : 1.f;
    constants[5].f = bias_data_size == 1 ? bias_data[0] : 0.f;
    constants[6].f = activation_params.w >= 1 ? activation_params[0] : 0.f;
    constants[7].f = activation_params.w == 2 ? activation_params[1] : 0.f;

    VkMat dispatcher;
    dispatcher.h = (int)c;
    dispatcher.c = 1;

    if (elempack == 4)
    {
        dispatcher.w = (int)in_stride;
        std::vector<VkMat> bindings_pack4(5);
        bindings_pack4[0] = bottom_blob;
        bindings_pack4[1] = top_blob;
        bindings_pack4[2] = scale_in_data_gpu;
        bindings_pack4[3] = scale_out_data_gpu;
        bindings_pack4[4] = bias_data_gpu;
        cmd.record_pipeline(pipeline_requantize_pack4, bindings_pack4, constants, dispatcher);
    }
    else
    {
        dispatcher.w = (int)((in_stride + 3) / 4);
        std::vector<VkMat> bindings(7);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;
        bindings[2] = scale_in_data_gpu;
        bindings[3] = scale_out_data_gpu;
        bindings[4] = bias_data_gpu;
        bindings[5] = bottom_blob;
        bindings[6] = top_blob;
        cmd.record_pipeline(pipeline_requantize, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
