// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise1d_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

DeconvolutionDepthWise1D_vulkan::DeconvolutionDepthWise1D_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_deconvolutiondepthwise1d = 0;
    out_elempack_g = 1;
}

int DeconvolutionDepthWise1D_vulkan::load_param(const ParamDict& pd)
{
    int ret = DeconvolutionDepthWise1D::load_param(pd);

    if (dynamic_weight)
    {
        support_vulkan = false;
    }

    return ret;
}

int DeconvolutionDepthWise1D_vulkan::create_pipeline(const Option& opt)
{
    const Mat& shape = bottom_shapes.empty() ? Mat() : bottom_shapes[0];
    const Mat& out_shape = top_shapes.empty() ? Mat() : top_shapes[0];

    const int channels_g = weight_data_size / kernel_w / num_output;
    const int num_output_g = num_output / group;
    const int elempack = channels_g * group % 4 == 0 ? 4 : 1;
    const int out_elempack = num_output % 4 == 0 ? 4 : 1;

    // Depth-wise pack4 computes four independent groups together.
    const bool depthwise = channels_g == 1 && num_output_g == 1;
    const int elempack_g = depthwise ? elempack : (channels_g % 4 == 0 ? 4 : 1);
    out_elempack_g = depthwise ? out_elempack : (num_output_g % 4 == 0 ? 4 : 1);

    // Reverse the taps and keep the input channels for each tap contiguous.
    weight_data_packed.create(weight_data_size);
    if (weight_data_packed.empty())
        return -100;

    float* ptr = weight_data_packed;
    for (int p = 0; p < num_output; p += out_elempack_g)
    {
        for (int k = kernel_w - 1; k >= 0; k--)
        {
            for (int q = 0; q < channels_g; q++)
            {
                for (int i = 0; i < out_elempack_g; i++)
                {
                    *ptr++ = weight_data[((p + i) * channels_g + q) * kernel_w + k];
                }
            }
        }
    }

    if (opt.lightmode)
        weight_data.release();

    std::vector<vk_specialization_type> specializations(12 + 2);
    specializations[0].i = kernel_w;
    specializations[1].i = dilation_w;
    specializations[2].i = stride_w;
    specializations[3].i = bias_term;
    specializations[4].i = activation_type;
    specializations[5].f = activation_params.w >= 1 ? activation_params[0] : 0.f;
    specializations[6].f = activation_params.w >= 2 ? activation_params[1] : 0.f;
    specializations[7].i = channels_g;
    specializations[8].i = num_output_g;
    specializations[9].i = elempack;
    specializations[10].i = out_elempack;
    specializations[11].i = num_output / out_elempack_g;
    specializations[12 + 0].i = shape.w;
    specializations[12 + 1].i = out_shape.w;

    Mat local_size_xyz(16, std::min(4, num_output / out_elempack_g), 1, (void*)0);
    if (out_shape.dims != 0)
        local_size_xyz.w = std::min(16, out_shape.w);

    pipeline_deconvolutiondepthwise1d = new Pipeline(vkdev);
    pipeline_deconvolutiondepthwise1d->set_optimal_local_size_xyz(local_size_xyz);

    if (elempack_g == 4 && out_elempack_g == 4)
        return pipeline_deconvolutiondepthwise1d->create(LayerShaderType::deconvolutiondepthwise1d_pack4, opt, specializations);

    if (elempack_g == 1 && out_elempack_g == 4)
        return pipeline_deconvolutiondepthwise1d->create(LayerShaderType::deconvolutiondepthwise1d_pack1to4, opt, specializations);

    if (elempack_g == 4 && out_elempack_g == 1)
        return pipeline_deconvolutiondepthwise1d->create(LayerShaderType::deconvolutiondepthwise1d_pack4to1, opt, specializations);

    return pipeline_deconvolutiondepthwise1d->create(LayerShaderType::deconvolutiondepthwise1d, opt, specializations);
}

int DeconvolutionDepthWise1D_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_deconvolutiondepthwise1d;
    pipeline_deconvolutiondepthwise1d = 0;

    return 0;
}

int DeconvolutionDepthWise1D_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    cmd.record_upload(weight_data_packed, weight_data_gpu, opt);
    weight_data_packed.release();

    if (bias_term)
    {
        cmd.record_upload(bias_data, bias_data_gpu, opt);
        bias_data.release();
    }

    return 0;
}

int DeconvolutionDepthWise1D_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    if (bottom_blob.dims != 2 || bottom_blob.h * bottom_blob.elempack != weight_data_size / kernel_w / num_output * group)
        return -1;

    const int w = bottom_blob.w;
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    int outw = (w - 1) * stride_w + kernel_extent_w + output_pad_right;
    int front_cut = 0;
    if (pad_left > 0 || pad_right > 0)
    {
        front_cut = pad_left;
        outw -= pad_left + pad_right;
    }
    else if (output_w > 0)
    {
        const int wcut = outw - output_w;
        if (pad_left == -233 || pad_right == -233)
            front_cut = wcut / 2;
        else
            front_cut = wcut - wcut / 2;

        outw = output_w;
    }

    if (outw <= 0)
        return -1;

    const int out_elempack = num_output % 4 == 0 ? 4 : 1;
    const size_t out_elemsize = bottom_blob.elemsize / bottom_blob.elempack * out_elempack;

    top_blob.create(outw, num_output / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;
    bindings[2] = weight_data_gpu;
    bindings[3] = bias_data_gpu;

    std::vector<vk_constant_type> constants(3);
    constants[0].i = w;
    constants[1].i = outw;
    constants[2].i = front_cut;

    // Keep each workgroup on one stride phase so all lanes use the same taps.
    const int phases = bottom_blob.h * bottom_blob.elempack > group && outw / stride_w >= (int)pipeline_deconvolutiondepthwise1d->local_size_x() ? stride_w : 1;

    VkMat dispatcher;
    dispatcher.w = (outw - 1) / phases + 1;
    dispatcher.h = num_output / out_elempack_g;
    dispatcher.c = phases;

    cmd.record_pipeline(pipeline_deconvolutiondepthwise1d, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
