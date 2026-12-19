// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "cumulativesum_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

CumulativeSum_vulkan::CumulativeSum_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_cumulativesum = 0;
    pipeline_cumulativesum_pack4 = 0;
}

int CumulativeSum_vulkan::create_pipeline(const Option& opt)
{
    pipeline_cumulativesum = new Pipeline(vkdev);
    pipeline_cumulativesum->set_local_size_xyz(128, 1, 1);

    std::vector<vk_specialization_type> specializations(1);
    specializations[0].i = pipeline_cumulativesum->local_size_x();
    int ret = pipeline_cumulativesum->create(LayerShaderType::cumulativesum, opt, specializations);
    if (ret != 0)
        return ret;

    pipeline_cumulativesum_pack4 = new Pipeline(vkdev);
    pipeline_cumulativesum_pack4->set_local_size_xyz(128, 1, 1);
    return pipeline_cumulativesum_pack4->create(LayerShaderType::cumulativesum_pack4, opt, specializations);
}

int CumulativeSum_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_cumulativesum;
    pipeline_cumulativesum = 0;

    delete pipeline_cumulativesum_pack4;
    pipeline_cumulativesum_pack4 = 0;

    return 0;
}

int CumulativeSum_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& /*opt*/) const
{
    const int dims = bottom_top_blob.dims;
    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const int elempack = bottom_top_blob.elempack;
    const int positive_axis = dims == 1 ? 0 : axis < 0 ? dims + axis : axis;
    if (positive_axis < 0 || positive_axis >= dims || (elempack != 1 && elempack != 4))
        return -100;

    const bool scan_channels = dims >= 3 && positive_axis == 0;
    int scan_size;
    int scan_stride;
    if (scan_channels)
    {
        scan_size = channels;
        scan_stride = (int)bottom_top_blob.cstep;
    }
    else if (positive_axis == dims - 1)
    {
        scan_size = w;
        scan_stride = 1;
    }
    else if (positive_axis == dims - 2)
    {
        scan_size = h;
        scan_stride = w;
    }
    else
    {
        scan_size = d;
        scan_stride = w * h;
    }

    if (scan_size == 1 && (elempack == 1 || positive_axis != 0))
        return 0;

    const int lines_per_channel = scan_channels ? w * h * d : w * h * d / scan_size;
    const int lines = scan_channels ? lines_per_channel : lines_per_channel * channels;

    // Scan short or strided lines independently. Cooperate within a workgroup on long lines.
    const bool parallel = scan_size >= 128 && (scan_stride == 1 || lines < 128);

    std::vector<VkMat> bindings(1);
    bindings[0] = bottom_top_blob;

    std::vector<vk_constant_type> constants(7);
    constants[0].i = positive_axis;
    constants[1].i = scan_size;
    constants[2].i = scan_stride;
    constants[3].i = lines_per_channel;
    constants[4].i = (int)bottom_top_blob.cstep;
    constants[5].i = lines;
    constants[6].i = parallel;

    const Pipeline* pipeline = elempack == 4 ? pipeline_cumulativesum_pack4 : pipeline_cumulativesum;

    VkMat dispatcher;
    dispatcher.w = parallel ? pipeline->local_size_x() : lines;
    dispatcher.h = parallel ? lines : 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
