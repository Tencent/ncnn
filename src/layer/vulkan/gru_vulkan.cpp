// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "gru_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

GRU_vulkan::GRU_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_gru_step = 0;
    pipeline_gru_step_pack4 = 0;
}

int GRU_vulkan::load_param(const ParamDict& pd)
{
    int ret = GRU::load_param(pd);

    if (int8_scale_term)
        support_vulkan = false;

    return ret;
}

int GRU_vulkan::create_pipeline(const Option& opt)
{
    if (!support_vulkan)
        return 0;

    // Keep one direction in a workgroup when all hidden units fit.
    const int subgroup_size = (int)vkdev->info.subgroup_size();
    const int max_threads = (int)std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations()) / subgroup_size * subgroup_size;
    const int local_size_x = num_output <= max_threads ? num_output : std::min(128, max_threads);

    // Exchange hidden units in registers when one full subgroup owns a direction.
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    Option opt_pipeline = opt;
    opt_pipeline.use_subgroup_ops = opt.use_subgroup_ops && num_output <= std::min(subgroup_size, 32)
                                    && vkdev->info.queryMaintenance4Features().maintenance4 && vkdev->info.support_subgroup_size_control()
                                    && (vkdev->info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
                                    && (vkdev->info.support_subgroup_ops() & required_subgroup_ops) == required_subgroup_ops;

    std::vector<vk_specialization_type> specializations(1);
    specializations[0].i = num_output <= max_threads ? num_output : 1;

    pipeline_gru_step = new Pipeline(vkdev);
    pipeline_gru_step->set_local_size_xyz(local_size_x, 1, 1);
    int ret = pipeline_gru_step->create(LayerShaderType::gru_step, opt_pipeline, specializations);
    if (ret != 0)
        return ret;

    if (num_output <= max_threads)
    {
        pipeline_gru_step_pack4 = new Pipeline(vkdev);
        pipeline_gru_step_pack4->set_local_size_xyz(local_size_x, 1, 1);
        return pipeline_gru_step_pack4->create(LayerShaderType::gru_step_pack4, opt_pipeline, specializations);
    }

    return 0;
}

int GRU_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_gru_step;
    pipeline_gru_step = 0;

    delete pipeline_gru_step_pack4;
    pipeline_gru_step_pack4 = 0;

    return 0;
}

int GRU_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (!support_vulkan)
        return 0;

    // Transpose each gate so neighboring invocations read consecutive weights.
    for (int k = 0; k < 2; k++)
    {
        Mat& weight = k == 0 ? weight_xc_data : weight_hc_data;
        VkMat& weight_gpu = k == 0 ? weight_xc_data_gpu : weight_hc_data_gpu;

        Mat weight_packed(num_output, 3 * weight.w, weight.c);
        if (weight_packed.empty())
            return -100;

        for (int d = 0; d < weight.c; d++)
        {
            const Mat w = weight.channel(d);
            Mat g = weight_packed.channel(d);
            for (int q = 0; q < num_output; q++)
            {
                const float* r = w.row(q);
                const float* u = w.row(num_output + q);
                const float* n = w.row(2 * num_output + q);
                for (int i = 0; i < weight.w; i++)
                {
                    g.row(i * 3)[q] = r[i];
                    g.row(i * 3 + 1)[q] = u[i];
                    g.row(i * 3 + 2)[q] = n[i];
                }
            }
        }

        cmd.record_upload(weight_packed, weight_gpu, opt);
        if (opt.lightmode)
            weight.release();
    }

    cmd.record_upload(bias_c_data, bias_c_data_gpu, opt);
    if (opt.lightmode)
        bias_c_data.release();

    return 0;
}

int GRU_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    const VkMat& bottom_blob = bottom_blobs[0];
    const int elempack = bottom_blob.elempack;
    if (elempack != 1 && elempack != 4)
        return -1;

    const int T = bottom_blob.h * elempack;
    const int num_directions = direction == 2 ? 2 : 1;
    const int outw = num_output * num_directions;

    VkMat& top_blob = top_blobs[0];
    top_blob.create(outw, bottom_blob.h, bottom_blob.elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(8);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;
    bindings[2] = weight_xc_data_gpu;
    bindings[3] = bias_c_data_gpu;
    bindings[4] = weight_hc_data_gpu;
    if (bottom_blobs.size() == 2)
        bindings[5] = bottom_blobs[1];

    if (top_blobs.size() == 2)
    {
        VkMat& hidden = top_blobs[1];
        if (!bindings[5].empty())
            hidden.create_like(bindings[5], opt.blob_vkallocator);
        else
            hidden.create(num_output, num_directions, bottom_blob.elemsize / elempack, 1, opt.blob_vkallocator);
        if (hidden.empty())
            return -100;

        bindings[6] = hidden;
    }

    // Larger states need a dispatch boundary between recurrent steps.
    const int steps = num_output <= (int)pipeline_gru_step->local_size_x() ? 64 : 1;
    const Pipeline* pipeline = elempack == 4 && pipeline_gru_step_pack4 ? pipeline_gru_step_pack4 : pipeline_gru_step;
    if (T > steps)
    {
        // Alternate the two fp32 states across dispatches.
        bindings[7].create(outw, 2, 4u, 1, opt.workspace_vkallocator);
        if (bindings[7].empty())
            return -100;
    }

    std::vector<vk_constant_type> constants(10);
    constants[0].i = bottom_blob.w;
    constants[1].i = T;
    constants[2].i = num_output;
    constants[3].i = direction;
    constants[4].i = elempack;
    constants[5].i = !bindings[5].empty();
    constants[6].i = !bindings[6].empty();

    VkMat dispatcher;
    dispatcher.w = num_output;
    dispatcher.h = num_directions;
    dispatcher.c = 1;

    for (int t = 0; t < T; t += steps)
    {
        constants[7].i = t;
        constants[8].i = std::min(T - t, steps);
        constants[9].i = t / steps % 2;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }

    return 0;
}

int GRU_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    std::vector<VkMat> bottom_blobs(1);
    std::vector<VkMat> top_blobs(1);
    bottom_blobs[0] = bottom_blob;

    int ret = forward(bottom_blobs, top_blobs, cmd, opt);
    top_blob = top_blobs[0];
    return ret;
}

} // namespace ncnn
