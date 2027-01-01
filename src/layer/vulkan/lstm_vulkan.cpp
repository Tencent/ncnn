// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "lstm_vulkan.h"

#include "layer_shader_type.h"

#include <algorithm>

namespace ncnn {

LSTM_vulkan::LSTM_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_lstm_input = 0;
    pipeline_lstm_step = 0;
}

int LSTM_vulkan::load_param(const ParamDict& pd)
{
    int ret = LSTM::load_param(pd);
    if (ret != 0)
        return ret;

    // Each direction keeps its hidden, cell and unprojected states in one workgroup.
    // Use the Vulkan minimum if the device is assigned after load_param.
    const size_t max_shared_memory = vkdev ? vkdev->info.max_shared_memory_size() : 16384;
    if (int8_scale_term || ((size_t)hidden_size * 2 + num_output) * sizeof(float) > max_shared_memory)
    {
        support_vulkan = false;
        support_vulkan_packing = false;
        support_vulkan_any_packing = false;
    }

    return 0;
}

int LSTM_vulkan::create_pipeline(const Option& opt)
{
    if (!support_vulkan)
        return 0;

    const int num_directions = direction == 2 ? 2 : 1;
    const int size = weight_data_size / num_directions / hidden_size / 4;

    {
        std::vector<vk_specialization_type> specializations(2);
        specializations[0].i = size;
        specializations[1].i = hidden_size;

        pipeline_lstm_input = new Pipeline(vkdev);
        pipeline_lstm_input->set_local_size_xyz(32, 4, 1);
        int ret = pipeline_lstm_input->create(LayerShaderType::lstm_input, opt, specializations);
        if (ret != 0)
            return ret;
    }

    {
        // Split each recurrent dot product across four lanes when the state fits.
        const int max_threads = std::min(512, (int)std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations()));
        const int subgroup_size = vkdev->info.subgroup_size();
        const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        Option opt_step = opt;
        opt_step.use_subgroup_ops = opt.use_subgroup_ops && subgroup_size >= 16 && subgroup_size <= 128
                                    && (vkdev->info.support_subgroup_ops() & required_subgroup_ops) == required_subgroup_ops
                                    && num_output == hidden_size && num_output >= 64 && num_output <= max_threads / 4
                                    && num_output * 4 % subgroup_size == 0 && num_output * 4 / subgroup_size <= (int)vkdev->info.max_compute_workgroup_subgroups();
        const int local_size_x = opt_step.use_subgroup_ops ? num_output * 4 : std::min(std::max(hidden_size, num_output), max_threads);

        std::vector<vk_specialization_type> specializations(3);
        specializations[0].i = hidden_size;
        specializations[1].i = num_output;
        specializations[2].i = direction;

        pipeline_lstm_step = new Pipeline(vkdev);
        pipeline_lstm_step->set_local_size_xyz(local_size_x, 1, 1);
        int ret = pipeline_lstm_step->create(LayerShaderType::lstm_step, opt_step, specializations);
        if (ret != 0)
            return ret;
    }

    return 0;
}

int LSTM_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_lstm_input;
    pipeline_lstm_input = 0;

    delete pipeline_lstm_step;
    pipeline_lstm_step = 0;

    return 0;
}

int LSTM_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (!support_vulkan)
        return 0;

    const int num_directions = direction == 2 ? 2 : 1;

    // Interleave the I, F, O, G weights and keep adjacent hidden units contiguous.
    // The first row of each input matrix holds the four biases.
    for (int k = 0; k < 2; k++)
    {
        const Mat& weight_data = k == 0 ? weight_xc_data : weight_hc_data;
        const int rows = weight_data.w + (k == 0 ? 1 : 0);

        Mat weight_data_packed(hidden_size, rows * num_directions, (size_t)16u, 4);
        if (weight_data_packed.empty())
            return -100;

        for (int dr = 0; dr < num_directions; dr++)
        {
            const Mat weight = weight_data.channel(dr);
            const Mat bias = bias_c_data.channel(dr);

            if (k == 0)
            {
                float* ptr = weight_data_packed.row(dr * rows);
                for (int q = 0; q < hidden_size; q++)
                {
                    for (int g = 0; g < 4; g++)
                        *ptr++ = bias.row(g)[q];
                }
            }

            for (int i = 0; i < weight.w; i++)
            {
                float* ptr = weight_data_packed.row(dr * rows + (k == 0 ? 1 : 0) + i);
                for (int q = 0; q < hidden_size; q++)
                {
                    for (int g = 0; g < 4; g++)
                        *ptr++ = weight.row(g * hidden_size + q)[i];
                }
            }
        }

        VkMat& weight_data_gpu = k == 0 ? weight_xc_data_gpu : weight_hc_data_gpu;
        cmd.record_upload(weight_data_packed, weight_data_gpu, opt);
        if (weight_data_gpu.empty())
            return -100;
    }

    if (num_output != hidden_size)
    {
        Mat weight_hr_data_packed(num_output, hidden_size * num_directions);
        if (weight_hr_data_packed.empty())
            return -100;

        for (int dr = 0; dr < num_directions; dr++)
        {
            const Mat weight = weight_hr_data.channel(dr);
            for (int i = 0; i < hidden_size; i++)
            {
                float* ptr = weight_hr_data_packed.row(dr * hidden_size + i);
                for (int q = 0; q < num_output; q++)
                    ptr[q] = weight.row(q)[i];
            }
        }

        cmd.record_upload(weight_hr_data_packed, weight_hr_data_gpu, opt);
        if (weight_hr_data_gpu.empty())
            return -100;
    }

    if (opt.lightmode)
    {
        weight_xc_data.release();
        bias_c_data.release();
        weight_hc_data.release();
        weight_hr_data.release();
    }

    return 0;
}

int LSTM_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    std::vector<VkMat> bottom_blobs(1, bottom_blob);
    std::vector<VkMat> top_blobs(1);
    int ret = forward(bottom_blobs, top_blobs, cmd, opt);
    top_blob = top_blobs[0];
    return ret;
}

int LSTM_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    const VkMat& bottom_blob = bottom_blobs[0];
    const int num_directions = direction == 2 ? 2 : 1;
    const int elempack = bottom_blob.elempack;
    const int T = bottom_blob.h * elempack;
    const size_t elemsize = bottom_blob.elemsize;

    if (bottom_blob.dims != 2 || bottom_blob.w != weight_data_size / num_directions / hidden_size / 4)
        return -1;

    VkMat& top_blob = top_blobs[0];
    top_blob.create(num_output * num_directions, bottom_blob.h, elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    if (top_blobs.size() == 3)
    {
        top_blobs[1].create(num_output, num_directions, elemsize / elempack, 1, opt.blob_vkallocator);
        top_blobs[2].create(hidden_size, num_directions, elemsize / elempack, 1, opt.blob_vkallocator);
        if (top_blobs[1].empty() || top_blobs[2].empty())
            return -100;
    }

    // Compute the input contribution for all time steps in parallel.
    VkMat gates(hidden_size, T * num_directions, (size_t)16u, 4, opt.workspace_vkallocator);
    if (gates.empty())
        return -100;

    {
        std::vector<VkMat> bindings(4);
        bindings[0] = bottom_blob;
        bindings[1] = bottom_blob;
        bindings[2] = weight_xc_data_gpu;
        bindings[3] = gates;

        std::vector<vk_constant_type> constants(2);
        constants[0].i = bottom_blob.h;
        constants[1].i = elempack;

        VkMat dispatcher;
        dispatcher.w = hidden_size;
        dispatcher.h = bottom_blob.h;
        dispatcher.c = num_directions;

        cmd.record_pipeline(pipeline_lstm_input, bindings, constants, dispatcher);
    }

    {
        std::vector<VkMat> bindings(8);
        bindings[0] = gates;
        bindings[1] = top_blob;
        bindings[2] = weight_hc_data_gpu;
        bindings[3] = weight_hr_data_gpu;
        if (bottom_blobs.size() == 3)
        {
            bindings[4] = bottom_blobs[1];
            bindings[5] = bottom_blobs[2];
        }
        if (top_blobs.size() == 3)
        {
            bindings[6] = top_blobs[1];
            bindings[7] = top_blobs[2];
        }

        std::vector<vk_constant_type> constants(5);
        constants[0].i = T;
        constants[1].i = elempack;
        constants[2].i = bottom_blobs.size() == 3;
        constants[3].i = top_blobs.size() == 3;
        constants[4].i = pipeline_lstm_step->local_size_x();

        VkMat dispatcher;
        dispatcher.w = pipeline_lstm_step->local_size_x();
        dispatcher.h = num_directions;
        dispatcher.c = 1;

        cmd.record_pipeline(pipeline_lstm_step, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
