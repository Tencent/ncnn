// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

namespace {

enum SoftmaxStridedStage
{
    SoftmaxStridedStats = 0, // also holds SoftmaxStridedOnline when !split_strided
    SoftmaxStridedApply = 1,
    SoftmaxStridedMerge = 2,
    SoftmaxStridedOnline = 3
};

} // namespace

Softmax_vulkan::Softmax_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_softmax = 0;
    pipeline_softmax_pack4 = 0;
    for (int i = 0; i < 3; i++)
    {
        pipeline_softmax_strided[i] = 0;
        pipeline_softmax_strided_pack4[i][0] = 0;
        pipeline_softmax_strided_pack4[i][1] = 0;
    }

    pipeline_softmax_reduce_max = 0;
    pipeline_softmax_exp_sub_max = 0;
    pipeline_softmax_reduce_sum = 0;
    pipeline_softmax_div_sum = 0;

    pipeline_softmax_reduce_max_pack4 = 0;
    pipeline_softmax_exp_sub_max_pack4 = 0;
    pipeline_softmax_reduce_sum_pack4 = 0;
    pipeline_softmax_div_sum_pack4 = 0;
}

int Softmax_vulkan::create_pipeline(const Option& opt)
{
    // A positive axis can be innermost for one rank and strided for another.
    if (axis >= -1)
    {
        const uint32_t max_threads = std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations());
        const int local_size_x = (int)std::min(std::max(64u, vkdev->info.subgroup_size()), max_threads);

        {
            pipeline_softmax = new Pipeline(vkdev);
            pipeline_softmax->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(1);
            specializations[0].i = pipeline_softmax->local_size_x();

            int ret = pipeline_softmax->create(LayerShaderType::softmax, opt, specializations);
            if (ret != 0)
                return ret;
        }

        {
            // Four independent reductions benefit from subgroup arithmetic when
            // they fit in one subgroup or the device favors shared-memory fan-in.
            Option opt_pack4 = opt;
            opt_pack4.use_subgroup_ops = opt.use_subgroup_ops
                                         && (vkdev->info.prefer_shader_local_memory() || vkdev->info.min_subgroup_size() >= (uint32_t)local_size_x);

            pipeline_softmax_pack4 = new Pipeline(vkdev);
            pipeline_softmax_pack4->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(1);
            specializations[0].i = pipeline_softmax_pack4->local_size_x();

            int ret = pipeline_softmax_pack4->create(LayerShaderType::softmax_pack4, opt_pack4, specializations);
            if (ret != 0 || axis == -1)
                return ret;
        }
    }

    // Integrated GPUs can keep the statistics in one dispatch and avoid
    // reading and writing a separate workspace.
    const bool split_strided = vkdev->info.prefer_shader_local_memory();
    const int strided_pipeline_count = split_strided ? 3 : 1;
    for (int stage = 0; stage < strided_pipeline_count; stage++)
    {
        const int shader_stage = split_strided ? stage : SoftmaxStridedOnline;

        {
            Pipeline* pipeline = new Pipeline(vkdev);
            pipeline->set_local_size_xyz(64, 1, 1);

            std::vector<vk_specialization_type> specializations(2);
            specializations[0].i = pipeline->local_size_x();
            specializations[1].i = shader_stage;

            int ret = pipeline->create(LayerShaderType::softmax_strided, opt, specializations);
            pipeline_softmax_strided[stage] = pipeline;
            if (ret != 0)
                return ret;
        }

        for (int reduce_pack = 0; reduce_pack < 2; reduce_pack++)
        {
            Pipeline* pipeline = new Pipeline(vkdev);
            pipeline->set_local_size_xyz(64, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].i = reduce_pack;
            specializations[1].i = pipeline->local_size_x();
            specializations[2].i = shader_stage;

            int ret = pipeline->create(LayerShaderType::softmax_strided_pack4, opt, specializations);
            pipeline_softmax_strided_pack4[stage][reduce_pack] = pipeline;
            if (ret != 0)
                return ret;
        }
    }

    // The generic shaders take the extents and strides from each dispatch.
    {
        std::vector<vk_specialization_type> specializations(13);
        specializations[0].i = axis;

        // pack1
        {
            pipeline_softmax_reduce_max = new Pipeline(vkdev);
            pipeline_softmax_reduce_max->set_optimal_local_size_xyz(Mat());
            int ret = pipeline_softmax_reduce_max->create(LayerShaderType::softmax_reduce_max, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_exp_sub_max = new Pipeline(vkdev);
            pipeline_softmax_exp_sub_max->set_optimal_local_size_xyz(Mat());
            ret = pipeline_softmax_exp_sub_max->create(LayerShaderType::softmax_exp_sub_max, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_reduce_sum = new Pipeline(vkdev);
            pipeline_softmax_reduce_sum->set_optimal_local_size_xyz(Mat());
            ret = pipeline_softmax_reduce_sum->create(LayerShaderType::softmax_reduce_sum, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_div_sum = new Pipeline(vkdev);
            pipeline_softmax_div_sum->set_optimal_local_size_xyz(Mat());
            ret = pipeline_softmax_div_sum->create(LayerShaderType::softmax_div_sum, opt, specializations);
            if (ret != 0)
                return ret;
        }

        // pack4
        {
            pipeline_softmax_reduce_max_pack4 = new Pipeline(vkdev);
            pipeline_softmax_reduce_max_pack4->set_optimal_local_size_xyz(Mat());
            int ret = pipeline_softmax_reduce_max_pack4->create(LayerShaderType::softmax_reduce_max_pack4, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_exp_sub_max_pack4 = new Pipeline(vkdev);
            pipeline_softmax_exp_sub_max_pack4->set_optimal_local_size_xyz(Mat());
            ret = pipeline_softmax_exp_sub_max_pack4->create(LayerShaderType::softmax_exp_sub_max_pack4, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_reduce_sum_pack4 = new Pipeline(vkdev);
            pipeline_softmax_reduce_sum_pack4->set_optimal_local_size_xyz(Mat());
            ret = pipeline_softmax_reduce_sum_pack4->create(LayerShaderType::softmax_reduce_sum_pack4, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_div_sum_pack4 = new Pipeline(vkdev);
            pipeline_softmax_div_sum_pack4->set_optimal_local_size_xyz(Mat());
            ret = pipeline_softmax_div_sum_pack4->create(LayerShaderType::softmax_div_sum_pack4, opt, specializations);
            if (ret != 0)
                return ret;
        }
    }

    return 0;
}

int Softmax_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_softmax;
    pipeline_softmax = 0;

    delete pipeline_softmax_pack4;
    pipeline_softmax_pack4 = 0;

    for (int i = 0; i < 3; i++)
    {
        delete pipeline_softmax_strided[i];
        pipeline_softmax_strided[i] = 0;
        delete pipeline_softmax_strided_pack4[i][0];
        pipeline_softmax_strided_pack4[i][0] = 0;
        delete pipeline_softmax_strided_pack4[i][1];
        pipeline_softmax_strided_pack4[i][1] = 0;
    }

    delete pipeline_softmax_reduce_max;
    pipeline_softmax_reduce_max = 0;

    delete pipeline_softmax_exp_sub_max;
    pipeline_softmax_exp_sub_max = 0;

    delete pipeline_softmax_reduce_sum;
    pipeline_softmax_reduce_sum = 0;

    delete pipeline_softmax_div_sum;
    pipeline_softmax_div_sum = 0;

    delete pipeline_softmax_reduce_max_pack4;
    pipeline_softmax_reduce_max_pack4 = 0;

    delete pipeline_softmax_exp_sub_max_pack4;
    pipeline_softmax_exp_sub_max_pack4 = 0;

    delete pipeline_softmax_reduce_sum_pack4;
    pipeline_softmax_reduce_sum_pack4 = 0;

    delete pipeline_softmax_div_sum_pack4;
    pipeline_softmax_div_sum_pack4 = 0;

    return 0;
}

bool Softmax_vulkan::forward_inplace_strided(VkMat& bottom_top_blob, int positive_axis, VkCompute& cmd, const Option& opt) const
{
    if (!pipeline_softmax_strided[SoftmaxStridedStats] || bottom_top_blob.empty() || (bottom_top_blob.elempack != 1 && bottom_top_blob.elempack != 4))
        return false;

    const bool reduce_pack = positive_axis == 0;
    const bool pack4 = bottom_top_blob.elempack == 4;
    const size_t wh = (size_t)bottom_top_blob.w * bottom_top_blob.h;
    size_t inner = bottom_top_blob.w;
    size_t stride = bottom_top_blob.w;
    size_t plane_stride = 0;
    int planes = 1;
    int channels = bottom_top_blob.c;
    int extent = bottom_top_blob.h;
    if (reduce_pack && bottom_top_blob.dims >= 3)
    {
        // C separates spatial planes by the padded channel stride.
        inner = wh * bottom_top_blob.d;
        stride = bottom_top_blob.cstep;
        extent = bottom_top_blob.c;
        channels = 1;
    }
    else if (bottom_top_blob.dims == 4 && positive_axis == 1)
    {
        inner = wh;
        stride = wh;
        extent = bottom_top_blob.d;
    }
    else if (bottom_top_blob.dims == 4)
    {
        planes = bottom_top_blob.d;
        plane_stride = wh;
    }

    const bool packed_words = !pack4 && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    const int word_size = packed_words ? 2 : 1;
    // When reducing C, an odd spatial tail can share its word with padding.
    const bool padded_tail = packed_words && reduce_pack && bottom_top_blob.dims >= 3 && stride > inner && (inner & 1) != 0;
    if (packed_words && (((stride | plane_stride | bottom_top_blob.cstep) & 1) != 0 || ((inner & 1) != 0 && !padded_tail)))
        return false;

    const Pipeline* pipeline = pack4 ? pipeline_softmax_strided_pack4[SoftmaxStridedStats][reduce_pack] : pipeline_softmax_strided[SoftmaxStridedStats];
    const int threads = pipeline->local_size_x();
    // Leave space for rounded dispatch dimensions and the shader's loop steps.
    if ((bottom_top_blob.total() - 1) / word_size + 1 > (size_t)(INT_MAX - threads))
        return false;

    // Divide lanes between adjacent spatial positions and the reduction axis.
    const int columns = (int)((inner - 1) / word_size + 1);
    const int subgroup = std::max(1u, vkdev->info.min_subgroup_size());
    const int axis_waves = std::min(subgroup, (extent - 1) / subgroup + 1);
    const int target_groups = std::min(subgroup, axis_waves * axis_waves);
    const size_t slices = (size_t)columns * planes * channels;
    const size_t target_width = (slices - 1) / target_groups + 1;
    int tile_shift = 0;
    while ((1 << tile_shift) < threads
            && ((size_t)(1 << tile_shift) < target_width || (threads >> tile_shift) > extent))
        tile_shift++;
    const int tile_width = 1 << tile_shift;
    const int x_workgroups = (columns - 1) / tile_width + 1;
    if (x_workgroups > INT_MAX / threads)
        return false;

    const Pipeline* pipeline_apply = pack4 ? pipeline_softmax_strided_pack4[SoftmaxStridedApply][reduce_pack] : pipeline_softmax_strided[SoftmaxStridedApply];
    const int coefficients_pack = pack4 ? 4 : word_size;
    const int axis_lanes = threads / tile_width;
    const int axis_tile = pipeline_apply ? axis_lanes * std::max(1, subgroup / coefficients_pack) : extent;
    const int axis_tiles = (extent - 1) / axis_tile + 1;

    std::vector<VkMat> bindings(3);
    bindings[0] = bottom_top_blob;
    if (pipeline_apply)
    {
        if (slices > (size_t)(INT_MAX / 2 / axis_tiles))
            return false;

        // Reserve both workspaces before recording commands so the fallback is
        // safe when the temporary storage cannot be allocated.
        bindings[1].create(2 * (int)slices, 4u * coefficients_pack, coefficients_pack, opt.workspace_vkallocator);
        if (bindings[1].empty())
            return false;
        if (axis_tiles > 1)
        {
            bindings[2].create(2 * (int)slices * axis_tiles, 4u * coefficients_pack, coefficients_pack, opt.workspace_vkallocator);
            if (bindings[2].empty())
                return false;
        }
    }

    std::vector<vk_constant_type> constants(11);
    constants[0].i = columns;
    constants[1].i = extent;
    constants[2].i = (int)(stride / word_size);
    constants[3].i = (int)(plane_stride / word_size);
    constants[4].i = (int)(bottom_top_blob.cstep / word_size);
    constants[5].i = tile_shift;
    constants[6].i = planes;
    constants[7].i = channels;
    constants[8].i = axis_tile;
    constants[9].i = axis_tiles;
    constants[10].i = padded_tail ? 1 : 0;

    VkMat dispatcher;
    dispatcher.w = x_workgroups * threads;
    dispatcher.h = planes;
    dispatcher.c = channels * axis_tiles;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    if (!pipeline_apply)
        return true;

    if (axis_tiles > 1)
    {
        const Pipeline* pipeline_merge = pack4 ? pipeline_softmax_strided_pack4[SoftmaxStridedMerge][reduce_pack] : pipeline_softmax_strided[SoftmaxStridedMerge];
        dispatcher.w = (int)slices;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_merge, bindings, constants, dispatcher);
    }

    dispatcher.w = columns;
    dispatcher.h = extent;
    dispatcher.c = planes * channels;
    cmd.record_pipeline(pipeline_apply, bindings, constants, dispatcher);
    return true;
}

int Softmax_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    int dims = bottom_top_blob.dims;
    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    size_t elemsize = bottom_top_blob.elemsize;
    int elempack = bottom_top_blob.elempack;
    int positive_axis = axis < 0 ? dims + axis : axis;

    const Pipeline* pipeline_softmax_fused = elempack == 4 ? pipeline_softmax_pack4 : pipeline_softmax;
    if (pipeline_softmax_fused && positive_axis == dims - 1)
    {
        std::vector<VkMat> bindings(1);
        bindings[0] = bottom_top_blob;

        std::vector<vk_constant_type> constants(elempack == 4 ? 3 : 2);
        constants[0].i = w;
        constants[1].i = (int)bottom_top_blob.cstep;
        if (elempack == 4)
            constants[2].i = dims;

        VkMat dispatcher;
        dispatcher.w = pipeline_softmax_fused->local_size_x();
        dispatcher.h = h * d;
        dispatcher.c = channels;

        cmd.record_pipeline(pipeline_softmax_fused, bindings, constants, dispatcher);
        return 0;
    }

    if (positive_axis >= 0 && positive_axis < dims - 1 && forward_inplace_strided(bottom_top_blob, positive_axis, cmd, opt))
        return 0;

    if (!pipeline_softmax_reduce_max)
        return -1;

    VkMat max_workspace;
    VkMat sum_workspace;

    if (dims == 1) // positive_axis == 0
    {
        max_workspace.create(1, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(1, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 2 && positive_axis == 0)
    {
        max_workspace.create(w, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(w, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 2 && positive_axis == 1)
    {
        max_workspace.create(h, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(h, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 3 && positive_axis == 0)
    {
        max_workspace.create(w, h, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(w, h, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 3 && positive_axis == 1)
    {
        max_workspace.create(w, channels, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(w, channels, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 3 && positive_axis == 2)
    {
        max_workspace.create(h, channels, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(h, channels, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 4 && positive_axis == 0)
    {
        max_workspace.create(w, h, d, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(w, h, d, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 4 && positive_axis == 1)
    {
        max_workspace.create(w, h, channels, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(w, h, channels, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 4 && positive_axis == 2)
    {
        max_workspace.create(w, d, channels, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(w, d, channels, elemsize, elempack, opt.workspace_vkallocator);
    }
    else if (dims == 4 && positive_axis == 3)
    {
        max_workspace.create(h, d, channels, elemsize, elempack, opt.workspace_vkallocator);
        sum_workspace.create(h, d, channels, elemsize, elempack, opt.workspace_vkallocator);
    }

    // reduce max
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = max_workspace;

        std::vector<vk_constant_type> constants(12);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = bottom_top_blob.w;
        constants[2].i = bottom_top_blob.h;
        constants[3].i = bottom_top_blob.d;
        constants[4].i = bottom_top_blob.c;
        constants[5].i = bottom_top_blob.cstep;
        constants[6].i = max_workspace.dims;
        constants[7].i = max_workspace.w;
        constants[8].i = max_workspace.h;
        constants[9].i = max_workspace.d;
        constants[10].i = max_workspace.c;
        constants[11].i = max_workspace.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_softmax_reduce_max_pack4 : pipeline_softmax_reduce_max;

        cmd.record_pipeline(pipeline, bindings, constants, max_workspace);
    }

    // exp( v - max )
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = max_workspace;

        std::vector<vk_constant_type> constants(12);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = bottom_top_blob.w;
        constants[2].i = bottom_top_blob.h;
        constants[3].i = bottom_top_blob.d;
        constants[4].i = bottom_top_blob.c;
        constants[5].i = bottom_top_blob.cstep;
        constants[6].i = max_workspace.dims;
        constants[7].i = max_workspace.w;
        constants[8].i = max_workspace.h;
        constants[9].i = max_workspace.d;
        constants[10].i = max_workspace.c;
        constants[11].i = max_workspace.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_softmax_exp_sub_max_pack4 : pipeline_softmax_exp_sub_max;

        cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);
    }

    // reduce sum
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = sum_workspace;

        std::vector<vk_constant_type> constants(12);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = bottom_top_blob.w;
        constants[2].i = bottom_top_blob.h;
        constants[3].i = bottom_top_blob.d;
        constants[4].i = bottom_top_blob.c;
        constants[5].i = bottom_top_blob.cstep;
        constants[6].i = sum_workspace.dims;
        constants[7].i = sum_workspace.w;
        constants[8].i = sum_workspace.h;
        constants[9].i = sum_workspace.d;
        constants[10].i = sum_workspace.c;
        constants[11].i = sum_workspace.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_softmax_reduce_sum_pack4 : pipeline_softmax_reduce_sum;

        cmd.record_pipeline(pipeline, bindings, constants, sum_workspace);
    }

    // div sum
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_top_blob;
        bindings[1] = sum_workspace;

        std::vector<vk_constant_type> constants(12);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = bottom_top_blob.w;
        constants[2].i = bottom_top_blob.h;
        constants[3].i = bottom_top_blob.d;
        constants[4].i = bottom_top_blob.c;
        constants[5].i = bottom_top_blob.cstep;
        constants[6].i = sum_workspace.dims;
        constants[7].i = sum_workspace.w;
        constants[8].i = sum_workspace.h;
        constants[9].i = sum_workspace.d;
        constants[10].i = sum_workspace.c;
        constants[11].i = sum_workspace.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_softmax_div_sum_pack4 : pipeline_softmax_div_sum;

        cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);
    }

    return 0;
}

} // namespace ncnn
