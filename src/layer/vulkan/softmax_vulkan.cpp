// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

enum SoftmaxStridedStage
{
    SoftmaxStridedStats = 0,
    SoftmaxStridedApply = 1,
    SoftmaxStridedMerge = 2,
    SoftmaxStridedOnline = 3
};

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
        const int local_size_x = std::max(64u, vkdev->info.subgroup_size());
        pipeline_softmax = new Pipeline(vkdev);
        pipeline_softmax_pack4 = new Pipeline(vkdev);

        std::vector<vk_specialization_type> specializations(1);
        pipeline_softmax->set_local_size_xyz(local_size_x, 1, 1);
        specializations[0].i = pipeline_softmax->local_size_x();
        int ret = pipeline_softmax->create(LayerShaderType::softmax, opt, specializations);
        if (ret != 0)
            return ret;

        // Four independent reductions benefit from subgroup arithmetic when
        // they fit in one subgroup or the device favors shared-memory fan-in.
        Option opt_pack4 = opt;
        opt_pack4.use_subgroup_ops = opt.use_subgroup_ops
                                     && (vkdev->info.prefer_shader_local_memory() || vkdev->info.min_subgroup_size() >= (uint32_t)local_size_x);
        pipeline_softmax_pack4->set_local_size_xyz(local_size_x, 1, 1);
        specializations[0].i = pipeline_softmax_pack4->local_size_x();
        ret = pipeline_softmax_pack4->create(LayerShaderType::softmax_pack4, opt_pack4, specializations);
        if (ret != 0 || axis == -1)
            return ret;
    }

    // Integrated GPUs can keep the statistics in one dispatch and avoid
    // reading and writing a separate workspace.
    const bool split_strided = vkdev->info.prefer_shader_local_memory();
    const int strided_pipeline_count = split_strided ? 3 : 1;
    for (int stage = 0; stage < strided_pipeline_count; stage++)
    {
        Pipeline*& pipeline = pipeline_softmax_strided[stage];
        pipeline = new Pipeline(vkdev);
        pipeline->set_local_size_xyz(64, 1, 1);
        std::vector<vk_specialization_type> spec(2);
        spec[0].i = pipeline->local_size_x();
        spec[1].i = split_strided ? stage : SoftmaxStridedOnline;
        int ret = pipeline->create(LayerShaderType::softmax_strided, opt, spec);
        if (ret != 0)
            return ret;

        for (int reduce_pack = 0; reduce_pack < 2; reduce_pack++)
        {
            Pipeline*& pack_pipeline = pipeline_softmax_strided_pack4[stage][reduce_pack];
            pack_pipeline = new Pipeline(vkdev);
            pack_pipeline->set_local_size_xyz(64, 1, 1);
            std::vector<vk_specialization_type> pack_spec(3);
            pack_spec[0].i = reduce_pack;
            pack_spec[1].i = pack_pipeline->local_size_x();
            pack_spec[2].i = spec[1].i;
            ret = pack_pipeline->create(LayerShaderType::softmax_strided_pack4, opt, pack_spec);
            if (ret != 0)
                return ret;
        }
    }

    // The generic shaders take the extents and strides from each dispatch.
    std::vector<vk_specialization_type> specializations(13);
    specializations[0].i = axis;
    Pipeline** pipelines[] = {&pipeline_softmax_reduce_max, &pipeline_softmax_reduce_sum,
                              &pipeline_softmax_exp_sub_max, &pipeline_softmax_div_sum,
                              &pipeline_softmax_reduce_max_pack4, &pipeline_softmax_reduce_sum_pack4,
                              &pipeline_softmax_exp_sub_max_pack4, &pipeline_softmax_div_sum_pack4
                             };
    const int shader_types[] = {LayerShaderType::softmax_reduce_max, LayerShaderType::softmax_reduce_sum,
                                LayerShaderType::softmax_exp_sub_max, LayerShaderType::softmax_div_sum,
                                LayerShaderType::softmax_reduce_max_pack4, LayerShaderType::softmax_reduce_sum_pack4,
                                LayerShaderType::softmax_exp_sub_max_pack4, LayerShaderType::softmax_div_sum_pack4
                               };
    for (size_t i = 0; i < sizeof(pipelines) / sizeof(pipelines[0]); i++)
    {
        Pipeline* pipeline = new Pipeline(vkdev);
        *pipelines[i] = pipeline;
        pipeline->set_optimal_local_size_xyz(Mat());
        const int ret = pipeline->create(shader_types[i], opt, specializations);
        if (ret != 0)
            return ret;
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

bool Softmax_vulkan::forward_inplace_strided(VkMat& blob, int positive_axis, VkCompute& cmd, const Option& opt) const
{
    if (!pipeline_softmax_strided[SoftmaxStridedStats] || blob.empty() || (blob.elempack != 1 && blob.elempack != 4))
        return false;

    const bool reduce_pack = positive_axis == 0;
    const bool pack4 = blob.elempack == 4;
    const size_t wh = (size_t)blob.w * blob.h;
    size_t inner = blob.w;
    size_t stride = blob.w;
    size_t plane_stride = 0;
    int planes = 1;
    int channels = blob.c;
    int extent = blob.h;
    if (reduce_pack && blob.dims >= 3)
    {
        // C separates spatial planes by the padded channel stride.
        inner = wh * blob.d;
        stride = blob.cstep;
        extent = blob.c;
        channels = 1;
    }
    else if (blob.dims == 4 && positive_axis == 1)
    {
        inner = wh;
        stride = wh;
        extent = blob.d;
    }
    else if (blob.dims == 4)
    {
        planes = blob.d;
        plane_stride = wh;
    }

    const bool paired_words = !pack4 && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.query16BitStorageFeatures().storageBuffer16BitAccess
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    const int word_size = paired_words ? 2 : 1;
    // When reducing C, an odd spatial tail can share its word with padding.
    const bool padded_tail = paired_words && reduce_pack && blob.dims >= 3 && stride > inner && (inner & 1) != 0;
    if (paired_words && (((stride | plane_stride | blob.cstep) & 1) != 0 || ((inner & 1) != 0 && !padded_tail)))
        return false;

    const Pipeline* pipeline = pack4 ? pipeline_softmax_strided_pack4[SoftmaxStridedStats][reduce_pack] : pipeline_softmax_strided[SoftmaxStridedStats];
    const int threads = pipeline->local_size_x();
    // Leave space for rounded dispatch dimensions and the shader's loop steps.
    if ((blob.total() - 1) / word_size + 1 > (size_t)(INT_MAX - threads))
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

    const Pipeline* apply = pack4 ? pipeline_softmax_strided_pack4[SoftmaxStridedApply][reduce_pack] : pipeline_softmax_strided[SoftmaxStridedApply];
    const int coefficients_pack = pack4 ? 4 : word_size;
    const int axis_lanes = threads / tile_width;
    const int axis_tile = apply ? axis_lanes * std::max(1, subgroup / coefficients_pack) : extent;
    const int axis_tiles = (extent - 1) / axis_tile + 1;

    std::vector<VkMat> bindings(3);
    bindings[0] = blob;
    if (apply)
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
    constants[4].i = (int)(blob.cstep / word_size);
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
    if (!apply)
        return true;

    if (axis_tiles > 1)
    {
        const Pipeline* merge = pack4 ? pipeline_softmax_strided_pack4[SoftmaxStridedMerge][reduce_pack] : pipeline_softmax_strided[SoftmaxStridedMerge];
        dispatcher.w = (int)slices;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(merge, bindings, constants, dispatcher);
    }

    dispatcher.w = columns;
    dispatcher.h = extent;
    dispatcher.c = planes * channels;
    cmd.record_pipeline(apply, bindings, constants, dispatcher);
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
        constants[1].i = bottom_top_blob.cstep;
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
