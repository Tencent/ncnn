// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

enum SoftmaxStridedStage
{
    SoftmaxStridedStats = 0, // also holds SoftmaxStridedOnline when !split_strided
    SoftmaxStridedApply = 1,
    SoftmaxStridedMerge = 2,
    SoftmaxStridedOnline = 3
};

enum SoftmaxTiledStage
{
    SoftmaxTiledTile = 0,
    SoftmaxTiledMerge = 1,
    SoftmaxTiledApply = 2
};

static bool set_linear_dispatch(VkMat& dispatcher, size_t groups, int threads, const GpuInfo& info)
{
    const size_t x = std::min(groups, (size_t)std::min(info.max_workgroup_count_x(), (uint32_t)(INT_MAX / threads)));
    const size_t y = (groups - 1) / x + 1;
    if (y > info.max_workgroup_count_y())
        return false;

    dispatcher.w = (int)x * threads;
    dispatcher.h = (int)y;
    dispatcher.c = 1;
    return true;
}

static Mat softmax_local_shape(int dims, const int* extents)
{
    if (dims == 1)
        return Mat(std::min(64, extents[0]), 1, 1, (void*)0);
    if (dims == 2)
        return Mat(std::min(8, extents[0]), std::min(8, extents[1]), 1, (void*)0);
    if (dims == 3 || dims == 4)
        return Mat(std::min(4, extents[0]), std::min(4, std::min(4, extents[1]) * (dims == 4 ? std::min(4, extents[2]) : 1)), std::min(4, extents[dims - 1]), (void*)0);
    return Mat();
}

Softmax_vulkan::Softmax_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_softmax = 0;
    pipeline_softmax_pack4 = 0;
    pipeline_softmax_short = 0;
    pipeline_softmax_short_pack4 = 0;
    for (int i = 0; i < 3; i++)
    {
        pipeline_softmax_tiled[i] = 0;
        pipeline_softmax_strided[i] = 0;
        pipeline_softmax_strided_pack4[i][0] = 0;
        pipeline_softmax_strided_pack4[i][1] = 0;
        pipeline_softmax_strided_pack4[i][2] = 0;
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
    // a positive axis can be innermost for one rank and strided for another
    if (axis >= -1)
    {
        const uint32_t max_threads = std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations());
        const int local_size_x = (int)std::min(std::max(64u, vkdev->info.subgroup_size()), max_threads);

        for (int short_rows = 0; short_rows < 2; short_rows++)
        {
            Pipeline*& pack1 = short_rows ? pipeline_softmax_short : pipeline_softmax;
            Pipeline*& pack4 = short_rows ? pipeline_softmax_short_pack4 : pipeline_softmax_pack4;
            pack1 = new Pipeline(vkdev);
            pack4 = new Pipeline(vkdev);
            pack1->set_local_size_xyz(local_size_x, 1, 1);
            pack4->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(2);
            specializations[0].i = pack1->local_size_x();
            specializations[1].i = short_rows;
            int ret = pack1->create(LayerShaderType::softmax, opt, specializations);
            if (ret != 0)
                return ret;

            // four independent reductions benefit from subgroup arithmetic when
            // they fit in one subgroup or the device favors shared-memory fan-in
            Option opt_pack4 = opt;
            opt_pack4.use_subgroup_ops = opt.use_subgroup_ops && !short_rows
                                         && (vkdev->info.prefer_shader_local_memory() || vkdev->info.min_subgroup_size() >= (uint32_t)local_size_x);
            ret = pack4->create(LayerShaderType::softmax_pack4, opt_pack4, specializations);
            if (ret != 0)
                return ret;
        }
    }

    const bool use_fp16_tiled = !opt.use_bf16_storage && !opt.use_bf16_packed
                                && (opt.use_fp16_storage ? axis >= -1 : opt.use_fp16_packed);
    if (use_fp16_tiled)
    {
        for (int stage = 0; stage < 3; stage++)
        {
            Pipeline* pipeline = new Pipeline(vkdev);
            pipeline->set_local_size_xyz(64, 1, 1);

            std::vector<vk_specialization_type> specializations(2);
            specializations[0].i = pipeline->local_size_x();
            specializations[1].i = stage;
            pipeline_softmax_tiled[stage] = pipeline;
            int ret = pipeline->create(LayerShaderType::softmax_tiled, opt, specializations);
            if (ret != 0)
                return ret;
        }
    }

    if (axis == -1)
        return 0;

    // integrated GPUs can keep the statistics in one dispatch and avoid
    // reading and writing a separate workspace
    const bool packed_words = !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    const int strided_shader_type = packed_words ? LayerShaderType::softmax_strided_vec2 : LayerShaderType::softmax_strided;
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

            int ret = pipeline->create(strided_shader_type, opt, specializations);
            pipeline_softmax_strided[stage] = pipeline;
            if (ret != 0)
                return ret;
        }

        for (int layout = 0; layout < 3; layout++)
        {
            Pipeline* pipeline = new Pipeline(vkdev);
            pipeline->set_local_size_xyz(64, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].i = layout;
            specializations[1].i = pipeline->local_size_x();
            specializations[2].i = shader_stage;

            int ret = pipeline->create(LayerShaderType::softmax_strided_pack4, opt, specializations);
            pipeline_softmax_strided_pack4[stage][layout] = pipeline;
            if (ret != 0)
                return ret;
        }
    }

    // shape hints tune the generic pipelines while dispatch constants carry runtime extents
    const Mat shape = top_shapes.empty() ? Mat() : top_shapes[0];
    const int extents[4] = {shape.w, shape.h, shape.dims == 4 ? shape.d : shape.c, shape.c};
    const int shape_axis = axis < 0 ? shape.dims + axis : axis;
    int reduced_extents[4] = {1, 1, 1, 1};
    int reduced_dims = 0;
    if (shape_axis >= 0 && shape_axis < shape.dims)
    {
        for (int i = 0; i < shape.dims; i++)
            if (i != shape.dims - 1 - shape_axis)
                reduced_extents[reduced_dims++] = extents[i];
        reduced_dims = std::max(reduced_dims, 1);
    }
    const Mat reduce_local = softmax_local_shape(reduced_dims, reduced_extents);
    const Mat apply_local = softmax_local_shape(shape.dims, extents);
    {
        std::vector<vk_specialization_type> specializations(13);
        specializations[0].i = axis;

        // pack1
        {
            pipeline_softmax_reduce_max = new Pipeline(vkdev);
            pipeline_softmax_reduce_max->set_optimal_local_size_xyz(reduce_local);
            int ret = pipeline_softmax_reduce_max->create(LayerShaderType::softmax_reduce_max, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_exp_sub_max = new Pipeline(vkdev);
            pipeline_softmax_exp_sub_max->set_optimal_local_size_xyz(apply_local);
            ret = pipeline_softmax_exp_sub_max->create(LayerShaderType::softmax_exp_sub_max, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_reduce_sum = new Pipeline(vkdev);
            pipeline_softmax_reduce_sum->set_optimal_local_size_xyz(reduce_local);
            ret = pipeline_softmax_reduce_sum->create(LayerShaderType::softmax_reduce_sum, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_div_sum = new Pipeline(vkdev);
            pipeline_softmax_div_sum->set_optimal_local_size_xyz(apply_local);
            ret = pipeline_softmax_div_sum->create(LayerShaderType::softmax_div_sum, opt, specializations);
            if (ret != 0)
                return ret;
        }

        // pack4
        {
            pipeline_softmax_reduce_max_pack4 = new Pipeline(vkdev);
            pipeline_softmax_reduce_max_pack4->set_optimal_local_size_xyz(reduce_local);
            int ret = pipeline_softmax_reduce_max_pack4->create(LayerShaderType::softmax_reduce_max_pack4, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_exp_sub_max_pack4 = new Pipeline(vkdev);
            pipeline_softmax_exp_sub_max_pack4->set_optimal_local_size_xyz(apply_local);
            ret = pipeline_softmax_exp_sub_max_pack4->create(LayerShaderType::softmax_exp_sub_max_pack4, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_reduce_sum_pack4 = new Pipeline(vkdev);
            pipeline_softmax_reduce_sum_pack4->set_optimal_local_size_xyz(reduce_local);
            ret = pipeline_softmax_reduce_sum_pack4->create(LayerShaderType::softmax_reduce_sum_pack4, opt, specializations);
            if (ret != 0)
                return ret;

            pipeline_softmax_div_sum_pack4 = new Pipeline(vkdev);
            pipeline_softmax_div_sum_pack4->set_optimal_local_size_xyz(apply_local);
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

    delete pipeline_softmax_short;
    pipeline_softmax_short = 0;
    delete pipeline_softmax_short_pack4;
    pipeline_softmax_short_pack4 = 0;

    for (int i = 0; i < 3; i++)
    {
        delete pipeline_softmax_tiled[i];
        pipeline_softmax_tiled[i] = 0;
        delete pipeline_softmax_strided[i];
        pipeline_softmax_strided[i] = 0;
        delete pipeline_softmax_strided_pack4[i][0];
        pipeline_softmax_strided_pack4[i][0] = 0;
        delete pipeline_softmax_strided_pack4[i][1];
        pipeline_softmax_strided_pack4[i][1] = 0;
        delete pipeline_softmax_strided_pack4[i][2];
        pipeline_softmax_strided_pack4[i][2] = 0;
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

bool Softmax_vulkan::forward_inplace_tiled(VkMat& bottom_top_blob, int positive_axis, VkCompute& cmd, const Option& opt) const
{
    if (!pipeline_softmax_tiled[SoftmaxTiledTile] || bottom_top_blob.elempack != 1 || bottom_top_blob.empty() || bottom_top_blob.cstep % 4 != 0)
        return false;

    const int threads = pipeline_softmax_tiled[SoftmaxTiledTile]->local_size_x();
    const size_t total = bottom_top_blob.total();
    if (total > (size_t)(INT_MAX - threads * 16))
        return false;

    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int dims = bottom_top_blob.dims;
    const int channels = bottom_top_blob.c;
    const int plane = w * h * d;
    const int axis_from_inner = dims - 1 - positive_axis;
    const int strides[3] = {1, w, w * h};
    const int extents[3] = {w, h, d};
    if (axis_from_inner < 0 || axis_from_inner > 2 || (positive_axis == 0 && dims >= 3))
        return false;

    const int stride = strides[axis_from_inner];
    const int extent = extents[axis_from_inner];
    if (axis_from_inner != 0 && (!opt.use_fp16_packed || opt.use_fp16_storage || stride % 2 == 0))
        return false;

    const bool vector_rows = stride == 1 && (extent % 4 == 0 || plane == extent);

    // a short strided slice does not fill a statistics workgroup
    if (axis_from_inner != 0 && extent < threads)
        return false;

    const int slices = plane / extent * channels;
    const int tile_size = threads * 8;
    const int tiles = (extent - 1) / tile_size + 1;

    // split wide rows when the tiles can fill a wave of vector workgroups
    // a row must own its last vector, including any channel padding
    if (axis_from_inner == 0 && (!vector_rows || tiles <= std::max(slices, threads / 4)))
        return false;
    if ((size_t)slices * tiles > (size_t)INT_MAX || tiles > INT_MAX / threads)
        return false;

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_top_blob;
    bindings[1] = bottom_top_blob;
    if (tiles > 1)
    {
        bindings[2].create(slices * tiles, 8u, 1, opt.workspace_vkallocator);
        if (bindings[2].empty())
            return false;
    }
    bindings[3].create(slices, 8u, 1, opt.workspace_vkallocator);
    if (bindings[3].empty())
        return false;

    std::vector<vk_constant_type> constants(6);
    constants[0].i = plane;
    constants[1].i = (int)bottom_top_blob.cstep;
    constants[2].i = channels;
    constants[3].i = extent;
    constants[4].i = stride;
    constants[5].i = tiles;

    VkMat dispatcher;
    dispatcher.w = tiles * threads;
    dispatcher.h = slices;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_softmax_tiled[SoftmaxTiledTile], bindings, constants, dispatcher);
    if (tiles > 1)
    {
        dispatcher.w = pipeline_softmax_tiled[SoftmaxTiledMerge]->local_size_x();
        cmd.record_pipeline(pipeline_softmax_tiled[SoftmaxTiledMerge], bindings, constants, dispatcher);
    }

    if (vector_rows)
    {
        dispatcher.w = (extent - 1) / 4 + 1;
        dispatcher.h = slices;
    }
    else
    {
        dispatcher.w = ((channels - 1) * (int)bottom_top_blob.cstep + plane + 3) / 4;
        dispatcher.h = 1;
    }
    cmd.record_pipeline(pipeline_softmax_tiled[SoftmaxTiledApply], bindings, constants, dispatcher);
    return true;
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
        // the padded channel stride separates spatial planes along C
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

    // a spatial vector must fit inside a slice or its channel padding
    const bool channel_padding = reduce_pack && bottom_top_blob.dims >= 3 && stride > inner;
    const size_t strides = stride | plane_stride | bottom_top_blob.cstep;
    const bool vec4_columns = !pack4 && (strides & 3) == 0 && ((inner & 3) == 0 || channel_padding);
    const bool vector_storage = pack4 || vec4_columns;
    const bool padded_vector = vec4_columns && (inner & 3) != 0;
    const int vector_layout = padded_vector ? 2 : ((pack4 && reduce_pack) ? 1 : 0);
    const bool packed_words = !vector_storage && !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    const int positions_per_lane = vec4_columns ? 4 : (packed_words ? 2 : 1);
    const bool padded_pair = packed_words && channel_padding && (inner & 1) != 0;
    if (packed_words && ((strides & 1) != 0 || ((inner & 1) != 0 && !padded_pair)))
        return false;

    const Pipeline* pipeline = vector_storage ? pipeline_softmax_strided_pack4[SoftmaxStridedStats][vector_layout] : pipeline_softmax_strided[SoftmaxStridedStats];
    const int threads = pipeline->local_size_x();
    // leave space for rounded dispatch dimensions and the shader's loop steps
    if ((bottom_top_blob.total() - 1) / positions_per_lane + 1 > (size_t)(INT_MAX - threads))
        return false;

    // divide lanes between adjacent spatial positions and the reduction axis
    const int columns = (int)((inner - 1) / positions_per_lane + 1);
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
    const Pipeline* pipeline_apply = vector_storage ? pipeline_softmax_strided_pack4[SoftmaxStridedApply][vector_layout] : pipeline_softmax_strided[SoftmaxStridedApply];
    const int coefficients_pack = vector_storage ? 4 : positions_per_lane;
    const int axis_lanes = threads / tile_width;
    const int axis_tile = pipeline_apply ? axis_lanes * std::max(1, subgroup / coefficients_pack) : extent;
    const int axis_tiles = (extent - 1) / axis_tile + 1;

    const GpuInfo& info = vkdev->info;
    const bool linear_stats = columns % tile_width != 0 || (uint32_t)planes > info.max_workgroup_count_y()
                              || (size_t)channels * axis_tiles > info.max_workgroup_count_z()
                              || (uint32_t)(columns / tile_width) > info.max_workgroup_count_x()
                              || columns / tile_width > INT_MAX / threads;
    VkMat stats_dispatcher;
    if (linear_stats)
    {
        if ((uint32_t)axis_tiles > info.max_workgroup_count_z()
                || !set_linear_dispatch(stats_dispatcher, (slices - 1) / tile_width + 1, threads, info))
            return false;
        stats_dispatcher.c = axis_tiles;
    }
    else
    {
        stats_dispatcher.w = columns / tile_width * threads;
        stats_dispatcher.h = planes;
        stats_dispatcher.c = channels * axis_tiles;
    }

    const bool linear_apply = columns % threads != 0 || (uint32_t)extent > info.max_workgroup_count_y()
                              || (size_t)planes * channels > info.max_workgroup_count_z()
                              || (uint32_t)(columns / threads) > info.max_workgroup_count_x();
    VkMat apply_dispatcher;
    VkMat merge_dispatcher;
    if (pipeline_apply)
    {
        if (linear_apply)
        {
            if (slices > (size_t)INT_MAX / extent
                    || !set_linear_dispatch(apply_dispatcher, (slices * extent - 1) / threads + 1, threads, info))
                return false;
        }
        else
        {
            apply_dispatcher.w = columns;
            apply_dispatcher.h = extent;
            apply_dispatcher.c = planes * channels;
        }
        if (axis_tiles > 1 && !set_linear_dispatch(merge_dispatcher, (slices - 1) / threads + 1, threads, info))
            return false;
    }

    std::vector<VkMat> bindings(3);
    bindings[0] = bottom_top_blob;
    if (pipeline_apply)
    {
        if (slices > (size_t)(INT_MAX / 2 / axis_tiles))
            return false;

        // reserve both workspaces before recording commands so the fallback is
        // safe when the temporary storage cannot be allocated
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

    std::vector<vk_constant_type> constants(13);
    constants[0].i = columns;
    constants[1].i = extent;
    constants[2].i = (int)(stride / positions_per_lane);
    constants[3].i = (int)(plane_stride / positions_per_lane);
    constants[4].i = (int)(bottom_top_blob.cstep / positions_per_lane);
    constants[5].i = tile_shift;
    constants[6].i = planes;
    constants[7].i = channels;
    constants[8].i = axis_tile;
    constants[9].i = axis_tiles;
    constants[10].i = padded_vector ? (int)(inner & 3) : (padded_pair ? 1 : 0);
    constants[11].i = linear_stats ? 1 : 0;
    constants[12].i = linear_apply ? 1 : 0;

    cmd.record_pipeline(pipeline, bindings, constants, stats_dispatcher);
    if (!pipeline_apply)
        return true;

    if (axis_tiles > 1)
    {
        const Pipeline* pipeline_merge = vector_storage ? pipeline_softmax_strided_pack4[SoftmaxStridedMerge][vector_layout] : pipeline_softmax_strided[SoftmaxStridedMerge];
        cmd.record_pipeline(pipeline_merge, bindings, constants, merge_dispatcher);
    }

    cmd.record_pipeline(pipeline_apply, bindings, constants, apply_dispatcher);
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

    if (positive_axis == dims - 1 && forward_inplace_tiled(bottom_top_blob, positive_axis, cmd, opt))
        return 0;

    const Pipeline* pipeline_softmax_fused = elempack == 4 ? pipeline_softmax_pack4 : pipeline_softmax;
    if (pipeline_softmax_fused && positive_axis == dims - 1)
    {
        std::vector<VkMat> bindings(1);
        bindings[0] = bottom_top_blob;

        const int threads = pipeline_softmax_fused->local_size_x();
        const bool packed_words = elempack == 1 && !opt.use_bf16_storage
                                  && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                      : opt.use_fp16_packed && !opt.use_fp16_storage);
        const int row_words = packed_words ? (w - 1) / 2 + 1 : w;
        int row_lanes = 1;
        while (row_lanes < row_words && row_lanes < threads)
            row_lanes *= 2;

        const size_t rows = (size_t)h * d * channels;
        VkMat dispatcher;
        if (row_lanes == threads || rows > (size_t)INT_MAX
                || !set_linear_dispatch(dispatcher, (rows - 1) / (threads / row_lanes) + 1, threads, vkdev->info))
        {
            row_lanes = threads;
            dispatcher.w = threads;
            dispatcher.h = h * d;
            dispatcher.c = channels;
        }

        std::vector<vk_constant_type> constants(elempack == 4 ? 6 : 5);
        constants[0].i = w;
        constants[1].i = (int)bottom_top_blob.cstep;
        constants[2].i = h * d;
        constants[3].i = channels;
        constants[4].i = row_lanes;
        if (elempack == 4)
            constants[5].i = dims;

        const Pipeline* pipeline = row_lanes == threads ? pipeline_softmax_fused
                                   : elempack == 4 ? pipeline_softmax_short_pack4 : pipeline_softmax_short;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        return 0;
    }

    if (positive_axis >= 0 && positive_axis < dims - 1)
    {
        if (forward_inplace_strided(bottom_top_blob, positive_axis, cmd, opt)
                || forward_inplace_tiled(bottom_top_blob, positive_axis, cmd, opt))
            return 0;
    }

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
