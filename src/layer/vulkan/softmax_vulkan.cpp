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
    SoftmaxTiledApply = 2,
    SoftmaxTiledBatch = 3
};

static void set_linear_dispatch(VkMat& dispatcher, size_t groups, int threads, const GpuInfo& info)
{
    const size_t x = std::min(groups, (size_t)std::min(info.max_workgroup_count_x(), (uint32_t)(INT_MAX / threads)));
    const size_t y = (groups - 1) / x + 1;

    dispatcher.w = (int)x * threads;
    dispatcher.h = (int)y;
    dispatcher.c = 1;
}

static bool softmax_packed_words(const Option& opt, const GpuInfo& info)
{
    return !opt.use_bf16_storage
           && (opt.use_bf16_packed ? !info.support_fp16_storage()
               : opt.use_fp16_packed && !opt.use_fp16_storage);
}

Softmax_vulkan::Softmax_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_softmax = 0;
    pipeline_softmax_pack4 = 0;
    pipeline_softmax_short = 0;
    pipeline_softmax_short_pack4 = 0;
    for (int i = 0; i < 4; i++)
        pipeline_softmax_tiled[i] = 0;
    for (int i = 0; i < 3; i++)
    {
        pipeline_softmax_strided[i] = 0;
        pipeline_softmax_strided_pack4[i][0] = 0;
        pipeline_softmax_strided_pack4[i][1] = 0;
        pipeline_softmax_strided_pack4[i][2] = 0;
    }
    use_softmax_tiled_opt = false;
}

int Softmax_vulkan::create_pipeline(const Option& opt)
{
    use_softmax_tiled_opt = resolve_vulkan_variant_mode(opt.use_vulkan_tiled_decode, "NCNN_VULKAN_ENABLE_SOFTMAX_TILED", "NCNN_VULKAN_DISABLE_SOFTMAX_TILED");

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

    const bool packed_words = softmax_packed_words(opt, vkdev->info);
    const bool packed_strides = packed_words && axis != -1;
    const bool fp16_rows = axis >= -1 && !opt.use_bf16_storage && !opt.use_bf16_packed
                           && (opt.use_fp16_storage || opt.use_fp16_packed);
    if ((use_softmax_tiled_opt && axis >= -1) || fp16_rows || packed_strides)
    {
        const int stages = packed_strides ? 4 : 3;
        for (int stage = 0; stage < stages; stage++)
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

    for (int i = 0; i < 4; i++)
    {
        delete pipeline_softmax_tiled[i];
        pipeline_softmax_tiled[i] = 0;
    }
    for (int i = 0; i < 3; i++)
    {
        delete pipeline_softmax_strided[i];
        pipeline_softmax_strided[i] = 0;
        delete pipeline_softmax_strided_pack4[i][0];
        pipeline_softmax_strided_pack4[i][0] = 0;
        delete pipeline_softmax_strided_pack4[i][1];
        pipeline_softmax_strided_pack4[i][1] = 0;
        delete pipeline_softmax_strided_pack4[i][2];
        pipeline_softmax_strided_pack4[i][2] = 0;
    }

    return 0;
}

int Softmax_vulkan::forward_inplace_tiled(VkMat& bottom_top_blob, int positive_axis, VkCompute& cmd, const Option& opt) const
{
    const int threads = pipeline_softmax_tiled[SoftmaxTiledTile]->local_size_x();
    const size_t total = bottom_top_blob.total();
    if (total > (size_t)(INT_MAX - threads * 16))
        return -1;

    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int dims = bottom_top_blob.dims;
    const int channels = bottom_top_blob.c;
    const int plane = w * h * d;
    const int axis_from_inner = dims - 1 - positive_axis;
    const int strides[3] = {1, w, w * h};
    const int extents[3] = {w, h, d};
    const int stride = strides[axis_from_inner];
    const int extent = extents[axis_from_inner];
    const bool vector_rows = stride == 1 && (extent % 4 == 0 || plane == extent);

    // use spare lanes to compute adjacent slices when a tile has room
    int tile_shift = 0;
    if (stride != 1)
    {
        const int axis_lanes = (extent - 1) / 8 + 1;
        while ((threads >> (tile_shift + 1)) >= axis_lanes)
            tile_shift++;
    }

    const int slices = plane / extent * channels;
    const int tile_size = (threads * 8) >> tile_shift;
    const int tiles = (extent - 1) / tile_size + 1;

    if ((size_t)slices * tiles > (size_t)INT_MAX || tiles > INT_MAX / threads)
        return -1;

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_top_blob;
    bindings[1] = bottom_top_blob;
    if (tiles > 1)
    {
        bindings[2].create(slices * tiles, 8u, 1, opt.workspace_vkallocator);
        if (bindings[2].empty())
            return -100;
    }
    bindings[3].create(slices, 8u, 1, opt.workspace_vkallocator);
    if (bindings[3].empty())
        return -100;

    std::vector<vk_constant_type> constants(7);
    constants[0].i = plane;
    constants[1].i = (int)bottom_top_blob.cstep;
    constants[2].i = channels;
    constants[3].i = extent;
    constants[4].i = stride;
    constants[5].i = tiles;
    constants[6].i = tile_shift;

    VkMat dispatcher;
    dispatcher.w = tiles * threads;
    dispatcher.h = ((slices - 1) >> tile_shift) + 1;
    dispatcher.c = 1;
    const Pipeline* stats = pipeline_softmax_tiled[tile_shift ? SoftmaxTiledBatch : SoftmaxTiledTile];
    cmd.record_pipeline(stats, bindings, constants, dispatcher);
    if (tiles > 1)
    {
        dispatcher.w = pipeline_softmax_tiled[SoftmaxTiledMerge]->local_size_x();
        dispatcher.h = slices;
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
    return 0;
}

int Softmax_vulkan::forward_inplace_strided(VkMat& bottom_top_blob, int positive_axis, VkCompute& cmd, const Option& opt) const
{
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
    const bool packed_words = !vector_storage && softmax_packed_words(opt, vkdev->info);
    const int positions_per_lane = vec4_columns ? 4 : (packed_words ? 2 : 1);
    const bool padded_pair = packed_words && channel_padding && (inner & 1) != 0;
    // the two values in a storage word can belong to different slices
    if (packed_words && ((strides & 1) != 0 || ((inner & 1) != 0 && !padded_pair)))
        return forward_inplace_tiled(bottom_top_blob, positive_axis, cmd, opt);

    const Pipeline* pipeline = vector_storage ? pipeline_softmax_strided_pack4[SoftmaxStridedStats][vector_layout] : pipeline_softmax_strided[SoftmaxStridedStats];
    const int threads = pipeline->local_size_x();
    // leave space for rounded dispatch dimensions and the shader's loop steps
    if ((bottom_top_blob.total() - 1) / positions_per_lane + 1 > (size_t)(INT_MAX - threads))
        return -1;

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
        set_linear_dispatch(stats_dispatcher, (slices - 1) / tile_width + 1, threads, info);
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
            if (slices > (size_t)INT_MAX / extent)
                return -1;
            set_linear_dispatch(apply_dispatcher, (slices * extent - 1) / threads + 1, threads, info);
        }
        else
        {
            apply_dispatcher.w = columns;
            apply_dispatcher.h = extent;
            apply_dispatcher.c = planes * channels;
        }
        if (axis_tiles > 1)
            set_linear_dispatch(merge_dispatcher, (slices - 1) / threads + 1, threads, info);
    }

    std::vector<VkMat> bindings(3);
    bindings[0] = bottom_top_blob;
    if (pipeline_apply)
    {
        if (slices > (size_t)(INT_MAX / 2 / axis_tiles))
            return -1;

        bindings[1].create(2 * (int)slices, 4u * coefficients_pack, coefficients_pack, opt.workspace_vkallocator);
        if (bindings[1].empty())
            return -100;
        if (axis_tiles > 1)
        {
            bindings[2].create(2 * (int)slices * axis_tiles, 4u * coefficients_pack, coefficients_pack, opt.workspace_vkallocator);
            if (bindings[2].empty())
                return -100;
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
        return 0;

    if (axis_tiles > 1)
    {
        const Pipeline* pipeline_merge = vector_storage ? pipeline_softmax_strided_pack4[SoftmaxStridedMerge][vector_layout] : pipeline_softmax_strided[SoftmaxStridedMerge];
        cmd.record_pipeline(pipeline_merge, bindings, constants, merge_dispatcher);
    }

    cmd.record_pipeline(pipeline_apply, bindings, constants, apply_dispatcher);
    return 0;
}

int Softmax_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    const int dims = bottom_top_blob.dims;
    const int positive_axis = axis < 0 ? dims + axis : axis;
    const int elempack = bottom_top_blob.elempack;
    if (positive_axis < 0 || positive_axis >= dims || bottom_top_blob.empty() || (elempack != 1 && elempack != 4))
        return -1;

    if (positive_axis != dims - 1)
        return forward_inplace_strided(bottom_top_blob, positive_axis, cmd, opt);

    const int w = bottom_top_blob.w;
    const int hd = bottom_top_blob.h * bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const size_t rows = (size_t)hd * channels;
    const Pipeline* tiled = pipeline_softmax_tiled[SoftmaxTiledTile];
    const bool flat_pack4_1d = use_softmax_tiled_opt && dims == 1 && elempack == 4 && w <= INT_MAX / 4;
    bool tiled_use = false;
    if (use_softmax_tiled_opt)
    {
        tiled_use = (elempack == 1 || flat_pack4_1d)
                    && (flat_pack4_1d || ((!opt.use_bf16_packed && !opt.use_bf16_storage) ? (w % 4 == 0 || hd == 1) : (w % 4 == 0)));
    }
    else
    {
        tiled_use = elempack == 1 && !opt.use_bf16_packed && !opt.use_bf16_storage && (w % 4 == 0 || hd == 1);
    }
    if (tiled && tiled_use)
    {
        const int tiled_w = flat_pack4_1d ? w * 4 : w;
        // split wide rows when the tiles can fill a wave of vector workgroups
        const int tile_threads = tiled->local_size_x();
        const int tiles = (tiled_w - 1) / (tile_threads * 8) + 1;
        if ((size_t)tiles > std::max(rows, (size_t)tile_threads / 4))
        {
            VkMat tiled_blob = bottom_top_blob;
            if (flat_pack4_1d)
            {
                tiled_blob.w = tiled_w;
                tiled_blob.cstep = tiled_w;
#if NCNN_BATCH
                tiled_blob.nstep = tiled_w;
#endif
                tiled_blob.elemsize /= 4;
                tiled_blob.elempack = 1;
            }
            if (forward_inplace_tiled(tiled_blob, positive_axis, cmd, opt) == 0)
                return 0;
        }
    }

    const Pipeline* fused = elempack == 4 ? pipeline_softmax_pack4 : pipeline_softmax;
    const int threads = fused->local_size_x();
    const bool packed_words = elempack == 1 && softmax_packed_words(opt, vkdev->info);
    const int row_words = packed_words ? (w - 1) / 2 + 1 : w;
    int row_lanes = 1;
    while (row_lanes < row_words && row_lanes < threads)
        row_lanes *= 2;

    VkMat dispatcher;
    if (row_lanes < threads && rows <= (size_t)INT_MAX)
    {
        set_linear_dispatch(dispatcher, (rows - 1) / (threads / row_lanes) + 1, threads, vkdev->info);
    }
    else
    {
        row_lanes = threads;
        dispatcher.w = threads;
        dispatcher.h = hd;
        dispatcher.c = channels;
    }

    std::vector<VkMat> bindings(1);
    bindings[0] = bottom_top_blob;

    std::vector<vk_constant_type> constants(elempack == 4 ? 6 : 5);
    constants[0].i = w;
    constants[1].i = (int)bottom_top_blob.cstep;
    constants[2].i = hd;
    constants[3].i = channels;
    constants[4].i = row_lanes;
    if (elempack == 4)
        constants[5].i = dims;

    const Pipeline* pipeline = row_lanes == threads ? fused
                               : elempack == 4 ? pipeline_softmax_short_pack4 : pipeline_softmax_short;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    return 0;
}

} // namespace ncnn
