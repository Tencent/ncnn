// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "reduction_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

enum ReductionContiguousStage
{
    ReductionStageContiguous = 0,
    ReductionStagePartial = 1,
    ReductionStageFinal = 2
};

enum ReductionChannelStage
{
    ReductionChannelStageDirect = 0,
    ReductionChannelStagePack2 = 1,
    ReductionChannelStageTiled = 2,
    ReductionChannelStageTiledPack2 = 3
};

static const int REDUCTION_TILE_SIZE = 4096; // must match TILE_SIZE in reduction_contiguous.comp

static int create_contiguous_pipeline(const VulkanDevice* vkdev, Pipeline*& pipeline, int local_size_x, int operation, int stage, const Option& opt)
{
    pipeline = new Pipeline(vkdev);
    pipeline->set_local_size_xyz(local_size_x, 1, 1);

    std::vector<vk_specialization_type> specializations(3);
    specializations[0].i = operation;
    specializations[1].i = pipeline->local_size_x();
    specializations[2].i = stage;

    return pipeline->create(LayerShaderType::reduction_contiguous, opt, specializations);
}

static int create_channel_pipeline(const VulkanDevice* vkdev, Pipeline*& pipeline, int local_size_x, int operation, int stage, int spatial_axis, const Option& opt)
{
    pipeline = new Pipeline(vkdev);
    pipeline->set_local_size_xyz(local_size_x, 1, 1);

    std::vector<vk_specialization_type> specializations(4);
    specializations[0].i = operation;
    specializations[1].i = pipeline->local_size_x();
    specializations[2].i = stage;
    specializations[3].i = spatial_axis;

    return pipeline->create(LayerShaderType::reduction_channel, opt, specializations);
}

Reduction_vulkan::Reduction_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;

    pipeline_reduction = 0;
    pipeline_reduction_partial = 0;
    pipeline_reduction_finish = 0;
    pipeline_reduction_contiguous = 0;
    for (int i = 0; i < 4; i++)
    {
        pipeline_reduction_channel[i] = 0;
        pipeline_reduction_spatial[i] = 0;
    }
}

int Reduction_vulkan::create_pipeline(const Option& opt)
{
    const bool use_reduction_smallrow = resolve_vulkan_variant_mode(opt.use_vulkan_tiled_decode, "NCNN_VULKAN_ENABLE_REDUCTION_SMALLROW", "NCNN_VULKAN_DISABLE_REDUCTION_SMALLROW");

    const uint32_t subgroup_size = vkdev->info.subgroup_size();
    const uint32_t required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    Option opt_contiguous = opt;
    // legacy adreno drivers can crash while compiling subgroup reduction
    if (vkdev->info.vendor_id() == 0x5143 && !vkdev->info.queryMaintenance4Features().maintenance4)
        opt_contiguous.use_subgroup_ops = false;
    const bool use_subgroup_ops = opt_contiguous.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                  && (vkdev->info.support_subgroup_ops() & required) == required;
    const uint32_t max_threads = std::min(std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations()),
                                          subgroup_size * vkdev->info.max_compute_workgroup_subgroups());
    const int large_size = max_threads >= 256 ? 256 : 128;
    const int small_size = use_subgroup_ops ? std::max(8u, subgroup_size) : std::max(32u, subgroup_size);

    // Always create the generic reduction pipeline so every path has a non-null fallback
    // regardless of how bottom_shapes hints compare to runtime shapes.
    {
        pipeline_reduction = new Pipeline(vkdev);
        pipeline_reduction->set_local_size_xyz(large_size, 1, 1);
        std::vector<vk_specialization_type> specializations(2);
        specializations[0].i = operation;
        specializations[1].i = pipeline_reduction->local_size_x();
        int ret = pipeline_reduction->create(LayerShaderType::reduction, opt_contiguous, specializations);
        if (ret != 0)
            return ret;
    }

    // Path hints only prune process-shared path families; forward falls back to generic
    // reduction whenever a pruned specialized pipeline is needed at runtime.
    bool hint_known = !bottom_shapes.empty() && bottom_shapes[0].dims != 0;
    bool hint_contiguous = false;
    bool hint_channel = false;
    bool hint_spatial_axis = false;
    if (hint_known)
    {
        const Mat& hs = bottom_shapes[0];
        Mat hint_logical;
        if (hs.dims == 1) hint_logical = Mat(hs.w * hs.elempack, (void*)0);
        if (hs.dims == 2) hint_logical = Mat(hs.w, hs.h * hs.elempack, (void*)0);
        if (hs.dims == 3) hint_logical = Mat(hs.w, hs.h, hs.c * hs.elempack, (void*)0);
        if (hs.dims == 4) hint_logical = Mat(hs.w, hs.h, hs.d, hs.c * hs.elempack, (void*)0);

        bool hrw, hrh, hrd, hrc;
        int hodims, how, hoh, hod, hoc;
        resolve_reduce_flags_and_output_shape(hint_logical, hrw, hrh, hrd, hrc, hodims, how, hoh, hod, hoc);
        hint_contiguous = hrw && (!hrd || hrh) && (!hrc || (hrh && (hint_logical.dims != 4 || hrd)));
        hint_channel = hrc && !hrw && !hrh && !hrd;
        const int hspatial_stride = hrh ? hint_logical.w : hint_logical.w * hint_logical.h;
        hint_spatial_axis = !hrw && !hrc && (hrh != hrd) && hspatial_stride > 1;
    }

    const bool create_contig_family = reduce_all || !hint_known || hint_contiguous || hint_channel || hint_spatial_axis;
    // Note: channel/spatial hints skip contiguous creation below, while contiguous hints
    // skip channel/spatial creation. Only create contiguous when hint_contiguous or unknown/reduce_all.
    const bool want_contig = reduce_all || !hint_known || hint_contiguous;
    const bool want_strided = !reduce_all && (!hint_known || hint_channel || hint_spatial_axis);
    (void)create_contig_family;

    if (want_contig)
    {
        int ret = create_contiguous_pipeline(vkdev, pipeline_reduction_contiguous, large_size, operation, ReductionStageContiguous, opt_contiguous);
        if (ret != 0)
            return ret;
        if (operation != ReductionOp_PROD)
        {
            ret = create_contiguous_pipeline(vkdev, pipeline_reduction_partial, large_size, operation, ReductionStagePartial, opt_contiguous);
            if (ret != 0)
                return ret;
            ret = create_contiguous_pipeline(vkdev, pipeline_reduction_finish, small_size, operation, ReductionStageFinal, opt_contiguous);
            if (ret != 0)
                return ret;
        }

        pipeline_reduction_smallrow.reset();
        if (use_reduction_smallrow && use_subgroup_ops && vkdev->info.max_workgroup_invocations() >= 256 && vkdev->info.max_workgroup_size_x() >= 256)
        {
            pipeline_reduction_smallrow.reset(new Pipeline(vkdev));
            pipeline_reduction_smallrow->set_local_size_xyz(256, 1, 1);
            std::vector<vk_specialization_type> sr_specs(1);
            sr_specs[0].i = operation;
            ret = pipeline_reduction_smallrow->create(LayerShaderType::reduction_smallrow, opt_contiguous, sr_specs);
            if (ret != 0)
                pipeline_reduction_smallrow.reset();
        }
    }

    if (want_strided)
    {
        const bool want_channel = !hint_known || hint_channel || !hint_spatial_axis;
        const bool want_spatial = !hint_known || hint_spatial_axis || !hint_channel;
        int ret = 0;

        if (want_channel)
        {
            ret = create_channel_pipeline(vkdev, pipeline_reduction_channel[ReductionChannelStageDirect], 64, operation, ReductionChannelStageDirect, 0, opt);
            if (ret != 0) return ret;
            ret = create_channel_pipeline(vkdev, pipeline_reduction_channel[ReductionChannelStageTiled], 64, operation, ReductionChannelStageTiled, 0, opt);
            if (ret != 0) return ret;
        }

        if (want_spatial)
        {
            ret = create_channel_pipeline(vkdev, pipeline_reduction_spatial[ReductionChannelStageDirect], 64, operation, ReductionChannelStageDirect, 1, opt);
            if (ret != 0) return ret;
            ret = create_channel_pipeline(vkdev, pipeline_reduction_spatial[ReductionChannelStageTiled], 64, operation, ReductionChannelStageTiled, 1, opt);
            if (ret != 0) return ret;
        }

        const bool packed_words = !opt.use_bf16_storage
                                  && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                      : opt.use_fp16_packed && !opt.use_fp16_storage);
        if (packed_words)
        {
            const bool wide_subgroups = vkdev->info.prefer_shader_local_memory() && subgroup_size >= 64;
            const int pair_size = wide_subgroups ? 32 : 64;
            if (want_channel)
            {
                ret = create_channel_pipeline(vkdev, pipeline_reduction_channel[ReductionChannelStagePack2], pair_size, operation, ReductionChannelStagePack2, 0, opt);
                if (ret != 0) return ret;
                ret = create_channel_pipeline(vkdev, pipeline_reduction_channel[ReductionChannelStageTiledPack2], pair_size, operation, ReductionChannelStageTiledPack2, 0, opt);
                if (ret != 0) return ret;
            }
            if (want_spatial)
            {
                ret = create_channel_pipeline(vkdev, pipeline_reduction_spatial[ReductionChannelStagePack2], pair_size, operation, ReductionChannelStagePack2, 1, opt);
                if (ret != 0) return ret;
                ret = create_channel_pipeline(vkdev, pipeline_reduction_spatial[ReductionChannelStageTiledPack2], pair_size, operation, ReductionChannelStageTiledPack2, 1, opt);
                if (ret != 0) return ret;
            }
        }
    }

    return 0;
}

int Reduction_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_reduction;
    pipeline_reduction = 0;
    delete pipeline_reduction_partial;
    pipeline_reduction_partial = 0;
    delete pipeline_reduction_finish;
    pipeline_reduction_finish = 0;
    delete pipeline_reduction_contiguous;
    pipeline_reduction_contiguous = 0;
    for (int i = 0; i < 4; i++)
    {
        delete pipeline_reduction_channel[i];
        pipeline_reduction_channel[i] = 0;
        delete pipeline_reduction_spatial[i];
        pipeline_reduction_spatial[i] = 0;
    }

    pipeline_reduction_smallrow.reset();
    return 0;
}

int Reduction_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    bool reduce_w, reduce_h, reduce_d, reduce_c;
    int outdims, outw, outh, outd, outc;
    resolve_reduce_flags_and_output_shape(bottom_blob.shape(), reduce_w, reduce_h, reduce_d, reduce_c, outdims, outw, outh, outd, outc);

    const int dims = bottom_blob.dims;
    const size_t elemsize = bottom_blob.elemsize;

    if (outdims == 0)
    {
        top_blob.create(1, elemsize, opt.blob_vkallocator);
    }
    if (outdims == 1)
    {
        top_blob.create(outw, elemsize, opt.blob_vkallocator);
    }
    if (outdims == 2)
    {
        top_blob.create(outw, outh, elemsize, opt.blob_vkallocator);
    }
    if (outdims == 3)
    {
        top_blob.create(outw, outh, outc, elemsize, opt.blob_vkallocator);
    }
    if (outdims == 4)
    {
        top_blob.create(outw, outh, outd, outc, elemsize, opt.blob_vkallocator);
    }
    if (top_blob.empty())
        return -100;

    const int reduce_size = (reduce_w ? bottom_blob.w : 1) * (reduce_h ? bottom_blob.h : 1)
                            * (reduce_d ? bottom_blob.d : 1) * (reduce_c ? bottom_blob.c : 1);
    const float coeff2 = operation == ReductionOp_MEAN ? coeff / reduce_size : coeff;

    const int out_total = top_blob.w * top_blob.h * top_blob.d * top_blob.c;
    const bool contiguous = reduce_w && (!reduce_d || reduce_h)
                            && (!reduce_c || (reduce_h && (dims != 4 || reduce_d)));
    const bool channel = reduce_c && !reduce_w && !reduce_h && !reduce_d;
    const int spatial_stride = reduce_h ? bottom_blob.w : bottom_blob.w * bottom_blob.h;
    const bool spatial_axis = !reduce_w && !reduce_c && (reduce_h != reduce_d) && spatial_stride > 1;
    const int output_plane = top_blob.w * top_blob.h * top_blob.d;

    const Pipeline* strided_pipeline = 0;
    int strided_dispatch_width = 0;
    int tile_shift = 0;
    if (channel || spatial_axis)
    {
        const Pipeline* const* strided_pipelines = spatial_axis ? pipeline_reduction_spatial : pipeline_reduction_channel;
        if (!strided_pipelines[ReductionChannelStageDirect] || !strided_pipelines[ReductionChannelStageTiled])
        {
            // pruned by shape hints
        }
        else
        {
        const Pipeline* direct = strided_pipelines[ReductionChannelStageDirect];
        const Pipeline* direct_pack2 = strided_pipelines[ReductionChannelStagePack2];
        const Pipeline* tiled = strided_pipelines[ReductionChannelStageTiled];
        const Pipeline* tiled_pack2 = strided_pipelines[ReductionChannelStageTiledPack2];
        const size_t read_stride = spatial_axis ? spatial_stride : bottom_blob.cstep;
        // a pair must also fit inside one contiguous input row
        const bool aligned_pairs = ((out_total | read_stride | bottom_blob.cstep | top_blob.cstep | output_plane) & 1) == 0;
        const bool use_pairs = direct_pack2 && aligned_pairs;
        const int outputs = use_pairs ? out_total / 2 : out_total;
        const int threads = (use_pairs ? direct_pack2 : direct)->local_size_x();

        const int subgroup_size = (int)vkdev->info.subgroup_size();
        const int channel_subgroups = std::min(subgroup_size, (reduce_size - 1) / subgroup_size + 1);
        const bool discrete = vkdev->info.prefer_shader_local_memory();
        const bool wide_subgroups = discrete && subgroup_size >= 64;
        if (spatial_axis && discrete)
        {
            // leave enough workgroups to process the input tiles in parallel
            // if only one output fits in a workgroup, the generic reduction
            // can use its full workgroup for that output
            const int axis_tiles = (reduce_size - 1) / threads + 1;
            const int target_width = outputs / subgroup_size / axis_tiles;
            while ((2 << tile_shift) <= threads && (2 << tile_shift) <= target_width)
                tile_shift++;
        }
        else
        {
            const int target_workgroups = wide_subgroups ? subgroup_size : std::min(subgroup_size, channel_subgroups * channel_subgroups);
            const int target_width = (outputs - 1) / target_workgroups + 1;
            while ((1 << tile_shift) < threads && (1 << tile_shift) < target_width)
                tile_shift++;
        }

        const int tile_width = 1 << tile_shift;
        if (tile_width == threads)
        {
            strided_pipeline = use_pairs ? direct_pack2 : direct;
            strided_dispatch_width = outputs;
        }
        else if (channel || !discrete || tile_width > 1)
        {
            strided_pipeline = use_pairs ? tiled_pack2 : tiled;
            strided_dispatch_width = ((outputs - 1) / tile_width + 1) * threads;
        }
    }
    } // strided pipelines available


    if (strided_pipeline)
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = top_blob;
        bindings[1] = bottom_blob;

        std::vector<vk_constant_type> constants(10);
        constants[0].i = reduce_size;
        constants[1].i = bottom_blob.w * bottom_blob.h * bottom_blob.d;
        constants[2].i = bottom_blob.cstep;
        constants[3].i = output_plane;
        constants[4].i = top_blob.cstep;
        constants[5].f = coeff2;
        constants[6].i = tile_shift;
        constants[7].i = out_total;
        constants[8].i = spatial_stride;
        constants[9].i = bottom_blob.w * (reduce_h ? bottom_blob.d : bottom_blob.h);

        VkMat dispatcher;
        dispatcher.w = strided_dispatch_width;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(strided_pipeline, bindings, constants, dispatcher);
        return 0;
    }

    if (contiguous)
    {
        // only a reduction that spans several tiles needs to merge partial results
        const int tiles = operation != ReductionOp_PROD ? (reduce_size - 1) / REDUCTION_TILE_SIZE + 1 : 1;
        const Pipeline* pipeline = tiles > 1 ? pipeline_reduction_partial : pipeline_reduction_contiguous;

        if (pipeline_reduction_contiguous && (tiles == 1 || (pipeline_reduction_partial && pipeline_reduction_finish)))
        {
            // Subgroup-per-row fast path for small contiguous rows (no cross-subgroup barriers)
            const uint32_t subgroup_size = vkdev->info.subgroup_size();
            const int rows_per_wg = std::max(1, 256 / (int)subgroup_size);
            if (tiles == 1 && pipeline_reduction_smallrow && reduce_size > 0 && reduce_size <= 4 * (int)subgroup_size)
            {
                std::vector<VkMat> sr_bindings(2);
                sr_bindings[0] = top_blob;
                sr_bindings[1] = bottom_blob;

                std::vector<vk_constant_type> sr_constants(8);
                sr_constants[0].i = reduce_size;
                sr_constants[1].i = bottom_blob.w * bottom_blob.h * bottom_blob.d;
                sr_constants[2].i = (int)bottom_blob.cstep;
                sr_constants[3].i = output_plane;
                sr_constants[4].i = (int)top_blob.cstep;
                sr_constants[5].i = tiles;
                sr_constants[6].f = coeff2;
                sr_constants[7].i = out_total;

                const int num_wg = (out_total + rows_per_wg - 1) / rows_per_wg;
                VkMat dispatcher;
                dispatcher.w = num_wg * 256;
                dispatcher.h = 1;
                dispatcher.d = 1;
                dispatcher.c = 1;
                cmd.record_pipeline(pipeline_reduction_smallrow.get(), sr_bindings, sr_constants, dispatcher);
                return 0;
            }

            std::vector<VkMat> bindings(4);
            bindings[0] = top_blob;
            bindings[1] = bottom_blob;
            bindings[3] = bottom_blob; // vec4 view binding for unconditional vector loads

            std::vector<vk_constant_type> constants(7);
            constants[0].i = reduce_size;
            constants[1].i = bottom_blob.w * bottom_blob.h * bottom_blob.d;
            constants[2].i = (int)bottom_blob.cstep;
            constants[3].i = output_plane;
            constants[4].i = (int)top_blob.cstep;
            constants[5].i = tiles;
            constants[6].f = coeff2;

            if (tiles > 1)
            {
                bindings[2].create(tiles, out_total, 4u, opt.workspace_vkallocator);
                if (bindings[2].empty())
                    return -100;
            }

            VkMat dispatcher;
            dispatcher.w = tiles * pipeline->local_size_x();
            dispatcher.h = out_total;
            dispatcher.d = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
            if (tiles > 1)
            {
                dispatcher.w = pipeline_reduction_finish->local_size_x();
                cmd.record_pipeline(pipeline_reduction_finish, bindings, constants, dispatcher);
            }
            return 0;
        }
        // pruned contiguous pipelines (stale hint path mismatch): use generic reduction below
    }

    // resolve_output_mapping
    int map_out_w, map_out_h, map_out_d, map_out_c;
    {
        if (keepdims)
        {
            map_out_w = 3;
            map_out_h = (dims >= 2) ? 2 : -1;
            map_out_d = (dims >= 4) ? 1 : -1;
            map_out_c = (dims >= 3) ? 0 : -1;
        }
        else
        {
            map_out_w = -1;
            map_out_h = -1;
            map_out_d = -1;
            map_out_c = -1;

            // Collect surviving input axes in order: c(0), d(1), h(2), w(3)
            // Only include axes that exist in the input and are not reduced
            int surviving[4];
            int num_surviving = 0;

            if (dims >= 3 && !reduce_c) surviving[num_surviving++] = 0;
            if (dims >= 4 && !reduce_d) surviving[num_surviving++] = 1;
            if (dims >= 2 && !reduce_h) surviving[num_surviving++] = 2;
            if (!reduce_w) surviving[num_surviving++] = 3;

            // Map output dims to surviving input axes
            // outdims convention: 1D=w, 2D=w,h, 3D=w,h,c, 4D=w,h,d,c
            // Assign surviving axes (ordered c,d,h,w) to output axes (ordered c,d,h,w)
            // The highest surviving axis maps to out_w, next to out_h, etc.
            // i.e. surviving axes are assigned to output slots from w upward

            if (num_surviving >= 1)
            {
                map_out_w = surviving[num_surviving - 1];
            }
            if (num_surviving >= 2)
            {
                map_out_h = surviving[num_surviving - 2];
            }
            if (num_surviving >= 3)
            {
                if (outdims >= 4)
                    map_out_d = surviving[num_surviving - 3];
                else
                    map_out_c = surviving[num_surviving - 3];
            }
            if (num_surviving >= 4)
            {
                map_out_c = surviving[num_surviving - 4];
            }
        }
    }

    std::vector<VkMat> bindings(2);
    bindings[0] = top_blob;
    bindings[1] = bottom_blob;

    std::vector<vk_constant_type> constants(21);
    constants[0].i = bottom_blob.w;
    constants[1].i = bottom_blob.h;
    constants[2].i = bottom_blob.d;
    constants[3].i = bottom_blob.c;
    constants[4].i = (int)bottom_blob.cstep;
    constants[5].i = bottom_blob.dims;

    constants[6].i = top_blob.w;
    constants[7].i = top_blob.h;
    constants[8].i = top_blob.d;
    constants[9].i = top_blob.c;
    constants[10].i = top_blob.dims;
    constants[11].i = (int)top_blob.cstep;

    constants[12].i = reduce_w ? 1 : 0;
    constants[13].i = reduce_h ? 1 : 0;
    constants[14].i = reduce_d ? 1 : 0;
    constants[15].i = reduce_c ? 1 : 0;

    constants[16].i = map_out_w;
    constants[17].i = map_out_h;
    constants[18].i = map_out_d;
    constants[19].i = map_out_c;

    constants[20].f = coeff2;

    if (!pipeline_reduction)
        return -1;

    VkMat dispatcher;
    dispatcher.w = pipeline_reduction->local_size_x();
    dispatcher.h = out_total;
    dispatcher.d = 1;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_reduction, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
