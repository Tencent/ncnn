// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "reduction_vulkan.h"

#include <vector>

#include "layer_shader_type.h"

namespace ncnn {

Reduction_vulkan::Reduction_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;

    pipeline_reduction = 0;
    pipeline_reduction_partial = 0;
    pipeline_reduction_finish = 0;
    pipeline_reduction_contiguous = 0;
    pipeline_reduction_channel = 0;
    pipeline_reduction_channel_pack2 = 0;
    pipeline_reduction_channel_tiled = 0;
    pipeline_reduction_channel_tiled_pack2 = 0;
}

int Reduction_vulkan::create_pipeline(const Option& opt)
{
    const uint32_t subgroup_size = vkdev->info.subgroup_size();
    const uint32_t required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const bool subgroup = opt.use_subgroup_ops && (vkdev->info.support_subgroup_ops() & required) == required;
    const uint32_t max_threads = std::min(std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations()),
                                          subgroup_size * vkdev->info.max_compute_workgroup_subgroups());
    const int large_size = max_threads >= 256 ? 256 : 128;
    const int small_size = subgroup ? std::max(8u, subgroup_size) : std::max(32u, subgroup_size);

    std::vector<vk_specialization_type> spec(1);
    spec[0].i = operation;
    pipeline_reduction = new Pipeline(vkdev);
    pipeline_reduction->set_local_size_xyz(256, 1, 1);
    int ret = pipeline_reduction->create(LayerShaderType::reduction, opt, spec);
    if (ret != 0)
        return ret;

    const bool packed_words = !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.query16BitStorageFeatures().storageBuffer16BitAccess
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);

    const bool wide_subgroups = vkdev->info.prefer_shader_local_memory() && subgroup_size >= 64;
    spec.resize(3);
    Pipeline** pipelines[] = {&pipeline_reduction_contiguous, &pipeline_reduction_partial, &pipeline_reduction_finish,
                              &pipeline_reduction_channel, &pipeline_reduction_channel_tiled,
                              &pipeline_reduction_channel_pack2, &pipeline_reduction_channel_tiled_pack2
                             };
    const int pair_size = wide_subgroups ? 32 : 64;
    const int local_sizes[] = {large_size, large_size, small_size, 64, 64, pair_size, pair_size};
    const int stages[] = {0, 1, 2, 3, 5, 4, 6};
    const int pipeline_count = packed_words ? 7 : 5;
    for (int i = 0; i < pipeline_count; i++)
    {
        Pipeline* pipeline = new Pipeline(vkdev);
        *pipelines[i] = pipeline;
        pipeline->set_local_size_xyz(local_sizes[i], 1, 1);
        spec[1].i = pipeline->local_size_x();
        spec[2].i = stages[i];
        ret = pipeline->create(LayerShaderType::reduction_contiguous, opt, spec);
        if (ret != 0)
            return ret;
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
    delete pipeline_reduction_channel;
    pipeline_reduction_channel = 0;
    delete pipeline_reduction_channel_pack2;
    pipeline_reduction_channel_pack2 = 0;
    delete pipeline_reduction_channel_tiled;
    pipeline_reduction_channel_tiled = 0;
    delete pipeline_reduction_channel_tiled_pack2;
    pipeline_reduction_channel_tiled_pack2 = 0;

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
    if (contiguous || channel)
    {
        // Direct and tiled reductions share the same tile layout. Only a
        // reduction that spans several tiles needs to merge partial results.
        const int tile_size = 4096;
        const int tiles = contiguous && operation != ReductionOp_PROD ? (reduce_size - 1) / tile_size + 1 : 1;
        std::vector<VkMat> bindings(3);
        bindings[0] = top_blob;
        bindings[1] = bottom_blob;

        std::vector<vk_constant_type> constants(8);
        constants[0].i = reduce_size;
        constants[1].i = bottom_blob.w * bottom_blob.h * bottom_blob.d;
        constants[2].i = bottom_blob.cstep;
        constants[3].i = top_blob.w * top_blob.h * top_blob.d;
        constants[4].i = top_blob.cstep;
        constants[5].i = tiles;
        constants[6].f = coeff2;
        constants[7].i = 0;

        VkMat dispatcher;
        dispatcher.h = out_total;
        dispatcher.c = 1;
        if (channel)
        {
            const bool aligned_pairs = (out_total & 1) == 0
                                       && ((bottom_blob.cstep | top_blob.cstep | constants[3].i) & 1) == 0;
            const bool use_pairs = pipeline_reduction_channel_pack2 && aligned_pairs;
            const Pipeline* pipeline = use_pairs ? pipeline_reduction_channel_pack2 : pipeline_reduction_channel;
            const int outputs = use_pairs ? out_total / 2 : out_total;
            const int threads = pipeline->local_size_x();

            // Balance spatial tiles with the number of subgroups that could
            // share the channel work. Wide discrete subgroups also benefit
            // from distributing the output plane over more workgroups.
            const int subgroup_size = (int)vkdev->info.subgroup_size();
            const int channel_subgroups = std::min(subgroup_size, (reduce_size - 1) / subgroup_size + 1);
            const bool wide_subgroups = vkdev->info.prefer_shader_local_memory() && subgroup_size >= 64;
            const int target_workgroups = wide_subgroups ? subgroup_size : std::min(subgroup_size, channel_subgroups * channel_subgroups);
            const int target_width = (outputs - 1) / target_workgroups + 1;
            int tile_shift = 0;
            while ((1 << tile_shift) < threads && (1 << tile_shift) < target_width)
                tile_shift++;

            const int tile_width = 1 << tile_shift;
            dispatcher.w = outputs;
            if (tile_width < threads)
            {
                pipeline = use_pairs ? pipeline_reduction_channel_tiled_pack2 : pipeline_reduction_channel_tiled;
                constants[7].i = tile_shift;
                dispatcher.w = ((outputs - 1) / tile_width + 1) * threads;
            }
            dispatcher.h = 1;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        }
        else if (tiles > 1)
        {
            bindings[2].create(tiles, out_total, 4u, opt.workspace_vkallocator);
            if (bindings[2].empty())
                return -100;

            dispatcher.w = tiles * pipeline_reduction_partial->local_size_x();
            cmd.record_pipeline(pipeline_reduction_partial, bindings, constants, dispatcher);
            dispatcher.w = pipeline_reduction_finish->local_size_x();
            cmd.record_pipeline(pipeline_reduction_finish, bindings, constants, dispatcher);
        }
        else
        {
            dispatcher.w = pipeline_reduction_contiguous->local_size_x();
            cmd.record_pipeline(pipeline_reduction_contiguous, bindings, constants, dispatcher);
        }
        return 0;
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

    VkMat dispatcher;
    dispatcher.w = pipeline_reduction->local_size_x();
    dispatcher.h = out_total;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_reduction, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
