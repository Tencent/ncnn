// SPDX-License-Identifier: BSD-3-Clause

#include "pooling1d_vulkan.h"

#include "layer_shader_type.h"

#include <limits.h>
#include <stdint.h>

namespace ncnn {

static void compute_pooling1d_params(int w, int kernel_w, int stride_w, int pad_left, int pad_right, int pad_mode, int adaptive_pooling, int out_w_param, int& outw, int& left, int& avg_begin, int& avg_end)
{
    left = 0;
    avg_begin = 0;
    avg_end = w;

    if (adaptive_pooling)
    {
        outw = (w > 0 && out_w_param > 0) ? out_w_param : 0;
        return;
    }

    if (w <= 0 || pad_left < 0 || pad_right < 0 || kernel_w <= 0 || stride_w <= 0 || pad_mode < 0 || pad_mode > 3)
    {
        outw = 0;
        return;
    }

    int64_t padded_w = w;
    int64_t left64 = 0;
    if (pad_mode == 0 || pad_mode == 1)
    {
        left64 = pad_left;
        padded_w += (int64_t)pad_left + (int64_t)pad_right;
    }
    else // SAME_UPPER or SAME_LOWER
    {
        const int64_t wpad = std::max((int64_t)0, (int64_t)kernel_w + (int64_t)((w - 1) / stride_w) * (int64_t)stride_w - (int64_t)w);
        left64 = pad_mode == 2 ? wpad / 2 : wpad - wpad / 2;
        padded_w += wpad;
    }

    int64_t wtailpad = 0;
    if (pad_mode == 0) // full padding
    {
        const int64_t wtail = (padded_w - (int64_t)kernel_w) % (int64_t)stride_w;
        if (wtail != 0)
            wtailpad = (int64_t)stride_w - wtail;
    }

    const int64_t total_w = padded_w + wtailpad;
    if (total_w < (int64_t)kernel_w)
    {
        outw = 0;
        return;
    }

    const int64_t outw64 = (total_w - (int64_t)kernel_w) / (int64_t)stride_w + 1;
    if (outw64 <= 0 || outw64 > INT_MAX || left64 > INT_MAX || total_w > INT_MAX)
    {
        outw = 0;
        return;
    }

    outw = (int)outw64;
    left = (int)left64;
    // Clamp avg_begin/avg_end to [0, total_w] so shader (ex - sx) and (ex - left) never overflow int32.
    // padded_w excludes wtailpad, so padded_w - pad_right matches CPU's
    // bottom_blob_bordered.w - pad_right - wtailpad (and w + pad_left for full/valid).
    avg_begin = (int)std::min((int64_t)pad_left, total_w);
    avg_end = (int)std::max((int64_t)0, padded_w - (int64_t)pad_right);
}

static Mat select_local_size_xy(const Mat& out_shape, int max_x)
{
    const int lx = out_shape.dims != 0 ? std::min(max_x, out_shape.w) : max_x;
    const int ly = out_shape.dims != 0 ? std::min(64 / lx, out_shape.h) : (64 / lx);
    return Mat(std::max(1, lx), std::max(1, ly), 1, (void*)0);
}

Pooling1D_vulkan::Pooling1D_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_pooling1d = 0;
    pipeline_pooling1d_pack4 = 0;
    pipeline_pooling1d_global = 0;
    pipeline_pooling1d_global_pack4 = 0;
}

int Pooling1D_vulkan::create_pipeline(const Option& opt)
{
    const Mat& hint = bottom_shapes.empty() ? Mat() : bottom_shapes[0];
    const Mat& shape = (hint.dims == 2 && hint.w > 0 && hint.h > 0) ? hint : Mat();
    const Mat& out_hint = top_shapes.empty() ? Mat() : top_shapes[0];
    const Mat& out_shape = (out_hint.dims == 2 && out_hint.w > 0 && out_hint.h > 0) ? out_hint : Mat();

    if (global_pooling)
    {
        const uint32_t subgroup_size = vkdev->info.subgroup_size();
        const uint32_t required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        Option opt_global = opt;
        // legacy adreno drivers can crash while compiling subgroup reduction
        if (vkdev->info.vendor_id() == 0x5143 && !vkdev->info.queryMaintenance4Features().maintenance4)
            opt_global.use_subgroup_ops = false;
        const bool use_subgroup_ops = opt_global.use_subgroup_ops && subgroup_size >= 4 && subgroup_size <= 128
                                      && (vkdev->info.support_subgroup_ops() & required) == required;
        opt_global.use_subgroup_ops = use_subgroup_ops;

        uint32_t max_threads = std::min(vkdev->info.max_workgroup_size_x(), vkdev->info.max_workgroup_invocations());
        if (use_subgroup_ops)
            max_threads = std::min(max_threads, subgroup_size * vkdev->info.max_compute_workgroup_subgroups());

        const int local_size_x = use_subgroup_ops ? (int)std::min(std::max(64u, subgroup_size), max_threads)
                                                  : (int)std::min(64u, max_threads);

        if (shape.dims == 0 || shape.elempack == 1)
        {
            pipeline_pooling1d_global = new Pipeline(vkdev);
            pipeline_pooling1d_global->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].i = pooling_type;
            specializations[1].i = pipeline_pooling1d_global->local_size_x();
            specializations[2].i = shape.dims != 0 ? shape.w : 0;

            int ret = pipeline_pooling1d_global->create(LayerShaderType::pooling1d_global, opt_global, specializations);
            if (ret != 0)
                return ret;
        }

        if (shape.dims == 0 || shape.elempack == 4)
        {
            // four independent reductions benefit from subgroup arithmetic when
            // they fit in one subgroup or the device favors shared-memory fan-in
            Option opt_global_pack4 = opt_global;
            opt_global_pack4.use_subgroup_ops = opt_global.use_subgroup_ops
                                                && (vkdev->info.prefer_shader_local_memory() || vkdev->info.min_subgroup_size() >= (uint32_t)local_size_x);

            pipeline_pooling1d_global_pack4 = new Pipeline(vkdev);
            pipeline_pooling1d_global_pack4->set_local_size_xyz(local_size_x, 1, 1);

            std::vector<vk_specialization_type> specializations(3);
            specializations[0].i = pooling_type;
            specializations[1].i = pipeline_pooling1d_global_pack4->local_size_x();
            specializations[2].i = shape.dims != 0 ? shape.w : 0;

            int ret = pipeline_pooling1d_global_pack4->create(LayerShaderType::pooling1d_global_pack4, opt_global_pack4, specializations);
            if (ret != 0)
                return ret;
        }

        return 0;
    }

    int spec_w = 0;
    int spec_h = 0;
    int spec_outw = 0;
    int spec_left = 0;
    int spec_avg_begin = 0;
    int spec_avg_end = 0;
    if (shape.dims != 0)
    {
        int calc_outw = 0;
        int calc_left = 0;
        int calc_avg_begin = 0;
        int calc_avg_end = 0;
        compute_pooling1d_params(shape.w, kernel_w, stride_w, pad_left, pad_right, pad_mode, adaptive_pooling, out_w, calc_outw, calc_left, calc_avg_begin, calc_avg_end);
        if (calc_outw > 0)
        {
            spec_w = shape.w;
            spec_h = shape.h;
            spec_outw = calc_outw;
            spec_left = calc_left;
            spec_avg_begin = calc_avg_begin;
            spec_avg_end = calc_avg_end;
        }
    }

    std::vector<vk_specialization_type> specializations(11);
    specializations[0].i = pooling_type;
    specializations[1].i = kernel_w;
    specializations[2].i = stride_w;
    specializations[3].i = adaptive_pooling;
    specializations[4].i = avgpool_count_include_pad;
    specializations[5].i = spec_w;
    specializations[6].i = spec_h;
    specializations[7].i = spec_outw;
    specializations[8].i = spec_left;
    specializations[9].i = spec_avg_begin;
    specializations[10].i = spec_avg_end;

    if (shape.dims == 0 || shape.elempack == 1)
    {
        Mat local_size_xyz = select_local_size_xy(out_shape, 32);
        pipeline_pooling1d = new Pipeline(vkdev);
        pipeline_pooling1d->set_optimal_local_size_xyz(local_size_xyz);
        int ret = pipeline_pooling1d->create(LayerShaderType::pooling1d, opt, specializations);
        if (ret != 0)
            return ret;
    }

    if (shape.dims == 0 || shape.elempack == 4)
    {
        Mat local_size_xyz = select_local_size_xy(out_shape, 16);
        pipeline_pooling1d_pack4 = new Pipeline(vkdev);
        pipeline_pooling1d_pack4->set_optimal_local_size_xyz(local_size_xyz);
        int ret = pipeline_pooling1d_pack4->create(LayerShaderType::pooling1d_pack4, opt, specializations);
        if (ret != 0)
            return ret;
    }

    return 0;
}

int Pooling1D_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_pooling1d;
    pipeline_pooling1d = 0;

    delete pipeline_pooling1d_pack4;
    pipeline_pooling1d_pack4 = 0;

    delete pipeline_pooling1d_global;
    pipeline_pooling1d_global = 0;

    delete pipeline_pooling1d_global_pack4;
    pipeline_pooling1d_global_pack4 = 0;

    return 0;
}

int Pooling1D_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const size_t elemsize = bottom_blob.elemsize;
    const int elempack = bottom_blob.elempack;

    if (bottom_blob.empty() || bottom_blob.dims != 2 || w <= 0 || h <= 0)
        return -1;

    if (global_pooling)
    {
        top_blob.create(h, elemsize, elempack, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        const Pipeline* pipeline = elempack == 4 ? pipeline_pooling1d_global_pack4 : pipeline_pooling1d_global;

        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;

        std::vector<vk_constant_type> constants(1);
        constants[0].i = w;

        VkMat dispatcher;
        dispatcher.w = pipeline->local_size_x();
        dispatcher.h = h;
        dispatcher.c = 1;

        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

        return 0;
    }

    if (adaptive_pooling && out_w == w)
    {
        top_blob = bottom_blob;
        return 0;
    }

    int outw = 0;
    int left = 0;
    int avg_begin = 0;
    int avg_end = 0;
    compute_pooling1d_params(w, kernel_w, stride_w, pad_left, pad_right, pad_mode, adaptive_pooling, out_w, outw, left, avg_begin, avg_end);
    if (outw <= 0)
        return -1;

    top_blob.create(outw, h, elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;

    std::vector<vk_constant_type> constants(6);
    constants[0].i = w;
    constants[1].i = h;
    constants[2].i = outw;
    constants[3].i = left;
    constants[4].i = avg_begin;
    constants[5].i = avg_end;

    VkMat dispatcher;
    dispatcher.w = outw;
    dispatcher.h = h;
    dispatcher.c = 1;

    const Pipeline* pipeline = elempack == 4 ? pipeline_pooling1d_pack4 : pipeline_pooling1d;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
