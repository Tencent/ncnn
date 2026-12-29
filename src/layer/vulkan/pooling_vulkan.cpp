// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_vulkan.h"

#include "layer_shader_type.h"
#include "layer_type.h"

#include <float.h>

namespace ncnn {

Pooling_vulkan::Pooling_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    padding = 0;
    pipeline_pooling = 0;
    pipeline_pooling_pack4 = 0;

    pipeline_pooling_adaptive = 0;
    pipeline_pooling_adaptive_pack4 = 0;

    pipeline_pooling_global_reduce_first = 0;
    pipeline_pooling_global_reduce_first_pack4 = 0;
    pipeline_pooling_global_reduce = 0;
    pipeline_pooling_global_reduce_pack4 = 0;
    pipeline_pooling_global_reduce_last = 0;
    pipeline_pooling_global_reduce_last_pack4 = 0;
}

int Pooling_vulkan::create_pipeline(const Option& opt)
{
    const bool use_pooling_direct = resolve_vulkan_variant_mode(opt.use_vulkan_fused_ops, "NCNN_VULKAN_ENABLE_POOLING_DIRECT", "NCNN_VULKAN_DISABLE_POOLING_DIRECT");
    const bool use_pooling_dynamic = resolve_vulkan_variant_mode(opt.use_vulkan_dynamic_packing, "NCNN_VULKAN_ENABLE_PACKING_DYNAMIC", "NCNN_VULKAN_DISABLE_PACKING_DYNAMIC");

    const Mat& shape = bottom_shapes.empty() ? Mat() : bottom_shapes[0];
    const Mat& out_shape = top_shapes.empty() ? Mat() : top_shapes[0];

    // Child Padding is never needed: global/adaptive pool never use it and non-global
    // pooling fuses constant border handling directly into its kernels.
    if (global_pooling)
    {
        std::vector<vk_specialization_type> specializations(6, vk_specialization_type());
        for (int i = 0; i < 6; i++) specializations[i].i = 0;
        if (!use_pooling_dynamic && shape.dims != 0)
        {
            specializations[0].i = shape.w;
            specializations[1].i = shape.h;
            specializations[2].i = shape.c;
            specializations[3].i = shape.cstep;
        }

        Mat local_size_xyz(64, 1, 1, (void*)0);

        int layer_shader_type_max = pooling_type == 0 ? LayerShaderType::pooling_global_reduce_max_first : LayerShaderType::pooling_global_reduce_sum_first;
        pipeline_pooling_global_reduce_first = new Pipeline(vkdev);
        pipeline_pooling_global_reduce_first->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_global_reduce_first->create(layer_shader_type_max, opt, specializations);

        int layer_shader_type_max_p4 = pooling_type == 0 ? LayerShaderType::pooling_global_reduce_max_first_pack4 : LayerShaderType::pooling_global_reduce_sum_first_pack4;
        pipeline_pooling_global_reduce_first_pack4 = new Pipeline(vkdev);
        pipeline_pooling_global_reduce_first_pack4->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_global_reduce_first_pack4->create(layer_shader_type_max_p4, opt, specializations);

        std::vector<vk_specialization_type> more_specializations(5, vk_specialization_type());
        for (int i = 0; i < 5; i++) more_specializations[i].i = 0;
        if (!use_pooling_dynamic && shape.dims != 0)
        {
            more_specializations[1].i = shape.c;
        }

        int more_max = pooling_type == 0 ? LayerShaderType::pooling_global_reduce_max : LayerShaderType::pooling_global_reduce_sum;
        pipeline_pooling_global_reduce = new Pipeline(vkdev);
        pipeline_pooling_global_reduce->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_global_reduce->create(more_max, opt, more_specializations);

        int more_max_p4 = pooling_type == 0 ? LayerShaderType::pooling_global_reduce_max_pack4 : LayerShaderType::pooling_global_reduce_sum_pack4;
        pipeline_pooling_global_reduce_pack4 = new Pipeline(vkdev);
        pipeline_pooling_global_reduce_pack4->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_global_reduce_pack4->create(more_max_p4, opt, more_specializations);

        std::vector<vk_specialization_type> last_specializations(3, vk_specialization_type());
        for (int i = 0; i < 3; i++) last_specializations[i].i = 0;
        if (!use_pooling_dynamic && shape.dims != 0)
        {
            last_specializations[1].i = shape.c;
        }

        Mat last_local_size(1, 1, 64, (void*)0);
        int last_max = pooling_type == 0 ? LayerShaderType::pooling_global_reduce_max_last : LayerShaderType::pooling_global_reduce_sum_last;
        pipeline_pooling_global_reduce_last = new Pipeline(vkdev);
        pipeline_pooling_global_reduce_last->set_optimal_local_size_xyz(last_local_size);
        pipeline_pooling_global_reduce_last->create(last_max, opt, last_specializations);

        int last_max_p4 = pooling_type == 0 ? LayerShaderType::pooling_global_reduce_max_last_pack4 : LayerShaderType::pooling_global_reduce_sum_last_pack4;
        pipeline_pooling_global_reduce_last_pack4 = new Pipeline(vkdev);
        pipeline_pooling_global_reduce_last_pack4->set_optimal_local_size_xyz(last_local_size);
        pipeline_pooling_global_reduce_last_pack4->create(last_max_p4, opt, last_specializations);

        // One-workgroup-per-channel direct global pool for common channel/spatial sizes
        // Shader uses fixed 256-thread shared-memory tree reduction, so require device support.
        if (use_pooling_direct && vkdev->info.max_workgroup_invocations() >= 256 && vkdev->info.max_workgroup_size_x() >= 256)
        {
            std::vector<vk_specialization_type> no_specs;
            Mat direct_ls(256, 1, 1, (void*)0);

            pipeline_pooling_global_direct.reset(new Pipeline(vkdev));
            pipeline_pooling_global_direct->set_local_size_xyz(256, 1, 1);
            if (pipeline_pooling_global_direct->create(LayerShaderType::pooling_global_direct, opt, no_specs) != 0)
                pipeline_pooling_global_direct.reset();

            pipeline_pooling_global_direct_pack4.reset(new Pipeline(vkdev));
            pipeline_pooling_global_direct_pack4->set_local_size_xyz(256, 1, 1);
            if (pipeline_pooling_global_direct_pack4->create(LayerShaderType::pooling_global_direct_pack4, opt, no_specs) != 0)
                pipeline_pooling_global_direct_pack4.reset();
        }
        else
        {
            pipeline_pooling_global_direct.reset();
            pipeline_pooling_global_direct_pack4.reset();
        }
    }
    else if (adaptive_pooling)
    {
        std::vector<vk_specialization_type> specializations(1 + 10, vk_specialization_type());
        specializations[0].i = pooling_type;
        for (int i = 1; i < 11; i++) specializations[i].i = 0;
        if (!use_pooling_dynamic && shape.dims != 0)
        {
            specializations[1 + 0].i = shape.dims;
            specializations[1 + 1].i = shape.w;
            specializations[1 + 2].i = shape.h;
            specializations[1 + 3].i = shape.c;
            specializations[1 + 4].i = shape.cstep;
            specializations[1 + 5].i = out_shape.dims;
            specializations[1 + 6].i = out_shape.w;
            specializations[1 + 7].i = out_shape.h;
            specializations[1 + 8].i = out_shape.c;
            specializations[1 + 9].i = out_shape.cstep;
        }

        Mat local_size_xyz(64, 1, 1, (void*)0);

        pipeline_pooling_adaptive = new Pipeline(vkdev);
        pipeline_pooling_adaptive->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_adaptive->create(LayerShaderType::pooling_adaptive, opt, specializations);

        pipeline_pooling_adaptive_pack4 = new Pipeline(vkdev);
        pipeline_pooling_adaptive_pack4->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_adaptive_pack4->create(LayerShaderType::pooling_adaptive_pack4, opt, specializations);
    }
    else
    {
        std::vector<vk_specialization_type> specializations(12 + 10, vk_specialization_type());
        specializations[0].i = pooling_type;

        specializations[1].i = kernel_w;
        specializations[2].i = kernel_h;
        specializations[3].i = stride_w;
        specializations[4].i = stride_h;

        // pad_left/right/top/bottom, global_pooling, pad_mode specs unused by fused kernel
        for (int i = 5; i <= 10; i++) specializations[i].i = 0;
        specializations[11].i = pooling_type == 1 ? avgpool_count_include_pad : 0;

        // All 10 shape specialization slots zero (constant_ids preserved)
        for (int i = 12; i < 22; i++) specializations[i].i = 0;

        Mat local_size_xyz(4, 4, 4, (void*)0);
        if (!use_pooling_dynamic && shape.dims != 0)
        {
            specializations[12 + 0].i = shape.dims;
            specializations[12 + 1].i = shape.w;
            specializations[12 + 2].i = shape.h;
            specializations[12 + 3].i = shape.c;
            specializations[12 + 4].i = shape.cstep;
            specializations[12 + 5].i = out_shape.dims;
            specializations[12 + 6].i = out_shape.w;
            specializations[12 + 7].i = out_shape.h;
            specializations[12 + 8].i = out_shape.c;
            specializations[12 + 9].i = out_shape.cstep;

            if (out_shape.dims != 0)
            {
                local_size_xyz.w = std::min(4, out_shape.w);
                local_size_xyz.h = std::min(4, out_shape.h);
                local_size_xyz.c = std::min(4, out_shape.c);
            }
        }

        pipeline_pooling = new Pipeline(vkdev);
        pipeline_pooling->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling->create(LayerShaderType::pooling, opt, specializations);

        pipeline_pooling_pack4 = new Pipeline(vkdev);
        pipeline_pooling_pack4->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_pooling_pack4->create(LayerShaderType::pooling_pack4, opt, specializations);
    }

    return 0;
}

int Pooling_vulkan::destroy_pipeline(const Option& opt)
{
    if (padding)
    {
        padding->destroy_pipeline(opt);
        delete padding;
        padding = 0;
    }

    delete pipeline_pooling;
    pipeline_pooling = 0;

    delete pipeline_pooling_pack4;
    pipeline_pooling_pack4 = 0;

    delete pipeline_pooling_adaptive;
    pipeline_pooling_adaptive = 0;

    delete pipeline_pooling_adaptive_pack4;
    pipeline_pooling_adaptive_pack4 = 0;

    delete pipeline_pooling_global_reduce_first;
    pipeline_pooling_global_reduce_first = 0;

    delete pipeline_pooling_global_reduce_first_pack4;
    pipeline_pooling_global_reduce_first_pack4 = 0;

    delete pipeline_pooling_global_reduce;
    pipeline_pooling_global_reduce = 0;

    delete pipeline_pooling_global_reduce_pack4;
    pipeline_pooling_global_reduce_pack4 = 0;

    delete pipeline_pooling_global_reduce_last;
    pipeline_pooling_global_reduce_last = 0;

    delete pipeline_pooling_global_reduce_last_pack4;
    pipeline_pooling_global_reduce_last_pack4 = 0;

    pipeline_pooling_global_direct.reset();
    pipeline_pooling_global_direct_pack4.reset();

    return 0;
}

int Pooling_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (padding)
    {
        padding->upload_model(cmd, opt);
    }

    return 0;
}

int Pooling_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    if (global_pooling)
    {
        // Single-dispatch shared-memory reduction straight from input to output
        if ((channels >= 16 || w * h <= 16384) && pipeline_pooling_global_direct && pipeline_pooling_global_direct_pack4)
        {
            top_blob.create(channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(5);
            constants[0].i = bottom_blob.w;
            constants[1].i = bottom_blob.h;
            constants[2].i = bottom_blob.c;
            constants[3].i = (int)bottom_blob.cstep;
            constants[4].i = pooling_type;

            VkMat dispatcher;
            dispatcher.w = channels * 256;
            dispatcher.h = 1;
            dispatcher.d = 1;
            dispatcher.c = 1;

            const Pipeline* pipeline = elempack == 4 ? pipeline_pooling_global_direct_pack4.get() : pipeline_pooling_global_direct.get();
            if (elempack == 1 || elempack == 4)
            {
                cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
                return 0;
            }
        }

        // reduce first
        VkMat reduced_blob;
        {
            int reduced_size = (w * h + 7) / 8;
            size_t reduced_elemsize = pooling_type == 0 ? elemsize : 4u * elempack;
            reduced_blob.create(reduced_size, 1, channels, reduced_elemsize, elempack, opt.workspace_vkallocator);
            if (reduced_blob.empty())
                return -100;

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = reduced_blob;

            std::vector<vk_constant_type> constants(6);
            constants[0].i = bottom_blob.w;
            constants[1].i = bottom_blob.h;
            constants[2].i = bottom_blob.c;
            constants[3].i = bottom_blob.cstep;
            constants[4].i = reduced_blob.w;
            constants[5].i = reduced_blob.cstep;

            const Pipeline* pipeline = elempack == 4 ? pipeline_pooling_global_reduce_first_pack4 : pipeline_pooling_global_reduce_first;

            VkMat dispatcher;
            dispatcher.w = reduced_blob.w;
            dispatcher.h = 1;
            dispatcher.c = bottom_blob.c;

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        }

        // reduce more
        while (reduced_blob.w > 32)
        {
            int reduced_size = (reduced_blob.w + 7) / 8;
            size_t reduced_elemsize = pooling_type == 0 ? elemsize : 4u * elempack;
            VkMat reduced_blob2;
            reduced_blob2.create(reduced_size, 1, channels, reduced_elemsize, elempack, opt.workspace_vkallocator);
            if (reduced_blob2.empty())
                return -100;

            std::vector<VkMat> bindings(2);
            bindings[0] = reduced_blob;
            bindings[1] = reduced_blob2;

            std::vector<vk_constant_type> constants(5);
            constants[0].i = reduced_blob.w;
            constants[1].i = reduced_blob.c;
            constants[2].i = reduced_blob.cstep;
            constants[3].i = reduced_blob2.w;
            constants[4].i = reduced_blob2.cstep;

            const Pipeline* pipeline = elempack == 4 ? pipeline_pooling_global_reduce_pack4 : pipeline_pooling_global_reduce;

            VkMat dispatcher;
            dispatcher.w = reduced_blob2.w;
            dispatcher.h = 1;
            dispatcher.c = reduced_blob2.c;

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

            reduced_blob = reduced_blob2;
        }

        // reduce last
        {
            top_blob.create(channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            std::vector<VkMat> bindings(2);
            bindings[0] = reduced_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(4);
            constants[0].i = reduced_blob.w;
            constants[1].i = reduced_blob.c;
            constants[2].i = reduced_blob.cstep;
            constants[3].i = w * h;

            const Pipeline* pipeline = elempack == 4 ? pipeline_pooling_global_reduce_last_pack4 : pipeline_pooling_global_reduce_last;

            VkMat dispatcher;
            dispatcher.w = 1;
            dispatcher.h = 1;
            dispatcher.c = top_blob.w;

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        }

        return 0;
    }

    if (adaptive_pooling)
    {
        int _out_w = out_w == -233 ? w : out_w;
        int _out_h = out_h == -233 ? h : out_h;

        if (_out_w == w && _out_h == h)
        {
            top_blob = bottom_blob;
            return 0;
        }

        top_blob.create(_out_w, _out_h, channels, elemsize, elempack, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        std::vector<VkMat> bindings(2);
        bindings[0] = bottom_blob;
        bindings[1] = top_blob;

        std::vector<vk_constant_type> constants(10);
        constants[0].i = bottom_blob.dims;
        constants[1].i = bottom_blob.w;
        constants[2].i = bottom_blob.h;
        constants[3].i = bottom_blob.c;
        constants[4].i = bottom_blob.cstep;
        constants[5].i = top_blob.dims;
        constants[6].i = top_blob.w;
        constants[7].i = top_blob.h;
        constants[8].i = top_blob.c;
        constants[9].i = top_blob.cstep;

        const Pipeline* pipeline = elempack == 4 ? pipeline_pooling_adaptive_pack4 : pipeline_pooling_adaptive;

        VkMat dispatcher;
        dispatcher.w = top_blob.w * top_blob.h * top_blob.c;
        dispatcher.h = 1;
        dispatcher.d = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

        return 0;
    }

    // Effective constant border pads matching CPU make_padding and child Padding
    int eff_pl = 0, eff_pr = 0, eff_pt = 0, eff_pb = 0;
    int wtailpad = 0, htailpad = 0;

    if (pad_mode == 0)
    {
        int wtail = (w + pad_left + pad_right - kernel_w) % stride_w;
        int htail = (h + pad_top + pad_bottom - kernel_h) % stride_h;
        if (wtail != 0) wtailpad = stride_w - wtail;
        if (htail != 0) htailpad = stride_h - htail;

        eff_pl = pad_left;
        eff_pr = pad_right + wtailpad;
        eff_pt = pad_top;
        eff_pb = pad_bottom + htailpad;
    }
    else if (pad_mode == 1)
    {
        eff_pl = pad_left;
        eff_pr = pad_right;
        eff_pt = pad_top;
        eff_pb = pad_bottom;
    }
    else if (pad_mode == 2 || pad_mode == 3)
    {
        int wpad = kernel_w + (w - 1) / stride_w * stride_w - w;
        int hpad = kernel_h + (h - 1) / stride_h * stride_h - h;
        if (wpad > 0 || hpad > 0)
        {
            if (pad_mode == 2)
            {
                eff_pl = wpad / 2;
                eff_pr = wpad - wpad / 2;
                eff_pt = hpad / 2;
                eff_pb = hpad - hpad / 2;
            }
            else
            {
                eff_pl = wpad - wpad / 2;
                eff_pr = wpad / 2;
                eff_pt = hpad - hpad / 2;
                eff_pb = hpad / 2;
            }
        }
    }

    const int bordered_w = w + eff_pl + eff_pr;
    const int bordered_h = h + eff_pt + eff_pb;
    const int outw = (bordered_w - kernel_w) / stride_w + 1;
    const int outh = (bordered_h - kernel_h) / stride_h + 1;
    if (outw <= 0 || outh <= 0)
    {
        top_blob.release();
        return 0;
    }

    // Bounds used by avg-exclude pad in CPU Pooling::forward (only nonzero for pad_mode 0 tail)
    const int valid_end_x = bordered_w - pad_right - wtailpad;
    const int valid_end_y = bordered_h - pad_bottom - htailpad;

    top_blob.create(outw, outh, channels, elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_blob;
    bindings[1] = top_blob;

    std::vector<vk_constant_type> constants(20);
    constants[0].i = bottom_blob.dims;
    constants[1].i = bottom_blob.w;
    constants[2].i = bottom_blob.h;
    constants[3].i = bottom_blob.c;
    constants[4].i = (int)bottom_blob.cstep;
    constants[5].i = top_blob.dims;
    constants[6].i = top_blob.w;
    constants[7].i = top_blob.h;
    constants[8].i = top_blob.c;
    constants[9].i = (int)top_blob.cstep;
    constants[10].i = eff_pl;
    constants[11].i = eff_pt;
    constants[12].i = pad_left;
    constants[13].i = pad_top;
    constants[14].i = valid_end_x;
    constants[15].i = valid_end_y;
    constants[16].i = kernel_w;
    constants[17].i = kernel_h;
    constants[18].i = stride_w;
    constants[19].i = stride_h;

    const Pipeline* pipeline = elempack == 4 ? pipeline_pooling_pack4 : pipeline_pooling;
    if (!pipeline)
        return -1;

    cmd.record_pipeline(pipeline, bindings, constants, top_blob);

    return 0;
}

} // namespace ncnn
