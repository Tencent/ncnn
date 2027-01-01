// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "crop_vulkan.h"

#include "layer_shader_type.h"
#include "layer_type.h"

#include <utility>

namespace ncnn {

Crop_vulkan::Crop_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_crop = 0;
    pipeline_crop_pack4 = 0;
    pipeline_crop_pack1to4 = 0;
    pipeline_crop_pack4to1 = 0;
}

int Crop_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations(1 + 12, vk_specialization_type());
    specializations[0].i = 0; // bugihfa unused by crop shaders
    for (int i = 1; i < 13; i++) specializations[i].i = 0;

    Mat local_size_xyz(4, 4, 4, (void*)0);

    pipeline_crop = new Pipeline(vkdev);
    pipeline_crop->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_crop->create(LayerShaderType::crop, opt, specializations);

    pipeline_crop_pack4 = new Pipeline(vkdev);
    pipeline_crop_pack4->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_crop_pack4->create(LayerShaderType::crop_pack4, opt, specializations);

    pipeline_crop_pack1to4 = new Pipeline(vkdev);
    pipeline_crop_pack1to4->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_crop_pack1to4->create(LayerShaderType::crop_pack1to4, opt, specializations);

    pipeline_crop_pack4to1 = new Pipeline(vkdev);
    pipeline_crop_pack4to1->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_crop_pack4to1->create(LayerShaderType::crop_pack4to1, opt, specializations);

    const bool use_crop_fused = resolve_vulkan_variant_mode(opt.use_vulkan_fused_ops, "NCNN_VULKAN_ENABLE_CROP_FUSED", "NCNN_VULKAN_DISABLE_CROP_FUSED");
    if (use_crop_fused)
    {
        std::unique_ptr<Pipeline> pipeline(new Pipeline(vkdev));
        pipeline->set_optimal_local_size_xyz(local_size_xyz);

        int ret = pipeline->create(LayerShaderType::crop_pack4_shift, opt, specializations);
        if (ret != 0)
        {
            pipeline.reset();
            return ret;
        }

        pipeline_crop_pack4_shift = std::move(pipeline);
    }
    else
    {
        pipeline_crop_pack4_shift.reset();
    }

    return 0;
}

int Crop_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_crop;
    pipeline_crop = 0;

    delete pipeline_crop_pack4;
    pipeline_crop_pack4 = 0;

    delete pipeline_crop_pack1to4;
    pipeline_crop_pack1to4 = 0;

    delete pipeline_crop_pack4to1;
    pipeline_crop_pack4to1 = 0;

    pipeline_crop_pack4_shift.reset();

    return 0;
}

int Crop_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    int dims = bottom_blob.dims;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    int _woffset, _hoffset, _doffset, _coffset;
    int _outw, _outh, _outd, _outc;
    if (!starts_expr.empty() && !ends_expr.empty())
    {
        std::vector<Mat> bottom_blob_shapes(1);
        bottom_blob_shapes[0] = bottom_blob.shape();
        eval_crop_expr(bottom_blob_shapes, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
    }
    else
    {
        resolve_crop_roi(bottom_blob.shape(), _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
    }

    int offset_elempack;
    int out_elempack;

    if (dims == 1)
    {
        if (_woffset == 0 && _outw == bottom_blob.w * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _woffset == 0 ? elempack : _woffset % 4 == 0 ? 4 : 1;
        out_elempack = _outw % 4 == 0 ? 4 : 1;
    }
    else if (dims == 2)
    {
        if (_woffset == 0 && _hoffset == 0 && _outw == bottom_blob.w && _outh == bottom_blob.h * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _hoffset == 0 ? elempack : _hoffset % 4 == 0 ? 4 : 1;
        out_elempack = _outh % 4 == 0 ? 4 : 1;
    }
    else if (dims == 3)
    {
        if (_woffset == 0 && _hoffset == 0 && _coffset == 0 && _outw == bottom_blob.w && _outh == bottom_blob.h && _outc == bottom_blob.c * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _coffset == 0 ? elempack : _coffset % 4 == 0 ? 4 : 1;
        out_elempack = _outc % 4 == 0 ? 4 : 1;
    }
    else // if (dims == 4)
    {
        if (_woffset == 0 && _hoffset == 0 && _doffset == 0 && _coffset == 0 && _outw == bottom_blob.w && _outh == bottom_blob.h && _outd == bottom_blob.d && _outc == bottom_blob.c * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _coffset == 0 ? elempack : _coffset % 4 == 0 ? 4 : 1;
        out_elempack = _outc % 4 == 0 ? 4 : 1;
    }

    offset_elempack = std::min(offset_elempack, elempack);

    size_t out_elemsize = elemsize / elempack * out_elempack;


    if (dims == 1)
    {
        top_blob.create(_outw / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else if (dims == 2)
    {
        top_blob.create(_outw, _outh / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else if (dims == 3)
    {
        top_blob.create(_outw, _outh, _outc / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else // if (dims == 4)
    {
        top_blob.create(_outw, _outh, _outd, _outc / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    if (top_blob.empty())
        return -100;

    VkMat bottom_blob_unpacked = bottom_blob;
    if (elempack == 4 && out_elempack == 4 && offset_elempack == 1 && !pipeline_crop_pack4_shift)
    {
        Option opt_pack1 = opt;
        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
        if (bottom_blob_unpacked.empty())
            return -100;
    }

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_blob_unpacked;
    bindings[1] = top_blob;

    std::vector<vk_constant_type> constants(16);
    constants[0].i = bottom_blob_unpacked.dims;
    constants[1].i = bottom_blob_unpacked.w;
    constants[2].i = bottom_blob_unpacked.h;
    constants[3].i = bottom_blob_unpacked.d;
    constants[4].i = bottom_blob_unpacked.c;
    constants[5].i = bottom_blob_unpacked.cstep;
    constants[6].i = top_blob.dims;
    constants[7].i = top_blob.w;
    constants[8].i = top_blob.h;
    constants[9].i = top_blob.d;
    constants[10].i = top_blob.c;
    constants[11].i = top_blob.cstep;
    constants[12].i = _woffset;
    constants[13].i = _hoffset;
    constants[14].i = _doffset;
    constants[15].i = _coffset;

    // Direct single-pass reads from original input for all pack/offset combinations
    const Pipeline* pipeline = 0;
    if (elempack == 1 && out_elempack == 1)
        pipeline = pipeline_crop;
    else if (elempack == 1 && out_elempack == 4)
        pipeline = pipeline_crop_pack1to4;
    else if (elempack == 4 && out_elempack == 1)
        pipeline = pipeline_crop_pack4to1;
    else if (elempack == 4 && out_elempack == 4)
    {
        if (offset_elempack == 4)
            pipeline = pipeline_crop_pack4;
        else if (pipeline_crop_pack4_shift)
            pipeline = pipeline_crop_pack4_shift.get();
        else
            pipeline = pipeline_crop_pack1to4;
    }
    else
        return -1;

    if (!pipeline)
        return -1;

    cmd.record_pipeline(pipeline, bindings, constants, top_blob);

    return 0;
}

int Crop_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    const VkMat& bottom_blob = bottom_blobs[0];
    const VkMat& reference_blob = bottom_blobs[1];
    VkMat& top_blob = top_blobs[0];

    int dims = bottom_blob.dims;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    int _woffset, _hoffset, _doffset, _coffset;
    int _outw, _outh, _outd, _outc;
    if (!starts_expr.empty() && !ends_expr.empty())
    {
        std::vector<Mat> bottom_blob_shapes(bottom_blobs.size());
        for (size_t i = 0; i < bottom_blobs.size(); i++)
        {
            bottom_blob_shapes[i] = bottom_blobs[i].shape();
        }
        eval_crop_expr(bottom_blob_shapes, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
    }
    else if (woffset == -233)
    {
        resolve_crop_roi(bottom_blob.shape(), (const int*)reference_blob.mapped(), _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
    }
    else
    {
        resolve_crop_roi(bottom_blob.shape(), reference_blob.shape(), _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
    }

    int offset_elempack;
    int out_elempack;

    if (dims == 1)
    {
        if (_woffset == 0 && _outw == bottom_blob.w * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _woffset == 0 ? elempack : _woffset % 4 == 0 ? 4 : 1;
        out_elempack = _outw % 4 == 0 ? 4 : 1;
    }
    else if (dims == 2)
    {
        if (_woffset == 0 && _hoffset == 0 && _outw == bottom_blob.w && _outh == bottom_blob.h * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _hoffset == 0 ? elempack : _hoffset % 4 == 0 ? 4 : 1;
        out_elempack = _outh % 4 == 0 ? 4 : 1;
    }
    else if (dims == 3)
    {
        if (_woffset == 0 && _hoffset == 0 && _coffset == 0 && _outw == bottom_blob.w && _outh == bottom_blob.h && _outc == bottom_blob.c * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _coffset == 0 ? elempack : _coffset % 4 == 0 ? 4 : 1;
        out_elempack = _outc % 4 == 0 ? 4 : 1;
    }
    else // if (dims == 4)
    {
        if (_woffset == 0 && _hoffset == 0 && _doffset == 0 && _coffset == 0 && _outw == bottom_blob.w && _outh == bottom_blob.h && _outd == bottom_blob.d && _outc == bottom_blob.c * elempack)
        {
            top_blob = bottom_blob;
            return 0;
        }

        offset_elempack = _coffset == 0 ? elempack : _coffset % 4 == 0 ? 4 : 1;
        out_elempack = _outc % 4 == 0 ? 4 : 1;
    }

    offset_elempack = std::min(offset_elempack, elempack);

    size_t out_elemsize = elemsize / elempack * out_elempack;


    if (dims == 1)
    {
        top_blob.create(_outw / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else if (dims == 2)
    {
        top_blob.create(_outw, _outh / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else if (dims == 3)
    {
        top_blob.create(_outw, _outh, _outc / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else // if (dims == 4)
    {
        top_blob.create(_outw, _outh, _outd, _outc / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    if (top_blob.empty())
        return -100;

    VkMat bottom_blob_unpacked = bottom_blob;
    if (elempack == 4 && out_elempack == 4 && offset_elempack == 1 && !pipeline_crop_pack4_shift)
    {
        Option opt_pack1 = opt;
        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
        if (bottom_blob_unpacked.empty())
            return -100;
    }

    std::vector<VkMat> bindings(2);
    bindings[0] = bottom_blob_unpacked;
    bindings[1] = top_blob;

    std::vector<vk_constant_type> constants(16);
    constants[0].i = bottom_blob_unpacked.dims;
    constants[1].i = bottom_blob_unpacked.w;
    constants[2].i = bottom_blob_unpacked.h;
    constants[3].i = bottom_blob_unpacked.d;
    constants[4].i = bottom_blob_unpacked.c;
    constants[5].i = bottom_blob_unpacked.cstep;
    constants[6].i = top_blob.dims;
    constants[7].i = top_blob.w;
    constants[8].i = top_blob.h;
    constants[9].i = top_blob.d;
    constants[10].i = top_blob.c;
    constants[11].i = top_blob.cstep;
    constants[12].i = _woffset;
    constants[13].i = _hoffset;
    constants[14].i = _doffset;
    constants[15].i = _coffset;

    // Direct single-pass reads from original input for all pack/offset combinations
    const Pipeline* pipeline = 0;
    if (elempack == 1 && out_elempack == 1)
        pipeline = pipeline_crop;
    else if (elempack == 1 && out_elempack == 4)
        pipeline = pipeline_crop_pack1to4;
    else if (elempack == 4 && out_elempack == 1)
        pipeline = pipeline_crop_pack4to1;
    else if (elempack == 4 && out_elempack == 4)
    {
        if (offset_elempack == 4)
            pipeline = pipeline_crop_pack4;
        else if (pipeline_crop_pack4_shift)
            pipeline = pipeline_crop_pack4_shift.get();
        else
            pipeline = pipeline_crop_pack1to4;
    }
    else
        return -1;

    if (!pipeline)
        return -1;

    cmd.record_pipeline(pipeline, bindings, constants, top_blob);

    return 0;
}

} // namespace ncnn
