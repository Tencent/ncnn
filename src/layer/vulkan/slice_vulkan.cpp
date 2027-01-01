// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_vulkan.h"

#include "layer_shader_type.h"

#include <utility>

namespace ncnn {

Slice_vulkan::Slice_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    pipeline_slice[0] = 0;
    pipeline_slice[1] = 0;
    pipeline_slice_pack4[0] = 0;
    pipeline_slice_pack4[1] = 0;
    pipeline_slice_pack1to4[0] = 0;
    pipeline_slice_pack1to4[1] = 0;
}

int Slice_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations(1 + 12, vk_specialization_type());
    specializations[0].i = axis;
    for (int i = 1; i < 13; i++) specializations[i].i = 0;

    Mat local_size_xyz(4, 4, 4, (void*)0);

    pipeline_slice[0] = new Pipeline(vkdev);
    pipeline_slice[0]->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_slice[0]->create(LayerShaderType::slice, opt, specializations);

    pipeline_slice_pack4[0] = new Pipeline(vkdev);
    pipeline_slice_pack4[0]->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_slice_pack4[0]->create(LayerShaderType::slice_pack4, opt, specializations);

    pipeline_slice_pack1to4[0] = new Pipeline(vkdev);
    pipeline_slice_pack1to4[0]->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_slice_pack1to4[0]->create(LayerShaderType::slice_pack1to4, opt, specializations);

    const bool use_slice_fused = resolve_vulkan_variant_mode(opt.use_vulkan_fused_ops, "NCNN_VULKAN_ENABLE_SLICE_FUSED", "NCNN_VULKAN_DISABLE_SLICE_FUSED");
    if (use_slice_fused)
    {
        std::unique_ptr<Pipeline> pipeline(new Pipeline(vkdev));
        pipeline->set_optimal_local_size_xyz(local_size_xyz);

        int ret = pipeline->create(LayerShaderType::slice_pack4to1, opt, specializations);
        if (ret != 0)
        {
            pipeline.reset();
            return ret;
        }

        pipeline_slice_pack4to1 = std::move(pipeline);
    }
    else
    {
        pipeline_slice_pack4to1.reset();
    }

    return 0;
}

int Slice_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_slice[0];
    delete pipeline_slice[1];
    pipeline_slice[0] = 0;
    pipeline_slice[1] = 0;

    delete pipeline_slice_pack4[0];
    delete pipeline_slice_pack4[1];
    pipeline_slice_pack4[0] = 0;
    pipeline_slice_pack4[1] = 0;

    delete pipeline_slice_pack1to4[0];
    delete pipeline_slice_pack1to4[1];
    pipeline_slice_pack1to4[0] = 0;
    pipeline_slice_pack1to4[1] = 0;

    pipeline_slice_pack4to1.reset();

    return 0;
}

int Slice_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    const VkMat& bottom_blob = bottom_blobs[0];
    int dims = bottom_blob.dims;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;
    const int* slices_ptr = slices;
    const int* indices_ptr = indices;
    int positive_axis = axis < 0 ? dims + axis : axis;

    if (dims == 1) // positive_axis == 0
    {
        // slice vector
        int w = bottom_blob.w * elempack;
        std::vector<int> slice_lens;
        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = w - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? w + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((w - q) / (top_blobs.size() - i));
                }
            }

            if (top_blobs.size() == 1 && slice == w)
            {
                top_blobs[i] = bottom_blob;
                return 0;
            }
            slice_lens.push_back(slice);

            int out_elempack = slice % 4 == 0 ? 4 : 1;
            size_t out_elemsize = elemsize / elempack * out_elempack;

            VkMat& top_blob = top_blobs[i];
            top_blob.create(slice / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        // Produce every output directly from the original input without a full-input
        // pack/unpack roundtrip. Only an unaligned pack4->pack4 slice (offset % 4 != 0)
        // lazily unpacks a shared pack1 view used solely for such unaligned outputs.
        VkMat bottom_blob_unpacked;
        int scalar_offset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            const VkMat& top_blob = top_blobs[i];
            const int slice_len = slice_lens[i];

            VkMat in_blob = bottom_blob;
            const Pipeline* pipeline = 0;
            int push_offset = scalar_offset;

            const bool in_p4 = (elempack == 4);
            const bool out_p4 = (top_blob.elempack == 4);

            if (!in_p4 && !out_p4)
                pipeline = pipeline_slice[0];
            else if (!in_p4 && out_p4)
                pipeline = pipeline_slice_pack1to4[0];
            else if (in_p4 && !out_p4)
            {
                if (pipeline_slice_pack4to1)
                {
                    pipeline = pipeline_slice_pack4to1.get();
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice[0];
                }
            }
            else
            {
                if ((scalar_offset & 3) == 0)
                {
                    pipeline = pipeline_slice_pack4[0];
                    push_offset = scalar_offset / 4;
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice_pack1to4[0];
                }
            }

            if (!pipeline)
                return -1;

            std::vector<VkMat> bindings(2);
            bindings[0] = in_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = in_blob.dims;
            constants[1].i = in_blob.w;
            constants[2].i = in_blob.h;
            constants[3].i = in_blob.d;
            constants[4].i = in_blob.c;
            constants[5].i = in_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = push_offset;

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            scalar_offset += slice_len;
        }

        return 0;
    }

    if (dims == 2 && positive_axis == 0)
    {
        // slice image height
        int w = bottom_blob.w;
        int h = bottom_blob.h * elempack;

        std::vector<int> slice_lens;
        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = h - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? h + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((h - q) / (top_blobs.size() - i));
                }
            }

            if (top_blobs.size() == 1 && slice == h )
            {
                top_blobs[i] = bottom_blob;
                return 0;
            }
            slice_lens.push_back(slice);

            int out_elempack = slice % 4 == 0 ? 4 : 1;
            size_t out_elemsize = elemsize / elempack * out_elempack;

            VkMat& top_blob = top_blobs[i];
            top_blob.create(w, slice / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        // Produce every output directly from the original input without a full-input
        // pack/unpack roundtrip. Only an unaligned pack4->pack4 slice (offset % 4 != 0)
        // lazily unpacks a shared pack1 view used solely for such unaligned outputs.
        VkMat bottom_blob_unpacked;
        int scalar_offset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            const VkMat& top_blob = top_blobs[i];
            const int slice_len = slice_lens[i];

            VkMat in_blob = bottom_blob;
            const Pipeline* pipeline = 0;
            int push_offset = scalar_offset;

            const bool in_p4 = (elempack == 4);
            const bool out_p4 = (top_blob.elempack == 4);

            if (!in_p4 && !out_p4)
                pipeline = pipeline_slice[0];
            else if (!in_p4 && out_p4)
                pipeline = pipeline_slice_pack1to4[0];
            else if (in_p4 && !out_p4)
            {
                if (pipeline_slice_pack4to1)
                {
                    pipeline = pipeline_slice_pack4to1.get();
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice[0];
                }
            }
            else
            {
                if ((scalar_offset & 3) == 0)
                {
                    pipeline = pipeline_slice_pack4[0];
                    push_offset = scalar_offset / 4;
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice_pack1to4[0];
                }
            }

            if (!pipeline)
                return -1;

            std::vector<VkMat> bindings(2);
            bindings[0] = in_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = in_blob.dims;
            constants[1].i = in_blob.w;
            constants[2].i = in_blob.h;
            constants[3].i = in_blob.d;
            constants[4].i = in_blob.c;
            constants[5].i = in_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = push_offset;

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            scalar_offset += slice_len;
        }

        return 0;
    }

    if (dims == 2 && positive_axis == 1)
    {
        // slice image width
        int w = bottom_blob.w;
        int h = bottom_blob.h;

        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = w - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? w + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((w - q) / (top_blobs.size() - i));
                }
            }

            VkMat& top_blob = top_blobs[i];
            top_blob.create(slice, h, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        int woffset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            VkMat& top_blob = top_blobs[i];

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = bottom_blob.dims;
            constants[1].i = bottom_blob.w;
            constants[2].i = bottom_blob.h;
            constants[3].i = bottom_blob.d;
            constants[4].i = bottom_blob.c;
            constants[5].i = bottom_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = woffset;

            const Pipeline* pipeline = elempack == 4 ? pipeline_slice_pack4[0] : pipeline_slice[0];

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            woffset += top_blob.w;
        }

        return 0;
    }

    if (dims == 3 && positive_axis == 0)
    {
        // slice dim channel
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int channels = bottom_blob.c * elempack;

        std::vector<int> slice_lens;
        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = channels - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? channels + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((channels - q) / (top_blobs.size() - i));
                }
            }

            if (top_blobs.size() == 1 && slice == channels )
            {
                top_blobs[i] = bottom_blob;
                return 0;
            }
            slice_lens.push_back(slice);

            int out_elempack = slice % 4 == 0 ? 4 : 1;
            size_t out_elemsize = elemsize / elempack * out_elempack;

            VkMat& top_blob = top_blobs[i];
            top_blob.create(w, h, slice / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        // Produce every output directly from the original input without a full-input
        // pack/unpack roundtrip. Only an unaligned pack4->pack4 slice (offset % 4 != 0)
        // lazily unpacks a shared pack1 view used solely for such unaligned outputs.
        VkMat bottom_blob_unpacked;
        int scalar_offset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            const VkMat& top_blob = top_blobs[i];
            const int slice_len = slice_lens[i];

            VkMat in_blob = bottom_blob;
            const Pipeline* pipeline = 0;
            int push_offset = scalar_offset;

            const bool in_p4 = (elempack == 4);
            const bool out_p4 = (top_blob.elempack == 4);

            if (!in_p4 && !out_p4)
                pipeline = pipeline_slice[0];
            else if (!in_p4 && out_p4)
                pipeline = pipeline_slice_pack1to4[0];
            else if (in_p4 && !out_p4)
            {
                if (pipeline_slice_pack4to1)
                {
                    pipeline = pipeline_slice_pack4to1.get();
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice[0];
                }
            }
            else
            {
                if ((scalar_offset & 3) == 0)
                {
                    pipeline = pipeline_slice_pack4[0];
                    push_offset = scalar_offset / 4;
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice_pack1to4[0];
                }
            }

            if (!pipeline)
                return -1;

            std::vector<VkMat> bindings(2);
            bindings[0] = in_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = in_blob.dims;
            constants[1].i = in_blob.w;
            constants[2].i = in_blob.h;
            constants[3].i = in_blob.d;
            constants[4].i = in_blob.c;
            constants[5].i = in_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = push_offset;

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            scalar_offset += slice_len;
        }

        return 0;
    }

    if (dims == 3 && positive_axis == 1)
    {
        // slice dim height
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int channels = bottom_blob.c;

        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = h - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? h + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((h - q) / (top_blobs.size() - i));
                }
            }

            VkMat& top_blob = top_blobs[i];
            top_blob.create(w, slice, channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        int hoffset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            VkMat& top_blob = top_blobs[i];

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = bottom_blob.dims;
            constants[1].i = bottom_blob.w;
            constants[2].i = bottom_blob.h;
            constants[3].i = bottom_blob.d;
            constants[4].i = bottom_blob.c;
            constants[5].i = bottom_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = hoffset;

            const Pipeline* pipeline = elempack == 4 ? pipeline_slice_pack4[0] : pipeline_slice[0];

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            hoffset += top_blob.h;
        }

        return 0;
    }

    if (dims == 3 && positive_axis == 2)
    {
        // slice dim width
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int channels = bottom_blob.c;

        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = w - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? w + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((w - q) / (top_blobs.size() - i));
                }
            }

            VkMat& top_blob = top_blobs[i];
            top_blob.create(slice, h, channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        int woffset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            VkMat& top_blob = top_blobs[i];

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = bottom_blob.dims;
            constants[1].i = bottom_blob.w;
            constants[2].i = bottom_blob.h;
            constants[3].i = bottom_blob.d;
            constants[4].i = bottom_blob.c;
            constants[5].i = bottom_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = woffset;

            const Pipeline* pipeline = elempack == 4 ? pipeline_slice_pack4[0] : pipeline_slice[0];

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            woffset += top_blob.w;
        }

        return 0;
    }

    if (dims == 4 && positive_axis == 0)
    {
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int d = bottom_blob.d;
        int channels = bottom_blob.c * elempack;

        std::vector<int> slice_lens;
        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = channels - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? channels + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((channels - q) / (top_blobs.size() - i));
                }
            }

            if (top_blobs.size() == 1 && slice == channels )
            {
                top_blobs[i] = bottom_blob;
                return 0;
            }
            slice_lens.push_back(slice);

            int out_elempack = slice % 4 == 0 ? 4 : 1;
            size_t out_elemsize = elemsize / elempack * out_elempack;

            VkMat& top_blob = top_blobs[i];
            top_blob.create(w, h, d, slice / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        // Produce every output directly from the original input without a full-input
        // pack/unpack roundtrip. Only an unaligned pack4->pack4 slice (offset % 4 != 0)
        // lazily unpacks a shared pack1 view used solely for such unaligned outputs.
        VkMat bottom_blob_unpacked;
        int scalar_offset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            const VkMat& top_blob = top_blobs[i];
            const int slice_len = slice_lens[i];

            VkMat in_blob = bottom_blob;
            const Pipeline* pipeline = 0;
            int push_offset = scalar_offset;

            const bool in_p4 = (elempack == 4);
            const bool out_p4 = (top_blob.elempack == 4);

            if (!in_p4 && !out_p4)
                pipeline = pipeline_slice[0];
            else if (!in_p4 && out_p4)
                pipeline = pipeline_slice_pack1to4[0];
            else if (in_p4 && !out_p4)
            {
                if (pipeline_slice_pack4to1)
                {
                    pipeline = pipeline_slice_pack4to1.get();
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice[0];
                }
            }
            else
            {
                if ((scalar_offset & 3) == 0)
                {
                    pipeline = pipeline_slice_pack4[0];
                    push_offset = scalar_offset / 4;
                }
                else
                {
                    if (bottom_blob_unpacked.empty())
                    {
                        Option opt_pack1 = opt;
                        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;
                        vkdev->convert_packing(bottom_blob, bottom_blob_unpacked, 1, cmd, opt_pack1);
                        if (bottom_blob_unpacked.empty())
                            return -100;
                    }
                    in_blob = bottom_blob_unpacked;
                    pipeline = pipeline_slice_pack1to4[0];
                }
            }

            if (!pipeline)
                return -1;

            std::vector<VkMat> bindings(2);
            bindings[0] = in_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = in_blob.dims;
            constants[1].i = in_blob.w;
            constants[2].i = in_blob.h;
            constants[3].i = in_blob.d;
            constants[4].i = in_blob.c;
            constants[5].i = in_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = push_offset;

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            scalar_offset += slice_len;
        }

        return 0;
    }

    if (dims == 4 && positive_axis == 1)
    {
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int d = bottom_blob.d;
        int channels = bottom_blob.c;

        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = d - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? d + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((d - q) / (top_blobs.size() - i));
                }
            }

            VkMat& top_blob = top_blobs[i];
            top_blob.create(w, h, slice, channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        int doffset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            VkMat& top_blob = top_blobs[i];

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = bottom_blob.dims;
            constants[1].i = bottom_blob.w;
            constants[2].i = bottom_blob.h;
            constants[3].i = bottom_blob.d;
            constants[4].i = bottom_blob.c;
            constants[5].i = bottom_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = doffset;

            const Pipeline* pipeline = elempack == 4 ? pipeline_slice_pack4[0] : pipeline_slice[0];

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            doffset += top_blob.d;
        }

        return 0;
    }

    if (dims == 4 && positive_axis == 2)
    {
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int d = bottom_blob.d;
        int channels = bottom_blob.c;

        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = h - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? h + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((h - q) / (top_blobs.size() - i));
                }
            }

            VkMat& top_blob = top_blobs[i];
            top_blob.create(w, slice, d, channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        int hoffset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            VkMat& top_blob = top_blobs[i];

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = bottom_blob.dims;
            constants[1].i = bottom_blob.w;
            constants[2].i = bottom_blob.h;
            constants[3].i = bottom_blob.d;
            constants[4].i = bottom_blob.c;
            constants[5].i = bottom_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = hoffset;

            const Pipeline* pipeline = elempack == 4 ? pipeline_slice_pack4[0] : pipeline_slice[0];

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            hoffset += top_blob.h;
        }

        return 0;
    }

    if (dims == 4 && positive_axis == 3)
    {
        int w = bottom_blob.w;
        int h = bottom_blob.h;
        int d = bottom_blob.d;
        int channels = bottom_blob.c;

        int q = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            int slice;
            if (indices_ptr)
            {
                if (i == top_blobs.size() - 1)
                {
                    slice = w - q;
                }
                else
                {
                    int indice = indices_ptr[i];
                    int positive_indice = indice < 0 ? w + indice : indice;
                    slice = positive_indice - q;
                }
            }
            else
            {
                slice = slices_ptr[i];
                if (slice == -233)
                {
                    slice = static_cast<int>((w - q) / (top_blobs.size() - i));
                }
            }

            VkMat& top_blob = top_blobs[i];
            top_blob.create(slice, h, d, channels, elemsize, elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            q += slice;
        }

        int woffset = 0;
        for (size_t i = 0; i < top_blobs.size(); i++)
        {
            VkMat& top_blob = top_blobs[i];

            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].i = bottom_blob.dims;
            constants[1].i = bottom_blob.w;
            constants[2].i = bottom_blob.h;
            constants[3].i = bottom_blob.d;
            constants[4].i = bottom_blob.c;
            constants[5].i = bottom_blob.cstep;
            constants[6].i = top_blob.dims;
            constants[7].i = top_blob.w;
            constants[8].i = top_blob.h;
            constants[9].i = top_blob.d;
            constants[10].i = top_blob.c;
            constants[11].i = top_blob.cstep;
            constants[12].i = woffset;

            const Pipeline* pipeline = elempack == 4 ? pipeline_slice_pack4[0] : pipeline_slice[0];

            cmd.record_pipeline(pipeline, bindings, constants, top_blob);

            woffset += top_blob.w;
        }

        return 0;
    }

    return 0;
}

} // namespace ncnn
