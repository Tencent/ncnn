// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_riscv.h"

#include "cpu.h"
#include "riscv_usability.h"

namespace ncnn {

Slice_riscv::Slice_riscv()
{
#if __riscv_vector
    support_packing = true;
#endif // __riscv_vector
#if NCNN_ZFH
#if __riscv_vector
    support_fp16_storage = cpu_support_riscv_zvfh();
#else
    support_fp16_storage = cpu_support_riscv_zfh();
#endif
#endif
#if NCNN_BF16
    support_bf16_storage = true;
#endif
}

#if __riscv_vector
static void slice_copy_pack1(const unsigned char* ptr, unsigned char* outptr, int size, size_t elemsize, size_t stride)
{
    if (elemsize == 1)
    {
        while (size > 0)
        {
            size_t vl = __riscv_vsetvl_e8m4(size);
            __riscv_vse8_v_u8m4(outptr, __riscv_vlse8_v_u8m4(ptr, stride, vl), vl);
            ptr += vl * stride;
            outptr += vl;
            size -= vl;
        }
        return;
    }

    if (elemsize == 2)
    {
        while (size > 0)
        {
            size_t vl = __riscv_vsetvl_e16m4(size);
            __riscv_vse16_v_u16m4((unsigned short*)outptr, __riscv_vlse16_v_u16m4((const unsigned short*)ptr, stride, vl), vl);
            ptr += vl * stride;
            outptr += vl * 2;
            size -= vl;
        }
        return;
    }

    if (elemsize == 4)
    {
        while (size > 0)
        {
            size_t vl = __riscv_vsetvl_e32m4(size);
            __riscv_vse32_v_u32m4((unsigned int*)outptr, __riscv_vlse32_v_u32m4((const unsigned int*)ptr, stride, vl), vl);
            ptr += vl * stride;
            outptr += vl * 4;
            size -= vl;
        }
        return;
    }

    for (int i = 0; i < size; i++)
    {
        memcpy(outptr, ptr, elemsize);
        ptr += stride;
        outptr += elemsize;
    }
}
#endif // __riscv_vector

int Slice_riscv::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
#if !__riscv_vector
    return Slice::forward(bottom_blobs, top_blobs, opt);
#else
    const Mat& bottom_blob = bottom_blobs[0];
    const int dims = bottom_blob.dims;
    const int positive_axis = dims == 1 ? 0 : axis < 0 ? dims + axis : axis;
    if (positive_axis < 0 || positive_axis >= dims)
        return Slice::forward(bottom_blobs, top_blobs, opt);

    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;
    const size_t elemsize = bottom_blob.elemsize;
    const size_t elemsize1 = elemsize / elempack;
    const int packn = (elemsize1 == 1 || elemsize1 == 2 || elemsize1 == 4) ? csrr_vlenb() / elemsize1 : 1;
    int axis_size = d;
    if (positive_axis == 0)
        axis_size = (dims == 1 ? w : dims == 2 ? h : channels) * elempack;
    else if (positive_axis == dims - 1)
        axis_size = w;
    else if (positive_axis == dims - 2)
        axis_size = h;
    const int* slices_ptr = slices;
    const int* indices_ptr = indices;

    int offset = 0;
    for (size_t i = 0; i < top_blobs.size(); i++)
    {
        int slice;
        if (indices_ptr)
        {
            int end = axis_size;
            if (i + 1 < top_blobs.size())
                end = indices_ptr[i] < 0 ? axis_size + indices_ptr[i] : indices_ptr[i];
            slice = end - offset;
        }
        else
        {
            slice = slices_ptr[i];
            if (slice == -233)
                slice = static_cast<int>((axis_size - offset) / (top_blobs.size() - i));
        }

        if (slice <= 0)
            return -100;

        Mat& top_blob = top_blobs[i];

        if (dims == 1) // positive_axis == 0
        {
            const int out_elempack = opt.use_packing_layout && slice % packn == 0 ? packn : 1;
            const size_t out_elemsize = elemsize1 * out_elempack;

            top_blob.create(slice / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
            if (top_blob.empty())
                return -100;

            const unsigned char* ptr = (const unsigned char*)bottom_blob + offset * elemsize1;
            unsigned char* outptr = top_blob;
            memcpy(outptr, ptr, slice * elemsize1);

            offset += slice;
            continue;
        }

        if (positive_axis == 0)
        {
            int out_elempack = 1;
            if (opt.use_packing_layout && elempack > 1)
            {
                // unaligned int8 slices use strided loads into pack1
                if (offset % elempack == 0 || elemsize1 != 1)
                {
                    out_elempack = slice % packn == 0 ? packn : 1;
                }
            }

            const size_t out_elemsize = elemsize1 * out_elempack;
            const int out_channels = slice / out_elempack;

            if (elempack != out_elempack && offset % elempack == 0 && slice % elempack == 0)
            {
                // repack only the selected rows or channels
                Mat bottom_blob_sliced = dims == 2 ? bottom_blob.row_range(offset / elempack, slice / elempack) : bottom_blob.channel_range(offset / elempack, slice / elempack);
                convert_packing(bottom_blob_sliced, top_blob, out_elempack, opt);
                if (top_blob.empty())
                    return -100;
            }
            else
            {
                if (dims == 2)
                    top_blob.create(w, out_channels, out_elemsize, out_elempack, opt.blob_allocator);
                if (dims == 3)
                    top_blob.create(w, h, out_channels, out_elemsize, out_elempack, opt.blob_allocator);
                if (dims == 4)
                    top_blob.create(w, h, d, out_channels, out_elemsize, out_elempack, opt.blob_allocator);
                if (top_blob.empty())
                    return -100;

                const int size = dims == 2 ? w : w * h * d;
                const size_t src_stride = dims == 2 ? w * elemsize : bottom_blob.cstep * elemsize;
                const size_t dst_stride = dims == 2 ? w * out_elemsize : top_blob.cstep * out_elemsize;
                const unsigned char* ptr = bottom_blob;
                unsigned char* outptr = top_blob;
                if (elempack == out_elempack && offset % elempack == 0 && src_stride == dst_stride)
                {
                    memcpy(outptr, ptr + offset / elempack * src_stride, out_channels * dst_stride);
                }
                else
                {
                    #pragma omp parallel for num_threads(opt.num_threads)
                    for (int p = 0; p < out_channels; p++)
                    {
                        const int channel = offset + p * out_elempack;
                        const int lane = channel % elempack;
                        const unsigned char* sptr = ptr + channel / elempack * src_stride + lane * elemsize1;
                        unsigned char* dptr = outptr + p * dst_stride;
                        if (out_elempack == 1)
                        {
                            slice_copy_pack1(sptr, dptr, size, elemsize1, elemsize);
                        }
                        else
                        {
                            int k = 0;
                            while (k < out_elempack)
                            {
                                const int q = channel + k;
                                const int l = q % elempack;
                                const int lanes = std::min(elempack - l, out_elempack - k);
                                const unsigned char* sptr = ptr + q / elempack * src_stride + l * elemsize1;
                                unsigned char* outptr0 = dptr + k * elemsize1;
                                const size_t bytes = lanes * elemsize1;
                                for (int j = 0; j < size; j++)
                                {
                                    memcpy(outptr0, sptr, bytes);
                                    sptr += elemsize;
                                    outptr0 += out_elemsize;
                                }
                                k += lanes;
                            }
                        }
                    }
                }
            }
        }
        else
        {
            const int outw = positive_axis == dims - 1 ? slice : w;
            const int outh = positive_axis == dims - 2 ? slice : h;
            const int outd = dims == 4 && positive_axis == 1 ? slice : d;
            if (dims == 2)
                top_blob.create(outw, outh, elemsize, elempack, opt.blob_allocator);
            if (dims == 3)
                top_blob.create(outw, outh, channels, elemsize, elempack, opt.blob_allocator);
            if (dims == 4)
                top_blob.create(outw, outh, outd, channels, elemsize, elempack, opt.blob_allocator);
            if (top_blob.empty())
                return -100;

            const int size = positive_axis == dims - 1 ? 1 : positive_axis == dims - 2 ? w : w * h;
            const int n = dims == 2 ? 1 : w * h * d / (axis_size * size);
            const int outer_size = dims == 2 ? h : channels;
            const size_t src_stride = dims == 2 ? w * elemsize : bottom_blob.cstep * elemsize;
            const size_t dst_stride = dims == 2 ? outw * elemsize : top_blob.cstep * elemsize;
            const unsigned char* ptr = bottom_blob;
            unsigned char* outptr = top_blob;
            const size_t bytes = (size_t)slice * size * elemsize;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < outer_size; p++)
            {
                const unsigned char* sptr = ptr + p * src_stride + (size_t)offset * size * elemsize;
                unsigned char* dptr = outptr + p * dst_stride;
                for (int j = 0; j < n; j++)
                {
                    memcpy(dptr, sptr, bytes);
                    sptr += (size_t)axis_size * size * elemsize;
                    dptr += bytes;
                }
            }
        }
        offset += slice;
    }

    return 0;
#endif // __riscv_vector
}

} // namespace ncnn
