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
static void slice_copy_lane(const unsigned char* ptr, unsigned char* outptr, int size, size_t elemsize, size_t stride)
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
    const size_t lane_size = elemsize / elempack;
    const int packn = csrr_vlenb() / lane_size;
    int extent = d;
    if (positive_axis == 0)
        extent = (dims == 1 ? w : dims == 2 ? h : channels) * elempack;
    else if (positive_axis == dims - 1)
        extent = w;
    else if (positive_axis == dims - 2)
        extent = h;
    const int* slices_ptr = slices;
    const int* indices_ptr = indices;

    int q = 0;
    for (size_t i = 0; i < top_blobs.size(); i++)
    {
        int slice;
        if (indices_ptr)
        {
            int end = extent;
            if (i + 1 < top_blobs.size())
                end = indices_ptr[i] < 0 ? extent + indices_ptr[i] : indices_ptr[i];
            slice = end - q;
        }
        else
        {
            slice = slices_ptr[i];
            if (slice == -233)
                slice = static_cast<int>((extent - q) / (top_blobs.size() - i));
        }

        if (slice <= 0)
            return -100;

        Mat& top_blob = top_blobs[i];
        if (positive_axis == 0)
        {
            const int out_elempack = opt.use_packing_layout && (dims == 1 || elempack > 1) && packn > 1 && slice % packn == 0 ? packn : 1;
            const size_t out_elemsize = lane_size * out_elempack;
            const int outsize = slice / out_elempack;
            if (dims == 1)
            {
                top_blob.create(outsize, out_elemsize, out_elempack, opt.blob_allocator);
                if (top_blob.empty())
                    return -100;

                const unsigned char* ptr = (const unsigned char*)bottom_blob + q * lane_size;
                memcpy(top_blob.data, ptr, slice * lane_size);
            }
            else if (elempack != out_elempack && q % elempack == 0 && slice % elempack == 0)
            {
                Mat bottom_blob_sliced = dims == 2 ? bottom_blob.row_range(q / elempack, slice / elempack) : bottom_blob.channel_range(q / elempack, slice / elempack);
                convert_packing(bottom_blob_sliced, top_blob, out_elempack, opt);
                if (top_blob.empty())
                    return -100;
            }
            else
            {
                if (dims == 2)
                    top_blob.create(w, outsize, out_elemsize, out_elempack, opt.blob_allocator);
                if (dims == 3)
                    top_blob.create(w, h, outsize, out_elemsize, out_elempack, opt.blob_allocator);
                if (dims == 4)
                    top_blob.create(w, h, d, outsize, out_elemsize, out_elempack, opt.blob_allocator);
                if (top_blob.empty())
                    return -100;

                const int size = dims == 2 ? w : w * h * d;
                const size_t src_step = dims == 2 ? w * elemsize : bottom_blob.cstep * elemsize;
                const size_t dst_step = dims == 2 ? w * out_elemsize : top_blob.cstep * out_elemsize;
                const unsigned char* ptr = bottom_blob;
                unsigned char* outptr = top_blob;
                if (elempack == out_elempack && q % elempack == 0 && src_step == dst_step)
                {
                    memcpy(outptr, ptr + q / elempack * src_step, outsize * dst_step);
                }
                else
                {
                    #pragma omp parallel for num_threads(opt.num_threads)
                    for (int p = 0; p < outsize; p++)
                    {
                        const int channel = q + p * out_elempack;
                        const int lane = channel % elempack;
                        const unsigned char* sptr = ptr + channel / elempack * src_step + lane * lane_size;
                        unsigned char* dptr = outptr + p * dst_step;
                        if (out_elempack == 1)
                        {
                            slice_copy_lane(sptr, dptr, size, lane_size, elemsize);
                        }
                        else if (elempack == out_elempack && lane != 0)
                        {
                            const size_t first = (elempack - lane) * lane_size;
                            const unsigned char* sptr1 = sptr + src_step - lane * lane_size;
                            for (int j = 0; j < size; j++)
                            {
                                memcpy(dptr, sptr, first);
                                memcpy(dptr + first, sptr1, out_elemsize - first);
                                dptr += out_elemsize;
                                sptr += elemsize;
                                sptr1 += elemsize;
                            }
                        }
                        else
                        {
                            for (int k = 0; k < out_elempack; k++)
                            {
                                const int srck = channel + k;
                                const unsigned char* src = ptr + srck / elempack * src_step + srck % elempack * lane_size;
                                for (int j = 0; j < size; j++)
                                    memcpy(dptr + j * out_elemsize + k * lane_size, src + j * elemsize, lane_size);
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

            const int inner = positive_axis == dims - 1 ? 1 : positive_axis == dims - 2 ? w : w * h;
            const int outer = w * h * d / (extent * inner);
            const int out_outer = dims == 2 ? h : channels;
            const int count = dims == 2 ? 1 : outer;
            const size_t src_step = dims == 2 ? w * elemsize : bottom_blob.cstep * elemsize;
            const size_t dst_step = dims == 2 ? outw * elemsize : top_blob.cstep * elemsize;
            const unsigned char* ptr = bottom_blob;
            unsigned char* outptr = top_blob;
            const size_t bytes = (size_t)slice * inner * elemsize;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < out_outer; p++)
            {
                const unsigned char* sptr = ptr + p * src_step + (size_t)q * inner * elemsize;
                unsigned char* dptr = outptr + p * dst_step;
                for (int j = 0; j < count; j++)
                {
                    memcpy(dptr, sptr, bytes);
                    sptr += (size_t)extent * inner * elemsize;
                    dptr += bytes;
                }
            }
        }
        q += slice;
    }

    return 0;
#endif // __riscv_vector
}

} // namespace ncnn
