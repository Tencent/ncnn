// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_riscv.h"

#include <vector>

#include "cpu.h"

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

int Slice_riscv::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& bottom_blob = bottom_blobs[0];
    const int elempack = bottom_blob.elempack;
    const int dims = bottom_blob.dims;
    const int positive_axis = axis < 0 ? dims + axis : axis;

    if (elempack == 1)
        return Slice::forward(bottom_blobs, top_blobs, opt);

    // slicing only moves bytes, so a packed blob can stay packed as long as
    // every cut along the packed axis falls on an elempack boundary
    if ((dims == 3 || dims == 4) && positive_axis == 0)
    {
        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int d = bottom_blob.d;
        const int channels = bottom_blob.c * elempack;
        const size_t elemsize = bottom_blob.elemsize;
        const int* slices_ptr = slices;
        const int* indices_ptr = indices;

        std::vector<int> slice_sizes(top_blobs.size());
        int q = 0;
        bool pack_aligned = true;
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

            slice_sizes[i] = slice;
            if (slice % elempack != 0)
                pack_aligned = false;
            q += slice;
        }

        if (pack_aligned)
        {
            q = 0;
            for (size_t i = 0; i < top_blobs.size(); i++)
            {
                const int slice = slice_sizes[i];
                Mat& top_blob = top_blobs[i];
                top_blob.create(w, h, d, slice / elempack, elemsize, elempack, opt.blob_allocator);
                if (top_blob.empty())
                    return -100;

                top_blob.dims = dims;

                const int out_c = slice / elempack;
                const unsigned char* ptr = bottom_blob.channel(q / elempack);
                unsigned char* outptr = top_blob;
                memcpy(outptr, ptr, top_blob.cstep * out_c * elemsize);

                q += slice;
            }

            return 0;
        }
    }

    // other axes, or cuts that split a pack: unpack once and use the reference
    // implementation instead of duplicating every axis here
    Mat bottom_blob_unpacked;
    convert_packing(bottom_blob, bottom_blob_unpacked, 1, opt);
    if (bottom_blob_unpacked.empty())
        return -100;

    std::vector<Mat> bottom_unpacked_blobs(1);
    bottom_unpacked_blobs[0] = bottom_blob_unpacked;
    return Slice::forward(bottom_unpacked_blobs, top_blobs, opt);
}

} // namespace ncnn
