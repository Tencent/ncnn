// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "cast_mips.h"

#if __mips_msa
#if __mips_mxu2
#include "msa_mxu2.h"
#else
#include <msa.h>
#endif // __mips_mxu2
#include "mips_usability.h"
#endif // __mips_msa

namespace ncnn {

Cast_mips::Cast_mips()
{
    support_packing = true;
    support_any_packing = true;
}

int Cast_mips::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    if (type_from == type_to)
    {
        top_blob = bottom_blob;
        return 0;
    }

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    int dims = bottom_blob.dims;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;
    int batch = bottom_blob.n;

    size_t out_elemsize = elemsize;
    if (type_to == 1)
    {
        if (type_from == 3)
        {
            return Cast::forward(bottom_blob, top_blob, opt);
        }

        // float32
        out_elemsize = 4 * elempack;
    }
    else if (type_to == 2)
    {
        // float16
        out_elemsize = 2 * elempack;
    }
    else if (type_to == 3)
    {
        // int8
        out_elemsize = elempack;
    }
    else if (type_to == 4)
    {
        // bfloat16
        out_elemsize = 2 * elempack;
    }

    if (dims == 1)
        top_blob.create(w, out_elemsize, elempack, batch, opt.blob_allocator);
    else if (dims == 2)
        top_blob.create(w, h, out_elemsize, elempack, batch, opt.blob_allocator);
    else if (dims == 3)
        top_blob.create(w, h, channels, out_elemsize, elempack, batch, opt.blob_allocator);
    else if (dims == 4)
        top_blob.create(w, h, d, channels, out_elemsize, elempack, batch, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    int size = w * h * d * elempack;

    if (type_from == 1 && type_to == 2)
    {
        const int total_bc = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bc = 0; bc < total_bc; bc++)
        {
            int b = bc / channels;
            int q = bc % channels;
            const float* ptr = bottom_blob.batch(b).channel(q);
            unsigned short* outptr = top_blob.batch(b).channel(q);

            int i = 0;
#if __mips_msa
            for (; i + 7 < size; i += 8)
            {
                __builtin_prefetch(ptr + 16);
                v4f32 _p0 = (v4f32)__msa_ld_w(ptr, 0);
                v4f32 _p1 = (v4f32)__msa_ld_w(ptr + 4, 0);
                v8i16 _p = __msa_fexdo_h(_p1, _p0);
                __msa_st_h(_p, outptr, 0);

                ptr += 8;
                outptr += 8;
            }
#endif // __mips_msa
            for (; i < size; i++)
            {
                *outptr = float32_to_float16(*ptr);
                outptr++;
                ptr++;
            }
        }
    }

    if (type_from == 2 && type_to == 1)
    {
        const int total_bc = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bc = 0; bc < total_bc; bc++)
        {
            int b = bc / channels;
            int q = bc % channels;
            const unsigned short* ptr = bottom_blob.batch(b).channel(q);
            float* outptr = top_blob.batch(b).channel(q);

            int i = 0;
#if __mips_msa
            for (; i + 7 < size; i += 8)
            {
                __builtin_prefetch(ptr + 16);
                v8i16 _p = __msa_ld_h(ptr, 0);
                v4f32 _p0 = __msa_fexupr_w(_p);
                v4f32 _p1 = __msa_fexupl_w(_p);
                __msa_st_w((v4i32)_p0, outptr, 0);
                __msa_st_w((v4i32)_p1, outptr + 4, 0);

                ptr += 8;
                outptr += 8;
            }
#endif // __mips_msa
            for (; i < size; i++)
            {
                *outptr = float16_to_float32(*ptr);
                outptr++;
                ptr++;
            }
        }
    }

    if (type_from == 3 && type_to == 1)
    {
        const int total_bc = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bc = 0; bc < total_bc; bc++)
        {
            int b = bc / channels;
            int q = bc % channels;
            const signed char* ptr = bottom_blob.batch(b).channel(q);
            float* outptr = top_blob.batch(b).channel(q);

            for (int i = 0; i < size; i++)
            {
                outptr[i] = (float)ptr[i];
            }
        }
    }

    if (type_from == 4 && type_to == 1)
    {
        const int total_bc = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bc = 0; bc < total_bc; bc++)
        {
            int b = bc / channels;
            int q = bc % channels;
            const unsigned short* ptr = bottom_blob.batch(b).channel(q);
            float* outptr = top_blob.batch(b).channel(q);

            int i = 0;
#if __mips_msa
            v8i16 _zero_bf16 = __msa_fill_h(0);
            for (; i + 7 < size; i += 8)
            {
                v8i16 _p01 = __msa_ld_h(ptr, 0);
                v4f32 _p0 = (v4f32)__msa_ilvr_h(_p01, _zero_bf16);
                v4f32 _p1 = (v4f32)__msa_ilvl_h(_p01, _zero_bf16);
                __msa_st_w((v4i32)_p0, outptr, 0);
                __msa_st_w((v4i32)_p1, outptr + 4, 0);
                ptr += 8;
                outptr += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                v4f32 _p = bfloat2float_msa(ptr);
                __msa_st_w((v4i32)_p, outptr, 0);
                ptr += 4;
                outptr += 4;
            }
#endif // __mips_msa
            for (; i < size; i++)
            {
                *outptr = bfloat16_to_float32(*ptr);
                outptr++;
                ptr++;
            }
        }
    }

    if (type_from == 1 && type_to == 4)
    {
        const int total_bc = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bc = 0; bc < total_bc; bc++)
        {
            int b = bc / channels;
            int q = bc % channels;
            const float* ptr = bottom_blob.batch(b).channel(q);
            unsigned short* outptr = top_blob.batch(b).channel(q);

            int i = 0;
#if __mips_msa
            for (; i + 7 < size; i += 8)
            {
                v4f32 _p0 = (v4f32)__msa_ld_w(ptr, 0);
                v4f32 _p1 = (v4f32)__msa_ld_w(ptr + 4, 0);
                __msa_st_w(float2bfloat_msa(_p0, _p1), outptr, 0);
                ptr += 8;
                outptr += 8;
            }
            for (; i + 3 < size; i += 4)
            {
                v4f32 _p = (v4f32)__msa_ld_w(ptr, 0);
                *(int64_t*)outptr = __msa_copy_s_d((v2i64)float2bfloat_msa(_p), 0);
                ptr += 4;
                outptr += 4;
            }
#endif // __mips_msa
            for (; i < size; i++)
            {
                *outptr = float32_to_bfloat16(*ptr);
                outptr++;
                ptr++;
            }
        }
    }

    return 0;
}

} // namespace ncnn
