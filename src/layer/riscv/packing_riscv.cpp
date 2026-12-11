// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "packing_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

#include "cpu.h"

namespace ncnn {

// copy one lane across packed elements
static void packing_copy_lane(unsigned char* dst, size_t dst_step, const unsigned char* src, size_t src_step, size_t n, size_t lane_size)
{
    if (lane_size == 1)
    {
        for (size_t i = 0; i < n; i++)
        {
            *dst = *src;
            dst += dst_step;
            src += src_step;
        }
    }
    else if (lane_size == 2)
    {
        for (size_t i = 0; i < n; i++)
        {
            memcpy(dst, src, 2);
            dst += dst_step;
            src += src_step;
        }
    }
    else if (lane_size == 4)
    {
        for (size_t i = 0; i < n; i++)
        {
            memcpy(dst, src, 4);
            dst += dst_step;
            src += src_step;
        }
    }
    else if (lane_size == 8)
    {
        for (size_t i = 0; i < n; i++)
        {
            memcpy(dst, src, 8);
            dst += dst_step;
            src += src_step;
        }
    }
    else
    {
        for (size_t i = 0; i < n; i++)
        {
            memcpy(dst, src, lane_size);
            dst += dst_step;
            src += src_step;
        }
    }
}

// copy lanes in blocks of 16 spatial elements
static int packing_packed_34(const Mat& bottom_blob, Mat& top_blob, int out_elempack, bool use_padding, const Option& opt)
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;
    const size_t elemsize = bottom_blob.elemsize;
    const int batch = bottom_blob.n;

    // identity if padding is not allowed and the channels do not divide evenly
    if (!use_padding && (size_t)channels * elempack % out_elempack != 0)
    {
        top_blob = bottom_blob;
        return 0;
    }

    const size_t size = (size_t)w * h * d;
    const int outc = (channels * elempack + out_elempack - 1) / out_elempack;
    const size_t out_elemsize = elemsize / elempack * out_elempack;
    const size_t lane_size = out_elemsize / out_elempack;

    if (dims == 3)
        top_blob.create(w, h, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
    else
        top_blob.create(w, h, d, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const size_t tile_size = 16;

    if (out_elempack == 1 && elempack > 1)
    {
        const int total_bq = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bq = 0; bq < total_bq; bq++)
        {
            const int b = bq / channels;
            const int q = bq % channels;

            const unsigned char* ptr = (const unsigned char*)bottom_blob.batch(b).channel(q);

            for (size_t i0 = 0; i0 < size; i0 += tile_size)
            {
                const size_t nn = size - i0 < tile_size ? size - i0 : tile_size;

                for (int k = 0; k < elempack; k++)
                {
                    const int dstq = q * elempack + k;
                    if (dstq >= outc)
                        break;

                    unsigned char* dst = (unsigned char*)top_blob.batch(b).channel(dstq) + (size_t)i0 * out_elemsize;
                    const unsigned char* src = ptr + (size_t)i0 * elemsize + (size_t)k * lane_size;
                    packing_copy_lane(dst, out_elemsize, src, elemsize, nn, lane_size);
                }
            }
        }

        return 0;
    }

    const int total_bq = batch * outc;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int bq = 0; bq < total_bq; bq++)
    {
        const int b = bq / outc;
        const int q = bq % outc;

        unsigned char* outptr = (unsigned char*)top_blob.batch(b).channel(q);
        const Mat bottom_batch = bottom_blob.batch(b);

        for (size_t i0 = 0; i0 < size; i0 += tile_size)
        {
            const size_t nn = size - i0 < tile_size ? size - i0 : tile_size;

            for (int k = 0; k < out_elempack; k++)
            {
                const int srcq = (q * out_elempack + k) / elempack;
                if (srcq >= channels)
                    break;

                const int srck = (q * out_elempack + k) % elempack;

                const unsigned char* src = (const unsigned char*)bottom_batch.channel(srcq) + (size_t)i0 * elemsize + (size_t)srck * lane_size;
                packing_copy_lane(outptr + (size_t)i0 * out_elemsize + (size_t)k * lane_size, out_elemsize, src, elemsize, nn, lane_size);
            }
        }
    }

    return 0;
}

#if __riscv_vector
static void packing_pack1to8_int8(const unsigned char* ptr, unsigned char* outptr, size_t cstep, int out_elempack, int size)
{
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e8m1(n);
        vuint8m1_t _p0 = __riscv_vle8_v_u8m1(ptr, vl);
        vuint8m1_t _p1 = __riscv_vle8_v_u8m1(ptr + cstep, vl);
        vuint8m1_t _p2 = __riscv_vle8_v_u8m1(ptr + cstep * 2, vl);
        vuint8m1_t _p3 = __riscv_vle8_v_u8m1(ptr + cstep * 3, vl);
        vuint8m1_t _p4 = __riscv_vle8_v_u8m1(ptr + cstep * 4, vl);
        vuint8m1_t _p5 = __riscv_vle8_v_u8m1(ptr + cstep * 5, vl);
        vuint8m1_t _p6 = __riscv_vle8_v_u8m1(ptr + cstep * 6, vl);
        vuint8m1_t _p7 = __riscv_vle8_v_u8m1(ptr + cstep * 7, vl);
        __riscv_vssseg8e8_v_u8m1x8(outptr, out_elempack, __riscv_vcreate_v_u8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);
        ptr += vl;
        outptr += vl * out_elempack;
        n -= vl;
    }
}

static void packing_pack8to1_int8(const unsigned char* ptr, unsigned char* outptr, size_t cstep, int elempack, int size)
{
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e8m1(n);
        vuint8m1x8_t _p = __riscv_vlsseg8e8_v_u8m1x8(ptr, elempack, vl);
        __riscv_vse8_v_u8m1(outptr, __riscv_vget_v_u8m1x8_u8m1(_p, 0), vl);
        __riscv_vse8_v_u8m1(outptr + cstep, __riscv_vget_v_u8m1x8_u8m1(_p, 1), vl);
        __riscv_vse8_v_u8m1(outptr + cstep * 2, __riscv_vget_v_u8m1x8_u8m1(_p, 2), vl);
        __riscv_vse8_v_u8m1(outptr + cstep * 3, __riscv_vget_v_u8m1x8_u8m1(_p, 3), vl);
        __riscv_vse8_v_u8m1(outptr + cstep * 4, __riscv_vget_v_u8m1x8_u8m1(_p, 4), vl);
        __riscv_vse8_v_u8m1(outptr + cstep * 5, __riscv_vget_v_u8m1x8_u8m1(_p, 5), vl);
        __riscv_vse8_v_u8m1(outptr + cstep * 6, __riscv_vget_v_u8m1x8_u8m1(_p, 6), vl);
        __riscv_vse8_v_u8m1(outptr + cstep * 7, __riscv_vget_v_u8m1x8_u8m1(_p, 7), vl);
        ptr += vl * elempack;
        outptr += vl;
        n -= vl;
    }
}

static void packing_pack1to8_bf16s_fp16s(const unsigned short* ptr, unsigned short* outptr, size_t cstep, int out_elempack, int size)
{
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e16m1(n);
        vuint16m1_t _p0 = __riscv_vle16_v_u16m1(ptr, vl);
        vuint16m1_t _p1 = __riscv_vle16_v_u16m1(ptr + cstep, vl);
        vuint16m1_t _p2 = __riscv_vle16_v_u16m1(ptr + cstep * 2, vl);
        vuint16m1_t _p3 = __riscv_vle16_v_u16m1(ptr + cstep * 3, vl);
        vuint16m1_t _p4 = __riscv_vle16_v_u16m1(ptr + cstep * 4, vl);
        vuint16m1_t _p5 = __riscv_vle16_v_u16m1(ptr + cstep * 5, vl);
        vuint16m1_t _p6 = __riscv_vle16_v_u16m1(ptr + cstep * 6, vl);
        vuint16m1_t _p7 = __riscv_vle16_v_u16m1(ptr + cstep * 7, vl);
        __riscv_vssseg8e16_v_u16m1x8(outptr, out_elempack * sizeof(unsigned short), __riscv_vcreate_v_u16m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);
        ptr += vl;
        outptr += vl * out_elempack;
        n -= vl;
    }
}

static void packing_pack8to1_bf16s_fp16s(const unsigned short* ptr, unsigned short* outptr, size_t cstep, int elempack, int size)
{
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e16m1(n);
        vuint16m1x8_t _p = __riscv_vlsseg8e16_v_u16m1x8(ptr, elempack * sizeof(unsigned short), vl);
        __riscv_vse16_v_u16m1(outptr, __riscv_vget_v_u16m1x8_u16m1(_p, 0), vl);
        __riscv_vse16_v_u16m1(outptr + cstep, __riscv_vget_v_u16m1x8_u16m1(_p, 1), vl);
        __riscv_vse16_v_u16m1(outptr + cstep * 2, __riscv_vget_v_u16m1x8_u16m1(_p, 2), vl);
        __riscv_vse16_v_u16m1(outptr + cstep * 3, __riscv_vget_v_u16m1x8_u16m1(_p, 3), vl);
        __riscv_vse16_v_u16m1(outptr + cstep * 4, __riscv_vget_v_u16m1x8_u16m1(_p, 4), vl);
        __riscv_vse16_v_u16m1(outptr + cstep * 5, __riscv_vget_v_u16m1x8_u16m1(_p, 5), vl);
        __riscv_vse16_v_u16m1(outptr + cstep * 6, __riscv_vget_v_u16m1x8_u16m1(_p, 6), vl);
        __riscv_vse16_v_u16m1(outptr + cstep * 7, __riscv_vget_v_u16m1x8_u16m1(_p, 7), vl);
        ptr += vl * elempack;
        outptr += vl;
        n -= vl;
    }
}

static void packing_pack1to8_fp32(const unsigned int* ptr, unsigned int* outptr, size_t cstep, int out_elempack, int size)
{
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e32m1(n);
        vuint32m1_t _p0 = __riscv_vle32_v_u32m1(ptr, vl);
        vuint32m1_t _p1 = __riscv_vle32_v_u32m1(ptr + cstep, vl);
        vuint32m1_t _p2 = __riscv_vle32_v_u32m1(ptr + cstep * 2, vl);
        vuint32m1_t _p3 = __riscv_vle32_v_u32m1(ptr + cstep * 3, vl);
        vuint32m1_t _p4 = __riscv_vle32_v_u32m1(ptr + cstep * 4, vl);
        vuint32m1_t _p5 = __riscv_vle32_v_u32m1(ptr + cstep * 5, vl);
        vuint32m1_t _p6 = __riscv_vle32_v_u32m1(ptr + cstep * 6, vl);
        vuint32m1_t _p7 = __riscv_vle32_v_u32m1(ptr + cstep * 7, vl);
        __riscv_vssseg8e32_v_u32m1x8(outptr, out_elempack * sizeof(unsigned int), __riscv_vcreate_v_u32m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);
        ptr += vl;
        outptr += vl * out_elempack;
        n -= vl;
    }
}

static void packing_pack8to1_fp32(const unsigned int* ptr, unsigned int* outptr, size_t cstep, int elempack, int size)
{
    int n = size;
    while (n > 0)
    {
        size_t vl = __riscv_vsetvl_e32m1(n);
        vuint32m1x8_t _p = __riscv_vlsseg8e32_v_u32m1x8(ptr, elempack * sizeof(unsigned int), vl);
        __riscv_vse32_v_u32m1(outptr, __riscv_vget_v_u32m1x8_u32m1(_p, 0), vl);
        __riscv_vse32_v_u32m1(outptr + cstep, __riscv_vget_v_u32m1x8_u32m1(_p, 1), vl);
        __riscv_vse32_v_u32m1(outptr + cstep * 2, __riscv_vget_v_u32m1x8_u32m1(_p, 2), vl);
        __riscv_vse32_v_u32m1(outptr + cstep * 3, __riscv_vget_v_u32m1x8_u32m1(_p, 3), vl);
        __riscv_vse32_v_u32m1(outptr + cstep * 4, __riscv_vget_v_u32m1x8_u32m1(_p, 4), vl);
        __riscv_vse32_v_u32m1(outptr + cstep * 5, __riscv_vget_v_u32m1x8_u32m1(_p, 5), vl);
        __riscv_vse32_v_u32m1(outptr + cstep * 6, __riscv_vget_v_u32m1x8_u32m1(_p, 6), vl);
        __riscv_vse32_v_u32m1(outptr + cstep * 7, __riscv_vget_v_u32m1x8_u32m1(_p, 7), vl);
        ptr += vl * elempack;
        outptr += vl;
        n -= vl;
    }
}

static int packing_pack1ton_packnto1_rvv(const Mat& bottom_blob, Mat& top_blob, int out_elempack, const Option& opt)
{
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int dims = bottom_blob.dims;
    const int channels = dims == 2 ? h : bottom_blob.c;
    const int elempack = bottom_blob.elempack;
    const size_t elemsize = bottom_blob.elemsize;
    const size_t lane_size = elemsize / elempack;
    const int batch = bottom_blob.n;

    if ((size_t)channels * elempack % out_elempack != 0)
    {
        top_blob = bottom_blob;
        return 0;
    }

    const int size = dims == 2 ? w : w * h * d;
    const int outc = channels * elempack / out_elempack;
    const size_t out_elemsize = lane_size * out_elempack;

    if (dims == 2)
        top_blob.create(w, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
    else if (dims == 3)
        top_blob.create(w, h, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
    else // if (dims == 4)
        top_blob.create(w, h, d, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const size_t src_cstep = dims == 2 ? w : bottom_blob.cstep;
    const size_t dst_cstep = dims == 2 ? w : top_blob.cstep;

    if (out_elempack == 1)
    {
        const int total_bq = batch * channels;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int bq = 0; bq < total_bq; bq++)
        {
            const int b = bq / channels;
            const int q = bq % channels;
            const unsigned char* ptr = (const unsigned char*)bottom_blob.batch(b) + q * src_cstep * elemsize;
            unsigned char* outptr = (unsigned char*)top_blob.batch(b) + q * elempack * dst_cstep * out_elemsize;

            int k = 0;
            for (; k + 7 < elempack; k += 8)
            {
                const unsigned char* ptr0 = ptr + k * lane_size;
                unsigned char* outptr0 = outptr + k * dst_cstep * lane_size;
                if (lane_size == 1)
                    packing_pack8to1_int8(ptr0, outptr0, dst_cstep, elempack, size);
                else if (lane_size == 2)
                    packing_pack8to1_bf16s_fp16s((const unsigned short*)ptr0, (unsigned short*)outptr0, dst_cstep, elempack, size);
                else
                    packing_pack8to1_fp32((const unsigned int*)ptr0, (unsigned int*)outptr0, dst_cstep, elempack, size);
            }

            for (; k < elempack; k++)
            {
                const unsigned char* ptr0 = ptr + k * lane_size;
                unsigned char* outptr0 = outptr + k * dst_cstep * lane_size;

                for (int i = 0; i < size; i++)
                {
                    memcpy(outptr0, ptr0, lane_size);
                    ptr0 += elemsize;
                    outptr0 += lane_size;
                }
            }
        }

        return 0;
    }

    const int total_bq = batch * outc;
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int bq = 0; bq < total_bq; bq++)
    {
        const int b = bq / outc;
        const int q = bq % outc;
        const unsigned char* ptr = (const unsigned char*)bottom_blob.batch(b) + q * out_elempack * src_cstep * elemsize;
        unsigned char* outptr = (unsigned char*)top_blob.batch(b) + q * dst_cstep * out_elemsize;

        int k = 0;
        for (; k + 7 < out_elempack; k += 8)
        {
            const unsigned char* ptr0 = ptr + k * src_cstep * lane_size;
            unsigned char* outptr0 = outptr + k * lane_size;
            if (lane_size == 1)
                packing_pack1to8_int8(ptr0, outptr0, src_cstep, out_elempack, size);
            else if (lane_size == 2)
                packing_pack1to8_bf16s_fp16s((const unsigned short*)ptr0, (unsigned short*)outptr0, src_cstep, out_elempack, size);
            else
                packing_pack1to8_fp32((const unsigned int*)ptr0, (unsigned int*)outptr0, src_cstep, out_elempack, size);
        }

        for (; k < out_elempack; k++)
        {
            const unsigned char* ptr0 = ptr + k * src_cstep * lane_size;
            unsigned char* outptr0 = outptr + k * lane_size;

            for (int i = 0; i < size; i++)
            {
                memcpy(outptr0, ptr0, lane_size);
                ptr0 += lane_size;
                outptr0 += out_elemsize;
            }
        }
    }

    return 0;
}

#endif // __riscv_vector

Packing_riscv::Packing_riscv()
{
    support_packing = true;
#if NCNN_ZFH
#if __riscv_vector
    support_fp16_storage = cpu_support_riscv_zvfh();
#else
    support_fp16_storage = cpu_support_riscv_zfh();
#endif
#endif
    support_bf16_storage = true;
}

int Packing_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int elembits = bottom_blob.elembits();

    if (elembits == 8)
        return forward_int8(bottom_blob, top_blob, opt);

#if NCNN_ZFH
    if (opt.use_fp16_storage && elembits == 16)
        return forward_bf16s_fp16s(bottom_blob, top_blob, opt);
#endif

    if (opt.use_bf16_storage && elembits == 16)
        return forward_bf16s_fp16s(bottom_blob, top_blob, opt);

    if (use_padding)
    {
        return Packing::forward(bottom_blob, top_blob, opt);
    }

    if (elembits != 32)
    {
        // non-fp32 type
        return Packing::forward(bottom_blob, top_blob, opt);
    }

    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    if (elempack == out_elempack)
    {
        top_blob = bottom_blob;
        return 0;
    }

    bool pack1to4 = elempack == 1 && out_elempack == 4;
    bool pack4to1 = elempack == 4 && out_elempack == 1;
    bool pack1to8 = elempack == 1 && out_elempack == 8;
    bool pack8to1 = elempack == 8 && out_elempack == 1;
    bool pack4to8 = elempack == 4 && out_elempack == 8;
    bool pack8to4 = elempack == 8 && out_elempack == 4;

    if (!pack1to4 && !pack4to1 && !pack1to8 && !pack8to1 && !pack4to8 && !pack8to4)
    {
#if __riscv_vector
        const int dims = bottom_blob.dims;
        const bool pack1ton = elempack == 1 && out_elempack >= 8;
        const bool packnto1 = out_elempack == 1 && elempack >= 8;
        if (dims >= 2 && dims <= 4 && (pack1ton || packnto1) && (dims == 2 || out_elempack == 1))
            return packing_pack1ton_packnto1_rvv(bottom_blob, top_blob, out_elempack, opt);
#endif
        if (bottom_blob.dims == 3 || bottom_blob.dims == 4)
            return packing_packed_34(bottom_blob, top_blob, out_elempack, use_padding, opt);

        return Packing::forward(bottom_blob, top_blob, opt);
    }

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    int dims = bottom_blob.dims;
    int batch = bottom_blob.n;

    if (!use_padding)
    {
        // identity if use_padding not allowed
        if (dims == 1 && w * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
        if (dims == 2 && h * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
        if ((dims == 3 || dims == 4) && channels * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
    }

    if (dims == 1)
    {
        top_blob = bottom_blob;
        top_blob.w = w * elempack / out_elempack;
        top_blob.cstep = bottom_blob.cstep * elempack / out_elempack;
        top_blob.elemsize = elemsize / elempack * out_elempack;
        top_blob.elempack = out_elempack;
#if NCNN_BATCH
        top_blob.nstep = bottom_blob.nstep * elempack / out_elempack;
#endif
        return 0;
    }

    if (dims == 2)
    {
        int outh = h * elempack / out_elempack;
        size_t out_elemsize = elemsize / elempack * out_elempack;

        top_blob.create(w, outh, out_elemsize, out_elempack, batch, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        if (pack1to4)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const float* r0 = bottom_blob.batch(b).row(i * 4);
                const float* r1 = bottom_blob.batch(b).row(i * 4 + 1);
                const float* r2 = bottom_blob.batch(b).row(i * 4 + 2);
                const float* r3 = bottom_blob.batch(b).row(i * 4 + 3);

                float* outptr = top_blob.batch(b).row(i);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m2(n);

                    vfloat32m2_t _p0 = __riscv_vle32_v_f32m2(r0, vl);
                    vfloat32m2_t _p1 = __riscv_vle32_v_f32m2(r1, vl);
                    vfloat32m2_t _p2 = __riscv_vle32_v_f32m2(r2, vl);
                    vfloat32m2_t _p3 = __riscv_vle32_v_f32m2(r3, vl);
                    __riscv_vsseg4e32_v_f32m2x4(outptr, __riscv_vcreate_v_f32m2x4(_p0, _p1, _p2, _p3), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    outptr += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;

                    outptr += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to1)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const float* r0 = bottom_blob.batch(b).row(i);

                float* outptr0 = top_blob.batch(b).row(i * 4);
                float* outptr1 = top_blob.batch(b).row(i * 4 + 1);
                float* outptr2 = top_blob.batch(b).row(i * 4 + 2);
                float* outptr3 = top_blob.batch(b).row(i * 4 + 3);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m2(n);

                    vfloat32m2x4_t _p = __riscv_vlseg4e32_v_f32m2x4(r0, vl);

                    __riscv_vse32_v_f32m2(outptr0, __riscv_vget_v_f32m2x4_f32m2(_p, 0), vl);
                    __riscv_vse32_v_f32m2(outptr1, __riscv_vget_v_f32m2x4_f32m2(_p, 1), vl);
                    __riscv_vse32_v_f32m2(outptr2, __riscv_vget_v_f32m2x4_f32m2(_p, 2), vl);
                    __riscv_vse32_v_f32m2(outptr3, __riscv_vget_v_f32m2x4_f32m2(_p, 3), vl);

                    r0 += vl * 4;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];

                    r0 += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack1to8)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const float* r0 = bottom_blob.batch(b).row(i * 8);
                const float* r1 = bottom_blob.batch(b).row(i * 8 + 1);
                const float* r2 = bottom_blob.batch(b).row(i * 8 + 2);
                const float* r3 = bottom_blob.batch(b).row(i * 8 + 3);
                const float* r4 = bottom_blob.batch(b).row(i * 8 + 4);
                const float* r5 = bottom_blob.batch(b).row(i * 8 + 5);
                const float* r6 = bottom_blob.batch(b).row(i * 8 + 6);
                const float* r7 = bottom_blob.batch(b).row(i * 8 + 7);

                float* outptr = top_blob.batch(b).row(i);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1_t _p0 = __riscv_vle32_v_f32m1(r0, vl);
                    vfloat32m1_t _p1 = __riscv_vle32_v_f32m1(r1, vl);
                    vfloat32m1_t _p2 = __riscv_vle32_v_f32m1(r2, vl);
                    vfloat32m1_t _p3 = __riscv_vle32_v_f32m1(r3, vl);
                    vfloat32m1_t _p4 = __riscv_vle32_v_f32m1(r4, vl);
                    vfloat32m1_t _p5 = __riscv_vle32_v_f32m1(r5, vl);
                    vfloat32m1_t _p6 = __riscv_vle32_v_f32m1(r6, vl);
                    vfloat32m1_t _p7 = __riscv_vle32_v_f32m1(r7, vl);
                    __riscv_vsseg8e32_v_f32m1x8(outptr, __riscv_vcreate_v_f32m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    r4 += vl;
                    r5 += vl;
                    r6 += vl;
                    r7 += vl;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;
                    outptr[4] = *r4++;
                    outptr[5] = *r5++;
                    outptr[6] = *r6++;
                    outptr[7] = *r7++;

                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to1)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const float* r0 = bottom_blob.batch(b).row(i);

                float* outptr0 = top_blob.batch(b).row(i * 8);
                float* outptr1 = top_blob.batch(b).row(i * 8 + 1);
                float* outptr2 = top_blob.batch(b).row(i * 8 + 2);
                float* outptr3 = top_blob.batch(b).row(i * 8 + 3);
                float* outptr4 = top_blob.batch(b).row(i * 8 + 4);
                float* outptr5 = top_blob.batch(b).row(i * 8 + 5);
                float* outptr6 = top_blob.batch(b).row(i * 8 + 6);
                float* outptr7 = top_blob.batch(b).row(i * 8 + 7);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1x8_t _p = __riscv_vlseg8e32_v_f32m1x8(r0, vl);
                    __riscv_vse32_v_f32m1(outptr0, __riscv_vget_v_f32m1x8_f32m1(_p, 0), vl);
                    __riscv_vse32_v_f32m1(outptr1, __riscv_vget_v_f32m1x8_f32m1(_p, 1), vl);
                    __riscv_vse32_v_f32m1(outptr2, __riscv_vget_v_f32m1x8_f32m1(_p, 2), vl);
                    __riscv_vse32_v_f32m1(outptr3, __riscv_vget_v_f32m1x8_f32m1(_p, 3), vl);
                    __riscv_vse32_v_f32m1(outptr4, __riscv_vget_v_f32m1x8_f32m1(_p, 4), vl);
                    __riscv_vse32_v_f32m1(outptr5, __riscv_vget_v_f32m1x8_f32m1(_p, 5), vl);
                    __riscv_vse32_v_f32m1(outptr6, __riscv_vget_v_f32m1x8_f32m1(_p, 6), vl);
                    __riscv_vse32_v_f32m1(outptr7, __riscv_vget_v_f32m1x8_f32m1(_p, 7), vl);

                    r0 += vl * 8;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    outptr4 += vl;
                    outptr5 += vl;
                    outptr6 += vl;
                    outptr7 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];
                    *outptr4++ = r0[4];
                    *outptr5++ = r0[5];
                    *outptr6++ = r0[6];
                    *outptr7++ = r0[7];

                    r0 += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to8)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const float* r0 = bottom_blob.batch(b).row(i * 2);
                const float* r1 = bottom_blob.batch(b).row(i * 2 + 1);

                float* outptr = top_blob.batch(b).row(i);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1x4_t _p0 = __riscv_vlseg4e32_v_f32m1x4(r0, vl);
                    vfloat32m1x4_t _p1 = __riscv_vlseg4e32_v_f32m1x4(r1, vl);

                    vfloat32m1_t _p00 = __riscv_vget_v_f32m1x4_f32m1(_p0, 0);
                    vfloat32m1_t _p01 = __riscv_vget_v_f32m1x4_f32m1(_p0, 1);
                    vfloat32m1_t _p02 = __riscv_vget_v_f32m1x4_f32m1(_p0, 2);
                    vfloat32m1_t _p03 = __riscv_vget_v_f32m1x4_f32m1(_p0, 3);
                    vfloat32m1_t _p10 = __riscv_vget_v_f32m1x4_f32m1(_p1, 0);
                    vfloat32m1_t _p11 = __riscv_vget_v_f32m1x4_f32m1(_p1, 1);
                    vfloat32m1_t _p12 = __riscv_vget_v_f32m1x4_f32m1(_p1, 2);
                    vfloat32m1_t _p13 = __riscv_vget_v_f32m1x4_f32m1(_p1, 3);

                    __riscv_vsseg8e32_v_f32m1x8(outptr, __riscv_vcreate_v_f32m1x8(_p00, _p01, _p02, _p03, _p10, _p11, _p12, _p13), vl);

                    r0 += vl * 4;
                    r1 += vl * 4;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr[0] = r0[0];
                    outptr[1] = r0[1];
                    outptr[2] = r0[2];
                    outptr[3] = r0[3];
                    outptr[4] = r1[0];
                    outptr[5] = r1[1];
                    outptr[6] = r1[2];
                    outptr[7] = r1[3];

                    r0 += 4;
                    r1 += 4;
                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to4)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const float* r0 = bottom_blob.batch(b).row(i);

                float* outptr0 = top_blob.batch(b).row(i * 2);
                float* outptr1 = top_blob.batch(b).row(i * 2 + 1);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1x8_t _p = __riscv_vlseg8e32_v_f32m1x8(r0, vl);

                    vfloat32m1_t _p0 = __riscv_vget_v_f32m1x8_f32m1(_p, 0);
                    vfloat32m1_t _p1 = __riscv_vget_v_f32m1x8_f32m1(_p, 1);
                    vfloat32m1_t _p2 = __riscv_vget_v_f32m1x8_f32m1(_p, 2);
                    vfloat32m1_t _p3 = __riscv_vget_v_f32m1x8_f32m1(_p, 3);
                    vfloat32m1_t _p4 = __riscv_vget_v_f32m1x8_f32m1(_p, 4);
                    vfloat32m1_t _p5 = __riscv_vget_v_f32m1x8_f32m1(_p, 5);
                    vfloat32m1_t _p6 = __riscv_vget_v_f32m1x8_f32m1(_p, 6);
                    vfloat32m1_t _p7 = __riscv_vget_v_f32m1x8_f32m1(_p, 7);

                    __riscv_vsseg4e32_v_f32m1x4(outptr0, __riscv_vcreate_v_f32m1x4(_p0, _p1, _p2, _p3), vl);
                    __riscv_vsseg4e32_v_f32m1x4(outptr1, __riscv_vcreate_v_f32m1x4(_p4, _p5, _p6, _p7), vl);

                    r0 += vl * 8;
                    outptr0 += vl * 4;
                    outptr1 += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr0[0] = r0[0];
                    outptr0[1] = r0[1];
                    outptr0[2] = r0[2];
                    outptr0[3] = r0[3];
                    outptr1[0] = r0[4];
                    outptr1[1] = r0[5];
                    outptr1[2] = r0[6];
                    outptr1[3] = r0[7];

                    r0 += 8;
                    outptr0 += 4;
                    outptr1 += 4;
                }
#endif // __riscv_vector
            }
        }

        return 0;
    }

    if (dims == 3 || dims == 4)
    {
        int size = w * h * d;
        int outc = channels * elempack / out_elempack;
        size_t out_elemsize = elemsize / elempack * out_elempack;

        if (dims == 3)
            top_blob.create(w, h, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
        else // if (dims == 4)
            top_blob.create(w, h, d, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        if (pack1to4)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const float* r0 = bottom_blob.batch(b).channel(q * 4);
                const float* r1 = bottom_blob.batch(b).channel(q * 4 + 1);
                const float* r2 = bottom_blob.batch(b).channel(q * 4 + 2);
                const float* r3 = bottom_blob.batch(b).channel(q * 4 + 3);

                float* outptr = top_blob.batch(b).channel(q);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m2(n);

                    vfloat32m2_t _p0 = __riscv_vle32_v_f32m2(r0, vl);
                    vfloat32m2_t _p1 = __riscv_vle32_v_f32m2(r1, vl);
                    vfloat32m2_t _p2 = __riscv_vle32_v_f32m2(r2, vl);
                    vfloat32m2_t _p3 = __riscv_vle32_v_f32m2(r3, vl);

                    __riscv_vsseg4e32_v_f32m2x4(outptr, __riscv_vcreate_v_f32m2x4(_p0, _p1, _p2, _p3), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    outptr += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;

                    outptr += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to1)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const float* r0 = bottom_blob.batch(b).channel(q);

                float* outptr0 = top_blob.batch(b).channel(q * 4);
                float* outptr1 = top_blob.batch(b).channel(q * 4 + 1);
                float* outptr2 = top_blob.batch(b).channel(q * 4 + 2);
                float* outptr3 = top_blob.batch(b).channel(q * 4 + 3);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m2(n);

                    vfloat32m2x4_t _p = __riscv_vlseg4e32_v_f32m2x4(r0, vl);
                    __riscv_vse32_v_f32m2(outptr0, __riscv_vget_v_f32m2x4_f32m2(_p, 0), vl);
                    __riscv_vse32_v_f32m2(outptr1, __riscv_vget_v_f32m2x4_f32m2(_p, 1), vl);
                    __riscv_vse32_v_f32m2(outptr2, __riscv_vget_v_f32m2x4_f32m2(_p, 2), vl);
                    __riscv_vse32_v_f32m2(outptr3, __riscv_vget_v_f32m2x4_f32m2(_p, 3), vl);

                    r0 += vl * 4;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];

                    r0 += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack1to8)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const float* r0 = bottom_blob.batch(b).channel(q * 8);
                const float* r1 = bottom_blob.batch(b).channel(q * 8 + 1);
                const float* r2 = bottom_blob.batch(b).channel(q * 8 + 2);
                const float* r3 = bottom_blob.batch(b).channel(q * 8 + 3);
                const float* r4 = bottom_blob.batch(b).channel(q * 8 + 4);
                const float* r5 = bottom_blob.batch(b).channel(q * 8 + 5);
                const float* r6 = bottom_blob.batch(b).channel(q * 8 + 6);
                const float* r7 = bottom_blob.batch(b).channel(q * 8 + 7);

                float* outptr = top_blob.batch(b).channel(q);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1_t _p0 = __riscv_vle32_v_f32m1(r0, vl);
                    vfloat32m1_t _p1 = __riscv_vle32_v_f32m1(r1, vl);
                    vfloat32m1_t _p2 = __riscv_vle32_v_f32m1(r2, vl);
                    vfloat32m1_t _p3 = __riscv_vle32_v_f32m1(r3, vl);
                    vfloat32m1_t _p4 = __riscv_vle32_v_f32m1(r4, vl);
                    vfloat32m1_t _p5 = __riscv_vle32_v_f32m1(r5, vl);
                    vfloat32m1_t _p6 = __riscv_vle32_v_f32m1(r6, vl);
                    vfloat32m1_t _p7 = __riscv_vle32_v_f32m1(r7, vl);
                    __riscv_vsseg8e32_v_f32m1x8(outptr, __riscv_vcreate_v_f32m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    r4 += vl;
                    r5 += vl;
                    r6 += vl;
                    r7 += vl;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;
                    outptr[4] = *r4++;
                    outptr[5] = *r5++;
                    outptr[6] = *r6++;
                    outptr[7] = *r7++;

                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to1)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const float* r0 = bottom_blob.batch(b).channel(q);

                float* outptr0 = top_blob.batch(b).channel(q * 8);
                float* outptr1 = top_blob.batch(b).channel(q * 8 + 1);
                float* outptr2 = top_blob.batch(b).channel(q * 8 + 2);
                float* outptr3 = top_blob.batch(b).channel(q * 8 + 3);
                float* outptr4 = top_blob.batch(b).channel(q * 8 + 4);
                float* outptr5 = top_blob.batch(b).channel(q * 8 + 5);
                float* outptr6 = top_blob.batch(b).channel(q * 8 + 6);
                float* outptr7 = top_blob.batch(b).channel(q * 8 + 7);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1x8_t _p = __riscv_vlseg8e32_v_f32m1x8(r0, vl);
                    __riscv_vse32_v_f32m1(outptr0, __riscv_vget_v_f32m1x8_f32m1(_p, 0), vl);
                    __riscv_vse32_v_f32m1(outptr1, __riscv_vget_v_f32m1x8_f32m1(_p, 1), vl);
                    __riscv_vse32_v_f32m1(outptr2, __riscv_vget_v_f32m1x8_f32m1(_p, 2), vl);
                    __riscv_vse32_v_f32m1(outptr3, __riscv_vget_v_f32m1x8_f32m1(_p, 3), vl);
                    __riscv_vse32_v_f32m1(outptr4, __riscv_vget_v_f32m1x8_f32m1(_p, 4), vl);
                    __riscv_vse32_v_f32m1(outptr5, __riscv_vget_v_f32m1x8_f32m1(_p, 5), vl);
                    __riscv_vse32_v_f32m1(outptr6, __riscv_vget_v_f32m1x8_f32m1(_p, 6), vl);
                    __riscv_vse32_v_f32m1(outptr7, __riscv_vget_v_f32m1x8_f32m1(_p, 7), vl);

                    r0 += vl * 8;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    outptr4 += vl;
                    outptr5 += vl;
                    outptr6 += vl;
                    outptr7 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];
                    *outptr4++ = r0[4];
                    *outptr5++ = r0[5];
                    *outptr6++ = r0[6];
                    *outptr7++ = r0[7];

                    r0 += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to8)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const float* r0 = bottom_blob.batch(b).channel(q * 2);
                const float* r1 = bottom_blob.batch(b).channel(q * 2 + 1);

                float* outptr = top_blob.batch(b).channel(q);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1x4_t _p0 = __riscv_vlseg4e32_v_f32m1x4(r0, vl);
                    vfloat32m1x4_t _p1 = __riscv_vlseg4e32_v_f32m1x4(r1, vl);

                    vfloat32m1_t _p00 = __riscv_vget_v_f32m1x4_f32m1(_p0, 0);
                    vfloat32m1_t _p01 = __riscv_vget_v_f32m1x4_f32m1(_p0, 1);
                    vfloat32m1_t _p02 = __riscv_vget_v_f32m1x4_f32m1(_p0, 2);
                    vfloat32m1_t _p03 = __riscv_vget_v_f32m1x4_f32m1(_p0, 3);
                    vfloat32m1_t _p10 = __riscv_vget_v_f32m1x4_f32m1(_p1, 0);
                    vfloat32m1_t _p11 = __riscv_vget_v_f32m1x4_f32m1(_p1, 1);
                    vfloat32m1_t _p12 = __riscv_vget_v_f32m1x4_f32m1(_p1, 2);
                    vfloat32m1_t _p13 = __riscv_vget_v_f32m1x4_f32m1(_p1, 3);

                    __riscv_vsseg8e32_v_f32m1x8(outptr, __riscv_vcreate_v_f32m1x8(_p00, _p01, _p02, _p03, _p10, _p11, _p12, _p13), vl);

                    r0 += vl * 4;
                    r1 += vl * 4;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr[0] = r0[0];
                    outptr[1] = r0[1];
                    outptr[2] = r0[2];
                    outptr[3] = r0[3];
                    outptr[4] = r1[0];
                    outptr[5] = r1[1];
                    outptr[6] = r1[2];
                    outptr[7] = r1[3];

                    r0 += 4;
                    r1 += 4;
                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to4)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const float* r0 = bottom_blob.batch(b).channel(q);

                float* outptr0 = top_blob.batch(b).channel(q * 2);
                float* outptr1 = top_blob.batch(b).channel(q * 2 + 1);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1(n);

                    vfloat32m1x8_t _p = __riscv_vlseg8e32_v_f32m1x8(r0, vl);

                    vfloat32m1_t _p0 = __riscv_vget_v_f32m1x8_f32m1(_p, 0);
                    vfloat32m1_t _p1 = __riscv_vget_v_f32m1x8_f32m1(_p, 1);
                    vfloat32m1_t _p2 = __riscv_vget_v_f32m1x8_f32m1(_p, 2);
                    vfloat32m1_t _p3 = __riscv_vget_v_f32m1x8_f32m1(_p, 3);
                    vfloat32m1_t _p4 = __riscv_vget_v_f32m1x8_f32m1(_p, 4);
                    vfloat32m1_t _p5 = __riscv_vget_v_f32m1x8_f32m1(_p, 5);
                    vfloat32m1_t _p6 = __riscv_vget_v_f32m1x8_f32m1(_p, 6);
                    vfloat32m1_t _p7 = __riscv_vget_v_f32m1x8_f32m1(_p, 7);

                    __riscv_vsseg4e32_v_f32m1x4(outptr0, __riscv_vcreate_v_f32m1x4(_p0, _p1, _p2, _p3), vl);
                    __riscv_vsseg4e32_v_f32m1x4(outptr1, __riscv_vcreate_v_f32m1x4(_p4, _p5, _p6, _p7), vl);

                    r0 += vl * 8;
                    outptr0 += vl * 4;
                    outptr1 += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr0[0] = r0[0];
                    outptr0[1] = r0[1];
                    outptr0[2] = r0[2];
                    outptr0[3] = r0[3];
                    outptr1[0] = r0[4];
                    outptr1[1] = r0[5];
                    outptr1[2] = r0[6];
                    outptr1[3] = r0[7];

                    r0 += 8;
                    outptr0 += 4;
                    outptr1 += 4;
                }
#endif // __riscv_vector
            }
        }

        return 0;
    }

    return 0;
}

int Packing_riscv::forward_bf16s_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    if (use_padding)
    {
        return Packing::forward(bottom_blob, top_blob, opt);
    }

    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    if (elempack == out_elempack)
    {
        top_blob = bottom_blob;
        return 0;
    }

    bool pack1to4 = elempack == 1 && out_elempack == 4;
    bool pack4to1 = elempack == 4 && out_elempack == 1;
    bool pack1to8 = elempack == 1 && out_elempack == 8;
    bool pack8to1 = elempack == 8 && out_elempack == 1;
    bool pack4to8 = elempack == 4 && out_elempack == 8;
    bool pack8to4 = elempack == 8 && out_elempack == 4;

    if (!pack1to4 && !pack4to1 && !pack1to8 && !pack8to1 && !pack4to8 && !pack8to4)
    {
#if __riscv_vector
        const int dims = bottom_blob.dims;
        const bool pack1ton = elempack == 1 && out_elempack >= 8;
        const bool packnto1 = out_elempack == 1 && elempack >= 8;
        if (dims >= 2 && dims <= 4 && (pack1ton || packnto1) && (dims == 2 || elempack == 1))
            return packing_pack1ton_packnto1_rvv(bottom_blob, top_blob, out_elempack, opt);
#endif
        if (bottom_blob.dims == 3 || bottom_blob.dims == 4)
            return packing_packed_34(bottom_blob, top_blob, out_elempack, use_padding, opt);

        return Packing::forward(bottom_blob, top_blob, opt);
    }

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    int dims = bottom_blob.dims;
    int batch = bottom_blob.n;

    if (!use_padding)
    {
        // identity if use_padding not allowed
        if (dims == 1 && w * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
        if (dims == 2 && h * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
        if ((dims == 3 || dims == 4) && channels * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
    }

    if (dims == 1)
    {
        top_blob = bottom_blob;
        top_blob.w = w * elempack / out_elempack;
        top_blob.cstep = bottom_blob.cstep * elempack / out_elempack;
        top_blob.elemsize = elemsize / elempack * out_elempack;
        top_blob.elempack = out_elempack;
#if NCNN_BATCH
        top_blob.nstep = bottom_blob.nstep * elempack / out_elempack;
#endif
        return 0;
    }

    if (dims == 2)
    {
        int outh = h * elempack / out_elempack;
        size_t out_elemsize = elemsize / elempack * out_elempack;

        top_blob.create(w, outh, out_elemsize, out_elempack, batch, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        if (pack1to4)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const unsigned short* r0 = bottom_blob.batch(b).row<const unsigned short>(i * 4);
                const unsigned short* r1 = bottom_blob.batch(b).row<const unsigned short>(i * 4 + 1);
                const unsigned short* r2 = bottom_blob.batch(b).row<const unsigned short>(i * 4 + 2);
                const unsigned short* r3 = bottom_blob.batch(b).row<const unsigned short>(i * 4 + 3);

                unsigned short* outptr = top_blob.batch(b).row<unsigned short>(i);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m2(n);

                    vuint16m2_t _p0 = __riscv_vle16_v_u16m2(r0, vl);
                    vuint16m2_t _p1 = __riscv_vle16_v_u16m2(r1, vl);
                    vuint16m2_t _p2 = __riscv_vle16_v_u16m2(r2, vl);
                    vuint16m2_t _p3 = __riscv_vle16_v_u16m2(r3, vl);
                    __riscv_vsseg4e16_v_u16m2x4(outptr, __riscv_vcreate_v_u16m2x4(_p0, _p1, _p2, _p3), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    outptr += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;

                    outptr += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to1)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const unsigned short* r0 = bottom_blob.batch(b).row<const unsigned short>(i);

                unsigned short* outptr0 = top_blob.batch(b).row<unsigned short>(i * 4);
                unsigned short* outptr1 = top_blob.batch(b).row<unsigned short>(i * 4 + 1);
                unsigned short* outptr2 = top_blob.batch(b).row<unsigned short>(i * 4 + 2);
                unsigned short* outptr3 = top_blob.batch(b).row<unsigned short>(i * 4 + 3);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m2(n);

                    vuint16m2x4_t _p = __riscv_vlseg4e16_v_u16m2x4(r0, vl);
                    __riscv_vse16_v_u16m2(outptr0, __riscv_vget_v_u16m2x4_u16m2(_p, 0), vl);
                    __riscv_vse16_v_u16m2(outptr1, __riscv_vget_v_u16m2x4_u16m2(_p, 1), vl);
                    __riscv_vse16_v_u16m2(outptr2, __riscv_vget_v_u16m2x4_u16m2(_p, 2), vl);
                    __riscv_vse16_v_u16m2(outptr3, __riscv_vget_v_u16m2x4_u16m2(_p, 3), vl);

                    r0 += vl * 4;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];

                    r0 += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack1to8)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const unsigned short* r0 = bottom_blob.batch(b).row<const unsigned short>(i * 8);
                const unsigned short* r1 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 1);
                const unsigned short* r2 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 2);
                const unsigned short* r3 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 3);
                const unsigned short* r4 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 4);
                const unsigned short* r5 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 5);
                const unsigned short* r6 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 6);
                const unsigned short* r7 = bottom_blob.batch(b).row<const unsigned short>(i * 8 + 7);

                unsigned short* outptr = top_blob.batch(b).row<unsigned short>(i);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1_t _p0 = __riscv_vle16_v_u16m1(r0, vl);
                    vuint16m1_t _p1 = __riscv_vle16_v_u16m1(r1, vl);
                    vuint16m1_t _p2 = __riscv_vle16_v_u16m1(r2, vl);
                    vuint16m1_t _p3 = __riscv_vle16_v_u16m1(r3, vl);
                    vuint16m1_t _p4 = __riscv_vle16_v_u16m1(r4, vl);
                    vuint16m1_t _p5 = __riscv_vle16_v_u16m1(r5, vl);
                    vuint16m1_t _p6 = __riscv_vle16_v_u16m1(r6, vl);
                    vuint16m1_t _p7 = __riscv_vle16_v_u16m1(r7, vl);
                    __riscv_vsseg8e16_v_u16m1x8(outptr, __riscv_vcreate_v_u16m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    r4 += vl;
                    r5 += vl;
                    r6 += vl;
                    r7 += vl;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;
                    outptr[4] = *r4++;
                    outptr[5] = *r5++;
                    outptr[6] = *r6++;
                    outptr[7] = *r7++;

                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to1)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const unsigned short* r0 = bottom_blob.batch(b).row<const unsigned short>(i);

                unsigned short* outptr0 = top_blob.batch(b).row<unsigned short>(i * 8);
                unsigned short* outptr1 = top_blob.batch(b).row<unsigned short>(i * 8 + 1);
                unsigned short* outptr2 = top_blob.batch(b).row<unsigned short>(i * 8 + 2);
                unsigned short* outptr3 = top_blob.batch(b).row<unsigned short>(i * 8 + 3);
                unsigned short* outptr4 = top_blob.batch(b).row<unsigned short>(i * 8 + 4);
                unsigned short* outptr5 = top_blob.batch(b).row<unsigned short>(i * 8 + 5);
                unsigned short* outptr6 = top_blob.batch(b).row<unsigned short>(i * 8 + 6);
                unsigned short* outptr7 = top_blob.batch(b).row<unsigned short>(i * 8 + 7);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1x8_t _p = __riscv_vlseg8e16_v_u16m1x8(r0, vl);
                    __riscv_vse16_v_u16m1(outptr0, __riscv_vget_v_u16m1x8_u16m1(_p, 0), vl);
                    __riscv_vse16_v_u16m1(outptr1, __riscv_vget_v_u16m1x8_u16m1(_p, 1), vl);
                    __riscv_vse16_v_u16m1(outptr2, __riscv_vget_v_u16m1x8_u16m1(_p, 2), vl);
                    __riscv_vse16_v_u16m1(outptr3, __riscv_vget_v_u16m1x8_u16m1(_p, 3), vl);
                    __riscv_vse16_v_u16m1(outptr4, __riscv_vget_v_u16m1x8_u16m1(_p, 4), vl);
                    __riscv_vse16_v_u16m1(outptr5, __riscv_vget_v_u16m1x8_u16m1(_p, 5), vl);
                    __riscv_vse16_v_u16m1(outptr6, __riscv_vget_v_u16m1x8_u16m1(_p, 6), vl);
                    __riscv_vse16_v_u16m1(outptr7, __riscv_vget_v_u16m1x8_u16m1(_p, 7), vl);

                    r0 += vl * 8;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    outptr4 += vl;
                    outptr5 += vl;
                    outptr6 += vl;
                    outptr7 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];
                    *outptr4++ = r0[4];
                    *outptr5++ = r0[5];
                    *outptr6++ = r0[6];
                    *outptr7++ = r0[7];

                    r0 += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to8)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const unsigned short* r0 = bottom_blob.batch(b).row<const unsigned short>(i * 2);
                const unsigned short* r1 = bottom_blob.batch(b).row<const unsigned short>(i * 2 + 1);

                unsigned short* outptr = top_blob.batch(b).row<unsigned short>(i);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1x4_t _p0 = __riscv_vlseg4e16_v_u16m1x4(r0, vl);
                    vuint16m1x4_t _p1 = __riscv_vlseg4e16_v_u16m1x4(r1, vl);

                    vuint16m1_t _p00 = __riscv_vget_v_u16m1x4_u16m1(_p0, 0);
                    vuint16m1_t _p01 = __riscv_vget_v_u16m1x4_u16m1(_p0, 1);
                    vuint16m1_t _p02 = __riscv_vget_v_u16m1x4_u16m1(_p0, 2);
                    vuint16m1_t _p03 = __riscv_vget_v_u16m1x4_u16m1(_p0, 3);
                    vuint16m1_t _p10 = __riscv_vget_v_u16m1x4_u16m1(_p1, 0);
                    vuint16m1_t _p11 = __riscv_vget_v_u16m1x4_u16m1(_p1, 1);
                    vuint16m1_t _p12 = __riscv_vget_v_u16m1x4_u16m1(_p1, 2);
                    vuint16m1_t _p13 = __riscv_vget_v_u16m1x4_u16m1(_p1, 3);

                    __riscv_vsseg8e16_v_u16m1x8(outptr, __riscv_vcreate_v_u16m1x8(_p00, _p01, _p02, _p03, _p10, _p11, _p12, _p13), vl);

                    r0 += vl * 4;
                    r1 += vl * 4;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr[0] = r0[0];
                    outptr[1] = r0[1];
                    outptr[2] = r0[2];
                    outptr[3] = r0[3];
                    outptr[4] = r1[0];
                    outptr[5] = r1[1];
                    outptr[6] = r1[2];
                    outptr[7] = r1[3];

                    r0 += 4;
                    r1 += 4;
                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to4)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const unsigned short* r0 = bottom_blob.batch(b).row<const unsigned short>(i);

                unsigned short* outptr0 = top_blob.batch(b).row<unsigned short>(i * 2);
                unsigned short* outptr1 = top_blob.batch(b).row<unsigned short>(i * 2 + 1);

#if __riscv_vector
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1x8_t _p = __riscv_vlseg8e16_v_u16m1x8(r0, vl);

                    vuint16m1_t _p0 = __riscv_vget_v_u16m1x8_u16m1(_p, 0);
                    vuint16m1_t _p1 = __riscv_vget_v_u16m1x8_u16m1(_p, 1);
                    vuint16m1_t _p2 = __riscv_vget_v_u16m1x8_u16m1(_p, 2);
                    vuint16m1_t _p3 = __riscv_vget_v_u16m1x8_u16m1(_p, 3);
                    vuint16m1_t _p4 = __riscv_vget_v_u16m1x8_u16m1(_p, 4);
                    vuint16m1_t _p5 = __riscv_vget_v_u16m1x8_u16m1(_p, 5);
                    vuint16m1_t _p6 = __riscv_vget_v_u16m1x8_u16m1(_p, 6);
                    vuint16m1_t _p7 = __riscv_vget_v_u16m1x8_u16m1(_p, 7);

                    __riscv_vsseg4e16_v_u16m1x4(outptr0, __riscv_vcreate_v_u16m1x4(_p0, _p1, _p2, _p3), vl);
                    __riscv_vsseg4e16_v_u16m1x4(outptr1, __riscv_vcreate_v_u16m1x4(_p4, _p5, _p6, _p7), vl);

                    r0 += vl * 8;
                    outptr0 += vl * 4;
                    outptr1 += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int j = 0; j < w; j++)
                {
                    outptr0[0] = r0[0];
                    outptr0[1] = r0[1];
                    outptr0[2] = r0[2];
                    outptr0[3] = r0[3];
                    outptr1[0] = r0[4];
                    outptr1[1] = r0[5];
                    outptr1[2] = r0[6];
                    outptr1[3] = r0[7];

                    r0 += 8;
                    outptr0 += 4;
                    outptr1 += 4;
                }
#endif // __riscv_vector
            }
        }

        return 0;
    }

    if (dims == 3 || dims == 4)
    {
        int size = w * h * d;
        int outc = channels * elempack / out_elempack;
        size_t out_elemsize = elemsize / elempack * out_elempack;

        if (dims == 3)
            top_blob.create(w, h, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
        else // if (dims == 4)
            top_blob.create(w, h, d, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        if (pack1to4)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const unsigned short* r0 = bottom_blob.batch(b).channel(q * 4);
                const unsigned short* r1 = bottom_blob.batch(b).channel(q * 4 + 1);
                const unsigned short* r2 = bottom_blob.batch(b).channel(q * 4 + 2);
                const unsigned short* r3 = bottom_blob.batch(b).channel(q * 4 + 3);

                unsigned short* outptr = top_blob.batch(b).channel(q);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m2(n);

                    vuint16m2_t _p0 = __riscv_vle16_v_u16m2(r0, vl);
                    vuint16m2_t _p1 = __riscv_vle16_v_u16m2(r1, vl);
                    vuint16m2_t _p2 = __riscv_vle16_v_u16m2(r2, vl);
                    vuint16m2_t _p3 = __riscv_vle16_v_u16m2(r3, vl);
                    __riscv_vsseg4e16_v_u16m2x4(outptr, __riscv_vcreate_v_u16m2x4(_p0, _p1, _p2, _p3), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    outptr += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;

                    outptr += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to1)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const unsigned short* r0 = bottom_blob.batch(b).channel(q);

                unsigned short* outptr0 = top_blob.batch(b).channel(q * 4);
                unsigned short* outptr1 = top_blob.batch(b).channel(q * 4 + 1);
                unsigned short* outptr2 = top_blob.batch(b).channel(q * 4 + 2);
                unsigned short* outptr3 = top_blob.batch(b).channel(q * 4 + 3);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m2(n);

                    vuint16m2x4_t _p = __riscv_vlseg4e16_v_u16m2x4(r0, vl);
                    __riscv_vse16_v_u16m2(outptr0, __riscv_vget_v_u16m2x4_u16m2(_p, 0), vl);
                    __riscv_vse16_v_u16m2(outptr1, __riscv_vget_v_u16m2x4_u16m2(_p, 1), vl);
                    __riscv_vse16_v_u16m2(outptr2, __riscv_vget_v_u16m2x4_u16m2(_p, 2), vl);
                    __riscv_vse16_v_u16m2(outptr3, __riscv_vget_v_u16m2x4_u16m2(_p, 3), vl);

                    r0 += vl * 4;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];

                    r0 += 4;
                }
#endif // __riscv_vector
            }
        }
        if (pack1to8)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const unsigned short* r0 = bottom_blob.batch(b).channel(q * 8);
                const unsigned short* r1 = bottom_blob.batch(b).channel(q * 8 + 1);
                const unsigned short* r2 = bottom_blob.batch(b).channel(q * 8 + 2);
                const unsigned short* r3 = bottom_blob.batch(b).channel(q * 8 + 3);
                const unsigned short* r4 = bottom_blob.batch(b).channel(q * 8 + 4);
                const unsigned short* r5 = bottom_blob.batch(b).channel(q * 8 + 5);
                const unsigned short* r6 = bottom_blob.batch(b).channel(q * 8 + 6);
                const unsigned short* r7 = bottom_blob.batch(b).channel(q * 8 + 7);

                unsigned short* outptr = top_blob.batch(b).channel(q);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1_t _p0 = __riscv_vle16_v_u16m1(r0, vl);
                    vuint16m1_t _p1 = __riscv_vle16_v_u16m1(r1, vl);
                    vuint16m1_t _p2 = __riscv_vle16_v_u16m1(r2, vl);
                    vuint16m1_t _p3 = __riscv_vle16_v_u16m1(r3, vl);
                    vuint16m1_t _p4 = __riscv_vle16_v_u16m1(r4, vl);
                    vuint16m1_t _p5 = __riscv_vle16_v_u16m1(r5, vl);
                    vuint16m1_t _p6 = __riscv_vle16_v_u16m1(r6, vl);
                    vuint16m1_t _p7 = __riscv_vle16_v_u16m1(r7, vl);
                    __riscv_vsseg8e16_v_u16m1x8(outptr, __riscv_vcreate_v_u16m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);

                    r0 += vl;
                    r1 += vl;
                    r2 += vl;
                    r3 += vl;
                    r4 += vl;
                    r5 += vl;
                    r6 += vl;
                    r7 += vl;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr[0] = *r0++;
                    outptr[1] = *r1++;
                    outptr[2] = *r2++;
                    outptr[3] = *r3++;
                    outptr[4] = *r4++;
                    outptr[5] = *r5++;
                    outptr[6] = *r6++;
                    outptr[7] = *r7++;

                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to1)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const unsigned short* r0 = bottom_blob.batch(b).channel(q);

                unsigned short* outptr0 = top_blob.batch(b).channel(q * 8);
                unsigned short* outptr1 = top_blob.batch(b).channel(q * 8 + 1);
                unsigned short* outptr2 = top_blob.batch(b).channel(q * 8 + 2);
                unsigned short* outptr3 = top_blob.batch(b).channel(q * 8 + 3);
                unsigned short* outptr4 = top_blob.batch(b).channel(q * 8 + 4);
                unsigned short* outptr5 = top_blob.batch(b).channel(q * 8 + 5);
                unsigned short* outptr6 = top_blob.batch(b).channel(q * 8 + 6);
                unsigned short* outptr7 = top_blob.batch(b).channel(q * 8 + 7);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1x8_t _p = __riscv_vlseg8e16_v_u16m1x8(r0, vl);
                    __riscv_vse16_v_u16m1(outptr0, __riscv_vget_v_u16m1x8_u16m1(_p, 0), vl);
                    __riscv_vse16_v_u16m1(outptr1, __riscv_vget_v_u16m1x8_u16m1(_p, 1), vl);
                    __riscv_vse16_v_u16m1(outptr2, __riscv_vget_v_u16m1x8_u16m1(_p, 2), vl);
                    __riscv_vse16_v_u16m1(outptr3, __riscv_vget_v_u16m1x8_u16m1(_p, 3), vl);
                    __riscv_vse16_v_u16m1(outptr4, __riscv_vget_v_u16m1x8_u16m1(_p, 4), vl);
                    __riscv_vse16_v_u16m1(outptr5, __riscv_vget_v_u16m1x8_u16m1(_p, 5), vl);
                    __riscv_vse16_v_u16m1(outptr6, __riscv_vget_v_u16m1x8_u16m1(_p, 6), vl);
                    __riscv_vse16_v_u16m1(outptr7, __riscv_vget_v_u16m1x8_u16m1(_p, 7), vl);

                    r0 += vl * 8;
                    outptr0 += vl;
                    outptr1 += vl;
                    outptr2 += vl;
                    outptr3 += vl;
                    outptr4 += vl;
                    outptr5 += vl;
                    outptr6 += vl;
                    outptr7 += vl;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    *outptr0++ = r0[0];
                    *outptr1++ = r0[1];
                    *outptr2++ = r0[2];
                    *outptr3++ = r0[3];
                    *outptr4++ = r0[4];
                    *outptr5++ = r0[5];
                    *outptr6++ = r0[6];
                    *outptr7++ = r0[7];

                    r0 += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack4to8)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const unsigned short* r0 = bottom_blob.batch(b).channel(q * 2);
                const unsigned short* r1 = bottom_blob.batch(b).channel(q * 2 + 1);

                unsigned short* outptr = top_blob.batch(b).channel(q);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1x4_t _p0 = __riscv_vlseg4e16_v_u16m1x4(r0, vl);
                    vuint16m1x4_t _p1 = __riscv_vlseg4e16_v_u16m1x4(r1, vl);

                    vuint16m1_t _p00 = __riscv_vget_v_u16m1x4_u16m1(_p0, 0);
                    vuint16m1_t _p01 = __riscv_vget_v_u16m1x4_u16m1(_p0, 1);
                    vuint16m1_t _p02 = __riscv_vget_v_u16m1x4_u16m1(_p0, 2);
                    vuint16m1_t _p03 = __riscv_vget_v_u16m1x4_u16m1(_p0, 3);
                    vuint16m1_t _p10 = __riscv_vget_v_u16m1x4_u16m1(_p1, 0);
                    vuint16m1_t _p11 = __riscv_vget_v_u16m1x4_u16m1(_p1, 1);
                    vuint16m1_t _p12 = __riscv_vget_v_u16m1x4_u16m1(_p1, 2);
                    vuint16m1_t _p13 = __riscv_vget_v_u16m1x4_u16m1(_p1, 3);
                    __riscv_vsseg8e16_v_u16m1x8(outptr, __riscv_vcreate_v_u16m1x8(_p00, _p01, _p02, _p03, _p10, _p11, _p12, _p13), vl);

                    r0 += vl * 4;
                    r1 += vl * 4;
                    outptr += vl * 8;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr[0] = r0[0];
                    outptr[1] = r0[1];
                    outptr[2] = r0[2];
                    outptr[3] = r0[3];
                    outptr[4] = r1[0];
                    outptr[5] = r1[1];
                    outptr[6] = r1[2];
                    outptr[7] = r1[3];

                    r0 += 4;
                    r1 += 4;
                    outptr += 8;
                }
#endif // __riscv_vector
            }
        }
        if (pack8to4)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const unsigned short* r0 = bottom_blob.batch(b).channel(q);

                unsigned short* outptr0 = top_blob.batch(b).channel(q * 2);
                unsigned short* outptr1 = top_blob.batch(b).channel(q * 2 + 1);

#if __riscv_vector
                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m1(n);

                    vuint16m1x8_t _p = __riscv_vlseg8e16_v_u16m1x8(r0, vl);

                    vuint16m1_t _p0 = __riscv_vget_v_u16m1x8_u16m1(_p, 0);
                    vuint16m1_t _p1 = __riscv_vget_v_u16m1x8_u16m1(_p, 1);
                    vuint16m1_t _p2 = __riscv_vget_v_u16m1x8_u16m1(_p, 2);
                    vuint16m1_t _p3 = __riscv_vget_v_u16m1x8_u16m1(_p, 3);
                    vuint16m1_t _p4 = __riscv_vget_v_u16m1x8_u16m1(_p, 4);
                    vuint16m1_t _p5 = __riscv_vget_v_u16m1x8_u16m1(_p, 5);
                    vuint16m1_t _p6 = __riscv_vget_v_u16m1x8_u16m1(_p, 6);
                    vuint16m1_t _p7 = __riscv_vget_v_u16m1x8_u16m1(_p, 7);

                    __riscv_vsseg4e16_v_u16m1x4(outptr0, __riscv_vcreate_v_u16m1x4(_p0, _p1, _p2, _p3), vl);
                    __riscv_vsseg4e16_v_u16m1x4(outptr1, __riscv_vcreate_v_u16m1x4(_p4, _p5, _p6, _p7), vl);

                    r0 += vl * 8;
                    outptr0 += vl * 4;
                    outptr1 += vl * 4;
                    n -= vl;
                }
#else  // __riscv_vector
                for (int i = 0; i < size; i++)
                {
                    outptr0[0] = r0[0];
                    outptr0[1] = r0[1];
                    outptr0[2] = r0[2];
                    outptr0[3] = r0[3];
                    outptr1[0] = r0[4];
                    outptr1[1] = r0[5];
                    outptr1[2] = r0[6];
                    outptr1[3] = r0[7];

                    r0 += 8;
                    outptr0 += 4;
                    outptr1 += 4;
                }
#endif // __riscv_vector
            }
        }

        return 0;
    }

    return 0;
}

int Packing_riscv::forward_int8(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
#if __riscv_vector
    if (use_padding)
    {
        return Packing::forward(bottom_blob, top_blob, opt);
    }

    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    if (elempack == out_elempack)
    {
        top_blob = bottom_blob;
        return 0;
    }

    const int packn = csrr_vlenb();
    bool pack1ton = elempack == 1 && out_elempack == packn;
    bool packnto1 = elempack == packn && out_elempack == 1;

    if (!pack1ton && !packnto1)
    {
        const int dims = bottom_blob.dims;
        const bool pack1to_packed = elempack == 1 && out_elempack >= 8;
        const bool packedto1 = out_elempack == 1 && elempack >= 8;
        if (dims >= 2 && dims <= 4 && (pack1to_packed || packedto1))
            return packing_pack1ton_packnto1_rvv(bottom_blob, top_blob, out_elempack, opt);
        if (bottom_blob.dims == 3 || bottom_blob.dims == 4)
            return packing_packed_34(bottom_blob, top_blob, out_elempack, use_padding, opt);

        return Packing::forward(bottom_blob, top_blob, opt);
    }

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    int dims = bottom_blob.dims;
    int batch = bottom_blob.n;

    if (!use_padding)
    {
        // identity if use_padding not allowed
        if (dims == 1 && w * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
        if (dims == 2 && h * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
        if ((dims == 3 || dims == 4) && channels * elempack % out_elempack != 0)
        {
            top_blob = bottom_blob;
            return 0;
        }
    }

    if (dims == 1)
    {
        top_blob = bottom_blob;
        top_blob.w = w * elempack / out_elempack;
        top_blob.cstep = bottom_blob.cstep * elempack / out_elempack;
        top_blob.elemsize = elemsize / elempack * out_elempack;
        top_blob.elempack = out_elempack;
#if NCNN_BATCH
        top_blob.nstep = bottom_blob.nstep * elempack / out_elempack;
#endif
        return 0;
    }

    if (dims == 2)
    {
        int outh = h * elempack / out_elempack;
        size_t out_elemsize = elemsize / elempack * out_elempack;

        top_blob.create(w, outh, out_elemsize, out_elempack, batch, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        if (pack1ton)
        {
            const int total_bi = batch * outh;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / outh;
                int i = bi % outh;
                const signed char* ptr = bottom_blob.batch(b).row<const signed char>(i * packn);
                signed char* outptr = top_blob.batch(b).row<signed char>(i);

                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m1(n);
                    for (int k = 0; k < packn; k += 8)
                    {
                        vint8m1_t _p0 = __riscv_vle8_v_i8m1(ptr + k * w, vl);
                        vint8m1_t _p1 = __riscv_vle8_v_i8m1(ptr + (k + 1) * w, vl);
                        vint8m1_t _p2 = __riscv_vle8_v_i8m1(ptr + (k + 2) * w, vl);
                        vint8m1_t _p3 = __riscv_vle8_v_i8m1(ptr + (k + 3) * w, vl);
                        vint8m1_t _p4 = __riscv_vle8_v_i8m1(ptr + (k + 4) * w, vl);
                        vint8m1_t _p5 = __riscv_vle8_v_i8m1(ptr + (k + 5) * w, vl);
                        vint8m1_t _p6 = __riscv_vle8_v_i8m1(ptr + (k + 6) * w, vl);
                        vint8m1_t _p7 = __riscv_vle8_v_i8m1(ptr + (k + 7) * w, vl);
                        __riscv_vssseg8e8_v_i8m1x8(outptr + k, packn, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);
                    }
                    ptr += vl;
                    outptr += vl * packn;
                    n -= vl;
                }
            }
        }

        if (packnto1)
        {
            const int total_bi = batch * h;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bi = 0; bi < total_bi; bi++)
            {
                int b = bi / h;
                int i = bi % h;
                const signed char* ptr = bottom_blob.batch(b).row<const signed char>(i);
                signed char* outptr = top_blob.batch(b).row<signed char>(i * packn);

                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m1(n);
                    for (int k = 0; k < packn; k += 8)
                    {
                        vint8m1x8_t _p = __riscv_vlsseg8e8_v_i8m1x8(ptr + k, packn, vl);
                        __riscv_vse8_v_i8m1(outptr + k * w, __riscv_vget_v_i8m1x8_i8m1(_p, 0), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 1) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 1), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 2) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 2), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 3) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 3), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 4) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 4), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 5) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 5), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 6) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 6), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 7) * w, __riscv_vget_v_i8m1x8_i8m1(_p, 7), vl);
                    }
                    ptr += vl * packn;
                    outptr += vl;
                    n -= vl;
                }
            }
        }

        return 0;
    }

    if (dims == 3 || dims == 4)
    {
        int size = w * h * d;
        int outc = channels * elempack / out_elempack;
        size_t out_elemsize = elemsize / elempack * out_elempack;

        if (dims == 3)
            top_blob.create(w, h, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
        else // if (dims == 4)
            top_blob.create(w, h, d, outc, out_elemsize, out_elempack, batch, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        if (pack1ton)
        {
            const int total_bq = batch * outc;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / outc;
                int q = bq % outc;
                const signed char* ptr = bottom_blob.batch(b).channel(q * packn);
                signed char* outptr = top_blob.batch(b).channel(q);

                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m1(n);
                    for (int k = 0; k < packn; k += 8)
                    {
                        vint8m1_t _p0 = __riscv_vle8_v_i8m1(ptr + k * bottom_blob.cstep, vl);
                        vint8m1_t _p1 = __riscv_vle8_v_i8m1(ptr + (k + 1) * bottom_blob.cstep, vl);
                        vint8m1_t _p2 = __riscv_vle8_v_i8m1(ptr + (k + 2) * bottom_blob.cstep, vl);
                        vint8m1_t _p3 = __riscv_vle8_v_i8m1(ptr + (k + 3) * bottom_blob.cstep, vl);
                        vint8m1_t _p4 = __riscv_vle8_v_i8m1(ptr + (k + 4) * bottom_blob.cstep, vl);
                        vint8m1_t _p5 = __riscv_vle8_v_i8m1(ptr + (k + 5) * bottom_blob.cstep, vl);
                        vint8m1_t _p6 = __riscv_vle8_v_i8m1(ptr + (k + 6) * bottom_blob.cstep, vl);
                        vint8m1_t _p7 = __riscv_vle8_v_i8m1(ptr + (k + 7) * bottom_blob.cstep, vl);
                        __riscv_vssseg8e8_v_i8m1x8(outptr + k, packn, __riscv_vcreate_v_i8m1x8(_p0, _p1, _p2, _p3, _p4, _p5, _p6, _p7), vl);
                    }
                    ptr += vl;
                    outptr += vl * packn;
                    n -= vl;
                }
            }
        }

        if (packnto1)
        {
            const int total_bq = batch * channels;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bq = 0; bq < total_bq; bq++)
            {
                int b = bq / channels;
                int q = bq % channels;
                const signed char* ptr = bottom_blob.batch(b).channel(q);
                signed char* outptr = top_blob.batch(b).channel(q * packn);

                int n = size;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e8m1(n);
                    for (int k = 0; k < packn; k += 8)
                    {
                        vint8m1x8_t _p = __riscv_vlsseg8e8_v_i8m1x8(ptr + k, packn, vl);
                        __riscv_vse8_v_i8m1(outptr + k * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 0), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 1) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 1), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 2) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 2), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 3) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 3), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 4) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 4), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 5) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 5), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 6) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 6), vl);
                        __riscv_vse8_v_i8m1(outptr + (k + 7) * top_blob.cstep, __riscv_vget_v_i8m1x8_i8m1(_p, 7), vl);
                    }
                    ptr += vl * packn;
                    outptr += vl;
                    n -= vl;
                }
            }
        }

        return 0;
    }

    return 0;
#else  // __riscv_vector
    return Packing::forward(bottom_blob, top_blob, opt);
#endif // __riscv_vector
}

} // namespace ncnn
