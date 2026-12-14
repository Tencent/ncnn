// SPDX-License-Identifier: BSD-3-Clause

#include "pixelshuffle_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

#include "riscv_usability.h"

#include "cpu.h"

namespace ncnn {

PixelShuffle_riscv::PixelShuffle_riscv()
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

int PixelShuffle_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    if (bottom_blob.elembits() == 16 && (opt.use_fp16_storage || opt.use_bf16_storage))
        return forward_bf16s_fp16s(bottom_blob, top_blob, opt);

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    int outw = w * upscale_factor;
    int outh = h * upscale_factor;
    int outc = channels * elempack / (upscale_factor * upscale_factor);
    int out_elempack = 1;
#if __riscv_vector
    const int packn = csrr_vlenb() / 4;
    if (opt.use_packing_layout)
        out_elempack = outc % packn == 0 ? packn : 1;
#endif // __riscv_vector
    size_t out_elemsize = elemsize / elempack * out_elempack;

    top_blob.create(outw, outh, outc / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

#if __riscv_vector
    if (elempack == packn && out_elempack == packn && mode == 0 && upscale_factor == 2)
    {
        const size_t vl = __riscv_vsetvl_e32m1(packn / 4);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (size_t i = 0; i < (size_t)(outc / packn) * h; i++)
        {
            int p = i / h;
            int y = i % h;
            Mat m = top_blob.channel(p);

            for (int k = 0; k < 4; k++)
            {
                const float* sptr = bottom_blob.channel(p * 4 + k).row(y);
                float* outptr0 = m.row(y * 2) + k * vl;
                float* outptr1 = m.row(y * 2 + 1) + k * vl;

                for (int j = 0; j < w; j++)
                {
                    vfloat32m1x4_t _p = __riscv_vlseg4e32_v_f32m1x4(sptr, vl);
                    __riscv_vse32_v_f32m1(outptr0, __riscv_vget_v_f32m1x4_f32m1(_p, 0), vl);
                    __riscv_vse32_v_f32m1(outptr0 + packn, __riscv_vget_v_f32m1x4_f32m1(_p, 1), vl);
                    __riscv_vse32_v_f32m1(outptr1, __riscv_vget_v_f32m1x4_f32m1(_p, 2), vl);
                    __riscv_vse32_v_f32m1(outptr1 + packn, __riscv_vget_v_f32m1x4_f32m1(_p, 3), vl);

                    sptr += packn;
                    outptr0 += packn * 2;
                    outptr1 += packn * 2;
                }
            }
        }

        return 0;
    }

    if (elempack == packn && out_elempack == packn && mode == 1)
    {
        const size_t vl = __riscv_vsetvl_e32m1(packn);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (size_t i = 0; i < (size_t)(outc / packn) * outh; i++)
        {
            int p = i / outh;
            int y = i % outh;
            int sh = y % upscale_factor;
            Mat m = top_blob.channel(p);

            for (int sw = 0; sw < upscale_factor; sw++)
            {
                int q = (sh * upscale_factor + sw) * (outc / packn) + p;
                const float* sptr = bottom_blob.channel(q).row(y / upscale_factor);
                float* outptr = m.row(y) + sw * packn;
                for (int j = 0; j < w; j++)
                {
                    __riscv_vse32_v_f32m1(outptr, __riscv_vle32_v_f32m1(sptr, vl), vl);
                    sptr += packn;
                    outptr += upscale_factor * packn;
                }
            }
        }

        return 0;
    }
#endif // __riscv_vector

    #pragma omp parallel for num_threads(opt.num_threads)
    for (size_t ps = 0; ps < (size_t)(outc / out_elempack) * upscale_factor; ps++)
    {
        int p = ps / upscale_factor;
        int sh = ps % upscale_factor;
        Mat m = top_blob.channel(p);

#if __riscv_vector
        if (elempack == 1 && out_elempack == 1 && upscale_factor >= 2 && upscale_factor <= 4)
        {
            int q = mode == 0 ? (p * upscale_factor + sh) * upscale_factor : sh * upscale_factor * outc + p;
            int step = mode == 0 ? 1 : outc;
            const float* sptr0 = bottom_blob.channel(q);
            const float* sptr1 = bottom_blob.channel(q + step);
            const float* sptr2 = upscale_factor >= 3 ? (const float*)bottom_blob.channel(q + step * 2) : 0;
            const float* sptr3 = upscale_factor == 4 ? (const float*)bottom_blob.channel(q + step * 3) : 0;

            for (int i = 0; i < h; i++)
            {
                float* outptr = m.row(i * upscale_factor + sh);
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m2(n);
                    vfloat32m2_t _p0 = __riscv_vle32_v_f32m2(sptr0, vl);
                    vfloat32m2_t _p1 = __riscv_vle32_v_f32m2(sptr1, vl);
                    if (upscale_factor == 2)
                    {
                        __riscv_vsseg2e32_v_f32m2x2(outptr, __riscv_vcreate_v_f32m2x2(_p0, _p1), vl);
                    }
                    else if (upscale_factor == 3)
                    {
                        vfloat32m2_t _p2 = __riscv_vle32_v_f32m2(sptr2, vl);
                        __riscv_vsseg3e32_v_f32m2x3(outptr, __riscv_vcreate_v_f32m2x3(_p0, _p1, _p2), vl);
                        sptr2 += vl;
                    }
                    else
                    {
                        vfloat32m2_t _p2 = __riscv_vle32_v_f32m2(sptr2, vl);
                        vfloat32m2_t _p3 = __riscv_vle32_v_f32m2(sptr3, vl);
                        __riscv_vsseg4e32_v_f32m2x4(outptr, __riscv_vcreate_v_f32m2x4(_p0, _p1, _p2, _p3), vl);
                        sptr2 += vl;
                        sptr3 += vl;
                    }

                    sptr0 += vl;
                    sptr1 += vl;
                    outptr += vl * upscale_factor;
                    n -= vl;
                }
            }

            continue;
        }
#endif // __riscv_vector

        for (int sw = 0; sw < upscale_factor; sw++)
        {
            for (int k = 0; k < out_elempack; k++)
            {
                int c = p * out_elempack + k;
                int q = mode == 0 ? (c * upscale_factor + sh) * upscale_factor + sw : (sh * upscale_factor + sw) * outc + c;
                const float* sptr = (const float*)bottom_blob.channel(q / elempack) + q % elempack;

                for (int i = 0; i < h; i++)
                {
                    float* outptr = m.row(i * upscale_factor + sh) + sw * out_elempack + k;
#if __riscv_vector
                    int n = w;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m2(n);
                        vfloat32m2_t _p = __riscv_vlse32_v_f32m2(sptr, elempack * sizeof(float), vl);
                        __riscv_vsse32_v_f32m2(outptr, upscale_factor * out_elemsize, _p, vl);
                        sptr += vl * elempack;
                        outptr += vl * upscale_factor * out_elempack;
                        n -= vl;
                    }
#else
                    for (int j = 0; j < w; j++)
                    {
                        outptr[0] = sptr[0];
                        sptr++;
                        outptr += upscale_factor;
                    }
#endif // __riscv_vector
                }
            }
        }
    }

    return 0;
}

int PixelShuffle_riscv::forward_bf16s_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    int outw = w * upscale_factor;
    int outh = h * upscale_factor;
    int outc = channels * elempack / (upscale_factor * upscale_factor);
    int out_elempack = 1;
#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
    if (opt.use_packing_layout)
        out_elempack = outc % packn == 0 ? packn : 1;
#endif // __riscv_vector
    size_t out_elemsize = elemsize / elempack * out_elempack;

    top_blob.create(outw, outh, outc / out_elempack, out_elemsize, out_elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

#if __riscv_vector
    if (elempack == packn && out_elempack == packn && mode == 0 && upscale_factor == 2)
    {
        const size_t vl = __riscv_vsetvl_e16m1(packn / 4);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (size_t i = 0; i < (size_t)(outc / packn) * h; i++)
        {
            int p = i / h;
            int y = i % h;
            Mat m = top_blob.channel(p);

            for (int k = 0; k < 4; k++)
            {
                const unsigned short* sptr = bottom_blob.channel(p * 4 + k).row<unsigned short>(y);
                unsigned short* outptr0 = m.row<unsigned short>(y * 2) + k * vl;
                unsigned short* outptr1 = m.row<unsigned short>(y * 2 + 1) + k * vl;

                for (int j = 0; j < w; j++)
                {
                    vuint16m1x4_t _p = __riscv_vlseg4e16_v_u16m1x4(sptr, vl);
                    __riscv_vse16_v_u16m1(outptr0, __riscv_vget_v_u16m1x4_u16m1(_p, 0), vl);
                    __riscv_vse16_v_u16m1(outptr0 + packn, __riscv_vget_v_u16m1x4_u16m1(_p, 1), vl);
                    __riscv_vse16_v_u16m1(outptr1, __riscv_vget_v_u16m1x4_u16m1(_p, 2), vl);
                    __riscv_vse16_v_u16m1(outptr1 + packn, __riscv_vget_v_u16m1x4_u16m1(_p, 3), vl);

                    sptr += packn;
                    outptr0 += packn * 2;
                    outptr1 += packn * 2;
                }
            }
        }

        return 0;
    }

    if (elempack == packn && out_elempack == packn && mode == 1)
    {
        const size_t vl = __riscv_vsetvl_e16m1(packn);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (size_t i = 0; i < (size_t)(outc / packn) * outh; i++)
        {
            int p = i / outh;
            int y = i % outh;
            int sh = y % upscale_factor;
            Mat m = top_blob.channel(p);

            for (int sw = 0; sw < upscale_factor; sw++)
            {
                int q = (sh * upscale_factor + sw) * (outc / packn) + p;
                const unsigned short* sptr = bottom_blob.channel(q).row<unsigned short>(y / upscale_factor);
                unsigned short* outptr = m.row<unsigned short>(y) + sw * packn;
                for (int j = 0; j < w; j++)
                {
                    __riscv_vse16_v_u16m1(outptr, __riscv_vle16_v_u16m1(sptr, vl), vl);
                    sptr += packn;
                    outptr += upscale_factor * packn;
                }
            }
        }

        return 0;
    }
#endif // __riscv_vector

    #pragma omp parallel for num_threads(opt.num_threads)
    for (size_t ps = 0; ps < (size_t)(outc / out_elempack) * upscale_factor; ps++)
    {
        int p = ps / upscale_factor;
        int sh = ps % upscale_factor;
        Mat m = top_blob.channel(p);

#if __riscv_vector
        if (elempack == 1 && out_elempack == 1 && upscale_factor >= 2 && upscale_factor <= 4)
        {
            int q = mode == 0 ? (p * upscale_factor + sh) * upscale_factor : sh * upscale_factor * outc + p;
            int step = mode == 0 ? 1 : outc;
            const unsigned short* sptr0 = bottom_blob.channel(q);
            const unsigned short* sptr1 = bottom_blob.channel(q + step);
            const unsigned short* sptr2 = upscale_factor >= 3 ? (const unsigned short*)bottom_blob.channel(q + step * 2) : 0;
            const unsigned short* sptr3 = upscale_factor == 4 ? (const unsigned short*)bottom_blob.channel(q + step * 3) : 0;

            for (int i = 0; i < h; i++)
            {
                unsigned short* outptr = m.row<unsigned short>(i * upscale_factor + sh);
                int n = w;
                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e16m2(n);
                    vuint16m2_t _p0 = __riscv_vle16_v_u16m2(sptr0, vl);
                    vuint16m2_t _p1 = __riscv_vle16_v_u16m2(sptr1, vl);
                    if (upscale_factor == 2)
                    {
                        __riscv_vsseg2e16_v_u16m2x2(outptr, __riscv_vcreate_v_u16m2x2(_p0, _p1), vl);
                    }
                    else if (upscale_factor == 3)
                    {
                        vuint16m2_t _p2 = __riscv_vle16_v_u16m2(sptr2, vl);
                        __riscv_vsseg3e16_v_u16m2x3(outptr, __riscv_vcreate_v_u16m2x3(_p0, _p1, _p2), vl);
                        sptr2 += vl;
                    }
                    else
                    {
                        vuint16m2_t _p2 = __riscv_vle16_v_u16m2(sptr2, vl);
                        vuint16m2_t _p3 = __riscv_vle16_v_u16m2(sptr3, vl);
                        __riscv_vsseg4e16_v_u16m2x4(outptr, __riscv_vcreate_v_u16m2x4(_p0, _p1, _p2, _p3), vl);
                        sptr2 += vl;
                        sptr3 += vl;
                    }

                    sptr0 += vl;
                    sptr1 += vl;
                    outptr += vl * upscale_factor;
                    n -= vl;
                }
            }

            continue;
        }
#endif // __riscv_vector

        for (int sw = 0; sw < upscale_factor; sw++)
        {
            for (int k = 0; k < out_elempack; k++)
            {
                int c = p * out_elempack + k;
                int q = mode == 0 ? (c * upscale_factor + sh) * upscale_factor + sw : (sh * upscale_factor + sw) * outc + c;
                const unsigned short* sptr = (const unsigned short*)bottom_blob.channel(q / elempack) + q % elempack;

                for (int i = 0; i < h; i++)
                {
                    unsigned short* outptr = m.row<unsigned short>(i * upscale_factor + sh) + sw * out_elempack + k;
#if __riscv_vector
                    int n = w;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e16m2(n);
                        vuint16m2_t _p = __riscv_vlse16_v_u16m2(sptr, elempack * sizeof(unsigned short), vl);
                        __riscv_vsse16_v_u16m2(outptr, upscale_factor * out_elemsize, _p, vl);
                        sptr += vl * elempack;
                        outptr += vl * upscale_factor * out_elempack;
                        n -= vl;
                    }
#else
                    for (int j = 0; j < w; j++)
                    {
                        outptr[0] = sptr[0];
                        sptr++;
                        outptr += upscale_factor;
                    }
#endif // __riscv_vector
                }
            }
        }
    }

    return 0;
}

} // namespace ncnn
