// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_ARM82 && __aarch64__ && !__ARM_FEATURE_FP16_VECTOR_ARITHMETIC
int interp_fp16s_asimdhp(const Mat& bottom_blob, Mat& top_blob, int outw, int outh, int resize_type, float width_scale, float height_scale, int align_corner, bool use_output_width, bool use_output_height, const Option& opt);
int interp_fp16sa_asimdhp(const Mat& bottom_blob, Mat& top_blob, int outw, int outh, int resize_type, float width_scale, float height_scale, int align_corner, bool use_output_width, bool use_output_height, const Option& opt);
#endif

#if __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

#include "interp_bicubic_fp16s.h"
#include "interp_bicubic_pack4_fp16s.h"
#include "interp_bicubic_pack8_fp16s.h"
#include "interp_bilinear_fp16s.h"
#include "interp_bilinear_pack4_fp16s.h"
#include "interp_bilinear_pack8_fp16s.h"

static int interp_fp16s(const Mat& bottom_blob, Mat& top_blob, int outw, int outh, int resize_type, float width_scale, float height_scale, int align_corner, bool use_output_width, bool use_output_height, const Option& opt)
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;

    if (dims == 1)
    {
        if (elempack == 4)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                Mat top_blob_c = top_blob.channel(q);
                float16x4_t _v = vld1_f16((const __fp16*)bottom_blob + q * 4);
                top_blob_c.fill(_v);
            }

            return 0;
        }

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < w; q++)
        {
            Mat top_blob_c = top_blob.channel(q);
            const __fp16* ptr = bottom_blob;
            top_blob_c.fill(ptr[q]);
        }

        return 0;
    }

    if (dims == 2)
    {
        if (elempack == 4)
        {
            if (resize_type == 1) // nearest
            {
                const float ws = use_output_width ? w / (float)outw : 1.f / width_scale;

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    for (int x = 0; x < outw; x++)
                    {
                        int in_x = std::min((int)(x * ws), (w - 1));

                        float16x4_t _p = vld1_f16(ptr + in_x * 4);
                        vst1_f16(outptr, _p);

                        outptr += 4;
                    }
                }
            }

            if (resize_type == 2) // bilinear
            {
                int* buf = new int[outw + outw * 2];

                int* xofs = buf;
                float* alpha = (float*)(buf + outw);

                const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
                linear_coeffs(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    const float* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * 4;
                        const __fp16* Sp = ptr + sx;

                        float32x2_t _a01 = vld1_f32(alphap);

                        float32x4_t _S0 = vcvt_f32_f16(vld1_f16(Sp));
                        float32x4_t _S1 = vcvt_f32_f16(vld1_f16(Sp + 4));
                        float32x4_t _p = vmulq_lane_f32(_S0, _a01, 0);
                        _p = vmlaq_lane_f32(_p, _S1, _a01, 1);
                        vst1_f16(outptr, vcvt_f16_f32(_p));

                        alphap += 2;
                        outptr += 4;
                    }
                }

                delete[] buf;
            }

            if (resize_type == 3) // bicubic
            {
                int* buf = new int[outw + outw * 4];

                int* xofs = buf;
                float* alpha = (float*)(buf + outw);

                const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
                cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    const float* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * 4;
                        const __fp16* Sp = ptr + sx;

                        float32x4_t _a0123 = vld1q_f32(alphap);

                        float32x4_t _S0 = vcvt_f32_f16(vld1_f16(Sp - 4));
                        float32x4_t _S1 = vcvt_f32_f16(vld1_f16(Sp + 0));
                        float32x4_t _S2 = vcvt_f32_f16(vld1_f16(Sp + 4));
                        float32x4_t _S3 = vcvt_f32_f16(vld1_f16(Sp + 8));
                        float32x4_t _p = vmulq_laneq_f32(_S0, _a0123, 0);
                        _p = vfmaq_laneq_f32(_p, _S1, _a0123, 1);
                        _p = vfmaq_laneq_f32(_p, _S2, _a0123, 2);
                        _p = vfmaq_laneq_f32(_p, _S3, _a0123, 3);
                        vst1_f16(outptr, vcvt_f16_f32(_p));

                        alphap += 4;
                        outptr += 4;
                    }
                }

                delete[] buf;
            }

            return 0;
        }

        if (resize_type == 1) // nearest
        {
            const float ws = use_output_width ? w / (float)outw : 1.f / width_scale;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                __fp16* outptr = top_blob.row<__fp16>(y);
                for (int x = 0; x < outw; x++)
                {
                    int in_x = std::min((int)(x * ws), (w - 1));
                    *outptr++ = ptr[in_x];
                }
            }
        }

        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outw * 2];

            int* xofs = buf;
            float* alpha = (float*)(buf + outw);

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs(w, outw, ws, xofs, alpha, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                __fp16* outptr = top_blob.row<__fp16>(y);
                const float* alphap = alpha;

                for (int x = 0; x < outw; x++)
                {
                    int sx = xofs[x];
                    const __fp16* Sp = ptr + sx;
                    float a0 = alphap[0];
                    float a1 = alphap[1];
                    *outptr++ = (__fp16)((float)Sp[0] * a0 + (float)Sp[1] * a1);
                    alphap += 2;
                }
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outw * 4];

            int* xofs = buf;
            float* alpha = (float*)(buf + outw);

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                __fp16* outptr = top_blob.row<__fp16>(y);
                const float* alphap = alpha;

                for (int x = 0; x < outw; x++)
                {
                    int sx = xofs[x];
                    const __fp16* Sp = ptr + sx;
                    float a0 = alphap[0];
                    float a1 = alphap[1];
                    float a2 = alphap[2];
                    float a3 = alphap[3];
                    *outptr++ = (__fp16)((float)Sp[-1] * a0 + (float)Sp[0] * a1 + (float)Sp[1] * a2 + (float)Sp[2] * a3);
                    alphap += 4;
                }
            }

            delete[] buf;
        }

        return 0;
    }

    if (elempack == 4)
    {
        if (resize_type == 1) // nearest
        {
            const float hs = use_output_height ? h / (float)outh : 1.f / height_scale;
            const float ws = use_output_width ? w / (float)outw : 1.f / width_scale;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                for (int y = 0; y < outh; y++)
                {
                    int in_y = std::min((int)(y * hs), (h - 1));

                    const __fp16* ptr = src.row<const __fp16>(in_y);
                    __fp16* outptr = dst.row<__fp16>(y);
                    for (int x = 0; x < outw; x++)
                    {
                        int in_x = std::min((int)(x * ws), (w - 1));

                        float16x4_t _p = vld1_f16(ptr + in_x * 4);
                        vst1_f16(outptr, _p);

                        outptr += 4;
                    }
                }
            }
        }

        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outh + outw * 2 + outh * 2];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            float* alpha = (float*)(buf + outw + outh);           //new float[outw * 2];
            float* beta = (float*)(buf + outw + outh + outw * 2); //new float[outh * 2];

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs(w, outw, ws, xofs, alpha, align_corner);
            const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
            linear_coeffs(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bilinear_image_pack4_fp16s(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outh + outw * 4 + outh * 4];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            float* alpha = (float*)(buf + outw + outh);           //new float[outw * 4];
            float* beta = (float*)(buf + outw + outh + outw * 4); //new float[outh * 4];

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);
            const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
            cubic_coeffs(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bicubic_image_pack4_fp16s(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        return 0;
    }

    if (resize_type == 1) // nearest
    {
        const float hs = use_output_height ? h / (float)outh : 1.f / height_scale;
        const float ws = use_output_width ? w / (float)outw : 1.f / width_scale;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            for (int y = 0; y < outh; y++)
            {
                int in_y = std::min((int)(y * hs), (h - 1));

                const __fp16* ptr = src.row<const __fp16>(in_y);
                __fp16* outptr = dst.row<__fp16>(y);
                for (int x = 0; x < outw; x++)
                {
                    int in_x = std::min((int)(x * ws), (w - 1));
                    *outptr++ = ptr[in_x];
                }
            }
        }
    }

    if (resize_type == 2) // bilinear
    {
        int* buf = new int[outw + outh + outw * 2 + outh * 2];

        int* xofs = buf;        //new int[outw];
        int* yofs = buf + outw; //new int[outh];

        float* alpha = (float*)(buf + outw + outh);           //new float[outw * 2];
        float* beta = (float*)(buf + outw + outh + outw * 2); //new float[outh * 2];

        const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
        linear_coeffs(w, outw, ws, xofs, alpha, align_corner);
        const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
        linear_coeffs(h, outh, hs, yofs, beta, align_corner);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            resize_bilinear_image_fp16s(src, dst, alpha, xofs, beta, yofs);
        }

        delete[] buf;
    }

    if (resize_type == 3) // bicubic
    {
        int* buf = new int[outw + outh + outw * 4 + outh * 4];

        int* xofs = buf;        //new int[outw];
        int* yofs = buf + outw; //new int[outh];

        float* alpha = (float*)(buf + outw + outh);           //new float[outw * 4];
        float* beta = (float*)(buf + outw + outh + outw * 4); //new float[outh * 4];

        const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
        cubic_coeffs(w, outw, ws, xofs, alpha, align_corner);
        const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
        cubic_coeffs(h, outh, hs, yofs, beta, align_corner);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            resize_bicubic_image_fp16s(src, dst, alpha, xofs, beta, yofs);
        }

        delete[] buf;
    }

    return 0;
}

static int interp_fp16sa(const Mat& bottom_blob, Mat& top_blob, int outw, int outh, int resize_type, float width_scale, float height_scale, int align_corner, bool use_output_width, bool use_output_height, const Option& opt)
{
    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;

    if (dims == 1)
    {
        if (elempack == 8)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                Mat top_blob_c = top_blob.channel(q);
                float16x8_t _v = vld1q_f16((const __fp16*)bottom_blob + q * 8);
                top_blob_c.fill(_v);
            }

            return 0;
        }

        return 0;
    }

    if (dims == 2)
    {
        if (elempack == 8)
        {
            if (resize_type == 1) // nearest
            {
                const float ws = use_output_width ? w / (float)outw : 1.f / width_scale;

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    for (int x = 0; x < outw; x++)
                    {
                        int in_x = std::min((int)(x * ws), (w - 1));

                        float16x8_t _p = vld1q_f16(ptr + in_x * 8);
                        vst1q_f16(outptr, _p);

                        outptr += 8;
                    }
                }
            }

            if (resize_type == 2) // bilinear
            {
                int* buf = new int[outw + outw * 2];

                int* xofs = buf;
                __fp16* alpha = (__fp16*)(buf + outw);

                const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
                linear_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    const __fp16* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * 8;
                        const __fp16* Sp = ptr + sx;

                        float16x4_t _a01 = vld1_f16(alphap);

                        float16x8_t _S0 = vld1q_f16(Sp);
                        float16x8_t _S1 = vld1q_f16(Sp + 8);
                        float16x8_t _p = vmulq_lane_f16(_S0, _a01, 0);
                        _p = vfmaq_lane_f16(_p, _S1, _a01, 1);
                        vst1q_f16(outptr, _p);

                        alphap += 2;
                        outptr += 8;
                    }
                }

                delete[] buf;
            }

            if (resize_type == 3) // bicubic
            {
                int* buf = new int[outw + outw * 4];

                int* xofs = buf;
                __fp16* alpha = (__fp16*)(buf + outw);

                const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
                cubic_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    const __fp16* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * 8;
                        const __fp16* Sp = ptr + sx;

                        float16x4_t _a0123 = vld1_f16(alphap);

                        float16x8_t _S0 = vld1q_f16(Sp - 8);
                        float16x8_t _S1 = vld1q_f16(Sp + 0);
                        float16x8_t _S2 = vld1q_f16(Sp + 8);
                        float16x8_t _S3 = vld1q_f16(Sp + 16);
                        float16x8_t _p = vmulq_lane_f16(_S0, _a0123, 0);
                        _p = vfmaq_lane_f16(_p, _S1, _a0123, 1);
                        _p = vfmaq_lane_f16(_p, _S2, _a0123, 2);
                        _p = vfmaq_lane_f16(_p, _S3, _a0123, 3);
                        vst1q_f16(outptr, _p);

                        alphap += 4;
                        outptr += 8;
                    }
                }

                delete[] buf;
            }

            return 0;
        }

        if (elempack == 4)
        {
            if (resize_type == 2) // bilinear
            {
                int* buf = new int[outw + outw * 2];

                int* xofs = buf;
                __fp16* alpha = (__fp16*)(buf + outw);

                const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
                linear_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    const __fp16* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * 4;
                        const __fp16* Sp = ptr + sx;

                        float16x4_t _a01 = vld1_f16(alphap);

                        float16x4_t _S0 = vld1_f16(Sp);
                        float16x4_t _S1 = vld1_f16(Sp + 4);
                        float16x4_t _p = vmul_lane_f16(_S0, _a01, 0);
                        _p = vfma_lane_f16(_p, _S1, _a01, 1);
                        vst1_f16(outptr, _p);

                        alphap += 2;
                        outptr += 4;
                    }
                }

                delete[] buf;
            }

            if (resize_type == 3) // bicubic
            {
                int* buf = new int[outw + outw * 4];

                int* xofs = buf;
                __fp16* alpha = (__fp16*)(buf + outw);

                const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
                cubic_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int y = 0; y < h; y++)
                {
                    const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                    __fp16* outptr = top_blob.row<__fp16>(y);
                    const __fp16* alphap = alpha;

                    for (int x = 0; x < outw; x++)
                    {
                        int sx = xofs[x] * 4;
                        const __fp16* Sp = ptr + sx;

                        float16x4_t _a0123 = vld1_f16(alphap);

                        float16x4_t _S0 = vld1_f16(Sp - 4);
                        float16x4_t _S1 = vld1_f16(Sp + 0);
                        float16x4_t _S2 = vld1_f16(Sp + 4);
                        float16x4_t _S3 = vld1_f16(Sp + 8);
                        float16x4_t _p = vmul_lane_f16(_S0, _a0123, 0);
                        _p = vfma_lane_f16(_p, _S1, _a0123, 1);
                        _p = vfma_lane_f16(_p, _S2, _a0123, 2);
                        _p = vfma_lane_f16(_p, _S3, _a0123, 3);
                        vst1_f16(outptr, _p);

                        alphap += 4;
                        outptr += 4;
                    }
                }

                delete[] buf;
            }

            return 0;
        }

        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outw * 2];

            int* xofs = buf;
            __fp16* alpha = (__fp16*)(buf + outw);

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                __fp16* outptr = top_blob.row<__fp16>(y);
                const __fp16* alphap = alpha;

                for (int x = 0; x < outw; x++)
                {
                    int sx = xofs[x];
                    const __fp16* Sp = ptr + sx;
                    __fp16 a0 = alphap[0];
                    __fp16 a1 = alphap[1];
                    *outptr++ = Sp[0] * a0 + Sp[1] * a1;
                    alphap += 2;
                }
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outw * 4];

            int* xofs = buf;
            __fp16* alpha = (__fp16*)(buf + outw);

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int y = 0; y < h; y++)
            {
                const __fp16* ptr = bottom_blob.row<const __fp16>(y);
                __fp16* outptr = top_blob.row<__fp16>(y);
                const __fp16* alphap = alpha;

                for (int x = 0; x < outw; x++)
                {
                    int sx = xofs[x];
                    const __fp16* Sp = ptr + sx;
                    __fp16 a0 = alphap[0];
                    __fp16 a1 = alphap[1];
                    __fp16 a2 = alphap[2];
                    __fp16 a3 = alphap[3];
                    *outptr++ = Sp[-1] * a0 + Sp[0] * a1 + Sp[1] * a2 + Sp[2] * a3;
                    alphap += 4;
                }
            }

            delete[] buf;
        }

        return 0;
    }

    if (elempack == 8)
    {
        if (resize_type == 1) // nearest
        {
            const float hs = use_output_height ? h / (float)outh : 1.f / height_scale;
            const float ws = use_output_width ? w / (float)outw : 1.f / width_scale;

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                for (int y = 0; y < outh; y++)
                {
                    int in_y = std::min((int)(y * hs), (h - 1));

                    const __fp16* ptr = src.row<const __fp16>(in_y);
                    __fp16* outptr = dst.row<__fp16>(y);
                    for (int x = 0; x < outw; x++)
                    {
                        int in_x = std::min((int)(x * ws), (w - 1));

                        float16x8_t _p = vld1q_f16(ptr + in_x * 8);
                        vst1q_f16(outptr, _p);

                        outptr += 8;
                    }
                }
            }
        }

        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outh + outw * 2 + outh * 2];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            __fp16* alpha = (__fp16*)(buf + outw + outh);           //new __fp16[outw * 2];
            __fp16* beta = (__fp16*)(buf + outw + outh + outw * 2); //new __fp16[outh * 2];

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);
            const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
            linear_coeffs_fp16sa(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bilinear_image_pack8_fp16sa(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outh + outw * 4 + outh * 4];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            __fp16* alpha = (__fp16*)(buf + outw + outh);           //new __fp16[outw * 4];
            __fp16* beta = (__fp16*)(buf + outw + outh + outw * 4); //new __fp16[outh * 4];

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);
            const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
            cubic_coeffs_fp16sa(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bicubic_image_pack8_fp16sa(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        return 0;
    }

    if (elempack == 4)
    {
        if (resize_type == 2) // bilinear
        {
            int* buf = new int[outw + outh + outw * 2 + outh * 2];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            __fp16* alpha = (__fp16*)(buf + outw + outh);           //new __fp16[outw * 2];
            __fp16* beta = (__fp16*)(buf + outw + outh + outw * 2); //new __fp16[outh * 2];

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            linear_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);
            const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
            linear_coeffs_fp16sa(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bilinear_image_pack4_fp16sa(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        if (resize_type == 3) // bicubic
        {
            int* buf = new int[outw + outh + outw * 4 + outh * 4];

            int* xofs = buf;        //new int[outw];
            int* yofs = buf + outw; //new int[outh];

            __fp16* alpha = (__fp16*)(buf + outw + outh);           //new __fp16[outw * 4];
            __fp16* beta = (__fp16*)(buf + outw + outh + outw * 4); //new __fp16[outh * 4];

            const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
            cubic_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);
            const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
            cubic_coeffs_fp16sa(h, outh, hs, yofs, beta, align_corner);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat src = bottom_blob.channel(q);
                Mat dst = top_blob.channel(q);

                resize_bicubic_image_pack4_fp16sa(src, dst, alpha, xofs, beta, yofs);
            }

            delete[] buf;
        }

        return 0;
    }

    if (resize_type == 2) // bilinear
    {
        int* buf = new int[outw + outh + outw * 2 + outh * 2];

        int* xofs = buf;        //new int[outw];
        int* yofs = buf + outw; //new int[outh];

        __fp16* alpha = (__fp16*)(buf + outw + outh);           //new __fp16[outw * 2];
        __fp16* beta = (__fp16*)(buf + outw + outh + outw * 2); //new __fp16[outh * 2];

        const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
        linear_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);
        const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
        linear_coeffs_fp16sa(h, outh, hs, yofs, beta, align_corner);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            resize_bilinear_image_fp16sa(src, dst, alpha, xofs, beta, yofs);
        }

        delete[] buf;
    }

    if (resize_type == 3) // bicubic
    {
        int* buf = new int[outw + outh + outw * 4 + outh * 4];

        int* xofs = buf;        //new int[outw];
        int* yofs = buf + outw; //new int[outh];

        __fp16* alpha = (__fp16*)(buf + outw + outh);           //new __fp16[outw * 4];
        __fp16* beta = (__fp16*)(buf + outw + outh + outw * 4); //new __fp16[outh * 4];

        const double ws = use_output_width ? (double)w / outw : 1.0 / width_scale;
        cubic_coeffs_fp16sa(w, outw, ws, xofs, alpha, align_corner);
        const double hs = use_output_height ? (double)h / outh : 1.0 / height_scale;
        cubic_coeffs_fp16sa(h, outh, hs, yofs, beta, align_corner);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            const Mat src = bottom_blob.channel(q);
            Mat dst = top_blob.channel(q);

            resize_bicubic_image_fp16sa(src, dst, alpha, xofs, beta, yofs);
        }

        delete[] buf;
    }

    return 0;
}

#else // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

static int interp_fp16s(const Mat& bottom_blob, Mat& top_blob, int outw, int outh, int resize_type, float width_scale, float height_scale, int align_corner, bool use_output_width, bool use_output_height, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM82 && __aarch64__
    return interp_fp16s_asimdhp(bottom_blob, top_blob, outw, outh, resize_type, width_scale, height_scale, align_corner, use_output_width, use_output_height, opt);
#else
    (void)bottom_blob;
    (void)top_blob;
    (void)outw;
    (void)outh;
    (void)resize_type;
    (void)width_scale;
    (void)height_scale;
    (void)align_corner;
    (void)use_output_width;
    (void)use_output_height;
    (void)opt;
    return 0;
#endif
}

static int interp_fp16sa(const Mat& bottom_blob, Mat& top_blob, int outw, int outh, int resize_type, float width_scale, float height_scale, int align_corner, bool use_output_width, bool use_output_height, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ARM82 && __aarch64__
    return interp_fp16sa_asimdhp(bottom_blob, top_blob, outw, outh, resize_type, width_scale, height_scale, align_corner, use_output_width, use_output_height, opt);
#else
    (void)bottom_blob;
    (void)top_blob;
    (void)outw;
    (void)outh;
    (void)resize_type;
    (void)width_scale;
    (void)height_scale;
    (void)align_corner;
    (void)use_output_width;
    (void)use_output_height;
    (void)opt;
    return 0;
#endif
}

#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
