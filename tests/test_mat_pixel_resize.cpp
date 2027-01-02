// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "mat.h"
#include "prng.h"

#include <string.h>

static struct prng_rand_t g_prng_rand_state;
#define SRAND(seed) prng_srand(seed, &g_prng_rand_state)
#define RAND()      prng_rand(&g_prng_rand_state)

static ncnn::Mat RandomMat(int w, int h, int elempack)
{
    ncnn::Mat m(w, h, 1, (size_t)elempack, elempack);

    unsigned char* p = m;
    for (int i = 0; i < w * h * elempack; i++)
    {
        p[i] = RAND() % 256;
    }

    return m;
}

static bool NearlyEqual(float a, float b, float epsilon)
{
    if (a == b)
        return true;

    float diff = fabs(a - b);
    if (diff <= epsilon)
        return true;

    // relative error
    return diff < epsilon * std::max(fabs(a), fabs(b));
}

static int Compare(const ncnn::Mat& a, const ncnn::Mat& b, float epsilon = 0.001)
{
#define CHECK_MEMBER(m)                                                                 \
    if (a.m != b.m)                                                                     \
    {                                                                                   \
        fprintf(stderr, #m " not match    expect %d but got %d\n", (int)a.m, (int)b.m); \
        return -1;                                                                      \
    }

    CHECK_MEMBER(dims)
    CHECK_MEMBER(w)
    CHECK_MEMBER(h)
    CHECK_MEMBER(c)
    CHECK_MEMBER(elemsize)
    CHECK_MEMBER(elempack)

#undef CHECK_MEMBER

    for (int q = 0; q < a.c; q++)
    {
        const ncnn::Mat ma = a.channel(q);
        const ncnn::Mat mb = b.channel(q);
        for (int i = 0; i < a.h; i++)
        {
            const float* pa = ma.row(i);
            const float* pb = mb.row(i);
            for (int j = 0; j < a.w; j++)
            {
                if (!NearlyEqual(pa[j], pb[j], epsilon))
                {
                    fprintf(stderr, "value not match  at c:%d h:%d w:%d    expect %f but got %f\n", q, i, j, pa[j], pb[j]);
                    return -1;
                }
            }
        }
    }

    return 0;
}

static int test_mat_pixel_resize(int w, int h, int ch, int target_width, int target_height)
{
    ncnn::Option opt;
    opt.num_threads = 1;

    ncnn::Mat a = RandomMat(w, h, ch);

    ncnn::Mat b(target_width, target_height, 1, (size_t)ch, ch);

    if (ch == 1) resize_bilinear_c1(a, w, h, b, target_width, target_height);
    if (ch == 2) resize_bilinear_c2(a, w, h, b, target_width, target_height);
    if (ch == 3) resize_bilinear_c3(a, w, h, b, target_width, target_height);
    if (ch == 4) resize_bilinear_c4(a, w, h, b, target_width, target_height);

    ncnn::Mat a2;
    ncnn::convert_packing(a, a2, 1, opt);

    ncnn::Mat b2;
    ncnn::convert_packing(b, b2, 1, opt);

    for (int i = 0; i < ch; i++)
    {
        ncnn::Mat c = ncnn::Mat::from_pixels(a2.channel(i), ncnn::Mat::PIXEL_GRAY, w, h);
        ncnn::Mat d = ncnn::Mat::from_pixels(b2.channel(i), ncnn::Mat::PIXEL_GRAY, target_width, target_height);

        ncnn::Mat e;
        ncnn::resize_bilinear(c, e, target_width, target_height, opt);

        if (Compare(e, d, 0.5) != 0)
        {
            fprintf(stderr, "test_mat_pixel_resize failed w=%d h=%d ch=%d target_width=%d target_height=%d\n", w, h, ch, target_width, target_height);
            return -1;
        }
    }

    return 0;
}

static int test_mat_pixel_roi_resize_gray(int w, int h, int roix, int roiy, int roiw, int roih, int target_width, int target_height)
{
    ncnn::Option opt;
    opt.num_threads = 1;

    int pixel_type_from[5] = {ncnn::Mat::PIXEL_GRAY, ncnn::Mat::PIXEL_GRAY2RGB, ncnn::Mat::PIXEL_GRAY2BGR, ncnn::Mat::PIXEL_GRAY2RGBA, ncnn::Mat::PIXEL_GRAY2BGRA};
    int pixel_type_to[5] = {ncnn::Mat::PIXEL_GRAY, ncnn::Mat::PIXEL_RGB2GRAY, ncnn::Mat::PIXEL_BGR2GRAY, ncnn::Mat::PIXEL_RGBA2GRAY, ncnn::Mat::PIXEL_BGRA2GRAY};

    ncnn::Mat a = RandomMat(w, h, 1);

    ncnn::Mat a2;
    ncnn::convert_packing(a.reshape(w, h, 1), a2, 1, opt);

    // FIXME enable more convert types
    for (int i = 0; i < 1; i++)
    {
        ncnn::Mat m = ncnn::Mat::from_pixels_roi_resize(a, pixel_type_from[i], w, h, roix, roiy, roiw, roih, target_width, target_height);

        ncnn::Mat b2;
        ncnn::Mat c2;
        ncnn::copy_cut_border(a2, b2, roiy, h - (roiy + roih), roix, w - (roix + roiw), opt);
        ncnn::convert_packing(b2, c2, 1, opt);
        ncnn::Mat d2 = ncnn::Mat::from_pixels_resize(c2, pixel_type_from[i], c2.w, c2.h, target_width, target_height);

        if (memcmp(m, d2, target_width * target_height * d2.c) != 0)
        {
            fprintf(stderr, "test_mat_pixel_roi_resize_gray failed w=%d h=%d roi=[%d %d %d %d] target_width=%d target_height=%d pixel_type=%d\n", w, h, roix, roiy, roiw, roih, target_width, target_height, i);
            return -1;
        }
    }

    return 0;
}

static int test_mat_pixel_roi_resize_rgb(int w, int h, int roix, int roiy, int roiw, int roih, int target_width, int target_height)
{
    ncnn::Option opt;
    opt.num_threads = 1;

    int pixel_type_from[4] = {ncnn::Mat::PIXEL_RGB, ncnn::Mat::PIXEL_RGB2BGR, ncnn::Mat::PIXEL_RGB2RGBA, ncnn::Mat::PIXEL_RGB2BGRA};
    int pixel_type_to[4] = {ncnn::Mat::PIXEL_RGB, ncnn::Mat::PIXEL_BGR2RGB, ncnn::Mat::PIXEL_RGBA2RGB, ncnn::Mat::PIXEL_BGRA2RGB};

    ncnn::Mat a = RandomMat(w, h, 3);

    ncnn::Mat a2;
    ncnn::convert_packing(a.reshape(w, h, 1), a2, 1, opt);

    // FIXME enable more convert types
    for (int i = 0; i < 2; i++)
    {
        ncnn::Mat m = ncnn::Mat::from_pixels_roi_resize(a, pixel_type_from[i], w, h, roix, roiy, roiw, roih, target_width, target_height);

        ncnn::Mat b2;
        ncnn::Mat c2;
        ncnn::copy_cut_border(a2, b2, roiy, h - (roiy + roih), roix, w - (roix + roiw), opt);
        ncnn::convert_packing(b2, c2, 3, opt);
        ncnn::Mat d2 = ncnn::Mat::from_pixels_resize(c2, pixel_type_from[i], c2.w, c2.h, target_width, target_height);

        if (memcmp(m, d2, target_width * target_height * d2.c) != 0)
        {
            fprintf(stderr, "test_mat_pixel_roi_resize_rgb failed w=%d h=%d roi=[%d %d %d %d] target_width=%d target_height=%d pixel_type=%d\n", w, h, roix, roiy, roiw, roih, target_width, target_height, i);
            return -1;
        }
    }

    return 0;
}

static int test_mat_pixel_roi_resize_bgr(int w, int h, int roix, int roiy, int roiw, int roih, int target_width, int target_height)
{
    ncnn::Option opt;
    opt.num_threads = 1;

    int pixel_type_from[4] = {ncnn::Mat::PIXEL_BGR, ncnn::Mat::PIXEL_BGR2RGB, ncnn::Mat::PIXEL_BGR2RGBA, ncnn::Mat::PIXEL_BGR2BGRA};
    int pixel_type_to[4] = {ncnn::Mat::PIXEL_BGR, ncnn::Mat::PIXEL_RGB2BGR, ncnn::Mat::PIXEL_RGBA2BGR, ncnn::Mat::PIXEL_BGRA2BGR};

    ncnn::Mat a = RandomMat(w, h, 3);

    ncnn::Mat a2;
    ncnn::convert_packing(a.reshape(w, h, 1), a2, 1, opt);

    // FIXME enable more convert types
    for (int i = 0; i < 2; i++)
    {
        ncnn::Mat m = ncnn::Mat::from_pixels_roi_resize(a, pixel_type_from[i], w, h, roix, roiy, roiw, roih, target_width, target_height);

        ncnn::Mat b2;
        ncnn::Mat c2;
        ncnn::copy_cut_border(a2, b2, roiy, h - (roiy + roih), roix, w - (roix + roiw), opt);
        ncnn::convert_packing(b2, c2, 3, opt);
        ncnn::Mat d2 = ncnn::Mat::from_pixels_resize(c2, pixel_type_from[i], c2.w, c2.h, target_width, target_height);

        if (memcmp(m, d2, target_width * target_height * d2.c) != 0)
        {
            fprintf(stderr, "test_mat_pixel_roi_resize_bgr failed w=%d h=%d roi=[%d %d %d %d] target_width=%d target_height=%d pixel_type=%d\n", w, h, roix, roiy, roiw, roih, target_width, target_height, i);
            return -1;
        }
    }

    return 0;
}

static int test_mat_pixel_roi_resize_rgba(int w, int h, int roix, int roiy, int roiw, int roih, int target_width, int target_height)
{
    ncnn::Option opt;
    opt.num_threads = 1;

    int pixel_type_from[2] = {ncnn::Mat::PIXEL_RGBA, ncnn::Mat::PIXEL_RGBA2BGRA};
    int pixel_type_to[2] = {ncnn::Mat::PIXEL_RGBA, ncnn::Mat::PIXEL_BGRA2RGBA};

    ncnn::Mat a = RandomMat(w, h, 4);

    ncnn::Mat a2;
    ncnn::convert_packing(a.reshape(w, h, 1), a2, 1, opt);

    for (int i = 0; i < 2; i++)
    {
        ncnn::Mat m = ncnn::Mat::from_pixels_roi_resize(a, pixel_type_from[i], w, h, roix, roiy, roiw, roih, target_width, target_height);

        ncnn::Mat b2;
        ncnn::Mat c2;
        ncnn::copy_cut_border(a2, b2, roiy, h - (roiy + roih), roix, w - (roix + roiw), opt);
        ncnn::convert_packing(b2, c2, 4, opt);
        ncnn::Mat d2 = ncnn::Mat::from_pixels_resize(c2, pixel_type_from[i], c2.w, c2.h, target_width, target_height);

        if (memcmp(m, d2, target_width * target_height * d2.c) != 0)
        {
            fprintf(stderr, "test_mat_pixel_roi_resize_rgba failed w=%d h=%d roi=[%d %d %d %d] target_width=%d target_height=%d pixel_type=%d\n", w, h, roix, roiy, roiw, roih, target_width, target_height, i);
            return -1;
        }
    }

    return 0;
}

static int test_mat_pixel_roi_resize_bgra(int w, int h, int roix, int roiy, int roiw, int roih, int target_width, int target_height)
{
    ncnn::Option opt;
    opt.num_threads = 1;

    int pixel_type_from[2] = {ncnn::Mat::PIXEL_BGRA, ncnn::Mat::PIXEL_BGRA2RGBA};
    int pixel_type_to[2] = {ncnn::Mat::PIXEL_BGRA, ncnn::Mat::PIXEL_RGBA2BGRA};

    ncnn::Mat a = RandomMat(w, h, 4);

    ncnn::Mat a2;
    ncnn::convert_packing(a.reshape(w, h, 1), a2, 1, opt);

    for (int i = 0; i < 2; i++)
    {
        ncnn::Mat m = ncnn::Mat::from_pixels_roi_resize(a, pixel_type_from[i], w, h, roix, roiy, roiw, roih, target_width, target_height);

        ncnn::Mat b2;
        ncnn::Mat c2;
        ncnn::copy_cut_border(a2, b2, roiy, h - (roiy + roih), roix, w - (roix + roiw), opt);
        ncnn::convert_packing(b2, c2, 4, opt);
        ncnn::Mat d2 = ncnn::Mat::from_pixels_resize(c2, pixel_type_from[i], c2.w, c2.h, target_width, target_height);

        if (memcmp(m, d2, target_width * target_height * d2.c) != 0)
        {
            fprintf(stderr, "test_mat_pixel_roi_resize_bgra failed w=%d h=%d roi=[%d %d %d %d] target_width=%d target_height=%d pixel_type=%d\n", w, h, roix, roiy, roiw, roih, target_width, target_height, i);
            return -1;
        }
    }

    return 0;
}

static int test_mat_pixel_0()
{
    for (int c = 1; c <= 4; c++)
    {
        int ret = 0
                  || test_mat_pixel_resize(24, 48, c, 24, 48)
                  || test_mat_pixel_resize(13, 17, c, 11, 14)
                  || test_mat_pixel_resize(33, 23, c, 5, 6)
                  || test_mat_pixel_resize(5, 4, c, 11, 16)
                  || test_mat_pixel_resize(23, 11, c, 15, 21);

        if (ret != 0)
            return ret;
    }

    return 0;
}

static int test_mat_pixel_1()
{
    return 0
           || test_mat_pixel_roi_resize_gray(16, 16, 1, 1, 13, 13, 10, 11)
           || test_mat_pixel_roi_resize_rgb(16, 16, 2, 1, 11, 11, 2, 3)
           || test_mat_pixel_roi_resize_bgr(16, 16, 1, 2, 11, 9, 22, 13)
           || test_mat_pixel_roi_resize_rgba(16, 16, 3, 2, 9, 11, 12, 4)
           || test_mat_pixel_roi_resize_bgra(16, 16, 2, 3, 9, 7, 7, 7);
}

static int test_mat_pixel_2()
{
    return 0
           || test_mat_pixel_roi_resize_gray(15, 15, 2, 3, 2, 3, 2, 2)
           || test_mat_pixel_roi_resize_rgb(15, 15, 3, 4, 5, 4, 5, 4)
           || test_mat_pixel_roi_resize_bgr(15, 15, 4, 5, 6, 7, 4, 1)
           || test_mat_pixel_roi_resize_rgba(15, 15, 6, 6, 3, 4, 1, 3)
           || test_mat_pixel_roi_resize_bgra(15, 15, 7, 3, 1, 1, 1, 1);
}

static int test_mat_pixel_resize_1px_case(int srcw, int srch, int ch, int w, int h, int src_pad, int dst_pad)
{
    const int srcstride = srcw * ch + src_pad;
    const int dststride = w * ch + dst_pad;

    // exact-sized heap allocations so ASan catches any 1-byte underflow or overflow
    std::vector<unsigned char> src((size_t)srcstride * srch);
    for (size_t i = 0; i < src.size(); i++)
    {
        src[i] = (unsigned char)(RAND() % 256);
    }

    std::vector<unsigned char> dst((size_t)dststride * h, 0x5a);

    if (ch == 1) ncnn::resize_bilinear_c1(&src[0], srcw, srch, srcstride, &dst[0], w, h, dststride);
    if (ch == 2) ncnn::resize_bilinear_c2(&src[0], srcw, srch, srcstride, &dst[0], w, h, dststride);
    if (ch == 3) ncnn::resize_bilinear_c3(&src[0], srcw, srch, srcstride, &dst[0], w, h, dststride);
    if (ch == 4) ncnn::resize_bilinear_c4(&src[0], srcw, srch, srcstride, &dst[0], w, h, dststride);

    // check padding bytes in dst were untouched
    for (int y = 0; y < h; y++)
    {
        for (int p = w * ch; p < dststride; p++)
        {
            if (dst[(size_t)y * dststride + p] != 0x5a)
            {
                fprintf(stderr, "test_mat_pixel_resize_1px_case dst padding corrupted src=%dx%d ch=%d dst=%dx%d\n", srcw, srch, ch, w, h);
                return -1;
            }
        }
    }

    // verify numerical output against floating-point bilinear reference
    const double scale_x = (double)srcw / w;
    const double scale_y = (double)srch / h;
    for (int y = 0; y < h; y++)
    {
        double fy = (y + 0.5) * scale_y - 0.5;
        int sy = (int)floor(fy);
        fy -= sy;
        if (sy < 0)
        {
            sy = 0;
            fy = 0.0;
        }
        int sy1 = sy + 1;
        if (sy >= srch - 1)
        {
            sy = srch - 1;
            sy1 = srch - 1;
            fy = 0.0;
        }

        for (int x = 0; x < w; x++)
        {
            double fx = (x + 0.5) * scale_x - 0.5;
            int sx = (int)floor(fx);
            fx -= sx;
            if (sx < 0)
            {
                sx = 0;
                fx = 0.0;
            }
            int sx1 = sx + 1;
            if (sx >= srcw - 1)
            {
                sx = srcw - 1;
                sx1 = srcw - 1;
                fx = 0.0;
            }

            for (int c = 0; c < ch; c++)
            {
                double v00 = src[(size_t)sy * srcstride + sx * ch + c];
                double v01 = src[(size_t)sy * srcstride + sx1 * ch + c];
                double v10 = src[(size_t)sy1 * srcstride + sx * ch + c];
                double v11 = src[(size_t)sy1 * srcstride + sx1 * ch + c];
                double ref = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11);
                unsigned char got = dst[(size_t)y * dststride + x * ch + c];
                if (fabs((double)got - ref) > 1.0)
                {
                    fprintf(stderr, "test_mat_pixel_resize_1px_case mismatch src=%dx%d ch=%d dst=%dx%d at (%d,%d,%d) expect %.2f got %u\n", srcw, srch, ch, w, h, x, y, c, ref, (unsigned)got);
                    return -1;
                }
            }
        }
    }

    return 0;
}

static int test_mat_pixel_3()
{
    const int src_shapes[][2] = {
        {1, 1}, {1, 4}, {4, 1}, {1, 17}, {17, 1}
    };
    const int dst_shapes[][2] = {
        {1, 1}, {1, 5}, {5, 1}, {4, 4}, {7, 9}, {33, 19}
    };

    for (int ch = 1; ch <= 4; ch++)
    {
        for (size_t si = 0; si < sizeof(src_shapes) / sizeof(src_shapes[0]); si++)
        {
            for (size_t di = 0; di < sizeof(dst_shapes) / sizeof(dst_shapes[0]); di++)
            {
                int ret = 0
                          || test_mat_pixel_resize_1px_case(src_shapes[si][0], src_shapes[si][1], ch, dst_shapes[di][0], dst_shapes[di][1], 0, 0)
                          || test_mat_pixel_resize_1px_case(src_shapes[si][0], src_shapes[si][1], ch, dst_shapes[di][0], dst_shapes[di][1], 3, 5);
                if (ret != 0)
                    return ret;
            }
        }
    }

    // public APIs: from_pixels_resize, from_pixels_roi_resize, to_pixels_resize, resize_bilinear_yuv420sp
    {
        std::vector<unsigned char> rgb1x4(1 * 4 * 3, 123);
        ncnn::Mat m = ncnn::Mat::from_pixels_resize(&rgb1x4[0], ncnn::Mat::PIXEL_RGB, 1, 4, 5, 7);
        if (m.empty() || m.w != 5 || m.h != 7 || m.c != 3)
            return -1;

        std::vector<unsigned char> out_rgb(4 * 1 * 3, 0);
        m.to_pixels_resize(&out_rgb[0], ncnn::Mat::PIXEL_RGB, 4, 1);

        std::vector<unsigned char> rgba8x8(8 * 8 * 4, 77);
        ncnn::Mat roi1 = ncnn::Mat::from_pixels_roi_resize(&rgba8x8[0], ncnn::Mat::PIXEL_RGBA2RGB, 8, 8, 7, 2, 1, 5, 4, 4);
        ncnn::Mat roi2 = ncnn::Mat::from_pixels_roi_resize(&rgba8x8[0], ncnn::Mat::PIXEL_RGBA2RGB, 8, 8, 2, 7, 5, 1, 4, 4);
        if (roi1.empty() || roi2.empty())
            return -1;

        // yuv420sp 2x4 -> UV plane is 1x2
        std::vector<unsigned char> yuv_src(2 * 4 * 3 / 2, 128);
        std::vector<unsigned char> yuv_dst(6 * 6 * 3 / 2, 0);
        ncnn::resize_bilinear_yuv420sp(&yuv_src[0], 2, 4, &yuv_dst[0], 6, 6);
        ncnn::resize_bilinear_yuv420sp(&yuv_src[0], 4, 2, &yuv_dst[0], 6, 6);
    }

    return 0;
}

int main()
{
    SRAND(7767517);

    return test_mat_pixel_0() || test_mat_pixel_1() || test_mat_pixel_2() || test_mat_pixel_3();
}
