// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

static int test_pooling1d(int w, int h, int pooling_type, int kernel, int stride, int pad, int global_pooling, int pad_mode, int avgpool_count_include_pad, int adaptive_pooling, int out_w)
{
    ncnn::Mat a = RandomMat(w, h);

    ncnn::ParamDict pd;
    pd.set(0, pooling_type);              // pooling_type
    pd.set(1, kernel);                    // kernel_w
    pd.set(2, stride);                    // stride_w
    pd.set(3, pad);                       // pad_w
    pd.set(4, global_pooling);            // global_pooling
    pd.set(5, pad_mode);                  // pad_mode
    pd.set(6, avgpool_count_include_pad); // avgpool_count_include_pad
    pd.set(7, adaptive_pooling);          // adaptive_pooling
    pd.set(8, out_w);                     // out_w

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Pooling1D", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_pooling1d failed w=%d h=%d pooling_type=%d kernel=%d stride=%d pad=%d global_pooling=%d pad_mode=%d avgpool_count_include_pad=%d adaptive_pooling=%d out_w=%d\n", w, h, pooling_type, kernel, stride, pad, global_pooling, pad_mode, avgpool_count_include_pad, adaptive_pooling, out_w);
    }

    return ret;
}

static int test_pooling1d_0()
{
    static const int ksp[11][3] = {
        {2, 1, 0},
        {2, 2, 0},
        {3, 1, 0},
        {3, 2, 1},
        {4, 1, 0},
        {4, 2, 1},
        {5, 1, 0},
        {5, 2, 2},
        {7, 1, 0},
        {7, 2, 1},
        {7, 3, 2},
    };

    for (int i = 0; i < 11; i++)
    {
        int ret = 0
                  || test_pooling1d(9, 1, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 0, 0, 0, 0)
                  || test_pooling1d(9, 2, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 1, 0, 0, 0)
                  || test_pooling1d(9, 3, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 2, 0, 0, 0)
                  || test_pooling1d(9, 4, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 3, 0, 0, 0)
                  || test_pooling1d(9, 7, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 0, 0, 0, 0)
                  || test_pooling1d(9, 8, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 1, 0, 0, 0)
                  || test_pooling1d(9, 15, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 2, 0, 0, 0)
                  || test_pooling1d(9, 16, 0, ksp[i][0], ksp[i][1], ksp[i][2], 0, 3, 0, 0, 0);

        if (ret != 0)
            return -1;
    }

    return 0;
}

static int test_pooling1d_1()
{
    static const int ksp[11][3] = {
        {2, 1, 0},
        {2, 2, 0},
        {3, 1, 0},
        {3, 2, 1},
        {4, 1, 0},
        {4, 2, 1},
        {5, 1, 0},
        {5, 2, 2},
        {7, 1, 0},
        {7, 2, 1},
        {7, 3, 2},
    };

    for (int i = 0; i < 11; i++)
    {
        int ret = 0
                  || test_pooling1d(9, 1, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 0, 0, 0, 0)
                  || test_pooling1d(9, 2, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 1, 0, 0, 0)
                  || test_pooling1d(9, 3, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 0, 1, 0, 0)
                  || test_pooling1d(9, 4, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 1, 0, 0, 0)
                  || test_pooling1d(9, 7, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 0, 0, 0, 0)
                  || test_pooling1d(9, 8, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 1, 1, 0, 0)
                  || test_pooling1d(9, 12, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 2, 1, 0, 0)
                  || test_pooling1d(9, 15, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 0, 0, 0, 0)
                  || test_pooling1d(9, 16, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 1, 0, 0, 0)
                  || test_pooling1d(9, 64, 1, ksp[i][0], ksp[i][1], ksp[i][2], 0, 3, 1, 0, 0);

        if (ret != 0)
            return -1;
    }

    return 0;
}

static int test_pooling1d_2()
{
    return 0
           || test_pooling1d(2, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(6, 3, 1, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(7, 8, 1, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 1, 0, 0, 0, 0)
           || test_pooling1d(48, 4, 0, 2, 2, 0, 0, 0, 0, 0, 0)
           || test_pooling1d(48, 15, 0, 2, 2, 1, 0, 0, 0, 0, 0);
}

// adaptive avg pool
static int test_pooling1d_3()
{
    return 0
           || test_pooling1d(2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(2, 1, 1, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(5, 1, 1, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(3, 3, 1, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(3, 3, 1, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(3, 3, 1, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(3, 3, 1, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(3, 3, 1, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(3, 3, 1, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 7)
           || test_pooling1d(4, 4, 1, 1, 1, 0, 0, 0, 0, 1, 8)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(6, 4, 1, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 7)
           || test_pooling1d(8, 8, 1, 1, 1, 0, 0, 0, 0, 1, 8)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 1)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 3)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 5)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 7)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 9)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 11)
           || test_pooling1d(11, 16, 1, 1, 1, 0, 0, 0, 1, 0, 13)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 0, 0, 1, 0, 2)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 0, 0, 1, 0, 4)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 0, 0, 1, 0, 6)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 0, 0, 1, 0, 8)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 0, 0, 1, 0, 10)
           || test_pooling1d(13, 16, 1, 1, 1, 0, 0, 0, 1, 0, 12);
}

// adaptive max pool
static int test_pooling1d_4()
{
    return 0
           || test_pooling1d(2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(5, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(5, 1, 0, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(5, 1, 0, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(5, 1, 0, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(5, 1, 0, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(5, 1, 0, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(3, 3, 0, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 7)
           || test_pooling1d(4, 4, 0, 1, 1, 0, 0, 0, 0, 1, 8)
           || test_pooling1d(6, 4, 0, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(6, 4, 0, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(6, 4, 0, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(6, 4, 0, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(6, 4, 0, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(6, 4, 0, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 1)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 2)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 3)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 4)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 5)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 6)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 7)
           || test_pooling1d(8, 8, 0, 1, 1, 0, 0, 0, 0, 1, 8)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 1)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 3)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 5)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 7)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 9)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 11)
           || test_pooling1d(11, 16, 0, 1, 1, 0, 0, 0, 1, 0, 13)
           || test_pooling1d(13, 16, 0, 1, 1, 0, 0, 0, 1, 0, 2)
           || test_pooling1d(13, 16, 0, 1, 1, 0, 0, 0, 1, 0, 4)
           || test_pooling1d(13, 16, 0, 1, 1, 0, 0, 0, 1, 0, 6)
           || test_pooling1d(13, 16, 0, 1, 1, 0, 0, 0, 1, 0, 8)
           || test_pooling1d(13, 16, 0, 1, 1, 0, 0, 0, 1, 0, 10)
           || test_pooling1d(13, 16, 0, 1, 1, 0, 0, 0, 1, 0, 12);
}

#if NCNN_VALIDATION
static int test_pooling1d_load_param()
{
    ncnn::ParamDict base;
    base.set(1, 3);
    if (test_layer_param(ncnn::LayerType::Pooling1D, base, 0) != 0)
        return -1;

    // global pooling does not use the local stride
    ncnn::ParamDict global = base;
    global.set(4, 1);

    return 0
           || test_layer_param(ncnn::LayerType::Pooling1D, base, 2, 0, -1)
           || test_layer_param(ncnn::LayerType::Pooling1D, global, 2, 0, 0);
}

static int test_pooling1d_load_param_type()
{
    ncnn::ParamDict base;
    base.set(1, 3);
    if (test_layer_param(ncnn::LayerType::Pooling1D, base, 0) != 0)
        return -1;

    for (int i = 0; i <= 1; i++)
    {
        if (test_layer_param(ncnn::LayerType::Pooling1D, base, 0, i, 0) != 0)
            return -1;
    }

    const int invalid[] = {-1, 2, INT_MIN, INT_MAX};
    for (int i = 0; i < 4; i++)
    {
        if (test_layer_param(ncnn::LayerType::Pooling1D, base, 0, invalid[i], -1) != 0)
            return -1;
    }

    for (int i = 0; i <= 3; i++)
    {
        if (test_layer_param(ncnn::LayerType::Pooling1D, base, 5, i, 0) != 0)
            return -1;
    }

    // global and adaptive pooling do not use pad_mode
    ncnn::ParamDict global = base;
    global.set(4, 1);
    ncnn::ParamDict adaptive = base;
    adaptive.set(4, 0);
    adaptive.set(8, 1);
    adaptive.set(7, 1);

    const int invalid_pad[] = {-1, 4, INT_MIN, INT_MAX};
    for (int i = 0; i < 4; i++)
    {
        int ret = 0
                  || test_layer_param(ncnn::LayerType::Pooling1D, base, 5, invalid_pad[i], -1)
                  || test_layer_param(ncnn::LayerType::Pooling1D, global, 5, invalid_pad[i], 0)
                  || test_layer_param(ncnn::LayerType::Pooling1D, adaptive, 5, invalid_pad[i], 0);
        if (ret != 0)
            return ret;
    }

    return 0;
}

static int test_pooling1d_load_param_adaptive()
{
    ncnn::ParamDict base;
    base.set(1, 3);
    base.set(7, 1);
    if (test_layer_param(ncnn::LayerType::Pooling1D, base, -1) != 0)
        return -1;

    base.set(8, 2);
    if (test_layer_param(ncnn::LayerType::Pooling1D, base, 0) != 0)
        return -1;

    // global and ordinary pooling ignore adaptive output sizes
    ncnn::ParamDict global = base;
    global.set(4, 1);
    ncnn::ParamDict ordinary = base;
    ordinary.set(4, 0);
    ordinary.set(7, 0);

    const int invalid[] = {0, -1, -233, INT_MIN};
    if (test_layer_param(ncnn::LayerType::Pooling1D, base, 8, 1, 0) != 0)
        return -1;

    for (int i = 0; i < 4; i++)
    {
        int ret = 0
                  || test_layer_param(ncnn::LayerType::Pooling1D, base, 8, invalid[i], -1)
                  || test_layer_param(ncnn::LayerType::Pooling1D, global, 8, invalid[i], 0)
                  || test_layer_param(ncnn::LayerType::Pooling1D, ordinary, 8, invalid[i], 0);
        if (ret != 0)
            return ret;
    }

    return 0;
}
#endif // NCNN_VALIDATION

static int test_pooling1d_adaptive_large()
{
    static const int adaptive_large[][2] = {
        {65536, 32768},
        {65536, 65537},
        {65535, 70000},
    };
    for (int c = 0; c < 3; c++)
    {
        const int in_w = adaptive_large[c][0];
        const int out_w = adaptive_large[c][1];
        ncnn::Mat a(in_w, 2);
        for (int r = 0; r < 2; r++)
        {
            float* row = a.row(r);
            for (int x = 0; x < in_w; x++)
                row[x] = x == in_w - 1 ? 3.f : 1.f;
        }
        for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
        {
            ncnn::ParamDict pd;
            pd.set(0, pooling_type);
            pd.set(7, 1); // adaptive_pooling
            pd.set(8, out_w);

            ncnn::Mat out;
            if (test_layer_naive(ncnn::LayerType::Pooling1D, pd, std::vector<ncnn::Mat>(), a, out, 0) != 0)
                return -1;
            if (out.w != out_w || out.h != 2)
            {
                fprintf(stderr, "test_pooling1d_adaptive_large shape failed in_w=%d out_w=%d type=%d got=(%d,%d)\n", in_w, out_w, pooling_type, out.w, out.h);
                return -1;
            }
            const float expected_last = (pooling_type == 0 || in_w < out_w) ? 3.f : 2.f;
            if (out.row(0)[0] != 1.f || out.row(0)[out_w - 1] != expected_last || out.row(1)[out_w - 1] != expected_last)
            {
                fprintf(stderr, "test_pooling1d_adaptive_large failed in_w=%d out_w=%d type=%d got_last=%g\n", in_w, out_w, pooling_type, out.row(0)[out_w - 1]);
                return -1;
            }
        }
    }

    return 0;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_pooling1d_0()
           || test_pooling1d_1()
           || test_pooling1d_2()
           || test_pooling1d_3()
           || test_pooling1d_4()
#if NCNN_VALIDATION
           || test_pooling1d_load_param()
           || test_pooling1d_load_param_type()
           || test_pooling1d_load_param_adaptive()
#endif // NCNN_VALIDATION
           || test_pooling1d_adaptive_large()
           ;
}
