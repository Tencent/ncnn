// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

#if NCNN_VULKAN
#include <float.h>
#include <stdint.h>
#include "allocator.h"
#include "command.h"
#include "datareader.h"
#include "gpu.h"
#include "net.h"
#endif // NCNN_VULKAN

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

static int test_pooling1d_asymmetric()
{
    for (int h = 3; h <= 4; h++)
    {
        ncnn::Mat a = RandomMat(16, h, -2.f, -0.1f);

        for (int pad_mode = 0; pad_mode <= 3; pad_mode++)
        {
            for (int i = 0; i < 3; i++)
            {
                ncnn::ParamDict pd;
                pd.set(0, i == 0 ? 0 : 1); // max or average
                pd.set(1, 5);
                pd.set(2, 3);
                pd.set(3, 2);  // pad_left
                pd.set(14, 1); // pad_right
                pd.set(5, pad_mode);
                pd.set(6, i == 2 ? 1 : 0);

                int ret = test_layer("Pooling1D", pd, std::vector<ncnn::Mat>(), a);
                if (ret != 0)
                {
                    fprintf(stderr, "test_pooling1d_asymmetric failed h=%d pad_mode=%d case=%d\n", h, pad_mode, i);
                    return ret;
                }
            }
        }
    }

    // kernel > width with full padding, negative wpad under SAME modes, and outw >= 32
    static const int edge_cases[][7] = {
        {2, 5, 2, 1, 1, 0, 0},
        {2, 5, 2, 1, 1, 0, 1},
        {10, 1, 2, 0, 0, 2, 0},
        {10, 1, 2, 0, 0, 3, 1},
        {9, 5, 2, 0, 0, 2, 0},
        {9, 5, 2, 0, 0, 3, 0},
        {64, 2, 2, 0, 0, 1, 0},
    };
    for (int h = 3; h <= 4; h++)
    {
        for (int c = 0; c < 7; c++)
        {
            ncnn::Mat a = RandomMat(edge_cases[c][0], h, -2.f, -0.1f);
            for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
            {
                ncnn::ParamDict pd;
                pd.set(0, pooling_type);
                pd.set(1, edge_cases[c][1]);
                pd.set(2, edge_cases[c][2]);
                pd.set(3, edge_cases[c][3]);
                pd.set(14, edge_cases[c][4]);
                pd.set(5, edge_cases[c][5]);
                pd.set(6, edge_cases[c][6]);

                int ret = test_layer("Pooling1D", pd, std::vector<ncnn::Mat>(), a);
                if (ret != 0)
                {
                    fprintf(stderr, "test_pooling1d_asymmetric edge failed h=%d c=%d pooling_type=%d\n", h, c, pooling_type);
                    return ret;
                }
            }
        }
    }

    return 0;
}

static int test_pooling1d_global_edges()
{
    static const int shapes[][2] = {
        {1, 3},
        {1, 4},
        {3, 7},
        {63, 4},
        {64, 3},
        {65, 8},
        {127, 3},
        {129, 4},
        {513, 7},
        {1501, 16},
    };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++)
    {
        ncnn::Mat a = RandomMat(shapes[si][0], shapes[si][1], -2.f, -0.1f);
        for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
        {
            ncnn::ParamDict pd;
            pd.set(0, pooling_type);
            pd.set(4, 1); // global_pooling

            int ret = test_layer("Pooling1D", pd, std::vector<ncnn::Mat>(), a);
            if (ret != 0)
            {
                fprintf(stderr, "test_pooling1d_global_edges failed w=%d h=%d pooling_type=%d\n", shapes[si][0], shapes[si][1], pooling_type);
                return ret;
            }
        }
    }

    // global_pooling takes precedence over adaptive_pooling
    for (int h = 3; h <= 4; h++)
    {
        ncnn::Mat a = RandomMat(17, h, -2.f, -0.1f);
        for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
        {
            ncnn::ParamDict pd;
            pd.set(0, pooling_type);
            pd.set(4, 1); // global_pooling
            pd.set(7, 1); // adaptive_pooling
            pd.set(8, 5); // out_w

            int ret = test_layer("Pooling1D", pd, std::vector<ncnn::Mat>(), a);
            if (ret != 0)
            {
                fprintf(stderr, "test_pooling1d_global_edges precedence failed h=%d pooling_type=%d\n", h, pooling_type);
                return ret;
            }
        }
    }

    // explicitly exercise the non-subgroup shared-memory reduction fallback
    for (int h = 3; h <= 4; h++)
    {
        ncnn::Mat a = RandomMat(65, h, -2.f, -0.1f);
        for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
        {
            ncnn::ParamDict pd;
            pd.set(0, pooling_type);
            pd.set(4, 1);

            ncnn::Option opt;
            opt.use_vulkan_compute = true;
            opt.use_fp16_packed = false;
            opt.use_fp16_storage = false;
            opt.use_fp16_arithmetic = false;
            opt.use_bf16_packed = false;
            opt.use_bf16_storage = false;
            opt.use_subgroup_ops = false;

            int ret = test_layer_opt("Pooling1D", pd, std::vector<ncnn::Mat>(), opt, a);
            if (ret != 0)
            {
                fprintf(stderr, "test_pooling1d_global_edges no-subgroup failed h=%d pooling_type=%d\n", h, pooling_type);
                return ret;
            }
        }
    }

    return 0;
}

static int test_pooling1d_adaptive_edges()
{
    static const int heights[] = {3, 4, 15, 16};
    static const int outs[] = {1, 7, 13, 17};

    for (size_t hi = 0; hi < sizeof(heights) / sizeof(heights[0]); hi++)
    {
        ncnn::Mat a = RandomMat(13, heights[hi], -2.f, -0.1f);
        for (size_t oi = 0; oi < sizeof(outs) / sizeof(outs[0]); oi++)
        {
            for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
            {
                ncnn::ParamDict pd;
                pd.set(0, pooling_type);
                pd.set(7, 1); // adaptive_pooling
                pd.set(8, outs[oi]);

                int ret = test_layer("Pooling1D", pd, std::vector<ncnn::Mat>(), a);
                if (ret != 0)
                {
                    fprintf(stderr, "test_pooling1d_adaptive_edges failed h=%d out_w=%d pooling_type=%d\n", heights[hi], outs[oi], pooling_type);
                    return ret;
                }
            }
        }
    }

    return 0;
}

#if NCNN_VULKAN
static void compute_adaptive_ref_64(const ncnn::Mat& a, int out_w, int pooling_type, ncnn::Mat& ref)
{
    const int w = a.w;
    const int h = a.h;
    ref.create(out_w, h);
    for (int r = 0; r < h; r++)
    {
        const float* inptr = a.row(r);
        float* outptr = ref.row(r);
        for (int j = 0; j < out_w; j++)
        {
            const int iw0 = (int)((int64_t)w * j / out_w);
            const int iw1 = (int)(((int64_t)w * (j + 1) + out_w - 1) / out_w);
            if (pooling_type == 0)
            {
                float max_val = inptr[iw0];
                for (int iw = iw0 + 1; iw < iw1; iw++)
                {
                    if (inptr[iw] > max_val)
                        max_val = inptr[iw];
                }
                outptr[j] = max_val;
            }
            else
            {
                float sum = 0.f;
                for (int iw = iw0; iw < iw1; iw++)
                    sum += inptr[iw];
                outptr[j] = sum / (iw1 - iw0);
            }
        }
    }
}

class FailVkAllocator : public ncnn::VkAllocator
{
public:
    explicit FailVkAllocator(const ncnn::VulkanDevice* _vkdev)
        : ncnn::VkAllocator(_vkdev)
    {
    }
    virtual ncnn::VkBufferMemory* fastMalloc(size_t)
    {
        return 0;
    }
    virtual void fastFree(ncnn::VkBufferMemory*)
    {
    }
    virtual ncnn::VkImageMemory* fastMalloc(int, int, int, size_t, int)
    {
        return 0;
    }
    virtual void fastFree(ncnn::VkImageMemory*)
    {
    }
};

static int run_pooling1d_gpu_direct(ncnn::VulkanDevice* vkdev, const ncnn::ParamDict& pd, const ncnn::Option& _opt, const ncnn::Mat& a, ncnn::Mat& out, int& forward_ret)
{
    ncnn::Option opt = _opt;
    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Pooling1D");
    if (!op)
    {
        vkdev->reclaim_blob_allocator(blob_vkallocator);
        vkdev->reclaim_staging_allocator(staging_vkallocator);
        return -1;
    }
    op->vkdev = vkdev;
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->create_pipeline(opt);

    forward_ret = 0;
    if (ret == 0)
    {
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat a_gpu;
        cmd.record_upload(a, a_gpu, opt);

        const int expected_elempack = a.h % 4 == 0 ? 4 : 1;
        if (a_gpu.elempack != expected_elempack)
        {
            fprintf(stderr, "run_pooling1d_gpu_direct unexpected elempack=%d expected=%d\n", a_gpu.elempack, expected_elempack);
            ret = -1;
        }
        else
        {
            ncnn::VkMat out_gpu;
            forward_ret = op->forward(a_gpu, out_gpu, cmd, opt);
            if (forward_ret == 0)
            {
                ncnn::Option opt_download = opt;
                opt_download.use_packing_layout = false;
                cmd.record_download(out_gpu, out, opt_download);
                ret = cmd.submit_and_wait();
            }
        }
    }

    op->destroy_pipeline(opt);
    delete op;
    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    return ret;
}

static int test_pooling1d_gpu_dynamic_shape(const ncnn::Option& opt_fp32)
{
    // Partial dynamic shape hints (w=0 or h=0) must not over-specialize or drop pack1 pipeline.
    static const char* graphs[] = {
        "7767517\n2 2\nInput i 0 1 x -23330=4,2,0,3,1\nPooling1D p 1 1 x y 0=0 1=1 2=1 3=1 5=1\n",
        "7767517\n2 2\nInput i 0 1 x -23330=4,2,4,0,1\nPooling1D p 1 1 x y 0=0 1=1 2=1 3=1 5=1\n",
        "7767517\n2 2\nInput i 0 1 x -23330=4,2,4,0,1\nPooling1D p 1 1 x y 0=0 4=1\n",
    };
    ncnn::Mat in(4, 3);
    for (int i = 0; i < 12; i++)
        in[i] = (float)(i + 1);

    const unsigned char dummy = 0;
    for (int g = 0; g < 3; g++)
    {
        ncnn::Net net;
        net.opt = opt_fp32;
        const unsigned char* mem = &dummy;
        ncnn::DataReaderFromMemory dr(mem, 0);
        if (net.load_param_mem(graphs[g]) != 0 || net.load_model(dr) != 0)
        {
            fprintf(stderr, "test_pooling1d_gpu_dynamic_shape load failed g=%d\n", g);
            return -1;
        }
        ncnn::Extractor ex = net.create_extractor();
        ncnn::Mat out;
        if (ex.input("x", in) != 0 || ex.extract("y", out) != 0)
        {
            fprintf(stderr, "test_pooling1d_gpu_dynamic_shape extract failed g=%d\n", g);
            return -1;
        }
        if (g < 2)
        {
            if (out.dims != 2 || out.w != 6 || out.h != 3)
                return -1;
            for (int r = 0; r < 3; r++)
            {
                const float* row = out.row(r);
                if (row[0] != -FLT_MAX || row[5] != -FLT_MAX)
                    return -1;
                for (int c = 0; c < 4; c++)
                {
                    if (row[c + 1] != (float)(r * 4 + c + 1))
                    {
                        fprintf(stderr, "test_pooling1d_gpu_dynamic_shape mismatch g=%d r=%d c=%d got=%f\n", g, r, c, row[c + 1]);
                        return -1;
                    }
                }
            }
        }
        else
        {
            if (out.dims != 1 || out.w != 3 || out[0] != 4.f || out[1] != 8.f || out[2] != 12.f)
            {
                fprintf(stderr, "test_pooling1d_gpu_dynamic_shape global mismatch\n");
                return -1;
            }
        }
    }

    return 0;
}

static int test_pooling1d_gpu_adaptive_large(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    // Adaptive pooling large sequences (both fast quotient/remainder and 64-by-32 slow path).
    static const int adaptive_large[][2] = {
        {65536, 32768},
        {65536, 65537},
        {65535, 70000},
    };
    for (int c = 0; c < 3; c++)
    {
        const int in_w = adaptive_large[c][0];
        const int out_w = adaptive_large[c][1];
        for (int h = 3; h <= 4; h++)
        {
            ncnn::Mat a(in_w, h);
            for (int r = 0; r < h; r++)
            {
                float* row = a.row(r);
                for (int x = 0; x < in_w; x++)
                    row[x] = (float)((x * 13 + r * 7) % 97 - 48) * 0.25f;
            }
            for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
            {
                ncnn::ParamDict pd;
                pd.set(0, pooling_type);
                pd.set(7, 1); // adaptive_pooling
                pd.set(8, out_w);

                ncnn::Mat ref;
                compute_adaptive_ref_64(a, out_w, pooling_type, ref);
                ncnn::Mat out;
                int fwd_ret = 0;
                if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != 0)
                    return -1;
                if (CompareMat(ref, out, 0.001f) != 0)
                {
                    fprintf(stderr, "test_pooling1d_gpu_adaptive_large failed in_w=%d out_w=%d h=%d type=%d\n", in_w, out_w, h, pooling_type);
                    return -1;
                }
            }
        }
    }

    return 0;
}

static int test_pooling1d_gpu_invalid_params(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    // Invalid output width or 64-bit parameter overflow must return -1.
    static const int bad_cases[][4] = {
        {10, 1, 0, 1},       // outw = -5
        {5, 2, 0, 1},        // padded_w (4) < kernel_w (5)
        {2, 1, -1, 1},       // negative pad
        {2, INT_MAX, 0, 0},  // full padding overflow
        {2, 1, INT_MAX, 1},  // explicit padding overflow
        {INT_MAX, 1, 0, 2},  // SAME padding overflow
    };
    ncnn::Mat a = RandomMat(4, 3);
    for (int i = 0; i < 6; i++)
    {
        ncnn::ParamDict pd;
        pd.set(0, 0);
        pd.set(1, bad_cases[i][0]);
        pd.set(2, bad_cases[i][1]);
        pd.set(3, bad_cases[i][2]);
        pd.set(5, bad_cases[i][3]);

        ncnn::Mat out;
        int fwd_ret = 0;
        if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != -1)
        {
            fprintf(stderr, "test_pooling1d_gpu_invalid_params case=%d expected -1 got %d\n", i, fwd_ret);
            return -1;
        }
    }

    // Degenerate empty input must be rejected cleanly with -1.
    {
        ncnn::ParamDict pd;
        pd.set(0, 0);
        pd.set(4, 1); // global
        ncnn::Layer* op = ncnn::create_layer_vulkan("Pooling1D");
        if (!op)
            return -1;
        op->vkdev = vkdev;
        int empty_ret = (op->load_param(pd) == 0 && op->create_pipeline(opt_fp32) == 0) ? 0 : -1;
        if (empty_ret == 0)
        {
            ncnn::VkCompute cmd(vkdev);
            ncnn::VkMat empty_in;
            ncnn::VkMat empty_out;
            if (op->forward(empty_in, empty_out, cmd, opt_fp32) != -1)
                empty_ret = -1;
        }
        op->destroy_pipeline(opt_fp32);
        delete op;
        if (empty_ret != 0)
        {
            fprintf(stderr, "test_pooling1d_gpu_invalid_params degenerate empty input check failed\n");
            return -1;
        }
    }

    // Huge explicit pad_right under SAME AVG (include_pad=0) must clamp avg_end and avoid int32 wraparound.
    {
        ncnn::Mat single(1, 3);
        single.fill(1.f);
        ncnn::ParamDict pd;
        pd.set(0, 1);        // AVG
        pd.set(1, 1);        // kernel_w
        pd.set(2, 1);        // stride_w
        pd.set(3, 3);        // pad_left
        pd.set(14, INT_MAX); // pad_right
        pd.set(5, 2);        // SAME_UPPER
        pd.set(6, 0);        // avgpool_count_include_pad = 0

        ncnn::Mat out;
        int fwd_ret = 0;
        if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp32, single, out, fwd_ret) != 0 || fwd_ret != 0)
            return -1;
        if (!(out.row(0)[0] != out.row(0)[0]))
        {
            fprintf(stderr, "test_pooling1d_gpu_invalid_params extreme pad_right AVG expected NaN got %g\n", out.row(0)[0]);
            return -1;
        }
    }

    return 0;
}

static int test_pooling1d_gpu_neg_inf(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    const float neg_inf = ncnn::bfloat16_to_float32(0xff80);

    // Global MAX on all -Inf input must preserve -Inf.
    for (int h = 3; h <= 4; h++)
    {
        ncnn::Mat a(1, h);
        a.fill(neg_inf);
        ncnn::ParamDict pd;
        pd.set(0, 0); // MAX
        pd.set(4, 1); // global

        ncnn::Mat out;
        int fwd_ret = 0;
        if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != 0)
            return -1;
        for (int r = 0; r < h; r++)
        {
            if (out[r] != neg_inf)
            {
                fprintf(stderr, "test_pooling1d_gpu_neg_inf global -Inf failed h=%d r=%d got=%g\n", h, r, out[r]);
                return -1;
            }
        }
    }

    // Partial-padding MAX windows with -Inf inputs must match CPU (-FLT_MAX on padded edges, -Inf inside).
    for (int h = 3; h <= 4; h++)
    {
        ncnn::Mat a(3, h);
        a.fill(neg_inf);
        ncnn::ParamDict pd;
        pd.set(0, 0);  // MAX
        pd.set(1, 3);  // kernel_w
        pd.set(2, 1);  // stride_w
        pd.set(3, 1);  // pad_left
        pd.set(14, 1); // pad_right
        pd.set(5, 1);  // valid

        ncnn::Mat out;
        int fwd_ret = 0;
        if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != 0)
            return -1;
        for (int r = 0; r < h; r++)
        {
            const float* row = out.row(r);
            if (row[0] != -FLT_MAX || row[1] != neg_inf || row[2] != -FLT_MAX)
            {
                fprintf(stderr, "test_pooling1d_gpu_neg_inf partial-pad -Inf failed h=%d r=%d got=(%g,%g,%g)\n", h, r, row[0], row[1], row[2]);
                return -1;
            }
        }
    }

    return 0;
}

static int test_pooling1d_gpu_empty_window(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    const float bf16_min_finite = ncnn::bfloat16_to_float32(0xff7f);

    // Empty padded windows: MAX sentinels (FP32/FP16/BF16) and AVG NaN.
    for (int h = 3; h <= 4; h++)
    {
        ncnn::Mat a(1, h);
        a.fill(-2.f);

        ncnn::ParamDict pd_max;
        pd_max.set(0, 0);
        pd_max.set(1, 1);
        pd_max.set(2, 1);
        pd_max.set(3, 1);  // pad_left
        pd_max.set(14, 0); // pad_right
        pd_max.set(5, 1);  // valid

        ncnn::Mat out;
        int fwd_ret = 0;
        if (run_pooling1d_gpu_direct(vkdev, pd_max, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != 0)
            return -1;
        if (out.row(0)[0] != -FLT_MAX || out.row(0)[1] != -2.f)
        {
            fprintf(stderr, "test_pooling1d_gpu_empty_window empty MAX fp32 failed h=%d got=%g\n", h, out.row(0)[0]);
            return -1;
        }

        if (vkdev->info.support_fp16_storage())
        {
            ncnn::Option opt_fp16 = opt_fp32;
            opt_fp16.use_fp16_storage = true;
            if (run_pooling1d_gpu_direct(vkdev, pd_max, opt_fp16, a, out, fwd_ret) != 0 || fwd_ret != 0)
                return -1;
            if (out.row(0)[0] != -65504.f || out.row(0)[1] != -2.f)
            {
                fprintf(stderr, "test_pooling1d_gpu_empty_window empty MAX fp16s failed h=%d got=%g\n", h, out.row(0)[0]);
                return -1;
            }
        }

        if (vkdev->info.support_fp16_packed())
        {
            ncnn::Option opt_fp16p = opt_fp32;
            opt_fp16p.use_fp16_packed = true;
            if (run_pooling1d_gpu_direct(vkdev, pd_max, opt_fp16p, a, out, fwd_ret) != 0 || fwd_ret != 0)
                return -1;
            if (out.row(0)[0] != -65504.f || out.row(0)[1] != -2.f)
            {
                fprintf(stderr, "test_pooling1d_gpu_empty_window empty MAX fp16p failed h=%d got=%g\n", h, out.row(0)[0]);
                return -1;
            }
        }

        // BF16 packed (even when use_fp16_arithmetic is also set) must use BF16 min finite sentinel, not -65504 or -Inf.
        {
            ncnn::Option opt_bf16p = opt_fp32;
            opt_bf16p.use_bf16_packed = true;
            opt_bf16p.use_fp16_arithmetic = vkdev->info.support_fp16_arithmetic();
            if (run_pooling1d_gpu_direct(vkdev, pd_max, opt_bf16p, a, out, fwd_ret) != 0 || fwd_ret != 0)
                return -1;
            for (int r = 0; r < h; r++)
            {
                if (out.row(r)[0] != bf16_min_finite || out.row(r)[1] != -2.f)
                {
                    fprintf(stderr, "test_pooling1d_gpu_empty_window empty MAX bf16p failed h=%d r=%d got=%g\n", h, r, out.row(r)[0]);
                    return -1;
                }
            }

            ncnn::Mat big_neg(1, h);
            big_neg.fill(-131072.f);
            ncnn::ParamDict pd_pad;
            pd_pad.set(0, 0);
            pd_pad.set(1, 2);
            pd_pad.set(2, 1);
            pd_pad.set(3, 1);
            pd_pad.set(14, 0);
            pd_pad.set(5, 1);
            if (run_pooling1d_gpu_direct(vkdev, pd_pad, opt_bf16p, big_neg, out, fwd_ret) != 0 || fwd_ret != 0)
                return -1;
            for (int r = 0; r < h; r++)
            {
                if (out.row(r)[0] != -131072.f)
                {
                    fprintf(stderr, "test_pooling1d_gpu_empty_window partial-pad bf16p large negative failed h=%d r=%d got=%g\n", h, r, out.row(r)[0]);
                    return -1;
                }
            }
        }

        ncnn::ParamDict pd_avg = pd_max;
        pd_avg.set(0, 1);
        pd_avg.set(6, 0); // avgpool_count_include_pad = 0
        if (run_pooling1d_gpu_direct(vkdev, pd_avg, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != 0)
            return -1;
        if (!(out.row(0)[0] != out.row(0)[0]) || out.row(0)[1] != -2.f)
        {
            fprintf(stderr, "test_pooling1d_gpu_empty_window empty AVG NaN failed h=%d got=%g\n", h, out.row(0)[0]);
            return -1;
        }
    }

    return 0;
}

static int test_pooling1d_gpu_fp16_arithmetic(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    // Direct FP16 arithmetic test (skipped by default test_layer_gpu) proving FP32 AVG accumulation.
    if (vkdev->info.support_fp16_storage() && vkdev->info.support_fp16_arithmetic())
    {
        ncnn::Option opt_fp16a = opt_fp32;
        opt_fp16a.use_fp16_storage = true;
        opt_fp16a.use_fp16_arithmetic = true;

        for (int h = 3; h <= 4; h++)
        {
            // Sum = 20000 * 4.0 = 80000 > FP16 max (65504), average = 4.0 fits in FP16.
            ncnn::Mat a(20000, h);
            a.fill(4.f);
            ncnn::ParamDict pd;
            pd.set(0, 1); // AVG
            pd.set(4, 1); // global

            ncnn::Mat out;
            int fwd_ret = 0;
            if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp16a, a, out, fwd_ret) != 0 || fwd_ret != 0)
                return -1;
            for (int r = 0; r < h; r++)
            {
                if (!NearlyEqual(out[r], 4.f, 0.01f))
                {
                    fprintf(stderr, "test_pooling1d_gpu_fp16_arithmetic global avg failed h=%d r=%d got=%g\n", h, r, out[r]);
                    return -1;
                }
            }

            // Regular pooling under fp16 arithmetic (max + avg).
            ncnn::Mat b = RandomMat(16, h, -2.f, -0.1f);
            for (int pooling_type = 0; pooling_type <= 1; pooling_type++)
            {
                ncnn::ParamDict pd_reg;
                pd_reg.set(0, pooling_type);
                pd_reg.set(1, 3);
                pd_reg.set(2, 2);
                pd_reg.set(3, 1);
                pd_reg.set(5, 0);

                ncnn::Mat ref;
                if (test_layer_naive(ncnn::LayerType::Pooling1D, pd_reg, std::vector<ncnn::Mat>(), b, ref, 0) != 0)
                    return -1;
                if (run_pooling1d_gpu_direct(vkdev, pd_reg, opt_fp16a, b, out, fwd_ret) != 0 || fwd_ret != 0)
                    return -1;
                if (CompareMat(ref, out, 0.01f) != 0)
                {
                    fprintf(stderr, "test_pooling1d_gpu_fp16_arithmetic regular failed h=%d type=%d\n", h, pooling_type);
                    return -1;
                }
            }
        }
    }

    return 0;
}

static int test_pooling1d_gpu_oversized_y(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    // Oversized Y workgroup dispatch (h > 65535) through #7347 virtualization.
    const int big_h = 65537;
    ncnn::Mat a(2, big_h);
    for (int r = 0; r < big_h; r++)
    {
        a.row(r)[0] = -1.f;
        a.row(r)[1] = (float)(r % 17);
    }
    ncnn::ParamDict pd;
    pd.set(0, 0); // MAX
    pd.set(4, 1); // global

    ncnn::Mat out;
    int fwd_ret = 0;
    if (run_pooling1d_gpu_direct(vkdev, pd, opt_fp32, a, out, fwd_ret) != 0 || fwd_ret != 0)
        return -1;
    if (out.dims != 1 || out.w != big_h)
    {
        fprintf(stderr, "test_pooling1d_gpu_oversized_y shape failed\n");
        return -1;
    }
    for (int r = 0; r < big_h; r++)
    {
        if (out[r] != (float)(r % 17))
        {
            fprintf(stderr, "test_pooling1d_gpu_oversized_y failed at r=%d got=%g\n", r, out[r]);
            return -1;
        }
    }

    return 0;
}

static int test_pooling1d_gpu_oom(ncnn::VulkanDevice* vkdev, const ncnn::Option& opt_fp32)
{
    // Vulkan output allocation OOM must return -100 cleanly for both regular and global paths.
    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
    FailVkAllocator fail_alloc(vkdev);

    ncnn::Option opt_upload = opt_fp32;
    opt_upload.blob_vkallocator = blob_vkallocator;
    opt_upload.workspace_vkallocator = blob_vkallocator;
    opt_upload.staging_vkallocator = staging_vkallocator;

    ncnn::Mat a = RandomMat(8, 3);
    ncnn::VkMat a_gpu;
    int oom_test_ret = 0;
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.record_upload(a, a_gpu, opt_upload);
        if (cmd.submit_and_wait() != 0)
            oom_test_ret = -1;
    }

    for (int is_global = 0; oom_test_ret == 0 && is_global <= 1; is_global++)
    {
        ncnn::ParamDict pd;
        pd.set(0, 0);
        if (is_global)
        {
            pd.set(4, 1);
        }
        else
        {
            pd.set(1, 2);
            pd.set(2, 2);
            pd.set(5, 1);
        }

        ncnn::Layer* op = ncnn::create_layer_vulkan("Pooling1D");
        if (!op)
        {
            oom_test_ret = -1;
            break;
        }
        op->vkdev = vkdev;
        if (op->load_param(pd) != 0 || op->create_pipeline(opt_upload) != 0)
        {
            op->destroy_pipeline(opt_upload);
            delete op;
            oom_test_ret = -1;
            break;
        }

        ncnn::Option opt_oom = opt_upload;
        opt_oom.blob_vkallocator = &fail_alloc;
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat out_gpu;
        int oom_ret = op->forward(a_gpu, out_gpu, cmd, opt_oom);
        op->destroy_pipeline(opt_upload);
        delete op;
        if (oom_ret != -100)
        {
            fprintf(stderr, "test_pooling1d_gpu_oom expected -100 got %d is_global=%d\n", oom_ret, is_global);
            oom_test_ret = -1;
            break;
        }
    }

    a_gpu.release();
    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);
    return oom_test_ret;
}

static int test_pooling1d_gpu_edges()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::Option opt_fp32;
    opt_fp32.use_vulkan_compute = true;
    opt_fp32.use_fp16_packed = false;
    opt_fp32.use_fp16_storage = false;
    opt_fp32.use_fp16_arithmetic = false;
    opt_fp32.use_bf16_packed = false;
    opt_fp32.use_bf16_storage = false;

    return 0
           || test_pooling1d_gpu_dynamic_shape(opt_fp32)
           || test_pooling1d_gpu_adaptive_large(vkdev, opt_fp32)
           || test_pooling1d_gpu_invalid_params(vkdev, opt_fp32)
           || test_pooling1d_gpu_neg_inf(vkdev, opt_fp32)
           || test_pooling1d_gpu_empty_window(vkdev, opt_fp32)
           || test_pooling1d_gpu_fp16_arithmetic(vkdev, opt_fp32)
           || test_pooling1d_gpu_oversized_y(vkdev, opt_fp32)
           || test_pooling1d_gpu_oom(vkdev, opt_fp32);
}
#endif // NCNN_VULKAN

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

int main()
{
    SRAND(7767517);

    return 0
           || test_pooling1d_0()
           || test_pooling1d_1()
           || test_pooling1d_2()
           || test_pooling1d_3()
           || test_pooling1d_4()
           || test_pooling1d_asymmetric()
           || test_pooling1d_global_edges()
           || test_pooling1d_adaptive_edges()
#if NCNN_VULKAN
           || test_pooling1d_gpu_edges()
#endif // NCNN_VULKAN
#if NCNN_VALIDATION
           || test_pooling1d_load_param()
           || test_pooling1d_load_param_type()
           || test_pooling1d_load_param_adaptive()
#endif // NCNN_VALIDATION
           ;
}
