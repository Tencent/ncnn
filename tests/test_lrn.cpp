// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

static int test_lrn(const ncnn::Mat& a, int region_type, int local_size, float alpha, float beta, float bias, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, region_type);
    pd.set(1, local_size);
    pd.set(2, alpha);
    pd.set(3, beta);
    pd.set(4, bias);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("LRN", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_lrn failed a.dims=%d a=(%d %d %d) region_type=%d local_size=%d alpha=%f beta=%f bias=%f\n", a.dims, a.w, a.h, a.c, region_type, local_size, alpha, beta, bias);
    }

    return ret;
}

static int test_lrn_0()
{
    ncnn::Mat a = RandomMat(11, 7, 12);

    return 0
           || test_lrn(a, 0, 2, 1.f, 0.75f, 1.f)
           || test_lrn(a, 0, 4, 2.f, 0.12f, 1.33f)
           || test_lrn(a, 0, 1, 1.f, 0.75f, 1.f)
           || test_lrn(a, 0, 5, 2.f, 0.12f, 1.33f)
           || test_lrn(a, 1, 1, 0.6f, 0.4f, 2.4f)
           || test_lrn(a, 1, 3, 1.f, 0.75f, 0.5f);
}

static int test_lrn_1()
{
    ncnn::Mat a = RandomMat(10, 8, 16);

    return 0
           || test_lrn(a, 0, 2, 1.f, 0.75f, 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 0, 4, 2.f, 0.12f, 1.33f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 0, 1, 1.f, 0.75f, 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 0, 5, 2.f, 0.12f, 1.33f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 1, 1, 0.6f, 0.4f, 2.4f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 1, 3, 1.f, 0.75f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING);
}

static int test_lrn_2()
{
    ncnn::Mat a = RandomMat(12, 10, 9);

    return 0
           || test_lrn(a, 0, 2, 1.f, 0.75f, 1.f)
           || test_lrn(a, 0, 4, 2.f, 0.12f, 1.33f)
           || test_lrn(a, 0, 1, 1.f, 0.75f, 1.f)
           || test_lrn(a, 0, 5, 2.f, 0.12f, 1.33f)
           || test_lrn(a, 1, 1, 0.6f, 0.4f, 2.4f)
           || test_lrn(a, 1, 3, 1.f, 0.75f, 0.5f);
}

static int test_lrn_even_window()
{
    ncnn::Mat a(1, 1, 5);
    for (int q = 0; q < 5; q++)
        a.channel(q)[0] = q + 1.f;

    const int local_sizes[] = {2, 4, 8};
    // Squared channel sums for [q - size / 2, q + (size - 1) / 2],
    // with zeros outside the five channels containing 1, 2, 3, 4, 5.
    const float square_sums[][5] = {{1.f, 5.f, 13.f, 25.f, 41.f},
        {5.f, 14.f, 30.f, 54.f, 50.f},
        {30.f, 55.f, 55.f, 55.f, 55.f}
    };

    for (int i = 0; i < 3; i++)
    {
        ncnn::ParamDict pd;
        pd.set(0, 0);
        pd.set(1, local_sizes[i]);
        pd.set(2, 1.f);
        pd.set(3, 1.f);
        pd.set(4, 1.f);

        ncnn::Mat expected(1, 1, 5);
        for (int q = 0; q < 5; q++)
            expected.channel(q)[0] = (q + 1.f) / (1.f + square_sums[i][q] / local_sizes[i]);

        ncnn::Mat actual;
        std::vector<ncnn::Mat> weights;
        if (test_layer_naive(ncnn::LayerType::LRN, pd, weights, a, actual, 0) != 0 || CompareMat(expected, actual, 0.000001f) != 0)
        {
            fprintf(stderr, "test_lrn_even_window failed local_size=%d\n", local_sizes[i]);
            return -1;
        }

        if (test_lrn(a, 0, local_sizes[i], 1.f, 1.f, 1.f) != 0)
            return -1;
    }

    return 0;
}

static int test_lrn_4d_within_channel()
{
    ncnn::Mat a(1, 1, 3, 1);
    for (int z = 0; z < 3; z++)
        a.channel(0)[z] = z + 1.f;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 3);
    pd.set(2, 1.f);
    pd.set(3, 1.f);
    pd.set(4, 1.f);

    // 4d WITHIN_CHANNEL uses a 3x3x3 window over (w, h, d)
    ncnn::Mat expected(1, 1, 3, 1);
    expected.channel(0)[0] = 1.f / (1.f + 5.f / 27.f);
    expected.channel(0)[1] = 2.f / (1.f + 14.f / 27.f);
    expected.channel(0)[2] = 3.f / (1.f + 13.f / 27.f);

    ncnn::Mat actual;
    std::vector<ncnn::Mat> weights;
    if (test_layer_naive(ncnn::LayerType::LRN, pd, weights, a, actual, 0) != 0 || CompareMat(expected, actual, 0.000001f) != 0)
    {
        fprintf(stderr, "test_lrn_4d_within_channel failed\n");
        return -1;
    }

    return test_lrn(a, 1, 3, 1.f, 1.f, 1.f, TEST_LAYER_DISABLE_GPU_TESTING);
}

static int test_lrn_4d()
{
    ncnn::Mat a = RandomMat(5, 4, 3, 2);
    ncnn::Mat b = RandomMat(6, 7, 8, 5);

    return 0
           || test_lrn(a, 0, 2, 1.f, 0.75f, 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 0, 5, 2.f, 0.12f, 1.33f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 1, 1, 0.6f, 0.4f, 2.4f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(a, 1, 3, 1.f, 0.75f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(b, 0, 2, 1.f, 0.75f, 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(b, 1, 2, 1.f, 0.75f, 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_lrn(b, 1, 3, 1.f, 0.75f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING);
}

#if NCNN_VALIDATION
static int test_lrn_load_param()
{
    ncnn::ParamDict base;
    if (test_layer_param(ncnn::LayerType::LRN, base, 0) != 0)
        return -1;

    for (int i = 0; i <= 1; i++)
    {
        if (test_layer_param(ncnn::LayerType::LRN, base, 0, i, 0) != 0)
            return -1;
    }

    const int invalid[] = {-1, 2, INT_MIN, INT_MAX};
    for (int i = 0; i < 4; i++)
    {
        if (test_layer_param(ncnn::LayerType::LRN, base, 0, invalid[i], -1) != 0)
            return -1;
    }

    return 0;
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_lrn_even_window()
           || test_lrn_4d_within_channel()
           || test_lrn_0()
           || test_lrn_1()
           || test_lrn_2()
           || test_lrn_4d()
#if NCNN_VALIDATION
           || test_lrn_load_param()
#endif // NCNN_VALIDATION
           ;
}
