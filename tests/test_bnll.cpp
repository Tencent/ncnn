// Copyright 2022 JasonZhang892 <zqhy_0929@163.com>
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static int test_bnll(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("BNLL", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_bnll failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

static int test_bnll_0()
{
    return 0
           || test_bnll(RandomMat(5, 6, 7, 24))
           || test_bnll(RandomMat(7, 8, 9, 12))
           || test_bnll(RandomMat(3, 4, 5, 13))
           || test_bnll(RandomMat(5, 7, 24))
           || test_bnll(RandomMat(7, 9, 12))
           || test_bnll(RandomMat(3, 5, 13));
}

static int test_bnll_1()
{
    return 0
           || test_bnll(RandomMat(15, 24))
           || test_bnll(RandomMat(17, 12))
           || test_bnll(RandomMat(19, 15));
}

static int test_bnll_2()
{
    return 0
           || test_bnll(RandomMat(128))
           || test_bnll(RandomMat(124))
           || test_bnll(RandomMat(127));
}

static int test_bnll_3()
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    const ncnn::Mat inputs[] = {RandomMat(3, 1025, 3), RandomMat(33, 35, 8), RandomMat(8195, -100.f, 100.f)};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); i++)
    {
        const ncnn::Mat& a = inputs[i];
        int ret = test_layer("BNLL", pd, weights, a, 0.001, TEST_LAYER_ENABLE_THREADING);
        if (ret != 0)
        {
            fprintf(stderr, "test_bnll failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
            return ret;
        }
    }

    return 0;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_bnll_0()
           || test_bnll_1()
           || test_bnll_2()
           || test_bnll_3();
}
