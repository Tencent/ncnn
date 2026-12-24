// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static int test_power(const ncnn::Mat& a, float power = 1.1f, float scale = 1.5f, float shift = 2.f)
{
    ncnn::ParamDict pd;
    pd.set(0, power);
    pd.set(1, scale);
    pd.set(2, shift);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Power", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_power failed a.dims=%d a=(%d %d %d %d) power=%f scale=%f shift=%f\n", a.dims, a.w, a.h, a.d, a.c, power, scale, shift);
    }

    return ret;
}

static int test_power_0()
{
    return 0
           || test_power(RandomMat(5, 6, 7, 24))
           || test_power(RandomMat(7, 8, 9, 12))
           || test_power(RandomMat(3, 4, 5, 13))
           || test_power(RandomMat(5, 7, 24))
           || test_power(RandomMat(7, 9, 12))
           || test_power(RandomMat(3, 5, 13));
}

static int test_power_1()
{
    return 0
           || test_power(RandomMat(15, 24))
           || test_power(RandomMat(19, 12))
           || test_power(RandomMat(17, 15));
}

static int test_power_2()
{
    return 0
           || test_power(RandomMat(128))
           || test_power(RandomMat(124))
           || test_power(RandomMat(127));
}

static int test_power_3()
{
    ncnn::Mat a(65, 8);
    for (int i = 0; i < a.w * a.h; i++)
        a[i] = (i % 7 - 3) * 0.5f;

    return 0
           || test_power(a, 1.f, 1.f, 0.f)
           || test_power(a, 2.f, 2.f, -1.f)
           || test_power(a, 0.f, 1.f, 0.f)
           || test_power(a, 3.f, 1.f, 0.f)
           || test_power(a, 4.f, 1.f, 0.f)
           || test_power(a, -1.f, 1.f, 0.f)
           || test_power(a, 0.5f, 1.f, 1.5f);
}

int main()
{
    SRAND(7767517);

    return 0
           || test_power_0()
           || test_power_1()
           || test_power_2()
           || test_power_3();
}
