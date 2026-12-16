// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

static void set_memorydata_params(ncnn::ParamDict& pd, const ncnn::Mat& a)
{
    pd.set(0, a.w);
    if (a.dims >= 2)
        pd.set(1, a.h);
    if (a.dims == 4)
        pd.set(11, a.d);
    if (a.dims >= 3)
        pd.set(2, a.c);
}

static int test_memorydata(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    set_memorydata_params(pd, a);
    pd.set(21, a.elemsize == 1u ? 3 : 1);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = a;

    std::vector<ncnn::Mat> as(0);

    int ret = test_layer("MemoryData", pd, weights, as, 1);
    if (ret != 0)
    {
        fprintf(stderr, "test_memorydata failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

static int test_memorydata_4d()
{
    return 0
           || test_memorydata(RandomMat(5, 7, 3, 16))
           || test_memorydata(RandomMat(3, 5, 4, 13))
           || test_memorydata(RandomS8Mat(5, 7, 3, 16))
           || test_memorydata(RandomS8Mat(3, 5, 4, 13));
}

static int test_memorydata_0()
{
    return 0
           || test_memorydata(RandomMat(5, 7, 16))
           || test_memorydata(RandomMat(3, 5, 13))
           || test_memorydata(RandomS8Mat(5, 7, 16))
           || test_memorydata(RandomS8Mat(3, 5, 13));
}

static int test_memorydata_1()
{
    return 0
           || test_memorydata(RandomMat(6, 16))
           || test_memorydata(RandomMat(7, 15))
           || test_memorydata(RandomS8Mat(6, 16))
           || test_memorydata(RandomS8Mat(7, 15));
}

static int test_memorydata_2()
{
    return 0
           || test_memorydata(RandomMat(128))
           || test_memorydata(RandomMat(127))
           || test_memorydata(RandomS8Mat(128))
           || test_memorydata(RandomS8Mat(127));
}

#if NCNN_VALIDATION
static int test_memorydata_load_param()
{
    ncnn::ParamDict pd;
    if (test_layer_param(ncnn::LayerType::MemoryData, pd))
        return -1;

    // valid explicit shapes
    pd.set(0, 5);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd))
        return -1;

    pd.set(1, 7);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd))
        return -1;

    pd.set(2, 3);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd))
        return -1;

    pd.set(11, 2);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd))
        return -1;

    // negative dimensions
    pd.set(0, -1);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd, -1))
        return -1;

    // element count exceeds INT_MAX (65537 * 65536 overflows 32-bit int)
    pd.set(0, 65537);
    pd.set(1, 65536);
    pd.set(2, 0);
    pd.set(11, 0);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd, -1))
        return -1;

    // 4-D element count overflow
    pd.set(0, 65536);
    pd.set(1, 65536);
    pd.set(2, 1);
    pd.set(11, 1);
    if (test_layer_param(ncnn::LayerType::MemoryData, pd, -1))
        return -1;

    return 0;
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
#if NCNN_VALIDATION
           || test_memorydata_load_param()
#endif // NCNN_VALIDATION
           || test_memorydata_4d()
           || test_memorydata_0()
           || test_memorydata_1()
           || test_memorydata_2();
}
