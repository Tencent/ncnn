// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif // NCNN_VULKAN

static int test_normalize(const ncnn::Mat& a, int across_spatial, int across_channel, int channel_shared, float eps, int eps_mode, int flag = 0)
{
    int scale_data_size = channel_shared ? 1 : a.c;

    ncnn::ParamDict pd;
    pd.set(0, across_spatial);
    pd.set(4, across_channel);
    pd.set(1, channel_shared);
    pd.set(2, eps);
    pd.set(3, scale_data_size);
    pd.set(9, eps_mode);

    std::vector<ncnn::Mat> weights(1);
    int ret;
#if NCNN_VULKAN
    if (flag & TEST_LAYER_ENABLE_GPU_FP16_ARITHMETIC)
    {
        weights[0].create(scale_data_size);
        weights[0].fill(20.f);

        ncnn::Option opt;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = true;
        opt.use_fp16_arithmetic = true;

        // keep the fp16 arithmetic tolerance tight enough to catch zero outputs
        ret = test_layer(ncnn::layer_to_index("Normalize"), pd, weights, opt, a, ncnn::Mat(), 0.001f, flag | TEST_LAYER_DISABLE_CPU_TESTING);
    }
    else
#endif // NCNN_VULKAN
    {
        weights[0] = RandomMat(scale_data_size);
        ret = test_layer("Normalize", pd, weights, a, 0.001f, flag);
    }
    if (ret != 0)
    {
        fprintf(stderr, "test_normalize failed a.dims=%d a=(%d %d %d %d) across_spatial=%d across_channel=%d channel_shared=%d eps=%g eps_mode=%d\n", a.dims, a.w, a.h, a.d, a.c, across_spatial,
                across_channel, channel_shared, eps, eps_mode);
    }

    return ret;
}

static int test_normalize_0()
{
    ncnn::Mat a = RandomMat(6, 4, 2);
    ncnn::Mat b = RandomMat(5, 7, 8);

    return 0
           || test_normalize(RandomMat(4, 1, 7), 1, 0, 0, 0.01f, 0)
           || test_normalize(a, 1, 0, 0, 0.01f, 0)
           || test_normalize(a, 1, 0, 0, 0.001f, 1)
           || test_normalize(a, 1, 0, 0, 0.002f, 2)
           || test_normalize(a, 1, 0, 1, 0.01f, 0)
           || test_normalize(a, 1, 0, 1, 0.001f, 1)
           || test_normalize(a, 1, 0, 1, 0.002f, 2)
           || test_normalize(b, 1, 0, 0, 0.01f, 0)
           || test_normalize(b, 1, 0, 0, 0.001f, 1)
           || test_normalize(b, 1, 0, 0, 0.002f, 2)
           || test_normalize(b, 1, 0, 1, 0.01f, 0)
           || test_normalize(b, 1, 0, 1, 0.001f, 1)
           || test_normalize(b, 1, 0, 1, 0.002f, 2);
}

static int test_normalize_1()
{
    ncnn::Mat a = RandomMat(5, 6, 3);
    ncnn::Mat b = RandomMat(3, 4, 8);

    return 0
           || test_normalize(a, 0, 1, 0, 0.01f, 0)
           || test_normalize(a, 0, 1, 0, 0.001f, 1)
           || test_normalize(a, 0, 1, 0, 0.002f, 2)
           || test_normalize(a, 0, 1, 1, 0.01f, 0)
           || test_normalize(a, 0, 1, 1, 0.001f, 1)
           || test_normalize(a, 0, 1, 1, 0.002f, 2)
           || test_normalize(b, 0, 1, 0, 0.01f, 0)
           || test_normalize(b, 0, 1, 0, 0.001f, 1)
           || test_normalize(b, 0, 1, 0, 0.002f, 2)
           || test_normalize(b, 0, 1, 1, 0.01f, 0)
           || test_normalize(b, 0, 1, 1, 0.001f, 1)
           || test_normalize(b, 0, 1, 1, 0.002f, 2);
}

static int test_normalize_2()
{
    ncnn::Mat a = RandomMat(2, 3, 5);
    ncnn::Mat b = RandomMat(4, 6, 8);

    return 0
           || test_normalize(a, 1, 1, 0, 0.01f, 0)
           || test_normalize(a, 1, 1, 0, 0.001f, 1)
           || test_normalize(a, 1, 1, 0, 0.002f, 2)
           || test_normalize(a, 1, 1, 1, 0.01f, 0)
           || test_normalize(a, 1, 1, 1, 0.001f, 1)
           || test_normalize(a, 1, 1, 1, 0.002f, 2)
           || test_normalize(b, 1, 1, 0, 0.01f, 0)
           || test_normalize(b, 1, 1, 0, 0.001f, 1)
           || test_normalize(b, 1, 1, 0, 0.002f, 2)
           || test_normalize(b, 1, 1, 1, 0.01f, 0)
           || test_normalize(b, 1, 1, 1, 0.001f, 1)
           || test_normalize(b, 1, 1, 1, 0.002f, 2);
}

static int test_normalize_3()
{
    ncnn::Mat a = RandomMat(5, 4, 3, 3);
    ncnn::Mat b = RandomMat(3, 3, 2, 8);

    return 0
           || test_normalize(a, 1, 0, 0, 0.01f, 0)
           || test_normalize(a, 1, 0, 1, 0.001f, 1)
           || test_normalize(b, 0, 1, 0, 0.002f, 2)
           || test_normalize(b, 0, 1, 1, 0.01f, 0)
           || test_normalize(a, 1, 1, 0, 0.001f, 1)
           || test_normalize(b, 1, 1, 1, 0.002f, 2);
}

static int test_normalize_4()
{
    ncnn::Mat a = RandomMat(17, 13, 24);
    ncnn::Mat b = RandomMat(9, 7, 3, 16);

    return 0
           || test_normalize(a, 1, 0, 0, 0.01f, 0, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(a, 1, 0, 1, 0.001f, 1, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(a, 0, 1, 0, 0.002f, 2, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(a, 1, 1, 1, 0.01f, 0, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(b, 1, 0, 0, 0.001f, 1, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(b, 0, 1, 1, 0.002f, 2, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(b, 1, 1, 0, 0.01f, 0, TEST_LAYER_ENABLE_THREADING | TEST_LAYER_DISABLE_GPU_TESTING);
}

static int test_normalize_5()
{
    ncnn::Mat a = RandomMat(7, 5, 16, -0.00001f, 0.00001f);
    ncnn::Mat b = RandomMat(9, 7, 24, -0.00001f, 0.00001f);

    return 0
           || test_normalize(a, 1, 0, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(a, 0, 1, 1, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(a, 1, 1, 0, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(b, 1, 0, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(b, 0, 1, 1, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(b, 1, 1, 0, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING);
}

static int test_normalize_6()
{
    return 0
           // dims=1/2, packing is along spatial dimensions
           || test_normalize(RandomMat(7), 1, 0, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(12), 1, 0, 1, 0.0001f, 1)
           || test_normalize(RandomMat(12), 0, 1, 0, 0.0001f, 0)
           || test_normalize(RandomMat(24), 1, 1, 0, 0.0001f, 2)
           || test_normalize(RandomMat(32), 1, 1, 1, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 3), 1, 0, 0, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 12), 1, 1, 1, 0.0001f, 2)
           || test_normalize(RandomMat(7, 12), 0, 1, 1, 0.0001f, 1)
           || test_normalize(RandomMat(7, 24), 1, 0, 1, 0.0001f, 0)
           || test_normalize(RandomMat(7, 32), 1, 1, 0, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)

           // dims=3, packing is along channels
           // pack1 / pack4 / pack8 / pack16
           || test_normalize(RandomMat(7, 5, 3), 1, 0, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 5, 12), 1, 0, 1, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 5, 24), 1, 0, 0, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 5, 32), 1, 0, 1, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)

           // across-channel path, exercise short spatial tails
           || test_normalize(RandomMat(1, 1, 12), 0, 1, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(2, 1, 12), 0, 1, 1, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(3, 1, 12), 0, 1, 0, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(4, 1, 12), 0, 1, 1, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(3, 1, 24), 0, 1, 0, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(3, 1, 32), 0, 1, 1, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING)

           // across-spatial + across-channel
           || test_normalize(RandomMat(7, 5, 3), 1, 1, 1, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 5, 12), 1, 1, 0, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 5, 24), 1, 1, 1, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(7, 5, 32), 1, 1, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)

           // dims=4 packed path
           || test_normalize(RandomMat(3, 5, 3, 12), 0, 1, 0, 0.0001f, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(3, 5, 3, 24), 1, 0, 1, 0.0001f, 2, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_normalize(RandomMat(3, 5, 3, 32), 1, 1, 0, 0.0001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)

           // (0, 0) is a no-op, one case is sufficient
           || test_normalize(RandomMat(7, 5, 12), 0, 0, 0, 0.0001f, 0);
}

static int test_normalize_7()
{
    // all-zero vectors with a tiny eps produce coefficients too large for fp16
    ncnn::Mat a = RandomMat(7, 5, 16);
    for (int q = 0; q < a.c; q++)
    {
        float* ptr = a.channel(q);
        for (int i = 0; i < a.w * a.h; i += 3)
        {
            ptr[i] = 0.f;
        }
    }

    ncnn::Mat b = RandomMat(6, 4, 12);
    b.channel(5).fill(0.f);

    ncnn::Mat c(5, 3, 8);
    c.fill(0.f);

    ncnn::Mat d = RandomMat(5, 3, 7);
    d.channel(3).fill(0.f);

    return 0
           || test_normalize(a, 0, 1, 0, 1e-10f, 0)
           || test_normalize(a, 0, 1, 1, 1e-12f, 1)
           || test_normalize(a, 0, 1, 0, 1e-12f, 2)
           || test_normalize(b, 1, 0, 0, 1e-10f, 0)
           || test_normalize(b, 1, 0, 1, 1e-12f, 1)
           || test_normalize(b, 1, 0, 0, 1e-12f, 2)
           || test_normalize(c, 1, 1, 0, 1e-10f, 0)
           || test_normalize(c, 1, 1, 1, 1e-12f, 1)
           || test_normalize(c, 1, 1, 0, 1e-12f, 2)
           || test_normalize(d, 1, 0, 0, 1e-10f, 0);
}

#if NCNN_VULKAN
static int test_normalize_gpu_fp16a()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // exercise both overflowing and zero square sums in pack1 and pack4
    ncnn::Mat a(2, 1, 512);
    for (int q = 0; q < a.c; q++)
    {
        float* ptr = a.channel(q);
        ptr[0] = 16.f;
        ptr[1] = 0.f;
    }

    ncnn::Mat b(257, 1, 4);
    b.fill(16.f);
    b.channel(0).fill(0.f);

    return 0
           || test_normalize(a.channel_range(0, 257), 0, 1, 0, 1e-10f, 0, TEST_LAYER_ENABLE_GPU_FP16_ARITHMETIC)
           || test_normalize(a, 0, 1, 0, 1e-10f, 0, TEST_LAYER_ENABLE_GPU_FP16_ARITHMETIC)
           || test_normalize(b.channel_range(0, 3), 1, 0, 1, 1e-12f, 1, TEST_LAYER_ENABLE_GPU_FP16_ARITHMETIC)
           || test_normalize(b, 1, 0, 1, 1e-12f, 1, TEST_LAYER_ENABLE_GPU_FP16_ARITHMETIC);
}
#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_normalize_0()
           || test_normalize_1()
           || test_normalize_2()
           || test_normalize_3()
           || test_normalize_4()
           || test_normalize_5()
           || test_normalize_6()
           || test_normalize_7()
#if NCNN_VULKAN
           || test_normalize_gpu_fp16a()
#endif // NCNN_VULKAN
           ;
}
