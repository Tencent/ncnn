// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

#include <math.h>

static int test_instancenorm(const ncnn::Mat& a, float eps, int affine)
{
    int channels = a.c;

    ncnn::ParamDict pd;
    pd.set(0, affine ? channels : 0);
    pd.set(1, eps);
    pd.set(2, affine);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = RandomMat(channels);
    weights[1] = RandomMat(channels);

    int ret = test_layer("InstanceNorm", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_instancenorm failed a.dims=%d a=(%d %d %d %d) eps=%f affine=%d\n", a.dims, a.w, a.h, a.d, a.c, eps, affine);
    }

    return ret;
}

static int test_instancenorm_0()
{
    return 0
           || test_instancenorm(RandomMat(6, 4, 2), 0.01f, 0)
           || test_instancenorm(RandomMat(3, 3, 12), 0.002f, 0)
           || test_instancenorm(RandomMat(5, 7, 16), 0.02f, 0)
           || test_instancenorm(RandomMat(6, 4, 2), 0.01f, 1)
           || test_instancenorm(RandomMat(3, 3, 12), 0.002f, 1)
           || test_instancenorm(RandomMat(5, 7, 16), 0.02f, 1);
}

static int test_instancenorm_1()
{
    return 0
           || test_instancenorm(RandomMat(5, 4, 3, 3), 0.01f, 0)
           || test_instancenorm(RandomMat(3, 3, 2, 8), 0.002f, 0)
           || test_instancenorm(RandomMat(5, 4, 3, 3), 0.01f, 1)
           || test_instancenorm(RandomMat(3, 3, 2, 8), 0.002f, 1);
}

#if NCNN_ARM82 || NCNN_VULKAN
static ncnn::Mat instancenorm_reference(const ncnn::Mat& a, float eps)
{
    const int size = a.w * a.h * a.d;
    ncnn::Mat expected = a.clone();
    for (int q = 0; q < a.c; q++)
    {
        const float* ptr = a.channel(q);
        float* outptr = expected.channel(q);
        double sum = 0.0;
        for (int i = 0; i < size; i++)
            sum += ptr[i];
        const double mean = sum / size;
        double sqsum = 0.0;
        for (int i = 0; i < size; i++)
        {
            const double d = ptr[i] - mean;
            sqsum += d * d;
        }
        const double inv_stddev = 1.0 / sqrt(sqsum / size + eps);
        for (int i = 0; i < size; i++)
            outptr[i] = (float)((ptr[i] - mean) * inv_stddev);
    }

    return expected;
}
#endif // NCNN_ARM82 || NCNN_VULKAN

#if NCNN_ARM82
static int test_instancenorm_fp16s(const ncnn::Mat& a, float eps, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, affine ? a.c : 0);
    pd.set(1, eps);
    pd.set(2, affine);

    ncnn::Mat expected = instancenorm_reference(a, eps);
    std::vector<ncnn::Mat> weights;
    if (affine)
    {
        weights.resize(2);
        weights[0].create(a.c);
        weights[1].create(a.c);
        for (int q = 0; q < a.c; q++)
        {
            float gamma = (q % 2 ? -1.f : 1.f) * (1.f + q * 0.0625f);
            float beta = (q + 1) * 0.0078125f;
            weights[0][q] = gamma;
            weights[1][q] = beta;

            float* ptr = expected.channel(q);
            for (int i = 0; i < a.w * a.h * a.d; i++)
                ptr[i] = ptr[i] * gamma + beta;
        }
    }

    const int elempacks[] = {1, 4, 8};
    for (int i = 0; i < 3; i++)
    {
        const int elempack = elempacks[i];
        ncnn::Option opt;
        opt.use_packing_layout = elempack != 1;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = true;
        opt.use_fp16_arithmetic = elempack == 8;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;

        ncnn::Mat b;
        int ret = test_layer_cpu(ncnn::layer_to_index("InstanceNorm"), pd, weights, opt, a, b, ncnn::Mat(), 0);
        if (ret != 233 && (ret != 0 || CompareMat(expected, b, 0.001f) != 0))
        {
            fprintf(stderr, "test_instancenorm_fp16s failed a=(%d %d %d %d) eps=%f affine=%d elempack=%d\n", a.w, a.h, a.d, a.c, eps, affine, elempack);
            return -1;
        }
    }

    return 0;
}

static int test_instancenorm_2()
{
    if (!ncnn::cpu_support_arm_asimdhp())
        return 0;

    // constant channels must produce zero or beta, even when mean / sqrt(eps) overflows fp16
    const float values[] = {100.f, -100.f, 29.484375f, 100.0625f, 10000.f, -60000.f, 1024.f, 4096.f};
    const int shapes[][2] = {{1, 1}, {6, 4}, {41, 1}, {128, 128}, {256, 256}};
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++)
    {
        ncnn::Mat a(shapes[k][0], shapes[k][1], 8);
        for (int q = 0; q < a.c; q++)
            a.channel(q).fill(values[q]);

        if (test_instancenorm_fp16s(a, 1e-6f, 0) || test_instancenorm_fp16s(a, 1e-5f, 1))
            return -1;
    }

    // use exactly representable fp16 values around a large mean
    const int widths[] = {4, 7, 8, 9, 12, 35, 1027};
    for (size_t k = 0; k < sizeof(widths) / sizeof(widths[0]); k++)
    {
        ncnn::Mat a(widths[k], 1, 16);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w; i++)
                ptr[i] = 100.f + ((i + q) % 5) * 0.0625f;
        }

        if (test_instancenorm_fp16s(a, 1e-5f, 0) || test_instancenorm_fp16s(a, 1e-5f, 1))
            return -1;
    }

    // a distant first sample must not dominate the mean of a long channel
    ncnn::Mat a(256, 256, 8);
    for (int q = 0; q < a.c; q++)
    {
        float* ptr = a.channel(q);
        for (int i = 0; i < a.w * a.h; i++)
            ptr[i] = i % 2 ? 0.875f : 1.125f;
        ptr[0] = 65504.f;
    }

    return test_instancenorm_fp16s(a, 1e-5f, 1);
}
#endif // NCNN_ARM82

#if NCNN_VULKAN
static int test_instancenorm_gpu_reference(const ncnn::Mat& a, float tolerance = 0.005f, bool subgroup_only = false)
{
    if (subgroup_only)
    {
        const ncnn::GpuInfo& info = ncnn::get_gpu_info();
        const int subgroup_size = (int)info.subgroup_size();
        const uint32_t required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if (subgroup_size < 4 || subgroup_size > 128 || (info.support_subgroup_ops() & required) != required)
            return 0;
    }

    const float eps = 1e-5f;
    ncnn::Mat expected = instancenorm_reference(a, eps);

    ncnn::ParamDict pd;
    pd.set(0, 0);
    pd.set(1, eps);
    pd.set(2, 0);

    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    for (int subgroup = subgroup_only ? 1 : 0; subgroup < 2; subgroup++)
    {
        opt.use_subgroup_ops = subgroup != 0;
        ncnn::Mat b;
        int ret = test_layer_gpu(ncnn::layer_to_index("InstanceNorm"), pd, std::vector<ncnn::Mat>(), opt, a, b, ncnn::Mat(), 0);
        // allow rounding in the existing float coeffs/norm shaders, including FMA
        if (ret != 233 && (ret != 0 || CompareMat(expected, b, tolerance) != 0))
        {
            fprintf(stderr, "test_instancenorm_gpu_reference failed a=(%d %d %d %d) subgroup=%d\n", a.w, a.h, a.d, a.c, subgroup);
            return -1;
        }
    }

    return 0;
}

static int test_instancenorm_gpu_fp16()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // exercise runtime extents with an FP16 VkMat channel stride
    const ncnn::Mat a = RandomMat(65, 2, 3);

    ncnn::ParamDict pd;
    pd.set(0, a.c);
    pd.set(1, 0.001f);
    pd.set(2, 0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_subgroup_ops = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    const std::vector<ncnn::Mat> weights;
    int ret = test_layer_opt("InstanceNorm", pd, weights, opt, a, 0.001f, TEST_LAYER_DISABLE_CPU_TESTING);
    if (ret != 0)
        fprintf(stderr, "test_instancenorm_gpu_fp16 failed ret=%d\n", ret);

    return ret;
}

static int test_instancenorm_gpu_long_mean()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // exercise the merge of many tile means around a distant first sample
    ncnn::Mat a(2048, 2048, 1);
    float* ptr = a.channel(0);
    for (int i = 0; i < a.w * a.h; i++)
        ptr[i] = i % 2 == 0 ? 0.9f : 1.1f;
    ptr[0] = 1000.1f;
    return test_instancenorm_gpu_reference(a, 0.0001f);
}

static int test_instancenorm_gpu_numerics()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // preserve a fractional mean for both the fused path and the separate apply shader
    // enough short, packed channels to run reductions independently per subgroup
    ncnn::Mat packed(31, 1, 512);
    for (int q = 0; q < packed.c; q++)
    {
        float* ptr = packed.channel(q);
        for (int i = 0; i < packed.w; i++)
            ptr[i] = 65536.f + ((i * 3 + q) % 5) * 0.0078125f;
    }
    if (test_instancenorm_gpu_reference(packed, 0.0001f, true))
        return -1;

    const int widths[] = {31, 4097};
    for (int k = 0; k < 2; k++)
    {
        ncnn::Mat shifted(widths[k], 1, 4);
        for (int q = 0; q < shifted.c; q++)
        {
            float* ptr = shifted.channel(q);
            for (int i = 0; i < shifted.w; i++)
                ptr[i] = 65536.f + ((i + q) % 3) * 0.0078125f;
        }
        if (test_instancenorm_gpu_reference(shifted, 0.0001f, true) != 0)
            return -1;
    }

    const int channels[] = {1, 4};
    for (int c = 0; c < 2; c++)
    {
        ncnn::Mat a(256, 256, channels[c]);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w * a.h; i++)
                ptr[i] = 10.1f + q * 0.5f;
        }
        if (test_instancenorm_gpu_reference(a) != 0)
            return -1;

        a.create(257, 255, channels[c]);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w * a.h; i++)
                ptr[i] = 10.f + q * 0.5f + (i % 7 - 3) * 0.125f;
        }
        if (test_instancenorm_gpu_reference(a) != 0)
            return -1;

        // keep small squared deviations from being lost after large outliers
        a.create(1024, 2048, channels[c]);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w * a.h; i++)
                ptr[i] = ((i / 4) % 2 ? -1.f : 1.f) / 64;
            for (int i = 0; i < 4; i++)
                ptr[i] = 64.f;
            for (int i = 4; i < 8; i++)
                ptr[i] = -64.f;
        }
        if (test_instancenorm_gpu_reference(a, 0.0001f) != 0)
            return -1;
    }

    return 0;
}

static int test_instancenorm_gpu_dispatch()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    if (test_instancenorm_gpu_reference(RandomMat(1, 1, 256)) != 0
            || test_instancenorm_gpu_reference(RandomMat(32769, 1, 4)) != 0)
        return -1;

    ncnn::Mat a(2, 1, 65537);
    for (int q = 0; q < a.c; q++)
    {
        float* ptr = a.channel(q);
        ptr[0] = -1.f;
        ptr[1] = 1.f;
    }
    const float eps = 1e-5f;
    ncnn::Mat expected = instancenorm_reference(a, eps);

    ncnn::ParamDict pd;
    pd.set(0, 0);
    pd.set(1, eps);
    pd.set(2, 0);

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    for (int subgroup = 0; subgroup < 2; subgroup++)
    {
        ncnn::Option opt;
        opt.use_vulkan_compute = true;
        opt.use_subgroup_ops = subgroup != 0;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;

        ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
        ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
        opt.blob_vkallocator = blob_vkallocator;
        opt.workspace_vkallocator = blob_vkallocator;
        opt.staging_vkallocator = staging_vkallocator;

        ncnn::Layer* op = ncnn::create_layer_vulkan("InstanceNorm");
        op->vkdev = vkdev;
        op->load_param(pd);
        ncnn::ModelBinFromMatArray mb(0);
        op->load_model(mb);
        int ret = op->create_pipeline(opt);

        ncnn::Mat b;
        if (ret == 0)
        {
            // clone directly to avoid the packing shader's separate channel dispatch limit
            ncnn::VkCompute cmd(vkdev);
            ncnn::VkMat a_gpu;
            cmd.record_clone(a, a_gpu, opt);
            ret = op->forward_inplace(a_gpu, cmd, opt);
            if (ret == 0)
            {
                cmd.record_clone(a_gpu, b, opt);
                ret = cmd.submit_and_wait();
            }
        }

        op->destroy_pipeline(opt);
        delete op;
        vkdev->reclaim_blob_allocator(blob_vkallocator);
        vkdev->reclaim_staging_allocator(staging_vkallocator);

        if (ret != 0 || CompareMat(expected, b, 0.001f) != 0)
        {
            fprintf(stderr, "test_instancenorm_gpu_dispatch failed a=(%d %d %d %d) subgroup=%d ret=%d\n", a.w, a.h, a.d, a.c, subgroup, ret);
            return -1;
        }
    }
    return 0;
}
#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_instancenorm_0()
           || test_instancenorm_1()
#if NCNN_ARM82
           || test_instancenorm_2()
#endif // NCNN_ARM82
#if NCNN_VULKAN
           || test_instancenorm_gpu_fp16()
           || test_instancenorm_gpu_numerics()
           || test_instancenorm_gpu_long_mean()
           || test_instancenorm_gpu_dispatch()
#endif // NCNN_VULKAN
           ;
}
