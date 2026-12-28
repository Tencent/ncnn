// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

#include <limits.h>

static int test_squeeze(const ncnn::Mat& a, int squeeze_w, int squeeze_h, int squeeze_d, int squeeze_c)
{
    ncnn::ParamDict pd;
    pd.set(0, squeeze_w);
    pd.set(1, squeeze_h);
    pd.set(11, squeeze_d);
    pd.set(2, squeeze_c);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Squeeze", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_squeeze failed a.dims=%d a=(%d %d %d %d) squeeze_w=%d squeeze_h=%d squeeze_d=%d squeeze_c=%d\n", a.dims, a.w, a.h, a.d, a.c, squeeze_w, squeeze_h, squeeze_d, squeeze_c);
    }

    return ret;
}

static std::vector<int> IntArray(int a0)
{
    std::vector<int> m(1);
    m[0] = a0;
    return m;
}

static std::vector<int> IntArray(int a0, int a1)
{
    std::vector<int> m(2);
    m[0] = a0;
    m[1] = a1;
    return m;
}

static std::vector<int> IntArray(int a0, int a1, int a2)
{
    std::vector<int> m(3);
    m[0] = a0;
    m[1] = a1;
    m[2] = a2;
    return m;
}

static std::vector<int> IntArray(int a0, int a1, int a2, int a3)
{
    std::vector<int> m(4);
    m[0] = a0;
    m[1] = a1;
    m[2] = a2;
    m[3] = a3;
    return m;
}

static void print_int_array(const std::vector<int>& a)
{
    fprintf(stderr, "[");
    for (size_t i = 0; i < a.size(); i++)
    {
        fprintf(stderr, " %d", a[i]);
    }
    fprintf(stderr, " ]");
}

static int test_squeeze_axes(const ncnn::Mat& a, const std::vector<int>& axes_array)
{
    ncnn::Mat axes(axes_array.size());
    {
        int* p = axes;
        for (size_t i = 0; i < axes_array.size(); i++)
        {
            p[i] = axes_array[i];
        }
    }

    ncnn::ParamDict pd;
    pd.set(3, axes);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Squeeze", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_squeeze_axes failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
        fprintf(stderr, " axes=");
        print_int_array(axes_array);
        fprintf(stderr, "\n");
    }

    return ret;
}

static int test_squeeze_all_params(const ncnn::Mat& a)
{
    return 0
           || test_squeeze(a, 0, 0, 0, 0)
           || test_squeeze(a, 0, 0, 0, 1)
           || test_squeeze(a, 0, 0, 1, 0)
           || test_squeeze(a, 0, 0, 1, 1)
           || test_squeeze(a, 0, 1, 0, 0)
           || test_squeeze(a, 0, 1, 0, 1)
           || test_squeeze(a, 0, 1, 1, 0)
           || test_squeeze(a, 0, 1, 1, 1)
           || test_squeeze(a, 1, 0, 0, 0)
           || test_squeeze(a, 1, 0, 0, 1)
           || test_squeeze(a, 1, 0, 1, 0)
           || test_squeeze(a, 1, 0, 1, 1)
           || test_squeeze(a, 1, 1, 0, 0)
           || test_squeeze(a, 1, 1, 0, 1)
           || test_squeeze(a, 1, 1, 1, 0)
           || test_squeeze(a, 1, 1, 1, 1)

           || test_squeeze_axes(a, IntArray(0))
           || test_squeeze_axes(a, IntArray(1))
           || test_squeeze_axes(a, IntArray(2))
           || test_squeeze_axes(a, IntArray(3))
           || test_squeeze_axes(a, IntArray(0, 1))
           || test_squeeze_axes(a, IntArray(0, 2))
           || test_squeeze_axes(a, IntArray(0, 3))
           || test_squeeze_axes(a, IntArray(1, 2))
           || test_squeeze_axes(a, IntArray(1, 3))
           || test_squeeze_axes(a, IntArray(2, 3))
           || test_squeeze_axes(a, IntArray(0, 1, 2))
           || test_squeeze_axes(a, IntArray(0, 1, 3))
           || test_squeeze_axes(a, IntArray(0, 2, 3))
           || test_squeeze_axes(a, IntArray(1, 2, 3))
           || test_squeeze_axes(a, IntArray(0, 1, 2, 3));
}

static int test_squeeze_0()
{
    return 0
           || test_squeeze_all_params(RandomMat(4, 5, 7, 16))
           || test_squeeze_all_params(RandomMat(4, 5, 1, 15))
           || test_squeeze_all_params(RandomMat(4, 1, 7, 12))
           || test_squeeze_all_params(RandomMat(1, 5, 7, 16))
           || test_squeeze_all_params(RandomMat(1, 5, 1, 15))
           || test_squeeze_all_params(RandomMat(1, 1, 7, 12))
           || test_squeeze_all_params(RandomMat(6, 1, 1, 16))
           || test_squeeze_all_params(RandomMat(1, 1, 1, 15))
           || test_squeeze_all_params(RandomMat(4, 5, 7, 1))
           || test_squeeze_all_params(RandomMat(4, 5, 1, 1))
           || test_squeeze_all_params(RandomMat(4, 1, 7, 1))
           || test_squeeze_all_params(RandomMat(1, 5, 7, 1))
           || test_squeeze_all_params(RandomMat(1, 5, 1, 1))
           || test_squeeze_all_params(RandomMat(1, 1, 7, 1))
           || test_squeeze_all_params(RandomMat(1, 1, 1, 1));
}

static int test_squeeze_1()
{
    return 0
           || test_squeeze_all_params(RandomMat(3, 12, 16))
           || test_squeeze_all_params(RandomMat(3, 1, 16))
           || test_squeeze_all_params(RandomMat(1, 33, 15))
           || test_squeeze_all_params(RandomMat(1, 14, 1))
           || test_squeeze_all_params(RandomMat(12, 13, 1))
           || test_squeeze_all_params(RandomMat(1, 1, 1));
}

static int test_squeeze_2()
{
    return 0
           || test_squeeze_all_params(RandomMat(14, 16))
           || test_squeeze_all_params(RandomMat(1, 14))
           || test_squeeze_all_params(RandomMat(11, 1))
           || test_squeeze_all_params(RandomMat(1, 1));
}

static int test_squeeze_3()
{
    return 0
           || test_squeeze_all_params(RandomMat(120))
           || test_squeeze_all_params(RandomMat(1));
}

#if NCNN_VULKAN
static int test_squeeze_vulkan_zero_copy_case(const ncnn::Mat& a, const std::vector<int>& axes_array, int expected_w, int expected_h, const ncnn::Mat& expected)
{
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_int8_packed = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;

    ncnn::Mat a_pack4;
    ncnn::convert_packing(a, a_pack4, 4, opt);
    if (a_pack4.elempack != 4)
    {
        fprintf(stderr, "test_squeeze_vulkan_zero_copy failed to pack input a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
        return -1;
    }

    ncnn::Mat axes(axes_array.size());
    {
        int* p = axes;
        for (size_t i = 0; i < axes_array.size(); i++)
        {
            p[i] = axes_array[i];
        }
    }

    ncnn::ParamDict pd;
    pd.set(3, axes);

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Squeeze");
    op->vkdev = vkdev;
    op->load_param(pd);
    ncnn::ModelBinFromMatArray mb((const ncnn::Mat*)0);
    op->load_model(mb);
    int ret = op->create_pipeline(opt);

    ncnn::Mat out;
    bool zero_copy = false;
    if (ret == 0)
    {
        ncnn::VkCompute cmd(vkdev);

        ncnn::VkMat bottom_blob;
        cmd.record_clone(a_pack4, bottom_blob, opt);

        ncnn::VkMat top_blob;
        ret = op->forward(bottom_blob, top_blob, cmd, opt);
        if (ret == 0)
        {
            zero_copy = bottom_blob.elempack == 4 && top_blob.data == bottom_blob.data;
            if (!zero_copy || top_blob.dims != 2 || top_blob.w != expected_w || top_blob.h != expected_h || top_blob.elempack != 4)
            {
                ret = -1;
            }
            else
            {
                ncnn::Option opt_download = opt;
                opt_download.use_packing_layout = false;
                cmd.record_download(top_blob, out, opt_download);
                ret = cmd.submit_and_wait();
            }
        }
    }

    op->destroy_pipeline(opt);
    delete op;

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    if (ret != 0)
    {
        fprintf(stderr, "test_squeeze_vulkan_zero_copy failed a.dims=%d a=(%d %d %d %d) zero_copy=%d\n", a.dims, a.w, a.h, a.d, a.c, (int)zero_copy);
        return -1;
    }

    if (CompareMat(expected, out, 0.001f) != 0)
    {
        fprintf(stderr, "test_squeeze_vulkan_zero_copy value mismatch a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
        return -1;
    }

    return 0;
}

static int test_squeeze_vulkan_zero_copy()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // 3D (w=16, h=1, c=4) packed as (w=16, h=1, c=1, elempack=4) squeezed to 2D (w=16, h=1, elempack=4)
    ncnn::Mat a1(16, 1, 4);
    for (size_t i = 0; i < a1.total(); i++)
        a1[i] = (float)i;

    ncnn::Mat expected1(16, 4);
    for (int q = 0; q < 4; q++)
    {
        const float* src = a1.channel(q).row(0);
        float* dst = expected1.row(q);
        for (int x = 0; x < 16; x++)
            dst[x] = src[x];
    }

    if (test_squeeze_vulkan_zero_copy_case(a1, IntArray(1), 16, 1, expected1) != 0)
        return -1;

    // 4D (w=16, h=1, d=1, c=8) packed as (w=16, h=1, d=1, c=2, elempack=4) squeezed to 2D (w=16, h=2, elempack=4)
    ncnn::Mat a2(16, 1, 1, 8);
    for (size_t i = 0; i < a2.total(); i++)
        a2[i] = (float)i;

    ncnn::Mat expected2(16, 8);
    for (int q = 0; q < 8; q++)
    {
        const float* src = a2.channel(q).row(0);
        float* dst = expected2.row(q);
        for (int x = 0; x < 16; x++)
            dst[x] = src[x];
    }

    return test_squeeze_vulkan_zero_copy_case(a2, IntArray(1, 2), 16, 2, expected2);
}
#endif // NCNN_VULKAN

static ncnn::Mat param_int_array(int size, int value)
{
    ncnn::Mat m(size);
    int* p = m;
    for (int i = 0; i < size; i++)
        p[i] = value;

    return m;
}

#if NCNN_VALIDATION
static int test_squeeze_load_param()
{
    ncnn::ParamDict base;
    base.set(3, param_int_array(1, 0));
    if (test_layer_param(ncnn::LayerType::Squeeze, base, 0)
            || test_layer_param(ncnn::LayerType::Squeeze, base, 3, ncnn::Mat(0), 0))
        return -1;

    ncnn::Mat missing_data(0);
    missing_data.w = 1;

    return 0
           || test_layer_param(ncnn::LayerType::Squeeze, base, 3, missing_data, -1)
           || test_layer_param(ncnn::LayerType::Squeeze, base, 3, ncnn::Mat(1, (size_t)1u), -1)
           || test_layer_param(ncnn::LayerType::Squeeze, base, 3, ncnn::Mat(1, 2), -1)
           || test_layer_param(ncnn::LayerType::Squeeze, base, 3, 1.f, -1)
           || test_layer_param(ncnn::LayerType::Squeeze, base, 3, param_int_array(5, 1), -1)
           || test_layer_param(ncnn::LayerType::Squeeze, base, 3, param_int_array(1, INT_MIN), -1);
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_squeeze_0()
           || test_squeeze_1()
           || test_squeeze_2()
           || test_squeeze_3()
#if NCNN_VULKAN
           || test_squeeze_vulkan_zero_copy()
#endif // NCNN_VULKAN
#if NCNN_VALIDATION
           || test_squeeze_load_param()
#endif // NCNN_VALIDATION
           ;
}
