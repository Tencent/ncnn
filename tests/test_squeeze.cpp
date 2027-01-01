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

#if NCNN_INT8
static void fill_int8_pattern(ncnn::Mat& m)
{
    const int dims = m.dims;
    const int c = dims >= 3 ? m.c : 1;
    const int d = dims == 4 ? m.d : 1;
    const int h = dims >= 2 ? m.h : 1;
    const int w = m.w;

    memset(m.data, 0x5A, m.cstep * m.c * m.elemsize);

    int idx = 0;
    for (int q = 0; q < c; q++)
        for (int z = 0; z < d; z++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    const size_t offset = (size_t)q * m.cstep + (size_t)(z * h + y) * w + x;
                    ((signed char*)m.data)[offset] = (signed char)(((idx * 7) % 127) - 63);
                    idx++;
                }
}

static int compare_int8_exact(const ncnn::Mat& a, const ncnn::Mat& b)
{
    if (a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d || a.c != b.c)
        return -1;

    const int dims = a.dims;
    const int c = dims >= 3 ? a.c : 1;
    const int d = dims == 4 ? a.d : 1;
    const int h = dims >= 2 ? a.h : 1;
    const int w = a.w;

    int mismatch = 0;
    for (int q = 0; q < c; q++)
        for (int z = 0; z < d; z++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    const size_t offset_a = (size_t)q * a.cstep + (size_t)(z * h + y) * w + x;
                    const size_t offset_b = (size_t)q * b.cstep + (size_t)(z * h + y) * w + x;
                    if (((const signed char*)a.data)[offset_a] != ((const signed char*)b.data)[offset_b])
                        mismatch++;
                }

    return mismatch;
}

static int test_squeeze_int8_fallback_case(const ncnn::Mat& a, int squeeze_w, int squeeze_h, int squeeze_d, int squeeze_c, const std::vector<int>& axes_array, int in_pack, int fp16s, int fp16a, int int8s)
{
    ncnn::ParamDict pd;
    pd.set(0, squeeze_w);
    pd.set(1, squeeze_h);
    pd.set(11, squeeze_d);
    pd.set(2, squeeze_c);
    if (!axes_array.empty())
    {
        ncnn::Mat axes((int)axes_array.size());
        int* p = axes;
        for (size_t i = 0; i < axes_array.size(); i++)
            p[i] = axes_array[i];
        pd.set(3, axes);
    }

    ncnn::Mat out_ref;
    {
        ncnn::Layer* cpu_layer = ncnn::create_layer_cpu("Squeeze");
        cpu_layer->load_param(pd);
        ncnn::Option opt_cpu;
        opt_cpu.num_threads = 1;
        opt_cpu.use_packing_layout = false;
        int ret_cpu = cpu_layer->forward(a, out_ref, opt_cpu);
        delete cpu_layer;
        if (ret_cpu != 0 || out_ref.empty())
        {
            fprintf(stderr, "test_squeeze_int8_fallback cpu reference failed ret=%d\n", ret_cpu);
            return -1;
        }
    }

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = true;
    opt.use_fp16_storage = fp16s != 0;
    opt.use_fp16_packed = fp16s != 0;
    opt.use_fp16_arithmetic = fp16a != 0;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_int8_packed = true;
    opt.use_int8_storage = int8s != 0 && vkdev->info.support_int8_storage();
    opt.use_int8_arithmetic = false;
    opt.pipeline_cache = 0;

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    ncnn::Mat out_cpu;
    int ret = 0;
    bool fallback_used = false;

    {
        ncnn::Layer* layer = ncnn::create_layer_vulkan("Squeeze");
        layer->load_param(pd);
        layer->vkdev = vkdev;
        ret = layer->create_pipeline(opt);

        if (ret == 0)
        {
            ncnn::VkCompute cmd(vkdev);

            ncnn::VkMat vk_in_up;
            cmd.record_upload(a, vk_in_up, opt);
            if (vk_in_up.empty())
                cmd.record_clone(a, vk_in_up, opt);

            ncnn::VkMat vk_in;
            if (vk_in_up.empty())
                ret = -1;
            else if (vk_in_up.elempack == in_pack)
                vk_in = vk_in_up;
            else
                vkdev->convert_packing(vk_in_up, vk_in, in_pack, cmd, opt);

            if (ret == 0 && (vk_in.empty() || vk_in.elempack != in_pack || vk_in.elemsize != (size_t)in_pack))
                ret = -1;

            ncnn::VkMat vk_out;
            if (ret == 0)
                ret = layer->forward(vk_in, vk_out, cmd, opt);

            if (ret == 0)
            {
                fallback_used = vk_out.data != 0 && vk_out.data != vk_in.data;
                if (!fallback_used)
                    ret = -1;
                else
                {
                    ncnn::Option opt_download = opt;
                    opt_download.use_packing_layout = false;
                    cmd.record_download(vk_out, out_cpu, opt_download);
                    ret = cmd.submit_and_wait();
                }
            }
        }

        layer->destroy_pipeline(opt);
        delete layer;
    }

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    const int mismatch = ret == 0 ? compare_int8_exact(out_ref, out_cpu) : -2;
    if (ret != 0 || mismatch != 0)
    {
        fprintf(stderr, "test_squeeze_int8_fallback failed a.dims=%d a=(%d %d %d %d) sw=%d sh=%d sd=%d sc=%d axes_n=%d in_pack=%d fp16s=%d fp16a=%d int8s=%d ret=%d fallback=%d mismatch=%d out_cpu.elemsize=%u\n",
                a.dims, a.w, a.h, a.d, a.c, squeeze_w, squeeze_h, squeeze_d, squeeze_c, (int)axes_array.size(), in_pack, fp16s, fp16a, (int)opt.use_int8_storage, ret, (int)fallback_used, mismatch, (unsigned)out_cpu.elemsize);
        return -1;
    }

    return 0;
}

static int test_squeeze_int8_fallback()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    static const int fp16_configs[4][3] = {
        {0, 0, 1},
        {1, 0, 1},
        {1, 1, 1},
        {0, 0, 0},
    };

    for (int ci = 0; ci < 4; ci++)
    {
        const int fp16s = fp16_configs[ci][0];
        const int fp16a = fp16_configs[ci][1];
        const int int8s = fp16_configs[ci][2];

        ncnn::Mat a1(1, 4, 3, (size_t)1u, 1);
        fill_int8_pattern(a1);
        if (test_squeeze_int8_fallback_case(a1, 1, 0, 0, 0, std::vector<int>(), 1, fp16s, fp16a, int8s) != 0)
            return -1;

        ncnn::Mat a2(6, 1, 4, (size_t)1u, 1);
        fill_int8_pattern(a2);
        if (test_squeeze_int8_fallback_case(a2, 0, 0, 0, 0, IntArray(1), 1, fp16s, fp16a, int8s) != 0)
            return -1;

        // pack4 inputs that miss the zero-copy lane proof and take the int8 gather fallback
        ncnn::Mat a3(1, 1, 8, (size_t)1u, 1);
        fill_int8_pattern(a3);
        if (test_squeeze_int8_fallback_case(a3, 1, 0, 0, 0, std::vector<int>(), 4, fp16s, fp16a, int8s) != 0)
            return -1;

        ncnn::Mat a4(7, 1, 8, (size_t)1u, 1);
        fill_int8_pattern(a4);
        if (test_squeeze_int8_fallback_case(a4, 0, 0, 0, 0, IntArray(1), 4, fp16s, fp16a, int8s) != 0)
            return -1;

        ncnn::Mat a5(1, 4, 1, 6, (size_t)1u, 1);
        fill_int8_pattern(a5);
        if (test_squeeze_int8_fallback_case(a5, 1, 0, 1, 0, std::vector<int>(), 1, fp16s, fp16a, int8s) != 0)
            return -1;
    }

    return 0;
}
#endif // NCNN_INT8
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
#if NCNN_INT8
           || test_squeeze_int8_fallback()
#endif // NCNN_INT8
#endif // NCNN_VULKAN
#if NCNN_VALIDATION
           || test_squeeze_load_param()
#endif // NCNN_VALIDATION
           ;
}
