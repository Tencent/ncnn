// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

#if NCNN_VULKAN
#include "datareader.h"
#include "net.h"
#endif // NCNN_VULKAN

static int packing_cpu_naive(const ncnn::Mat& a, ncnn::Mat& b, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;

    ncnn::Layer* op = ncnn::create_layer_naive("Packing");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    op->forward(a, b, opt);

    op->destroy_pipeline(opt);

    delete op;

    return 0;
}

static int test_packing_cpu_fp32(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Packing");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    if (CompareMat(b, c, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_cpu_fp32 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_cpu_fp16(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Packing");

    if (!op->support_fp16_storage)
    {
        delete op;
        return 0;
    }

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a16;
    ncnn::cast_float32_to_float16(a, a16, opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a16, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    ncnn::Mat c32;
    ncnn::cast_float16_to_float32(c, c32, opt);

    if (CompareMat(b, c32, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_cpu_fp16 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_cpu_int8(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Packing");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a8;
    if (a.dims == 1) a8 = RandomS8Mat(a.w);
    if (a.dims == 2) a8 = RandomS8Mat(a.w, a.h);
    if (a.dims == 3) a8 = RandomS8Mat(a.w, a.h, a.c);
    if (a.dims == 4) a8 = RandomS8Mat(a.w, a.h, a.d, a.c);

    ncnn::Mat ap;
    ncnn::convert_packing(a8, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    ncnn::Mat b32;
    ncnn::cast_int8_to_float32(b, b32, opt);

    ncnn::Mat c32;
    ncnn::cast_int8_to_float32(c, c32, opt);

    if (CompareMat(b32, c32, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_cpu_int8 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_cpu(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    return 0
           || test_packing_cpu_fp32(a, in_elempack, out_elempack)
           || test_packing_cpu_fp16(a, in_elempack, out_elempack)
           || test_packing_cpu_int8(a, in_elempack, out_elempack);
}

#if NCNN_VULKAN
static int test_packing_gpu(const ncnn::Mat& a, int in_elempack, int out_elempack, int cast_type)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(2, cast_type); // cast_type_from
    pd.set(3, cast_type); // cast_type_to

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_int8_inference = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = cast_type == 5; // bfloat16
    opt.use_bf16_storage = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;
    opt.use_packing_layout = true;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Packing");

    op->vkdev = vkdev;

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a_cast = a;
    if (cast_type == 5)
        ncnn::cast_float32_to_bfloat16(a, a_cast, opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a_cast, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat d;

    // forward
    ncnn::VkCompute cmd(vkdev);

    // upload
    ncnn::VkMat a_gpu;
    cmd.record_clone(ap, a_gpu, opt);

    ncnn::VkMat d_gpu;
    op->forward(a_gpu, d_gpu, cmd, opt);

    // download
    cmd.record_clone(d_gpu, d, opt);

    cmd.submit_and_wait();

    op->destroy_pipeline(opt);

    delete op;

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    if (cast_type == 5)
    {
        ncnn::Mat b32;
        ncnn::Mat d32;
        ncnn::cast_bfloat16_to_float32(b, b32, opt);
        ncnn::cast_bfloat16_to_float32(d, d32, opt);
        b = b32;
        d = d32;
    }

    if (CompareMat(b, d, cast_type == 5 ? 0.f : 0.001f) != 0)
    {
        fprintf(stderr, "test_packing_gpu failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d cast_type=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack, cast_type);
        return -1;
    }

    return 0;
}

static int test_packing_gpu_int8(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(2, 4); // cast_type_from
    pd.set(3, 4); // cast_type_to

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_int8_inference = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;
    opt.use_packing_layout = true;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    if (!vkdev->info.support_int8_packed()) opt.use_int8_packed = false;
    if (!vkdev->info.support_int8_storage()) opt.use_int8_storage = false;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Packing");

    op->vkdev = vkdev;

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a8;
    if (a.dims == 1) a8 = RandomS8Mat(a.w);
    if (a.dims == 2) a8 = RandomS8Mat(a.w, a.h);
    if (a.dims == 3) a8 = RandomS8Mat(a.w, a.h, a.c);
    if (a.dims == 4) a8 = RandomS8Mat(a.w, a.h, a.d, a.c);

    ncnn::Mat ap;
    ncnn::convert_packing(a8, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;

    // forward
    ncnn::VkCompute cmd(vkdev);

    // upload
    ncnn::VkMat a_gpu;
    cmd.record_clone(ap, a_gpu, opt);

    ncnn::VkMat c_gpu;
    op->forward(a_gpu, c_gpu, cmd, opt);

    // download
    cmd.record_clone(c_gpu, c, opt);

    cmd.submit_and_wait();

    op->destroy_pipeline(opt);

    delete op;

    ncnn::Mat b32;
    ncnn::cast_int8_to_float32(b, b32, opt);

    ncnn::Mat c32;
    ncnn::cast_int8_to_float32(c, c32, opt);

    if (CompareMat(b32, c32, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_gpu_int8 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_gpu(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    return 0
           || test_packing_gpu(a, in_elempack, out_elempack, 1)
           || test_packing_gpu(a, in_elempack, out_elempack, 5)
           || test_packing_gpu_int8(a, in_elempack, out_elempack);
}
#endif

static int test_packing_cpu(const ncnn::Mat& a)
{
    return 0
           || test_packing_cpu(a, 1, 1)
           || test_packing_cpu(a, 4, 4)
           || test_packing_cpu(a, 4, 8)
           || test_packing_cpu(a, 1, 4)
           || test_packing_cpu(a, 4, 1)
           || test_packing_cpu(a, 1, 8)
           || test_packing_cpu(a, 8, 1)
           || test_packing_cpu(a, 4, 8)
           || test_packing_cpu(a, 8, 4)
           || test_packing_cpu(a, 1, 16)
           || test_packing_cpu(a, 16, 1)
           || test_packing_cpu(a, 4, 16)
           || test_packing_cpu(a, 16, 4)
           || test_packing_cpu(a, 8, 16)
           || test_packing_cpu(a, 16, 8);
}

#if NCNN_VULKAN
static int test_packing_gpu(const ncnn::Mat& a)
{
    return 0
           || test_packing_gpu(a, 1, 1)
           || test_packing_gpu(a, 4, 4)
           || test_packing_gpu(a, 1, 4)
           || test_packing_gpu(a, 4, 1);
}

static int test_packing_gpu_fallback()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // unsupported output packing must fall back to the cpu implementation
    {
        ncnn::ParamDict pd;
        pd.set(0, 8);

        ncnn::Layer* op = ncnn::create_layer_vulkan("Packing");
        if (!op)
            return 0;

        op->vkdev = ncnn::get_gpu_device();
        op->load_param(pd);

        const bool support_vulkan = op->support_vulkan;
        delete op;

        if (support_vulkan)
        {
            fprintf(stderr, "test_packing_gpu_fallback expected cpu fallback out_elempack=8\n");
            return -1;
        }
    }

    ncnn::Mat a = RandomMat(7, 5, 8);

    ncnn::Mat expected;
    packing_cpu_naive(a, expected, 8);

    const char param[] = "7767517\n2 2\nInput in 0 1 in\nPacking packing0 1 1 in out 0=8\n";

    for (int use_packing_layout = 0; use_packing_layout < 2; use_packing_layout++)
    {
        ncnn::Mat expected_compare = expected;
        if (use_packing_layout)
        {
            ncnn::Option opt_cpu;
            opt_cpu.num_threads = 1;
            opt_cpu.use_packing_layout = false;

            ncnn::Mat expected_unpacked;
            ncnn::convert_packing(expected, expected_unpacked, 1, opt_cpu);
            expected_compare = expected_unpacked;
        }

        ncnn::Net net;
        net.opt.num_threads = 1;
        net.opt.use_vulkan_compute = true;
        net.opt.use_packing_layout = use_packing_layout != 0;
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_bf16_packed = false;
        net.opt.use_bf16_storage = false;

        if (net.load_param_mem(param) != 0)
        {
            fprintf(stderr, "test_packing_gpu_fallback load_param failed use_packing_layout=%d\n", use_packing_layout);
            return -1;
        }

        const unsigned char model[4] = {0, 0, 0, 0};
        const unsigned char* model_mem = model;
        ncnn::DataReaderFromMemory model_dr(model_mem);
        if (net.load_model(model_dr) != 0)
        {
            fprintf(stderr, "test_packing_gpu_fallback load_model failed use_packing_layout=%d\n", use_packing_layout);
            return -1;
        }

        if (net.layers().size() != 2 || net.layers()[1]->support_vulkan)
        {
            fprintf(stderr, "test_packing_gpu_fallback expected cpu packing layer use_packing_layout=%d\n", use_packing_layout);
            return -1;
        }

        ncnn::Extractor ex = net.create_extractor();
        ncnn::Mat out;
        int ret = ex.input("in", a);
        if (ret == 0)
            ret = ex.extract("out", out);
        if (ret != 0)
        {
            fprintf(stderr, "test_packing_gpu_fallback extract failed use_packing_layout=%d ret=%d\n", use_packing_layout, ret);
            return -1;
        }

        if (out.dims != expected_compare.dims || out.w != expected_compare.w || out.h != expected_compare.h || out.d != expected_compare.d || out.c != expected_compare.c || out.elempack != expected_compare.elempack)
        {
            fprintf(stderr, "test_packing_gpu_fallback shape mismatch use_packing_layout=%d\n", use_packing_layout);
            return -1;
        }

        if (CompareMat(expected_compare, out, 0.001f) != 0)
        {
            fprintf(stderr, "test_packing_gpu_fallback value mismatch use_packing_layout=%d\n", use_packing_layout);
            return -1;
        }
    }

    return 0;
}
#endif // NCNN_VULKAN

static int test_packing_0()
{
    ncnn::Mat a = RandomMat(9, 7, 10, 16);
    ncnn::Mat b = RandomMat(9, 7, 10, 3);

    return 0
           || test_packing_cpu(a)
           || test_packing_cpu(b)
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_1()
{
    ncnn::Mat a = RandomMat(9, 10, 16);
    ncnn::Mat b = RandomMat(9, 10, 3);

    return 0
           || test_packing_cpu(a)
           || test_packing_cpu(b)
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_2()
{
    ncnn::Mat a = RandomMat(19, 16);

    return 0
           || test_packing_cpu(a)
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_3()
{
    ncnn::Mat a = RandomMat(80);

    return 0
           || test_packing_cpu(a)
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

#if NCNN_ARM86SVE
static int test_packing_sve(const ncnn::Mat& a, int vlenb)
{
    const int packn_w = vlenb / 4;
    const int packn_h = vlenb / 2;

    return 0
           || test_packing_cpu_fp32(a, 1, packn_w)
           || test_packing_cpu_fp32(a, packn_w, 1)
           || test_packing_cpu_fp16(a, 1, packn_h)
           || test_packing_cpu_fp16(a, packn_h, 1)
           || test_packing_cpu_int8(a, 1, vlenb)
           || test_packing_cpu_int8(a, vlenb, 1);
}

static int test_packing_sve()
{
    if (!ncnn::cpu_support_arm_sve())
        return 0;

    const int vlenb = ncnn::cpu_arm_sve_vlenb();

    return 0
           || test_packing_sve(RandomMat(7, 3, 2, vlenb), vlenb)
           || test_packing_sve(RandomMat(7, 3, vlenb), vlenb)
           || test_packing_sve(RandomMat(7, vlenb), vlenb)
           || test_packing_sve(RandomMat(vlenb * 3), vlenb);
}
#endif // NCNN_ARM86SVE

static int test_packing_int8()
{
    return 0
           || test_packing_cpu_int8(ncnn::Mat(17, 64), 1, 32)
           || test_packing_cpu_int8(ncnn::Mat(17, 64), 32, 1)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 64), 1, 32)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 64), 32, 1)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 64), 1, 32)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 64), 32, 1)
           || test_packing_cpu_int8(ncnn::Mat(17, 128), 1, 64)
           || test_packing_cpu_int8(ncnn::Mat(17, 128), 64, 1)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 128), 1, 64)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 128), 64, 1)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 128), 1, 64)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 128), 64, 1);
}

#if NCNN_VALIDATION
static int test_packing_load_param()
{
    ncnn::ParamDict base;
    if (test_layer_param(ncnn::LayerType::Packing, base, 0) != 0)
        return -1;

    for (int i = 1; i <= 16; i++)
    {
        if (test_layer_param(ncnn::LayerType::Packing, base, 0, i, 0) != 0)
            return -1;
    }

    const int invalid[] = {0, -1, INT_MIN};
    for (int i = 0; i < 3; i++)
    {
        if (test_layer_param(ncnn::LayerType::Packing, base, 0, invalid[i], -1) != 0)
            return -1;
    }

    return 0;
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_packing_0()
           || test_packing_1()
           || test_packing_2()
           || test_packing_3()
#if NCNN_VULKAN
           || test_packing_gpu_fallback()
#endif // NCNN_VULKAN
#if NCNN_ARM86SVE
           || test_packing_sve()
#endif // NCNN_ARM86SVE
           || test_packing_int8()
#if NCNN_VALIDATION
           || test_packing_load_param()
#endif // NCNN_VALIDATION
           ;
}
