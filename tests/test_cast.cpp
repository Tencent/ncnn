// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_VULKAN
#include "datareader.h"
#include "net.h"
#endif // NCNN_VULKAN

static int test_float32_to_float16(float value, unsigned short expected)
{
    unsigned short actual = ncnn::float32_to_float16(value);
    if (actual != expected)
    {
        fprintf(stderr, "test_float32_to_float16 failed value=%f expected=%04x actual=%04x\n", value, expected, actual);
        return -1;
    }

    return 0;
}

static int test_float16_to_float32(unsigned short value, unsigned int expected)
{
    float actual = ncnn::float16_to_float32(value);
    unsigned int actual_bits;
    memcpy(&actual_bits, &actual, sizeof(float));
    if (actual_bits != expected)
    {
        fprintf(stderr, "test_float16_to_float32 failed value=%04x expected=%08x actual=%08x\n", value, expected, actual_bits);
        return -1;
    }

    return 0;
}

static int test_float16_to_float8(unsigned short value, unsigned char expected)
{
    unsigned char actual = ncnn::float16_to_float8(value);
    if (actual != expected)
    {
        fprintf(stderr, "test_float16_to_float8 failed value=%04x expected=%02x actual=%02x\n", value, expected, actual);
        return -1;
    }

    return 0;
}

static int test_float32_to_bfloat16(float value, unsigned short expected)
{
    unsigned short actual = ncnn::float32_to_bfloat16(value);
    if (actual != expected)
    {
        fprintf(stderr, "test_float32_to_bfloat16 failed value=%f expected=%04x actual=%04x\n", value, expected, actual);
        return -1;
    }

    return 0;
}

static int test_float16_to_bfloat8(unsigned short value, unsigned char expected)
{
    unsigned char actual = ncnn::float16_to_bfloat8(value);
    if (actual != expected)
    {
        fprintf(stderr, "test_float16_to_bfloat8 failed value=%04x expected=%02x actual=%02x\n", value, expected, actual);
        return -1;
    }

    return 0;
}

static int test_float8_to_float16(unsigned char value, unsigned short expected)
{
    unsigned short actual = ncnn::float8_to_float16(value);
    if (actual != expected)
    {
        fprintf(stderr, "test_float8_to_float16 failed value=%02x expected=%04x actual=%04x\n", value, expected, actual);
        return -1;
    }

    return 0;
}

static int test_cast_rounding()
{
    const unsigned int inf_bits = 0x7f800000u;
    const unsigned int nan_bits = 0x7fc00000u;
    float inf;
    float nan;
    memcpy(&inf, &inf_bits, sizeof(float));
    memcpy(&nan, &nan_bits, sizeof(float));

    return 0
           || test_float32_to_float16(0.7f, 0x399a)
           || test_float32_to_float16(-0.7f, 0xb99a)
           || test_float32_to_float16(1.00048828125f, 0x3c01)
           || test_float32_to_float16(1.99951171875f, 0x4000)
           || test_float32_to_float16(65504.f, 0x7bff)
           || test_float32_to_float16(65520.f, 0x7c00)
           || test_float32_to_float16(65536.f, 0x7c00)
           || test_float32_to_float16(-65536.f, 0xfc00)
           || test_float32_to_float16(inf, 0x7c00)
           || test_float32_to_float16(-inf, 0xfc00)
           || test_float32_to_float16(nan, 0x7e00)
           || test_float32_to_float16(0.00006103515625f, 0x0400)
           || test_float32_to_float16(0.000030517578125f, 0x0000)
           || test_float16_to_float32(0x0000, 0x00000000u)
           || test_float16_to_float32(0x8000, 0x80000000u)
           || test_float16_to_float32(0x7c00, 0x7f800000u)
           || test_float16_to_float32(0xfc00, 0xff800000u)
           || test_float16_to_float32(0x7e00, 0x7fc00000u)
           || test_float16_to_float8(0x3c40, 0x39)
           || test_float16_to_float8(0x3fc0, 0x40)
           || test_float16_to_float8(0x5b80, 0x77)
           || test_float16_to_float8(0x5bc0, 0x78)
           || test_float16_to_float8(0x2400, 0x08)
           || test_float16_to_float8(0x2000, 0x00)
           || test_float32_to_bfloat16(0.7f, 0x3f33)
           || test_float32_to_bfloat16(-0.7f, 0xbf33)
           || test_float32_to_bfloat16(1.00390625f, 0x3f81)
           || test_float32_to_bfloat16(1.99609375f, 0x4000)
           || test_float16_to_bfloat8(0x399a, 0x3a)
           || test_float16_to_bfloat8(0xb99a, 0xba)
           || test_float16_to_bfloat8(0x3c80, 0x3d)
           || test_float16_to_bfloat8(0x3f80, 0x40)
           // subnormal decoding and E4M3 zero, overflow and NaN boundaries
           || test_float16_to_float32(0x0001, 0x33800000u)
           || test_float16_to_float32(0x8001, 0xb3800000u)
           || test_float16_to_float32(0x0200, 0x38000000u)
           || test_float16_to_float8(0x0000, 0x00)
           || test_float16_to_float8(0x8001, 0x80)
           || test_float16_to_float8(0x7c00, 0x7f)
           || test_float16_to_float8(0xfe00, 0xff)
           || test_float16_to_float8(0x7bff, 0x7f)
           || test_float8_to_float16(0x00, 0x0000)
           || test_float8_to_float16(0x80, 0x8000)
           || test_float8_to_float16(0x01, 0x0000)
           || test_float8_to_float16(0x81, 0x8000)
           || test_float8_to_float16(0x7f, 0x7e00)
           || test_float8_to_float16(0xff, 0xfe00)
           || test_float8_to_float16(0x38, 0x3c00)
           || test_float8_to_float16(0xb8, 0xbc00);
}

static int cast_cpu_naive(const ncnn::Mat& a, ncnn::Mat& b, int type_from, int type_to)
{
    ncnn::ParamDict pd;
    pd.set(0, type_from);
    pd.set(1, type_to);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;

    ncnn::Layer* op = ncnn::create_layer_naive("Cast");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    op->forward(a, b, opt);

    op->destroy_pipeline(opt);

    delete op;

    return 0;
}

static int test_cast_cpu(const ncnn::Mat& a, int type_from, int type_to)
{
    ncnn::ParamDict pd;
    pd.set(0, type_from);
    pd.set(1, type_to);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Cast");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a_fp16;
    cast_cpu_naive(a, a_fp16, 1, type_from);

    ncnn::Mat b;
    cast_cpu_naive(a_fp16, b, type_from, type_to);

    ncnn::Mat c;
    op->forward(a_fp16, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    if (CompareMat(b, c, 0.001) != 0)
    {
        fprintf(stderr, "test_cast_cpu failed a.dims=%d a=(%d %d %d %d) type_from=%d type_to=%d\n", a.dims, a.w, a.h, a.d, a.c, type_from, type_to);
        return -1;
    }

    return 0;
}

static int test_cast_cpu_packed(const ncnn::Mat& a, int type_from, int type_to, int elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, type_from);
    pd.set(1, type_to);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Cast");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a_fp16;
    cast_cpu_naive(a, a_fp16, 1, type_from);

    ncnn::Mat b;
    cast_cpu_naive(a_fp16, b, type_from, type_to);

    ncnn::Mat ap;
    ncnn::convert_packing(a, ap, elempack, opt);

    ncnn::Mat ap_fp16;
    cast_cpu_naive(ap, ap_fp16, 1, type_from);

    ncnn::Mat c;
    op->forward(ap_fp16, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    if (CompareMat(b, c, 0.001) != 0)
    {
        fprintf(stderr, "test_cast_cpu_packed failed a.dims=%d a=(%d %d %d %d) type_from=%d type_to=%d elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, type_from, type_to, elempack);
        return -1;
    }

    return 0;
}

static int test_cast_cpu_packed_int8(const ncnn::Mat& a, int elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, 3);
    pd.set(1, 1);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Cast");
    op->load_param(pd);
    op->create_pipeline(opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a, ap, elempack, opt);

    ncnn::Mat b;
    cast_cpu_naive(ap, b, 3, 1);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);
    delete op;

    if (CompareMat(b, c, 0.001) != 0)
    {
        fprintf(stderr, "test_cast_cpu_packed_int8 failed a.dims=%d a=(%d %d %d %d) elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, elempack);
        return -1;
    }

    return 0;
}

#if NCNN_VULKAN
static int test_cast_gpu_fp16p(const ncnn::Mat& a, int type_from, int type_to)
{
    if (type_to == 4 || type_from == 4)
        return 0;
    ncnn::ParamDict pd;
    pd.set(0, type_from);
    pd.set(1, type_to);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_int8_inference = false;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;
    opt.use_packing_layout = true;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    if (!vkdev->info.support_fp16_packed())
        return 0;

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Cast");

    op->vkdev = vkdev;

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a_fp16;
    if (type_from == 2)
    {
        ncnn::cast_float32_to_float16(a, a_fp16, opt);
    }
    else
    {
        a_fp16 = a;
    }

    ncnn::Mat b;
    cast_cpu_naive(a_fp16, b, type_from, type_to);

    ncnn::Mat d;

    // pack
    ncnn::Mat a4;
    ncnn::convert_packing(a, a4, 4, opt);

    ncnn::Mat a4_fp16;
    if (type_from == 2)
    {
        ncnn::cast_float32_to_float16(a4, a4_fp16, opt);
    }
    else
    {
        a4_fp16 = a4;
    }

    // forward
    ncnn::VkCompute cmd(vkdev);

    // upload
    ncnn::VkMat a4_gpu;
    cmd.record_clone(a4_fp16, a4_gpu, opt);

    ncnn::VkMat d4_gpu;
    if (op->support_inplace)
    {
        op->forward_inplace(a4_gpu, cmd, opt);

        d4_gpu = a4_gpu;
    }
    else
    {
        op->forward(a4_gpu, d4_gpu, cmd, opt);
    }

    // download
    cmd.record_clone(d4_gpu, d, opt);

    cmd.submit_and_wait();

    op->destroy_pipeline(opt);

    delete op;

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    if (CompareMat(b, d, 0.001) != 0)
    {
        fprintf(stderr, "test_cast_gpu_fp16p failed a.dims=%d a=(%d %d %d %d) type_from=%d type_to=%d\n", a.dims, a.w, a.h, a.d, a.c, type_from, type_to);
        return -1;
    }

    return 0;
}

static int test_cast_gpu_fallback_pair(const ncnn::Mat& a, int type_from, int type_to)
{
    // unsupported vulkan cast pairs must fall back to the cpu implementation
    {
        ncnn::ParamDict pd;
        pd.set(0, type_from);
        pd.set(1, type_to);

        ncnn::Layer* op = ncnn::create_layer_vulkan("Cast");
        if (!op)
            return 0;

        op->vkdev = ncnn::get_gpu_device();
        op->load_param(pd);

        const bool support_vulkan = op->support_vulkan;
        delete op;

        if (support_vulkan)
        {
            fprintf(stderr, "test_cast_gpu_fallback_pair expected cpu fallback type_from=%d type_to=%d\n", type_from, type_to);
            return -1;
        }
    }

    char param[256];
    sprintf(param, "7767517\n2 2\nInput in 0 1 in\nCast cast0 1 1 in out 0=%d 1=%d\n", type_from, type_to);

    ncnn::Option opt_cpu;
    opt_cpu.num_threads = 1;
    opt_cpu.use_packing_layout = false;

    ncnn::Mat expected;
    cast_cpu_naive(a, expected, type_from, type_to);

    ncnn::Net net;
    net.opt.num_threads = 1;
    net.opt.use_vulkan_compute = true;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = false;
    net.opt.use_bf16_storage = false;

    const unsigned char* param_mem = (const unsigned char*)param;
    ncnn::DataReaderFromMemory param_dr(param_mem);

    const unsigned char model[4] = {0, 0, 0, 0};
    const unsigned char* model_mem = model;
    ncnn::DataReaderFromMemory model_dr(model_mem);

    if (net.load_param(param_dr) != 0 || net.load_model(model_dr) != 0)
    {
        fprintf(stderr, "test_cast_gpu_fallback_pair load failed type_from=%d type_to=%d\n", type_from, type_to);
        return -1;
    }

    ncnn::Extractor ex = net.create_extractor();
    ncnn::Mat out;
    int ret = ex.input("in", a);
    if (ret == 0)
        ret = ex.extract("out", out);
    if (ret != 0)
    {
        fprintf(stderr, "test_cast_gpu_fallback_pair extract failed type_from=%d type_to=%d ret=%d\n", type_from, type_to, ret);
        return -1;
    }

    if (out.elemsize != expected.elemsize || out.dims != expected.dims || out.w != expected.w || out.h != expected.h || out.c != expected.c || out.elempack != expected.elempack)
    {
        fprintf(stderr, "test_cast_gpu_fallback_pair shape mismatch type_from=%d type_to=%d\n", type_from, type_to);
        return -1;
    }

    if (type_to == 4)
    {
        // compare bfloat16 output as fp32 values
        ncnn::Mat out_fp32;
        ncnn::cast_bfloat16_to_float32(out, out_fp32, opt_cpu);
        ncnn::Mat expected_fp32;
        ncnn::cast_bfloat16_to_float32(expected, expected_fp32, opt_cpu);

        if (CompareMat(expected_fp32, out_fp32, 0.f) != 0)
        {
            fprintf(stderr, "test_cast_gpu_fallback_pair value mismatch type_from=%d type_to=%d\n", type_from, type_to);
            return -1;
        }
    }
    else
    {
        if (CompareMat(expected, out, 0.f) != 0)
        {
            fprintf(stderr, "test_cast_gpu_fallback_pair value mismatch type_from=%d type_to=%d\n", type_from, type_to);
            return -1;
        }
    }

    return 0;
}

static int test_cast_gpu_fallback()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::Mat a = RandomMat(5, 6, 7);
    ncnn::Mat a8 = RandomS8Mat(5, 6, 7);

    ncnn::Option opt_cpu;
    opt_cpu.num_threads = 1;
    opt_cpu.use_packing_layout = false;

    ncnn::Mat a_bf16;
    ncnn::cast_float32_to_bfloat16(a, a_bf16, opt_cpu);

    return 0
           || test_cast_gpu_fallback_pair(a8, 3, 1)
           || test_cast_gpu_fallback_pair(a, 1, 4)
           || test_cast_gpu_fallback_pair(a_bf16, 4, 1);
}
#endif // NCNN_VULKAN

static int test_cast(const ncnn::Mat& a, int type_from, int type_to)
{
    return 0
           || test_cast_cpu(a, type_from, type_to)
           || test_cast_cpu_packed(a, type_from, type_to, 4)
#if NCNN_VULKAN
           || test_cast_gpu_fp16p(a, type_from, type_to)
#endif // NCNN_VULKAN
           ;
}

static int test_cast_0()
{
    return 0
           || test_cast(RandomMat(5, 6, 7, 16), 1, 2)
           || test_cast(RandomMat(3, 4, 5, 13), 1, 2)
           || test_cast(RandomMat(5, 6, 7, 16), 2, 1)
           || test_cast(RandomMat(3, 4, 5, 13), 2, 1)
           || test_cast(RandomMat(5, 6, 7, 16), 1, 4)
           || test_cast(RandomMat(3, 4, 5, 13), 1, 4)
           || test_cast(RandomMat(5, 6, 7, 16), 4, 1)
           || test_cast(RandomMat(3, 4, 5, 13), 4, 1);
}

static int test_cast_1()
{
    return 0
           || test_cast(RandomMat(5, 7, 16), 1, 2)
           || test_cast(RandomMat(3, 5, 13), 1, 2)
           || test_cast(RandomMat(5, 7, 16), 2, 1)
           || test_cast(RandomMat(3, 5, 13), 2, 1)
           || test_cast(RandomMat(5, 7, 16), 1, 4)
           || test_cast(RandomMat(3, 5, 13), 1, 4)
           || test_cast(RandomMat(5, 7, 16), 4, 1)
           || test_cast(RandomMat(3, 5, 13), 4, 1);
}

static int test_cast_2()
{
    return 0
           || test_cast(RandomMat(6, 16), 1, 2)
           || test_cast(RandomMat(7, 15), 1, 2)
           || test_cast(RandomMat(6, 16), 2, 1)
           || test_cast(RandomMat(7, 15), 2, 1)
           || test_cast(RandomMat(6, 16), 1, 4)
           || test_cast(RandomMat(7, 15), 1, 4)
           || test_cast(RandomMat(6, 16), 4, 1)
           || test_cast(RandomMat(7, 15), 4, 1);
}

static int test_cast_3()
{
    return 0
           || test_cast(RandomMat(128), 1, 2)
           || test_cast(RandomMat(127), 1, 2)
           || test_cast(RandomMat(128), 2, 1)
           || test_cast(RandomMat(127), 2, 1)
           || test_cast(RandomMat(128), 1, 4)
           || test_cast(RandomMat(127), 1, 4)
           || test_cast(RandomMat(128), 4, 1)
           || test_cast(RandomMat(127), 4, 1);
}

#if NCNN_ARM86SVE
static int test_cast_sve()
{
    if (!ncnn::cpu_support_arm_sve())
        return 0;

    const int vlenb = ncnn::cpu_arm_sve_vlenb();
    const int packn_w = vlenb / 4;
    const int packn_h = vlenb / 2;
    const ncnn::Mat a = RandomMat(5, 3, vlenb);
    const ncnn::Mat a8 = RandomS8Mat(5, 3, vlenb);
    const ncnn::Mat tail = RandomMat(vlenb - 1);

    return 0
           || test_cast_cpu(tail, 1, 2)
           || test_cast_cpu(tail, 2, 1)
           || test_cast_cpu_packed(a, 1, 2, packn_w)
           || test_cast_cpu_packed(a, 2, 1, packn_h)
           || test_cast_cpu_packed(a, 1, 4, packn_w)
           || test_cast_cpu_packed(a, 4, 1, packn_h)
           || test_cast_cpu_packed_int8(a8, vlenb);
}
#endif // NCNN_ARM86SVE

int main()
{
    SRAND(7767517);

    return 0
           || test_cast_rounding()
           || test_cast_0()
           || test_cast_1()
           || test_cast_2()
           || test_cast_3()
#if NCNN_VULKAN
           || test_cast_gpu_fallback()
#endif // NCNN_VULKAN
#if NCNN_ARM86SVE
           || test_cast_sve()
#endif // NCNN_ARM86SVE
           ;
}
