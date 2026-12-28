// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

static int test_rmsnorm(const ncnn::Mat& a, int affine_size, float eps, int affine, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, affine_size);
    pd.set(1, eps);
    pd.set(2, affine);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = RandomMat(affine_size);

    int ret = test_layer("RMSNorm", pd, weights, a, 1e-4f, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_rmsnorm failed a.dims=%d a=(%d %d %d %d) affine_size=%d eps=%f affine=%d\n", a.dims, a.w, a.h, a.d, a.c, affine_size, eps, affine);
    }

    return ret;
}

static int test_rmsnorm_0()
{
    return 0
           || test_rmsnorm(RandomMat(6, 4, 2), 6, 0.01f, 0)
           || test_rmsnorm(RandomMat(4, 5, 6), 4, 0.01f, 0)
           || test_rmsnorm(RandomMat(3, 3, 8), 3, 0.002f, 0)
           || test_rmsnorm(RandomMat(5, 6, 12), 5, 0.02f, 0)
           || test_rmsnorm(RandomMat(4, 7, 16), 4, 0.02f, 0)
           || test_rmsnorm(RandomMat(6, 7, 24), 6, 0.001f, 0)
           || test_rmsnorm(RandomMat(5, 8, 32), 5, 0.001f, 0, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_rmsnorm(RandomMat(6, 4, 2), 6, 0.01f, 1)
           || test_rmsnorm(RandomMat(4, 5, 6), 4, 0.01f, 1)
           || test_rmsnorm(RandomMat(3, 3, 8), 3, 0.002f, 1)
           || test_rmsnorm(RandomMat(5, 6, 12), 5, 0.02f, 1)
           || test_rmsnorm(RandomMat(4, 7, 16), 4, 0.02f, 1)
           || test_rmsnorm(RandomMat(6, 7, 24), 6, 0.001f, 1)
           || test_rmsnorm(RandomMat(5, 8, 32), 5, 0.001f, 1)
           || test_rmsnorm(RandomMat(127, 4, 8), 127, 0.001f, 1);
}

static int test_rmsnorm_1()
{
    return 0
           || test_rmsnorm(RandomMat(6, 4, 2), 24, 0.01f, 0)
           || test_rmsnorm(RandomMat(4, 5, 6), 20, 0.01f, 0)
           || test_rmsnorm(RandomMat(3, 3, 8), 9, 0.002f, 0)
           || test_rmsnorm(RandomMat(5, 6, 12), 30, 0.02f, 0)
           || test_rmsnorm(RandomMat(4, 7, 16), 28, 0.02f, 0)
           || test_rmsnorm(RandomMat(6, 7, 24), 42, 0.001f, 0)
           || test_rmsnorm(RandomMat(5, 8, 32), 40, 0.001f, 0)
           || test_rmsnorm(RandomMat(16, 8, 8), 128, 0.001f, 0)
           || test_rmsnorm(RandomMat(6, 4, 2), 24, 0.01f, 1)
           || test_rmsnorm(RandomMat(4, 5, 6), 20, 0.01f, 1)
           || test_rmsnorm(RandomMat(3, 3, 8), 9, 0.002f, 1)
           || test_rmsnorm(RandomMat(5, 6, 12), 30, 0.02f, 1)
           || test_rmsnorm(RandomMat(4, 7, 16), 28, 0.02f, 1)
           || test_rmsnorm(RandomMat(6, 7, 24), 42, 0.001f, 1)
           || test_rmsnorm(RandomMat(5, 8, 32), 40, 0.001f, 1);
}

static int test_rmsnorm_2()
{
    return 0
           || test_rmsnorm(RandomMat(4, 2), 4, 0.01f, 0)
           || test_rmsnorm(RandomMat(5, 6), 5, 0.01f, 0)
           || test_rmsnorm(RandomMat(3, 8), 3, 0.002f, 0)
           || test_rmsnorm(RandomMat(6, 12), 6, 0.02f, 0)
           || test_rmsnorm(RandomMat(4, 16), 4, 0.02f, 0)
           || test_rmsnorm(RandomMat(7, 24), 7, 0.001f, 0)
           || test_rmsnorm(RandomMat(8, 32), 8, 0.001f, 0)
           || test_rmsnorm(RandomMat(80, 4), 80, 0.001f, 0)
           || test_rmsnorm(RandomMat(4, 2), 4, 0.01f, 1)
           || test_rmsnorm(RandomMat(5, 6), 5, 0.01f, 1)
           || test_rmsnorm(RandomMat(5, 16), 5, 0.001f, 1)
           || test_rmsnorm(RandomMat(3, 8), 3, 0.002f, 1)
           || test_rmsnorm(RandomMat(6, 12), 6, 0.02f, 1)
           || test_rmsnorm(RandomMat(4, 16), 4, 0.02f, 1)
           || test_rmsnorm(RandomMat(7, 24), 7, 0.001f, 1)
           || test_rmsnorm(RandomMat(8, 32), 8, 0.001f, 1)
           || test_rmsnorm(RandomMat(79, 16), 79, 0.001f, 1)
           || test_rmsnorm(RandomMat(31, 32), 31, 0.001f, 0)
           || test_rmsnorm(RandomMat(31, 32), 31, 0.001f, 1)
           || test_rmsnorm(RandomMat(33, 32), 33, 0.001f, 1);
}

static int test_rmsnorm_3()
{
    return 0
           || test_rmsnorm(RandomMat(2), 2, 0.01f, 0)
           || test_rmsnorm(RandomMat(6), 6, 0.01f, 0)
           || test_rmsnorm(RandomMat(8), 8, 0.002f, 0)
           || test_rmsnorm(RandomMat(12), 12, 0.02f, 0)
           || test_rmsnorm(RandomMat(16), 16, 0.02f, 0)
           || test_rmsnorm(RandomMat(24), 24, 0.001f, 0)
           || test_rmsnorm(RandomMat(32), 32, 0.001f, 0)
           || test_rmsnorm(RandomMat(63), 63, 0.001f, 0)
           || test_rmsnorm(RandomMat(65), 65, 0.001f, 0)
           || test_rmsnorm(RandomMat(2), 2, 0.01f, 1)
           || test_rmsnorm(RandomMat(6), 6, 0.01f, 1)
           || test_rmsnorm(RandomMat(8), 8, 0.002f, 1)
           || test_rmsnorm(RandomMat(12), 12, 0.02f, 1)
           || test_rmsnorm(RandomMat(16), 16, 0.02f, 1)
           || test_rmsnorm(RandomMat(24), 24, 0.001f, 1)
           || test_rmsnorm(RandomMat(32), 32, 0.001f, 1)
           || test_rmsnorm(RandomMat(64), 64, 0.001f, 1)
           || test_rmsnorm(RandomMat(127), 127, 0.001f, 0)
           || test_rmsnorm(RandomMat(129), 129, 0.001f, 1);
}

static int test_rmsnorm_4()
{
    return 0
           || test_rmsnorm(RandomMat(5, 3, 2, 8), 5, 0.01f, 0)
           || test_rmsnorm(RandomMat(4, 3, 2, 5), 4, 0.01f, 1)
           || test_rmsnorm(RandomMat(5, 3, 2, 8), 15, 0.002f, 0)
           || test_rmsnorm(RandomMat(4, 3, 2, 5), 12, 0.002f, 1)
           || test_rmsnorm(RandomMat(5, 3, 2, 8), 30, 0.001f, 0)
           || test_rmsnorm(RandomMat(4, 3, 2, 5), 24, 0.001f, 1)
           || test_rmsnorm(RandomMat(43, 3, 2, 8), 129, 0.001f, 1);
}

static int test_rmsnorm_5()
{
    return 0
           || test_rmsnorm(RandomMat(4095), 4095, 0.001f, 0)
           || test_rmsnorm(RandomMat(4096), 4096, 0.001f, 0)
           || test_rmsnorm(RandomMat(4097), 4097, 0.001f, 1)
           || test_rmsnorm(RandomMat(16384), 16384, 0.001f, 1)
           || test_rmsnorm(RandomMat(1, 5, 3), 1, 0.001f, 1)
           || test_rmsnorm(RandomMat(3, 5, 3), 3, 0.001f, 1)
           || test_rmsnorm(RandomMat(4095, 3), 4095, 0.001f, 1)
           || test_rmsnorm(RandomMat(4096, 4), 4096, 0.001f, 0)
           || test_rmsnorm(RandomMat(4097, 4), 4097, 0.001f, 1)
           || test_rmsnorm(RandomMat(4096, 2, 1), 4096, 0.001f, 0)
           || test_rmsnorm(RandomMat(4097, 2, 4), 4097, 0.001f, 1)
           || test_rmsnorm(RandomMat(513, 3, 2, 4), 1539, 0.001f, 1)
           || test_rmsnorm(RandomMat(64, 65536, 1), 64, 0.001f, 1)
           || test_rmsnorm(RandomMat(64, 65537, 1), 64, 0.001f, 1)
           || test_rmsnorm(RandomMat(16, 65537, 4), 16, 0.001f, 1)
           || test_rmsnorm(RandomMat(8192), 8192, 0.001f, 1)
           || test_rmsnorm(RandomMat(2048, 3, 4), 2048, 0.001f, 1)
           || test_rmsnorm(RandomMat(4096, 3, 4), 4096, 0.001f, 1)
           || test_rmsnorm(RandomMat(8192, 3, 4), 8192, 0.001f, 1)
           // more than 64 tiles (64 * 1024 = 65536) uses the 3-stage merge + apply reduce path
           || test_rmsnorm(RandomMat(70000), 70000, 0.001f, 1)
           || test_rmsnorm(RandomMat(70000, 2, 4), 70000, 0.001f, 1);
}

#if NCNN_VULKAN
static int test_rmsnorm_gpu_opt(const ncnn::Mat& a, int affine_size, float eps, int affine, const ncnn::Option& opt)
{
    ncnn::ParamDict pd;
    pd.set(0, affine_size);
    pd.set(1, eps);
    pd.set(2, affine);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = RandomMat(affine_size);

    int ret = test_layer_opt("RMSNorm", pd, weights, opt, a, 1e-4f, TEST_LAYER_DISABLE_CPU_TESTING);
    if (ret != 0)
        fprintf(stderr, "test_rmsnorm_gpu_opt failed a=(%d %d %d %d) affine_size=%d affine=%d\n", a.w, a.h, a.d, a.c, affine_size, affine);
    return ret;
}

static int test_rmsnorm_gpu_cached_rows()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    if (!info.support_fp16_packed() || !info.support_subgroup_ops())
        return 0;

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_subgroup_ops = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    const int subgroup_size = (int)info.subgroup_size();
    for (int i = 0; i < 2; i++)
    {
        // odd rows share storage words; exercise both sides of the cache tile
        const int width = 4 * subgroup_size + (i == 0 ? -1 : 1);
        if (test_rmsnorm_gpu_opt(RandomMat(width, 3, 3), width, 0.001f, 0, opt) != 0)
            return -1;
    }

    return 0;
}

static int test_rmsnorm_gpu_dynamic_rows()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_subgroup_ops = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    const int widths[] = {65, 32768, 32769};
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
    {
        if (test_rmsnorm_gpu_opt(RandomMat(widths[i], 16), 7, 0.001f, 0, opt) != 0)
            return -1;
    }
    return 0;
}

static int test_rmsnorm_gpu_fp16a(const ncnn::Mat& a, bool use_subgroup_ops)
{
    ncnn::ParamDict pd;
    pd.set(0, a.w);
    pd.set(1, 0.001f);
    pd.set(2, 0);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_subgroup_ops = use_subgroup_ops;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev->info.support_subgroup_ops()) opt.use_subgroup_ops = false;

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    ncnn::Layer* op = ncnn::create_layer_vulkan("RMSNorm");
    op->vkdev = vkdev;
    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.empty() ? 0 : &weights[0]);
    op->load_model(mb);
    op->create_pipeline(opt);

    ncnn::Mat expected;
    test_layer_naive(ncnn::layer_to_index("RMSNorm"), pd, weights, a, expected, 0);

    ncnn::Mat out;
    int ret;
    {
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat a_gpu;
        cmd.record_upload(a, a_gpu, opt);
        ret = op->forward_inplace(a_gpu, cmd, opt);
        if (ret == 0)
        {
            cmd.record_download(a_gpu, out, opt);
            ret = cmd.submit_and_wait();
        }
    }

    op->destroy_pipeline(opt);
    delete op;

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    if (ret != 0 || CompareMat(expected, out, 0.001f) != 0)
    {
        fprintf(stderr, "test_rmsnorm_gpu_fp16a failed a.dims=%d a=(%d %d %d %d) subgroup=%d ret=%d\n", a.dims, a.w, a.h, a.d, a.c, use_subgroup_ops, ret);
        return -1;
    }

    return 0;
}

static int test_rmsnorm_gpu_fp16a()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    if (!info.support_fp16_storage() || !info.support_fp16_arithmetic())
        return 0;

    ncnn::Mat a(4096);
    a.fill(8.f);
    ncnn::Mat b(4096, 1, 4);
    b.fill(8.f);

    return test_rmsnorm_gpu_fp16a(a, false)
           || test_rmsnorm_gpu_fp16a(a, true)
           || test_rmsnorm_gpu_fp16a(b, false)
           || test_rmsnorm_gpu_fp16a(b, true);
}

static int test_rmsnorm_gpu_tiles()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    const int wave = (int)info.min_subgroup_size();
    if (wave < 4)
        return 0;

    const int threads = info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, (int)info.subgroup_size()));
    const int tile_size = threads * 8;
    const int rows = 3;
    const int packed_width = (wave - 1) * tile_size + 1;
    const int vector_tiles = std::max(2, (wave + rows - 1) / rows);
    const int aligned_width = vector_tiles * tile_size * 4;
    const int short_width = std::max(1, std::min(7, (int)info.subgroup_size() / 4));

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_subgroup_ops = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    for (int affine = 0; affine < 2; affine++)
    {
        if (test_rmsnorm_gpu_opt(RandomMat(short_width, rows, 36), short_width, 0.001f, affine, opt) != 0
                || test_rmsnorm_gpu_opt(RandomMat(aligned_width, rows), aligned_width, 0.001f, affine, opt) != 0
                || test_rmsnorm_gpu_opt(RandomMat(aligned_width + 1, rows), aligned_width + 1, 0.001f, affine, opt) != 0)
            return -1;
    }

    if (info.support_fp16_packed())
    {
        opt.use_fp16_packed = true;
        if (test_rmsnorm_gpu_opt(RandomMat(packed_width, rows), packed_width, 0.001f, 1, opt) != 0)
            return -1;
    }

    return 0;
}

static int test_rmsnorm_gpu_pack4()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    const int subgroup_size = (int)info.subgroup_size();
    const int wave = (int)info.min_subgroup_size();
    if (wave < 4)
        return 0;

    const int threads = info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, subgroup_size));
    const int tile_size = threads * 8;
    // dims3 with c % 4 == 0 packs to elempack=4; widths cover cache_k buckets and the 2-dispatch reduce tiles
    const int reduce_width = wave * tile_size;
    const int widths[] = {2048, 4096, reduce_width, reduce_width + 1};

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_subgroup_ops = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    for (int affine = 0; affine < 2; affine++)
    {
        for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
        {
            if (test_rmsnorm_gpu_opt(RandomMat(widths[i], 3, 4), widths[i], 0.001f, affine, opt) != 0)
                return -1;
        }
    }

    if (info.support_fp16_packed())
    {
        ncnn::Option opt_fp16 = opt;
        opt_fp16.use_fp16_packed = true;
        opt_fp16.use_subgroup_ops = info.support_subgroup_ops() != 0;
        for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
        {
            if (test_rmsnorm_gpu_opt(RandomMat(widths[i], 3, 4), widths[i], 0.001f, 1, opt_fp16) != 0)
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
           || test_rmsnorm_0()
           || test_rmsnorm_1()
           || test_rmsnorm_2()
           || test_rmsnorm_3()
           || test_rmsnorm_4()
           || test_rmsnorm_5()
#if NCNN_VULKAN
           || test_rmsnorm_gpu_cached_rows()
           || test_rmsnorm_gpu_dynamic_rows()
           || test_rmsnorm_gpu_fp16a()
           || test_rmsnorm_gpu_tiles()
           || test_rmsnorm_gpu_pack4()
#endif // NCNN_VULKAN
           ;
}
