// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif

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
           || test_rmsnorm(RandomMat(16, 65537, 4), 16, 0.001f, 1);
}

#if NCNN_VULKAN
static int test_rmsnorm_gpu_cached_rows()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    if (!info.support_fp16_packed() || !info.support_subgroup_ops())
        return 0;

    ncnn::Option opt;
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
        const ncnn::Mat a = RandomMat(width, 3, 3);
        ncnn::ParamDict pd;
        pd.set(0, width);
        pd.set(1, 0.001f);
        pd.set(2, 0);

        const std::vector<ncnn::Mat> weights;
        ncnn::Mat expected;
        ncnn::Mat actual;
        const int layer_type = ncnn::layer_to_index("RMSNorm");
        ncnn::Mat packed;
        ncnn::Mat quantized;
        ncnn::cast_float32_to_float16(a, packed, opt);
        ncnn::cast_float16_to_float32(packed, quantized, opt);
        // feed the same representable fp16 values through both upload paths
        const int reference_ret = test_layer_naive(layer_type, pd, weights, quantized, expected, 0);
        const int ret = test_layer_gpu(layer_type, pd, weights, opt, quantized, actual, a.shape(), 0);
        if (reference_ret != 0 || ret != 0 || CompareMat(expected, actual, 0.001f) != 0)
        {
            fprintf(stderr, "test_rmsnorm_gpu_cached_rows failed width=%d ret=%d\n", width, ret);
            return -1;
        }
    }

    return 0;
}

static int test_rmsnorm_gpu_dynamic_rows()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::Mat hint(7, 16);
    ncnn::ParamDict pd;
    pd.set(0, hint.w);
    pd.set(1, 0.001f);
    pd.set(2, 0);

    ncnn::Option opt;
    opt.use_subgroup_ops = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    const std::vector<ncnn::Mat> weights;
    const int layer_type = ncnn::layer_to_index("RMSNorm");
    const int widths[] = {65, 32768, 32769};
    for (int width : widths)
    {
        const ncnn::Mat a = RandomMat(width, 16);
        ncnn::Mat expected;
        ncnn::Mat actual;
        const int reference_ret = test_layer_naive(layer_type, pd, weights, a, expected, 0);
        const int ret = test_layer_gpu(layer_type, pd, weights, opt, a, actual, hint.shape(), 0);
        if (reference_ret != 0 || ret != 0 || CompareMat(expected, actual, 0.0001f) != 0)
        {
            fprintf(stderr, "test_rmsnorm_gpu_dynamic_rows failed width=%d ret=%d\n", width, ret);
            return -1;
        }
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

    ncnn::ModelBinFromMatArray mb(weights.data());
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
static int test_rmsnorm_gpu_scalar_tiles(bool packed)
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    const int wave = (int)vkdev->info.min_subgroup_size();
    if (wave < 4 || (packed && !vkdev->info.support_fp16_packed()))
        return 0;

    const int threads = vkdev->info.prefer_shader_local_memory() ? 128 : std::max(64, std::min(128, (int)vkdev->info.subgroup_size()));
    const int tile_size = threads * 8;
    const int rows = 3;
    // three odd rows share storage words and have too few vector tiles for the vector dispatch
    const int packed_width = (wave - 1) * tile_size + 1;
    const int vector_tiles = std::max(2, (wave + rows - 1) / rows);
    const int aligned_width = vector_tiles * tile_size * 4;
    const int short_width = std::max(1, std::min(7, (int)vkdev->info.subgroup_size() / 4));
    const int widths[] = {short_width, aligned_width, aligned_width + 1};

    ncnn::ParamDict pd;
    pd.set(0, packed ? packed_width : widths[0]);
    pd.set(1, 0.001f);
    pd.set(2, packed ? 1 : 0);

    std::vector<ncnn::Mat> weights;
    if (packed)
    {
        weights.resize(1);
        weights[0].create(packed_width);
        for (int i = 0; i < packed_width; i++)
            weights[0][i] = 0.75f + (i % 11) * 0.03125f;
    }

    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_subgroup_ops = false;
    opt.use_fp16_packed = packed;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.num_threads = 1;
    opt.blob_vkallocator = vkdev->acquire_blob_allocator();
    opt.workspace_vkallocator = opt.blob_vkallocator;
    opt.staging_vkallocator = vkdev->acquire_staging_allocator();

    const int type = ncnn::layer_to_index("RMSNorm");
    ncnn::Layer* op = ncnn::create_layer_vulkan(type);
    op->vkdev = vkdev;
    ncnn::ModelBinFromMatArray mb(weights.data());
    int ret = op->load_param(pd) || op->load_model(mb) || op->create_pipeline(opt);
    if (ret == 0 && packed)
    {
        ncnn::VkTransfer cmd(vkdev);
        ret = op->upload_model(cmd, opt) || cmd.submit_and_wait();
    }

    // process a short packed input, an aligned scalar input and an odd scalar input on one pipeline
    for (int i = 0; ret == 0 && i < (packed ? 1 : 3); i++)
    {
        const int width = packed ? packed_width : widths[i];
        const bool short_pack4 = !packed && i == 0;
        ncnn::Mat input = short_pack4 ? RandomMat(width, rows, 36) : RandomMat(width, rows);
        ncnn::Mat storage = input;
        if (packed)
        {
            ncnn::cast_float32_to_float16(input, storage, opt);
            ncnn::cast_float16_to_float32(storage, input, opt);
        }
        if (short_pack4)
            ncnn::convert_packing(input, storage, 4, opt);

        ncnn::Mat expected;
        ret = test_layer_naive(type, pd, weights, input, expected, 0);
        if (ret != 0)
            break;

        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat blob;
        cmd.record_clone(storage, blob, opt);
        ret = blob.empty() || blob.elempack != (short_pack4 ? 4 : 1)
              || cmd.submit_and_wait() || cmd.reset() || op->forward_inplace(blob, cmd, opt);
        if (ret != 0)
            break;

        const int words = (packed_width * rows + 1) / 2;
        int expected_workgroups = packed ? rows * (wave + 1) + (words + threads - 1) / threads
                                         : rows * (2 * (vector_tiles + i - 1) + 1);
        if (short_pack4)
        {
            const int groups = rows * 9;
            const int batch = std::min((int)vkdev->info.subgroup_size(), (groups + 3) / 4);
            expected_workgroups = (groups + batch - 1) / batch;
        }
        if (cmd.pending_dispatch_total() != (uint64_t)expected_workgroups)
        {
            fprintf(stderr, "test_rmsnorm_gpu_scalar_tiles dispatch mismatch width=%d packed=%d got=%llu expected=%d\n",
                    width, packed, (unsigned long long)cmd.pending_dispatch_total(), expected_workgroups);
            ret = -1;
            break;
        }

        ncnn::Mat output;
        cmd.record_clone(blob, output, opt);
        ret = cmd.submit_and_wait();
        if (ret != 0)
            break;
        ncnn::Mat actual = output;
        if (packed)
            ncnn::cast_float16_to_float32(output, actual, opt);
        if (short_pack4)
            ncnn::convert_packing(output, actual, 1, opt);
        ret = CompareMat(expected, actual, packed ? 0.003f : 0.0001f);
        if (ret != 0)
            fprintf(stderr, "test_rmsnorm_gpu_scalar_tiles failed width=%d packed=%d\n", width, packed);
    }

    op->destroy_pipeline(opt);
    delete op;
    vkdev->reclaim_blob_allocator(opt.blob_vkallocator);
    vkdev->reclaim_staging_allocator(opt.staging_vkallocator);
    return ret;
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
           || test_rmsnorm_gpu_scalar_tiles(false)
           || test_rmsnorm_gpu_scalar_tiles(true)
#endif // NCNN_VULKAN
           ;
}
