// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

static int test_softmax(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis); // axis
    pd.set(1, 1);    // fixbug0

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Softmax", pd, weights, a, 0.001);
    if (ret != 0)
    {
        fprintf(stderr, "test_softmax failed a.dims=%d a=(%d %d %d %d) axis=%d\n", a.dims, a.w, a.h, a.d, a.c, axis);
    }

    return ret;
}

static int test_softmax_axes(const ncnn::Mat& a)
{
    for (int axis = 0; axis < a.dims; axis++)
    {
        if (test_softmax(a, axis) != 0)
            return -1;
    }

    return 0;
}

static int test_softmax_negative_axes(const ncnn::Mat& a)
{
    for (int axis = -a.dims; axis < 0; axis++)
    {
        if (test_softmax(a, axis) != 0)
            return -1;
    }

    return 0;
}

static int test_softmax_0()
{
    // channel counts exercise pack16, pack8, pack4 and scalar tails
    return 0
           || test_softmax_negative_axes(RandomMat(9, 5, 7, 32))
           || test_softmax_axes(RandomMat(10, 7, 6, 40))
           || test_softmax_axes(RandomMat(8, 7, 5, 28))
           || test_softmax_axes(RandomMat(9, 7, 5, 31));
}

static int test_softmax_1()
{
    return 0
           || test_softmax_negative_axes(RandomMat(25, 27, 32))
           || test_softmax_axes(RandomMat(22, 19, 40))
           || test_softmax_axes(RandomMat(27, 29, 28))
           || test_softmax_axes(RandomMat(23, 25, 31));
}

static int test_softmax_2()
{
    return 0
           || test_softmax_negative_axes(RandomMat(125, 32))
           || test_softmax_axes(RandomMat(147, 40))
           || test_softmax_axes(RandomMat(127, 28))
           || test_softmax_axes(RandomMat(129, 31));
}

static int test_softmax_3()
{
    return 0
           || test_softmax_negative_axes(RandomMat(128))
           || test_softmax_axes(RandomMat(120))
           || test_softmax_axes(RandomMat(124))
           || test_softmax_axes(RandomMat(127));
}

static int test_softmax_contiguous_axis()
{
    // single element, partial workgroups, a packed reduction axis and padded channel steps
    return 0
           || test_softmax(RandomMat(1, 7), -1)
           || test_softmax(RandomMat(129, 7), 1)
           || test_softmax(RandomMat(65, 3, 3, 4), -1)
           || test_softmax(RandomMat(260), 0)
           || test_softmax(RandomMat(513), -1);
}

static int test_softmax_cpu_fp16a(ncnn::Mat a, int axis)
{
    // equal inputs, so every output is exactly 1/n and each sum adds n ones
    a.fill(0.5f);

    ncnn::ParamDict pd;
    pd.set(0, axis); // axis
    pd.set(1, 1);    // fixbug0

    std::vector<ncnn::Mat> weights(0);

    ncnn::Mat b;
    test_layer_naive(ncnn::layer_to_index("Softmax"), pd, weights, a, b, 0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    ncnn::Mat c;
    int ret = test_layer_cpu(ncnn::layer_to_index("Softmax"), pd, weights, opt, a, c, ncnn::Mat(), 0);
    if (ret == 233)
    {
        // this build's Softmax does not support packing or fp16 storage, skip like test_layer does
        return 0;
    }
    if (ret != 0 || c.dims != b.dims || c.w != b.w || c.h != b.h || c.d != b.d || c.c != b.c)
    {
        fprintf(stderr, "test_softmax_cpu_fp16a failed a.dims=%d a=(%d %d %d %d) axis=%d ret=%d\n", a.dims, a.w, a.h, a.d, a.c, axis, ret);
        return -1;
    }

    // the outputs are small, CompareMat accepts any absolute error below its epsilon, so check the relative error
    for (int q = 0; q < b.c; q++)
    {
        const float* pb = b.channel(q);
        const float* pc = c.channel(q);
        for (int i = 0; i < b.w * b.h * b.d; i++)
        {
            if (fabs(pc[i] - pb[i]) > 0.001f * fabs(pb[i]))
            {
                fprintf(stderr, "test_softmax_cpu_fp16a failed a.dims=%d a=(%d %d %d %d) axis=%d got %e expect %e\n", a.dims, a.w, a.h, a.d, a.c, axis, pc[i], pb[i]);
                return -1;
            }
        }
    }

    return 0;
}

static int test_softmax_cpu_fp16a()
{
    // outer dims of 8, 4 and other sizes select elempack 8, 4 and 1
    // the reduced length is long enough to stall a fp16 sum in each path
    return 0
           || test_softmax_cpu_fp16a(ncnn::Mat(32768), 0)
           || test_softmax_cpu_fp16a(ncnn::Mat(32771), 0)
           || test_softmax_cpu_fp16a(ncnn::Mat(4097, 8), 1)
           || test_softmax_cpu_fp16a(ncnn::Mat(8193, 4), 1)
           || test_softmax_cpu_fp16a(ncnn::Mat(32771, 3), 1)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 32768), 0)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 16388), 0)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 4097), 0)
           || test_softmax_cpu_fp16a(ncnn::Mat(4097, 2, 8), 2)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 4097, 8), 1)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 1, 32768), 0)
           || test_softmax_cpu_fp16a(ncnn::Mat(4097, 2, 2, 8), 3)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 4097, 2, 8), 2)
           || test_softmax_cpu_fp16a(ncnn::Mat(13, 2, 4097, 8), 1);
}

static int test_softmax_large()
{
    // large allocations exercise staging reuse and multi-workgroup reductions
    return 0
           || test_softmax(RandomMat(23, 25, 27, 32), -4)
           || test_softmax(RandomMat(24, 27, 29, 28), 0);
}

static int test_softmax_wide_rows()
{
    // 1d pack4 rows flatten for even (25000*4 = 100000) and odd (25001*4) pack widths,
    // a wide pack1 row (100003) covers an unaligned axis 0 row,
    // and a 2d wide row stays pack1 for fp32/fp16/bf16
    return 0
           || test_softmax(RandomMat(25000 * 4), 0)
           || test_softmax(RandomMat(25001 * 4), 0)
           || test_softmax(RandomMat(100003), 0)
           || test_softmax(RandomMat(16384, 1), 1);
}

#if NCNN_VULKAN
static int test_softmax_gpu_opt(const ncnn::Mat& a, int axis, const ncnn::Option& opt)
{
    ncnn::ParamDict pd;
    pd.set(0, axis); // axis
    pd.set(1, 1);    // fixbug0

    const std::vector<ncnn::Mat> weights;
    int ret = test_layer_opt("Softmax", pd, weights, opt, a, 0.001f, TEST_LAYER_DISABLE_CPU_TESTING);
    if (ret != 0)
        fprintf(stderr, "test_softmax_gpu_opt failed a=(%d %d %d %d) axis=%d\n", a.w, a.h, a.d, a.c, axis);
    return ret;
}

static int test_softmax_gpu_packed_rows()
{
    if (ncnn::get_gpu_count() == 0 || !ncnn::get_gpu_info().support_fp16_packed())
        return 0;

    // adjacent odd-width rows share a packed word even though different workgroups own them
    const ncnn::Mat a = RandomMat(257, 3, 3);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    for (int subgroup = 0; subgroup < 2; subgroup++)
    {
        opt.use_subgroup_ops = subgroup != 0;
        if (test_softmax_gpu_opt(a, -1, opt) != 0)
            return -1;
    }

    return 0;
}

static int test_softmax_gpu_tiled_rows()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    ncnn::Mat odd = RandomMat(16385, 1, 3);
    for (int q = 0; q < odd.c; q++)
        odd.channel(q)[odd.w - 1] = 10.f + q;

    const ncnn::Mat aligned = RandomMat(16384, 3, 3);
    const ncnn::Mat strided = RandomMat(17, 3, 513, 3);
    const ncnn::Mat single_column = RandomMat(1, 65, 3, 3);
    for (int storage = 0; storage < 2; storage++)
    {
        if (storage ? !info.support_fp16_storage() : !info.support_fp16_packed())
            continue;

        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_fp16_storage = storage != 0;
        opt.use_fp16_packed = storage == 0;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;
        opt.use_subgroup_ops = false;
        if (test_softmax_gpu_opt(odd, -1, opt) || test_softmax_gpu_opt(aligned, -1, opt)
                || test_softmax_gpu_opt(strided, 1, opt)
                || (!storage && test_softmax_gpu_opt(single_column, 2, opt)))
            return -1;
    }

    return 0;
}

static int test_softmax_gpu_dynamic_shape()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    // axis 1 is innermost for the hinted matrix and strided for the runtime tensor
    const ncnn::Mat hint(129, 5);
    const ncnn::Mat a = RandomMat(37, 7, 3);
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1); // fixbug0
    const std::vector<ncnn::Mat> weights;

    ncnn::Mat expected;
    const int reference_ret = test_layer_naive(ncnn::LayerType::Softmax, pd, weights, a, expected, 0);
    if (reference_ret != 0)
        return reference_ret;

    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    ncnn::Mat actual;
    const int ret = test_layer_gpu(ncnn::LayerType::Softmax, pd, weights, opt, a, actual, hint.shape(), 0);
    if (ret != 0 || CompareMat(expected, actual, 0.001f) != 0)
    {
        fprintf(stderr, "test_softmax_gpu_dynamic_shape failed ret=%d\n", ret);
        return -1;
    }

    return 0;
}

static int test_softmax_gpu_short_slices()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::Mat inputs[] = {RandomMat(1, 1, 1000), RandomMat(2, 7, 1000), RandomMat(4, 1, 1000),
                                RandomMat(3, 5, 125), RandomMat(1, 2, 4096), RandomMat(1023, 513)
                               };
    const int axes[] = {-1, -1, 2, -1, 1, 0};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); i++)
    {
        for (int subgroup = 0; subgroup < 2; subgroup++)
        {
            ncnn::Option opt;
            opt.num_threads = 1;
            opt.use_packing_layout = true;
            opt.use_subgroup_ops = subgroup != 0;
            opt.use_fp16_packed = i == 3 || i == 5;
            opt.use_fp16_storage = false;
            opt.use_fp16_arithmetic = false;
            opt.use_bf16_packed = false;
            opt.use_bf16_storage = false;
            if (test_softmax_gpu_opt(inputs[i], axes[i], opt) != 0)
                return -1;
        }
    }
    return 0;
}

static int test_softmax_gpu_strided_tiles()
{
    if (ncnn::get_gpu_count() == 0 || !ncnn::get_gpu_info().support_fp16_packed())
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

    // cover a padded C tail and strided H/D axes in both pack1 and pack4
    const ncnn::Mat inputs[] = {RandomMat(7, 3, 4097), RandomMat(16, 2, 257, 12),
                                RandomMat(18, 97, 3, 8), RandomMat(33, 516),
                                RandomMat(32, 41, 3), RandomMat(16, 3, 43, 3)
                               };
    const int axes[] = {0, -3, 2, -2, 1, 1};
    for (size_t n = 0; n < sizeof(inputs) / sizeof(inputs[0]); n++)
    {
        if (test_softmax_gpu_opt(inputs[n], axes[n], opt) != 0)
            return -1;
    }

    return 0;
}

static int test_softmax_gpu_packed_strides()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    const ncnn::Mat inputs[] = {RandomMat(17, 33, 3), RandomMat(16, 3, 33, 3), RandomMat(17, 3, 513, 3)};

    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1);

    for (int bf16 = 0; bf16 < 2; bf16++)
    {
        if (bf16 ? !vkdev->info.support_bf16_packed() : !vkdev->info.support_fp16_packed())
            continue;

        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_vulkan_compute = true;
        opt.use_fp16_packed = bf16 == 0;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = bf16 != 0;
        opt.use_bf16_storage = false;
        opt.use_subgroup_ops = false;
        opt.blob_vkallocator = vkdev->acquire_blob_allocator();
        opt.workspace_vkallocator = opt.blob_vkallocator;
        opt.staging_vkallocator = vkdev->acquire_staging_allocator();

        ncnn::Layer* op = ncnn::create_layer_vulkan("Softmax");
        op->vkdev = vkdev;
        op->load_param(pd);
        int ret = op->create_pipeline(opt);

        // reuse one pipeline for short odd, aligned and long odd strides
        for (int i = 0; i < (int)(sizeof(inputs) / sizeof(inputs[0])) && ret == 0; i++)
        {
            ncnn::Mat packed;
            ncnn::Mat reference_input;
            if (bf16)
            {
                ncnn::cast_float32_to_bfloat16(inputs[i], packed, opt);
                ncnn::cast_bfloat16_to_float32(packed, reference_input, opt);
            }
            else
            {
                ncnn::cast_float32_to_float16(inputs[i], packed, opt);
                ncnn::cast_float16_to_float32(packed, reference_input, opt);
            }

            ncnn::Mat expected;
            ret = test_layer_naive(ncnn::LayerType::Softmax, pd, std::vector<ncnn::Mat>(), reference_input, expected, 0);
            if (ret != 0)
                break;

            ncnn::Mat output;
            {
                ncnn::VkCompute cmd(vkdev);
                ncnn::VkMat blob;
                cmd.record_clone(packed, blob, opt);
                ret = op->forward_inplace(blob, cmd, opt);
                if (ret == 0)
                {
                    cmd.record_clone(blob, output, opt);
                    ret = cmd.submit_and_wait();
                }
            }
            if (ret != 0)
                break;

            ncnn::Mat actual;
            if (bf16)
                ncnn::cast_bfloat16_to_float32(output, actual, opt);
            else
                ncnn::cast_float16_to_float32(output, actual, opt);

            ret = CompareMat(expected, actual, 0.001f);
            if (ret != 0)
                fprintf(stderr, "test_softmax_gpu_packed_strides failed bf16=%d input=%d\n", bf16, i);
        }

        op->destroy_pipeline(opt);
        delete op;
        vkdev->reclaim_blob_allocator(opt.blob_vkallocator);
        vkdev->reclaim_staging_allocator(opt.staging_vkallocator);

        if (ret != 0)
            return ret;
    }

    return 0;
}

static int test_softmax_gpu_fp16a(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis); // axis
    pd.set(1, 1);    // fixbug0

    std::vector<ncnn::Mat> weights(0);

    ncnn::Mat expected;
    int ret = test_layer_naive(ncnn::LayerType::Softmax, pd, weights, a, expected, 0);
    if (ret != 0)
        return ret;

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Softmax");
    op->vkdev = vkdev;
    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());
    op->load_model(mb);
    ret = op->create_pipeline(opt);

    ncnn::Mat b;
    if (ret == 0)
    {
        // exercise fp16 arithmetic directly because test_layer_gpu disables it
        // the upload packs to elempack 4 when the outermost dim is a multiple of 4
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat a_gpu;
        cmd.record_upload(a, a_gpu, opt);
        ret = op->forward_inplace(a_gpu, cmd, opt);
        if (ret == 0)
        {
            cmd.record_download(a_gpu, b, opt);
            ret = cmd.submit_and_wait();
        }
    }

    op->destroy_pipeline(opt);
    delete op;

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    ncnn::Mat b1;
    if (ret == 0)
    {
        ncnn::Option opt_cpu;
        opt_cpu.num_threads = 1;
        ncnn::convert_packing(b, b1, 1, opt_cpu);
    }

    // the probabilities are small, so check the relative error
    // CompareMat accepts any absolute error below its epsilon
    bool ok = ret == 0 && b1.dims == expected.dims && b1.w == expected.w && b1.h == expected.h && b1.d == expected.d && b1.c == expected.c;
    for (int q = 0; ok && q < expected.c; q++)
    {
        const float* pe = expected.channel(q);
        const float* pb = b1.channel(q);
        for (int i = 0; i < expected.w * expected.h * expected.d; i++)
        {
            if (!(fabs(pb[i] - pe[i]) <= 0.001f * fabs(pe[i])))
            {
                fprintf(stderr, "value not match at c:%d i:%d expect %g but got %g\n", q, i, pe[i], pb[i]);
                ok = false;
                break;
            }
        }
    }

    if (!ok)
    {
        fprintf(stderr, "test_softmax_gpu_fp16a failed a.dims=%d a=(%d %d %d %d) axis=%d ret=%d\n", a.dims, a.w, a.h, a.d, a.c, axis, ret);
        return -1;
    }

    return 0;
}

static ncnn::Mat ConstantMat(ncnn::Mat m)
{
    m.fill(0.5f);
    return m;
}

static int test_softmax_gpu_fp16a()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    if (!info.support_fp16_storage() || !info.support_fp16_arithmetic())
        return 0;

    // every softmax slice sums 4096 or more ones, an fp16 sum stops growing at 2048
    // the outermost dim picks pack4 (multiple of 4) or pack1, and the packed axis needs 4x the length
    return 0
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(16384)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4097)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(3, 16384)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(3, 4097)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4096, 4)), 1)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4096, 3)), 1)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 2, 16384)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 2, 4097)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 4096, 4)), 1)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 4096, 3)), 1)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4096, 2, 4)), 2)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4096, 2, 3)), 2)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 1, 2, 16384)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 1, 2, 4097)), 0)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 2, 4096, 4)), 1)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 2, 4096, 3)), 1)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 4096, 2, 4)), 2)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(2, 4096, 2, 3)), 2)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4096, 2, 2, 4)), 3)
           || test_softmax_gpu_fp16a(ConstantMat(ncnn::Mat(4096, 2, 2, 3)), 3);
}
#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_softmax_0()
           || test_softmax_1()
           || test_softmax_2()
           || test_softmax_3()
           || test_softmax_contiguous_axis()
           || test_softmax_cpu_fp16a()
           || test_softmax_large()
           || test_softmax_wide_rows()
           // pack8 rows include a full avx512 block, an eight-element tail and a scalar tail
           || test_softmax(RandomMat(25, 24), 0)
#if NCNN_VULKAN
           || test_softmax_gpu_packed_rows()
           || test_softmax_gpu_dynamic_shape()
           || test_softmax_gpu_tiled_rows()
           || test_softmax_gpu_short_slices()
           || test_softmax_gpu_strided_tiles()
           || test_softmax_gpu_packed_strides()
           || test_softmax_gpu_fp16a()
#endif // NCNN_VULKAN
           ;
}
