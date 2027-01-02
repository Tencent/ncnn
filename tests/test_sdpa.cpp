// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

static std::vector<ncnn::Mat> make_sdpa_inputs(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, int mask_type, int past_seqlen = 0)
{
    const int src_seqlen = q.h;
    const int dst_seqlen = past_seqlen + k.h;

    std::vector<ncnn::Mat> as(3);
    as[0] = q;
    as[1] = k;
    as[2] = v;

    if (mask_type)
    {
        ncnn::Mat mask;
        if (mask_type == 2)
            mask = RandomMat(dst_seqlen, src_seqlen, 1);
        else if (mask_type == 3)
            mask = RandomMat(dst_seqlen, src_seqlen, q.c);
        else
            mask = RandomMat(dst_seqlen, src_seqlen);

        if (mask_type == 4)
        {
            const int masked_seqlen = dst_seqlen / 2;
            for (int i = 0; i < src_seqlen; i++)
            {
                float* mptr = mask.row(i);
                for (int j = 0; j < masked_seqlen; j++)
                    mptr[j] = -10000.f;
            }
        }

        as.push_back(mask);
    }

    return as;
}

static int test_sdpa(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, int mask_type, float scale = 0.f, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(5, mask_type != 0);
    pd.set(6, scale);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> as = make_sdpa_inputs(q, k, v, mask_type);
    float epsilon = 0.001;

    int ret = test_layer("SDPA", pd, weights, as, 1, epsilon, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) mask_type=%d scale=%f\n", q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c, mask_type, scale);
    }

    return ret;
}

static int create_sdpa_pipeline(ncnn::Layer* op, const ncnn::ParamDict& pd, const ncnn::Option& opt)
{
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->load_model(ncnn::ModelBinFromMatArray(0));
    if (ret == 0)
        ret = op->create_pipeline(opt);
    return ret;
}

static int run_sdpa_decode_cpu(const ncnn::ParamDict& pd, const std::vector<ncnn::Mat> inputs[2], bool naive, ncnn::Mat& output)
{
    ncnn::Layer* op = naive ? ncnn::create_layer_naive("SDPA") : ncnn::create_layer_cpu("SDPA");
    if (!op)
        return -1;

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;

    int ret = create_sdpa_pipeline(op, pd, opt);
    std::vector<ncnn::Mat> tops(3);
    for (int i = 0; ret == 0 && i < 2; i++)
    {
        std::vector<ncnn::Mat> bottoms = inputs[i];
        bottoms.push_back(tops[1]);
        bottoms.push_back(tops[2]);
        tops[1].release();
        tops[2].release();
        ret = op->forward(bottoms, tops, opt);
        if (ret == 0 && (tops[1].empty() || tops[2].empty()))
            ret = -1;
    }
    output = tops[0];

    op->destroy_pipeline(opt);
    delete op;
    return ret;
}

#if NCNN_VULKAN
static int test_sdpa_decode_vulkan(const ncnn::ParamDict& pd, const std::vector<ncnn::Mat> inputs[2], const ncnn::Mat& expected)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev)
        return 0;

    ncnn::Layer* op = ncnn::create_layer_vulkan("SDPA");
    if (!op)
        return -1;

    ncnn::VkBlobAllocator blob_vkallocator(vkdev);
    ncnn::VkBlobAllocator kvcache_vkallocator(vkdev);
    ncnn::VkStagingAllocator staging_vkallocator(vkdev);
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = vkdev->info.support_fp16_storage();
    opt.use_fp16_arithmetic = false;
    // Exercise the non-cooperative flash attention path on capable devices.
    opt.use_cooperative_matrix = false;
    opt.blob_vkallocator = &blob_vkallocator;
    opt.workspace_vkallocator = &blob_vkallocator;
    opt.kvcache_vkallocator = &kvcache_vkallocator;
    opt.staging_vkallocator = &staging_vkallocator;

    op->vkdev = vkdev;
    int ret = create_sdpa_pipeline(op, pd, opt);
    ncnn::VkCompute cmd(vkdev);
    std::vector<ncnn::VkMat> tops(3);
    for (int i = 0; ret == 0 && i < 2; i++)
    {
        std::vector<ncnn::VkMat> bottoms(inputs[i].size());
        for (size_t j = 0; j < inputs[i].size(); j++)
        {
            ncnn::Mat input = inputs[i][j];
            if (opt.use_fp16_storage)
                ncnn::cast_float32_to_float16(inputs[i][j], input, opt);
            cmd.record_clone(input, bottoms[j], opt);
        }
        bottoms.push_back(tops[1]);
        bottoms.push_back(tops[2]);
        tops[1].release();
        tops[2].release();
        ret = op->forward(bottoms, tops, cmd, opt);
        if (ret == 0 && (tops[1].empty() || tops[2].empty()))
            ret = -1;
    }
    if (ret == 0)
    {
        ncnn::Mat output;
        cmd.record_clone(tops[0], output, opt);
        ret = cmd.submit_and_wait();
        if (ret == 0)
            ret = CompareMat(expected, output, 0.001f);
    }

    op->destroy_pipeline(opt);
    delete op;
    return ret;
}
#endif // NCNN_VULKAN

static int test_sdpa_decode(int embed_dim, int dst_seqlen, int num_heads, int num_group, int mask_type, float scale = 0.f)
{
    ncnn::ParamDict pd;
    pd.set(5, mask_type != 0);
    pd.set(6, scale);
    pd.set(7, 1); // kv_cache

    // Prefill the full KV prefix with just two query rows to keep the test linear in sequence length.
    const int past_seqlen = dst_seqlen - 1;
    std::vector<ncnn::Mat> inputs[2];
    inputs[0] = make_sdpa_inputs(RandomMat(embed_dim, 2, num_heads), RandomMat(embed_dim, past_seqlen, num_group), RandomMat(embed_dim, past_seqlen, num_group), mask_type);
    inputs[1] = make_sdpa_inputs(RandomMat(embed_dim, 1, num_heads), RandomMat(embed_dim, 1, num_group), RandomMat(embed_dim, 1, num_group), mask_type, past_seqlen);

    // Cache layouts are backend-specific. Compare only the decoded attention output.
    ncnn::Mat expected;
    ncnn::Mat output;
    int ret = run_sdpa_decode_cpu(pd, inputs, true, expected);
    if (ret == 0)
        ret = run_sdpa_decode_cpu(pd, inputs, false, output);
    if (ret == 0)
        ret = CompareMat(expected, output, 0.001f);
#if NCNN_VULKAN
    if (ret == 0)
        ret = test_sdpa_decode_vulkan(pd, inputs, expected);
#endif // NCNN_VULKAN
    if (ret != 0)
        fprintf(stderr, "test_sdpa_decode failed embed_dim=%d dst_seqlen=%d num_heads=%d num_group=%d mask_type=%d scale=%f\n", embed_dim, dst_seqlen, num_heads, num_group, mask_type, scale);

    return ret;
}

static int test_sdpa_0()
{
    return 0
           || test_sdpa(RandomMat(16, 3, 4), RandomMat(16, 1, 2), RandomMat(24, 1, 2), 0)
           || test_sdpa(RandomMat(24, 5, 4), RandomMat(24, 7, 2), RandomMat(16, 7, 2), 3)
           || test_sdpa(RandomMat(32, 17, 4), RandomMat(32, 9, 2), RandomMat(40, 9, 2), 1, -0.4f)
           || test_sdpa(RandomMat(16, 3, 2), RandomMat(16, 17, 1), RandomMat(24, 17, 1), 4)
           || test_sdpa(RandomMat(64, 1, 16), RandomMat(64, 521, 1), RandomMat(48, 521, 1), 0)
           || test_sdpa(RandomMat(63, 1, 31), RandomMat(63, 37, 1), RandomMat(47, 37, 1), 3, 0.f, TEST_LAYER_ENABLE_THREADING)
           || test_sdpa(RandomMat(65, 1, 4), RandomMat(65, 37, 4), RandomMat(33, 37, 4), 1)
           || test_sdpa(RandomMat(80, 1, 8), RandomMat(80, 521, 2), RandomMat(96, 521, 2), 1, -0.4f)
           || test_sdpa(RandomMat(63, 31, 15), RandomMat(63, 31, 3), RandomMat(47, 31, 3), 2, 0.2f)
           || test_sdpa(RandomMat(27, 5, 15), RandomMat(27, 37, 3), RandomMat(23, 37, 3), 3, 0.f, TEST_LAYER_ENABLE_THREADING)
           || test_sdpa(RandomMat(128, 17, 4), RandomMat(128, 127, 4), RandomMat(192, 127, 4), 4)
           || test_sdpa(RandomMat(32, 66, 8), RandomMat(32, 66, 8), RandomMat(20, 66, 8), 0)
           || test_sdpa(RandomMat(26, 64, 8), RandomMat(26, 61, 8), RandomMat(18, 61, 8), 1)
           || test_sdpa(RandomMat(64, 128, 12), RandomMat(64, 128, 2), RandomMat(64, 128, 2), 0)
           || test_sdpa(RandomMat(28, 17, 15), RandomMat(28, 32, 5), RandomMat(11, 32, 5), 1, -0.4f)
           // cached single-token decode at the split-kv threshold and across partial blocks
           || test_sdpa_decode(64, 511, 4, 1, 0)
           || test_sdpa_decode(64, 512, 4, 1, 0)
           || test_sdpa_decode(128, 513, 4, 2, 1)
           || test_sdpa_decode(64, 513, 4, 2, 2, 0.25f)
           || test_sdpa_decode(128, 521, 4, 4, 3)
           || test_sdpa_decode(128, 1025, 4, 2, 4);
}

#if NCNN_INT8
static int test_sdpa_int8(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, int attn_mask, float scale = 0.f)
{
    const int src_seqlen = q.h;
    const int dst_seqlen = k.h;

    ncnn::ParamDict pd;
    pd.set(5, attn_mask);
    pd.set(6, scale);
    pd.set(18, 2); // int8_scale_term

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(3);
    as[0] = q;
    as[1] = k;
    as[2] = v;

    if (attn_mask)
    {
        as.push_back(RandomMat(dst_seqlen, src_seqlen));
    }

    float epsilon = 0.01;

    int ret = test_layer("SDPA", pd, weights, as, 1, epsilon);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa_int8 failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) attn_mask=%d scale=%f\n", q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c, attn_mask, scale);
    }

    return ret;
}

static int test_sdpa_1()
{
    return 0
           || test_sdpa_int8(RandomMat(32, 66, 8), RandomMat(32, 66, 8), RandomMat(20, 66, 8), 0)
           || test_sdpa_int8(RandomMat(26, 64, 8), RandomMat(26, 61, 8), RandomMat(18, 61, 8), 1)
           || test_sdpa_int8(RandomMat(40, 62, 7), RandomMat(40, 61, 7), RandomMat(24, 61, 7), 0)
           || test_sdpa_int8(RandomMat(24, 22, 6), RandomMat(24, 19, 6), RandomMat(16, 19, 6), 1)
           || test_sdpa_int8(RandomMat(64, 128, 12), RandomMat(64, 128, 2), RandomMat(64, 128, 2), 0)
           || test_sdpa_int8(RandomMat(48, 122, 12), RandomMat(64, 127, 2), RandomMat(64, 127, 2), 1)
           || test_sdpa_int8(RandomMat(44, 128, 4), RandomMat(44, 123, 4), RandomMat(55, 123, 4), 0, 1.f)
           || test_sdpa_int8(RandomMat(12, 127, 4), RandomMat(12, 127, 4), RandomMat(55, 127, 4), 1, 1.f)
           || test_sdpa_int8(RandomMat(28, 17, 15), RandomMat(28, 127, 5), RandomMat(32, 127, 5), 0, 0.1f)
           || test_sdpa_int8(RandomMat(28, 17, 15), RandomMat(28, 32, 5), RandomMat(11, 32, 5), 1, -0.4f);
}
#endif

static int test_sdpa_mask(const ncnn::Mat& mask, int src_seqlen, int dst_seqlen, int int8_scale_term)
{
    ncnn::ParamDict pd;
    pd.set(5, 1); // attn_mask
    pd.set(18, int8_scale_term);

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> as(4);
    as[0] = RandomMat(16, src_seqlen, 2);
    as[1] = RandomMat(16, dst_seqlen, 1);
    as[2] = RandomMat(12, dst_seqlen, 1);

    // a vector of length dst_seqlen applies across keys even for square attention
    ncnn::Mat mask2d = mask;
    if (mask.dims == 1 && mask.w == src_seqlen && mask.w != dst_seqlen)
        mask2d = mask.reshape(1, src_seqlen);

    as[3].create(dst_seqlen, src_seqlen, mask.c);
    for (int q = 0; q < mask.c; q++)
    {
        const ncnn::Mat m = mask2d.c > 1 ? mask2d.channel(q) : mask2d;
        ncnn::Mat out = as[3].channel(q);
        for (int i = 0; i < src_seqlen; i++)
        {
            const float* ptr = m.row(m.h == 1 ? 0 : i);
            float* outptr = out.row(i);
            for (int j = 0; j < dst_seqlen; j++)
                outptr[j] = ptr[m.w == 1 ? 0 : j];
        }
    }

    const int typeindex = ncnn::layer_to_index("SDPA");
    std::vector<ncnn::Mat> expected;
    int ret = test_layer_naive(typeindex, pd, weights, as, 1, expected, 0);

    as[3] = mask;
    std::vector<ncnn::Mat> actual;
    if (ret == 0)
        ret = test_layer_naive(typeindex, pd, weights, as, 1, actual, 0);
    if (ret == 0)
        ret = CompareMat(expected, actual, int8_scale_term ? 0.01f : 0.001f);

#if __arm__ || __aarch64__ || __i386__ || __x86_64__ || defined(_M_ARM) || defined(_M_ARM64) || defined(_M_IX86) || defined(_M_X64)
    if (ret == 0)
        ret = test_layer("SDPA", pd, weights, as, 1, int8_scale_term ? 0.01f : 0.001f, TEST_LAYER_DISABLE_GPU_TESTING);

    // adding a large per-query offset before softmax would lose the int8 scores
    if (ret == 0 && int8_scale_term && mask2d.w == 1)
    {
        ncnn::Option opt;
        opt.use_packing_layout = false;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;

        pd.set(6, 1.f);
        as[3] = mask.clone();
        as[3].fill(-1.e9f);
        ret = test_layer_opt("SDPA", pd, weights, opt, as, 1, 0.01f, TEST_LAYER_DISABLE_GPU_TESTING);
    }
#endif

    if (ret != 0)
        fprintf(stderr, "test_sdpa_mask failed mask=(%d %d %d) src_seqlen=%d dst_seqlen=%d int8_scale_term=%d\n", mask.w, mask.h, mask.c, src_seqlen, dst_seqlen, int8_scale_term);

    return ret;
}

static int test_sdpa_mask(int int8_scale_term)
{
    return 0
           || test_sdpa_mask(RandomMat(17, 1), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(17, 1, 2), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(1, 4), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(1, 4, 2), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(1, 1), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(1), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(17), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(4), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(4), 4, 4, int8_scale_term);
}

int main()
{
    SRAND(7767517);

#if NCNN_INT8
    return test_sdpa_0() || test_sdpa_1() || test_sdpa_mask(0) || test_sdpa_mask(2);
#else
    return test_sdpa_0() || test_sdpa_mask(0);
#endif
}
