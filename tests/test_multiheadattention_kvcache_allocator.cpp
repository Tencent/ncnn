// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "net.h"
#include "testutil.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

#include <float.h>

static int test_multiheadattention_kvcache_allocator(const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights, int qdim, int max_seqlen_hint, int use_kvcache_allocator)
{
    ncnn::Layer* reference = ncnn::create_layer_naive("MultiHeadAttention");
    ncnn::Layer* op = ncnn::create_layer_cpu("MultiHeadAttention");
    if (!reference || !op)
    {
        delete reference;
        delete op;
        return -1;
    }

    reference->load_param(pd);
    reference->load_model(ncnn::ModelBinFromMatArray(weights.data()));
    op->load_param(pd);
    op->load_model(ncnn::ModelBinFromMatArray(weights.data()));

    ncnn::UnlockedPoolAllocator kvcache_allocator;
    ncnn::Option reference_opt;
    ncnn::Option opt;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.kvcache_allocator = use_kvcache_allocator ? &kvcache_allocator : 0;
    opt.kvcache_max_seqlen_hint = max_seqlen_hint;

    int ret = reference->create_pipeline(reference_opt);
    if (ret == 0)
        ret = op->create_pipeline(opt);

    ncnn::Mat reference_key;
    ncnn::Mat reference_value;
    ncnn::Mat key_cache;
    ncnn::Mat value_cache;
    const int append_lengths[] = {15, 2, 1};
    void* key_data = 0;
    void* value_data = 0;

    for (int i = 0; ret == 0 && i < 3; i++)
    {
        ncnn::Mat q = RandomMat(qdim, append_lengths[i]);

        std::vector<ncnn::Mat> reference_bottoms(3);
        reference_bottoms[0] = q;
        reference_bottoms[1] = reference_key;
        reference_bottoms[2] = reference_value;
        reference_key.release();
        reference_value.release();

        std::vector<ncnn::Mat> reference_tops(3);
        ret = reference->forward(reference_bottoms, reference_tops, reference_opt);
        if (ret != 0)
            break;

        std::vector<ncnn::Mat> bottoms(3);
        bottoms[0] = q;
        bottoms[1] = key_cache;
        bottoms[2] = value_cache;
        key_cache.release();
        value_cache.release();

        std::vector<ncnn::Mat> tops(3);
        ret = op->forward(bottoms, tops, opt);
        if (ret != 0)
            break;

        if (CompareMat(reference_tops[0], tops[0], 0.001) != 0)
            ret = -1;
        if (tops[1].allocator != opt.kvcache_allocator || tops[2].allocator != opt.kvcache_allocator)
            ret = -1;

        if (i == 0 || (i == 1 && max_seqlen_hint == 0))
        {
            if (i == 1 && (tops[1].data == key_data || tops[2].data == value_data))
                ret = -1;
            key_data = tops[1].data;
            value_data = tops[2].data;
        }
        if (tops[1].data != key_data || tops[2].data != value_data)
            ret = -1;

        reference_key = reference_tops[1];
        reference_value = reference_tops[2];
        reference_tops[1].release();
        reference_tops[2].release();

        key_cache = tops[1];
        value_cache = tops[2];
        tops[1].release();
        tops[2].release();
    }

    reference->destroy_pipeline(reference_opt);
    op->destroy_pipeline(opt);
    delete reference;
    delete op;

    if (ret != 0)
        fprintf(stderr, "test_multiheadattention_kvcache_allocator failed ret=%d\n", ret);

    return ret;
}

static int test_multiheadattention_kvcache_extractor(int cross)
{
    const char* param = cross ? "7767517\n"
                        "4 7\n"
                        "Input q_input 0 1 q\n"
                        "Input k_input 0 1 k\n"
                        "Input cache_input 0 2 past_k past_v\n"
                        "MultiHeadAttention mha 4 3 q k past_k past_v out out_k out_v 0=32 1=4 2=1024 7=1\n"
                        : "7767517\n"
                        "3 6\n"
                        "Input q_input 0 1 q\n"
                        "Input cache_input 0 2 past_k past_v\n"
                        "MultiHeadAttention mha 3 3 q past_k past_v out out_k out_v 0=32 1=4 2=1024 7=1\n";

    // identity projections except for v = -x
    std::vector<float> weights(4 * (1 + 1024 + 32), 0.f);
    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 32; j++)
            weights[i * (1 + 1024 + 32) + 1 + j * 32 + j] = i == 2 ? -1.f : 1.f;
    }

#if __BIG_ENDIAN__
    for (size_t i = 0; i < weights.size(); i++)
        ncnn::swap_endianness_32(&weights[i]);
#endif

    ncnn::Net net;
    net.opt.num_threads = 2;
    net.opt.use_vulkan_compute = false;
    net.opt.use_packing_layout = true;
    net.opt.use_fp16_storage = false;
    if (net.load_param_mem(param) != 0)
        return -1;
    net.load_model((const unsigned char*)weights.data());

    ncnn::UnlockedPoolAllocator allocator;
    ncnn::Mat key;
    ncnn::Mat value;
    ncnn::Mat x = RandomMat(32, cross ? 7 : 3);
    for (int i = 0; i < 3; i++)
    {
        ncnn::Extractor ex = net.create_extractor();
        ex.set_kvcache_max_seqlen_hint(32);
        if (i == 2)
            ex.set_kvcache_allocator(&allocator);

        ex.input("q", cross ? RandomMat(32, 1) : x.row_range(i, 1));
        if (cross)
        {
            // later encoder inputs must not replace the cached projections
            ex.input("k", i == 0 ? x : RandomMat(32, 7));
        }
        if (i > 0)
        {
            ex.input("past_k", key);
            ex.input("past_v", value);
        }

        const void* key_data = key.data;
        const void* value_data = value.data;
        if (ex.extract("out_k", key) != 0 || ex.extract("out_v", value) != 0)
            return -1;
        if (i == 1 && (key.data != key_data || value.data != value_data))
            return -1;
        if (i == 2 && (key.allocator != &allocator || value.allocator != &allocator))
            return -1;

        const int seqlen = cross ? 7 : i + 1;
        ncnn::Mat expected_key(8, seqlen, 4);
        ncnn::Mat expected_value(8, seqlen, 4);
        for (int q = 0; q < 4; q++)
        {
            ncnn::Mat k = expected_key.channel(q);
            ncnn::Mat v = expected_value.channel(q);
            for (int j = 0; j < seqlen; j++)
            {
                for (int d = 0; d < 8; d++)
                {
                    k.row(j)[d] = x.row(j)[q * 8 + d];
                    v.row(j)[d] = -x.row(j)[q * 8 + d];
                }
            }
        }
        if (CompareMat(expected_key, key, 0.001f) != 0 || CompareMat(expected_value, value, 0.001f) != 0)
            return -1;
    }

    return 0;
}

static int test_multiheadattention_kvcache_allocator()
{
    const int qdim = 12;
    const int embed_dim = 16;
    const int num_heads = 4;

    ncnn::ParamDict pd;
    pd.set(0, embed_dim);
    pd.set(1, num_heads);
    pd.set(2, embed_dim * qdim);
    pd.set(3, qdim);
    pd.set(4, qdim);
    pd.set(6, 0.7f / sqrtf(embed_dim / num_heads));
    pd.set(7, 1); // kv_cache

    std::vector<ncnn::Mat> weights(8);
    weights[0] = RandomMat(embed_dim * qdim);
    weights[1] = RandomMat(embed_dim);
    weights[2] = RandomMat(embed_dim * qdim);
    weights[3] = RandomMat(embed_dim);
    weights[4] = RandomMat(embed_dim * qdim);
    weights[5] = RandomMat(embed_dim);
    weights[6] = RandomMat(qdim * embed_dim);
    weights[7] = RandomMat(qdim);

    return 0
           || test_multiheadattention_kvcache_allocator(pd, weights, qdim, 0, 0)
           || test_multiheadattention_kvcache_allocator(pd, weights, qdim, 32, 0)
           || test_multiheadattention_kvcache_allocator(pd, weights, qdim, 0, 1)
           || test_multiheadattention_kvcache_allocator(pd, weights, qdim, 32, 1);
}

#if NCNN_VULKAN
static int test_multiheadattention_vulkan_kvcache_allocator()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev)
        return 0;

    const int qdim = 12;
    const int embed_dim = 16;
    const int num_heads = 4;

    ncnn::ParamDict pd;
    pd.set(0, embed_dim);
    pd.set(1, num_heads);
    pd.set(2, embed_dim * qdim);
    pd.set(3, qdim);
    pd.set(4, qdim);
    pd.set(6, 0.7f / sqrtf(embed_dim / num_heads));
    pd.set(7, 1); // kv_cache

    std::vector<ncnn::Mat> weights(8);
    weights[0] = RandomMat(embed_dim * qdim);
    weights[1] = RandomMat(embed_dim);
    weights[2] = RandomMat(embed_dim * qdim);
    weights[3] = RandomMat(embed_dim);
    weights[4] = RandomMat(embed_dim * qdim);
    weights[5] = RandomMat(embed_dim);
    weights[6] = RandomMat(qdim * embed_dim);
    weights[7] = RandomMat(qdim);

    ncnn::VkBlobAllocator blob_vkallocator(vkdev);
    ncnn::VkBlobAllocator kvcache_vkallocator(vkdev);
    ncnn::VkStagingAllocator staging_vkallocator(vkdev);
    ncnn::VkWeightAllocator weight_vkallocator(vkdev);
    ncnn::VkWeightStagingAllocator weight_staging_vkallocator(vkdev);

    ncnn::Layer* reference = ncnn::create_layer_naive("MultiHeadAttention");
    ncnn::Layer* op = ncnn::create_layer_vulkan("MultiHeadAttention");
    if (!reference || !op)
    {
        delete reference;
        delete op;
        return -1;
    }

    ncnn::Option reference_opt;
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.blob_vkallocator = &blob_vkallocator;
    opt.workspace_vkallocator = &blob_vkallocator;
    opt.staging_vkallocator = &staging_vkallocator;
    opt.kvcache_vkallocator = &kvcache_vkallocator;
    opt.kvcache_max_seqlen_hint = 0;

    reference->load_param(pd);
    reference->load_model(ncnn::ModelBinFromMatArray(weights.data()));
    op->vkdev = vkdev;
    op->load_param(pd);
    op->load_model(ncnn::ModelBinFromMatArray(weights.data()));

    int ret = reference->create_pipeline(reference_opt);
    if (ret == 0)
        ret = op->create_pipeline(opt);
    if (ret == 0)
    {
        ncnn::VkTransfer upload_cmd(vkdev);
        ncnn::Option upload_opt = opt;
        upload_opt.blob_vkallocator = &weight_vkallocator;
        upload_opt.workspace_vkallocator = &weight_vkallocator;
        upload_opt.staging_vkallocator = &weight_staging_vkallocator;
        op->upload_model(upload_cmd, upload_opt);
        ret = upload_cmd.submit_and_wait();
    }

    ncnn::Mat reference_key;
    ncnn::Mat reference_value;
    ncnn::VkMat key_cache;
    ncnn::VkMat value_cache;
    const int append_lengths[] = {15, 2, 1};
    ncnn::VkBufferMemory* key_data = 0;
    ncnn::VkBufferMemory* value_data = 0;

    for (int i = 0; ret == 0 && i < 3; i++)
    {
        ncnn::Mat q = RandomMat(qdim, append_lengths[i]);

        std::vector<ncnn::Mat> reference_bottoms(3);
        reference_bottoms[0] = q;
        reference_bottoms[1] = reference_key;
        reference_bottoms[2] = reference_value;
        reference_key.release();
        reference_value.release();
        std::vector<ncnn::Mat> reference_tops(3);
        ret = reference->forward(reference_bottoms, reference_tops, reference_opt);
        if (ret != 0)
            break;

        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat q_gpu;
        cmd.record_clone(q, q_gpu, opt);
        std::vector<ncnn::VkMat> bottoms(3);
        bottoms[0] = q_gpu;
        bottoms[1] = key_cache;
        bottoms[2] = value_cache;
        key_cache.release();
        value_cache.release();

        std::vector<ncnn::VkMat> tops(3);
        ret = op->forward(bottoms, tops, cmd, opt);

        ncnn::Mat output;
        if (ret == 0)
            cmd.record_clone(tops[0], output, opt);
        if (ret == 0)
            ret = cmd.submit_and_wait();
        if (ret != 0)
            break;

        if (CompareMat(reference_tops[0], output, 0.005f) != 0)
            ret = -1;
        if (tops[1].allocator != &kvcache_vkallocator || tops[2].allocator != &kvcache_vkallocator)
            ret = -1;

        if (i == 0)
        {
            key_data = tops[1].data;
            value_data = tops[2].data;
        }
        if (i == 1)
        {
            if (tops[1].data == key_data || tops[2].data == value_data)
                ret = -1;

            key_data = tops[1].data;
            value_data = tops[2].data;
        }
        if (i == 2 && (tops[1].data != key_data || tops[2].data != value_data))
            ret = -1;

        reference_key = reference_tops[1];
        reference_value = reference_tops[2];
        reference_tops[1].release();
        reference_tops[2].release();

        key_cache = tops[1];
        value_cache = tops[2];
        tops[1].release();
        tops[2].release();
    }

    reference->destroy_pipeline(reference_opt);
    op->destroy_pipeline(opt);
    delete reference;
    delete op;
    if (ret != 0)
        fprintf(stderr, "test_multiheadattention_vulkan_kvcache_allocator failed ret=%d\n", ret);

    return ret;
}
#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_multiheadattention_kvcache_extractor(0)
           || test_multiheadattention_kvcache_extractor(1)
           || test_multiheadattention_kvcache_allocator()
#if NCNN_VULKAN
           || test_multiheadattention_vulkan_kvcache_allocator()
#endif
           ;
}
