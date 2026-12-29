// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "net.h"
#include "testutil.h"

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif // NCNN_VULKAN

#include <stdio.h>

static const char sdpa_param[] = "7767517\n"
                                 "5 8\n"
                                 "Input q_input 0 1 q\n"
                                 "Input k_input 0 1 k\n"
                                 "Input v_input 0 1 v\n"
                                 "Input cache_input 0 2 past_k past_v\n"
                                 "SDPA sdpa 5 3 q k v past_k past_v out out_k out_v 7=1\n";

static const char sdpa_mask_param[] = "7767517\n"
                                      "6 9\n"
                                      "Input q_input 0 1 q\n"
                                      "Input k_input 0 1 k\n"
                                      "Input v_input 0 1 v\n"
                                      "Input mask_input 0 1 mask\n"
                                      "Input cache_input 0 2 past_k past_v\n"
                                      "SDPA sdpa 6 3 q k v mask past_k past_v out out_k out_v 5=1 7=1\n";

static const unsigned int empty_model[1] = {0};
static const int append_lengths[] = {13, 1, 1, 1, 1, 5, 17};
static const int append_count = sizeof(append_lengths) / sizeof(append_lengths[0]);

static void fill_sdpa_input(ncnn::Mat& m, float base)
{
    for (int q = 0; q < m.c; q++)
    {
        ncnn::Mat channel = m.channel(q);
        for (int y = 0; y < m.h; y++)
        {
            float* ptr = channel.row(y);
            for (int x = 0; x < m.w; x++)
                ptr[x] = base + q * 0.03f + y * 0.005f + x * 0.001f;
        }
    }
}

static int run_sdpa_step(ncnn::Net& net, ncnn::Mat& output, ncnn::Mat& key_cache, ncnn::Mat& value_cache, int cur_seqlen, int past_seqlen, int step, ncnn::Allocator* kvcache_allocator, int cache_extract_type, int use_bf16_storage = 0, int num_heads = 4, int num_kv_heads = 2, int head_dim = 8, int value_dim = 6, int max_seqlen_hint = 32, int mask_type = 0)
{
    ncnn::Mat query(head_dim, cur_seqlen, num_heads);
    ncnn::Mat key(head_dim, cur_seqlen, num_kv_heads);
    ncnn::Mat value(value_dim, cur_seqlen, num_kv_heads);
    fill_sdpa_input(query, 0.1f + step * 0.17f);
    fill_sdpa_input(key, -0.2f + step * 0.13f);
    fill_sdpa_input(value, 0.3f - step * 0.11f);

#if NCNN_BF16
    if (use_bf16_storage)
    {
        ncnn::Option opt;
        ncnn::Mat query_bf16;
        ncnn::Mat key_bf16;
        ncnn::Mat value_bf16;
        ncnn::cast_float32_to_bfloat16(query, query_bf16, opt);
        ncnn::cast_float32_to_bfloat16(key, key_bf16, opt);
        ncnn::cast_float32_to_bfloat16(value, value_bf16, opt);
        query = query_bf16;
        key = key_bf16;
        value = value_bf16;
    }
#else
    (void)use_bf16_storage;
#endif // NCNN_BF16

    ncnn::Extractor ex = net.create_extractor();
    if (kvcache_allocator)
        ex.set_kvcache_allocator(kvcache_allocator);
    ex.set_kvcache_max_seqlen_hint(max_seqlen_hint);

    ex.input("q", query);
    ex.input("k", key);
    ex.input("v", value);
    ncnn::Mat mask;
    if (mask_type)
    {
        const int dst_seqlen = past_seqlen + cur_seqlen;
        if (mask_type == 1)
            mask.create(dst_seqlen, cur_seqlen);
        else
            mask.create(dst_seqlen, cur_seqlen, num_heads);
        fill_sdpa_input(mask, -0.1f + step * 0.02f);
#if NCNN_BF16
        if (use_bf16_storage)
        {
            ncnn::Option opt;
            ncnn::Mat mask_bf16;
            ncnn::cast_float32_to_bfloat16(mask, mask_bf16, opt);
            mask = mask_bf16;
        }
#endif // NCNN_BF16
        ex.input("mask", mask);
    }
    if (!key_cache.empty())
    {
        ex.input("past_k", key_cache);
        ex.input("past_v", value_cache);
    }

    int ret = ex.extract("out", output);
    if (ret != 0)
        return ret;
    ret = ex.extract("out_k", key_cache, cache_extract_type);
    if (ret != 0)
        return ret;

    return ex.extract("out_v", value_cache, cache_extract_type);
}

static int run_extractor_kvcache(ncnn::Allocator* kvcache_allocator, int cache_extract_type, std::vector<ncnn::Mat>& outputs, int use_bf16_storage = 0, int num_heads = 4, int num_kv_heads = 2, int head_dim = 8, int value_dim = 6, int max_seqlen_hint = 32, int mask_type = 0, int num_threads = 1, int kvcache_allocator_step = 0, int use_local_pool_allocator = 1)
{
    ncnn::Net net;
    net.opt.lightmode = true;
    net.opt.use_local_pool_allocator = use_local_pool_allocator;
    net.opt.use_vulkan_compute = false;
    net.opt.use_bf16_storage = use_bf16_storage;
    if (use_bf16_storage)
    {
        net.opt.use_fp16_packed = false;
        net.opt.use_fp16_storage = false;
        net.opt.use_fp16_arithmetic = false;
    }
    net.opt.num_threads = num_threads;

    if (net.load_param_mem(mask_type ? sdpa_mask_param : sdpa_param) != 0)
        return -1;
    net.load_model((const unsigned char*)empty_model);

    ncnn::Mat key_cache;
    ncnn::Mat value_cache;
    outputs.resize(append_count);
    int past_seqlen = 0;
    int ret = 0;
    for (int i = 0; ret == 0 && i < append_count; i++)
    {
        const void* old_key_data = key_cache.data;
        const void* old_value_data = value_cache.data;
        const int new_seqlen = past_seqlen + append_lengths[i];

        ncnn::Allocator* step_kvcache_allocator = i >= kvcache_allocator_step ? kvcache_allocator : 0;
        const bool old_key_reusable = old_key_data && key_cache.allocator == step_kvcache_allocator;
        const bool old_value_reusable = old_value_data && value_cache.allocator == step_kvcache_allocator;
        ret = run_sdpa_step(net, outputs[i], key_cache, value_cache, append_lengths[i], past_seqlen, i, step_kvcache_allocator, cache_extract_type, use_bf16_storage, num_heads, num_kv_heads, head_dim, value_dim, max_seqlen_hint, mask_type);
        if (ret == 0 && (key_cache.empty() || value_cache.empty()))
            ret = -1;
        if (ret == 0)
        {
            if (step_kvcache_allocator && (key_cache.allocator != step_kvcache_allocator || value_cache.allocator != step_kvcache_allocator))
                ret = -1;
            if (old_key_reusable && new_seqlen <= max_seqlen_hint && key_cache.data != old_key_data)
                ret = -1;
            if (old_value_reusable && new_seqlen <= max_seqlen_hint && value_cache.data != old_value_data)
                ret = -1;
        }

        past_seqlen = new_seqlen;
    }

    key_cache.release();
    value_cache.release();

    return ret;
}

static int test_extractor_kvcache(int use_bf16_storage, int num_heads, int num_kv_heads, int head_dim, int value_dim, int max_seqlen_hint, int mask_type, int num_threads, int kvcache_allocator_step)
{
    std::vector<ncnn::Mat> reference_outputs;
    int ret = run_extractor_kvcache(0, 1, reference_outputs, use_bf16_storage, num_heads, num_kv_heads, head_dim, value_dim, max_seqlen_hint, mask_type, num_threads);

    ncnn::UnlockedPoolAllocator kvcache_allocator;
    std::vector<ncnn::Mat> outputs;
    if (ret == 0)
        ret = run_extractor_kvcache(&kvcache_allocator, 1, outputs, use_bf16_storage, num_heads, num_kv_heads, head_dim, value_dim, max_seqlen_hint, mask_type, num_threads, kvcache_allocator_step);

    const float epsilon = use_bf16_storage ? 0.01f : 0.001f;
    for (int i = 0; ret == 0 && i < (int)outputs.size(); i++)
    {
        if (CompareMat(reference_outputs[i], outputs[i], epsilon) != 0)
        {
            fprintf(stderr, "test_extractor_kvcache failed storage=%d qhead=%d kvhead=%d head_dim=%d value_dim=%d step=%d\n", use_bf16_storage, num_heads, num_kv_heads, head_dim, value_dim, i);
            ret = -1;
        }
    }

    return ret;
}

static int test_extractor_kvcache_extract_type()
{
    std::vector<ncnn::Mat> reference_outputs;
    int ret = run_extractor_kvcache(0, 1, reference_outputs);

    ncnn::UnlockedPoolAllocator kvcache_allocator;
    std::vector<ncnn::Mat> outputs;
    if (ret == 0)
        ret = run_extractor_kvcache(&kvcache_allocator, 0, outputs);

    for (int i = 0; ret == 0 && i < (int)outputs.size(); i++)
    {
        if (CompareMat(reference_outputs[i], outputs[i], 0.001f) != 0)
            ret = -1;
    }

    if (ret != 0)
        fprintf(stderr, "test_extractor_kvcache_extract_type failed ret=%d\n", ret);

    return ret;
}

static int test_extractor_kvcache_ncnn_llm(int use_bf16_storage, int use_local_pool_allocator)
{
    std::vector<ncnn::Mat> reference_outputs;
    int ret = run_extractor_kvcache(0, 1, reference_outputs, use_bf16_storage);

    std::vector<ncnn::Mat> outputs;
    if (ret == 0)
        ret = run_extractor_kvcache(0, 0, outputs, use_bf16_storage, 4, 2, 8, 6, 32, 0, 1, 0, use_local_pool_allocator);

    const float epsilon = use_bf16_storage ? 0.01f : 0.001f;
    for (int i = 0; ret == 0 && i < (int)outputs.size(); i++)
    {
        if (CompareMat(reference_outputs[i], outputs[i], epsilon) != 0)
            ret = -1;
    }

    if (ret != 0)
        fprintf(stderr, "test_extractor_kvcache_ncnn_llm failed storage=%d local_pool=%d ret=%d\n", use_bf16_storage, use_local_pool_allocator, ret);

    return ret;
}

static int test_extractor_kvcache()
{
    return 0
           // no mask, shared mask and per-head mask
           || test_extractor_kvcache(0, 8, 8, 32, 20, 0, 0, 1, 0)
           || test_extractor_kvcache(0, 15, 3, 37, 29, 64, 1, 4, 0)
           || test_extractor_kvcache(0, 31, 1, 63, 47, 32, 3, 4, 0)
           // switch to the session allocator after prefill
           || test_extractor_kvcache(0, 8, 2, 17, 19, 32, 0, 2, 1)
           || test_extractor_kvcache(0, 8, 2, 17, 19, 17, 0, 2, 1)
#if NCNN_BF16
           || test_extractor_kvcache(1, 15, 3, 37, 29, 64, 1, 4, 0)
           || test_extractor_kvcache(1, 31, 1, 63, 47, 32, 3, 4, 0)
#endif // NCNN_BF16
           || test_extractor_kvcache_extract_type()
           || test_extractor_kvcache_ncnn_llm(0, 1)
           || test_extractor_kvcache_ncnn_llm(0, 0)
#if NCNN_BF16
           || test_extractor_kvcache_ncnn_llm(1, 1)
           || test_extractor_kvcache_ncnn_llm(1, 0)
#endif // NCNN_BF16
           ;
}

static int test_clone_kvcache()
{
    // include reserved rows and the partial panel in the copy
    ncnn::Mat cache(7, 32, 2);
    for (size_t i = 0; i < cache.total(); i++)
        cache[i] = (float)i;
    cache.h = 13;

    ncnn::Mat copy = ncnn::clone_kvcache(cache);
    if (copy.empty() || copy.data == cache.data || copy.h != cache.h || copy.cstep != cache.cstep)
        return -1;

    if (memcmp(copy.data, cache.data, cache.total() * cache.elemsize) != 0)
        return -1;

    ncnn::Mat a(4, 3, 2, 2);
    a.channel(0).fill(1.f);
    a.channel(1).fill(2.f);

    ncnn::Mat b = ncnn::clone_kvcache(a);
    if (b.data == a.data || b.cstep != a.cstep)
        return -1;

    return CompareMat(a, b, 0.f);
}

static int test_kvcache_branch(int use_packing_layout, int storage_type)
{
    ncnn::Net net;
    net.opt.use_vulkan_compute = false;
    net.opt.use_packing_layout = use_packing_layout;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = storage_type == 3;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_storage = storage_type == 1;
    net.opt.num_threads = 2;
    if (net.load_param_mem(sdpa_param) != 0)
        return -1;
    net.load_model((const unsigned char*)empty_model);

    const ncnn::Layer* sdpa = net.layers().back();
    if (storage_type == 1 && !sdpa->support_bf16_storage)
        return 0;
    if (storage_type == 3 && !sdpa->support_fp16_storage)
        return 0;

    ncnn::Mat key[2];
    ncnn::Mat value[2];
    ncnn::Mat output;
    if (run_sdpa_step(net, output, key[0], value[0], 13, 0, 0, 0, 0) != 0)
        return -1;

    const int elembits = storage_type == 0 ? 32 : 16;
    if (key[0].elembits() != elembits || value[0].elembits() != elembits)
        return -1;

    key[1] = ncnn::clone_kvcache(key[0]);
    value[1] = ncnn::clone_kvcache(value[0]);
    if (key[1].empty() || value[1].empty() || key[1].data == key[0].data || value[1].data == value[0].data)
        return -1;
    if (key[1].cstep != key[0].cstep || value[1].cstep != value[0].cstep)
        return -1;

    // interleave two continuations and compare with a replay of each branch
    for (int i = 0; i < 2; i++)
    {
        if (run_sdpa_step(net, output, key[i], value[i], 2, 13, 1 + i, 0, 1) != 0)
            return -1;
    }

    for (int i = 0; i < 2; i++)
    {
        ncnn::Mat k;
        ncnn::Mat v;
        ncnn::Mat expected;
        if (run_sdpa_step(net, expected, k, v, 13, 0, 0, 0, 1) != 0
                || run_sdpa_step(net, expected, k, v, 2, 13, 1 + i, 0, 1) != 0
                || run_sdpa_step(net, expected, k, v, 1, 15, 3, 0, 1) != 0
                || run_sdpa_step(net, output, key[i], value[i], 1, 15, 3, 0, 1) != 0
                || CompareMat(expected, output, 0.001f) != 0)
        {
            fprintf(stderr, "test_kvcache_branch failed packing=%d storage_type=%d branch=%d\n", use_packing_layout, storage_type, i);
            return -1;
        }
    }

    return 0;
}

#if NCNN_WEIGHT_QUANT
static int test_kvcache_weight_quant(int use_packing_layout, int storage_type)
{
    const char* param = "7767517\n"
                        "14 19\n"
                        "Input in 0 1 x\n"
                        "Input cache 0 2 past_k past_v\n"
                        "Split split 1 3 x xq xk xv\n"
                        "Gemm q_proj 1 1 xq q0 3=1 5=1 6=1 8=32 9=32 10=-1 18=900\n"
                        "Reshape reshape_q 1 1 q0 q1 0=16 1=2 2=-1\n"
                        "Permute permute_q 1 1 q1 q 0=2\n"
                        "Gemm k_proj 1 1 xk k0 3=1 5=1 6=1 8=16 9=32 10=-1 18=904\n"
                        "Reshape reshape_k 1 1 k0 k 0=16 1=-1 2=1\n"
                        "Gemm v_proj 1 1 xv v0 3=1 5=1 6=1 8=16 9=32 10=-1 18=905\n"
                        "Reshape reshape_v 1 1 v0 v 0=16 1=-1 2=1\n"
                        "SDPA sdpa 5 3 q k v past_k past_v attn out_k out_v 7=1\n"
                        "Permute permute_out 1 1 attn y0 0=2\n"
                        "Reshape reshape_out 1 1 y0 y 0=32 1=-1\n"
                        "Gemm out_proj 1 1 y out 3=1 5=1 6=1 8=32 9=32 10=-1 18=906 23=16 24=16\n";

    // q8_0 query, q4_k key, q6_k value and convrot w4a8 output
    struct
    {
        signed char q[32][32];
        unsigned char q_descales[32][2];
        unsigned char k[16][16];
        float k_descales[16][2];
        unsigned char k_scales[16][2];
        unsigned char v[16][24];
        float v_descales[16];
        signed char v_scales[16][2];
        unsigned char out[32][16];
        float out_descales[32];
        unsigned char out_scales[32][2];
        float codebook[16];
    } weights = {};

    float one = 1.f;
#if __BIG_ENDIAN__
    ncnn::swap_endianness_32(&one);
#endif
    for (int i = 0; i < 32; i++)
    {
        weights.q[i][i] = 1;
        weights.q_descales[i][1] = 0x3c; // fp16 1
        weights.out[i][i / 2] = 1 << (i % 2 * 4);
        weights.out_descales[i] = one;
        weights.out_scales[i][0] = weights.out_scales[i][1] = 0x38; // fp8 1
    }
    weights.codebook[1] = one;
    for (int i = 0; i < 16; i++)
    {
        weights.k[i][i / 2] = 1 << (i % 2 * 4);
        weights.k_descales[i][0] = one;
        weights.k_scales[i][0] = 1;
        weights.v[i][(16 + i) * 6 / 8] = 1 << (i * 6 % 8);
        weights.v_descales[i] = one;
        weights.v_scales[i][0] = weights.v_scales[i][1] = 1;
    }

    ncnn::Net net;
    net.opt.num_threads = 2;
    net.opt.use_vulkan_compute = false;
    net.opt.use_packing_layout = use_packing_layout;
    net.opt.use_int8_inference = true;
    net.opt.use_fp16_storage = storage_type == 3;
    net.opt.use_bf16_storage = storage_type == 1;
    if (net.load_param_mem(param) != 0 || net.load_model((const unsigned char*)&weights) != sizeof(weights))
        return -1;

    // decode across the reserved capacity and compare with the full prefix
    ncnn::Mat x = RandomMat(32, 17);
    ncnn::Mat key;
    ncnn::Mat value;
    for (int len = 15; len <= 17; len++)
    {
        ncnn::Extractor ex = net.create_extractor();
        ex.set_kvcache_max_seqlen_hint(16);
        ex.input("x", x.row_range(key.h, len - key.h));
        if (!key.empty())
        {
            ex.input("past_k", key);
            ex.input("past_v", value);
        }

        const void* key_data = key.data;
        const void* value_data = value.data;
        ncnn::Mat out;
        if (ex.extract("out_k", key, 1) != 0 || ex.extract("out_v", value, 1) != 0 || ex.extract("out", out) != 0)
            return -1;
        if (key.h != len || value.h != len)
            return -1;
        if (len == 15)
            continue;
        if (len == 16 && (key.data != key_data || value.data != value_data))
            return -1;

        ncnn::Extractor ref = net.create_extractor();
        ref.input("x", x.row_range(0, len));
        ncnn::Mat expected;
        if (ref.extract("out", expected) != 0 || CompareMat(expected.row_range(len - 1, 1), out, 0.01f) != 0)
        {
            fprintf(stderr, "test_kvcache_weight_quant failed packing=%d storage_type=%d len=%d\n", use_packing_layout, storage_type, len);
            return -1;
        }
    }

    return 0;
}
#endif // NCNN_WEIGHT_QUANT

static int test_kvcache_allocator_alias()
{
    ncnn::UnlockedPoolAllocator allocator;

    ncnn::Net net;
    net.opt.use_vulkan_compute = false;

    if (net.load_param_mem(sdpa_param) != 0)
        return -1;
    net.load_model((const unsigned char*)empty_model);

    ncnn::Mat query(8, 1, 4);
    ncnn::Mat key(8, 1, 2);
    ncnn::Mat value(6, 1, 2);

    ncnn::Extractor ex = net.create_extractor();
    ex.set_blob_allocator(&allocator);
    ex.set_kvcache_allocator(&allocator);
    ex.input("q", query);
    ex.input("k", key);
    ex.input("v", value);

    ncnn::Mat output;
    int ret = ex.extract("out", output);
    if (ret != -1)
    {
        fprintf(stderr, "test_kvcache_allocator_alias failed ret=%d\n", ret);
        return -1;
    }

    return 0;
}

#if NCNN_BATCH
static int test_kvcache_batch_rejected(int use_kvcache_allocator)
{
    ncnn::Net net;
    net.opt.lightmode = false;
    net.opt.use_vulkan_compute = false;

    if (net.load_param_mem(sdpa_param) != 0)
        return -1;
    net.load_model((const unsigned char*)empty_model);

    ncnn::Mat query;
    ncnn::Mat key;
    ncnn::Mat value;
    query.create(8, 1, 4, 4u, 1, 2);
    key.create(8, 1, 2, 4u, 1, 2);
    value.create(6, 1, 2, 4u, 1, 2);
    query.fill(0.1f);
    key.fill(0.2f);
    value.fill(0.3f);

    ncnn::UnlockedPoolAllocator kvcache_allocator;
    ncnn::Extractor ex = net.create_extractor();
    if (use_kvcache_allocator)
        ex.set_kvcache_allocator(&kvcache_allocator);
    ex.set_kvcache_max_seqlen_hint(16);
    ex.input("q", query);
    ex.input("k", key);
    ex.input("v", value);

    ncnn::Mat output;
    int ret = ex.extract("out", output);
    if (ret != -1)
    {
        fprintf(stderr, "test_kvcache_batch_rejected failed allocator=%d ret=%d\n", use_kvcache_allocator, ret);
        return -1;
    }

    return 0;
}

static int test_kvcache_batch_rejected()
{
    return 0
           || test_kvcache_batch_rejected(0)
           || test_kvcache_batch_rejected(1);
}
#endif // NCNN_BATCH

#if NCNN_VULKAN
static int test_vulkan_extractor_kvcache(int use_fp16_storage, int mask_type, int num_kv_heads)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev)
        return 0;
    if (use_fp16_storage && !vkdev->info.support_fp16_storage())
        return 0;

    ncnn::Net net;
    net.opt.lightmode = false;
    net.opt.use_vulkan_compute = true;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = use_fp16_storage;
    net.opt.use_fp16_arithmetic = false;
    net.set_vulkan_device(vkdev);

    if (net.load_param_mem(mask_type ? sdpa_mask_param : sdpa_param) != 0)
        return -1;
    net.load_model((const unsigned char*)empty_model);

    ncnn::Mat key_cache;
    ncnn::Mat value_cache;
    std::vector<ncnn::Mat> reference_outputs;
    int ret = run_extractor_kvcache(0, 1, reference_outputs, 0, 4, num_kv_heads, 8, 6, 32, mask_type);

    int past_seqlen = 0;
    for (int i = 0; ret == 0 && i < append_count; i++)
    {
        ncnn::Mat output;
        ret = run_sdpa_step(net, output, key_cache, value_cache, append_lengths[i], past_seqlen, i, 0, 1, 0, 4, num_kv_heads, 8, 6, 32, mask_type);
        if (ret == 0 && CompareMat(reference_outputs[i], output, use_fp16_storage ? 0.01f : 0.001f) != 0)
            ret = -1;

        past_seqlen += append_lengths[i];
    }

    if (ret != 0)
        fprintf(stderr, "test_vulkan_extractor_kvcache failed fp16=%d mask=%d kvhead=%d ret=%d\n", use_fp16_storage, mask_type, num_kv_heads, ret);

    return ret;
}

static int run_sdpa_vulkan_step(ncnn::Net& net, ncnn::Mat& output, ncnn::VkMat& key_cache, ncnn::VkMat& value_cache, int cur_seqlen, int step, ncnn::VkAllocator* kvcache_vkallocator, ncnn::VkAllocator* blob_vkallocator, ncnn::VkAllocator* staging_vkallocator)
{
    const ncnn::VulkanDevice* vkdev = net.vulkan_device();

    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    ncnn::Mat query(8, cur_seqlen, 4);
    ncnn::Mat key(8, cur_seqlen, 2);
    ncnn::Mat value(6, cur_seqlen, 2);
    fill_sdpa_input(query, 0.1f + step * 0.17f);
    fill_sdpa_input(key, -0.2f + step * 0.13f);
    fill_sdpa_input(value, 0.3f - step * 0.11f);

    ncnn::VkCompute cmd(vkdev);
    ncnn::VkMat query_gpu;
    ncnn::VkMat key_gpu;
    ncnn::VkMat value_gpu;
    cmd.record_clone(query, query_gpu, opt);
    cmd.record_clone(key, key_gpu, opt);
    cmd.record_clone(value, value_gpu, opt);

    ncnn::Extractor ex = net.create_extractor();
    ex.set_kvcache_vkallocator(kvcache_vkallocator);
    ex.set_kvcache_max_seqlen_hint(0);
    ex.set_blob_vkallocator(blob_vkallocator);
    ex.set_workspace_vkallocator(blob_vkallocator);
    ex.set_staging_vkallocator(staging_vkallocator);
    ex.input("q", query_gpu);
    ex.input("k", key_gpu);
    ex.input("v", value_gpu);
    if (!key_cache.empty())
    {
        ex.input("past_k", key_cache);
        ex.input("past_v", value_cache);
        key_cache.release();
        value_cache.release();
    }

    ncnn::VkMat output_gpu;
    ncnn::VkMat next_key_cache;
    ncnn::VkMat next_value_cache;
    int ret = ex.extract("out", output_gpu, cmd);
    if (ret == 0)
        ret = ex.extract("out_k", next_key_cache, cmd);
    if (ret == 0)
        ret = ex.extract("out_v", next_value_cache, cmd);

    if (ret == 0)
        cmd.record_clone(output_gpu, output, opt);
    if (ret == 0)
        ret = cmd.submit_and_wait();
    if (ret != 0)
        return ret;
    key_cache = next_key_cache;
    value_cache = next_value_cache;

    return 0;
}

static int test_external_vulkan_kvcache()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev)
        return 0;

    ncnn::VkBlobAllocator blob_vkallocator(vkdev);
    ncnn::VkBlobAllocator kvcache_vkallocator(vkdev);
    ncnn::VkStagingAllocator staging_vkallocator(vkdev);

    ncnn::Net net;
    net.opt.lightmode = false;
    net.opt.use_vulkan_compute = true;
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.set_vulkan_device(vkdev);

    int result = net.load_param_mem(sdpa_param);
    if (result == 0)
        net.load_model((const unsigned char*)empty_model);

    if (result == 0)
    {
        ncnn::Mat output;
        ncnn::VkMat key_cache;
        ncnn::VkMat value_cache;
        int ret = run_sdpa_vulkan_step(net, output, key_cache, value_cache, 1, 0, &blob_vkallocator, &blob_vkallocator, &staging_vkallocator);
        if (ret != -1)
        {
            fprintf(stderr, "test_vulkan_kvcache_allocator_alias failed ret=%d\n", ret);
            result = -1;
        }
    }

    std::vector<ncnn::Mat> reference_outputs;
    if (result == 0)
        result = run_extractor_kvcache(0, 1, reference_outputs);

    ncnn::VkMat key_cache;
    ncnn::VkMat value_cache;
    for (int i = 0; result == 0 && i < append_count; i++)
    {
        ncnn::Mat output;
        result = run_sdpa_vulkan_step(net, output, key_cache, value_cache, append_lengths[i], i, &kvcache_vkallocator, &blob_vkallocator, &staging_vkallocator);
        if (result == 0 && CompareMat(reference_outputs[i], output, 0.001f) != 0)
            result = -1;
        if (result == 0 && (key_cache.allocator != &kvcache_vkallocator || value_cache.allocator != &kvcache_vkallocator))
            result = -1;
    }

    key_cache.release();
    value_cache.release();

    if (result != 0)
        fprintf(stderr, "test_external_vulkan_kvcache failed ret=%d\n", result);

    return result;
}

#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_extractor_kvcache()
           || test_clone_kvcache()
           || test_kvcache_branch(0, 0)
           || test_kvcache_branch(1, 0)
#if NCNN_BF16
           || test_kvcache_branch(0, 1)
           || test_kvcache_branch(1, 1)
#endif // NCNN_BF16
#if NCNN_ARM82
           || test_kvcache_branch(0, 3)
           || test_kvcache_branch(1, 3)
#endif // NCNN_ARM82
#if NCNN_WEIGHT_QUANT
           || test_kvcache_weight_quant(0, 0)
           || test_kvcache_weight_quant(1, 0)
#if NCNN_BF16
           || test_kvcache_weight_quant(1, 1)
#endif
#if NCNN_ARM82
           || test_kvcache_weight_quant(1, 3)
#endif
#endif // NCNN_WEIGHT_QUANT
           || test_kvcache_allocator_alias()
#if NCNN_BATCH
           || test_kvcache_batch_rejected()
#endif
#if NCNN_VULKAN
           || test_vulkan_extractor_kvcache(0, 0, 2)
           || test_vulkan_extractor_kvcache(0, 0, 4)
           || test_vulkan_extractor_kvcache(1, 1, 2)
           || test_external_vulkan_kvcache()
#endif
           ;
}
