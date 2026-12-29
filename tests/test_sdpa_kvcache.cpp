// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static ncnn::Mat expand_sdpa_mask(ncnn::Mat mask, int src_seqlen, int dst_seqlen)
{
    // a vector of length dst_seqlen applies across keys even for square attention
    if (mask.dims == 1 && mask.w != dst_seqlen)
        mask = mask.reshape(1, src_seqlen);

    ncnn::Mat expanded_mask(dst_seqlen, src_seqlen, mask.c);
    for (int q = 0; q < mask.c; q++)
    {
        const ncnn::Mat m = mask.c > 1 ? mask.channel(q) : mask;
        ncnn::Mat out = expanded_mask.channel(q);
        for (int y = 0; y < src_seqlen; y++)
        {
            const float* ptr = m.row(m.h == 1 ? 0 : y);
            float* outptr = out.row(y);
            for (int x = 0; x < dst_seqlen; x++)
                outptr[x] = ptr[m.w == 1 ? 0 : x];
        }
    }

    return expanded_mask;
}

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
    as[3] = expand_sdpa_mask(mask, src_seqlen, dst_seqlen);

    const int typeindex = ncnn::layer_to_index("SDPA");
    std::vector<ncnn::Mat> expected;
    int ret = test_layer_naive(typeindex, pd, weights, as, 1, expected, 0);

    as[3] = mask;
    std::vector<ncnn::Mat> actual;
    if (ret == 0)
        ret = test_layer_naive(typeindex, pd, weights, as, 1, actual, 0);
    if (ret == 0)
        ret = CompareMat(expected, actual, int8_scale_term ? 0.01f : 0.001f);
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
           || test_sdpa_mask(RandomMat(17), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(4), 4, 17, int8_scale_term)
           || test_sdpa_mask(RandomMat(4), 4, 4, int8_scale_term);
}

static int test_sdpa_kvcache(int head_dim, int value_dim, int num_heads, int num_kv_heads, int mask_type, int storage_type, int num_threads = 1, int use_packing_layout = 1, int prefill_seqlen = 13)
{
    ncnn::Layer* reference = ncnn::create_layer_naive("SDPA");
    ncnn::Layer* op = ncnn::create_layer_cpu("SDPA");
    if (!reference || !op)
    {
        delete reference;
        delete op;
        return -1;
    }

    if ((storage_type == 1 && !op->support_bf16_storage) || (storage_type == 3 && !op->support_fp16_storage))
    {
        delete reference;
        delete op;
        return 0;
    }

    ncnn::ParamDict pd;
    pd.set(5, mask_type != 0);
    pd.set(7, 1); // kv_cache
#if NCNN_INT8
    pd.set(18, storage_type == 2 ? 2 : 0); // int8_scale_term
#endif
    reference->load_param(pd);
    reference->load_model(ncnn::ModelBinFromMatArray(0));
    op->load_param(pd);
    op->load_model(ncnn::ModelBinFromMatArray(0));

    ncnn::Option reference_opt;
    reference_opt.num_threads = 1;
    ncnn::Option opt;
    opt.num_threads = num_threads;
    opt.use_packing_layout = use_packing_layout;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = storage_type == 3;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = storage_type == 1;
    opt.kvcache_max_seqlen_hint = 32;

    int ret = reference->create_pipeline(reference_opt);
    if (ret == 0)
        ret = op->create_pipeline(opt);

    ncnn::Mat reference_key;
    ncnn::Mat reference_value;
    ncnn::Mat key_cache;
    ncnn::Mat value_cache;
    const int append_lengths[] = {prefill_seqlen, 1, 1, 1, 1, 5, 17, 3, 1, 2, 4};
    const int append_count = sizeof(append_lengths) / sizeof(append_lengths[0]);

    for (int i = 0; ret == 0 && i < append_count; i++)
    {
        if (i == 7)
        {
            // reject a suffix and resume inside the last panel
            reference_key.h -= 4;
            reference_value.h -= 4;
            key_cache.h -= 4;
            value_cache.h -= 4;
        }

        const int cur_seqlen = append_lengths[i];
        const int src_seqlen = std::min(cur_seqlen, mask_type >= 4 ? 35 : 13);
        const int dst_seqlen = reference_key.h + cur_seqlen;
        ncnn::Mat reference_query = RandomMat(head_dim, src_seqlen, num_heads);
        ncnn::Mat reference_key_current = RandomMat(head_dim, cur_seqlen, num_kv_heads);
        ncnn::Mat reference_value_current = RandomMat(value_dim, cur_seqlen, num_kv_heads);

        // 1-3 full masks, 4-5 shared rows, 6-8 constant rows, 9-10 vectors
        ncnn::Mat reference_mask;
        if (mask_type == 1)
            reference_mask = RandomMat(dst_seqlen, src_seqlen);
        else if (mask_type == 2)
            reference_mask = RandomMat(dst_seqlen, src_seqlen, 1);
        else if (mask_type == 3)
            reference_mask = RandomMat(dst_seqlen, src_seqlen, num_heads);
        else if (mask_type == 4)
            reference_mask = RandomMat(dst_seqlen, 1);
        else if (mask_type == 5)
            reference_mask = RandomMat(dst_seqlen, 1, num_heads);
        else if (mask_type == 6)
            reference_mask = RandomMat(1, src_seqlen);
        else if (mask_type == 7)
            reference_mask = RandomMat(1, src_seqlen, num_heads);
        else if (mask_type == 8)
            reference_mask = RandomMat(1, 1);
        else if (mask_type == 9)
            reference_mask = RandomMat(dst_seqlen);
        else if (mask_type == 10)
            reference_mask = RandomMat(src_seqlen);

        ncnn::Mat query = reference_query;
        ncnn::Mat key = reference_key_current;
        ncnn::Mat value = reference_value_current;
        ncnn::Mat mask = reference_mask;
#if NCNN_BF16
        if (storage_type == 1)
        {
            ncnn::Mat query_bf16;
            ncnn::Mat key_bf16;
            ncnn::Mat value_bf16;
            ncnn::Mat mask_bf16;
            ncnn::cast_float32_to_bfloat16(reference_query, query_bf16, reference_opt);
            ncnn::cast_float32_to_bfloat16(reference_key_current, key_bf16, reference_opt);
            ncnn::cast_float32_to_bfloat16(reference_value_current, value_bf16, reference_opt);
            if (mask_type)
                ncnn::cast_float32_to_bfloat16(reference_mask, mask_bf16, reference_opt);
            ncnn::cast_bfloat16_to_float32(query_bf16, reference_query, reference_opt);
            ncnn::cast_bfloat16_to_float32(key_bf16, reference_key_current, reference_opt);
            ncnn::cast_bfloat16_to_float32(value_bf16, reference_value_current, reference_opt);
            if (mask_type)
                ncnn::cast_bfloat16_to_float32(mask_bf16, reference_mask, reference_opt);
            query = query_bf16;
            key = key_bf16;
            value = value_bf16;
            mask = mask_bf16;
        }
#endif // NCNN_BF16
        if (storage_type == 3)
        {
            ncnn::Mat query_fp16;
            ncnn::Mat key_fp16;
            ncnn::Mat value_fp16;
            ncnn::Mat mask_fp16;
            ncnn::cast_float32_to_float16(reference_query, query_fp16, reference_opt);
            ncnn::cast_float32_to_float16(reference_key_current, key_fp16, reference_opt);
            ncnn::cast_float32_to_float16(reference_value_current, value_fp16, reference_opt);
            if (mask_type)
                ncnn::cast_float32_to_float16(reference_mask, mask_fp16, reference_opt);
            ncnn::cast_float16_to_float32(query_fp16, reference_query, reference_opt);
            ncnn::cast_float16_to_float32(key_fp16, reference_key_current, reference_opt);
            ncnn::cast_float16_to_float32(value_fp16, reference_value_current, reference_opt);
            if (mask_type)
                ncnn::cast_float16_to_float32(mask_fp16, reference_mask, reference_opt);
            query = query_fp16;
            key = key_fp16;
            value = value_fp16;
            mask = mask_fp16;
        }

        if (mask_type >= 4)
            reference_mask = expand_sdpa_mask(reference_mask, src_seqlen, dst_seqlen);

        std::vector<ncnn::Mat> reference_bottoms;
        reference_bottoms.push_back(reference_query);
        reference_bottoms.push_back(reference_key_current);
        reference_bottoms.push_back(reference_value_current);
        if (mask_type)
            reference_bottoms.push_back(reference_mask);
        reference_bottoms.push_back(reference_key);
        reference_bottoms.push_back(reference_value);
        reference_key.release();
        reference_value.release();

        std::vector<ncnn::Mat> reference_tops(3);
        ret = reference->forward(reference_bottoms, reference_tops, reference_opt);
        if (ret != 0)
            break;

        std::vector<ncnn::Mat> bottoms;
        bottoms.push_back(query);
        bottoms.push_back(key);
        bottoms.push_back(value);
        if (mask_type)
            bottoms.push_back(mask);
        bottoms.push_back(key_cache);
        bottoms.push_back(value_cache);
        key_cache.release();
        value_cache.release();

        std::vector<ncnn::Mat> tops(3);
        ret = op->forward(bottoms, tops, opt);
        if (ret != 0)
            break;

        if (CompareMat(reference_tops[0], tops[0], storage_type == 0 ? 0.001f : 0.01f) != 0)
            ret = -1;
        if (tops[1].empty() || tops[2].empty() || tops[1].h != dst_seqlen || tops[2].h != dst_seqlen)
            ret = -1;

        if (!use_packing_layout && ret == 0)
        {
            for (int q = 0; q < num_kv_heads; q++)
            {
                if (memcmp(tops[1].channel(q).row<unsigned char>(dst_seqlen - cur_seqlen), key.channel(q), (size_t)cur_seqlen * head_dim * key.elemsize) != 0)
                    ret = -1;
                if (memcmp(tops[2].channel(q).row<unsigned char>(dst_seqlen - cur_seqlen), value.channel(q), (size_t)cur_seqlen * value_dim * value.elemsize) != 0)
                    ret = -1;
            }
        }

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
        fprintf(stderr, "test_sdpa_kvcache failed head_dim=%d value_dim=%d num_heads=%d num_kv_heads=%d mask_type=%d storage_type=%d packing=%d prefill=%d\n", head_dim, value_dim, num_heads, num_kv_heads, mask_type, storage_type, use_packing_layout, prefill_seqlen);

    return ret;
}

static int test_sdpa_gqa()
{
    // two query heads share a kv head during decode
    for (int packing = 0; packing < 2; packing++)
    {
        if (test_sdpa_kvcache(17, 13, 2, 1, 3, 0, 1, packing, 37)
                || test_sdpa_kvcache(17, 13, 2, 1, 3, 3, 1, packing, 37))
            return -1;

#if NCNN_BF16
        // odd bf16 row stride for decode and short appends
        for (int num_heads = 2; num_heads <= 16; num_heads *= 2)
        {
            if (test_sdpa_kvcache(17, 13, num_heads, 1, 3, 1, 1, packing, 37))
                return -1;
        }

        // exercise the full qk and pv loops with multiple groups
        if (test_sdpa_kvcache(64, 80, 8, 4, 1, 1, 4, packing, 261))
            return -1;
#endif // NCNN_BF16
    }

    return 0;
}

static int test_sdpa_0()
{
    return 0
           || test_sdpa_kvcache(32, 20, 8, 8, 0, 0)
           || test_sdpa_kvcache(19, 33, 2, 1, 3, 0, 4, 0, 261)
           || test_sdpa_kvcache(17, 65, 5, 1, 3, 0, 4, 1, 137)
           || test_sdpa_kvcache(37, 29, 15, 3, 1, 0, 4)
           || test_sdpa_kvcache(37, 29, 15, 3, 2, 0, 4)
           || test_sdpa_kvcache(63, 47, 31, 1, 3, 0, 4)
           || test_sdpa_kvcache(64, 64, 16, 1, 0, 0)
#if __arm__ || __aarch64__ || __i386__ || __x86_64__ || defined(_M_ARM) || defined(_M_ARM64) || defined(_M_IX86) || defined(_M_X64)
           // one mask row shared across queries or one per head
           || test_sdpa_kvcache(17, 65, 2, 2, 4, 0, 1, 0, 137)
           || test_sdpa_kvcache(17, 65, 5, 1, 5, 0, 1, 1, 137)
           // per-query and scalar offsets
           || test_sdpa_kvcache(17, 13, 2, 2, 6, 0)
           || test_sdpa_kvcache(17, 13, 5, 1, 7, 0)
           || test_sdpa_kvcache(17, 65, 1, 1, 8, 0, 1, 1, 137)
           // one-dimensional key and query masks
           || test_sdpa_kvcache(17, 13, 5, 1, 9, 0)
           || test_sdpa_kvcache(17, 13, 5, 1, 10, 0, 1, 0, 17)
           || test_sdpa_kvcache(17, 13, 5, 1, 10, 0)
           // per-head masks with multiple kv heads
           || test_sdpa_kvcache(17, 13, 10, 2, 5, 0, 4, 0)
           || test_sdpa_kvcache(17, 13, 10, 2, 3, 0, 4, 0)
#if NCNN_BF16
           || test_sdpa_kvcache(17, 13, 5, 1, 5, 1, 1, 1, 37)
           || test_sdpa_kvcache(17, 13, 10, 2, 3, 1, 4, 0)
           || test_sdpa_kvcache(17, 13, 5, 1, 9, 1, 1, 0)
           || test_sdpa_kvcache(17, 13, 5, 1, 10, 1)
#endif
           || test_sdpa_kvcache(17, 13, 5, 1, 7, 3)
#endif
#if NCNN_BF16
           || test_sdpa_kvcache(19, 33, 2, 1, 3, 1, 4, 0, 261)
           || test_sdpa_kvcache(17, 65, 5, 1, 3, 1, 4, 1, 137)
           || test_sdpa_kvcache(37, 29, 15, 3, 1, 1)
           || test_sdpa_kvcache(37, 29, 15, 3, 2, 1)
           || test_sdpa_kvcache(63, 47, 31, 1, 3, 1, 4)
#endif // NCNN_BF16
           || test_sdpa_kvcache(19, 33, 2, 1, 3, 3, 4, 0, 261)
           || test_sdpa_kvcache(17, 65, 5, 1, 3, 3, 4, 1, 137)
           || test_sdpa_kvcache(37, 29, 15, 3, 1, 3)
           || test_sdpa_kvcache(37, 29, 15, 3, 2, 3)
           || test_sdpa_kvcache(63, 47, 31, 1, 3, 3, 4)
#if NCNN_INT8
           || test_sdpa_kvcache(32, 20, 8, 8, 0, 2)
           || test_sdpa_kvcache(37, 29, 15, 3, 1, 2)
           || test_sdpa_kvcache(37, 29, 15, 3, 2, 2)
#endif // NCNN_INT8
           ;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_sdpa_0()
           || test_sdpa_gqa()
           || test_sdpa_mask(0)
#if NCNN_INT8
           || test_sdpa_mask(2)
#endif // NCNN_INT8
           ;
}
