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

static int test_sdpa_kvcache(const ncnn::Mat& query, const ncnn::Mat& key, const ncnn::Mat& value, const ncnn::Mat& attn_mask, int int8_scale_term, const ncnn::Option& opt)
{
    ncnn::Layer* reference = ncnn::create_layer_naive("SDPA");
    ncnn::Layer* op = ncnn::create_layer_cpu("SDPA");
    if (!reference || !op)
    {
        delete reference;
        delete op;
        return -1;
    }

    if ((opt.use_bf16_storage && !op->support_bf16_storage) || (opt.use_fp16_storage && !op->support_fp16_storage))
    {
        delete reference;
        delete op;
        return 0;
    }

    ncnn::ParamDict pd;
    pd.set(5, !attn_mask.empty());
    pd.set(7, 1); // kv_cache
    pd.set(18, int8_scale_term);

    reference->load_param(pd);
    reference->load_model(ncnn::ModelBinFromMatArray(0));
    op->load_param(pd);
    op->load_model(ncnn::ModelBinFromMatArray(0));

    ncnn::Option reference_opt;
    reference_opt.num_threads = 1;
    int ret = reference->create_pipeline(reference_opt);
    if (ret == 0)
        ret = op->create_pipeline(opt);

    ncnn::Mat reference_key;
    ncnn::Mat reference_value;
    ncnn::Mat key_cache;
    ncnn::Mat value_cache;

    // query length, appended kv length, rejected suffix before the append
    const int steps[][3] = {
        {query.h, key.h, 0},
        {1, 1, 0},
        {1, 1, 0},
        {1, 1, 0},
        {1, 1, 0},
        {5, 5, 0},
        {17, 17, 0},
        // repeat the same append with fewer queries
        {13, 17, 17},
        // resume inside the last panel
        {3, 3, 4},
        {1, 1, 0},
        {2, 2, 0},
        {4, 4, 0}
    };

    for (size_t i = 0; ret == 0 && i < sizeof(steps) / sizeof(steps[0]); i++)
    {
        const int src_seqlen = steps[i][0];
        const int cur_seqlen = steps[i][1];
        const int rejected = steps[i][2];
        reference_key.h -= rejected;
        reference_value.h -= rejected;
        key_cache.h -= rejected;
        value_cache.h -= rejected;

        const int past_seqlen = reference_key.h;
        const int dst_seqlen = past_seqlen + cur_seqlen;

        std::vector<ncnn::Mat> bottoms(3);
        bottoms[0] = i == 0 ? query : RandomMat(query.w, src_seqlen, query.c);
        bottoms[1] = i == 0 ? key : RandomMat(key.w, cur_seqlen, key.c);
        bottoms[2] = i == 0 ? value : RandomMat(value.w, cur_seqlen, value.c);
        if (!attn_mask.empty())
        {
            const int w = attn_mask.w == 1 ? 1 : dst_seqlen;
            const int h = attn_mask.h == 1 ? 1 : src_seqlen;
            if (i == 0)
                bottoms.push_back(attn_mask);
            else if (attn_mask.dims == 1)
                bottoms.push_back(RandomMat(attn_mask.w == key.h ? dst_seqlen : src_seqlen));
            else if (attn_mask.dims == 2)
                bottoms.push_back(RandomMat(w, h));
            else
                bottoms.push_back(RandomMat(w, h, attn_mask.c));
        }

        // round the reference inputs to the same storage precision
        std::vector<ncnn::Mat> reference_bottoms(bottoms.size());
        for (size_t j = 0; j < bottoms.size(); j++)
        {
#if NCNN_BF16
            if (opt.use_bf16_storage)
            {
                ncnn::Mat tmp;
                ncnn::cast_float32_to_bfloat16(bottoms[j], tmp, reference_opt);
                ncnn::cast_bfloat16_to_float32(tmp, reference_bottoms[j], reference_opt);
                bottoms[j] = tmp;
            }
            else
#endif // NCNN_BF16
                if (opt.use_fp16_storage)
                {
                    ncnn::Mat tmp;
                    ncnn::cast_float32_to_float16(bottoms[j], tmp, reference_opt);
                    ncnn::cast_float16_to_float32(tmp, reference_bottoms[j], reference_opt);
                    bottoms[j] = tmp;
                }
                else
                {
                    reference_bottoms[j] = bottoms[j];
                }
        }

        if (!attn_mask.empty() && (attn_mask.dims == 1 || attn_mask.w == 1 || attn_mask.h == 1))
            reference_bottoms[3] = expand_sdpa_mask(reference_bottoms[3], src_seqlen, dst_seqlen);

        reference_bottoms.push_back(reference_key);
        reference_bottoms.push_back(reference_value);
        reference_key.release();
        reference_value.release();

        std::vector<ncnn::Mat> reference_tops(3);
        ret = reference->forward(reference_bottoms, reference_tops, reference_opt);
        if (ret != 0)
            break;

        bottoms.push_back(key_cache);
        bottoms.push_back(value_cache);
        key_cache.release();
        value_cache.release();

        std::vector<ncnn::Mat> tops(3);
        ret = op->forward(bottoms, tops, opt);
        if (ret != 0)
            break;

        const float epsilon = opt.use_bf16_storage || opt.use_fp16_storage || int8_scale_term ? 0.01f : 0.001f;
        if (CompareMat(reference_tops[0], tops[0], epsilon) != 0)
            ret = -1;
        if (tops[1].empty() || tops[2].empty() || tops[1].h != dst_seqlen || tops[2].h != dst_seqlen)
            ret = -1;
        if (tops[1].elembits() != bottoms[1].elembits() || tops[2].elembits() != bottoms[2].elembits())
            ret = -1;

        if (!opt.use_packing_layout && ret == 0)
        {
            for (int q = 0; q < key.c; q++)
            {
                if (memcmp(tops[1].channel(q).row<unsigned char>(past_seqlen), bottoms[1].channel(q), (size_t)cur_seqlen * key.w * bottoms[1].elemsize) != 0)
                    ret = -1;
                if (memcmp(tops[2].channel(q).row<unsigned char>(past_seqlen), bottoms[2].channel(q), (size_t)cur_seqlen * value.w * bottoms[2].elemsize) != 0)
                    ret = -1;
            }
        }

        reference_key = reference_tops[1];
        reference_value = reference_tops[2];
        key_cache = tops[1];
        value_cache = tops[2];
    }

    reference->destroy_pipeline(reference_opt);
    op->destroy_pipeline(opt);
    delete reference;
    delete op;

    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa_kvcache failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) mask=(%d %d %d) int8_scale_term=%d bf16=%d fp16=%d fp16a=%d packing=%d\n", query.w, query.h, query.c, key.w, key.h, key.c, value.w, value.h, value.c, attn_mask.w, attn_mask.h, attn_mask.c, int8_scale_term, opt.use_bf16_storage, opt.use_fp16_storage, opt.use_fp16_arithmetic, opt.use_packing_layout);
    }

    return ret;
}

static int test_sdpa_0(ncnn::Option opt)
{
    opt.num_threads = 4;
    opt.use_packing_layout = false;
    if (test_sdpa_kvcache(RandomMat(19, 13, 2), RandomMat(19, 261, 1), RandomMat(33, 261, 1), RandomMat(261, 13, 2), 0, opt))
        return -1;

    opt.use_packing_layout = true;
    if (test_sdpa_kvcache(RandomMat(17, 13, 5), RandomMat(17, 137, 1), RandomMat(65, 137, 1), RandomMat(137, 13, 5), 0, opt)
            || test_sdpa_kvcache(RandomMat(63, 13, 31), RandomMat(63, 13, 1), RandomMat(47, 13, 1), RandomMat(13, 13, 31), 0, opt))
        return -1;

    if (opt.use_bf16_storage || opt.use_fp16_storage)
        opt.num_threads = 1;

    return 0
           || test_sdpa_kvcache(RandomMat(37, 13, 15), RandomMat(37, 13, 3), RandomMat(29, 13, 3), RandomMat(13, 13), 0, opt)
           || test_sdpa_kvcache(RandomMat(37, 13, 15), RandomMat(37, 13, 3), RandomMat(29, 13, 3), RandomMat(13, 13, 1), 0, opt);
}

static int test_sdpa_gqa(ncnn::Option opt)
{
    for (int packing = 0; packing < 2; packing++)
    {
        opt.use_packing_layout = packing;
        opt.num_threads = 1;

        // multiple key tiles and a partial last panel
        for (int num_heads = 1; num_heads <= 4; num_heads *= 2)
        {
            if (test_sdpa_kvcache(RandomMat(23, 1, num_heads), RandomMat(23, 259, 1), RandomMat(67, 259, 1), RandomMat(259, 1, num_heads), 0, opt))
                return -1;
        }

        // two query heads share a kv head during decode
        if (test_sdpa_kvcache(RandomMat(17, 13, 2), RandomMat(17, 37, 1), RandomMat(13, 37, 1), RandomMat(37, 13, 2), 0, opt))
            return -1;

#if NCNN_BF16
        if (opt.use_bf16_storage)
        {
            // odd bf16 row stride for decode and short appends
            for (int num_heads = 4; num_heads <= 16; num_heads *= 2)
            {
                if (test_sdpa_kvcache(RandomMat(17, 13, num_heads), RandomMat(17, 37, 1), RandomMat(13, 37, 1), RandomMat(37, 13, num_heads), 0, opt))
                    return -1;
            }

            // exercise the full qk and pv loops with multiple groups
            opt.num_threads = 4;
            if (test_sdpa_kvcache(RandomMat(64, 13, 8), RandomMat(64, 261, 4), RandomMat(80, 261, 4), RandomMat(261, 13), 0, opt))
                return -1;
        }
#endif // NCNN_BF16

        // short appends with shared and per-head masks
        opt.num_threads = 4;
        if (test_sdpa_kvcache(RandomMat(64, 3, 16), RandomMat(64, 513, 1), RandomMat(64, 513, 1), RandomMat(513, 3), 0, opt)
                || test_sdpa_kvcache(RandomMat(17, 3, 31), RandomMat(17, 37, 1), RandomMat(13, 37, 1), RandomMat(37, 3, 31), 0, opt)
                || test_sdpa_kvcache(RandomMat(23, 7, 32), RandomMat(23, 259, 2), RandomMat(19, 259, 2), RandomMat(259, 7, 32), 0, opt))
            return -1;
    }

    return 0;
}

static int test_sdpa_mask_tail(int src_seqlen, int dst_seqlen, const ncnn::Option& opt)
{
    ncnn::Mat q(64, src_seqlen, 1);
    ncnn::Mat k(64, dst_seqlen, 1);
    ncnn::Mat v(1, dst_seqlen, 1);
    ncnn::Mat mask(dst_seqlen, src_seqlen);

    // each product would round away if accumulated into the mask
    q.fill(1.f);
    for (int j = 0; j < dst_seqlen; j++)
    {
        const float sign = j % 2 ? 1.f : -1.f;
        k.row_range(j, 1).fill(sign / 512.f);
        v.row(j)[0] = sign;
    }
    for (int i = 0; i < src_seqlen; i++)
    {
        float* mptr = mask.row(i);
        for (int j = 0; j < dst_seqlen; j++)
            mptr[j] = j < dst_seqlen / 2 ? -10000.f : -10001.f;
    }

    return test_sdpa_kvcache(q, k, v, mask, 0, opt);
}

static int test_sdpa_mask(ncnn::Option opt)
{
#if __arm__ || __aarch64__ || __i386__ || __x86_64__ || defined(_M_ARM) || defined(_M_ARM64) || defined(_M_IX86) || defined(_M_X64)
    if (test_sdpa_mask_tail(3, 16, opt) || test_sdpa_mask_tail(7, 15, opt)
            || test_sdpa_mask_tail(4, 17, opt) || test_sdpa_mask_tail(2, 13, opt))
        return -1;

    // shared mask rows and per-query offsets
    if (test_sdpa_kvcache(RandomMat(17, 35, 5), RandomMat(17, 137, 1), RandomMat(65, 137, 1), RandomMat(137, 1, 5), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 13, 2), RandomMat(17, 13, 2), RandomMat(13, 13, 2), RandomMat(1, 13), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 13, 5), RandomMat(17, 13, 1), RandomMat(13, 13, 1), RandomMat(1, 13, 5), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 35, 1), RandomMat(17, 137, 1), RandomMat(65, 137, 1), RandomMat(1, 1), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 35, 5), RandomMat(17, 37, 1), RandomMat(13, 37, 1), RandomMat(37, 1, 5), 0, opt))
        return -1;

    // key and query vectors, a square mask is a key vector
    if (test_sdpa_kvcache(RandomMat(17, 13, 5), RandomMat(17, 13, 1), RandomMat(13, 13, 1), RandomMat(13), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 11, 5), RandomMat(17, 13, 1), RandomMat(13, 13, 1), RandomMat(11), 0, opt))
        return -1;

    opt.use_packing_layout = false;
    if (test_sdpa_mask_tail(3, 16, opt) || test_sdpa_mask_tail(7, 15, opt))
        return -1;

    if (test_sdpa_kvcache(RandomMat(17, 35, 2), RandomMat(17, 137, 2), RandomMat(65, 137, 2), RandomMat(137, 1), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 13, 5), RandomMat(17, 13, 1), RandomMat(13, 13, 1), RandomMat(13), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 17, 5), RandomMat(17, 17, 1), RandomMat(13, 17, 1), RandomMat(17), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 13, 5), RandomMat(17, 17, 1), RandomMat(13, 17, 1), RandomMat(13), 0, opt))
        return -1;

    opt.num_threads = 4;
    if (test_sdpa_kvcache(RandomMat(17, 13, 10), RandomMat(17, 13, 2), RandomMat(13, 13, 2), RandomMat(13, 1, 10), 0, opt)
            || test_sdpa_kvcache(RandomMat(17, 13, 10), RandomMat(17, 13, 2), RandomMat(13, 13, 2), RandomMat(13, 13, 10), 0, opt))
        return -1;
#endif

    return 0;
}

static int test_sdpa_fp16(ncnn::Option opt)
{
    // the maximum moves to a later key tile
    const ncnn::Mat q = RandomMat(128, 257, 1);
    const ncnn::Mat k = RandomMat(128, 257, 1);
    const ncnn::Mat v = RandomMat(128, 257, 1);
    ncnn::Mat mask = RandomMat(257);
    mask.range(0, 128).fill(-10000.f);

    // the dot product and unnormalized output both exceed the fp16 range
    ncnn::Mat q2(64, 33, 1);
    ncnn::Mat k2(64, 129, 1);
    ncnn::Mat v2(64, 129, 1);
    q2.fill(32.f);
    q2.row_range(0, 1).fill(2048.f);
    k2.fill(1.5f);
    k2.row_range(64, 65).fill(2.f);
    v2.fill(1024.f);
    v2.row_range(64, 65).fill(2048.f);

    // small probabilities in later key tiles still contribute to the output
    ncnn::Mat q3(8, 8, 1);
    ncnn::Mat k3(8, 2049, 1);
    ncnn::Mat v3(8, 2049, 1);
    q3.fill(1.f);
    k3.fill(1.f);
    k3.row_range(0, 1).fill(6.f);
    v3.fill(64.f);
    v3.row_range(0, 1).fill(0.f);

    for (int packing = 0; packing < 2; packing++)
    {
        opt.use_packing_layout = packing;
        for (int fp16a = 0; fp16a < 2; fp16a++)
        {
            opt.use_fp16_arithmetic = fp16a;
            opt.num_threads = 1;
            if (test_sdpa_kvcache(q2, k2, v2, ncnn::Mat(), 0, opt)
                    || test_sdpa_kvcache(q3, k3, v3, ncnn::Mat(), 0, opt))
                return -1;

            opt.num_threads = 4;
            if (test_sdpa_kvcache(q, k, v, mask, 0, opt)
                    || test_sdpa_kvcache(RandomMat(65, 21, 3), RandomMat(65, 513, 1), RandomMat(67, 513, 1), RandomMat(513, 21, 3), 0, opt))
                return -1;
        }
    }

    return 0;
}

int main()
{
    SRAND(7767517);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.kvcache_max_seqlen_hint = 32;

    if (test_sdpa_kvcache(RandomMat(32, 13, 8), RandomMat(32, 13, 8), RandomMat(20, 13, 8), ncnn::Mat(), 0, opt)
            || test_sdpa_kvcache(RandomMat(64, 13, 16), RandomMat(64, 13, 1), RandomMat(64, 13, 1), ncnn::Mat(), 0, opt)
            || test_sdpa_0(opt) || test_sdpa_gqa(opt) || test_sdpa_mask(opt))
        return -1;

#if NCNN_INT8
    if (test_sdpa_kvcache(RandomMat(32, 13, 8), RandomMat(32, 13, 8), RandomMat(20, 13, 8), ncnn::Mat(), 2, opt)
            || test_sdpa_kvcache(RandomMat(37, 13, 15), RandomMat(37, 13, 3), RandomMat(29, 13, 3), RandomMat(13, 13), 2, opt)
            || test_sdpa_kvcache(RandomMat(37, 13, 15), RandomMat(37, 13, 3), RandomMat(29, 13, 3), RandomMat(13, 13, 1), 2, opt))
        return -1;
#endif // NCNN_INT8

#if NCNN_BF16
    opt.use_bf16_storage = true;
    if (test_sdpa_0(opt) || test_sdpa_gqa(opt) || test_sdpa_mask(opt))
        return -1;
    opt.use_bf16_storage = false;
#endif // NCNN_BF16

    opt.use_fp16_storage = true;
    return test_sdpa_0(opt) || test_sdpa_gqa(opt) || test_sdpa_mask(opt) || test_sdpa_fp16(opt);
}
