// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <float.h>

static int test_sdpa(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, int mask_type, float scale = 0.f, int flag = 0)
{
    const int src_seqlen = q.h;
    const int dst_seqlen = k.h;

    ncnn::ParamDict pd;
    pd.set(5, mask_type != 0);
    pd.set(6, scale);

    std::vector<ncnn::Mat> weights(0);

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

    float epsilon = 0.001;

    int ret = test_layer("SDPA", pd, weights, as, 1, epsilon, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) mask_type=%d scale=%f\n", q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c, mask_type, scale);
    }

    return ret;
}

// With left padding, a causal mask can hide every key of a query. Check the
// reference directly so an identical error in two backends cannot pass.
static int test_sdpa_masked_rows(int int8_scale_term, int per_head)
{
    const int seqlen = 5;
    const int heads = 2;
    ncnn::Mat query(8, seqlen, heads);
    ncnn::Mat key(8, seqlen, 1);
    ncnn::Mat value(4, seqlen, 1);
    query.fill(0.25f);
    key.fill(0.25f);
    value.fill(1.f);
    for (int j = 0; j < value.w; j++)
        value.row(0)[j] = -1.f;

    ncnn::Mat mask;
    if (per_head)
        mask.create(seqlen, seqlen, heads);
    else
        mask.create(seqlen, seqlen);

    ncnn::Mat expected(4, seqlen, heads);
    for (int q = 0; q < mask.c; q++)
    {
        const int pad = q + 1;
        for (int i = 0; i < seqlen; i++)
        {
            float* mptr = mask.channel(q).row(i);
            for (int j = 0; j < seqlen; j++)
            {
                if (i == seqlen - 1)
                    mptr[j] = -10000.f;
                else if (i == seqlen - 2)
                    mptr[j] = j == 0 ? -FLT_MAX : -INFINITY;
                else
                    mptr[j] = j < pad || j > i ? -INFINITY : 0.f;
            }
        }
    }

    for (int q = 0; q < heads; q++)
    {
        const int pad = per_head ? q + 1 : 1;
        for (int i = 0; i < seqlen; i++)
        {
            // The last two queries see only key 0 and all five keys, respectively.
            float v = i < pad ? 0.f : 1.f;
            if (i == seqlen - 2)
                v = -1.f;
            if (i == seqlen - 1)
                v = 0.6f;

            float* ptr = expected.channel(q).row(i);
            for (int j = 0; j < value.w; j++)
                ptr[j] = v;
        }
    }

    ncnn::ParamDict pd;
    pd.set(5, 1);
    pd.set(18, int8_scale_term);

    std::vector<ncnn::Mat> inputs(4);
    inputs[0] = query;
    inputs[1] = key;
    inputs[2] = value;
    inputs[3] = mask;

    std::vector<ncnn::Mat> outputs;
    const int typeindex = ncnn::layer_to_index("SDPA");
    const std::vector<ncnn::Mat> weights;
    int ret = test_layer_naive(typeindex, pd, weights, inputs, 1, outputs, 0);
    if (ret == 0)
        ret = CompareMat(expected, outputs[0], 0.0001f);

    ncnn::Option opt;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    outputs.clear();
    if (ret == 0)
        ret = test_layer_cpu(typeindex, pd, weights, opt, inputs, 1, outputs, std::vector<ncnn::Mat>(), 0);
    if (ret == 0)
        ret = CompareMat(expected, outputs[0], 0.0001f);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa_masked_rows failed int8_scale_term=%d per_head=%d\n", int8_scale_term, per_head);
        return -1;
    }

    return 0;
}

static int test_sdpa_0()
{
    return 0
           || test_sdpa_masked_rows(0, 0)
           || test_sdpa_masked_rows(0, 1)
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
           || test_sdpa(RandomMat(28, 17, 15), RandomMat(28, 32, 5), RandomMat(11, 32, 5), 1, -0.4f);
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
           || test_sdpa_masked_rows(2, 0)
           || test_sdpa_masked_rows(2, 1)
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

int main()
{
    SRAND(7767517);

#if NCNN_INT8
    return test_sdpa_0() || test_sdpa_1();
#else
    return test_sdpa_0();
#endif
}
