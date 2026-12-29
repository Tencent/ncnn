// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <float.h>

#if NCNN_VULKAN
#include "gpu.h"
#endif // NCNN_VULKAN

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
           || test_sdpa(RandomMat(28, 17, 15), RandomMat(28, 32, 5), RandomMat(11, 32, 5), 1, -0.4f);
}

#if NCNN_VULKAN
static int test_sdpa_decode_lowest_mask_case(int embed_dim, int out_embed_dim, int dst_seqlen, const ncnn::Option& opt)
{
    const int num_heads = 16;
    const int num_kv_heads = 2;

    ncnn::Mat q = RandomMat(embed_dim, 1, num_heads);
    ncnn::Mat k = RandomMat(embed_dim, dst_seqlen, num_kv_heads);
    ncnn::Mat v(out_embed_dim, dst_seqlen, num_kv_heads);
    v.fill(1.f);
    for (int ch = 0; ch < num_kv_heads; ch++)
    {
        ncnn::Mat v_ch = v.channel(ch);
        for (int j = 0; j < dst_seqlen; j++)
        {
            if (j % 64 >= 60)
            {
                float* vptr = v_ch.row(j);
                for (int d = 0; d < out_embed_dim; d++)
                    vptr[d] = 0.f;
            }
        }
    }

    // fully masked row, m stays equal to -FLT_MAX after the first key
    ncnn::Mat mask(dst_seqlen, 1);
    mask.fill(-FLT_MAX);

    ncnn::ParamDict pd;
    pd.set(5, 1);   // attn_mask
    pd.set(6, 0.f); // scale

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(4);
    as[0] = q;
    as[1] = k;
    as[2] = v;
    as[3] = mask;

    int ret = test_layer_opt("SDPA", pd, weights, opt, as, 1, 0.001f, TEST_LAYER_DISABLE_CPU_TESTING);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa_decode_lowest_mask failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d)\n", q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c);
    }

    return ret;
}

static int test_sdpa_decode_lowest_mask()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_subgroup_ops = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    // testutil only runs the gpu test with packing layout enabled, SDPA keeps elempack 1
    opt.use_packing_layout = true;

    const int dst_seqlens[2] = {512, 515};
    for (int i = 0; i < 2; i++)
    {
        // 512 exercises the vec4 loop, 515 also exercises the scalar tail loop
        int ret = test_sdpa_decode_lowest_mask_case(64, 64, dst_seqlens[i], opt);
        if (ret != 0)
            return ret;
    }

    // non-sl-memory wave64 devices need embed_dim >= 4 * subgroup_size to take the decode path
    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    const int subgroup_size = (int)info.subgroup_size();
    if (!info.prefer_shader_local_memory() && subgroup_size > 32)
    {
        for (int i = 0; i < 2; i++)
        {
            int ret = test_sdpa_decode_lowest_mask_case(4 * subgroup_size, 64, dst_seqlens[i], opt);
            if (ret != 0)
                return ret;
        }
    }

    return 0;
}
#endif // NCNN_VULKAN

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

int main()
{
    SRAND(7767517);

    return 0
           || test_sdpa_0()
#if NCNN_INT8
           || test_sdpa_1()
#endif
#if NCNN_VULKAN
           || test_sdpa_decode_lowest_mask()
#endif
           ;
}
