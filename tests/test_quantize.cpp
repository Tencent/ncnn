// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static bool near_round(float v)
{
    float vv = fabs(v - (int)v);

    return vv > 0.45f && vv < 0.55f;
}

static float RandomQuantizeValue(float scale)
{
    float hscale = ncnn::float16_to_float32(ncnn::float32_to_float16(scale));
    float bscale = ncnn::bfloat16_to_float32(ncnn::float32_to_bfloat16(scale));

    float v = RandomFloat();

    float hv = ncnn::float16_to_float32(ncnn::float32_to_float16(v));
    float bv = ncnn::bfloat16_to_float32(ncnn::float32_to_bfloat16(v));

    float v0 = v * scale;
    float hv0 = hv * hscale;
    float hhv0 = ncnn::float16_to_float32(ncnn::float32_to_float16(hv0));
    float bv0 = bv * bscale;

    while (near_round(v0) || near_round(hv0) || near_round(hhv0) || near_round(bv0))
    {
        v = RandomFloat();

        hv = ncnn::float16_to_float32(ncnn::float32_to_float16(v));
        bv = ncnn::bfloat16_to_float32(ncnn::float32_to_bfloat16(v));

        v0 = v * scale;
        hv0 = hv * hscale;
        hhv0 = ncnn::float16_to_float32(ncnn::float32_to_float16(hv0));
        bv0 = bv * bscale;
    }

    return v;
}

static void RandomizeQuantize(ncnn::Mat& m, const ncnn::Mat& scale_data)
{
    if (m.dims == 1)
    {
        float* p = m;
        const float scale = scale_data[0];

        for (int i = 0; i < m.w; i++)
        {
            p[i] = RandomQuantizeValue(scale);
        }
    }

    if (m.dims == 2)
    {
        for (int i = 0; i < m.h; i++)
        {
            float* p = m.row(i);
            const float scale = scale_data.w == 1 ? scale_data[0] : scale_data[i];

            for (int j = 0; j < m.w; j++)
            {
                p[j] = RandomQuantizeValue(scale);
            }
        }
    }

    if (m.dims == 3)
    {
        for (int q = 0; q < m.c; q++)
        {
            float* p = m.channel(q);
            const float scale = scale_data.w == 1 ? scale_data[0] : scale_data[q];

            for (int i = 0; i < m.w * m.h; i++)
            {
                p[i] = RandomQuantizeValue(scale);
            }
        }
    }

    if (m.dims == 4)
    {
        for (int q = 0; q < m.c; q++)
        {
            float* p = m.channel(q);
            const float scale = scale_data.w == 1 ? scale_data[0] : scale_data[q];

            for (int i = 0; i < m.w * m.h * m.d; i++)
            {
                p[i] = RandomQuantizeValue(scale);
            }
        }
    }
}

static int test_quantize(ncnn::Mat a, float scale_low, float scale_high, int flag = 0)
{
    ncnn::Mat scale_data;
    if (scale_low == scale_high)
    {
        scale_data.create(1);
        scale_data[0] = scale_low;
    }
    else
    {
        if (a.dims == 1) scale_data.create(1);
        if (a.dims == 2) scale_data.create(a.h);
        if (a.dims == 3) scale_data.create(a.c);
        if (a.dims == 4) scale_data.create(a.c);
        Randomize(scale_data, scale_low, scale_high);
    }

    RandomizeQuantize(a, scale_data);

    ncnn::ParamDict pd;
    pd.set(0, scale_data.w);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = scale_data;

    int ret = test_layer("Quantize", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_quantize failed a.dims=%d a=(%d %d %d %d) scale_low=%f scale_high=%f\n", a.dims, a.w, a.h, a.d, a.c, scale_low, scale_high);
    }

    return ret;
}

static int test_quantize_0()
{
    return 0
           || test_quantize(RandomMat(5, 7, 24), 100.f, 100.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(5, 7, 24), 120.f, 140.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(7, 9, 12), 100.f, 100.f)
           || test_quantize(RandomMat(7, 9, 12), 120.f, 140.f)
           || test_quantize(RandomMat(3, 5, 13), 100.f, 100.f)
           || test_quantize(RandomMat(3, 5, 13), 120.f, 140.f)
           || test_quantize(RandomMat(3, 3, 256), 100.f, 100.f)
           || test_quantize(RandomMat(3, 3, 256), 120.f, 140.f)
           || test_quantize(RandomMat(3, 3, 255), 100.f, 100.f)
           || test_quantize(RandomMat(3, 3, 255), 120.f, 140.f);
}

static int test_quantize_1()
{
    return 0
           || test_quantize(RandomMat(15, 24), 100.f, 100.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(15, 24), 120.f, 140.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(17, 12), 100.f, 100.f)
           || test_quantize(RandomMat(17, 12), 120.f, 140.f)
           || test_quantize(RandomMat(19, 15), 100.f, 100.f)
           || test_quantize(RandomMat(19, 15), 120.f, 140.f)
           || test_quantize(RandomMat(15, 256), 100.f, 100.f)
           || test_quantize(RandomMat(15, 256), 120.f, 140.f)
           || test_quantize(RandomMat(15, 255), 100.f, 100.f)
           || test_quantize(RandomMat(15, 255), 120.f, 140.f);
}

static int test_quantize_2()
{
    return 0
           || test_quantize(RandomMat(128), 100.f, 100.f)
           || test_quantize(RandomMat(128), 120.f, 140.f)
           || test_quantize(RandomMat(124), 100.f, 100.f)
           || test_quantize(RandomMat(124), 120.f, 140.f)
           || test_quantize(RandomMat(127), 100.f, 100.f)
           || test_quantize(RandomMat(127), 120.f, 140.f)
           || test_quantize(RandomMat(256), 100.f, 100.f)
           || test_quantize(RandomMat(256), 120.f, 140.f)
           || test_quantize(RandomMat(255), 100.f, 100.f)
           || test_quantize(RandomMat(255), 120.f, 140.f);
}

static int test_quantize_3()
{
    return 0
           || test_quantize(RandomMat(5, 3, 2, 24), 100.f, 100.f)
           || test_quantize(RandomMat(5, 3, 2, 24), 120.f, 140.f)
           || test_quantize(RandomMat(3, 5, 3, 13), 100.f, 100.f)
           || test_quantize(RandomMat(3, 5, 3, 13), 120.f, 140.f);
}

static int test_quantize_float2int8_edges()
{
    // exercise both the naive layer and the optimized CPU layer
    ncnn::Mat a(12);
    a[0] = 3e9f;
    a[1] = -3e9f;
    a[2] = NAN;
    a[3] = INFINITY;
    a[4] = -INFINITY;
    a[5] = 126.4f;
    a[6] = 126.6f;
    a[7] = -126.4f;
    a[8] = -126.6f;
    a[9] = 127.f;
    a[10] = -127.f;
    a[11] = 0.f;

    ncnn::Mat scale_data(1);
    scale_data[0] = 1.f;

    ncnn::ParamDict pd;
    pd.set(0, 1);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = scale_data;

    const signed char expected[12] = {127, -127, 0, 127, -127, 126, 127, -126, -127, 127, -127, 0};

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    opt.use_vulkan_compute = false;

    for (int t = 0; t < 2; t++)
    {
        ncnn::Layer* op = t == 0 ? ncnn::create_layer_naive("Quantize") : ncnn::create_layer_cpu("Quantize");
        if (!op)
        {
            fprintf(stderr, "test_quantize_float2int8_edges create layer failed t=%d\n", t);
            return -1;
        }

        op->load_param(pd);
        ncnn::ModelBinFromMatArray mb(weights.data());
        op->load_model(mb);
        op->create_pipeline(opt);

        ncnn::Mat b;
        op->forward(a, b, opt);

        op->destroy_pipeline(opt);
        delete op;

        if (b.empty() || b.w != 12)
        {
            fprintf(stderr, "test_quantize_float2int8_edges output invalid t=%d\n", t);
            return -1;
        }

        const signed char* out = b;
        for (int i = 0; i < 12; i++)
        {
            if (out[i] != expected[i])
            {
                fprintf(stderr, "test_quantize_float2int8_edges failed t=%d i=%d got=%d expected=%d\n", t, i, (int)out[i], (int)expected[i]);
                return -1;
            }
        }
    }

    return 0;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_quantize_3()
           || test_quantize_0()
           || test_quantize_1()
           || test_quantize_2()
           || test_quantize_float2int8_edges();
}
