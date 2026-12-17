// Copyright 2024 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_WEIGHT_QUANT
#include "datareader.h"

#include <string.h>
#endif // NCNN_WEIGHT_QUANT

static int test_embed(int words, int num_output, int input_dim, int bias)
{
    ncnn::ParamDict pd;
    pd.set(0, num_output);
    pd.set(1, input_dim);
    pd.set(2, bias);
    pd.set(3, num_output * input_dim);

    std::vector<ncnn::Mat> weights(bias ? 2 : 1);
    weights[0] = RandomMat(num_output * input_dim);
    if (bias)
        weights[1] = RandomMat(num_output);

    ncnn::Mat a(words);
    RandomizeInt(a, 0, input_dim);

    int ret = test_layer("Embed", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_embed failed words=%d num_output=%d input_dim=%d bias=%d\n", words, num_output, input_dim, bias);
    }

    return ret;
}

static int test_embed_0()
{
    return 0
           || test_embed(128, 128, 128, 0)
           || test_embed(128, 128, 128, 1)
           || test_embed(127, 127, 127, 0)
           || test_embed(127, 127, 127, 1)
           || test_embed(124, 124, 124, 0)
           || test_embed(124, 124, 124, 1);
}

#if NCNN_INT8
static int test_embed_int8(int words, int num_output, int input_dim, int bias)
{
    ncnn::ParamDict pd;
    pd.set(0, num_output);
    pd.set(1, input_dim);
    pd.set(2, bias);
    pd.set(3, num_output * input_dim);
    pd.set(18, 2);

    std::vector<ncnn::Mat> weights(bias ? 3 : 2);
    weights[0] = RandomS8Mat(num_output * input_dim);
    if (bias)
    {
        weights[1] = RandomMat(num_output);
        weights[2] = RandomMat(1, 100.f, 200.f);
    }
    else
    {
        weights[1] = RandomMat(1, 100.f, 200.f);
    }

    ncnn::Mat a(words);
    RandomizeInt(a, 0, input_dim);

    int ret = test_layer("Embed", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_embed_int8 failed words=%d num_output=%d input_dim=%d bias=%d\n", words, num_output, input_dim, bias);
    }

    return ret;
}

static int test_embed_1()
{
    return 0
           || test_embed_int8(128, 128, 128, 0)
           || test_embed_int8(128, 128, 128, 1)
           || test_embed_int8(127, 127, 127, 0)
           || test_embed_int8(127, 127, 127, 1)
           || test_embed_int8(124, 124, 124, 0)
           || test_embed_int8(124, 124, 124, 1);
}
#endif // NCNN_INT8

#if NCNN_WEIGHT_QUANT
static int test_embed_q8_0(int bias)
{
    const int num_output = 64;
    const int input_dim = 3;
    const int weight_size = num_output * input_dim;
    const float scales[] = {0.5f, -1.f, 2.f, 0.5f, 0.f, 1.f};

    ncnn::ParamDict pd;
    pd.set(0, num_output);
    pd.set(1, input_dim);
    pd.set(2, bias);
    pd.set(3, weight_size);
    pd.set(18, 900);

    std::vector<ncnn::Mat> weights(bias ? 3 : 2);
    weights[0].create(weight_size, (size_t)1u);
    if (bias)
    {
        weights[1].create(num_output);
        weights[1].fill(0.5f);
    }
    weights.back().create(weight_size / 32 * 2, (size_t)1u);

    signed char* codes = weights[0];
    unsigned char* descales = weights.back();
    ncnn::Mat unpacked_weights(weight_size);
    for (int i = 0; i < weight_size / 32; i++)
    {
        const unsigned short fp16 = ncnn::float32_to_float16(scales[i]);
        descales[i * 2] = (unsigned char)fp16;
        descales[i * 2 + 1] = (unsigned char)(fp16 >> 8);
    }
    for (int i = 0; i < weight_size; i++)
    {
        codes[i] = (signed char)(i - weight_size / 2);
        unpacked_weights[i] = codes[i] * scales[i / 32];
    }

    ncnn::Mat a(4);
    int* tokens = a;
    tokens[0] = 1;
    tokens[1] = -1;
    tokens[2] = 3;
    tokens[3] = 1;

    const int type = ncnn::layer_to_index("Embed");
    ncnn::Option opt;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = false;

    ncnn::Mat out;
    int ret = test_layer_cpu(type, pd, weights, opt, a, out, ncnn::Mat(), 0);
    if (ret == 0)
    {
        pd.set(18, 0);
        weights[0] = unpacked_weights;
        weights.pop_back();
        ncnn::Mat ref;
        ret = test_layer_naive(type, pd, weights, a, ref, 0);
        if (ret == 0)
            ret = CompareMat(ref, out);
    }

    if (ret != 0)
        fprintf(stderr, "test_embed_q8_0 failed bias=%d\n", bias);
    return ret;
}

static int test_embed_q8_0_model()
{
    // one 32-byte row, fp32 bias, then the padded fp16 descale
    const int size = 32 + 32 * 4 + 4;
    ncnn::Mat model_data(size, (size_t)1u);
    model_data.fill<unsigned char>(0);
    unsigned char* data = model_data;
    memset(data, 2, 32);
    for (int i = 0; i < 32; i++)
    {
        data[32 + i * 4 + 2] = 0x80;
        data[32 + i * 4 + 3] = 0x3e; // 0.25 in fp32
    }
    data[32 + 32 * 4 + 1] = 0x38; // 0.5 in fp16

    ncnn::ParamDict pd;
    pd.set(0, 32);
    pd.set(1, 1);
    pd.set(2, 1);
    pd.set(3, 32);
    pd.set(18, 900);

    const unsigned char* ptr = data;
    ncnn::DataReaderFromMemory reader(ptr, size);
    ncnn::Layer* op = ncnn::create_layer_naive("Embed");
    if (!op)
        return -1;
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->load_model(ncnn::ModelBinFromDataReader(reader));
    if (ret == 0 && ptr != data + size)
        ret = -1;

    ncnn::Option opt;
    opt.num_threads = 1;
    if (ret == 0)
        ret = op->create_pipeline(opt);
    if (ret == 0)
    {
        ncnn::Mat a(1);
        a.fill<int>(0);
        ncnn::Mat out;
        ret = op->forward(a, out, opt);
        ncnn::Mat ref(32, 1);
        ref.fill(1.25f);
        if (ret == 0)
            ret = CompareMat(ref, out);
        op->destroy_pipeline(opt);
    }

    ptr = data;
    ncnn::DataReaderFromMemory short_reader(ptr, size - 1);
    if (ret == 0 && op->load_model(ncnn::ModelBinFromDataReader(short_reader)) != -100)
        ret = -1;
    delete op;
    if (ret != 0)
        fprintf(stderr, "test_embed_q8_0_model failed\n");
    return ret;
}
#endif // NCNN_WEIGHT_QUANT

int main()
{
    SRAND(7767517);

    return 0
           || test_embed_0()
#if NCNN_INT8
           || test_embed_1()
#endif
#if NCNN_WEIGHT_QUANT
           || test_embed_q8_0(0)
           || test_embed_q8_0(1)
           || test_embed_q8_0_model()
#endif
           ;
}
