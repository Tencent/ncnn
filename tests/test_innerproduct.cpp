// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

static int test_innerproduct(const ncnn::Mat& a, int outch, int bias)
{
    ncnn::ParamDict pd;
    pd.set(0, outch); // num_output
    pd.set(1, bias);  // bias_term
    pd.set(2, outch * a.w * a.h * a.d * a.c);

    int activation_type = RAND() % 7; // 0 1 2 3 4 5 6
    ncnn::Mat activation_params(2);
    activation_params[0] = (activation_type == 6) ? RandomFloat(0, 1) : RandomFloat(-1, 0); // alpha
    activation_params[1] = RandomFloat(0, 1);                                               // beta
    pd.set(9, activation_type);
    pd.set(10, activation_params);

    std::vector<ncnn::Mat> weights(bias ? 2 : 1);
    weights[0] = RandomMat(outch * a.w * a.h * a.d * a.c);
    if (bias)
        weights[1] = RandomMat(outch);

    int ret = test_layer("InnerProduct", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_innerproduct failed a.dims=%d a=(%d %d %d %d) outch=%d bias=%d act=%d actparams=[%f,%f]\n", a.dims, a.w, a.h, a.d, a.c, outch, bias, activation_type, activation_params[0], activation_params[1]);
    }

    return ret;
}

static int test_innerproduct_0()
{
    return 0
           || test_innerproduct(RandomMat(1, 3, 1), 1, 1)
           || test_innerproduct(RandomMat(3, 2, 2), 2, 0)
           || test_innerproduct(RandomMat(9, 3, 8), 7, 1)
           || test_innerproduct(RandomMat(2, 2, 8), 8, 0)
           || test_innerproduct(RandomMat(4, 3, 15), 8, 1)
           || test_innerproduct(RandomMat(6, 2, 16), 16, 0)
           || test_innerproduct(RandomMat(6, 2, 16), 7, 1)
           || test_innerproduct(RandomMat(6, 2, 5), 16, 1);
}

static int test_innerproduct_1()
{
    return 0
           || test_innerproduct(RandomMat(1, 1), 1, 1)
           || test_innerproduct(RandomMat(3, 2), 2, 0)
           || test_innerproduct(RandomMat(9, 8), 7, 1)
           || test_innerproduct(RandomMat(2, 8), 8, 0)
           || test_innerproduct(RandomMat(4, 15), 8, 1)
           || test_innerproduct(RandomMat(6, 16), 16, 0)
           || test_innerproduct(RandomMat(6, 16), 7, 1)
           || test_innerproduct(RandomMat(6, 5), 16, 1);
}

static int test_innerproduct_2()
{
    return 0
           || test_innerproduct(RandomMat(1), 1, 1)
           || test_innerproduct(RandomMat(2), 2, 0)
           || test_innerproduct(RandomMat(8), 7, 1)
           || test_innerproduct(RandomMat(8), 8, 0)
           || test_innerproduct(RandomMat(15), 8, 1)
           || test_innerproduct(RandomMat(15), 15, 1)
           || test_innerproduct(RandomMat(16), 16, 0)
           || test_innerproduct(RandomMat(16), 7, 1)
           || test_innerproduct(RandomMat(5), 16, 0)
           || test_innerproduct(RandomMat(32), 16, 1)
           || test_innerproduct(RandomMat(12), 16, 0)
           || test_innerproduct(RandomMat(16), 12, 1)
           || test_innerproduct(RandomMat(24), 32, 1)
           || test_innerproduct(RandomMat(128, -0.1f, 0.1f), 128, 1);
}

static int test_innerproduct_3()
{
    return 0
           || test_innerproduct(RandomMat(2, 2, 3, 1), 8, 1)
           || test_innerproduct(RandomMat(5, 3, 2, 3), 7, 0)
           || test_innerproduct(RandomMat(3, 2, 2, 5), 8, 1)
           || test_innerproduct(RandomMat(4, 3, 3, 4), 15, 1)
           || test_innerproduct(RandomMat(2, 2, 3, 16), 16, 0);
}

#if NCNN_INT8
static int test_innerproduct_int8(const ncnn::Mat& a, int outch, int bias, bool input_int8 = false, bool weight_int8 = false)
{
    ncnn::ParamDict pd;
    pd.set(0, outch); // num_output
    pd.set(1, bias);  // bias_term
    pd.set(2, outch * a.w * a.h * a.d * a.c);
    pd.set(8, 1); // int8_scale_term

    int activation_type = RAND() % 7; // 0 1 2 3 4 5 6
    ncnn::Mat activation_params(2);
    activation_params[0] = (activation_type == 6) ? RandomFloat(0, 1) : RandomFloat(-1, 0); // alpha
    activation_params[1] = RandomFloat(0, 1);                                               // beta
    pd.set(9, activation_type);
    pd.set(10, activation_params);

    std::vector<ncnn::Mat> weights(bias ? 4 : 3);
    const int k = a.w * a.h * a.d * a.c;
    weights[0] = weight_int8 ? RandomS8Mat(outch * k) : RandomMat(outch * k);
    ncnn::Mat weight_scales = weight_int8 ? RandomMat(outch, 10.f, 20.f) : scales_mat(weights[0], outch, k, k);
    if (!weight_int8)
    {
        for (int q = 0; q < outch; q++)
        {
            weight_scales[q] = std::min(weight_scales[q], 127.f);
        }
    }
    ncnn::Mat input_scales = scales_mat(a, 1, k, k);
    input_scales[0] = std::min(input_scales[0], 127.f);

    ncnn::Mat a_int8 = a;
    if (input_int8)
    {
        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = false;
        ncnn::quantize_to_int8(a, a_int8, input_scales, opt);
    }

    if (bias)
    {
        weights[1] = RandomMat(outch);
        weights[2] = weight_scales;
        weights[3] = input_scales;
    }
    else
    {
        weights[1] = weight_scales;
        weights[2] = input_scales;
    }

    int flag = input_int8 ? TEST_LAYER_DISABLE_AUTO_INPUT_CASTING : 0;
    int ret = 0;
    if (input_int8)
    {
        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = true;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;

        ret = test_layer_opt("InnerProduct", pd, weights, opt, a_int8, 0.001f, flag);
    }
    else
    {
        ret = test_layer("InnerProduct", pd, weights, a_int8, 0.001f, flag);
    }
    if (ret != 0)
    {
        fprintf(stderr, "test_innerproduct_int8 failed a.dims=%d a=(%d %d %d %d) outch=%d bias=%d input_int8=%d weight_int8=%d act=%d actparams=[%f,%f]\n", a.dims, a.w, a.h, a.d, a.c, outch, bias, input_int8, weight_int8, activation_type, activation_params[0], activation_params[1]);
    }

    return ret;
}

static int test_innerproduct_4()
{
    return 0
           || test_innerproduct_int8(RandomMat(1, 3, 1), 1, 1)
           || test_innerproduct_int8(RandomMat(3, 2, 2), 2, 1)
           || test_innerproduct_int8(RandomMat(5, 3, 3), 3, 1)
           || test_innerproduct_int8(RandomMat(7, 2, 3), 12, 1)
           || test_innerproduct_int8(RandomMat(9, 3, 4), 4, 1)
           || test_innerproduct_int8(RandomMat(2, 2, 7), 7, 1)
           || test_innerproduct_int8(RandomMat(4, 3, 8), 3, 1)
           || test_innerproduct_int8(RandomMat(6, 2, 8), 8, 1)
           || test_innerproduct_int8(RandomMat(8, 3, 15), 15, 1)
           || test_innerproduct_int8(RandomMat(7, 2, 16), 4, 1)
           || test_innerproduct_int8(RandomMat(6, 3, 16), 16, 1)
           || test_innerproduct_int8(RandomMat(16), 16, 1, true)
           || test_innerproduct_int8(RandomMat(32), 16, 1, false, true)
           || test_innerproduct_int8(RandomMat(16), 12, 1, true, true)
           || test_innerproduct_int8(RandomMat(2, 2, 1), 7, 1, true)
           || test_innerproduct_int8(RandomMat(2, 2, 2), 7, 1, true)
           || test_innerproduct_int8(RandomMat(2, 2, 3), 7, 1, true)
           || test_innerproduct_int8(RandomMat(2, 2, 4), 8, 1, true);
}
#endif // NCNN_INT8

static int test_innerproduct_gemm(const ncnn::Mat& a, int outch, int bias, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, bias);
    pd.set(2, outch * a.w);

    int activation_type = RAND() % 7;
    ncnn::Mat activation_params(2);
    activation_params[0] = (activation_type == 6) ? RandomFloat(0, 1) : RandomFloat(-1, 0); // alpha
    activation_params[1] = RandomFloat(0, 1);
    pd.set(9, activation_type);
    pd.set(10, activation_params);

    std::vector<ncnn::Mat> weights(bias ? 2 : 1);
    weights[0] = RandomMat(outch * a.w);
    if (bias)
        weights[1] = RandomMat(outch);

    int ret = test_layer("InnerProduct", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_innerproduct_gemm failed a.dims=%d a=(%d %d %d) outch=%d bias=%d act=%d actparams=[%f,%f]\n", a.dims, a.w, a.h, a.c, outch, bias, activation_type, activation_params[0], activation_params[1]);
    }

    return ret;
}

static int test_innerproduct_5()
{
    return 0
           || test_innerproduct_gemm(RandomMat(1, 1), 1, 1)
           || test_innerproduct_gemm(RandomMat(48, 1), 11, 1)
           || test_innerproduct_gemm(RandomMat(1, 5), 1, 1)
           || test_innerproduct_gemm(RandomMat(3, 2), 2, 0)
           || test_innerproduct_gemm(RandomMat(9, 8), 7, 1)
           || test_innerproduct_gemm(RandomMat(2, 8), 8, 0)
           || test_innerproduct_gemm(RandomMat(13, 20), 8, 1)
           || test_innerproduct_gemm(RandomMat(16, 20), 16, 0)
           || test_innerproduct_gemm(RandomMat(11, 24), 8, 0)
           || test_innerproduct_gemm(RandomMat(13, 24), 12, 1)
           || test_innerproduct_gemm(RandomMat(15, 20), 20, 1)
           || test_innerproduct_gemm(RandomMat(16, 20), 11, 1)
           || test_innerproduct_gemm(RandomMat(19, 16), 16, 1)
           || test_innerproduct_gemm(RandomMat(15, 15), 15, 1)
           || test_innerproduct_gemm(RandomMat(14, 15), 8, 1)
           || test_innerproduct_gemm(RandomMat(17, 15), 12, 1)
           || test_innerproduct_gemm(RandomMat(12, 16), 7, 1)
           || test_innerproduct_gemm(RandomMat(11, 32), 32, 1)
           || test_innerproduct_gemm(RandomMat(12, 32), 24, 1)
           || test_innerproduct_gemm(RandomMat(13, 32), 12, 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_innerproduct_gemm(RandomMat(14, 32), 14, 1)
           || test_innerproduct_gemm(RandomMat(15, 32), 32, 1)
           || test_innerproduct_gemm(RandomMat(16, 24), 32, 1)
           || test_innerproduct_gemm(RandomMat(17, 20), 32, 1)
           || test_innerproduct_gemm(RandomMat(18, 14), 32, 1);
}

#if NCNN_INT8
static int test_innerproduct_gemm_int8(const ncnn::Mat& a, int outch, int bias, bool input_int8 = false, bool weight_int8 = false)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, bias);
    pd.set(2, outch * a.w);
    pd.set(8, 1); // int8_scale_term

    std::vector<ncnn::Mat> weights(bias ? 4 : 3);
    const int k = a.w;
    weights[0] = weight_int8 ? RandomS8Mat(outch * k) : RandomMat(outch * k);
    ncnn::Mat weight_scales = weight_int8 ? RandomMat(outch, 10.f, 20.f) : scales_mat(weights[0], outch, k, k);
    if (!weight_int8)
    {
        for (int q = 0; q < outch; q++)
        {
            weight_scales[q] = std::min(weight_scales[q], 127.f);
        }
    }
    ncnn::Mat input_scales = scales_mat(a, 1, k, k);
    input_scales[0] = std::min(input_scales[0], 127.f);

    ncnn::Mat a_int8 = a;
    if (input_int8)
    {
        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = false;
        ncnn::quantize_to_int8(a, a_int8, input_scales, opt);
    }

    if (bias)
    {
        weights[1] = RandomMat(outch);
        weights[2] = weight_scales;
        weights[3] = input_scales;
    }
    else
    {
        weights[1] = weight_scales;
        weights[2] = input_scales;
    }

    int flag = input_int8 ? TEST_LAYER_DISABLE_AUTO_INPUT_CASTING : 0;
    int ret = 0;
    if (input_int8)
    {
        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = true;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;

        ret = test_layer_opt("InnerProduct", pd, weights, opt, a_int8, 0.001f, flag);
    }
    else
    {
        ret = test_layer("InnerProduct", pd, weights, a_int8, 0.001f, flag);
    }
    if (ret != 0)
    {
        fprintf(stderr, "test_innerproduct_gemm_int8 failed a.dims=%d a=(%d %d %d) outch=%d bias=%d input_int8=%d weight_int8=%d\n", a.dims, a.w, a.h, a.c, outch, bias, input_int8, weight_int8);
    }

    return ret;
}

static int test_innerproduct_6()
{
    return 0
           || test_innerproduct_gemm_int8(RandomMat(1, 5), 1, 1)
           || test_innerproduct_gemm_int8(RandomMat(3, 2), 2, 0)
           || test_innerproduct_gemm_int8(RandomMat(9, 8), 7, 1)
           || test_innerproduct_gemm_int8(RandomMat(2, 8), 8, 0)
           || test_innerproduct_gemm_int8(RandomMat(13, 12), 8, 1)
           || test_innerproduct_gemm_int8(RandomMat(16, 12), 16, 0)
           || test_innerproduct_gemm_int8(RandomMat(4, 15), 8, 1)
           || test_innerproduct_gemm_int8(RandomMat(6, 16), 16, 0)
           || test_innerproduct_gemm_int8(RandomMat(12, 16), 7, 1)
           || test_innerproduct_gemm_int8(RandomMat(11, 16), 8, 1, false, true)
           || test_innerproduct_gemm_int8(RandomMat(13, 15), 7, 1, true)
           || test_innerproduct_gemm_int8(RandomMat(12, 16), 7, 1, true)
           || test_innerproduct_gemm_int8(RandomMat(12, 16), 7, 1, true, true);
}

static int test_innerproduct_7()
{
    return 0
           || test_innerproduct_int8(RandomMat(2, 2, 2, 1), 5, 1)
           || test_innerproduct_int8(RandomMat(3, 2, 2, 3), 7, 1)
           || test_innerproduct_int8(RandomMat(2, 2, 3, 4), 8, 1);
}
#endif // NCNN_INT8

static int test_innerproduct_mish_large(const ncnn::Mat& a)
{
    // fused mish on large outputs, where exp(x) overflows in the gpu shader (#7191)
    // an identity weight passes the inputs through to the activation
    // odd num_output selects pack1 outputs, which take the scalar activation path
    const int num_input = a.w;

    ncnn::ParamDict pd;
    pd.set(0, num_input);
    pd.set(2, num_input * num_input);
    pd.set(9, 5);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = ncnn::Mat(num_input * num_input);
    weights[0].fill(0.f);
    for (int i = 0; i < num_input; i++)
        weights[0][i * num_input + i] = 1.f;

    int ret = test_layer("InnerProduct", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_innerproduct_mish_large failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
    }

    return ret;
}

static int test_innerproduct_8()
{
    return 0
           || test_innerproduct_mish_large(RandomMat(127, -100.f, 100.f))
           || test_innerproduct_mish_large(RandomMat(15, 16, -100.f, 100.f));
}

static int test_innerproduct_activation_params(const ncnn::ParamDict& pd, float value, float expected)
{
    std::vector<ncnn::Mat> weights(1);
    weights[0].create(1);
    weights[0][0] = 1.f;

    ncnn::Mat a(1);
    a[0] = value;
    ncnn::Mat reference(1);
    reference[0] = expected;
    ncnn::Mat b;
    int ret = test_layer_naive(ncnn::LayerType::InnerProduct, pd, weights, a, b, 0);
    if (ret == 0)
        ret = CompareMat(reference, b, 0.f);
    if (ret != 0)
    {
        fprintf(stderr, "test_innerproduct_activation_params failed value=%f expected=%f ret=%d\n", value, expected, ret);
        return ret;
    }

    return 0;
}

#if NCNN_STRING
static int test_innerproduct_activation_params_text(float value, float expected)
{
    TestParamDict pd;
    if (pd.load_param("0=8 2=64 9=3 -23310=2,-1,2") != 0)
        return -1;

    pd.set(0, 1);
    pd.set(2, 1);
    int ret = test_innerproduct_activation_params(pd, value, expected);
    if (ret != 0)
        return ret;

    const ncnn::Mat original = pd.get(10, ncnn::Mat());
    const int* p = original;
    if (p[0] != -1 || p[1] != 2)
    {
        fprintf(stderr, "test_innerproduct_activation_params_text modified params=[%d,%d]\n", p[0], p[1]);
        return -1;
    }

    return 0;
}
#endif

static int test_innerproduct_activation_params_text()
{
#if NCNN_STRING
    return 0
           || test_innerproduct_activation_params_text(3.f, 2.f)
           || test_innerproduct_activation_params_text(-3.f, -1.f);
#else
    return 0;
#endif
}

static int test_innerproduct_activation_params_binary()
{
    // ncnn2mem output for 0=1 2=1 9=3 -23310=2,-1.0,2.0 in little-endian byte order
    const unsigned char binary[] = {
        0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x09, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        0xf2, 0xa4, 0xff, 0xff, 0x02, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x00, 0x40,
        0x17, 0xff, 0xff, 0xff
    };
    TestParamDict pd;
    if (pd.load_param_bin(binary) != 0)
        return -1;

    int ret = 0
              || test_innerproduct_activation_params(pd, 3.f, 2.f)
              || test_innerproduct_activation_params(pd, -3.f, -1.f);
    if (ret != 0)
        return ret;

    // binary arrays preserve bits without retaining the text integer type
    const unsigned char integer_binary[] = {
        0xf2, 0xa4, 0xff, 0xff, 0x02, 0x00, 0x00, 0x00,
        0xff, 0xff, 0xff, 0xff, 0x02, 0x00, 0x00, 0x00,
        0x17, 0xff, 0xff, 0xff
    };
    if (pd.load_param_bin(integer_binary) != 0)
        return -1;

    const ncnn::Mat params = pd.get(10, ncnn::Mat());
    const unsigned int expected_bits[] = {0xffffffffu, 0x00000002u};
    if (pd.type(10) != 4 || params.w != 2 || params.empty() || memcmp(params.data, expected_bits, sizeof(expected_bits)) != 0)
    {
        fprintf(stderr, "test_innerproduct_activation_params_binary changed untyped array bits\n");
        return -1;
    }

    return 0;
}

#if NCNN_VALIDATION
static int test_innerproduct_load_param_activation(const ncnn::ParamDict& base, int activation_type, const ncnn::Mat& activation_params, int expected_ret)
{
    ncnn::ParamDict pd = base;
    pd.set(9, activation_type);
    pd.set(10, activation_params);

    return test_layer_param(ncnn::LayerType::InnerProduct, pd, expected_ret);
}

static int test_innerproduct_load_param()
{
    ncnn::ParamDict base;
    base.set(0, 8);
    base.set(2, 64);
    if (test_layer_param(ncnn::LayerType::InnerProduct, base, 0) != 0)
        return -1;

    ncnn::Mat params(2);
    params[0] = 0.1f;
    params[1] = 0.5f;

    int ret = 0
              || test_innerproduct_load_param_activation(base, 0, ncnn::Mat(), 0)
              || test_innerproduct_load_param_activation(base, 0, ncnn::Mat(0), 0)
              || test_innerproduct_load_param_activation(base, 0, params, 0)
              || test_innerproduct_load_param_activation(base, 0, params.range(0, 1), 0)
              || test_innerproduct_load_param_activation(base, 1, ncnn::Mat(), 0)
              || test_innerproduct_load_param_activation(base, 1, ncnn::Mat(0), 0)
              || test_innerproduct_load_param_activation(base, 1, params, 0)
              || test_innerproduct_load_param_activation(base, 1, params.range(0, 1), 0)
              || test_innerproduct_load_param_activation(base, 2, ncnn::Mat(), -1)
              || test_innerproduct_load_param_activation(base, 2, ncnn::Mat(0), -1)
              || test_innerproduct_load_param_activation(base, 2, params, 0)
              || test_innerproduct_load_param_activation(base, 2, params.range(0, 1), 0)
              || test_innerproduct_load_param_activation(base, 3, ncnn::Mat(), -1)
              || test_innerproduct_load_param_activation(base, 3, ncnn::Mat(0), -1)
              || test_innerproduct_load_param_activation(base, 3, params, 0)
              || test_innerproduct_load_param_activation(base, 3, params.range(0, 1), -1)
              || test_innerproduct_load_param_activation(base, 4, ncnn::Mat(), 0)
              || test_innerproduct_load_param_activation(base, 4, ncnn::Mat(0), 0)
              || test_innerproduct_load_param_activation(base, 4, params, 0)
              || test_innerproduct_load_param_activation(base, 4, params.range(0, 1), 0)
              || test_innerproduct_load_param_activation(base, 5, ncnn::Mat(), 0)
              || test_innerproduct_load_param_activation(base, 5, ncnn::Mat(0), 0)
              || test_innerproduct_load_param_activation(base, 5, params, 0)
              || test_innerproduct_load_param_activation(base, 5, params.range(0, 1), 0)
              || test_innerproduct_load_param_activation(base, 6, ncnn::Mat(), -1)
              || test_innerproduct_load_param_activation(base, 6, ncnn::Mat(0), -1)
              || test_innerproduct_load_param_activation(base, 6, params, 0)
              || test_innerproduct_load_param_activation(base, 6, params.range(0, 1), -1)
              || test_innerproduct_load_param_activation(base, 7, ncnn::Mat(), -1);
    if (ret != 0)
        return ret;

    ncnn::Mat missing_data(0);
    missing_data.w = 1;

    const ncnn::Mat bad[] = {ncnn::Mat(2, (size_t)1u), ncnn::Mat(2, (size_t)2u), ncnn::Mat(2, 2), ncnn::Mat(2, (size_t)16u, 4), missing_data};
    for (int i = 0; i < 5; i++)
    {
        if (test_layer_param(ncnn::LayerType::InnerProduct, base, 10, bad[i], -1) != 0)
            return -1;
    }

    return 0;
}

static int test_innerproduct_load_param_text()
{
#if NCNN_STRING
    TestParamDict pd;
    if (pd.load_param("0=8 2=64 9=3 -23310=2,-1,2") != 0)
        return -1;

    if (test_layer_param(ncnn::LayerType::InnerProduct, pd, 0) != 0)
        return -1;

    pd.set(0, 1);
    pd.set(2, 1);
    return test_layer_param(ncnn::LayerType::InnerProduct, pd, 0);
#else
    return 0;
#endif
}

static int test_innerproduct_load_param_binary()
{
    // ncnn2mem output for 0=1 2=1 9=3 -23310=2,-1.0,2.0 in little-endian byte order
    const unsigned char binary[] = {
        0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x09, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
        0xf2, 0xa4, 0xff, 0xff, 0x02, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x00, 0x40,
        0x17, 0xff, 0xff, 0xff
    };
    TestParamDict pd;
    if (pd.load_param_bin(binary) != 0)
        return -1;

    return test_layer_param(ncnn::LayerType::InnerProduct, pd, 0);
}
#endif // NCNN_VALIDATION

static int test_innerproduct_single_row(int w, int outch, int bias, int activation_type)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, bias);
    pd.set(2, w * outch);
    pd.set(9, activation_type);

    std::vector<ncnn::Mat> weights(bias ? 2 : 1);
    weights[0] = RandomMat(w * outch, -0.1f, 0.1f);
    if (bias)
        weights[1] = RandomMat(outch);

    int ret = test_layer("InnerProduct", pd, weights, RandomMat(w, 1), 0.001f, TEST_LAYER_ENABLE_THREADING);
    if (ret != 0)
        fprintf(stderr, "test_innerproduct_single_row failed w=%d outch=%d bias=%d act=%d\n", w, outch, bias, activation_type);

    return ret;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_innerproduct_0()
           || test_innerproduct_1()
           || test_innerproduct_2()
           || test_innerproduct_3()
#if NCNN_INT8
           || test_innerproduct_4()
#endif // NCNN_INT8
           || test_innerproduct_5()
#if NCNN_INT8
           || test_innerproduct_6()
           || test_innerproduct_7()
#endif // NCNN_INT8
           || test_innerproduct_activation_params_text()
           || test_innerproduct_activation_params_binary()
           || test_innerproduct_8()
#if NCNN_VALIDATION
           || test_innerproduct_load_param()
           || test_innerproduct_load_param_text()
           || test_innerproduct_load_param_binary()
#endif // NCNN_VALIDATION
           || test_innerproduct_single_row(1024, 64, 0, 0)
           || test_innerproduct_single_row(1024, 256, 0, 0)
           || test_innerproduct_single_row(128, 256, 1, 1)
           || test_innerproduct_single_row(128, 260, 1, 0)
           || test_innerproduct_single_row(132, 256, 0, 1)
           || test_innerproduct_single_row(129, 64, 1, 1)
           || test_innerproduct_single_row(129, 63, 1, 0)
           || test_innerproduct_single_row(129, 4, 0, 0);
}
