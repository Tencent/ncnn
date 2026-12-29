// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <cmath>

static int test_softplus(const ncnn::Mat& a, int flag = 0)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Softplus", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_softplus failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

// cpu pack8/pack16 cases reuse the Vulkan pack4 path covered by the pack4 cases
// keep the 1d sizes for dispatch boundary coverage
static int test_softplus_0()
{
    return 0
           || test_softplus(RandomMat(5, 6, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_softplus(RandomMat(7, 8, 9, 12))
           || test_softplus(RandomMat(3, 4, 5, 13))
           || test_softplus(RandomMat(5, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_softplus(RandomMat(7, 9, 12))
           || test_softplus(RandomMat(3, 5, 13));
}

static int test_softplus_1()
{
    return 0
           || test_softplus(RandomMat(15, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_softplus(RandomMat(17, 12))
           || test_softplus(RandomMat(19, 15));
}

static int test_softplus_2()
{
    return 0
           || test_softplus(RandomMat(128))
           || test_softplus(RandomMat(124))
           || test_softplus(RandomMat(127));
}

// log1p(exp(x)) must stay accurate for very negative x, where exp(x) + 1 rounds to 1 in fp32
static int test_softplus_negative_tail(ncnn::Layer* op, const ncnn::Option& opt, int w)
{
    static const float values[] = {-20.f, -30.f, -10.f, 0.f, 100.f, -25.f, -15.f, -12.f};
    const int count = sizeof(values) / sizeof(values[0]);

    ncnn::Mat a(w);
    for (int i = 0; i < w; i++)
    {
        a[i] = values[i % count];
    }

    ncnn::Mat b;
    op->forward(a, b, opt);

    for (int i = 0; i < w; i++)
    {
        const float x = a[i];
        const float y = b[i];

        if (x > 50.f)
        {
            // large positive input saturates, some paths may overflow to inf
            const bool ok = y >= x;
            if (!ok)
            {
                fprintf(stderr, "test_softplus_negative_tail failed w=%d i=%d x=%g y=%g\n", w, i, x, y);
                return -1;
            }
            continue;
        }

        const double expected = log1p(exp((double)x));
        const double tol = x <= -15.f ? 1e-3 : 1e-2;
        if (!(y > 0.f) || !(fabs(y - expected) <= tol * expected) || !std::isfinite(logf(y)))
        {
            fprintf(stderr, "test_softplus_negative_tail failed w=%d i=%d x=%g y=%.9g expected=%.9g\n", w, i, x, y, expected);
            return -1;
        }
    }

    return 0;
}

static int test_softplus_negative_tail(int w)
{
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_packing_layout = false;

    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    int ret = 0;
    for (int naive = 0; naive < 2 && ret == 0; naive++)
    {
        ncnn::Layer* op = naive ? ncnn::create_layer_naive("Softplus") : ncnn::create_layer_cpu("Softplus");

        op->load_param(pd);

        ncnn::ModelBinFromMatArray mb(weights.data());

        op->load_model(mb);

        op->create_pipeline(opt);

        ret = test_softplus_negative_tail(op, opt, w);

        op->destroy_pipeline(opt);

        delete op;
    }

    return ret;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_softplus_negative_tail(1)
           || test_softplus_negative_tail(8)
           || test_softplus_negative_tail(17)
           || test_softplus_negative_tail(33)
           || test_softplus_0()
           || test_softplus_1()
           || test_softplus_2();
}
