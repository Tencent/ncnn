// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static int test_matmul(const ncnn::Mat& a, const ncnn::Mat& b)
{
    ncnn::ParamDict pd;
    pd.set(0, 0); // transB

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(2);
    as[0] = a;
    as[1] = b;

    int ret = test_layer("MatMul", pd, weights, as);
    if (ret != 0)
    {
        fprintf(stderr, "test_matmul failed a.dims=%d a=(%d %d %d %d) b.dims=%d b=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c, b.dims, b.w, b.h, b.d, b.c);
    }

    return ret;
}

static int test_matmul_transb(const ncnn::Mat& a, const ncnn::Mat& b)
{
    ncnn::ParamDict pd;
    pd.set(0, 1); // transB

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(2);
    as[0] = a;
    as[1] = b;

    int ret = test_layer("MatMul", pd, weights, as);
    if (ret != 0)
    {
        fprintf(stderr, "test_matmul_transb failed a.dims=%d a=(%d %d %d %d) b.dims=%d b=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c, b.dims, b.w, b.h, b.d, b.c);
    }

    return ret;
}

static int test_matmul_0()
{
    return 0
           || test_matmul(RandomMat(124), RandomMat(124))
           || test_matmul(RandomMat(127), RandomMat(127))
           || test_matmul(RandomMat(128), RandomMat(128));
}

static int test_matmul_1()
{
    return 0
           || test_matmul(RandomMat(5), RandomMat(6, 5))
           || test_matmul(RandomMat(16), RandomMat(12, 16))
           || test_matmul(RandomMat(11), RandomMat(16, 11))

           || test_matmul_transb(RandomMat(5), RandomMat(5, 6))
           || test_matmul_transb(RandomMat(16), RandomMat(16, 12))
           || test_matmul_transb(RandomMat(11), RandomMat(11, 16));
}

static int test_matmul_2()
{
    return 0
           || test_matmul(RandomMat(13), RandomMat(7, 13, 12))
           || test_matmul(RandomMat(24), RandomMat(6, 24, 16))
           || test_matmul(RandomMat(20), RandomMat(8, 20, 19))

           || test_matmul_transb(RandomMat(13), RandomMat(13, 7, 12))
           || test_matmul_transb(RandomMat(24), RandomMat(24, 6, 16))
           || test_matmul_transb(RandomMat(20), RandomMat(20, 8, 19));
}

static int test_matmul_3()
{
    return 0
           || test_matmul(RandomMat(13), RandomMat(7, 13, 5, 12))
           || test_matmul(RandomMat(24), RandomMat(6, 24, 4, 16))
           || test_matmul(RandomMat(20), RandomMat(8, 20, 3, 19))

           || test_matmul_transb(RandomMat(13), RandomMat(13, 7, 5, 12))
           || test_matmul_transb(RandomMat(24), RandomMat(24, 6, 4, 16))
           || test_matmul_transb(RandomMat(20), RandomMat(20, 8, 3, 19));
}

static int test_matmul_4()
{
    return 0
           || test_matmul(RandomMat(5, 6), RandomMat(5))
           || test_matmul(RandomMat(16, 12), RandomMat(16))
           || test_matmul(RandomMat(11, 16), RandomMat(11));
}

static int test_matmul_5()
{
    return 0
           || test_matmul(RandomMat(32, 3, 10), RandomMat(32))
           || test_matmul(RandomMat(31, 4, 16), RandomMat(31))
           || test_matmul(RandomMat(28, 5, 28), RandomMat(28));
}

static int test_matmul_6()
{
    return 0
           || test_matmul(RandomMat(32, 3, 4, 10), RandomMat(32))
           || test_matmul(RandomMat(31, 4, 5, 16), RandomMat(31))
           || test_matmul(RandomMat(18, 5, 6, 28), RandomMat(18));
}

static int test_matmul_7()
{
    return 0
           || test_matmul(RandomMat(14, 10), RandomMat(5, 14))
           || test_matmul(RandomMat(16, 16), RandomMat(10, 16))
           || test_matmul(RandomMat(14, 28), RandomMat(9, 14))

           || test_matmul_transb(RandomMat(14, 10), RandomMat(14, 5))
           || test_matmul_transb(RandomMat(16, 16), RandomMat(16, 10))
           || test_matmul_transb(RandomMat(14, 28), RandomMat(14, 9));
}

static int test_matmul_8()
{
    return 0
           || test_matmul(RandomMat(5, 4), RandomMat(4, 5, 12))
           || test_matmul(RandomMat(5, 14), RandomMat(5, 5, 16))
           || test_matmul(RandomMat(5, 24), RandomMat(6, 5, 19))

           || test_matmul_transb(RandomMat(5, 4), RandomMat(5, 4, 12))
           || test_matmul_transb(RandomMat(5, 14), RandomMat(5, 5, 16))
           || test_matmul_transb(RandomMat(5, 24), RandomMat(5, 6, 19));
}

static int test_matmul_9()
{
    return 0
           || test_matmul(RandomMat(5, 4), RandomMat(4, 5, 2, 12))
           || test_matmul(RandomMat(5, 14), RandomMat(5, 5, 3, 16))
           || test_matmul(RandomMat(5, 24), RandomMat(6, 5, 4, 19))

           || test_matmul_transb(RandomMat(5, 4), RandomMat(5, 4, 2, 12))
           || test_matmul_transb(RandomMat(5, 14), RandomMat(5, 5, 3, 16))
           || test_matmul_transb(RandomMat(5, 24), RandomMat(5, 6, 4, 19));
}

static int test_matmul_10()
{
    return 0
           || test_matmul(RandomMat(14, 23, 10), RandomMat(5, 14))
           || test_matmul(RandomMat(16, 22, 16), RandomMat(10, 16))
           || test_matmul(RandomMat(14, 20, 28), RandomMat(9, 14))

           || test_matmul_transb(RandomMat(14, 23, 10), RandomMat(14, 5))
           || test_matmul_transb(RandomMat(16, 22, 16), RandomMat(16, 10))
           || test_matmul_transb(RandomMat(14, 20, 28), RandomMat(14, 9));
}

static int test_matmul_11()
{
    return 0
           || test_matmul(RandomMat(14, 13, 2, 10), RandomMat(5, 14))
           || test_matmul(RandomMat(16, 12, 3, 16), RandomMat(10, 16))
           || test_matmul(RandomMat(14, 10, 4, 28), RandomMat(9, 14))

           || test_matmul_transb(RandomMat(14, 13, 2, 10), RandomMat(14, 5))
           || test_matmul_transb(RandomMat(16, 12, 3, 16), RandomMat(16, 10))
           || test_matmul_transb(RandomMat(14, 10, 4, 28), RandomMat(14, 9));
}

static int test_matmul_12()
{
    return 0
           || test_matmul(RandomMat(14, 23, 10), RandomMat(5, 14, 10))
           || test_matmul(RandomMat(16, 22, 16), RandomMat(10, 16, 16))
           || test_matmul(RandomMat(14, 20, 28), RandomMat(9, 14, 28))

           || test_matmul_transb(RandomMat(14, 23, 10), RandomMat(14, 5, 10))
           || test_matmul_transb(RandomMat(16, 22, 16), RandomMat(16, 10, 16))
           || test_matmul_transb(RandomMat(14, 20, 28), RandomMat(14, 9, 28));
}

static int test_matmul_13()
{
    return 0
           || test_matmul(RandomMat(14, 23, 10), RandomMat(5, 14, 1, 16))
           || test_matmul(RandomMat(16, 22, 9), RandomMat(10, 16, 1, 17))
           || test_matmul(RandomMat(14, 20, 8), RandomMat(9, 14, 1, 18))

           || test_matmul_transb(RandomMat(14, 23, 10), RandomMat(14, 5, 1, 16))
           || test_matmul_transb(RandomMat(16, 22, 9), RandomMat(16, 10, 1, 17))
           || test_matmul_transb(RandomMat(14, 20, 8), RandomMat(14, 9, 1, 18));
}

static int test_matmul_14()
{
    return 0
           || test_matmul(RandomMat(14, 23, 10, 1), RandomMat(5, 14, 1, 16))
           || test_matmul(RandomMat(16, 22, 9, 1), RandomMat(10, 16, 1, 17))
           || test_matmul(RandomMat(14, 20, 8, 1), RandomMat(9, 14, 1, 18))

           || test_matmul_transb(RandomMat(14, 23, 10, 1), RandomMat(14, 5, 1, 16))
           || test_matmul_transb(RandomMat(16, 22, 9, 1), RandomMat(16, 10, 1, 17))
           || test_matmul_transb(RandomMat(14, 20, 8, 1), RandomMat(14, 9, 1, 18));
}

static int test_matmul_15()
{
    return 0
           || test_matmul(RandomMat(14, 23, 10, 16), RandomMat(5, 14, 10, 16))
           || test_matmul(RandomMat(16, 22, 9, 17), RandomMat(10, 16, 9, 17))
           || test_matmul(RandomMat(14, 20, 8, 18), RandomMat(9, 14, 8, 18))

           || test_matmul_transb(RandomMat(14, 23, 10, 16), RandomMat(14, 5, 10, 16))
           || test_matmul_transb(RandomMat(16, 22, 9, 17), RandomMat(16, 10, 9, 17))
           || test_matmul_transb(RandomMat(14, 20, 8, 18), RandomMat(14, 9, 8, 18));
}

#if NCNN_VALIDATION
static int test_matmul_invalid_shape(const ncnn::Mat& a, const ncnn::Mat& b, int transB)
{
    ncnn::Layer* op = ncnn::create_layer_cpu(ncnn::layer_to_index("MatMul"));

    ncnn::ParamDict pd;
    pd.set(0, transB);
    op->load_param(pd);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;

    op->create_pipeline(opt);

    std::vector<ncnn::Mat> as(2);
    as[0] = a;
    as[1] = b;
    std::vector<ncnn::Mat> tops(1);

    int ret = op->forward(as, tops, opt);

    op->destroy_pipeline(opt);
    delete op;

    if (ret != -1)
    {
        fprintf(stderr, "test_matmul_invalid_shape expected -1 got %d a.dims=%d a=(%d %d %d %d) b.dims=%d b=(%d %d %d %d) transB=%d\n", ret, a.dims, a.w, a.h, a.d, a.c, b.dims, b.w, b.h, b.d, b.c, transB);
        return -1;
    }

    return 0;
}

static int test_matmul_invalid_shapes()
{
    // mismatched reduction dimension (K)
    return 0
           || test_matmul_invalid_shape(RandomMat(8), RandomMat(4), 0)
           || test_matmul_invalid_shape(RandomMat(4), RandomMat(8, 2), 0)
           || test_matmul_invalid_shape(RandomMat(8, 2), RandomMat(4, 7), 0)
           || test_matmul_invalid_shape(RandomMat(8, 2), RandomMat(4, 2), 1)
           || test_matmul_invalid_shape(RandomMat(8, 2), RandomMat(4), 0)
           || test_matmul_invalid_shape(RandomMat(8, 2), RandomMat(4), 1)
           // mismatched K on batched inputs
           || test_matmul_invalid_shape(RandomMat(6, 3, 2), RandomMat(5, 7, 2), 0)
           || test_matmul_invalid_shape(RandomMat(6, 3, 2), RandomMat(7, 6, 2), 1)
           || test_matmul_invalid_shape(RandomMat(6, 3, 2, 4), RandomMat(5, 7, 2, 4), 0)
           || test_matmul_invalid_shape(RandomMat(6, 3, 2, 4), RandomMat(7, 6, 2, 4), 1)
           // incompatible batch dimensions
           || test_matmul_invalid_shape(RandomMat(6, 3, 2), RandomMat(5, 6, 3), 0)
           || test_matmul_invalid_shape(RandomMat(6, 3, 2), RandomMat(6, 5, 3), 1)
           || test_matmul_invalid_shape(RandomMat(6, 3, 2, 4), RandomMat(5, 6, 3, 4), 0)
           || test_matmul_invalid_shape(RandomMat(6, 3, 2, 4), RandomMat(5, 6, 2, 5), 0);
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
#if NCNN_VALIDATION
           || test_matmul_invalid_shapes()
#endif // NCNN_VALIDATION
           || test_matmul_0()
           || test_matmul_1()
           || test_matmul_2()
           || test_matmul_3()
           || test_matmul_4()
           || test_matmul_5()
           || test_matmul_6()
           || test_matmul_7()
           || test_matmul_8()
           || test_matmul_9()
           || test_matmul_10()
           || test_matmul_11()
           || test_matmul_12()
           || test_matmul_13()
           || test_matmul_14()
           || test_matmul_15();
}
