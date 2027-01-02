// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#if NCNN_ARM82
static int test_gemm_fp16sa_scale(float alpha, float beta, int constantC, float expected)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    pd.set(6, constantC);
    pd.set(10, 0);

    std::vector<ncnn::Mat> a(2);
    a[0].create(1, 1);
    a[1].create(1, 1);
    a[0][0] = 0.25f;
    a[1][0] = 0.25f;

    ncnn::Mat C(1);
    C[0] = 0.75f;
    std::vector<ncnn::Mat> weights;
    if (constantC)
        weights.push_back(C);
    else
        a.push_back(C);

    ncnn::Option opt;
    opt.use_packing_layout = false;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;

    std::vector<ncnn::Mat> c;
    int ret = test_layer_cpu(ncnn::LayerType::Gemm, pd, weights, opt, a, 1, c, std::vector<ncnn::Mat>(), 0);
    if (ret != 0 || c[0][0] != expected)
    {
        fprintf(stderr, "test_gemm_fp16sa_scale failed alpha=%f beta=%f constantC=%d expected=%f\n", alpha, beta, constantC, expected);
        return -1;
    }

    return 0;
}

static int test_gemm_fp16sa_scale()
{
    if (!ncnn::cpu_support_arm_asimdhp())
        return 0;

    // keep alpha and beta in fp32 for both constant and dynamic C
    return 0
           || test_gemm_fp16sa_scale(65536.f, 1.f, 0, 53248.f)
           || test_gemm_fp16sa_scale(1.f, 65536.f, 1, 49152.f)
           || test_gemm_fp16sa_scale(1.f, 65536.f, 0, 49152.f)
           || test_gemm_fp16sa_scale(1.f, 1.1f, 1, 0.8876953125f)
           || test_gemm_fp16sa_scale(1.f, 1.1f, 0, 0.8876953125f);
}
#endif // NCNN_ARM82

static float test_gemm_pow2(int exponent)
{
    union
    {
        unsigned int u;
        float f;
    } tmp;
    tmp.u = (unsigned int)(exponent + 127) << 23;
    return tmp.f;
}

static ncnn::Option gemm_bf16_option()
{
    ncnn::Option opt;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_uniform = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = true;
    opt.use_bf16_storage = false;
    opt.use_cooperative_matrix = true;
    return opt;
}

static int test_gemm_bf16_coopmat(int M, int N, int K, int transA, int transB, int output_transpose, int constantA, int constantB, int constantC, int broadcast_type_C, int fallback_rows = 0, int fallback_columns = 0)
{
    ncnn::Mat A = transA ? ncnn::Mat(M, K) : ncnn::Mat(K, M);
    ncnn::Mat B = transB ? ncnn::Mat(K, N) : ncnn::Mat(N, K);

    // ordinary products are near one, all inputs are exact in bf16
    const float large = test_gemm_pow2(40);
    const float small = test_gemm_pow2(-40);
    const int i0 = (M - fallback_rows) / 2;
    for (int i = 0; i < M; i++)
    {
        for (int k = 0; k < K; k++)
        {
            float v = (128 + (i * 11 + k * 3) % 64) / 128.f * test_gemm_pow2(20 + i % 5 - 2);
            if (i >= i0 && i < i0 + fallback_rows)
                v = k == 0 ? large : k == 1 ? small : 0.f;
            else if (i == M - 1)
                v = 0.f;

            if (transA)
                A.row(k)[i] = v;
            else
                A.row(i)[k] = v;
        }
    }

    const int j0 = (N - fallback_columns) / 2;
    for (int j = 0; j < N; j++)
    {
        for (int k = 0; k < K; k++)
        {
            float v = -(128 + (j * 13 + k * 5) % 64) / 128.f * test_gemm_pow2(-20 + j % 5 - 2);
            if (j >= j0 && j < j0 + fallback_columns)
                v = k == 0 ? small : k == 1 ? large : 0.f;
            else if (j == N - 1)
                v = 0.f;

            if (transB)
                B.row(j)[k] = v;
            else
                B.row(k)[j] = v;
        }
    }

    ncnn::Mat C;
    if (broadcast_type_C == 0) C.create(1);
    if (broadcast_type_C == 1) C.create(M);
    if (broadcast_type_C == 2) C.create(1, M);
    if (broadcast_type_C == 3) C.create(N, M);
    if (broadcast_type_C == 4) C.create(N, 1);
    for (int i = 0; i < C.w * C.h; i++)
    {
        ((float*)C)[i] = 8 + i % 13;
    }

    ncnn::ParamDict pd;
    pd.set(0, 1.5f);
    pd.set(1, 0.75f);
    pd.set(2, transA);
    pd.set(3, transB);
    pd.set(4, constantA);
    pd.set(5, constantB);
    pd.set(6, constantC);
    pd.set(7, M);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, broadcast_type_C);
    pd.set(14, output_transpose);

    std::vector<ncnn::Mat> weights;
    if (constantA) weights.push_back(A);
    if (constantB) weights.push_back(B);
    if (constantC && !C.empty()) weights.push_back(C);

    std::vector<ncnn::Mat> a;
    if (!constantA) a.push_back(A);
    if (!constantB) a.push_back(B);
    if (!constantC && !C.empty()) a.push_back(C);

    const ncnn::Option opt = gemm_bf16_option();

    // reciprocal powers of two give an exact result
    const float epsilon = fallback_rows == M && fallback_columns == N ? 0.f : 0.008f;
    int ret = test_layer(ncnn::LayerType::Gemm, pd, weights, opt, a, 1, std::vector<ncnn::Mat>(), epsilon);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_bf16_coopmat failed M=%d N=%d K=%d transA=%d transB=%d output_transpose=%d constantA=%d constantB=%d constantC=%d broadcast_type_C=%d fallback_rows=%d fallback_columns=%d\n", M, N, K, transA, transB, output_transpose, constantA, constantB, constantC, broadcast_type_C, fallback_rows, fallback_columns);
    }

    return ret;
}

static int test_gemm_bf16_coopmat()
{
    return 0
           || test_gemm_bf16_coopmat(16, 20, 17, 0, 0, 0, 0, 0, 1, -1)
           || test_gemm_bf16_coopmat(13, 11, 19, 0, 1, 0, 1, 0, 1, 1)
           || test_gemm_bf16_coopmat(12, 9, 20, 1, 0, 1, 0, 1, 0, 2)
           || test_gemm_bf16_coopmat(17, 12, 23, 1, 1, 0, 1, 1, 0, 3)
           || test_gemm_bf16_coopmat(20, 13, 21, 0, 1, 1, 0, 1, 1, 4)
           || test_gemm_bf16_coopmat(9, 16, 13, 1, 0, 0, 1, 0, 0, 3)
           || test_gemm_bf16_coopmat(16, 12, 19, 0, 1, 0, 0, 0, 1, -1, 16, 12)
           || test_gemm_bf16_coopmat(13, 11, 17, 1, 0, 1, 1, 0, 1, -1, 13, 11)
           || test_gemm_bf16_coopmat(12, 9, 20, 0, 0, 0, 0, 1, 1, -1, 12, 9)
           // fp32 fallback tiles next to cooperative matrix tiles
           || test_gemm_bf16_coopmat(150, 130, 45, 0, 1, 0, 0, 0, 1, -1, 1, 1)
           || test_gemm_bf16_coopmat(136, 100, 37, 1, 0, 1, 0, 0, 1, -1, 1, 1)
           || test_gemm_bf16_coopmat(150, 130, 45, 0, 1, 0, 0, 1, 1, -1, 75, 0)
           || test_gemm_bf16_coopmat(120, 140, 33, 1, 1, 1, 0, 1, 1, -1, 60, 0)
           || test_gemm_bf16_coopmat(130, 150, 45, 0, 0, 0, 1, 0, 1, -1, 0, 75)
           || test_gemm_bf16_coopmat(13, 257, 17, 1, 1, 0, 1, 1, 1, -1, 0, 128)
           || test_gemm_bf16_coopmat(100, 136, 70, 1, 1, 0, 1, 0, 1, -1);
}

#if NCNN_VULKAN
static int compare_gemm_bf16_gpu(const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights, const std::vector<ncnn::Mat>& a, ncnn::Option opt = gemm_bf16_option())
{
    std::vector<ncnn::Mat> expected;
    opt.use_cooperative_matrix = false;
    int ret = test_layer_gpu(ncnn::LayerType::Gemm, pd, weights, opt, a, 1, expected, std::vector<ncnn::Mat>(), 0);
    if (ret != 0)
        return ret == 233 ? 0 : ret;

    std::vector<ncnn::Mat> actual;
    opt.use_cooperative_matrix = true;
    ret = test_layer_gpu(ncnn::LayerType::Gemm, pd, weights, opt, a, 1, actual, expected, 0);
    if (ret != 0)
        return ret == 233 ? 0 : ret;
    return CompareMat(expected, actual, 0.f);
}

static int test_gemm_bf16_exponent_range(const float (&arow)[4], const float (&bcol)[4], float alpha)
{
    std::vector<ncnn::Mat> a(2);
    a[0].create(5, 4);
    a[1].create(4, 5);
    a[0].fill(0.f);
    a[1].fill(0.f);
    for (int i = 0; i < 4; i++)
    {
        for (int k = 0; k < 4; k++)
        {
            a[0].row(i)[k] = arow[k];
            a[1].row(k)[i] = bcol[k];
        }
    }

    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(6, 1);
    pd.set(10, -1);

    int ret = compare_gemm_bf16_gpu(pd, std::vector<ncnn::Mat>(), a);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_bf16_exponent_range failed a0=%g a1=%g b0=%g b1=%g alpha=%g\n", arow[0], arow[1], bcol[0], bcol[1], alpha);
    }
    return ret;
}

static int test_gemm_bf16_bias()
{
    std::vector<ncnn::Mat> a(2);
    a[0].create(2, 2);
    a[1].create(2, 2);
    a[0].fill(0.f);
    a[1].fill(0.f);
    a[0].row(0)[0] = -256.f;
    a[0].row(0)[1] = 1.f;
    a[1].row(0)[0] = 256.f;
    a[1].row(1)[0] = 1.f;

    // the first output is 1, the zero row and column retain the bias
    std::vector<ncnn::Mat> weights(1, ncnn::Mat(1));
    weights[0][0] = 65536.f;

    ncnn::ParamDict pd;
    pd.set(6, 1);
    pd.set(10, 0);
    int ret = compare_gemm_bf16_gpu(pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_bf16_bias failed with scalar bias\n");
    }
    return ret;
}

static int test_gemm_bf16_fallback_columns()
{
    const float large = test_gemm_pow2(15);
    const float small = test_gemm_pow2(-15);

    std::vector<ncnn::Mat> a(1, ncnn::Mat(3, 4));
    a[0].fill(0.f);
    for (int i = 0; i < 3; i++)
        a[0].row(i)[i] = large;
    a[0].row(3)[0] = small;

    // Columns 0 and 2 need fp32 in either orientation. Their small values have opposite signs.
    std::vector<ncnn::Mat> weights(2);
    weights[0].create(3, 3);
    weights[1].create(3);
    for (int j = 0; j < 3; j++)
        weights[1][j] = 2.f * (j + 1);

    ncnn::Mat& B = weights[0];
    B.fill(0.f);
    B.row(0)[0] = large;
    B.row(0)[2] = small;
    B.row(1)[1] = 2.f * small;
    B.row(2)[0] = -small;
    B.row(2)[2] = large;

    ncnn::ParamDict pd;
    pd.set(0, 1.5f);
    pd.set(1, 0.5f);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, 3);
    pd.set(9, 3);
    pd.set(10, 4);
    if (compare_gemm_bf16_gpu(pd, weights, a) != 0)
    {
        fprintf(stderr, "test_gemm_bf16_fallback_columns failed with bf16 packed\n");
        return -1;
    }

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    if (info.support_bf16_storage() && !info.support_bf16_cooperative_matrix())
    {
        ncnn::Option opt = gemm_bf16_option();
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = true;
        if (compare_gemm_bf16_gpu(pd, weights, a, opt) != 0)
        {
            fprintf(stderr, "test_gemm_bf16_fallback_columns failed with bf16 storage\n");
            return -1;
        }
    }

    // The last A row now forces the whole workgroup to read the original bf16 columns.
    a[0].row(3)[1] = large;
    pd.set(3, 1);
    pd.set(11, 1);
    pd.set(14, 1);
    int ret = compare_gemm_bf16_gpu(pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_bf16_fallback_columns failed with workgroup fallback transB=1 output_transpose=1\n");
    }
    return ret;
}

static int test_gemm_vulkan(int M, int N, int K, int transA, int transB, int output_transpose, int output_N1M, const ncnn::Option& opt)
{
    std::vector<ncnn::Mat> a(3);
    a[0] = RandomMat(transA ? M : K, transA ? K : M, -0.25f, 0.25f);
    a[1] = RandomMat(transB ? K : N, transB ? N : K, -0.25f, 0.25f);
    a[2] = RandomMat(N, M, -0.25f, 0.25f);

    ncnn::ParamDict pd;
    pd.set(0, 0.75f);
    pd.set(1, 0.5f);
    pd.set(2, transA);
    pd.set(3, transB);
    pd.set(11, output_N1M);
    pd.set(12, 1);
    pd.set(14, output_transpose);

    int ret = test_layer(ncnn::LayerType::Gemm, pd, std::vector<ncnn::Mat>(), opt, a, 1, std::vector<ncnn::Mat>(), 0.002f, TEST_LAYER_DISABLE_CPU_TESTING);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_vulkan failed M=%d N=%d K=%d transA=%d transB=%d output_transpose=%d output_N1M=%d fp16_packed=%d subgroup=%d local_memory=%d\n", M, N, K, transA, transB, output_transpose, output_N1M, opt.use_fp16_packed, opt.use_subgroup_ops, opt.use_shader_local_memory);
    }

    return ret;
}

static int test_gemm_vulkan()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::Option fp32;
    fp32.use_fp16_storage = false;
    fp32.use_fp16_packed = false;
    fp32.use_fp16_uniform = false;
    fp32.use_fp16_arithmetic = false;
    fp32.use_cooperative_matrix = false;
    fp32.use_shader_local_memory = false;
    fp32.use_subgroup_ops = true;

    ncnn::Option fp16 = fp32;
    fp16.use_fp16_packed = true;

    ncnn::Option plain = fp16;
    plain.use_subgroup_ops = false;

    ncnn::Option shared_fp16 = fp16;
    shared_fp16.use_shader_local_memory = true;

    ncnn::Option shared_fp32 = fp32;
    shared_fp32.use_shader_local_memory = true;
    shared_fp32.use_subgroup_ops = false;

    return 0
           || test_gemm_vulkan(35, 28, 32, 1, 0, 0, 0, fp32)
           || test_gemm_vulkan(35, 28, 32, 1, 0, 0, 0, fp16)
           || test_gemm_vulkan(35, 29, 20, 1, 0, 1, 1, fp16)
           || test_gemm_vulkan(21, 13, 19, 0, 1, 1, 1, fp16)
           || test_gemm_vulkan(17, 18, 1, 0, 0, 0, 0, fp16)
           || test_gemm_vulkan(35, 29, 20, 1, 0, 1, 0, plain)
           || test_gemm_vulkan(37, 39, 19, 1, 0, 1, 0, plain)
           || test_gemm_vulkan(33, 35, 21, 0, 1, 0, 1, plain)
           || test_gemm_vulkan(37, 39, 19, 1, 0, 1, 0, shared_fp16)
           || test_gemm_vulkan(36, 40, 24, 0, 1, 0, 1, shared_fp32);
}

static int test_gemm_bf16_gpu()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();
    if (!info.support_bf16_packed() || !info.support_cooperative_matrix() || !info.support_fp16_arithmetic())
        return 0;

    const float a29[4] = {test_gemm_pow2(15), test_gemm_pow2(-14), 0.f, 0.f};
    const float b29[4] = {test_gemm_pow2(-15), test_gemm_pow2(14), 0.f, 0.f};
    const float a30[4] = {test_gemm_pow2(15), test_gemm_pow2(-15), 0.f, 0.f};
    const float b30[4] = {test_gemm_pow2(-15), test_gemm_pow2(15), 0.f, 0.f};
    const float large = test_gemm_pow2(127);
    const float overflow[4] = {large, large, -large, -large};
    const float ones[4] = {1.f, 1.f, 1.f, 1.f};
    const float tiny = test_gemm_pow2(-75);
    const float underflow[4] = {tiny, tiny, 0.f, 0.f};

    return 0
           || test_gemm_bf16_exponent_range(a29, b29, 1.f)
           || test_gemm_bf16_exponent_range(a30, b30, 1.f)
           || test_gemm_bf16_exponent_range(overflow, ones, 1.f)
           || test_gemm_bf16_exponent_range(underflow, underflow, large)
           || test_gemm_bf16_bias()
           || test_gemm_bf16_fallback_columns();
}
#endif // NCNN_VULKAN

#if NCNN_VALIDATION
static int test_gemm_load_param()
{
    ncnn::ParamDict base;
    base.set(4, 1);
    base.set(7, 8);
    base.set(9, 8);
    if (test_layer_param(ncnn::LayerType::Gemm, base, 0) != 0)
        return -1;

    return test_layer_param(ncnn::LayerType::Gemm, base, 7, -1, -1);
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
#if NCNN_ARM82
           || test_gemm_fp16sa_scale()
#endif // NCNN_ARM82
           || test_gemm_bf16_coopmat()
#if NCNN_VULKAN
           || test_gemm_bf16_gpu()
           || test_gemm_vulkan()
#endif // NCNN_VULKAN
#if NCNN_VALIDATION
           || test_gemm_load_param()
#endif // NCNN_VALIDATION
           ;
}
