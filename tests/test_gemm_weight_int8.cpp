// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "datareader.h"
#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <string.h>

#if NCNN_WEIGHT_QUANT
static ncnn::ParamDict make_gemm_param(int quantize_term, int N, int K)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);              // transB
    pd.set(5, 1);              // constantB
    pd.set(6, 1);              // constantC
    pd.set(8, N);              // constantN
    pd.set(9, K);              // constantK
    pd.set(10, -1);            // constant_broadcast_type_C
    pd.set(18, quantize_term); // quantize_term
    return pd;
}

static ncnn::Option gemm_option()
{
    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    return opt;
}

// sign of an entry in the Kronecker power of the regular 4x4 Hadamard matrix
static int convrot_sign(int i, int j, int group)
{
    int sign = 1;
    for (int g = group; g > 1; g /= 4)
    {
        if (i % 4 + j % 4 == 3)
            sign = -sign;
        i /= 4;
        j /= 4;
    }
    return sign;
}

static int test_gemm_weight_packed(int quantize_term, int M, int N, int K, const ncnn::Option& opt, int transA, int output_transpose, int scale_fp32 = 0, int group_size = 16)
{
    const int weight_bits = quantize_term == 905 ? 6 : 4;
    const bool convrot = quantize_term == 906 || quantize_term == 907;
    const bool native_wq = quantize_term < 900;
    const int block_size = native_wq ? 32 << (quantize_term % 10) : quantize_term == 903 ? 32 : convrot ? K : 256;
    const int has_input_scale = native_wq && quantize_term >= 430;
    ncnn::ParamDict pd = make_gemm_param(quantize_term, N, K);
    pd.set(0, 0.5f);
    pd.set(1, 2.f);
    pd.set(2, transA);
    pd.set(10, 4);
    pd.set(14, output_transpose);

    const bool k_quant = quantize_term == 904 || quantize_term == 905;
    const int blocks = (K - 1) / block_size + 1;
    std::vector<ncnn::Mat> weights(convrot ? 5 : k_quant ? 4 : 3 + has_input_scale);
    weights[0] = RandomS8Mat((K * weight_bits + 7) / 8, N);
    weights[1] = RandomMat(N, 1);
    if (native_wq)
    {
        pd.set(22, block_size);
        weights[2].create(blocks, N);
        weights[2].fill(32.f);
        if (has_input_scale)
        {
            weights[3].create(K);
            weights[3].fill(2.f);
        }
    }
    else if (convrot)
    {
        pd.set(23, 16);
        pd.set(24, group_size);
        pd.set(25, scale_fp32);
        weights[2].create(1, N);
        weights[3].create(K / group_size, N, (size_t)(scale_fp32 ? 4u : 1u));
        weights[4].create(16);
        for (int i = 0; i < 16; i++)
            weights[4][i] = (i - 7) * (i % 3 + 1.f);
        for (int j = 0; j < N; j++)
        {
            weights[2][j] = (j + 1) / 2048.f;
            for (int g = 0; g < K / group_size; g++)
            {
                if (scale_fp32)
                    weights[3].row(j)[g] = g % 2 == 0 ? 1.5f : 16.f;
                else
                    weights[3].row<unsigned char>(j)[g] = g % 2 == 0 ? 0x3c : 0x58;
            }
        }
    }
    else if (k_quant)
    {
        weights[2].create(quantize_term == 904 ? blocks * 2 : blocks, N);
        weights[3] = RandomS8Mat(K / 16, N);
        for (int j = 0; j < N; j++)
        {
            for (int g = 0; g < blocks; g++)
            {
                if (quantize_term == 904)
                {
                    weights[2].row(j)[g * 2] = (g + 1) / 4096.f;
                    weights[2].row(j)[g * 2 + 1] = (g + 2) / 1024.f;
                }
                else
                    weights[2].row(j)[g] = -(g + 1) / 32768.f;
            }
            if (quantize_term == 904)
            {
                unsigned char* ptr = weights[3].row<unsigned char>(j);
                for (int g = 0; g < K / 16; g++)
                    ptr[g] &= 63;
            }
        }
    }
    else
    {
        weights[2].create(blocks * 2, N, (size_t)1u);
        unsigned char* ptr = weights[2];
        for (int i = 0; i < N * blocks; i++)
        {
            const float d = i % 3 == 0 ? 0.f : i % 3 == 1 ? -0.03125f : 0.015625f;
            const unsigned short h = ncnn::float32_to_float16(d);
            *ptr++ = (unsigned char)h;
            *ptr++ = (unsigned char)(h >> 8);
        }
    }

    // use the same int8 grid for the float and quantized activation paths
    ncnn::Mat A(transA ? M : K, transA ? K : M);
    for (int i = 0; i < M; i++)
    {
        for (int k = 0; k < K; k++)
        {
            const float scale = i == 1 ? 0.f : 1.f / (128 << (k / block_size % 3));
            float v = k % block_size == 0 ? 127.f : (i * 5 + k * 11) % 251 - 125.f;
            if (convrot)
                v = k % 16 == i % 16 ? (k < 16 ? 127.f : 51.f) * 4 : 0.f;

            A.row(transA ? k : i)[transA ? i : k] = v * scale;
        }
    }

    const int flag = opt.use_vulkan_compute ? TEST_LAYER_DISABLE_CPU_TESTING : TEST_LAYER_DISABLE_GPU_TESTING | TEST_LAYER_ENABLE_THREADING;
    const int ret = test_layer(ncnn::layer_to_index("Gemm"), pd, weights, opt, A, ncnn::Mat(), opt.use_fp16_storage ? 0.003f : 0.001f, flag);
    if (ret != 0)
        fprintf(stderr, "test_gemm_weight_packed failed quantize_term=%d M=%d N=%d K=%d transA=%d output_transpose=%d scale_fp32=%d group_size=%d int8=%d vulkan=%d fp16=%d cm=%d local_memory=%d\n",
                quantize_term, M, N, K, transA, output_transpose, scale_fp32, group_size, opt.use_int8_inference, opt.use_vulkan_compute, opt.use_fp16_storage, opt.use_cooperative_matrix, opt.use_shader_local_memory);

    return ret;
}

static int test_gemm_w4a8(const ncnn::Option& opt)
{
    return 0
           || test_gemm_weight_packed(420, 1, 1, 1, opt, 1, 1)
           || test_gemm_weight_packed(420, 16, 8, 32, opt, 0, 0)
           || test_gemm_weight_packed(420, 17, 19, 35, opt, 1, 1)
           || test_gemm_weight_packed(420, 15, 7, 45, opt, 0, 0)
           || test_gemm_weight_packed(421, 17, 19, 67, opt, 0, 0)
           || test_gemm_weight_packed(430, 17, 19, 35, opt, 1, 0)
           || test_gemm_weight_packed(431, 7, 11, 131, opt, 1, 1)
           || test_gemm_weight_packed(432, 16, 32, 256, opt, 0, 0);
}

static int test_gemm_q4_0(const ncnn::Option& opt)
{
    return 0
           || test_gemm_weight_packed(903, 1, 37, 96, opt, 1, 1)
           || test_gemm_weight_packed(903, 16, 8, 32, opt, 0, 0)
           || test_gemm_weight_packed(903, 25, 35, 512, opt, 1, 1)
           || test_gemm_weight_packed(903, 16, 32, 256, opt, 0, 0);
}

static int test_gemm_q4_k(const ncnn::Option& opt)
{
    return 0
           || test_gemm_weight_packed(904, 1, 7, 32, opt, 0, 0)
           || test_gemm_weight_packed(904, 17, 13, 416, opt, 1, 1)
           || test_gemm_weight_packed(904, 17, 13, 512, opt, 1, 1)
           || test_gemm_weight_packed(904, 16, 16, 512, opt, 0, 0)
           || test_gemm_weight_packed(904, 16, 16, 896, opt, 0, 0);
}

static int test_gemm_q6_k(const ncnn::Option& opt)
{
    return 0
           || test_gemm_weight_packed(905, 1, 7, 16, opt, 0, 0)
           || test_gemm_weight_packed(905, 10, 11, 272, opt, 1, 0)
           || test_gemm_weight_packed(905, 10, 11, 512, opt, 0, 1)
           || test_gemm_weight_packed(905, 16, 16, 512, opt, 0, 0);
}

static int test_gemm_convrot_codebook(const ncnn::Option& opt)
{
    return 0
           || test_gemm_weight_packed(906, 16, 16, 256, opt, 0, 0)
           || test_gemm_weight_packed(906, 3, 7, 48, opt, 1, 1)
           || test_gemm_weight_packed(906, 3, 7, 48, opt, 0, 1, 0, 4)
           || test_gemm_weight_packed(906, 16, 19, 256, opt, 0, 1, 1)
           || test_gemm_weight_packed(906, 16, 19, 256, opt, 1, 0, 1, 32)
           || test_gemm_weight_packed(907, 9, 11, 64, opt, 1, 1)
           || test_gemm_weight_packed(907, 9, 11, 64, opt, 0, 0, 1, 8);
}

static int test_gemm_weight_packed_cpu()
{
    ncnn::Option opt = gemm_option();
    opt.use_packing_layout = false;
    opt.num_threads = 4;
    opt.use_int8_inference = false;

    ncnn::Option opt_int8 = opt;
    opt_int8.use_int8_inference = true;

    return 0
           || test_gemm_w4a8(opt)
           || test_gemm_w4a8(opt_int8)
           || test_gemm_q4_0(opt)
           || test_gemm_q4_k(opt)
           || test_gemm_q6_k(opt)
           || test_gemm_q4_0(opt_int8)
           || test_gemm_q4_k(opt_int8)
           || test_gemm_q6_k(opt_int8)
           || test_gemm_convrot_codebook(opt)
           || test_gemm_convrot_codebook(opt_int8)
           || test_gemm_weight_packed(903, 1, 23, 4096, opt_int8, 0, 0)
           || test_gemm_weight_packed(904, 2, 9, 288, opt_int8, 0, 0)
           || test_gemm_weight_packed(904, 3, 9, 288, opt_int8, 1, 0)
           || test_gemm_weight_packed(904, 7, 9, 288, opt_int8, 0, 1)
           || test_gemm_weight_packed(904, 15, 9, 288, opt_int8, 1, 1)
           || test_gemm_weight_packed(904, 1, 9, 4096, opt_int8, 0, 1)
           || test_gemm_weight_packed(904, 31, 23, 288, opt_int8, 1, 0)
           || test_gemm_weight_packed(905, 2, 9, 272, opt_int8, 0, 0)
           || test_gemm_weight_packed(905, 3, 9, 272, opt_int8, 1, 0)
           || test_gemm_weight_packed(905, 7, 9, 272, opt_int8, 0, 1)
           || test_gemm_weight_packed(905, 15, 9, 272, opt_int8, 1, 1)
           || test_gemm_weight_packed(905, 1, 9, 4096, opt_int8, 1, 0)
           || test_gemm_weight_packed(905, 31, 23, 304, opt_int8, 0, 1)
           || test_gemm_weight_packed(906, 1, 31, 512, opt_int8, 0, 0, 1)
           || test_gemm_weight_packed(906, 1, 31, 512, opt_int8, 1, 1, 1, 4)
           || test_gemm_weight_packed(906, 31, 31, 512, opt_int8, 0, 0, 0, 8)
           || test_gemm_weight_packed(907, 1, 31, 512, opt, 1, 1, 1)
           || test_gemm_weight_packed(904, 65, 7, 896, opt_int8, 0, 1)
           || test_gemm_weight_packed(904, 73, 9, 416, opt, 1, 0)
           || test_gemm_weight_packed(905, 81, 13, 272, opt_int8, 1, 0)
           || test_gemm_weight_packed(905, 73, 9, 528, opt, 0, 1)
           || test_gemm_weight_packed(906, 65, 7, 64, opt_int8, 0, 1)
           || test_gemm_weight_packed(906, 17, 19, 864, opt_int8, 1, 1, 0, 48)
           || test_gemm_weight_packed(907, 17, 19, 864, opt, 0, 1, 1, 48)
           || test_gemm_weight_packed(907, 73, 9, 48, opt, 1, 0);
}

static int test_gemm_weight_int8(int quantize_term, int M, int N, int K, const ncnn::Option& opt, int group = 0, int transA = 0, int output_transpose = 0, int output_N1M = 0, int tile = 0, int output_elempack = 0)
{
    const int block_size = quantize_term == 900 ? 32 : K;
    const int blocks = K / block_size;

    ncnn::Mat A(transA ? M : K, transA ? K : M);
    ncnn::Mat A_ref(A.w, A.h);
    for (int m = 0; m < M; m++)
    {
        for (int k = 0; k < K; k++)
        {
            // on the int8 grid, the float and dynamically quantized paths share a reference
            const float scale = m == 1 ? 0.f : 1.f / (128 << ((m + k / block_size) % 3));
            float ref = (k % block_size == 0 ? 127 : (m * 5 + k * 13) % 61 - 30) * scale;
            float value = ref;
            if (group)
            {
                const int i = k % group;
                const int p = (m * 3 + k / group) % group;
                const float v = ((k / group) % 2 == 0 ? 127 : -127) * scale;
                // a single nonzero input selects one column of the rotation matrix
                value = i == p ? v * sqrtf((float)group) : 0.f;
                ref = v * convrot_sign(i, p, group);
            }

            const int y = transA ? k : m;
            const int x = transA ? m : k;
            A.row(y)[x] = value;
            A_ref.row(y)[x] = ref;
        }
    }

    std::vector<ncnn::Mat> weights(3);
    weights[0].create(K, N, (size_t)1u);
    weights[1].create(N, 1);
    if (quantize_term == 900)
        weights[2].create(N * blocks * 2, (size_t)1u);
    else
        weights[2].create(1, N);
    ncnn::Mat B_ref(K, N);
    for (int n = 0; n < N; n++)
    {
        weights[1][n] = (n % 11 - 5) * 0.125f;
        for (int b = 0; b < blocks; b++)
        {
            const float scale = n == 1 && b == 0 ? 0.f : (b % 2 == 0 ? 1.f : -1.f) / (32 << ((n + b) % 4));
            if (quantize_term == 900)
            {
                unsigned char* scales = weights[2];
                const unsigned short fp16 = ncnn::float32_to_float16(scale);
                const int offset = (n * blocks + b) * 2;
                scales[offset] = (unsigned char)fp16;
                scales[offset + 1] = (unsigned char)(fp16 >> 8);
            }
            else
            {
                weights[2][n] = scale;
            }

            for (int k = b * block_size; k < (b + 1) * block_size; k++)
            {
                const signed char v = (signed char)((n * 7 + k * 19) % 256 - 128);
                weights[0].row<signed char>(n)[k] = v;
                B_ref.row(n)[k] = v * scale;
            }
        }
    }

    ncnn::ParamDict pd = make_gemm_param(quantize_term, N, K);
    pd.set(0, 0.5f); // alpha
    pd.set(1, 2.f);  // beta
    pd.set(2, transA);
    pd.set(10, 4); // constant_broadcast_type_C
    pd.set(11, output_N1M);
    pd.set(12, output_elempack);
    pd.set(14, output_transpose);
    pd.set(20, tile);  // constant_TILE_M
    pd.set(21, tile);  // constant_TILE_N
    pd.set(22, tile);  // constant_TILE_K
    pd.set(23, group); // weight_rotation

    const int type = ncnn::layer_to_index("Gemm");
    ncnn::Mat out;
    int ret;
#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        ret = test_layer_gpu(type, pd, weights, opt, A, out, ncnn::Mat(), 0);
    }
    else
#endif // NCNN_VULKAN
    {
        if (opt.use_bf16_storage)
        {
            // ARM can use bf16 internally with a float32 input
            ncnn::Layer* op = ncnn::create_layer_cpu(type);
            if (!op)
                return -1;
            ret = op->load_param(pd);
            if (ret == 0)
                ret = op->load_model(ncnn::ModelBinFromMatArray(weights.data()));
            if (ret == 0)
                ret = op->create_pipeline(opt);
            if (ret == 0)
                ret = op->forward(A, out, opt);
            op->destroy_pipeline(opt);
            delete op;
        }
        else
        {
            ret = test_layer_cpu(type, pd, weights, opt, A, out, ncnn::Mat(), TEST_LAYER_ENABLE_THREADING);
        }
    }

    if (opt.use_vulkan_compute && ret == 233)
        return 0;

    if (ret == 0)
    {
        pd.set(12, 0);
        pd.set(18, 0);
        pd.set(23, 0);
        weights[0] = B_ref;
        weights.resize(2);
        ncnn::Mat ref;
        ret = test_layer_naive(type, pd, weights, A_ref, ref, 0);
        if (ret == 0)
            ret = CompareMat(ref, out, opt.use_bf16_storage ? 0.008f : 0.001f);
    }

    if (ret != 0)
        fprintf(stderr, "test_gemm_weight_int8 failed quantize_term=%d M=%d N=%d K=%d group=%d transA=%d output_transpose=%d output_N1M=%d tile=%d pack=%d int8=%d vulkan=%d fp16=%d bf16=%d\n",
                quantize_term, M, N, K, group, transA, output_transpose, output_N1M, tile, output_elempack, opt.use_int8_inference, opt.use_vulkan_compute, opt.use_fp16_storage, opt.use_bf16_storage);

    return ret;
}

static int test_gemm_weight_int8_reference(int quantize_term, int group, int transA, const ncnn::Mat& A, const std::vector<ncnn::Mat>& weights, const float* expected)
{
    const int N = weights[0].h;
    const int K = transA ? A.h : A.w;
    ncnn::ParamDict pd = make_gemm_param(quantize_term, N, K);
    pd.set(2, transA);
    pd.set(23, group);
    if (quantize_term == 906 || quantize_term == 907)
    {
        pd.set(24, 16);
        pd.set(25, weights[2].elemsize == 4u ? 1 : 0);
    }

    const int type = ncnn::layer_to_index("Gemm");
    ncnn::Mat ref[2];
    for (int i = 0; i < 2; i++)
    {
        ncnn::Option opt = gemm_option();
        opt.use_packing_layout = false;
        opt.use_int8_inference = i != 0;
        opt.num_threads = 1;

        ncnn::Layer* op = ncnn::create_layer_naive(type);
        if (!op)
            return -1;
        int ret = op->load_param(pd);
        if (ret == 0)
            ret = op->load_model(ncnn::ModelBinFromMatArray(weights.data()));
        if (ret == 0)
            ret = op->create_pipeline(opt);
        if (ret == 0)
            ret = op->forward(A, ref[i], opt);

        ncnn::Mat ref_threaded;
        opt.num_threads = 4;
        if (ret == 0)
            ret = op->forward(A, ref_threaded, opt);
        op->destroy_pipeline(opt);
        delete op;

        if (ret != 0 || CompareMat(ref[i], ref_threaded) != 0)
        {
            fprintf(stderr, "test_gemm_weight_int8_reference naive failed term=%d group=%d transA=%d int8=%d\n", quantize_term, group, transA, i);
            return -1;
        }

        if (expected && !NearlyEqual(ref[i][0], expected[i], 0.001f))
        {
            fprintf(stderr, "test_gemm_weight_int8_activation failed term=%d int8=%d expected=%f actual=%f\n", quantize_term, i, expected[i], ref[i][0]);
            return -1;
        }

        ncnn::Mat out;
        ret = test_layer_cpu(type, pd, weights, opt, A, out, ncnn::Mat(), TEST_LAYER_ENABLE_THREADING);
        if (ret != 0 || CompareMat(ref[i], out) != 0)
        {
            fprintf(stderr, "test_gemm_weight_int8_reference cpu failed term=%d group=%d transA=%d int8=%d\n", quantize_term, group, transA, i);
            return -1;
        }

#if NCNN_VULKAN
        if (ncnn::get_gpu_count() > 0)
        {
            opt.use_packing_layout = true;
            opt.use_cooperative_matrix = false;
            ncnn::Mat out_gpu;
            ret = test_layer_gpu(type, pd, weights, opt, A, out_gpu, ncnn::Mat(), 0);
            if (ret == 233)
                continue;

            int ref_index = quantize_term == 904 || quantize_term == 905 ? 0 : i;
            if ((quantize_term == 902 || quantize_term == 906) && opt.use_int8_inference)
            {
                // per-channel weights fall back to float without accelerated integer dot
                const ncnn::GpuInfo& info = ncnn::get_gpu_device()->info;
                if (!info.support_VK_KHR_shader_integer_dot_product()
                        || !info.queryShaderIntegerDotProductFeatures().shaderIntegerDotProduct
                        || !info.queryShaderIntegerDotProductProperties().integerDotProduct4x8BitPackedSignedAccelerated)
                    ref_index = 0;
            }
            if (ret != 0 || CompareMat(ref[ref_index], out_gpu) != 0)
            {
                fprintf(stderr, "test_gemm_weight_int8_reference gpu failed term=%d group=%d transA=%d int8=%d\n", quantize_term, group, transA, i);
                return -1;
            }
        }
#endif // NCNN_VULKAN
    }

    return 0;
}

static int test_gemm_weight_int8_reference(int quantize_term, int group, int transA, int M = 7)
{
    const int N = 13;
    const int K = 96;

    // use the same off-grid activations for floating-point and int8 inference
    ncnn::Mat A = transA ? RandomMat(M, K) : RandomMat(K, M);
    std::vector<ncnn::Mat> weights(2);
    weights[0] = RandomS8Mat(K, N);
    if (quantize_term == 900)
    {
        weights[1].create(K / 32 * 2, N, (size_t)1u);
        unsigned char* ptr = weights[1];
        for (int i = 0; i < N * K / 32; i++)
        {
            const unsigned short d = ncnn::float32_to_float16(RandomFloat(0.001f, 0.01f));
            *ptr++ = (unsigned char)d;
            *ptr++ = (unsigned char)(d >> 8);
        }
    }
    else
    {
        weights[1] = RandomMat(1, N, 0.001f, 0.01f);
    }

    return test_gemm_weight_int8_reference(quantize_term, group, transA, A, weights, 0);
}

static int test_gemm_weight_int8_activation(int quantize_term, float expected_int8)
{
    // k32 has steps 1 and 2, the whole row has step 2
    ncnn::Mat A(64, 1);
    A.fill(0.f);
    A[0] = 127.f;
    A[1] = 0.75f;
    A[32] = 254.f;
    A[33] = 1.5f;

    const float expected[2] = {2.25f, expected_int8};
    if (quantize_term == 904 || quantize_term == 905)
    {
        const int bits = quantize_term == 904 ? 4 : 6;
        std::vector<ncnn::Mat> weights(3);
        weights[0].create(64 * bits / 8, 1, (size_t)1u);
        weights[0].fill<signed char>(0);
        unsigned char* ptr = weights[0];
        ptr[0] = ptr[32 * bits / 8] = 1 << bits;
        weights[1].create(bits == 4 ? 2 : 1, 1);
        weights[1][0] = 1.f;
        if (bits == 4)
            weights[1][1] = 0.f;
        weights[2].create(4, 1, (size_t)1u);
        weights[2].fill<signed char>(1);
        return test_gemm_weight_int8_reference(quantize_term, 0, 0, A, weights, expected);
    }

    const bool int4 = quantize_term == 903 || quantize_term == 420 || quantize_term == 421;
    std::vector<ncnn::Mat> weights(2);
    weights[0].create(int4 ? 32 : 64, 1, (size_t)1u);
    weights[0].fill<signed char>(0);
    signed char* ptr = weights[0];
    if (int4)
    {
        ptr[0] = 16;
        ptr[16] = 16;
    }
    else
    {
        ptr[1] = 1;
        ptr[33] = 1;
    }
    if (quantize_term == 900 || quantize_term == 903)
    {
        weights[1].create(4, 1, (size_t)1u);
        unsigned char* scales = weights[1];
        scales[0] = scales[2] = 0;
        scales[1] = scales[3] = 0x3c; // fp16 1.0
    }
    else
    {
        weights[1].create(quantize_term == 420 ? 2 : 1, 1);
        weights[1].fill(1.f);
    }

    return test_gemm_weight_int8_reference(quantize_term, 0, 0, A, weights, expected);
}

static int test_gemm_q4_k_min()
{
    // isolate the min correction with a negative activation sum
    ncnn::Mat A(32, 1);
    A.fill(-1.f);

    std::vector<ncnn::Mat> weights(3);
    weights[0].create(16, 1, (size_t)1u);
    weights[0].fill<signed char>(0);
    weights[1].create(2, 1);
    weights[1].fill(1.f);
    weights[2].create(2, 1, (size_t)1u);
    weights[2].fill<signed char>(1);

    const float expected[2] = {32.f, 32.f};
    return test_gemm_weight_int8_reference(904, 0, 0, A, weights, expected);
}

static int test_gemm_wq_int8_tiny_absmax()
{
    ncnn::Mat A(32, 1);
    A.fill(0.f);
    A[0] = 2e-37f;

    const float expected[2] = {0.f, 0.f};

    std::vector<ncnn::Mat> w904(3);
    w904[0].create(16, 4, (size_t)1u);
    w904[0].fill<unsigned char>(0x77);
    for (int j = 0; j < 4; j++)
        w904[0].row<unsigned char>(j)[0] = 0x70;
    w904[1].create(2, 4);
    for (int j = 0; j < 4; j++)
    {
        w904[1].row(j)[0] = 1e36f;
        w904[1].row(j)[1] = 0.f;
    }
    w904[2].create(2, 4, (size_t)1u);
    w904[2].fill<signed char>(1);

    return test_gemm_weight_int8_reference(904, 0, 0, A, w904, expected);
}

static int test_gemm_w4a8_input_scale(int quantize_term, int transA)
{
    const int block_size = 32 << (quantize_term % 10);
    const int K = block_size + 3;
    ncnn::Mat A(transA ? 1 : K, transA ? K : 1);
    A.fill(0.f);
    A[0] = 63.5f;
    A[1] = 1.5f;
    A[block_size] = 127.f;
    A[block_size + 1] = 0.75f;

    std::vector<ncnn::Mat> weights(3);
    weights[0].create((K + 1) / 2, 1, (size_t)1u);
    weights[0].fill<signed char>(0);
    signed char* ptr = weights[0];
    ptr[0] = ptr[block_size / 2] = 16;
    weights[1].create(2, 1);
    weights[1].fill(1.f);
    weights[2].create(K);
    weights[2].fill(2.f);
    weights[2][1] = 0.5f;

    // the scaled values 0.75 and 1.5 round to 1 and 2 in separate blocks
    const float expected[2] = {2.25f, 3.f};
    return test_gemm_weight_int8_reference(quantize_term, 0, transA, A, weights, expected);
}

static int test_gemm_codebook_rounding(int quantize_term, int scale_fp32)
{
    ncnn::Mat A(16, 1);
    A.fill(1.f);

    std::vector<ncnn::Mat> weights(4);
    weights[0].create(8, 1, (size_t)1u);
    weights[0].fill<unsigned char>(0x9a);
    unsigned char* ptr = weights[0];
    ptr[0] = 0x7a;
    weights[1].create(1, 1);
    weights[1][0] = 1.f;
    weights[2].create(1, 1, scale_fp32 ? (size_t)4u : (size_t)1u);
    if (scale_fp32)
        weights[2][0] = 1.5f;
    else
        weights[2].fill<unsigned char>(0x3c);
    weights[3].create(16);
    weights[3].fill(0.f);
    weights[3][7] = -1.f;
    weights[3][9] = 1.f;
    weights[3][10] = 3.f;

    // eight 4.5, seven 1.5 and one -1.5 round to 4, 2 and -2
    const float expected[2] = {44.f, 44.f};
#ifdef FE_TOWARDZERO
    const int old_rm = fegetround();
    fesetround(FE_TOWARDZERO);
#endif
    int ret = test_gemm_weight_int8_reference(quantize_term, 16, 0, A, weights, expected);
#ifdef FE_TOWARDZERO
    fesetround(old_rm);
#endif
    return ret;
}

static int test_gemm_codebook_activation(int quantize_term)
{
    ncnn::Mat A(16, 1);
    A.fill(0.f);
    A[0] = 254.f;
    A[4] = 102.5f;

    std::vector<ncnn::Mat> weights(4);
    weights[0].create(8, 1, (size_t)1u);
    weights[0].fill<signed char>(0);
    unsigned char* ptr = weights[0];
    ptr[2] = 1;
    weights[1].create(1, 1);
    weights[1][0] = 1.f;
    weights[2].create(1, 1, (size_t)1u);
    weights[2].fill<signed char>(0x38);
    weights[3].create(16);
    weights[3].fill(0.f);
    weights[3][1] = 1.f;

    const float expected[2] = {51.25f, quantize_term == 906 ? 51.f : 51.25f};
    return test_gemm_weight_int8_reference(quantize_term, 4, 0, A, weights, expected);
}

static int test_gemm_int8_accumulation(int M, int N)
{
    const int K = 131071;
    const signed char codes[] = {-128, 127, -128};

    ncnn::Mat A(K, M);
    for (int i = 0; i < M; i++)
        A.row_range(i, 1).fill(i % 2 == 0 ? 1.f : -1.f);

    std::vector<ncnn::Mat> weights(2);
    weights[0].create(K, N, (size_t)1u);
    weights[1].create(1, N);
    weights[1].fill(1.f);
    for (int j = 0; j < N; j++)
        weights[0].row_range(j, 1).fill<signed char>(codes[j]);

    ncnn::Option opt = gemm_option();
    opt.use_packing_layout = false;
    ncnn::ParamDict pd = make_gemm_param(902, N, K);
    ncnn::Mat out;
    int ret = test_layer_cpu(ncnn::layer_to_index("Gemm"), pd, weights, opt, A, out, ncnn::Mat(), 0);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_int8_accumulation failed M=%d N=%d ret=%d\n", M, N, ret);
        return ret;
    }

    // the signed result fits in int32 even when the unsigned-dot compensation wraps
    ncnn::Mat ref(N, M);
    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < N; j++)
            ref.row(i)[j] = (float)(K * codes[j] * (i % 2 == 0 ? 1 : -1));
    }

    // allow two units of rounding error at K * 127 and K * 128
    ret = CompareMat(ref, out, 1.25e-7f);
    if (ret != 0)
        fprintf(stderr, "test_gemm_int8_accumulation failed M=%d N=%d\n", M, N);

    return ret;
}

static int test_gemm_weight_int8_pack(int quantize_term, int M, int N, int output_elempack, int output_transpose = 0, int tile_n = 0)
{
    const int K = 32;
    ncnn::ParamDict pd = make_gemm_param(quantize_term, N, K);
    pd.set(12, output_elempack);
    pd.set(14, output_transpose);
    pd.set(21, tile_n);

    ncnn::Mat A(K, M);
    for (int i = 0; i < M; i++)
        A.row_range(i, 1).fill(i % 2 == 0 ? 1.f : -1.f);
    ncnn::Mat weights[2];
    weights[0].create(K, N, (size_t)1u);
    for (int j = 0; j < N; j++)
        weights[0].row_range(j, 1).fill<signed char>((signed char)(j % 7 + 1));

    if (quantize_term == 900)
    {
        weights[1].create(N * 2, (size_t)1u);
        unsigned char* d = weights[1];
        for (int j = 0; j < N; j++)
        {
            d[2 * j] = 0;
            d[2 * j + 1] = 0x38; // 0.5 in fp16
        }
    }
    else
    {
        weights[1].create(1, N);
        weights[1].fill(0.5f);
    }

    ncnn::Option opt = gemm_option();
    ncnn::Layer* op = ncnn::create_layer_cpu("Gemm");
    if (!op)
        return -1;
    ncnn::Mat out;
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->load_model(ncnn::ModelBinFromMatArray(weights));
    if (ret == 0)
        ret = op->create_pipeline(opt);
    if (ret == 0)
        ret = op->forward(A, out, opt);
    op->destroy_pipeline(opt);
    delete op;

    const int outh = output_transpose ? N : M;
    const int outw = output_transpose ? M : N;
    const int expected_pack = output_elempack && outh % output_elempack == 0 ? output_elempack : 1;
    ncnn::Mat ref(outw, outh);
    for (int i = 0; i < outh; i++)
    {
        for (int j = 0; j < outw; j++)
        {
            const int n = output_transpose ? i : j;
            const int m = output_transpose ? j : i;
            ref.row(i)[j] = K * (n % 7 + 1) * (m % 2 == 0 ? 0.5f : -0.5f);
        }
    }

    if (ret != 0 || out.elempack != expected_pack || CompareMat(ref, out) != 0)
    {
        fprintf(stderr, "test_gemm_weight_int8_pack failed quantize_term=%d M=%d N=%d output_transpose=%d tile_n=%d pack=%d expected=%d actual=%d\n",
                quantize_term, M, N, output_transpose, tile_n, output_elempack, expected_pack, out.elempack);
        return -1;
    }

    return 0;
}

static int test_gemm_q8_0_pipeline(const ncnn::Option& opt)
{
    const int K = 32;
    const int N = 3;
    ncnn::ParamDict pd = make_gemm_param(900, N, K);
    ncnn::Mat A(K, 1);
    A.fill(1.f / 256.f);
    A[0] = 1.f;

    std::vector<ncnn::Mat> weights(2);
    weights[0].create(K, N, (size_t)1u);
    weights[0].fill<signed char>(127);
    weights[1].create(N * 2, (size_t)1u);
    unsigned char* descales = weights[1];
    for (int j = 0; j < N; j++)
    {
        // only the inputs that quantize to zero have nonzero weights
        weights[0].row<signed char>(j)[0] = 0;
        descales[2 * j] = 0;
        descales[2 * j + 1] = 0x38;
    }

    ncnn::Mat ref(N, 1);
    ref.fill(0.f);
    ncnn::Mat out;
#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        const int ret = test_layer_gpu(ncnn::layer_to_index("Gemm"), pd, weights, opt, A, out, ncnn::Mat(), 0);
        if (ret == 233)
            return 0;
        if (ret == 0 && CompareMat(ref, out) == 0)
            return 0;

        fprintf(stderr, "test_gemm_q8_0_pipeline Vulkan failed\n");
        return -1;
    }
#endif // NCNN_VULKAN

    ncnn::Option opt_recreate = opt;
    opt_recreate.lightmode = false;
    ncnn::Layer* op = ncnn::create_layer_cpu("Gemm");
    if (!op)
        return -1;
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->load_model(ncnn::ModelBinFromMatArray(weights.data()));
    for (int i = 0; i < 2 && ret == 0; i++)
    {
        ret = op->create_pipeline(opt_recreate);
        if (ret == 0)
            ret = op->forward(A, out, opt_recreate);
        op->destroy_pipeline(opt_recreate);
        if (ret == 0)
            ret = CompareMat(ref, out);

        opt_recreate.use_int8_inference = false;
        ref.fill((K - 1) * 127.f / 512.f);
    }
    delete op;
    if (ret != 0)
        fprintf(stderr, "test_gemm_q8_0_pipeline recreation failed\n");

    return ret;
}

static int test_gemm_convrot_model(const ncnn::Option& opt)
{
    // nine packed rows put the fp32 descales at byte offset 72
    ncnn::Mat data(72 + 36 + 12 + 64, (size_t)1u);
    unsigned char* p = data;
    memset(p, 0x99, 72);
    memset(p + 72, 0, 36);
    memset(p + 108, 0x38, 12);
    memset(p + 120, 0, 64);
    for (int j = 0; j < 9; j++)
    {
        p[72 + j * 4 + 2] = 0x80;
        p[72 + j * 4 + 3] = 0x3f;
    }
    p[120 + 9 * 4 + 2] = 0x80;
    p[120 + 9 * 4 + 3] = 0x3f;

    ncnn::ParamDict pd = make_gemm_param(906, 9, 16);
    pd.set(23, 16);
    pd.set(24, 16);

    const unsigned char* ptr = data;
    ncnn::DataReaderFromMemory reader(ptr, data.w);
    ncnn::ModelBinFromDataReader mb(reader);
    ncnn::Layer* op = ncnn::create_layer_cpu("Gemm");
    if (!op)
        return -1;
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->load_model(mb);
    if (ret == 0)
        ret = op->create_pipeline(opt);
    for (int M = 4; M <= 16 && ret == 0; M *= 2)
    {
        std::vector<ncnn::Mat> a(1), b(1);
        a[0].create(16, M);
        a[0].fill(1.f);
        ncnn::Mat ref(9, M);
        ref.fill(16.f);
        ret = op->forward(a, b, opt);
        if (ret == 0)
            ret = CompareMat(ref, b[0]);
    }
    op->destroy_pipeline(opt);
    delete op;
    if (ret != 0)
        fprintf(stderr, "test_gemm_convrot_model failed\n");

    return ret;
}

static int test_gemm_q8_0_model()
{
    // a 32-byte weight row followed by a padded fp16 descale
    unsigned char data[36] = {0};
    memset(data, 1, 32);
    data[33] = 0x38;

    ncnn::ParamDict pd = make_gemm_param(900, 1, 32);
    const unsigned char* ptr = data;
    ncnn::DataReaderFromMemory reader(ptr, sizeof(data));
    ncnn::ModelBinFromDataReader mb(reader);
    ncnn::Layer* op = ncnn::create_layer_naive("Gemm");
    if (!op)
        return -1;
    int ret = op->load_param(pd);
    if (ret == 0)
        ret = op->load_model(mb);
    if (ret == 0 && ptr != data + sizeof(data))
        ret = -1;

    ptr = data;
    ncnn::DataReaderFromMemory short_reader(ptr, sizeof(data) - 1);
    if (ret == 0 && op->load_model(ncnn::ModelBinFromDataReader(short_reader)) != -100)
        ret = -1;
    delete op;
    if (ret != 0)
        fprintf(stderr, "test_gemm_q8_0_model failed\n");

    return ret;
}

static int test_gemm_int8s_broadcast(int M, int N, int K, int transA, int broadcast_type_C, int constantC, int output_N1M, int output_transpose)
{
    ncnn::Mat A(transA ? M : K, transA ? K : M);
    ncnn::Mat B(K, N, (size_t)1u);
    ncnn::Mat scales(N);
    for (int i = 0; i < A.w * A.h; i++)
        A[i] = RandomInt(-63, 64) / 64.f;

    for (int n = 0; n < N; n++)
    {
        signed char* ptr = B.row<signed char>(n);
        ptr[0] = -128;
        for (int k = 1; k < K; k++)
            ptr[k] = (signed char)RandomInt(-128, 127);
        scales[n] = n % 3 == 0 ? 0.f : n % 3 == 1 ? 1.f / 128.f : 1.f / 256.f;
    }

    ncnn::Mat C;
    if (broadcast_type_C == 0)
        C = RandomMat(1);
    if (broadcast_type_C == 1)
        C = RandomMat(M);
    if (broadcast_type_C == 2)
        C = RandomMat(1, M);
    if (broadcast_type_C == 3)
        C = RandomMat(N, M);
    if (broadcast_type_C == 4)
        C = RandomMat(N);

    ncnn::ParamDict pd;
    pd.set(0, -0.5f); // alpha
    pd.set(1, 0.25f); // beta
    pd.set(2, transA);
    pd.set(3, 1); // transB
    pd.set(5, 1); // constantB
    pd.set(6, constantC);
    pd.set(7, M == 1 || (constantC && broadcast_type_C >= 1 && broadcast_type_C <= 3) ? M : 0);
    pd.set(8, N);                                  // constantN
    pd.set(9, K);                                  // constantK
    pd.set(10, constantC ? broadcast_type_C : -1); // constant_broadcast_type_C
    pd.set(11, output_N1M);
    pd.set(14, output_transpose);
    pd.set(18, 901); // quantize_term

    std::vector<ncnn::Mat> weights;
    weights.push_back(B);
    if (constantC && !C.empty())
        weights.push_back(C);
    weights.push_back(scales);

    std::vector<ncnn::Mat> inputs;
    inputs.push_back(A);
    if (!constantC && !C.empty())
        inputs.push_back(C);

    ncnn::Option opt = gemm_option();
    opt.use_packing_layout = false;
    int ret = test_layer_opt("Gemm", pd, weights, opt, inputs, 1, 0.001f, TEST_LAYER_DISABLE_GPU_TESTING);
#if NCNN_VULKAN
    if (ret == 0 && ncnn::get_gpu_count() > 0)
    {
        opt.use_packing_layout = true;
        ret = test_layer_opt("Gemm", pd, weights, opt, inputs, 1, 0.001f, TEST_LAYER_DISABLE_CPU_TESTING);
    }
#endif // NCNN_VULKAN
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_int8s_broadcast failed M=%d N=%d K=%d transA=%d broadcast_type_C=%d constantC=%d output_N1M=%d output_transpose=%d\n", M, N, K, transA, broadcast_type_C, constantC,
                output_N1M, output_transpose);
    }
    return ret;
}

static int test_gemm_weight_int8_dynamic_m(int quantize_term)
{
    const int K = 32;
    const int N = 4;
    ncnn::ParamDict pd = make_gemm_param(quantize_term, N, K);
    pd.set(7, 1); // traced M

    ncnn::Mat A(K, 3);
    A.fill(1.f);

    std::vector<ncnn::Mat> weights(2);
    weights[0].create(K, N, (size_t)1u);
    weights[0].fill<signed char>(1);
    if (quantize_term == 900)
    {
        weights[1].create(2, N, (size_t)1u);
        for (int j = 0; j < N; j++)
        {
            unsigned char* ptr = weights[1].row<unsigned char>(j);
            ptr[0] = 0;
            ptr[1] = 0x3c;
        }
    }
    else
    {
        weights[1].create(1, N);
        weights[1].fill(1.f);
    }

    ncnn::Mat ref(N, A.h);
    ref.fill((float)K);
    ncnn::Mat out;
    int ret = test_layer_naive(ncnn::layer_to_index("Gemm"), pd, weights, A, out, 0);
    if (ret != 0 || CompareMat(ref, out) != 0)
    {
        fprintf(stderr, "test_gemm_weight_int8_dynamic_m failed quantize_term=%d\n", quantize_term);
        return -1;
    }

    ncnn::Option opt = gemm_option();
    opt.use_int8_inference = true;
    opt.use_packing_layout = false;
    ret = test_layer_opt("Gemm", pd, weights, opt, A, 0.001f, TEST_LAYER_DISABLE_GPU_TESTING);
#if NCNN_VULKAN
    if (ret == 0 && ncnn::get_gpu_count() > 0)
    {
        opt.use_packing_layout = true;
        ret = test_layer_opt("Gemm", pd, weights, opt, A, 0.001f, TEST_LAYER_DISABLE_CPU_TESTING);
    }
#endif // NCNN_VULKAN
    if (ret != 0)
        fprintf(stderr, "test_gemm_weight_int8_dynamic_m failed quantize_term=%d ret=%d\n", quantize_term, ret);
    return ret;
}

static int test_gemm_convrot_small_input()
{
    const int K = 32;
    ncnn::ParamDict pd = make_gemm_param(902, 1, K);
    pd.set(23, 4); // weight_rotation

    // a constant row is unchanged by the regular hadamard transform
    ncnn::Mat A(K, 1);
    A.fill(1e-31f);

    std::vector<ncnn::Mat> weights(2);
    weights[0].create(K, 1, (size_t)1u);
    memset(weights[0].data, 1, K);
    weights[1].create(1);
    weights[1][0] = 1e31f;

    ncnn::Mat out;
    int ret = test_layer_naive(ncnn::layer_to_index("Gemm"), pd, weights, A, out, 0);
    ncnn::Mat ref(1, 1);
    ref[0] = (float)K;
    if (ret != 0 || CompareMat(ref, out) != 0)
    {
        fprintf(stderr, "test_gemm_convrot_small_input failed\n");
        return -1;
    }

    ncnn::Option opt = gemm_option();
    opt.use_packing_layout = false;
    opt.use_int8_inference = true;
    ret = test_layer_opt("Gemm", pd, weights, opt, A, 0.001f, TEST_LAYER_DISABLE_GPU_TESTING);
    if (ret != 0)
        fprintf(stderr, "test_gemm_convrot_small_input failed ret=%d\n", ret);
    return ret;
}

static int test_gemm_weight_int8_cpu()
{
    ncnn::Option opt = gemm_option();
    opt.use_packing_layout = false;
    opt.use_int8_inference = false;

    ncnn::Option opt_int8 = opt;
    opt_int8.use_int8_inference = true;

    ncnn::Option opt_bf16 = opt;
    opt_bf16.use_bf16_storage = true;

    if (test_gemm_weight_int8_dynamic_m(900)
            || test_gemm_weight_int8_dynamic_m(901)
            || test_gemm_weight_int8_dynamic_m(902)
            || test_gemm_convrot_small_input()
            || test_gemm_int8s_broadcast(1, 7, 5, 0, -1, 1, 0, 0)
            || test_gemm_int8s_broadcast(28, 36, 91, 0, 4, 1, 0, 0)
            || test_gemm_int8s_broadcast(16, 33, 17, 1, 3, 0, 0, 1)
            || test_gemm_int8s_broadcast(32, 32, 127, 0, 2, 1, 1, 0)
            || test_gemm_int8s_broadcast(19, 24, 64, 0, 0, 0, 1, 1)
            || test_gemm_int8s_broadcast(27, 31, 32, 0, 1, 0, 0, 0)
            || test_gemm_int8_accumulation(1, 1)
            || test_gemm_int8_accumulation(1, 3)
            || test_gemm_int8_accumulation(3, 3)
            || test_gemm_convrot_model(opt_int8)
            || test_gemm_q8_0_model()
            || test_gemm_q8_0_pipeline(opt_int8))
        return -1;

    if (test_gemm_weight_int8(900, 3, 1, 96, opt)
            || test_gemm_weight_int8(900, 1, 259, 1024, opt_int8)
            || test_gemm_weight_int8(900, 1, 11, 64, opt_int8)
            || test_gemm_weight_int8(900, 1, 48, 96, opt)
            || test_gemm_weight_int8(900, 5, 37, 96, opt, 0, 1, 1, 1, 8)
            || test_gemm_weight_int8(900, 5, 11, 64, opt_int8, 0, 1, 1)
            || test_gemm_weight_int8(900, 3, 23, 160, opt_int8, 0, 0, 1, 0, 8)
            || test_gemm_weight_int8(900, 4, 12, 96, opt_int8, 0, 1, 1, 1, 0, 2))
        return -1;

    if (test_gemm_weight_int8(901, 5, 1, 67, opt, 0, 1, 1, 0, 1)
            || test_gemm_weight_int8(902, 1, 259, 1024, opt_int8)
            || test_gemm_weight_int8(901, 5, 11, 67, opt_int8, 0, 0, 1)
            || test_gemm_weight_int8(901, 1, 37, 67, opt, 0, 0, 1, 1, 16)
            || test_gemm_weight_int8(901, 3, 47, 33, opt, 0, 0, 0, 0, 12)
            || test_gemm_weight_int8(901, 17, 37, 131, opt_bf16, 0, 1, 1, 1, 16)
            || test_gemm_weight_int8(902, 1, 11, 3, opt_int8)
            || test_gemm_weight_int8(902, 17, 11, 67, opt_int8, 0, 1, 1, 1, 8)
            || test_gemm_weight_int8(902, 20, 6, 67, opt_int8, 0, 1)
            || test_gemm_weight_int8(902, 3, 47, 33, opt_int8, 0, 0, 0, 0, 16))
        return -1;

    if (test_gemm_weight_int8(901, 1, 11, 64, opt, 16, 1)
            || test_gemm_weight_int8(902, 5, 11, 64, opt_int8, 16)
            || test_gemm_weight_int8(902, 5, 11, 512, opt_int8, 256)
            || test_gemm_weight_int8(902, 5, 37, 64, opt, 16)
            || test_gemm_weight_int8(901, 7, 19, 68, opt, 4, 0, 0, 0, 32)
            || test_gemm_weight_int8(901, 35, 23, 192, opt, 64, 1, 0, 0, 24)
            || test_gemm_weight_int8(901, 17, 13, 112, opt_bf16, 16, 0, 1, 1, 48)
            || test_gemm_weight_int8(902, 37, 17, 128, opt_int8, 64, 1, 1, 1, 32)
            || test_gemm_weight_int8(902, 131, 35, 192, opt_int8, 16, 0, 0, 0, 32))
        return -1;

    if (test_gemm_weight_int8_pack(900, 4, 11, 0)
            || test_gemm_weight_int8_pack(900, 4, 11, 2)
            || test_gemm_weight_int8_pack(900, 4, 11, 4)
            || test_gemm_weight_int8_pack(900, 5, 11, 4)
            || test_gemm_weight_int8_pack(900, 5, 16, 16, 1)
            || test_gemm_weight_int8_pack(901, 4, 11, 4)
            || test_gemm_weight_int8_pack(902, 4, 11, 4)
            || test_gemm_weight_int8_pack(902, 17, 48, 16, 1, 6)
            || test_gemm_weight_int8_pack(902, 5, 8, 8, 1, 4))
        return -1;

#if defined(__riscv) && NCNN_RVV
    if (ncnn::cpu_support_riscv_v())
    {
        const int packn = ncnn::cpu_riscv_vlenb() / 4;
        if (test_gemm_weight_int8_pack(902, packn, 11, packn)
                || test_gemm_weight_int8_pack(901, packn, 11, packn)
                || test_gemm_weight_int8_pack(900, packn + 1, packn * 2, packn, 1, 8))
            return -1;
    }
#endif

    return 0;
}

#if NCNN_VULKAN
static int test_gemm_convrot_fp16(int quantize_term, int M, bool use_shader_local_memory)
{
    const int K = 256;
    const int N = 32;
    ncnn::ParamDict pd = make_gemm_param(quantize_term, N, K);
    pd.set(0, 0.5f); // alpha
    pd.set(1, 2.f);  // beta
    pd.set(10, 4);   // constant_broadcast_type_C
    pd.set(23, K);   // weight_rotation

    // the first rotated element is 8192 * sqrt(256), outside the fp16 range
    ncnn::Mat A(K, M);
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++)
            A.row(i)[k] = 8192.f * convrot_sign(0, k, K);

    std::vector<ncnn::Mat> weights(3);
    weights[0].create(K, N, (size_t)1u);
    weights[0].fill<signed char>(1);
    weights[1].create(N, 1);
    weights[1].fill(3.f);
    weights[2].create(1, N);
    weights[2].fill(1.f / 1024.f);

    ncnn::Option opt = gemm_option();
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_cooperative_matrix = true;
    opt.use_int8_inference = true;
    opt.use_shader_local_memory = use_shader_local_memory;

    ncnn::Mat ref(N, M);
    ref.fill(67.f); // (131072 / 1024 + 2 * 3) * 0.5
    ncnn::Mat out;
    const int ret = test_layer_gpu(ncnn::layer_to_index("Gemm"), pd, weights, opt, A, out, ncnn::Mat(), 0);
    if (ret == 233)
        return 0;

    if (ret != 0 || CompareMat(ref, out) != 0)
    {
        fprintf(stderr, "test_gemm_convrot_fp16 failed quantize_term=%d M=%d use_shader_local_memory=%d\n", quantize_term, M, use_shader_local_memory);
        return -1;
    }

    return 0;
}

static int test_gemm_weight_int8_vulkan()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::Option opt = gemm_option();
    opt.use_vulkan_compute = true;
    opt.use_int8_inference = false;
    opt.use_cooperative_matrix = false;

    ncnn::Option opt_int8 = opt;
    opt_int8.use_int8_inference = true;

    ncnn::Option opt_int8_cm = opt_int8;
    opt_int8_cm.use_cooperative_matrix = true;
    opt_int8_cm.use_int8_arithmetic = true;

    ncnn::Option opt_int8_cm_no_local_memory = opt_int8_cm;
    opt_int8_cm_no_local_memory.use_shader_local_memory = false;

    ncnn::Option opt_fp16 = opt;
    opt_fp16.use_fp16_packed = true;
    opt_fp16.use_fp16_storage = true;

    ncnn::Option opt_fp16_cm = opt_fp16;
    opt_fp16_cm.use_cooperative_matrix = true;

    ncnn::Option opt_int8_fp16 = opt_fp16;
    opt_int8_fp16.use_int8_inference = true;

    ncnn::Option opt_bf16 = opt;
    opt_bf16.use_bf16_storage = true;
    opt_bf16.use_cooperative_matrix = true;

    ncnn::Option opt_no_local_memory = opt_int8;
    opt_no_local_memory.use_shader_local_memory = false;

    if (test_gemm_convrot_fp16(901, 4, false)
            || test_gemm_convrot_fp16(901, 32, true)
            || test_gemm_convrot_fp16(902, 32, false)
            || test_gemm_convrot_fp16(902, 32, true))
        return -1;

    return 0
           || test_gemm_w4a8(opt)
           || test_gemm_w4a8(opt_int8)
           || test_gemm_q4_0(opt)
           || test_gemm_q4_k(opt)
           || test_gemm_q6_k(opt)
           || test_gemm_q4_0(opt_int8)
           || test_gemm_q4_k(opt_int8)
           || test_gemm_q6_k(opt_int8)
           || test_gemm_convrot_codebook(opt)
           || test_gemm_convrot_codebook(opt_int8)
           || test_gemm_weight_packed(420, 17, 19, 35, opt_no_local_memory, 0, 1)
           || test_gemm_weight_packed(903, 16, 32, 256, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(903, 36, 35, 96, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(904, 16, 16, 512, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(904, 16, 16, 896, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(904, 35, 36, 416, opt_fp16_cm, 1, 1)
           || test_gemm_weight_packed(905, 16, 16, 272, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(905, 16, 16, 512, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(905, 35, 35, 272, opt_fp16_cm, 1, 0)
           || test_gemm_weight_packed(906, 16, 19, 256, opt_fp16_cm, 0, 1, 1)
           || test_gemm_weight_packed(906, 36, 35, 48, opt_fp16_cm, 0, 1)
           || test_gemm_weight_packed(906, 16, 19, 256, opt_int8_cm, 0, 1)
           || test_gemm_weight_packed(906, 16, 19, 256, opt_int8_cm_no_local_memory, 0, 1, 1)
           || test_gemm_weight_packed(907, 16, 19, 256, opt_fp16_cm, 0, 0)
           || test_gemm_weight_packed(907, 36, 35, 64, opt_fp16_cm, 1, 0, 1, 8)
           || test_gemm_q8_0_pipeline(opt_int8)
           || test_gemm_weight_int8(900, 1, 37, 288, opt_int8)
           || test_gemm_weight_int8(900, 5, 41, 512, opt_int8, 0, 1)
           || test_gemm_weight_int8(900, 3, 1, 96, opt)
           || test_gemm_weight_int8(901, 5, 1, 67, opt, 0, 1, 1, 0, 1)
           || test_gemm_weight_int8(901, 5, 11, 67, opt_no_local_memory, 0, 0, 1)
           || test_gemm_weight_int8(900, 5, 11, 96, opt_no_local_memory, 0, 1, 1)
           || test_gemm_weight_int8(900, 5, 11, 96, opt, 0, 1, 1)
           || test_gemm_weight_int8(900, 5, 11, 96, opt_int8, 0, 1, 1)
           || test_gemm_weight_int8(900, 5, 11, 64, opt, 0, 1, 1)
           || test_gemm_weight_int8(900, 5, 11, 64, opt_int8, 0, 1, 1)
           || test_gemm_weight_int8(900, 4, 11, 32, opt_int8, 0, 0, 0, 0, 0, 4)
           || test_gemm_weight_int8(901, 4, 11, 64, opt, 0, 0, 0, 0, 0, 4)
           || test_gemm_weight_int8(902, 4, 12, 64, opt_int8, 16, 1, 1, 1, 0, 4)
           || test_gemm_weight_int8(901, 64, 64, 64, opt_fp16_cm, 0, 1)
           || test_gemm_weight_int8(901, 64, 64, 64, opt_bf16, 0, 1)
           || test_gemm_weight_int8(901, 5, 11, 67, opt_fp16, 0, 0, 1)
           || test_gemm_weight_int8(901, 5, 11, 67, opt_bf16, 0, 0, 1)
           || test_gemm_weight_int8(902, 5, 11, 64, opt, 16)
           || test_gemm_weight_int8(902, 5, 11, 64, opt_int8, 16)
           || test_gemm_weight_int8(902, 5, 11, 64, opt_no_local_memory, 16)
           || test_gemm_weight_int8(902, 5, 11, 64, opt_int8_fp16, 16)
           || test_gemm_weight_int8(902, 16, 11, 64, opt_int8_cm, 16, 1)
           || test_gemm_weight_int8(902, 16, 11, 64, opt_int8_cm_no_local_memory, 16, 1)
           || test_gemm_weight_int8(902, 64, 64, 64, opt_int8_cm, 0, 0, 0, 0, 0, 1)
           || test_gemm_weight_int8(900, 12, 13, 96, opt_int8, 0, 0, 0, 1)
           || test_gemm_weight_int8(900, 7, 12, 96, opt_int8_cm, 0, 1, 1)
           || test_gemm_weight_int8(902, 12, 13, 80, opt_no_local_memory, 16)
           || test_gemm_weight_int8(902, 9, 12, 80, opt_int8_fp16, 16, 1, 1, 1)
           || test_gemm_weight_int8(902, 20, 17, 68, opt_int8_cm, 4)
           || test_gemm_weight_int8(902, 9, 12, 80, opt_int8_cm_no_local_memory, 16, 1, 1, 1)
           || test_gemm_weight_int8(902, 1, 11, 67, opt_int8, 0, 1, 1);
}
#endif // NCNN_VULKAN
#endif // NCNN_WEIGHT_QUANT

int main()
{
    SRAND(7767517);

#if NCNN_WEIGHT_QUANT
    return 0
#if NCNN_VULKAN
           || test_gemm_weight_int8_vulkan()
#endif // NCNN_VULKAN
           || test_gemm_weight_packed_cpu()
           || test_gemm_weight_int8_cpu()
           || test_gemm_weight_int8_activation(420, 3.f)
           || test_gemm_weight_int8_activation(421, 2.f)
           || test_gemm_weight_int8_activation(903, 3.f)
           || test_gemm_weight_int8_activation(904, 2.f)
           || test_gemm_q4_k_min()
           || test_gemm_wq_int8_tiny_absmax()
           || test_gemm_weight_int8_activation(905, 2.f)
           || test_gemm_w4a8_input_scale(430, 0)
           || test_gemm_w4a8_input_scale(431, 1)
           || test_gemm_w4a8_input_scale(432, 0)
           || test_gemm_codebook_rounding(906, 0)
           || test_gemm_codebook_rounding(906, 1)
           || test_gemm_codebook_rounding(907, 0)
           || test_gemm_codebook_rounding(907, 1)
           || test_gemm_codebook_activation(906)
           || test_gemm_codebook_activation(907)
           || test_gemm_weight_int8_activation(900, 3.f)
           || test_gemm_weight_int8_activation(901, 2.25f)
           || test_gemm_weight_int8_activation(902, 2.f)
           || test_gemm_weight_int8_reference(900, 0, 0)
           || test_gemm_weight_int8_reference(900, 0, 1)
           || test_gemm_weight_int8_reference(901, 16, 0)
           || test_gemm_weight_int8_reference(902, 0, 0)
           || test_gemm_weight_int8_reference(902, 16, 1)
           || test_gemm_weight_int8_reference(900, 0, 1, 33);
#else
    return 0;
#endif // NCNN_WEIGHT_QUANT
}
