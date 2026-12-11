// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "datareader.h"

#include <string.h>

#if NCNN_VULKAN && NCNN_WEIGHT_QUANT
#include "command.h"
#endif // NCNN_VULKAN && NCNN_WEIGHT_QUANT

#if NCNN_WEIGHT_QUANT
static ncnn::ParamDict make_gemm_param(int mode, int N, int K)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);     // transB
    pd.set(5, 1);     // constantB
    pd.set(6, 1);     // constantC
    pd.set(8, N);     // constantN
    pd.set(9, K);     // constantK
    pd.set(10, -1);   // constant_broadcast_type_C
    pd.set(18, mode); // quantize_term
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

static int test_gemm_weight_int8(int mode, int M, int N, int K, const ncnn::Option& opt, int group = 0, int transA = 0, int output_transpose = 0, int output_N1M = 0, int tile = 0, int output_elempack = 0)
{
    const int block_size = mode == 900 ? 32 : K;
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
    if (mode == 900)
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
            if (mode == 900)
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

    ncnn::ParamDict pd = make_gemm_param(mode, N, K);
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
    pd.set(23, group); // weight_int8_rotation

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
        fprintf(stderr, "test_gemm_weight_int8 failed mode=%d M=%d N=%d K=%d group=%d transA=%d output_transpose=%d output_N1M=%d tile=%d pack=%d int8=%d vulkan=%d fp16=%d bf16=%d\n",
                mode, M, N, K, group, transA, output_transpose, output_N1M, tile, output_elempack, opt.use_int8_inference, opt.use_vulkan_compute, opt.use_fp16_storage, opt.use_bf16_storage);

    return ret;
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

    ret = CompareMat(ref, out, 2.f);
    if (ret != 0)
        fprintf(stderr, "test_gemm_int8_accumulation failed M=%d N=%d\n", M, N);

    return ret;
}

static int test_gemm_weight_int8_pack(int mode, int M, int N, int output_elempack, int output_transpose = 0, int tile_n = 0)
{
    const int K = 32;
    ncnn::ParamDict pd = make_gemm_param(mode, N, K);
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

    if (mode == 900)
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
        fprintf(stderr, "test_gemm_weight_int8_pack failed mode=%d M=%d N=%d output_transpose=%d tile_n=%d pack=%d expected=%d actual=%d\n",
                mode, M, N, output_transpose, tile_n, output_elempack, expected_pack, out.elempack);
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

#if NCNN_VULKAN
class NonMappableGemmWeightAllocator : public ncnn::VkBlobAllocator
{
public:
    explicit NonMappableGemmWeightAllocator(const ncnn::VulkanDevice* vkdev)
        : ncnn::VkBlobAllocator(vkdev)
    {
    }

    using ncnn::VkBlobAllocator::fastMalloc;

    virtual ncnn::VkBufferMemory* fastMalloc(size_t size)
    {
        ncnn::VkBufferMemory* mem = ncnn::VkBlobAllocator::fastMalloc(size);
        if (mem)
            mem->mapped_ptr = 0;
        return mem;
    }
};

class FailingGemmWeightStagingAllocator : public ncnn::VkWeightStagingAllocator
{
public:
    FailingGemmWeightStagingAllocator(const ncnn::VulkanDevice* vkdev, int failure)
        : ncnn::VkWeightStagingAllocator(vkdev), remaining(failure)
    {
    }

    using ncnn::VkWeightStagingAllocator::fastMalloc;

    virtual ncnn::VkBufferMemory* fastMalloc(size_t size)
    {
        if (remaining > 0 && --remaining == 0)
            return 0;
        return ncnn::VkWeightStagingAllocator::fastMalloc(size);
    }

    int remaining;
};

static int test_gemm_weight_upload_oom(int failure)
{
    const ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    NonMappableGemmWeightAllocator weight_allocator(vkdev);
    FailingGemmWeightStagingAllocator weight_staging(vkdev, failure);
    ncnn::VkBlobAllocator blob(vkdev);
    ncnn::VkStagingAllocator staging(vkdev);
    const int K = 64;
    const int N = 3;

    ncnn::ParamDict pd = make_gemm_param(902, N, K);
    pd.set(10, 4);
    pd.set(12, 4);
    pd.set(23, 16);

    ncnn::Mat weights[3];
    weights[0].create(K, N, (size_t)1u);
    weights[0].fill<signed char>(7);
    weights[1].create(N, 1);
    weights[1].fill(0.25f);
    weights[2].create(1, N);
    weights[2].fill(0.5f);

    ncnn::Option opt = gemm_option();
    opt.num_threads = 1;
    opt.use_int8_inference = false;
    opt.blob_vkallocator = &weight_allocator;
    opt.staging_vkallocator = &weight_staging;

    ncnn::Layer* gemm = ncnn::create_layer_vulkan("Gemm");
    if (!gemm)
        return -1;
    gemm->vkdev = vkdev;
    if (!gemm->support_vulkan)
    {
        delete gemm;
        return 0;
    }
    ncnn::ModelBinFromMatArray mb(weights);
    if (gemm->load_param(pd) != 0 || !gemm->support_vulkan || gemm->load_model(mb) != 0)
    {
        const bool supported = gemm->support_vulkan;
        delete gemm;
        return supported ? -1 : 0;
    }
    if (gemm->create_pipeline(opt) != 0)
    {
        delete gemm;
        return -1;
    }

    int ret = 0;
    {
        ncnn::VkTransfer cmd(vkdev);
        if (gemm->upload_model(cmd, opt) != -100 || weight_staging.remaining != 0
                || gemm->upload_model(cmd, opt) != 0 || cmd.submit_and_wait() != 0)
            ret = -1;
    }

    if (ret == 0)
    {
        opt.blob_vkallocator = &blob;
        opt.workspace_vkallocator = &blob;
        opt.staging_vkallocator = &staging;
        ncnn::Mat A(K, 4);
        A.fill(0.125f);
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat A_gpu;
        ncnn::VkMat out_gpu;
        ncnn::Mat out;
        cmd.record_upload(A, A_gpu, opt);
        if (A_gpu.empty() || gemm->forward(A_gpu, out_gpu, cmd, opt) != 0 || out_gpu.empty() || out_gpu.elempack != 4)
            ret = -1;
        else
        {
            cmd.record_download(out_gpu, out, opt);
            ncnn::Mat reference(N, A.h);
            reference.fill(28.25f);
            if (cmd.submit_and_wait() != 0 || CompareMat(out, reference, 0.00001f) != 0)
                ret = -1;
        }
    }

    gemm->destroy_pipeline(opt);
    delete gemm;
    if (ret != 0)
        fprintf(stderr, "test_gemm_weight_upload_oom failed failure=%d\n", failure);
    return ret;
}

#endif // NCNN_VULKAN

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
    pd.set(7, M == 1 || (constantC && broadcast_type_C >= 1 && broadcast_type_C <= 3) ? M : 0); // constantM
    pd.set(8, N);                                                                               // constantN
    pd.set(9, K);                                                                               // constantK
    pd.set(10, constantC ? broadcast_type_C : -1);                                              // constant_broadcast_type_C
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

static int test_gemm_weight_int8_cpu()
{
    ncnn::Option opt = gemm_option();
    opt.use_packing_layout = false;
    opt.use_int8_inference = false;

    ncnn::Option opt_int8 = opt;
    opt_int8.use_int8_inference = true;

    ncnn::Option opt_bf16 = opt;
    opt_bf16.use_bf16_storage = true;

    if (test_gemm_int8s_broadcast(1, 7, 5, 0, -1, 1, 0, 0)
            || test_gemm_int8s_broadcast(28, 36, 91, 0, 4, 1, 0, 0)
            || test_gemm_int8s_broadcast(16, 33, 17, 1, 3, 0, 0, 1)
            || test_gemm_int8s_broadcast(32, 32, 127, 0, 2, 1, 1, 0)
            || test_gemm_int8s_broadcast(19, 24, 64, 0, 0, 0, 1, 1)
            || test_gemm_int8s_broadcast(27, 31, 32, 0, 1, 0, 0, 0)
            || test_gemm_int8_accumulation(1, 1)
            || test_gemm_int8_accumulation(1, 3)
            || test_gemm_int8_accumulation(3, 3)
            || test_gemm_q8_0_model()
            || test_gemm_q8_0_pipeline(opt_int8)
            || test_gemm_weight_int8(900, 1, 11, 64, opt_int8)
            || test_gemm_weight_int8(900, 1, 48, 96, opt)
            || test_gemm_weight_int8(900, 5, 37, 96, opt, 0, 1, 1, 1, 8)
            || test_gemm_weight_int8(900, 5, 11, 64, opt_int8, 0, 1, 1)
            || test_gemm_weight_int8(900, 4, 12, 96, opt_int8, 0, 1, 1, 1, 0, 2)
            || test_gemm_weight_int8(901, 5, 11, 67, opt_int8, 0, 0, 1)
            || test_gemm_weight_int8(901, 1, 11, 64, opt, 16, 1)
            || test_gemm_weight_int8(901, 1, 37, 67, opt, 0, 0, 1, 1, 16)
            || test_gemm_weight_int8(901, 17, 37, 131, opt_bf16, 0, 1, 1, 1, 16)
            || test_gemm_weight_int8(902, 1, 11, 3, opt_int8)
            || test_gemm_weight_int8(902, 5, 11, 64, opt_int8, 16)
            || test_gemm_weight_int8(902, 17, 11, 67, opt_int8, 0, 1, 1, 1, 8)
            || test_gemm_weight_int8(902, 5, 11, 512, opt_int8, 256)
            || test_gemm_weight_int8(902, 5, 37, 64, opt, 16)
            || test_gemm_weight_int8_pack(900, 4, 11, 0)
            || test_gemm_weight_int8_pack(900, 4, 11, 2)
            || test_gemm_weight_int8_pack(900, 4, 11, 4)
            || test_gemm_weight_int8_pack(900, 5, 11, 4)
            || test_gemm_weight_int8_pack(900, 5, 16, 16, 1)
            || test_gemm_weight_int8_pack(901, 4, 11, 4)
            || test_gemm_weight_int8_pack(902, 4, 11, 4)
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

    return 0
           || test_gemm_weight_upload_oom(1)
           || test_gemm_weight_upload_oom(2)
           || test_gemm_weight_upload_oom(3)
           || test_gemm_q8_0_pipeline(opt_int8)
           || test_gemm_weight_int8(901, 5, 11, 67, opt_no_local_memory, 0, 0, 1)
           || test_gemm_weight_int8(900, 5, 11, 96, opt_no_local_memory, 0, 1, 1)
           || test_gemm_weight_int8(900, 5, 11, 96, opt, 0, 1, 1)
           || test_gemm_weight_int8(900, 5, 11, 96, opt_int8, 0, 1, 1)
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
           || test_gemm_weight_int8(902, 64, 64, 64, opt_int8_cm, 0, 0, 0, 0, 0, 1)
           || test_gemm_weight_int8(902, 1, 11, 67, opt_int8, 0, 1, 1);
}
#endif // NCNN_VULKAN
#endif // NCNN_WEIGHT_QUANT

static int test_gemm_0()
{
#if NCNN_WEIGHT_QUANT
    return test_gemm_weight_int8_cpu();
#else
    return 0;
#endif // NCNN_WEIGHT_QUANT
}

#if NCNN_VULKAN
static int test_gemm_1()
{
#if NCNN_WEIGHT_QUANT
    return test_gemm_weight_int8_vulkan();
#else
    return 0;
#endif // NCNN_WEIGHT_QUANT
}
#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_gemm_0()
#if NCNN_VULKAN
           || test_gemm_1()
#endif // NCNN_VULKAN
           ;
}
