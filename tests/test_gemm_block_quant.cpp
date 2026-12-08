// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <math.h>

#if NCNN_VULKAN
#include "datareader.h"
#include "net.h"
#endif

#if defined(NCNN_TEST_X86_PACKED_DESCALES)
#include "x86/gemm_x86.h"
#endif

#if NCNN_WEIGHT_QUANT
class ModelBinFromPackedRowSize : public ncnn::ModelBin
{
public:
    ModelBinFromPackedRowSize()
        : w(0), h(0), type(0)
    {
    }

    ncnn::Mat load(int _w, int _h, int _type) const
    {
        w = _w;
        h = _h;
        type = _type;
        return ncnn::Mat();
    }

    mutable int w;
    mutable int h;
    mutable int type;
};

static int test_gemm_packed_row_size()
{
    // Check the byte count without allocating the weight tensor.
    const int K = 1073741841;
    const int widths[] = {536870921, 805306381, 1073741841};
    for (int i = 0; i < 3; i++)
    {
        const int bits = 4 + i * 2;
        ncnn::ParamDict pd;
        pd.set(3, 1);
        pd.set(5, 1);
        pd.set(8, 1);
        pd.set(9, K);
        pd.set(18, bits * 100);

        ncnn::Layer* gemm = ncnn::create_layer_naive("Gemm");
        ModelBinFromPackedRowSize mb;
        int ret = gemm->load_param(pd);
        if (ret == 0)
            ret = gemm->load_model(mb);
        delete gemm;
        if (ret != -100 || mb.w != widths[i] || mb.h != 1 || mb.type != bits)
        {
            fprintf(stderr, "test_gemm_packed_row_size failed bits=%d K=%d expected=%d got=%d\n", bits, K, widths[i], mb.w);
            return -1;
        }
    }

    return 0;
}

static int weight_block_quantize_term(int bits, int block_size, int has_input_scale = 0)
{
    const int block_size_code = block_size == 32 ? 0 : block_size == 64 ? 1 : 2;
    return bits * 100 + (has_input_scale ? 10 : 0) + block_size_code;
}

static ncnn::Mat make_input_scales(int K)
{
    ncnn::Mat input_scales(K);
    float* ptr = input_scales;
    const float scale_table[5] = {0.5f, 1.f, 2.f, 0.25f, 4.f};
    for (int k = 0; k < K; k++)
        ptr[k] = scale_table[k % 5];

    return input_scales;
}

static void RandomizeA(ncnn::Mat& A, int transA, int block_size, const ncnn::Mat& input_scales)
{
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int K = transA ? (A.dims == 3 ? A.c : A.h) : A.w;
    const float* input_scale_ptr = input_scales;

    for (int i = 0; i < M; i++)
    {
        float* ptr = 0;
        if (!transA)
            ptr = A.dims == 3 ? A.channel(i) : A.row(i);

        for (int k = 0; k < K; k++)
        {
            int q = RandomInt(-120, 121);
            if (k % block_size == 0)
                q = (i + k / block_size) % 2 == 0 ? 127 : -127;

            float v = q / 64.f;
            if (input_scale_ptr)
                v /= input_scale_ptr[k];

            if (transA)
            {
                if (A.dims == 3)
                    A.channel(k)[i] = v;
                else
                    A.row(k)[i] = v;
            }
            else
                ptr[k] = v;
        }
    }
}

static void RandomizeB(ncnn::Mat& B, int block_size, const ncnn::Mat& input_scales)
{
    const int K = B.w;
    const int N = B.h;
    const float* input_scale_ptr = input_scales;

    for (int n = 0; n < N; n++)
    {
        float* ptr = B.row(n);
        for (int k = 0; k < K; k++)
        {
            int q = RandomInt(-120, 121);
            if (k % block_size == 0)
                q = (n + k / block_size) % 2 == 0 ? 127 : -127;

            float v = q / 64.f;
            if (input_scale_ptr)
                v *= input_scale_ptr[k];

            ptr[k] = v;
        }
    }
}

static void quantize_weight(const ncnn::Mat& weight_data, int bits, int block_size, ncnn::Mat& weight_data_quantized, ncnn::Mat& weight_data_quantize_scales, ncnn::Mat& weight_data_dequantized)
{
    const int K = weight_data.w;
    const int N = weight_data.h;
    const int block_count = (K + block_size - 1) / block_size;

    weight_data_quantized.create((K * bits + 7) / 8, N, (size_t)1u);
    weight_data_quantize_scales.create(block_count, N);
    weight_data_dequantized.create(K, N);

    weight_data_quantized.fill<unsigned char>(0);

    const int qmax = (1 << (bits - 1)) - 1;
    for (int n = 0; n < N; n++)
    {
        const float* ptr = weight_data.row(n);
        float* scale_ptr = weight_data_quantize_scales.row(n);
        unsigned char* qptr = weight_data_quantized.row<unsigned char>(n);
        float* deqptr = weight_data_dequantized.row(n);

        for (int b = 0; b < block_count; b++)
        {
            const int k0 = b * block_size;
            const int max_kk = block_size < K - k0 ? block_size : K - k0;

            float absmax = 0.f;
            for (int k = 0; k < max_kk; k++)
            {
                const float v = (float)fabs(ptr[k0 + k]);
                if (v > absmax)
                    absmax = v;
            }

            const float scale = absmax == 0.f ? 1.f : (float)qmax / absmax;
            scale_ptr[b] = scale;

            for (int k = 0; k < max_kk; k++)
            {
                int q = (int)roundf(ptr[k0 + k] * scale);
                if (q > qmax) q = qmax;
                if (q < -qmax) q = -qmax;

                const unsigned int v = (unsigned int)q & ((1u << bits) - 1u);
                const int bit_offset = (k0 + k) * bits;
                for (int bit = 0; bit < bits; bit++)
                {
                    if (v & (1u << bit))
                    {
                        const int out_bit = bit_offset + bit;
                        qptr[out_bit / 8] |= (unsigned char)(1u << (out_bit % 8));
                    }
                }

                deqptr[k0 + k] = q / scale;
            }
        }
    }
}

static ncnn::ParamDict make_gemm_param(int M, int N, int K, int quantize_term)
{
    ncnn::ParamDict pd;
    pd.set(0, 1.f); // alpha
    pd.set(1, 1.f); // beta
    pd.set(2, 0);   // transA
    pd.set(3, 1);   // transB
    pd.set(4, 0);   // constantA
    pd.set(5, 1);   // constantB
    pd.set(6, 0);   // constantC
    pd.set(7, M);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, -1); // broadcast_type_C
    pd.set(11, 0);  // output_N1M
    pd.set(14, 0);  // output_transpose
    pd.set(18, quantize_term);

    return pd;
}

static int test_gemm_block_quant(const ncnn::Mat& A, const ncnn::Mat& B, const ncnn::Mat& C, const ncnn::ParamDict& pd, int bits, int block_size, int has_input_scale, int constantC)
{
    const int K = B.w;
    const int N = B.h;

    ncnn::Mat B_input_scales;
    ncnn::Mat B1 = B;
    if (has_input_scale)
    {
        B_input_scales = make_input_scales(K);
        B1 = B.clone();

        const float* input_scale_ptr = B_input_scales;
        for (int n = 0; n < N; n++)
        {
            float* ptr = B1.row(n);
            for (int k = 0; k < K; k++)
                ptr[k] /= input_scale_ptr[k];
        }
    }

    ncnn::Mat B_quantized;
    ncnn::Mat B_quantize_scales;
    ncnn::Mat B_dequantized;
    quantize_weight(B1, bits, block_size, B_quantized, B_quantize_scales, B_dequantized);

    if (has_input_scale)
    {
        const float* input_scale_ptr = B_input_scales;
        for (int n = 0; n < N; n++)
        {
            float* ptr = B_dequantized.row(n);
            for (int k = 0; k < K; k++)
                ptr[k] *= input_scale_ptr[k];
        }
    }

    std::vector<ncnn::Mat> weights;
    weights.push_back(B_quantized);
    if (constantC)
        weights.push_back(C);
    weights.push_back(B_quantize_scales);
    if (has_input_scale)
        weights.push_back(B_input_scales);

    std::vector<ncnn::Mat> a;
    a.push_back(A);
    if (!constantC && !C.empty())
        a.push_back(C);

    ncnn::Option opt;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = false;

    if (bits != 8)
    {
        std::vector<ncnn::Mat> ref_weights;
        ref_weights.push_back(B_dequantized);
        if (constantC)
            ref_weights.push_back(C);

        ncnn::ParamDict ref_pd = pd;
        ref_pd.set(18, 0);

        std::vector<ncnn::Mat> refs;
        test_layer_naive(ncnn::layer_to_index("Gemm"), ref_pd, ref_weights, a, 1, refs, TEST_LAYER_DISABLE_GPU_TESTING);

        for (int t = 0; t < 2; t++)
        {
            std::vector<ncnn::Mat> outputs;
            test_layer_cpu(ncnn::layer_to_index("Gemm"), pd, weights, opt, a, 1, outputs, std::vector<ncnn::Mat>(), TEST_LAYER_DISABLE_GPU_TESTING | (t ? TEST_LAYER_ENABLE_THREADING : 0));
            if (CompareMat(outputs, refs, 0.001f) != 0)
                return -1;
        }

#if NCNN_VULKAN
        if (!has_input_scale && ncnn::get_gpu_count() > 0)
        {
            opt.use_packing_layout = true;
            std::vector<ncnn::Mat> outputs;
            int ret = test_layer_gpu(ncnn::layer_to_index("Gemm"), pd, weights, opt, a, 1, outputs, std::vector<ncnn::Mat>(), 0);
            if (ret != 233 && (ret != 0 || CompareMat(outputs, refs, 0.001f) != 0))
                return -1;
        }
#endif // NCNN_VULKAN

        return 0;
    }

    return test_layer("Gemm", pd, weights, a, 1, 0.001f, TEST_LAYER_DISABLE_GPU_TESTING | TEST_LAYER_ENABLE_THREADING);
}

static int test_gemm(int M, int N, int K, int bits, int block_size, int has_input_scale = 0, int transA = 0, int output_transpose = 0, int output_N1M = 0, int dims3 = 0)
{
    ncnn::Mat A = transA ? (dims3 ? ncnn::Mat(M, 1, K) : ncnn::Mat(M, K)) : dims3 || output_N1M ? ncnn::Mat(K, 1, M) : ncnn::Mat(K, M);
    ncnn::Mat B(K, N);
    ncnn::Mat input_scales;
    if (bits == 8)
    {
        if (has_input_scale)
            input_scales = make_input_scales(K);
        RandomizeA(A, transA, block_size, input_scales);
        RandomizeB(B, block_size, input_scales);
    }
    else
    {
        Randomize(A, -2.f, 2.f);
        Randomize(B, -2.f, 2.f);
    }

    ncnn::ParamDict pd = make_gemm_param(M, N, K, weight_block_quantize_term(bits, block_size, has_input_scale));
    pd.set(2, transA);
    pd.set(11, output_N1M);
    pd.set(14, output_transpose);
    const int ret = test_gemm_block_quant(A, B, ncnn::Mat(), pd, bits, block_size, has_input_scale, 0);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm failed M=%d N=%d K=%d bits=%d block_size=%d has_input_scale=%d transA=%d output_transpose=%d output_N1M=%d dims3=%d\n", M, N, K, bits, block_size, has_input_scale, transA, output_transpose, output_N1M, dims3);
    }

    return ret;
}

static int test_gemm_bias(int M, int N, int K, int bits, int block_size, const ncnn::Mat& C, float alpha, float beta, int has_input_scale, int transA, int output_transpose, int constantC, int output_N1M = 0, int output_elemtype = 0, int TILE_M = 0, int TILE_N = 0, int TILE_K = 0)
{
    int broadcast_type_C = 0;
    if (C.dims == 1 && C.w == 1)
    {
        // scalar
        broadcast_type_C = 0;
    }
    if (C.dims == 1 && C.w == M)
    {
        // M
        // auto broadcast from h to w is the ncnn-style convention
        broadcast_type_C = 1;
    }
    if (C.dims == 1 && C.w == N)
    {
        // N
        broadcast_type_C = 4;
    }
    if (C.dims == 2 && C.w == 1 && C.h == M)
    {
        // Mx1
        broadcast_type_C = 2;
    }
    if (C.dims == 2 && C.w == N && C.h == M)
    {
        // MxN
        broadcast_type_C = 3;
    }
    if (C.dims == 2 && C.w == N && C.h == 1)
    {
        // 1xN
        broadcast_type_C = 4;
    }

    ncnn::Mat A = transA ? ncnn::Mat(M, K) : output_N1M ? ncnn::Mat(K, 1, M) : ncnn::Mat(K, M);
    ncnn::Mat B(K, N);
    ncnn::Mat input_scales;
    if (bits == 8)
    {
        if (has_input_scale)
            input_scales = make_input_scales(K);
        RandomizeA(A, transA, block_size, input_scales);
        RandomizeB(B, block_size, input_scales);
    }
    else
    {
        Randomize(A, -2.f, 2.f);
        Randomize(B, -2.f, 2.f);
    }

    ncnn::ParamDict pd = make_gemm_param(M, N, K, weight_block_quantize_term(bits, block_size, has_input_scale));
    pd.set(0, alpha);
    pd.set(1, beta);
    pd.set(2, transA);
    pd.set(6, constantC);
    pd.set(10, broadcast_type_C);
    pd.set(11, output_N1M);
    pd.set(13, output_elemtype);
    pd.set(14, output_transpose);
    pd.set(20, TILE_M);
    pd.set(21, TILE_N);
    pd.set(22, TILE_K);
    const int ret = test_gemm_block_quant(A, B, C, pd, bits, block_size, has_input_scale, constantC);
    if (ret != 0)
    {
        fprintf(stderr, "test_gemm_bias failed M=%d N=%d K=%d bits=%d block_size=%d C.dims=%d C=(%d %d) alpha=%f beta=%f has_input_scale=%d transA=%d output_transpose=%d constantC=%d output_N1M=%d\n", M, N, K, bits, block_size, C.dims, C.w, C.h, alpha, beta, has_input_scale, transA, output_transpose, constantC, output_N1M);
    }

    return ret;
}

static int test_gemm_wq_int8_zero(int zero_A, int zero_B_block, int has_input_scale = 0, int transA = 0)
{
    const int M = 31;
    const int N = 16;
    const int K = 67;
    const int block_size = 32;

    ncnn::Mat A = transA ? ncnn::Mat(M, K) : ncnn::Mat(K, M);
    ncnn::Mat B(K, N);
    ncnn::Mat input_scales = has_input_scale ? make_input_scales(K) : ncnn::Mat();
    RandomizeA(A, transA, block_size, input_scales);
    RandomizeB(B, block_size, input_scales);

    if (zero_A)
        A.fill(0.f);
    if (zero_B_block)
    {
        for (int n = 0; n < N; n++)
        {
            float* ptr = B.row(n);
            for (int k = 0; k < block_size; k++)
                ptr[k] = 0.f;
        }
    }

    ncnn::ParamDict pd = make_gemm_param(M, N, K, weight_block_quantize_term(8, block_size, has_input_scale));
    pd.set(2, transA);
    const int ret = test_gemm_block_quant(A, B, ncnn::Mat(), pd, 8, block_size, has_input_scale, 0);
    if (ret != 0)
        fprintf(stderr, "test_gemm_wq_int8_zero failed zero_A=%d zero_B_block=%d has_input_scale=%d transA=%d\n", zero_A, zero_B_block, has_input_scale, transA);

    return ret;
}

static int test_gemm_wq_int8_tile(int M, int N, int K, int block_size, int TILE_M, int TILE_N, int TILE_K, int has_input_scale = 0, int transA = 0, int output_transpose = 0)
{
    ncnn::Mat A = transA ? ncnn::Mat(M, K) : ncnn::Mat(K, M);
    ncnn::Mat B(K, N);
    ncnn::Mat input_scales = has_input_scale ? make_input_scales(K) : ncnn::Mat();
    RandomizeA(A, transA, block_size, input_scales);
    RandomizeB(B, block_size, input_scales);

    ncnn::ParamDict pd = make_gemm_param(M, N, K, weight_block_quantize_term(8, block_size, has_input_scale));
    pd.set(2, transA);
    pd.set(14, output_transpose);
    pd.set(20, TILE_M);
    pd.set(21, TILE_N);
    pd.set(22, TILE_K);

    const int ret = test_gemm_block_quant(A, B, ncnn::Mat(), pd, 8, block_size, has_input_scale, 0);
    if (ret != 0)
        fprintf(stderr, "test_gemm_wq_int8_tile failed M=%d N=%d K=%d TILE_M=%d TILE_N=%d TILE_K=%d input_scale=%d transA=%d output_transpose=%d\n", M, N, K, TILE_M, TILE_N, TILE_K, has_input_scale, transA, output_transpose);

    return ret;
}

static int test_gemm_wq_int8_exact_weight_tail(int K)
{
    const int M = 4;
    const int N = 6;
    const int block_size = 32;
    const int block_count = (K + block_size - 1) / block_size;

    ncnn::Mat A(K, M);
    RandomizeA(A, 0, block_size, ncnn::Mat());

    std::vector<signed char> B_storage((size_t)K * N);
    for (int n = 0; n < N; n++)
    {
        signed char* ptr = &B_storage[(size_t)n * K];
        for (int k = 0; k < K; k++)
            ptr[k] = (signed char)((n * 19 + k * 11) % 101 - 50);
    }

    ncnn::Mat B_quantized(K, N, (void*)&B_storage[0], (size_t)1u);
    ncnn::Mat B_quantize_scales(block_count, N);
    for (int n = 0; n < N; n++)
    {
        float* scales = B_quantize_scales.row(n);
        for (int b = 0; b < block_count; b++)
            scales[b] = 16.f + n * 3 + b;
    }

    std::vector<ncnn::Mat> weights(2);
    weights[0] = B_quantized;
    weights[1] = B_quantize_scales;

    const ncnn::ParamDict pd = make_gemm_param(M, N, K, weight_block_quantize_term(8, block_size));
    const int ret = test_layer("Gemm", pd, weights, A, 0.001f, TEST_LAYER_DISABLE_GPU_TESTING | TEST_LAYER_ENABLE_THREADING);
    if (ret != 0)
        fprintf(stderr, "test_gemm_wq_int8_exact_weight_tail failed K=%d\n", K);

    return ret;
}

#if defined(NCNN_TEST_X86_PACKED_DESCALES)
static int test_gemm_wq_int8_descales_ntail()
{
    const int N = 8;
    const int K = 19;
    const int block_size = 32;

    ncnn::Mat B(K, N, (size_t)1u);
    B.fill<signed char>(1);
    ncnn::Mat scales(1, N);
    for (int i = 0; i < N; i++)
        scales[i] = (float)(1 << (i + 1));

    const ncnn::Mat weights[] = {B, scales};
    ncnn::ParamDict pd = make_gemm_param(0, N, K, weight_block_quantize_term(8, block_size));
    pd.set(21, 6); // the two tail descales end immediately before the refcount

    ncnn::Option opt;
    opt.num_threads = 1;
    ncnn::Gemm_x86 gemm;
    if (gemm.load_param(pd) != 0 || gemm.load_model(ncnn::ModelBinFromMatArray(weights)) != 0 || gemm.create_pipeline(opt) != 0)
        return -1;

    const ncnn::Mat& descales = gemm.BT_data_wq_int8_descales;
    const float* tail = descales.row(N - 2);
    if (tail[0] != 1.f / 128 || tail[1] != 1.f / 256 || *descales.refcount != 1)
    {
        fprintf(stderr, "test_gemm_wq_int8_descales_ntail failed tail=(%g,%g) refcount=%d\n", tail[0], tail[1], *descales.refcount);
        gemm.destroy_pipeline(opt);
        return -1;
    }

    gemm.destroy_pipeline(opt);
    return 0;
}
#endif

static int test_gemm_wq_int8_input_scale_equivalence(int transA, int output_transpose)
{
    const int M = 17;
    const int N = 19;
    const int K = 67;
    const int block_size = 32;
    const int block_count = (K + block_size - 1) / block_size;

    ncnn::Mat input_scales = make_input_scales(K);
    ncnn::Mat A_scaled = transA ? ncnn::Mat(M, K) : ncnn::Mat(K, M);
    RandomizeA(A_scaled, transA, block_size, ncnn::Mat());

    ncnn::Mat A = A_scaled.clone();
    const float* input_scale_ptr = input_scales;
    for (int i = 0; i < M; i++)
    {
        for (int k = 0; k < K; k++)
        {
            if (transA)
                A.row(k)[i] /= input_scale_ptr[k];
            else
                A.row(i)[k] /= input_scale_ptr[k];
        }
    }

    for (int k = block_size; k < block_size * 2; k++)
    {
        if (transA)
        {
            A_scaled.row(k)[M - 1] = 0.f;
            A.row(k)[M - 1] = 0.f;
        }
        else
        {
            A_scaled.row(M - 1)[k] = 0.f;
            A.row(M - 1)[k] = 0.f;
        }
    }

    ncnn::Mat B_quantized(K, N, (size_t)1u);
    for (int n = 0; n < N; n++)
    {
        signed char* ptr = B_quantized.row<signed char>(n);
        for (int k = 0; k < K; k++)
            ptr[k] = (signed char)((n * 13 + k * 17) % 127 - 63);
    }

    ncnn::Mat B_quantize_scales(block_count, N);
    for (int n = 0; n < N; n++)
    {
        float* ptr = B_quantize_scales.row(n);
        for (int g = 0; g < block_count; g++)
            ptr[g] = 32.f + (n + g) % 4 * 8.f;
    }

    std::vector<ncnn::Mat> weights(2);
    weights[0] = B_quantized;
    weights[1] = B_quantize_scales;

    std::vector<ncnn::Mat> scaled_weights(3);
    scaled_weights[0] = B_quantized;
    scaled_weights[1] = B_quantize_scales;
    scaled_weights[2] = input_scales;

    ncnn::Option opt;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = false;

    ncnn::ParamDict pd = make_gemm_param(M, N, K, weight_block_quantize_term(8, block_size));
    pd.set(2, transA);
    pd.set(14, output_transpose);
    ncnn::ParamDict scaled_pd = make_gemm_param(M, N, K, weight_block_quantize_term(8, block_size, 1));
    scaled_pd.set(2, transA);
    scaled_pd.set(14, output_transpose);

    for (int t = 0; t < 2; t++)
    {
        ncnn::Mat output;
        ncnn::Mat scaled_output;
        test_layer_cpu(ncnn::layer_to_index("Gemm"), pd, weights, opt, A_scaled, output, ncnn::Mat(), TEST_LAYER_DISABLE_GPU_TESTING | (t ? TEST_LAYER_ENABLE_THREADING : 0));
        test_layer_cpu(ncnn::layer_to_index("Gemm"), scaled_pd, scaled_weights, opt, A, scaled_output, ncnn::Mat(), TEST_LAYER_DISABLE_GPU_TESTING | (t ? TEST_LAYER_ENABLE_THREADING : 0));
        if (CompareMat(output, scaled_output, 0.001f) != 0)
        {
            fprintf(stderr, "test_gemm_wq_int8_input_scale_equivalence failed transA=%d output_transpose=%d threading=%d\n", transA, output_transpose, t);
            return -1;
        }
    }

    return 0;
}

static int test_gemm_wq_int8_pipeline()
{
    const int N = 31;
    const int K = 67;
    const int block_size = 32;

    ncnn::Mat B_input_scales = make_input_scales(K);
    ncnn::Mat B_quantized(K, N, (size_t)1u);
    ncnn::Mat B_quantize_scales(3, N);
    B_quantize_scales.fill(1.f);
    for (int n = 0; n < N; n++)
    {
        signed char* ptr = B_quantized.row<signed char>(n);
        for (int k = 0; k < K; k++)
            ptr[k] = (signed char)((n * 19 + k * 11) % 101 - 50);
    }

    std::vector<ncnn::Mat> weights(3);
    weights[0] = B_quantized;
    weights[1] = B_quantize_scales;
    weights[2] = B_input_scales;

    ncnn::Layer* gemm = ncnn::create_layer_cpu("Gemm");
    if (!gemm)
        return -1;

    ncnn::ParamDict pd = make_gemm_param(0, N, K, weight_block_quantize_term(8, block_size, 1));
    const int requested_pack = 2;
    pd.set(12, requested_pack);
    gemm->load_param(pd);
    gemm->load_model(ncnn::ModelBinFromMatArray(weights.data()));

    ncnn::Option opt;
    opt.lightmode = false;
    opt.num_threads = 2;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = false;

    gemm->create_pipeline(opt);

    int test_ret = 0;
    const int test_M[] = {128, 1, 7};
    const int test_threads[] = {2, 1, 4};
    for (int t = 0; t < 3; t++)
    {
        const int M = test_M[t];
        ncnn::Mat A(K, M);
        RandomizeA(A, 0, block_size, B_input_scales);

        ncnn::Mat reference;
        test_layer_naive(ncnn::layer_to_index("Gemm"), pd, weights, A, reference, TEST_LAYER_DISABLE_GPU_TESTING);

        std::vector<ncnn::Mat> bottom_blobs(1, A);
        std::vector<ncnn::Mat> top_blobs(1);
        ncnn::Option opt1 = opt;
        opt1.num_threads = test_threads[t];
        gemm->forward(bottom_blobs, top_blobs, opt1);
        const int expected_pack = M % requested_pack == 0 ? requested_pack : 1;
        if (top_blobs[0].elempack != expected_pack || reference.elempack != expected_pack
                || CompareMat(top_blobs[0], reference, 0.001f) != 0)
        {
            fprintf(stderr, "test_gemm_wq_int8_pipeline failed M=%d threads=%d\n", M, opt1.num_threads);
            test_ret = -1;
            break;
        }
    }

    gemm->destroy_pipeline(opt);
    delete gemm;

    return test_ret;
}

static int test_gemm_lowbit_legacy_shape(int bits, int constantM, const ncnn::Mat& C)
{
    const int M = 3;
    const int N = 4;
    const int K = 33;
    const int block_size = 32;
    const ncnn::ParamDict pd = make_gemm_param(constantM, N, K, weight_block_quantize_term(bits, block_size));

    int ret = test_gemm_block_quant(RandomMat(K, M), RandomMat(K, N), C, pd, bits, block_size, 0, 0);
    if (ret != 0)
        fprintf(stderr, "test_gemm_lowbit_legacy_shape failed bits=%d constantM=%d C.w=%d\n", bits, constantM, C.w);
    return ret;
}

static int test_gemm_0()
{
    return 0
           || test_gemm_bias(7, 22, 19, 4, 32, RandomMat(22, 7), 1.f, 1.f, 0, 0, 0, 0)
           || test_gemm_bias(7, 22, 35, 6, 32, RandomMat(22, 7), 1.f, 1.f, 0, 0, 0, 0, 0, 0, 0, 0, 16)
           || test_gemm_lowbit_legacy_shape(4, 5, ncnn::Mat())
           || test_gemm_lowbit_legacy_shape(4, 3, RandomMat(2))
           || test_gemm_lowbit_legacy_shape(6, 5, RandomMat(2))
           || test_gemm(3, 5, 65, 4, 64)
           || test_gemm(3, 4, 33, 4, 32, 1)
           || test_gemm(12, 7, 33, 4, 32, 0, 1, 0, 1)
           || test_gemm(3, 8, 135, 4, 128, 0, 0, 1)
           || test_gemm(35, 8, 35, 4, 32, 0, 1, 1)
           || test_gemm_bias(3, 4, 33, 4, 32, RandomMat(1), 1.7f, 0.3f, 0, 0, 0, 1)
           || test_gemm(4, 7, 67, 6, 64)
           || test_gemm(2, 4, 31, 6, 32, 1)
           || test_gemm(3, 4, 129, 6, 128)
           || test_gemm(9, 8, 35, 6, 32, 0, 1, 1)
           || test_gemm_bias(1, 12, 67, 6, 64, RandomMat(12), 0.7f, 1.3f, 0, 0, 1, 1)
           || test_gemm_bias(39, 43, 113, 4, 32, RandomMat(43, 39), 0.7f, 1.3f, 0, 0, 0, 0, 0, 0, 16, 16, 48)
           || test_gemm_bias(35, 37, 113, 6, 64, RandomMat(37), 1.7f, 0.3f, 0, 1, 1, 1, 1, 0, 16, 16, 48)
           || test_gemm_bias(4, 7, 67, 6, 64, RandomMat(7, 4), 0.7f, 1.3f, 1, 0, 0, 0);
}

static int test_gemm_1(int M, int N, int K, int block_size)
{
    return 0
           || test_gemm(M, N, K, 8, block_size)
           || test_gemm(M, N, K, 8, block_size, 1, 0, 1);
}

static int test_gemm_2()
{
    const int M = 5;
    const int N = 7;
    const int K = 35;
    const int block_size = 32;

    return 0
           || test_gemm_bias(31, 16, 80, 8, 32, RandomMat(1), 0.7f, 1.3f, 0, 1, 1, 0)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(31), 1.f, 0.3f, 1, 0, 0, 0)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(1, 31), 0.7f, 1.f, 0, 0, 1, 0)
           || test_gemm_bias(28, 28, 68, 8, 64, RandomMat(28, 28), 0.7f, 0.3f, 1, 1, 1, 0)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(31), 0.7f, 1.3f, 0, 1, 0, 0)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(1, 31), 1.3f, 0.7f, 1, 0, 0, 0)
           || test_gemm_bias(32, 31, 67, 8, 32, RandomMat(31, 32), -0.7f, -1.3f, 1, 1, 1, 0, 0, 1)
           || test_gemm_bias(M, N, K, 8, block_size, RandomMat(N), 1.f, 0.f, 0, 0, 0, 0)
           || test_gemm(3, 5, 67, 8, 64, 0, 0, 0, 1)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(31, 31), 0.7f, 0.3f, 1, 0, 1, 0, 1)
           || test_gemm_bias(32, 31, 67, 8, 32, RandomMat(31, 32), -0.7f, -1.3f, 0, 1, 0, 0, 0, 1)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(31), 1.7f, 0.3f, 1, 0, 1, 1);
}

static int test_gemm_3()
{
    return 0
           || test_gemm_wq_int8_tile(4, 8, 19, 32, 4, 6, 32)
           || test_gemm_wq_int8_zero(1, 0)
           || test_gemm_wq_int8_zero(0, 1)
           || test_gemm_wq_int8_zero(1, 0, 1, 0)
           || test_gemm_wq_int8_zero(1, 0, 0, 1)
           || test_gemm_wq_int8_zero(1, 0, 1, 1)
           || test_gemm_wq_int8_tile(16, 4, 64, 32, 16, 4, 32)
           || test_gemm_bias(3, 20, 66, 8, 64, RandomMat(20), 1.f, 0.5f, 1, 0, 1, 1, 0, 0, 2, 16, 64)
           || test_gemm_bias(18, 16, 64, 8, 32, RandomMat(16), 0.7f, 1.f, 0, 1, 1, 0, 0, 0, 18, 16, 17)
           || test_gemm_bias(18, 16, 64, 8, 32, RandomMat(16), 0.7f, 0.5f, 0, 1, 1, 0, 0, 0, 18, 16, 17)
           || test_gemm_bias(18, 16, 64, 8, 32, RandomMat(16), 0.7f, 1.f, 0, 1, 0, 0, 0, 0, 18, 16, 17)
           || test_gemm_bias(24, 24, 80, 8, 32, RandomMat(24, 24), 0.7f, 1.f, 0, 1, 0, 0, 0, 0, 12, 12, 32)
           || test_gemm_bias(7, 6, 64, 8, 32, RandomMat(1, 7), 1.f, 0.5f, 1, 1, 1, 0, 1, 0, 4, 4, 32)
           || test_gemm_bias(9, 8, 128, 8, 64, RandomMat(9), 1.f, 0.5f, 1, 1, 0, 1, 0, 0, 8, 8, 64)
           || test_gemm(5, 3, 65, 8, 64, 0, 0, 0, 0, 1)
           || test_gemm(7, 9, 67, 8, 32, 0, 1, 0, 0, 1)
           || test_gemm(7, 9, 67, 8, 64, 1, 1, 1)
           || test_gemm(8, 7, 34, 8, 32, 1)
           || test_gemm(7, 9, 34, 8, 32, 1, 1, 1)
           || test_gemm_wq_int8_tile(1, 17, 33, 32, 1, 4, 32)
           || test_gemm_wq_int8_tile(17, 19, 35, 32, 9, 4, 32, 1, 0, 1)
           || test_gemm(15, 15, 68, 8, 64, 0, 1)
           || test_gemm_wq_int8_tile(13, 19, 35, 32, 7, 5, 17)
           || test_gemm_wq_int8_tile(13, 19, 80, 32, 7, 5, 48)
           || test_gemm_wq_int8_tile(7, 9, 67, 64, 5, 7, 48)
           || test_gemm(31, 31, 68, 8, 64, 1, 1, 1)
           || test_gemm(31, 32, 72, 8, 64, 0, 1, 1)
           || test_gemm(31, 31, 80, 8, 32, 1, 1, 1)
           || test_gemm(31, 31, 72, 8, 64, 1, 1)
           || test_gemm(28, 28, 68, 8, 64, 0, 1)
           || test_gemm(2, 1, 49, 8, 32, 0, 1, 1)
           || test_gemm(1, 2, 49, 8, 32, 0, 1, 1)
           || test_gemm(2, 5, 67, 8, 32, 0, 0, 1)
           || test_gemm_bias(31, 31, 67, 8, 32, RandomMat(1), 0.7f, 1.3f, 0, 0, 0, 0)
           || test_gemm_bias(31, 16, 80, 8, 32, RandomMat(16, 31), 0.7f, 1.f, 0, 1, 1, 0)
           || test_gemm_bias(28, 28, 68, 8, 64, RandomMat(28, 28), 0.7f, 0.3f, 1, 1, 0, 0)
           || test_gemm_bias(3, 20, 68, 8, 64, RandomMat(20, 3), 0.7f, 1.f, 1, 1, 0, 0)
           || test_gemm_bias(3, 32, 68, 8, 64, RandomMat(32, 3), 0.7f, 0.3f, 1, 1, 1, 0)
           || test_gemm_bias(24, 15, 47, 8, 32, RandomMat(15, 24), 0.7f, 0.3f, 0, 0, 0, 0)
           || test_gemm_bias(24, 15, 47, 8, 32, RandomMat(15, 24), 0.7f, 1.f, 1, 0, 0, 0)
           || test_gemm_bias(24, 15, 47, 8, 32, RandomMat(15, 24), 0.7f, 0.3f, 1, 1, 1, 0)
           || test_gemm_bias(31, 15, 47, 8, 32, RandomMat(15), 0.7f, 1.f, 0, 0, 1, 0, 0, 1)
           || test_gemm_bias(20, 15, 47, 8, 32, RandomMat(15, 20), 0.7f, 0.3f, 0, 0, 0, 0)
           || test_gemm_bias(15, 15, 47, 8, 32, RandomMat(15, 15), 0.7f, 0.3f, 0, 0, 0, 0)
           || test_gemm_bias(31, 15, 47, 8, 32, RandomMat(15, 31), 0.7f, 1.f, 1, 0, 1, 0)
           || test_gemm_bias(15, 20, 47, 8, 32, RandomMat(15), 0.7f, 1.f, 0, 0, 1, 0)
           || test_gemm_bias(15, 15, 47, 8, 32, RandomMat(1), 0.7f, 1.f, 0, 0, 1, 0)
           || test_gemm_bias(28, 16, 47, 8, 32, RandomMat(16), 0.7f, 0.3f, 0, 0, 1, 0)
           || test_gemm_bias(18, 8, 47, 8, 32, RandomMat(18), 0.7f, 0.3f, 0, 0, 1, 0)
           || test_gemm_bias(20, 15, 47, 8, 32, RandomMat(15), 0.7f, 1.f, 0, 0, 0, 0, 0, 1)
           || test_gemm_bias(28, 15, 47, 8, 32, RandomMat(15, 28), 0.7f, 1.f, 1, 0, 1, 0)
           || test_gemm_bias(31, 3, 47, 8, 32, RandomMat(3, 31), 0.7f, 1.f, 1, 0, 0, 0)
           || test_gemm_bias(18, 16, 47, 8, 32, RandomMat(18), 0.7f, 0.3f, 0, 0, 1, 0)
           || test_gemm_bias(28, 16, 47, 8, 32, RandomMat(16, 28), 0.7f, 0.3f, 0, 0, 1, 0)
           || test_gemm_bias(24, 16, 47, 8, 32, RandomMat(16, 24), 0.7f, 0.3f, 0, 0, 1, 0)
           || test_gemm_bias(16, 16, 47, 8, 32, RandomMat(16, 16), 0.7f, 0.3f, 0, 0, 1, 0)
           || test_gemm_bias(12, 3, 33, 8, 32, RandomMat(3, 12), 0.7f, 1.f, 0, 1, 1, 0, 0, 0, 0, 0, 64)
           || test_gemm(1, 8, 33, 8, 32, 0, 1, 1)
           || test_gemm_bias(12, 15, 67, 8, 32, RandomMat(15, 12), 0.7f, 1.f, 0, 1, 0, 0, 0, 0, 12, 12, 32)
           || test_gemm_bias(15, 12, 67, 8, 32, RandomMat(12, 15), 0.7f, 1.f, 0, 1, 1, 0)
           || test_gemm_bias(24, 24, 80, 8, 32, RandomMat(24, 24), 0.7f, 1.f, 0, 1, 1, 0, 0, 0, 12, 12, 32)
           || test_gemm_bias(31, 31, 35, 8, 32, RandomMat(31, 31), 0.7f, 0.3f, 0, 1, 0, 0, 0, 1);
}
#if NCNN_VULKAN
static int test_gemm_int4_packed_storage(bool bf16)
{
    ncnn::Layer* reshape = ncnn::create_layer_vulkan("Reshape");
    ncnn::Layer* rmsnorm = ncnn::create_layer_vulkan("RMSNorm");
    const bool supported = reshape && rmsnorm;
    delete reshape;
    delete rmsnorm;
    if (!supported)
        return 0;

    const char* param = "7767517\n4 4\n"
                        "Input in 0 1 a\n"
                        "Gemm gemm 1 1 a b 3=1 5=1 8=8 9=32 18=400\n"
                        "Reshape reshape 1 1 b c 0=4 1=2 2=-1\n"
                        "RMSNorm norm 1 1 c y 0=4 2=0\n";

    const signed char weights[8] = {1, -2, 3, -4, 5, -6, 7, -1};
    std::vector<unsigned char> data;
    for (int i = 0; i < 8; i++)
    {
        const unsigned char q = (unsigned char)weights[i] & 15;
        for (int k = 0; k < 16; k++)
            data.push_back((unsigned char)(q | (q << 4)));
    }
    for (int i = 0; i < 8; i++)
    {
        data.push_back(0);
        data.push_back(0);
        data.push_back(0x80);
        data.push_back(0x40);
    }

    ncnn::Net net;
    net.opt.use_vulkan_compute = true;
    net.opt.use_fp16_packed = !bf16;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_packed = bf16;
    net.opt.use_bf16_storage = false;

    const unsigned char* ptr = data.data();
    ncnn::DataReaderFromMemory reader(ptr, data.size());
    if (net.load_param_mem(param) != 0 || !net.layers()[1]->support_vulkan || !net.layers()[3]->support_vulkan
            || net.load_model(reader) != 0 || ptr != data.data() + data.size())
        return -1;

    ncnn::Mat A(32, 14);
    for (int i = 0; i < 14; i++)
    {
        float* row = A.row(i);
        for (int k = 0; k < 32; k++)
            row[k] = (i + 1) * 0.125f;
    }

    ncnn::Mat out;
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("a", A) != 0 || ex.extract("y", out) != 0 || out.w != 4 || out.h != 2 || out.c != 14)
        return -1;

    const float norms[2] = {sqrtf(30.f / 4), sqrtf(111.f / 4)};
    for (int i = 0; i < 14; i++)
    {
        const float* outptr = out.channel(i);
        for (int j = 0; j < 8; j++)
        {
            const float expected = weights[j] / norms[j / 4];
            if (!(fabsf(outptr[j] - expected) < 0.02f))
            {
                fprintf(stderr, "Gemm int4 packed storage failed bf16=%d row=%d i=%d expected=%g actual=%g\n",
                        bf16, i, j, expected, outptr[j]);
                return -1;
            }
        }
    }

    return 0;
}

#endif // NCNN_VULKAN
#endif // NCNN_WEIGHT_QUANT

int main()
{
    SRAND(7767517);

#if NCNN_WEIGHT_QUANT
#if NCNN_VULKAN
    if (ncnn::get_gpu_count() > 0 && (test_gemm_int4_packed_storage(false) != 0 || test_gemm_int4_packed_storage(true) != 0))
        return 1;
#endif
#if defined(NCNN_TEST_X86_PACKED_DESCALES)
    if (test_gemm_wq_int8_descales_ntail() != 0)
        return -1;
#endif
    int ret = test_gemm_packed_row_size()
              || test_gemm_wq_int8_exact_weight_tail(3)
              || test_gemm_wq_int8_exact_weight_tail(4)
              || test_gemm_wq_int8_exact_weight_tail(33)
              || test_gemm_wq_int8_exact_weight_tail(34)
              || test_gemm_wq_int8_exact_weight_tail(35)
              || test_gemm_wq_int8_input_scale_equivalence(0, 0)
              || test_gemm_wq_int8_input_scale_equivalence(1, 1)
              || test_gemm_wq_int8_pipeline()
              || test_gemm_0()
              || test_gemm_2()
              || test_gemm_3();
    if (ret != 0)
        return ret;

    const int mnkb[][4] = {
        {31, 31, 35, 32},
        {12, 20, 68, 64},
        {12, 20, 67, 64},
        {24, 24, 72, 64},
        {16, 16, 80, 32},
        {16, 15, 35, 32},
        {20, 20, 35, 32},
        {32, 32, 96, 32},
        {32, 31, 129, 128}
    };

    for (int i = 0; i < (int)(sizeof(mnkb) / sizeof(mnkb[0])); i++)
    {
        ret = test_gemm_1(mnkb[i][0], mnkb[i][1], mnkb[i][2], mnkb[i][3]);
        if (ret != 0)
            return ret;
    }

#endif

    return 0;
}
