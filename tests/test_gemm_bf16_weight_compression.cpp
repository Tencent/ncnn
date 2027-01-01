// SPDX-License-Identifier: BSD-3-Clause

#include "net.h"

#if NCNN_VULKAN && NCNN_BF16 && NCNN_STDIO && NCNN_STRING
#include "datareader.h"
#include "gpu.h"
#include "pipeline.h"
#include "vulkan/gemm_vulkan.h"
#include <string.h>

static unsigned int zip_test_bits(int i, int first, int outliers)
{
    // Include signed zero and exponents on both sides of the window.
    if (i < outliers)
    {
        if (i % 16 == 0)
            return 0x8000u;

        const unsigned int e = i % 2 ? first - 1 - i % 12 : first + 8 + i % 8;
        return (i % 3 ? 0x8000u : 0) | (e << 7) | (i % 128);
    }

    return (i % 3 ? 0x8000u : 0) | ((first + i % 8) * 128u + i % 128);
}

// Check the physical codes and the exponent bases independently
// of the GPU reader, including the exponent window starting at zero.
static int test_zip_encoding(int device, int N, int K, int first, int outliers)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, -1);
    ncnn::Mat expected;
    for (int threads = 1; threads <= 3; threads += 2)
    {
        ncnn::Layer* op = ncnn::create_layer_vulkan("Gemm");
        if (!op)
            return -1;

        op->vkdev = ncnn::get_gpu_device(device);
        if (op->load_param(pd))
        {
            delete op;
            return -1;
        }

        ncnn::Gemm_vulkan& layer = *static_cast<ncnn::Gemm_vulkan*>(op);
        layer.B_data.create(K, N);
        for (int i = 0; i < N * K; i++)
        {
            const unsigned int v = zip_test_bits(i, first, outliers);
            const unsigned int bits = v << 16;
            memcpy(&layer.B_data[i], &bits, sizeof(bits));
        }
        ncnn::Option opt;
        opt.num_threads = threads;
        opt.use_vulkan_compute = opt.use_cooperative_matrix = true;
        opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = true;
        opt.use_bf16_storage = true;
        opt.use_bf16_weight_compression = true;
        const int ret = op->create_pipeline(opt);
        const bool valid = layer.use_cooperative_matrix && layer.pipeline_gemm && layer.pipeline_gemm->pipeline();
        const ncnn::Mat stream = layer.B_data_packed;
        const int sn = layer.UNROLL_SG_N;
        const int wn = layer.UNROLL_WG_N;
        const int sk = layer.UNROLL_SG_K;
        const int tn = layer.coopmat_N;
        const int tk = layer.coopmat_K;
        op->destroy_pipeline(opt);
        delete op;
        if (ret || !valid || stream.elemsize != 8u)
            return -1;

        const int kk = (K + tk - 1) / tk;
        const int block_n = tn * sn * wn;
        const int count = (N + block_n - 1) / block_n * block_n * kk * tk;
        const size_t bytes = stream.total() * stream.elemsize;
        const unsigned int* header = stream;
        if (bytes < 4 || header[0] < 5 || header[0] > 17)
            return -1;

        const unsigned int page_rows = 1u << header[0];
        const unsigned int pages = (count / 8 + page_rows - 1) / page_rows;
        const unsigned int data = (1 + pages + 31) / 32 * 32;
        const unsigned int index = data + count / 4;
        const unsigned int table = index + count / 8;
        if (outliers == 0 && header[0] != 17)
            return -1;
        if (bytes < table * 4 + 8)
            return -1;

        for (int i = 0; i < count / 8; i++)
        {
            const unsigned int a = header[data + i * 2];
            const unsigned int b = header[data + i * 2 + 1];
            const unsigned int c = header[index + i];
            const unsigned int id = ((c >> 2) & 0x0fu) | ((c >> 14) & 0xf0u);
            const unsigned int tail = (c << 8) | (c >> 24);
            const size_t entry = (size_t)header[1 + i / page_rows] + id;
            if (entry < table / 2 || entry >= bytes / 8)
                return -1;

            for (int j = 0; j < 8; j++)
            {
                const int p = i * 8 + j;
                const int tile = p / (tn * tk);
                const int group = tile / sn % (wn * kk);
                const int depth = group < kk / sk * sk * wn ? sk : 1;
                const int n = (tile / (sn * wn * kk) * wn + group / depth % wn) * sn * tn + tile % sn * tn + p % tn;
                const int k = (group / (wn * depth) * depth + group % depth) * tk + p / tn % tk;
                const int pos = n * K + k;
                const unsigned int ref = n >= N || k >= K ? 0 : zip_test_bits(pos, first, outliers);
                const unsigned int e = ref >> 7 & 255;
                const unsigned int shift = j % 2 * 16;
                unsigned int u = (j < 2 ? a : j < 4 ? b : tail) >> shift;
                if (j >= 6)
                    u = (a >> (shift + 10) & 31) | ((b >> (shift + 10) & 31) << 5) | ((tail >> (shift + 14) & 1) << 15);
                const unsigned int bits = u >> 7 & 7;
                const unsigned int correction = header[entry * 2 + j / 4] >> (shift + j / 2 % 2 * 8) & 255;
                if (e - first < 8 && correction != (unsigned int)first)
                    return -1;
                if ((u & 0x807f) != (ref & 0x807f) || bits + correction != e || (correction && (correction & 7) != (unsigned int)(first & 7)))
                    return -1;
            }
        }

        if (!expected.empty() && (bytes != expected.total() * expected.elemsize || memcmp(expected.data, stream.data, bytes)))
            return -1;
        expected = stream;
    }
    return 0;
}

static int test_zip_gemm(int device, int N, int K, int fixed_m, int transA = 0, int transB = 1, int bias = -1,
                         int output_transpose = 0, int output_pack = 0, int dims = 2, int constantA = 0, bool wide = false, bool fp16 = false)
{
    // With constant A, supply C as the runtime input. Otherwise use constant C.
    const int a_size = constantA ? fixed_m * K : 0;
    const int c_size = bias < 0 ? 0 : bias == 0 ? 1 : bias == 3 ? fixed_m * N : bias == 4 ? N : fixed_m;
    char param[320];
    snprintf(param, sizeof(param), "7767517\n2 2\nInput input 0 1 in\nGemm proj 1 1 in out 0=%f 1=0.25 2=%d 3=%d 4=%d 5=1 6=%d 7=%d 8=%d 9=%d 10=%d 11=%d 12=%d 14=%d\n",
             bias == -1 ? 1.f : 0.75f, transA, transB, constantA, !constantA, fixed_m, N, K, constantA ? -1 : bias, dims == 3, output_pack, output_transpose);

    ncnn::Mat weights(a_size + N * K + c_size + 1 + constantA + (c_size != 0));
    int pos = 0;
    if (constantA)
    {
        weights[pos++] = 0.f;
        for (int i = 0; i < a_size; i++)
            weights[pos++] = (i % 19 - 9) / 17.f;
    }
    weights[pos++] = 0.f;
    unsigned int seed = 1;
    for (int i = 0; i < N * K; i++)
    {
        // Include signed values and non-BF16 inputs to check the original
        // upload rounding. Force one or several individual exceptions.
        float x = (float)(1 + i % 31) / 71.f;
        if (i == 0 || (wide && i % 16 == 0))
            x = 0.f;
        if (wide)
        {
            // Force several table boundaries within one CM weight group.
            seed = seed * 1664525u + 1013904223u;
            x *= 1u << ((seed >> 24) % 24);
        }
        weights[pos++] = (i % 3) ? x : -x;
    }

    if (c_size)
    {
        weights[pos++] = 0.f;
        for (int i = 0; i < c_size; i++)
            weights[pos++] = (i % 5 - 2) / 7.f;
    }

    ncnn::Net nets[2];
    for (int i = 0; i < 2; i++)
    {
        ncnn::Net& net = nets[i];
        net.set_vulkan_device(device);
        net.opt.use_vulkan_compute = true;
        net.opt.use_cooperative_matrix = true;
        net.opt.use_bf16_packed = !fp16;
        net.opt.use_bf16_storage = !fp16;
        net.opt.use_fp16_packed = net.opt.use_fp16_storage = fp16;
        net.opt.use_fp16_uniform = net.opt.use_fp16_arithmetic = false;
        if (net.opt.use_bf16_weight_compression)
            return -1;
        net.opt.use_bf16_weight_compression = i == 1;
        const unsigned char* ptr = (const unsigned char*)weights.data;
        ncnn::DataReaderFromMemory reader(ptr, weights.w * weights.elemsize);
        if (net.load_param_mem(param) || net.load_model(reader))
        {
            fprintf(stderr, "load failed N=%d K=%d\n", N, K);
            return -1;
        }
        if (net.layers().size() != 2 || !net.layers()[1]->support_vulkan)
        {
            fprintf(stderr, "Vulkan Gemm unavailable\n");
            return -1;
        }
        const ncnn::Gemm_vulkan* layer = static_cast<const ncnn::Gemm_vulkan*>(net.layers()[1]);
        if ((!fp16 && !layer->use_cooperative_matrix) || !layer->pipeline_gemm || !layer->pipeline_gemm->pipeline()
                || (layer->B_data_gpu.elemsize == 8u) != (i == 1 && !fp16))
        {
            fprintf(stderr, "unexpected compression selection N=%d K=%d fixed_m=%d fp16=%d wide=%d\n", N, K, fixed_m, fp16, wide);
            return -1;
        }
        if (i == 1 && !fp16 && !wide && N == 128 && K == 128 && layer->B_data_gpu.total() * layer->B_data_gpu.elemsize >= (size_t)N * K * 2)
        {
            fprintf(stderr, "compressed B did not shrink\n");
            return -1;
        }
    }

    // Reuse one loaded layer across tile sizes, incomplete tiles and prefill.
    const int sizes[] = {1, 2, 3, 4, 8, 15, 16, 17, 20, 28, 31, 32, 33, 36, 63, 64, 65, 68, 127, 128, 129, 132, 512, 1};
    for (size_t j = 0; j < sizeof(sizes) / sizeof(sizes[0]); j++)
    {
        const int M = fixed_m ? fixed_m : sizes[j];
        const int w = constantA ? N : transA ? M : K;
        const int h = constantA ? 1 : transA ? K : M;
        ncnn::Mat a(w, h);
        for (int t = 0; t < w * h; t++)
            a[t] = (int((t * 17 + j) % 43) - 21) / 32.f;
        if (dims == 3)
            a = a.reshape(w, 1, h);
        ncnn::Mat out[2];
        for (int i = 0; i < 2; i++)
        {
            ncnn::Extractor ex = nets[i].create_extractor();
            if (ex.input("in", a) != 0 || ex.extract("out", out[i]) != 0 || out[i].empty()
                    || out[i].w != (output_transpose ? M : N) || out[i].h * out[i].c != (output_transpose ? N : M)
                    || out[i].dims != dims || out[i].elemsize != 4u)
            {
                fprintf(stderr, "unexpected output N=%d K=%d M=%d method=%d total=%zu elemsize=%zu\n", N, K, M, i, out[i].total(), out[i].elemsize);
                return -1;
            }
            out[i] = out[i].reshape(M * N);
            if (out[i].empty())
                return -1;
        }
        if (memcmp(out[0].data, out[1].data, (size_t)M * N * 4) != 0)
        {
            fprintf(stderr, "zip gemm mismatch M=%d N=%d K=%d fixed_m=%d fp16=%d wide=%d dims=%d\n", M, N, K, fixed_m, fp16, wide, a.dims);
            return -1;
        }
        if (fixed_m)
            break;
    }

    return 0;
}
#endif

int main()
{
#if NCNN_VULKAN && NCNN_BF16 && NCNN_STDIO && NCNN_STRING
    for (int i = 0; i < ncnn::get_gpu_count(); i++)
    {
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(i);
        if (!info.support_bf16_cooperative_matrix() || !info.support_bf16_storage())
            continue;
        fprintf(stderr, "Testing compressed BF16 Gemm on %s\n", info.device_name());
        if (test_zip_encoding(i, 128, 128, 119, 1024)
                || test_zip_encoding(i, 128, 128, 0, 0)
                || test_zip_encoding(i, 128, 128, 248, 0)
                || test_zip_encoding(i, 1, 8, 119, 0)
                || test_zip_encoding(i, 1025, 1025, 94, 513))
        {
            fprintf(stderr, "unexpected compressed BF16 stream\n");
            return -1;
        }

        if (test_zip_gemm(i, 128, 128, 0)
                || test_zip_gemm(i, 64, 64, 1)
                || test_zip_gemm(i, 37, 16, 1, 0, 0, 4, 1, 1, 3)
                || test_zip_gemm(i, 69, 48, 1, 0, 1, 3)
                || test_zip_gemm(i, 47, 63, 1)
                || test_zip_gemm(i, 35, 80, 1, 1, 0, 1)
                || test_zip_gemm(i, 67, 73, 0, 0, 1, -1, 0, 0, 3)
                || test_zip_gemm(i, 80, 96, 0, 1, 0)
                // Wide exponents exercise multiple tables. FP16 storage must leave ZIP disabled.
                || test_zip_gemm(i, 128, 128, 17, 0, 1, -1, 0, 0, 2, 0, true)
                || test_zip_gemm(i, 128, 128, 1, 0, 1, -1, 0, 0, 2, 0, false, true)
                || test_zip_gemm(i, 35, 49, 19, 1, 0, -1, 0, 0, 2, 1)
                || test_zip_gemm(i, 23, 13, 1)
                || test_zip_gemm(i, 65, 31, 17, 0, 1, -1, 0, 0, 3)
                || test_zip_gemm(i, 67, 33, 19, 0, 0, -1, 0, 0, 2, 1)
                || test_zip_gemm(i, 69, 35, 23, 1, 0)
                || test_zip_gemm(i, 71, 65, 21, 0, 1)
                || test_zip_gemm(i, 73, 66, 25, 0, 1)
                || test_zip_gemm(i, 75, 67, 27, 0, 1)
                || test_zip_gemm(i, 27, 29, 15, 1, 0, 3, 1, 1, 3)
                || test_zip_gemm(i, 32, 17, 32, 1, 1, 1)
                || test_zip_gemm(i, 32, 19, 32, 0, 0, 4)
                || test_zip_gemm(i, 48, 73, 48, 0, 1, 2)
                || test_zip_gemm(i, 48, 73, 48, 1, 0, 4))
            return -1;

        // Broadcast vectors shorter than a tile, and tails after full workgroups.
        if (test_zip_gemm(i, 19, 17, 5, 0, 1, 1)
                || test_zip_gemm(i, 7, 31, 20, 1, 0, 4)
                || test_zip_gemm(i, 75, 65, 65, 0, 1, 1)
                || test_zip_gemm(i, 67, 68, 83, 1, 0, 2, 1, 1, 3)
                || test_zip_gemm(i, 81, 33, 68, 0, 1, 4)
                || test_zip_gemm(i, 67, 77, 0, 0, 1, 4))
            return -1;

        // Short K, the first complete unroll, pipelining and odd tile counts.
        const int ks[] = {1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 65, 79, 81, 127, 129, 259, 1025};
        for (int j = 0; j < (int)(sizeof(ks) / sizeof(ks[0])); j++)
        {
            if (test_zip_gemm(i, j == 0 ? 1 : 17 + j, ks[j], 3 + j, j % 2, j / 2 % 2))
                return -1;
        }
        for (int bias = 0; bias <= 4; bias++)
        {
            if (test_zip_gemm(i, 36, 77, 20, bias % 2, bias / 2 % 2, bias, bias % 2, bias % 2 ? 4 : 1))
                return -1;
        }
    }
#endif
    return 0;
}
