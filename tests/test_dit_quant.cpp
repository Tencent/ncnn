// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "../tools/quantize/ncnndit_quant.h"

static bool same_data(const ncnn::Mat& a, const ncnn::Mat& b)
{
    return !a.empty() && !b.empty() && a.w == b.w && a.h == b.h && a.elemsize == b.elemsize
           && memcmp(a.data, b.data, (size_t)a.w * a.h * a.elemsize) == 0;
}

static int test_dit_quantize_square(int bits, int rotation = 0)
{
    const int size = 4;
    ncnn::Mat weights[2] = {ncnn::Mat(size, size), ncnn::Mat(size, size)};
    for (int n = 0; n < size; n++)
    {
        for (int k = 0; k < size; k++)
        {
            const float v = (float)(9 * n - 2 * k + 1);
            weights[0].row(k)[n] = v;
            weights[1].row(n)[k] = v;
        }
    }

    DiTQuantizeParams params;
    params.bits = bits;
    params.block_size = bits == 8 ? 0 : 32;
    params.rotation = rotation;

    ncnn::Mat scales[2];
    ncnn::Mat codes[2];
    for (int transB = 0; transB < 2; transB++)
    {
        ncnn::Layer* layer = ncnn::create_layer_naive("Gemm");
        ncnn::Gemm* gemm = static_cast<ncnn::Gemm*>(layer);
        gemm->transB = transB;
        gemm->constantK = size;
        gemm->constantN = size;
        gemm->B_data = weights[transB].clone();

        ncnn::Mat table_scales;
        ncnn::Mat table_codes;
        const bool ok = quantize_dit_weight(gemm, params, table_scales, 0, 2) == 0
                        && quantize_dit_weight(gemm, params, table_scales, &table_codes, 2) == 0
                        && quantize_dit_weight(gemm, params, scales[transB], &codes[transB], 2) == 0
                        && same_data(gemm->B_data, weights[transB])
                        && same_data(table_scales, scales[transB]) && same_data(table_codes, codes[transB]);
        delete layer;

        if (!ok)
        {
            fprintf(stderr, "test_dit_quantize_square failed bits=%d transB=%d\n", bits, transB);
            return -1;
        }
    }

    if (!same_data(scales[0], scales[1]) || !same_data(codes[0], codes[1]))
    {
        fprintf(stderr, "test_dit_quantize_square layout mismatch bits=%d\n", bits);
        return -1;
    }

    if (bits == 8)
    {
        for (int n = 0; n < size; n++)
        {
            const float* src = weights[1].row(n);
            const signed char* q = codes[0].row<const signed char>(n);
            const float scale = scales[0][n];
            const float half_sum = (src[0] + src[1] + src[2] + src[3]) * 0.5f;
            for (int k = 0; k < size; k++)
            {
                const float expected = rotation ? half_sum - src[size - 1 - k] : src[k];
                if (fabsf(q[k] * scale - expected) > scale * 0.501f)
                    return -1;
            }
        }
    }

    return 0;
}

int main()
{
    return test_dit_quantize_square(4) || test_dit_quantize_square(6) || test_dit_quantize_square(8) || test_dit_quantize_square(8, 4);
}
