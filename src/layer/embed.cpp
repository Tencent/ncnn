// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "embed.h"

#include <algorithm>
#include <limits.h>
#include <string.h>

namespace ncnn {

Embed::Embed()
{
    one_blob_only = true;
    support_inplace = false;
}

int Embed::load_param(const ParamDict& pd)
{
    num_output = pd.get(0, 0);
    input_dim = pd.get(1, 0);
    bias_term = pd.get(2, 0);
    weight_data_size = pd.get(3, 0);
    quantize_term = pd.get(18, 0);

    if (quantize_term >= 400)
    {
#if NCNN_WEIGHT_QUANT
        if (quantize_term != 900 && quantize_term != 903 && quantize_term != 904 && quantize_term != 905)
        {
            NCNN_LOGE("Embed unsupported quantize_term %d", quantize_term);
            return -1;
        }

        const int block_size = quantize_term == 905 ? 16 : 32;
        if (num_output <= 0 || num_output % block_size != 0 || input_dim <= 0 || num_output > INT_MAX / input_dim || weight_data_size != num_output * input_dim)
        {
            NCNN_LOGE("Embed invalid quantized weight shape");
            return -1;
        }
#else
        NCNN_LOGE("please build ncnn with NCNN_WEIGHT_QUANT enabled for weight quantized inference");
        return -1;
#endif // NCNN_WEIGHT_QUANT
    }

    return 0;
}

int Embed::load_model(const ModelBin& mb)
{
#if NCNN_WEIGHT_QUANT
    if (quantize_term >= 900)
    {
        const int row_bytes = quantize_term == 900 ? num_output : quantize_term == 905 ? num_output / 4 * 3 : num_output / 2;
        weight_data = mb.load(row_bytes, input_dim, 3);
    }
    else
#endif // NCNN_WEIGHT_QUANT
    {
        weight_data = mb.load(weight_data_size, 0);
    }
    if (weight_data.empty())
        return -100;

    if (bias_term)
    {
        bias_data = mb.load(num_output, 1);
        if (bias_data.empty())
            return -100;
    }

#if NCNN_WEIGHT_QUANT
    if (quantize_term >= 900)
    {
        if (quantize_term == 904 || quantize_term == 905)
        {
            const int blocks = (num_output - 1) / 256 + 1;
            weight_data_descales = mb.load(quantize_term == 904 ? blocks * 2 : blocks, input_dim, 1);
            weight_data_rel_scales = mb.load(num_output / 16, input_dim, 3);
            if (weight_data_descales.empty() || weight_data_rel_scales.empty())
                return -100;
        }
        else
        {
            weight_data_descales = mb.load(num_output / 32 * 2, input_dim, 3);
            if (weight_data_descales.empty())
                return -100;
        }

        return 0;
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    if (quantize_term)
    {
        weight_data_int8_scale = mb.load(1, 1)[0];
    }
#endif // NCNN_INT8

    return 0;
}

static void embed(const Mat& bottom_blob, const Mat& weight_data, const Mat& bias_data, Mat& top_blob, int input_dim, const Option& opt)
{
    const int num_output = top_blob.w;
    const int words = top_blob.h;

    const float* bias_ptr = bias_data;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < words; q++)
    {
        float* outptr = top_blob.row(q);

        int word_index = ((const int*)bottom_blob)[q];

        if (word_index < 0)
            word_index = 0;
        if (word_index >= input_dim)
            word_index = input_dim - 1;

        const float* em = (const float*)weight_data + num_output * word_index;

        if (bias_ptr)
        {
            for (int p = 0; p < num_output; p++)
            {
                outptr[p] = em[p] + bias_ptr[p];
            }
        }
        else
        {
            memcpy(outptr, em, num_output * sizeof(float));
        }
    }
}

#if NCNN_INT8
static void embed_int8(const Mat& bottom_blob, const Mat& weight_data, float weight_data_int8_scale, const Mat& bias_data, Mat& top_blob, int input_dim, const Option& opt)
{
    const int num_output = top_blob.w;
    const int words = top_blob.h;

    const float* bias_ptr = bias_data;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < words; q++)
    {
        float* outptr = top_blob.row(q);

        int word_index = ((const int*)bottom_blob)[q];

        if (word_index < 0)
            word_index = 0;
        if (word_index >= input_dim)
            word_index = input_dim - 1;

        const float descale_em = 1.f / weight_data_int8_scale;

        const signed char* em = (const signed char*)weight_data + num_output * word_index;

        if (bias_ptr)
        {
            for (int p = 0; p < num_output; p++)
            {
                outptr[p] = em[p] * descale_em + bias_ptr[p];
            }
        }
        else
        {
            for (int p = 0; p < num_output; p++)
            {
                outptr[p] = em[p] * descale_em;
            }
        }
    }
}
#endif // NCNN_INT8

#if NCNN_WEIGHT_QUANT
static void embed_ggml(int quantize_term, const Mat& bottom_blob, const Mat& weight_data, const Mat& descales, const Mat& rel_scales, const Mat& bias_data, Mat& top_blob, int input_dim, const Option& opt)
{
    const int num_output = top_blob.w;
    const int words = top_blob.h;

    const float* bias_ptr = bias_data;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < words; q++)
    {
        float* outptr = top_blob.row(q);

        int word_index = ((const int*)bottom_blob)[q];

        if (word_index < 0)
            word_index = 0;
        if (word_index >= input_dim)
            word_index = input_dim - 1;

        const unsigned char* ptr = weight_data.row<const unsigned char>(word_index);

        if (quantize_term == 900)
        {
            const signed char* em = (const signed char*)ptr;
            const unsigned char* sptr = descales.row<const unsigned char>(word_index);
            for (int p = 0; p < num_output; p += 32)
            {
                const float d = float16_to_float32(sptr[0] | (sptr[1] << 8));
                for (int i = 0; i < 32; i++)
                    outptr[i] = em[i] * d;

                em += 32;
                sptr += 2;
                outptr += 32;
            }
        }
        else if (quantize_term == 903)
        {
            const unsigned char* sptr = descales.row<const unsigned char>(word_index);
            for (int p = 0; p < num_output; p += 32)
            {
                const float d = float16_to_float32(sptr[0] | (sptr[1] << 8));
                for (int i = 0; i < 32; i += 2)
                {
                    const int v = *ptr++;
                    outptr[i] = (((v & 15) ^ 8) - 8) * d;
                    outptr[i + 1] = (((v >> 4) ^ 8) - 8) * d;
                }

                sptr += 2;
                outptr += 32;
            }
        }
        else if (quantize_term == 904)
        {
            const float* dptr = descales.row(word_index);
            const unsigned char* sptr = rel_scales.row<const unsigned char>(word_index);
            for (int p = 0; p < num_output; p += 32)
            {
                const float d = dptr[p / 256 * 2] * sptr[0];
                const float m = dptr[p / 256 * 2 + 1] * sptr[1];
                sptr += 2;

                for (int i = 0; i < 32; i += 2)
                {
                    const int v = *ptr++;
                    outptr[i] = (v & 15) * d - m;
                    outptr[i + 1] = (v >> 4) * d - m;
                }
                outptr += 32;
            }
        }
        else
        {
            const float* dptr = descales.row(word_index);
            const signed char* sptr = rel_scales.row<const signed char>(word_index);
            for (int p = 0; p < num_output; p += 16)
            {
                const float d = dptr[p / 256] * *sptr++;
                for (int i = 0; i < 16; i += 4)
                {
                    const int v = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16);
                    for (int j = 0; j < 4; j++)
                    {
                        const int q = (v >> (j * 6)) & 63;
                        outptr[i + j] = ((q ^ 32) - 32) * d;
                    }
                    ptr += 3;
                }
                outptr += 16;
            }
        }

        if (bias_ptr)
        {
            outptr = top_blob.row(q);
            for (int p = 0; p < num_output; p++)
                outptr[p] += bias_ptr[p];
        }
    }
}
#endif // NCNN_WEIGHT_QUANT

int Embed::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    const int words = bottom_blob.w;

    top_blob.create(num_output, words, 4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

#if NCNN_WEIGHT_QUANT
    if (quantize_term >= 900)
    {
        embed_ggml(quantize_term, bottom_blob, weight_data, weight_data_descales, weight_data_rel_scales, bias_data, top_blob, input_dim, opt);
        return 0;
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    if (quantize_term)
    {
        embed_int8(bottom_blob, weight_data, weight_data_int8_scale, bias_data, top_blob, input_dim, opt);
    }
    else
#endif // NCNN_INT8
    {
        embed(bottom_blob, weight_data, bias_data, top_blob, input_dim, opt);
    }

    return 0;
}

} // namespace ncnn
