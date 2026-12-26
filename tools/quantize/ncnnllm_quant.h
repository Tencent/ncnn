// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNNLLM_QUANT_H
#define NCNNLLM_QUANT_H

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <string>

#include "layer_type.h"
#include "layer/gemm.h"
#include "layer/multiheadattention.h"

enum
{
    LLM_QUANT_METHOD_MINMAX = 0,
    LLM_QUANT_METHOD_MSECLIP = 1,
    LLM_QUANT_METHOD_AWQ = 2,
    LLM_QUANT_METHOD_GPTQ = 3
};

static inline const char* llm_quant_method_to_string(int method)
{
    if (method == LLM_QUANT_METHOD_MINMAX)
        return "minmax";
    if (method == LLM_QUANT_METHOD_MSECLIP)
        return "mseclip";
    if (method == LLM_QUANT_METHOD_AWQ)
        return "awq";
    if (method == LLM_QUANT_METHOD_GPTQ)
        return "gptq";

    return "";
}

static inline int llm_quant_method_from_string(const char* method)
{
    if (strcmp(method, "minmax") == 0)
        return LLM_QUANT_METHOD_MINMAX;
    if (strcmp(method, "mseclip") == 0)
        return LLM_QUANT_METHOD_MSECLIP;
    if (strcmp(method, "awq") == 0)
        return LLM_QUANT_METHOD_AWQ;
    if (strcmp(method, "gptq") == 0)
        return LLM_QUANT_METHOD_GPTQ;

    return -1;
}

static inline int llm_weight_block_quantize_term(int weight_bits, int block_size, bool has_input_scale = false, bool use_w4a8 = false)
{
    const int block = block_size == 32 ? 0 : block_size == 64 ? 1 : block_size == 128 ? 2 : -1;
    if ((weight_bits != 4 && weight_bits != 6 && weight_bits != 8) || block < 0)
        return 0;

    const int format = (weight_bits == 4 && use_w4a8 ? 2 : 0) + (has_input_scale ? 1 : 0);
    return weight_bits * 100 + format * 10 + block;
}

static inline int llm_weight_quantize_packed_k_bytes(int constantK, int weight_bits)
{
    if (constantK <= 0 || weight_bits <= 0)
        return -1;

    const uint64_t packed_k_bytes = ((uint64_t)constantK * weight_bits + 7) / 8;
    if (packed_k_bytes > (uint64_t)INT_MAX)
        return -1;

    return (int)packed_k_bytes;
}

static inline int float2int_weight(float v, int weight_bits)
{
    const int qmax = (1 << (weight_bits - 1)) - 1;
    return static_cast<int>(roundf(std::max(-(float)qmax, std::min((float)qmax, v))));
}

static inline const char* gemm_name(const ncnn::Gemm* gemm)
{
#if NCNN_STRING
    return gemm->name.c_str();
#else
    (void)gemm;
    return "";
#endif
}

static inline void print_skip_gemm(const ncnn::Gemm* gemm)
{
    fprintf(stderr, "skip_gemm %s\n", gemm_name(gemm));
}

static inline const char* multiheadattention_name(const ncnn::MultiHeadAttention* mha)
{
#if NCNN_STRING
    return mha->name.c_str();
#else
    (void)mha;
    return "";
#endif
}

static inline void print_skip_multiheadattention(const ncnn::MultiHeadAttention* mha)
{
    fprintf(stderr, "skip_multiheadattention %s\n", multiheadattention_name(mha));
}

static inline bool is_supported_llm_gemm(const ncnn::Gemm* gemm)
{
    if (gemm->alpha != 1.f || gemm->beta != 1.f)
        return false;

    if (gemm->transA != 0 || gemm->transB != 1)
        return false;

    if (gemm->constantA != 0 || gemm->constantB != 1)
        return false;

    if (gemm->constantC != 0 && gemm->constantC != 1)
        return false;

    if (gemm->constantC == 1 && (gemm->constant_broadcast_type_C < -1 || gemm->constant_broadcast_type_C > 4))
        return false;

    if (gemm->output_N1M != 0 || gemm->output_elempack != 0 || (gemm->output_elemtype != 0 && gemm->output_elemtype != 1) || gemm->output_transpose != 0)
        return false;

    if (gemm->quantize_term != 0)
        return false;

    if (gemm->constant_TILE_M != 0 || gemm->constant_TILE_N != 0 || gemm->constant_TILE_K != 0)
        return false;

    const int constantN = gemm->constantN;
    const int constantK = gemm->constantK;

    if (constantN <= 0 || constantK <= 0 || gemm->B_data.w != constantK || gemm->B_data.h != constantN || gemm->B_data.elemsize != 4u)
        return false;

    return true;
}

static inline bool is_supported_llm_multiheadattention(const ncnn::MultiHeadAttention* mha)
{
    if (mha->quantize_term != 0)
        return false;

    if (mha->embed_dim <= 0 || mha->num_heads <= 0 || mha->embed_dim % mha->num_heads != 0 || mha->weight_data_size <= 0 || mha->weight_data_size % mha->embed_dim != 0 || mha->kdim <= 0 || mha->vdim <= 0)
        return false;

    const int qdim = mha->weight_data_size / mha->embed_dim;
    if (mha->q_weight_data.elemsize != 4u || mha->q_weight_data.w != mha->embed_dim * qdim)
        return false;

    if (mha->k_weight_data.elemsize != 4u || mha->k_weight_data.w != mha->embed_dim * mha->kdim)
        return false;

    if (mha->v_weight_data.elemsize != 4u || mha->v_weight_data.w != mha->embed_dim * mha->vdim)
        return false;

    if (mha->out_weight_data.elemsize != 4u || mha->out_weight_data.w != qdim * mha->embed_dim)
        return false;

    if (mha->q_bias_data.elemsize != 4u || mha->q_bias_data.w != mha->embed_dim || mha->k_bias_data.elemsize != 4u || mha->k_bias_data.w != mha->embed_dim || mha->v_bias_data.elemsize != 4u || mha->v_bias_data.w != mha->embed_dim || mha->out_bias_data.elemsize != 4u || mha->out_bias_data.w != qdim)
        return false;

    return true;
}

static inline float choose_weight_scale(const float* ptr, int size, int weight_bits, int method, float absmax = 0.f)
{
    if (absmax == 0.f)
    {
        for (int i = 0; i < size; i++)
            absmax = std::max(absmax, (float)fabs(ptr[i]));

        if (absmax == 0.f)
            return 1.f;
    }

    const int qmax = (1 << (weight_bits - 1)) - 1;
    float best_scale = (float)qmax / absmax;
    if (method != LLM_QUANT_METHOD_MSECLIP)
        return best_scale;

    float best_error = 0.f;
    for (int i = 0; i < size; i++)
    {
        const int q = float2int_weight(ptr[i] * best_scale, weight_bits);
        const float deq = q / best_scale;
        const float diff = ptr[i] - deq;
        best_error += diff * diff;
    }

    const int search_steps = 20;
    for (int s = 1; s <= search_steps; s++)
    {
        const float shrink = 1.f - 0.5f * s / search_steps;
        const float scale = (float)qmax / (absmax * shrink);

        float error = 0.f;
        for (int i = 0; i < size; i++)
        {
            const int q = float2int_weight(ptr[i] * scale, weight_bits);
            const float deq = q / scale;
            const float diff = ptr[i] - deq;
            error += diff * diff;
        }

        if (error < best_error)
        {
            best_error = error;
            best_scale = scale;
        }
    }

    return best_scale;
}

static inline int float2int_q4_0(float v)
{
    return std::max(0, std::min(15, (int)(v + 8.5f))) - 8;
}

static inline unsigned short float32_to_float16_scale(float d)
{
    // keep subnormal multipliers
    if (fabsf(d) < 1.f / 16384)
        return (d < 0.f ? 0x8000 : 0) | (unsigned short)nearbyintf(fabsf(d) * 16777216.f);

    return ncnn::float32_to_float16(d);
}

static inline float choose_q4_0_descale(const float* ptr, float vmax)
{
    // try both signs as q4_0 has one more negative level
    float best_d = vmax / -8.f;
    float best_error = -1.f;
    for (int i = 0; i < 2; i++)
    {
        const float d0 = vmax / (i == 0 ? -8.f : 7.f);
        const int search_steps = 20;
        for (int s = 0; s <= search_steps; s++)
        {
            const float d = d0 * (1.f - 0.5f * s / search_steps);
            const unsigned short h = float32_to_float16_scale(d);
            if ((h & 0x7fff) == 0x7c00)
                continue;

            const float descale = ncnn::float16_to_float32(h);
            const float scale = 1.f / d;
            float error = 0.f;
            for (int j = 0; j < 32; j++)
            {
                const int q = float2int_q4_0(ptr[j] * scale);
                const float diff = ptr[j] - q * descale;
                error += diff * diff;
            }

            if (best_error < 0.f || error < best_error)
            {
                best_error = error;
                best_d = d;
            }
        }
    }

    return best_d;
}

static inline int quantize_weight_data_q4_0_q8_0(const ncnn::Mat& weight_data, int K, int N, int transB, int weight_bits, int method, ncnn::Mat& weight_data_quantized, ncnn::Mat& weight_data_descales, int num_threads)
{
    weight_data_quantized.create(weight_bits == 4 ? K / 2 : K, N, (size_t)1u);
    if (weight_data_quantized.empty())
        return -100;

    weight_data_descales.create(K / 32 * 2, N, (size_t)1u);
    if (weight_data_descales.empty())
        return -100;

    int overflow = 0;
    const float* ptr = weight_data;
    #pragma omp parallel for num_threads(num_threads)
    for (int n = 0; n < N; n++)
    {
        signed char* qptr = weight_data_quantized.row<signed char>(n);
        unsigned char* dptr = weight_data_descales.row<unsigned char>(n);
        for (int k = 0; k < K; k += 32)
        {
            float tmp[32];
            const float* w = ptr + (size_t)n * K + k;
            if (!transB)
            {
                for (int j = 0; j < 32; j++)
                    tmp[j] = ptr[(size_t)(k + j) * N + n];
                w = tmp;
            }

            float absmax = 0.f;
            float vmax = 0.f;
            for (int j = 0; j < 32; j++)
            {
                if (fabsf(w[j]) > absmax)
                {
                    absmax = fabsf(w[j]);
                    vmax = w[j];
                }
            }

            // map the largest magnitude to -8 in q4_0
            float d = weight_bits == 4 ? vmax / -8.f : absmax / 127.f;
            if (absmax != 0.f && method == LLM_QUANT_METHOD_MSECLIP)
                d = weight_bits == 4 ? choose_q4_0_descale(w, vmax) : 1.f / choose_weight_scale(w, 32, 8, method, absmax);

            const unsigned short h = float32_to_float16_scale(d);
            if ((h & 0x7fff) == 0x7c00)
            {
                #pragma omp atomic
                overflow++;
                break;
            }

            *dptr++ = (unsigned char)h;
            *dptr++ = (unsigned char)(h >> 8);

            const float scale = d == 0.f ? 0.f : 1.f / d;
            if (weight_bits == 4)
            {
                for (int j = 0; j < 32; j += 2)
                {
                    const int q0 = float2int_q4_0(w[j] * scale);
                    const int q1 = float2int_q4_0(w[j + 1] * scale);
                    *qptr++ = (signed char)((q0 & 15) | ((q1 & 15) << 4));
                }
            }
            else
            {
                for (int j = 0; j < 32; j++)
                    *qptr++ = (signed char)float2int_weight(w[j] * scale, 8);
            }
        }
    }

    if (overflow)
    {
        fprintf(stderr, "Q%d_0 multiplier exceeds the fp16 range\n", weight_bits);
        return -1;
    }

    return 0;
}

static inline void make_weight_scales_row(const float* ptr, int K, int block_count, int block_size, int weight_bits, int method, float* scale_ptr)
{
    for (int b = 0; b < block_count; b++)
    {
        const int k0 = b * block_size;
        const int max_kk = std::min(block_size, K - k0);
        scale_ptr[b] = choose_weight_scale(ptr + k0, max_kk, weight_bits, method);
    }
}

static inline int make_weight_scales(const ncnn::Mat& weight_data, int block_size, int weight_bits, int method, ncnn::Mat& weight_data_quantize_scales, int num_threads = 1)
{
    const int constantN = weight_data.h;
    const int constantK = weight_data.w;
    const int block_count = (constantK - 1) / block_size + 1;

    weight_data_quantize_scales.create(block_count, constantN);
    if (weight_data_quantize_scales.empty())
        return -100;

    #pragma omp parallel for num_threads(num_threads)
    for (int n = 0; n < constantN; n++)
    {
        const float* ptr = weight_data.row(n);
        float* scale_ptr = weight_data_quantize_scales.row(n);

        make_weight_scales_row(ptr, constantK, block_count, block_size, weight_bits, method, scale_ptr);
    }

    return 0;
}

static inline void pack_weight_data_row(const float* ptr, int K, int block_count, int block_size, int weight_bits, const float* scale_ptr, unsigned char* qptr)
{
    for (int b = 0; b < block_count; b++)
    {
        const int k0 = b * block_size;
        const int max_kk = std::min(block_size, K - k0);
        const float scale = scale_ptr[b];

        const float* p = ptr + k0;
        int k = 0;
        if (weight_bits == 4)
        {
            for (; k + 1 < max_kk; k += 2)
            {
                const int q0 = float2int_weight(p[k] * scale, 4);
                const int q1 = float2int_weight(p[k + 1] * scale, 4);
                *qptr++ = (unsigned char)((q0 & 15) | ((q1 & 15) << 4));
            }
            if (k < max_kk)
                *qptr++ = (unsigned char)(float2int_weight(p[k] * scale, 4) & 15);
        }
        else if (weight_bits == 6)
        {
            for (; k + 3 < max_kk; k += 4)
            {
                const int q0 = float2int_weight(p[k] * scale, 6) & 63;
                const int q1 = float2int_weight(p[k + 1] * scale, 6) & 63;
                const int q2 = float2int_weight(p[k + 2] * scale, 6) & 63;
                const int q3 = float2int_weight(p[k + 3] * scale, 6) & 63;
                qptr[0] = (unsigned char)(q0 | (q1 << 6));
                qptr[1] = (unsigned char)((q1 >> 2) | (q2 << 4));
                qptr[2] = (unsigned char)((q2 >> 4) | (q3 << 2));
                qptr += 3;
            }
            if (k < max_kk)
            {
                const int q0 = float2int_weight(p[k] * scale, 6) & 63;
                const int q1 = k + 1 < max_kk ? float2int_weight(p[k + 1] * scale, 6) & 63 : 0;
                const int q2 = k + 2 < max_kk ? float2int_weight(p[k + 2] * scale, 6) & 63 : 0;
                *qptr++ = (unsigned char)(q0 | (q1 << 6));
                if (k + 1 < max_kk)
                    *qptr++ = (unsigned char)((q1 >> 2) | (q2 << 4));
                if (k + 2 < max_kk)
                    *qptr++ = (unsigned char)(q2 >> 4);
            }
        }
        else
        {
            for (; k < max_kk; k++)
                *qptr++ = (unsigned char)float2int_weight(p[k] * scale, 8);
        }
    }
}

static inline int pack_weight_data(const ncnn::Mat& weight_data, const ncnn::Mat& weight_data_quantize_scales, int block_size, int weight_bits, ncnn::Mat& weight_data_quantized, int num_threads = 1)
{
    const int constantN = weight_data.h;
    const int constantK = weight_data.w;
    const int block_count = (constantK - 1) / block_size + 1;

    if (weight_data_quantize_scales.w != block_count || weight_data_quantize_scales.h != constantN)
    {
        fprintf(stderr, "weight scale shape mismatch\n");
        return -1;
    }

    const int packed_k_bytes = llm_weight_quantize_packed_k_bytes(constantK, weight_bits);

    weight_data_quantized.create(packed_k_bytes, constantN, (size_t)1u);
    if (weight_data_quantized.empty())
        return -100;

    #pragma omp parallel for num_threads(num_threads)
    for (int n = 0; n < constantN; n++)
    {
        const float* ptr = weight_data.row(n);
        const float* scale_ptr = weight_data_quantize_scales.row(n);
        unsigned char* qptr = weight_data_quantized.row<unsigned char>(n);

        pack_weight_data_row(ptr, constantK, block_count, block_size, weight_bits, scale_ptr, qptr);
    }

    return 0;
}

static inline int quantize_weight_data(const ncnn::Mat& weight_data, int block_size, int weight_bits, int method, ncnn::Mat& weight_data_quantized, ncnn::Mat& weight_data_quantize_scales)
{
    int ret = make_weight_scales(weight_data, block_size, weight_bits, method, weight_data_quantize_scales);
    if (ret != 0)
        return ret;

    return pack_weight_data(weight_data, weight_data_quantize_scales, block_size, weight_bits, weight_data_quantized);
}

static inline int write_llm_table_row(FILE* fp, const char* key, int weight_bits, int block_size, int method, const ncnn::Mat& scales)
{
    if (weight_bits != 4 && weight_bits != 6 && weight_bits != 8)
        return -1;

    fprintf(fp, "%s bits=%d block=%d method=%s ", key, weight_bits, block_size, llm_quant_method_to_string(method));

    const float* ptr = scales;
    const size_t size = (size_t)scales.w * scales.h * scales.d * scales.c;
    for (size_t i = 0; i < size; i++)
    {
        fprintf(fp, "%.9g ", ptr[i]);
    }
    fprintf(fp, "\n");

    return 0;
}

static inline int write_llm_input_scale_row(FILE* fp, const char* key, int method, const ncnn::Mat& scales)
{
    fprintf(fp, "%s method=%s ", key, llm_quant_method_to_string(method));

    const float* ptr = scales;
    const size_t size = (size_t)scales.w * scales.h * scales.d * scales.c;
    for (size_t i = 0; i < size; i++)
    {
        fprintf(fp, "%.9g ", ptr[i]);
    }
    fprintf(fp, "\n");

    return 0;
}

static inline int write_llm_qweight_table_row(FILE* fp, const char* key, int weight_bits, int block_size, int method, const char* qweight, const ncnn::Mat& scales)
{
    if (weight_bits != 4 && weight_bits != 6 && weight_bits != 8)
        return -1;

    fprintf(fp, "%s bits=%d block=%d method=%s qweight=%s ", key, weight_bits, block_size, llm_quant_method_to_string(method), qweight);

    const float* ptr = scales;
    const size_t size = (size_t)scales.w * scales.h * scales.d * scales.c;
    for (size_t i = 0; i < size; i++)
    {
        fprintf(fp, "%.9g ", ptr[i]);
    }
    fprintf(fp, "\n");

    return 0;
}

// Offline quantization only needs the original Gemm weights.
static inline ncnn::Layer* Gemm_layer_creator(void* /*userdata*/)
{
    return ncnn::create_layer_naive(ncnn::LayerType::Gemm);
}

static inline void strip_quantize_comment(std::string& line)
{
    size_t pos = line.find('#');
    while (pos != std::string::npos && pos > 0 && line[pos - 1] != ' ' && line[pos - 1] != '\t')
        pos = line.find('#', pos + 1);

    if (pos != std::string::npos)
        line.resize(pos);
}

static inline bool check_output_paths(const char* outparam, const char* outbin, const char* inparam, const char* inbin, const char* extra = 0, const char* mapping = 0)
{
    const char* inputs[] = {inparam, inbin, extra, mapping};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); i++)
    {
        if (inputs[i] && (strcmp(inputs[i], outparam) == 0 || strcmp(inputs[i], outbin) == 0))
        {
            fprintf(stderr, "output would overwrite input %s\n", inputs[i]);
            return false;
        }
    }

    if (strcmp(outparam, outbin) == 0)
    {
        fprintf(stderr, "output paths must be distinct\n");
        return false;
    }
    return true;
}

#endif // NCNNLLM_QUANT_H
