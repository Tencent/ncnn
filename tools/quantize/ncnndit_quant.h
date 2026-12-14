// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNNDIT_QUANT_H
#define NCNNDIT_QUANT_H

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <fstream>
#include <locale>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "cpu.h"
#include "layer/gemm.h"
#include "ncnnllm_quant.h"

struct DiTQuantizeParams
{
    DiTQuantizeParams()
        : bits(8), block_size(0), rotation(0), act(-1), method(LLM_QUANT_METHOD_MINMAX)
    {
    }

    int bits;
    int block_size;
    int rotation;
    int act; // -1=default 0=float 1=int8
    int method;
};

struct DiTQuantizeOptions
{
    DiTQuantizeParams params;
    std::set<std::string> include;
    std::set<std::string> exclude;
};

static inline bool read_dit_layer_list(const char* path, std::set<std::string>& layers)
{
    if (!path)
        return true;

    std::ifstream file(path);
    file.imbue(std::locale::classic());
    if (!file)
    {
        fprintf(stderr, "cannot open layer list %s\n", path);
        return false;
    }

    std::string line;
    while (std::getline(file, line))
    {
        strip_quantize_comment(line);
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string name;
        while (row >> name)
        {
            if (!layers.insert(name).second)
            {
                fprintf(stderr, "duplicate layer %s in %s\n", name.c_str(), path);
                return false;
            }
        }
    }

    if (layers.empty() || !file.eof())
    {
        fprintf(stderr, "invalid layer list %s\n", path);
        return false;
    }

    return true;
}

static inline bool parse_dit_int(const char* s, int& value)
{
    if (s[0] < '0' || s[0] > '9')
        return false;

    char* end;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno || *end || v < 0 || v > INT_MAX)
        return false;

    value = (int)v;
    return true;
}

static inline bool is_dit_rotation_group(int group)
{
    if (group < 4)
        return false;

    while (group % 4 == 0)
        group /= 4;

    return group == 1;
}

static inline bool is_dit_quantize_params(const DiTQuantizeParams& params, bool allow_auto = false)
{
    if (params.method != LLM_QUANT_METHOD_MINMAX && params.method != LLM_QUANT_METHOD_MSECLIP)
        return false;

    if (params.bits == 8)
        return params.block_size == 0 && (params.rotation == 0 || (allow_auto && params.rotation == -1) || is_dit_rotation_group(params.rotation));

    return (params.bits == 4 || params.bits == 6) && params.rotation == 0 && params.act != 1
           && llm_weight_block_quantize_term(params.bits, params.block_size) != 0;
}

static inline void print_dit_quantize_options()
{
    fprintf(stderr, "  bits=4/6/8\n");
    fprintf(stderr, "  block=32/64/128 (INT4 and INT6)\n");
    fprintf(stderr, "  method=minmax/mseclip\n");
    fprintf(stderr, "  convrot=auto/0/group (INT8)\n");
    fprintf(stderr, "  act=float/int8\n");
    fprintf(stderr, "  include=file\n");
    fprintf(stderr, "  exclude=file\n");
}

static inline bool parse_dit_quantize_options(int argc, char** argv, int start, DiTQuantizeOptions& options)
{
    const char* include_path = 0;
    const char* exclude_path = 0;
    bool block_size_set = false;
    DiTQuantizeParams& params = options.params;

    for (int i = start; i < argc; i++)
    {
        char* eqs = strchr(argv[i], '=');
        if (!eqs)
        {
            fprintf(stderr, "unsupported argument %s\n", argv[i]);
            return false;
        }

        *eqs = 0;
        const char* key = argv[i];
        const char* value = eqs + 1;
        bool valid = true;
        if (strcmp(key, "include") == 0)
            include_path = value;
        else if (strcmp(key, "exclude") == 0)
            exclude_path = value;
        else if (strcmp(key, "method") == 0)
            params.method = llm_quant_method_from_string(value);
        else if (strcmp(key, "bits") == 0)
            valid = parse_dit_int(value, params.bits);
        else if (strcmp(key, "block") == 0)
        {
            valid = parse_dit_int(value, params.block_size);
            block_size_set = true;
        }
        else if (strcmp(key, "convrot") == 0)
        {
            if (strcmp(value, "auto") == 0)
                params.rotation = -1;
            else
                valid = parse_dit_int(value, params.rotation);
        }
        else if (strcmp(key, "act") == 0)
        {
            if (strcmp(value, "float") == 0)
                params.act = 0;
            else if (strcmp(value, "int8") == 0)
                params.act = 1;
            else
                valid = false;
        }
        else
            valid = false;

        if (!valid)
        {
            fprintf(stderr, "unsupported argument %s=%s\n", key, value);
            return false;
        }
    }

    if (params.bits != 8 && !block_size_set)
        params.block_size = 64;
    if (!is_dit_quantize_params(params, true))
    {
        fprintf(stderr, "invalid DiT quantization options (bits, block, convrot, act or method)\n");
        return false;
    }

    return read_dit_layer_list(include_path, options.include) && read_dit_layer_list(exclude_path, options.exclude);
}

static inline bool is_supported_dit_gemm(const ncnn::Gemm* op, int rotation, int act)
{
    const int N = op->constantN;
    const int K = op->constantK;
    return !op->quantize_term && !op->constantA && op->constantB && op->B_data.elemsize == 4u
           && (op->output_elemtype == 0 || op->output_elemtype == 1)
           && N > 0 && K > 0 && N <= INT_MAX / K
           && (rotation == 0 || (rotation > 0 && K % rotation == 0))
           && (act != 1 || K <= INT_MAX / (128 * 128));
}

// 1 = quantize, 0 = keep, -1 = invalid selection
static inline int select_dit_gemm(const ncnn::Gemm* op, const DiTQuantizeOptions& options, std::set<std::string>& unused_include, std::set<std::string>& unused_exclude, DiTQuantizeParams& params)
{
    const bool included = unused_include.erase(op->name) != 0;
    if (unused_exclude.erase(op->name) || (!options.include.empty() && !included))
        return 0;

    params = options.params;
    if (params.rotation == -1)
    {
        for (int group = 256; group >= 4; group /= 4)
        {
            if (op->constantK % group == 0)
            {
                params.rotation = group;
                break;
            }
        }
    }

    if (params.act == -1)
        params.act = params.rotation > 0 ? 1 : 0;

    if (is_supported_dit_gemm(op, params.rotation, params.act))
        return 1;

    if (included || (options.params.rotation > 0 && is_supported_dit_gemm(op, 0, 0)))
    {
        fprintf(stderr, "unsupported weight shape or Gemm configuration for %s (convrot=%d, K=%d)\n", op->name.c_str(), params.rotation, op->constantK);
        return -1;
    }

    return 0;
}

static inline int select_dit_gemms(const std::vector<ncnn::Layer*>& layers, const DiTQuantizeOptions& options, std::vector<DiTQuantizeParams>& params)
{
    std::set<std::string> unused_include = options.include;
    std::set<std::string> unused_exclude = options.exclude;
    int quantized_count = 0;
    params.resize(layers.size());

    for (size_t i = 0; i < layers.size(); i++)
    {
        if (layers[i]->type != "Gemm")
            continue;

        const int selected = select_dit_gemm((const ncnn::Gemm*)layers[i], options, unused_include, unused_exclude, params[i]);
        if (selected < 0)
            return -1;
        if (selected)
            quantized_count++;
        else
            params[i].bits = 0; // keep
    }

    if (!unused_include.empty() || !unused_exclude.empty())
    {
        const std::string& name = !unused_include.empty() ? *unused_include.begin() : *unused_exclude.begin();
        fprintf(stderr, "Gemm layer %s was not found\n", name.c_str());
        return -1;
    }

    if (quantized_count == 0)
    {
        fprintf(stderr, "no Gemm layer selected for quantization\n");
        return -1;
    }

    return quantized_count;
}

static inline void convrot_row(float* ptr, int K, int group)
{
    // use the same normalized regular 4x4 Hadamard transform as Gemm
    for (int stride = 1; stride < group; stride *= 4)
    {
        for (int k = 0; k < K; k += stride * 4)
        {
            for (int kk = 0; kk < stride; kk++)
            {
                float* v = ptr + k + kk;
                const float a = v[0];
                const float b = v[stride];
                const float c = v[stride * 2];
                const float d = v[stride * 3];
                const float sum = (a + b + c + d) * 0.5f;
                v[0] = sum - d;
                v[stride] = sum - c;
                v[stride * 2] = sum - b;
                v[stride * 3] = sum - a;
            }
        }
    }
}

static inline int quantize_dit_weight(const ncnn::Gemm* op, const DiTQuantizeParams& params, ncnn::Mat& scales, ncnn::Mat* weight_data_quantized, int num_threads)
{
    const int N = op->constantN;
    const int K = op->constantK;
    const int block_count = params.bits == 8 ? 1 : (K - 1) / params.block_size + 1;
    const bool compute_scales = scales.empty();
    if (compute_scales)
    {
        if (params.bits == 8)
            scales.create(N);
        else
            scales.create(block_count, N);
        if (scales.empty())
            return -100;
    }
    if (weight_data_quantized)
    {
        const int packed_k_bytes = llm_weight_quantize_packed_k_bytes(K, params.bits);
        weight_data_quantized->create(packed_k_bytes, N, (size_t)1u);
        if (weight_data_quantized->empty())
            return -100;
    }

    num_threads = std::min(num_threads, N);
    const bool need_rows = !op->transB || params.rotation;
    ncnn::Mat rows;
    if (need_rows)
    {
        rows.create(K, 1, num_threads);
        if (rows.empty())
            return -100;
    }

    const float* B = op->B_data;
    #pragma omp parallel for num_threads(num_threads)
    for (int n = 0; n < N; n++)
    {
        const float* ptr = B + (size_t)n * K;
        if (need_rows)
        {
            float* row = rows.channel(ncnn::get_omp_thread_num());
            if (op->transB)
                memcpy(row, ptr, K * sizeof(float));
            else
                for (int k = 0; k < K; k++)
                    row[k] = B[(size_t)k * N + n];

            if (params.rotation)
                convrot_row(row, K, params.rotation);
            ptr = row;
        }

        if (params.bits == 8)
        {
            float* descales = scales;
            if (compute_scales)
            {
                float absmax = 0.f;
                for (int k = 0; k < K; k++)
                    absmax = std::max(absmax, fabsf(ptr[k]));

                if (absmax != 0.f && params.method == LLM_QUANT_METHOD_MSECLIP)
                    descales[n] = 1.f / choose_weight_scale(ptr, K, 8, params.method, absmax);
                else
                    descales[n] = absmax / 127.f;
            }

            if (!weight_data_quantized)
                continue;

            signed char* outptr = weight_data_quantized->row<signed char>(n);
            const float scale = descales[n] == 0.f ? 0.f : 1.f / descales[n];
            for (int k = 0; k < K; k++)
            {
                outptr[k] = (signed char)float2int_weight(ptr[k] * scale, 8);
            }
        }
        else
        {
            float* scale_ptr = scales.row(n);
            if (compute_scales)
                make_weight_scales_row(ptr, K, block_count, params.block_size, params.bits, params.method, scale_ptr);

            if (weight_data_quantized)
            {
                unsigned char* qptr = weight_data_quantized->row<unsigned char>(n);
                pack_weight_data_row(ptr, K, block_count, params.block_size, params.bits, scale_ptr, qptr);
            }
        }
    }

    return 0;
}

#endif // NCNNDIT_QUANT_H
