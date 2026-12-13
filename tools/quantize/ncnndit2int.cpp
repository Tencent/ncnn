// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <cfloat>
#include <locale>
#include <sstream>

#include "../modelwriter.h"
#include "ncnndit_quant.h"

class NetQuantize : public ModelWriter
{
public:
    int quantize_gemm(const DiTQuantizeOptions& options);
    int quantize_gemm_from_table(std::istream& table);
};

static int quantize_dit_gemm(ncnn::Gemm* op, const DiTQuantizeParams& params, ncnn::Mat& scales, int num_threads)
{
    ncnn::Mat weight_data_quantized;
    const int ret = quantize_dit_weight(op, params, scales, &weight_data_quantized, num_threads);
    if (ret != 0)
        return ret;

    op->B_data = weight_data_quantized;
    // INT8 stores multipliers in 901/902, INT4 and INT6 store divisors in the block format
    if (params.bits == 8)
        op->B_data_descales = scales;
    else
        op->B_data_quantize_scales = scales;
    op->transB = 1;
    op->weight_rotation = params.rotation;
    op->quantize_term = params.bits == 8 ? (params.act ? 902 : 901) : llm_weight_block_quantize_term(params.bits, params.block_size);
    fprintf(stderr, "quantize %s %d x %d int%d block=%d convrot=%d act=%s\n", op->name.c_str(), op->constantN, op->constantK, params.bits, params.block_size, params.rotation,
            params.act ? "int8" : "float");
    return 0;
}

int NetQuantize::quantize_gemm(const DiTQuantizeOptions& options)
{
    std::set<std::string> unused_include = options.include;
    std::set<std::string> unused_exclude = options.exclude;
    int quantized_count = 0;

    for (size_t i = 0; i < layers.size(); i++)
    {
        ncnn::Layer* layer = layers[i];
        if (layer->type != "Gemm")
            continue;

        ncnn::Gemm* op = (ncnn::Gemm*)layer;
        DiTQuantizeParams params;
        const int selected = select_dit_gemm(op, options, unused_include, unused_exclude, params);
        if (selected < 0)
            return -1;
        if (!selected)
        {
            fprintf(stderr, "keep %s\n", layer->name.c_str());
            continue;
        }

        ncnn::Mat scales;
        const int ret = quantize_dit_gemm(op, params, scales, opt.num_threads);
        if (ret != 0)
            return ret;

        quantized_count++;
    }

    if (check_dit_selection(unused_include, unused_exclude, quantized_count) != 0)
        return -1;

    fprintf(stderr, "%d Gemm layers quantized\n", quantized_count);
    return 0;
}

static bool parse_dit_int_field(const std::string& field, const char* key, int& value)
{
    const size_t len = strlen(key);
    return field.compare(0, len, key) == 0 && parse_dit_int(field.c_str() + len, value);
}

int NetQuantize::quantize_gemm_from_table(std::istream& table)
{
    std::set<std::string> seen;
    int quantized_count = 0;
    std::string line;

    while (std::getline(table, line))
    {
        strip_dit_comment(line);
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        std::string name;
        if (!(row >> name))
            continue;

        const int index = find_layer_index_by_name(name.c_str());
        if (index < 0 || layers[index]->type != "Gemm" || !seen.insert(name).second)
        {
            fprintf(stderr, "unknown or duplicate Gemm layer %s in DiT quantization table\n", name.c_str());
            return -1;
        }

        std::string bits;
        row >> bits;
        if (bits == "keep" && (row >> std::ws).eof())
            continue;

        std::string block, rotation, field, N, K;
        DiTQuantizeParams params;
        int n, k;

        // older tables omit act
        row >> block >> rotation >> field;
        if (field.compare(0, 4, "act=") == 0)
        {
            if (field == "act=float")
                params.act = 0;
            else if (field == "act=int8")
                params.act = 1;
            else
            {
                fprintf(stderr, "invalid activation type for %s\n", name.c_str());
                return -1;
            }
            row >> field;
        }

        if (!(row >> N >> K)
                || !parse_dit_int_field(bits, "bits=", params.bits)
                || !parse_dit_int_field(block, "block=", params.block_size)
                || !parse_dit_int_field(rotation, "convrot=", params.rotation)
                || field.compare(0, 7, "method=") != 0
                || !parse_dit_int_field(N, "N=", n)
                || !parse_dit_int_field(K, "K=", k))
        {
            fprintf(stderr, "invalid DiT quantization table row for %s\n", name.c_str());
            return -1;
        }
        params.method = llm_quant_method_from_string(field.c_str() + 7);
        if (params.act == -1)
            params.act = params.rotation ? 1 : 0;

        ncnn::Gemm* op = (ncnn::Gemm*)layers[index];
        if (!is_dit_quantize_params(params) || !is_supported_dit_gemm(op, params.rotation, params.act) || op->constantN != n || op->constantK != k)
        {
            fprintf(stderr, "invalid quantization settings or weight shape for %s\n", name.c_str());
            return -1;
        }

        ncnn::Mat scales;
        if (!(row >> std::ws).eof())
        {
            if (params.bits == 8)
                scales.create(n);
            else
                scales.create((k - 1) / params.block_size + 1, n);
            if (scales.empty())
                return -100;

            const int count = scales.w * scales.h;
            for (int j = 0; j < count; j++)
            {
                float s;
                if (!(row >> s) || !(s >= 0.f && s <= FLT_MAX) || (params.bits != 8 && s == 0.f))
                {
                    fprintf(stderr, "invalid scale %d for %s\n", j, name.c_str());
                    return -1;
                }
                if (s == 0.f)
                {
                    // a zero scale is only valid for an all-zero output channel
                    const float* ptr = op->B_data;
                    for (int i = 0; i < k; i++)
                    {
                        if (ptr[op->transB ? j * k + i : i * n + j] != 0.f)
                        {
                            fprintf(stderr, "zero INT8 scale for nonzero weights in %s row %d\n", name.c_str(), j);
                            return -1;
                        }
                    }
                }
                scales[j] = s;
            }
            if (!(row >> std::ws).eof())
            {
                fprintf(stderr, "too many scales for %s\n", name.c_str());
                return -1;
            }
        }

        const int ret = quantize_dit_gemm(op, params, scales, opt.num_threads);
        if (ret != 0)
            return ret;

        quantized_count++;
    }

    if (table.bad() || quantized_count == 0)
    {
        fprintf(stderr, "no usable DiT quantization table\n");
        return -1;
    }

    fprintf(stderr, "%d Gemm layers quantized\n", quantized_count);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        fprintf(stderr, "Usage: %s in.param in.bin out.param out.bin [bits=4|6|8] [block=32|64|128] [method=minmax|mseclip] [convrot=auto|group] [act=float|int8] [include=file] [exclude=file] [storage=fp32|fp16|bf16]\n",
                argv[0]);
        fprintf(stderr, "       %s in.param in.bin out.param out.bin dit.table [storage=fp32|fp16|bf16]\n", argv[0]);
        return -1;
    }

    const char* inparam = argv[1];
    const char* inbin = argv[2];
    const char* outparam = argv[3];
    const char* outbin = argv[4];
    const char* table_path = argc > 5 && strchr(argv[5], '=') == 0 ? argv[5] : 0;
    if (strcmp(inparam, outparam) == 0 || strcmp(inparam, outbin) == 0 || strcmp(inbin, outparam) == 0 || strcmp(inbin, outbin) == 0
            || strcmp(outparam, outbin) == 0 || (table_path && (strcmp(table_path, outparam) == 0 || strcmp(table_path, outbin) == 0)))
    {
        fprintf(stderr, "input and output paths must be distinct\n");
        return -1;
    }

    int storage_type = 0;
    const int start = table_path ? 6 : 5;
    int count = start;
    for (int i = start; i < argc; i++)
    {
        const char* arg = argv[i];
        if (strcmp(arg, "storage=fp32") == 0)
            storage_type = 0;
        else if (strcmp(arg, "storage=fp16") == 0)
            storage_type = 1;
        else if (strcmp(arg, "storage=bf16") == 0)
            storage_type = 2;
        else if (table_path)
        {
            fprintf(stderr, "unsupported argument %s with a DiT quantization table\n", arg);
            return -1;
        }
        else
            argv[count++] = argv[i];
    }

    DiTQuantizeOptions options;
    if (!table_path && !parse_dit_quantize_options(count, argv, start, options))
        return -1;

    std::ifstream table;
    if (table_path)
    {
        table.open(table_path);
        table.imbue(std::locale::classic());
        if (!table)
        {
            fprintf(stderr, "cannot open DiT quantization table %s\n", table_path);
            return -1;
        }
    }

    NetQuantize quantizer;
    quantizer.storage_type = storage_type;
    if (quantizer.load_param(inparam) != 0 || quantizer.load_model(inbin) != 0)
        return -1;

    const int ret = table_path ? quantizer.quantize_gemm_from_table(table) : quantizer.quantize_gemm(options);
    if (ret != 0)
        return -1;

    return quantizer.save(outparam, outbin);
}
