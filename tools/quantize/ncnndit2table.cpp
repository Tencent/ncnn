// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

#include "../modelwriter.h"
#include "ncnndit_quant.h"

class NetQuantize : public ModelWriter
{
public:
    int write_table(const DiTQuantizeOptions& options, FILE* table);
};

int NetQuantize::write_table(const DiTQuantizeOptions& options, FILE* table)
{
    std::vector<DiTQuantizeParams> layer_params;
    const int quantized_count = select_dit_gemms(layers, options, layer_params);
    if (quantized_count < 0)
        return -1;

    for (size_t i = 0; i < layers.size(); i++)
    {
        ncnn::Layer* layer = layers[i];
        if (layer->type != "Gemm")
            continue;

        ncnn::Gemm* op = (ncnn::Gemm*)layer;
        const DiTQuantizeParams& params = layer_params[i];
        if (params.bits == 0)
        {
            fprintf(table, "%s keep\n", layer->name.c_str());
            op->B_data.release();
            continue;
        }

        ncnn::Mat scales;
        const int ret = quantize_dit_weight(op, params, scales, 0, opt.num_threads);
        if (ret != 0)
            return ret;

        fprintf(table, "%s bits=%d block=%d convrot=%d", op->name.c_str(), params.bits, params.block_size, params.rotation);
        if (options.params.act != -1)
            fprintf(table, " act=%s", params.act ? "int8" : "float");
        fprintf(table, " method=%s N=%d K=%d", llm_quant_method_to_string(params.method), op->constantN, op->constantK);

        // preserve float32 scales when reading the table back
        const float* ptr = scales;
        const int count = scales.w * scales.h;
        for (int j = 0; j < count; j++)
            fprintf(table, " %.9g", ptr[j]);
        fprintf(table, "\n");
        if (ferror(table))
            return -1;

        op->B_data.release();
    }

    fprintf(stderr, "%d Gemm layers in DiT quantization table\n", quantized_count);
    return 0;
}

static FILE* open_temp_table(const char* path, std::string& tmp)
{
    // Write beside the destination so a failed conversion cannot replace a good table.
    tmp = std::string(path) + ".XXXXXX";
#if defined(_WIN32)
    if (_mktemp_s(&tmp[0], tmp.size() + 1) != 0)
    {
        fprintf(stderr, "cannot create temporary file for %s\n", path);
        return 0;
    }
    const int fd = _open(tmp.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    const int fd = mkstemp(&tmp[0]);
#endif
    if (fd == -1)
    {
        fprintf(stderr, "cannot write DiT quantization table %s\n", path);
        return 0;
    }

#if defined(_WIN32)
    FILE* table = _fdopen(fd, "wb");
#else
    FILE* table = fdopen(fd, "wb");
#endif
    if (!table)
    {
        fprintf(stderr, "fdopen %s failed\n", tmp.c_str());
#if defined(_WIN32)
        _close(fd);
#else
        close(fd);
#endif
        remove(tmp.c_str());
        return 0;
    }

    return table;
}

static bool replace_table(const char* tmp, const char* path)
{
#if defined(_WIN32)
    return MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return rename(tmp, path) == 0;
#endif
}

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        fprintf(stderr, "Usage: %s [inparam] [inbin] [out.dit.table] [(key=value)...]\n", argv[0]);
        print_dit_quantize_options();
        return -1;
    }

    if (strcmp(argv[1], argv[3]) == 0 || strcmp(argv[2], argv[3]) == 0)
    {
        fprintf(stderr, "input and output paths must be distinct\n");
        return -1;
    }

    DiTQuantizeOptions options;
    if (!parse_dit_quantize_options(argc, argv, 4, options))
        return -1;

    NetQuantize quantizer;
    quantizer.register_custom_layer("Gemm", Gemm_layer_creator);
    if (quantizer.load_param(argv[1]) != 0 || quantizer.load_model(argv[2]) != 0)
        return -1;

    std::string tmp;
    FILE* table = open_temp_table(argv[3], tmp);
    if (!table)
        return -1;

    const int ret = quantizer.write_table(options, table);
    const bool failed = ret != 0 || ferror(table);
    const int close_ret = fclose(table);
    if (failed || close_ret != 0 || !replace_table(tmp.c_str(), argv[3]))
    {
        remove(tmp.c_str());
        fprintf(stderr, "failed to generate DiT quantization table %s\n", argv[3]);
        return -1;
    }

    return 0;
}
