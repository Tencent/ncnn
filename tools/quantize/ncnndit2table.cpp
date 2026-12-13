// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <iomanip>
#include <locale>

#include "../modelwriter.h"
#include "ncnndit_quant.h"

class NetQuantize : public ModelWriter
{
public:
    int write_table(const DiTQuantizeOptions& options, std::ostream& table);
};

int NetQuantize::write_table(const DiTQuantizeOptions& options, std::ostream& table)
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
            table << layer->name << " keep\n";
            op->B_data.release();
            continue;
        }

        ncnn::Mat scales;
        const int ret = quantize_dit_weight(op, params, scales, 0, opt.num_threads);
        if (ret != 0)
            return ret;

        table << op->name << " bits=" << params.bits << " block=" << params.block_size << " convrot=" << params.rotation;
        if (options.params.act != -1)
            table << " act=" << (params.act ? "int8" : "float");
        table << " method=" << llm_quant_method_to_string(params.method) << " N=" << op->constantN << " K=" << op->constantK;
        const float* ptr = scales;
        const int count = scales.w * scales.h;
        for (int j = 0; j < count; j++)
            table << ' ' << ptr[j];
        table << '\n';
        if (!table)
            return -1;

        op->B_data.release();
        quantized_count++;
    }

    if (check_dit_selection(unused_include, unused_exclude, quantized_count) != 0)
        return -1;

    fprintf(stderr, "%d Gemm layers in DiT quantization table\n", quantized_count);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 4)
    {
        fprintf(stderr, "Usage: %s in.param in.bin out.dit.table [bits=4|6|8] [block=32|64|128] [method=minmax|mseclip] [convrot=auto|group] [act=float|int8] [include=file] [exclude=file]\n", argv[0]);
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
    if (quantizer.load_param(argv[1]) != 0 || quantizer.load_model(argv[2]) != 0)
        return -1;

    std::ofstream table(argv[3]);
    table.imbue(std::locale::classic());
    if (!table)
    {
        fprintf(stderr, "cannot write DiT quantization table %s\n", argv[3]);
        return -1;
    }

    // preserve float32 scales when reading the table back
    table << std::setprecision(9);
    const int ret = quantizer.write_table(options, table);
    table.close();
    if (ret != 0 || !table)
    {
        fprintf(stderr, "failed to generate DiT quantization table %s\n", argv[3]);
        return -1;
    }

    return 0;
}
