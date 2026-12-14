// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef WEIGHT_MODELWRITER_H
#define WEIGHT_MODELWRITER_H

#include "../modelwriter.h"

static inline void strip_quantize_comment(std::string& line)
{
    size_t pos = line.find('#');
    while (pos != std::string::npos)
    {
        if (pos == 0 || line[pos - 1] == ' ' || line[pos - 1] == '\t')
        {
            line.resize(pos);
            break;
        }
        pos = line.find('#', pos + 1);
    }
}

static inline bool check_output_paths(const char* outparam, const char* outbin, const char* inparam, const char* inbin, const char* extra = 0, const char* mapping = 0)
{
    const char* inputs[] = {inparam, inbin, extra, mapping};
    for (int i = 0; i < 4; i++)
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

// Check unmapped layers before importing a graph without a base .bin.
class ModelBinCheck : public ncnn::ModelBin
{
public:
    ModelBinCheck()
        : has_weight(false)
    {
    }

    virtual ncnn::Mat load(int, int) const
    {
        has_weight = true;
        return ncnn::Mat();
    }

    mutable bool has_weight;
};

static inline bool is_weightless_layer(ncnn::Layer* layer)
{
    ModelBinCheck mb;
    return layer->load_model(mb) == 0 && !mb.has_weight;
}

// Offline converters only need the original Gemm weights, not a second packed copy.
class WeightModelWriter : public ModelWriter
{
protected:
    using ModelWriter::create_overwrite_builtin_layer;
    virtual ncnn::Layer* create_overwrite_builtin_layer(int typeindex)
    {
        if (typeindex == ncnn::LayerType::Gemm)
            return ncnn::create_layer_naive(typeindex);

        return ModelWriter::create_overwrite_builtin_layer(typeindex);
    }
};

#endif // WEIGHT_MODELWRITER_H
