// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../modelwriter.h"
#include "../pnnx/src/json.h"
#include "ncnnllm_quant.h"

struct Safetensor
{
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset;
    uint64_t size;
};

class Safetensors
{
public:
    Safetensors()
        : data_offset(0), data_size(0)
    {
    }

    bool open(const char* path);
    bool find(const std::string& name, Safetensor& tensor) const;
    bool read(const Safetensor& tensor, uint64_t offset, void* ptr, size_t size);

private:
    std::ifstream file;
    pnnx::JsonValue metadata;
    uint64_t data_offset;
    uint64_t data_size;
};

bool Safetensors::open(const char* path)
{
    file.open(path, std::ios::binary);
    if (!file)
        return false;

    file.seekg(0, std::ios::end);
    const std::streamoff file_size = file.tellg();
    if (file_size < 8)
        return false;

    file.seekg(0, std::ios::beg);
    unsigned char bytes[8];
    if (!file.read((char*)bytes, sizeof(bytes)))
        return false;

    uint64_t header_size = 0;
    for (int i = 0; i < 8; i++)
        header_size |= (uint64_t)bytes[i] << (i * 8);
    if (header_size == 0 || header_size > 100000000 || header_size > (uint64_t)(file_size - 8))
        return false;

    std::vector<char> header((size_t)header_size);
    if (!file.read(header.data(), (std::streamsize)header_size))
        return false;
    if (pnnx::parse_json(header.data(), header.size(), metadata) != 0 || metadata.type != pnnx::JsonValue::Object)
        return false;

    data_offset = 8 + header_size;
    data_size = (uint64_t)file_size - data_offset;
    return true;
}

bool Safetensors::find(const std::string& name, Safetensor& tensor) const
{
    const pnnx::JsonValue* item = metadata.get(name);
    if (!item)
        return false;

    const pnnx::JsonValue* dtype = item->get("dtype");
    const pnnx::JsonValue* shape = item->get("shape");
    const pnnx::JsonValue* offsets = item->get("data_offsets");
    if (!dtype || dtype->type != pnnx::JsonValue::String || !shape || shape->type != pnnx::JsonValue::Array || !offsets || offsets->type != pnnx::JsonValue::Array || offsets->a.size() != 2)
        return false;

    const pnnx::JsonValue& begin = offsets->a[0];
    const pnnx::JsonValue& end = offsets->a[1];
    if (begin.type != pnnx::JsonValue::Int || end.type != pnnx::JsonValue::Int || begin.i < 0 || end.i < begin.i || (uint64_t)end.i > data_size)
        return false;

    tensor.dtype = dtype->s;
    tensor.shape.resize(shape->a.size());
    tensor.offset = (uint64_t)begin.i;
    tensor.size = (uint64_t)(end.i - begin.i);
    for (size_t i = 0; i < shape->a.size(); i++)
    {
        if (shape->a[i].type != pnnx::JsonValue::Int || shape->a[i].i < 0)
            return false;
        tensor.shape[i] = shape->a[i].i;
    }

    return true;
}

bool Safetensors::read(const Safetensor& tensor, uint64_t offset, void* ptr, size_t size)
{
    if (offset > tensor.size || size > tensor.size - offset)
        return false;
    file.seekg((std::streamoff)(data_offset + tensor.offset + offset), std::ios::beg);
    return (bool)file.read((char*)ptr, (std::streamsize)size);
}

struct TensorMapping
{
    std::string name;
    int first_row; // -1 for an RMSNorm weight vector
};

typedef std::map<std::string, TensorMapping> TensorMappings;

static bool load_mapping(const char* path, TensorMappings& mapping)
{
    std::ifstream file(path);
    file.imbue(std::locale::classic());
    if (!file)
        return false;

    std::string line;
    while (std::getline(file, line))
    {
        strip_quantize_comment(line);
        std::istringstream ss(line);
        ss.imbue(std::locale::classic());
        std::string layer;
        if (!(ss >> layer))
            continue;

        TensorMapping m;
        m.first_row = -1;
        if (!(ss >> m.name))
            return false;

        if (!(ss >> std::ws).eof() && (!(ss >> m.first_row) || m.first_row < 0 || !(ss >> std::ws).eof()))
        {
            fprintf(stderr, "invalid row offset for layer %s\n", layer.c_str());
            return false;
        }
        if (!mapping.insert(std::make_pair(layer, m)).second)
        {
            fprintf(stderr, "invalid mapping for layer %s\n", layer.c_str());
            return false;
        }
    }

    return !file.bad() && !mapping.empty();
}

static const pnnx::JsonValue* find_quant_option(const pnnx::JsonValue& config, const char* name)
{
    const pnnx::JsonValue* value = config.get(name);
    if (value)
        return value;
    const pnnx::JsonValue* params = config.get("params");
    return params ? params->get(name) : 0;
}

struct QuantConfig
{
    int rotation;
    int group_size;
    int quantize_term;
};

static bool load_quant_config(Safetensors& checkpoint, const std::string& name, int K, QuantConfig& qc)
{
    Safetensor tensor;
    if (!checkpoint.find(name, tensor) || tensor.dtype != "U8" || tensor.shape.size() != 1 || (uint64_t)tensor.shape[0] != tensor.size || tensor.size == 0 || tensor.size > 65536)
        return false;

    std::vector<char> data((size_t)tensor.size);
    if (!checkpoint.read(tensor, 0, data.data(), data.size()))
        return false;

    pnnx::JsonValue config;
    if (pnnx::parse_json(data.data(), data.size(), config) != 0)
        return false;

    const pnnx::JsonValue* format = config.get("format");
    if (!format || format->type != pnnx::JsonValue::String || (format->s != "int8_tensorwise" && format->s != "asym_w4a8_int8"))
        return false;

    const pnnx::JsonValue* convrot = find_quant_option(config, "convrot");
    const pnnx::JsonValue* full_precision = find_quant_option(config, "full_precision_matrix_mult");
    if ((convrot && convrot->type != pnnx::JsonValue::Bool)
            || (full_precision && full_precision->type != pnnx::JsonValue::Bool))
        return false;

    const bool has_codebook = format->s == "asym_w4a8_int8";
    qc.group_size = 0;
    if (has_codebook)
    {
        const pnnx::JsonValue* group_size = find_quant_option(config, "group_size");
        if (group_size && (group_size->type != pnnx::JsonValue::Int || group_size->i < 4 || group_size->i > K))
            return false;

        const int group = group_size ? (int)group_size->i : 16;
        if (K % 16 != 0 || K % group != 0 || (16 % group != 0 && group % 16 != 0))
            return false;

        qc.group_size = group;
    }

    int rotation = 0;
    if (has_codebook || (convrot && convrot->b))
    {
        const pnnx::JsonValue* groupsize = find_quant_option(config, "convrot_groupsize");
        if (groupsize && (groupsize->type != pnnx::JsonValue::Int || groupsize->i <= 0 || groupsize->i > INT_MAX))
            return false;

        rotation = groupsize ? (int)groupsize->i : 256;
        int group = rotation;
        while (group % 4 == 0)
            group /= 4;
        if (rotation < 4 || group != 1 || K % rotation != 0)
            return false;
    }
    qc.rotation = rotation;
    if (has_codebook)
        qc.quantize_term = full_precision && full_precision->b ? 907 : 906;
    else
        qc.quantize_term = full_precision && full_precision->b ? 901 : 902;

    return true;
}

static bool read_descales(Safetensors& checkpoint, const Safetensor& tensor, int64_t rows, int64_t first_row, int N, int rotation, ncnn::Mat& descales)
{
    const bool is_scalar = tensor.shape.empty() || (tensor.shape.size() == 1 && tensor.shape[0] == 1);
    const bool is_rowwise = (tensor.shape.size() == 1 && tensor.shape[0] == rows) || (tensor.shape.size() == 2 && tensor.shape[0] == rows && tensor.shape[1] == 1);
    const uint64_t count = is_scalar ? 1 : (uint64_t)rows;
    if (tensor.dtype != "F32" || (!is_scalar && !is_rowwise) || (rotation && !is_rowwise) || count > std::numeric_limits<uint64_t>::max() / sizeof(float) || tensor.size != count * sizeof(float))
        return false;

    descales.create(N);
    if (descales.empty())
        return false;

    const int descale_count = is_scalar ? 1 : N;
    const uint64_t offset = is_scalar ? 0 : (uint64_t)first_row * sizeof(float);
    float* ptr = descales;
    if (!checkpoint.read(tensor, offset, ptr, (size_t)descale_count * sizeof(float)))
        return false;
    for (int i = 0; i < descale_count; i++)
    {
#if __BIG_ENDIAN__
        ncnn::swap_endianness_32(ptr + i);
#endif
        if (ptr[i] < 0.f)
            return false;
    }
    if (is_scalar)
        descales.fill(ptr[0]);

    return true;
}

static bool read_float_vector(Safetensors& checkpoint, const Safetensor& tensor, int64_t rows, int64_t first_row, int N, ncnn::Mat& data)
{
    if (tensor.shape.size() != 1 || tensor.shape[0] != rows || (uint64_t)rows > std::numeric_limits<uint64_t>::max() / sizeof(float))
        return false;

    data.create(N);
    if (data.empty())
        return false;

    if (tensor.dtype == "F32" && tensor.size == (uint64_t)rows * sizeof(float))
    {
        float* ptr = data;
        if (!checkpoint.read(tensor, (uint64_t)first_row * sizeof(float), ptr, (size_t)N * sizeof(float)))
            return false;
#if __BIG_ENDIAN__
        for (int i = 0; i < N; i++)
            ncnn::swap_endianness_32(ptr + i);
#endif
    }
    else if ((tensor.dtype == "BF16" || tensor.dtype == "F16") && tensor.size == (uint64_t)rows * sizeof(unsigned short))
    {
        const bool is_bf16 = tensor.dtype == "BF16";
        std::vector<unsigned short> ptr(N);
        if (!checkpoint.read(tensor, (uint64_t)first_row * sizeof(unsigned short), ptr.data(), (size_t)N * sizeof(unsigned short)))
            return false;
        for (int i = 0; i < N; i++)
        {
#if __BIG_ENDIAN__
            ncnn::swap_endianness_16(&ptr[i]);
#endif
            data[i] = is_bf16 ? ncnn::bfloat16_to_float32(ptr[i]) : ncnn::float16_to_float32(ptr[i]);
        }
    }
    else
    {
        return false;
    }

    return true;
}

static bool read_codebook_scales(Safetensors& checkpoint, const std::string& name, int64_t rows, int64_t first_row, int N, int groups, ncnn::Mat& scales, ncnn::Mat& codebook)
{
    Safetensor rel;
    if (!checkpoint.find(name + ".weight_s_rel", rel) || rel.shape.size() != 2 || rel.shape[0] != rows || rel.shape[1] != groups)
        return false;

    const bool fp32 = rel.dtype == "F32";
    if (!fp32 && rel.dtype != "F8_E4M3" && rel.dtype != "F8_E4M3FN" && rel.dtype != "U8")
        return false;

    const size_t elemsize = fp32 ? 4u : 1u;
    const size_t stride = groups * elemsize;
    if (rel.size % stride != 0 || rel.size / stride != (uint64_t)rows)
        return false;

    scales.create(groups, N, elemsize);
    if (scales.empty() || !checkpoint.read(rel, first_row * stride, scales.data, N * stride))
        return false;
#if __BIG_ENDIAN__
    if (fp32)
    {
        for (int i = 0; i < N * groups; i++)
            ncnn::swap_endianness_32((float*)scales + i);
    }
#endif

    Safetensor cb;
    if (checkpoint.find(name + ".weight_codebook", cb))
        return read_float_vector(checkpoint, cb, 16, 0, 16, codebook);

    codebook.create(16);
    if (codebook.empty())
        return false;
    for (int i = 0; i < 16; i++)
        codebook[i] = (float)(i - 8);

    return true;
}

class NetComfy : public ModelWriter
{
public:
    int import_weights(Safetensors& checkpoint, TensorMappings& mapping, bool has_base_weights);
};

int NetComfy::import_weights(Safetensors& checkpoint, TensorMappings& mapping, bool has_base_weights)
{
    std::map<std::string, QuantConfig> quant_configs;
    for (size_t i = 0; i < layers.size(); i++)
    {
        ncnn::Layer* layer = layers[i];
        TensorMappings::iterator it = mapping.find(layer->name);
        if (it == mapping.end())
        {
            if (has_base_weights || is_weightless_layer(layer))
                continue;

            fprintf(stderr, "missing weight mapping for %s (%s)\n", layer->name.c_str(), layer->type.c_str());
            return -1;
        }

        const TensorMapping source = it->second;
        mapping.erase(it);
        if (layer->type == "RMSNorm")
        {
            ncnn::RMSNorm* op = (ncnn::RMSNorm*)layer;
            const int count = op->affine_size;
            Safetensor tensor;
            if (source.first_row != -1 || !op->affine || count <= 0 || !checkpoint.find(source.name, tensor)
                    || !read_float_vector(checkpoint, tensor, count, 0, count, op->gamma_data))
            {
                fprintf(stderr, "missing or invalid RMSNorm weight %s for %s\n", source.name.c_str(), layer->name.c_str());
                return -1;
            }
            continue;
        }

        if (layer->type != "Gemm" || source.first_row < 0)
        {
            fprintf(stderr, "expected Gemm layer and row offset for %s\n", layer->name.c_str());
            return -1;
        }

        ncnn::Gemm* gemm = (ncnn::Gemm*)layer;
        const int K = gemm->constantK;
        const int N = gemm->constantN;
        const bool constant_bias = gemm->constantC && gemm->constant_broadcast_type_C != -1;
        if (gemm->quantize_term || gemm->constantA || !gemm->constantB || !gemm->transB
                || K <= 0 || N <= 0 || (uint64_t)K * N > INT_MAX
                || (gemm->output_elemtype != 0 && gemm->output_elemtype != 1)
                || (constant_bias && gemm->constant_broadcast_type_C != 4))
        {
            fprintf(stderr, "layer %s has unsupported Gemm weight layout\n", layer->name.c_str());
            return -1;
        }

        const int64_t first_row = source.first_row;
        std::map<std::string, QuantConfig>::const_iterator config = quant_configs.find(source.name);
        if (config == quant_configs.end())
        {
            QuantConfig qc;
            if (!load_quant_config(checkpoint, source.name + ".comfy_quant", K, qc))
            {
                fprintf(stderr, "missing or invalid quantization metadata for %s\n", source.name.c_str());
                return -1;
            }
            config = quant_configs.insert(std::make_pair(source.name, qc)).first;
        }
        const int rotation = config->second.rotation;
        const int quantize_term = config->second.quantize_term;
        const bool has_codebook = config->second.group_size != 0;
        const int row_bytes = has_codebook ? K / 2 : K;
        Safetensor weights;
        if (!checkpoint.find(source.name + ".weight", weights) || (weights.dtype != "I8" && (!has_codebook || weights.dtype != "U8")) || weights.shape.size() != 2 || weights.shape[1] != row_bytes || weights.size % row_bytes != 0
                || weights.size / row_bytes != (uint64_t)weights.shape[0] || first_row + N > weights.shape[0])
        {
            fprintf(stderr, "missing or invalid weight %s for layer %s [%d,%d]\n", source.name.c_str(), layer->name.c_str(), N, K);
            return -1;
        }

        if ((quantize_term == 902 || quantize_term == 906) && K > INT_MAX / (128 * 128))
        {
            fprintf(stderr, "layer %s exceeds the int32 accumulation range\n", layer->name.c_str());
            return -1;
        }

        ncnn::Mat B_rel_scales;
        ncnn::Mat B_codebook;
        if (has_codebook)
        {
            Safetensor correction;
            if (checkpoint.find(source.name + ".weight_correction", correction))
            {
                fprintf(stderr, "unsupported weight_correction for %s\n", source.name.c_str());
                return -1;
            }

            const int groups = K / config->second.group_size;
            if (!read_codebook_scales(checkpoint, source.name, weights.shape[0], first_row, N, groups, B_rel_scales, B_codebook))
            {
                fprintf(stderr, "missing or invalid codebook scales for %s\n", source.name.c_str());
                return -1;
            }
        }

        Safetensor source_scales;
        ncnn::Mat B_descales;
        if (!checkpoint.find(source.name + (has_codebook ? ".weight_s_channel" : ".weight_scale"), source_scales) || !read_descales(checkpoint, source_scales, weights.shape[0], first_row, N, rotation, B_descales))
        {
            fprintf(stderr, "missing or invalid int8 scales for %s\n", source.name.c_str());
            return -1;
        }

        ncnn::Mat codes(row_bytes, N, (size_t)1u);
        if (codes.empty() || !checkpoint.read(weights, (uint64_t)first_row * row_bytes, codes.data, (size_t)row_bytes * N))
        {
            fprintf(stderr, "cannot read int8 weights for %s\n", source.name.c_str());
            return -1;
        }

        Safetensor source_bias;
        ncnn::Mat bias;
        const bool has_bias = checkpoint.find(source.name + ".bias", source_bias);
        if (constant_bias != has_bias || (has_bias && !read_float_vector(checkpoint, source_bias, weights.shape[0], first_row, N, bias)))
        {
            fprintf(stderr, "missing or invalid bias for %s\n", source.name.c_str());
            return -1;
        }

        gemm->B_data = codes;
        gemm->B_data_descales = B_descales;
        if (has_codebook)
        {
            gemm->weight_group_size = config->second.group_size;
            gemm->weight_scale_fp32 = B_rel_scales.elemsize == 4;
            gemm->B_data_rel_scales = B_rel_scales;
            gemm->B_data_codebook = B_codebook;
        }
        if (has_bias)
            gemm->C_data = bias.reshape(N, 1);
        gemm->quantize_term = quantize_term;
        gemm->weight_rotation = rotation;
        fprintf(stderr, "%s <- %s rows %zu..%zu, rotation=%d, %s\n", layer->name.c_str(), source.name.c_str(), (size_t)first_row, (size_t)(first_row + N - 1), rotation,
                quantize_term == 901 || quantize_term == 907 ? "weight-only" : has_codebook ? "W4A8" : "W8A8");
    }

    if (!mapping.empty())
    {
        fprintf(stderr, "unknown layer %s in mapping\n", mapping.begin()->first.c_str());
        return -1;
    }

    return 0;
}

int main(int argc, char** argv)
{
    if (argc != 7 && argc != 8)
    {
        fprintf(stderr, "Usage: %s in.param in.bin|- checkpoint.safetensors out.param out.bin mapping.txt [storage=fp32|fp16|bf16]\n", argv[0]);
        fprintf(stderr, "mapping rows: gemm_layer module first_output_row or rmsnorm_layer weight_tensor\n");
        return -1;
    }

    if (!check_output_paths(argv[4], argv[5], argv[1], argv[2], argv[3], argv[6]))
        return -1;

    int storage_type = 0;
    if (argc == 8)
    {
        if (strcmp(argv[7], "storage=fp16") == 0)
            storage_type = 1;
        else if (strcmp(argv[7], "storage=bf16") == 0)
            storage_type = 2;
        else if (strcmp(argv[7], "storage=fp32") != 0)
        {
            fprintf(stderr, "unsupported argument %s\n", argv[7]);
            return -1;
        }
    }

    const bool use_base_weights = strcmp(argv[2], "-") != 0;
    TensorMappings mapping;
    if (!load_mapping(argv[6], mapping))
    {
        fprintf(stderr, "cannot read weight mapping %s\n", argv[6]);
        return -1;
    }

    Safetensors checkpoint;
    if (!checkpoint.open(argv[3]))
    {
        fprintf(stderr, "cannot read safetensors checkpoint %s\n", argv[3]);
        return -1;
    }

    NetComfy net;
    if (use_base_weights)
        net.register_custom_layer("Gemm", Gemm_layer_creator);
    net.storage_type = storage_type;
    if (net.load_param(argv[1]) != 0 || net.has_custom_layer || (use_base_weights && net.load_model(argv[2]) != 0))
        return -1;
    if (net.import_weights(checkpoint, mapping, use_base_weights) != 0)
        return -1;

    return net.save(argv[4], argv[5]);
}
