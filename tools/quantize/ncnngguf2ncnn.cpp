// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../modelwriter.h"

static const int gguf_tensor_f32 = 0;
static const int gguf_tensor_q8_0 = 8;

static const int qwen3_hidden_size = 1024;
static const int qwen3_vocab_size = 151936;
static const int qwen3_layer_count = 28;

static uint32_t load_u32(const unsigned char* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int64_t file_tell(FILE* fp)
{
#if defined(_WIN32)
    return _ftelli64(fp);
#else
    return ftello(fp);
#endif
}

static bool file_seek(FILE* fp, int64_t offset, int origin)
{
#if defined(_WIN32)
    return _fseeki64(fp, offset, origin) == 0;
#else
    if (offset > (int64_t)std::numeric_limits<off_t>::max())
        return false;
    return fseeko(fp, (off_t)offset, origin) == 0;
#endif
}

class GGUFFile
{
public:
    explicit GGUFFile(const char* path, const char* mode)
        : fp(fopen(path, mode))
    {
    }

    ~GGUFFile()
    {
        if (fp)
            fclose(fp);
    }

    bool close()
    {
        if (!fp)
            return false;
        const bool had_error = ferror(fp) != 0;
        const int ret = fclose(fp);
        fp = 0;
        return !had_error && ret == 0;
    }

    FILE* fp;

private:
    GGUFFile(const GGUFFile&);
    GGUFFile& operator=(const GGUFFile&);
};

struct GGUFTensor
{
    std::vector<uint64_t> dims;
    uint32_t type;
    uint64_t offset;
};

class GGUFReader
{
public:
    explicit GGUFReader(FILE* file)
        : fp(file), size(0), alignment(32), data_offset(0)
    {
    }

    bool parse();
    bool match_tensor(const std::string& name, uint32_t type, int k, int n) const;
    bool write_tensor_f32(const std::string& name, FILE* out) const;
    bool write_tensor_q8_0(const std::string& name, FILE* out, const std::string& bias = std::string(), bool tagged_bias = false) const;

    std::map<std::string, uint32_t> metadata;
    std::string architecture;
    std::string rope_scaling;
    std::map<std::string, GGUFTensor> tensors;

private:
    bool skip(uint64_t bytes);
    bool read_u32(uint32_t& value);
    bool read_u64(uint64_t& value);
    bool read_string(std::string& value);
    bool skip_values(uint32_t type, uint64_t count);
    bool read_metadata(const std::string& name);

    FILE* fp;
    uint64_t size;
    uint32_t alignment;
    uint64_t data_offset;
};

bool GGUFReader::skip(uint64_t bytes)
{
    const int64_t pos = file_tell(fp);
    return pos >= 0 && (uint64_t)pos <= size && bytes <= size - (uint64_t)pos && file_seek(fp, pos + (int64_t)bytes, SEEK_SET);
}

bool GGUFReader::read_u32(uint32_t& value)
{
    unsigned char bytes[4];
    if (fread(bytes, 1, 4, fp) != 4)
        return false;
    value = load_u32(bytes);
    return true;
}

bool GGUFReader::read_u64(uint64_t& value)
{
    unsigned char bytes[8];
    if (fread(bytes, 1, 8, fp) != 8)
        return false;
    value = (uint64_t)load_u32(bytes) | ((uint64_t)load_u32(bytes + 4) << 32);
    return true;
}

bool GGUFReader::read_string(std::string& value)
{
    uint64_t length;
    if (!read_u64(length) || length > 65536)
        return false;

    value.resize((size_t)length);
    return length == 0 || fread(&value[0], 1, (size_t)length, fp) == length;
}

bool GGUFReader::skip_values(uint32_t type, uint64_t count)
{
    static const unsigned char sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type >= sizeof(sizes))
        return false;

    if (sizes[type])
        return count <= size / sizes[type] && skip(count * sizes[type]);

    if (type == 9)
    {
        std::vector<uint64_t> arrays(1, count);
        while (!arrays.empty())
        {
            if (arrays.back() == 0)
            {
                arrays.pop_back();
                continue;
            }

            arrays.back()--;
            uint32_t element_type;
            uint64_t element_count;
            if (!read_u32(element_type) || !read_u64(element_count))
                return false;

            if (element_type == 9)
                arrays.push_back(element_count);
            else if (!skip_values(element_type, element_count))
                return false;
        }
        return true;
    }

    if (type != 8 || count > size / 8)
        return false;

    for (uint64_t i = 0; i < count; i++)
    {
        uint64_t length;
        if (!read_u64(length) || !skip(length))
            return false;
    }

    return true;
}

bool GGUFReader::read_metadata(const std::string& name)
{
    uint32_t type;
    if (!read_u32(type))
        return false;

    if (name == "general.architecture")
        return type == 8 && read_string(architecture);

    if (name == "general.alignment")
        return type == 4 && read_u32(alignment) && alignment >= 8 && (alignment & (alignment - 1)) == 0;

    if (name == "qwen3.rope.scaling.type")
        return type == 8 && read_string(rope_scaling);

    if (name.compare(0, 6, "qwen3.") == 0 && (type == 4 || type == 6))
    {
        uint32_t value;
        return read_u32(value) && metadata.insert(std::make_pair(name, value)).second;
    }

    return skip_values(type, 1);
}

bool GGUFReader::parse()
{
    if (!file_seek(fp, 0, SEEK_END))
        return false;
    const int64_t end = file_tell(fp);
    if (end < 24 || !file_seek(fp, 0, SEEK_SET))
        return false;
    size = (uint64_t)end;

    unsigned char magic[4];
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_count;
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GGUF", 4) != 0 || !read_u32(version) || version != 3
            || !read_u64(tensor_count) || tensor_count > size / 24 || !read_u64(metadata_count) || metadata_count > size / 12)
        return false;

    std::set<std::string> metadata_keys;
    for (uint64_t i = 0; i < metadata_count; i++)
    {
        std::string name;
        if (!read_string(name) || name.empty() || !metadata_keys.insert(name).second || !read_metadata(name))
            return false;
    }

    for (uint64_t i = 0; i < tensor_count; i++)
    {
        std::string name;
        uint32_t n_dims;
        GGUFTensor t;
        if (!read_string(name) || name.empty() || !read_u32(n_dims) || n_dims == 0 || n_dims > 4)
            return false;
        t.dims.resize(n_dims);
        for (uint32_t j = 0; j < n_dims; j++)
        {
            if (!read_u64(t.dims[j]) || t.dims[j] == 0)
                return false;
        }
        if (!read_u32(t.type) || !read_u64(t.offset) || t.offset % alignment != 0 || !tensors.insert(std::make_pair(name, t)).second)
            return false;
    }

    const int64_t pos = file_tell(fp);
    if (pos < 0)
        return false;
    data_offset = ((uint64_t)pos + alignment - 1) & ~((uint64_t)alignment - 1);
    return data_offset < size;
}

bool GGUFReader::match_tensor(const std::string& name, uint32_t type, int k, int n) const
{
    std::map<std::string, GGUFTensor>::const_iterator it = tensors.find(name);
    if (it == tensors.end())
        return false;

    const GGUFTensor& t = it->second;
    const uint64_t count = (uint64_t)k * (n ? n : 1);
    if (t.type != type || t.dims.size() != (n ? 2u : 1u) || t.dims[0] != (uint64_t)k
            || (n && t.dims[1] != (uint64_t)n) || t.offset > size - data_offset)
        return false;

    if (type == gguf_tensor_q8_0 && k % 32 != 0)
        return false;

    const uint64_t bytes = type == gguf_tensor_f32 ? count * 4 : count / 32 * 34;
    return bytes <= size - data_offset - t.offset;
}

bool GGUFReader::write_tensor_f32(const std::string& name, FILE* out) const
{
    const GGUFTensor& t = tensors.find(name)->second;
    if (!file_seek(fp, (int64_t)(data_offset + t.offset), SEEK_SET))
        return false;

    std::vector<unsigned char> data((size_t)t.dims[0] * 4);
    return fread(data.data(), 1, data.size(), fp) == data.size() && fwrite(data.data(), 1, data.size(), out) == data.size();
}

bool GGUFReader::write_tensor_q8_0(const std::string& name, FILE* out, const std::string& bias, bool tagged_bias) const
{
    const GGUFTensor& t = tensors.find(name)->second;
    if (!file_seek(fp, (int64_t)(data_offset + t.offset), SEEK_SET))
        return false;

    const size_t blocks = (size_t)(t.dims[0] / 32 * t.dims[1]);
    std::vector<unsigned char> descales(blocks * 2);
    std::vector<unsigned char> packed(1024 * 34);
    std::vector<unsigned char> codes(1024 * 32);
    for (size_t i = 0; i < blocks; i += 1024)
    {
        const size_t n = std::min(blocks - i, (size_t)1024);
        if (fread(packed.data(), 34, n, fp) != n)
            return false;
        for (size_t j = 0; j < n; j++)
        {
            const unsigned char* record = packed.data() + j * 34;
            memcpy(descales.data() + (i + j) * 2, record, 2);
            memcpy(codes.data() + j * 32, record + 2, 32);
        }
        if (fwrite(codes.data(), 32, n, out) != n)
            return false;
    }

    const unsigned char padding[4] = {0};
    // Gemm stores tagged C and Embed stores raw bias between codes and multipliers
    if (!bias.empty())
    {
        if (tagged_bias && fwrite(padding, 1, 4, out) != 4)
            return false;
        if (!write_tensor_f32(bias, out))
            return false;
    }
    const size_t pad = alignSize(descales.size(), 4) - descales.size();
    return fwrite(descales.data(), 1, descales.size(), out) == descales.size() && fwrite(padding, 1, pad, out) == pad;
}

static bool match_qwen3_config(const GGUFReader& gguf)
{
    if (gguf.architecture != "qwen3" || (!gguf.rope_scaling.empty() && gguf.rope_scaling != "none"))
        return false;

    static const struct
    {
        const char* key;
        uint32_t value;
    } fields[] = {
        {"qwen3.block_count", qwen3_layer_count},
        {"qwen3.embedding_length", qwen3_hidden_size},
        {"qwen3.feed_forward_length", 3072},
        {"qwen3.attention.head_count", 16},
        {"qwen3.attention.head_count_kv", 8},
        {"qwen3.attention.key_length", 128},
        {"qwen3.attention.value_length", 128},
        {"qwen3.attention.layer_norm_rms_epsilon", 0x358637bd}, // 1e-6f
        {"qwen3.rope.freq_base", 0x49742400},                   // 1000000.f
    };

    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++)
    {
        std::map<std::string, uint32_t>::const_iterator it = gguf.metadata.find(fields[i].key);
        if (it == gguf.metadata.end() || it->second != fields[i].value)
        {
            fprintf(stderr, "unsupported or missing GGUF metadata %s\n", fields[i].key);
            return false;
        }
    }

    return true;
}

struct TensorNames
{
    std::string weight;
    std::string bias;
};

static bool is_weightless_layer(const std::string& type)
{
    return type == "Input" || type == "Split" || type == "Reshape" || type == "Permute" || type == "RotaryEmbed"
           || type == "SDPA" || type == "BinaryOp" || type == "Swish";
}

static bool match_mapping(const GGUFReader& gguf, const ncnn::Net& net, const char* path, std::vector<TensorNames>& tensor_names)
{
    std::ifstream file(path);
    if (!file)
        return false;

    std::map<std::string, TensorNames> mapping;
    std::string line;
    while (std::getline(file, line))
    {
        std::istringstream row(line);
        std::string name;
        if (!(row >> name) || name[0] == '#')
            continue;

        TensorNames tensors;
        std::string extra;
        row >> tensors.weight >> tensors.bias;
        if (tensors.weight.empty() || (row >> extra) || !mapping.insert(std::make_pair(name, tensors)).second)
        {
            fprintf(stderr, "invalid mapping for %s\n", name.c_str());
            return false;
        }
    }
    if (file.bad() || mapping.empty())
        return false;

    const std::vector<ncnn::Layer*>& layers = net.layers();
    tensor_names.resize(layers.size());
    for (size_t i = 0; i < layers.size(); i++)
    {
        const ncnn::Layer* layer = layers[i];
        if (is_weightless_layer(layer->type) || layer->type == "Slice" || layer->type == "Concat" || layer->type == "Tile")
            continue;

        int k;
        int n;
        int bias_size = 0;
        if (layer->type == "Gemm")
        {
            const ncnn::Gemm* op = (const ncnn::Gemm*)layer;
            if (op->constantA || !op->constantB || op->constantN <= 0 || op->quantize_term || (op->output_elemtype != 0 && op->output_elemtype != 1))
                return false;
            k = op->constantK;
            n = op->constantN;
            if (op->constantC && op->constant_broadcast_type_C != -1)
            {
                if (op->constant_broadcast_type_C != 4)
                    return false;
                bias_size = n;
            }
        }
        else if (layer->type == "Embed")
        {
            const ncnn::Embed* op = (const ncnn::Embed*)layer;
            k = op->num_output;
            n = op->input_dim;
            if (op->int8_scale_term || n <= 0 || (int64_t)n * k != op->weight_data_size)
                return false;
            if (op->bias_term)
                bias_size = k;
        }
        else if (layer->type == "RMSNorm")
        {
            const ncnn::RMSNorm* op = (const ncnn::RMSNorm*)layer;
            if (!op->affine)
                continue;
            k = op->affine_size;
            n = 0;
        }
        else
        {
            fprintf(stderr, "unsupported layer %s (%s)\n", layer->name.c_str(), layer->type.c_str());
            return false;
        }

        std::map<std::string, TensorNames>::iterator it = mapping.find(layer->name);
        if (it == mapping.end() || k <= 0 || n > INT_MAX / k
                || !gguf.match_tensor(it->second.weight, n ? gguf_tensor_q8_0 : gguf_tensor_f32, k, n)
                || (bias_size ? !gguf.match_tensor(it->second.bias, gguf_tensor_f32, bias_size, 0) : !it->second.bias.empty()))
        {
            fprintf(stderr, "missing or mismatched tensor for %s\n", layer->name.c_str());
            return false;
        }

        tensor_names[i] = it->second;
        mapping.erase(it);
    }
    return mapping.empty();
}

static bool match_qwen3_decoder(const GGUFReader& gguf, const ncnn::Net& decoder, std::vector<TensorNames>& tensor_names)
{
    static const char* const norm_names[] = {"attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"};
    static const char* const gemm_names[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
    static const int out_sizes[] = {2048, 1024, 1024, 1024, 3072, 3072, 1024};
    static const int in_sizes[] = {1024, 1024, 1024, 2048, 1024, 1024, 3072};
    // one decoder block, 0 = RMSNorm, 1 = Gemm
    // attn_norm q q_norm k k_norm v out ffn_norm gate up down
    static const int op_order[] = {0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1};

    const std::vector<ncnn::Layer*>& layers = decoder.layers();
    int gemm_index = 0;
    int norm_index = 0;
    tensor_names.resize(layers.size());

    for (size_t i = 0; i < layers.size(); i++)
    {
        const ncnn::Layer* layer = layers[i];
        char tensor_name[64];
        char layer_name[64];
        int k;
        int n;
        uint32_t type;
        const int op_index = gemm_index + norm_index;
        if (layer->type == "Gemm")
        {
            if (gemm_index >= qwen3_layer_count * 7 || op_order[op_index % 11] != 1)
                return false;
            const int j = gemm_index % 7;
            snprintf(layer_name, sizeof(layer_name), "gemm_%d", gemm_index);
            snprintf(tensor_name, sizeof(tensor_name), "blk.%d.%s.weight", gemm_index / 7, gemm_names[j]);
            k = in_sizes[j];
            n = out_sizes[j];
            type = gguf_tensor_q8_0;
            const ncnn::Gemm* op = (const ncnn::Gemm*)layer;
            if (op->constantA || !op->constantB || op->transA || !op->transB || op->constant_broadcast_type_C != -1 || op->constantK != k || op->constantN != n || op->quantize_term)
                return false;
            gemm_index++;
        }
        else if (layer->type == "RMSNorm")
        {
            const int j = norm_index % 4;
            if (norm_index > qwen3_layer_count * 4 || op_order[op_index % 11] != 0)
                return false;
            snprintf(layer_name, sizeof(layer_name), "rmsn_%d", norm_index + qwen3_layer_count * 7);
            if (norm_index == qwen3_layer_count * 4)
                snprintf(tensor_name, sizeof(tensor_name), "output_norm.weight");
            else
                snprintf(tensor_name, sizeof(tensor_name), "blk.%d.%s.weight", norm_index / 4, norm_names[j]);
            k = j == 1 || j == 2 ? 128 : qwen3_hidden_size;
            n = 0;
            type = gguf_tensor_f32;
            const ncnn::RMSNorm* op = (const ncnn::RMSNorm*)layer;
            if (op->affine_size != k || !op->affine || op->eps != 1e-6f)
                return false;
            norm_index++;
        }
        else
        {
            if (!is_weightless_layer(layer->type))
                return false;
            continue;
        }

        if (layer->name != layer_name || !gguf.match_tensor(tensor_name, type, k, n))
        {
            fprintf(stderr, "unexpected layer or missing/mismatched GGUF tensor %s for %s\n", tensor_name, layer->name.c_str());
            return false;
        }

        tensor_names[i].weight = tensor_name;
    }

    return gemm_index == qwen3_layer_count * 7 && norm_index == qwen3_layer_count * 4 + 1;
}

static bool write_graph(const GGUFReader& gguf, ModelWriter& decoder, const std::vector<TensorNames>& tensor_names, const std::string& prefix)
{
    const std::string param_path = prefix + ".ncnn.param";
    const std::string bin_path = prefix + ".ncnn.bin";

    for (size_t i = 0; i < decoder.layers.size(); i++)
    {
        ncnn::Layer* layer = decoder.layers[i];
        if (layer->type == "Gemm")
        {
            ncnn::Gemm* op = (ncnn::Gemm*)layer;
            op->transB = 1;
            op->quantize_term = 900;
        }
        else if (layer->type == "Embed")
        {
            ncnn::Embed* op = (ncnn::Embed*)layer;
            op->int8_scale_term = 900;
        }
    }

    GGUFFile bin(bin_path.c_str(), "wb");
    if (!bin.fp || decoder.save(param_path.c_str(), 0) != 0)
        return false;

    for (size_t i = 0; i < tensor_names.size(); i++)
    {
        const TensorNames& names = tensor_names[i];
        if (names.weight.empty())
            continue;

        const ncnn::Layer* layer = decoder.layers[i];
        if (layer->type == "RMSNorm")
        {
            if (!gguf.write_tensor_f32(names.weight, bin.fp))
                return false;
        }
        else if (!gguf.write_tensor_q8_0(names.weight, bin.fp, names.bias, layer->type == "Gemm"))
            return false;
    }

    return bin.close();
}

static bool write_embedding_and_output(const GGUFReader& gguf, const std::string& prefix, bool tied)
{
    GGUFFile embed_param((prefix + ".embed.ncnn.param").c_str(), "wb");
    GGUFFile embed_bin((prefix + ".embed.ncnn.bin").c_str(), "wb");
    GGUFFile proj_param((prefix + ".proj_out.ncnn.param").c_str(), "wb");
    if (!embed_param.fp || !embed_bin.fp || !proj_param.fp)
        return false;

    if (fprintf(embed_param.fp, "7767517\n2 2\nInput in0 0 1 in0\nEmbed embed 1 1 in0 out0 0=%d 1=%d 3=%d 18=900\n",
                qwen3_hidden_size, qwen3_vocab_size, qwen3_hidden_size * qwen3_vocab_size)
            < 0)
        return false;
    if (fprintf(proj_param.fp, "7767517\n2 2\nInput in0 0 1 in0\nGemm proj_out 1 1 in0 out0 3=1 5=1 6=1 8=%d 9=%d 10=-1 18=900\n",
                qwen3_vocab_size, qwen3_hidden_size)
            < 0)
        return false;
    if (!gguf.write_tensor_q8_0("token_embd.weight", embed_bin.fp))
        return false;

    if (!tied)
    {
        GGUFFile proj_bin((prefix + ".proj_out.ncnn.bin").c_str(), "wb");
        if (!proj_bin.fp || !gguf.write_tensor_q8_0("output.weight", proj_bin.fp) || !proj_bin.close())
            return false;
    }

    return embed_param.close() && embed_bin.close() && proj_param.close();
}

int main(int argc, char** argv)
{
    if (argc != 4 && argc != 5)
    {
        fprintf(stderr, "Usage: %s model.gguf template.ncnn.param output-prefix [mapping.txt]\n", argv[0]);
        fprintf(stderr, "mapping rows: layer weight_tensor [bias_tensor]\n");
        fprintf(stderr, "without a mapping file supports Qwen3-0.6B Q8_0 with benchmark/models/llm/qwen3_0.6b_decoder.ncnn.param\n");
        return -1;
    }

    GGUFFile model(argv[1], "rb");
    if (!model.fp)
    {
        fprintf(stderr, "could not open GGUF %s\n", argv[1]);
        return -1;
    }

    GGUFReader gguf(model.fp);
    if (!gguf.parse())
    {
        fprintf(stderr, "invalid GGUF v3 file\n");
        return -1;
    }

    ModelWriter decoder;
    std::vector<TensorNames> tensor_names;
    const std::string prefix = argv[3];
    if (decoder.load_param(argv[2]) != 0)
        return -1;

    if (argc == 5)
    {
        for (int i = 1; i < argc; i++)
        {
            if (prefix + ".ncnn.param" == argv[i] || prefix + ".ncnn.bin" == argv[i])
                return -1;
        }
        if (!match_mapping(gguf, decoder, argv[4], tensor_names))
        {
            fprintf(stderr, "invalid GGUF tensor mapping %s\n", argv[4]);
            return -1;
        }
        return write_graph(gguf, decoder, tensor_names, prefix) ? 0 : -1;
    }

    if (!match_qwen3_config(gguf))
    {
        fprintf(stderr, "invalid GGUF v3 or unsupported Qwen3-0.6B configuration\n");
        return -1;
    }

    const bool tied = gguf.tensors.count("output.weight") == 0;
    if (!gguf.match_tensor("token_embd.weight", gguf_tensor_q8_0, qwen3_hidden_size, qwen3_vocab_size)
            || (!tied && !gguf.match_tensor("output.weight", gguf_tensor_q8_0, qwen3_hidden_size, qwen3_vocab_size)))
    {
        fprintf(stderr, "missing or invalid Q8_0 token embedding or output weight\n");
        return -1;
    }
    const size_t expected_tensors = qwen3_layer_count * (7 + 4) + (tied ? 2 : 3);
    if (gguf.tensors.size() != expected_tensors)
    {
        fprintf(stderr, "unexpected Qwen3-0.6B tensor count %zu (expected %zu)\n", gguf.tensors.size(), expected_tensors);
        return -1;
    }

    if (!match_qwen3_decoder(gguf, decoder, tensor_names))
    {
        fprintf(stderr, "decoder template or GGUF tensors do not match Qwen3-0.6B\n");
        return -1;
    }

    const char* suffixes[] = {".decoder.ncnn.param", ".decoder.ncnn.bin", ".embed.ncnn.param", ".embed.ncnn.bin", ".proj_out.ncnn.param", ".proj_out.ncnn.bin"};
    for (int i = 0; i < (tied ? 5 : 6); i++)
    {
        const std::string path = prefix + suffixes[i];
        if (path == argv[1] || path == argv[2])
        {
            fprintf(stderr, "output path %s is already in use by an input file\n", path.c_str());
            return -1;
        }
    }

    if (!write_graph(gguf, decoder, tensor_names, prefix + ".decoder") || !write_embedding_and_output(gguf, prefix, tied))
    {
        fprintf(stderr, "error writing ncnn model for prefix %s\n", prefix.c_str());
        return -1;
    }

    fprintf(stderr, "converted Qwen3-0.6B with %s embedding and output weights\n", tied ? "tied" : "separate");
    fprintf(stderr, "use %s.%s.ncnn.bin with %s.proj_out.ncnn.param\n", prefix.c_str(), tied ? "embed" : "proj_out", prefix.c_str());
    return 0;
}
