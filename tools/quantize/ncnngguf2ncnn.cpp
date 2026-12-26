// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

#include <algorithm>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../modelwriter.h"
#include "ncnnllm_quant.h"

static const int gguf_tensor_f32 = 0;
static const int gguf_tensor_f16 = 1;
static const int gguf_tensor_q4_0 = 2;
static const int gguf_tensor_q8_0 = 8;
static const int gguf_tensor_q4_k = 12;
static const int gguf_tensor_q6_k = 14;
static const int gguf_tensor_bf16 = 30;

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

struct GGUFType
{
    uint32_t type;
    int quantize_term;
    int block_size;
    int code_bytes;
    int scale_bytes;
};

static const GGUFType* get_gguf_type(uint32_t type)
{
    static const GGUFType types[] = {
        {gguf_tensor_f32, 0, 1, 4, 0},
        {gguf_tensor_f16, 0, 1, 2, 0},
        {gguf_tensor_bf16, 0, 1, 2, 0},
        {gguf_tensor_q8_0, 900, 32, 32, 2},
        {gguf_tensor_q4_0, 903, 32, 16, 2},
        {gguf_tensor_q4_k, 904, 256, 128, 16},
        {gguf_tensor_q6_k, 905, 256, 192, 18}
    };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++)
    {
        if (types[i].type == type)
            return &types[i];
    }

    return 0;
}

struct GGUFTensor
{
    std::vector<uint64_t> dims;
    uint32_t type;
    const GGUFType* format;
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
    int quantize_term(const std::string& name) const;
    bool match_tensor(const std::string& name, int k, int n) const;
    bool write_tensor_f32(const std::string& name, FILE* out) const;
    bool write_matrix(const std::string& name, FILE* out, const std::string& bias = std::string(), bool tagged_bias = false) const;

private:
    std::map<std::string, GGUFTensor> tensors;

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

    if (name == "general.alignment")
        return type == 4 && read_u32(alignment) && alignment >= 8 && (alignment & (alignment - 1)) == 0;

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
        if (!read_u32(t.type) || !read_u64(t.offset) || t.offset % alignment != 0)
            return false;
        t.format = get_gguf_type(t.type);
        if (!tensors.insert(std::make_pair(name, t)).second)
            return false;
    }

    const int64_t pos = file_tell(fp);
    if (pos < 0)
        return false;
    data_offset = ((uint64_t)pos + alignment - 1) & ~((uint64_t)alignment - 1);
    return data_offset < size;
}

int GGUFReader::quantize_term(const std::string& name) const
{
    std::map<std::string, GGUFTensor>::const_iterator it = tensors.find(name);
    if (it == tensors.end())
        return -1;

    return it->second.format ? it->second.format->quantize_term : -1;
}

bool GGUFReader::match_tensor(const std::string& name, int k, int n) const
{
    std::map<std::string, GGUFTensor>::const_iterator it = tensors.find(name);
    if (it == tensors.end())
        return false;

    const GGUFTensor& t = it->second;
    const uint64_t count = (uint64_t)k * (n ? n : 1);
    if (t.dims.size() != (n ? 2u : 1u) || t.dims[0] != (uint64_t)k
            || (n && t.dims[1] != (uint64_t)n) || t.offset > size - data_offset)
        return false;

    if (!n)
        return t.type == gguf_tensor_f32 && count * 4 <= size - data_offset - t.offset;

    if (!t.format)
    {
        fprintf(stderr, "unsupported gguf tensor %s type %u\n", name.c_str(), t.type);
        return false;
    }
    if (k % t.format->block_size != 0)
        return false;

    const int block_bytes = t.format->code_bytes + t.format->scale_bytes;
    const uint64_t bytes = count / t.format->block_size * block_bytes;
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

// interleave the two halves in k order, convert q4_0 to signed nibbles
static void repack_q4(const unsigned char* ptr, unsigned char* outptr, int half, int mask)
{
    for (int i = 0; i < half / 2; i++)
    {
        const int a = ptr[0];
        const int b = ptr[1];
        outptr[i] = ((a & 15) | (b << 4)) ^ mask;
        outptr[i + half / 2] = ((a >> 4) | (b & 240)) ^ mask;
        ptr += 2;
    }
}

// store scale and minimum next to each other for every 32 weights
static void repack_q4_k_scales(const unsigned char* ptr, unsigned char* outptr)
{
    for (int i = 0; i < 4; i++)
    {
        outptr[i * 2] = ptr[i] & 63;
        outptr[i * 2 + 1] = ptr[i + 4] & 63;
        outptr[i * 2 + 8] = (ptr[i + 8] & 15) | ((ptr[i] >> 6) << 4);
        outptr[i * 2 + 9] = (ptr[i + 8] >> 4) | ((ptr[i + 4] >> 6) << 4);
    }
}

static void repack_q6_k(const unsigned char* ptr, unsigned char* outptr)
{
    const unsigned char* ql = ptr;
    const unsigned char* qh = ptr + 128;
    for (int k = 0; k < 256; k += 4)
    {
        unsigned int v = 0;
        for (int i = 0; i < 4; i++)
        {
            const int l = ql[k / 128 * 64 + k % 64 + i] >> (k / 64 % 2 * 4);
            const int h = qh[k / 128 * 32 + k % 32 + i] >> (k / 32 % 4 * 2);
            const int q = ((l & 15) | ((h & 3) << 4)) ^ 32;
            v |= q << (i * 6);
        }
        outptr[0] = (unsigned char)v;
        outptr[1] = (unsigned char)(v >> 8);
        outptr[2] = (unsigned char)(v >> 16);
        outptr += 3;
    }
}

bool GGUFReader::write_matrix(const std::string& name, FILE* out, const std::string& bias, bool tagged_bias) const
{
    const GGUFTensor& t = tensors.find(name)->second;
    if (!file_seek(fp, (int64_t)(data_offset + t.offset), SEEK_SET))
        return false;

    const GGUFType& format = *t.format;
    const unsigned char padding[4] = {0};
    ncnn::Mat descales;
    std::vector<unsigned char> scales;
    if (format.quantize_term == 0)
    {
        // keep floating-point matrices in their original precision
        const unsigned int tag = t.type == gguf_tensor_f16 ? 0x01306b47 : t.type == gguf_tensor_bf16 ? 0x01348b83 : 0;
        const unsigned char header[4] = {(unsigned char)tag, (unsigned char)(tag >> 8), (unsigned char)(tag >> 16), (unsigned char)(tag >> 24)};
        if (fwrite(header, 1, 4, out) != 4)
            return false;

        uint64_t bytes = t.dims[0] * t.dims[1] * format.code_bytes;
        const size_t pad = (4 - bytes % 4) % 4;
        std::vector<unsigned char> data(65536);
        while (bytes)
        {
            const size_t n = (size_t)std::min(bytes, (uint64_t)data.size());
            if (fread(data.data(), 1, n, fp) != n || fwrite(data.data(), 1, n, out) != n)
                return false;

            bytes -= n;
        }

        if (fwrite(padding, 1, pad, out) != pad)
            return false;
    }
    else
    {
        const int block_size = format.block_size;
        const int code_bytes = format.code_bytes;
        const int scale_bytes = format.scale_bytes;
        const int block_bytes = code_bytes + scale_bytes;
        const size_t blocks = (size_t)(t.dims[0] / block_size * t.dims[1]);
        if (t.type == gguf_tensor_q4_k || t.type == gguf_tensor_q6_k)
        {
            descales.create((int)blocks * (t.type == gguf_tensor_q4_k ? 2 : 1));
            if (descales.empty())
                return false;
            scales.resize(blocks * 16);
        }
        else
        {
            scales.resize(blocks * 2);
        }

        std::vector<unsigned char> packed(1024 * block_bytes);
        std::vector<unsigned char> codes(1024 * code_bytes);
        for (size_t i = 0; i < blocks; i += 1024)
        {
            const size_t n = std::min(blocks - i, (size_t)1024);
            if (fread(packed.data(), block_bytes, n, fp) != n)
                return false;

            for (size_t j = 0; j < n; j++)
            {
                const unsigned char* ptr = packed.data() + j * block_bytes;
                unsigned char* outptr = codes.data() + j * code_bytes;
                const size_t g = i + j;
                if (t.type == gguf_tensor_q4_k)
                {
                    descales[g * 2] = ncnn::float16_to_float32(ptr[0] | (ptr[1] << 8));
                    descales[g * 2 + 1] = ncnn::float16_to_float32(ptr[2] | (ptr[3] << 8));
                    repack_q4_k_scales(ptr + 4, scales.data() + g * 16);
                    for (int k = 0; k < 128; k += 32)
                        repack_q4(ptr + 16 + k, outptr + k, 32, 0);
                }
                else if (t.type == gguf_tensor_q6_k)
                {
                    descales[g] = ncnn::float16_to_float32(ptr[208] | (ptr[209] << 8));
                    memcpy(scales.data() + g * 16, ptr + 192, 16);
                    repack_q6_k(ptr, outptr);
                }
                else
                {
                    memcpy(scales.data() + g * 2, ptr, 2);
                    if (t.type == gguf_tensor_q8_0)
                        memcpy(outptr, ptr + 2, 32);
                    else
                        repack_q4(ptr + 2, outptr, 16, 0x88);
                }
            }
            if (fwrite(codes.data(), code_bytes, n, out) != n)
                return false;
        }
    }

    // gemm stores tagged C and embed stores raw bias
    if (!bias.empty())
    {
        if (tagged_bias && fwrite(padding, 1, 4, out) != 4)
            return false;
        if (!write_tensor_f32(bias, out))
            return false;
    }
    if (!descales.empty())
        fwrite_weight_data_little_endian(descales, out);
    if (scales.empty())
        return true;

    const size_t pad = alignSize(scales.size(), 4) - scales.size();
    return fwrite(scales.data(), 1, scales.size(), out) == scales.size() && fwrite(padding, 1, pad, out) == pad;
}

struct TensorNames
{
    std::string weight;
    std::string bias;
};

static bool match_mapping(const GGUFReader& gguf, const ncnn::Net& net, const char* path, std::vector<TensorNames>& tensor_names)
{
    std::ifstream file(path);
    if (!file)
        return false;

    std::map<std::string, TensorNames> mapping;
    std::string line;
    while (std::getline(file, line))
    {
        strip_quantize_comment(line);
        std::istringstream row(line);
        std::string name;
        if (!(row >> name))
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
        ncnn::Layer* layer = layers[i];
        std::map<std::string, TensorNames>::iterator it = mapping.find(layer->name);
        if (it == mapping.end())
        {
            if (is_weightless_layer(layer))
                continue;

            fprintf(stderr, "missing weight mapping for %s (%s)\n", layer->name.c_str(), layer->type.c_str());
            return false;
        }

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
            if (op->quantize_term || n <= 0 || (int64_t)n * k != op->weight_data_size)
                return false;
            if (op->bias_term)
                bias_size = k;
        }
        else if (layer->type == "RMSNorm")
        {
            const ncnn::RMSNorm* op = (const ncnn::RMSNorm*)layer;
            if (!op->affine)
                return false;
            k = op->affine_size;
            n = 0;
        }
        else
        {
            fprintf(stderr, "unsupported layer %s (%s)\n", layer->name.c_str(), layer->type.c_str());
            return false;
        }

        if (k <= 0 || n > INT_MAX / k
                || !gguf.match_tensor(it->second.weight, k, n)
                || (bias_size ? !gguf.match_tensor(it->second.bias, bias_size, 0) : !it->second.bias.empty()))
        {
            fprintf(stderr, "missing or mismatched tensor for %s\n", layer->name.c_str());
            return false;
        }

        tensor_names[i] = it->second;
        mapping.erase(it);
    }
    return mapping.empty();
}

static bool write_graph(const GGUFReader& gguf, ModelWriter& net, const std::vector<TensorNames>& tensor_names, const char* param_path, const char* bin_path)
{
    for (size_t i = 0; i < net.layers.size(); i++)
    {
        if (tensor_names[i].weight.empty())
            continue;

        ncnn::Layer* layer = net.layers[i];
        if (layer->type == "Gemm")
        {
            ncnn::Gemm* op = (ncnn::Gemm*)layer;
            op->transB = 1;
            op->quantize_term = gguf.quantize_term(tensor_names[i].weight);
        }
        else if (layer->type == "Embed")
        {
            ncnn::Embed* op = (ncnn::Embed*)layer;
            op->quantize_term = gguf.quantize_term(tensor_names[i].weight);
        }
    }

    GGUFFile bin(bin_path, "wb");
    if (!bin.fp || net.save(param_path, 0) != 0)
        return false;

    for (size_t i = 0; i < tensor_names.size(); i++)
    {
        const TensorNames& names = tensor_names[i];
        if (names.weight.empty())
            continue;

        const ncnn::Layer* layer = net.layers[i];
        if (layer->type == "RMSNorm")
        {
            if (!gguf.write_tensor_f32(names.weight, bin.fp))
                return false;
        }
        else if (!gguf.write_matrix(names.weight, bin.fp, names.bias, layer->type == "Gemm"))
            return false;
    }

    return bin.close();
}

int main(int argc, char** argv)
{
    if (argc != 6)
    {
        fprintf(stderr, "Usage: %s [model.gguf] [template.param] [outparam] [outbin] [mapping.txt]\n", argv[0]);
        fprintf(stderr, "mapping rows: layer weight_tensor [bias_tensor]\n");
        return -1;
    }

    const char* outparam = argv[3];
    const char* outbin = argv[4];
    const char* mapping = argv[5];
    if (!check_output_paths(outparam, outbin, argv[1], argv[2], mapping))
        return -1;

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

    ModelWriter net;
    std::vector<TensorNames> tensor_names;
    if (net.load_param(argv[2]) != 0 || net.has_custom_layer)
        return -1;

    if (!match_mapping(gguf, net, mapping, tensor_names))
    {
        fprintf(stderr, "invalid GGUF tensor mapping %s\n", mapping);
        return -1;
    }

    if (!write_graph(gguf, net, tensor_names, outparam, outbin))
    {
        fprintf(stderr, "failed to write %s or %s\n", outparam, outbin);
        return -1;
    }

    return 0;
}
