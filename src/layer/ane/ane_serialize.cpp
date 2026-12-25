// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#include "ane/ane_serialize.h"

#include "datareader.h"

#include <stdio.h>
#include <string.h>

namespace ncnn {

namespace {

struct ParamDictText : public ParamDict
{
    using ParamDict::load_param;
};

std::string fmt_pd_float(float v)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%.9g", (double)v);
    std::string r = buf;
    if (r.find('.') == std::string::npos && r.find('e') == std::string::npos && r.find('E') == std::string::npos)
        r += ".0";
    return r;
}

std::string fmt_pd_int(int v)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%d", v);
    return std::string(buf);
}

} // namespace

static void put_u32(std::vector<uint8_t>& out, uint32_t v)
{
    out.push_back((uint8_t)(v & 0xff));
    out.push_back((uint8_t)((v >> 8) & 0xff));
    out.push_back((uint8_t)((v >> 16) & 0xff));
    out.push_back((uint8_t)((v >> 24) & 0xff));
}

static void put_i32(std::vector<uint8_t>& out, int32_t v)
{
    put_u32(out, (uint32_t)v);
}

struct ByteReader
{
    const uint8_t* p;
    size_t size;
    size_t pos;

    ByteReader(const uint8_t* _p, size_t _size) : p(_p), size(_size), pos(0) {}

    bool read_u32(uint32_t& v)
    {
        if (size - pos < 4) return false;
        const uint8_t* q = p + pos;
        v = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
        pos += 4;
        return true;
    }

    bool read_i32(int32_t& v)
    {
        uint32_t u;
        if (!read_u32(u)) return false;
        memcpy(&v, &u, 4);
        return true;
    }

    bool read_f32(float& v)
    {
        uint32_t u;
        if (!read_u32(u)) return false;
        memcpy(&v, &u, 4);
        return true;
    }

    bool read_bytes(void* dst, size_t n)
    {
        if (size - pos < n) return false;
        if (n) memcpy(dst, p + pos, n);
        pos += n;
        return true;
    }
};

// Programmatic ParamDict::set(id, Mat) always stores type 4 regardless of whether the
// layer treats the array as int32 or float32. Map known float-array params to float
// text so the canonical text form restores the right element interpretation.
static bool param_is_float_array(const std::string& layer_type, int id)
{
    if (id == 10)
    {
        if (layer_type == "Convolution" || layer_type == "ConvolutionDepthWise" || layer_type == "InnerProduct" ||
                layer_type == "Deconvolution" || layer_type == "DeconvolutionDepthWise" ||
                layer_type == "Convolution1D" || layer_type == "ConvolutionDepthWise1D" ||
                layer_type == "Convolution3D" || layer_type == "ConvolutionDepthWise3D" ||
                layer_type == "Deconvolution1D" || layer_type == "DeconvolutionDepthWise1D" ||
                layer_type == "Deconvolution3D" || layer_type == "DeconvolutionDepthWise3D" ||
                layer_type == "DeformableConv2D")
            return true;
    }
    if (id == 1 && layer_type == "Eltwise") return true;
    if (id == 4 && (layer_type == "Requantize" || layer_type == "YoloDetectionOutput")) return true;
    if (layer_type == "PriorBox" && id >= 0 && id <= 2) return true;
    if (layer_type == "YoloV3DetectionOutput" && (id == 4 || id == 6)) return true;
    return false;
}

static void serialize_paramdict(const ParamDict& pd, const std::string& layer_type, std::vector<uint8_t>& out)
{
    // Canonical text form preserves the exact ParamDict type tags (2=int, 3=float,
    // 5=int array, 6=float array, 7=string) when restored via ParamDict::load_param.
    std::string s;
    for (int id = 0; id < NCNN_MAX_PARAM_COUNT; id++)
    {
        const int t = pd.type(id);
        if (t == 0) continue;

        char idbuf[32];
        snprintf(idbuf, sizeof(idbuf), "%d=", id);
        std::string item = idbuf;

        if (t == 2)
        {
            item += fmt_pd_int(pd.get(id, 0));
        }
        else if (t == 1 || t == 3)
        {
            item += fmt_pd_float(pd.get(id, 0.f));
        }
        else if (t == 4 || t == 5 || t == 6)
        {
            Mat m = pd.get(id, Mat());
            const int words = m.w > 0 ? m.w : 0;
            if (words == 0)
            {
                // Legacy -23300-id=0 produces an empty type-4 array.
                snprintf(idbuf, sizeof(idbuf), "-%d=0", (int)(id + 23300));
                item = idbuf;
            }
            else if (t == 6 || (t == 4 && param_is_float_array(layer_type, id)))
            {
                const float* p = (const float*)m.data;
                for (int j = 0; j < words; j++)
                {
                    if (j) item += ",";
                    item += fmt_pd_float(p[j]);
                }
                if (words == 1) item += ",";
            }
            else if (t == 5 || t == 4)
            {
                // Programmatic pd.set(id, Mat) stores type 4; ncnn's array-param
                // convention uses it for integer arrays (axes, slices, ...).
                const int* p = (const int*)m.data;
                for (int j = 0; j < words; j++)
                {
                    if (j) item += ",";
                    item += fmt_pd_int(p[j]);
                }
                if (words == 1) item += ",";
            }
            else
            {
                const float* p = (const float*)m.data;
                for (int j = 0; j < words; j++)
                {
                    if (j) item += ",";
                    item += fmt_pd_float(p[j]);
                }
                if (words == 1) item += ",";
            }
        }
        else if (t == 7)
        {
            item += "\"";
            item += pd.get(id, std::string());
            item += "\"";
        }
        else
        {
            continue;
        }

        s += item;
        s += " ";
    }

    put_u32(out, (uint32_t)s.size());
    out.insert(out.end(), s.begin(), s.end());
}

static bool deserialize_paramdict(ParamDict& pd, ByteReader& r)
{
#if NCNN_STRING
    uint32_t len = 0;
    if (!r.read_u32(len) || len > (1u << 20)) return false;
    std::string s((size_t)len, '\0');
    if (len && !r.read_bytes(&s[0], len)) return false;
    s.push_back('\n');

    const unsigned char* mem = (const unsigned char*)s.data();
    DataReaderFromMemory dr(mem, s.size());
    ParamDictText pdt;
    if (pdt.load_param(dr) != 0) return false;
    pd = pdt;
    return true;
#else
    (void)pd;
    (void)r;
    return false;
#endif
}

static void serialize_node(const AneChildNode& n, std::vector<uint8_t>& out)
{
    put_u32(out, (uint32_t)n.type.size());
    out.insert(out.end(), n.type.begin(), n.type.end());
    put_u32(out, (uint32_t)n.bottoms.size());
    for (size_t j = 0; j < n.bottoms.size(); j++)
        put_u32(out, (uint32_t)n.bottoms[j]);
    put_u32(out, (uint32_t)n.tops.size());
    for (size_t j = 0; j < n.tops.size(); j++)
        put_u32(out, (uint32_t)n.tops[j]);
    serialize_paramdict(n.pd, n.type, out);
}

static bool deserialize_node(AneChildNode& node, ByteReader& r)
{
    uint32_t type_len = 0;
    if (!r.read_u32(type_len) || type_len == 0 || type_len > 256) return false;
    std::string type(type_len, '\0');
    if (!r.read_bytes(&type[0], type_len)) return false;
    node.type = type;

    uint32_t bc = 0, tc = 0;
    if (!r.read_u32(bc) || bc > 1024) return false;
    for (uint32_t j = 0; j < bc; j++)
    {
        uint32_t idx = 0;
        if (!r.read_u32(idx) || idx >= (1u << 30)) return false;
        node.bottoms.push_back((int)idx);
    }
    if (!r.read_u32(tc) || tc > 1024) return false;
    for (uint32_t j = 0; j < tc; j++)
    {
        uint32_t idx = 0;
        if (!r.read_u32(idx) || idx >= (1u << 30)) return false;
        node.tops.push_back((int)idx);
    }

    return deserialize_paramdict(node.pd, r);
}

int ane_serialize_manifest_stages(const std::vector<AneStageDesc>& stages, std::vector<uint8_t>& out)
{
    out.clear();
    if (stages.empty() || stages.size() > 1024) return -1;

    put_u32(out, 0x31584e45u); // "ENX" marker
    put_u32(out, 2); // version
    put_u32(out, (uint32_t)stages.size());

    for (size_t si = 0; si < stages.size(); si++)
    {
        const AneStageDesc& st = stages[si];
        if (st.nodes.empty() || st.nodes.size() > 65535) return -1;
        if (st.input_blobs.size() != st.input_source_stage.size() || st.input_blobs.size() != st.input_source_output.size()) return -1;
        if (st.output_blobs.size() != st.output_external.size()) return -1;
        if (st.input_blobs.size() > 32 || st.output_blobs.size() > 32) return -1;

        put_u32(out, (uint32_t)st.nodes.size());
        for (size_t ni = 0; ni < st.nodes.size(); ni++)
            serialize_node(st.nodes[ni], out);

        put_u32(out, (uint32_t)st.input_blobs.size());
        for (size_t i = 0; i < st.input_blobs.size(); i++)
        {
            const int src_stage = st.input_source_stage[i];
            if (src_stage < -1 || src_stage >= (int)si) return -1;
            put_u32(out, (uint32_t)st.input_blobs[i]);
            put_i32(out, (int32_t)src_stage);
            put_u32(out, (uint32_t)st.input_source_output[i]);
        }

        put_u32(out, (uint32_t)st.output_blobs.size());
        for (size_t j = 0; j < st.output_blobs.size(); j++)
        {
            put_u32(out, (uint32_t)st.output_blobs[j]);
            put_i32(out, (int32_t)st.output_external[j]);
        }
    }

    while (out.size() % 4)
        out.push_back(0);

    return 0;
}

int ane_deserialize_manifest_stages(const uint8_t* data, size_t size, std::vector<AneStageDesc>& stages)
{
    stages.clear();
    if (!data || size < 16) return -1;

    ByteReader r(data, size);
    uint32_t magic = 0, version = 0;
    if (!r.read_u32(magic) || !r.read_u32(version)) return -1;
    if (magic != 0x31584e45u) return -1;

    if (version == 1)
    {
        // Legacy single-stage layout.
        uint32_t node_count = 0, in_count = 0, out_count = 0;
        if (!r.read_u32(node_count) || node_count == 0 || node_count > 65535) return -1;
        if (!r.read_u32(in_count) || in_count > 32) return -1;

        AneStageDesc st;
        for (uint32_t i = 0; i < in_count; i++)
        {
            uint32_t idx = 0;
            if (!r.read_u32(idx) || idx >= (1u << 30)) return -1;
            st.input_blobs.push_back((int)idx);
            st.input_source_stage.push_back(-1);
            st.input_source_output.push_back((int)i);
        }

        if (!r.read_u32(out_count) || out_count > 32) return -1;
        for (uint32_t i = 0; i < out_count; i++)
        {
            uint32_t idx = 0;
            if (!r.read_u32(idx) || idx >= (1u << 30)) return -1;
            st.output_blobs.push_back((int)idx);
            st.output_external.push_back((int)i);
        }

        st.nodes.resize(node_count);
        for (uint32_t i = 0; i < node_count; i++)
        {
            if (!deserialize_node(st.nodes[i], r)) return -1;
        }

        stages.push_back(st);
        return 0;
    }

    if (version != 2) return -1;

    uint32_t stage_count = 0;
    if (!r.read_u32(stage_count) || stage_count == 0 || stage_count > 1024) return -1;

    stages.resize(stage_count);
    for (uint32_t si = 0; si < stage_count; si++)
    {
        AneStageDesc& st = stages[si];
        uint32_t node_count = 0;
        if (!r.read_u32(node_count) || node_count == 0 || node_count > 65535) return -1;

        st.nodes.resize(node_count);
        for (uint32_t ni = 0; ni < node_count; ni++)
        {
            if (!deserialize_node(st.nodes[ni], r)) return -1;
        }

        uint32_t in_count = 0;
        if (!r.read_u32(in_count) || in_count > 32) return -1;
        for (uint32_t i = 0; i < in_count; i++)
        {
            uint32_t local = 0, src_out = 0;
            int32_t src_stage = -1;
            if (!r.read_u32(local) || !r.read_i32(src_stage) || !r.read_u32(src_out)) return -1;
            if (local >= (1u << 30)) return -1;
            if (src_stage < -1 || src_stage >= (int32_t)si) return -1;
            if (src_stage >= 0)
            {
                if (src_out >= stages[(size_t)src_stage].output_blobs.size()) return -1;
            }
            else
            {
                if (src_out >= (1u << 20)) return -1;
            }
            st.input_blobs.push_back((int)local);
            st.input_source_stage.push_back((int)src_stage);
            st.input_source_output.push_back((int)src_out);
        }

        uint32_t out_count = 0;
        if (!r.read_u32(out_count) || out_count > 32) return -1;
        for (uint32_t j = 0; j < out_count; j++)
        {
            uint32_t local = 0;
            int32_t ext = -1;
            if (!r.read_u32(local) || !r.read_i32(ext)) return -1;
            if (local >= (1u << 30)) return -1;
            if (ext < -1 || ext >= (1 << 20)) return -1;
            st.output_blobs.push_back((int)local);
            st.output_external.push_back((int)ext);
        }
    }

    return 0;
}

int ane_serialize_manifest(const std::vector<AneChildNode>& nodes,
                           const std::vector<int>& input_blobs,
                           const std::vector<int>& output_blobs,
                           std::vector<uint8_t>& out)
{
    AneStageDesc st;
    st.nodes = nodes;
    st.input_blobs = input_blobs;
    st.output_blobs = output_blobs;
    for (size_t i = 0; i < input_blobs.size(); i++)
    {
        st.input_source_stage.push_back(-1);
        st.input_source_output.push_back((int)i);
    }
    for (size_t j = 0; j < output_blobs.size(); j++)
        st.output_external.push_back((int)j);

    std::vector<AneStageDesc> stages(1, st);
    return ane_serialize_manifest_stages(stages, out);
}

int ane_deserialize_manifest(const uint8_t* data, size_t size,
                             std::vector<AneChildNode>& nodes,
                             std::vector<int>& input_blobs,
                             std::vector<int>& output_blobs)
{
    std::vector<AneStageDesc> stages;
    int ret = ane_deserialize_manifest_stages(data, size, stages);
    if (ret != 0) return ret;
    if (stages.size() != 1) return -1;

    nodes = stages[0].nodes;
    input_blobs = stages[0].input_blobs;
    output_blobs = stages[0].output_blobs;
    return 0;
}

} // namespace ncnn
