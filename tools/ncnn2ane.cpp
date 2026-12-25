// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <map>
#include <set>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#include "datareader.h"
#include "layer.h"
#include "modelbin.h"
#include "paramdict.h"

#include "ane/ane_serialize.h"

class BufferDataReader : public ncnn::DataReader
{
public:
    BufferDataReader(const uint8_t* data, size_t size)
        : base(data), sz(size), off(0)
    {
    }

    virtual size_t read(void* buf, size_t n) const
    {
        if (off >= sz) return 0;
        if (n > sz - off) n = sz - off;
        if (n) memcpy(buf, base + off, n);
        off += n;
        return n;
    }

    virtual size_t reference(size_t n, const void** buf) const
    {
        if (off >= sz || n > sz - off) return 0;
        *buf = base + off;
        off += n;
        return n;
    }

    size_t tell() const
    {
        return off;
    }

private:
    const uint8_t* base;
    size_t sz;
    mutable size_t off;
};

struct ParamDictText : public ncnn::ParamDict
{
    using ncnn::ParamDict::load_param;
};

struct RawLayer
{
    std::string type;
    std::string name;
    std::string raw_line;
    std::vector<std::string> bottoms;
    std::vector<std::string> tops;
    ncnn::ParamDict pd;
    size_t bin_begin;
    size_t bin_end;
    bool candidate;
};

static std::vector<std::string> split_ws(const std::string& s)
{
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size())
    {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n'))
            i++;
        size_t start = i;
        while (i < s.size() && !(s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n'))
            i++;
        if (i > start) out.push_back(s.substr(start, i - start));
    }
    return out;
}

static bool read_file_bytes(const char* path, std::vector<uint8_t>& out)
{
    out.clear();
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (size < 0)
    {
        fclose(fp);
        return false;
    }
    out.resize((size_t)size);
    size_t nr = size > 0 ? fread(&out[0], 1, (size_t)size, fp) : 0;
    fclose(fp);
    return nr == (size_t)size;
}

static bool is_supported_child_param(const RawLayer& l)
{
    const ncnn::ParamDict& pd = l.pd;
    if (l.type == "Convolution")
    {
        if (pd.get(8, 0) != 0 || pd.get(19, 0) != 0 || pd.get(18, 0.f) != 0.f) return false;
        if (pd.get(4, 0) < 0 || pd.get(14, pd.get(4, 0)) < 0 || pd.get(15, pd.get(4, 0)) < 0 || pd.get(16, pd.get(14, pd.get(4, 0))) < 0) return false;
        return pd.get(9, 0) <= 4;
    }
    if (l.type == "ConvolutionDepthWise")
    {
        if (pd.get(8, 0) != 0 || pd.get(19, 0) != 0 || pd.get(18, 0.f) != 0.f) return false;
        if (pd.get(4, 0) < 0 || pd.get(14, pd.get(4, 0)) < 0 || pd.get(15, pd.get(4, 0)) < 0 || pd.get(16, pd.get(14, pd.get(4, 0))) < 0) return false;
        return pd.get(9, 0) <= 4;
    }
    if (l.type == "Pooling")
    {
        const int ptype = pd.get(0, 0);
        const int pm = pd.get(5, 0); // pad_mode
        if (ptype != 0 && ptype != 1) return false;
        if (pd.get(4, 0) != 0 || pd.get(7, 0) != 0) return false;
        const int pl = pd.get(3, 0);
        const int pr = pd.get(14, pl);
        const int pt = pd.get(13, pl);
        const int pb = pd.get(15, pt);
        if (pl < 0 || pr < 0 || pt < 0 || pb < 0) return false;
        if (pm != 0 && pm != 1) return false;
        if (ptype == 0)
        {
            // ANE compiler rejects max_pool with stride > kernel.
            const int kw = pd.get(1, 0);
            const int kh = pd.get(11, kw);
            const int sw = pd.get(2, 1);
            const int sh = pd.get(12, sw);
            if (sw > kw || sh > kh) return false;
        }
        return true;
    }
    if (l.type == "BinaryOp")
        return pd.get(0, 0) >= 0 && pd.get(0, 0) <= 5 && pd.get(1, 0) >= 0 && pd.get(1, 0) <= 1;
    if (l.type == "Eltwise")
        return pd.get(0, 0) >= 0 && pd.get(0, 0) <= 2 && pd.get(1, ncnn::Mat()).empty();

    if (l.type == "Scale")
        return pd.get(0, 0) > 0;
    if (l.type == "Bias")
        return pd.get(0, 0) > 0;
    if (l.type == "Clip")
        return pd.get(0, -3.4e38f) <= pd.get(1, 3.4e38f);

    if (l.type == "BatchNorm")
        return pd.get(0, 0) > 0 && pd.get(1, 0.001f) >= 0.f;
    if (l.type == "PReLU")
        return pd.get(0, 0) > 0;
    if (l.type == "ELU" || l.type == "SELU" || l.type == "Swish" || l.type == "Mish" || l.type == "HardSwish" || l.type == "HardSigmoid")
        return true;
    if (l.type == "Reshape")
    {
        if (!pd.get(6, std::string()).empty()) return false;
        if (pd.get(12, 233) != 233 || pd.get(13, 233) != 233) return false;
        if (pd.get(0, -233) == -233) return false;  // ndim 0
        if (pd.get(11, -233) != -233) return false; // ndim 4 unsupported
        return true;
    }
    if (l.type == "Permute")
        return pd.get(0, 0) >= 0 && pd.get(0, 0) <= 5;
    if (l.type == "Squeeze")
    {
        ncnn::Mat axes = pd.get(3, ncnn::Mat());
        return axes.w <= 4;
    }
    if (l.type == "ExpandDims")
    {
        ncnn::Mat axes = pd.get(3, ncnn::Mat());
        return axes.w >= 1 && axes.w <= 3;
    }
    if (l.type == "Padding")
    {
        if (pd.get(6, 0) != 0) return false;
        const int type = pd.get(4, 0);
        if (type < 0 || type > 2) return false;
        return pd.get(0, 0) >= 0 && pd.get(1, 0) >= 0 && pd.get(2, 0) >= 0 && pd.get(3, 0) >= 0 && pd.get(7, 0) >= 0 && pd.get(8, 0) >= 0;
    }
    if (l.type == "Crop")
    {
        if (!pd.get(19, std::string()).empty() || !pd.get(20, std::string()).empty() || !pd.get(21, std::string()).empty()) return false;
        return l.bottoms.size() == 1;
    }
    if (l.type == "Slice")
    {
        const int axis = pd.get(1, 0);
        if (axis < -3 || axis > 2) return false;
        ncnn::Mat slices = pd.get(0, ncnn::Mat());
        ncnn::Mat indices = pd.get(2, ncnn::Mat());
        return !slices.empty() || !indices.empty();
    }
    if (l.type == "Interp")
    {
        const int rt = pd.get(0, 0);
        if (rt != 1 && rt != 2) return false;
        if (pd.get(5, 0) != 0) return false;
        if (!pd.get(9, std::string()).empty()) return false;
        return true;
    }
    if (l.type == "MatMul")
        return l.bottoms.size() == 2 && (pd.get(0, 0) == 0 || pd.get(0, 0) == 1);
    if (l.type == "PixelShuffle")
    {
        const int r = pd.get(0, 1);
        const int mode = pd.get(1, 0);
        return r >= 1 && (mode == 0 || mode == 1);
    }
    if (l.type == "ShuffleChannel")
        return pd.get(0, 1) > 0;
    if (l.type == "InstanceNorm")
        return pd.get(0, 0) > 0 && pd.get(1, 0.001f) >= 0.f;
    if (l.type == "Reduction")
    {
        const int op = pd.get(0, 0);
        if (op < 0 || op > 10) return false;
        ncnn::Mat axes = pd.get(3, ncnn::Mat());
        if (pd.get(5, 0) == 0 && !axes.empty()) return false;
        return true;
    }

    return l.type == "ReLU" || l.type == "InnerProduct" || l.type == "Flatten" || l.type == "Sigmoid" || l.type == "TanH" || l.type == "GELU" || l.type == "Softmax" || l.type == "Concat";
}

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        fprintf(stderr, "usage: %s [inparam] [inbin] [outparam] [outbin] [min_nodes=2] [max_nodes=128] [max_span=1024] [max_stage_nodes=0]\n", argv[0]);
        return -1;
    }

    const char* inparam = argv[1];
    const char* inbin = argv[2];
    const char* outparam = argv[3];
    const char* outbin = argv[4];
    const int min_nodes = argc > 5 ? atoi(argv[5]) : 2;
    const int max_nodes = argc > 6 ? atoi(argv[6]) : 128;
    const int max_span = argc > 7 ? atoi(argv[7]) : 1024;
    const int max_stage_nodes = argc > 8 ? atoi(argv[8]) : 0;

    FILE* fp = fopen(inparam, "r");
    if (!fp)
    {
        fprintf(stderr, "failed to open %s\n", inparam);
        return -1;
    }

    char linebuf[8192];
    std::string magic_line;
    if (!fgets(linebuf, sizeof(linebuf), fp))
    {
        fclose(fp);
        return -1;
    }
    magic_line = linebuf;
    if (atoi(magic_line.c_str()) != 7767517)
    {
        fprintf(stderr, "invalid param magic in %s\n", inparam);
        fclose(fp);
        return -1;
    }

    std::string count_line;
    if (!fgets(linebuf, sizeof(linebuf), fp))
    {
        fclose(fp);
        return -1;
    }
    count_line = linebuf;

    std::vector<RawLayer> layers;
    while (fgets(linebuf, sizeof(linebuf), fp))
    {
        std::string raw(linebuf);
        std::vector<std::string> toks = split_ws(raw);
        if (toks.empty()) continue;

        RawLayer rl;
        rl.type = toks[0];
        rl.name = toks.size() > 1 ? toks[1] : "";
        rl.raw_line = raw;
        if (!rl.raw_line.empty() && rl.raw_line[rl.raw_line.size() - 1] != '\n')
            rl.raw_line += "\n";

        if (toks.size() < 4)
        {
            fprintf(stderr, "malformed layer line: %s\n", raw.c_str());
            fclose(fp);
            return -1;
        }
        const int nb = atoi(toks[2].c_str());
        const int nt = atoi(toks[3].c_str());
        if (nb < 0 || nt < 0 || (int)toks.size() < 4 + nb + nt)
        {
            fprintf(stderr, "invalid bottom/top count at layer %s\n", rl.name.c_str());
            fclose(fp);
            return -1;
        }
        for (int j = 0; j < nb; j++) rl.bottoms.push_back(toks[4 + j]);
        for (int j = 0; j < nt; j++) rl.tops.push_back(toks[4 + nb + j]);

        if (4 + nb + nt < (int)toks.size())
        {
            std::string tail;
            for (size_t k = (size_t)(4 + nb + nt); k < toks.size(); k++)
            {
                if (!tail.empty()) tail += " ";
                tail += toks[k];
            }
            tail += "\n";
            const unsigned char* mem = (const unsigned char*)tail.data();
            ncnn::DataReaderFromMemory dr(mem, tail.size());
            ParamDictText pdt;
            if (pdt.load_param(dr) != 0)
            {
                fprintf(stderr, "failed to parse params for layer %s\n", rl.name.c_str());
                fclose(fp);
                return -1;
            }
            rl.pd = pdt;
        }

        layers.push_back(rl);
    }
    fclose(fp);

    std::vector<uint8_t> bin_data;
    const bool has_bin = strcmp(inbin, "null") != 0;
    if (has_bin && !read_file_bytes(inbin, bin_data))
    {
        fprintf(stderr, "failed to read %s\n", inbin);
        return -1;
    }

    // Measure exact raw .bin byte consumption of each layer in stream order.
    {
        BufferDataReader dr(bin_data.empty() ? (const uint8_t*)0 : &bin_data[0], bin_data.size());
        ncnn::ModelBinFromDataReader mb(dr);
        for (size_t i = 0; i < layers.size(); i++)
        {
            layers[i].bin_begin = dr.tell();
            ncnn::Layer* l = ncnn::create_layer_naive(layers[i].type.c_str());
            if (!l)
            {
                fprintf(stderr, "create_layer_naive(%s) failed at layer %s\n", layers[i].type.c_str(), layers[i].name.c_str());
                return -1;
            }
            if (l->load_param(layers[i].pd) != 0)
            {
                fprintf(stderr, "layer %s load_param failed\n", layers[i].name.c_str());
                delete l;
                return -1;
            }
            if (l->load_model(mb) != 0)
            {
                fprintf(stderr, "layer %s load_model failed (truncated bin?)\n", layers[i].name.c_str());
                delete l;
                return -1;
            }
            layers[i].bin_end = dr.tell();
            delete l;

            layers[i].candidate = is_supported_child_param(layers[i]);
            if (!layers[i].candidate && layers[i].type == "AneGraph")
            {
                fprintf(stderr, "input already contains AneGraph layers; run ncnn2ane on the original param\n");
                return -1;
            }
        }
    }

    // Graph metadata: producers and consumers by blob name.
    std::map<std::string, int> producer;
    std::map<std::string, std::vector<int> > consumers;
    for (size_t i = 0; i < layers.size(); i++)
    {
        for (size_t j = 0; j < layers[i].bottoms.size(); j++)
            consumers[layers[i].bottoms[j]].push_back((int)i);
        for (size_t j = 0; j < layers[i].tops.size(); j++)
            producer[layers[i].tops[j]] = (int)i;
    }

    // Greedy sequential grouping with external-input locality check (Condition A).
    // Split layers are absorbed as zero-cost pass-through aliases when their input is produced
    // inside the current group, allowing residual blocks to stay in one AneGraph.
    struct Group
    {
        std::vector<int> layers; // ascending member layer indices (candidate nodes + absorbed splits)
        std::vector<int> nodes;  // candidate layer indices
    };
    std::vector<Group> groups;
    std::vector<int> group_of_layer(layers.size(), -1);

    auto can_add = [&](const std::vector<int>& cur_layers, const std::vector<int>& cur_nodes, int idx, bool is_candidate) -> bool {
        if (is_candidate && (int)cur_nodes.size() + 1 > max_nodes) return false;
        const int lo = cur_layers.empty() ? idx : cur_layers[0];
        if (idx - lo > max_span) return false;

        std::set<int> members(cur_layers.begin(), cur_layers.end());
        std::set<int> prev_members(cur_layers.begin(), cur_layers.end());
        members.insert(idx);

        if (!is_candidate)
        {
            // Only absorb Split when its input blob is produced inside the current group.
            if (layers[idx].type != "Split" || layers[idx].bottoms.size() != 1) return false;
            std::map<std::string, int>::iterator pit = producer.find(layers[idx].bottoms[0]);
            if (pit == producer.end() || !prev_members.count(pit->second)) return false;
        }

        std::set<std::string> internal_tops;
        for (std::set<int>::iterator it = members.begin(); it != members.end(); ++it)
            for (size_t k = 0; k < layers[*it].tops.size(); k++)
                internal_tops.insert(layers[*it].tops[k]);

        std::set<std::string> ext_in_seen;
        for (std::set<int>::iterator it = members.begin(); it != members.end(); ++it)
        {
            for (size_t k = 0; k < layers[*it].bottoms.size(); k++)
            {
                const std::string& b = layers[*it].bottoms[k];
                if (internal_tops.count(b)) continue;
                std::map<std::string, int>::iterator pit = producer.find(b);
                if (pit == producer.end()) return false;
                if (pit->second >= lo) return false; // external input produced after group start
                ext_in_seen.insert(b);
            }
        }
        if (ext_in_seen.empty() || ext_in_seen.size() > 32) return false;

        std::set<std::string> ext_out_seen;
        for (std::set<int>::iterator it = members.begin(); it != members.end(); ++it)
        {
            for (size_t k = 0; k < layers[*it].tops.size(); k++)
            {
                const std::string& t = layers[*it].tops[k];
                const std::vector<int>& cs = consumers[t];
                bool ext = cs.empty();
                for (size_t c = 0; c < cs.size(); c++)
                    if (!members.count(cs[c]))
                    {
                        ext = true;
                        break;
                    }
                if (ext) ext_out_seen.insert(t);
            }
        }
        if (ext_out_seen.empty() || ext_out_seen.size() > 32) return false;
        return true;
    };

    std::vector<int> cur_layers;
    std::vector<int> cur_nodes;
    auto flush_group = [&]() {
        if ((int)cur_nodes.size() >= min_nodes)
        {
            int gid = (int)groups.size();
            Group g;
            g.layers = cur_layers;
            g.nodes = cur_nodes;
            for (size_t k = 0; k < cur_layers.size(); k++) group_of_layer[cur_layers[k]] = gid;
            groups.push_back(g);
        }
        cur_layers.clear();
        cur_nodes.clear();
    };

    for (size_t i = 0; i < layers.size(); i++)
    {
        const int li = (int)i;
        if (layers[i].candidate)
        {
            if (can_add(cur_layers, cur_nodes, li, true))
            {
                cur_layers.push_back(li);
                cur_nodes.push_back(li);
            }
            else
            {
                flush_group();
                cur_layers.push_back(li);
                cur_nodes.push_back(li);
            }
        }
        else if (layers[i].type == "Split")
        {
            if (!cur_layers.empty() && can_add(cur_layers, cur_nodes, li, false))
                cur_layers.push_back(li);
            else
                flush_group(); // leave Split outside as a regular outer layer
        }
        else
        {
            flush_group();
        }
    }
    flush_group();

    // Build output param lines and bin chunks in layer order.
    std::vector<std::string> out_lines;
    std::vector<uint8_t> out_bin;
    std::set<std::string> used_blob_names;
    int fused_layer_count = 0;
    int total_stage_count = 0;

    for (size_t i = 0; i < layers.size(); i++)
    {
        const int gid = group_of_layer[i];
        if (gid < 0)
        {
            out_lines.push_back(layers[i].raw_line);
            for (size_t k = 0; k < layers[i].bottoms.size(); k++) used_blob_names.insert(layers[i].bottoms[k]);
            for (size_t k = 0; k < layers[i].tops.size(); k++) used_blob_names.insert(layers[i].tops[k]);
            out_bin.insert(out_bin.end(), bin_data.begin() + layers[i].bin_begin, bin_data.begin() + layers[i].bin_end);
            continue;
        }

        const Group& grp = groups[gid];
        if (i != (size_t)grp.layers[0])
            continue; // emitted by the first member of this group

        std::set<std::string> internal_tops;
        for (size_t k = 0; k < grp.layers.size(); k++)
            for (size_t t = 0; t < layers[grp.layers[k]].tops.size(); t++)
                internal_tops.insert(layers[grp.layers[k]].tops[t]);

        std::vector<std::string> ext_bottoms;
        std::set<std::string> ext_bottom_seen;
        std::vector<std::string> ext_tops;
        std::set<std::string> ext_top_seen;

        for (size_t k = 0; k < grp.layers.size(); k++)
        {
            const RawLayer& l = layers[grp.layers[k]];
            for (size_t j = 0; j < l.bottoms.size(); j++)
            {
                const std::string& b = l.bottoms[j];
                if (!internal_tops.count(b) && ext_bottom_seen.insert(b).second)
                    ext_bottoms.push_back(b);
            }
        }

        for (size_t k = 0; k < grp.layers.size(); k++)
        {
            const RawLayer& l = layers[grp.layers[k]];
            for (size_t j = 0; j < l.tops.size(); j++)
            {
                const std::string& t = l.tops[j];
                const std::vector<int>& cs = consumers[t];
                bool is_ext = cs.empty();
                for (size_t c = 0; c < cs.size(); c++)
                    if (group_of_layer[cs[c]] != gid)
                    {
                        is_ext = true;
                        break;
                    }
                if (is_ext && ext_top_seen.insert(t).second)
                    ext_tops.push_back(t);
            }
        }

        // Group-local blob numbering: external inputs 0..n_in-1, node tops after that.
        // Absorbed Split tops alias their input blob id.
        std::map<std::string, int> local_idx;
        int next_local = 0;
        const int n_in = (int)ext_bottoms.size();
        for (int j = 0; j < n_in; j++)
            local_idx[ext_bottoms[j]] = next_local++;

        std::vector<ncnn::AneChildNode> nodes;
        std::vector<int> blob_producer_node(next_local, -1);
        for (size_t k = 0; k < grp.layers.size(); k++)
        {
            const RawLayer& l = layers[grp.layers[k]];
            if (l.type == "Split")
            {
                if (l.bottoms.size() != 1)
                {
                    fprintf(stderr, "malformed Split in group %d\n", gid);
                    return -1;
                }
                std::map<std::string, int>::const_iterator bit = local_idx.find(l.bottoms[0]);
                if (bit == local_idx.end())
                {
                    fprintf(stderr, "internal error: unmapped Split input in group %d\n", gid);
                    return -1;
                }
                const int src_id = bit->second;
                for (size_t j = 0; j < l.tops.size(); j++)
                    local_idx[l.tops[j]] = src_id;
                continue;
            }

            ncnn::AneChildNode cn;
            cn.type = l.type;
            cn.pd = l.pd;
            for (size_t j = 0; j < l.bottoms.size(); j++)
            {
                std::map<std::string, int>::const_iterator it = local_idx.find(l.bottoms[j]);
                if (it == local_idx.end())
                {
                    fprintf(stderr, "internal error: unmapped input blob %s in group %d\n", l.bottoms[j].c_str(), gid);
                    return -1;
                }
                cn.bottoms.push_back(it->second);
            }
            const int node_index = (int)nodes.size();
            for (size_t j = 0; j < l.tops.size(); j++)
            {
                const int id = next_local++;
                local_idx[l.tops[j]] = id;
                cn.tops.push_back(id);
                blob_producer_node.resize((size_t)next_local, -1);
                blob_producer_node[(size_t)id] = node_index;
            }
            nodes.push_back(cn);
        }

        std::vector<int> output_blobs_local;
        for (size_t j = 0; j < ext_tops.size(); j++)
        {
            std::map<std::string, int>::const_iterator it = local_idx.find(ext_tops[j]);
            if (it == local_idx.end())
            {
                fprintf(stderr, "internal error: unmapped output blob %s in group %d\n", ext_tops[j].c_str(), gid);
                return -1;
            }
            output_blobs_local.push_back(it->second);
        }

        // Split the group into stages of at most max_stage_nodes nodes. A stage input is either
        // an external group input or a previous stage output (linked via ane_evaluate_linked).
        const int node_count = (int)nodes.size();
        std::map<int, std::vector<int> > blob_to_ext_outputs;
        for (size_t j = 0; j < output_blobs_local.size(); j++)
            blob_to_ext_outputs[output_blobs_local[j]].push_back((int)j);

        int stage_size = (max_stage_nodes > 0 && max_stage_nodes < node_count) ? max_stage_nodes : node_count;
        std::vector<ncnn::AneStageDesc> stage_descs;

        for (int attempt = 0; attempt < 2; attempt++)
        {
            stage_descs.clear();
            const int stage_count = (node_count + stage_size - 1) / stage_size;
            bool valid = true;

            std::vector<int> blob_stage((size_t)next_local, -1);
            for (int b = 0; b < next_local; b++)
            {
                const int pn = blob_producer_node[(size_t)b];
                if (pn >= 0) blob_stage[(size_t)b] = pn / stage_size;
            }

            std::vector<int> blob_consumed_later((size_t)next_local, 0);
            for (int k = 0; k < node_count; k++)
            {
                const int cs = k / stage_size;
                for (size_t j = 0; j < nodes[k].bottoms.size(); j++)
                {
                    const int b = nodes[k].bottoms[j];
                    if (b < n_in) continue;
                    const int ps = blob_stage[(size_t)b];
                    if (ps >= 0 && ps < cs) blob_consumed_later[(size_t)b] = 1;
                }
            }

            std::vector<std::vector<int> > stage_out_group_blob((size_t)stage_count);
            std::vector<std::vector<int> > stage_out_external((size_t)stage_count);
            std::vector<std::map<int, int> > stage_out_entry_of_blob((size_t)stage_count);

            for (int s = 0; s < stage_count && valid; s++)
            {
                const int k0 = s * stage_size;
                const int k1 = std::min(node_count, k0 + stage_size);
                for (int k = k0; k < k1; k++)
                {
                    for (size_t j = 0; j < nodes[k].tops.size(); j++)
                    {
                        const int b = nodes[k].tops[j];
                        const bool needed_by_later = blob_consumed_later[(size_t)b] != 0;
                        std::map<int, std::vector<int> >::const_iterator eit = blob_to_ext_outputs.find(b);
                        const bool is_ext = (eit != blob_to_ext_outputs.end());
                        if (!needed_by_later && !is_ext) continue;

                        if (is_ext)
                        {
                            for (size_t q = 0; q < eit->second.size(); q++)
                            {
                                const int entry_idx = (int)stage_out_group_blob[(size_t)s].size();
                                stage_out_group_blob[(size_t)s].push_back(b);
                                stage_out_external[(size_t)s].push_back(eit->second[q]);
                                if (stage_out_entry_of_blob[(size_t)s].find(b) == stage_out_entry_of_blob[(size_t)s].end())
                                    stage_out_entry_of_blob[(size_t)s][b] = entry_idx;
                            }
                        }
                        else
                        {
                            const int entry_idx = (int)stage_out_group_blob[(size_t)s].size();
                            stage_out_group_blob[(size_t)s].push_back(b);
                            stage_out_external[(size_t)s].push_back(-1);
                            stage_out_entry_of_blob[(size_t)s][b] = entry_idx;
                        }
                    }
                }
                if (stage_out_group_blob[(size_t)s].empty())
                    valid = false;
            }

            if (!valid)
            {
                // Degenerate split (a stage with no outputs); retry as a single stage.
                if (attempt == 0 && stage_size < node_count)
                {
                    stage_size = node_count;
                    continue;
                }
                break;
            }

            stage_descs.resize((size_t)stage_count);
            for (int s = 0; s < stage_count && valid; s++)
            {
                const int k0 = s * stage_size;
                const int k1 = std::min(node_count, k0 + stage_size);
                ncnn::AneStageDesc& sd = stage_descs[(size_t)s];

                std::map<int, int> group_to_stage_input;
                std::map<int, int> group_to_stage_local;
                int next_stage_local = 0;

                for (int k = k0; k < k1; k++)
                {
                    for (size_t j = 0; j < nodes[k].bottoms.size(); j++)
                    {
                        const int b = nodes[k].bottoms[j];
                        bool produced_in_stage = false;
                        if (b >= n_in)
                        {
                            const int pn = blob_producer_node[(size_t)b];
                            if (pn >= k0 && pn < k1) produced_in_stage = true;
                        }
                        if (produced_in_stage) continue;
                        if (group_to_stage_input.find(b) != group_to_stage_input.end()) continue;

                        const int local_in = next_stage_local++;
                        group_to_stage_input[b] = local_in;
                        sd.input_blobs.push_back(local_in);
                        if (b < n_in)
                        {
                            sd.input_source_stage.push_back(-1);
                            sd.input_source_output.push_back(b);
                        }
                        else
                        {
                            const int ps = blob_stage[(size_t)b];
                            std::map<int, int>::const_iterator eit = stage_out_entry_of_blob[(size_t)ps].find(b);
                            if (ps < 0 || ps >= s || eit == stage_out_entry_of_blob[(size_t)ps].end())
                            {
                                valid = false;
                                break;
                            }
                            sd.input_source_stage.push_back(ps);
                            sd.input_source_output.push_back(eit->second);
                        }
                    }
                    if (!valid) break;
                }
                if (!valid) break;

                for (int k = k0; k < k1; k++)
                {
                    ncnn::AneChildNode outn;
                    outn.type = nodes[k].type;
                    outn.pd = nodes[k].pd;
                    for (size_t j = 0; j < nodes[k].bottoms.size(); j++)
                    {
                        const int b = nodes[k].bottoms[j];
                        std::map<int, int>::const_iterator it = group_to_stage_local.find(b);
                        if (it != group_to_stage_local.end())
                        {
                            outn.bottoms.push_back(it->second);
                        }
                        else
                        {
                            std::map<int, int>::const_iterator iit = group_to_stage_input.find(b);
                            if (iit == group_to_stage_input.end())
                            {
                                valid = false;
                                break;
                            }
                            outn.bottoms.push_back(iit->second);
                        }
                    }
                    if (!valid) break;
                    for (size_t j = 0; j < nodes[k].tops.size(); j++)
                    {
                        const int t = nodes[k].tops[j];
                        const int local = next_stage_local++;
                        group_to_stage_local[t] = local;
                        outn.tops.push_back(local);
                    }
                    sd.nodes.push_back(outn);
                }
                if (!valid) break;

                for (size_t e = 0; e < stage_out_group_blob[(size_t)s].size(); e++)
                {
                    const int b = stage_out_group_blob[(size_t)s][e];
                    std::map<int, int>::const_iterator it = group_to_stage_local.find(b);
                    if (it == group_to_stage_local.end())
                    {
                        valid = false;
                        break;
                    }
                    sd.output_blobs.push_back(it->second);
                    sd.output_external.push_back(stage_out_external[(size_t)s][e]);
                }
                if (!valid) break;
            }

            if (valid) break;
        }

        if (stage_descs.empty())
        {
            fprintf(stderr, "internal error: failed to build stages for group %d\n", gid);
            return -1;
        }

        std::vector<uint8_t> manifest;
        if (ane_serialize_manifest_stages(stage_descs, manifest) != 0)
        {
            fprintf(stderr, "internal error: failed to serialize manifest for group %d\n", gid);
            return -1;
        }

        std::string gname = "ane_group_" + std::to_string(gid);
        char hdr[512];
        snprintf(hdr, sizeof(hdr), "AneGraph %s %d %zu", gname.c_str(), n_in, ext_tops.size());
        std::string line = hdr;
        for (int j = 0; j < n_in; j++) line += " " + ext_bottoms[j];
        for (size_t j = 0; j < ext_tops.size(); j++) line += " " + ext_tops[j];
        line += " 0=1 1=" + std::to_string(manifest.size()) + "\n";
        out_lines.push_back(line);

        for (int j = 0; j < n_in; j++) used_blob_names.insert(ext_bottoms[j]);
        for (size_t j = 0; j < ext_tops.size(); j++) used_blob_names.insert(ext_tops[j]);

        out_bin.insert(out_bin.end(), manifest.begin(), manifest.end());
        for (size_t k = 0; k < grp.layers.size(); k++)
        {
            const RawLayer& l = layers[grp.layers[k]];
            out_bin.insert(out_bin.end(), bin_data.begin() + l.bin_begin, bin_data.begin() + l.bin_end);
        }

        fused_layer_count += (int)grp.nodes.size();
        total_stage_count += (int)stage_descs.size();
        fprintf(stderr, "AneGraph %s: fused %zu layers (%s) -> %d inputs, %zu outputs, %zu stage(s), manifest %zu bytes\n",
                gname.c_str(), grp.nodes.size(), layers[grp.nodes[0]].name.c_str(), n_in, ext_tops.size(),
                stage_descs.size(), manifest.size());
    }

    FILE* pp = fopen(outparam, "w");
    if (!pp)
    {
        fprintf(stderr, "cannot open %s for writing\n", outparam);
        return -1;
    }
    fprintf(pp, "7767517\n%zu %zu\n", out_lines.size(), used_blob_names.size());
    for (size_t i = 0; i < out_lines.size(); i++)
        fputs(out_lines[i].c_str(), pp);
    fclose(pp);

    FILE* bp = fopen(outbin, "wb");
    if (!bp)
    {
        fprintf(stderr, "cannot open %s for writing\n", outbin);
        return -1;
    }
    if (!out_bin.empty() && fwrite(&out_bin[0], 1, out_bin.size(), bp) != out_bin.size())
    {
        fprintf(stderr, "failed writing %s\n", outbin);
        fclose(bp);
        return -1;
    }
    fclose(bp);

    fprintf(stderr, "ncnn2ane: %zu layers -> %zu layers (%zu groups, %d stages, %d layers offloaded)\n",
            layers.size(), out_lines.size(), groups.size(), total_stage_count, fused_layer_count);
    return 0;
}
