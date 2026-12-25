// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ANE_MIL_H
#define NCNN_ANE_MIL_H

#include "platform.h"

#include <stddef.h>
#include <string>
#include <vector>

namespace ncnn {

class Layer;
struct AneChildNode;

struct AneTensorShape
{
    int dims; // ncnn dims: 1, 2 or 3
    int w;
    int h;
    int c;

    AneTensorShape(int _dims = 0, int _w = 0, int _h = 1, int _c = 1)
        : dims(_dims), w(_w), h(_h), c(_c)
    {
    }

    bool valid() const
    {
        return dims >= 1 && dims <= 3 && w > 0 && h > 0 && c > 0;
    }
    int milC() const
    {
        return dims == 3 ? c : 1;
    }
    int milH() const
    {
        return dims >= 2 ? h : 1;
    }
    int milW() const
    {
        return w;
    }
    size_t elements() const
    {
        return (size_t)milC() * milH() * milW();
    }

    bool same(const AneTensorShape& o) const
    {
        return dims == o.dims && w == o.w && h == o.h && c == o.c;
    }
};

// Generates MIL 1.3 text and a canonical MILBlob v2 weight file for a topological
// child subgraph. Input/output slot i/j use MIL identifiers "in_<i>" and "out_<j>".
// Returns 0 on success, non-zero if any node or shape is unsupported by MIL lowering.
NCNN_EXPORT int ane_generate_mil(const std::vector<AneChildNode>& nodes,
                                 const std::vector<Layer*>& layers,
                                 int input_count,
                                 const std::vector<int>& input_blobs,
                                 int output_count,
                                 const std::vector<int>& output_blobs,
                                 const std::vector<AneTensorShape>& input_shapes,
                                 std::string& mil_text,
                                 std::vector<uint8_t>& weight_blob,
                                 std::vector<AneTensorShape>& output_shapes);

} // namespace ncnn

#endif // NCNN_ANE_MIL_H
