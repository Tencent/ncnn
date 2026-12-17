// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_caffe.h"

#include "caffe_python.h"

#include "pass_caffe/eliminate_split.h"
#include "pass_caffe/lower_bnll.h"
#include "pass_caffe/lower_exp_log.h"
#include "pass_caffe/lower_power.h"
#include "pass_caffe/lower_threshold.h"
#include "pass_caffe/prepare_embed.h"
#include "pass_caffe/prepare_graph.h"
#include "pass_level3.h"
#include "pass_level4.h"

namespace pnnx {

int pass_caffe(Graph& graph)
{
    if (caffe2pnnx::eliminate_split(graph) != 0)
        return -1;

    if (caffe2pnnx::prepare_embed_indices(graph) != 0)
        return -1;

    if (caffe2pnnx::prepare_graph(graph) != 0)
        return -1;

    caffe2pnnx::lower_exp_log(graph);
    caffe2pnnx::lower_threshold(graph);
    caffe2pnnx::lower_bnll(graph);
    caffe2pnnx::lower_power(graph);
    return 0;
}

int prepare_caffe_export(Graph& graph, int optlevel, bool& export_onnx)
{
    for (const Operator* op : graph.ops)
    {
        if (op->type.compare(0, 6, "caffe.") != 0)
            continue;

        if (has_caffe_python_helper(op->type))
        {
            export_onnx = false;
            continue;
        }

        fprintf(stderr, "caffe layer %s (%s): operator was not converted by level2\n", op->name.c_str(), op->type.c_str());
        return -1;
    }

    if (!export_onnx)
        fprintf(stderr, "Caffe extension operators are not supported by ONNX export, skip saving onnx\n");

    // lower tensor lists and arithmetic expressions even at optlevel 0
    if (optlevel < 1)
    {
        pass_level3(graph, {}, "");
        pass_level4(graph);
    }

    return 0;
}

} // namespace pnnx
