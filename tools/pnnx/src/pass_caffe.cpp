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
#include "pass_level3/assign_unique_name.h"
#include "pass_level3/fuse_expression.h"
#include "pass_level3/fuse_op1ton_unpack.h"
#include "pass_level3/fuse_opnto1_tensors.h"
#include "pass_level4/dead_code_elimination.h"
#include "pass_level5/eliminate_dropout.h"
#include "pass_level5/eliminate_noop_expression.h"
#include "pass_level5/eval_expression.h"
#include "pass_level5/fuse_static_batchnorm.h"
#include "pass_level5/fuse_static_conv.h"
#include "pass_level5/fuse_static_convtranspose.h"
#include "pass_level5/fuse_static_embedding.h"
#include "pass_level5/fuse_static_linear.h"
#include "pass_level5/fuse_static_prelu.h"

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

int finish_caffe(Graph& graph, int optlevel)
{
    for (const Operator* op : graph.ops)
    {
        if (op->type.compare(0, 6, "caffe.") != 0)
            continue;

        if (has_caffe_python_helper(op->type))
            continue;

        fprintf(stderr, "caffe layer %s (%s): operator was not converted by level2\n", op->name.c_str(), op->type.c_str());
        return -1;
    }

    // low optimization levels still need executable tensor and expression inputs
    if (optlevel < 1)
    {
        assign_unique_name(graph);
        fuse_opnto1_tensors(graph);
        fuse_op1ton_unpack(graph);
        fuse_expression(graph, {}, "");
        dead_code_elimination(graph);
    }

    if (optlevel < 2)
    {
        // fold scalar subexpressions before expanding tensor operations in ncnn
        eval_expression(graph);
        eliminate_noop_expression(graph);

        // ncnn needs static weights even when level5 optimizations are disabled
        fuse_static_batchnorm(graph);
        fuse_static_conv(graph);
        fuse_static_convtranspose(graph);
        fuse_static_linear(graph);
        fuse_static_embedding(graph);
        fuse_static_prelu(graph);
        eliminate_dropout(graph);
    }

    return 0;
}

} // namespace pnnx
