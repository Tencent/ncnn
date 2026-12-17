// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "eliminate_split.h"

#include <algorithm>
#include <stdio.h>

namespace pnnx {

namespace caffe2pnnx {

void bypass_split(Graph& graph, Operator* op)
{
    Operand* input = op->inputs[0];
    input->remove_consumer(op);
    for (Operand* output : op->outputs)
    {
        for (Operator* consumer : output->consumers)
        {
            std::replace(consumer->inputs.begin(), consumer->inputs.end(), output, input);
            input->consumers.push_back(consumer);
        }
        graph.operands.erase(std::find(graph.operands.begin(), graph.operands.end(), output));
        delete output;
    }
    graph.ops.erase(std::find(graph.ops.begin(), graph.ops.end(), op));
    delete op;
}

int eliminate_split(Graph& graph)
{
    const std::vector<Operator*> ops = graph.ops;
    for (Operator* op : ops)
    {
        if (op->type != "caffe.Split")
            continue;

        if (op->inputs.size() != 1 || op->outputs.empty())
        {
            fprintf(stderr, "caffe layer %s (%s): Split requires one input and at least one output, got %zu and %zu\n", op->name.c_str(), op->type.c_str(), op->inputs.size(), op->outputs.size());
            return -1;
        }

        bypass_split(graph, op);
    }

    return 0;
}

} // namespace caffe2pnnx

} // namespace pnnx
