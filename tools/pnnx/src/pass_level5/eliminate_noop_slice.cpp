// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "eliminate_noop_slice.h"

#include <limits.h>
#include <algorithm>
#include "pass_level2.h"

namespace pnnx {

void eliminate_noop_slice(Graph& graph)
{
    // A traced tensor_split may keep its index list as a shared expression.
    // Only bypass a full static first slice when the empty tail is unused.
    for (Operator* unpack : graph.ops)
    {
        if (unpack->type != "prim::ListUnpack" || unpack->inputs.size() != 1 || unpack->outputs.size() != 2 || !unpack->outputs[1]->consumers.empty())
            continue;
        Operator* split = unpack->inputs[0]->producer;
        if (!split || split->type != "aten::tensor_split" || split->inputs.size() != 3)
            continue;
        Operand* in = split->inputs[0];
        Operand* out = unpack->outputs[0];
        if (in->shape.empty() || in->shape != out->shape || std::any_of(in->shape.begin(), in->shape.end(), [](int d) { return d < 0; }))
            continue;
        Operator* indices = split->inputs[1]->producer;
        Operator* axis = split->inputs[2]->producer;
        if (!indices || indices->type != "pnnx.Expression" || !indices->inputs.empty() || !indices->has_param("expr"))
            continue;
        if (!axis || axis->type != "pnnx.Expression" || !axis->inputs.empty() || !axis->has_param("expr"))
            continue;

        const int rank = (int)in->shape.size();
        bool full = false;
        for (int d = 0; d < rank; d++)
        {
            if (axis->params.at("expr") == std::to_string(d) || axis->params.at("expr") == std::to_string(d - rank))
            {
                full = indices->params.at("expr") == "[" + std::to_string(in->shape[d]) + "]";
                break;
            }
        }
        if (!full)
            continue;

        for (Operator* consumer : out->consumers)
        {
            std::replace(consumer->inputs.begin(), consumer->inputs.end(), out, in);
            in->consumers.push_back(consumer);
        }
        out->consumers.clear();
    }

    while (1)
    {
        bool matched = false;

        for (size_t i = 0; i < graph.ops.size(); i++)
        {
            Operator* op = graph.ops[i];

            if (op->type != "Tensor.slice")
                continue;

            if (op->inputs.size() != 1)
                continue;

            // Equal unknown dimensions do not prove equal extents. For example,
            // slicing [1:] changes a data-dependent dimension from u to u - 1.
            if (!op->inputs[0]->shape.empty() && op->inputs[0]->shape == op->outputs[0]->shape
                    && std::find(op->inputs[0]->shape.begin(), op->inputs[0]->shape.end(), -1) == op->inputs[0]->shape.end())
            {
                matched = true;
            }

            if (op->has_param("start") && op->has_param("end") && op->has_param("step"))
            {
                int start = op->params.at("start").i;
                int end = op->params.at("end").i;
                int step = op->params.at("step").i;

                if (start == 0 && end == INT_MAX && step == 1)
                {
                    // delete noop-like slice
                    matched = true;
                }
            }

            if (matched)
            {
                for (auto& x : op->inputs)
                {
                    x->remove_consumer(op);
                }

                Operand* slice_out = op->outputs[0];

                for (auto& x : slice_out->consumers)
                {
                    for (size_t j = 0; j < x->inputs.size(); j++)
                    {
                        if (x->inputs[j] == slice_out)
                            x->inputs[j] = op->inputs[0];
                    }

                    op->inputs[0]->consumers.push_back(x);
                }

                op->inputs[0]->name = slice_out->name;

                slice_out->producer = 0;
                slice_out->consumers.clear();

                graph.operands.erase(std::find(graph.operands.begin(), graph.operands.end(), slice_out));
                delete slice_out;

                op->inputs.clear();
                op->outputs.clear();

                graph.ops.erase(graph.ops.begin() + i);
                delete op;

                break;
            }
        }

        if (!matched)
            break;
    }
}

} // namespace pnnx
