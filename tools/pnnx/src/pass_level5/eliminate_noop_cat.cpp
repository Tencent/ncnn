// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "eliminate_noop_cat.h"

#include <algorithm>
#include "pass_level2.h"

namespace pnnx {

static bool is_empty_operand(const Operand* operand)
{
    if (operand->shape.empty())
        return false;

    for (int dim : operand->shape)
    {
        if (dim == 0)
            return true;
    }

    return false;
}

void eliminate_noop_cat(Graph& graph)
{
    while (1)
    {
        bool matched = false;

        for (size_t i = 0; i < graph.ops.size(); i++)
        {
            Operator* op = graph.ops[i];

            if (op->type != "torch.cat")
                continue;

            if (op->inputs.size() > 1)
                continue;

            if (op->inputs.empty())
                continue;

            // delete noop-like cat
            matched = true;

            op->inputs[0]->remove_consumer(op);

            Operand* cat_out = op->outputs[0];

            for (auto& x : cat_out->consumers)
            {
                for (size_t j = 0; j < x->inputs.size(); j++)
                {
                    if (x->inputs[j] == cat_out)
                        x->inputs[j] = op->inputs[0];
                }

                op->inputs[0]->consumers.push_back(x);
            }

            op->inputs[0]->name = cat_out->name;

            cat_out->producer = 0;
            cat_out->consumers.clear();

            graph.operands.erase(std::find(graph.operands.begin(), graph.operands.end(), cat_out));
            delete cat_out;

            op->inputs.clear();
            op->outputs.clear();

            graph.ops.erase(graph.ops.begin() + i);
            delete op;

            break;
        }

        if (!matched)
            break;
    }

    // Remove zero-element cat inputs. Keep the cat even when only one input
    // remains: torch.cat materializes its output, and downstream consumers
    // such as Tensor.as_strided may observe the new strides/storage.
    for (size_t i = 0; i < graph.ops.size(); i++)
    {
        Operator* op = graph.ops[i];

        if (op->type != "torch.cat" || op->inputs.size() <= 1)
            continue;

        int nonempty_count = 0;
        for (const Operand* input : op->inputs)
        {
            if (!is_empty_operand(input))
                nonempty_count += 1;
        }

        if (nonempty_count == 0)
            continue;

        // An empty input may promote the result dtype, for example a float32
        // empty tensor concatenated with a float16 tensor returns float32.
        // Only drop empties when the output dtype is already the type of a
        // non-empty input, so removing them cannot change the promoted type.
        const int output_type = op->outputs.empty() ? -1 : op->outputs[0]->type;
        bool output_type_survives = false;
        for (const Operand* input : op->inputs)
        {
            if (!is_empty_operand(input) && input->type == output_type)
                output_type_survives = true;
        }

        if (output_type <= 0 || !output_type_survives)
            continue;

        for (size_t j = 0; j < op->inputs.size();)
        {
            if (is_empty_operand(op->inputs[j]))
            {
                op->inputs[j]->remove_consumer(op);
                op->inputs.erase(op->inputs.begin() + j);
            }
            else
            {
                j += 1;
            }
        }
    }
}

} // namespace pnnx
