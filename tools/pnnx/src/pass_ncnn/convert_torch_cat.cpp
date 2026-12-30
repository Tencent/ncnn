// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "convert_torch_cat.h"

namespace pnnx {

namespace ncnn {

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

void convert_torch_cat(Graph& graph)
{
    int op_index = 0;

    for (Operator* op : graph.ops)
    {
        if (op->type != "torch.cat")
            continue;

        // ncnn cannot represent a zero-size Mat. Drop zero-element inputs
        // before lowering, but keep at least one non-empty input.
        if (op->inputs.size() > 1)
        {
            int nonempty_count = 0;
            for (const Operand* input : op->inputs)
            {
                if (!is_empty_operand(input))
                    nonempty_count += 1;
            }

            if (nonempty_count > 0)
            {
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

        if (op->inputs.empty())
            continue;

        op->type = "Concat";
        op->name = std::string("cat_") + std::to_string(op_index++);

        const int ncnn_batch_axis = op->inputs[0]->params["__ncnn_batch_axis"].i;

        int axis = op->params.at("dim").i;
        if (axis < 0)
        {
            int input_rank = op->inputs[0]->shape.size();
            if (input_rank == 0 && !op->outputs.empty())
                input_rank = op->outputs[0]->shape.size();
            if (input_rank > 0)
                axis = input_rank + axis;
            else if (ncnn_batch_axis != 233)
                fprintf(stderr, "cat axis around batch axis %d is unknown\n", ncnn_batch_axis);
        }

        bool axis_is_batch = false;
        if (ncnn_batch_axis != 233 && axis == ncnn_batch_axis)
        {
            fprintf(stderr, "cat along batch axis %d is not supported\n", ncnn_batch_axis);
            axis_is_batch = true;
        }

        if (axis_is_batch)
        {
            // keep Concat op for future across-batch support
            op->params["0"] = -233;

            op->params.erase("dim");
            continue;
        }

        if (ncnn_batch_axis != 233 && axis > ncnn_batch_axis)
            axis -= 1;

        op->params["0"] = axis;

        op->params.erase("dim");
    }
}

} // namespace ncnn

} // namespace pnnx
