// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "lower_eltwise.h"

#include "parameter.h"

#include <stdio.h>

namespace pnnx {

namespace caffe2pnnx {

static Operand* scalar(Graph& graph, Operator* before, const std::string& suffix, float value)
{
    Operator* op = graph.new_operator_before("prim::Constant", before->name + suffix, before);
    op->params["value"] = value;
    Operand* output = graph.new_operand(op->name);
    output->producer = op;
    output->type = 1;
    op->outputs.push_back(output);
    return output;
}

static Operand* arithmetic(Graph& graph, Operator* before, const char* type, const std::string& suffix, const std::vector<Operand*>& inputs, const Operand* tensor)
{
    Operator* op = graph.new_operator_before(type, before->name + suffix, before);
    op->inputs = inputs;
    for (Operand* input : inputs)
        input->consumers.push_back(op);
    Operand* output = graph.new_operand(op->name);
    output->producer = op;
    output->type = 1;
    if (tensor)
    {
        output->shape = tensor->shape;
        output->type = tensor->type;
        output->params = tensor->params;
    }
    op->outputs.push_back(output);
    return output;
}

static void replace_arithmetic(Operator* op, const char* type, const std::vector<Operand*>& inputs)
{
    op->outputs[0]->shape = op->inputs[0]->shape;
    op->outputs[0]->type = op->inputs[0]->type;
    op->outputs[0]->params = op->inputs[0]->params;
    for (Operand* input : op->inputs)
        input->remove_consumer(op);
    op->type = type;
    op->params.clear();
    op->attrs.clear();
    op->inputs = inputs;
    for (Operand* input : inputs)
        input->consumers.push_back(op);
}

int lower_eltwise(Graph& graph, Operator* op)
{
    if (op->inputs.empty() || op->outputs.size() != 1 || !has_known_shape(op->inputs[0]))
    {
        fprintf(stderr, "caffe layer %s (%s): Eltwise requires nonempty inputs, one output and known shape; inputs=%zu outputs=%zu input_rank=%zu (provide inputshape if unknown)\n", op->name.c_str(), op->type.c_str(), op->inputs.size(), op->outputs.size(), op->inputs.empty() ? 0u : op->inputs[0]->shape.size());
        return -1;
    }
    const std::vector<int> shape = op->inputs[0]->shape;
    op->outputs[0]->shape = shape;
    const int operation = get_int(op, "operation", 1);
    const std::vector<float> coeff = get_parameter(op, "coeff", std::vector<float>()).af;
    if (operation < 0 || operation > 2 || (!coeff.empty() && (operation != 1 || coeff.size() != op->inputs.size())))
    {
        fprintf(stderr, "caffe layer %s (%s): Eltwise operation must be 0/1/2; coefficients require SUM and one per input; operation=%d coefficients=%zu inputs=%zu\n", op->name.c_str(), op->type.c_str(), operation, coeff.size(), op->inputs.size());
        return -1;
    }
    for (Operand* input : op->inputs)
    {
        if (!has_known_shape(input))
        {
            fprintf(stderr, "caffe layer %s (%s): input %s shape is unknown; provide inputshape\n", op->name.c_str(), op->type.c_str(), input->name.c_str());
            return -1;
        }
        if (get_batch_index(input) != get_batch_index(op->inputs[0]))
        {
            fprintf(stderr, "caffe layer %s (%s): input %s has a different batch axis from %s\n", op->name.c_str(), op->type.c_str(), input->name.c_str(), op->inputs[0]->name.c_str());
            return -1;
        }
        if (input->shape.size() != shape.size())
        {
            fprintf(stderr, "caffe layer %s (%s): input %s rank %zu differs from first input rank %zu; broadcasting is unsupported\n", op->name.c_str(), op->type.c_str(), input->name.c_str(), input->shape.size(), shape.size());
            return -1;
        }
        for (size_t i = 0; i < shape.size(); i++)
        {
            if (input->shape[i] != shape[i])
            {
                fprintf(stderr, "caffe layer %s (%s): input %s dimension %zu is %d, expected %d; broadcasting is unsupported\n", op->name.c_str(), op->type.c_str(), input->name.c_str(), i, input->shape[i], shape[i]);
                return -1;
            }
        }
    }
    const char* type = "aten::add";
    if (operation == 0)
        type = "aten::mul";
    else if (operation == 2)
        type = "aten::maximum";

    const std::vector<Operand*> inputs = op->inputs;
    if (inputs.size() == 1)
    {
        Operand* coefficient = scalar(graph, op, "_coeff", coeff.empty() ? 1.f : coeff[0]);
        replace_arithmetic(op, "aten::mul", {inputs[0], coefficient});
        return 0;
    }

    // preserve the source input order and left-associated reduction
    Operand* accumulated = inputs[0];
    if (!coeff.empty())
    {
        Operand* coefficient = scalar(graph, op, "_coeff0", coeff[0]);
        accumulated = arithmetic(graph, op, "aten::mul", "_scaled0", {inputs[0], coefficient}, inputs[0]);
    }
    for (size_t i = 1; i < inputs.size(); i++)
    {
        const std::string suffix = std::to_string(i);
        Operand* other = inputs[i];
        if (!coeff.empty())
        {
            Operand* coefficient = scalar(graph, op, "_coeff" + suffix, coeff[i]);
            other = arithmetic(graph, op, "aten::mul", "_scaled" + suffix, {other, coefficient}, inputs[0]);
        }
        if (i + 1 == inputs.size())
            replace_arithmetic(op, type, {accumulated, other});
        else
            accumulated = arithmetic(graph, op, type, "_reduce" + suffix, {accumulated, other}, inputs[0]);
    }
    return 0;
}

} // namespace caffe2pnnx

} // namespace pnnx
