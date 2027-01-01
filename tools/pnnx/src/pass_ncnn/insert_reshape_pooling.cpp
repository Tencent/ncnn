// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "insert_reshape_pooling.h"
#include "reshape_shape.h"

#include <algorithm>

namespace pnnx {

namespace ncnn {

static int pooling_tailpad(int size, int kernel, int stride, int pad)
{
    // the last window must start before the right or bottom padding
    if (size <= 0)
        return std::min(stride, kernel - pad) - 1;

    int tailpad = (kernel - size - pad * 2) % stride;
    if (tailpad < 0)
        tailpad += stride;

    return tailpad + pad < kernel ? tailpad : 0;
}

void write_pooling2d_params(Operator* op, const std::map<std::string, Parameter>& captured_params, int pooling_type)
{
    if (pooling_type == 1 && captured_params.at("divisor_override").type != 0)
    {
        fprintf(stderr, "unsupported avgpool2d divisor_override\n");
        return;
    }

    const std::vector<int>& kernel_size = captured_params.at("kernel_size").ai;
    const std::vector<int>& stride = captured_params.at("stride").type == 0 ? kernel_size : captured_params.at("stride").ai;
    const std::vector<int>& padding = captured_params.at("padding").ai;
    const bool ceil_mode = captured_params.at("ceil_mode").b;
    const bool count_include_pad = pooling_type == 1 && captured_params.at("count_include_pad").b;

    op->params["0"] = pooling_type;
    op->params["1"] = kernel_size[1];
    op->params["11"] = kernel_size[0];
    op->params["2"] = stride[1];
    op->params["12"] = stride[0];
    op->params["3"] = padding[1];
    op->params["13"] = padding[0];
    op->params["5"] = 1;
    if (pooling_type == 1)
        op->params["6"] = count_include_pad ? 1 : 0;

    if (!ceil_mode)
        return;

    if (pooling_type == 0 && kernel_size[0] == 2 && kernel_size[1] == 2
            && stride[0] == 2 && stride[1] == 2 && padding[0] == 0 && padding[1] == 0)
    {
        // same upper only pads odd input sizes for 2x2s2 max pooling
        op->params["5"] = 2;
        return;
    }

    const std::vector<int>& shape = op->inputs[0]->shape;
    const int h = shape.size() >= 2 ? shape[shape.size() - 2] : -1;
    const int w = shape.size() >= 2 ? shape[shape.size() - 1] : -1;
    const int htailpad = pooling_tailpad(h, kernel_size[0], stride[0], padding[0]);
    const int wtailpad = pooling_tailpad(w, kernel_size[1], stride[1], padding[1]);
    if (htailpad == 0 && wtailpad == 0)
        return;

    op->params["14"] = padding[1] + wtailpad;
    op->params["15"] = padding[0] + htailpad;
    if (pooling_type == 1)
        op->params["6"] = 0;
}

static void insert_avgpool2d_padding(Graph& graph, Operator* op)
{
    if (!op->params.at("ceil_mode").b || !op->params.at("count_include_pad").b || op->params.at("divisor_override").type != 0)
        return;

    const std::vector<int>& padding = op->params.at("padding").ai;
    if (padding[0] == 0 && padding[1] == 0)
        return;

    std::map<std::string, Parameter> params;
    params.swap(op->params);
    op->type = "Pooling";
    write_pooling2d_params(op, params, 1);
    if (op->params.at("6").i != 0)
        return;

    // count explicit zeros in the average but exclude ceil mode tail padding
    Operator* pad = graph.new_operator_before("Padding", op->name + "_pad", op);
    pad->params["0"] = padding[0];
    pad->params["1"] = padding[0];
    pad->params["2"] = padding[1];
    pad->params["3"] = padding[1];
    pad->params["4"] = 0;
    pad->params["5"] = 0.f;

    Operand* input = op->inputs[0];
    Operand* padded = graph.new_operand(op->name + "_padded");
    input->remove_consumer(op);
    input->consumers.push_back(pad);
    pad->inputs.push_back(input);
    pad->outputs.push_back(padded);
    padded->producer = pad;
    padded->consumers.push_back(op);
    padded->params = input->params;
    padded->type = input->type;
    padded->shape = input->shape;
    const int rank = (int)padded->shape.size();
    if (rank >= 2)
    {
        if (padded->shape[rank - 2] > 0)
            padded->shape[rank - 2] += padding[0] * 2;
        if (padded->shape[rank - 1] > 0)
            padded->shape[rank - 1] += padding[1] * 2;
    }
    op->inputs[0] = padded;

    op->params["3"] = 0;
    op->params["13"] = 0;
    op->params["14"].i -= padding[1];
    op->params["15"].i -= padding[0];
}

void insert_reshape_pooling(Graph& graph)
{
    while (1)
    {
        bool matched = false;

        for (size_t i = 0; i < graph.ops.size(); i++)
        {
            Operator* op = graph.ops[i];

            if (op->type == "F.avg_pool2d" || op->type == "nn.AvgPool2d")
            {
                insert_avgpool2d_padding(graph, op);
                continue;
            }

            if (op->type != "nn.MaxPool1d" && op->type != "nn.MaxPool2d" && op->type != "nn.MaxPool3d")
                continue;

            int input_rank = op->inputs[0]->shape.size();
            if (input_rank == 0)
                continue;

            // nn.MaxPool1d    2d-3d-2d
            // nn.MaxPool2d    3d-4d-3d
            // nn.MaxPool3d    4d-5d-4d
            bool insert_reshape = false;
            if ((op->type == "nn.MaxPool1d" && input_rank == 2)
                    || (op->type == "nn.MaxPool2d" && input_rank == 3)
                    || (op->type == "nn.MaxPool3d" && input_rank == 4))
            {
                insert_reshape = true;
            }

            if (!insert_reshape)
                continue;

            fprintf(stderr, "insert_reshape_pooling %d\n", input_rank);

            Operand* pooling_in = op->inputs[0];
            Operand* pooling_out = op->outputs[0];

            auto input_shape = get_logical_shape_expr(pooling_in, 0);
            auto target0 = input_shape;
            target0.insert(target0.begin(), "1");

            auto pooled_shape = get_logical_shape_expr((int)pooling_out->shape.size() + 1, 0, 0);
            pooled_shape[0] = "1";
            auto target1 = pooled_shape;
            target1.erase(target1.begin());
            std::map<std::string, Parameter> params0;
            std::map<std::string, Parameter> params1;
            if (!resolve_reshape_params(input_shape, get_ncnn_batch_axis(pooling_in), target0, 0, 1, params0)
                    || !resolve_reshape_params(pooled_shape, 0, target1, get_ncnn_batch_axis(pooling_out), 1, params1))
                continue;

            matched = true;

            Operator* reshape0 = graph.new_operator_before("Reshape", op->name + "_ncnnreshape0", op);
            Operator* reshape1 = graph.new_operator_after("Reshape", op->name + "_ncnnreshape1", op);

            Operand* reshape0_out = graph.new_operand(op->name + "_ncnnreshape0_out");
            Operand* reshape1_in = graph.new_operand(op->name + "_ncnnreshape1_in");

            reshape0->inputs.push_back(pooling_in);
            reshape0->outputs.push_back(reshape0_out);
            reshape1->inputs.push_back(reshape1_in);
            reshape1->outputs.push_back(pooling_out);

            for (size_t j = 0; j < pooling_in->consumers.size(); j++)
            {
                if (pooling_in->consumers[j] == op)
                {
                    pooling_in->consumers[j] = reshape0;
                    break;
                }
            }
            pooling_out->producer = reshape1;

            op->inputs[0] = reshape0_out;
            op->outputs[0] = reshape1_in;

            reshape0_out->producer = reshape0;
            reshape0_out->consumers.push_back(op);
            reshape1_in->producer = op;
            reshape1_in->consumers.push_back(reshape1);

            reshape0_out->params["__batch_index"] = 0;
            reshape0_out->params["__ncnn_batch_axis"] = 0;
            reshape0_out->shape = pooling_in->shape;
            reshape0_out->shape.insert(reshape0_out->shape.begin(), 1);
            reshape0_out->type = pooling_in->type;
            reshape1_in->params["__batch_index"] = 0;
            reshape1_in->params["__ncnn_batch_axis"] = 0;
            reshape1_in->shape = pooling_out->shape;
            reshape1_in->shape.insert(reshape1_in->shape.begin(), 1);
            reshape1_in->type = pooling_out->type;
            write_reshape_params(reshape0, params0);
            write_reshape_params(reshape1, params1);

            break;
        }

        if (!matched)
            break;
    }
}

} // namespace ncnn

} // namespace pnnx
