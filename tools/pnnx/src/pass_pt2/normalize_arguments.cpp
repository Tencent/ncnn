// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_arguments.h"

namespace pnnx {

void normalize_pt2_arguments(Graph& graph)
{
    for (Operator* op : graph.ops)
    {
        if (op->type == "torchvision::roi_align")
        {
            bool constant = true;
            for (size_t i = 2; i < op->inputs.size(); i++)
                if (op->inputs[i]->producer->type != "prim::Constant")
                    constant = false;
            if (!constant)
                continue;

            op->type = "torchvision.ops.RoIAlign";
            op->params["spatial_scale"] = op->inputs[2]->producer->params.at("value");
            op->params["output_size"] = {op->inputs[3]->producer->params.at("value").i, op->inputs[4]->producer->params.at("value").i};
            op->params["sampling_ratio"] = op->inputs[5]->producer->params.at("value");
            op->params["aligned"] = op->inputs[6]->producer->params.at("value");

            for (size_t i = 2; i < op->inputs.size(); i++)
                op->inputs[i]->remove_consumer(op);
            op->inputs.resize(2);
            op->inputnames.clear();
            continue;
        }

        if (op->type == "torchvision::deform_conv2d")
        {
            const Operator* weight = op->inputs[1]->producer;
            const Operator* bias = op->inputs[4]->producer;
            if (weight->type != "pnnx.Attribute" || bias->type != "pnnx.Attribute")
                continue;

            bool constant = true;
            for (size_t i = 5; i < op->inputs.size(); i++)
                if (op->inputs[i]->producer->type != "prim::Constant")
                    constant = false;
            if (!constant)
                continue;

            const std::vector<int>& shape = weight->attrs.at("data").shape;
            if (shape.size() != 4)
                continue;

            op->type = "torchvision.ops.DeformConv2d";
            op->attrs["weight"] = weight->attrs.at("data");
            op->attrs["bias"] = bias->attrs.at("data");
            op->params["bias"] = true;
            op->params["groups"] = op->inputs[11]->producer->params.at("value");
            op->params["in_channels"] = shape[1] * op->params["groups"].i;
            op->params["out_channels"] = shape[0];
            op->params["kernel_size"] = {shape[2], shape[3]};
            op->params["stride"] = {op->inputs[5]->producer->params.at("value").i, op->inputs[6]->producer->params.at("value").i};
            op->params["padding"] = {op->inputs[7]->producer->params.at("value").i, op->inputs[8]->producer->params.at("value").i};
            op->params["dilation"] = {op->inputs[9]->producer->params.at("value").i, op->inputs[10]->producer->params.at("value").i};

            const bool use_mask = op->inputs[13]->producer->params.at("value").b;
            op->inputs[1]->remove_consumer(op);
            for (size_t i = use_mask ? 4 : 3; i < op->inputs.size(); i++)
                op->inputs[i]->remove_consumer(op);
            op->inputs.erase(op->inputs.begin() + 1);
            op->inputs.resize(use_mask ? 3 : 2);
            op->inputnames.clear();
            continue;
        }

        int ndim = 0;
        if (op->type == "aten::conv2d" || op->type == "aten::conv_transpose2d")
            ndim = 2;
        if (op->type == "aten::conv3d" || op->type == "aten::conv_transpose3d")
            ndim = 3;
        if (ndim != 0)
        {
            // ATen accepts singleton lists for every spatial convolution argument.
            // Expand them before the shared rules identify the convolution dimension.
            for (size_t i = 3; i < op->inputs.size(); i++)
            {
                if (i == 6) // groups
                    continue;
                Operator* constant = op->inputs[i]->producer;
                if (constant->type != "prim::Constant")
                    continue;
                Parameter& value = constant->params.at("value");
                if (value.type == 5 && value.ai.size() == 1)
                    value = std::vector<int>(ndim, value.ai[0]);
            }
        }

        if (op->type != "aten::slice" || op->inputs.size() != 5)
            continue;
        // Tensor slice permits None bounds; the existing pnnx slice rules use
        // integer bounds. ATen Tensor slicing requires a positive step.
        for (size_t i = 2; i <= 3; i++)
        {
            Operator* constant = op->inputs[i]->producer;
            if (constant->type == "prim::Constant" && constant->params.at("value").type == 0)
                constant->params["value"] = i == 2 ? 0 : INT_MAX;
        }
    }
}

} // namespace pnnx
