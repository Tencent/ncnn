// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "convert_caffe.h"

#include <stdio.h>

namespace pnnx {

namespace ncnn {

static void expand_roi(Graph& graph, Operator* op)
{
    Operand* feature = op->inputs[0];
    Operand* rois = op->inputs[1];
    const std::vector<int>& shape = op->outputs[0]->shape;
    const int count = shape[0];
    const int channels = shape[1];
    const int pooled_h = shape[2];
    const int pooled_w = shape[3];
    const auto params = op->params;

    feature->remove_consumer(op);
    rois->remove_consumer(op);
    if (rois->shape.size() != 2)
    {
        Operator* reshape = graph.new_operator_before("Tensor.reshape", op->name + "_rois", op);
        Operand* out = graph.new_operand(op->name + "_rois");
        reshape->inputs.push_back(rois);
        rois->consumers.push_back(reshape);
        reshape->outputs.push_back(out);
        reshape->params["shape"] = std::vector<int> {count, 5};
        out->shape = {count, 5};
        out->type = 1;
        out->params["__batch_index"] = 233;
        out->producer = reshape;
        rois = out;
    }
    const std::string type = op->type;
    op->inputs.clear();
    op->params.clear();
    op->type = count == 1 ? "torch.unsqueeze" : "torch.stack";
    op->params["dim"] = 0;
    for (int i = 0; i < count; i++)
    {
        const std::string name = op->name + "_roi" + std::to_string(i);
        Operator* select = graph.new_operator_before("Tensor.select", name + "_select", op);
        Operand* roi = graph.new_operand(name + "_coordinates");
        select->inputs.push_back(rois);
        rois->consumers.push_back(select);
        select->outputs.push_back(roi);
        select->params["dim"] = 0;
        select->params["index"] = i;
        roi->shape = {5};
        roi->type = 1;
        roi->params["__batch_index"] = 233;
        roi->producer = select;

        Operator* pool = graph.new_operator_before(type, name, op);
        Operand* out = graph.new_operand(name + "_out");
        pool->inputs = {feature, roi};
        feature->consumers.push_back(pool);
        roi->consumers.push_back(pool);
        pool->outputs.push_back(out);
        pool->params = params;
        out->shape = {channels, pooled_h, pooled_w};
        out->type = 1;
        out->params["__batch_index"] = 233;
        out->producer = pool;
        out->consumers.push_back(op);
        op->inputs.push_back(out);
    }
}

int convert_caffe(Graph& graph)
{
    const std::vector<Operator*> ops = graph.ops;
    for (Operator* op : ops)
    {
        if (op->type == "caffe.ROIPooling" || op->type == "caffe.PSROIPooling" || op->type == "caffe.ROIAlign")
        {
            // ncnn consumes a single box per layer
            expand_roi(graph, op);
        }
        else if (op->type == "nn.LSTM")
        {
            Operand* input = op->inputs[0];
            if (input->shape.size() != 3 || (input->params.count("__batch_index") && input->params.at("__batch_index").i == 1))
                continue;

            // isolate the sequence batch after level5 has removed same-shape reshapes
            Operator* reshape = graph.new_operator_before("Tensor.reshape", op->name + "_batch", op);
            Operand* out = graph.new_operand(op->name + "_batch");
            reshape->params["shape"] = input->shape;
            reshape->inputs = {input};
            reshape->outputs = {out};
            out->producer = reshape;
            out->shape = input->shape;
            out->type = input->type;
            out->params["__batch_index"] = 1;
            out->consumers.push_back(op);
            input->remove_consumer(op);
            input->consumers.push_back(reshape);
            op->inputs[0] = out;
        }
        else if (op->type == "caffe.ArgMax")
        {
            // native argmax includes allocation padding in its input length
            int64_t count = 1;
            for (int dim : op->inputs[0]->shape)
                count *= dim;
            if (count % 4 != 0)
            {
                fprintf(stderr, "caffe layer %s (%s): ncnn ArgMax includes allocation padding, expected a multiple of four float32 elements, got %lld\n", op->name.c_str(), op->type.c_str(), (long long)count);
                return -1;
            }
            fprintf(stderr, "warning: caffe layer %s (%s): the exported model requires the ArgMax layer, which is disabled by default in ncnn\n", op->name.c_str(), op->type.c_str());
        }
    }

    return 0;
}

} // namespace ncnn

} // namespace pnnx
