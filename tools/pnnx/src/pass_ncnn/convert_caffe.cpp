// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "convert_caffe.h"

#include "pass_ncnn.h"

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
    if (count == 1)
    {
        // keep the region count as an explicit dimension
        op->type = "Tensor.reshape";
        op->params["shape"] = shape;
    }
    else
    {
        op->type = "torch.stack";
        op->params["dim"] = 0;
    }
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

static void reshape_input(Graph& graph, Operator* op, const std::vector<int>& shape, int batch_index)
{
    Operand* input = op->inputs[0];
    Operator* reshape = graph.new_operator_before("Tensor.reshape", op->name + "_batch", op);
    Operand* out = graph.new_operand(reshape->name);
    reshape->params["shape"] = shape;
    reshape->inputs = {input};
    reshape->outputs = {out};
    out->producer = reshape;
    out->shape = shape;
    out->type = input->type;
    out->params["__batch_index"] = batch_index;
    out->consumers.push_back(op);
    input->remove_consumer(op);
    input->consumers.push_back(reshape);
    op->inputs[0] = out;
}

static void batch_embedding(Graph& graph, Operator* op)
{
    // ncnn embedding expects a leading batch axis
    const int length = op->inputs[0]->shape[0];
    reshape_input(graph, op, {1, length}, 0);

    Operand* output = op->outputs[0];
    Operator* reshape = graph.new_operator_after("Tensor.reshape", op->name + "_unbatch", op);
    Operand* batched = graph.new_operand(reshape->name);
    batched->shape = {1, length, output->shape.back()};
    batched->type = output->type;
    batched->params["__batch_index"] = 0;
    batched->producer = op;
    batched->consumers.push_back(reshape);
    op->outputs[0] = batched;
    reshape->params["shape"] = output->shape;
    reshape->inputs = {batched};
    reshape->outputs = {output};
    output->producer = reshape;
    output->params["__batch_index"] = 233;
}

static void convert_yolo(Operator* op)
{
    const bool v3 = op->type == "caffe.Yolov3DetectionOutput";
    const std::map<std::string, Parameter> params = op->params;
    op->type = v3 ? "Yolov3DetectionOutput" : "YoloDetectionOutput";
    op->params.clear();
    op->params["0"] = params.at("num_classes");
    op->params["1"] = params.at("num_box");
    op->params["2"] = params.at("confidence_threshold");
    op->params["3"] = params.at("nms_threshold");
    op->params["4"] = params.at("biases");
    if (v3)
    {
        const std::vector<int>& mask = params.at("mask").ai;
        const std::vector<int>& scales = params.at("anchors_scale").ai;
        op->params["5"] = std::vector<float>(mask.begin(), mask.end());
        op->params["6"] = std::vector<float>(scales.begin(), scales.end());
    }
    op->outputs[0]->params["__batch_index"] = 233;
    op->outputs[0]->params["__ncnn_batch_axis"] = 233;
}

static void preserve_outputs(Graph& graph)
{
    // canonicalization names graph outputs out0, out1, ... and internal blobs by number
    int index = 0;
    const std::vector<Operand*> operands = graph.operands;
    for (Operand* r : operands)
    {
        if (!r->consumers.empty())
            continue;

        if (r->name.compare(0, 3, "out") != 0)
        {
            // consume unused tops discarded by caffe Silence
            Operator* silence = graph.new_operator("Noop", "silence_" + std::to_string(index++));
            silence->inputs.push_back(r);
            r->consumers.push_back(silence);
        }
        else if (r->producer->type == "Input")
        {
            // an identity network needs distinct input and output names
            Operator* input = r->producer;
            Operator* identity = graph.new_operator("Noop", "identity_" + r->name);
            Operand* in = graph.new_operand(input->name);
            in->type = r->type;
            in->shape = r->shape;
            in->params = r->params;
            in->producer = input;
            in->consumers.push_back(identity);
            input->outputs[0] = in;
            identity->inputs = {in};
            identity->outputs = {r};
            r->producer = identity;
        }
    }
}

int convert_caffe(Graph& graph, const std::vector<std::string>& module_operators)
{
    // adapt only the ncnn graph after pnnx export and shape optimizations
    const std::vector<Operator*> ops = graph.ops;
    for (Operator* op : ops)
    {
        if (op->type == "caffe.ROIPooling" || op->type == "caffe.PSROIPooling" || op->type == "caffe.ROIAlign")
        {
            expand_roi(graph, op);
        }
        else if (op->type == "nn.LSTM")
        {
            Operand* input = op->inputs[0];
            if (input->shape.size() == 3 && (!input->params.count("__batch_index") || input->params.at("__batch_index").i != 1))
                reshape_input(graph, op, input->shape, 1);
        }
        else if (op->type == "nn.Embedding" && op->inputs[0]->shape.size() == 1)
        {
            batch_embedding(graph, op);
        }
    }

    pass_ncnn(graph, module_operators);

    for (Operator* op : graph.ops)
    {
        // yolo accepts a variable number of feature maps
        if (op->type == "caffe.YoloDetectionOutput" || op->type == "caffe.Yolov3DetectionOutput")
            convert_yolo(op);

        if (op->type.find_first_of(".:") != std::string::npos || (op->type == "Concat" && op->has_param("0") && op->params.at("0").i == -233))
        {
            fprintf(stderr, "caffe layer %s (%s) cannot be lowered to ncnn\n", op->name.c_str(), op->type.c_str());
            return -1;
        }
    }

    preserve_outputs(graph);
    return 0;
}

} // namespace ncnn

} // namespace pnnx
