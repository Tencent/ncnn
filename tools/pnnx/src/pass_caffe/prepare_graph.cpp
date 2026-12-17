// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "prepare_graph.h"

#include "eliminate_split.h"
#include "lower_argmax.h"
#include "lower_bnll.h"
#include "lower_concat.h"
#include "lower_crop.h"
#include "lower_eltwise.h"
#include "lower_exp_log.h"
#include "lower_lrn.h"
#include "lower_lstm.h"
#include "lower_normalization.h"
#include "lower_power.h"
#include "lower_proposal.h"
#include "lower_reduction.h"
#include "lower_scale.h"
#include "lower_threshold.h"
#include "parameter.h"
#include "prepare_batch_norm.h"
#include "prepare_convolution.h"
#include "prepare_detection.h"
#include "prepare_embed.h"
#include "prepare_inner_product.h"
#include "prepare_interp.h"
#include "prepare_pooling.h"
#include "prepare_prelu.h"
#include "prepare_reshape.h"
#include "prepare_roi.h"
#include "prepare_slice.h"
#include "prepare_unary.h"
#include "prepare_yolo.h"

#include <stdio.h>

namespace pnnx {

namespace caffe2pnnx {

static int prepare_layer(Graph& graph, Operator* op)
{
    const std::string& type = op->type;
    if (type == "caffe.Convolution" || type == "caffe.ConvolutionDepthwise" || type == "caffe.DepthwiseConvolution" || type == "caffe.Deconvolution")
        return prepare_convolution(op);
    if (type == "caffe.Pooling")
        return prepare_pooling(op);
    if (type == "caffe.PriorBox" || type == "caffe.DetectionOutput")
        return prepare_detection(graph, op);
    if (type == "caffe.MVN" || type == "caffe.Normalize")
        return lower_normalization(graph, op);
    if (type == "caffe.Crop")
        return lower_crop(op);
    if (type == "caffe.Embed")
        return prepare_embed(op);
    if (type == "caffe.Interp")
        return prepare_interp(graph, op);
    if (type == "caffe.InnerProduct")
        return prepare_inner_product(graph, op);
    if (type == "caffe.BatchNorm")
        return prepare_batch_norm(graph, op);
    if (type == "caffe.Scale" || type == "caffe.BN")
        return lower_scale(graph, op);
    if (type == "caffe.Exp" || type == "caffe.Log")
        return prepare_exp_log(op);
    if (type == "caffe.Threshold")
        return prepare_threshold(op);
    if (type == "caffe.BNLL")
        return prepare_bnll(op);
    if (type == "caffe.ROIPooling" || type == "caffe.PSROIPooling" || type == "caffe.ROIAlign")
        return prepare_roi(op);
    if (type == "caffe.Python")
        return lower_proposal(op);
    if (type == "caffe.LSTM")
        return lower_lstm(graph, op);
    if (type == "caffe.Reduction")
        return lower_reduction(graph, op);
    if (type == "caffe.ArgMax")
        return lower_argmax(op);
    if (type == "caffe.YoloDetectionOutput" || type == "caffe.Yolov3DetectionOutput")
        return prepare_yolo(op);
    if (type == "caffe.Power")
        return prepare_power(op);
    if (type == "caffe.LRN")
        return lower_lrn(graph, op);
    if (type == "caffe.Slice")
        return prepare_slice(graph, op);
    if (type == "caffe.Eltwise")
        return lower_eltwise(graph, op);
    if (type == "caffe.Concat")
        return lower_concat(graph, op);
    if (type == "caffe.PReLU")
        return prepare_prelu(graph, op);
    if (type == "caffe.Reshape")
        return prepare_reshape(op);
    if (type == "caffe.Dropout" || type == "caffe.Flatten" || type == "caffe.Permute" || type == "caffe.Reorg"
            || type == "caffe.ShuffleChannel" || type == "caffe.Softmax" || type == "caffe.Tile"
            || type == "caffe.ELU" || type == "caffe.ReLU6" || type == "caffe.ReLU"
            || type == "caffe.Sigmoid" || type == "caffe.TanH" || type == "caffe.AbsVal")
        return prepare_unary(op);

    fprintf(stderr, "caffe layer %s (%s): unsupported operator type\n", op->name.c_str(), type.c_str());
    return -1;
}

static int required_batch_index(const Operator* op, size_t i)
{
    const int rank = (int)op->inputs[i]->shape.size();
    if (op->type == "caffe.ROIPooling" || op->type == "caffe.PSROIPooling" || op->type == "caffe.ROIAlign")
        return i == 0 ? 0 : 233;
    if (op->type == "caffe.Python" && i == 2)
        return rank == 2 ? 0 : 233;
    if (op->type == "caffe.Python" || op->type == "caffe.DetectionOutput" || op->type == "caffe.YoloDetectionOutput" || op->type == "caffe.Yolov3DetectionOutput")
        return 0;

    return -1;
}

static int graph_input_batch_index(const Operator* op, size_t i)
{
    const std::string& type = op->type;
    const int rank = (int)op->inputs[i]->shape.size();
    if (type == "caffe.LSTM" && i == 0)
        return rank == 2 ? 233 : 1;
    if (type == "caffe.Scale" && i == 1)
        return 233;
    if (rank == 4)
    {
        if (type == "caffe.Convolution" || type == "caffe.ConvolutionDepthwise" || type == "caffe.DepthwiseConvolution" || type == "caffe.Deconvolution")
            return 0;
        if (type == "caffe.Pooling" || type == "caffe.BatchNorm" || type == "caffe.Interp" || type == "caffe.Reorg" || type == "caffe.ShuffleChannel" || type == "caffe.LRN")
            return 0;
    }

    return required_batch_index(op, i);
}

static int prepare_input_batch_indices(Graph& graph)
{
    // resolve all uses before a sibling layer can propagate the default layout
    std::map<Operand*, int> indices;
    for (Operator* op : graph.ops)
    {
        for (size_t i = 0; i < op->inputs.size(); i++)
        {
            Operand* input = op->inputs[i];
            if (input->producer->type != "pnnx.Input")
                continue;

            // a scale weight defaults to unbatched but can share an image input
            if (op->type == "caffe.Scale" && i == 1 && input->shape.size() == 4)
            {
                input->params["__batch_index"] = 233;
                continue;
            }

            const int batch_index = graph_input_batch_index(op, i);
            if (batch_index == -1)
                continue;

            if (indices.count(input) && indices.at(input) != batch_index)
            {
                fprintf(stderr, "caffe layer %s (%s): conflicting batch axes for input %s\n", op->name.c_str(), op->type.c_str(), input->name.c_str());
                return -1;
            }
            indices[input] = batch_index;
        }
    }

    for (const auto& it : indices)
        it.first->params["__batch_index"] = it.second;

    return 0;
}

int prepare_graph(Graph& graph)
{
    if (prepare_input_batch_indices(graph) != 0)
        return -1;

    // visit only source layers in execution order, skipping newly inserted operators
    const std::vector<Operator*> ops = graph.ops;
    for (Operator* op : ops)
    {
        if (op->type.compare(0, 6, "caffe.") != 0)
            continue;

        // a computed tensor already has a layout fixed by its producer
        for (size_t i = 0; i < op->inputs.size(); i++)
        {
            const int batch_index = required_batch_index(op, i);
            if (batch_index != -1 && batch_index != get_batch_index(op->inputs[i]))
            {
                fprintf(stderr, "caffe layer %s (%s): incompatible batch axis for input %s\n", op->name.c_str(), op->type.c_str(), op->inputs[i]->name.c_str());
                return -1;
            }
        }

        // preserve the source layout unless the layer explicitly changes it
        if (!op->inputs.empty())
        {
            for (Operand* r : op->outputs)
                r->params["__batch_index"] = get_batch_index(op->inputs[0]);
        }

        if (prepare_layer(graph, op) != 0)
            return -1;

        // a single-output slice, concat or singleton reduction can become an identity
        if (op->type == "caffe.Split")
        {
            bypass_split(graph, op);
            continue;
        }

        for (Operand* r : op->outputs)
        {
            r->type = 1;
            r->params["__caffe_shape_known"] = true;
        }
    }

    for (Operand* r : graph.operands)
        r->params.erase("__caffe_shape_known");

    return 0;
}

} // namespace caffe2pnnx

} // namespace pnnx
