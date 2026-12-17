// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "prepare_unary.h"

#include "parameter.h"
#include "utils.h"

#include <cmath>
#include <limits.h>
#include <stdio.h>

namespace pnnx {

namespace caffe2pnnx {

static int prepare_dropout(Operator* op)
{
    const float ratio = get_float(op, "dropout_ratio", .5f);
    if (!std::isfinite(ratio) || ratio < 0.f || ratio >= 1.f)
    {
        fprintf(stderr, "caffe layer %s (%s): dropout_ratio must be in [0,1), got %g\n", op->name.c_str(), op->type.c_str(), ratio);
        return -1;
    }
    if (get_bool(op, "scale_train", true))
    {
        // inference dropout is an identity when training already scaled the values
        op->type = "caffe.Split";
    }
    else
    {
        op->type = "pnnx.Expression";
        op->params.clear();
        op->params["expr"] = "mul(@0," + float_to_string(1.f - ratio) + ")";
    }
    return 0;
}

static int prepare_flatten(Operator* op)
{
    const std::vector<int>& shape = op->inputs[0]->shape;
    const int axis = normalize_axis(get_int(op, "axis", 1), shape.size());
    const int end = normalize_axis(get_int(op, "end_axis", -1), shape.size());
    const int batch_index = get_batch_index(op->inputs[0]);
    if (axis < 0 || (batch_index != 233 && axis <= batch_index) || end < axis || end >= (int)shape.size())
    {
        fprintf(stderr, "caffe layer %s (%s): Flatten requires a non-batch inclusive axis range; normalized axis=%d end_axis=%d rank=%zu\n", op->name.c_str(), op->type.c_str(), axis, end, shape.size());
        return -1;
    }
    std::vector<int> out(shape.begin(), shape.begin() + axis);
    int count = 1;
    for (int i = axis; i <= end; i++)
    {
        if (shape[i] <= 0 || count > INT_MAX / shape[i])
        {
            fprintf(stderr, "caffe layer %s (%s): flattened dimensions must be positive and product fit INT_MAX; dimension %d=%d accumulated=%d\n", op->name.c_str(), op->type.c_str(), i, shape[i], count);
            return -1;
        }
        count *= shape[i];
    }
    out.push_back(count);
    out.insert(out.end(), shape.begin() + end + 1, shape.end());
    op->params.clear();
    op->params["axis"] = axis;
    op->params["end_axis"] = end;
    op->outputs[0]->shape = out;

    return 0;
}

static int prepare_permute(Operator* op)
{
    const std::vector<int>& shape = op->inputs[0]->shape;
    std::vector<int> order = get_parameter(op, "order", std::vector<int>()).ai;
    std::vector<bool> used(shape.size(), false);
    for (int dim : order)
    {
        if (dim < 0 || dim >= (int)shape.size() || used[dim])
        {
            fprintf(stderr, "caffe layer %s (%s): permutation dimension %d is out of range or repeated for rank %zu\n", op->name.c_str(), op->type.c_str(), dim, shape.size());
            return -1;
        }
        used[dim] = true;
    }
    for (size_t i = 0; i < shape.size(); i++)
    {
        if (!used[i])
            order.push_back(i);
    }
    const int batch_index = get_batch_index(op->inputs[0]);
    if (order.empty() || (batch_index != 233 && (batch_index < 0 || batch_index >= (int)order.size())))
    {
        fprintf(stderr, "caffe layer %s (%s): invalid permutation rank %zu for batch axis %d\n", op->name.c_str(), op->type.c_str(), order.size(), batch_index);
        return -1;
    }
    if (order.size() - (batch_index != 233) > 4)
    {
        fprintf(stderr, "caffe layer %s (%s): permutation exceeds four non-batch dimensions\n", op->name.c_str(), op->type.c_str());
        return -1;
    }
    if (batch_index != 233 && order[batch_index] != batch_index)
    {
        fprintf(stderr, "caffe layer %s (%s): permutation must preserve batch axis %d\n", op->name.c_str(), op->type.c_str(), batch_index);
        return -1;
    }
    std::vector<int> out;
    for (int dim : order)
        out.push_back(shape[dim]);
    op->params.clear();
    op->params["order"] = order;
    op->outputs[0]->shape = out;

    return 0;
}

static int prepare_reorg(Operator* op)
{
    const std::vector<int>& shape = op->inputs[0]->shape;
    const int stride = get_int(op, "stride", 1);
    if (shape.size() != 4 || stride <= 0 || shape[2] <= 0 || shape[3] <= 0 || shape[2] % stride || shape[3] % stride)
    {
        fprintf(stderr, "caffe layer %s (%s): Reorg requires rank 4 and positive spatial dimensions divisible by positive stride; rank=%zu height=%d width=%d stride=%d\n", op->name.c_str(), op->type.c_str(), shape.size(), shape.size() > 2 ? shape[2] : -1, shape.size() > 3 ? shape[3] : -1, stride);
        return -1;
    }
    if (get_bool(op, "reverse", false))
    {
        fprintf(stderr, "caffe layer %s (%s): reverse Reorg is unsupported\n", op->name.c_str(), op->type.c_str());
        return -1;
    }
    if (shape[1] <= 0 || shape[1] > INT_MAX / stride / stride)
    {
        fprintf(stderr, "caffe layer %s (%s): invalid output channel count for channels=%d stride=%d\n", op->name.c_str(), op->type.c_str(), shape[1], stride);
        return -1;
    }
    op->params.clear();
    op->params["downscale_factor"] = stride;
    op->outputs[0]->shape = {shape[0], shape[1] * stride * stride, shape[2] / stride, shape[3] / stride};

    return 0;
}

static int prepare_shuffle_channel(Operator* op)
{
    const std::vector<int>& shape = op->inputs[0]->shape;
    const int groups = get_int(op, "group", 1);
    if (shape.size() != 4 || groups <= 0 || shape[1] <= 0 || shape[1] % groups)
    {
        fprintf(stderr, "caffe layer %s (%s): ShuffleChannel requires rank 4 and positive channels divisible by positive group; rank=%zu channels=%d group=%d\n", op->name.c_str(), op->type.c_str(), shape.size(), shape.size() > 1 ? shape[1] : -1, groups);
        return -1;
    }
    op->params.clear();
    op->params["groups"] = groups;

    return 0;
}

static int prepare_softmax(Operator* op)
{
    const std::vector<int>& shape = op->inputs[0]->shape;
    const int axis = normalize_axis(get_int(op, "axis", 1), shape.size());
    if (axis < 0 || axis == get_batch_index(op->inputs[0]) || axis >= (int)shape.size())
    {
        fprintf(stderr, "caffe layer %s (%s): Softmax axis must select a non-batch dimension; normalized axis=%d rank=%zu\n", op->name.c_str(), op->type.c_str(), axis, shape.size());
        return -1;
    }
    op->params.clear();
    op->params["axis"] = axis;
    return 0;
}

static int prepare_tile(Operator* op)
{
    std::vector<int> shape = op->inputs[0]->shape;
    const int axis = normalize_axis(get_int(op, "axis", 1), shape.size());
    const int tiles = get_int(op, "tiles", 0);

    if (axis < 0 || axis >= (int)shape.size() || tiles <= 0 || (axis == get_batch_index(op->inputs[0]) && tiles != 1))
    {
        fprintf(stderr, "caffe layer %s (%s): Tile requires valid axis, positive tiles and unchanged batch; normalized axis=%d rank=%zu tiles=%d\n", op->name.c_str(), op->type.c_str(), axis, shape.size(), tiles);
        return -1;
    }
    if (shape[axis] <= 0 || shape[axis] > INT_MAX / tiles)
    {
        fprintf(stderr, "caffe layer %s (%s): tiled dimension must be positive and product fit INT_MAX; dimension=%d tiles=%d\n", op->name.c_str(), op->type.c_str(), shape[axis], tiles);
        return -1;
    }
    std::vector<int> sizes(shape.size(), 1);
    sizes[axis] = tiles;
    shape[axis] *= tiles;
    op->params.clear();
    op->params["sizes"] = sizes;
    op->outputs[0]->shape = shape;
    return 0;
}

int prepare_unary(Operator* op)
{
    if (op->inputs.size() != 1 || op->outputs.size() != 1)
    {
        fprintf(stderr, "caffe layer %s (%s): expected one input and one output, got %zu and %zu\n", op->name.c_str(), op->type.c_str(), op->inputs.size(), op->outputs.size());
        return -1;
    }
    const std::string& type = op->type;
    op->outputs[0]->shape = op->inputs[0]->shape;

    if (type == "caffe.Dropout")
        return prepare_dropout(op);
    if (type == "caffe.Flatten")
        return prepare_flatten(op);
    if (type == "caffe.Permute")
        return prepare_permute(op);
    if (type == "caffe.Reorg")
        return prepare_reorg(op);
    if (type == "caffe.ShuffleChannel")
        return prepare_shuffle_channel(op);
    if (type == "caffe.Softmax")
        return prepare_softmax(op);
    if (type == "caffe.Tile")
        return prepare_tile(op);

    if (type == "caffe.Exp" || type == "caffe.Log" || type == "caffe.Power")
    {
        if (type == "caffe.Power")
        {
            if (!op->has_param("power"))
                op->params["power"] = 1.f;
        }
        else
        {
            const float base = get_float(op, "base", -1.f);
            if (base != -1.f && (base <= 0.f || (type == "caffe.Log" && base == 1.f)))
            {
                fprintf(stderr, "caffe layer %s (%s): base must be -1 or positive, and Log base cannot be 1; got %g\n", op->name.c_str(), type.c_str(), base);
                return -1;
            }
            op->params["base"] = base;
        }
        if (!op->has_param("scale"))
            op->params["scale"] = 1.f;
        if (!op->has_param("shift"))
            op->params["shift"] = 0.f;
    }
    else if (type == "caffe.Threshold")
    {
        if (!op->has_param("threshold"))
            op->params["threshold"] = 0.f;
    }
    else if (type == "caffe.AbsVal" || type == "caffe.Sigmoid" || type == "caffe.TanH")
    {
        op->type = type == "caffe.AbsVal" ? "aten::abs" : type == "caffe.Sigmoid" ? "aten::sigmoid" : "aten::tanh";
        op->params.clear();
    }
    return 0;
}

} // namespace caffe2pnnx

} // namespace pnnx
