// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "prepare_roi.h"

#include "parameter.h"

#include <algorithm>
#include <cmath>
#include <stdio.h>

namespace pnnx {

namespace caffe2pnnx {

int prepare_roi(Operator* op)
{
    if (op->inputs.size() != 2 || op->outputs.size() != 1 || !op->attrs.empty())
    {
        fprintf(stderr, "caffe layer %s (%s): expected feature and ROI inputs, one output and no blobs; got %zu inputs, %zu outputs and %zu blobs\n", op->name.c_str(), op->type.c_str(), op->inputs.size(), op->outputs.size(), op->attrs.size());
        return -1;
    }
    Operand* feature = op->inputs[0];
    Operand* rois = op->inputs[1];
    const bool dynamic = rois->producer && rois->producer->type == "caffe.Proposal" && rois == rois->producer->outputs[0];
    if (dynamic)
    {
        fprintf(stderr, "caffe layer %s (%s): dynamic Proposal-to-ROI requires runtime multi-ROI support; ncnn ROI layers consume only one box\n", op->name.c_str(), op->type.c_str());
        return -1;
    }
    fprintf(stderr, "warning: caffe layer %s (%s): out-of-range ROIAlign samples, clipped ROIPooling bins and negative-half-integer PSROI endpoints may differ between Caffe and ncnn\n", op->name.c_str(), op->type.c_str());
    if (feature->shape.size() != 4 || feature->shape[0] != 1)
    {
        fprintf(stderr, "caffe layer %s (%s): feature input requires rank 4 with batch 1; rank=%zu batch=%d\n", op->name.c_str(), op->type.c_str(), feature->shape.size(), feature->shape.empty() ? -1 : feature->shape[0]);
        return -1;
    }
    if (rois->shape.size() < 2 || rois->shape[0] <= 0 || rois->shape[1] != 5)
    {
        fprintf(stderr, "caffe layer %s (%s): ROI input requires [R,5] with positive static R; rank=%zu R=%d coordinates=%d\n", op->name.c_str(), op->type.c_str(), rois->shape.size(), rois->shape.empty() ? -1 : rois->shape[0], rois->shape.size() < 2 ? -1 : rois->shape[1]);
        return -1;
    }
    for (size_t i = 2; i < rois->shape.size(); i++)
        if (rois->shape[i] != 1)
        {
            fprintf(stderr, "caffe layer %s (%s): trailing ROI dimension %zu must be 1, got %d\n", op->name.c_str(), op->type.c_str(), i, rois->shape[i]);
            return -1;
        }

    int pooled_h;
    int pooled_w;
    int channels = feature->shape[1];
    float spatial_scale;
    if (op->type == "caffe.PSROIPooling")
    {
        pooled_h = pooled_w = get_int(op, "group_size", 0);
        channels = get_int(op, "output_dim", 0);
        spatial_scale = get_float(op, "spatial_scale", 0.f);
        if ((int64_t)channels * pooled_h * pooled_w != feature->shape[1])
        {
            fprintf(stderr, "caffe layer %s (%s): output_dim %d * group_size %d * %d must equal feature channels %d\n", op->name.c_str(), op->type.c_str(), channels, pooled_h, pooled_w, feature->shape[1]);
            return -1;
        }
    }
    else
    {
        pooled_h = get_int(op, "pooled_h", 0);
        pooled_w = get_int(op, "pooled_w", 0);
        spatial_scale = get_float(op, "spatial_scale", 1.f);
    }
    if (pooled_h <= 0 || pooled_w <= 0 || channels <= 0 || !std::isfinite(spatial_scale) || spatial_scale <= 0)
    {
        fprintf(stderr, "caffe layer %s (%s): pooled dimensions/channels must be positive and spatial_scale finite and positive; pooled=%dx%d channels=%d spatial_scale=%g\n", op->name.c_str(), op->type.c_str(), pooled_h, pooled_w, channels, spatial_scale);
        return -1;
    }

    if (rois->producer->type == "pnnx.Input")
    {
        // use a box inside every feature map sharing this input
        float x = (feature->shape[3] - 1) / std::max(spatial_scale, 1.f);
        float y = (feature->shape[2] - 1) / std::max(spatial_scale, 1.f);
        if (rois->params.count("__sample_row"))
        {
            const std::vector<float>& row = rois->params.at("__sample_row").af;
            x = std::min(x, row[3]);
            y = std::min(y, row[4]);
        }
        rois->params["__sample_row"] = std::vector<float> {0.f, 0.f, 0.f, x, y};
    }

    const int count = rois->shape[0];
    op->params.clear();
    op->params["pooled_h"] = pooled_h;
    op->params["pooled_w"] = pooled_w;
    op->params["spatial_scale"] = spatial_scale;
    if (op->type == "caffe.PSROIPooling")
        op->params["output_dim"] = channels;
    op->outputs[0]->shape = {count, channels, pooled_h, pooled_w};
    op->outputs[0]->params["__batch_index"] = 233;
    return 0;
}

} // namespace caffe2pnnx

} // namespace pnnx
