// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LAYER_ANEGRAPH_H
#define NCNN_LAYER_ANEGRAPH_H

#include "layer.h"

namespace ncnn {

class AneGraphPrivate;

// Fused ncnn subgraph offloaded to Apple Neural Engine via ane-native MIL programs.
// Child layers, manifest and weights are serialized in standard .param/.bin files.
// On unsupported MIL ops, unsupported shapes or ANE open/evaluate errors, execution
// transparently falls back to the embedded CPU child layers.
class NCNN_EXPORT AneGraph : public Layer
{
public:
    AneGraph();
    virtual ~AneGraph();

    virtual int load_param(const ParamDict& pd);
    virtual int load_model(const ModelBin& mb);
    virtual int destroy_pipeline(const Option& opt);

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

private:
    AneGraphPrivate* const d;
    AneGraph(const AneGraph&);
    AneGraph& operator=(const AneGraph&);
};

} // namespace ncnn

#endif // NCNN_LAYER_ANEGRAPH_H
