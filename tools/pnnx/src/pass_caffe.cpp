// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_caffe.h"

#include "pass_caffe/eliminate_split.h"
#include "pass_caffe/lower_bnll.h"
#include "pass_caffe/lower_exp_log.h"
#include "pass_caffe/lower_power.h"
#include "pass_caffe/lower_threshold.h"
#include "pass_caffe/prepare_embed.h"
#include "pass_caffe/prepare_graph.h"

namespace pnnx {

int pass_caffe(Graph& graph)
{
    if (caffe2pnnx::eliminate_split(graph) != 0)
        return -1;

    if (caffe2pnnx::prepare_embed_indices(graph) != 0)
        return -1;

    if (caffe2pnnx::prepare_graph(graph) != 0)
        return -1;

    caffe2pnnx::lower_exp_log(graph);
    caffe2pnnx::lower_threshold(graph);
    caffe2pnnx::lower_bnll(graph);
    caffe2pnnx::lower_power(graph);
    return 0;
}

} // namespace pnnx
