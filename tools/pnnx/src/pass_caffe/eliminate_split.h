// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "ir.h"

namespace pnnx {

namespace caffe2pnnx {

int eliminate_split(Graph& graph);
void bypass_split(Graph& graph, Operator* op);

} // namespace caffe2pnnx

} // namespace pnnx
