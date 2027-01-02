// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PNNX_PASS_CAFFE_H
#define PNNX_PASS_CAFFE_H

#include <stdio.h>
#include "ir.h"

namespace pnnx {

int pass_caffe(Graph& graph);
int prepare_caffe_export(const Graph& graph, bool& export_onnx);
void export_caffe_python(const Graph& graph, FILE* pyfp);

} // namespace pnnx

#endif // PNNX_PASS_CAFFE_H
