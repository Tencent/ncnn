// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PNNX_CONVERT_CAFFE_H
#define PNNX_CONVERT_CAFFE_H

#include "ir.h"

namespace pnnx {

namespace ncnn {

int convert_caffe(Graph& graph);

} // namespace ncnn

} // namespace pnnx

#endif // PNNX_CONVERT_CAFFE_H
