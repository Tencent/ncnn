// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_ncnn.h"

namespace pnnx {

namespace ncnn {

void insert_reshape_pooling(Graph& graph);
void write_pooling2d_params(Operator* op, const std::map<std::string, Parameter>& captured_params, int pooling_type);

} // namespace ncnn

} // namespace pnnx
