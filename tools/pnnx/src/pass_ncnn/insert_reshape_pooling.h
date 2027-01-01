// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_ncnn.h"

namespace pnnx {

namespace ncnn {

bool has_dynamic_pooling_input(const Operand* input);
void insert_reshape_pooling(Graph& graph);

} // namespace ncnn

} // namespace pnnx
