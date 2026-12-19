// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_level5.h"

namespace pnnx {

void eliminate_rnn_zero_state(Graph& graph);
void unroll_rnn_op(Graph& graph);

} // namespace pnnx
