// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_level2.h"

namespace pnnx {

class torch_amax : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 dim
prim::Constant          op_0        0 1 keepdim value=%keepdim
aten::amax              op_1        3 1 input dim keepdim out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "torch.amax";
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(torch_amax, 50)

class torch_amax_onnx : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
ReduceMax               op_0        1 1 input out %*=%*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "torch.amax";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.count("op_0.axes") && !captured_params.at("op_0.axes").ai.empty();
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        op->params["dim"] = captured_params.at("op_0.axes");
        op->params["keepdim"] = !captured_params.count("op_0.keepdims") || captured_params.at("op_0.keepdims").i != 0;
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(torch_amax_onnx, 52)

} // namespace pnnx
