// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_static_deformconv2d.h"

#include "pass_level2.h"

namespace pnnx {

class fuse_static_deformconv2d_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
6 5
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 offset
pnnx.Attribute          op_weight   0 1 weight @data
pnnx.Attribute          op_bias     0 1 bias @data
torchvision.ops.deform_conv2d op_0  4 1 input weight offset bias out stride=%stride padding=%padding dilation=%dilation groups=%groups
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "torchvision.ops.DeformConv2d";
    }

    bool match(const std::map<std::string, Parameter>& /*captured_params*/, const std::map<std::string, Attribute>& captured_attrs) const
    {
        return captured_attrs.at("op_weight.data").shape.size() == 4;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(op, captured_params);

        const std::vector<int>& shape = captured_attrs.at("op_weight.data").shape;
        op->params["in_channels"] = shape[1] * captured_params.at("groups").i;
        op->params["out_channels"] = shape[0];
        op->params["kernel_size"] = {shape[2], shape[3]};
        op->params["bias"] = true;
        op->attrs["weight"] = captured_attrs.at("op_weight.data");
        op->attrs["bias"] = captured_attrs.at("op_bias.data");
    }
};

class fuse_static_deformconv2d_pass_1 : public fuse_static_deformconv2d_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 offset
pnnx.Input              input_2     0 1 mask
pnnx.Attribute          op_weight   0 1 weight @data
pnnx.Attribute          op_bias     0 1 bias @data
torchvision.ops.deform_conv2d op_0  5 1 input weight offset mask bias out stride=%stride padding=%padding dilation=%dilation groups=%groups
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

void fuse_static_deformconv2d(Graph& graph)
{
    fuse_static_deformconv2d_pass a;
    fuse_static_deformconv2d_pass_1 b;
    int opindex = 0;

    pnnx_graph_rewrite(graph, &a, opindex);
    pnnx_graph_rewrite(graph, &b, opindex);
}

} // namespace pnnx
