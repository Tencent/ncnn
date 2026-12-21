// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_static_deformconv2d.h"

#include "pass_level2.h"

#include <algorithm>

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
pnnx.Attribute          op_weight   0 1 weight @data=(%out_channels,%in_channels_per_group,%kh,%kw)f32
pnnx.Attribute          op_bias     0 1 bias @data=(%out_channels)f32
torchvision.ops.deform_conv2d op_0  4 1 input offset weight bias out stride=%stride padding=%padding dilation=%dilation #input=(?,%in_channels,?,?)
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 offset
torchvision.ops.DeformConv2d deformconv  2 1 input offset out in_channels=%in_channels out_channels=%out_channels kernel_size=(%kh,%kw) stride=%stride padding=%padding dilation=%dilation bias=True @weight=%op_weight.data @bias=%op_bias.data
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        const int in_channels = captured_params.at("in_channels").i;
        const int in_channels_per_group = captured_params.at("in_channels_per_group").i;
        return in_channels > 0 && in_channels_per_group > 0;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);

        const int in_channels = captured_params.at("in_channels").i;
        const int in_channels_per_group = captured_params.at("in_channels_per_group").i;
        Operator* op = ops.at("deformconv");
        op->params["groups"] = in_channels / in_channels_per_group;

        // torchvision supplies a zero tensor for bias=False
        const std::vector<char>& bias = op->attrs.at("bias").data;
        if (std::all_of(bias.begin(), bias.end(), [](char v) { return v == 0; }))
        {
            op->params["bias"] = false;
            op->attrs.erase("bias");
        }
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
pnnx.Attribute          op_weight   0 1 weight @data=(%out_channels,%in_channels_per_group,%kh,%kw)f32
pnnx.Attribute          op_bias     0 1 bias @data=(%out_channels)f32
torchvision.ops.deform_conv2d op_0  5 1 input offset weight bias mask out stride=%stride padding=%padding dilation=%dilation #input=(?,%in_channels,?,?)
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 offset
pnnx.Input              input_2     0 1 mask
torchvision.ops.DeformConv2d deformconv  3 1 input offset mask out in_channels=%in_channels out_channels=%out_channels kernel_size=(%kh,%kw) stride=%stride padding=%padding dilation=%dilation bias=True @weight=%op_weight.data @bias=%op_bias.data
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
