// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_ncnn.h"

namespace pnnx {

namespace ncnn {

class torchvision_DeformConv2d : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 offset
torchvision.ops.DeformConv2d op_0   2 1 input offset out in_channels=%in_channels out_channels=%out_channels kernel_size=%kernel_size stride=%stride padding=%padding dilation=%dilation groups=1 bias=%bias @weight @bias
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "DeformableConv2D";
    }

    const char* name_str() const
    {
        return "deformconv2d";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        // ncnn supports a single offset group
        const Operator* op = matched_operators.at("op_0");
        const std::vector<int>& kernel_size = captured_params.at("kernel_size").ai;
        const int maxk = kernel_size[0] * kernel_size[1];
        const std::vector<int>& offset_shape = op->inputs[1]->shape;
        if (offset_shape.size() != 4 || offset_shape[1] != 2 * maxk)
            return false;

        if (op->inputs.size() == 3)
        {
            const std::vector<int>& mask_shape = op->inputs[2]->shape;
            if (mask_shape.size() != 4 || mask_shape[1] != maxk)
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        bool bias = false;
        if (captured_params.at("bias").b)
        {
            for (char v : captured_attrs.at("op_0.bias").data)
            {
                if (v != 0)
                {
                    bias = true;
                    break;
                }
            }
        }

        op->params["0"] = captured_params.at("out_channels");
        op->params["1"] = captured_params.at("kernel_size").ai[1];
        op->params["11"] = captured_params.at("kernel_size").ai[0];
        op->params["2"] = captured_params.at("dilation").ai[1];
        op->params["12"] = captured_params.at("dilation").ai[0];
        op->params["3"] = captured_params.at("stride").ai[1];
        op->params["13"] = captured_params.at("stride").ai[0];
        op->params["4"] = captured_params.at("padding").ai[1];
        op->params["14"] = captured_params.at("padding").ai[0];
        op->params["5"] = bias ? 1 : 0;
        op->params["6"] = captured_attrs.at("op_0.weight").elemcount();

        op->attrs["0"] = Attribute();
        op->attrs["0"].data = {0, 0, 0, 0};
        op->attrs["1"] = captured_attrs.at("op_0.weight");
        if (bias)
            op->attrs["2"] = captured_attrs.at("op_0.bias");
    }
};

class torchvision_DeformConv2d_1 : public torchvision_DeformConv2d
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 offset
pnnx.Input              input_2     0 1 mask
torchvision.ops.DeformConv2d op_0   3 1 input offset mask out in_channels=%in_channels out_channels=%out_channels kernel_size=%kernel_size stride=%stride padding=%padding dilation=%dilation groups=1 bias=%bias @weight @bias
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(torchvision_DeformConv2d, 20)
REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(torchvision_DeformConv2d_1, 20)

} // namespace ncnn

} // namespace pnnx
