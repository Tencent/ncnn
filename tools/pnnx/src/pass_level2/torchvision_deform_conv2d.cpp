// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_level2.h"

namespace pnnx {

class torchvision_deform_conv2d : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
16 15
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 weight
pnnx.Input              input_2     0 1 offset
pnnx.Input              input_3     0 1 mask
pnnx.Input              input_4     0 1 bias
prim::Constant          op_0        0 1 stride_h value=%stride_h
prim::Constant          op_1        0 1 stride_w value=%stride_w
prim::Constant          op_2        0 1 pad_h value=%pad_h
prim::Constant          op_3        0 1 pad_w value=%pad_w
prim::Constant          op_4        0 1 dilation_h value=%dilation_h
prim::Constant          op_5        0 1 dilation_w value=%dilation_w
prim::Constant          op_6        0 1 groups value=%groups
prim::Constant          op_7       0 1 offset_groups value=%offset_groups
prim::Constant          op_8        0 1 use_mask value=%use_mask
torchvision::deform_conv2d op_9     14 1 input weight offset mask bias stride_h stride_w pad_h pad_w dilation_h dilation_w groups offset_groups use_mask out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "torchvision.ops.deform_conv2d";
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        op->params["stride"] = {captured_params.at("stride_h").i, captured_params.at("stride_w").i};
        op->params["padding"] = {captured_params.at("pad_h").i, captured_params.at("pad_w").i};
        op->params["dilation"] = {captured_params.at("dilation_h").i, captured_params.at("dilation_w").i};
        op->params["groups"] = captured_params.at("groups");
        if (!captured_params.at("use_mask").b)
        {
            op->inputs[3]->remove_consumer(op);
            op->inputs.erase(op->inputs.begin() + 3);
            op->inputnames.erase(op->inputnames.begin() + 3);
        }
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(torchvision_deform_conv2d, 100)

} // namespace pnnx
