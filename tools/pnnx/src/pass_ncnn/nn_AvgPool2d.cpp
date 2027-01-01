// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_ncnn.h"
#include "insert_reshape_pooling.h"

#include <algorithm>

namespace pnnx {

namespace ncnn {

class nn_AvgPool2d : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
nn.AvgPool2d            op_0        1 1 input out kernel_size=%kernel_size stride=%stride padding=%padding ceil_mode=%ceil_mode count_include_pad=%count_include_pad divisor_override=%divisor_override
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "Pooling";
    }

    const char* name_str() const
    {
        return "avgpool2d";
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        if (captured_params.at("divisor_override").type != 0)
        {
            fprintf(stderr, "unsupported avgpool2d divisor_override\n");
            return;
        }

        const std::vector<int>& kernel_size = captured_params.at("kernel_size").ai;
        const std::vector<int>& stride = captured_params.at("stride").ai;
        const std::vector<int>& padding = captured_params.at("padding").ai;

        op->params["0"] = 1;
        op->params["1"] = kernel_size[1];
        op->params["11"] = kernel_size[0];
        op->params["2"] = stride[1];
        op->params["12"] = stride[0];
        op->params["3"] = padding[1];
        op->params["13"] = padding[0];
        op->params["5"] = 1;
        op->params["6"] = captured_params.at("count_include_pad").b ? 1 : 0;

        if (!captured_params.at("ceil_mode").b)
            return;

        const std::vector<int>& shape = op->inputs[0]->shape;
        const bool dynamic = shape.size() < 2 || has_dynamic_pooling_input(op->inputs[0]);

        // the last window must start before the right or bottom padding
        int tailpad[2];
        for (int i = 0; i < 2; i++)
        {
            tailpad[i] = std::min(stride[i], kernel_size[i] - padding[i]) - 1;

            // trim unused padding after the last window for known sizes
            const int size = dynamic ? -1 : shape[shape.size() - 2 + i];
            if (size > 0)
            {
                const int unused = (size + padding[i] * 2 + tailpad[i] - kernel_size[i]) % stride[i];
                tailpad[i] = std::max(0, tailpad[i] - unused);
            }
        }

        if (tailpad[0] == 0 && tailpad[1] == 0)
            return;

        // avgpool2d_padding matches both parameters for F.avg_pool2d and nn.AvgPool2d
        op->params["14"] = padding[1] + tailpad[1];
        op->params["15"] = padding[0] + tailpad[0];
        if (padding[0] == 0 && padding[1] == 0)
            op->params["6"] = 0;
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(nn_AvgPool2d, 20)

} // namespace ncnn

} // namespace pnnx
