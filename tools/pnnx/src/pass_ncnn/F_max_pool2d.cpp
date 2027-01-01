// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_ncnn.h"
#include "insert_reshape_pooling.h"

#include <algorithm>

namespace pnnx {

namespace ncnn {

class F_max_pool2d : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.max_pool2d            op_0        1 1 input out kernel_size=%kernel_size stride=%stride dilation=(1,1) padding=%padding ceil_mode=%ceil_mode return_indices=False
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "Pooling";
    }

    const char* name_str() const
    {
        return "maxpool2d";
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& kernel_size = captured_params.at("kernel_size").ai;
        const std::vector<int>& stride = captured_params.at("stride").type == 0 ? kernel_size : captured_params.at("stride").ai;
        const std::vector<int>& padding = captured_params.at("padding").ai;

        op->params["0"] = 0;
        op->params["1"] = kernel_size[1];
        op->params["11"] = kernel_size[0];
        op->params["2"] = stride[1];
        op->params["12"] = stride[0];
        op->params["3"] = padding[1];
        op->params["13"] = padding[0];
        op->params["5"] = 1;

        if (!captured_params.at("ceil_mode").b)
            return;

        const std::vector<int>& shape = op->inputs[0]->shape;
        const bool dynamic = shape.size() < 2 || has_dynamic_pooling_input(op->inputs[0]);

        if ((dynamic || shape[shape.size() - 2] <= 0 || shape.back() <= 0)
            && kernel_size[0] == 2 && kernel_size[1] == 2
            && stride[0] == 2 && stride[1] == 2 && padding[0] == 0 && padding[1] == 0)
        {
            // same upper only pads odd input sizes for 2x2s2 max pooling
            op->params["5"] = 2;
            return;
        }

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

        if (tailpad[1] > 0)
            op->params["14"] = padding[1] + tailpad[1];
        if (tailpad[0] > 0)
            op->params["15"] = padding[0] + tailpad[0];
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_max_pool2d, 20)

class F_max_pool2d_1 : public F_max_pool2d
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.max_pool2d            op_0        1 1 input out kernel_size=%kernel_size stride=%stride padding=%padding ceil_mode=%ceil_mode return_indices=False
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_max_pool2d_1, 20)

} // namespace ncnn

} // namespace pnnx
