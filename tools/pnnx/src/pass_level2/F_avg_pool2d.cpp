// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_level2.h"
#include "pooling.h"

namespace pnnx {

class F_avg_pool2d : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
9 8
pnnx.Input              input       0 1 input
pnnx.Input              input_1     0 1 stride
prim::Constant          op_0        0 1 kernel_size value=%kernel_size
prim::Constant          op_2        0 1 padding value=%padding
prim::Constant          op_3        0 1 ceil_mode value=%ceil_mode
prim::Constant          op_4        0 1 count_include_pad value=%count_include_pad
prim::Constant          op_5        0 1 divisor_override value=%divisor_override
aten::avg_pool2d        op_6        7 1 input kernel_size stride padding ceil_mode count_include_pad divisor_override out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "F.avg_pool2d";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& /*captured_params*/, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        const Operator* stride = matched_operators.at("op_6")->inputs[2]->producer;
        return match_pooling_stride(stride);
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        GraphRewriterPass::write(op, captured_params);

        write_pooling_stride(op);
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d, 120)

// https://github.com/pytorch/pytorch/blob/c263bd43e8e8502d4726643bc6fd046f0130ac0e/torch/onnx/symbolic_opset9.py#L1496
static int get_pool_ceil_padding(int w, int ksize, int stride, int pad)
{
    if (stride == 1)
        return 0;

    int ceiled_output_w = int(ceil((w + pad * 2 - ksize) / float(stride))) + 1;

    if ((ceiled_output_w - 1) * stride >= w + pad)
        ceiled_output_w = ceiled_output_w - 1;

    int ceil_pad = ksize - (w + pad * 2 - ((ceiled_output_w - 1) * stride + 1));

    return ceil_pad;
}

class F_avg_pool2d_onnx : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
AveragePool             op_0        1 1 input out %*=%*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "F.avg_pool2d";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        if (captured_params.find("op_0.kernel_shape") == captured_params.end())
            return false;

        if (captured_params.at("op_0.kernel_shape").type != 5 || captured_params.at("op_0.kernel_shape").ai.size() != 2)
            return false;

        if (captured_params.find("op_0.dilations") != captured_params.end())
        {
            if (captured_params.at("op_0.dilations").type != 5 || captured_params.at("op_0.dilations").ai.size() != 2)
                return false;
        }

        if (captured_params.find("op_0.strides") != captured_params.end())
        {
            if (captured_params.at("op_0.strides").type != 5 || captured_params.at("op_0.strides").ai.size() != 2)
                return false;
        }

        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            if (captured_params.at("op_0.pads").type != 5 || captured_params.at("op_0.pads").ai.size() != 4)
                return false;

            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            const int ceil_mode = captured_params.find("op_0.ceil_mode") != captured_params.end() ? captured_params.at("op_0.ceil_mode").i : 0;
            if (pads[0] != pads[2] || pads[1] != pads[3])
            {
                // ceil_mode for opset9
                const Operator* avgpool = matched_operators.at("op_0");
                const std::vector<int>& in_shape = avgpool->inputs[0]->shape;
                if (in_shape.size() < 2)
                    return false;

                const int inh = in_shape[in_shape.size() - 2];
                const int inw = in_shape[in_shape.size() - 1];
                const int kh = captured_params.at("op_0.kernel_shape").ai[0];
                const int kw = captured_params.at("op_0.kernel_shape").ai[1];
                const int dh = captured_params.find("op_0.dilations") != captured_params.end() ? captured_params.at("op_0.dilations").ai[0] : 1;
                const int dw = captured_params.find("op_0.dilations") != captured_params.end() ? captured_params.at("op_0.dilations").ai[1] : 1;
                const int sh = captured_params.find("op_0.strides") != captured_params.end() ? captured_params.at("op_0.strides").ai[0] : 1;
                const int sw = captured_params.find("op_0.strides") != captured_params.end() ? captured_params.at("op_0.strides").ai[1] : 1;

                const int keh = dh * (kh - 1) + 1;
                const int kew = dw * (kw - 1) + 1;

                int ceil_padh = get_pool_ceil_padding(inh, keh, sh, pads[0]);
                int ceil_padw = get_pool_ceil_padding(inw, kew, sw, pads[1]);

                if (ceil_mode == 0 && pads[0] + ceil_padh == pads[2] && pads[1] + ceil_padw == pads[3])
                {
                    // useless tail padding  :D
                }
                else
                {
                    return false;
                }
            }
        }

        if (captured_params.find("op_0.auto_pad") != captured_params.end())
        {
            if (captured_params.at("op_0.auto_pad").type != 4)
                return false;

            const std::string& auto_pad = captured_params.at("op_0.auto_pad").s;
            if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER")
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        op->params["kernel_size"] = captured_params.at("op_0.kernel_shape");

        if (captured_params.find("op_0.dilations") != captured_params.end())
        {
            op->params["dilation"] = captured_params.at("op_0.dilations");
        }

        if (captured_params.find("op_0.strides") != captured_params.end())
        {
            op->params["stride"] = captured_params.at("op_0.strides");
        }
        else
        {
            op->params["stride"] = {1, 1};
        }

        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            op->params["padding"] = {pads[0], pads[1]};
        }
        else
        {
            op->params["padding"] = {0, 0};
        }

        if (captured_params.find("op_0.count_include_pad") != captured_params.end())
        {
            int count_include_pad = captured_params.at("op_0.count_include_pad").i;
            op->params["count_include_pad"] = (count_include_pad != 0);
        }
        else
        {
            op->params["count_include_pad"] = false;
        }

        if (captured_params.find("op_0.ceil_mode") != captured_params.end())
        {
            int ceil_mode = captured_params.at("op_0.ceil_mode").i;
            op->params["ceil_mode"] = (ceil_mode != 0);
        }
        else
        {
            op->params["ceil_mode"] = false;
        }

        // ceil_mode for opset9
        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            if (pads[0] != pads[2] || pads[1] != pads[3])
            {
                op->params["ceil_mode"] = true;
            }
        }

        op->params["divisor_override"] = Parameter();
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d_onnx, 120)

// For stride-one SAME padding, symmetric padding of floor(kernel / 2)
// followed by cropping the extra edge for even kernels is equivalent to
// asymmetric SAME padding. Keeping padding inside AvgPool excludes the
// padded elements from the divisor, unlike a separate constant F.pad.
class F_avg_pool2d_onnx_same_exclude_pad : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
AveragePool             op_0        1 1 input out %*=%*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 input
F.avg_pool2d            pool        1 1 input pooled
Tensor.slice            crop        1 1 pooled out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        if (captured_params.find("op_0.auto_pad") == captured_params.end())
            return false;

        const std::string& auto_pad = captured_params.at("op_0.auto_pad").s;
        if (auto_pad != "SAME_UPPER" && auto_pad != "SAME_LOWER")
            return false;

        if (captured_params.find("op_0.kernel_shape") == captured_params.end())
            return false;

        const std::vector<int>& kernel = captured_params.at("op_0.kernel_shape").ai;
        if (kernel.size() != 2 || kernel[0] <= 0 || kernel[1] <= 0)
            return false;

        if (captured_params.find("op_0.strides") != captured_params.end() && captured_params.at("op_0.strides").ai != std::vector<int>{1, 1})
            return false;

        if (captured_params.find("op_0.dilations") != captured_params.end() && captured_params.at("op_0.dilations").ai != std::vector<int>{1, 1})
            return false;

        if (captured_params.find("op_0.ceil_mode") != captured_params.end() && captured_params.at("op_0.ceil_mode").i != 0)
            return false;

        if (captured_params.find("op_0.count_include_pad") != captured_params.end() && captured_params.at("op_0.count_include_pad").i != 0)
            return false;

        return captured_params.find("op_0.pads") == captured_params.end();
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        Operator* pool = ops.at("pool");
        Operator* crop = ops.at("crop");
        const std::vector<int>& kernel = captured_params.at("op_0.kernel_shape").ai;
        const bool upper = captured_params.at("op_0.auto_pad").s == "SAME_UPPER";

        pool->params["kernel_size"] = kernel;
        pool->params["stride"] = {1, 1};
        pool->params["padding"] = {kernel[0] / 2, kernel[1] / 2};
        pool->params["ceil_mode"] = false;
        pool->params["count_include_pad"] = false;
        pool->params["divisor_override"] = Parameter();

        crop->params["dims"] = std::vector<int>{-2, -1};
        crop->params["starts"] = std::vector<int>{upper && kernel[0] % 2 == 0 ? 1 : 0, upper && kernel[1] % 2 == 0 ? 1 : 0};
        crop->params["ends"] = std::vector<int>{!upper && kernel[0] % 2 == 0 ? -1 : INT_MAX, !upper && kernel[1] % 2 == 0 ? -1 : INT_MAX};
        crop->params["steps"] = {1, 1};
        crop->params["selects"] = {INT_MAX, INT_MAX};

        Operand* pooled = pool->outputs[0];
        pooled->type = pool->inputs[0]->type;
        pooled->shape = pool->inputs[0]->shape;
        if (pooled->shape.size() >= 2)
        {
            for (int i = 0; i < 2; i++)
            {
                int& size = pooled->shape[pooled->shape.size() - 2 + i];
                if (size > 0 && kernel[i] % 2 == 0)
                    size++;
            }
        }
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d_onnx_same_exclude_pad, 119)

class F_avg_pool2d_onnx_pad : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
AveragePool             op_0        1 1 input out %*=%*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 input
F.pad                   pad         1 1 input pad
F.avg_pool2d            avgpool     1 1 pad out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        if (captured_params.find("op_0.kernel_shape") == captured_params.end())
            return false;

        if (captured_params.at("op_0.kernel_shape").type != 5 || captured_params.at("op_0.kernel_shape").ai.size() != 2)
            return false;

        if (captured_params.find("op_0.dilations") != captured_params.end())
        {
            if (captured_params.at("op_0.dilations").type != 5 || captured_params.at("op_0.dilations").ai.size() != 2)
                return false;
        }

        if (captured_params.find("op_0.strides") != captured_params.end())
        {
            if (captured_params.at("op_0.strides").type != 5 || captured_params.at("op_0.strides").ai.size() != 2)
                return false;
        }

        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            if (captured_params.at("op_0.pads").type != 5 || captured_params.at("op_0.pads").ai.size() != 4)
                return false;

            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            const int ceil_mode = captured_params.find("op_0.ceil_mode") != captured_params.end() ? captured_params.at("op_0.ceil_mode").i : 0;
            if (pads[0] != pads[2] || pads[1] != pads[3])
            {
                // ceil_mode for opset9
                const Operator* avgpool = matched_operators.at("op_0");
                const std::vector<int>& in_shape = avgpool->inputs[0]->shape;
                if (in_shape.size() < 2)
                    return false;

                const int inh = in_shape[in_shape.size() - 2];
                const int inw = in_shape[in_shape.size() - 1];
                const int kh = captured_params.at("op_0.kernel_shape").ai[0];
                const int kw = captured_params.at("op_0.kernel_shape").ai[1];
                const int dh = captured_params.find("op_0.dilations") != captured_params.end() ? captured_params.at("op_0.dilations").ai[0] : 1;
                const int dw = captured_params.find("op_0.dilations") != captured_params.end() ? captured_params.at("op_0.dilations").ai[1] : 1;
                const int sh = captured_params.find("op_0.strides") != captured_params.end() ? captured_params.at("op_0.strides").ai[0] : 1;
                const int sw = captured_params.find("op_0.strides") != captured_params.end() ? captured_params.at("op_0.strides").ai[1] : 1;

                const int keh = dh * (kh - 1) + 1;
                const int kew = dw * (kw - 1) + 1;

                int ceil_padh = get_pool_ceil_padding(inh, keh, sh, pads[0]);
                int ceil_padw = get_pool_ceil_padding(inw, kew, sw, pads[1]);

                if (ceil_mode == 0 && pads[0] + ceil_padh == pads[2] && pads[1] + ceil_padw == pads[3])
                {
                    // useless tail padding  :D
                }
                else
                {
                    return false;
                }
            }
        }

        if (captured_params.find("op_0.auto_pad") != captured_params.end())
        {
            if (captured_params.at("op_0.auto_pad").type != 4)
                return false;

            const std::string& auto_pad = captured_params.at("op_0.auto_pad").s;
            if (auto_pad == "VALID")
                return false;
        }

        return true;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        Operator* op_pad = ops.at("pad");
        Operator* op_avgpool = ops.at("avgpool");

        op_pad->params["mode"] = "constant";
        op_pad->params["value"] = 0.f;

        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            op_pad->params["pad"] = std::vector<int>{pads[1], pads[3], pads[0], pads[2]};
        }

        op_avgpool->params["kernel_size"] = captured_params.at("op_0.kernel_shape");

        if (captured_params.find("op_0.dilations") != captured_params.end())
        {
            op_avgpool->params["dilation"] = captured_params.at("op_0.dilations");
        }

        if (captured_params.find("op_0.strides") != captured_params.end())
        {
            op_avgpool->params["stride"] = captured_params.at("op_0.strides");
        }
        else
        {
            op_avgpool->params["stride"] = {1, 1};
        }

        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            op_avgpool->params["padding"] = {pads[0], pads[1]};
        }
        else
        {
            op_avgpool->params["padding"] = {0, 0};
        }

        if (captured_params.find("op_0.count_include_pad") != captured_params.end())
        {
            int count_include_pad = captured_params.at("op_0.count_include_pad").i;
            op_avgpool->params["count_include_pad"] = (count_include_pad != 0);
        }
        else
        {
            op_avgpool->params["count_include_pad"] = false;
        }

        if (captured_params.find("op_0.ceil_mode") != captured_params.end())
        {
            int ceil_mode = captured_params.at("op_0.ceil_mode").i;
            op_avgpool->params["ceil_mode"] = (ceil_mode != 0);
        }
        else
        {
            op_avgpool->params["ceil_mode"] = false;
        }

        // ceil_mode for opset9
        if (captured_params.find("op_0.pads") != captured_params.end())
        {
            const std::vector<int>& pads = captured_params.at("op_0.pads").ai;
            if (pads[0] != pads[2] || pads[1] != pads[3])
            {
                op_avgpool->params["ceil_mode"] = true;
            }
        }

        op_avgpool->params["divisor_override"] = Parameter();

        // resolve auto_pad
        if (captured_params.find("op_0.auto_pad") != captured_params.end())
        {
            const std::string& auto_pad = captured_params.at("op_0.auto_pad").s;

            const int kernel_h = op_avgpool->params.at("kernel_size").ai[0];
            const int kernel_w = op_avgpool->params.at("kernel_size").ai[1];
            const int stride_h = op_avgpool->params.at("stride").ai[0];
            const int stride_w = op_avgpool->params.at("stride").ai[1];

            const int wpad = kernel_w - 1;
            const int hpad = kernel_h - 1;

            if (auto_pad == "SAME_UPPER")
            {
                op_pad->params["pad"] = std::vector<int>{wpad / 2, wpad - wpad / 2, hpad / 2, hpad - hpad / 2};
            }
            if (auto_pad == "SAME_LOWER")
            {
                op_pad->params["pad"] = std::vector<int>{wpad - wpad / 2, wpad / 2, hpad - hpad / 2, hpad / 2};
            }

            if (stride_w != 1 || stride_h != 1)
            {
                fprintf(stderr, "auto_pad %s with stride %d %d may lead to incorrect output shape\n", auto_pad.c_str(), stride_w, stride_h);
            }
        }
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d_onnx_pad, 120)

class F_avg_pool2d_tnn : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
tnn.Pooling             op_0        1 1 input out %*=%*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "F.avg_pool2d";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        const int pool_type = captured_params.at("op_0.arg0").i;
        if (pool_type != 1)
            return false;

        const int kernel_h = captured_params.at("op_0.arg1").i;
        const int kernel_w = captured_params.at("op_0.arg2").i;
        if (kernel_h == 0 && kernel_w == 0)
            return false;

        if (captured_params.find("op_0.arg11") != captured_params.end())
        {
            const int is_adaptive = captured_params.at("op_0.arg11").i;
            if (is_adaptive != 0)
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        // captured_params.at("op_0.arg0"); // pool_type
        op->params["kernel_size"] = {captured_params.at("op_0.arg1").i, captured_params.at("op_0.arg2").i};
        op->params["stride"] = {captured_params.at("op_0.arg3").i, captured_params.at("op_0.arg4").i};
        op->params["padding"] = {captured_params.at("op_0.arg5").i, captured_params.at("op_0.arg6").i};

        const int kernel_index_h = captured_params.at("op_0.arg7").i;
        const int kernel_index_w = captured_params.at("op_0.arg8").i;
        if (kernel_index_h != -1 || kernel_index_w != -1)
        {
            fprintf(stderr, "unsupported F.avg_pool2d kernel_index %d %d\n", kernel_index_h, kernel_index_w);
        }

        const int pad_type = captured_params.at("op_0.arg9").i;
        if (pad_type > 0)
        {
            fprintf(stderr, "unsupported F.avg_pool2d pad_type %d\n", pad_type);
        }

        op->params["ceil_mode"] = captured_params.at("op_0.arg10").i ? true : false;
        // captured_params.at("op_0.arg11"); // is_adaptive
        // captured_params.at("op_0.arg12"); // output_h
        // captured_params.at("op_0.arg13"); // output_w

        op->params["count_include_pad"] = false;
        op->params["divisor_override"] = Parameter();
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d_tnn, 120)

class F_avg_pool2d_caffe : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
caffe.Pooling           op_0        1 1 input out %*=%*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return !captured_params.at("op_0.global_pooling").b && captured_params.at("op_0.pool").i == 1 && !captured_params.at("op_0.explicit_padding").b;
    }

    const char* type_str() const
    {
        return "F.avg_pool2d";
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        op->params["kernel_size"] = captured_params.at("op_0.kernel_size");
        op->params["stride"] = captured_params.at("op_0.stride");
        op->params["padding"] = captured_params.at("op_0.pad");
        op->params["ceil_mode"] = captured_params.at("op_0.ceil_mode");
        op->params["count_include_pad"] = true;
        op->params["divisor_override"] = Parameter();
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d_caffe, 120)

class F_avg_pool2d_caffe_pad : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
caffe.Pooling           op_0        1 1 input out %*=%* @correction
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return !captured_params.at("op_0.global_pooling").b && captured_params.at("op_0.pool").i == 1 && captured_params.at("op_0.explicit_padding").b;
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
6 5
pnnx.Input              input       0 1 input
F.pad                   pad         1 1 input padded pad=%op_0.padding mode=constant value=0.0
F.avg_pool2d            pool        1 1 padded pooled kernel_size=%op_0.kernel_size stride=%op_0.stride padding=(0,0) ceil_mode=False count_include_pad=True divisor_override=None
pnnx.Attribute          correction  0 1 correction @data=%op_0.correction
pnnx.Expression         multiply    2 1 pooled correction out expr=mul(@0,@1)
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);

        Operator* pad = ops.at("pad");
        const std::vector<int>& padding = captured_params.at("op_0.padding").ai;
        Operand* padded = pad->outputs[0];
        padded->shape = pad->inputs[0]->shape;
        padded->shape[2] += padding[2] + padding[3];
        padded->shape[3] += padding[0] + padding[1];
        padded->type = pad->inputs[0]->type;
        if (pad->inputs[0]->params.find("__batch_index") != pad->inputs[0]->params.end())
            padded->params["__batch_index"] = pad->inputs[0]->params.at("__batch_index");

        Operand* pooled = ops.at("pool")->outputs[0];
        pooled->shape = ops.at("multiply")->outputs[0]->shape;
        pooled->type = padded->type;
        if (padded->params.find("__batch_index") != padded->params.end())
            pooled->params["__batch_index"] = padded->params.at("__batch_index");
        Operator* correction = ops.at("correction");
        correction->outputs[0]->shape = correction->attrs.at("data").shape;
        correction->outputs[0]->type = correction->attrs.at("data").type;
        if (pooled->params.find("__batch_index") != pooled->params.end())
            correction->outputs[0]->params["__batch_index"] = pooled->params.at("__batch_index");
    }
};

REGISTER_GLOBAL_PNNX_GRAPH_REWRITER_PASS(F_avg_pool2d_caffe_pad, 120)

} // namespace pnnx
