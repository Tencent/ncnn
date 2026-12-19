// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "pass_ncnn.h"

namespace pnnx {

namespace ncnn {

class F_pad : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.pad                   op_0        1 1 input out pad=%pad mode=constant value=%value
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "Padding";
    }

    const char* name_str() const
    {
        return "pad";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& pad = captured_params.at("pad").ai;
        for (int x : pad)
        {
            if (x < 0)
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& pad = captured_params.at("pad").ai;

        float pad_value = 0.f;
        if (captured_params.at("value").type == 2)
            pad_value = captured_params.at("value").i;
        if (captured_params.at("value").type == 3)
            pad_value = captured_params.at("value").f;

        if (pad.size() == 2)
        {
            op->params["0"] = 0;
            op->params["1"] = 0;
            op->params["2"] = pad[0];
            op->params["3"] = pad[1];
        }
        else if (pad.size() >= 4)
        {
            op->params["0"] = pad[2];
            op->params["1"] = pad[3];
            op->params["2"] = pad[0];
            op->params["3"] = pad[1];
        }
        if (pad.size() >= 6)
        {
            op->params["7"] = pad[4];
            op->params["8"] = pad[5];
        }

        op->params["4"] = 0; // constant
        op->params["5"] = pad_value;
        op->params["6"] = 0; // per_channel_pad_data_size
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad, 20)

class F_pad_circular : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.pad                   op_0        1 1 input out pad=(%left,%right) mode=circular value=*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input       0 1 input
Crop                    tail        1 1 input a
Crop                    head        1 1 input b 9=(0) 10=(%right) 11=(-1)
Concat                  concat      3 1 a input b out 0=-1
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("left").i > 0 && captured_params.at("right").i > 0;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        GraphRewriterPass::write(ops, captured_params);
        if (ops.count("tail"))
        {
            // a negative start of -233 means the beginning of the axis in crop
            Operator* tail = ops.at("tail");
            tail->params["19"] = "-(0w," + std::to_string(captured_params.at("left").i) + ")";
            tail->params["20"] = "0w";
            tail->params["21"] = "-1";
        }
    }
};

class F_pad_circular_1 : public F_pad_circular
{
public:
    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 input
Crop                    tail        1 1 input a
Concat                  concat      2 1 a input out 0=-1
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("left").i > 0 && captured_params.at("right").i == 0;
    }
};

class F_pad_circular_2 : public F_pad_circular
{
public:
    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 input
Crop                    head        1 1 input a 9=(0) 10=(%right) 11=(-1)
Concat                  concat      2 1 input a out 0=-1
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("left").i == 0 && captured_params.at("right").i > 0;
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad_circular, 20)
REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad_circular_1, 20)
REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad_circular_2, 20)

class F_pad_1 : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.pad                   op_0        1 1 input out pad=%pad mode=%mode value=None
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "Padding";
    }

    const char* name_str() const
    {
        return "pad";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        const std::string& mode = captured_params.at("mode").s;
        if (mode != "constant" && mode != "replicate" && mode != "reflect")
            return false;

        const std::vector<int>& pad = captured_params.at("pad").ai;
        for (int x : pad)
        {
            if (x < 0)
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& pad = captured_params.at("pad").ai;
        const std::string& mode = captured_params.at("mode").s;

        if (pad.size() == 2)
        {
            op->params["0"] = 0;
            op->params["1"] = 0;
            op->params["2"] = pad[0];
            op->params["3"] = pad[1];
        }
        else if (pad.size() >= 4)
        {
            op->params["0"] = pad[2];
            op->params["1"] = pad[3];
            op->params["2"] = pad[0];
            op->params["3"] = pad[1];
        }
        if (pad.size() >= 6)
        {
            op->params["7"] = pad[4];
            op->params["8"] = pad[5];
        }

        if (mode == "constant")
            op->params["4"] = 0;
        if (mode == "reflect")
            op->params["4"] = 2;
        if (mode == "replicate")
            op->params["4"] = 1;

        op->params["5"] = 0; // value
        op->params["6"] = 0; // per_channel_pad_data_size
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad_1, 20)

class F_pad_2 : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.pad                   op_0        1 1 input out pad=%pad mode=constant value=%value
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "Crop";
    }

    const char* name_str() const
    {
        return "pad";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& pad = captured_params.at("pad").ai;
        for (int x : pad)
        {
            if (x > 0)
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& pad = captured_params.at("pad").ai;

        std::vector<int> starts;
        std::vector<int> ends;
        std::vector<int> axes;

        if (pad.size() == 2)
        {
            starts = {-pad[0]};
            ends = {pad[1]};
            axes = {-1};
        }
        else if (pad.size() == 4)
        {
            starts = {-pad[2], -pad[0]};
            ends = {pad[3], pad[1]};
            axes = {-2, -1};
        }
        else if (pad.size() == 6)
        {
            starts = {-pad[4], -pad[2], -pad[0]};
            ends = {pad[5], pad[3], pad[1]};
            axes = {-3, -2, -1};
        }

        op->params["9"] = starts;
        op->params["10"] = ends;
        op->params["11"] = axes;
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad_2, 20)

class F_pad_3 : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 input
F.pad                   op_0        1 1 input out pad=%pad mode=%mode value=None
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "Padding";
    }

    const char* name_str() const
    {
        return "pad";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        const std::string& mode = captured_params.at("mode").s;
        if (mode != "constant" && mode != "replicate" && mode != "reflect")
            return false;

        const std::vector<int>& pad = captured_params.at("pad").ai;
        for (int x : pad)
        {
            if (x < 0)
                return false;
        }

        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        const std::vector<int>& pad = captured_params.at("pad").ai;

        std::vector<int> starts;
        std::vector<int> ends;
        std::vector<int> axes;

        if (pad.size() == 2)
        {
            starts = {-pad[0]};
            ends = {pad[1]};
            axes = {-1};
        }
        else if (pad.size() == 4)
        {
            starts = {-pad[2], -pad[0]};
            ends = {pad[3], pad[1]};
            axes = {-2, -1};
        }
        else if (pad.size() == 6)
        {
            starts = {-pad[4], -pad[2], -pad[0]};
            ends = {pad[5], pad[3], pad[1]};
            axes = {-3, -2, -1};
        }

        op->params["9"] = starts;
        op->params["10"] = ends;
        op->params["11"] = axes;
    }
};

REGISTER_GLOBAL_PNNX_NCNN_GRAPH_REWRITER_PASS(F_pad_3, 20)

} // namespace ncnn

} // namespace pnnx
