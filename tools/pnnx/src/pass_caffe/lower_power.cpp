// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "lower_power.h"

#include "parameter.h"
#include "pass_level2.h"

namespace pnnx {

namespace caffe2pnnx {

class lower_power_1_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input           0 1 input
caffe.Power             op_0            1 1 input out power=%power scale=%scale shift=%shift
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
6 5
pnnx.Input              input           0 1 input
prim::Constant          scale           0 1 scale value=%scale
prim::Constant          shift           0 1 shift value=%shift
aten::mul               mul             2 1 input scale scaled
aten::add               affine          2 1 scaled shift out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("power").f == 1.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        for (const char* name : {"scale", "shift"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul"});
    }
};

class lower_power_2_pass : public lower_power_1_pass
{
public:
    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input           0 1 input
prim::Constant          scale           0 1 scale value=%scale
prim::Constant          shift           0 1 shift value=%shift
aten::mul               mul             2 1 input scale scaled
aten::add               affine          2 1 scaled shift affine
aten::mul               square          2 1 affine affine out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("power").f == 2.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        for (const char* name : {"scale", "shift"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul", "affine"});
    }
};

class lower_power_3_pass : public lower_power_1_pass
{
public:
    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
8 7
pnnx.Input              input           0 1 input
prim::Constant          scale           0 1 scale value=%scale
prim::Constant          shift           0 1 shift value=%shift
aten::mul               mul             2 1 input scale scaled
aten::add               affine          2 1 scaled shift affine
aten::mul               square          2 1 affine affine square
aten::mul               cube            2 1 square affine out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("power").f == 3.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        for (const char* name : {"scale", "shift"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul", "affine", "square"});
    }
};

void lower_power(Graph& graph)
{
    int opindex = 0;
    lower_power_1_pass a;
    pnnx_graph_rewrite(graph, &a, opindex);
    lower_power_2_pass b;
    pnnx_graph_rewrite(graph, &b, opindex);
    lower_power_3_pass c;
    pnnx_graph_rewrite(graph, &c, opindex);
}

} // namespace caffe2pnnx

} // namespace pnnx
