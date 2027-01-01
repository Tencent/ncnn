// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "lower_exp_log.h"

#include "parameter.h"
#include "pass_level2.h"

#include <cmath>

namespace pnnx {

namespace caffe2pnnx {

class lower_exp_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input           0 1 input
caffe.Exp               op_0            1 1 input out base=%base scale=%scale shift=%shift
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input           0 1 input
prim::Constant          scale           0 1 scale value=%scale
prim::Constant          shift           0 1 shift value=%shift
aten::mul               mul             2 1 input scale scaled
aten::add               affine          2 1 scaled shift affine
aten::exp               exp             1 1 affine out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("base").f == -1.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        for (const char* name : {"scale", "shift"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul", "affine"});
    }
};

class lower_exp_base_pass : public lower_exp_pass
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
prim::Constant          base            0 1 base value=%base
aten::pow               pow             2 1 base affine out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("base").f != -1.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        for (const char* name : {"scale", "shift", "base"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul", "affine"});
    }
};

class lower_log_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input           0 1 input
caffe.Log               op_0            1 1 input out base=%base scale=%scale shift=%shift
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input           0 1 input
prim::Constant          scale           0 1 scale value=%scale
prim::Constant          shift           0 1 shift value=%shift
aten::mul               mul             2 1 input scale scaled
aten::add               affine          2 1 scaled shift affine
aten::log               log             1 1 affine out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("base").f == -1.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        for (const char* name : {"scale", "shift"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul", "affine"});
    }
};

class lower_log_base_pass : public lower_log_pass
{
public:
    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
9 8
pnnx.Input              input           0 1 input
prim::Constant          scale           0 1 scale value=%scale
prim::Constant          shift           0 1 shift value=%shift
aten::mul               mul             2 1 input scale scaled
aten::add               affine          2 1 scaled shift affine
prim::Constant          log_base        0 1 log_base
aten::log               log             1 1 affine log
aten::div               div             2 1 log log_base out
pnnx.Output             output          1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, Parameter>& captured_params) const
    {
        return captured_params.at("base").f != -1.f;
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        GraphRewriterPass::write(ops, captured_params, captured_attrs);
        ops.at("log_base")->params["value"] = std::log(captured_params.at("base").f);
        for (const char* name : {"scale", "shift", "log_base"})
            ops.at(name)->outputs[0]->type = 1;

        set_intermediate_shapes(ops, ops.at("mul")->inputs[0], {"mul", "affine", "log"});
    }
};

void lower_exp_log(Graph& graph)
{
    int opindex = 0;
    lower_exp_pass a;
    pnnx_graph_rewrite(graph, &a, opindex);
    lower_exp_base_pass b;
    pnnx_graph_rewrite(graph, &b, opindex);
    lower_log_pass c;
    pnnx_graph_rewrite(graph, &c, opindex);
    lower_log_base_pass d;
    pnnx_graph_rewrite(graph, &d, opindex);
}

} // namespace caffe2pnnx

} // namespace pnnx
