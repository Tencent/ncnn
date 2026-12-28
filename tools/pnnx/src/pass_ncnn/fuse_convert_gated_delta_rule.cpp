// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_convert_gated_delta_rule.h"

#include "pass_level4/dead_code_elimination.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>

namespace pnnx {

namespace ncnn {

static bool param(const Operator* op, const char* key, const Parameter& value)
{
    return op && op->has_param(key) && op->params.at(key) == value;
}

static Operator* producer(Operand* r, const char* type, size_t inputs = 1)
{
    Operator* op = r ? r->producer : 0;
    return op && op->type == type && op->inputs.size() == inputs ? op : 0;
}

static Operator* expression(Operand* r, const char* expr, size_t inputs)
{
    Operator* op = producer(r, "pnnx.Expression", inputs);
    return param(op, "expr", expr) ? op : 0;
}

static Operand* unsqueezed(Operand* r, int dim)
{
    Operator* op = producer(r, "torch.unsqueeze");
    return param(op, "dim", dim) ? op->inputs[0] : 0;
}

static Operand* summed(Operand* r, int dim, bool keepdim)
{
    Operator* op = producer(r, "torch.sum");
    return param(op, "dim", std::vector<int>{dim}) && param(op, "keepdim", keepdim) ? op->inputs[0] : 0;
}

// A single token keeps its select. For longer traces pnnx combines the
// selects into one unbind per tensor. Check the exact time index in both.
static Operand* sequence(Operand* r, int t, int len)
{
    if (len == 1)
    {
        Operator* op = producer(r, "Tensor.select");
        return param(op, "dim", 2) && param(op, "index", 0) ? op->inputs[0] : 0;
    }
    Operator* op = producer(r, "torch.unbind");
    return param(op, "dim", 2) && (int)op->outputs.size() == len && op->outputs[t] == r ? op->inputs[0] : 0;
}

static Operand* normalized(Operand* r)
{
    Operator* norm = expression(r, "mul(@0,rsqrt(add(@1,1.000000e-6)))", 2);
    if (!norm)
        return 0;
    Operator* sq = expression(summed(norm->inputs[1], -1, true), "mul(@0,@0)", 1);
    return sq && sq->inputs[0] == norm->inputs[0] ? norm->inputs[0] : 0;
}

static Operand* gate_input(Operand* r)
{
    Operator* op = producer(r, "torch.transpose");
    return param(op, "dim0", 1) && param(op, "dim1", 2) ? op->inputs[0] : 0;
}

typedef std::unordered_map<Operator*, size_t> OperatorOrder;

// The state update may precede the query projection. Place the fused layer
// after all retained inputs and before either output is read. If the query
// depends on the updated state, there is no such insertion point.
static bool replace_delta_rule(Graph& graph, OperatorOrder& order, const std::vector<Operand*>& inputs, Operand* y, Operand* final_state)
{
    // Index the graph once, and only if a match reaches this point.
    if (order.empty())
    {
        for (size_t i = 0; i < graph.ops.size(); i++)
            order[graph.ops[i]] = i;
    }

    std::vector<Operand*> outputs = {y};
    if (final_state)
        outputs.push_back(final_state);

    Operator* before = 0;
    for (Operand* output : outputs)
    {
        for (Operator* reader : output->consumers)
        {
            if (!before || order.at(reader) < order.at(before))
                before = reader;
        }
    }
    if (!before)
        return false;

    for (Operand* input : inputs)
    {
        if (input == y || input == final_state || !input->producer || order.at(input->producer) >= order.at(before))
            return false;
    }

    Operator* op = graph.new_operator_before("GatedDeltaRule", y->producer->name + "_gdr", before);
    order[op] = order.at(before);
    op->params["0"] = 1;
    op->inputs = inputs;
    for (Operand* input : inputs)
        input->consumers.push_back(op);
    op->outputs = outputs;
    for (Operand* output : op->outputs)
    {
        output->producer->outputs.clear();
        output->producer = op;
    }
    return true;
}

// Match the recurrent PyTorch fallback backwards, including all writebacks.
// Only fuse a complete sequence with identical sources at every step.
static bool fuse(Graph& graph, OperatorOrder& order, Operator* last)
{
    if (last->type != "Tensor.slice_copy" || last->outputs.size() != 1)
        return false;

    Operand* y = last->outputs[0];
    if (y->shape.size() != 4 || y->shape[0] != 1)
        return false;
    const int heads = y->shape[1];
    const int len = y->shape[2];
    const int width = y->shape[3];
    if (heads <= 0 || len <= 0 || width <= 0 || !param(last, "select", len - 1))
        return false;

    Operand* buffer = y;
    Operand* state = 0;
    Operand* final_state = 0;
    std::vector<Operand*> inputs;
    for (int t = len - 1; t >= 0; t--)
    {
        Operator* copy = producer(buffer, "Tensor.slice_copy", 2);
        if (!param(copy, "dim", 2) || !param(copy, "select", t) || !param(copy, "step", 0) || !param(copy, "start", 0) || !param(copy, "end", 0))
            return false;

        Operator* dst = producer(copy->inputs[0], "Tensor.clone");
        Operator* src = producer(copy->inputs[1], "torch.clone");
        if (!dst || !src || dst->inputs[0]->shape != y->shape)
            return false;
        buffer = dst->inputs[0];

        Operand* product = summed(src->inputs[0], -2, false);
        Operator* read = expression(product, "mul(@0,@1)", 2);
        Operator* update = 0;
        Operand* qt = 0;
        if (read)
        {
            if (state && read->inputs[0] != state)
                return false;
            update = expression(read->inputs[0], "add(@0,mul(@1,@2))", 3);
            qt = read->inputs[1];
            if (t == len - 1 && read->inputs[0]->consumers.size() > 1)
                final_state = read->inputs[0];
        }
        else if (t == len - 1)
        {
            // Without a cache output, pnnx folds the last update and
            // query read into a single expression.
            update = expression(product, "mul(add(@0,mul(@1,@2)),@3)", 4);
            if (update)
                qt = update->inputs[3];
        }
        if (!update)
            return false;

        Operator* decay = expression(update->inputs[0], "mul(@0,@1)", 2);
        Operator* delta = expression(unsqueezed(update->inputs[2], -2), "mul(sub(@0,@1),@2)", 3);
        if (!decay || !delta)
            return false;
        Operator* mem = expression(summed(delta->inputs[1], -2, false), "mul(@0,@1)", 2);
        if (!mem || mem->inputs[0] != update->inputs[0] || mem->inputs[1] != update->inputs[1])
            return false;

        Operator* reshape = producer(decay->inputs[1], "Tensor.reshape");
        if (!param(reshape, "shape", std::vector<int>{1, heads, 1, 1}))
            return false;
        Operator* exp = expression(reshape->inputs[0], "exp(@0)", 1);
        if (!exp)
            return false;

        std::vector<Operand*> step = {
            sequence(unsqueezed(qt, -1), t, len),
            sequence(unsqueezed(update->inputs[1], -1), t, len),
            sequence(delta->inputs[0], t, len),
            gate_input(sequence(exp->inputs[0], t, len)),
            gate_input(sequence(unsqueezed(delta->inputs[2], -1), t, len))};
        if (!inputs.empty() && inputs != step)
            return false;
        inputs = step;
        state = decay->inputs[0];
    }

    Operator* scale = producer(inputs[0], "pnnx.Expression");
    if (!scale || !scale->has_param("expr") || scale->params.at("expr").type != 4)
        return false;
    inputs[0] = normalized(scale->inputs[0]);
    inputs[1] = normalized(inputs[1]);
    inputs.push_back(state);
    for (const Operand* r : inputs)
        if (!r || r->type != 1)
            return false;
    const std::vector<int>& q = inputs[0]->shape;
    if (q.size() != 4 || q[0] != 1 || q[1] != heads || q[2] != len || q[3] <= 0 || inputs[1]->shape != q)
        return false;
    if (inputs[2]->shape != y->shape || inputs[3]->shape != std::vector<int>{1, len, heads} || inputs[4]->shape != inputs[3]->shape)
        return false;
    if (state->shape != std::vector<int>{1, heads, q[3], width})
        return false;

    float divisor = 0.f;
    char end = 0;
    char extra = 0;
    const std::string& expr = scale->params.at("expr").s;
    if (sscanf(expr.c_str(), "div(@0,%f%c%c", &divisor, &end, &extra) != 2 || end != ')' || divisor != sqrtf((float)q[3]))
        return false;

    // A trace with no cache folds the initial zeros into a constant.
    Operator* init = producer(state, "pnnx.Attribute", 0);
    if (init)
    {
        if (init->attrs.count("data") == 0)
            return false;
        const Attribute& a = init->attrs.at("data");
        if (a.type != 1 || a.data.empty() || !std::all_of(a.data.begin(), a.data.end(), [](char c) { return c == 0; }))
            return false;
        inputs.pop_back();
    }

    // Retain the q/k/v and output transposes. Gates already use (T,H).
    return replace_delta_rule(graph, order, inputs, y, final_state);
}

void fuse_convert_gated_delta_rule(Graph& graph)
{
    OperatorOrder order;
    const std::vector<Operator*> ops = graph.ops;
    bool changed = false;
    for (Operator* op : ops)
    {
        if (fuse(graph, order, op))
            changed = true;
    }
    if (changed)
        dead_code_elimination(graph);
}

} // namespace ncnn

} // namespace pnnx
