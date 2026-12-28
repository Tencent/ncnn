// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_convert_gated_delta_rule.h"

#include "pass_level4/dead_code_elimination.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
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
static bool replace_delta_rule(Graph& graph, OperatorOrder& order, std::vector<Operand*>& inputs, Operand* y, Operand* final_state)
{
    Operand* state = inputs.back();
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

    // Retain the q/k/v and output transposes. Gates already use (T,H).
    return replace_delta_rule(graph, order, inputs, y, final_state);
}

// The chunked fallback solves the same unit lower triangular system twice.
// Verify the full causal mask, both right-hand sides and every chunk's
// state dependency. A triangular solve alone does not imply a delta rule.
static Operator* triangular(Operand* r)
{
    Operator* op = producer(r, "aten::linalg_solve_triangular", 5);
    if (!op || !expression(op->inputs[2], "False", 0) || !expression(op->inputs[3], "True", 0) || !expression(op->inputs[4], "True", 0))
        return 0;
    return op;
}

static Operand* transposed(Operand* r)
{
    Operator* op = producer(r, "torch.transpose");
    return param(op, "dim0", -1) && param(op, "dim1", -2) ? op->inputs[0] : 0;
}

static Operand* reshaped(Operand* r, const std::vector<int>& shape)
{
    Operator* op = producer(r, "Tensor.reshape");
    return param(op, "shape", shape) ? op->inputs[0] : 0;
}

static Operand* unpad(Operand* r, int pad, bool gate)
{
    if (!pad)
        return r;
    Operator* op = producer(r, "F.pad");
    const std::vector<int> pads = gate ? std::vector<int>{0, pad} : std::vector<int>{0, 0, 0, pad};
    return param(op, "mode", "constant") && param(op, "value", Parameter()) && param(op, "pad", pads) ? op->inputs[0] : 0;
}

static Operand* chunk_at(Operand* r, int t, int chunks)
{
    // If the final state is dead, only the first chunks-1 selects survive.
    Operator* op = producer(r, "Tensor.select");
    if (op)
        return param(op, "dim", 2) && param(op, "index", t) ? op->inputs[0] : 0;
    return sequence(r, t, chunks);
}

static bool causal_mask(Operand* r, int size)
{
    Operator* op = producer(r, "pnnx.Attribute", 0);
    if (!op || !op->has_attr("data"))
        return false;
    const Attribute& a = op->attrs.at("data");
    if (a.type != 9 || a.shape != std::vector<int>{size, size} || a.data.size() != (size_t)size * size)
        return false;
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            if ((a.data[(size_t)i * size + j] != 0) != (j > i))
                return false;
    return true;
}

// All scan steps must refer to the same two solves, query and attention.
// The last two sources are absent in a single chunk with no state output.
struct ChunkSources
{
    Operand* values;
    Operand* keys;
    Operand* query;
    Operand* attention;
    Operand* decay;
    Operand* weighted_key;
};

static bool chunk_inputs(const ChunkSources& src, int heads, int chunks, int size, int len, int width, std::vector<Operand*>& inputs)
{
    Operator* values = triangular(src.values);
    Operator* keys = triangular(src.keys);
    Operator* read = expression(src.query, "mul(@0,@1)", 2);
    Operator* intra = expression(src.attention, "mul(@0,@1)", 2);
    if (!values || !keys || !read || !intra || values->inputs[0] != keys->inputs[0])
        return false;

    Operator* system = expression(keys->inputs[0], "mul(@0,@1)", 2);
    Operator* rhs = expression(keys->inputs[1], "mul(@0,@1)", 2);
    if (!system || !rhs || system->inputs[1] != intra->inputs[1] || rhs->inputs[1] != read->inputs[1])
        return false;
    Operator* kk = producer(system->inputs[0], "torch.matmul", 2);
    Operator* qk = producer(intra->inputs[0], "torch.matmul", 2);
    if (!kk || !qk || kk->inputs[0] != rhs->inputs[0] || qk->inputs[0] != read->inputs[0])
        return false;
    Operand* key = transposed(kk->inputs[1]);
    if (!key || transposed(qk->inputs[1]) != key || key->shape.size() != 5 || key->shape[4] <= 0)
        return false;

    Operator* pairwise = expression(intra->inputs[1], "exp(@0)", 1);
    Operator* decay = expression(unsqueezed(read->inputs[1], -1), "exp(@0)", 1);
    if (!pairwise || !decay)
        return false;
    Operator* mask = producer(pairwise->inputs[0], "Tensor.masked_fill", 2);
    if (!param(mask, "value", -std::numeric_limits<float>::infinity()) || !causal_mask(mask->inputs[1], size))
        return false;
    Operator* diff = expression(mask->inputs[0], "sub(@0,@1)", 2);
    Operand* cumulative = decay->inputs[0];
    Operator* sum = producer(cumulative, "torch.cumsum");
    if (!param(sum, "dim", 3) || !diff || unsqueezed(diff->inputs[0], 4) != cumulative || unsqueezed(diff->inputs[1], 3) != cumulative)
        return false;

    if (src.decay)
    {
        // State update uses the decay at the last position of each chunk.
        Operator* end = expression(reshaped(src.decay, {1, heads, chunks, 1, 1}), "exp(@0)", 1);
        Operator* weighted = expression(src.weighted_key, "mul(@0,@1)", 2);
        if (!end || !weighted || weighted->inputs[0] != key)
            return false;
        Operator* select = producer(end->inputs[0], "Tensor.select");
        Operator* relative = expression(unsqueezed(weighted->inputs[1], -1), "exp(sub(@0,@1))", 2);
        if (!param(select, "dim", 3) || !param(select, "index", -1) || select->inputs[0] != cumulative || !relative || relative->inputs[1] != cumulative)
            return false;
        Operator* tail = producer(relative->inputs[0], "Tensor.slice");
        if (!param(tail, "dim", 3) || !param(tail, "start", -1) || !param(tail, "end", INT_MAX) || !param(tail, "step", 1) || tail->inputs[0] != cumulative)
            return false;
    }

    const int dim = key->shape[4];
    const std::vector<int> qshape = {1, heads, chunks, size, dim};
    const int pad = chunks * size - len;
    Operand* k = reshaped(key, qshape);
    Operator* kb = expression(reshaped(kk->inputs[0], qshape), "mul(@0,@1)", 2);
    Operator* vb = expression(reshaped(values->inputs[1], {1, heads, chunks, size, width}), "mul(@0,@1)", 2);
    if (!k || !kb || !vb || kb->inputs[0] != k || unsqueezed(kb->inputs[1], -1) != unsqueezed(vb->inputs[1], -1))
        return false;

    Operator* scale = producer(unpad(reshaped(read->inputs[0], qshape), pad, false), "pnnx.Expression");
    if (!scale || !scale->has_param("expr") || scale->params.at("expr").type != 4)
        return false;
    float factor = 0.f;
    char end = 0;
    char extra = 0;
    if (sscanf(scale->params.at("expr").s.c_str(), "mul(@0,%f%c%c", &factor, &end, &extra) != 2 || end != ')' || factor != (float)(1.0 / sqrt((double)dim)))
        return false;

    inputs = {normalized(scale->inputs[0]), normalized(unpad(k, pad, false)), unpad(vb->inputs[0], pad, false),
              gate_input(unpad(reshaped(sum->inputs[0], {1, heads, chunks, size}), pad, true)),
              gate_input(unpad(unsqueezed(kb->inputs[1], -1), pad, true))};
    for (const Operand* input : inputs)
        if (!input || input->type != 1)
            return false;
    return inputs[0]->shape == std::vector<int>{1, heads, len, dim} && inputs[1]->shape == inputs[0]->shape
           && inputs[2]->shape == std::vector<int>{1, heads, len, width} && inputs[3]->shape == std::vector<int>{1, len, heads} && inputs[4]->shape == inputs[3]->shape;
}

static bool fuse_chunk(Graph& graph, OperatorOrder& order, Operator* last)
{
    if ((last->type != "Tensor.slice" && last->type != "Tensor.reshape") || last->outputs.size() != 1)
        return false;
    Operand* y = last->outputs[0];
    if (y->shape.size() != 4 || y->shape[0] != 1 || y->type != 1)
        return false;
    const int heads = y->shape[1];
    const int len = y->shape[2];
    const int width = y->shape[3];
    if (heads <= 0 || len <= 0 || width <= 0)
        return false;

    Operand* flat = y;
    if (last->type == "Tensor.slice")
    {
        if (last->inputs.size() != 1 || !param(last, "dim", 2) || !param(last, "start", 0) || !param(last, "end", len) || !param(last, "step", 1))
            return false;
        flat = last->inputs[0];
    }
    Operand* buffer = reshaped(flat, flat->shape);
    if (!buffer || buffer->shape.size() != 5 || buffer->shape[0] != 1 || buffer->shape[1] != heads || buffer->shape[4] != width)
        return false;
    const int chunks = buffer->shape[2];
    const int size = buffer->shape[3];
    if (size <= 0 || chunks != (len - 1) / size + 1 || chunks > INT_MAX / size || flat->shape != std::vector<int>{1, heads, chunks * size, width})
        return false;

    Operand* state = 0;
    Operator* final_update = 0;
    ChunkSources src = {};
    for (int t = chunks - 1; t >= 0; t--)
    {
        Operator* copy = producer(buffer, "Tensor.slice_copy", 2);
        if (!param(copy, "dim", 2) || !param(copy, "select", t) || !param(copy, "start", 0) || !param(copy, "end", 0) || !param(copy, "step", 0))
            return false;
        Operator* dst = producer(copy->inputs[0], "Tensor.clone");
        Operator* val = producer(copy->inputs[1], "torch.clone");
        if (!dst || !val || dst->inputs[0]->shape != buffer->shape)
            return false;
        buffer = dst->inputs[0];
        Operator* add = expression(val->inputs[0], "add(@0,@1)", 2);
        if (!add)
            return false;
        Operator* inter = producer(add->inputs[0], "torch.matmul", 2);
        Operator* intra = producer(add->inputs[1], "torch.matmul", 2);
        if (!inter || !intra)
            return false;
        Operand* delta = intra->inputs[1];
        Operator* sub = expression(delta, "sub(@0,@1)", 2);
        Operator* pred = sub ? producer(sub->inputs[1], "torch.matmul", 2) : 0;
        if (!pred || pred->inputs[1] != inter->inputs[1])
            return false;

        // Follow the second consumer of the correction to the state update.
        if (delta->consumers.size() > 2)
            return false;
        if (t == chunks - 1 && delta->consumers.size() == 2)
        {
            Operator* write = delta->consumers[0] == intra ? delta->consumers[1] : delta->consumers[0];
            if (write->outputs.size() != 1 || write->outputs[0]->consumers.size() != 1)
                return false;
            final_update = write->outputs[0]->consumers[0];
            if (final_update->outputs.size() != 1)
                return false;
            state = final_update->outputs[0];
        }
        ChunkSources step = {chunk_at(sub->inputs[0], t, chunks), chunk_at(pred->inputs[0], t, chunks),
                             chunk_at(inter->inputs[0], t, chunks), chunk_at(intra->inputs[0], t, chunks), 0, 0};
        if (state)
        {
            Operator* update = expression(state, "add(mul(@0,@1),@2)", 3);
            if (!update || update->inputs[0] != inter->inputs[1])
                return false;
            Operator* write = producer(update->inputs[2], "torch.matmul", 2);
            if (!write || write->inputs[1] != delta)
                return false;
            step.decay = chunk_at(update->inputs[1], t, chunks);
            step.weighted_key = chunk_at(transposed(write->inputs[0]), t, chunks);
            if (!step.decay || !step.weighted_key)
                return false;
        }
        if (t != chunks - 1 && (step.values != src.values || step.keys != src.keys || step.query != src.query || step.attention != src.attention))
            return false;
        if (src.decay && (step.decay != src.decay || step.weighted_key != src.weighted_key))
            return false;
        src = step;
        state = inter->inputs[1];
    }

    std::vector<Operand*> inputs;
    if (!chunk_inputs(src, heads, chunks, size, len, width, inputs))
        return false;
    if (state->type != 1 || state->shape != std::vector<int>{1, heads, inputs[0]->shape[3], width})
        return false;
    inputs.push_back(state);
    return replace_delta_rule(graph, order, inputs, y, final_update ? final_update->outputs[0] : 0);
}

void fuse_convert_gated_delta_rule(Graph& graph)
{
    OperatorOrder order;
    const std::vector<Operator*> ops = graph.ops;
    bool changed = false;
    for (Operator* op : ops)
    {
        if (fuse(graph, order, op) || fuse_chunk(graph, order, op))
            changed = true;
    }
    if (changed)
        dead_code_elimination(graph);
}

} // namespace ncnn

} // namespace pnnx
