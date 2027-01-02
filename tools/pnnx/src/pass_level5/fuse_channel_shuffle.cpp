// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_channel_shuffle.h"

#include "pass_level2.h"

#include <limits.h>

namespace pnnx {

class fuse_channel_shuffle_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input       0 1 input
pnnx.Expression         op_0        1 1 input 13 expr=[int(size(@0,0)),2,int(floor_divide(size(@0,1),%groups)),int(size(@0,2)),int(size(@0,3))]
Tensor.reshape          op_1        2 1 input 13 14
pnnx.Expression         op_2        1 1 input 15 expr=[int(size(@0,0)),-1,int(size(@0,2)),int(size(@0,3))]
torch.transpose         op_3        1 1 14 16 dim0=1 dim1=2
Tensor.reshape          op_4        2 1 16 15 out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "nn.ChannelShuffle";
    }

    const char* name_str() const
    {
        return "channelshuffle";
    }
};

static int64_t shape_size(const std::vector<int>& shape)
{
    if (shape.empty())
        return 0;

    int64_t size = 1;
    for (int dim : shape)
    {
        if (dim <= 0 || size > LLONG_MAX / dim)
            return 0;
        size *= dim;
    }
    return size;
}

static std::vector<int> resolve_reshape_shape(const Operator* op, int64_t size)
{
    std::vector<int> shape = op->params.at("shape").ai;
    const std::vector<int>& inferred = op->outputs[0]->shape;
    if (shape.size() == inferred.size())
    {
        for (size_t i = 0; i < shape.size(); i++)
        {
            if (shape[i] <= 0 && inferred[i] > 0)
                shape[i] = inferred[i];
        }
    }

    // A single -1 can be independently inferred for each reshape.
    int infer_index = -1;
    int64_t known_size = 1;
    for (size_t i = 0; i < shape.size(); i++)
    {
        if (shape[i] == -1 && infer_index == -1)
        {
            infer_index = i;
            continue;
        }
        if (shape[i] <= 0 || known_size > LLONG_MAX / shape[i])
            return shape;
        known_size *= shape[i];
    }

    if (infer_index != -1 && size > 0 && size % known_size == 0 && size / known_size <= INT_MAX)
        shape[infer_index] = size / known_size;

    return shape;
}

static bool known_shape_mismatch(const std::vector<int>& a, const std::vector<int>& b)
{
    if (a.empty() || b.empty())
        return false;
    if (a.size() != b.size())
        return true;

    for (size_t i = 0; i < a.size(); i++)
    {
        if (a[i] > 0 && b[i] > 0 && a[i] != b[i])
            return true;
    }
    return false;
}

class fuse_channel_shuffle_pass_1 : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input       0 1 input
Tensor.reshape          op_0        1 1 input 13 shape=(%batch,%groups,%channels_per_group,%h,%w)
torch.transpose         op_1        1 1 13 14 dim0=1 dim1=2
Tensor.reshape          op_2        1 1 14 out shape=(%batch,%channels,%h,%w)
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "nn.ChannelShuffle";
    }

    const char* name_str() const
    {
        return "channelshuffle";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        reshape_before = false;
        reshape_after = false;

        const Operator* first = matched_operators.at("op_0");
        const Operator* last = matched_operators.at("op_2");
        const std::vector<int>& input_shape = first->inputs[0]->shape;
        const int64_t size = shape_size(input_shape);
        const std::vector<int> grouped = resolve_reshape_shape(first, size);
        result_shape = resolve_reshape_shape(last, size);

        if (grouped.size() != 5 || result_shape.size() != 4
            || known_shape_mismatch(grouped, first->outputs[0]->shape)
            || known_shape_mismatch(result_shape, last->outputs[0]->shape))
            return true;

        int channels = -1;
        if (grouped[1] > 0 && grouped[2] > 0 && grouped[1] <= INT_MAX / grouped[2])
            channels = grouped[1] * grouped[2];
        shuffle_shape = {grouped[0], channels, grouped[3], grouped[4]};

        const bool before = known_shape_mismatch(input_shape, shuffle_shape);
        const bool after = known_shape_mismatch(shuffle_shape, result_shape);
        const bool different = known_shape_mismatch(input_shape, result_shape);
        if (!before && !after && !different)
            return true;

        // Keep the grouping's physical layout, not just the final reshape shape.
        // Preserve the legacy fusion outside fully known, same-batch NCHW layouts:
        // keeping the original rank-five operations may not be supported by ncnn.
        if (input_shape.size() != 4 || size == 0 || shape_size(shuffle_shape) != size
            || shape_size(result_shape) != size || input_shape[0] != shuffle_shape[0]
            || shuffle_shape[0] != result_shape[0] || grouped[1] != captured_params.at("groups").i)
            return true;

        reshape_before = input_shape != shuffle_shape;
        reshape_after = shuffle_shape != result_shape;
        return true;
    }

    const char* replace_pattern_graph() const
    {
        if (reshape_before && reshape_after)
            return R"PNNXIR(7767517
5 4
pnnx.Input              input           0 1 input
Tensor.reshape          reshape_before  1 1 input reshaped
nn.ChannelShuffle       channelshuffle  1 1 reshaped shuffled
Tensor.reshape          reshape_after   1 1 shuffled out
pnnx.Output             output          1 0 out
)PNNXIR";

        if (reshape_before)
            return R"PNNXIR(7767517
4 3
pnnx.Input              input           0 1 input
Tensor.reshape          reshape_before  1 1 input reshaped
nn.ChannelShuffle       channelshuffle  1 1 reshaped out
pnnx.Output             output          1 0 out
)PNNXIR";

        if (reshape_after)
            return R"PNNXIR(7767517
4 3
pnnx.Input              input           0 1 input
nn.ChannelShuffle       channelshuffle  1 1 input shuffled
Tensor.reshape          reshape_after   1 1 shuffled out
pnnx.Output             output          1 0 out
)PNNXIR";

        return 0;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        op->params["groups"] = captured_params.at("groups");
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        Operator* shuffle = ops.at("channelshuffle");
        Operand* output = reshape_after ? ops.at("reshape_after")->outputs[0] : shuffle->outputs[0];
        const int input_type = reshape_before ? ops.at("reshape_before")->inputs[0]->type : shuffle->inputs[0]->type;
        const int type = input_type > 0 ? input_type : output->type;

        if (reshape_before)
        {
            Operator* reshape = ops.at("reshape_before");
            reshape->params["shape"] = shuffle_shape;
            reshape->outputs[0]->shape = shuffle_shape;
            reshape->outputs[0]->type = type;
        }

        shuffle->params["groups"] = captured_params.at("groups");

        if (reshape_after)
        {
            shuffle->outputs[0]->shape = shuffle_shape;
            shuffle->outputs[0]->type = type;
            ops.at("reshape_after")->params["shape"] = result_shape;
        }

        // Keep the matched external operand's existing metadata.
        if (output->shape.empty())
            output->shape = result_shape;
    }

private:
    mutable bool reshape_before = false;
    mutable bool reshape_after = false;
    mutable std::vector<int> shuffle_shape;
    mutable std::vector<int> result_shape;
};

class fuse_channel_shuffle_pass_2 : public fuse_channel_shuffle_pass_1
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input       0 1 input
Tensor.reshape          op_0        1 1 input 13 shape=(%batch,%groups,%channels_per_group,%h,%w)
Tensor.permute          op_1        1 1 13 14 dims=(0,2,1,3,4)
Tensor.reshape          op_2        1 1 14 out shape=(%batch,%channels,%h,%w)
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

void fuse_channel_shuffle(Graph& graph)
{
    fuse_channel_shuffle_pass a;
    fuse_channel_shuffle_pass_1 b;
    fuse_channel_shuffle_pass_2 c;
    int opindex = 0;

    pnnx_graph_rewrite(graph, &a, opindex);
    pnnx_graph_rewrite(graph, &b, opindex);
    pnnx_graph_rewrite(graph, &c, opindex);
}

} // namespace pnnx
