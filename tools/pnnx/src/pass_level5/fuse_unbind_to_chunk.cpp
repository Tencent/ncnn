// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_unbind_to_chunk.h"

#include "pass_level2.h"

namespace pnnx {

// torch multihead attention unpacks the last dimension of packed kv and qkv
class fuse_unbind_to_chunk_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
8 7
pnnx.Input              input       0 1 input
Tensor.unflatten        op_0        1 1 input a dim=-1 sizes=(2,%size)
torch.unsqueeze         op_1        1 1 a b dim=0
torch.transpose         op_2        1 1 b c dim0=0 dim1=-2
torch.squeeze           op_3        1 1 c d dim=-2
torch.unbind            op_4        1 2 d k v dim=0
pnnx.Output             output_0    1 0 k
pnnx.Output             output_1    1 0 v
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 input
torch.chunk             chunk       1 2 input k v chunks=2 dim=-1
pnnx.Output             output_0    1 0 k
pnnx.Output             output_1    1 0 v
)PNNXIR";
    }
};

class fuse_unbind_to_chunk_pass_1 : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
9 8
pnnx.Input              input       0 1 input
Tensor.unflatten        op_0        1 1 input a dim=-1 sizes=(3,%size)
torch.unsqueeze         op_1        1 1 a b dim=0
torch.transpose         op_2        1 1 b c dim0=0 dim1=-2
torch.squeeze           op_3        1 1 c d dim=-2
torch.unbind            op_4        1 3 d q k v dim=0
pnnx.Output             output_0    1 0 q
pnnx.Output             output_1    1 0 k
pnnx.Output             output_2    1 0 v
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
5 4
pnnx.Input              input       0 1 input
torch.chunk             chunk       1 3 input q k v chunks=3 dim=-1
pnnx.Output             output_0    1 0 q
pnnx.Output             output_1    1 0 k
pnnx.Output             output_2    1 0 v
)PNNXIR";
    }
};

void fuse_unbind_to_chunk(Graph& graph)
{
    fuse_unbind_to_chunk_pass a;
    fuse_unbind_to_chunk_pass_1 b;
    int opindex = 0;

    pnnx_graph_rewrite(graph, &a, opindex);
    pnnx_graph_rewrite(graph, &b, opindex);
}

} // namespace pnnx
