// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "convert_sdpa.h"

namespace pnnx {

namespace ncnn {

static Operator* insert_sdpa_input(Graph& graph, Operator* op, int i, const char* type, const char* suffix)
{
    Operand* input = op->inputs[i];
    Operator* layer = graph.new_operator_before(type, op->name + suffix, op);
    Operand* output = graph.new_operand(layer->name);
    output->type = 1;
    output->shape = input->shape;
    output->params = input->params;

    input->remove_consumer(op);
    input->consumers.push_back(layer);
    layer->inputs.push_back(input);
    layer->outputs.push_back(output);
    output->producer = layer;
    output->consumers.push_back(op);
    op->inputs[i] = output;
    return layer;
}

void convert_sdpa(Graph& graph)
{
    const std::vector<Operator*> ops = graph.ops;
    for (Operator* op : ops)
    {
        if (op->type != "F.scaled_dot_product_attention")
            continue;

        // zero selects the default scale in ncnn
        if (op->has_param("scale") && (op->params.at("scale") == Parameter(0.f) || op->params.at("scale") == Parameter(0)))
        {
            Operator* mul = insert_sdpa_input(graph, op, 0, "BinaryOp", "_zero_query");
            mul->params["0"] = 2;
            mul->params["1"] = 1;
            mul->params["2"] = 0.f;
            op->params.erase("scale");
        }

        if (op->inputs.size() != 4)
            continue;

        const Operand* query = op->inputs[0];
        const Operand* key = op->inputs[1];
        const Operand* mask = op->inputs[3];
        if (query->shape.size() < 2 || key->shape.size() < 2 || mask->shape.empty())
            continue;

        const int qlen = query->shape[query->shape.size() - 2];
        const int klen = key->shape[key->shape.size() - 2];
        const int rank = (int)mask->shape.size();
        const int rows = rank == 1 ? 1 : mask->shape[rank - 2];
        const int cols = mask->shape.back();

        Operand* bool_mask = 0;
        if (mask->type == 9)
        {
            Operator* cast = insert_sdpa_input(graph, op, 3, "Cast", "_cast_mask");
            cast->params["0"] = 3;
            cast->params["1"] = 1;
            bool_mask = cast->outputs[0];
        }

        // sdpa expects a complete score matrix for each mask
        if ((rows == 1 && qlen < 0) || (cols == 1 && klen < 0))
        {
            // nearest resize repeats the singleton axes to the runtime score size
            if (rank < 3 || (rank == 3 && mask->params.at("__ncnn_batch_axis").i == 0))
            {
                Operator* reshape = insert_sdpa_input(graph, op, 3, "Reshape", "_mask_3d");
                reshape->params["0"] = 0;
                reshape->params["1"] = rank == 1 ? 1 : 0;
                reshape->params["2"] = 1;

                Operand* reshaped = reshape->outputs[0];
                reshaped->shape = {1, rows, cols};
                if (rank == 3)
                    reshaped->shape.insert(reshaped->shape.begin(), mask->shape[0]);
            }
            Operator* interp = insert_sdpa_input(graph, op, 3, "Interp", "_expand_mask");
            interp->params["0"] = 1;
            interp->params["9"] = "2h,1h";
            interp->inputs.push_back(op->inputs[0]);
            interp->inputs.push_back(op->inputs[1]);
            op->inputs[0]->consumers.push_back(interp);
            op->inputs[1]->consumers.push_back(interp);

            Operand* expanded = interp->outputs[0];
            const int dims = (int)expanded->shape.size();
            expanded->shape[dims - 2] = qlen;
            expanded->shape[dims - 1] = klen;
        }
        else if (rank == 1 || (rows == 1 && qlen > 1) || (cols == 1 && klen > 1))
        {
            Operator* tile = insert_sdpa_input(graph, op, 3, "Tile", "_expand_mask");
            Operand* expanded = tile->outputs[0];
            if (rank == 1)
                expanded->shape.insert(expanded->shape.begin(), 1);

            const int dims = (int)expanded->shape.size();
            std::vector<int> repeats(dims, 1);
            if (rows == 1)
                repeats[dims - 2] = expanded->shape[dims - 2] = qlen;
            if (cols == 1)
                repeats[dims - 1] = expanded->shape[dims - 1] = klen;
            if (mask->params.at("__ncnn_batch_axis").i == 0)
                repeats.erase(repeats.begin());
            tile->params["2"] = repeats;
        }

        if (!bool_mask)
            continue;

        // true allows attention, false masks the score
        Operator* power = insert_sdpa_input(graph, op, 3, "Power", "_additive_mask");
        power->params["1"] = 1e9f;
        power->params["2"] = -1e9f;

        // a fully masked row must return zero
        Operator* valid = graph.new_operator_before("Reduction", op->name + "_valid", op);
        valid->params["0"] = 4;
        valid->params["1"] = 0;
        valid->params["3"] = std::vector<int> {-1};
        valid->params["4"] = 1;
        valid->params["5"] = 1;
        Operand* row = graph.new_operand(valid->name);
        row->type = 1;
        row->shape = bool_mask->shape;
        row->shape.back() = 1;
        row->params = bool_mask->params;
        bool_mask->consumers.push_back(valid);
        valid->inputs.push_back(bool_mask);
        valid->outputs.push_back(row);
        row->producer = valid;

        Operator* mul = graph.new_operator_after("BinaryOp", op->name + "_mask_output", op);
        mul->params["0"] = 2;
        Operand* out = op->outputs[0];
        Operand* sdpa_out = graph.new_operand(op->name + "_out");
        sdpa_out->type = out->type;
        sdpa_out->shape = out->shape;
        sdpa_out->params = out->params;
        op->outputs[0] = sdpa_out;
        sdpa_out->producer = op;
        sdpa_out->consumers.push_back(mul);
        row->consumers.push_back(mul);
        mul->inputs = {sdpa_out, row};
        mul->outputs.push_back(out);
        out->producer = mul;
    }
}

} // namespace ncnn

} // namespace pnnx
