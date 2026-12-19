// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_spectrogram.h"

#include <cmath>

namespace pnnx {

namespace ncnn {

static bool is_window_norm(const Operand* window, const Operand* norm)
{
    if (window->producer->type != "pnnx.Attribute" || norm->producer->type != "pnnx.Attribute")
        return false;

    const std::vector<float> value = norm->producer->attrs.at("data").get_float32_data();
    if (value.size() != 1)
        return false;

    float sum = 0.f;
    for (float x : window->producer->attrs.at("data").get_float32_data())
        sum += x * x;

    return fabs(sqrt(sum) - value[0]) < 0.00001f * value[0];
}

static void replace_spectrogram(Operator* op, Operand* input, Operand* window, const Operator* stft, bool normalized)
{
    for (Operand* r : op->inputs)
        r->remove_consumer(op);

    op->inputs = {input, window};
    op->inputnames.clear();
    input->consumers.push_back(op);
    window->consumers.push_back(op);

    op->params = stft->params;
    op->params.erase("return_complex");
    op->params["pad"] = 0;
    if (normalized)
        op->params["normalized"] = "window";
    else if (stft->params.at("normalized").b)
        op->params["normalized"] = "frame_length";
}

void fuse_spectrogram(Graph& graph)
{
    for (Operator* op : graph.ops)
    {
        // torch.export packs a single complex spectrogram before istft
        if (op->type == "Tensor.reshape" && op->outputs[0]->shape.size() == 1)
        {
            const Operator* istft = op->inputs[0]->producer;
            if (istft->type != "torch.istft" || istft->inputs.size() != 2 || istft->params.at("return_complex").b)
                continue;
            const Operator* pack = istft->inputs[0]->producer;
            if (pack->type != "Tensor.reshape" || pack->inputs[0]->shape.size() != 2)
                continue;

            Operand* input = pack->inputs[0];
            const std::vector<int>& shape = input->shape;
            if (pack->outputs[0]->shape != std::vector<int> {1, shape[0], shape[1]})
                continue;
            const Operator* mul = input->producer;
            const bool normalized = mul->type == "pnnx.Expression" && mul->params.at("expr").s == "mul(@0,@1)" && is_window_norm(istft->inputs[1], mul->inputs[1]);
            if (normalized && istft->params.at("normalized").b)
                continue;
            if (normalized)
                input = mul->inputs[0];
            if (input->producer->type != "torch.view_as_complex")
                continue;

            op->type = "torchaudio.functional.inverse_spectrogram";
            replace_spectrogram(op, input, istft->inputs[1], istft, normalized);
            continue;
        }

        if (op->type != "pnnx.Expression" && op->type != "torch.view_as_real")
            continue;

        Parameter power;
        Operand* norm = 0;
        Operator* result = op;
        if (op->type == "pnnx.Expression")
        {
            const std::string& expr = op->params.at("expr").s;
            if (expr == "abs(@0)" || expr == "abs(div(@0,@1))")
                power = 1;
            else if (expr == "pow(abs(@0),2)" || expr == "pow(abs(@0),2.0)")
                power = 2;
            else
                continue;

            if (op->inputs.size() == 2)
                norm = op->inputs[1];
        }
        else
        {
            result = op->inputs[0]->producer;
            if (result->type != "Tensor.reshape")
                continue;
        }

        // unpack the leading dimensions and undo the window normalization
        Operand* spec = op->inputs[0];
        // functionalization can repack and unpack the normalized spectrum
        if (spec->producer->type == "Tensor.reshape" && spec->producer->inputs[0]->producer->type == "Tensor.reshape")
        {
            Operand* unpacked = spec->producer->inputs[0]->producer->inputs[0];
            if (unpacked->shape != spec->shape)
                continue;
            spec = unpacked;
        }
        if (spec->producer->type == "Tensor.reshape")
            spec = spec->producer->inputs[0];
        if (spec->producer->type == "pnnx.Expression" && spec->producer->params.at("expr").s == "div(@0,@1)")
        {
            if (norm)
                continue;
            norm = spec->producer->inputs[1];
            spec = spec->producer->inputs[0];
            if (spec->producer->type == "Tensor.reshape")
                spec = spec->producer->inputs[0];
        }
        const Operator* stft = spec->producer;
        if (stft->type != "torch.stft" || stft->inputs.size() != 2 || !stft->params.at("return_complex").b || spec->shape.size() != 3)
            continue;
        if (norm && (stft->params.at("normalized").b || !is_window_norm(stft->inputs[1], norm)))
            continue;

        Operator* pack = stft->inputs[0]->producer;
        if (pack->type != "Tensor.reshape" || pack->outputs[0]->shape.size() != 2)
            continue;
        Operand* input = pack->inputs[0];

        // torch.stft implements center by padding the packed waveform
        const Operator* pad = input->producer;
        const int half_fft = stft->params.at("n_fft").i / 2;
        const bool center = pad->type == "F.pad" && pad->params.at("pad").ai == std::vector<int> {half_fft, half_fft}
                            && pad->inputs[0]->producer->type == "Tensor.reshape" && pad->inputs[0]->shape.size() == 3;
        if (center)
        {
            if (stft->params.at("center").b || pad->inputs[0]->shape[0] != 1)
                continue;
            if (pad->has_param("value") && pad->params.at("value").type == 3 && pad->params.at("value").f != 0.f)
                continue;
            input = pad->inputs[0]->producer->inputs[0];
            if (input->producer->type == "Tensor.reshape" || input->producer->type == "aten::_unsafe_view")
                input = input->producer->inputs[0];
            if (input->producer->type == "torch.clone")
                input = input->producer->inputs[0];
        }

        if (input->shape.empty())
            continue;
        const int length = center ? pad->inputs[0]->shape.back() : pack->outputs[0]->shape.back();
        if (input->shape.back() != length)
            continue;
        std::vector<int> shape = input->shape;
        shape.pop_back();
        shape.push_back(spec->shape[1]);
        shape.push_back(spec->shape[2]);
        if (shape != result->outputs[0]->shape)
            continue;

        result->type = "torchaudio.functional.spectrogram";
        replace_spectrogram(result, input, stft->inputs[1], stft, norm != 0);
        result->params["power"] = power;
        if (center)
        {
            result->params["center"] = true;
            result->params["pad_mode"] = pad->params.at("mode");
        }
    }
}

} // namespace ncnn

} // namespace pnnx
