// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "fuse_spectrogram.h"

#include "pass_level2.h"
#include "reshape_shape.h"

#include <algorithm>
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

    return fabsf(sqrtf(sum) - value[0]) < 0.00001f * value[0];
}

class fuse_inverse_spectrogram_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
6 5
pnnx.Input              input_0     0 1 spectrogram
pnnx.Input              input_1     0 1 window
Tensor.reshape          pack        1 1 spectrogram packed shape=*
torch.istft             istft       2 1 packed window waveform n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center normalized=%normalized onesided=%onesided length=None return_complex=False
Tensor.reshape          unpack      1 1 waveform out shape=*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "torchaudio.functional.inverse_spectrogram";
    }

    bool match_shape(const std::map<std::string, const Operator*>& matched_operators) const
    {
        const Operator* pack = matched_operators.at("pack");
        const std::vector<int>& shape = pack->inputs[0]->shape;
        return shape.size() == 2 && pack->outputs[0]->shape == std::vector<int>{1, shape[0], shape[1]} && matched_operators.at("unpack")->outputs[0]->shape.size() == 1;
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& /*captured_params*/, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        return match_shape(matched_operators) && matched_operators.at("pack")->inputs[0]->producer->type == "torch.view_as_complex";
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        GraphRewriterPass::write(op, captured_params);

        op->params["length"] = Parameter();
        op->params["pad"] = 0;
        if (captured_params.at("normalized").b)
            op->params["normalized"] = "frame_length";
    }
};

class fuse_inverse_spectrogram_pass_1 : public fuse_inverse_spectrogram_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
8 7
pnnx.Input              input_0     0 1 spectrogram
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 norm
pnnx.Expression         mul         2 1 spectrogram norm scaled expr=mul(@0,@1)
Tensor.reshape          pack        1 1 scaled packed shape=*
torch.istft             istft       2 1 packed window waveform n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center normalized=%normalized onesided=%onesided length=None return_complex=False
Tensor.reshape          unpack      1 1 waveform out shape=*
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        const Operator* mul = matched_operators.at("mul");
        return match_shape(matched_operators) && !captured_params.at("normalized").b && mul->inputs[0]->producer->type == "torch.view_as_complex"
               && is_window_norm(matched_operators.at("istft")->inputs[1], mul->inputs[1]);
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        fuse_inverse_spectrogram_pass::write(op, captured_params);

        op->inputs[2]->remove_consumer(op);
        op->inputs.resize(2);
        op->inputnames.clear();
        op->params["normalized"] = "window";
    }
};

static bool is_complex_stft(const Operator* op)
{
    return op->type == "torch.stft" && op->inputs.size() == 2 && op->params.at("return_complex").b
           && !op->has_param("align_to_window") && op->outputs[0]->shape.size() == 3;
}

// find the waveform before packing and optional center padding
static Operand* get_spectrogram_input(const Operator* stft, const Operand* output, const Operator*& pad)
{
    const Operator* pack = stft->inputs[0]->producer;
    if (pack->type != "Tensor.reshape" || pack->outputs[0]->shape.size() != 2)
        return 0;

    Operand* input = pack->inputs[0];
    const Operator* op = input->producer;
    const int half_fft = stft->params.at("n_fft").i / 2;
    if (op->type == "F.pad" && op->has_param("pad") && op->params.at("pad").ai == std::vector<int>{half_fft, half_fft}
        && op->inputs[0]->producer->type == "Tensor.reshape" && op->inputs[0]->shape.size() == 3 && op->inputs[0]->shape[0] == 1)
    {
        if (stft->params.at("center").b)
            return 0;
        const std::string& mode = op->params.at("mode").s;
        if (mode != "constant" && mode != "reflect" && mode != "replicate" && mode != "circular")
            return 0;
        if (mode == "constant" && op->has_param("value"))
        {
            const Parameter& value = op->params.at("value");
            if ((value.type == 2 && value.i != 0) || (value.type == 3 && value.f != 0.f))
                return 0;
        }

        pad = op;
        input = op->inputs[0]->producer->inputs[0];
        if (input->shape.size() == 2 && (input->producer->type == "Tensor.reshape" || input->producer->type == "aten::_unsafe_view"))
        {
            Operand* waveform = input->producer->inputs[0];
            if (waveform->shape.size() + 1 == output->shape.size() && !waveform->shape.empty() && waveform->shape.back() == input->shape.back())
                input = waveform;
        }
        if (input->producer->type == "torch.clone")
            input = input->producer->inputs[0];
    }

    return input;
}

static bool get_spectrogram_shape(const Operator* reshape, const Operand* input, std::vector<std::string>& dims)
{
    const Operator* shape = reshape->inputs[1]->producer;
    if (shape->type != "pnnx.Expression" || shape->inputs.size() != 1 || shape->inputs[0] != input)
        return false;

    const std::string& expr = shape->params.at("expr").s;
    if (expr.size() < 2 || expr[0] != '[' || expr.back() != ']')
        return false;

    dims = split_shape_expression(expr.substr(1, expr.size() - 2));
    return dims.size() == reshape->outputs[0]->shape.size();
}

static bool match_spectrogram_length(const Operator* reshape, const Operand* input, int axis, int padding)
{
    std::vector<std::string> dims;
    if (reshape->inputs.size() != 2 || !get_spectrogram_shape(reshape, input, dims))
        return false;

    const std::string length = "size(@0," + std::to_string(axis) + ")";
    if (!padding)
        return dims.back() == length;

    const std::string p = std::to_string(padding);
    return dims.back() == "add(" + p + "," + length + ")" || dims.back() == "add(" + length + "," + p + ")";
}

// unknown dimensions must come from the same waveform axes
static bool match_spectrogram_shape(const Operand* input, const Operand* spec, const Operator* stft, const Operator* pad)
{
    const std::vector<int>& shape = stft->outputs[0]->shape;
    if (input->shape.empty() || input->shape.back() != (pad ? pad->inputs[0] : stft->inputs[0])->shape.back())
        return false;

    std::vector<int> output_shape = input->shape;
    output_shape.back() = shape[1];
    output_shape.push_back(shape[2]);
    if (output_shape != spec->shape)
        return false;

    const int rank = (int)input->shape.size();
    const Operator* unpack = spec->producer;
    if (unpack->type == "pnnx.Expression")
        unpack = unpack->inputs[0]->producer;

    const Operator* pack = (pad ? pad->inputs[0] : stft->inputs[0])->producer;
    const Operator* padded_pack = stft->inputs[0]->producer;
    if (pad && padded_pack->outputs[0]->shape.back() != pad->outputs[0]->shape.back())
        return false;
    const bool dynamic_unpack = unpack->type == "Tensor.reshape" && unpack->inputs.size() == 2;
    if (!dynamic_unpack && pack->inputs.size() == 1 && padded_pack->inputs.size() == 1)
    {
        if (input->shape.back() >= 0)
            return true;

        // a reshape with inferred length must preserve the number of waveforms
        int64_t waveforms = 1;
        for (int i = 0; i < rank - 1; i++)
        {
            if (input->shape[i] <= 0)
                return false;

            waveforms *= input->shape[i];
        }

        return waveforms == stft->inputs[0]->shape[0] && (!pad || waveforms == pad->inputs[0]->shape[1]);
    }

    int padding = 0;
    if (input->producer->type == "F.pad" && input->producer->has_param("pad") && input->producer->params.at("pad").ai.size() == 2)
    {
        const std::vector<int>& pads = input->producer->params.at("pad").ai;
        padding = pads[0] + pads[1];
        input = input->producer->inputs[0];
    }

    std::vector<int> axes(rank);
    for (int i = 0; i < rank; i++)
        axes[i] = i;

    if (input->producer->type == "torch.t" && rank == 2)
    {
        std::swap(axes[0], axes[1]);
        input = input->producer->inputs[0];
    }
    else if (input->producer->type == "torch.transpose")
    {
        int dim0 = input->producer->params.at("dim0").i;
        int dim1 = input->producer->params.at("dim1").i;
        if (dim0 < 0)
            dim0 += rank;
        if (dim1 < 0)
            dim1 += rank;
        std::swap(axes[dim0], axes[dim1]);
        input = input->producer->inputs[0];
    }

    if ((int)input->shape.size() != rank)
        return false;

    if (input->shape[axes.back()] < 0)
    {
        if (!match_spectrogram_length(pack, input, axes.back(), padding))
            return false;

        if (pad)
        {
            const std::vector<int>& pads = pad->params.at("pad").ai;
            if (!match_spectrogram_length(padded_pack, input, axes.back(), padding + pads[0] + pads[1]))
                return false;

            const Operator* outer = pack->inputs[0]->producer;
            if ((outer->type == "Tensor.reshape" || outer->type == "aten::_unsafe_view") && outer->outputs[0] != input
                && !match_spectrogram_length(outer, input, axes.back(), padding))
                return false;
        }
    }

    if (!dynamic_unpack)
        return true;

    std::vector<std::string> dims;
    if (!get_spectrogram_shape(unpack, input, dims))
        return false;

    for (int i = 0; i < rank - 1; i++)
    {
        if (input->shape[axes[i]] < 0 && dims[i] != "size(@0," + std::to_string(axes[i]) + ")")
            return false;
    }
    return true;
}

class fuse_spectrogram_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 spec
pnnx.Expression         op_0        1 1 spec out expr=abs(@0)
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* type_str() const
    {
        return "torchaudio.functional.spectrogram";
    }

    const char* replace_pattern_graph() const
    {
        if (!keep_reshape)
            return 0;

        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 spec
torchaudio.functional.spectrogram spectrogram 1 1 spec a
Tensor.reshape          reshape     1 1 a out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        if (captured_params.count("power"))
        {
            const Parameter& power = captured_params.at("power");
            if (!(power == Parameter(2) || power == Parameter(2.f)))
                return false;
        }

        const Operator* op = matched_operators.at("op_0");
        const Operand* output = op->inputs[0];
        if (op->type == "pnnx.Expression" && output->shape != op->outputs[0]->shape)
            return false;

        // window normalization may be shared or folded into the magnitude
        const Operand* norm = op->inputs.size() == 2 ? op->inputs[1] : 0;
        const Operand* spec = output;
        while (spec->producer->type == "Tensor.reshape")
            spec = spec->producer->inputs[0];

        if (spec->producer->type == "pnnx.Expression" && spec->producer->params.at("expr").s == "div(@0,@1)")
        {
            if (norm)
                return false;

            norm = spec->producer->inputs[1];
            spec = spec->producer->inputs[0];
            if (spec->producer->type == "Tensor.reshape")
                spec = spec->producer->inputs[0];
        }

        stft = spec->producer;
        const bool packed = output == spec || (output->producer->type == "pnnx.Expression" && output->producer->inputs[0] == spec);
        if (stft->type == "torchaudio.functional.spectrogram")
        {
            // level2 already folded the pack and unpack
            if (!packed || !norm || stft->inputs.size() != 2 || stft->params.at("power").type != 0
                    || !(stft->params.at("normalized") == Parameter(false)))
                return false;
        }
        else
        {
            if (!is_complex_stft(stft))
                return false;

            // leave a plain stft to the torch.stft rewriter
            if (packed && (stft->inputs[0]->producer->type != "Tensor.reshape" || stft->inputs[0]->shape.size() != 2))
                return false;
        }

        if (norm && (stft->params.at("normalized").b || !is_window_norm(stft->inputs[1], norm)))
            return false;

        window_norm = norm != 0;
        keep_reshape = false;
        pad = 0;
        input = stft->inputs[0];
        if (packed)
            return spec->shape == output->shape;

        // remove the pack and unpack only when they preserve the waveform axes
        Operand* waveform = get_spectrogram_input(stft, output, pad);
        if (waveform && match_spectrogram_shape(waveform, output, stft, pad))
        {
            input = waveform;
            return true;
        }

        // magnitude commutes with reshape
        const Operator* unpack = output->producer;
        if (op->type != "pnnx.Expression" || unpack->type != "Tensor.reshape" || unpack->inputs[0] != spec)
            return false;

        if (unpack->inputs.size() == 2)
        {
            const Operator* shape = unpack->inputs[1]->producer;
            if (shape->type != "pnnx.Expression" || shape->inputs.size() != 1)
                return false;
        }

        pad = 0;
        keep_reshape = true;
        return true;
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        for (Operand* r : op->inputs)
            r->remove_consumer(op);
        op->inputs = {input, stft->inputs[1]};
        op->inputnames.clear();
        input->consumers.push_back(op);
        stft->inputs[1]->consumers.push_back(op);

        op->params = stft->params;
        op->params.erase("return_complex");
        op->params["power"] = captured_params.count("power") ? 2 : 1;
        if (stft->type == "torch.stft")
            op->params["pad"] = 0;
        if (window_norm)
            op->params["normalized"] = "window";
        else if (stft->params.at("normalized").b)
            op->params["normalized"] = "frame_length";
        if (pad)
        {
            op->params["center"] = true;
            op->params["pad_mode"] = pad->params.at("mode");
        }
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        Operator* op = ops.at("spectrogram");
        Operator* reshape = ops.at("reshape");
        const Operator* orig = op->inputs[0]->producer;
        write(op, captured_params);
        op->outputs[0]->shape = stft->outputs[0]->shape;
        op->outputs[0]->type = reshape->outputs[0]->type;

        reshape->params = orig->params;
        if (orig->inputs.size() == 2)
        {
            Operand* shape = orig->inputs[1];
            reshape->inputs.push_back(shape);
            shape->consumers.push_back(reshape);
        }
    }

protected:
    mutable bool keep_reshape;

private:
    mutable const Operator* stft;
    mutable Operand* input;
    mutable const Operator* pad;
    mutable bool window_norm;
};

class fuse_spectrogram_pass_1 : public fuse_spectrogram_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 spec
pnnx.Expression         op_0        1 1 spec out expr=pow(abs(@0),%power)
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

class fuse_spectrogram_pass_2 : public fuse_spectrogram_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input_0     0 1 spec
pnnx.Input              input_1     0 1 norm
pnnx.Expression         op_0        2 1 spec norm out expr=abs(div(@0,@1))
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        if (!keep_reshape)
            return 0;

        return R"PNNXIR(7767517
5 4
pnnx.Input              input_0     0 1 spec
pnnx.Input              input_1     0 1 norm
torchaudio.functional.spectrogram spectrogram 2 1 spec norm a
Tensor.reshape          reshape     1 1 a out
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

class fuse_spectrogram_pass_3 : public fuse_spectrogram_pass_2
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input_0     0 1 spec
pnnx.Input              input_1     0 1 norm
pnnx.Expression         op_0        2 1 spec norm out expr=pow(abs(div(@0,@1)),%power)
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

class fuse_spectrogram_pass_4 : public fuse_spectrogram_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
3 2
pnnx.Input              input       0 1 spec
torch.view_as_real      op_0        1 1 spec out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
4 3
pnnx.Input              input       0 1 spec
torchaudio.functional.spectrogram spectrogram 1 1 spec a
torch.view_as_real      view        1 1 a out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        Operator* op = ops.at("spectrogram");
        op->outputs[0]->shape = op->inputs[0]->shape;
        op->outputs[0]->type = op->inputs[0]->type;
        fuse_spectrogram_pass::write(op, captured_params);
        op->params["power"] = Parameter();
    }
};

void fuse_spectrogram(Graph& graph)
{
    fuse_inverse_spectrogram_pass a;
    fuse_inverse_spectrogram_pass_1 a1;
    fuse_spectrogram_pass b;
    fuse_spectrogram_pass_1 b1;
    fuse_spectrogram_pass_2 b2;
    fuse_spectrogram_pass_3 b3;
    fuse_spectrogram_pass_4 b4;
    int opindex = 0;

    pnnx_graph_rewrite(graph, &a, opindex);
    pnnx_graph_rewrite(graph, &a1, opindex);
    pnnx_graph_rewrite(graph, &b, opindex);
    pnnx_graph_rewrite(graph, &b1, opindex);
    pnnx_graph_rewrite(graph, &b2, opindex);
    pnnx_graph_rewrite(graph, &b3, opindex);
    pnnx_graph_rewrite(graph, &b4, opindex);
}

} // namespace ncnn

} // namespace pnnx
