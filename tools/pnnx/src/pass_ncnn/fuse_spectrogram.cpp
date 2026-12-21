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

// the packed waveform and window can be shared by several stft operators
static Operand* get_spectrogram_input(const Operand* output, const Operator*& stft, const Operator*& pad, const Operand*& norm)
{
    const Operand* spec = output;
    while (spec->producer->type == "Tensor.reshape")
        spec = spec->producer->inputs[0];

    if (spec->producer->type == "pnnx.Expression" && spec->producer->params.at("expr").s == "div(@0,@1)")
    {
        if (norm)
            return 0;

        norm = spec->producer->inputs[1];
        spec = spec->producer->inputs[0];
        if (spec->producer->type == "Tensor.reshape")
            spec = spec->producer->inputs[0];
    }

    stft = spec->producer;
    if (stft->type != "torch.stft" || stft->inputs.size() != 2 || !stft->params.at("return_complex").b || spec->shape.size() != 3)
        return 0;

    if (stft->has_param("align_to_window"))
        return 0;

    const Operator* pack = stft->inputs[0]->producer;
    if (pack->type != "Tensor.reshape" || pack->outputs[0]->shape.size() != 2)
        return 0;

    // without an unpack the packed waveform itself is the input
    if (output == spec || (output->producer->type == "pnnx.Expression" && output->producer->inputs[0] == spec))
        return stft->inputs[0];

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
    if (input == stft->inputs[0])
        return true;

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
        return true;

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

static bool match_spectrogram_power(const std::map<std::string, Parameter>& captured_params)
{
    if (!captured_params.count("power"))
        return true;

    const Parameter& power = captured_params.at("power");
    return (power.type == 2 && power.i == 2) || (power.type == 3 && power.f == 2.f);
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

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        if (!match_spectrogram_power(captured_params))
            return false;

        const Operator* op = matched_operators.at("op_0");
        const Operand* norm = op->inputs.size() == 2 ? op->inputs[1] : 0;
        const Operator* stft = 0;
        const Operator* pad = 0;
        const Operand* input = get_spectrogram_input(op->inputs[0], stft, pad, norm);
        if (!input || input->shape.empty())
            return false;

        if (norm && (stft->params.at("normalized").b || !is_window_norm(stft->inputs[1], norm)))
            return false;

        // division by a singleton tensor may add leading dimensions
        if (op->type == "pnnx.Expression" && op->inputs[0]->shape != op->outputs[0]->shape)
            return false;

        const std::vector<int>& shape = stft->outputs[0]->shape;
        std::vector<int> output_shape = input->shape;
        if (output_shape.back() != (pad ? pad->inputs[0] : stft->inputs[0])->shape.back())
            return false;
        output_shape.pop_back();
        output_shape.push_back(shape[1]);
        output_shape.push_back(shape[2]);
        return output_shape == op->inputs[0]->shape && match_spectrogram_shape(input, op->inputs[0], stft, pad);
    }

    void write(Operator* op, const std::map<std::string, Parameter>& captured_params) const
    {
        const Operand* norm = op->inputs.size() == 2 ? op->inputs[1] : 0;
        const Operator* stft = 0;
        const Operator* pad = 0;
        Operand* input = get_spectrogram_input(op->inputs[0], stft, pad, norm);
        for (Operand* r : op->inputs)
            r->remove_consumer(op);
        op->inputs = {input, stft->inputs[1]};
        op->inputnames.clear();
        input->consumers.push_back(op);
        stft->inputs[1]->consumers.push_back(op);

        op->params = stft->params;
        op->params.erase("return_complex");
        op->params["power"] = captured_params.count("power") ? 2 : 1;
        op->params["pad"] = 0;
        if (norm)
            op->params["normalized"] = "window";
        else if (stft->params.at("normalized").b)
            op->params["normalized"] = "frame_length";
        if (pad)
        {
            op->params["center"] = true;
            op->params["pad_mode"] = pad->params.at("mode");
        }
    }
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
};

class fuse_spectrogram_pass_3 : public fuse_spectrogram_pass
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

// keep the symbolic unpack after the magnitude operation
class fuse_spectrogram_dynamic_pass : public GraphRewriterPass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 shape
torch.stft              stft        2 1 input window a n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center pad_mode=%pad_mode normalized=%normalized onesided=%onesided return_complex=True #a=(%batch,%freq,%frames)
Tensor.reshape          unpack      2 1 a shape b
pnnx.Expression         op_0        1 1 b out expr=abs(@0)
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
6 5
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 shape
torchaudio.functional.spectrogram spectrogram 2 1 input window a n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center pad_mode=%pad_mode normalized=%normalized onesided=%onesided pad=0 #a=(%batch,%freq,%frames)
Tensor.reshape          unpack      2 1 a shape out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& /*captured_attrs*/) const
    {
        const Operator* unpack = matched_operators.at("unpack");
        const Operator* shape = unpack->inputs[1]->producer;
        if (shape->type != "pnnx.Expression" || shape->inputs.size() != 1)
            return false;

        // magnitude commutes with reshape, keep both pack and unpack intact
        return match_spectrogram_power(captured_params);
    }

    void write(const std::map<std::string, Operator*>& ops, const std::map<std::string, Parameter>& captured_params) const
    {
        GraphRewriterPass::write(ops, captured_params);

        Operator* op = ops.at("spectrogram");
        op->params["power"] = captured_params.count("power") ? 2 : 1;
        if (captured_params.at("normalized").b)
            op->params["normalized"] = "frame_length";

        Operator* unpack = ops.at("unpack");
        op->outputs[0]->type = unpack->outputs[0]->type;
    }
};

class fuse_spectrogram_dynamic_pass_1 : public fuse_spectrogram_dynamic_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 shape
torch.stft              stft        2 1 input window a n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center pad_mode=%pad_mode normalized=%normalized onesided=%onesided return_complex=True #a=(%batch,%freq,%frames)
Tensor.reshape          unpack      2 1 a shape b
pnnx.Expression         op_0        1 1 b out expr=pow(abs(@0),%power)
pnnx.Output             output      1 0 out
)PNNXIR";
    }
};

class fuse_spectrogram_dynamic_pass_2 : public fuse_spectrogram_dynamic_pass
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
8 7
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 shape
pnnx.Input              input_3     0 1 norm
torch.stft              stft        2 1 input window a n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center pad_mode=%pad_mode normalized=%normalized onesided=%onesided return_complex=True #a=(%batch,%freq,%frames)
Tensor.reshape          unpack      2 1 a shape b
pnnx.Expression         op_0        2 1 b norm out expr=abs(div(@0,@1))
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    const char* replace_pattern_graph() const
    {
        return R"PNNXIR(7767517
7 6
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 shape
pnnx.Input              input_3     0 1 norm
torchaudio.functional.spectrogram spectrogram 2 1 input window a n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center pad_mode=%pad_mode normalized=window onesided=%onesided pad=0 #a=(%batch,%freq,%frames)
Tensor.reshape          unpack      2 1 a shape out
pnnx.Output             output      1 0 out
)PNNXIR";
    }

    bool match(const std::map<std::string, const Operator*>& matched_operators, const std::map<std::string, Parameter>& captured_params, const std::map<std::string, Attribute>& captured_attrs) const
    {
        if (!fuse_spectrogram_dynamic_pass::match(matched_operators, captured_params, captured_attrs))
            return false;

        const Operator* op = matched_operators.at("op_0");
        const Operator* stft = matched_operators.at("stft");
        return op->inputs[0]->shape == op->outputs[0]->shape && !captured_params.at("normalized").b && is_window_norm(stft->inputs[1], op->inputs[1]);
    }
};

class fuse_spectrogram_dynamic_pass_3 : public fuse_spectrogram_dynamic_pass_2
{
public:
    const char* match_pattern_graph() const
    {
        return R"PNNXIR(7767517
8 7
pnnx.Input              input_0     0 1 input
pnnx.Input              input_1     0 1 window
pnnx.Input              input_2     0 1 shape
pnnx.Input              input_3     0 1 norm
torch.stft              stft        2 1 input window a n_fft=%n_fft hop_length=%hop_length win_length=%win_length center=%center pad_mode=%pad_mode normalized=%normalized onesided=%onesided return_complex=True #a=(%batch,%freq,%frames)
Tensor.reshape          unpack      2 1 a shape b
pnnx.Expression         op_0        2 1 b norm out expr=pow(abs(div(@0,@1)),%power)
pnnx.Output             output      1 0 out
)PNNXIR";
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
    fuse_spectrogram_dynamic_pass c;
    fuse_spectrogram_dynamic_pass_1 c1;
    fuse_spectrogram_dynamic_pass_2 c2;
    fuse_spectrogram_dynamic_pass_3 c3;
    int opindex = 0;

    pnnx_graph_rewrite(graph, &a, opindex);
    pnnx_graph_rewrite(graph, &a1, opindex);
    pnnx_graph_rewrite(graph, &b, opindex);
    pnnx_graph_rewrite(graph, &b1, opindex);
    pnnx_graph_rewrite(graph, &b2, opindex);
    pnnx_graph_rewrite(graph, &b3, opindex);
    pnnx_graph_rewrite(graph, &b4, opindex);
    pnnx_graph_rewrite(graph, &c, opindex);
    pnnx_graph_rewrite(graph, &c1, opindex);
    pnnx_graph_rewrite(graph, &c2, opindex);
    pnnx_graph_rewrite(graph, &c3, opindex);
}

} // namespace ncnn

} // namespace pnnx
