// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#include "ane_mil.h"

#include "ane_serialize.h"
#include "layer.h"
#include "layer_type.h"

#include "layer/batchnorm.h"
#include "layer/bias.h"
#include "layer/binaryop.h"
#include "layer/clip.h"
#include "layer/concat.h"
#include "layer/convolution.h"
#include "layer/convolutiondepthwise.h"
#include "layer/crop.h"
#include "layer/eltwise.h"
#include "layer/elu.h"
#include "layer/expanddims.h"
#include "layer/gelu.h"
#include "layer/hardsigmoid.h"
#include "layer/hardswish.h"
#include "layer/innerproduct.h"
#include "layer/instancenorm.h"
#include "layer/interp.h"
#include "layer/matmul.h"
#include "layer/mish.h"
#include "layer/padding.h"
#include "layer/permute.h"
#include "layer/pixelshuffle.h"
#include "layer/pooling.h"
#include "layer/prelu.h"
#include "layer/reduction.h"
#include "layer/relu.h"
#include "layer/reshape.h"
#include "layer/scale.h"
#include "layer/selu.h"
#include "layer/shufflechannel.h"
#include "layer/slice.h"
#include "layer/softmax.h"
#include "layer/squeeze.h"
#include "layer/swish.h"

#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <string.h>

namespace ncnn {

namespace {

std::string num_i32(int v)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%d", v);
    return std::string(buf);
}

std::string num_u64(uint64_t v)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v);
    return std::string(buf);
}

std::string num_f32(float v)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%.9g", (double)v);
    return std::string(buf);
}

std::string mil_tensor_type(int C, int H, int W)
{
    return "tensor<fp16, [1," + num_i32(C) + "," + num_i32(H) + "," + num_i32(W) + "]>";
}

std::string mil_shape_type(const AneTensorShape& s)
{
    return mil_tensor_type(s.milC(), s.milH(), s.milW());
}

bool valid_mil_shape(const AneTensorShape& s)
{
    if (!s.valid()) return false;
    if (s.milC() > 4096 || s.milH() > 4096 || s.milW() > 4096) return false;
    if (s.elements() > (256u << 20) / 2) return false;
    return true;
}

struct MilBuilder
{
    std::string body;
    std::vector<uint8_t> weights;
    uint32_t weight_count;
    int uid;

    MilBuilder() : weight_count(0), uid(0)
    {
        weights.resize(64, 0);
    }

    std::string new_name(const char* prefix)
    {
        return std::string(prefix) + "_" + num_i32(uid++);
    }

    void emit(const std::string& s)
    {
        body += "    " + s + "\n";
    }

    std::string add_scalar_i32(int v)
    {
        std::string n = new_name("ci");
        emit("int32 " + n + " = const()[name=string(\"" + n + "\"), val=int32(" + num_i32(v) + ")];");
        return n;
    }

    std::string add_vec_i32(const std::vector<int>& values)
    {
        std::string t = "tensor<int32, [" + num_i32((int)values.size()) + "]>";
        std::string vals;
        for (size_t i = 0; i < values.size(); i++)
        {
            if (i) vals += ",";
            vals += num_i32(values[i]);
        }
        std::string n = new_name("cv");
        emit(t + " " + n + " = const()[name=string(\"" + n + "\"), val=" + t + "([" + vals + "])];");
        return n;
    }

    std::string add_scalar_bool(bool v)
    {
        std::string n = new_name("cb");
        emit("bool " + n + " = const()[name=string(\"" + n + "\"), val=bool(" + (v ? "true" : "false") + ")];");
        return n;
    }

    std::string add_scalar_str(const std::string& v)
    {
        std::string n = new_name("cs");
        emit("string " + n + " = const()[name=string(\"" + n + "\"), val=string(\"" + v + "\")];");
        return n;
    }

    std::string add_scalar_fp16(float v)
    {
        std::string n = new_name("cf");
        emit("fp16 " + n + " = const()[name=string(\"" + n + "\"), val=fp16(" + num_f32(v) + ")];");
        return n;
    }

    std::string add_tensor_fp16(const std::string& type_str, const float* values, size_t count)
    {
        const size_t bytes = count * 2;
        const size_t meta = (weights.size() + 63) & ~size_t(63);
        const size_t data_start = meta + 64;
        weights.resize(data_start + bytes, 0);

        weight_count++;
        uint32_t ver = 2, cnt = weight_count, dead = 0xdeadbeef, dtype = 1;
        uint64_t b64 = (uint64_t)bytes, d64 = (uint64_t)data_start;
        memcpy(weights.data() + 0, &cnt, 4);
        memcpy(weights.data() + 4, &ver, 4);
        memcpy(weights.data() + meta + 0, &dead, 4);
        memcpy(weights.data() + meta + 4, &dtype, 4);
        memcpy(weights.data() + meta + 8, &b64, 8);
        memcpy(weights.data() + meta + 16, &d64, 8);

        for (size_t i = 0; i < count; i++)
        {
            _Float16 h = (_Float16)values[i];
            uint16_t bits = 0;
            memcpy(&bits, &h, 2);
            weights[data_start + 2 * i + 0] = (uint8_t)(bits & 0xff);
            weights[data_start + 2 * i + 1] = (uint8_t)((bits >> 8) & 0xff);
        }

        std::string n = new_name("ct");
        std::string ref = "BLOBFILE(path=string(\"@model_path/weights/weights.bin\"), offset=uint64(" + num_u64((uint64_t)meta) + "))";
        emit(type_str + " " + n + " = const()[name=string(\"" + n + "\"), val=" + type_str + "(" + ref + ")];");
        return n;
    }

    std::string unary(const char* op, const std::string& x, const AneTensorShape& s)
    {
        std::string n = new_name("t");
        emit(mil_shape_type(s) + " " + n + " = " + op + "(x=" + x + ")[name=string(\"" + n + "\")];");
        return n;
    }

    std::string binary(const char* op, const std::string& x, const std::string& y, const AneTensorShape& s)
    {
        std::string n = new_name("t");
        emit(mil_shape_type(s) + " " + n + " = " + op + "(x=" + x + ", y=" + y + ")[name=string(\"" + n + "\")];");
        return n;
    }
};

int emit_activation(MilBuilder& mb, int activation_type, const Mat& activation_params, AneTensorShape& s, std::string& name)
{
    switch (activation_type)
    {
        case 0:
            return 0;
        case 1:
            name = mb.unary("relu", name, s);
            return 0;
        case 2:
        {
            if (activation_params.empty() || activation_params.w < 1) return -1;
            std::string alpha = mb.add_scalar_fp16(activation_params[0]);
            std::string out = mb.new_name("t");
            mb.emit(mil_shape_type(s) + " " + out + " = leaky_relu(x=" + name + ", alpha=" + alpha + ")[name=string(\"" + out + "\")];");
            name = out;
            return 0;
        }
        case 3:
        {
            if (activation_params.empty() || activation_params.w < 2) return -1;
            std::string alpha = mb.add_scalar_fp16(activation_params[0]);
            std::string beta = mb.add_scalar_fp16(activation_params[1]);
            std::string out = mb.new_name("t");
            mb.emit(mil_shape_type(s) + " " + out + " = clip(x=" + name + ", alpha=" + alpha + ", beta=" + beta + ")[name=string(\"" + out + "\")];");
            name = out;
            return 0;
        }
        case 4:
            name = mb.unary("sigmoid", name, s);
            return 0;
        default:
            return -1;
    }
}

int emit_conv(MilBuilder& mb, const std::string& x_var, const AneTensorShape& in, AneTensorShape& out,
              int num_output, int groups, int weight_dim1,
              int kernel_w, int kernel_h, int stride_w, int stride_h, int dilation_w, int dilation_h,
              int pad_left, int pad_right, int pad_top, int pad_bottom, float pad_value,
              int bias_term, const Mat& bias_data, int activation_type, const Mat& activation_params,
              const Mat& weight_data, std::string& result_name)
{
    if (in.dims != 3 || pad_value != 0.f) return -1;
    if (pad_left < 0 || pad_right < 0 || pad_top < 0 || pad_bottom < 0) return -1;
    if (kernel_w < 1 || kernel_h < 1 || stride_w < 1 || stride_h < 1 || dilation_w < 1 || dilation_h < 1) return -1;
    if (num_output < 1 || groups < 1 || num_output % groups != 0) return -1;
    if (weight_dim1 < 1 || weight_data.elemsize != 4u || weight_data.empty()) return -1;

    const size_t expected_w = (size_t)num_output * weight_dim1 * kernel_w * kernel_h;
    const size_t avail_w = (size_t)weight_data.w * weight_data.h * weight_data.c;
    if (expected_w != avail_w) return -1;

    const long long outw_ll = ((long long)in.w + pad_left + pad_right - (long long)dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    const long long outh_ll = ((long long)in.h + pad_top + pad_bottom - (long long)dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    if (outw_ll < 1 || outh_ll < 1 || outw_ll > 4096 || outh_ll > 4096 || num_output > 4096) return -1;
    out = AneTensorShape(3, (int)outw_ll, (int)outh_ll, num_output);

    std::vector<float> wvals(expected_w);
    const float* wp = (const float*)weight_data.data;
    for (size_t i = 0; i < expected_w; i++)
    {
        size_t idx = i;
        // Support both 1D flat Mat and 4D reshaped weight_data when channels have padding.
        if (weight_data.dims >= 3 && weight_data.cstep != (size_t)weight_data.w * weight_data.h)
        {
            size_t plane = (size_t)weight_data.w * weight_data.h;
            size_t q = i / plane, rem = i % plane;
            wp = (const float*)weight_data.channel((int)q);
            wvals[i] = wp[rem];
            continue;
        }
        wvals[i] = wp[idx];
    }

    std::vector<int> strides_v;
    strides_v.push_back(stride_h);
    strides_v.push_back(stride_w);
    std::vector<int> dil_v;
    dil_v.push_back(dilation_h);
    dil_v.push_back(dilation_w);
    std::vector<int> pad_v;
    pad_v.push_back(pad_top);
    pad_v.push_back(pad_bottom);
    pad_v.push_back(pad_left);
    pad_v.push_back(pad_right);

    std::string wt_type = "tensor<fp16, [" + num_i32(num_output) + "," + num_i32(weight_dim1) + "," + num_i32(kernel_h) + "," + num_i32(kernel_w) + "]>";
    std::string wt = mb.add_tensor_fp16(wt_type, &wvals[0], wvals.size());
    std::string strides = mb.add_vec_i32(strides_v);
    std::string dil = mb.add_vec_i32(dil_v);
    std::string pad = mb.add_vec_i32(pad_v);
    std::string pad_type = mb.add_scalar_str("custom");
    std::string grp = mb.add_scalar_i32(groups);

    std::string conv_var = mb.new_name("t");
    mb.emit(mil_shape_type(out) + " " + conv_var + " = conv(x=" + x_var + ", weight=" + wt +
            ", strides=" + strides + ", pad_type=" + pad_type + ", pad=" + pad +
            ", dilations=" + dil + ", groups=" + grp + ")[name=string(\"" + conv_var + "\")];");

    if (bias_term)
    {
        if (bias_data.elemsize != 4u || bias_data.w < num_output) return -1;
        std::string btype = "tensor<fp16, [1," + num_i32(num_output) + ",1,1]>";
        std::vector<float> bv(num_output);
        const float* bp = (const float*)bias_data.data;
        for (int i = 0; i < num_output; i++) bv[i] = bp[i];
        std::string bias = mb.add_tensor_fp16(btype, &bv[0], num_output);
        conv_var = mb.binary("add", conv_var, bias, out);
    }

    if (emit_activation(mb, activation_type, activation_params, out, conv_var) != 0)
        return -1;

    result_name = conv_var;
    return 0;
}

// Maps an ncnn axis index (slowest to fastest: dims3 c,h,w / dims2 h,w / dims1 w)
// to a MIL rank-4 axis index (0=N, 1=C, 2=H, 3=W). Returns -1 when out of range.
int ncnn_axis_to_mil(int dims, int axis)
{
    if (axis < 0) axis += dims;
    if (axis < 0 || axis >= dims) return -1;
    if (dims == 1) return axis == 0 ? 3 : -1;
    if (dims == 2) return axis == 0 ? 2 : 3;
    return axis == 0 ? 1 : (axis == 1 ? 2 : 3);
}

std::string emit_reshape_to(MilBuilder& mb, const std::string& x, const AneTensorShape& out_s)
{
    std::vector<int> sh;
    sh.push_back(1);
    sh.push_back(out_s.milC());
    sh.push_back(out_s.milH());
    sh.push_back(out_s.milW());
    std::string sh_v = mb.add_vec_i32(sh);
    std::string out = mb.new_name("t");
    mb.emit(mil_shape_type(out_s) + " " + out + " = reshape(x=" + x + ", shape=" + sh_v + ")[name=string(\"" + out + "\")];");
    return out;
}

std::string emit_scalar_mul(MilBuilder& mb, const std::string& x, float k, const AneTensorShape& s)
{
    if (k == 1.f) return x;
    std::string c = mb.add_scalar_fp16(k);
    return mb.binary("mul", x, c, s);
}

// Builds an fp16 weight tensor broadcastable along one ncnn axis:
// axis_kind 0 = channels, 1 = height/rows, 2 = width/elements.
std::string add_axis_tensor_fp16(MilBuilder& mb, const AneTensorShape& s, int axis_kind, const std::vector<float>& vals)
{
    std::string type;
    if (axis_kind == 0)
    {
        type = "tensor<fp16, [1," + num_i32(s.milC()) + ",1,1]>";
    }
    else if (axis_kind == 1)
    {
        type = "tensor<fp16, [1,1," + num_i32(s.milH()) + ",1]>";
    }
    else
    {
        type = "tensor<fp16, [1,1,1," + num_i32(s.milW()) + "]>";
    }
    return mb.add_tensor_fp16(type, &vals[0], vals.size());
}

std::string emit_slice_by_index(MilBuilder& mb, const std::string& x, const AneTensorShape& out_s,
                                int c0, int c1, int h0, int h1, int w0, int w1)
{
    std::vector<int> bg, en, st;
    bg.push_back(0);
    bg.push_back(c0);
    bg.push_back(h0);
    bg.push_back(w0);
    en.push_back(1);
    en.push_back(c1);
    en.push_back(h1);
    en.push_back(w1);
    st.push_back(1);
    st.push_back(1);
    st.push_back(1);
    st.push_back(1);
    std::string bg_v = mb.add_vec_i32(bg);
    std::string en_v = mb.add_vec_i32(en);
    std::string st_v = mb.add_vec_i32(st);
    std::string out = mb.new_name("t");
    mb.emit(mil_shape_type(out_s) + " " + out + " = slice_by_index(x=" + x + ", begin=" + bg_v +
            ", end=" + en_v + ", stride=" + st_v + ")[name=string(\"" + out + "\")];");
    return out;
}

} // namespace

int ane_generate_mil(const std::vector<AneChildNode>& nodes,
                     const std::vector<Layer*>& layers,
                     int input_count,
                     const std::vector<int>& input_blobs,
                     int output_count,
                     const std::vector<int>& output_blobs,
                     const std::vector<AneTensorShape>& input_shapes,
                     std::string& mil_text,
                     std::vector<uint8_t>& weight_blob,
                     std::vector<AneTensorShape>& output_shapes)
{
    mil_text.clear();
    weight_blob.clear();
    output_shapes.clear();

    if (input_count < 1 || input_count > 32 || output_count < 1 || output_count > 32) return -1;
    if ((int)input_shapes.size() != input_count || (int)input_blobs.size() != input_count || (int)output_blobs.size() != output_count) return -1;
    if (nodes.empty() || nodes.size() != layers.size()) return -1;

    int max_local = -1;
    for (int i = 0; i < input_count; i++)
    {
        if (input_blobs[i] < 0 || input_blobs[i] > 65535) return -1;
        if (input_blobs[i] > max_local) max_local = input_blobs[i];
        if (!valid_mil_shape(input_shapes[i])) return -1;
    }
    for (size_t i = 0; i < nodes.size(); i++)
    {
        for (size_t j = 0; j < nodes[i].bottoms.size(); j++)
        {
            const int b = nodes[i].bottoms[j];
            if (b < 0 || b > 65535) return -1;
            if (b > max_local) max_local = b;
        }
        if (nodes[i].tops.empty() || nodes[i].tops.size() > 8) return -1;
        for (size_t j = 0; j < nodes[i].tops.size(); j++)
        {
            if (nodes[i].tops[j] < 0 || nodes[i].tops[j] > 65535) return -1;
            if (nodes[i].tops[j] > max_local) max_local = nodes[i].tops[j];
        }
    }
    for (int i = 0; i < output_count; i++)
    {
        if (output_blobs[i] < 0 || output_blobs[i] > 65535) return -1;
        if (output_blobs[i] > max_local) max_local = output_blobs[i];
    }

    size_t io_bytes = 0;
    for (int i = 0; i < input_count; i++) io_bytes += input_shapes[i].elements() * 2;
    if (io_bytes > (256u << 20)) return -1;

    const size_t nb = (size_t)max_local + 1;
    std::vector<std::string> vars(nb);
    std::vector<AneTensorShape> shapes(nb);
    std::vector<bool> has_shape(nb, false);

    for (int i = 0; i < input_count; i++)
    {
        const int local = input_blobs[i];
        if (has_shape[local]) return -1;
        has_shape[local] = true;
        shapes[local] = input_shapes[i];
        vars[local] = "in_" + num_i32(i);
    }

    MilBuilder mb;
    std::string false_b, true_b;

    for (size_t ni = 0; ni < nodes.size(); ni++)
    {
        const AneChildNode& n = nodes[ni];
        const Layer* layer = layers[ni];
        if (!layer) return -1;

        std::vector<std::string> bvars;
        std::vector<AneTensorShape> bshapes;
        for (size_t k = 0; k < n.bottoms.size(); k++)
        {
            const int b = n.bottoms[k];
            if (b < 0 || b >= max_local + 1 || !has_shape[b] || vars[b].empty()) return -1;
            bvars.push_back(vars[b]);
            bshapes.push_back(shapes[b]);
        }

        AneTensorShape out_s;
        std::string out_v;
        std::vector<AneTensorShape> multi_s;
        std::vector<std::string> multi_v;

        switch (layer->typeindex)
        {
            case LayerType::Convolution:
            {
                if (bvars.size() != 1) return -1;
                const Convolution* conv = (const Convolution*)layer;
                if (conv->int8_scale_term != 0 || conv->dynamic_weight != 0) return -1;
                if (conv->num_output <= 0 || conv->kernel_w <= 0 || conv->kernel_h <= 0) return -1;
                if (conv->pad_value != 0.f || conv->pad_left < 0 || conv->pad_right < 0 || conv->pad_top < 0 || conv->pad_bottom < 0) return -1;
                if (conv->weight_data.w * conv->weight_data.h * conv->weight_data.c <= 0) return -1;
                if (bshapes[0].milC() != conv->weight_data_size / (conv->num_output * conv->kernel_w * conv->kernel_h)) return -1;
                if (emit_conv(mb, bvars[0], bshapes[0], out_s, conv->num_output, 1,
                              bshapes[0].milC(), conv->kernel_w, conv->kernel_h,
                              conv->stride_w, conv->stride_h, conv->dilation_w, conv->dilation_h,
                              conv->pad_left, conv->pad_right, conv->pad_top, conv->pad_bottom, conv->pad_value,
                              conv->bias_term, conv->bias_data, conv->activation_type, conv->activation_params,
                              conv->weight_data, out_v) != 0)
                    return -1;
                break;
            }
            case LayerType::ConvolutionDepthWise:
            {
                if (bvars.size() != 1) return -1;
                const ConvolutionDepthWise* conv = (const ConvolutionDepthWise*)layer;
                if (conv->int8_scale_term != 0 || conv->dynamic_weight != 0) return -1;
                if (conv->num_output <= 0 || conv->kernel_w <= 0 || conv->kernel_h <= 0) return -1;
                if (conv->group != conv->num_output || conv->group != bshapes[0].milC()) return -1;
                const int wdim1 = conv->weight_data_size / (conv->num_output * conv->kernel_w * conv->kernel_h);
                if (wdim1 != 1) return -1;
                if (emit_conv(mb, bvars[0], bshapes[0], out_s, conv->num_output, conv->group,
                              1, conv->kernel_w, conv->kernel_h,
                              conv->stride_w, conv->stride_h, conv->dilation_w, conv->dilation_h,
                              conv->pad_left, conv->pad_right, conv->pad_top, conv->pad_bottom, conv->pad_value,
                              conv->bias_term, conv->bias_data, conv->activation_type, conv->activation_params,
                              conv->weight_data, out_v) != 0)
                    return -1;
                break;
            }
            case LayerType::ReLU:
            {
                if (bvars.size() != 1 || n.tops.size() != 1) return -1;
                out_s = bshapes[0];
                const ReLU* relu = (const ReLU*)layer;
                if (relu->slope == 0.f)
                    out_v = mb.unary("relu", bvars[0], out_s);
                else
                {
                    std::string alpha = mb.add_scalar_fp16(relu->slope);
                    out_v = mb.new_name("t");
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = leaky_relu(x=" + bvars[0] + ", alpha=" + alpha + ")[name=string(\"" + out_v + "\")];");
                }
                break;
            }
            case LayerType::Pooling:
            {
                if (bvars.size() != 1 || bshapes[0].dims != 3) return -1;
                const Pooling* pool = (const Pooling*)layer;
                if (pool->global_pooling || pool->adaptive_pooling) return -1;
                if (pool->pooling_type != Pooling::PoolMethod_MAX && pool->pooling_type != Pooling::PoolMethod_AVE) return -1;
                if (pool->pad_left < 0 || pool->pad_right < 0 || pool->pad_top < 0 || pool->pad_bottom < 0) return -1;
                if (pool->pad_mode != 0 && pool->pad_mode != 1) return -1;
                // ANE compiler rejects max_pool with stride > kernel (observed CompilationFailure).
                if (pool->pooling_type == Pooling::PoolMethod_MAX &&
                    (pool->stride_w > pool->kernel_w || pool->stride_h > pool->kernel_h)) return -1;

                const int in_w = bshapes[0].w;
                const int in_h = bshapes[0].h;
                if (in_w + pool->pad_left + pool->pad_right < pool->kernel_w ||
                    in_h + pool->pad_top + pool->pad_bottom < pool->kernel_h) return -1;

                // ncnn pad_mode=0 pads the tail asymmetrically so that strides divide evenly.
                // MIL ceil_mode requires symmetric padding, so fold the tail pad into the explicit
                // custom right/bottom pad and keep ceil_mode=false.
                int eff_pad_right = pool->pad_right;
                int eff_pad_bottom = pool->pad_bottom;
                if (pool->pad_mode == 0)
                {
                    const int wtail = (in_w + pool->pad_left + pool->pad_right - pool->kernel_w) % pool->stride_w;
                    const int htail = (in_h + pool->pad_top + pool->pad_bottom - pool->kernel_h) % pool->stride_h;
                    if (wtail != 0) eff_pad_right += pool->stride_w - wtail;
                    if (htail != 0) eff_pad_bottom += pool->stride_h - htail;
                }

                const int outw = (in_w + pool->pad_left + eff_pad_right - pool->kernel_w) / pool->stride_w + 1;
                const int outh = (in_h + pool->pad_top + eff_pad_bottom - pool->kernel_h) / pool->stride_h + 1;
                if (outw < 1 || outh < 1 || outw > 4096 || outh > 4096) return -1;
                out_s = AneTensorShape(3, outw, outh, bshapes[0].c);

                std::vector<int> k_v;
                k_v.push_back(pool->kernel_h);
                k_v.push_back(pool->kernel_w);
                std::vector<int> s_v;
                s_v.push_back(pool->stride_h);
                s_v.push_back(pool->stride_w);
                std::vector<int> pad_v;
                pad_v.push_back(pool->pad_top);
                pad_v.push_back(eff_pad_bottom);
                pad_v.push_back(pool->pad_left);
                pad_v.push_back(eff_pad_right);
                std::string ks = mb.add_vec_i32(k_v);
                std::string st = mb.add_vec_i32(s_v);
                std::string pad = mb.add_vec_i32(pad_v);
                std::string pt = mb.add_scalar_str((pool->pad_left || eff_pad_right || pool->pad_top || eff_pad_bottom) ? "custom" : "valid");
                std::string ceil = mb.add_scalar_bool(false);
                out_v = mb.new_name("t");
                if (pool->pooling_type == Pooling::PoolMethod_MAX)
                {
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = max_pool(x=" + bvars[0] + ", kernel_sizes=" + ks + ", strides=" + st +
                            ", pad_type=" + pt + ", pad=" + pad + ", ceil_mode=" + ceil + ")[name=string(\"" + out_v + "\")];");
                }
                else
                {
                    bool excl = pool->avgpool_count_include_pad == 0;
                    std::string excl_v = mb.add_scalar_bool(excl);
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = avg_pool(x=" + bvars[0] + ", kernel_sizes=" + ks + ", strides=" + st +
                            ", pad_type=" + pt + ", pad=" + pad + ", ceil_mode=" + ceil + ", exclude_padding_from_average=" + excl_v +
                            ")[name=string(\"" + out_v + "\")];");
                }
                break;
            }
            case LayerType::BinaryOp:
            {
                const BinaryOp* bop = (const BinaryOp*)layer;
                if (bop->with_scalar ? (bvars.size() != 1 && bvars.size() != 2) : bvars.size() != 2) return -1;
                const char* opname = 0;
                switch (bop->op_type)
                {
                    case BinaryOp::Operation_ADD: opname = "add"; break;
                    case BinaryOp::Operation_SUB: opname = "sub"; break;
                    case BinaryOp::Operation_MUL: opname = "mul"; break;
                    case BinaryOp::Operation_DIV: opname = "real_div"; break;
                    case BinaryOp::Operation_MAX: opname = "maximum"; break;
                    case BinaryOp::Operation_MIN: opname = "minimum"; break;
                    default: return -1;
                }
                out_s = bshapes[0];
                if (bop->with_scalar)
                {
                    std::string sc = mb.add_scalar_fp16(bop->b);
                    out_v = mb.binary(opname, bvars[0], sc, out_s);
                }
                else
                {
                    if (!bshapes[0].same(bshapes[1])) return -1;
                    out_v = mb.binary(opname, bvars[0], bvars[1], out_s);
                }
                break;
            }
            case LayerType::Eltwise:
            {
                if (bvars.size() < 2) return -1;
                const Eltwise* ew = (const Eltwise*)layer;
                if (!ew->coeffs.empty()) return -1;
                out_s = bshapes[0];
                for (size_t k = 1; k < bshapes.size(); k++)
                    if (!out_s.same(bshapes[k])) return -1;
                const char* opname = ew->op_type == Eltwise::Operation_PROD ? "mul" : ew->op_type == Eltwise::Operation_SUM ? "add" : ew->op_type == Eltwise::Operation_MAX ? "maximum" : 0;
                if (!opname) return -1;
                out_v = bvars[0];
                for (size_t k = 1; k < bvars.size(); k++)
                    out_v = mb.binary(opname, out_v, bvars[k], out_s);
                break;
            }
            case LayerType::InnerProduct:
            {
                if (bvars.size() != 1 || bshapes[0].dims != 1) return -1;
                const InnerProduct* ip = (const InnerProduct*)layer;
                if (ip->int8_scale_term != 0 || ip->num_output < 1 || ip->num_output > 4096) return -1;
                const int K = bshapes[0].w;
                if ((size_t)K * ip->num_output != (size_t)ip->weight_data_size || (uint64_t)K * ip->num_output > (1u << 28)) return -1;
                if (ip->weight_data.elemsize != 4u || (size_t)ip->weight_data.w * ip->weight_data.h * ip->weight_data.c != (size_t)ip->weight_data_size) return -1;

                std::vector<float> wvals(ip->weight_data_size);
                const float* wp = (const float*)ip->weight_data.data;
                for (int i = 0; i < ip->weight_data_size; i++) wvals[i] = wp[i];
                std::string wt_type = "tensor<fp16, [1,1," + num_i32(ip->num_output) + "," + num_i32(K) + "]>";
                std::string wt = mb.add_tensor_fp16(wt_type, &wvals[0], wvals.size());
                if (false_b.empty())
                {
                    false_b = mb.add_scalar_bool(false);
                    true_b = mb.add_scalar_bool(true);
                }
                out_s = AneTensorShape(1, ip->num_output, 1, 1);
                std::string mm = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + mm + " = matmul(x=" + bvars[0] + ", y=" + wt + ", transpose_x=" + false_b + ", transpose_y=" + true_b + ")[name=string(\"" + mm + "\")];");

                if (ip->bias_term)
                {
                    if (ip->bias_data.elemsize != 4u || ip->bias_data.w < ip->num_output) return -1;
                    std::vector<float> bv(ip->num_output);
                    const float* bp = (const float*)ip->bias_data.data;
                    for (int i = 0; i < ip->num_output; i++) bv[i] = bp[i];
                    std::string bias = mb.add_tensor_fp16(mil_shape_type(out_s), &bv[0], ip->num_output);
                    mm = mb.binary("add", mm, bias, out_s);
                }
                if (emit_activation(mb, ip->activation_type, ip->activation_params, out_s, mm) != 0) return -1;
                out_v = mm;
                break;
            }
            case LayerType::Flatten:
            {
                if (bvars.size() != 1) return -1;
                const size_t total = bshapes[0].elements();
                if (total == 0 || total > 4096) return -1;
                out_s = AneTensorShape(1, (int)total, 1, 1);
                std::vector<int> sh;
                sh.push_back(1);
                sh.push_back(1);
                sh.push_back(1);
                sh.push_back((int)total);
                std::string sh_v = mb.add_vec_i32(sh);
                std::string type_out = mil_shape_type(out_s);
                out_v = mb.new_name("t");
                mb.emit(type_out + " " + out_v + " = reshape(x=" + bvars[0] + ", shape=" + sh_v + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::Sigmoid:
                if (bvars.size() != 1) return -1;
                out_s = bshapes[0];
                out_v = mb.unary("sigmoid", bvars[0], out_s);
                break;
            case LayerType::TanH:
                if (bvars.size() != 1) return -1;
                out_s = bshapes[0];
                out_v = mb.unary("tanh", bvars[0], out_s);
                break;
            case LayerType::GELU:
            {
                if (bvars.size() != 1) return -1;
                out_s = bshapes[0];
                const GELU* gelu = (const GELU*)layer;
                std::string mode = mb.add_scalar_str(gelu->fast_gelu ? "TANH_APPROXIMATION" : "EXACT");
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = gelu(x=" + bvars[0] + ", mode=" + mode + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::Scale:
            {
                if (bvars.size() != 1) return -1;
                const Scale* sc = (const Scale*)layer;
                if (sc->scale_data_size == -233) return -1;
                out_s = bshapes[0];
                const int needed = out_s.dims == 3 ? out_s.c : (out_s.dims == 2 ? out_s.h : out_s.w);
                if (sc->scale_data_size != needed) return -1;
                if (sc->scale_data.elemsize != 4u || (int)sc->scale_data.w < needed) return -1;

                std::vector<float> sv(needed);
                const float* sp = (const float*)sc->scale_data.data;
                for (int i = 0; i < needed; i++) sv[i] = sp[i];

                std::string stype;
                if (out_s.dims == 3)
                    stype = "tensor<fp16, [1," + num_i32(out_s.c) + ",1,1]>";
                else if (out_s.dims == 2)
                    stype = "tensor<fp16, [1,1," + num_i32(out_s.h) + ",1]>";
                else
                    stype = "tensor<fp16, [1,1,1," + num_i32(out_s.w) + "]>";
                std::string scale_t = mb.add_tensor_fp16(stype, &sv[0], sv.size());
                out_v = mb.binary("mul", bvars[0], scale_t, out_s);

                if (sc->bias_term)
                {
                    if (sc->bias_data.elemsize != 4u || (int)sc->bias_data.w < needed) return -1;
                    std::vector<float> bv(needed);
                    const float* bp = (const float*)sc->bias_data.data;
                    for (int i = 0; i < needed; i++) bv[i] = bp[i];
                    std::string bias_t = mb.add_tensor_fp16(stype, &bv[0], bv.size());
                    out_v = mb.binary("add", out_v, bias_t, out_s);
                }
                break;
            }
            case LayerType::Bias:
            {
                if (bvars.size() != 1) return -1;
                const Bias* bi = (const Bias*)layer;
                out_s = bshapes[0];
                if (bi->bias_data_size < 1 || bi->bias_data.elemsize != 4u || bi->bias_data.w < bi->bias_data_size) return -1;
                const float* bp = (const float*)bi->bias_data.data;
                if (out_s.dims == 3)
                {
                    if (bi->bias_data_size != out_s.c) return -1;
                    std::vector<float> bv(out_s.c);
                    for (int i = 0; i < out_s.c; i++) bv[i] = bp[i];
                    std::string btype = "tensor<fp16, [1," + num_i32(out_s.c) + ",1,1]>";
                    std::string bias_t = mb.add_tensor_fp16(btype, &bv[0], bv.size());
                    out_v = mb.binary("add", bvars[0], bias_t, out_s);
                }
                else
                {
                    // ncnn Bias indexes bias_data[0] for every element when c == 1.
                    std::string sc = mb.add_scalar_fp16(bp[0]);
                    out_v = mb.binary("add", bvars[0], sc, out_s);
                }
                break;
            }
            case LayerType::Clip:
            {
                if (bvars.size() != 1) return -1;
                const Clip* cl = (const Clip*)layer;
                out_s = bshapes[0];
                const float lo = cl->min;
                const float hi = cl->max;
                if (lo > hi) return -1;
                const bool has_lo = lo > -3.0e38f;
                const bool has_hi = hi < 3.0e38f;
                if (has_lo && has_hi)
                {
                    std::string alpha = mb.add_scalar_fp16(lo);
                    std::string beta = mb.add_scalar_fp16(hi);
                    out_v = mb.new_name("t");
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = clip(x=" + bvars[0] + ", alpha=" + alpha + ", beta=" + beta + ")[name=string(\"" + out_v + "\")];");
                }
                else if (has_lo)
                {
                    std::string sc = mb.add_scalar_fp16(lo);
                    out_v = mb.binary("maximum", bvars[0], sc, out_s);
                }
                else if (has_hi)
                {
                    std::string sc = mb.add_scalar_fp16(hi);
                    out_v = mb.binary("minimum", bvars[0], sc, out_s);
                }
                else
                {
                    out_v = bvars[0];
                }
                break;
            }
            case LayerType::Concat:
            {
                if (bvars.size() < 2) return -1;
                const Concat* cc = (const Concat*)layer;
                const int dims = bshapes[0].dims;
                if (dims < 1 || dims > 3) return -1;
                int axis = cc->axis;
                if (axis < 0) axis += dims;
                if (axis < 0 || axis >= dims) return -1;
                for (size_t k = 1; k < bshapes.size(); k++)
                {
                    if (bshapes[k].dims != dims) return -1;
                    if (dims >= 2 && bshapes[k].h != bshapes[0].h) return -1;
                    if (dims == 3 && bshapes[k].c != bshapes[0].c) return -1;
                }
                int out_w = bshapes[0].w, out_h = bshapes[0].h, out_c = bshapes[0].c;
                int mil_axis = 3;
                if (dims == 1)
                {
                    if (axis != 0) return -1;
                    out_w = 0;
                    for (size_t k = 0; k < bshapes.size(); k++) out_w += bshapes[k].w;
                    mil_axis = 3;
                }
                else if (dims == 2)
                {
                    if (axis == 0)
                    {
                        out_h = 0;
                        for (size_t k = 0; k < bshapes.size(); k++) out_h += bshapes[k].h;
                        mil_axis = 2;
                    }
                    else
                    {
                        out_w = 0;
                        for (size_t k = 0; k < bshapes.size(); k++) out_w += bshapes[k].w;
                        mil_axis = 3;
                    }
                }
                else
                {
                    if (axis == 0)
                    {
                        out_c = 0;
                        for (size_t k = 0; k < bshapes.size(); k++) out_c += bshapes[k].c;
                        mil_axis = 1;
                    }
                    else if (axis == 1)
                    {
                        out_h = 0;
                        for (size_t k = 0; k < bshapes.size(); k++) out_h += bshapes[k].h;
                        mil_axis = 2;
                    }
                    else
                    {
                        out_w = 0;
                        for (size_t k = 0; k < bshapes.size(); k++) out_w += bshapes[k].w;
                        mil_axis = 3;
                    }
                }
                if (out_w < 1 || out_h < 1 || out_c < 1 || out_w > 4096 || out_h > 4096 || out_c > 4096) return -1;
                out_s = AneTensorShape(dims, out_w, out_h, out_c);
                std::string ax = mb.add_scalar_i32(mil_axis);
                std::string interleave = mb.add_scalar_bool(false);
                std::string vals = "(";
                for (size_t k = 0; k < bvars.size(); k++)
                {
                    if (k) vals += ", ";
                    vals += bvars[k];
                }
                vals += ")";
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = concat(axis=" + ax + ", interleave=" + interleave + ", values=" + vals + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::Softmax:
            {
                if (bvars.size() != 1) return -1;
                const Softmax* sm = (const Softmax*)layer;
                int axis = sm->axis;
                if (axis < 0) axis += bshapes[0].dims;
                int mil_axis = -1;
                if (bshapes[0].dims == 1 && axis == 0) mil_axis = 3;
                if (bshapes[0].dims == 2 && axis == 0) mil_axis = 2;
                if (bshapes[0].dims == 2 && axis == 1) mil_axis = 3;
                if (bshapes[0].dims == 3 && axis == 0) mil_axis = 1;
                if (bshapes[0].dims == 3 && axis == 1) mil_axis = 2;
                if (bshapes[0].dims == 3 && axis == 2) mil_axis = 3;
                if (mil_axis < 0) return -1;
                out_s = bshapes[0];
                std::string ax = mb.add_scalar_i32(mil_axis);
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = softmax(x=" + bvars[0] + ", axis=" + ax + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::BatchNorm:
            {
                if (bvars.size() != 1) return -1;
                const BatchNorm* bn = (const BatchNorm*)layer;
                out_s = bshapes[0];
                int axis_kind = 0, needed = 0;
                if (out_s.dims == 3) { axis_kind = 0; needed = out_s.c; }
                else if (out_s.dims == 2) { axis_kind = 1; needed = out_s.h; }
                else { axis_kind = 2; needed = out_s.w; }
                if (bn->channels < needed || needed < 1) return -1;
                if (bn->slope_data.elemsize != 4u || bn->mean_data.elemsize != 4u ||
                    bn->var_data.elemsize != 4u || bn->bias_data.elemsize != 4u) return -1;
                if (bn->slope_data.w < needed || bn->mean_data.w < needed ||
                    bn->var_data.w < needed || bn->bias_data.w < needed) return -1;
                const float* slope = (const float*)bn->slope_data.data;
                const float* mean = (const float*)bn->mean_data.data;
                const float* var = (const float*)bn->var_data.data;
                const float* bias = (const float*)bn->bias_data.data;
                std::vector<float> av(needed), bv(needed);
                for (int i = 0; i < needed; i++)
                {
                    const float sqrt_var = sqrtf(var[i] + bn->eps);
                    if (!(sqrt_var > 0.f)) return -1;
                    av[i] = bias[i] - slope[i] * mean[i] / sqrt_var;
                    bv[i] = slope[i] / sqrt_var;
                }
                std::string bt = add_axis_tensor_fp16(mb, out_s, axis_kind, bv);
                std::string at = add_axis_tensor_fp16(mb, out_s, axis_kind, av);
                out_v = mb.binary("mul", bvars[0], bt, out_s);
                out_v = mb.binary("add", out_v, at, out_s);
                break;
            }
            case LayerType::PReLU:
            {
                if (bvars.size() != 1) return -1;
                const PReLU* pr = (const PReLU*)layer;
                out_s = bshapes[0];
                if (pr->num_slope < 1 || pr->slope_data.elemsize != 4u || pr->slope_data.w < pr->num_slope) return -1;
                const float* sp = (const float*)pr->slope_data.data;
                int axis_kind = 0, needed = 0;
                if (out_s.dims == 3) { axis_kind = 0; needed = out_s.c; }
                else if (out_s.dims == 2) { axis_kind = 1; needed = out_s.h; }
                else { axis_kind = 2; needed = out_s.w; }
                std::string alpha;
                if (pr->num_slope > 1)
                {
                    if (pr->num_slope < needed) return -1;
                    std::vector<float> sv(needed);
                    for (int i = 0; i < needed; i++) sv[i] = sp[i];
                    alpha = add_axis_tensor_fp16(mb, out_s, axis_kind, sv);
                }
                std::string zero = mb.add_scalar_fp16(0.f);
                std::string neg = mb.binary("minimum", bvars[0], zero, out_s);
                std::string pos = mb.binary("maximum", bvars[0], zero, out_s);
                if (alpha.empty())
                {
                    std::string sc = mb.add_scalar_fp16(sp[0]);
                    neg = mb.binary("mul", neg, sc, out_s);
                }
                else
                {
                    neg = mb.binary("mul", neg, alpha, out_s);
                }
                out_v = mb.binary("add", pos, neg, out_s);
                break;
            }
            case LayerType::ELU:
            {
                if (bvars.size() != 1) return -1;
                const ELU* el = (const ELU*)layer;
                out_s = bshapes[0];
                std::string alpha = mb.add_scalar_fp16(el->alpha);
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = elu(x=" + bvars[0] + ", alpha=" + alpha + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::SELU:
            {
                if (bvars.size() != 1) return -1;
                const SELU* se = (const SELU*)layer;
                out_s = bshapes[0];
                std::string alpha = mb.add_scalar_fp16(se->alpha);
                std::string tmp = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + tmp + " = elu(x=" + bvars[0] + ", alpha=" + alpha + ")[name=string(\"" + tmp + "\")];");
                out_v = emit_scalar_mul(mb, tmp, se->lambda, out_s);
                break;
            }
            case LayerType::Swish:
            {
                if (bvars.size() != 1) return -1;
                out_s = bshapes[0];
                out_v = mb.unary("silu", bvars[0], out_s);
                break;
            }
            case LayerType::HardSigmoid:
            {
                if (bvars.size() != 1) return -1;
                const HardSigmoid* hs = (const HardSigmoid*)layer;
                out_s = bshapes[0];
                std::string alpha = mb.add_scalar_fp16(hs->alpha);
                std::string beta = mb.add_scalar_fp16(hs->beta);
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = sigmoid_hard(x=" + bvars[0] + ", alpha=" + alpha +
                        ", beta=" + beta + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::HardSwish:
            {
                if (bvars.size() != 1) return -1;
                const HardSwish* hsw = (const HardSwish*)layer;
                out_s = bshapes[0];
                std::string alpha = mb.add_scalar_fp16(hsw->alpha);
                std::string beta = mb.add_scalar_fp16(hsw->beta);
                std::string hs = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + hs + " = sigmoid_hard(x=" + bvars[0] + ", alpha=" + alpha +
                        ", beta=" + beta + ")[name=string(\"" + hs + "\")];");
                out_v = mb.binary("mul", bvars[0], hs, out_s);
                break;
            }
            case LayerType::Mish:
            {
                if (bvars.size() != 1) return -1;
                out_s = bshapes[0];
                std::string sp = mb.unary("softplus", bvars[0], out_s);
                std::string th = mb.unary("tanh", sp, out_s);
                out_v = mb.binary("mul", bvars[0], th, out_s);
                break;
            }
            case LayerType::Reshape:
            {
                if (bvars.size() != 1) return -1;
                const Reshape* rs = (const Reshape*)layer;
                if (!rs->shape_expr.empty()) return -1;
                if (rs->ndim < 1 || rs->ndim > 3) return -1;
                const AneTensorShape& in = bshapes[0];
                const long long total = (long long)in.w * in.h * in.c;
                int outw = rs->w, outh = rs->h, outc = rs->c;
                if (rs->ndim == 1)
                {
                    if (outw == 0) outw = in.w;
                    if (outw == -1) outw = (int)total;
                    if (outw <= 0 || (long long)outw != total) return -1;
                    out_s = AneTensorShape(1, outw, 1, 1);
                }
                else if (rs->ndim == 2)
                {
                    if (outw == 0) outw = in.w;
                    if (outh == 0) outh = in.h;
                    if (outw == -1) { if (outh <= 0) return -1; outw = (int)(total / outh); }
                    if (outh == -1) { if (outw <= 0) return -1; outh = (int)(total / outw); }
                    if (outw <= 0 || outh <= 0 || (long long)outw * outh != total) return -1;
                    out_s = AneTensorShape(2, outw, outh, 1);
                }
                else
                {
                    if (outw == 0) outw = in.w;
                    if (outh == 0) outh = in.h;
                    if (outc == 0) outc = in.c;
                    if (outw == -1) { if (outh <= 0 || outc <= 0) return -1; outw = (int)(total / outc / outh); }
                    if (outh == -1) { if (outw <= 0 || outc <= 0) return -1; outh = (int)(total / outc / outw); }
                    if (outc == -1) { if (outw <= 0 || outh <= 0) return -1; outc = (int)(total / outh / outw); }
                    if (outw <= 0 || outh <= 0 || outc <= 0 || (long long)outw * outh * outc != total) return -1;
                    out_s = AneTensorShape(3, outw, outh, outc);
                }
                out_v = emit_reshape_to(mb, bvars[0], out_s);
                break;
            }
            case LayerType::Squeeze:
            {
                if (bvars.size() != 1) return -1;
                const Squeeze* sq = (const Squeeze*)layer;
                const AneTensorShape& in = bshapes[0];
                if (in.dims > 3) return -1;
                bool sw = false, sh = false, sc = false;
                if (sq->axes.empty())
                {
                    sw = in.w == 1 && sq->squeeze_w;
                    sh = in.h == 1 && sq->squeeze_h;
                    sc = in.c == 1 && sq->squeeze_c;
                }
                else
                {
                    if (sq->axes.elemsize != 4u) return -1;
                    const int* axp = (const int*)sq->axes.data;
                    for (int i = 0; i < sq->axes.w; i++)
                    {
                        int axis = axp[i];
                        if (axis < 0) axis += in.dims;
                        if (axis < 0 || axis >= in.dims) return -1;
                        if (in.dims == 1 && axis == 0) sw = in.w == 1;
                        else if (in.dims == 2 && axis == 0) sh = in.h == 1;
                        else if (in.dims == 2 && axis == 1) sw = in.w == 1;
                        else if (in.dims == 3 && axis == 0) sc = in.c == 1;
                        else if (in.dims == 3 && axis == 1) sh = in.h == 1;
                        else if (in.dims == 3 && axis == 2) sw = in.w == 1;
                    }
                }
                out_s = in;
                if (in.dims == 1)
                {
                    if (sw) out_s = AneTensorShape(1, 1, 1, 1);
                }
                else if (in.dims == 2)
                {
                    if (sw && sh) out_s = AneTensorShape(1, 1, 1, 1);
                    else if (sw) out_s = AneTensorShape(1, in.h, 1, 1);
                    else if (sh) out_s = AneTensorShape(1, in.w, 1, 1);
                }
                else
                {
                    if (sw && sh && sc) out_s = AneTensorShape(1, 1, 1, 1);
                    else if (sw && sh) out_s = AneTensorShape(1, in.c, 1, 1);
                    else if (sh && sc) out_s = AneTensorShape(1, in.w, 1, 1);
                    else if (sw && sc) out_s = AneTensorShape(1, in.h, 1, 1);
                    else if (sw) out_s = AneTensorShape(2, in.h, in.c, 1);
                    else if (sh) out_s = AneTensorShape(2, in.w, in.c, 1);
                    else if (sc) out_s = AneTensorShape(2, in.w, in.h, 1);
                }
                out_v = out_s.same(in) ? bvars[0] : emit_reshape_to(mb, bvars[0], out_s);
                break;
            }
            case LayerType::ExpandDims:
            {
                if (bvars.size() != 1) return -1;
                const ExpandDims* ed = (const ExpandDims*)layer;
                const AneTensorShape& in = bshapes[0];
                if (in.dims > 3) return -1;
                if (ed->axes.empty() || ed->axes.elemsize != 4u) return -1;
                const int outdims = in.dims + ed->axes.w;
                if (outdims < 1 || outdims > 3) return -1;
                bool inserted[3] = {false, false, false};
                const int* axp = (const int*)ed->axes.data;
                for (int i = 0; i < ed->axes.w; i++)
                {
                    int axis = axp[i];
                    if (axis < 0) axis += outdims;
                    if (axis < 0 || axis >= outdims || inserted[axis]) return -1;
                    inserted[axis] = true;
                }
                int in_sf[3] = {in.w, 1, 1};
                int in_len = 1;
                if (in.dims == 3) { in_sf[0] = in.c; in_sf[1] = in.h; in_sf[2] = in.w; in_len = 3; }
                else if (in.dims == 2) { in_sf[0] = in.h; in_sf[1] = in.w; in_len = 2; }
                int out_sf[3] = {1, 1, 1};
                int si = 0;
                for (int i = 0; i < outdims; i++)
                {
                    if (inserted[i]) out_sf[i] = 1;
                    else
                    {
                        if (si >= in_len) return -1;
                        out_sf[i] = in_sf[si++];
                    }
                }
                if (si != in_len) return -1;
                if (outdims == 1) out_s = AneTensorShape(1, out_sf[0], 1, 1);
                else if (outdims == 2) out_s = AneTensorShape(2, out_sf[1], out_sf[0], 1);
                else out_s = AneTensorShape(3, out_sf[2], out_sf[1], out_sf[0]);
                out_v = emit_reshape_to(mb, bvars[0], out_s);
                break;
            }
            case LayerType::Permute:
            {
                if (bvars.size() != 1) return -1;
                const Permute* pm = (const Permute*)layer;
                const AneTensorShape& in = bshapes[0];
                if (in.dims == 1 || pm->order_type == 0)
                {
                    out_s = in;
                    out_v = bvars[0];
                    break;
                }
                std::vector<int> perm;
                if (in.dims == 2)
                {
                    static const int t2[2][2] = {{0, 1}, {1, 0}};
                    if (pm->order_type < 0 || pm->order_type > 1) return -1;
                    const int* axes = t2[pm->order_type];
                    const int sh[2] = {in.w, in.h};
                    out_s = AneTensorShape(2, sh[axes[0]], sh[axes[1]], 1);
                    perm.push_back(0);
                    perm.push_back(1);
                    perm.push_back(axes[1] == 0 ? 3 : 2);
                    perm.push_back(axes[0] == 0 ? 3 : 2);
                }
                else if (in.dims == 3)
                {
                    static const int t3[6][4] = {
                        {0, 1, 3}, {1, 0, 3}, {0, 3, 1}, {3, 0, 1}, {1, 3, 0}, {3, 1, 0}
                    };
                    if (pm->order_type < 0 || pm->order_type > 5) return -1;
                    const int* axes = t3[pm->order_type];
                    const int sh[4] = {in.w, in.h, 1, in.c};
                    out_s = AneTensorShape(3, sh[axes[0]], sh[axes[1]], sh[axes[3]]);
                    int pos_to_mil[4] = {3, 2, -1, 1};
                    if (pos_to_mil[axes[3]] < 0 || pos_to_mil[axes[1]] < 0 || pos_to_mil[axes[0]] < 0) return -1;
                    perm.push_back(0);
                    perm.push_back(pos_to_mil[axes[3]]);
                    perm.push_back(pos_to_mil[axes[1]]);
                    perm.push_back(pos_to_mil[axes[0]]);
                }
                else
                {
                    return -1;
                }
                std::string pm_v = mb.add_vec_i32(perm);
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = transpose(x=" + bvars[0] + ", perm=" + pm_v +
                        ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::Padding:
            {
                if (bvars.size() != 1) return -1;
                const Padding* pd = (const Padding*)layer;
                if (pd->per_channel_pad_data_size != 0) return -1;
                if (pd->type < 0 || pd->type > 2) return -1;
                if (pd->top < 0 || pd->bottom < 0 || pd->left < 0 || pd->right < 0 || pd->front < 0 || pd->behind < 0) return -1;
                const AneTensorShape& in = bshapes[0];
                int pt = 0, pb = 0, pl = 0, pr = 0, pf = 0, pbe = 0;
                if (in.dims == 1)
                {
                    pl = pd->left;
                    pr = pd->right;
                }
                else if (in.dims == 2)
                {
                    pt = pd->top;
                    pb = pd->bottom;
                    pl = pd->left;
                    pr = pd->right;
                }
                else
                {
                    pt = pd->top;
                    pb = pd->bottom;
                    pl = pd->left;
                    pr = pd->right;
                    pf = pd->front;
                    pbe = pd->behind;
                }
                if (!pt && !pb && !pl && !pr && !pf && !pbe)
                {
                    out_s = in;
                    out_v = bvars[0];
                    break;
                }
                out_s = AneTensorShape(in.dims, in.w + pl + pr, in.h + pt + pb, in.c + pf + pbe);
                if (!valid_mil_shape(out_s)) return -1;
                std::vector<int> padv;
                padv.push_back(0);
                padv.push_back(0);
                padv.push_back(pf);
                padv.push_back(pbe);
                padv.push_back(pt);
                padv.push_back(pb);
                padv.push_back(pl);
                padv.push_back(pr);
                std::string pad_v = mb.add_vec_i32(padv);
                const char* mode = pd->type == 0 ? "constant" : (pd->type == 1 ? "replicate" : "reflect");
                std::string mode_v = mb.add_scalar_str(mode);
                std::string cv = mb.add_scalar_fp16(pd->type == 0 ? pd->value : 0.f);
                out_v = mb.new_name("t");
                mb.emit(mil_shape_type(out_s) + " " + out_v + " = pad(x=" + bvars[0] + ", pad=" + pad_v +
                        ", mode=" + mode_v + ", constant_val=" + cv + ")[name=string(\"" + out_v + "\")];");
                break;
            }
            case LayerType::Crop:
            {
                if (bvars.size() != 1) return -1;
                const Crop* crop = (const Crop*)layer;
                if (!crop->starts_expr.empty() || !crop->ends_expr.empty() || !crop->axes_expr.empty()) return -1;
                const AneTensorShape& in = bshapes[0];
                if (in.dims < 1 || in.dims > 3) return -1;
                int woff = 0, hoff = 0, coff = 0;
                int outw = in.w, outh = in.h, outc = in.c;
                const bool numpy_style = !crop->starts.empty() && !crop->ends.empty();
                if (numpy_style)
                {
                    if (crop->starts.elemsize != 4u || crop->ends.elemsize != 4u) return -1;
                    if (crop->starts.w != crop->ends.w) return -1;
                    const int* stp = (const int*)crop->starts.data;
                    const int* enp = (const int*)crop->ends.data;
                    int naxes = crop->axes.w;
                    if (naxes == 0) naxes = in.dims;
                    else
                    {
                        if (crop->axes.elemsize != 4u || crop->axes.w != crop->starts.w) return -1;
                    }
                    if (crop->starts.w < naxes) return -1;
                    const int* axp = crop->axes.empty() ? 0 : (const int*)crop->axes.data;
                    for (int i = 0; i < naxes; i++)
                    {
                        int axis = axp ? axp[i] : i;
                        if (axis < 0) axis += in.dims;
                        if (axis < 0 || axis >= in.dims) return -1;
                        int start = stp[i], end = enp[i];
                        int dim_size = 0;
                        if (in.dims == 1) dim_size = in.w;
                        else if (in.dims == 2) dim_size = axis == 0 ? in.h : in.w;
                        else dim_size = axis == 0 ? in.c : (axis == 1 ? in.h : in.w);
                        if (start == -233) start = 0;
                        if (end == -233) end = dim_size;
                        const int off = start >= 0 ? start : dim_size + start;
                        const int len = std::min(dim_size, end > 0 ? end : dim_size + end) - off;
                        if (off < 0 || len <= 0 || off + len > dim_size) return -1;
                        if (in.dims == 1) { woff = off; outw = len; }
                        else if (in.dims == 2) { if (axis == 0) { hoff = off; outh = len; } else { woff = off; outw = len; } }
                        else if (axis == 0) { coff = off; outc = len; }
                        else if (axis == 1) { hoff = off; outh = len; }
                        else { woff = off; outw = len; }
                    }
                }
                else
                {
                    if (crop->woffset < 0 || crop->hoffset < 0 || crop->coffset < 0 ||
                        crop->woffset2 < 0 || crop->hoffset2 < 0 || crop->coffset2 < 0) return -1;
                    woff = crop->woffset;
                    hoff = crop->hoffset;
                    coff = crop->coffset;
                    const int remw = in.w - crop->woffset - crop->woffset2;
                    outw = crop->outw == -233 ? remw : std::min(crop->outw, remw);
                    if (in.dims >= 2)
                    {
                        const int remh = in.h - crop->hoffset - crop->hoffset2;
                        outh = crop->outh == -233 ? remh : std::min(crop->outh, remh);
                    }
                    else outh = 1;
                    if (in.dims == 3)
                    {
                        const int remc = in.c - crop->coffset - crop->coffset2;
                        outc = crop->outc == -233 ? remc : std::min(crop->outc, remc);
                    }
                    else outc = 1;
                }
                if (woff < 0 || hoff < 0 || coff < 0 || outw <= 0 || outh <= 0 || outc <= 0) return -1;
                if (woff + outw > in.w || hoff + outh > in.h || coff + outc > in.c) return -1;
                out_s = AneTensorShape(in.dims, outw, outh, outc);
                const int c0 = in.dims == 3 ? coff : 0;
                const int c1 = in.dims == 3 ? coff + outc : 1;
                const int h0 = in.dims >= 2 ? hoff : 0;
                const int h1 = in.dims >= 2 ? hoff + outh : 1;
                out_v = emit_slice_by_index(mb, bvars[0], out_s, c0, c1, h0, h1, woff, woff + outw);
                break;
            }
            case LayerType::Slice:
            {
                if (bvars.size() != 1) return -1;
                const Slice* sl = (const Slice*)layer;
                const AneTensorShape& in = bshapes[0];
                if (in.dims < 1 || in.dims > 3) return -1;
                int axis = sl->axis;
                if (axis < 0) axis += in.dims;
                if (axis < 0 || axis >= in.dims) return -1;
                const int axis_size = in.dims == 3 ? (axis == 0 ? in.c : (axis == 1 ? in.h : in.w))
                                                   : (in.dims == 2 ? (axis == 0 ? in.h : in.w) : in.w);
                const int ntop = (int)n.tops.size();
                if (ntop < 1) return -1;
                const int* slices_ptr = sl->slices.empty() ? 0 : (const int*)sl->slices.data;
                const int* indices_ptr = sl->indices.empty() ? 0 : (const int*)sl->indices.data;
                if (!slices_ptr && !indices_ptr) return -1;
                if (slices_ptr && sl->slices.elemsize != 4u) return -1;
                if (indices_ptr && sl->indices.elemsize != 4u) return -1;
                if (indices_ptr)
                {
                    if (sl->indices.w < ntop - 1) return -1;
                }
                else
                {
                    if (sl->slices.w < ntop) return -1;
                }
                int q = 0;
                for (int i = 0; i < ntop; i++)
                {
                    int slice;
                    if (indices_ptr)
                    {
                        if (i == ntop - 1)
                        {
                            slice = axis_size - q;
                        }
                        else
                        {
                            const int indice = indices_ptr[i];
                            const int pos = indice < 0 ? axis_size + indice : indice;
                            slice = pos - q;
                        }
                    }
                    else
                    {
                        slice = slices_ptr[i];
                        if (slice == -233) slice = (axis_size - q) / (ntop - i);
                    }
                    if (slice <= 0 || q + slice > axis_size) return -1;
                    AneTensorShape os = in;
                    int c0 = 0, c1 = in.c, h0 = 0, h1 = in.h, w0 = 0, w1 = in.w;
                    if (in.dims == 1)
                    {
                        os.w = slice;
                        w0 = q;
                        w1 = q + slice;
                    }
                    else if (in.dims == 2)
                    {
                        if (axis == 0) { os.h = slice; h0 = q; h1 = q + slice; }
                        else { os.w = slice; w0 = q; w1 = q + slice; }
                    }
                    else
                    {
                        if (axis == 0) { os.c = slice; c0 = q; c1 = q + slice; }
                        else if (axis == 1) { os.h = slice; h0 = q; h1 = q + slice; }
                        else { os.w = slice; w0 = q; w1 = q + slice; }
                    }
                    if (!os.valid()) return -1;
                    multi_s.push_back(os);
                    multi_v.push_back(emit_slice_by_index(mb, bvars[0], os, c0, c1, h0, h1, w0, w1));
                    q += slice;
                }
                break;
            }
            case LayerType::Interp:
            {
                if (bvars.size() != 1) return -1;
                const Interp* ip = (const Interp*)layer;
                if (ip->dynamic_target_size != 0 || !ip->size_expr.empty()) return -1;
                if (ip->resize_type != 1 && ip->resize_type != 2) return -1;
                const AneTensorShape& in = bshapes[0];
                if (in.dims != 2 && in.dims != 3) return -1;
                // Mirror Interp::forward(Mat&): either target dimension being zero falls
                // back to scale-based sizing, and 2D blobs always keep their height.
                int outw = ip->output_width;
                int outh = ip->output_height;
                if (outw == 0 || outh == 0)
                {
                    outw = (int)(in.w * ip->width_scale);
                    outh = (int)(in.h * ip->height_scale);
                }
                if (in.dims == 2) outh = in.h;
                if (outw < 1 || outh < 1 || outw > 4096 || outh > 4096) return -1;
                out_s = AneTensorShape(in.dims, outw, outh, in.c);
                if (in.w == outw && (in.dims == 2 || in.h == outh))
                {
                    out_v = bvars[0];
                    break;
                }
                if (ip->resize_type == 1)
                {
                    if (outw < in.w || outh < in.h || outw % in.w != 0 || outh % in.h != 0) return -1;
                    std::string th = mb.add_scalar_i32(outh);
                    std::string tw = mb.add_scalar_i32(outw);
                    out_v = mb.new_name("t");
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = resize_nearest_neighbor(x=" + bvars[0] +
                            ", target_size_height=" + th + ", target_size_width=" + tw +
                            ")[name=string(\"" + out_v + "\")];");
                }
                else
                {
                    if (in.w < 2) return -1;
                    if (in.dims == 3 && in.h < 2) return -1;
                    std::string th = mb.add_scalar_i32(outh);
                    std::string tw = mb.add_scalar_i32(outw);
                    std::string sm = mb.add_scalar_str(ip->align_corner ? "ALIGN_CORNERS" : "UNALIGN_CORNERS");
                    out_v = mb.new_name("t");
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = resize_bilinear(x=" + bvars[0] +
                            ", target_size_height=" + th + ", target_size_width=" + tw +
                            ", sampling_mode=" + sm + ")[name=string(\"" + out_v + "\")];");
                }
                break;
            }
            case LayerType::MatMul:
            {
                if (bvars.size() != 2) return -1;
                const MatMul* mm = (const MatMul*)layer;
                if (mm->transB != 0 && mm->transB != 1) return -1;
                const AneTensorShape& A = bshapes[0];
                const AneTensorShape& B = bshapes[1];
                if (A.dims < 1 || A.dims > 3 || B.dims < 1 || B.dims > 3) return -1;
                if (A.dims == 1 && B.dims == 1)
                {
                    if (A.w != B.w) return -1;
                    std::string fx = mb.add_scalar_bool(false);
                    std::string fy = mb.add_scalar_bool(true);
                    out_s = AneTensorShape(1, 1, 1, 1);
                    out_v = mb.new_name("t");
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = matmul(x=" + bvars[0] + ", y=" + bvars[1] +
                            ", transpose_x=" + fx + ", transpose_y=" + fy + ")[name=string(\"" + out_v + "\")];");
                    break;
                }
                int M = A.dims == 1 ? 1 : A.h;
                int K = A.w;
                int Ac = A.dims == 3 ? A.c : 1;
                int Bc = B.dims == 3 ? B.c : 1;
                int Hy = B.dims == 1 ? 1 : B.h;
                int Wy = B.w;
                if (B.dims == 1)
                {
                    if (K != Wy) return -1;
                    // ncnn reshapes 1D B to (K,1) and computes A @ B^T -> N=1
                    Hy = 1;
                }
                int N;
                bool ty;
                if (B.dims == 1)
                {
                    N = 1;
                    ty = true;
                }
                else if (mm->transB == 0)
                {
                    if (K != Hy) return -1;
                    N = Wy;
                    ty = false;
                }
                else
                {
                    if (K != Wy) return -1;
                    N = Hy;
                    ty = true;
                }
                if (Ac != Bc && Ac != 1 && Bc != 1) return -1;
                const int batch = std::max(Ac, Bc);
                if (M < 1 || N < 1 || batch < 1 || M > 4096 || N > 4096 || batch > 4096) return -1;
                AneTensorShape res_s(3, N, M, batch);
                std::string fx = mb.add_scalar_bool(false);
                std::string fy = mb.add_scalar_bool(ty);
                std::string res = mb.new_name("t");
                mb.emit(mil_shape_type(res_s) + " " + res + " = matmul(x=" + bvars[0] + ", y=" + bvars[1] +
                        ", transpose_x=" + fx + ", transpose_y=" + fy + ")[name=string(\"" + res + "\")];");
                if (A.dims == 1 && B.dims == 2)
                {
                    out_s = AneTensorShape(1, N, 1, 1);
                }
                else if (A.dims == 2 && B.dims == 1)
                {
                    out_s = AneTensorShape(1, M, 1, 1);
                }
                else if (A.dims == 1 && B.dims == 3)
                {
                    out_s = AneTensorShape(2, N, B.c, 1);
                }
                else if (A.dims == 3 && B.dims == 1)
                {
                    out_s = AneTensorShape(2, M, A.c, 1);
                }
                else if (A.dims == 2 && B.dims == 2)
                {
                    out_s = AneTensorShape(2, N, M, 1);
                }
                else
                {
                    out_s = AneTensorShape(3, N, M, batch);
                }
                if (out_s.milC() == res_s.milC() && out_s.milH() == res_s.milH() && out_s.milW() == res_s.milW())
                    out_v = res;
                else
                    out_v = emit_reshape_to(mb, res, out_s);
                break;
            }
            case LayerType::PixelShuffle:
            {
                if (bvars.size() != 1) return -1;
                const PixelShuffle* ps = (const PixelShuffle*)layer;
                const AneTensorShape& in = bshapes[0];
                if (in.dims != 3) return -1;
                const int r = ps->upscale_factor;
                if (r < 1 || (ps->mode != 0 && ps->mode != 1)) return -1;
                if (in.c % (r * r) != 0) return -1;
                out_s = AneTensorShape(3, in.w * r, in.h * r, in.c / (r * r));
                if (!valid_mil_shape(out_s)) return -1;
                std::string rv = mb.add_scalar_i32(r);
                out_v = mb.new_name("t");
                if (ps->mode == 0)
                {
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = pixel_shuffle(x=" + bvars[0] + ", upscale_factor=" + rv +
                            ")[name=string(\"" + out_v + "\")];");
                }
                else
                {
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = depth_to_space(x=" + bvars[0] + ", block_size=" + rv +
                            ")[name=string(\"" + out_v + "\")];");
                }
                break;
            }
            case LayerType::ShuffleChannel:
            {
                if (bvars.size() != 1) return -1;
                const ShuffleChannel* sc = (const ShuffleChannel*)layer;
                const AneTensorShape& in = bshapes[0];
                if (in.dims != 3 || sc->group <= 0 || in.c % sc->group != 0) return -1;
                const int g = sc->reverse ? in.c / sc->group : sc->group;
                const int cpg = in.c / g;
                out_s = in;
                if (g == 1 || cpg == 1)
                {
                    out_v = bvars[0];
                    break;
                }
                const long long hw_ll = (long long)in.h * in.w;
                if (hw_ll < 1 || hw_ll > 4096) return -1;
                const int hw = (int)hw_ll;
                AneTensorShape mid_s(3, hw, cpg, g);
                std::string mid = emit_reshape_to(mb, bvars[0], mid_s);
                std::vector<int> perm;
                perm.push_back(0);
                perm.push_back(2);
                perm.push_back(1);
                perm.push_back(3);
                std::string pm_v = mb.add_vec_i32(perm);
                AneTensorShape tr_s(3, hw, g, cpg);
                std::string tr = mb.new_name("t");
                mb.emit(mil_shape_type(tr_s) + " " + tr + " = transpose(x=" + mid + ", perm=" + pm_v +
                        ")[name=string(\"" + tr + "\")];");
                out_v = emit_reshape_to(mb, tr, out_s);
                break;
            }
            case LayerType::InstanceNorm:
            {
                if (bvars.size() != 1) return -1;
                const InstanceNorm* inorm = (const InstanceNorm*)layer;
                out_s = bshapes[0];
                const int C = out_s.milC();
                if (inorm->eps < 0.f) return -1;
                std::string eps = mb.add_scalar_fp16(inorm->eps);
                out_v = mb.new_name("t");
                if (inorm->affine)
                {
                    if (inorm->channels < C || inorm->gamma_data.elemsize != 4u || inorm->beta_data.elemsize != 4u) return -1;
                    if (inorm->gamma_data.w < C || inorm->beta_data.w < C) return -1;
                    std::vector<float> gv(C), bv(C);
                    const float* gp = (const float*)inorm->gamma_data.data;
                    const float* bp = (const float*)inorm->beta_data.data;
                    for (int i = 0; i < C; i++)
                    {
                        gv[i] = gp[i];
                        bv[i] = bp[i];
                    }
                    std::string gtype = "tensor<fp16, [" + num_i32(C) + "]>";
                    std::string gt = mb.add_tensor_fp16(gtype, &gv[0], gv.size());
                    std::string bt = mb.add_tensor_fp16(gtype, &bv[0], bv.size());
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = instance_norm(x=" + bvars[0] + ", gamma=" + gt +
                            ", beta=" + bt + ", epsilon=" + eps + ")[name=string(\"" + out_v + "\")];");
                }
                else
                {
                    mb.emit(mil_shape_type(out_s) + " " + out_v + " = instance_norm(x=" + bvars[0] +
                            ", epsilon=" + eps + ")[name=string(\"" + out_v + "\")];");
                }
                break;
            }
            case LayerType::Reduction:
            {
                if (bvars.size() != 1) return -1;
                const Reduction* rd = (const Reduction*)layer;
                if (rd->operation < Reduction::ReductionOp_SUM || rd->operation > Reduction::ReductionOp_LogSumExp) return -1;
                const AneTensorShape& in = bshapes[0];
                bool rw = false, rh = false, rc = false;
                if (rd->reduce_all)
                {
                    rw = rh = rc = true;
                }
                else if (in.dims == 1)
                {
                    rw = true;
                }
                else
                {
                    if (!rd->axes.empty() && rd->axes.elemsize != 4u) return -1;
                    const int* axp = (const int*)rd->axes.data;
                    for (int i = 0; i < rd->axes.w; i++)
                    {
                        int axis = axp[i];
                        if (axis < 0) axis += in.dims;
                        if (in.dims == 2)
                        {
                            if (axis == 0) rh = true;
                            else if (axis == 1) rw = true;
                            else return -1;
                        }
                        else if (in.dims == 3)
                        {
                            if (axis == 0) rc = true;
                            else if (axis == 1) rh = true;
                            else if (axis == 2) rw = true;
                            else return -1;
                        }
                        else return -1;
                    }
                }
                std::vector<int> mil_axes;
                if (rc) mil_axes.push_back(1);
                if (rh) mil_axes.push_back(2);
                if (rw) mil_axes.push_back(3);
                if (mil_axes.empty()) return -1;
                int outdims = 1, ow = 1, oh = 1, oc = 1;
                if (rd->keepdims)
                {
                    outdims = in.dims;
                    ow = rw ? 1 : in.w;
                    oh = rh ? 1 : in.h;
                    oc = rc ? 1 : in.c;
                }
                else
                {
                    std::vector<int> shp;
                    if (!rw) shp.push_back(in.w);
                    if (in.dims >= 2 && !rh) shp.push_back(in.h);
                    if (in.dims >= 3 && !rc) shp.push_back(in.c);
                    outdims = (int)shp.size();
                    if (outdims == 0) { outdims = 1; ow = 1; oh = 1; oc = 1; }
                    else if (outdims == 1) ow = shp[0];
                    else if (outdims == 2) { ow = shp[0]; oh = shp[1]; }
                    else { ow = shp[0]; oh = shp[1]; oc = shp[2]; }
                }
                out_s = AneTensorShape(outdims, ow, oh, oc);
                AneTensorShape mid_s(in.dims, rw ? 1 : in.w, rh ? 1 : in.h, rc ? 1 : in.c);
                std::string ax_v = mb.add_vec_i32(mil_axes);
                std::string kd = mb.add_scalar_bool(true);
                std::string res;
                if (rd->operation == Reduction::ReductionOp_LogSumExp)
                {
                    std::string maxv = mb.new_name("t");
                    mb.emit(mil_shape_type(mid_s) + " " + maxv + " = reduce_max(x=" + bvars[0] + ", axes=" + ax_v +
                            ", keep_dims=" + kd + ")[name=string(\"" + maxv + "\")];");
                    std::string shifted = mb.binary("sub", bvars[0], maxv, in);
                    std::string ex = mb.unary("exp", shifted, in);
                    std::string sum = mb.new_name("t");
                    mb.emit(mil_shape_type(mid_s) + " " + sum + " = reduce_sum(x=" + ex + ", axes=" + ax_v +
                            ", keep_dims=" + kd + ")[name=string(\"" + sum + "\")];");
                    std::string lgeps = mb.add_scalar_fp16(1e-6f);
                    std::string lg = mb.new_name("t");
                    mb.emit(mil_shape_type(mid_s) + " " + lg + " = log(x=" + sum + ", epsilon=" + lgeps +
                            ")[name=string(\"" + lg + "\")];");
                    res = mb.binary("add", lg, maxv, mid_s);
                }
                else
                {
                    std::string x = bvars[0];
                    const char* opname = 0;
                    bool need_abs = false, need_sq = false, need_sqrt = false, need_log = false;
                    switch (rd->operation)
                    {
                        case Reduction::ReductionOp_SUM: opname = "reduce_sum"; break;
                        case Reduction::ReductionOp_MEAN: opname = "reduce_mean"; break;
                        case Reduction::ReductionOp_ASUM:
                        case Reduction::ReductionOp_L1: opname = "reduce_sum"; need_abs = true; break;
                        case Reduction::ReductionOp_SUMSQ:
                            opname = "reduce_sum"; need_sq = true; break;
                        case Reduction::ReductionOp_L2:
                            opname = "reduce_sum"; need_sq = true; need_sqrt = true; break;
                        case Reduction::ReductionOp_MAX: opname = "reduce_max"; break;
                        case Reduction::ReductionOp_MIN: opname = "reduce_min"; break;
                        case Reduction::ReductionOp_PROD: opname = "reduce_prod"; break;
                        case Reduction::ReductionOp_LogSum: opname = "reduce_sum"; need_log = true; break;
                        default: return -1;
                    }
                    if (need_abs) x = mb.unary("abs", x, in);
                    if (need_sq) x = mb.binary("mul", x, x, in);
                    res = mb.new_name("t");
                    mb.emit(mil_shape_type(mid_s) + " " + res + " = " + opname + "(x=" + x + ", axes=" + ax_v +
                            ", keep_dims=" + kd + ")[name=string(\"" + res + "\")];");
                    if (need_sqrt) res = mb.unary("sqrt", res, mid_s);
                    if (need_log)
                    {
                        std::string lgeps = mb.add_scalar_fp16(1e-6f);
                        std::string lg = mb.new_name("t");
                        mb.emit(mil_shape_type(mid_s) + " " + lg + " = log(x=" + res + ", epsilon=" + lgeps +
                                ")[name=string(\"" + lg + "\")];");
                        res = lg;
                    }
                }
                res = emit_scalar_mul(mb, res, rd->coeff, mid_s);
                if (mid_s.milC() == out_s.milC() && mid_s.milH() == out_s.milH() && mid_s.milW() == out_s.milW())
                    out_v = res;
                else
                    out_v = emit_reshape_to(mb, res, out_s);
                break;
            }
            default:
                return -1;
        }

        if (!multi_v.empty())
        {
            if (multi_v.size() != n.tops.size() || multi_s.size() != multi_v.size()) return -1;
            for (size_t t = 0; t < multi_v.size(); t++)
            {
                const int tl = n.tops[t];
                if (tl < 0 || tl > max_local || has_shape[tl]) return -1;
                shapes[tl] = multi_s[t];
                has_shape[tl] = true;
                vars[tl] = multi_v[t];
            }
        }
        else
        {
            if (n.tops.size() != 1) return -1;
            const int top_local = n.tops[0];
            if (top_local < 0 || top_local > max_local || has_shape[top_local]) return -1;
            shapes[top_local] = out_s;
            has_shape[top_local] = true;
            vars[top_local] = out_v;
        }
    }

    std::string outputs_decl;
    for (int j = 0; j < output_count; j++)
    {
        const int local = output_blobs[j];
        if (local < 0 || local >= max_local + 1 || !has_shape[local] || vars[local].empty()) return -1;
        io_bytes += shapes[local].elements() * 2;
        if (io_bytes > (256u << 20)) return -1;

        // Give every exported port a distinct MIL value name via an identity add(+0).
        std::string z = mb.add_scalar_fp16(0.f);
        std::string out_name = "out_" + num_i32(j);
        mb.emit(mil_shape_type(shapes[local]) + " " + out_name + " = add(x=" + vars[local] + ", y=" + z + ")[name=string(\"" + out_name + "\")];");
        output_shapes.push_back(shapes[local]);
        if (j) outputs_decl += ", ";
        outputs_decl += out_name;
    }

    std::string inputs_decl;
    for (int i = 0; i < input_count; i++)
    {
        if (i) inputs_decl += ", ";
        inputs_decl += mil_shape_type(input_shapes[i]) + " in_" + num_i32(i);
    }

    mil_text = "program(1.3) {\n  func main<ios18>(" + inputs_decl + ") {\n" + mb.body + "  } -> (" + outputs_decl + ");\n}\n";
    if (mil_text.size() > (16u << 20)) return -1;
    weight_blob.swap(mb.weights);
    return 0;
}

} // namespace ncnn
