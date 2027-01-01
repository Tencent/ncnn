// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "datareader.h"
#include "layer.h"
#include "mat.h"
#include "modelbin.h"
#include "net.h"
#include "paramdict.h"

#include "ane/ane_serialize.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <vector>

static void set_env_var(const char* k, const char* v)
{
    if (v)
        setenv(k, v, 1);
    else
        unsetenv(k);
}

static void append_u32(std::vector<uint8_t>& b, uint32_t v)
{
    b.push_back(v & 0xff);
    b.push_back((v >> 8) & 0xff);
    b.push_back((v >> 16) & 0xff);
    b.push_back((v >> 24) & 0xff);
}

static void append_floats(std::vector<uint8_t>& b, const std::vector<float>& vals)
{
    for (size_t i = 0; i < vals.size(); i++)
    {
        uint32_t u;
        memcpy(&u, &vals[i], 4);
        append_u32(b, u);
    }
}

// Serialize child layers' weights into real ncnn .bin bytes (type-0 fp32 tag=0 + floats, raw fp32 bias).
static void build_child_weights_bin(const std::vector<ncnn::AneChildNode>& nodes,
                                    const std::vector<std::vector<float> >& weights,
                                    const std::vector<std::vector<float> >& biases,
                                    std::vector<uint8_t>& bin)
{
    bin.clear();
    for (size_t i = 0; i < nodes.size(); i++)
    {
        const std::string& t = nodes[i].type;
        if (t == "Convolution" || t == "ConvolutionDepthWise")
        {
            append_u32(bin, 0);
            append_floats(bin, weights[i]);
            if (nodes[i].pd.get(5, 0))
                append_floats(bin, biases[i]);
        }
        else if (t == "InnerProduct")
        {
            append_u32(bin, 0);
            append_floats(bin, weights[i]);
            if (nodes[i].pd.get(1, 0))
                append_floats(bin, biases[i]);
        }
        else if (t == "Scale")
        {
            // Scale/Bias load with mb.load(n, 1) -> raw fp32, no tag.
            append_floats(bin, weights[i]);
            if (nodes[i].pd.get(1, 0))
                append_floats(bin, biases[i]);
        }
        else if (t == "Bias")
        {
            append_floats(bin, weights[i]);
        }
        else if (t == "BatchNorm")
        {
            // slope, mean, var, bias (4 * channels raw fp32)
            append_floats(bin, weights[i]);
        }
        else if (t == "PReLU")
        {
            append_floats(bin, weights[i]);
        }
        else if (t == "InstanceNorm")
        {
            if (nodes[i].pd.get(2, 1))
            {
                append_floats(bin, weights[i]);
                append_floats(bin, biases[i]);
            }
        }
    }
}

static std::vector<ncnn::Mat> run_child_layers_naive(const std::vector<ncnn::AneChildNode>& nodes,
        const std::vector<std::vector<float> >& weights,
        const std::vector<std::vector<float> >& biases,
        const std::vector<ncnn::Mat>& inputs,
        const std::vector<int>& input_blobs,
        const std::vector<int>& output_blobs,
        int local_count)
{
    std::vector<uint8_t> bin;
    build_child_weights_bin(nodes, weights, biases, bin);
    const unsigned char* mem = bin.empty() ? 0 : &bin[0];
    ncnn::DataReaderFromMemory dr(mem, bin.size());
    ncnn::ModelBinFromDataReader mb(dr);

    std::vector<ncnn::Layer*> layers(nodes.size(), 0);
    for (size_t i = 0; i < nodes.size(); i++)
    {
        layers[i] = ncnn::create_layer_naive(nodes[i].type.c_str());
        layers[i]->load_param(nodes[i].pd);
        layers[i]->load_model(mb);
        ncnn::Option opt;
        opt.num_threads = 1;
        layers[i]->create_pipeline(opt);
    }

    std::vector<ncnn::Mat> blobs(local_count);
    for (size_t i = 0; i < input_blobs.size(); i++)
        blobs[input_blobs[i]] = inputs[i];

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_storage = false;
    opt.use_bf16_storage = false;

    for (size_t i = 0; i < nodes.size(); i++)
    {
        const ncnn::AneChildNode& n = nodes[i];
        std::vector<ncnn::Mat> cin(n.bottoms.size());
        for (size_t j = 0; j < n.bottoms.size(); j++) cin[j] = blobs[n.bottoms[j]];
        std::vector<ncnn::Mat> cout(n.tops.size());
        int ret;
        if (layers[i]->one_blob_only && cin.size() == 1 && cout.size() == 1)
            ret = layers[i]->forward(cin[0], cout[0], opt);
        else
            ret = layers[i]->forward(cin, cout, opt);
        if (ret != 0)
            fprintf(stderr, "naive reference child %zu forward failed %d\n", i, ret);
        for (size_t j = 0; j < n.tops.size(); j++) blobs[n.tops[j]] = cout[j];
    }

    std::vector<ncnn::Mat> out(output_blobs.size());
    for (size_t j = 0; j < output_blobs.size(); j++) out[j] = blobs[output_blobs[j]];

    for (size_t i = 0; i < layers.size(); i++)
    {
        layers[i]->destroy_pipeline(opt);
        delete layers[i];
    }
    return out;
}

static int build_anegraph(ncnn::Layer*& out_layer, const std::vector<ncnn::AneChildNode>& nodes,
                          const std::vector<int>& input_blobs, const std::vector<int>& output_blobs,
                          const std::vector<std::vector<float> >& weights,
                          const std::vector<std::vector<float> >& biases,
                          std::vector<uint8_t>& keep_bin)
{
    std::vector<uint8_t> manifest;
    ncnn::ane_serialize_manifest(nodes, input_blobs, output_blobs, manifest);

    std::vector<uint8_t> wbin;
    build_child_weights_bin(nodes, weights, biases, wbin);

    keep_bin.clear();
    keep_bin.insert(keep_bin.end(), manifest.begin(), manifest.end());
    while (keep_bin.size() % 4) keep_bin.push_back(0);
    keep_bin.insert(keep_bin.end(), wbin.begin(), wbin.end());

    out_layer = ncnn::create_layer("AneGraph");
    if (!out_layer) return -1;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, (int)manifest.size());
    if (out_layer->load_param(pd) != 0) return -2;

    const unsigned char* mem = keep_bin.empty() ? 0 : &keep_bin[0];
    ncnn::DataReaderFromMemory dr(mem, keep_bin.size());
    ncnn::ModelBinFromDataReader mb(dr);
    if (out_layer->load_model(mb) != 0) return -3;

    ncnn::Option opt;
    opt.num_threads = 1;
    if (out_layer->create_pipeline(opt) != 0) return -4;
    return 0;
}

static float max_abs_diff(const std::vector<ncnn::Mat>& a, const std::vector<ncnn::Mat>& b)
{
    if (a.size() != b.size()) return 1e30f;
    float m = 0.f;
    for (size_t k = 0; k < a.size(); k++)
    {
        if (a[k].dims != b[k].dims || a[k].w != b[k].w || a[k].h != b[k].h || a[k].c != b[k].c) return 1e30f;
        for (int c = 0; c < (a[k].dims == 3 ? a[k].c : 1); c++)
        {
            const float* pa = (const float*)a[k].channel(c).data;
            const float* pb = (const float*)b[k].channel(c).data;
            int n = a[k].w * (a[k].dims >= 2 ? a[k].h : 1);
            for (int i = 0; i < n; i++)
            {
                float d = fabsf(pa[i] - pb[i]);
                if (d > m) m = d;
            }
        }
    }
    return m;
}

static int check_anegraph_case(const char* case_name,
                               const std::vector<ncnn::AneChildNode>& nodes,
                               const std::vector<int>& input_blobs,
                               const std::vector<int>& output_blobs,
                               const std::vector<std::vector<float> >& weights,
                               const std::vector<std::vector<float> >& biases,
                               const std::vector<ncnn::Mat>& inputs,
                               bool expect_ane_execution = true)
{
    int local_count = 0;
    for (size_t i = 0; i < input_blobs.size(); i++)
        if (input_blobs[i] + 1 > local_count) local_count = input_blobs[i] + 1;
    for (size_t i = 0; i < output_blobs.size(); i++)
        if (output_blobs[i] + 1 > local_count) local_count = output_blobs[i] + 1;
    for (size_t i = 0; i < nodes.size(); i++)
        for (size_t j = 0; j < nodes[i].tops.size(); j++)
            if (nodes[i].tops[j] + 1 > local_count) local_count = nodes[i].tops[j] + 1;

    std::vector<ncnn::Mat> ref = run_child_layers_naive(nodes, weights, biases, inputs, input_blobs, output_blobs, local_count);

    ncnn::Layer* layer = 0;
    std::vector<uint8_t> keep_bin;
    int rc = build_anegraph(layer, nodes, input_blobs, output_blobs, weights, biases, keep_bin);
    if (rc != 0)
    {
        fprintf(stderr, "[%s] build_anegraph failed rc=%d\n", case_name, rc);
        delete layer;
        return 1;
    }

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_storage = false;

    // 1. Forced CPU fallback must match naive child execution closely.
    set_env_var("NCNN_ANE_DISABLE", "1");
    std::vector<ncnn::Mat> cpu_out(output_blobs.size());
    int ret_cpu = layer->forward(inputs, cpu_out, opt);
    set_env_var("NCNN_ANE_DISABLE", 0);
    if (ret_cpu != 0 || CompareMat(ref, cpu_out, 0.001f) != 0)
    {
        fprintf(stderr, "[%s] CPU fallback mismatch vs naive reference ret=%d (max diff %g)\n",
                case_name, ret_cpu, max_abs_diff(ref, cpu_out));
        delete layer;
        return 1;
    }

    // 2. ANE execution (or cached-failure CPU fallback when expect_ane_execution=false).
    std::vector<ncnn::Mat> ane_out(output_blobs.size());
    int ret_ane = layer->forward(inputs, ane_out, opt);
    if (ret_ane != 0)
    {
        fprintf(stderr, "[%s] ANE forward failed %d\n", case_name, ret_ane);
        delete layer;
        return 1;
    }
    float diff = max_abs_diff(ref, ane_out);
    float fb_diff = max_abs_diff(cpu_out, ane_out);
    printf("[%s] max_diff_vs_cpu=%g ane_vs_fallback_diff=%g\n", case_name, diff, fb_diff);
    if (diff >= 1e29f)
    {
        for (size_t k = 0; k < ref.size(); k++)
            fprintf(stderr, "[%s] shape mismatch out %zu: ref dims=%d w=%d h=%d c=%d | ane dims=%d w=%d h=%d c=%d\n",
                    case_name, k, ref[k].dims, ref[k].w, ref[k].h, ref[k].c,
                    ane_out[k].dims, ane_out[k].w, ane_out[k].h, ane_out[k].c);
    }

    const float tol = expect_ane_execution ? 0.03f : 0.001f;
    const bool ok = (diff <= tol);

    ncnn::Option opt_destroy;
    layer->destroy_pipeline(opt_destroy);
    delete layer;
    return ok ? 0 : 1;
}

static void fill_weights(uint32_t seed, int n, std::vector<float>& w)
{
    w.resize(n);
    uint32_t s = seed * 747796405u + 2891336453u;
    for (int i = 0; i < n; i++)
    {
        s = s * 1664525u + 1013904223u;
        w[i] = ((float)(int)(s % 20001) / 10000.f - 1.f) * 0.5f;
    }
}

static ncnn::AneChildNode make_conv(int in_c, int out_c, int kw, int kh, int sw, int sh,
                                    int pl, int pr, int pt, int pb, int bias, int act,
                                    float act_p0, int bottom, int top, bool dw = false)
{
    ncnn::AneChildNode n;
    n.type = dw ? "ConvolutionDepthWise" : "Convolution";
    n.bottoms.push_back(bottom);
    n.tops.push_back(top);
    n.pd.set(0, out_c);
    n.pd.set(1, kw);
    n.pd.set(11, kh);
    n.pd.set(3, sw);
    n.pd.set(13, sh);
    n.pd.set(4, pl);
    n.pd.set(15, pr);
    n.pd.set(14, pt);
    n.pd.set(16, pb);
    n.pd.set(5, bias);
    int wsize = dw ? out_c * kw * kh : out_c * in_c * kw * kh;
    n.pd.set(6, wsize);
    if (dw) n.pd.set(7, out_c);
    n.pd.set(8, 0);
    n.pd.set(9, act);
    if (act == 2 || act == 3)
    {
        ncnn::Mat ap(act == 2 ? 1 : 2);
        ap[0] = act_p0;
        if (act == 3) ap[1] = 2.5f;
        n.pd.set(10, ap);
    }
    n.pd.set(19, 0);
    return n;
}

static int test_conv_subgraph()
{
    // Odd W/H and non-symmetric pads to stress cstep alignment and 64-byte IOSurface pitch.
    std::vector<ncnn::AneChildNode> nodes;
    nodes.push_back(make_conv(3, 8, 3, 5, 2, 1, 2, 1, 0, 1, 1, 1, 0.f, 0, 1)); // conv 3x5 -> leaky relu(0.2)

    ncnn::AneChildNode relu;
    relu.type = "ReLU";
    relu.bottoms.push_back(1);
    relu.tops.push_back(2);
    relu.pd.set(0, 0.15f);
    nodes.push_back(relu);

    nodes.push_back(make_conv(8, 8, 3, 3, 1, 2, 1, 0, 1, 0, 1, 0, 0.f, 2, 3, true)); // dwconv

    ncnn::AneChildNode pool;
    pool.type = "Pooling";
    pool.bottoms.push_back(3);
    pool.tops.push_back(4);
    pool.pd.set(0, 0);
    pool.pd.set(1, 2);
    pool.pd.set(11, 2);
    pool.pd.set(2, 1);
    pool.pd.set(12, 1);
    pool.pd.set(4, 0);
    pool.pd.set(7, 0);
    nodes.push_back(pool);

    // fanout from blob 4: avgpool -> binaryop scalar, plus pool output as 2nd external output
    ncnn::AneChildNode pool2;
    pool2.type = "Pooling";
    pool2.bottoms.push_back(4);
    pool2.tops.push_back(5);
    pool2.pd.set(0, 1);
    pool2.pd.set(1, 2);
    pool2.pd.set(11, 2);
    pool2.pd.set(2, 1);
    pool2.pd.set(12, 1);
    pool2.pd.set(4, 0);
    pool2.pd.set(7, 0);
    pool2.pd.set(6, 0);
    nodes.push_back(pool2);

    ncnn::AneChildNode bop;
    bop.type = "BinaryOp";
    bop.bottoms.push_back(5);
    bop.tops.push_back(6);
    bop.pd.set(0, 2);
    bop.pd.set(1, 1);
    bop.pd.set(2, 0.75f);
    nodes.push_back(bop);

    std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
    fill_weights(0, 8 * 3 * 5 * 3, weights[0]);
    biases[0].resize(8, 0.1f);
    fill_weights(1, 0, weights[1]);
    biases[1].clear();
    fill_weights(2, 8 * 3 * 3, weights[2]);
    biases[2].resize(8, -0.05f);
    fill_weights(3, 0, weights[3]);
    biases[3].clear();
    fill_weights(4, 0, weights[4]);
    biases[4].clear();
    fill_weights(5, 0, weights[5]);
    biases[5].clear();

    std::vector<int> input_blobs(1, 0);
    std::vector<int> output_blobs(2);
    output_blobs[0] = 6;
    output_blobs[1] = 4;

    std::vector<ncnn::Mat> inputs(1, RandomMat(13, 11, 3, -1.f, 1.f));
    if (check_anegraph_case("conv_dw_pool_binaryop_multiout", nodes, input_blobs, output_blobs, weights, biases, inputs) != 0)
        return 1;

    // Second shape on a fresh instance (and check session cache path via second forward below).
    std::vector<ncnn::Mat> inputs2(1, RandomMat(17, 9, 3, -1.f, 1.f));
    if (check_anegraph_case("conv_dw_pool_binaryop_multiout_reshaped", nodes, input_blobs, output_blobs, weights, biases, inputs2) != 0)
        return 1;
    return 0;
}

static int test_fc_activation_softmax()
{
    // Input 1D(175) -> InnerProduct(matmul) -> Sigmoid -> GELU -> InnerProduct -> TanH -> Softmax
    std::vector<ncnn::AneChildNode> nodes;
    const int K = 5 * 5 * 7;

    ncnn::AneChildNode flat;
    flat.type = "Flatten";
    flat.bottoms.push_back(0);
    flat.tops.push_back(1);
    nodes.push_back(flat);

    ncnn::AneChildNode ip1;
    ip1.type = "InnerProduct";
    ip1.bottoms.push_back(1);
    ip1.tops.push_back(2);
    ip1.pd.set(0, 16);
    ip1.pd.set(1, 1);
    ip1.pd.set(2, K * 16);
    ip1.pd.set(8, 0);
    ip1.pd.set(9, 1);
    nodes.push_back(ip1);

    ncnn::AneChildNode sig;
    sig.type = "Sigmoid";
    sig.bottoms.push_back(2);
    sig.tops.push_back(3);
    nodes.push_back(sig);

    ncnn::AneChildNode gelu;
    gelu.type = "GELU";
    gelu.bottoms.push_back(3);
    gelu.tops.push_back(4);
    gelu.pd.set(0, 0);
    nodes.push_back(gelu);

    ncnn::AneChildNode ip2;
    ip2.type = "InnerProduct";
    ip2.bottoms.push_back(4);
    ip2.tops.push_back(5);
    ip2.pd.set(0, 12);
    ip2.pd.set(1, 1);
    ip2.pd.set(2, 16 * 12);
    ip2.pd.set(8, 0);
    ip2.pd.set(9, 0);
    nodes.push_back(ip2);

    ncnn::AneChildNode tanh_n;
    tanh_n.type = "TanH";
    tanh_n.bottoms.push_back(5);
    tanh_n.tops.push_back(6);
    nodes.push_back(tanh_n);

    ncnn::AneChildNode sm;
    sm.type = "Softmax";
    sm.bottoms.push_back(6);
    sm.tops.push_back(7);
    sm.pd.set(0, 0);
    sm.pd.set(1, 0);
    nodes.push_back(sm);

    std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
    fill_weights(10, 0, weights[0]);
    biases[0].clear();
    fill_weights(11, K * 16, weights[1]);
    biases[1].resize(16, 0.05f);
    fill_weights(12, 0, weights[2]);
    biases[2].clear();
    fill_weights(13, 0, weights[3]);
    biases[3].clear();
    fill_weights(14, 16 * 12, weights[4]);
    biases[4].resize(12, -0.02f);
    fill_weights(15, 0, weights[5]);
    biases[5].clear();
    fill_weights(16, 0, weights[6]);
    biases[6].clear();

    std::vector<int> input_blobs(1, 0), output_blobs(1, 7);
    std::vector<ncnn::Mat> inputs(1, RandomMat(5, 7, 5, -1.f, 1.f)); // 3D (5,7,5) -> MIL [1,5,7,5] reshape -> 175
    return check_anegraph_case("flatten_ip_act_softmax", nodes, input_blobs, output_blobs, weights, biases, inputs);
}

static int test_unsupported_op_fallback_and_eltwise()
{
    std::vector<ncnn::AneChildNode> nodes;
    nodes.push_back(make_conv(4, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1, 4, 0.5f, 0, 1)); // conv + sigmoid activation

    ncnn::AneChildNode elt;
    elt.type = "Eltwise";
    elt.bottoms.push_back(1);
    elt.bottoms.push_back(0);
    elt.tops.push_back(2);
    elt.pd.set(0, 1); // SUM
    nodes.push_back(elt);

    std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
    fill_weights(20, 4 * 4 * 3 * 3, weights[0]);
    biases[0].resize(4, 0.2f);
    fill_weights(21, 0, weights[1]);
    biases[1].clear();

    std::vector<int> input_blobs(1, 0), output_blobs(1, 2);
    std::vector<ncnn::Mat> inputs(1, RandomMat(12, 10, 4, -1.f, 1.f));

    if (check_anegraph_case("conv_act4_eltwise_sum", nodes, input_blobs, output_blobs, weights, biases, inputs) != 0)
        return 1;

    // Eltwise with coeffs is unsupported in MIL v1 -> pure CPU fallback, negative shape cache must prevent recompiles.
    ncnn::Mat coeffs(2);
    coeffs[0] = 0.5f;
    coeffs[1] = 1.5f;
    nodes[1].pd.set(1, coeffs);
    if (check_anegraph_case("eltwise_coeffs_cpu_fallback", nodes, input_blobs, output_blobs, weights, biases, inputs, false) != 0)
        return 1;

    // pad_mode=0 asymmetric tail padding: MIL custom pad + ceil_mode=false.
    std::vector<ncnn::AneChildNode> pnodes(1);
    pnodes[0].type = "Pooling";
    pnodes[0].bottoms.push_back(0);
    pnodes[0].tops.push_back(1);
    pnodes[0].pd.set(0, 0);
    pnodes[0].pd.set(1, 3);
    pnodes[0].pd.set(11, 3);
    pnodes[0].pd.set(2, 2);
    pnodes[0].pd.set(12, 2);
    pnodes[0].pd.set(4, 0);
    pnodes[0].pd.set(7, 0);
    std::vector<std::vector<float> > pw(1), pb(1);
    fill_weights(30, 0, pw[0]);
    pb[0].clear();
    // Negative and positive values exercise max_pool padding (-inf semantics); W=14,K=3,S=2 tail-pads 1.
    std::vector<ncnn::Mat> pin(1, RandomMat(14, 13, 3, -2.f, 1.f));
    std::vector<int> pout(1, 1);
    if (check_anegraph_case("pool_max_tailpad", pnodes, input_blobs, pout, pw, pb, pin, true) != 0)
        return 1;

    // Avg pool pad_mode=0 with explicit asymmetric pad + tail pad, exclude padding from average.
    pnodes[0].pd.set(0, 1);
    pnodes[0].pd.set(1, 3);
    pnodes[0].pd.set(11, 3);
    pnodes[0].pd.set(2, 2);
    pnodes[0].pd.set(12, 2);
    pnodes[0].pd.set(3, 1);
    pnodes[0].pd.set(13, 1);
    pnodes[0].pd.set(6, 0);
    if (check_anegraph_case("pool_avg_tailpad_exclude", pnodes, input_blobs, pout, pw, pb, pin, true) != 0)
        return 1;
    pnodes[0].pd.set(6, 1);
    if (check_anegraph_case("pool_avg_tailpad_include", pnodes, input_blobs, pout, pw, pb, pin, true) != 0)
        return 1;
    return 0;
}

static int test_scale_bias_clip_concat()
{
    // Case 1: 3D C=4: Scale(with bias) || Bias -> Concat(axis=0 C) -> Clip(min,max)
    {
        std::vector<ncnn::AneChildNode> nodes;
        ncnn::AneChildNode sc;
        sc.type = "Scale";
        sc.bottoms.push_back(0);
        sc.tops.push_back(2);
        sc.pd.set(0, 4);
        sc.pd.set(1, 1);
        nodes.push_back(sc);

        ncnn::AneChildNode bi;
        bi.type = "Bias";
        bi.bottoms.push_back(1);
        bi.tops.push_back(3);
        bi.pd.set(0, 4);
        nodes.push_back(bi);

        ncnn::AneChildNode cc;
        cc.type = "Concat";
        cc.bottoms.push_back(2);
        cc.bottoms.push_back(3);
        cc.tops.push_back(4);
        cc.pd.set(0, 0);
        nodes.push_back(cc);

        ncnn::AneChildNode cl;
        cl.type = "Clip";
        cl.bottoms.push_back(4);
        cl.tops.push_back(5);
        cl.pd.set(0, -0.5f);
        cl.pd.set(1, 0.8f);
        nodes.push_back(cl);

        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        fill_weights(40, 4, weights[0]);
        biases[0].resize(4, 0.1f);
        fill_weights(41, 4, weights[1]);
        biases[1].clear();
        fill_weights(42, 0, weights[2]);
        biases[2].clear();
        fill_weights(43, 0, weights[3]);
        biases[3].clear();

        std::vector<int> in_blobs;
        in_blobs.push_back(0);
        in_blobs.push_back(1);
        std::vector<int> out_blobs(1, 5);
        std::vector<ncnn::Mat> inputs;
        inputs.push_back(RandomMat(13, 11, 4, -1.f, 1.f));
        inputs.push_back(RandomMat(13, 11, 4, -1.f, 1.f));
        if (check_anegraph_case("scale_bias_concat_c_clip", nodes, in_blobs, out_blobs, weights, biases, inputs) != 0)
            return 1;
    }

    // Case 2: 2D (W=9,H=7): Scale(per-row, no bias) -> Clip(min only) ; Bias(scalar) -> Concat(axis=1 W)
    {
        std::vector<ncnn::AneChildNode> nodes;
        ncnn::AneChildNode sc;
        sc.type = "Scale";
        sc.bottoms.push_back(0);
        sc.tops.push_back(2);
        sc.pd.set(0, 7);
        sc.pd.set(1, 0);
        nodes.push_back(sc);

        ncnn::AneChildNode cl;
        cl.type = "Clip";
        cl.bottoms.push_back(2);
        cl.tops.push_back(3);
        cl.pd.set(0, 0.0f);
        cl.pd.set(1, 3.4e38f);
        nodes.push_back(cl);

        ncnn::AneChildNode bi;
        bi.type = "Bias";
        bi.bottoms.push_back(1);
        bi.tops.push_back(4);
        bi.pd.set(0, 1);
        nodes.push_back(bi);

        ncnn::AneChildNode cc;
        cc.type = "Concat";
        cc.bottoms.push_back(3);
        cc.bottoms.push_back(4);
        cc.tops.push_back(5);
        cc.pd.set(0, 1);
        nodes.push_back(cc);

        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        fill_weights(50, 7, weights[0]);
        biases[0].clear();
        fill_weights(51, 0, weights[1]);
        biases[1].clear();
        fill_weights(52, 1, weights[2]);
        weights[2][0] = 0.25f;
        biases[2].clear();
        fill_weights(53, 0, weights[3]);
        biases[3].clear();

        std::vector<int> in_blobs;
        in_blobs.push_back(0);
        in_blobs.push_back(1);
        std::vector<int> out_blobs(1, 5);
        std::vector<ncnn::Mat> inputs;
        inputs.push_back(RandomMat(9, 7, -1.f, 1.f)); // dims=2 W=9 H=7
        inputs.push_back(RandomMat(5, 7, -1.f, 1.f)); // dims=2 W=5 H=7
        if (check_anegraph_case("scale_clip_bias_concat_w_2d", nodes, in_blobs, out_blobs, weights, biases, inputs) != 0)
            return 1;
    }

    // Case 3: 1D (W=12 and W=8): Scale(per-element) -> Clip(max only) ; Concat(axis=0)
    {
        std::vector<ncnn::AneChildNode> nodes;
        ncnn::AneChildNode sc;
        sc.type = "Scale";
        sc.bottoms.push_back(0);
        sc.tops.push_back(2);
        sc.pd.set(0, 12);
        sc.pd.set(1, 0);
        nodes.push_back(sc);

        ncnn::AneChildNode cl;
        cl.type = "Clip";
        cl.bottoms.push_back(2);
        cl.tops.push_back(3);
        cl.pd.set(0, -3.4e38f);
        cl.pd.set(1, 0.5f);
        nodes.push_back(cl);

        ncnn::AneChildNode cc;
        cc.type = "Concat";
        cc.bottoms.push_back(3);
        cc.bottoms.push_back(1);
        cc.tops.push_back(4);
        cc.pd.set(0, 0);
        nodes.push_back(cc);

        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        fill_weights(60, 12, weights[0]);
        biases[0].clear();
        fill_weights(61, 0, weights[1]);
        biases[1].clear();
        fill_weights(62, 0, weights[2]);
        biases[2].clear();

        std::vector<int> in_blobs;
        in_blobs.push_back(0);
        in_blobs.push_back(1);
        std::vector<int> out_blobs(1, 4);
        std::vector<ncnn::Mat> inputs;
        inputs.push_back(RandomMat(12, -1.f, 1.f)); // dims=1 W=12
        inputs.push_back(RandomMat(8, -1.f, 1.f));  // dims=1 W=8
        if (check_anegraph_case("scale_clip_concat_1d", nodes, in_blobs, out_blobs, weights, biases, inputs) != 0)
            return 1;
    }

    return 0;
}

static bool write_text_file(const std::string& path, const std::string& content)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t n = fwrite(content.data(), 1, content.size(), f);
    fclose(f);
    return n == content.size();
}

static bool write_bin_file(const std::string& path, const std::vector<uint8_t>& b)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t n = b.empty() ? 0 : fwrite(&b[0], 1, b.size(), f);
    fclose(f);
    return n == b.size();
}

static int run_net_extract(ncnn::Net& net, const char* input_name, const ncnn::Mat& in,
                           const char* output_name, ncnn::Mat& out)
{
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input(input_name, in) != 0) return -1;
    if (ex.extract(output_name, out) != 0) return -2;
    return 0;
}

static int test_end_to_end_ncnn2ane(int argc, char** argv)
{
    // Build a plain param/bin graph with two candidate islands separated by a Padding barrier.
    const int in_w = 16, in_h = 14, in_c = 3;
    // conv1(3->8,3x3,p=1) -> relu -> conv2(8->6,3x3,p=1) -> bop scalar -> pool(2,2)
    // pool out W=(15-2)/2+1=7, H=(14-2)/2+1=7, C=6 -> Padding(0) -> conv3(6->4,3x3,p=1) -> flat(196) -> ip(10)
    const int pool_w = (in_w - 2) / 2 + 1;
    const int pool_h = (in_h - 2) / 2 + 1;
    const int flat_k = pool_w * pool_h * 4;
    char param_buf[8192];
    snprintf(param_buf, sizeof(param_buf),
             "7767517\n"
             "10 11\n"
             "Input input 0 1 in0\n"
             "Convolution conv1 1 1 in0 c1 0=8 1=3 11=3 3=1 4=1 5=1 6=216 9=1\n"
             "ReLU relu1 1 1 c1 c2 0=0.0\n"
             "Convolution conv2 1 1 c2 c3 0=6 1=3 11=3 3=1 4=1 5=0 6=432\n"
             "BinaryOp badd 1 1 c3 c4 0=0 1=1 2=0.25\n"
             "Pooling pool1 1 1 c4 c5 0=1 1=2 2=2 3=0 4=0 7=0\n"
             "Padding pad_barrier 1 1 c5 barrier 0=0 1=0 2=0 3=0 4=0\n"
             "Convolution conv3 1 1 barrier c6 0=4 1=3 11=3 3=1 4=1 5=1 6=216 9=0\n"
             "Flatten flat1 1 1 c6 flat_out 0=0\n"
             "InnerProduct ip1 1 1 flat_out out 0=10 1=1 2=%d 8=0 9=0\n",
             10 * flat_k);

    std::vector<uint8_t> bin;
    std::vector<float> w1, b1(8, 0.1f), w2, w3, w_ip;
    fill_weights(101, 216, w1);
    fill_weights(102, 432, w2);
    fill_weights(103, 216, w3);
    fill_weights(104, 10 * flat_k, w_ip);
    append_u32(bin, 0);
    append_floats(bin, w1);
    append_floats(bin, b1);
    append_u32(bin, 0);
    append_floats(bin, w2); // conv2 no bias
    append_u32(bin, 0);
    append_floats(bin, w3);
    append_floats(bin, std::vector<float>(4, 0.03f));
    append_u32(bin, 0);
    append_floats(bin, w_ip);
    append_floats(bin, std::vector<float>(10, 0.01f));

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/ncnn_ane_e2e_%d", (int)getpid());
    mkdir(dir, 0755);
    const std::string p_in = std::string(dir) + "/model.param";
    const std::string b_in = std::string(dir) + "/model.bin";
    const std::string p_out = std::string(dir) + "/model_ane.param";
    const std::string b_out = std::string(dir) + "/model_ane.bin";

    if (!write_text_file(p_in, param_buf) || !write_bin_file(b_in, bin))
    {
        fprintf(stderr, "failed to write temp e2e model\n");
        return 1;
    }

    ncnn::Net ref_net;
    ref_net.opt.num_threads = 1;
    ref_net.opt.use_packing_layout = false;
    ref_net.opt.use_fp16_storage = false;
    if (ref_net.load_param(p_in.c_str()) != 0 || ref_net.load_model(b_in.c_str()) != 0)
    {
        fprintf(stderr, "ref_net load failed\n");
        return 1;
    }

    std::vector<ncnn::Mat> inputs(2, RandomMat(in_w, in_h, in_c, -1.f, 1.f));
    ncnn::Mat ref_out0, ref_out1;
    if (run_net_extract(ref_net, "in0", inputs[0], "out", ref_out0) != 0 || run_net_extract(ref_net, "in0", inputs[1], "out", ref_out1) != 0)
    {
        fprintf(stderr, "ref_net extract failed\n");
        return 1;
    }

    // Locate ncnn2ane binary.
    std::string tool = getenv("NCNN2ANE_PATH") ? getenv("NCNN2ANE_PATH") : "";
    if (tool.empty() && argc > 0 && argv[0])
    {
        std::string a0(argv[0]);
        size_t slash = a0.find_last_of('/');
        if (slash != std::string::npos) tool = a0.substr(0, slash) + "/ncnn2ane";
    }
    if (tool.empty()) tool = "ncnn2ane";

    std::string cmd = "\"" + tool + "\" \"" + p_in + "\" \"" + b_in + "\" \"" + p_out + "\" \"" + b_out + "\" 2 32";
    int sys_ret = system(cmd.c_str());
    if (sys_ret != 0)
    {
        fprintf(stderr, "ncnn2ane failed: %s (ret=%d)\n", cmd.c_str(), sys_ret);
        return 1;
    }

    // Load two instances of converted Net concurrently to exercise global session sharing.
    ncnn::Net ane_net1, ane_net2;
    ncnn::Net* nets[2] = {&ane_net1, &ane_net2};
    for (int i = 0; i < 2; i++)
    {
        nets[i]->opt.num_threads = 1;
        nets[i]->opt.use_packing_layout = false;
        nets[i]->opt.use_fp16_storage = false;
        if (nets[i]->load_param(p_out.c_str()) != 0 || nets[i]->load_model(b_out.c_str()) != 0)
        {
            fprintf(stderr, "converted Net %d load failed\n", i);
            return 1;
        }
    }

    set_env_var("NCNN_ANE_DISABLE", "1");
    ncnn::Mat cpu_out;
    int r_cpu = run_net_extract(ane_net1, "in0", inputs[0], "out", cpu_out);
    printf("[ncnn2ane e2e] forced CPU fallback max_diff=%g ret=%d\n", max_abs_diff(std::vector<ncnn::Mat>(1, cpu_out), std::vector<ncnn::Mat>(1, ref_out0)), r_cpu);
    set_env_var("NCNN_ANE_DISABLE", 0);
    if (r_cpu != 0 || max_abs_diff(std::vector<ncnn::Mat>(1, cpu_out), std::vector<ncnn::Mat>(1, ref_out0)) > 0.001f) return 1;

    set_env_var("NCNN_ANE_DISABLE", 0);
    for (int round = 0; round < 2; round++)
    {
        for (int i = 0; i < 2; i++)
        {
            ncnn::Mat out;
            if (run_net_extract(*nets[i], "in0", inputs[i], "out", out) != 0)
            {
                fprintf(stderr, "ane_net extract failed\n");
                return 1;
            }
            const ncnn::Mat& ref_out = (i == 0 ? ref_out0 : ref_out1);
            float d = max_abs_diff(std::vector<ncnn::Mat>(1, out), std::vector<ncnn::Mat>(1, ref_out));
            printf("[ncnn2ane e2e] round=%d net=%d out w=%d max_diff=%g\n", round, i, out.w, d);
            if (out.w != 10 || d > 0.05f)
            {
                fprintf(stderr, "ncnn2ane e2e mismatch max_diff=%g\n", d);
                return 1;
            }
        }
    }

    // Multi-stage conversion: force stage splitting (max_stage_nodes=2) so the
    // fused group exercises ane_evaluate_linked across chained sessions.
    const std::string p_stage = std::string(dir) + "/model_stage.param";
    const std::string b_stage = std::string(dir) + "/model_stage.bin";
    std::string cmd_stage = "\"" + tool + "\" \"" + p_in + "\" \"" + b_in + "\" \"" + p_stage + "\" \"" + b_stage + "\" 2 32 1024 2";
    if (system(cmd_stage.c_str()) != 0)
    {
        fprintf(stderr, "ncnn2ane staged failed: %s\n", cmd_stage.c_str());
        return 1;
    }
    ncnn::Net stage_net;
    stage_net.opt.num_threads = 1;
    stage_net.opt.use_packing_layout = false;
    stage_net.opt.use_fp16_storage = false;
    if (stage_net.load_param(p_stage.c_str()) != 0 || stage_net.load_model(b_stage.c_str()) != 0)
    {
        fprintf(stderr, "staged Net load failed\n");
        return 1;
    }
    for (int i = 0; i < 2; i++)
    {
        ncnn::Mat out;
        if (run_net_extract(stage_net, "in0", inputs[i], "out", out) != 0)
        {
            fprintf(stderr, "staged ane_net extract failed\n");
            return 1;
        }
        const ncnn::Mat& ref_out = (i == 0 ? ref_out0 : ref_out1);
        float d = max_abs_diff(std::vector<ncnn::Mat>(1, out), std::vector<ncnn::Mat>(1, ref_out));
        printf("[ncnn2ane staged linked] net=%d out w=%d max_diff=%g\n", i, out.w, d);
        if (out.w != 10 || d > 0.05f)
        {
            fprintf(stderr, "ncnn2ane staged e2e mismatch max_diff=%g\n", d);
            return 1;
        }
    }

    return 0;
}

static int test_end_to_end_extended_ops(int argc, char** argv)
{
    // 11x10x3 input:
    // conv1(3->4) -> Scale(with bias) -> Clip
    // conv2(3->4) -> Bias
    // Concat(axis=C) -> AvgPool(k3,s2,pad_mode=0,pad_l=1,pad_t=1,exclude) -> Flatten -> IP
    const int in_w = 11, in_h = 10, in_c = 3;
    const int pool_w = (in_w + 1 + 1 - 3) / 2 + 1;     // 6
    const int pool_h = (in_h + 1 + 1 - 3 + 1) / 2 + 1; // 6 (tail pad 1 on height)
    const int flat_k = pool_w * pool_h * 8;
    char param_buf[4096];
    snprintf(param_buf, sizeof(param_buf),
             "7767517\n"
             "11 12\n"
             "Input input 0 1 in0\n"
             "Split split0 1 2 in0 s1 s2\n"
             "Convolution conv1 1 1 s1 c1 0=4 1=3 11=3 3=1 4=1 5=1 6=108 9=0\n"
             "Scale scale1 1 1 c1 c2 0=4 1=1\n"
             "Clip clip1 1 1 c2 c3 0=-0.5 1=0.5\n"
             "Convolution conv2 1 1 s2 c4 0=4 1=3 11=3 3=1 4=1 5=1 6=108 9=0\n"
             "Bias bias1 1 1 c4 c5 0=4\n"
             "Concat concat1 2 1 c3 c5 c6 0=0\n"
             "Pooling pool1 1 1 c6 c7 0=1 1=3 11=3 2=2 12=2 3=1 13=1 5=0 6=0 4=0 7=0\n"
             "Flatten flat1 1 1 c7 flat 0=0\n"
             "InnerProduct ip1 1 1 flat out 0=5 1=1 2=%d 8=0 9=0\n",
             5 * flat_k);

    std::vector<uint8_t> bin;
    std::vector<float> w1, b1(4, 0.1f), w2, b2(4, -0.05f), sc, sb, bi, wip, bip(5, 0.02f);
    fill_weights(201, 108, w1);
    fill_weights(202, 108, w2);
    fill_weights(203, 4, sc);
    fill_weights(204, 4, sb);
    fill_weights(205, 4, bi);
    fill_weights(206, 5 * flat_k, wip);
    append_u32(bin, 0);
    append_floats(bin, w1);
    append_floats(bin, b1);
    append_floats(bin, sc);
    append_floats(bin, sb); // Scale raw fp32
    append_u32(bin, 0);
    append_floats(bin, w2);
    append_floats(bin, b2);
    append_floats(bin, bi); // Bias raw fp32
    append_u32(bin, 0);
    append_floats(bin, wip);
    append_floats(bin, bip);

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/ncnn_ane_ext_%d", (int)getpid());
    mkdir(dir, 0755);
    const std::string p_in = std::string(dir) + "/model.param";
    const std::string b_in = std::string(dir) + "/model.bin";
    const std::string p_out = std::string(dir) + "/model_ane.param";
    const std::string b_out = std::string(dir) + "/model_ane.bin";
    if (!write_text_file(p_in, param_buf) || !write_bin_file(b_in, bin))
    {
        fprintf(stderr, "failed to write temp extended model\n");
        return 1;
    }

    ncnn::Net ref_net;
    ref_net.opt.num_threads = 1;
    ref_net.opt.use_packing_layout = false;
    ref_net.opt.use_fp16_storage = false;
    if (ref_net.load_param(p_in.c_str()) != 0 || ref_net.load_model(b_in.c_str()) != 0)
    {
        fprintf(stderr, "ext ref_net load failed\n");
        return 1;
    }

    ncnn::Mat in = RandomMat(in_w, in_h, in_c, -1.f, 1.f);
    ncnn::Mat ref_out;
    if (run_net_extract(ref_net, "in0", in, "out", ref_out) != 0)
    {
        fprintf(stderr, "ext ref_net extract failed\n");
        return 1;
    }

    std::string tool = getenv("NCNN2ANE_PATH") ? getenv("NCNN2ANE_PATH") : "";
    if (tool.empty() && argc > 0 && argv[0])
    {
        std::string a0(argv[0]);
        size_t slash = a0.find_last_of('/');
        if (slash != std::string::npos) tool = a0.substr(0, slash) + "/ncnn2ane";
    }
    if (tool.empty()) tool = "ncnn2ane";

    std::string cmd = "\"" + tool + "\" \"" + p_in + "\" \"" + b_in + "\" \"" + p_out + "\" \"" + b_out + "\" 2 64";
    if (system(cmd.c_str()) != 0)
    {
        fprintf(stderr, "ncnn2ane ext failed: %s\n", cmd.c_str());
        return 1;
    }

    ncnn::Net ane_net;
    ane_net.opt.num_threads = 1;
    ane_net.opt.use_packing_layout = false;
    ane_net.opt.use_fp16_storage = false;
    if (ane_net.load_param(p_out.c_str()) != 0 || ane_net.load_model(b_out.c_str()) != 0)
    {
        fprintf(stderr, "ext converted Net load failed\n");
        return 1;
    }

    set_env_var("NCNN_ANE_DISABLE", "1");
    ncnn::Mat cpu_out;
    int r_cpu = run_net_extract(ane_net, "in0", in, "out", cpu_out);
    set_env_var("NCNN_ANE_DISABLE", 0);
    if (r_cpu != 0 || max_abs_diff(std::vector<ncnn::Mat>(1, cpu_out), std::vector<ncnn::Mat>(1, ref_out)) > 0.001f)
    {
        fprintf(stderr, "ext CPU fallback mismatch\n");
        return 1;
    }

    ncnn::Mat out;
    if (run_net_extract(ane_net, "in0", in, "out", out) != 0)
    {
        fprintf(stderr, "ext ane_net extract failed\n");
        return 1;
    }
    float d = max_abs_diff(std::vector<ncnn::Mat>(1, out), std::vector<ncnn::Mat>(1, ref_out));
    float dfb = max_abs_diff(std::vector<ncnn::Mat>(1, out), std::vector<ncnn::Mat>(1, cpu_out));
    printf("[ncnn2ane extended ops] out w=%d max_diff=%g ane_vs_fallback_diff=%g\n", out.w, d, dfb);
    if (out.w != 5 || d > 0.05f)
    {
        fprintf(stderr, "ext e2e mismatch max_diff=%g\n", d);
        return 1;
    }
    return 0;
}

static int test_end_to_end_remaining_ops(int argc, char** argv)
{
    // Exercises the newly lowered ops through the real ncnn2ane pipeline:
    // BatchNorm -> PReLU -> Swish -> HardSwish -> Padding -> Conv ->
    // ShuffleChannel -> Interp(nearest x2) -> PixelShuffle -> Slice(2 tops) ->
    // Concat -> InstanceNorm -> Reduction(MAX w) -> Reduction(MEAN h) ->
    // Reshape -> InnerProduct.
    const int in_w = 8, in_h = 6, in_c = 4;
    char param_buf[4096];
    snprintf(param_buf, sizeof(param_buf),
             "7767517\n"
             "17 18\n"
             "Input input 0 1 in0\n"
             "BatchNorm bn 1 1 in0 b1 0=4 1=0.001\n"
             "PReLU prelu 1 1 b1 b2 0=4\n"
             "Swish swish1 1 1 b2 b3\n"
             "HardSwish hs 1 1 b3 b4 0=0.16666667 1=0.5\n"
             "Padding pad 1 1 b4 b5 0=1 1=1 2=1 3=1 4=0 5=0\n"
             "Convolution conv1 1 1 b5 b6 0=8 1=3 11=3 3=1 4=1 5=1 6=288 9=0\n"
             "ShuffleChannel sc 1 1 b6 b7 0=4\n"
             "Interp interp 1 1 b7 b8 0=1 3=16 4=20\n"
             "PixelShuffle ps 1 1 b8 b9 0=2 1=0\n"
             "Slice slice 1 2 b9 s1 s2 0=1,1 1=0\n"
             "Concat concat 2 1 s1 s2 b10 0=0\n"
             "InstanceNorm inorm 1 1 b10 b11 0=2 1=0.001 2=1\n"
             "Reduction r1 1 1 b11 b12 0=4 1=0 2=1.0 3=2, 4=1 5=1\n"
             "Reduction r2 1 1 b12 b13 0=3 1=0 2=1.0 3=1, 4=1 5=1\n"
             "Reshape reshape 1 1 b13 b14 0=2\n"
             "InnerProduct ip 1 1 b14 out 0=4 1=1 2=8 8=0 9=0\n");

    std::vector<uint8_t> bin;
    std::vector<float> bn_slope(4), bn_mean(4), bn_var(4), bn_bias(4), pr(4);
    std::vector<float> w1, b1(8), gamma(2), beta(2), wip, bip(4);
    for (int i = 0; i < 4; i++)
    {
        bn_slope[i] = 0.9f + 0.1f * i;
        bn_mean[i] = -0.1f + 0.05f * i;
        bn_var[i] = 0.5f + 0.2f * i;
        bn_bias[i] = 0.02f - 0.01f * i;
        pr[i] = 0.1f + 0.07f * i;
    }
    gamma[0] = 1.2f;
    gamma[1] = 0.8f;
    beta[0] = 0.1f;
    beta[1] = -0.2f;
    fill_weights(301, 288, w1);
    fill_weights(302, 8, b1);
    fill_weights(303, 8, wip);
    fill_weights(304, 4, bip);
    append_floats(bin, bn_slope);
    append_floats(bin, bn_mean);
    append_floats(bin, bn_var);
    append_floats(bin, bn_bias);
    append_floats(bin, pr);
    append_u32(bin, 0);
    append_floats(bin, w1);
    append_floats(bin, b1);
    append_floats(bin, gamma);
    append_floats(bin, beta);
    append_u32(bin, 0);
    append_floats(bin, wip);
    append_floats(bin, bip);

    char dir[256];
    snprintf(dir, sizeof(dir), "/tmp/ncnn_ane_rem_%d", (int)getpid());
    mkdir(dir, 0755);
    const std::string p_in = std::string(dir) + "/model.param";
    const std::string b_in = std::string(dir) + "/model.bin";
    const std::string p_out = std::string(dir) + "/model_ane.param";
    const std::string b_out = std::string(dir) + "/model_ane.bin";
    if (!write_text_file(p_in, param_buf) || !write_bin_file(b_in, bin))
    {
        fprintf(stderr, "failed to write temp remaining-ops model\n");
        return 1;
    }

    ncnn::Net ref_net;
    ref_net.opt.num_threads = 1;
    ref_net.opt.use_packing_layout = false;
    ref_net.opt.use_fp16_storage = false;
    if (ref_net.load_param(p_in.c_str()) != 0 || ref_net.load_model(b_in.c_str()) != 0)
    {
        fprintf(stderr, "rem ref_net load failed\n");
        return 1;
    }

    ncnn::Mat in = RandomMat(in_w, in_h, in_c, -1.f, 1.f);
    ncnn::Mat ref_out;
    if (run_net_extract(ref_net, "in0", in, "out", ref_out) != 0)
    {
        fprintf(stderr, "rem ref_net extract failed\n");
        return 1;
    }

    std::string tool = getenv("NCNN2ANE_PATH") ? getenv("NCNN2ANE_PATH") : "";
    if (tool.empty() && argc > 0 && argv[0])
    {
        std::string a0(argv[0]);
        size_t slash = a0.find_last_of('/');
        if (slash != std::string::npos) tool = a0.substr(0, slash) + "/ncnn2ane";
    }
    if (tool.empty()) tool = "ncnn2ane";

    std::string cmd = "\"" + tool + "\" \"" + p_in + "\" \"" + b_in + "\" \"" + p_out + "\" \"" + b_out + "\" 2 64";
    if (system(cmd.c_str()) != 0)
    {
        fprintf(stderr, "ncnn2ane rem failed: %s\n", cmd.c_str());
        return 1;
    }

    // Verify the conversion actually offloaded into an AneGraph layer.
    std::string out_param;
    {
        FILE* f = fopen(p_out.c_str(), "rb");
        if (!f)
        {
            fprintf(stderr, "cannot read converted param\n");
            return 1;
        }
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';
        out_param = buf;
    }
    if (out_param.find("AneGraph") == std::string::npos)
    {
        fprintf(stderr, "rem conversion did not emit AneGraph: %s\n", out_param.c_str());
        return 1;
    }

    ncnn::Net ane_net;
    ane_net.opt.num_threads = 1;
    ane_net.opt.use_packing_layout = false;
    ane_net.opt.use_fp16_storage = false;
    if (ane_net.load_param(p_out.c_str()) != 0 || ane_net.load_model(b_out.c_str()) != 0)
    {
        fprintf(stderr, "rem converted Net load failed\n");
        return 1;
    }

    set_env_var("NCNN_ANE_DISABLE", "1");
    ncnn::Mat cpu_out;
    int r_cpu = run_net_extract(ane_net, "in0", in, "out", cpu_out);
    set_env_var("NCNN_ANE_DISABLE", 0);
    if (r_cpu != 0 || max_abs_diff(std::vector<ncnn::Mat>(1, cpu_out), std::vector<ncnn::Mat>(1, ref_out)) > 0.001f)
    {
        fprintf(stderr, "rem CPU fallback mismatch\n");
        return 1;
    }

    ncnn::Mat out;
    if (run_net_extract(ane_net, "in0", in, "out", out) != 0)
    {
        fprintf(stderr, "rem ane_net extract failed\n");
        return 1;
    }
    float d = max_abs_diff(std::vector<ncnn::Mat>(1, out), std::vector<ncnn::Mat>(1, ref_out));
    float dfb = max_abs_diff(std::vector<ncnn::Mat>(1, out), std::vector<ncnn::Mat>(1, cpu_out));
    printf("[ncnn2ane remaining ops] out w=%d max_diff=%g ane_vs_fallback_diff=%g\n", out.w, d, dfb);
    if (out.w != 4 || d > 0.05f)
    {
        fprintf(stderr, "rem e2e mismatch max_diff=%g\n", d);
        return 1;
    }
    return 0;
}

static ncnn::AneChildNode make_simple_node(const char* type, const std::vector<int>& bottoms, const std::vector<int>& tops)
{
    ncnn::AneChildNode n;
    n.type = type;
    n.bottoms = bottoms;
    n.tops = tops;
    return n;
}

static ncnn::AneChildNode make_simple_node1(const char* type, int bottom, int top)
{
    return make_simple_node(type, std::vector<int>(1, bottom), std::vector<int>(1, top));
}

static void set_int_array_param(ncnn::ParamDict& pd, int id, const std::vector<int>& vals)
{
    ncnn::Mat m((int)vals.size());
    int* p = m;
    for (size_t i = 0; i < vals.size(); i++) p[i] = vals[i];
    pd.set(id, m);
}

static std::vector<float> make_bn_weights(const std::vector<float>& slope, const std::vector<float>& mean,
        const std::vector<float>& var, const std::vector<float>& bias)
{
    std::vector<float> w;
    w.insert(w.end(), slope.begin(), slope.end());
    w.insert(w.end(), mean.begin(), mean.end());
    w.insert(w.end(), var.begin(), var.end());
    w.insert(w.end(), bias.begin(), bias.end());
    return w;
}

static int test_remaining_ops()
{
    int fails = 0;

    // Elementwise/norm/activation chain on 3D blob.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("BatchNorm", 0, 1));
        nodes.back().pd.set(0, 4);
        nodes.back().pd.set(1, 0.001f);
        nodes.push_back(make_simple_node1("PReLU", 1, 2));
        nodes.back().pd.set(0, 4);
        nodes.push_back(make_simple_node1("ELU", 2, 3));
        nodes.back().pd.set(0, 0.3f);
        nodes.push_back(make_simple_node1("SELU", 3, 4));
        nodes.back().pd.set(0, 1.67326324f);
        nodes.back().pd.set(1, 1.050700987f);
        nodes.push_back(make_simple_node1("Swish", 4, 5));
        nodes.push_back(make_simple_node1("HardSwish", 5, 6));
        nodes.back().pd.set(0, 0.2f);
        nodes.back().pd.set(1, 0.5f);
        nodes.push_back(make_simple_node1("HardSigmoid", 6, 7));
        nodes.back().pd.set(0, 0.2f);
        nodes.back().pd.set(1, 0.5f);
        nodes.push_back(make_simple_node1("Mish", 7, 8));
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        weights[0] = make_bn_weights(std::vector<float> {0.8f, -1.1f, 0.6f, 1.2f},
                                     std::vector<float> {0.1f, -0.2f, 0.3f, 0.f},
                                     std::vector<float> {0.5f, 0.8f, 0.3f, 1.1f},
                                     std::vector<float> {0.05f, -0.1f, 0.2f, 0.f});
        weights[1] = std::vector<float> {0.15f, 0.25f, 0.35f, 0.45f};
        std::vector<ncnn::Mat> inputs(1, RandomMat(6, 5, 4, -0.8f, 0.8f));
        fails += check_anegraph_case("elem3d", nodes, std::vector<int>(1, 0), std::vector<int>(1, 8), weights, biases, inputs);
    }

    // Elementwise/norm chain on 2D blob (per-row BatchNorm/PReLU).
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("BatchNorm", 0, 1));
        nodes.back().pd.set(0, 5);
        nodes.back().pd.set(1, 0.001f);
        nodes.push_back(make_simple_node1("PReLU", 1, 2));
        nodes.back().pd.set(0, 5);
        nodes.push_back(make_simple_node1("Swish", 2, 3));
        nodes.push_back(make_simple_node1("HardSigmoid", 3, 4));
        std::vector<float> slope(5), mean(5), var(5), bias(5), pr(5);
        for (int i = 0; i < 5; i++)
        {
            slope[i] = 0.5f + 0.1f * i;
            mean[i] = -0.1f + 0.05f * i;
            var[i] = 0.4f + 0.15f * i;
            bias[i] = -0.05f + 0.02f * i;
            pr[i] = 0.1f + 0.07f * i;
        }
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        weights[0] = make_bn_weights(slope, mean, var, bias);
        weights[1] = pr;
        std::vector<ncnn::Mat> inputs(1, RandomMat(7, 5, -0.8f, 0.8f));
        fails += check_anegraph_case("elem2d", nodes, std::vector<int>(1, 0), std::vector<int>(1, 4), weights, biases, inputs);
    }

    // Elementwise/norm chain on 1D blob (per-element BatchNorm/PReLU).
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("BatchNorm", 0, 1));
        nodes.back().pd.set(0, 9);
        nodes.back().pd.set(1, 0.001f);
        nodes.push_back(make_simple_node1("PReLU", 1, 2));
        nodes.back().pd.set(0, 9);
        nodes.push_back(make_simple_node1("ELU", 2, 3));
        nodes.back().pd.set(0, 0.2f);
        nodes.push_back(make_simple_node1("Mish", 3, 4));
        std::vector<float> slope(9), mean(9), var(9), bias(9), pr(9);
        for (int i = 0; i < 9; i++)
        {
            slope[i] = 0.4f + 0.08f * i;
            mean[i] = -0.15f + 0.03f * i;
            var[i] = 0.3f + 0.12f * i;
            bias[i] = 0.04f - 0.01f * i;
            pr[i] = 0.12f + 0.05f * i;
        }
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        weights[0] = make_bn_weights(slope, mean, var, bias);
        weights[1] = pr;
        std::vector<ncnn::Mat> inputs(1, RandomMat(9, -0.8f, 0.8f));
        fails += check_anegraph_case("elem1d", nodes, std::vector<int>(1, 0), std::vector<int>(1, 4), weights, biases, inputs);
    }

    // Reshape / Permute chain.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("Reshape", 0, 1));
        nodes.back().pd.set(0, 5);
        nodes.back().pd.set(1, 4);
        nodes.back().pd.set(2, 6);
        nodes.push_back(make_simple_node1("Permute", 1, 2));
        nodes.back().pd.set(0, 1);
        nodes.push_back(make_simple_node1("Permute", 2, 3));
        nodes.back().pd.set(0, 3);
        nodes.push_back(make_simple_node1("Reshape", 3, 4));
        nodes.back().pd.set(0, -1);
        nodes.push_back(make_simple_node1("Reshape", 4, 5));
        nodes.back().pd.set(0, 10);
        nodes.back().pd.set(1, 12);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(6, 5, 4, -1.f, 1.f));
        fails += check_anegraph_case("reshape_permute", nodes, std::vector<int>(1, 0), std::vector<int>(1, 5), weights, biases, inputs);
    }

    // Squeeze / ExpandDims chain.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("Squeeze", 0, 1));
        nodes.back().pd.set(0, 1);
        nodes.push_back(make_simple_node1("ExpandDims", 1, 2));
        set_int_array_param(nodes.back().pd, 3, std::vector<int> {2});
        nodes.push_back(make_simple_node1("Squeeze", 2, 3));
        set_int_array_param(nodes.back().pd, 3, std::vector<int> {2, 0});
        nodes.push_back(make_simple_node1("ExpandDims", 3, 4));
        set_int_array_param(nodes.back().pd, 3, std::vector<int> {0});
        nodes.push_back(make_simple_node1("Squeeze", 4, 5));
        nodes.back().pd.set(2, 1);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(1, 5, 4, -1.f, 1.f));
        fails += check_anegraph_case("squeeze_expand", nodes, std::vector<int>(1, 0), std::vector<int>(1, 5), weights, biases, inputs);
    }

    // Padding (constant/replicate/reflect) + Crop (classic + numpy-style).
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("Padding", 0, 1));
        nodes.back().pd.set(0, 1);
        nodes.back().pd.set(1, 2);
        nodes.back().pd.set(2, 1);
        nodes.back().pd.set(3, 2);
        nodes.back().pd.set(4, 0);
        nodes.back().pd.set(5, 0.25f);
        nodes.push_back(make_simple_node1("Crop", 1, 2));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(1, 1);
        nodes.back().pd.set(2, 1);
        nodes.back().pd.set(3, -233);
        nodes.back().pd.set(4, 5);
        nodes.back().pd.set(5, 1);
        nodes.back().pd.set(6, 1);
        nodes.back().pd.set(7, 1);
        nodes.push_back(make_simple_node1("Padding", 2, 3));
        nodes.back().pd.set(2, 1);
        nodes.back().pd.set(3, 1);
        nodes.back().pd.set(4, 1);
        nodes.back().pd.set(7, 1);
        nodes.back().pd.set(8, 1);
        nodes.push_back(make_simple_node1("Padding", 3, 4));
        nodes.back().pd.set(0, 1);
        nodes.back().pd.set(1, 1);
        nodes.back().pd.set(2, 1);
        nodes.back().pd.set(3, 1);
        nodes.back().pd.set(4, 2);
        nodes.push_back(make_simple_node1("Crop", 4, 5));
        set_int_array_param(nodes.back().pd, 9, std::vector<int> {0, 1, 2});
        set_int_array_param(nodes.back().pd, 10, std::vector<int> {2, 5, -1});
        set_int_array_param(nodes.back().pd, 11, std::vector<int> {0, 1, 2});
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(8, 6, 3, -1.f, 1.f));
        fails += check_anegraph_case("padding_crop", nodes, std::vector<int>(1, 0), std::vector<int>(1, 5), weights, biases, inputs);
    }

    // Slice (channel, multi-top) + Concat.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node("Slice", std::vector<int> {0}, std::vector<int> {1, 2, 3}));
        nodes.back().pd.set(1, 0);
        set_int_array_param(nodes.back().pd, 0, std::vector<int> {1, 2, 1});
        nodes.push_back(make_simple_node("Concat", std::vector<int> {3, 1}, std::vector<int> {4}));
        nodes.back().pd.set(0, 0);
        nodes.push_back(make_simple_node("Concat", std::vector<int> {4, 2}, std::vector<int> {5}));
        nodes.back().pd.set(0, 0);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(8, 6, 4, -1.f, 1.f));
        fails += check_anegraph_case("slice_concat_c", nodes, std::vector<int>(1, 0), std::vector<int>(1, 5), weights, biases, inputs);
    }

    // Slice with indices on 2D width + Concat.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node("Slice", std::vector<int> {0}, std::vector<int> {1, 2, 3}));
        nodes.back().pd.set(1, 1);
        set_int_array_param(nodes.back().pd, 2, std::vector<int> {2, 5});
        nodes.push_back(make_simple_node("Concat", std::vector<int> {3, 1, 2}, std::vector<int> {4}));
        nodes.back().pd.set(0, 1);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(8, 4, -1.f, 1.f));
        fails += check_anegraph_case("slice_concat_w", nodes, std::vector<int>(1, 0), std::vector<int>(1, 4), weights, biases, inputs);
    }

    // Interp bilinear/nearest 3D.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("Interp", 0, 1));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(3, 8);
        nodes.back().pd.set(4, 10);
        nodes.push_back(make_simple_node1("Interp", 1, 2));
        nodes.back().pd.set(0, 1);
        nodes.back().pd.set(3, 16);
        nodes.back().pd.set(4, 20);
        nodes.push_back(make_simple_node1("Interp", 2, 3));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(3, 6);
        nodes.back().pd.set(4, 7);
        nodes.back().pd.set(6, 1);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(5, 4, 2, -1.f, 1.f));
        fails += check_anegraph_case("interp3d", nodes, std::vector<int>(1, 0), std::vector<int>(1, 3), weights, biases, inputs);
    }

    // Interp on 2D blob resizes width only.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("Interp", 0, 1));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(3, 3);
        nodes.back().pd.set(4, 12);
        nodes.push_back(make_simple_node1("Interp", 1, 2));
        nodes.back().pd.set(0, 1);
        nodes.back().pd.set(3, 3);
        nodes.back().pd.set(4, 24);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(6, 3, -1.f, 1.f));
        fails += check_anegraph_case("interp2d", nodes, std::vector<int>(1, 0), std::vector<int>(1, 2), weights, biases, inputs);
    }

    // PixelShuffle both modes.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("PixelShuffle", 0, 1));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(1, 0);
        nodes.push_back(make_simple_node1("PixelShuffle", 1, 2));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(1, 1);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(4, 3, 16, -1.f, 1.f));
        fails += check_anegraph_case("pixelshuffle", nodes, std::vector<int>(1, 0), std::vector<int>(1, 2), weights, biases, inputs);
    }

    // ShuffleChannel normal + reverse.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("ShuffleChannel", 0, 1));
        nodes.back().pd.set(0, 3);
        nodes.push_back(make_simple_node1("ShuffleChannel", 1, 2));
        nodes.back().pd.set(0, 2);
        nodes.back().pd.set(1, 1);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(5, 4, 6, -1.f, 1.f));
        fails += check_anegraph_case("shufflechannel", nodes, std::vector<int>(1, 0), std::vector<int>(1, 2), weights, biases, inputs);
    }

    // MatMul 2D chain (transB 0 then 1).
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node("MatMul", std::vector<int> {0, 1}, std::vector<int> {3}));
        nodes.back().pd.set(0, 0);
        nodes.push_back(make_simple_node("MatMul", std::vector<int> {3, 2}, std::vector<int> {4}));
        nodes.back().pd.set(0, 1);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs;
        inputs.push_back(RandomMat(5, 4, -1.f, 1.f));
        inputs.push_back(RandomMat(3, 5, -1.f, 1.f));
        inputs.push_back(RandomMat(3, 2, -1.f, 1.f));
        fails += check_anegraph_case("matmul2d", nodes, std::vector<int> {0, 1, 2}, std::vector<int>(1, 4), weights, biases, inputs);
    }

    // MatMul 1D dot then 1D x 2D.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node("MatMul", std::vector<int> {0, 1}, std::vector<int> {3}));
        nodes.back().pd.set(0, 0);
        nodes.push_back(make_simple_node("MatMul", std::vector<int> {3, 2}, std::vector<int> {4}));
        nodes.back().pd.set(0, 0);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs;
        inputs.push_back(RandomMat(6, -1.f, 1.f));
        inputs.push_back(RandomMat(6, -1.f, 1.f));
        inputs.push_back(RandomMat(4, 1, -1.f, 1.f));
        fails += check_anegraph_case("matmul1d", nodes, std::vector<int> {0, 1, 2}, std::vector<int>(1, 4), weights, biases, inputs);
    }

    // InstanceNorm affine + non-affine.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("InstanceNorm", 0, 1));
        nodes.back().pd.set(0, 3);
        nodes.back().pd.set(1, 0.001f);
        nodes.back().pd.set(2, 1);
        nodes.push_back(make_simple_node1("InstanceNorm", 1, 2));
        nodes.back().pd.set(0, 3);
        nodes.back().pd.set(1, 0.001f);
        nodes.back().pd.set(2, 0);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        weights[0] = std::vector<float> {1.2f, 0.8f, 1.5f};
        biases[0] = std::vector<float> {0.1f, -0.2f, 0.3f};
        std::vector<ncnn::Mat> inputs(1, RandomMat(5, 4, 3, -1.f, 1.f));
        fails += check_anegraph_case("instancenorm", nodes, std::vector<int>(1, 0), std::vector<int>(1, 2), weights, biases, inputs);
    }

    // Reduction chain: max/sum/mean keepdims, L2/ASUM/LogSumExp.
    {
        std::vector<ncnn::AneChildNode> nodes;
        nodes.push_back(make_simple_node1("Reduction", 0, 1));
        nodes.back().pd.set(0, 4);
        nodes.back().pd.set(1, 0);
        nodes.back().pd.set(2, 1.f);
        set_int_array_param(nodes.back().pd, 3, std::vector<int> {2});
        nodes.back().pd.set(4, 1);
        nodes.back().pd.set(5, 1);
        nodes.push_back(make_simple_node1("Reduction", 1, 2));
        nodes.back().pd.set(0, 0);
        nodes.back().pd.set(1, 0);
        nodes.back().pd.set(2, 2.f);
        set_int_array_param(nodes.back().pd, 3, std::vector<int> {1});
        nodes.back().pd.set(4, 1);
        nodes.back().pd.set(5, 1);
        nodes.push_back(make_simple_node1("Reduction", 2, 3));
        nodes.back().pd.set(0, 3);
        nodes.back().pd.set(1, 0);
        nodes.back().pd.set(2, 1.f);
        set_int_array_param(nodes.back().pd, 3, std::vector<int> {0});
        nodes.back().pd.set(4, 1);
        nodes.back().pd.set(5, 1);
        nodes.push_back(make_simple_node1("Reduction", 3, 4));
        nodes.back().pd.set(0, 8);
        nodes.back().pd.set(1, 1);
        nodes.back().pd.set(2, 1.f);
        nodes.push_back(make_simple_node1("Reduction", 4, 5));
        nodes.back().pd.set(0, 1);
        nodes.back().pd.set(1, 1);
        nodes.back().pd.set(2, 1.f);
        nodes.push_back(make_simple_node1("Reduction", 5, 6));
        nodes.back().pd.set(0, 10);
        nodes.back().pd.set(1, 1);
        nodes.back().pd.set(2, 1.f);
        std::vector<std::vector<float> > weights(nodes.size()), biases(nodes.size());
        std::vector<ncnn::Mat> inputs(1, RandomMat(4, 3, 2, -1.f, 1.f));
        fails += check_anegraph_case("reduction_ops", nodes, std::vector<int>(1, 0), std::vector<int>(1, 6), weights, biases, inputs);
    }

    return fails;
}

int main(int argc, char** argv)
{
    SRAND(20261225);

    int fails = 0;
    fails += test_conv_subgraph();
    fails += test_fc_activation_softmax();
    fails += test_unsupported_op_fallback_and_eltwise();
    fails += test_scale_bias_clip_concat();
    fails += test_remaining_ops();
    fails += test_end_to_end_ncnn2ane(argc, argv);
    fails += test_end_to_end_extended_ops(argc, argv);
    fails += test_end_to_end_remaining_ops(argc, argv);

    if (fails == 0)
        printf("test_ane: ALL PASSED\n");
    else
        printf("test_ane: %d case(s) FAILED\n", fails);

    return fails == 0 ? 0 : 1;
}
