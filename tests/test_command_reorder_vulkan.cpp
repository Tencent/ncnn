// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "allocator.h"
#include "command.h"
#include "gpu.h"
#include "layer.h"
#include "mat.h"
#include "net.h"
#include "pipeline.h"
#include "testutil.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#if !NCNN_VULKAN || !NCNN_STRING || !NCNN_STDIO || NCNN_SIMPLESTL
int main()
{
    return 0;
}
#else

// -----------------------------------------------------------------------------
// utility
// -----------------------------------------------------------------------------

static float det_value(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return ((float)(x & 0xFFFFu) / 32767.5f - 1.f) * 0.5f;
}

static ncnn::Mat make_input_2d(int w, int h, uint32_t seed)
{
    ncnn::Mat m(w, h);
    for (int y = 0; y < h; y++)
    {
        float* ptr = m.row(y);
        for (int x = 0; x < w; x++)
            ptr[x] = det_value(seed + (uint32_t)(y * 131 + x * 17));
    }
    return m;
}

static ncnn::Mat make_input_3d(int w, int h, int c, uint32_t seed)
{
    ncnn::Mat m(w, h, c);
    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h; i++)
            ptr[i] = det_value(seed + (uint32_t)(q * 1009 + i * 31));
    }
    return m;
}

static ncnn::Mat mat_to_fp32_pack1(const ncnn::Mat& m)
{
    ncnn::Mat out = m;
    ncnn::Option opt;
    opt.num_threads = 1;

    if (out.elempack != 1)
    {
        ncnn::Mat tmp;
        ncnn::convert_packing(out, tmp, 1, opt);
        out = tmp;
    }
    if (out.elemsize == 2u)
    {
        ncnn::Mat tmp;
        ncnn::cast_float16_to_float32(out, tmp, opt);
        out = tmp;
    }
    return out;
}

static double mat_max_abs_err(const ncnn::Mat& a, const ncnn::Mat& b, bool& shape_ok)
{
    shape_ok = false;
    if (a.empty() || b.empty())
        return 0.0;
    if (a.dims == 0 || b.dims == 0)
        return 0.0;

    ncnn::Mat a1 = mat_to_fp32_pack1(a);
    ncnn::Mat b1 = mat_to_fp32_pack1(b);
    if (a1.empty() || b1.empty())
        return 0.0;
    if (a1.dims != b1.dims || a1.w != b1.w || a1.h != b1.h || a1.d != b1.d || a1.c != b1.c || a1.n != b1.n)
        return 1.0e30;

    shape_ok = true;
    double max_err = 0.0;
    for (int n = 0; n < a1.n; n++)
    {
        const ncnn::Mat ba = a1.batch(n);
        const ncnn::Mat bb = b1.batch(n);
        for (int q = 0; q < a1.c; q++)
        {
            const ncnn::Mat ma = ba.channel(q);
            const ncnn::Mat mb = bb.channel(q);
            for (int z = 0; z < a1.d; z++)
            {
                const ncnn::Mat da = ma.depth(z);
                const ncnn::Mat db = mb.depth(z);
                for (int y = 0; y < a1.h; y++)
                {
                    const float* pa = da.row(y);
                    const float* pb = db.row(y);
                    for (int x = 0; x < a1.w; x++)
                    {
                        const float va = pa[x];
                        const float vb = pb[x];
                        if (!(va == va) || !(vb == vb) || va > 3.4e38f || va < -3.4e38f || vb > 3.4e38f || vb < -3.4e38f)
                            return 1.0e30;
                        const double d = fabs((double)va - (double)vb);
                        if (d > max_err)
                            max_err = d;
                    }
                }
            }
        }
    }
    return max_err;
}

static bool mat_is_finite(const ncnn::Mat& m, double* out_checksum = 0)
{
    double checksum = 0.0;
    bool finite = true;
    for (int n = 0; n < m.n; n++)
    {
        const ncnn::Mat mb = m.batch(n);
        for (int q = 0; q < m.c; q++)
        {
            const ncnn::Mat mc = mb.channel(q);
            for (int z = 0; z < m.d; z++)
            {
                const ncnn::Mat mz = mc.depth(z);
                for (int y = 0; y < m.h; y++)
                {
                    const float* ptr = mz.row(y);
                    for (int x = 0; x < m.w; x++)
                    {
                        const float v = ptr[x];
                        if (!(v == v) || v > 3.4e38f || v < -3.4e38f)
                            finite = false;
                        checksum += (double)v;
                    }
                }
            }
        }
    }
    if (out_checksum)
        *out_checksum = checksum;
    return finite;
}

static ncnn::Option make_base_opt(ncnn::VulkanDevice* vkdev, bool lightmode)
{
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.lightmode = lightmode;
    opt.use_vulkan_compute = true;
    opt.use_vulkan_command_reorder = false;
    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!vkdev->info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
    if (!vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;
    return opt;
}

struct TestAllocators
{
    ncnn::VulkanDevice* vkdev;
    ncnn::VkAllocator* blob;
    ncnn::VkAllocator* staging;

    explicit TestAllocators(ncnn::VulkanDevice* _vkdev)
        : vkdev(_vkdev), blob(_vkdev->acquire_blob_allocator()), staging(_vkdev->acquire_staging_allocator())
    {
    }

    ~TestAllocators()
    {
        vkdev->reclaim_staging_allocator(staging);
        vkdev->reclaim_blob_allocator(blob);
    }

    void apply(ncnn::Option& opt) const
    {
        opt.blob_vkallocator = blob;
        opt.workspace_vkallocator = blob;
        opt.staging_vkallocator = staging;
    }

private:
    TestAllocators(const TestAllocators&);
    TestAllocators& operator=(const TestAllocators&);
};

static bool test_env_flag_enabled(const char* name)
{
    const char* value = getenv(name);
    if (!value || value[0] == '\0')
        return false;
    return !(value[0] == '0' && value[1] == '\0');
}

static bool test_reorder_disabled_by_env()
{
    return test_env_flag_enabled("NCNN_VULKAN_DISABLE_COMMAND_REORDER");
}

static bool test_reorder_passthrough_by_env()
{
    return test_env_flag_enabled("NCNN_VULKAN_REORDER_PASSTHROUGH");
}

static bool test_reorder_default_enabled_by_env()
{
    return test_env_flag_enabled("NCNN_VULKAN_ENABLE_COMMAND_REORDER");
}

static const char* active_reorder_mode_name(bool requested_reorder)
{
    if (!requested_reorder)
        return "legacy";
    if (test_reorder_disabled_by_env())
        return "legacy_disabled_by_env";
    if (test_reorder_passthrough_by_env())
        return "passthrough";
    return "full";
}

// -----------------------------------------------------------------------------
// in-memory model and graph builders
// -----------------------------------------------------------------------------

class ModelBuilder
{
public:
    std::vector<unsigned char> bytes;
    uint32_t seed;

    ModelBuilder() : bytes(), seed(0x12345678u)
    {
    }

    void add_weight_type0(int count, float scale)
    {
        const size_t off = bytes.size();
        bytes.resize(off + 4 + (size_t)count * 4);
        unsigned char* p = bytes.data() + off;
        const uint32_t tag = 0;
        memcpy(p, &tag, 4);
        p += 4;
        for (int i = 0; i < count; i++)
        {
            seed = seed * 1664525u + 1013904223u;
            const float v = ((float)((seed >> 8) & 0xFFFFu) / 32767.5f - 1.f) * scale;
            memcpy(p, &v, 4);
            p += 4;
        }
    }

    void add_weight_type1(int count, float scale)
    {
        const size_t off = bytes.size();
        bytes.resize(off + (size_t)count * 4);
        unsigned char* p = bytes.data() + off;
        for (int i = 0; i < count; i++)
        {
            seed = seed * 1664525u + 1013904223u;
            const float v = ((float)((seed >> 8) & 0xFFFFu) / 32767.5f - 1.f) * scale;
            memcpy(p, &v, 4);
            p += 4;
        }
    }
};

struct GShape
{
    int dims;
    int w;
    int h;
    int c;

    GShape() : dims(0), w(0), h(0), c(0)
    {
    }
    GShape(int d, int w_, int h_ = 1, int c_ = 1) : dims(d), w(w_), h(h_), c(c_)
    {
    }
};

class NetGraph
{
public:
    std::vector<std::string> lines;
    std::vector<std::string> top_names;
    std::map<std::string, GShape> shapes;
    ModelBuilder model;
    bool ok;

    NetGraph() : lines(), top_names(), shapes(), model(), ok(true)
    {
    }

    void add_layer(const std::string& type, const std::string& name,
                   const std::vector<std::string>& bottoms,
                   const std::vector<std::string>& tops,
                   const std::string& params,
                   const std::vector<GShape>& top_shapes)
    {
        for (size_t i = 0; i < bottoms.size(); i++)
        {
            if (shapes.find(bottoms[i]) == shapes.end())
            {
                fprintf(stderr, "NetGraph: layer %s uses undefined bottom blob %s\n", name.c_str(), bottoms[i].c_str());
                ok = false;
            }
        }
        if (tops.size() != top_shapes.size())
        {
            fprintf(stderr, "NetGraph: layer %s top/shape count mismatch\n", name.c_str());
            ok = false;
            return;
        }

        std::string line = type + " " + name + " " + std::to_string((int)bottoms.size()) + " " + std::to_string((int)tops.size());
        for (size_t i = 0; i < bottoms.size(); i++)
            line += " " + bottoms[i];
        for (size_t i = 0; i < tops.size(); i++)
            line += " " + tops[i];
        if (!params.empty())
            line += " " + params;

        if (!top_shapes.empty())
        {
            line += " -23330=" + std::to_string((int)top_shapes.size() * 4);
            for (size_t i = 0; i < top_shapes.size(); i++)
            {
                const GShape& sh = top_shapes[i];
                const int h = sh.dims >= 2 ? sh.h : 1;
                const int c = sh.dims >= 3 ? sh.c : 1;
                line += "," + std::to_string(sh.dims) + "," + std::to_string(sh.w) + "," + std::to_string(h) + "," + std::to_string(c);
            }
        }

        lines.push_back(line);
        for (size_t i = 0; i < tops.size(); i++)
        {
            if (shapes.find(tops[i]) != shapes.end())
            {
                fprintf(stderr, "NetGraph: duplicate top blob %s\n", tops[i].c_str());
                ok = false;
            }
            shapes[tops[i]] = top_shapes[i];
            top_names.push_back(tops[i]);
        }
    }

    void add_input(const std::string& name, const GShape& shape)
    {
        add_layer("Input", name, std::vector<std::string>(), std::vector<std::string>(1, name), "", std::vector<GShape>(1, shape));
    }

    void add_split(const std::string& name, const std::string& bottom, const std::vector<std::string>& tops, const GShape& shape)
    {
        std::vector<GShape> top_shapes(tops.size(), shape);
        add_layer("Split", name, std::vector<std::string>(1, bottom), tops, "", top_shapes);
    }

    void add_conv(const std::string& name, const std::string& bottom, const std::string& top,
                  const GShape& in_shape, int num_output, int kernel, int pad)
    {
        const int out_w = in_shape.w + 2 * pad - kernel + 1;
        const int out_h = in_shape.h + 2 * pad - kernel + 1;
        const GShape out_shape(3, out_w, out_h, num_output);
        const int weight_data_size = num_output * in_shape.c * kernel * kernel;

        char params[256];
        snprintf(params, sizeof(params), "0=%d 1=%d 11=%d 4=%d 15=%d 14=%d 16=%d 5=1 6=%d",
                 num_output, kernel, kernel, pad, pad, pad, pad, weight_data_size);

        add_layer("Convolution", name, std::vector<std::string>(1, bottom), std::vector<std::string>(1, top), params, std::vector<GShape>(1, out_shape));

        const float scale = 0.6f / sqrtf((float)(in_shape.c * kernel * kernel));
        model.add_weight_type0(weight_data_size, scale);
        model.add_weight_type1(num_output, 0.05f);
    }

    void add_relu(const std::string& name, const std::string& bottom, const std::string& top, const GShape& shape)
    {
        add_layer("ReLU", name, std::vector<std::string>(1, bottom), std::vector<std::string>(1, top), "0=0", std::vector<GShape>(1, shape));
    }

    void add_swish(const std::string& name, const std::string& bottom, const std::string& top, const GShape& shape)
    {
        add_layer("Swish", name, std::vector<std::string>(1, bottom), std::vector<std::string>(1, top), "", std::vector<GShape>(1, shape));
    }

    void add_eltwise(const std::string& name, const std::vector<std::string>& bottoms, const std::string& top, const GShape& shape, int op_type)
    {
        char params[64];
        snprintf(params, sizeof(params), "0=%d", op_type);
        add_layer("Eltwise", name, bottoms, std::vector<std::string>(1, top), params, std::vector<GShape>(1, shape));
    }

    void add_concat(const std::string& name, const std::vector<std::string>& bottoms, const std::string& top, const GShape& out_shape)
    {
        add_layer("Concat", name, bottoms, std::vector<std::string>(1, top), "0=0", std::vector<GShape>(1, out_shape));
    }

    void add_innerproduct(const std::string& name, const std::string& bottom, const std::string& top,
                          const GShape& in_shape, int num_output)
    {
        const int num_input = in_shape.w;
        const int weight_data_size = num_output * num_input;
        GShape out_shape(2, num_output, in_shape.h);

        char params[128];
        snprintf(params, sizeof(params), "0=%d 1=1 2=%d", num_output, weight_data_size);
        add_layer("InnerProduct", name, std::vector<std::string>(1, bottom), std::vector<std::string>(1, top), params, std::vector<GShape>(1, out_shape));

        const float scale = 0.6f / sqrtf((float)num_input);
        model.add_weight_type0(weight_data_size, scale);
        model.add_weight_type1(num_output, 0.05f);
    }

    void add_slice(const std::string& name, const std::string& bottom, const std::vector<std::string>& tops,
                   const GShape& in_shape, const std::vector<int>& slices)
    {
        std::string params = "-23300=" + std::to_string((int)slices.size());
        for (size_t i = 0; i < slices.size(); i++)
            params += "," + std::to_string(slices[i]);
        params += " 1=0";

        std::vector<GShape> top_shapes;
        for (size_t i = 0; i < slices.size(); i++)
            top_shapes.push_back(GShape(3, in_shape.w, in_shape.h, slices[i]));
        add_layer("Slice", name, std::vector<std::string>(1, bottom), tops, params, top_shapes);
    }

    void add_mha_kv_cache(const std::string& name, const std::vector<std::string>& bottoms, const std::vector<std::string>& tops,
                          int embed_dim, int num_heads, int qdim, const std::vector<GShape>& top_shapes)
    {
        const int weight_data_size = embed_dim * qdim;
        char params[160];
        snprintf(params, sizeof(params), "0=%d 1=%d 2=%d 3=%d 4=%d 7=1", embed_dim, num_heads, weight_data_size, embed_dim, embed_dim);
        add_layer("MultiHeadAttention", name, bottoms, tops, params, top_shapes);

        const float wscale = 0.6f / sqrtf((float)embed_dim);
        // q_weight, q_bias, k_weight, k_bias, v_weight, v_bias, out_weight, out_bias
        model.add_weight_type0(embed_dim * qdim, wscale);
        model.add_weight_type1(embed_dim, 0.05f);
        model.add_weight_type0(embed_dim * embed_dim, wscale);
        model.add_weight_type1(embed_dim, 0.05f);
        model.add_weight_type0(embed_dim * embed_dim, wscale);
        model.add_weight_type1(embed_dim, 0.05f);
        model.add_weight_type0(qdim * embed_dim, wscale);
        model.add_weight_type1(qdim, 0.05f);
    }

    std::string finalize() const
    {
        std::string param = "7767517\n" + std::to_string((int)lines.size()) + " " + std::to_string((int)top_names.size()) + "\n";
        for (size_t i = 0; i < lines.size(); i++)
            param += lines[i] + "\n";
        return param;
    }
};

static const unsigned char g_dummy_model[8] = {0, 0, 0, 0, 0, 0, 0, 0};

static int load_net_from_memory(ncnn::Net& net, const std::string& param, const std::vector<unsigned char>& model, const ncnn::Option& opt)
{
    net.opt = opt;
    int ret = net.load_param_mem(param.c_str());
    if (ret != 0)
    {
        fprintf(stderr, "load_param_mem failed ret=%d\n", ret);
        return -1;
    }
    const unsigned char* model_data = model.empty() ? g_dummy_model : model.data();
    size_t consumed = net.load_model(model_data);
    if (consumed != model.size())
    {
        fprintf(stderr, "load_model consumed %zu bytes but model size is %zu\n", consumed, model.size());
        return -1;
    }
    return 0;
}

static int run_net_single(ncnn::Net& net, const char* input_name, const ncnn::Mat& input, const char* output_name, ncnn::Mat& output, bool reorder, bool lightmode)
{
    net.opt.use_vulkan_command_reorder = reorder;
    net.opt.lightmode = lightmode;

    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input(input_name, input);
    if (ret != 0)
        return ret;
    return ex.extract(output_name, output);
}

static int run_net_multi_manual(ncnn::Net& net,
                                ncnn::VulkanDevice* vkdev,
                                const std::vector<std::pair<const char*, const ncnn::Mat*> >& inputs,
                                const std::vector<const char*>& output_names,
                                std::vector<ncnn::Mat>& outputs,
                                bool reorder,
                                bool lightmode)
{
    net.opt.use_vulkan_command_reorder = reorder;
    net.opt.lightmode = lightmode;

    ncnn::Extractor ex = net.create_extractor();
    ncnn::VkCompute cmd(vkdev);
    cmd.set_command_reorder(reorder);

    for (size_t i = 0; i < inputs.size(); i++)
    {
        int ret = ex.input(inputs[i].first, *inputs[i].second);
        if (ret != 0)
        {
            fprintf(stderr, "extractor input %s failed ret=%d\n", inputs[i].first, ret);
            return ret;
        }
    }

    std::vector<ncnn::VkMat> gpu_outputs(output_names.size());
    for (size_t i = 0; i < output_names.size(); i++)
    {
        int ret = ex.extract(output_names[i], gpu_outputs[i], cmd);
        if (ret != 0)
        {
            fprintf(stderr, "extractor extract %s failed ret=%d\n", output_names[i], ret);
            return ret;
        }
    }

    ncnn::Option opt_download = net.opt;
    outputs.resize(output_names.size());
    for (size_t i = 0; i < output_names.size(); i++)
        cmd.record_download(gpu_outputs[i], outputs[i], opt_download);

    return cmd.submit_and_wait();
}

// -----------------------------------------------------------------------------
// correctness test 1: multi-branch CNN diamond DAG
// -----------------------------------------------------------------------------

static int build_diamond_graph(std::string& param, std::vector<unsigned char>& model, ncnn::Mat& input)
{
    const int W = 10;
    const int H = 9;
    const int C = 16;

    NetGraph g;
    const GShape in_shape(3, W, H, C);
    g.add_input("data", in_shape);
    g.add_split("split", "data", std::vector<std::string>{"b0", "b1", "b2", "b3", "xres"}, in_shape);

    g.add_conv("conv0", "b0", "c0", in_shape, 12, 1, 0);
    g.add_relu("relu0", "c0", "r0", GShape(3, W, H, 12));

    g.add_conv("conv1", "b1", "c1", in_shape, 20, 3, 1);
    g.add_relu("relu1", "c1", "r1", GShape(3, W, H, 20));

    g.add_conv("conv2", "b2", "c2", in_shape, 8, 3, 1);
    g.add_relu("relu2", "c2", "r2", GShape(3, W, H, 8));

    g.add_conv("conv3", "b3", "c3", in_shape, 16, 1, 0);
    g.add_relu("relu3", "c3", "r3", GShape(3, W, H, 16));

    g.add_concat("concat", std::vector<std::string>{"r0", "r1", "r2", "r3"}, "cat", GShape(3, W, H, 56));
    g.add_conv("proj", "cat", "proj", GShape(3, W, H, 56), 16, 1, 0);
    g.add_eltwise("add", std::vector<std::string>{"proj", "xres"}, "res", GShape(3, W, H, 16), 1);
    g.add_relu("out_relu", "res", "out", GShape(3, W, H, 16));

    if (!g.ok)
        return -1;

    param = g.finalize();
    model = g.model.bytes;
    input = make_input_3d(W, H, C, 0x1001u);
    return 0;
}

static int test_multibranch_diamond()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    std::string param;
    std::vector<unsigned char> model;
    ncnn::Mat input;
    if (build_diamond_graph(param, model, input) != 0)
        return -1;

    for (int lightmode = 1; lightmode >= 0; lightmode--)
    {
        ncnn::Option opt = make_base_opt(vkdev, lightmode != 0);

        ncnn::Net net;
        if (load_net_from_memory(net, param, model, opt) != 0)
        {
            fprintf(stderr, "test_multibranch_diamond load failed lightmode=%d\n", lightmode);
            return -1;
        }

        ncnn::Mat out_legacy;
        ncnn::Mat out_reorder;
        if (run_net_single(net, "data", input, "out", out_legacy, false, lightmode != 0) != 0
            || run_net_single(net, "data", input, "out", out_reorder, true, lightmode != 0) != 0)
        {
            fprintf(stderr, "test_multibranch_diamond extract failed lightmode=%d\n", lightmode);
            return -1;
        }

        bool shape_ok = false;
        const double err = mat_max_abs_err(out_legacy, out_reorder, shape_ok);
        const bool finite = mat_is_finite(out_reorder);
        if (!shape_ok || err > 1e-5 || !finite)
        {
            fprintf(stderr, "test_multibranch_diamond mismatch lightmode=%d shape_ok=%d max_abs_err=%g finite=%d\n",
                    lightmode, (int)shape_ok, err, (int)finite);
            return -1;
        }
        printf("  [multibranch_diamond] lightmode=%d max_abs_err=%.6g reorder=%s\n", lightmode, err, active_reorder_mode_name(true));
    }

    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 2a: SwiGLU block (decode and prefill)
// -----------------------------------------------------------------------------

static int build_swiglu_graph(int embed_dim, int hidden_dim, int seqlen, std::string& param, std::vector<unsigned char>& model, ncnn::Mat& input)
{
    NetGraph g;
    const GShape x_shape(2, embed_dim, seqlen);
    const GShape hidden_shape(2, hidden_dim, seqlen);

    g.add_input("x", x_shape);
    g.add_split("split", "x", std::vector<std::string>{"xg", "xu"}, x_shape);
    g.add_innerproduct("gate_proj", "xg", "gate_pre", x_shape, hidden_dim);
    g.add_swish("silu", "gate_pre", "gate_act", hidden_shape);
    g.add_innerproduct("up_proj", "xu", "up", x_shape, hidden_dim);
    g.add_eltwise("prod", std::vector<std::string>{"gate_act", "up"}, "swiglu_out", hidden_shape, 0);
    g.add_innerproduct("down_proj", "swiglu_out", "out", hidden_shape, embed_dim);

    if (!g.ok)
        return -1;

    param = g.finalize();
    model = g.model.bytes;
    input = make_input_2d(embed_dim, seqlen, 0x2002u + (uint32_t)seqlen);
    return 0;
}

static int test_swiglu_block()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    const int embed_dim = 64;
    const int hidden_dim = 176;
    const int seqlens[2] = {1, 16};

    for (int si = 0; si < 2; si++)
    {
        const int seqlen = seqlens[si];
        std::string param;
        std::vector<unsigned char> model;
        ncnn::Mat input;
        if (build_swiglu_graph(embed_dim, hidden_dim, seqlen, param, model, input) != 0)
            return -1;

        for (int lightmode = 1; lightmode >= 0; lightmode--)
        {
            ncnn::Option opt = make_base_opt(vkdev, lightmode != 0);
            ncnn::Net net;
            if (load_net_from_memory(net, param, model, opt) != 0)
            {
                fprintf(stderr, "test_swiglu_block load failed seqlen=%d lightmode=%d\n", seqlen, lightmode);
                return -1;
            }

            ncnn::Mat out_legacy;
            ncnn::Mat out_reorder;
            if (run_net_single(net, "x", input, "out", out_legacy, false, lightmode != 0) != 0
                || run_net_single(net, "x", input, "out", out_reorder, true, lightmode != 0) != 0)
            {
                fprintf(stderr, "test_swiglu_block extract failed seqlen=%d lightmode=%d\n", seqlen, lightmode);
                return -1;
            }

            bool shape_ok = false;
            const double err = mat_max_abs_err(out_legacy, out_reorder, shape_ok);
            const bool finite = mat_is_finite(out_reorder);
            if (!shape_ok || err > 1e-5 || !finite)
            {
                fprintf(stderr, "test_swiglu_block mismatch seqlen=%d lightmode=%d shape_ok=%d max_abs_err=%g finite=%d\n",
                        seqlen, lightmode, (int)shape_ok, err, (int)finite);
                return -1;
            }
            printf("  [swiglu_block] seqlen=%d lightmode=%d max_abs_err=%.6g reorder=%s\n", seqlen, lightmode, err, active_reorder_mode_name(true));
        }
    }

    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 2b: MultiHeadAttention with kv_cache decode
// -----------------------------------------------------------------------------

static int build_mha_kv_graph(int embed_dim, int num_heads, int seqlen_hint, std::string& param, std::vector<unsigned char>& model)
{
    const int head_dim = embed_dim / num_heads;

    NetGraph g;
    const GShape x_shape(2, embed_dim, seqlen_hint);
    const GShape cache_shape(3, head_dim, 16, num_heads);

    g.add_input("x", x_shape);
    g.add_input("past_k", cache_shape);
    g.add_input("past_v", cache_shape);

    std::vector<std::string> bottoms{"x", "past_k", "past_v"};
    std::vector<std::string> tops{"out", "cache_k_out", "cache_v_out"};
    std::vector<GShape> top_shapes;
    top_shapes.push_back(x_shape);
    top_shapes.push_back(GShape(3, head_dim, seqlen_hint, num_heads));
    top_shapes.push_back(GShape(3, head_dim, seqlen_hint, num_heads));
    g.add_mha_kv_cache("mha", bottoms, tops, embed_dim, num_heads, embed_dim, top_shapes);

    if (!g.ok)
        return -1;

    param = g.finalize();
    model = g.model.bytes;
    return 0;
}

static int test_mha_kv_cache_decode()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    TestAllocators allocators(vkdev);

    const int embed_dim = 64;
    const int num_heads = 4;

    std::string param;
    std::vector<unsigned char> model;
    if (build_mha_kv_graph(embed_dim, num_heads, 4, param, model) != 0)
        return -1;

    const int num_steps = 3;
    const int step_seqlens[3] = {4, 1, 1};

    std::vector<ncnn::Mat> inputs(num_steps);
    inputs[0] = make_input_2d(embed_dim, 4, 0x3000u);
    inputs[1] = make_input_2d(embed_dim, 1, 0x3001u);
    inputs[2] = make_input_2d(embed_dim, 1, 0x3002u);

    ncnn::Option opt = make_base_opt(vkdev, true);
    allocators.apply(opt);

    // run one full decode sequence and keep all outputs
    struct SequenceResult
    {
        std::vector<ncnn::Mat> outs;
        std::vector<ncnn::Mat> cache_ks;
        std::vector<ncnn::Mat> cache_vs;
        bool ok;
        SequenceResult() : outs(), cache_ks(), cache_vs(), ok(true)
        {
        }
    };

    ncnn::Net net;
    if (load_net_from_memory(net, param, model, opt) != 0)
    {
        fprintf(stderr, "test_mha_kv_cache_decode load failed\n");
        return -1;
    }

    SequenceResult results[2];
    for (int mode = 0; mode < 2; mode++)
    {
        const bool reorder = mode != 0;
        ncnn::Mat past_k;
        ncnn::Mat past_v;

        for (int step = 0; step < num_steps; step++)
        {
            const ncnn::Mat empty;
            std::vector<std::pair<const char*, const ncnn::Mat*> > step_inputs;
            step_inputs.push_back(std::make_pair("x", &inputs[step]));
            step_inputs.push_back(std::make_pair("past_k", step == 0 ? &empty : &past_k));
            step_inputs.push_back(std::make_pair("past_v", step == 0 ? &empty : &past_v));

            std::vector<const char*> output_names{"out", "cache_k_out", "cache_v_out"};
            std::vector<ncnn::Mat> outputs;

            int ret = run_net_multi_manual(net, vkdev, step_inputs, output_names, outputs, reorder, true);
            if (ret != 0 || outputs.size() != 3 || outputs[0].empty() || outputs[1].empty() || outputs[2].empty())
            {
                fprintf(stderr, "test_mha_kv_cache_decode step failed mode=%s step=%d ret=%d\n", active_reorder_mode_name(reorder), step, ret);
                results[mode].ok = false;
                break;
            }

            results[mode].outs.push_back(outputs[0]);
            results[mode].cache_ks.push_back(outputs[1]);
            results[mode].cache_vs.push_back(outputs[2]);
            past_k = outputs[1];
            past_v = outputs[2];

            const ncnn::Mat cache_k_unpacked = mat_to_fp32_pack1(outputs[1]);
            const ncnn::Mat cache_v_unpacked = mat_to_fp32_pack1(outputs[2]);
            const int expected_seqlen = step_seqlens[0] + step;
            const int head_dim = embed_dim / num_heads;
            if (cache_k_unpacked.dims != 3 || cache_k_unpacked.w != head_dim || cache_k_unpacked.h != expected_seqlen || cache_k_unpacked.c != num_heads
                || cache_v_unpacked.dims != 3 || cache_v_unpacked.w != head_dim || cache_v_unpacked.h != expected_seqlen || cache_v_unpacked.c != num_heads)
            {
                fprintf(stderr, "test_mha_kv_cache_decode unexpected cache shape step=%d k=(%d %d %d %d) v=(%d %d %d %d) expected h=%d\n",
                        step,
                        cache_k_unpacked.dims, cache_k_unpacked.w, cache_k_unpacked.h, cache_k_unpacked.c,
                        cache_v_unpacked.dims, cache_v_unpacked.w, cache_v_unpacked.h, cache_v_unpacked.c,
                        expected_seqlen);
                results[mode].ok = false;
                break;
            }
        }
    }

    if (!results[0].ok || !results[1].ok)
        return -1;

    for (int step = 0; step < num_steps; step++)
    {
        const ncnn::Mat* pairs_a[3] = {&results[0].outs[step], &results[0].cache_ks[step], &results[0].cache_vs[step]};
        const ncnn::Mat* pairs_b[3] = {&results[1].outs[step], &results[1].cache_ks[step], &results[1].cache_vs[step]};
        const char* names[3] = {"out", "cache_k", "cache_v"};
        double step_max_err = 0.0;

        for (int i = 0; i < 3; i++)
        {
            bool shape_ok = false;
            const double err = mat_max_abs_err(*pairs_a[i], *pairs_b[i], shape_ok);
            const bool finite = mat_is_finite(*pairs_b[i]);
            if (!shape_ok || err > 1e-5 || !finite)
            {
                fprintf(stderr, "test_mha_kv_cache_decode mismatch step=%d tensor=%s shape_ok=%d max_abs_err=%g finite=%d\n",
                        step, names[i], (int)shape_ok, err, (int)finite);
                return -1;
            }
            if (err > step_max_err)
                step_max_err = err;
        }
        printf("  [mha_kv_decode] step=%d seqlen=%d max_abs_err=%.6g (out+cache_k+cache_v) reorder=%s\n", step, step_seqlens[step], step_max_err, active_reorder_mode_name(true));
    }

    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 3: multi-output Slice + multi-output Extractor
// -----------------------------------------------------------------------------

static int build_slice_graph(std::string& param, std::vector<unsigned char>& model, ncnn::Mat& input)
{
    const int W = 8;
    const int H = 8;
    const int C = 32;

    NetGraph g;
    const GShape in_shape(3, W, H, C);
    g.add_input("data", in_shape);
    g.add_conv("conv", "data", "conv_out", in_shape, C, 1, 0);
    std::vector<std::string> tops{"out0", "out1", "out2", "out3"};
    std::vector<int> slices{8, 8, 8, 8};
    g.add_slice("slice", "conv_out", tops, in_shape, slices);

    if (!g.ok)
        return -1;

    param = g.finalize();
    model = g.model.bytes;
    input = make_input_3d(W, H, C, 0x4004u);
    return 0;
}

static int test_multi_output_slice_extractor()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    TestAllocators allocators(vkdev);

    std::string param;
    std::vector<unsigned char> model;
    ncnn::Mat input;
    if (build_slice_graph(param, model, input) != 0)
        return -1;

    for (int lightmode = 1; lightmode >= 0; lightmode--)
    {
        ncnn::Option opt = make_base_opt(vkdev, lightmode != 0);
        allocators.apply(opt);

        ncnn::Net net;
        if (load_net_from_memory(net, param, model, opt) != 0)
        {
            fprintf(stderr, "test_multi_output_slice_extractor load failed lightmode=%d\n", lightmode);
            return -1;
        }

        std::vector<std::pair<const char*, const ncnn::Mat*> > inputs;
        inputs.push_back(std::make_pair("data", &input));
        std::vector<const char*> output_names{"out0", "out1", "out2", "out3"};

        std::vector<ncnn::Mat> outputs_legacy;
        std::vector<ncnn::Mat> outputs_reorder;

        if (run_net_multi_manual(net, vkdev, inputs, output_names, outputs_legacy, false, lightmode != 0) != 0
            || run_net_multi_manual(net, vkdev, inputs, output_names, outputs_reorder, true, lightmode != 0) != 0)
        {
            fprintf(stderr, "test_multi_output_slice_extractor extract failed lightmode=%d\n", lightmode);
            return -1;
        }

        if (outputs_legacy.size() != 4 || outputs_reorder.size() != 4)
            return -1;

        double max_err = 0.0;
        for (int i = 0; i < 4; i++)
        {
            bool shape_ok = false;
            const double err = mat_max_abs_err(outputs_legacy[i], outputs_reorder[i], shape_ok);
            const bool finite = mat_is_finite(outputs_reorder[i]);
            if (!shape_ok || err > 1e-5 || !finite)
            {
                fprintf(stderr, "test_multi_output_slice_extractor mismatch lightmode=%d out%d shape_ok=%d max_abs_err=%g finite=%d\n",
                        lightmode, i, (int)shape_ok, err, (int)finite);
                return -1;
            }
            if (err > max_err)
                max_err = err;
        }
        printf("  [multi_output_slice] lightmode=%d outputs=4 max_abs_err=%.6g reorder=%s\n", lightmode, max_err, active_reorder_mode_name(true));
    }

    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 4: VkMat::batch(b) sub-range concurrent compute
// -----------------------------------------------------------------------------

#if NCNN_BATCH
static int build_batch_graph(std::string& param, std::vector<unsigned char>& model)
{
    NetGraph g;
    const int W = 6;
    const int H = 6;
    const int C = 4;
    const GShape shape(3, W, H, C);
    g.add_input("data", shape);
    g.add_conv("conv", "data", "c", shape, C, 3, 1);
    g.add_relu("relu", "c", "out", shape);

    if (!g.ok)
        return -1;

    param = g.finalize();
    model = g.model.bytes;
    return 0;
}

static int run_batch_net(ncnn::Net& net, ncnn::VulkanDevice* vkdev, const ncnn::Mat& cpu_batch, bool reorder, std::vector<ncnn::Mat>& out_slices)
{
    ncnn::Option opt = net.opt;
    const int B = cpu_batch.n;
    const int W = cpu_batch.w;
    const int H = cpu_batch.h;
    const int C = cpu_batch.c;

    ncnn::VkCompute cmd(vkdev);
    cmd.set_command_reorder(reorder);

    ncnn::VkMat gpu_input;
    cmd.record_upload(cpu_batch, gpu_input, opt);
    if (gpu_input.empty())
    {
        fprintf(stderr, "run_batch_net: record_upload failed\n");
        return -1;
    }

    ncnn::Extractor ex = net.create_extractor();
    int ret = ex.input("data", gpu_input);
    if (ret != 0)
    {
        fprintf(stderr, "run_batch_net: ex.input failed ret=%d\n", ret);
        return ret;
    }

    ncnn::VkMat gpu_output;
    ret = ex.extract("out", gpu_output, cmd);
    if (ret != 0)
    {
        fprintf(stderr, "run_batch_net: ex.extract failed ret=%d\n", ret);
        return ret;
    }
    if (gpu_output.empty() || gpu_output.n != B)
    {
        fprintf(stderr, "run_batch_net: unexpected output empty=%d n=%d expect B=%d\n", (int)gpu_output.empty(), gpu_output.n, B);
        return -1;
    }

    out_slices.resize(B);
    for (int b = 0; b < B; b++)
    {
        ncnn::VkMat slice = gpu_output.batch(b);
        if (slice.w != W || slice.h != H || slice.c * slice.elempack != C)
        {
            fprintf(stderr, "run_batch_net: slice %d shape (%d %d %d pack%d) mismatch (%d %d %d)\n", b, slice.w, slice.h, slice.c, slice.elempack, W, H, C);
            return -1;
        }
        cmd.record_download(slice, out_slices[b], opt);
    }

    ret = cmd.submit_and_wait();
    if (ret != 0)
        fprintf(stderr, "run_batch_net: submit_and_wait failed ret=%d\n", ret);
    return ret;
}

static int test_vkmat_batch_subrange()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    TestAllocators allocators(vkdev);

    std::string param;
    std::vector<unsigned char> model;
    if (build_batch_graph(param, model) != 0)
        return -1;

    const int B = 4;
    const int W = 6;
    const int H = 6;
    const int C = 4;
    ncnn::Mat cpu_batch;
    cpu_batch.create(W, H, C, 4u, 1, B);
    for (int b = 0; b < B; b++)
    {
        ncnn::Mat sub = cpu_batch.batch(b);
        for (int q = 0; q < C; q++)
        {
            float* ptr = sub.channel(q);
            for (int i = 0; i < W * H; i++)
                ptr[i] = det_value(0x5000u + (uint32_t)(b * 1009 + q * 131 + i * 17));
        }
    }

    ncnn::Option opt = make_base_opt(vkdev, true);
    allocators.apply(opt);

    ncnn::Net net;
    if (load_net_from_memory(net, param, model, opt) != 0)
    {
        fprintf(stderr, "test_vkmat_batch_subrange load failed\n");
        return -1;
    }

    std::vector<ncnn::Mat> slices_legacy;
    std::vector<ncnn::Mat> slices_reorder;
    if (run_batch_net(net, vkdev, cpu_batch, false, slices_legacy) != 0
        || run_batch_net(net, vkdev, cpu_batch, true, slices_reorder) != 0)
    {
        fprintf(stderr, "test_vkmat_batch_subrange run failed\n");
        return -1;
    }

    if (slices_legacy.size() != B || slices_reorder.size() != B)
        return -1;

    double max_err = 0.0;
    for (int b = 0; b < B; b++)
    {
        bool shape_ok = false;
        const double err = mat_max_abs_err(slices_legacy[b], slices_reorder[b], shape_ok);
        const bool finite = mat_is_finite(slices_reorder[b]);
        if (!shape_ok || err > 1e-5 || !finite)
        {
            fprintf(stderr, "test_vkmat_batch_subrange mismatch batch=%d shape_ok=%d max_abs_err=%g finite=%d\n",
                    b, (int)shape_ok, err, (int)finite);
            return -1;
        }
        if (err > max_err)
            max_err = err;
    }
    printf("  [vkmat_batch_subrange] batches=%d max_abs_err=%.6g reorder=%s\n", B, max_err, active_reorder_mode_name(true));
    return 0;
}
#endif // NCNN_BATCH

// -----------------------------------------------------------------------------
// correctness test 5: VkImageMat round-trip and layout transitions
// -----------------------------------------------------------------------------

static int test_vkimage_roundtrip()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev->info.support_image_storage())
    {
        printf("  [vkimage_roundtrip] SKIP image storage unsupported\n");
        return 0;
    }

    TestAllocators allocators(vkdev);
    ncnn::Option opt = make_base_opt(vkdev, true);
    allocators.apply(opt);

    ncnn::Mat input = make_input_3d(8, 6, 4, 0x6006u);

    ncnn::Mat outputs[2];
    for (int mode = 0; mode < 2; mode++)
    {
        const bool reorder = mode != 0;
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(reorder);

        ncnn::VkMat vk_a;
        cmd.record_upload(input, vk_a, opt);
        if (vk_a.empty())
            return -1;

        ncnn::VkImageMat img_a;
        cmd.record_clone(vk_a, img_a, opt);
        if (img_a.empty())
            return -1;

        ncnn::VkImageMat img_b;
        cmd.record_clone(img_a, img_b, opt);
        if (img_b.empty())
            return -1;

        ncnn::VkImageMat img_c;
        cmd.record_clone(img_b, img_c, opt);
        if (img_c.empty())
            return -1;

        ncnn::VkMat vk_b;
        cmd.record_clone(img_c, vk_b, opt);
        if (vk_b.empty())
            return -1;

        cmd.record_download(vk_b, outputs[mode], opt);

        if (cmd.submit_and_wait() != 0 || outputs[mode].empty())
        {
            fprintf(stderr, "test_vkimage_roundtrip submit failed reorder=%d\n", (int)reorder);
            return -1;
        }
    }

    bool shape_ok = false;
    const double err = mat_max_abs_err(outputs[0], outputs[1], shape_ok);
    const bool finite = mat_is_finite(outputs[1]);
    if (!shape_ok || err > 1e-5 || !finite)
    {
        fprintf(stderr, "test_vkimage_roundtrip mismatch shape_ok=%d max_abs_err=%g finite=%d\n", (int)shape_ok, err, (int)finite);
        return -1;
    }

    printf("  [vkimage_roundtrip] max_abs_err=%.6g reorder=%s\n", err, active_reorder_mode_name(true));
    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 5b: VkImageMat backing retention across lightmode release
// -----------------------------------------------------------------------------

static int test_image_aliasing_lightmode()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    if (!vkdev->info.support_image_storage())
    {
        printf("  [image_aliasing_lightmode] SKIP image storage unsupported\n");
        return 0;
    }

    TestAllocators allocators(vkdev);
    ncnn::Option opt = make_base_opt(vkdev, true);
    allocators.apply(opt);
    opt.use_packing_layout = false;

    const int W = 64;
    const int H = 64;
    const int C = 4;

    // exact fp16-representable values in disjoint ranges so integrated-gpu fp16
    // download conversion is lossless and any aliasing mixup exceeds tolerance
    ncnn::Mat pattern_a(W, H, C);
    ncnn::Mat pattern_b(W, H, C);
    for (int q = 0; q < C; q++)
    {
        float* pa = pattern_a.channel(q);
        float* pb = pattern_b.channel(q);
        for (int i = 0; i < W * H; i++)
        {
            const int idx = q * W * H + i;
            pa[i] = -16.f + (float)((idx * 37) % 64) * 0.5f;
            pb[i] = 32.f + (float)((idx * 53) % 64) * 0.5f;
        }
    }

    for (int mode = 0; mode < 2; mode++)
    {
        const bool reorder = mode != 0;
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(reorder);
        const bool reorder_active = cmd.command_reorder_enabled();

        // upload pattern A into image A and record deferred consumers of A
        ncnn::VkImageMat img_a;
        cmd.record_clone(pattern_a, img_a, opt);
        if (img_a.empty())
        {
            fprintf(stderr, "test_image_aliasing_lightmode img_a create failed mode=%d\n", mode);
            return -1;
        }

        ncnn::VkImageMat img_a_copy;
        cmd.record_clone(img_a, img_a_copy, opt);
        if (img_a_copy.empty())
        {
            fprintf(stderr, "test_image_aliasing_lightmode img_a_copy create failed mode=%d\n", mode);
            return -1;
        }

        ncnn::VkMat vk_a;
        cmd.record_clone(img_a_copy, vk_a, opt);
        if (vk_a.empty())
        {
            fprintf(stderr, "test_image_aliasing_lightmode vk_a create failed mode=%d\n", mode);
            return -1;
        }

        const VkDeviceMemory mem_a = img_a.data->memory;
        const size_t offset_a = img_a.data->bind_offset;
        const size_t capacity_a = img_a.data->bind_capacity;

        // release A before flush, mimicking lightmode intermediate tensor release
        img_a.release();

        // immediately allocate B from the same blob allocator with identical shape
        // and record an independent upload and consumer for B on a separate branch
        ncnn::VkImageMat img_b;
        cmd.record_clone(pattern_b, img_b, opt);
        if (img_b.empty())
        {
            fprintf(stderr, "test_image_aliasing_lightmode img_b create failed mode=%d\n", mode);
            return -1;
        }

        ncnn::VkMat vk_b;
        cmd.record_clone(img_b, vk_b, opt);
        if (vk_b.empty())
        {
            fprintf(stderr, "test_image_aliasing_lightmode vk_b create failed mode=%d\n", mode);
            return -1;
        }

        if (reorder_active)
        {
            // while A's deferred commands may still read it, B must not alias A's interval
            const bool overlap = img_b.data->memory == mem_a
                                 && img_b.data->bind_offset < offset_a + capacity_a
                                 && offset_a < img_b.data->bind_offset + img_b.data->bind_capacity;
            if (overlap)
            {
                fprintf(stderr, "test_image_aliasing_lightmode A interval reused before submit: off=%zu cap=%zu vs B off=%zu cap=%zu\n",
                        offset_a, capacity_a, img_b.data->bind_offset, img_b.data->bind_capacity);
                return -1;
            }
        }

        ncnn::Mat out_a;
        ncnn::Mat out_b;
        cmd.record_download(vk_a, out_a, opt);
        cmd.record_download(vk_b, out_b, opt);

        if (cmd.submit_and_wait() != 0)
        {
            fprintf(stderr, "test_image_aliasing_lightmode submit failed mode=%d\n", mode);
            return -1;
        }

        bool shape_ok_a = false;
        bool shape_ok_b = false;
        const double err_a = mat_max_abs_err(out_a, pattern_a, shape_ok_a);
        const double err_b = mat_max_abs_err(out_b, pattern_b, shape_ok_b);
        if (!shape_ok_a || !shape_ok_b || err_a > 1e-5 || err_b > 1e-5)
        {
            fprintf(stderr, "test_image_aliasing_lightmode mismatch reorder=%d active=%d err_a=%g err_b=%g shape_ok=%d/%d\n",
                    (int)reorder, (int)reorder_active, err_a, err_b, (int)shape_ok_a, (int)shape_ok_b);
            return -1;
        }

        printf("  [image_aliasing_lightmode] reorder=%s err_a=%.6g err_b=%.6g\n", active_reorder_mode_name(reorder), err_a, err_b);
    }

    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 6: set_command_reorder safety and env flags
// -----------------------------------------------------------------------------

static int test_set_command_reorder_safety()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    TestAllocators allocators(vkdev);

    const bool disabled_by_env = test_reorder_disabled_by_env();
    const bool passthrough_by_env = test_reorder_passthrough_by_env();
    const bool default_enabled_by_env = test_reorder_default_enabled_by_env();
    const bool expected_option_default_reorder = !disabled_by_env && (default_enabled_by_env || passthrough_by_env);
    const bool expected_cmd_default_reorder = expected_option_default_reorder;

    ncnn::Option default_opt;
    if (default_opt.use_vulkan_command_reorder != expected_option_default_reorder)
    {
        fprintf(stderr, "test_set_command_reorder_safety option default mismatch got=%d expect=%d\n",
                (int)default_opt.use_vulkan_command_reorder, (int)expected_option_default_reorder);
        return -1;
    }

    ncnn::Option opt = make_base_opt(vkdev, true);
    allocators.apply(opt);

    ncnn::Mat a = make_input_3d(4, 4, 4, 0x7007u);

    // default state reflects env flags
    {
        ncnn::VkCompute cmd(vkdev);
        if (cmd.command_reorder_enabled() != expected_cmd_default_reorder)
        {
            fprintf(stderr, "test_set_command_reorder_safety initial enabled mismatch got=%d expect=%d\n",
                    (int)cmd.command_reorder_enabled(), (int)expected_cmd_default_reorder);
            return -1;
        }

        cmd.set_command_reorder(true);
        if (disabled_by_env)
        {
            if (cmd.command_reorder_enabled())
            {
                fprintf(stderr, "test_set_command_reorder_safety kill switch not respected\n");
                return -1;
            }
        }
        else
        {
            if (!cmd.command_reorder_enabled())
            {
                fprintf(stderr, "test_set_command_reorder_safety set_command_reorder(true) failed\n");
                return -1;
            }

            // mid-batch switch must be ignored
            ncnn::VkMat tmp;
            cmd.record_upload(a, tmp, opt);
            cmd.set_command_reorder(false);
            if (!cmd.command_reorder_enabled())
            {
                fprintf(stderr, "test_set_command_reorder_safety mid-batch disable was not ignored\n");
                return -1;
            }

            // reset allows switching again
            cmd.reset();
            cmd.set_command_reorder(false);
            if (cmd.command_reorder_enabled())
            {
                fprintf(stderr, "test_set_command_reorder_safety post-reset disable failed\n");
                return -1;
            }
        }
    }

    // mid-batch enable must also be ignored
    if (!disabled_by_env)
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(false);
        if (cmd.command_reorder_enabled())
        {
            fprintf(stderr, "test_set_command_reorder_safety disable failed\n");
            return -1;
        }
        ncnn::VkMat tmp;
        cmd.record_upload(a, tmp, opt);
        cmd.set_command_reorder(true);
        if (cmd.command_reorder_enabled())
        {
            fprintf(stderr, "test_set_command_reorder_safety mid-batch enable was not ignored\n");
            return -1;
        }
        cmd.reset();
    }

    // switching after submit_and_wait is ignored until reset
    if (!disabled_by_env)
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        if (!cmd.command_reorder_enabled())
            return -1;

        ncnn::VkMat tmp;
        ncnn::Mat out;
        cmd.record_upload(a, tmp, opt);
        cmd.record_download(tmp, out, opt);
        if (cmd.submit_and_wait() != 0)
        {
            fprintf(stderr, "test_set_command_reorder_safety submit failed\n");
            return -1;
        }

        cmd.set_command_reorder(false);
        if (!cmd.command_reorder_enabled())
        {
            fprintf(stderr, "test_set_command_reorder_safety post-submit disable was not ignored\n");
            return -1;
        }

        cmd.reset();
        cmd.set_command_reorder(false);
        if (cmd.command_reorder_enabled())
        {
            fprintf(stderr, "test_set_command_reorder_safety post-submit-reset disable failed\n");
            return -1;
        }
    }

    printf("  [set_command_reorder_safety] disabled_by_env=%d passthrough_by_env=%d default_enabled_by_env=%d ok\n",
           (int)disabled_by_env, (int)passthrough_by_env, (int)default_enabled_by_env);
    return 0;
}

// -----------------------------------------------------------------------------
// correctness test 7: Pipeline wrapper destroyed/rebuilt before submit_and_wait
// -----------------------------------------------------------------------------

static int test_pipeline_lifetime_after_record()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    TestAllocators allocators(vkdev);

    ncnn::Option opt = make_base_opt(vkdev, true);
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    allocators.apply(opt);

    const int N = 256;
    ncnn::Mat in_cpu(N);
    for (int i = 0; i < N; i++)
        in_cpu[i] = det_value(0x7100u + (uint32_t)i * 31u) - 0.5f;

    ncnn::VkMat in_gpu;
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        cmd.record_upload(in_cpu, in_gpu, opt);
        if (cmd.submit_and_wait() != 0)
            return -1;
    }

    // Use a minimal compute shader (1 storage buffer, 1 push constant) compiled via ncnn's glslang integration
    static const char glsl_src[] =
        "#version 450\n"
        "layout (constant_id = 0) const float slope = 0.0;\n"
        "layout (binding = 0) buffer data_blob { float data[]; };\n"
        "layout (push_constant) uniform parameter { int n; } p;\n"
        "void main() {\n"
        "    int gi = int(gl_GlobalInvocationID.x);\n"
        "    if (gi >= p.n) return;\n"
        "    float v = data[gi];\n"
        "    if (v < 0.0) data[gi] = v * slope;\n"
        "}\n";

    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(glsl_src, (int)sizeof(glsl_src) - 1, opt, spirv, vkdev) != 0)
    {
        fprintf(stderr, "test_pipeline_lifetime_after_record compile_spirv_module failed\n");
        return -1;
    }

    // Part A: destroy Pipeline wrapper after record_pipeline() and before submit_and_wait()
    ncnn::VkMat gpu_a;
    gpu_a.create(N, 4u, opt.blob_vkallocator);
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        cmd.record_clone(in_gpu, gpu_a, opt);

        ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
        p->set_local_size_xyz(64, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs(1);
        specs[0].f = 0.25f;
        if (p->create(spirv.data(), spirv.size() * 4, specs) != 0)
        {
            delete p;
            return -1;
        }

        std::vector<ncnn::VkMat> bindings(1);
        bindings[0] = gpu_a;
        std::vector<ncnn::vk_constant_type> constants(1);
        constants[0].i = N;
        ncnn::VkMat dispatcher;
        dispatcher.w = N;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(p, bindings, constants, dispatcher);

        // Destroy wrapper before flush/submit
        delete p;

        if (cmd.submit_and_wait() != 0)
            return -1;
    }

    // Part B: rebuild Pipeline wrapper with a different shader (2 bindings) before submit_and_wait()
    static const char glsl_src_2b[] =
        "#version 450\n"
        "layout (binding = 0) readonly buffer src_blob { float src[]; };\n"
        "layout (binding = 1) buffer dst_blob { float dst[]; };\n"
        "layout (push_constant) uniform parameter { int n; } p;\n"
        "void main() {\n"
        "    int gi = int(gl_GlobalInvocationID.x);\n"
        "    if (gi >= p.n) return;\n"
        "    dst[gi] = src[gi] + 1.0;\n"
        "}\n";

    std::vector<uint32_t> spirv_2b;
    if (ncnn::compile_spirv_module(glsl_src_2b, (int)sizeof(glsl_src_2b) - 1, opt, spirv_2b, vkdev) != 0)
    {
        fprintf(stderr, "test_pipeline_lifetime_after_record compile spirv_2b failed\n");
        return -1;
    }

    ncnn::VkMat gpu_b;
    gpu_b.create(N, 4u, opt.blob_vkallocator);
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        cmd.record_clone(in_gpu, gpu_b, opt);

        ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
        p->set_local_size_xyz(64, 1, 1);
        std::vector<ncnn::vk_specialization_type> specs(1);
        specs[0].f = 0.25f;
        if (p->create(spirv.data(), spirv.size() * 4, specs) != 0)
        {
            delete p;
            return -1;
        }

        std::vector<ncnn::VkMat> bindings(1);
        bindings[0] = gpu_b;
        std::vector<ncnn::vk_constant_type> constants(1);
        constants[0].i = N;
        ncnn::VkMat dispatcher;
        dispatcher.w = N;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(p, bindings, constants, dispatcher);

        // Rebuild same Pipeline wrapper with incompatible 2-binding shader before submit
        std::vector<ncnn::vk_specialization_type> empty_specs;
        if (p->create(spirv_2b.data(), spirv_2b.size() * 4, empty_specs) != 0)
        {
            delete p;
            return -1;
        }

        const int ret = cmd.submit_and_wait();
        delete p;
        if (ret != 0)
            return -1;
    }

    ncnn::Mat out_a, out_b;
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        cmd.record_download(gpu_a, out_a, opt);
        cmd.record_download(gpu_b, out_b, opt);
        if (cmd.submit_and_wait() != 0)
            return -1;
    }

    for (int i = 0; i < N; i++)
    {
        const float ref = in_cpu[i] < 0.0f ? in_cpu[i] * 0.25f : in_cpu[i];
        if (fabsf(out_a[i] - ref) > 1e-5f || fabsf(out_b[i] - ref) > 1e-5f)
        {
            fprintf(stderr, "test_pipeline_lifetime_after_record mismatch at %d: ref=%g a=%g b=%g\n",
                    i, ref, out_a[i], out_b[i]);
            return -1;
        }
    }

    // Part C (P1 end-to-end): previous batch writes B; next batch has c0 (layer 1) reading A+B
    // and c1 (layer 0) reading B only.
    ncnn::VkMat buf_a, buf_b, out_c0, out_c1;
    buf_a.create(N, 4u, opt.blob_vkallocator);
    buf_b.create(N, 4u, opt.blob_vkallocator);
    out_c0.create(N, 4u, opt.blob_vkallocator);
    out_c1.create(N, 4u, opt.blob_vkallocator);

    ncnn::Pipeline* p_2b = new ncnn::Pipeline(vkdev);
    p_2b->set_local_size_xyz(64, 1, 1);
    std::vector<ncnn::vk_specialization_type> empty_specs;
    if (p_2b->create(spirv_2b.data(), spirv_2b.size() * 4, empty_specs) != 0)
    {
        delete p_2b;
        return -1;
    }

    // Batch 1: write buf_b on compute queue
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = in_gpu;
        bindings[1] = buf_b;
        std::vector<ncnn::vk_constant_type> constants(1);
        constants[0].i = N;
        ncnn::VkMat dispatcher;
        dispatcher.w = N;
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(p_2b, bindings, constants, dispatcher);
        if (cmd.submit_and_wait() != 0)
        {
            delete p_2b;
            return -1;
        }
    }

    // Batch 2: c_prev writes buf_a; c0 waits on buf_a and reads buf_b (layer 1); c1 reads buf_b only (layer 0)
    static const char glsl_src_add[] =
        "#version 450\n"
        "layout (binding = 0) readonly buffer a_blob { float a[]; };\n"
        "layout (binding = 1) readonly buffer b_blob { float b[]; };\n"
        "layout (binding = 2) buffer c_blob { float c[]; };\n"
        "layout (push_constant) uniform parameter { int n; } p;\n"
        "void main() {\n"
        "    int gi = int(gl_GlobalInvocationID.x);\n"
        "    if (gi >= p.n) return;\n"
        "    c[gi] = a[gi] + b[gi];\n"
        "}\n";

    std::vector<uint32_t> spirv_add;
    if (ncnn::compile_spirv_module(glsl_src_add, (int)sizeof(glsl_src_add) - 1, opt, spirv_add, vkdev) != 0)
    {
        delete p_2b;
        return -1;
    }

    ncnn::Pipeline* p_add = new ncnn::Pipeline(vkdev);
    p_add->set_local_size_xyz(64, 1, 1);
    if (p_add->create(spirv_add.data(), spirv_add.size() * 4, empty_specs) != 0)
    {
        delete p_2b;
        delete p_add;
        return -1;
    }

    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);

        std::vector<ncnn::vk_constant_type> constants(1);
        constants[0].i = N;
        ncnn::VkMat dispatcher;
        dispatcher.w = N;
        dispatcher.h = 1;
        dispatcher.c = 1;

        // c_prev: buf_a = in_gpu + 1.0
        {
            std::vector<ncnn::VkMat> bindings(2);
            bindings[0] = in_gpu;
            bindings[1] = buf_a;
            cmd.record_pipeline(p_2b, bindings, constants, dispatcher);
        }

        // c0: out_c0 = buf_a + buf_b (depends on c_prev -> layer 1; reads buf_b)
        {
            std::vector<ncnn::VkMat> bindings(3);
            bindings[0] = buf_a;
            bindings[1] = buf_b;
            bindings[2] = out_c0;
            cmd.record_pipeline(p_add, bindings, constants, dispatcher);
        }

        // c1: out_c1 = buf_b + 1.0 (reads buf_b only -> reordered to layer 0)
        {
            std::vector<ncnn::VkMat> bindings(2);
            bindings[0] = buf_b;
            bindings[1] = out_c1;
            cmd.record_pipeline(p_2b, bindings, constants, dispatcher);
        }

        if (cmd.submit_and_wait() != 0)
        {
            delete p_2b;
            delete p_add;
            return -1;
        }
    }

    delete p_2b;
    delete p_add;

    ncnn::Mat res_c0, res_c1;
    {
        ncnn::VkCompute cmd(vkdev);
        cmd.set_command_reorder(true);
        cmd.record_download(out_c0, res_c0, opt);
        cmd.record_download(out_c1, res_c1, opt);
        if (cmd.submit_and_wait() != 0)
            return -1;
    }

    for (int i = 0; i < N; i++)
    {
        const float b_ref = in_cpu[i] + 1.0f;
        const float c0_ref = (in_cpu[i] + 1.0f) + b_ref;
        const float c1_ref = b_ref + 1.0f;
        if (fabsf(res_c0[i] - c0_ref) > 1e-5f || fabsf(res_c1[i] - c1_ref) > 1e-5f)
        {
            fprintf(stderr, "test_pipeline_lifetime_after_record P1 mismatch at %d: c0=%g (ref %g) c1=%g (ref %g)\n",
                    i, res_c0[i], c0_ref, res_c1[i], c1_ref);
            return -1;
        }
    }

    printf("  [pipeline_lifetime_after_record] destroy+rebuild+cross_batch_raw ok\n");
    return 0;
}

// -----------------------------------------------------------------------------
// correctness test driver
// -----------------------------------------------------------------------------

static int run_correctness_tests()
{
    struct TestCase
    {
        const char* name;
        int (*fn)();
    };

    const TestCase tests[] = {
        {"multibranch_diamond", test_multibranch_diamond},
        {"swiglu_block", test_swiglu_block},
        {"mha_kv_cache_decode", test_mha_kv_cache_decode},
        {"multi_output_slice_extractor", test_multi_output_slice_extractor},
#if NCNN_BATCH
        {"vkmat_batch_subrange", test_vkmat_batch_subrange},
#endif // NCNN_BATCH
        {"vkimage_roundtrip", test_vkimage_roundtrip},
        {"image_aliasing_lightmode", test_image_aliasing_lightmode},
        {"set_command_reorder_safety", test_set_command_reorder_safety},
        {"pipeline_lifetime_after_record", test_pipeline_lifetime_after_record},
    };

    const int test_count = (int)(sizeof(tests) / sizeof(tests[0]));
    int failed = 0;

    printf("CONFIG reorder_disabled_by_env=%d passthrough_by_env=%d default_enabled_by_env=%d\n",
           (int)test_reorder_disabled_by_env(),
           (int)test_reorder_passthrough_by_env(),
           (int)test_reorder_default_enabled_by_env());
    fflush(stdout);

    for (int i = 0; i < test_count; i++)
    {
        const int ret = tests[i].fn();
        if (ret == 0)
            printf("PASS %s\n", tests[i].name);
        else
        {
            fprintf(stderr, "FAIL %s\n", tests[i].name);
            failed++;
        }
    }

    printf("command_reorder vulkan correctness tests: %d/%d passed\n", test_count - failed, test_count);
    return failed == 0 ? 0 : 1;
}

int main()
{
    ncnn::create_gpu_instance();
    int ret = 0;
    if (ncnn::get_gpu_count() == 0)
    {
        fprintf(stderr, "no vulkan device, skip command reorder tests\n");
        ret = 0;
    }
    else
    {
        ret = run_correctness_tests();
    }

    ncnn::destroy_gpu_instance();
    return ret;
}

#endif // !NCNN_VULKAN || !NCNN_STRING || !NCNN_STDIO || NCNN_SIMPLESTL
