// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif // NCNN_VULKAN

static int test_priorbox_caffe(int w, int h, int image_w, int image_h, float step_w, float step_h, float offset, int step_mmdetection, int center_mmdetection)
{
    ncnn::Mat min_sizes(1);
    min_sizes[0] = 105.f;

    ncnn::Mat max_sizes(1);
    max_sizes[0] = 150.f;

    ncnn::Mat aspect_ratios(2);
    aspect_ratios[0] = 2.f;
    aspect_ratios[1] = 3.f;

    ncnn::ParamDict pd;
    pd.set(0, min_sizes);
    pd.set(1, max_sizes);
    pd.set(2, aspect_ratios);
    pd.set(3, 0.1f);  // variances[0]
    pd.set(4, 0.1f);  // variances[1]
    pd.set(5, 0.2f);  // variances[2]
    pd.set(6, 0.2f);  // variances[3]
    pd.set(7, 1);     // flip
    pd.set(8, 0);     // clip
    pd.set(9, -233);  // image_width
    pd.set(10, -233); // image_height
    pd.set(11, step_w);
    pd.set(12, step_h);
    pd.set(13, offset);
    pd.set(14, step_mmdetection);
    pd.set(15, center_mmdetection);

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(2);
    as[0] = RandomMat(w, h, 1);
    as[1] = RandomMat(image_w, image_h, 1);

    int ret = test_layer("PriorBox", pd, weights, as, 1);
    if (ret != 0)
    {
        fprintf(stderr, "test_priorbox_caffe failed w=%d h=%d image_w=%d image_h=%d step_w=%f step_h=%f offset=%f step_mmdetection=%d center_mmdetection=%d\n", w, h, image_w, image_h, step_w, step_h, offset, step_mmdetection, center_mmdetection);
    }

    return ret;
}

static ncnn::ParamDict make_priorbox_caffe_pd(const ncnn::Mat& min_sizes, const ncnn::Mat& max_sizes, const ncnn::Mat& aspect_ratios, int flip)
{
    ncnn::ParamDict pd;
    pd.set(0, min_sizes);
    pd.set(1, max_sizes);
    pd.set(2, aspect_ratios);
    pd.set(3, 0.1f);    // variances[0]
    pd.set(4, 0.1f);    // variances[1]
    pd.set(5, 0.2f);    // variances[2]
    pd.set(6, 0.2f);    // variances[3]
    pd.set(7, flip);    // flip
    pd.set(8, 0);       // clip
    pd.set(9, -233);    // image_width
    pd.set(10, -233);   // image_height
    pd.set(11, -233.f); // step_width
    pd.set(12, -233.f); // step_height
    pd.set(13, 0.5f);   // offset
    pd.set(14, 0);      // step_mmdetection
    pd.set(15, 0);      // center_mmdetection
    return pd;
}

static int test_priorbox_caffe_sizes(int w, int h, int image_w, int image_h, int num_size, int num_max_size, int num_aspect_ratio, int flip, const ncnn::Option* opt)
{
    const float min_sizes_data[3] = {30.f, 60.f, 90.f};
    const float max_sizes_data[3] = {90.f, 120.f, 180.f};
    const float aspect_ratios_data[2] = {2.f, 3.f};

    ncnn::Mat min_sizes(num_size);
    for (int i = 0; i < num_size; i++)
        min_sizes[i] = min_sizes_data[i];

    ncnn::Mat max_sizes(0);
    if (num_max_size > 0)
    {
        max_sizes.create(num_max_size);
        for (int i = 0; i < num_max_size; i++)
            max_sizes[i] = max_sizes_data[i];
    }

    ncnn::Mat aspect_ratios(num_aspect_ratio);
    for (int i = 0; i < num_aspect_ratio; i++)
        aspect_ratios[i] = aspect_ratios_data[i];

    ncnn::ParamDict pd = make_priorbox_caffe_pd(min_sizes, max_sizes, aspect_ratios, flip);

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(2);
    as[0] = RandomMat(w, h, 1);
    as[1] = RandomMat(image_w, image_h, 1);

    int ret = opt ? test_layer_opt("PriorBox", pd, weights, *opt, as, 1) : test_layer("PriorBox", pd, weights, as, 1);
    if (ret != 0)
    {
        fprintf(stderr, "test_priorbox_caffe_sizes failed w=%d h=%d image_w=%d image_h=%d num_size=%d num_max_size=%d num_aspect_ratio=%d flip=%d\n", w, h, image_w, image_h, num_size, num_max_size, num_aspect_ratio, flip);
    }

    return ret;
}

static int test_priorbox_caffe_multi(int w, int h, int image_w, int image_h, int num_size, int num_max_size, int num_aspect_ratio, int flip)
{
    return test_priorbox_caffe_sizes(w, h, image_w, image_h, num_size, num_max_size, num_aspect_ratio, flip, 0);
}

#if NCNN_VULKAN
static int test_priorbox_caffe_packed(int w, int h, int image_w, int image_h, int num_size, int num_max_size, int num_aspect_ratio, int flip)
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const ncnn::GpuInfo& info = ncnn::get_gpu_info();

    if (info.support_fp16_packed())
    {
        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = true;
        opt.use_fp16_packed = true;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;

        int ret = test_priorbox_caffe_sizes(w, h, image_w, image_h, num_size, num_max_size, num_aspect_ratio, flip, &opt);
        if (ret != 0)
        {
            fprintf(stderr, "test_priorbox_caffe_packed fp16_packed failed\n");
            return ret;
        }
    }

    if (info.support_bf16_packed())
    {
        ncnn::Option opt;
        opt.num_threads = 1;
        opt.use_packing_layout = true;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = true;
        opt.use_bf16_storage = false;

        int ret = test_priorbox_caffe_sizes(w, h, image_w, image_h, num_size, num_max_size, num_aspect_ratio, flip, &opt);
        if (ret != 0)
        {
            fprintf(stderr, "test_priorbox_caffe_packed bf16_packed failed\n");
            return ret;
        }
    }

    return 0;
}
#endif // NCNN_VULKAN

static int test_priorbox_mxnet()
{
    ncnn::Mat min_sizes(2);
    min_sizes[0] = 0.15f;
    min_sizes[1] = 0.2121f;

    ncnn::Mat max_sizes(0);

    ncnn::Mat aspect_ratios(5);
    aspect_ratios[0] = 1.f;
    aspect_ratios[1] = 2.f;
    aspect_ratios[2] = 0.5f;
    aspect_ratios[3] = 3.f;
    aspect_ratios[4] = 0.333333;

    ncnn::ParamDict pd;
    pd.set(0, min_sizes);
    pd.set(1, max_sizes);
    pd.set(2, aspect_ratios);
    pd.set(3, 0.1f);    // variances[0]
    pd.set(4, 0.1f);    // variances[1]
    pd.set(5, 0.2f);    // variances[2]
    pd.set(6, 0.2f);    // variances[3]
    pd.set(7, 0);       // flip
    pd.set(8, 0);       // clip
    pd.set(9, -233);    // image_width
    pd.set(10, -233);   // image_height
    pd.set(11, -233.f); // step_width
    pd.set(12, -233.f); // step_height
    pd.set(13, 0.5f);   // offset
    pd.set(14, 0.f);    // step_mmdetection
    pd.set(15, 0.f);    // center_mmdetection

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(1);
    as[0] = RandomMat(72, 72, 1);

    int ret = test_layer("PriorBox", pd, weights, as, 1);
    if (ret != 0)
    {
        fprintf(stderr, "test_priorbox_mxnet failed\n");
    }

    return ret;
}

#if NCNN_VALIDATION
static int test_priorbox_load_param()
{
    ncnn::ParamDict pd;
    ncnn::Mat sizes(2);
    sizes.fill(1.f);
    pd.set(0, sizes);
    if (test_layer_param(ncnn::LayerType::PriorBox, pd, 0) != 0)
        return -1;

    const ncnn::ParamDict base = pd;

    if (test_layer_param(ncnn::LayerType::PriorBox, base, 1, ncnn::Mat(0), 0)
            || test_layer_param(ncnn::LayerType::PriorBox, base, 2, ncnn::Mat(0), 0))
        return -1;

    {
        ncnn::ParamDict pd = base;
        pd.set(2, ncnn::Mat(0));
        pd.set(1, ncnn::Mat(0));
        if (test_layer_param(ncnn::LayerType::PriorBox, pd, 0) != 0)
            return -1;
    }

    {
        ncnn::ParamDict pd = base;
        pd.set(2, ncnn::Mat(0));
        pd.set(1, ncnn::Mat(0));
        pd.set(0, ncnn::Mat(0));
        if (test_layer_param(ncnn::LayerType::PriorBox, pd, -1) != 0)
            return -1;
    }

    ncnn::Mat missing_data(0);
    missing_data.w = 1;

    return 0
           || test_layer_param(ncnn::LayerType::PriorBox, base, 0, missing_data, -1)
           || test_layer_param(ncnn::LayerType::PriorBox, base, 1, missing_data, -1)
           || test_layer_param(ncnn::LayerType::PriorBox, base, 2, missing_data, -1)
           || test_layer_param(ncnn::LayerType::PriorBox, base, 1, sizes.range(0, 1), -1);
}

static int test_priorbox_load_param_serialized()
{
    TestParamDict pd;
#if NCNN_STRING
    if (pd.load_param("-23300=1,1.0 -23301=0 -23302=0") != 0)
        return -1;

    if (test_layer_param(ncnn::LayerType::PriorBox, pd, 0) != 0)
        return -1;
#endif

    // binary parameters use little-endian byte order
    const unsigned char binary[] = {
        0xfc, 0xa4, 0xff, 0xff,
        0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x80, 0x3f,
        0xfb, 0xa4, 0xff, 0xff,
        0x00, 0x00, 0x00, 0x00,
        0xfa, 0xa4, 0xff, 0xff,
        0x00, 0x00, 0x00, 0x00,
        0x17, 0xff, 0xff, 0xff
    };
    if (pd.load_param_bin(binary) != 0)
        return -1;

    return test_layer_param(ncnn::LayerType::PriorBox, pd, 0);
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_priorbox_caffe(72, 72, 512, 512, -233.f, -233.f, 0.f, 0, 0)
           || test_priorbox_caffe(19, 19, 300, 300, -233.f, -233.f, 0.5f, 0, 0)
           || test_priorbox_caffe(19, 19, 300, 300, -233.f, -233.f, 0.5f, 1, 0)
           || test_priorbox_caffe(19, 19, 300, 300, -233.f, -233.f, 0.5f, 0, 1)
           || test_priorbox_caffe(19, 19, 300, 300, -233.f, -233.f, 0.5f, 1, 1)
           || test_priorbox_caffe(10, 7, 128, 96, -233.f, -233.f, 0.5f, 1, 1)
           || test_priorbox_caffe(10, 7, 128, 96, 12.f, 14.f, 0.5f, 1, 1)
           || test_priorbox_caffe_multi(19, 19, 300, 300, 2, 2, 2, 0)
           || test_priorbox_caffe_multi(19, 19, 300, 300, 2, 2, 2, 1)
           || test_priorbox_caffe_multi(19, 19, 300, 300, 2, 0, 2, 0)
           || test_priorbox_caffe_multi(19, 19, 300, 300, 2, 0, 2, 1)
           || test_priorbox_caffe_multi(5, 7, 128, 96, 3, 3, 1, 0)
           || test_priorbox_caffe_multi(5, 7, 128, 96, 3, 0, 2, 0)
           || test_priorbox_caffe_multi(5, 7, 128, 96, 3, 0, 2, 1)
#if NCNN_VULKAN
           || test_priorbox_caffe_packed(19, 19, 300, 300, 2, 2, 2, 1)
           || test_priorbox_caffe_packed(5, 7, 128, 96, 3, 3, 1, 0)
           || test_priorbox_caffe_packed(5, 7, 128, 96, 3, 0, 2, 1)
#endif // NCNN_VULKAN
           || test_priorbox_mxnet()
#if NCNN_VALIDATION
           || test_priorbox_load_param()
           || test_priorbox_load_param_serialized()
#endif // NCNN_VALIDATION
           ;
}
