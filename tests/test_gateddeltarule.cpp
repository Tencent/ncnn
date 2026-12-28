// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <string.h>

static std::vector<ncnn::Mat> make_inputs(int k, int v, int kh, int vh, int len, bool initial)
{
    std::vector<ncnn::Mat> a(initial ? 6 : 5);
    a[0] = RandomMat(k, len, kh, -0.2f, 0.2f);
    a[1] = RandomMat(k, len, kh, -0.2f, 0.2f);
    a[2] = RandomMat(v, len, vh);
    a[3] = RandomMat(vh, len, -1.f, 0.f);
    a[4] = RandomMat(vh, len, 0.f, 1.f);
    if (initial)
        a[5] = RandomMat(v, k, vh);
    return a;
}

static int test_gateddeltarule(int k, int v, int kh, int vh, int len, bool initial, int outputs, int norm)
{
    ncnn::ParamDict pd;
    pd.set(0, norm);
    std::vector<ncnn::Mat> a = make_inputs(k, v, kh, vh, len, initial);
    int ret = test_layer("GatedDeltaRule", pd, std::vector<ncnn::Mat>(), a, outputs, 0.0001f, TEST_LAYER_ENABLE_THREADING);
    if (ret != 0)
        fprintf(stderr, "GatedDeltaRule failed k=%d v=%d kh=%d vh=%d len=%d initial=%d outputs=%d norm=%d\n", k, v, kh, vh, len, initial, outputs, norm);
    return ret;
}

static int test_recurrence(ncnn::Layer* op, const ncnn::Option& opt)
{
    // One key component. The decayed state is 1, the correction is
    // (5 - 1) * 0.25 = 1, and the updated state is 2.
    std::vector<ncnn::Mat> a = make_inputs(1, 16, 1, 1, 1, true);
    a[0].fill(3.f);
    a[1].fill(1.f);
    a[2].fill(5.f);
    a[3].fill(logf(0.5f));
    a[4].fill(0.25f);
    a[5].fill(2.f);
    std::vector<ncnn::Mat> y(2);
    if (op->forward(a, y, opt))
        return -1;
    for (int i = 0; i < 16; i++)
        if (!NearlyEqual(y[0][i], 6.f, 1e-6f) || !NearlyEqual(y[1][i], 2.f, 1e-6f))
            return -1;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    if (op->load_param(pd))
        return -1;

    // Two consecutive value heads share each key. At t=1 the update
    // gate is zero, so only half of the previous state remains.
    a = make_inputs(2, 16, 2, 4, 2, false);
    a[0].fill(0.f);
    a[1].fill(0.f);
    for (int h = 0; h < 2; h++)
    {
        for (int t = 0; t < 2; t++)
        {
            a[0].channel(h).row(t)[0] = h == 0 ? 3.f : -3.f;
            a[1].channel(h).row(t)[0] = 4.f;
        }
    }
    a[2].fill(2.f);
    a[3].fill(logf(0.5f));
    a[4].fill(0.f);
    for (int h = 0; h < 4; h++)
        a[4].row(0)[h] = 0.25f * (h + 1);
    if (op->forward(a, y, opt))
        return -1;
    for (int h = 0; h < 4; h++)
    {
        const float expected = (h < 2 ? 1.f : -1.f) * 0.5f * (h + 1) / sqrtf(2.f);
        for (int j = 0; j < 16; j++)
        {
            if (!NearlyEqual(y[0].channel(h).row(0)[j], expected, 1e-5f)
                || !NearlyEqual(y[0].channel(h).row(1)[j], 0.5f * expected, 1e-5f))
                return -1;
        }
    }

    // Prefill followed by a single decode step must match one full pass.
    a = make_inputs(7, 32, 2, 6, 5, true);
    a[0].channel(0).row_range(0, 1).fill(0.f);
    a[1].channel(1).row_range(2, 1).fill(0.f);
    const ncnn::Mat saved = a[5].clone();
    if (op->forward(a, y, opt) || CompareMat(saved, a[5], 0.f))
        return -1;

    std::vector<ncnn::Mat> part(6);
    part[5] = a[5];
    for (int start = 0; start < 5; start += 4)
    {
        const int len = start == 0 ? 4 : 1;
        for (int i = 0; i < 3; i++)
        {
            part[i].create(a[i].w, len, a[i].c);
            for (int h = 0; h < a[i].c; h++)
                memcpy(part[i].channel(h), a[i].channel(h).row(start), (size_t)len * a[i].w * sizeof(float));
        }
        part[3] = a[3].row_range(start, len);
        part[4] = a[4].row_range(start, len);
        std::vector<ncnn::Mat> step(2);
        if (op->forward(part, step, opt))
            return -1;
        for (int h = 0; h < a[2].c; h++)
            if (CompareMat(step[0].channel(h), y[0].channel(h).row_range(start, len), 1e-5f))
                return -1;
        part[5] = step[1];
    }
    if (CompareMat(part[5], y[1], 1e-5f))
        return -1;

    // Reuse the output vector when feeding back its previous state.
    a[5] = y[1];
    const ncnn::Mat previous = a[5].clone();
    if (op->forward(a, y, opt))
        return -1;
    return CompareMat(previous, a[5], 0.f);
}

static int test_fp16(ncnn::Layer* op, ncnn::Option opt)
{
    if (!op->support_fp16_storage)
        return 0;

    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = false;
    // Streaming decode, partial prefill tile, and two full prefill tiles.
    const int widths[] = {64, 17, 64};
    const int lengths[] = {1, 65, 16};
    for (int i = 0; i < 3; i++)
    {
        std::vector<ncnn::Mat> a = make_inputs(32, widths[i], 2, 4, lengths[i], true);
        std::vector<ncnn::Mat> half(a.size());
        for (size_t j = 0; j < a.size(); j++)
        {
            ncnn::cast_float32_to_float16(a[j], half[j], opt);
            ncnn::cast_float16_to_float32(half[j], a[j], opt);
        }
        std::vector<ncnn::Mat> expected(2);
        std::vector<ncnn::Mat> actual(2);
        if (op->forward(a, expected, opt) || op->forward(half, actual, opt))
            return -1;
        for (int j = 0; j < 2; j++)
        {
            if (actual[j].elemsize != 2u)
                return -1;
            ncnn::Mat rounded;
            ncnn::cast_float16_to_float32(actual[j], rounded, opt);
            if (CompareMat(expected[j], rounded, 0.001f))
                return -1;
        }
        half[5] = a[5];
        if (op->forward(half, actual, opt) == 0)
            return -1;
    }
    return 0;
}

static int test_invalid(ncnn::Layer* op, const ncnn::Option& opt)
{
    std::vector<ncnn::Mat> a = make_inputs(8, 16, 2, 3, 2, true);
    std::vector<ncnn::Mat> y(2);
    if (op->forward(a, y, opt) == 0)
        return -1;
    a = make_inputs(8, 16, 2, 4, 2, true);
    a[5] = RandomMat(8, 16, 4);
    if (op->forward(a, y, opt) == 0)
        return -1;
    a.pop_back();
    a[3] = RandomMat(2, 4);
    if (op->forward(a, y, opt) == 0)
        return -1;
    a.pop_back();
    if (op->forward(a, y, opt) == 0)
        return -1;
    ncnn::ParamDict pd;
    pd.set(0, 2);
    if (op->load_param(pd) == 0)
        return -1;
    return 0;
}

int main()
{
    SRAND(7767517);
    ncnn::Layer* op = ncnn::create_layer_cpu("GatedDeltaRule");
    if (!op)
        return -1;

    ncnn::Option opt;
    opt.num_threads = 2;
    ncnn::ParamDict pd;
    int ret = op->load_param(pd) || test_recurrence(op, opt) || test_fp16(op, opt) || test_invalid(op, opt);
    delete op;

    return ret
           || test_gateddeltarule(5, 7, 1, 1, 3, false, 1, 0)
           || test_gateddeltarule(7, 16, 2, 6, 17, false, 2, 1)
           || test_gateddeltarule(16, 32, 2, 2, 9, true, 1, 0)
           || test_gateddeltarule(32, 48, 2, 4, 65, true, 2, 1)
           || test_gateddeltarule(128, 128, 2, 4, 32, false, 2, 1)
           || test_gateddeltarule(128, 128, 2, 4, 1, true, 2, 1)
           || test_layer_oom("GatedDeltaRule", pd, std::vector<ncnn::Mat>(), make_inputs(8, 16, 1, 2, 2, false), 1)
           || test_layer_oom("GatedDeltaRule", pd, std::vector<ncnn::Mat>(), make_inputs(8, 16, 1, 2, 2, true), 2);
}
