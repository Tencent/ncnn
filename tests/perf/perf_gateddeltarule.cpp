// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_gateddeltarule(int k, int v, int kh, int vh, int len)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);

    std::vector<ncnn::Mat> inputs(6);
    inputs[0] = PerfMat(k, len, kh);
    inputs[1] = PerfMat(k, len, kh);
    inputs[2] = PerfMat(v, len, vh);
    inputs[3] = PerfMat(vh, len, -0.1f);
    inputs[4] = PerfMat(vh, len, 0.5f);
    inputs[5] = PerfMat(v, k, vh);

    perf_layer("GatedDeltaRule", pd, std::vector<ncnn::Mat>(), inputs, 2,
               "k=%d v=%d key_heads=%d value_heads=%d seqlen=%d", k, v, kh, vh, len);
}

int main()
{
    perf_gateddeltarule(64, 64, 8, 8, 1);
    perf_gateddeltarule(128, 128, 16, 16, 1);
    perf_gateddeltarule(128, 128, 16, 16, 128);
    perf_gateddeltarule(128, 128, 16, 32, 1);
    perf_gateddeltarule(128, 128, 16, 32, 16);
    perf_gateddeltarule(128, 128, 16, 32, 128);

    return 0;
}
