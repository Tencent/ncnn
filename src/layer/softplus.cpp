// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "softplus.h"

namespace ncnn {

Softplus::Softplus()
{
    one_blob_only = true;
    support_inplace = true;
}

int Softplus::forward_inplace(Mat& bottom_top_blob, const Option& opt) const
{
    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int channels = bottom_top_blob.c;
    const int size = w * h * d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        float* ptr = bottom_top_blob.channel(q);
        for (int i = 0; i < size; i++)
        {
            if (ptr[i] <= 88.3762626647949f)
            {
                const float e = expf(ptr[i]);
                // below 1e-4 use the series, log1pf may be folded into logf(1 + e) under -ffast-math and lose the tail
                // below 2^-24 the e*e/2 correction is under half an fp32 ulp of e, return e directly so e*e never underflows
                ptr[i] = e < 5.96046448e-8f ? e : e < 1e-4f ? e + e * e * (-0.5f + e * (1.0f / 3.0f)) : log1pf(e);
            }
        }
    }

    return 0;
}

} // namespace ncnn
