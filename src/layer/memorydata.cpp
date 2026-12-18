// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata.h"

#include <limits.h>

namespace ncnn {

MemoryData::MemoryData()
{
    one_blob_only = false;
    support_inplace = false;
}

int MemoryData::load_param(const ParamDict& pd)
{
    w = pd.get(0, 0);
    h = pd.get(1, 0);
    d = pd.get(11, 0);
    c = pd.get(2, 0);
    load_type = pd.get(21, 1);

#if NCNN_VALIDATION
    if (w < 0 || h < 0 || d < 0 || c < 0)
        return -1;

    // ModelBin::load() computes the element count with 32-bit int arithmetic.
    // Zero means the dimension is unset, so ignore it and check the remaining product for overflow.
    long long total_size = 1;
    const int dims[4] = {w, h, d, c};
    for (int i = 0; i < 4; i++)
    {
        if (dims[i] == 0)
            continue;
        if (total_size > INT_MAX / dims[i])
            return -1;
        total_size *= dims[i];
    }
#endif // NCNN_VALIDATION

    return 0;
}

int MemoryData::load_model(const ModelBin& mb)
{
    if (d != 0)
    {
        data = mb.load(w, h, d, c, load_type);
    }
    else if (c != 0)
    {
        data = mb.load(w, h, c, load_type);
    }
    else if (h != 0)
    {
        data = mb.load(w, h, load_type);
    }
    else if (w != 0)
    {
        data = mb.load(w, load_type);
    }
    else // 0 0 0
    {
        data.create(1);
    }
    if (data.empty())
        return -100;

    return 0;
}

int MemoryData::forward(const std::vector<Mat>& /*bottom_blobs*/, std::vector<Mat>& top_blobs, const Option& opt) const
{
    Mat& top_blob = top_blobs[0];

    top_blob = data.clone(opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    return 0;
}

} // namespace ncnn
