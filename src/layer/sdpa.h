// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_SDPA_H
#define LAYER_SDPA_H

#include "layer.h"
#include "kvcache.h"

namespace ncnn {

class SDPA : public Layer
{
public:
    SDPA();

    virtual int load_param(const ParamDict& pd);

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

#if NCNN_INT8
protected:
    int forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
#endif

public:
    int attn_mask;
    float scale;
    int kv_cache;

    int int8_scale_term;
};

static inline int sdpa_get_num_threads(int num_threads, int num_tasks)
{
#if NCNN_SIMPLEOMP
    // simpleomp keeps a fixed pool, a smaller team only wakes fewer threads
    return std::min(std::max(num_threads, 1), num_tasks);
#else
    // keep the full team for the next parallel region
    (void)num_tasks;
    return std::max(num_threads, 1);
#endif
}

} // namespace ncnn

#endif // LAYER_SDPA_H
