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
    // limit simpleomp threads to active tasks
    return std::min(std::max(num_threads, 1), num_tasks);
#else
    // keep the full team for the next parallel region
    (void)num_tasks;
    return std::max(num_threads, 1);
#endif
}

static inline void sdpa_append_kvcache_head(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int q, int past_seqlen)
{
    Mat key_head = cached_key.channel(q);
    Mat value_head = cached_value.channel(q);
    memcpy(key_head.row<unsigned char>(past_seqlen), cur_key.channel(q), (size_t)cur_key.w * cur_key.h * cur_key.elemsize);
    memcpy(value_head.row<unsigned char>(past_seqlen), cur_value.channel(q), (size_t)cur_value.w * cur_value.h * cur_value.elemsize);
}

static inline void sdpa_append_kvcache_linear(const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, int past_seqlen, const Option& opt)
{
    const int num_kv_heads = cur_key.c;
    if (cur_key.h < 4 || num_kv_heads == 1 || opt.num_threads == 1)
    {
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
    else
    {
        const int nT = sdpa_get_num_threads(opt.num_threads, num_kv_heads);
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < num_kv_heads; q++)
        {
            sdpa_append_kvcache_head(cur_key, cur_value, cached_key, cached_value, q, past_seqlen);
        }
    }
}

} // namespace ncnn

#endif // LAYER_SDPA_H
