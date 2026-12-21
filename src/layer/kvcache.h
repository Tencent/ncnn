// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_KVCACHE_H
#define LAYER_KVCACHE_H

#include "mat.h"
#include "option.h"

#include <limits.h>

namespace ncnn {

static inline int kvcache_capacity(int current_capacity, int new_seqlen, int max_seqlen_hint)
{
    if (current_capacity == 0 && max_seqlen_hint >= new_seqlen && max_seqlen_hint > 0)
        return max_seqlen_hint;

    int capacity = current_capacity > new_seqlen ? current_capacity : new_seqlen;
    int reserve;
    if (current_capacity == 0)
    {
        reserve = capacity < 16 ? 16 - capacity : capacity;
        if (reserve > 256)
            reserve = 256;
    }
    else
    {
        reserve = capacity / 2;
        if (reserve < 16)
            reserve = 16;
    }

    return capacity <= INT_MAX - reserve ? capacity + reserve : capacity;
}

// h is the logical length, cstep includes the reserved rows of each head
static inline int create_or_grow_kvcache(const Mat& cache, Mat& new_cache, int new_seqlen, int num_kv_heads, int head_dim, size_t elemsize, int elempack, const Option& opt, int panel_width = 1)
{
    if (!cache.empty())
    {
        // cross attention can reuse projections without a current key or value
        if (elemsize == 0)
            elemsize = cache.elemsize;

        if (cache.w != head_dim || cache.c != num_kv_heads || cache.elemsize != elemsize)
            return -1;
    }

    Allocator* allocator = opt.kvcache_allocator;
    const bool reuse = !cache.empty() && cache.allocator == allocator;
    const int current_capacity = reuse ? (int)(cache.cstep / cache.w / panel_width * panel_width) : 0;
    if (reuse && new_seqlen <= current_capacity)
    {
        new_cache = cache;
        new_cache.h = new_seqlen;
        return 0;
    }

    int capacity = kvcache_capacity(current_capacity, new_seqlen, opt.kvcache_max_seqlen_hint);
    if (panel_width > 1)
    {
        if (capacity > INT_MAX - (panel_width - 1))
            return -100;
        capacity = (capacity + panel_width - 1) / panel_width * panel_width;
    }

    Mat m(head_dim, capacity, num_kv_heads, elemsize, elempack, allocator);
    if (m.empty())
        return -100;

    m.h = new_seqlen;

    if (!cache.empty())
    {
        // a partial panel may have valid elements beyond the last logical row
        const size_t rows = ((size_t)cache.h + panel_width - 1) / panel_width * panel_width;
        if (rows * head_dim > cache.cstep)
            return -1;

        for (int q = 0; q < cache.c; q++)
        {
            memcpy(m.channel(q), cache.channel(q), rows * head_dim * elemsize);
        }
    }

    new_cache = m;

    return 0;
}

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

#endif // LAYER_KVCACHE_H
