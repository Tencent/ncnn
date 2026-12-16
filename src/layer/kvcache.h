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
static inline int create_or_grow_kvcache(const Mat& cache, Mat& new_cache, int new_seqlen, int num_kv_head, int head_dim, size_t elemsize, int elempack, const Option& opt, int panel_width = 1)
{
    if (!cache.empty())
    {
        // cross attention can reuse projections without a current key or value
        if (elemsize == 0)
            elemsize = cache.elemsize;

        if (cache.w != head_dim || cache.c != num_kv_head || cache.elemsize != elemsize)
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

    Mat m(head_dim, capacity, num_kv_head, elemsize, elempack, allocator);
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

} // namespace ncnn

#endif // LAYER_KVCACHE_H
