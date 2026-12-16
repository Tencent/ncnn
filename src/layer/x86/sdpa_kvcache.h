// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static int sdpa_kvcache(const Mat& query, const Mat& past_key, const Mat& past_value, const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, const Mat& attn_mask, Mat& top_blob, float scale, const Option& opt)
{
    const int past_seqlen = past_key.empty() ? 0 : past_key.h;
    const int dst_seqlen = past_seqlen + cur_key.h;
#if __AVX512F__
    const int panel_width = 16;
#elif __AVX__
    const int panel_width = 8;
#elif __SSE2__
    const int panel_width = 4;
#else
    const int panel_width = 2;
#endif

    int ret = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, cur_key.c, cur_key.w, cur_key.elemsize, 1, opt, panel_width);
    if (ret != 0)
        return ret;

    ret = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, cur_value.c, cur_value.w, cur_value.elemsize, 1, opt, panel_width);
    if (ret != 0)
        return ret;

    const int num_kv_heads = cur_key.c;
    const int first_panel = past_seqlen / panel_width;
    const int num_panels = (past_seqlen % panel_width + cur_key.h + panel_width - 1) / panel_width;
    if (cur_key.h < panel_width)
    {
        // append a short chunk without starting an omp team
        for (int i = 0; i < cur_key.h; i++)
        {
            sdpa_append_kvcache_token(cur_key, cur_value, cached_key, cached_value, i, past_seqlen + i, panel_width);
        }
    }
    else
    {
        const int num_panel_tasks = std::min(num_panels, std::max(1, (opt.num_threads + num_kv_heads - 1) / num_kv_heads));
        const int num_tasks = num_kv_heads * num_panel_tasks;
        const int nT = sdpa_get_num_threads(opt.num_threads, num_tasks);

        #pragma omp parallel for num_threads(nT)
        for (int task_id = 0; task_id < num_tasks; task_id++)
        {
            const int g = task_id / num_panel_tasks;
            const int panel_task_id = task_id % num_panel_tasks;
            const int panel_begin_id = panel_task_id * num_panels / num_panel_tasks;
            const int panel_end_id = (panel_task_id + 1) * num_panels / num_panel_tasks;
            const Mat key_head = cur_key.channel(g);
            const Mat value_head = cur_value.channel(g);
            Mat packed_key_head = cached_key.channel(g);
            Mat packed_value_head = cached_value.channel(g);

            for (int panel_offset = panel_begin_id; panel_offset < panel_end_id; panel_offset++)
            {
                const int panel_id = first_panel + panel_offset;
                const int panel_begin = panel_id * panel_width;
                const int n_begin = std::max(past_seqlen, panel_begin);
                const int n_end = std::min(dst_seqlen, panel_begin + panel_width);
                Mat packed_key_tile(cur_key.w * panel_width, (float*)packed_key_head + (size_t)panel_id * cur_key.w * panel_width, 4u);
                Mat packed_value_tile(cur_value.w * panel_width, (float*)packed_value_head + (size_t)panel_id * cur_value.w * panel_width, 4u);

                sdpa_pack_key_tile(key_head, packed_key_tile, n_begin - past_seqlen, n_begin - panel_begin, n_end - n_begin);
                sdpa_pack_value_tile(value_head, packed_value_tile, n_begin - past_seqlen, n_begin - panel_begin, n_end - n_begin);
            }
        }
    }

    if (query.h == 1)
        return sdpa_decode_kvcache(query, cached_key, cached_value, attn_mask, top_blob, scale, opt);

    return sdpa_prefill_packed(query, cached_key, cached_value, attn_mask, top_blob, scale, opt);
}

#if NCNN_BF16
static int sdpa_kvcache_bf16s(const Mat& query, const Mat& past_key, const Mat& past_value, const Mat& cur_key, const Mat& cur_value, Mat& cached_key, Mat& cached_value, const Mat& attn_mask_blob, Mat& top_blob, float scale, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_AVX512BF16 && __AVX512F__ && !__AVX512BF16__
    if (ncnn::cpu_support_x86_avx512_bf16())
        return sdpa_kvcache_bf16s_avx512bf16(query, past_key, past_value, cur_key, cur_value, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVXNECONVERT && __AVX__ && !__AVX512F__ && !__AVXNECONVERT__
    if (ncnn::cpu_support_x86_avx_ne_convert())
        return sdpa_kvcache_bf16s_avxneconvert(query, past_key, past_value, cur_key, cur_value, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
#endif

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__AVX512BF16__
    if (ncnn::cpu_support_x86_avx2())
        return sdpa_kvcache_bf16s_avx2(query, past_key, past_value, cur_key, cur_value, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);
#endif

    const int past_seqlen = past_key.empty() ? 0 : past_key.h;
    const int dst_seqlen = past_seqlen + cur_key.h;
#if __AVX512F__
    const int panel_width = 16;
#elif __AVX__
    const int panel_width = 8;
#elif __SSE2__
    const int panel_width = 4;
#else
    const int panel_width = 2;
#endif

    int ret = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, cur_key.c, cur_key.w, cur_key.elemsize, 1, opt, panel_width);
    if (ret != 0)
        return ret;

    ret = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, cur_value.c, cur_value.w, cur_value.elemsize, 1, opt, panel_width);
    if (ret != 0)
        return ret;

    const int num_kv_heads = cur_key.c;
    const int first_panel = past_seqlen / panel_width;
    const int num_panels = (past_seqlen % panel_width + cur_key.h + panel_width - 1) / panel_width;
    if (cur_key.h < panel_width)
    {
        // append a short chunk without starting an omp team
        for (int i = 0; i < cur_key.h; i++)
        {
            sdpa_append_kvcache_token_bf16s(cur_key, cur_value, cached_key, cached_value, i, past_seqlen + i, panel_width);
        }
    }
    else
    {
        const int num_panel_tasks = std::min(num_panels, std::max(1, (opt.num_threads + num_kv_heads - 1) / num_kv_heads));
        const int num_tasks = num_kv_heads * num_panel_tasks;
        const int nT = sdpa_get_num_threads(opt.num_threads, num_tasks);

        #pragma omp parallel for num_threads(nT)
        for (int task_id = 0; task_id < num_tasks; task_id++)
        {
            const int g = task_id / num_panel_tasks;
            const int panel_task_id = task_id % num_panel_tasks;
            const int panel_begin_id = panel_task_id * num_panels / num_panel_tasks;
            const int panel_end_id = (panel_task_id + 1) * num_panels / num_panel_tasks;
            const Mat key_head = cur_key.channel(g);
            const Mat value_head = cur_value.channel(g);
            Mat packed_key_head = cached_key.channel(g);
            Mat packed_value_head = cached_value.channel(g);

            for (int panel_offset = panel_begin_id; panel_offset < panel_end_id; panel_offset++)
            {
                const int panel_id = first_panel + panel_offset;
                const int panel_begin = panel_id * panel_width;
                const int n_begin = std::max(past_seqlen, panel_begin);
                const int n_end = std::min(dst_seqlen, panel_begin + panel_width);
                Mat packed_key_tile(cur_key.w * panel_width, (unsigned short*)packed_key_head + (size_t)panel_id * cur_key.w * panel_width, 2u);
                Mat packed_value_tile(cur_value.w * panel_width, (unsigned short*)packed_value_head + (size_t)panel_id * cur_value.w * panel_width, 2u);
                sdpa_pack_key_tile_bf16s(key_head, packed_key_tile, n_begin - past_seqlen, n_begin - panel_begin, n_end - n_begin);
                sdpa_pack_value_tile_bf16s(value_head, packed_value_tile, n_begin - past_seqlen, n_begin - panel_begin, n_end - n_begin);
            }
        }
    }

    if (query.h == 1)
        return sdpa_decode_kvcache_bf16s(query, cached_key, cached_value, attn_mask_blob, top_blob, scale, opt);

    return sdpa_prefill_packed_bf16s(query, cached_key, cached_value, Mat(), attn_mask_blob, top_blob, scale, opt);
}
#endif // NCNN_BF16
