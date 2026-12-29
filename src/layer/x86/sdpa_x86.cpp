// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_x86.h"

#include <float.h>
#include <limits.h>

#if __SSE2__
#include <emmintrin.h>
#include "sse_mathfun.h"
#if __AVX__
#include <immintrin.h>
#include "avx_mathfun.h"
#if __AVX512F__
#include "avx512_mathfun.h"
#endif // __AVX512F__
#endif // __AVX__
#endif // __SSE2__

#include "cpu.h"
#include "layer_type.h"
#include "x86_usability.h"

namespace ncnn {

#include "sdpa_prefill.h"
#include "sdpa_decode.h"
#if NCNN_BF16
#include "sdpa_prefill_bf16s.h"
#include "sdpa_decode_bf16s.h"
#endif // NCNN_BF16
#include "sdpa_kvcache.h"

SDPA_x86::SDPA_x86()
{
#if NCNN_BF16
    support_bf16_storage = true;
#endif

#if NCNN_INT8
    qk_gemm = 0;
    qkv_gemm = 0;
    qk_softmax = 0;
#endif
}

#if NCNN_INT8
int SDPA_x86::create_pipeline(const Option& _opt)
{
    if (!int8_scale_term)
        return 0;

    Option opt = _opt;
    opt.use_packing_layout = false;
    support_bf16_storage = false;

    {
        qk_softmax = ncnn::create_layer_cpu(ncnn::LayerType::Softmax);
        ncnn::ParamDict pd;
        pd.set(0, -1); // axis
        pd.set(1, 1);
        qk_softmax->load_param(pd);
        qk_softmax->load_model(ModelBinFromMatArray(0));
        qk_softmax->create_pipeline(opt);
    }

    // q * k^t
    if (scale != 0.f)
    {
        qk_gemm = ncnn::create_layer_cpu(ncnn::LayerType::Gemm);
        ncnn::ParamDict pd;

        pd.set(0, scale);               // alpha
        pd.set(1, 1.f / scale);         // beta
        pd.set(2, 0);                   // transA (Q: Seq x Embed)
        pd.set(3, 1);                   // transB (K: Seq x Embed -> K^T: Embed x Seq) => Q * K^T
        pd.set(4, 0);                   // constantA
        pd.set(5, 0);                   // constantB
        pd.set(6, attn_mask ? 0 : 1);   // constantC (if mask exists, use it)
        pd.set(7, 0);                   // M
        pd.set(8, 0);                   // N
        pd.set(9, 0);                   // K
        pd.set(10, attn_mask ? 3 : -1); // constant_broadcast_type_C (MxN)
        pd.set(11, 0);                  // output_N1M
        pd.set(12, 1);                  // output_elempack
        pd.set(13, 1);                  // output_elemtype = fp32
        pd.set(18, int8_scale_term);
        qk_gemm->load_param(pd);
        qk_gemm->load_model(ModelBinFromMatArray(0));
        Option opt1 = opt;
        opt1.num_threads = 1;
        qk_gemm->create_pipeline(opt1);
    }

    // attn * v
    {
        qkv_gemm = ncnn::create_layer_cpu(ncnn::LayerType::Gemm);
        ncnn::ParamDict pd;
        pd.set(0, 1.f); // alpha
        pd.set(1, 1.f); // beta
        pd.set(2, 0);   // transA (Attn: Seq x Seq)
        pd.set(3, 0);   // transB (V: Seq x Embed) => Attn * V
        pd.set(4, 0);   // constantA
        pd.set(5, 0);   // constantB
        pd.set(6, 1);   // constantC (None)
        pd.set(7, 0);   // M
        pd.set(8, 0);   // N
        pd.set(9, 0);   // K
        pd.set(10, -1); // constant_broadcast_type_C
        pd.set(11, 0);  // output_N1M
        pd.set(12, 1);  // output_elempack
        pd.set(13, 1);  // output_elemtype = fp32
        pd.set(14, 0);  // output_transpose
        pd.set(18, int8_scale_term);
        qkv_gemm->load_param(pd);
        qkv_gemm->load_model(ModelBinFromMatArray(0));
        Option opt1 = opt;
        opt1.num_threads = 1;
        qkv_gemm->create_pipeline(opt1);
    }

    return 0;
}

int SDPA_x86::destroy_pipeline(const Option& _opt)
{
    Option opt = _opt;
    if (int8_scale_term)
        opt.use_packing_layout = false;

    if (qk_softmax)
    {
        qk_softmax->destroy_pipeline(opt);
        delete qk_softmax;
        qk_softmax = 0;
    }

    if (qk_gemm)
    {
        qk_gemm->destroy_pipeline(opt);
        delete qk_gemm;
        qk_gemm = 0;
    }

    if (qkv_gemm)
    {
        qkv_gemm->destroy_pipeline(opt);
        delete qkv_gemm;
        qkv_gemm = 0;
    }

    return 0;
}
#endif // NCNN_INT8

int SDPA_x86::create_or_grow_kvcache_packed(const Mat& cache, Mat& new_cache, const Mat& cur, int new_seqlen, const Option& opt) const
{
    if (!cache.empty() && (cache.w != cur.w || cache.c != cur.c || cache.elemsize != cur.elemsize))
        return -1;

    const int NR = sdpa_get_panel_width();
    Allocator* allocator = opt.kvcache_allocator;
    const bool reuse = !cache.empty() && cache.allocator == allocator;
    const int current_capacity = reuse ? (int)(cache.cstep / cache.w) / NR * NR : 0;
    if (reuse && new_seqlen <= current_capacity)
    {
        new_cache = cache;
        new_cache.h = new_seqlen;
        return 0;
    }

    const size_t capacity = alignSize(kvcache_capacity(current_capacity, new_seqlen, opt.kvcache_max_seqlen_hint), NR);
    if (capacity > INT_MAX)
        return -100;

    Mat m(cur.w, (int)capacity, cur.c, cur.elemsize, 1, allocator);
    if (m.empty())
        return -100;

    m.h = new_seqlen;

    if (!cache.empty())
    {
        // copy the last panel in full even when only part of it is used
        const size_t size = alignSize(cache.h, NR) * cache.w;
        if (size > cache.cstep)
            return -1;

        for (int q = 0; q < cache.c; q++)
        {
            memcpy(m.channel(q), cache.channel(q), size * cache.elemsize);
        }
    }

    new_cache = m;

    return 0;
}

int SDPA_x86::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& _opt) const
{
#if NCNN_BATCH
    if (kv_cache && bottom_blobs[0].n > 1)
        return -1;
#endif // NCNN_BATCH

#if NCNN_INT8
    Option opt = _opt;
    if (int8_scale_term)
        opt.use_packing_layout = false;
#else
    const Option& opt = _opt;
#endif

    const Mat& query = bottom_blobs[0];
    const Mat& cur_key = bottom_blobs[1];
    const Mat& cur_value = bottom_blobs[2];
    Mat attn_mask_blob = attn_mask ? bottom_blobs[3] : Mat();
    const Mat& past_key = kv_cache ? bottom_blobs[attn_mask ? 4 : 3] : Mat();
    const Mat& past_value = kv_cache ? bottom_blobs[attn_mask ? 5 : 4] : Mat();

    const int embed_dim = query.w;
    const int src_seqlen = query.h;
    const int num_heads = query.c;
    const int cur_seqlen = cur_key.h;
    const int num_group = cur_key.c;
    const int out_embed_dim = cur_value.w;
    const int past_seqlen = kv_cache ? past_key.h : 0;
    const int dst_seqlen = past_seqlen + cur_seqlen;

    const bool packed_kv = kv_cache && opt.use_packing_layout;

    if (kv_cache)
    {
        Mat& cached_key = top_blobs[1];
        Mat& cached_value = top_blobs[2];

        if (packed_kv)
        {
            int retk = create_or_grow_kvcache_packed(past_key, cached_key, cur_key, dst_seqlen, opt);
            if (retk != 0)
                return retk;

            int retv = create_or_grow_kvcache_packed(past_value, cached_value, cur_value, dst_seqlen, opt);
            if (retv != 0)
                return retv;
        }
        else
        {
            int retk = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, num_group, embed_dim, cur_key.elemsize, 1, opt);
            if (retk != 0)
                return retk;

            int retv = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, num_group, out_embed_dim, cur_value.elemsize, 1, opt);
            if (retv != 0)
                return retv;

            append_kvcache_linear(cur_key, cur_value, cached_key, cached_value, past_seqlen, opt);
        }
    }

    Mat& top_blob = top_blobs[0];
    top_blob.create(out_embed_dim, src_seqlen, num_heads, 4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    const Mat& key = kv_cache ? top_blobs[1] : cur_key;
    const Mat& value = kv_cache ? top_blobs[2] : cur_value;

#if NCNN_INT8
    if (int8_scale_term)
        return forward_int8(query, key, value, attn_mask_blob, top_blob, opt);
#endif

    // a uniform offset across keys cancels in softmax
    if (attn_mask_blob.w == 1 || (attn_mask_blob.dims == 1 && attn_mask_blob.w != dst_seqlen))
        attn_mask_blob.release();

    const float _scale = scale == 0.f ? 1.f / sqrtf(embed_dim) : scale;

    // avoid repacking the linear history for short verification chunks
    const bool decode = src_seqlen == 1 || (past_seqlen > 0 && src_seqlen <= 4);

#if NCNN_BF16
    if (opt.use_bf16_storage && query.elembits() == 16)
    {
        if (packed_kv)
            return sdpa_kvcache_bf16s(query, cur_key, cur_value, top_blobs[1], top_blobs[2], attn_mask_blob, top_blob, _scale, opt);

        if (decode)
            return sdpa_decode_bf16s(query, key, value, attn_mask_blob, top_blob, _scale, opt);

        return sdpa_prefill_bf16s(query, key, value, attn_mask_blob, top_blob, _scale, opt);
    }
#endif // NCNN_BF16

    if (packed_kv)
        return sdpa_kvcache(query, cur_key, cur_value, top_blobs[1], top_blobs[2], attn_mask_blob, top_blob, _scale, opt);

    if (decode)
        return sdpa_decode(query, key, value, attn_mask_blob, top_blob, _scale, opt);

    return sdpa_prefill(query, key, value, attn_mask_blob, top_blob, _scale, opt);
}

#if NCNN_INT8
int SDPA_x86::forward_int8(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, const Option& opt) const
{
    const int embed_dim = query.w;
    const int src_seqlen = query.h;
    const int dst_seqlen = key.h;
    const int num_heads = query.c;
    const int num_heads_per_group = num_heads / key.c;

    Mat qk_cross(dst_seqlen, src_seqlen, num_heads, 4u, opt.workspace_allocator);
    if (qk_cross.empty())
        return -100;

    std::vector<int> retqks(num_heads);

    // compute the scale from the head dimension
    Layer* _qk_gemm = qk_gemm;
    if (scale == 0.f)
    {
        float _scale = 1.f / sqrt(embed_dim);

        _qk_gemm = ncnn::create_layer_cpu(ncnn::LayerType::Gemm);
        ncnn::ParamDict pd;

        pd.set(0, _scale);              // alpha
        pd.set(1, 1.f / _scale);        // beta
        pd.set(2, 0);                   // transA (Q: Seq x Embed)
        pd.set(3, 1);                   // transB (K: Seq x Embed -> K^T: Embed x Seq) => Q * K^T
        pd.set(4, 0);                   // constantA
        pd.set(5, 0);                   // constantB
        pd.set(6, attn_mask ? 0 : 1);   // constantC (if mask exists, use it)
        pd.set(7, 0);                   // M
        pd.set(8, 0);                   // N
        pd.set(9, 0);                   // K
        pd.set(10, attn_mask ? 3 : -1); // constant_broadcast_type_C (MxN)
        pd.set(11, 0);                  // output_N1M
        pd.set(12, 1);                  // output_elempack
        pd.set(13, 1);                  // output_elemtype = fp32
        pd.set(18, int8_scale_term);
        _qk_gemm->load_param(pd);
        _qk_gemm->load_model(ModelBinFromMatArray(0));

        Option opt1 = opt;
        opt1.num_threads = 1;
        _qk_gemm->create_pipeline(opt1);
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int i = 0; i < num_heads; i++)
    {
        // q * k^t
        std::vector<Mat> qk_bottom_blobs;
        qk_bottom_blobs.push_back(query.channel(i));
        qk_bottom_blobs.push_back(key.channel(i / num_heads_per_group));

        if (attn_mask)
        {
            // select the mask for this head
            Mat maskm = attn_mask_blob;
            if (maskm.dims == 3)
            {
                maskm = maskm.channel(maskm.c > 1 ? i : 0);
            }
            qk_bottom_blobs.push_back(maskm);
        }

        std::vector<Mat> qk_top_blobs(1);
        qk_top_blobs[0] = qk_cross.channel(i);

        Option opt1 = opt;
        opt1.num_threads = 1;
        opt1.blob_allocator = qk_cross.allocator;
        retqks[i] = _qk_gemm->forward(qk_bottom_blobs, qk_top_blobs, opt1);
    }

    if (scale == 0.f)
    {
        Option opt1 = opt;
        opt1.num_threads = 1;
        _qk_gemm->destroy_pipeline(opt1);

        delete _qk_gemm;
        _qk_gemm = 0;
    }

    for (int i = 0; i < num_heads; i++)
    {
        if (retqks[i] != 0)
            return retqks[i];
    }

    // softmax
    int retqk = qk_softmax->forward_inplace(qk_cross, opt);
    if (retqk != 0)
        return retqk;

    // attn * v
    std::vector<int> retqkvs(num_heads);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int i = 0; i < num_heads; i++)
    {
        std::vector<Mat> qkv_bottom_blobs(2);
        qkv_bottom_blobs[0] = qk_cross.channel(i);
        qkv_bottom_blobs[1] = value.channel(i / num_heads_per_group);

        std::vector<Mat> qkv_top_blobs(1);
        qkv_top_blobs[0] = top_blob.channel(i);

        Option opt1 = opt;
        opt1.num_threads = 1;
        retqkvs[i] = qkv_gemm->forward(qkv_bottom_blobs, qkv_top_blobs, opt1);
    }

    for (int i = 0; i < num_heads; i++)
    {
        if (retqkvs[i] != 0)
            return retqkvs[i];
    }

    return 0;
}
#endif // NCNN_INT8

} // namespace ncnn
