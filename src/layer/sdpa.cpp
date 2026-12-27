// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa.h"

#include <float.h>
#include <limits.h>

#include "cpu.h"

namespace ncnn {

SDPA::SDPA()
{
}

int SDPA::load_param(const ParamDict& pd)
{
    attn_mask = pd.get(5, 0);
    scale = pd.get(6, 0.f);
    kv_cache = pd.get(7, 0);
    int8_scale_term = pd.get(18, 0);

    if (kv_cache)
        support_batch = true;

    return 0;
}

int SDPA::kvcache_capacity(int current_capacity, int new_seqlen, int max_seqlen_hint)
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

int SDPA::create_or_grow_kvcache(const Mat& cache, Mat& new_cache, int new_seqlen, int num_kv_head, int head_dim, size_t elemsize, int elempack, const Option& opt) const
{
    Allocator* allocator = opt.kvcache_allocator;
    const bool reuse = !cache.empty() && cache.allocator == allocator;
    const int current_capacity = reuse ? (int)(cache.cstep / cache.w) : 0;
    if (reuse)
    {
        if (new_seqlen <= current_capacity)
        {
            new_cache = cache;
            new_cache.h = new_seqlen;
            return 0;
        }
    }

    int capacity = kvcache_capacity(current_capacity, new_seqlen, opt.kvcache_max_seqlen_hint);

    Mat m;
    m.create(head_dim, capacity, num_kv_head, elemsize, elempack, allocator);
    if (m.empty())
        return -100;

    m.h = new_seqlen;

    if (!cache.empty())
    {
        const size_t valid_head_size = (size_t)cache.w * cache.h * cache.elemsize;
        for (int q = 0; q < cache.c; q++)
        {
            const unsigned char* src = (const unsigned char*)cache.data + cache.cstep * q * cache.elemsize;
            unsigned char* dst = (unsigned char*)m.data + m.cstep * q * m.elemsize;
            memcpy(dst, src, valid_head_size);
        }
    }

    new_cache = m;

    return 0;
}

// Compare the exact bit patterns even with fast-math. Finite biases such as
// -FLT_MAX are valid scores, even when they are the only visible key.
static bool sdpa_all_negative_infinity(const unsigned char* row, int size, size_t elemsize, bool bf16 = false)
{
    const unsigned int neg_inf32 = 0xff800000u;
    const unsigned short neg_inf16 = bf16 ? 0xff80u : 0xfc00u;
    const bool first = elemsize == 4u ? memcmp(row, &neg_inf32, 4) == 0 : memcmp(row, &neg_inf16, 2) == 0;
    return first && memcmp(row, row + elemsize, (size_t)(size - 1) * elemsize) == 0;
}

static void sdpa_softmax(Mat& scores)
{
    const int size = scores.w;
    for (int i = 0; i < scores.h; i++)
    {
        float* ptr = scores.row(i);
        float max = -FLT_MAX;
        for (int j = 0; j < size; j++)
        {
            max = std::max(max, ptr[j]);
        }

        // A query with no visible keys contributes zero.
        if (max == -FLT_MAX && sdpa_all_negative_infinity((const unsigned char*)ptr, size, sizeof(float)))
        {
            memset(ptr, 0, (size_t)size * sizeof(float));
            continue;
        }

        float sum = 0.f;
        for (int j = 0; j < size; j++)
        {
            ptr[j] = expf(ptr[j] - max);
            sum += ptr[j];
        }

        for (int j = 0; j < size; j++)
        {
            ptr[j] /= sum;
        }
    }
}

// GEMM-based SDPA uses the regular Softmax layer. Give it finite scores on
// fully masked rows, and remember which outputs to clear after multiplying by V.
// Clearing the weights earlier would give INT8 GEMM a zero quantization range.
void SDPA::prepare_masked_rows(Mat& scores, const Mat& mask, std::vector<int>& masked_rows)
{
    if (mask.empty())
        return;

    const size_t row_bytes = (size_t)scores.w * scores.elemsize;
    const bool bf16_mask = mask.elemsize == 2u && scores.elemsize == 4u;
    const bool same_shape = mask.w == scores.w && mask.h == scores.h && (mask.elemsize == scores.elemsize || bf16_mask);
    for (int q = 0; q < scores.c; q++)
    {
        Mat head = scores.channel(q);
        const Mat bias = mask.channel(mask.c > 1 ? q : 0);
        for (int i = 0; i < scores.h; i++)
        {
            unsigned char* row = head.row<unsigned char>(i);
            if (!sdpa_all_negative_infinity(row, scores.w, scores.elemsize))
                continue;

            // GEMM may overflow a finite bias (e.g. -FLT_MAX) when computing
            // mask / scale. At this magnitude the bias dominates the logits.
            if (same_shape && !sdpa_all_negative_infinity(bias.row<const unsigned char>(i), bias.w, bias.elemsize, bf16_mask))
            {
                if (bf16_mask)
                {
                    const unsigned short* src = bias.row<const unsigned short>(i);
                    float* ptr = head.row(i);
                    for (int j = 0; j < scores.w; j++)
                        ptr[j] = bfloat16_to_float32(src[j]);
                }
                else
                {
                    memcpy(row, bias.row<const unsigned char>(i), row_bytes);
                }
                continue;
            }

            memset(row, 0, row_bytes);
            masked_rows.push_back(q * scores.h + i);
        }
    }
}

void SDPA::zero_masked_rows(Mat& output, const std::vector<int>& masked_rows)
{
    for (size_t k = 0; k < masked_rows.size(); k++)
    {
        const int q = masked_rows[k] / output.h;
        const int i = masked_rows[k] % output.h;
        memset(output.channel(q).row<unsigned char>(i), 0, (size_t)output.w * output.elemsize);
    }
}

// refers to https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
int SDPA::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
#if NCNN_BATCH
    if (kv_cache && bottom_blobs[0].n > 1)
        return -1;
#endif // NCNN_BATCH

#if NCNN_INT8
    if (int8_scale_term)
    {
        return forward_int8(bottom_blobs, top_blobs, opt);
    }
#endif

    const Mat& query = bottom_blobs[0];
    const Mat& cur_key = bottom_blobs[1];
    const Mat& cur_value = bottom_blobs[2];
    const Mat& attn_mask_blob = attn_mask ? bottom_blobs[3] : Mat();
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

    // assert cur_key.w == embed_dim
    // assert cur_key.h == cur_value.h == cur_seqlen
    // assert cur_value.c == num_group
    // assert num_heads % num_group == 0

    const float _scale = scale == 0.f ? 1.f / sqrt(embed_dim) : scale;
    const int num_heads_per_group = num_heads / num_group;

    Mat& top_blob = top_blobs[0];
    top_blob.create(out_embed_dim, src_seqlen, num_heads, 4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    Mat qk_cross(dst_seqlen, src_seqlen, opt.num_threads, 4u, opt.workspace_allocator);
    if (qk_cross.empty())
        return -100;

    Mat key = cur_key;
    Mat value = cur_value;
    if (kv_cache)
    {
        Mat& cached_key = top_blobs[1];
        Mat& cached_value = top_blobs[2];

        int retk = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, num_group, embed_dim, cur_key.elemsize, cur_key.elempack, opt);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, num_group, out_embed_dim, cur_value.elemsize, cur_value.elempack, opt);
        if (retv != 0)
            return retv;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_group; q++)
        {
            Mat key_head = cached_key.channel(q);
            Mat value_head = cached_value.channel(q);
            memcpy(key_head.row(past_seqlen), cur_key.channel(q), (size_t)embed_dim * cur_seqlen * cur_key.elemsize);
            memcpy(value_head.row(past_seqlen), cur_value.channel(q), (size_t)out_embed_dim * cur_seqlen * cur_value.elemsize);
        }

        key = cached_key;
        value = cached_value;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < num_heads; q++)
    {
        const Mat query_head = query.channel(q);
        const Mat key_head = key.channel(q / num_heads_per_group);
        const Mat value_head = value.channel(q / num_heads_per_group);
        Mat qk_cross_head = qk_cross.channel(get_omp_thread_num());
        Mat top_blob_head = top_blob.channel(q);

        // qk_cross
        {
            for (int i = 0; i < src_seqlen; i++)
            {
                const float* qptr = query_head.row(i);
                float* outptr = qk_cross_head.row(i);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    const float* kptr = key_head.row(j);

                    float sum = 0.f;
                    for (int k = 0; k < embed_dim; k++)
                    {
                        sum += qptr[k] * kptr[k];
                    }

                    outptr[j] = sum * _scale;
                }
            }
        }

        if (attn_mask)
        {
            const Mat& maskm = attn_mask_blob.c > 1 ? attn_mask_blob.channel(q) : attn_mask_blob;

            for (int i = 0; i < src_seqlen; i++)
            {
                const float* mptr = maskm.row(i);
                float* outptr = qk_cross_head.row(i);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    outptr[j] += mptr[j];
                }
            }
        }

        // softmax
        sdpa_softmax(qk_cross_head);

        // qkv_cross
        {
            for (int i = 0; i < src_seqlen; i++)
            {
                const float* qkptr = qk_cross_head.row(i);
                float* outptr = top_blob_head.row(i);

                for (int j = 0; j < out_embed_dim; j++)
                {
                    float sum = 0.f;
                    for (int k = 0; k < dst_seqlen; k++)
                    {
                        sum += qkptr[k] * value_head.row(k)[j];
                    }

                    outptr[j] = sum;
                }
            }
        }
    }

    return 0;
}

#if NCNN_INT8
static inline signed char float2int8(float v)
{
    const int iv = (int)roundf(v);
    return (signed char)std::max(-127, std::min(127, iv));
}

// Quantize one row (Q, attention weights) or a whole head (K, V).
static float dynamic_quantize(const float* ptr, signed char* outptr, size_t w, int h = 1, size_t stride = 0)
{
    // Only flatten rows when the source and destination widths agree.
    if (stride == w)
    {
        w *= h;
        h = 1;
    }

    float absmax = 0.f;
    for (int i = 0; i < h; i++)
    {
        for (size_t j = 0; j < w; j++)
            absmax = std::max(absmax, fabsf(ptr[i * stride + j]));
    }

    if (absmax == 0.f)
    {
        // Fully masked attention rows have no quantization range.
        memset(outptr, 0, w * h);
        return 1.f;
    }

    const float scale = 127.f / absmax;
    for (int i = 0; i < h; i++)
    {
        for (size_t j = 0; j < w; j++)
            outptr[i * w + j] = float2int8(ptr[i * stride + j] * scale);
    }

    return scale;
}

static void dynamic_quantize_2d_per_h(const Mat& blob, Mat& blob_int8, Mat& scales)
{
    for (int i = 0; i < blob.h; i++)
        scales[i] = dynamic_quantize(blob.row(i), blob_int8.row<signed char>(i), blob.w);
}

int SDPA::forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& query = bottom_blobs[0];
    const Mat& cur_key = bottom_blobs[1];
    const Mat& cur_value = bottom_blobs[2];
    const Mat& attn_mask_blob = attn_mask ? bottom_blobs[3] : Mat();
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

    // assert cur_key.w == embed_dim
    // assert cur_key.h == cur_value.h == cur_seqlen
    // assert cur_value.c == num_group
    // assert num_heads % num_group == 0

    const float _scale = scale == 0.f ? 1.f / sqrt(embed_dim) : scale;
    const int num_heads_per_group = num_heads / num_group;

    Mat& top_blob = top_blobs[0];
    top_blob.create(out_embed_dim, src_seqlen, num_heads, 4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    Mat query_int8(embed_dim, src_seqlen, opt.num_threads, 1u, opt.workspace_allocator);
    if (query_int8.empty())
        return -100;

    Mat key_int8(embed_dim, dst_seqlen, opt.num_threads, 1u, opt.workspace_allocator);
    if (key_int8.empty())
        return -100;

    Mat value_int8(out_embed_dim, dst_seqlen, opt.num_threads, 1u, opt.workspace_allocator);
    if (value_int8.empty())
        return -100;

    Mat qk_cross(dst_seqlen, src_seqlen, opt.num_threads, 4u, opt.workspace_allocator);
    if (qk_cross.empty())
        return -100;

    Mat qk_cross_int8(dst_seqlen, src_seqlen, opt.num_threads, 1u, opt.workspace_allocator);
    if (qk_cross_int8.empty())
        return -100;

    Mat query_or_qk_cross_int8_scales(src_seqlen, 1, opt.num_threads, 4u, opt.workspace_allocator);
    if (query_or_qk_cross_int8_scales.empty())
        return -100;

    Mat key = cur_key;
    Mat value = cur_value;
    if (kv_cache)
    {
        Mat& cached_key = top_blobs[1];
        Mat& cached_value = top_blobs[2];

        int retk = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, num_group, embed_dim, cur_key.elemsize, cur_key.elempack, opt);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, num_group, out_embed_dim, cur_value.elemsize, cur_value.elempack, opt);
        if (retv != 0)
            return retv;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_group; q++)
        {
            Mat key_head = cached_key.channel(q);
            Mat value_head = cached_value.channel(q);
            memcpy(key_head.row(past_seqlen), cur_key.channel(q), (size_t)embed_dim * cur_seqlen * cur_key.elemsize);
            memcpy(value_head.row(past_seqlen), cur_value.channel(q), (size_t)out_embed_dim * cur_seqlen * cur_value.elemsize);
        }

        key = cached_key;
        value = cached_value;
    }

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < num_heads; q++)
    {
        const Mat query_head = query.channel(q);
        const Mat key_head = key.channel(q / num_heads_per_group);
        const Mat value_head = value.channel(q / num_heads_per_group);
        Mat qk_cross_head = qk_cross.channel(get_omp_thread_num());
        Mat top_blob_head = top_blob.channel(q);

        // qk_cross
        {
            // dynamic quantize query_head per h
            Mat query_head_int8 = query_int8.channel(get_omp_thread_num());
            Mat query_head_int8_scales = query_or_qk_cross_int8_scales.channel(get_omp_thread_num());
            dynamic_quantize_2d_per_h(query_head, query_head_int8, query_head_int8_scales);

            // dynamic quantize key_head
            Mat key_head_int8 = key_int8.channel(get_omp_thread_num());
            const float key_head_int8_scale = dynamic_quantize(key_head, key_head_int8, embed_dim, dst_seqlen, key_head.w);

            for (int i = 0; i < src_seqlen; i++)
            {
                const signed char* qptr = query_head_int8.row<const signed char>(i);
                float* outptr = qk_cross_head.row(i);

                const float qk_descale = 1.f / (query_head_int8_scales[i] * key_head_int8_scale);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    const signed char* kptr = key_head_int8.row<const signed char>(j);

                    int sum = 0;
                    for (int k = 0; k < embed_dim; k++)
                    {
                        sum += qptr[k] * kptr[k];
                    }
                    float sum_fp32 = sum * qk_descale;

                    outptr[j] = sum_fp32 * _scale;
                }
            }
        }

        if (attn_mask)
        {
            const Mat& maskm = attn_mask_blob.c > 1 ? attn_mask_blob.channel(q) : attn_mask_blob;

            for (int i = 0; i < src_seqlen; i++)
            {
                const float* mptr = maskm.row(i);
                float* outptr = qk_cross_head.row(i);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    outptr[j] += mptr[j];
                }
            }
        }

        // softmax
        sdpa_softmax(qk_cross_head);

        // qkv_cross
        {
            // dynamic quantize qk_cross_head per h
            Mat qk_cross_head_int8 = qk_cross_int8.channel(get_omp_thread_num());
            Mat qk_cross_head_int8_scales = query_or_qk_cross_int8_scales.channel(get_omp_thread_num());
            dynamic_quantize_2d_per_h(qk_cross_head, qk_cross_head_int8, qk_cross_head_int8_scales);

            // dynamic quantize value_head
            Mat value_head_int8 = value_int8.channel(get_omp_thread_num());
            const float value_head_int8_scale = dynamic_quantize(value_head, value_head_int8, out_embed_dim, dst_seqlen, value_head.w);

            for (int i = 0; i < src_seqlen; i++)
            {
                const signed char* qkptr = qk_cross_head_int8.row<const signed char>(i);
                float* outptr = top_blob_head.row(i);

                const float qkv_descale = 1.f / (qk_cross_head_int8_scales[i] * value_head_int8_scale);

                for (int j = 0; j < out_embed_dim; j++)
                {
                    int sum = 0;
                    for (int k = 0; k < dst_seqlen; k++)
                    {
                        sum += qkptr[k] * value_head_int8.row<const signed char>(k)[j];
                    }
                    float sum_fp32 = sum * qkv_descale;

                    outptr[j] = sum_fp32;
                }
            }
        }
    }

    return 0;
}
#endif // NCNN_INT8

} // namespace ncnn
