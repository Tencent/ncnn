// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "multiheadattention.h"

#include <float.h>
#include <limits.h>

#include "cpu.h"

namespace ncnn {

MultiHeadAttention::MultiHeadAttention()
{
    weight_block_quantize = 0;
}

int MultiHeadAttention::load_param(const ParamDict& pd)
{
    embed_dim = pd.get(0, 0);
    num_heads = pd.get(1, 1);
    weight_data_size = pd.get(2, 0);
    kdim = pd.get(3, embed_dim);
    vdim = pd.get(4, embed_dim);
    attn_mask = pd.get(5, 0);
    kv_cache = pd.get(7, 0);
    quantize_term = pd.get(18, 0);

#if NCNN_VALIDATION
    if (num_heads <= 0)
        return -1;

    if (embed_dim <= 0 || embed_dim % num_heads != 0)
        return -1;
#endif // NCNN_VALIDATION

    scale = pd.get(6, 1.f / sqrtf(embed_dim / num_heads));

#if NCNN_VALIDATION
    if (weight_data_size <= 0 || weight_data_size % embed_dim != 0 || kdim <= 0 || vdim <= 0 || kdim > INT_MAX / embed_dim || vdim > INT_MAX / embed_dim)
        return -1;
#endif // NCNN_VALIDATION

    weight_block_quantize = 0;
#if NCNN_WEIGHT_QUANT
    weight_bits = 0;
    weight_block_size = 0;
    weight_has_input_scale = false;
    weight_dynamic_int8 = false;
#endif

    if (quantize_term == 4 || quantize_term == 5 || quantize_term == 6)
    {
        NCNN_LOGE("MultiHeadAttention unsupported quantize_term %d", quantize_term);
        return -1;
    }

    if (quantize_term >= 400)
    {
#if NCNN_WEIGHT_QUANT
        weight_bits = quantize_term / 100;
        const int format = quantize_term % 100 / 10;
        const int block = quantize_term % 10;
        if ((weight_bits != 4 && weight_bits != 6 && weight_bits != 8) || format > (weight_bits == 4 ? 3 : 1) || block > 2)
        {
            NCNN_LOGE("MultiHeadAttention unsupported quantize_term %d", quantize_term);
            return -1;
        }

        weight_block_size = 32 << block;
        weight_has_input_scale = format == 1 || format == 3;
        weight_dynamic_int8 = format >= 2;
        weight_block_quantize = 1;
#else
        NCNN_LOGE("please build ncnn with NCNN_WEIGHT_QUANT enabled for weight quantized inference");
        return -1;
#endif
    }
    else if (quantize_term)
    {
#if !NCNN_INT8
        NCNN_LOGE("please build ncnn with NCNN_INT8 enabled for int8 inference");
        return -1;
#endif
    }

    if (kv_cache)
        support_batch = true;

    if (weight_block_quantize)
    {
        support_packing = false;
        support_bf16_storage = false;
        support_fp16_storage = false;
        support_vulkan = false;
        support_vulkan_packing = false;
    }

    return 0;
}

int MultiHeadAttention::load_model(const ModelBin& mb)
{
    const int qdim = weight_data_size / embed_dim;

#if NCNN_WEIGHT_QUANT
    if (weight_block_quantize)
    {
        const int block_size = weight_block_size;
        const int q_packed_k_bytes = (int)(((uint64_t)qdim * weight_bits + 7) / 8);
        const int k_packed_k_bytes = (int)(((uint64_t)kdim * weight_bits + 7) / 8);
        const int v_packed_k_bytes = (int)(((uint64_t)vdim * weight_bits + 7) / 8);
        const int out_packed_k_bytes = (int)(((uint64_t)embed_dim * weight_bits + 7) / 8);

        q_weight_data = mb.load(q_packed_k_bytes, embed_dim, weight_bits);
        if (q_weight_data.empty())
            return -100;

        q_bias_data = mb.load(embed_dim, 1);
        if (q_bias_data.empty())
            return -100;

        k_weight_data = mb.load(k_packed_k_bytes, embed_dim, weight_bits);
        if (k_weight_data.empty())
            return -100;

        k_bias_data = mb.load(embed_dim, 1);
        if (k_bias_data.empty())
            return -100;

        v_weight_data = mb.load(v_packed_k_bytes, embed_dim, weight_bits);
        if (v_weight_data.empty())
            return -100;

        v_bias_data = mb.load(embed_dim, 1);
        if (v_bias_data.empty())
            return -100;

        out_weight_data = mb.load(out_packed_k_bytes, qdim, weight_bits);
        if (out_weight_data.empty())
            return -100;

        out_bias_data = mb.load(qdim, 1);
        if (out_bias_data.empty())
            return -100;

        q_weight_data_quantize_scales = mb.load((qdim + block_size - 1) / block_size, embed_dim, 1);
        k_weight_data_quantize_scales = mb.load((kdim + block_size - 1) / block_size, embed_dim, 1);
        v_weight_data_quantize_scales = mb.load((vdim + block_size - 1) / block_size, embed_dim, 1);
        out_weight_data_quantize_scales = mb.load((embed_dim + block_size - 1) / block_size, qdim, 1);
        if (q_weight_data_quantize_scales.empty() || k_weight_data_quantize_scales.empty() || v_weight_data_quantize_scales.empty() || out_weight_data_quantize_scales.empty())
            return -100;

        if (weight_has_input_scale)
        {
            q_weight_data_input_scales = mb.load(qdim, 1);
            k_weight_data_input_scales = mb.load(kdim, 1);
            v_weight_data_input_scales = mb.load(vdim, 1);
            out_weight_data_input_scales = mb.load(embed_dim, 1);
            if (q_weight_data_input_scales.empty() || k_weight_data_input_scales.empty() || v_weight_data_input_scales.empty() || out_weight_data_input_scales.empty())
                return -100;
        }

        return 0;
    }
#endif // NCNN_WEIGHT_QUANT

    q_weight_data = mb.load(embed_dim * qdim, 0);
    if (q_weight_data.empty())
        return -100;

    q_bias_data = mb.load(embed_dim, 1);
    if (q_bias_data.empty())
        return -100;

    k_weight_data = mb.load(embed_dim * kdim, 0);
    if (k_weight_data.empty())
        return -100;

    k_bias_data = mb.load(embed_dim, 1);
    if (k_bias_data.empty())
        return -100;

    v_weight_data = mb.load(embed_dim * vdim, 0);
    if (v_weight_data.empty())
        return -100;

    v_bias_data = mb.load(embed_dim, 1);
    if (v_bias_data.empty())
        return -100;

    out_weight_data = mb.load(qdim * embed_dim, 0);
    if (out_weight_data.empty())
        return -100;

    out_bias_data = mb.load(qdim, 1);
    if (out_bias_data.empty())
        return -100;

#if NCNN_INT8
    if (quantize_term)
    {
        q_weight_data_int8_scales = mb.load(embed_dim, 1);
        k_weight_data_int8_scales = mb.load(embed_dim, 1);
        v_weight_data_int8_scales = mb.load(embed_dim, 1);
        out_weight_data_int8_scale = mb.load(1, 1)[0];
    }
#endif // NCNN_INT8

    return 0;
}

int MultiHeadAttention::kvcache_capacity(int current_capacity, int new_seqlen, int max_seqlen_hint)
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

int MultiHeadAttention::create_or_grow_kvcache(const Mat& cache, Mat& new_cache, int new_seqlen, int num_kv_head, int head_dim, size_t elemsize, int elempack, const Option& opt) const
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

// Compare exact representations under fast-math. Finite mask values, even
// -FLT_MAX, do not by themselves make a row empty.
static bool mha_all_negative_infinity(const unsigned char* row, int width, size_t elemsize)
{
    if (width <= 0)
        return false;

    const unsigned int neg_inf32 = 0xff800000u;
    const unsigned short neg_inf16 = 0xfc00u;
    const bool first = elemsize == 4u ? memcmp(row, &neg_inf32, 4) == 0 : memcmp(row, &neg_inf16, 2) == 0;
    return first && memcmp(row, row + elemsize, (size_t)(width - 1) * elemsize) == 0;
}

static void multiheadattention_softmax(Mat& scores, const Option& opt)
{
    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < scores.c; q++)
    {
        Mat head = scores.channel(q);
        for (int i = 0; i < scores.h; i++)
        {
            float* ptr = head.row(i);
            float max = -FLT_MAX;
            for (int j = 0; j < scores.w; j++)
                max = std::max(max, ptr[j]);

            if (max == -FLT_MAX && mha_all_negative_infinity((const unsigned char*)ptr, scores.w, sizeof(float)))
            {
                memset(ptr, 0, (size_t)scores.w * sizeof(float));
                continue;
            }

            float sum = 0.f;
            for (int j = 0; j < scores.w; j++)
            {
                // expf(-104) rounds to zero in fp32. Avoid passing -inf
                // from partially masked rows to vector math libraries.
                ptr[j] = expf(std::max(ptr[j] - max, -104.f));
                sum += ptr[j];
            }

            for (int j = 0; j < scores.w; j++)
                ptr[j] /= sum;
        }
    }
}

// GEMM backends stack heads along the height of the score matrix. Give
// Softmax finite inputs and avoid feeding zero-range rows to INT8 GEMM.
void MultiHeadAttention::prepare_masked_rows(Mat& scores, std::vector<int>& masked_rows)
{
    for (int i = 0; i < scores.h; i++)
    {
        unsigned char* row = scores.row<unsigned char>(i);
        if (mha_all_negative_infinity(row, scores.w, scores.elemsize))
        {
            memset(row, 0, (size_t)scores.w * scores.elemsize);
            masked_rows.push_back(i);
        }
    }
}

// The context is transposed. Clear just the affected head before the
// output projection so other heads and the output bias are preserved.
int MultiHeadAttention::project_masked_heads(const Layer* projection, Mat& context, Mat& output, const std::vector<int>& masked_rows, const Option& opt) const
{
    const int head_dim = embed_dim / num_heads;
    for (size_t k = 0; k < masked_rows.size(); k++)
    {
        const int q = masked_rows[k] / context.w;
        const int i = masked_rows[k] % context.w;
        for (int j = 0; j < head_dim; j++)
        {
            unsigned char* row = context.row<unsigned char>(q * head_dim + j);
            memset(row + i * context.elemsize, 0, context.elemsize);
        }
    }

#if NCNN_INT8
    // INT8 GEMM quantizes each query separately. A fully masked query
    // has zero range, so give it a nonzero input and restore its exact
    // output (only the bias) after projection. Other queries are unchanged.
    if (int8_scale_term && !weight_block_quantize && masked_rows.size() >= (size_t)num_heads)
    {
        std::vector<int> counts(context.w, 0);
        for (size_t k = 0; k < masked_rows.size(); k++)
            counts[masked_rows[k] % context.w]++;

        for (int i = 0; i < context.w; i++)
        {
            if (counts[i] != num_heads)
                continue;

            if (context.elemsize == 4u)
                context.row(0)[i] = 1.f;
            else
                context.row<unsigned short>(0)[i] = float32_to_float16(1.f);
        }

        int ret = projection->forward(context, output, opt);
        if (ret != 0)
            return ret;

        for (int i = 0; i < context.w; i++)
        {
            if (counts[i] != num_heads)
                continue;

            if (output.elemsize == 4u)
                memcpy(output.row(i), out_bias_data, (size_t)output.w * sizeof(float));
            else
            {
                unsigned short* ptr = output.row<unsigned short>(i);
                for (int j = 0; j < output.w; j++)
                    ptr[j] = float32_to_float16(out_bias_data[j]);
            }
        }
        return 0;
    }
#endif // NCNN_INT8

    return projection->forward(context, output, opt);
}

// refers to https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
int MultiHeadAttention::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
#if NCNN_BATCH
    if (kv_cache && bottom_blobs[0].n > 1)
        return -1;
#endif // NCNN_BATCH

#if NCNN_WEIGHT_QUANT
    if (weight_block_quantize)
    {
        return forward_wq(bottom_blobs, top_blobs, opt);
    }
#endif

#if NCNN_INT8
    if (quantize_term)
    {
        return forward_int8(bottom_blobs, top_blobs, opt);
    }
#endif

    int q_blob_i = 0;
    int k_blob_i = 0;
    int v_blob_i = 0;
    int attn_mask_i = 0;
    int cached_xk_i = 0;
    int cached_xv_i = 0;
    resolve_bottom_blob_index((int)bottom_blobs.size(), q_blob_i, k_blob_i, v_blob_i, attn_mask_i, cached_xk_i, cached_xv_i);

    const Mat& q_blob = bottom_blobs[q_blob_i];
    const Mat& k_blob = bottom_blobs[k_blob_i];
    const Mat& v_blob = bottom_blobs[v_blob_i];
    const Mat& attn_mask_blob = attn_mask ? bottom_blobs[attn_mask_i] : Mat();
    Mat empty_cache;
    const Mat& past_xk_blob = kv_cache ? bottom_blobs[cached_xk_i] : empty_cache;
    const Mat& past_xv_blob = kv_cache ? bottom_blobs[cached_xv_i] : empty_cache;
    Mat& cached_xk_blob = kv_cache ? top_blobs[1] : empty_cache;
    Mat& cached_xv_blob = kv_cache ? top_blobs[2] : empty_cache;

    //              | self-attention  cross-attention
    // w/o kvcache  | past(0) + cur   cur
    // with kvcache | past + cur      past

    const int src_seqlen = q_blob.h;
    const int cur_seqlen = k_blob.h;
    const int past_seqlen = kv_cache && !past_xk_blob.empty() ? past_xk_blob.h : 0;
    const int dst_seqlen = past_seqlen > 0 ? (q_blob_i == k_blob_i ? (past_seqlen + cur_seqlen) : past_seqlen) : cur_seqlen;
    const bool append_kv = past_seqlen == 0 || q_blob_i == k_blob_i;

    const int embed_dim_per_head = embed_dim / num_heads;
    const int qdim = weight_data_size / embed_dim;

    // assert k_blob.h == v_blob.h

    Mat q_affine;
    {
        q_affine.create(src_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (q_affine.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < src_seqlen; i++)
        {
            const float* kptr = (const float*)q_weight_data;

            for (int j = 0; j < embed_dim; j++)
            {
                const float* ptr = q_blob.row(i);

                float sum = q_bias_data[j];
                for (int k = 0; k < qdim; k++)
                {
                    sum += *ptr++ * *kptr++;
                }

                q_affine.row(j)[i] = sum * scale;
            }
        }
    }

    Mat k_affine;
    if (append_kv)
    {
        k_affine.create(cur_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (k_affine.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < cur_seqlen; i++)
        {
            const float* kptr = (const float*)k_weight_data;

            for (int j = 0; j < embed_dim; j++)
            {
                const float* ptr = k_blob.row(i);

                float sum = k_bias_data[j];
                for (int k = 0; k < kdim; k++)
                {
                    sum += *ptr++ * *kptr++;
                }

                k_affine.row(j)[i] = sum;
            }
        }
    }

    Mat v_affine;
    if (append_kv)
    {
        v_affine.create(cur_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (v_affine.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < cur_seqlen; i++)
        {
            const float* kptr = (const float*)v_weight_data;

            for (int j = 0; j < embed_dim; j++)
            {
                const float* ptr = v_blob.row(i);

                float sum = v_bias_data[j];
                for (int k = 0; k < vdim; k++)
                {
                    sum += *ptr++ * *kptr++;
                }

                v_affine.row(j)[i] = sum;
            }
        }
    }

    if (kv_cache)
    {
        const int append_seqlen = append_kv ? cur_seqlen : 0;
        int retk = create_or_grow_kvcache(past_xk_blob, cached_xk_blob, dst_seqlen, num_heads, embed_dim_per_head, 4u, 1, opt);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_xv_blob, cached_xv_blob, dst_seqlen, num_heads, embed_dim_per_head, 4u, 1, opt);
        if (retv != 0)
            return retv;

        if (append_seqlen > 0)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < num_heads; q++)
            {
                Mat key_cache_head = cached_xk_blob.channel(q);
                Mat value_cache_head = cached_xv_blob.channel(q);
                float* key_outptr = key_cache_head.row(past_seqlen);
                float* value_outptr = value_cache_head.row(past_seqlen);

                for (int d = 0; d < embed_dim_per_head; d++)
                {
                    const float* key_ptr = k_affine.row(q * embed_dim_per_head + d);
                    const float* value_ptr = v_affine.row(q * embed_dim_per_head + d);
                    for (int s = 0; s < append_seqlen; s++)
                    {
                        key_outptr[s * embed_dim_per_head + d] = key_ptr[s];
                        value_outptr[s * embed_dim_per_head + d] = value_ptr[s];
                    }
                }
            }
        }
    }

    Mat qk_cross;
    {
        qk_cross.create(dst_seqlen, src_seqlen, num_heads, 4u, opt.workspace_allocator);
        if (qk_cross.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const Mat q_affine_head = q_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            const Mat k_affine_head = kv_cache ? cached_xk_blob.channel(q) : k_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            Mat qk_cross_head = qk_cross.channel(q);

            for (int i = 0; i < src_seqlen; i++)
            {
                float* outptr = qk_cross_head.row(i);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    float sum = 0.f;
                    for (int l = 0; l < embed_dim_per_head; l++)
                    {
                        sum += q_affine_head.row(l)[i] * (kv_cache ? k_affine_head.row(j)[l] : k_affine_head.row(l)[j]);
                    }

                    outptr[j] = sum;
                }
            }
        }
    }

    if (attn_mask)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const int mask_channel = attn_mask_blob.c == 1 ? 0 : q;
            const Mat& maskm = attn_mask_blob.dims == 3 ? attn_mask_blob.channel(mask_channel) : attn_mask_blob;
            Mat qk_cross_head = qk_cross.channel(q);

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
    }

    multiheadattention_softmax(qk_cross, opt);

    Mat qkv_cross;
    {
        qkv_cross.create(src_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (qkv_cross.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const Mat qk_cross_head = qk_cross.channel(q);
            const Mat v_affine_head = kv_cache ? cached_xv_blob.channel(q) : v_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            Mat qkv_cross_head = qkv_cross.row_range(q * embed_dim_per_head, embed_dim_per_head);

            for (int i = 0; i < src_seqlen; i++)
            {
                for (int j = 0; j < embed_dim_per_head; j++)
                {
                    const float* qkptr = qk_cross_head.row(i);
                    float sum = 0.f;
                    for (int k = 0; k < dst_seqlen; k++)
                    {
                        sum += *qkptr++ * (kv_cache ? v_affine_head.row(k)[j] : v_affine_head.row(j)[k]);
                    }

                    qkv_cross_head.row(j)[i] = sum;
                }
            }
        }
    }

    Mat& top_blob = top_blobs[0];
    {
        top_blob.create(qdim, src_seqlen, 4u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < src_seqlen; i++)
        {
            float* outptr = top_blob.row(i);

            for (int j = 0; j < qdim; j++)
            {
                const float* kptr = (const float*)out_weight_data + j * embed_dim;

                float sum = out_bias_data[j];
                for (int k = 0; k < embed_dim; k++)
                {
                    sum += qkv_cross.row(k)[i] * kptr[k];
                }

                outptr[j] = sum;
            }
        }
    }

    return 0;
}

#if NCNN_INT8 || NCNN_WEIGHT_QUANT
static inline signed char float2int8(float v)
{
    int int32 = static_cast<int>(round(v));
    if (int32 > 127) return 127;
    if (int32 < -127) return -127;
    return (signed char)int32;
}
#endif // NCNN_INT8 || NCNN_WEIGHT_QUANT

#if NCNN_WEIGHT_QUANT
static int mha_gemm_transB_wq(const Mat& A, int transA, const Mat& BT, const Mat& BT_scales, const Mat& input_scales, const Mat& C, Mat& top_blob, int block_size, int weight_bits, bool use_int8, float alpha, int output_transpose, const Option& opt)
{
    const int M = transA ? A.w : A.h;
    const int K = transA ? A.h : A.w;
    const int N = BT.h;

    Mat A_int8;
    Mat A_descales;
    if (use_int8)
    {
        A_int8.create(K, M, (size_t)1u, opt.workspace_allocator);
        A_descales.create((K - 1) / block_size + 1, M, (size_t)4u, opt.workspace_allocator);
        if (A_int8.empty() || A_descales.empty())
            return -100;

        const int nT = std::min(M, opt.num_threads);
        #pragma omp parallel for num_threads(nT)
        for (int i = 0; i < M; i++)
        {
            signed char* outptr = A_int8.row<signed char>(i);
            float* descales = A_descales.row(i);
            for (int k = 0; k < K; k += block_size)
            {
                const int max_kk = std::min(K - k, block_size);
                float tmp[128];
                float absmax = 0.f;
                for (int kk = 0; kk < max_kk; kk++)
                {
                    float v = transA ? A.row(k + kk)[i] : A.row(i)[k + kk];
                    if (!input_scales.empty())
                        v *= input_scales[k + kk];

                    tmp[kk] = v;
                    absmax = std::max(absmax, fabsf(v));
                }

                const float scale = absmax == 0.f ? 1.f : 127.f / absmax;
                for (int kk = 0; kk < max_kk; kk++)
                    outptr[k + kk] = float2int8(tmp[kk] * scale);

                *descales++ = absmax / 127.f;
            }
        }
    }

    const int nT = std::min(N, opt.num_threads);
    Mat B_int8;
    if (weight_bits != 8)
    {
        B_int8.create(K, nT, (size_t)1u, opt.workspace_allocator);
        if (B_int8.empty())
            return -100;
    }

    #pragma omp parallel for num_threads(nT)
    for (int j = 0; j < N; j++)
    {
        const signed char* ptrB = BT.row<const signed char>(j);
        if (weight_bits != 8)
        {
            const unsigned char* ptr = BT.row<const unsigned char>(j);
            signed char* outptr = B_int8.row<signed char>(get_omp_thread_num());
            if (weight_bits == 4)
            {
                for (int k = 0; k < K; k++)
                {
                    const int q = (ptr[k / 2] >> (k % 2 * 4)) & 15;
                    outptr[k] = (q ^ 8) - 8;
                }
            }
            else
            {
                for (int k = 0; k < K; k++)
                {
                    const size_t bit = (size_t)k * 6;
                    const int shift = bit % 8;
                    int v = ptr[bit / 8];
                    if (shift > 2)
                        v |= ptr[bit / 8 + 1] << 8;
                    const int q = (v >> shift) & 63;
                    outptr[k] = (q ^ 32) - 32;
                }
            }
            ptrB = outptr;
        }

        const float* scales = BT_scales.row(j);

        for (int i = 0; i < M; i++)
        {
            float sum = C[j];
            for (int k = 0; k < K; k += block_size)
            {
                const int g = k / block_size;
                const int kend = std::min(k + block_size, K);
                if (use_int8)
                {
                    const signed char* ptrA = A_int8.row<const signed char>(i);
                    int dot = 0;
                    for (int kk = k; kk < kend; kk++)
                        dot += ptrA[kk] * ptrB[kk];

                    sum += dot * A_descales.row(i)[g] / scales[g];
                }
                else
                {
                    const float descale = 1.f / scales[g];
                    for (int kk = k; kk < kend; kk++)
                    {
                        float v = transA ? A.row(kk)[i] : A.row(i)[kk];
                        if (!input_scales.empty())
                            v *= input_scales[kk];
                        sum += v * (ptrB[kk] * descale);
                    }
                }
            }

            if (output_transpose)
                top_blob.row(j)[i] = sum * alpha;
            else
                top_blob.row(i)[j] = sum * alpha;
        }
    }

    return 0;
}

int MultiHeadAttention::forward_wq(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    int q_blob_i = 0;
    int k_blob_i = 0;
    int v_blob_i = 0;
    int attn_mask_i = 0;
    int cached_xk_i = 0;
    int cached_xv_i = 0;
    resolve_bottom_blob_index((int)bottom_blobs.size(), q_blob_i, k_blob_i, v_blob_i, attn_mask_i, cached_xk_i, cached_xv_i);

    const Mat& q_blob = bottom_blobs[q_blob_i];
    const Mat& k_blob = bottom_blobs[k_blob_i];
    const Mat& v_blob = bottom_blobs[v_blob_i];
    const Mat& attn_mask_blob = attn_mask ? bottom_blobs[attn_mask_i] : Mat();
    Mat empty_cache;
    const Mat& past_xk_blob = kv_cache ? bottom_blobs[cached_xk_i] : empty_cache;
    const Mat& past_xv_blob = kv_cache ? bottom_blobs[cached_xv_i] : empty_cache;
    Mat& cached_xk_blob = kv_cache ? top_blobs[1] : empty_cache;
    Mat& cached_xv_blob = kv_cache ? top_blobs[2] : empty_cache;

    //              | self-attention  cross-attention
    // w/o kvcache  | past(0) + cur   cur
    // with kvcache | past + cur      past

    const int src_seqlen = q_blob.h;
    const int cur_seqlen = k_blob.h;
    const int past_seqlen = kv_cache && !past_xk_blob.empty() ? past_xk_blob.h : 0;
    const int dst_seqlen = past_seqlen > 0 ? (q_blob_i == k_blob_i ? (past_seqlen + cur_seqlen) : past_seqlen) : cur_seqlen;
    const bool append_kv = past_seqlen == 0 || q_blob_i == k_blob_i;

    const int embed_dim_per_head = embed_dim / num_heads;
    const int qdim = weight_data_size / embed_dim;
    const int block_size = weight_block_size;
    const bool use_int8 = weight_bits == 8 || (weight_dynamic_int8 && opt.use_int8_inference);

    // assert k_blob.h == v_blob.h

    Mat q_affine;
    {
        q_affine.create(src_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (q_affine.empty())
            return -100;

        int ret = mha_gemm_transB_wq(q_blob, 0, q_weight_data, q_weight_data_quantize_scales, q_weight_data_input_scales, q_bias_data, q_affine, block_size, weight_bits, use_int8, scale, 1, opt);
        if (ret != 0)
            return ret;
    }

    Mat k_affine;
    if (append_kv)
    {
        k_affine.create(cur_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (k_affine.empty())
            return -100;

        int ret = mha_gemm_transB_wq(k_blob, 0, k_weight_data, k_weight_data_quantize_scales, k_weight_data_input_scales, k_bias_data, k_affine, block_size, weight_bits, use_int8, 1.f, 1, opt);
        if (ret != 0)
            return ret;
    }

    Mat v_affine;
    if (append_kv)
    {
        v_affine.create(cur_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (v_affine.empty())
            return -100;

        int ret = mha_gemm_transB_wq(v_blob, 0, v_weight_data, v_weight_data_quantize_scales, v_weight_data_input_scales, v_bias_data, v_affine, block_size, weight_bits, use_int8, 1.f, 1, opt);
        if (ret != 0)
            return ret;
    }

    if (kv_cache)
    {
        const int append_seqlen = append_kv ? cur_seqlen : 0;
        int retk = create_or_grow_kvcache(past_xk_blob, cached_xk_blob, dst_seqlen, num_heads, embed_dim_per_head, 4u, 1, opt);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_xv_blob, cached_xv_blob, dst_seqlen, num_heads, embed_dim_per_head, 4u, 1, opt);
        if (retv != 0)
            return retv;

        if (append_seqlen > 0)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < num_heads; q++)
            {
                Mat key_cache_head = cached_xk_blob.channel(q);
                Mat value_cache_head = cached_xv_blob.channel(q);
                float* key_outptr = key_cache_head.row(past_seqlen);
                float* value_outptr = value_cache_head.row(past_seqlen);

                for (int d = 0; d < embed_dim_per_head; d++)
                {
                    const float* key_ptr = k_affine.row(q * embed_dim_per_head + d);
                    const float* value_ptr = v_affine.row(q * embed_dim_per_head + d);
                    for (int s = 0; s < append_seqlen; s++)
                    {
                        key_outptr[s * embed_dim_per_head + d] = key_ptr[s];
                        value_outptr[s * embed_dim_per_head + d] = value_ptr[s];
                    }
                }
            }
        }
    }

    Mat qk_cross;
    {
        qk_cross.create(dst_seqlen, src_seqlen, num_heads, 4u, opt.workspace_allocator);
        if (qk_cross.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const Mat q_affine_head = q_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            const Mat k_affine_head = kv_cache ? cached_xk_blob.channel(q) : k_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            Mat qk_cross_head = qk_cross.channel(q);

            for (int i = 0; i < src_seqlen; i++)
            {
                float* outptr = qk_cross_head.row(i);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    float sum = 0.f;
                    for (int l = 0; l < embed_dim_per_head; l++)
                    {
                        sum += q_affine_head.row(l)[i] * (kv_cache ? k_affine_head.row(j)[l] : k_affine_head.row(l)[j]);
                    }

                    outptr[j] = sum;
                }
            }
        }
    }

    if (attn_mask)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const int mask_channel = attn_mask_blob.c == 1 ? 0 : q;
            const Mat& maskm = attn_mask_blob.dims == 3 ? attn_mask_blob.channel(mask_channel) : attn_mask_blob;
            Mat qk_cross_head = qk_cross.channel(q);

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
    }

    multiheadattention_softmax(qk_cross, opt);

    Mat qkv_cross;
    {
        qkv_cross.create(src_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (qkv_cross.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const Mat qk_cross_head = qk_cross.channel(q);
            const Mat v_affine_head = kv_cache ? cached_xv_blob.channel(q) : v_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            Mat qkv_cross_head = qkv_cross.row_range(q * embed_dim_per_head, embed_dim_per_head);

            for (int i = 0; i < src_seqlen; i++)
            {
                for (int j = 0; j < embed_dim_per_head; j++)
                {
                    const float* qkptr = qk_cross_head.row(i);
                    float sum = 0.f;
                    for (int k = 0; k < dst_seqlen; k++)
                    {
                        sum += *qkptr++ * (kv_cache ? v_affine_head.row(k)[j] : v_affine_head.row(j)[k]);
                    }

                    qkv_cross_head.row(j)[i] = sum;
                }
            }
        }
    }

    Mat& top_blob = top_blobs[0];
    {
        top_blob.create(qdim, src_seqlen, 4u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        int ret = mha_gemm_transB_wq(qkv_cross, 1, out_weight_data, out_weight_data_quantize_scales, out_weight_data_input_scales, out_bias_data, top_blob, block_size, weight_bits, use_int8, 1.f, 0, opt);
        if (ret != 0)
            return ret;
    }

    return 0;
}
#endif // NCNN_WEIGHT_QUANT

void MultiHeadAttention::resolve_bottom_blob_index(int bottom_blob_count, int& q_blob_i, int& k_blob_i, int& v_blob_i, int& attn_mask_i, int& cached_xk_i, int& cached_xv_i) const
{
    if (kv_cache)
    {
        if (attn_mask)
        {
            // assert bottom_blob_count == 4/5/6
            if (bottom_blob_count == 4)
            {
                q_blob_i = 0;
                k_blob_i = 0;
                v_blob_i = 0;
                attn_mask_i = 1;
                cached_xk_i = 2;
                cached_xv_i = 3;
            }
            if (bottom_blob_count == 5)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 1;
                attn_mask_i = 2;
                cached_xk_i = 3;
                cached_xv_i = 4;
            }
            if (bottom_blob_count == 6)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 2;
                attn_mask_i = 3;
                cached_xk_i = 4;
                cached_xv_i = 5;
            }
        }
        else
        {
            // assert bottom_blob_count == 3/4/5
            if (bottom_blob_count == 3)
            {
                q_blob_i = 0;
                k_blob_i = 0;
                v_blob_i = 0;
                cached_xk_i = 1;
                cached_xv_i = 2;
            }
            if (bottom_blob_count == 4)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 1;
                cached_xk_i = 2;
                cached_xv_i = 3;
            }
            if (bottom_blob_count == 5)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 2;
                cached_xk_i = 3;
                cached_xv_i = 4;
            }
        }
    }
    else
    {
        if (attn_mask)
        {
            // assert bottom_blob_count == 2/3/4
            if (bottom_blob_count == 2)
            {
                q_blob_i = 0;
                k_blob_i = 0;
                v_blob_i = 0;
                attn_mask_i = 1;
            }
            if (bottom_blob_count == 3)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 1;
                attn_mask_i = 2;
            }
            if (bottom_blob_count == 4)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 2;
                attn_mask_i = 3;
            }
        }
        else
        {
            // assert bottom_blob_count == 1/2/3
            if (bottom_blob_count == 1)
            {
                q_blob_i = 0;
                k_blob_i = 0;
                v_blob_i = 0;
            }
            if (bottom_blob_count == 2)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 1;
            }
            if (bottom_blob_count == 3)
            {
                q_blob_i = 0;
                k_blob_i = 1;
                v_blob_i = 2;
            }
        }
    }
}

#if NCNN_INT8
static void dynamic_quantize_2d(const Mat& blob, Mat& blob_int8, float& scale, const Option& opt)
{
    blob_int8.create(blob.w, blob.h, (size_t)1u, 1, opt.workspace_allocator);

    float absmax = 0.f;
    for (int i = 0; i < blob_int8.h; i++)
    {
        const float* ptr = blob.row(i);

        for (int j = 0; j < blob_int8.w; j++)
        {
            absmax = std::max(absmax, (float)fabs(ptr[j]));
        }
    }

    scale = absmax == 0.f ? 1.f : 127.f / absmax;

    for (int i = 0; i < blob_int8.h; i++)
    {
        const float* ptr = blob.row(i);
        signed char* outptr = blob_int8.row<signed char>(i);

        for (int j = 0; j < blob_int8.w; j++)
        {
            outptr[j] = float2int8(ptr[j] * scale);
        }
    }
}

static void dynamic_quantize_2d_per_h(const Mat& blob, Mat& blob_int8, Mat& scales, const Option& opt)
{
    blob_int8.create(blob.w, blob.h, (size_t)1u, 1, opt.workspace_allocator);
    scales.create(blob.h, (size_t)4u, 1, opt.workspace_allocator);

    for (int i = 0; i < blob_int8.h; i++)
    {
        const float* ptr = blob.row(i);

        float absmax = 0.f;
        for (int j = 0; j < blob_int8.w; j++)
        {
            absmax = std::max(absmax, (float)fabs(ptr[j]));
        }

        signed char* outptr = blob_int8.row<signed char>(i);
        if (absmax == 0.f)
        {
            scales[i] = 1.f;
            memset(outptr, 0, blob_int8.w);
            continue;
        }

        const float scale = 127.f / absmax;
        scales[i] = scale;
        for (int j = 0; j < blob_int8.w; j++)
        {
            outptr[j] = float2int8(ptr[j] * scale);
        }
    }
}

static void dynamic_quantize_2d_per_w(const Mat& blob, Mat& blob_int8, Mat& scales, const Option& opt)
{
    blob_int8.create(blob.w, blob.h, (size_t)1u, 1, opt.workspace_allocator);
    scales.create(blob.w, (size_t)4u, 1, opt.workspace_allocator);

    scales.fill(0.f);
    for (int i = 0; i < blob_int8.h; i++)
    {
        const float* ptr = blob.row(i);

        for (int j = 0; j < blob_int8.w; j++)
        {
            scales[j] = std::max(scales[j], (float)fabs(ptr[j]));
        }
    }
    for (int i = 0; i < blob_int8.w; i++)
    {
        // Fully masked queries have zero context in every channel.
        if (scales[i] == 0.f)
            scales[i] = 127.f;
    }
    for (int i = 0; i < blob_int8.w; i++)
    {
        scales[i] = 127.f / scales[i];
    }

    for (int i = 0; i < blob_int8.h; i++)
    {
        const float* ptr = blob.row(i);
        signed char* outptr = blob_int8.row<signed char>(i);

        for (int j = 0; j < blob_int8.w; j++)
        {
            outptr[j] = float2int8(ptr[j] * scales[j]);
        }
    }
}

int MultiHeadAttention::forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    int q_blob_i = 0;
    int k_blob_i = 0;
    int v_blob_i = 0;
    int attn_mask_i = 0;
    int cached_xk_i = 0;
    int cached_xv_i = 0;
    resolve_bottom_blob_index((int)bottom_blobs.size(), q_blob_i, k_blob_i, v_blob_i, attn_mask_i, cached_xk_i, cached_xv_i);

    const Mat& q_blob = bottom_blobs[q_blob_i];
    const Mat& k_blob = bottom_blobs[k_blob_i];
    const Mat& v_blob = bottom_blobs[v_blob_i];
    const Mat& attn_mask_blob = attn_mask ? bottom_blobs[attn_mask_i] : Mat();
    Mat empty_cache;
    const Mat& past_xk_blob = kv_cache ? bottom_blobs[cached_xk_i] : empty_cache;
    const Mat& past_xv_blob = kv_cache ? bottom_blobs[cached_xv_i] : empty_cache;
    Mat& cached_xk_blob = kv_cache ? top_blobs[1] : empty_cache;
    Mat& cached_xv_blob = kv_cache ? top_blobs[2] : empty_cache;

    const int src_seqlen = q_blob.h;
    const int cur_seqlen = k_blob.h;
    const int past_seqlen = kv_cache && !past_xk_blob.empty() ? past_xk_blob.h : 0;
    const int dst_seqlen = past_seqlen > 0 ? (q_blob_i == k_blob_i ? (past_seqlen + cur_seqlen) : past_seqlen) : cur_seqlen;
    const bool append_kv = past_seqlen == 0 || q_blob_i == k_blob_i;

    const int embed_dim_per_head = embed_dim / num_heads;
    const int qdim = weight_data_size / embed_dim;

    // assert k_blob.h == v_blob.h

    Mat q_affine;
    {
        q_affine.create(src_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (q_affine.empty())
            return -100;

        // dynamic quantize q_blob
        Mat q_blob_int8;
        float q_blob_int8_scale;
        dynamic_quantize_2d(q_blob, q_blob_int8, q_blob_int8_scale, opt);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < src_seqlen; i++)
        {
            const signed char* kptr = (const signed char*)q_weight_data;

            for (int j = 0; j < embed_dim; j++)
            {
                const signed char* ptr = q_blob_int8.row<const signed char>(i);

                int sum = 0;
                for (int k = 0; k < qdim; k++)
                {
                    sum += *ptr++ * *kptr++;
                }
                const float q_descale = 1.f / (q_weight_data_int8_scales[j] * q_blob_int8_scale);
                float sum_fp32 = sum * q_descale + q_bias_data[j];

                q_affine.row(j)[i] = sum_fp32 * scale;
            }
        }
    }

    Mat k_affine;
    if (append_kv)
    {
        k_affine.create(cur_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (k_affine.empty())
            return -100;

        // dynamic quantize k_blob
        Mat k_blob_int8;
        float k_blob_int8_scale;
        dynamic_quantize_2d(k_blob, k_blob_int8, k_blob_int8_scale, opt);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < cur_seqlen; i++)
        {
            const signed char* kptr = (const signed char*)k_weight_data;

            for (int j = 0; j < embed_dim; j++)
            {
                const signed char* ptr = k_blob_int8.row<const signed char>(i);

                int sum = 0;
                for (int k = 0; k < kdim; k++)
                {
                    sum += *ptr++ * *kptr++;
                }
                const float k_descale = 1.f / (k_weight_data_int8_scales[j] * k_blob_int8_scale);
                float sum_fp32 = sum * k_descale + k_bias_data[j];

                k_affine.row(j)[i] = sum_fp32;
            }
        }
    }

    Mat v_affine;
    if (append_kv)
    {
        v_affine.create(cur_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (v_affine.empty())
            return -100;

        // dynamic quantize v_blob
        Mat v_blob_int8;
        float v_blob_int8_scale;
        dynamic_quantize_2d(v_blob, v_blob_int8, v_blob_int8_scale, opt);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < cur_seqlen; i++)
        {
            const signed char* kptr = (const signed char*)v_weight_data;

            for (int j = 0; j < embed_dim; j++)
            {
                const signed char* ptr = v_blob_int8.row<const signed char>(i);

                int sum = 0;
                for (int k = 0; k < vdim; k++)
                {
                    sum += *ptr++ * *kptr++;
                }
                const float v_descale = 1.f / (v_weight_data_int8_scales[j] * v_blob_int8_scale);
                float sum_fp32 = sum * v_descale + v_bias_data[j];

                v_affine.row(j)[i] = sum_fp32;
            }
        }
    }

    if (kv_cache)
    {
        const int append_seqlen = append_kv ? cur_seqlen : 0;
        int retk = create_or_grow_kvcache(past_xk_blob, cached_xk_blob, dst_seqlen, num_heads, embed_dim_per_head, 4u, 1, opt);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_xv_blob, cached_xv_blob, dst_seqlen, num_heads, embed_dim_per_head, 4u, 1, opt);
        if (retv != 0)
            return retv;

        if (append_seqlen > 0)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < num_heads; q++)
            {
                Mat key_cache_head = cached_xk_blob.channel(q);
                Mat value_cache_head = cached_xv_blob.channel(q);
                float* key_outptr = key_cache_head.row(past_seqlen);
                float* value_outptr = value_cache_head.row(past_seqlen);

                for (int d = 0; d < embed_dim_per_head; d++)
                {
                    const float* key_ptr = k_affine.row(q * embed_dim_per_head + d);
                    const float* value_ptr = v_affine.row(q * embed_dim_per_head + d);
                    for (int s = 0; s < append_seqlen; s++)
                    {
                        key_outptr[s * embed_dim_per_head + d] = key_ptr[s];
                        value_outptr[s * embed_dim_per_head + d] = value_ptr[s];
                    }
                }
            }
        }
    }

    Mat qk_cross;
    {
        qk_cross.create(dst_seqlen, src_seqlen, num_heads, 4u, opt.workspace_allocator);
        if (qk_cross.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const Mat q_affine_head = q_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            const Mat k_affine_head = kv_cache ? cached_xk_blob.channel(q) : k_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            Mat qk_cross_head = qk_cross.channel(q);

            // dynamic quantize q_affine_head per w
            Mat q_affine_head_int8;
            Mat q_affine_head_int8_scales;
            dynamic_quantize_2d_per_w(q_affine_head, q_affine_head_int8, q_affine_head_int8_scales, opt);

            // dynamic quantize k_affine_head
            Mat k_affine_head_int8;
            float k_affine_head_int8_scale;
            dynamic_quantize_2d(k_affine_head, k_affine_head_int8, k_affine_head_int8_scale, opt);

            for (int i = 0; i < src_seqlen; i++)
            {
                float* outptr = qk_cross_head.row(i);
                const float qk_descale = 1.f / (q_affine_head_int8_scales[i] * k_affine_head_int8_scale);

                for (int j = 0; j < dst_seqlen; j++)
                {
                    int sum = 0;
                    for (int l = 0; l < embed_dim_per_head; l++)
                    {
                        signed char vq = q_affine_head_int8.row<const signed char>(l)[i];
                        signed char vk = kv_cache ? k_affine_head_int8.row<const signed char>(j)[l] : k_affine_head_int8.row<const signed char>(l)[j];
                        sum += vq * vk;
                    }
                    float sum_fp32 = sum * qk_descale;

                    outptr[j] = sum_fp32;
                }
            }
        }
    }

    if (attn_mask)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const int mask_channel = attn_mask_blob.c == 1 ? 0 : q;
            const Mat& maskm = attn_mask_blob.dims == 3 ? attn_mask_blob.channel(mask_channel) : attn_mask_blob;
            Mat qk_cross_head = qk_cross.channel(q);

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
    }

    multiheadattention_softmax(qk_cross, opt);

    Mat qkv_cross;
    {
        qkv_cross.create(src_seqlen, embed_dim, 4u, opt.workspace_allocator);
        if (qkv_cross.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const Mat qk_cross_head = qk_cross.channel(q);
            const Mat v_affine_head = kv_cache ? cached_xv_blob.channel(q) : v_affine.row_range(q * embed_dim_per_head, embed_dim_per_head);
            Mat qkv_cross_head = qkv_cross.row_range(q * embed_dim_per_head, embed_dim_per_head);

            // dynamic quantize qk_cross_head per h
            Mat qk_cross_head_int8;
            Mat qk_cross_head_int8_scales;
            dynamic_quantize_2d_per_h(qk_cross_head, qk_cross_head_int8, qk_cross_head_int8_scales, opt);

            // dynamic quantize v_affine_head
            Mat v_affine_head_int8;
            float v_affine_head_int8_scale;
            dynamic_quantize_2d(v_affine_head, v_affine_head_int8, v_affine_head_int8_scale, opt);

            for (int i = 0; i < src_seqlen; i++)
            {
                const float qkv_descale = 1.f / (qk_cross_head_int8_scales[i] * v_affine_head_int8_scale);

                for (int j = 0; j < embed_dim_per_head; j++)
                {
                    const signed char* qkptr = qk_cross_head_int8.row<const signed char>(i);
                    int sum = 0;
                    for (int k = 0; k < dst_seqlen; k++)
                    {
                        const signed char v = kv_cache ? v_affine_head_int8.row<const signed char>(k)[j] : v_affine_head_int8.row<const signed char>(j)[k];
                        sum += *qkptr++ * v;
                    }
                    float sum_fp32 = sum * qkv_descale;

                    qkv_cross_head.row(j)[i] = sum_fp32;
                }
            }
        }
    }

    Mat& top_blob = top_blobs[0];
    {
        // dynamic quantize qkv_cross
        Mat qkv_cross_int8;
        Mat qkv_cross_int8_scales;
        dynamic_quantize_2d_per_w(qkv_cross, qkv_cross_int8, qkv_cross_int8_scales, opt);

        top_blob.create(qdim, src_seqlen, 4u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < src_seqlen; i++)
        {
            const signed char* kptr = (const signed char*)out_weight_data;
            float* outptr = top_blob.row(i);

            for (int j = 0; j < qdim; j++)
            {
                int sum = 0;
                for (int k = 0; k < embed_dim; k++)
                {
                    signed char vqkv = qkv_cross_int8.row<const signed char>(k)[i];
                    sum += vqkv * *kptr++;
                }
                const float out_descale = 1.f / (out_weight_data_int8_scale * qkv_cross_int8_scales[i]);
                float sum_fp32 = sum * out_descale + out_bias_data[j];

                outptr[j] = sum_fp32;
            }
        }
    }

    return 0;
}
#endif

} // namespace ncnn
