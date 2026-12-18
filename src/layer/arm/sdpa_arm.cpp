// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_arm.h"

#include <float.h>

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

#include "arm_usability.h"
#include "cpu.h"
#include "layer_type.h"

namespace ncnn {

#if NCNN_ARM82
int sdpa_attention_fp16s_asimdhp(const Mat& query, const Mat& key, const Mat& value, const Mat& attn_mask_blob, Mat& top_blob, float scale, bool packed_key, const Option& opt);
#endif

#if NCNN_BF16
static inline float sdpa_cvt(unsigned short v)
{
    return bfloat16_to_float32(v);
}

#if __ARM_NEON
static inline float32x4_t sdpa_load4(const unsigned short* p)
{
    return bfloat2float(vld1_u16(p));
}

static inline float32x4_t sdpa_load4_dup(const unsigned short* p)
{
    return vdupq_n_f32(bfloat16_to_float32(*p));
}
#endif // __ARM_NEON
#endif // NCNN_BF16

#include "sdpa_attention.h"
#include "sdpa_kvcache.h"

SDPA_arm::SDPA_arm()
{
#if NCNN_ARM82
    support_fp16_storage = cpu_support_arm_asimdhp();
#endif

#if NCNN_BF16
    support_bf16_storage = true;
#endif

    qk_gemm = 0;
    qkv_gemm = 0;
    qk_softmax = 0;
}

int SDPA_arm::create_pipeline(const Option& _opt)
{
    if (!int8_scale_term)
        return 0;

    Option opt = _opt;
    opt.use_packing_layout = false;
    support_bf16_storage = false;

    opt.use_fp16_storage &= support_fp16_storage;
    opt.use_bf16_storage &= support_bf16_storage;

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

        pd.set(0, scale);                         // alpha
        pd.set(1, 1.f / scale);                   // beta
        pd.set(2, 0);                             // transA (Q: Seq x Embed)
        pd.set(3, 1);                             // transB (K: Seq x Embed -> K^T: Embed x Seq) => Q * K^T
        pd.set(4, 0);                             // constantA
        pd.set(5, 0);                             // constantB
        pd.set(6, attn_mask ? 0 : 1);             // constantC (if mask exists, use it)
        pd.set(7, 0);                             // M
        pd.set(8, 0);                             // N
        pd.set(9, 0);                             // K
        pd.set(10, attn_mask ? 3 : -1);           // constant_broadcast_type_C (MxN)
        pd.set(11, 0);                            // output_N1M
        pd.set(12, 1);                            // output_elempack
        pd.set(13, opt.use_fp16_storage ? 0 : 1); // output_elemtype = auto/fp32
#if NCNN_INT8
        pd.set(18, int8_scale_term);
#endif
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
        pd.set(0, 1.f);                           // alpha
        pd.set(1, 1.f);                           // beta
        pd.set(2, 0);                             // transA (Attn: Seq x Seq)
        pd.set(3, 0);                             // transB (V: Seq x Embed) => Attn * V
        pd.set(4, 0);                             // constantA
        pd.set(5, 0);                             // constantB
        pd.set(6, 1);                             // constantC (None)
        pd.set(7, 0);                             // M
        pd.set(8, 0);                             // N
        pd.set(9, 0);                             // K
        pd.set(10, -1);                           // constant_broadcast_type_C
        pd.set(11, 0);                            // output_N1M
        pd.set(12, 1);                            // output_elempack
        pd.set(13, opt.use_fp16_storage ? 0 : 1); // output_elemtype = auto/fp32
        pd.set(14, 0);                            // output_transpose
#if NCNN_INT8
        pd.set(18, int8_scale_term);
#endif
        qkv_gemm->load_param(pd);
        qkv_gemm->load_model(ModelBinFromMatArray(0));
        Option opt1 = opt;
        opt1.num_threads = 1;
        qkv_gemm->create_pipeline(opt1);
    }

    return 0;
}

int SDPA_arm::destroy_pipeline(const Option& _opt)
{
    Option opt = _opt;
    opt.use_fp16_storage &= support_fp16_storage;
    opt.use_bf16_storage &= support_bf16_storage;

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

int SDPA_arm::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& _opt) const
{
#if NCNN_BATCH
    if (kv_cache && bottom_blobs[0].n > 1)
        return -1;
#endif // NCNN_BATCH

    Option opt = _opt;
    opt.use_fp16_storage &= support_fp16_storage;
    opt.use_bf16_storage &= support_bf16_storage;

    if (int8_scale_term)
        opt.use_packing_layout = false;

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

    const size_t elemsize = query.elemsize;

    bool packed_key = false;
#if __ARM_NEON
    packed_key = kv_cache && opt.use_packing_layout;
#endif // __ARM_NEON

    Mat key;
    Mat value;
    if (kv_cache)
    {
        Mat& cached_key = top_blobs[1];
        Mat& cached_value = top_blobs[2];

        int retk = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, num_group, embed_dim, cur_key.elemsize, cur_key.elempack, opt, packed_key ? 4 : 1);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, num_group, out_embed_dim, cur_value.elemsize, cur_value.elempack, opt);
        if (retv != 0)
            return retv;

        const int nT = cur_seqlen >= 4 ? std::min(opt.num_threads, num_group) : 1;
        #pragma omp parallel for num_threads(nT)
        for (int q = 0; q < num_group; q++)
        {
            Mat key_head = cached_key.channel(q);
            Mat value_head = cached_value.channel(q);
#if __ARM_NEON
            if (packed_key)
            {
                if (cur_key.elembits() == 32)
                    sdpa_append_key<float>(cur_key.channel(q), key_head, past_seqlen);
                else
                    sdpa_append_key<unsigned short>(cur_key.channel(q), key_head, past_seqlen);
            }
            else
#endif // __ARM_NEON
            {
                memcpy(key_head.row<unsigned char>(past_seqlen), cur_key.channel(q), (size_t)embed_dim * cur_seqlen * cur_key.elemsize);
            }
            memcpy(value_head.row<unsigned char>(past_seqlen), cur_value.channel(q), (size_t)out_embed_dim * cur_seqlen * cur_value.elemsize);
        }

        key = cached_key;
        value = cached_value;
    }
    else
    {
        key = cur_key;
        value = cur_value;
    }

    if (!int8_scale_term)
    {
        const float _scale = scale == 0.f ? 1.f / sqrtf(embed_dim) : scale;
        Mat& top_blob = top_blobs[0];
        top_blob.create(out_embed_dim, src_seqlen, num_heads, opt.use_fp16_storage ? elemsize : 4u, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

#if NCNN_ARM82
        if (opt.use_fp16_storage && query.elembits() == 16)
            return sdpa_attention_fp16s_asimdhp(query, key, value, attn_mask_blob, top_blob, _scale, packed_key, opt);
#endif
#if NCNN_BF16
        if (opt.use_bf16_storage && query.elembits() == 16)
            return sdpa_attention<unsigned short, float>(query, key, value, attn_mask_blob, top_blob, _scale, packed_key, opt);
#endif
        return sdpa_attention<float, float>(query, key, value, attn_mask_blob, top_blob, _scale, packed_key, opt);
    }

    const int num_heads_per_group = num_heads / num_group;
    Mat qk_cross(dst_seqlen, src_seqlen, num_heads, elemsize, opt.workspace_allocator);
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

        pd.set(0, _scale);                        // alpha
        pd.set(1, 1.f / _scale);                  // beta
        pd.set(2, 0);                             // transA (Q: Seq x Embed)
        pd.set(3, 1);                             // transB (K: Seq x Embed -> K^T: Embed x Seq) => Q * K^T
        pd.set(4, 0);                             // constantA
        pd.set(5, 0);                             // constantB
        pd.set(6, attn_mask ? 0 : 1);             // constantC (if mask exists, use it)
        pd.set(7, 0);                             // M
        pd.set(8, 0);                             // N
        pd.set(9, 0);                             // K
        pd.set(10, attn_mask ? 3 : -1);           // constant_broadcast_type_C (MxN)
        pd.set(11, 0);                            // output_N1M
        pd.set(12, 1);                            // output_elempack
        pd.set(13, opt.use_fp16_storage ? 0 : 1); // output_elemtype = auto/fp32
#if NCNN_INT8
        pd.set(18, int8_scale_term);
#endif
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
        qk_bottom_blobs.push_back(query.channel(i));                     // Q: [Seq, Embed]
        qk_bottom_blobs.push_back(key.channel(i / num_heads_per_group)); // K: [DstSeq, Embed]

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

    Mat& top_blob = top_blobs[0];
    top_blob.create(out_embed_dim, src_seqlen, num_heads, elemsize, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // attn * v
    std::vector<int> retqkvs(num_heads);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int i = 0; i < num_heads; i++)
    {
        std::vector<Mat> qkv_bottom_blobs(2);
        qkv_bottom_blobs[0] = qk_cross.channel(i);
        qkv_bottom_blobs[1] = value.channel(i / num_heads_per_group);

        std::vector<Mat> qkv_top_blobs(1);
        qkv_top_blobs[0] = top_blob.channel(i); // Output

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

} // namespace ncnn
