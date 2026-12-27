// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_MULTIHEADATTENTION_H
#define LAYER_MULTIHEADATTENTION_H

#include "layer.h"

namespace ncnn {

class MultiHeadAttention : public Layer
{
public:
    MultiHeadAttention();

    virtual int load_param(const ParamDict& pd);

    virtual int load_model(const ModelBin& mb);

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

protected:
    void resolve_bottom_blob_index(int bottom_blob_count, int& q_blob_i, int& k_blob_i, int& v_blob_i, int& attn_mask_i, int& cached_xk_i, int& cached_xv_i) const;

    static void prepare_masked_rows(Mat& scores, std::vector<int>& masked_rows);
    int project_masked_heads(const Layer* projection, Mat& context, Mat& output, const std::vector<int>& masked_rows, const Option& opt) const;

    static int kvcache_capacity(int current_capacity, int new_seqlen, int max_seqlen_hint);

    int create_or_grow_kvcache(const Mat& cache, Mat& new_cache, int new_seqlen, int num_kv_head, int head_dim, size_t elemsize, int elempack, const Option& opt) const;

#if NCNN_WEIGHT_QUANT
    int forward_wq(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
#endif

#if NCNN_INT8
    int forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
#endif

public:
    int embed_dim;
    int num_heads;
    int weight_data_size;
    int kdim;
    int vdim;
    int attn_mask;
    float scale;
    int kv_cache;

    union
    {
        int quantize_term;
        int int8_scale_term;
    };
    int weight_block_quantize;
#if NCNN_WEIGHT_QUANT
    int weight_bits;
    int weight_block_size;
    bool weight_has_input_scale;
    bool weight_dynamic_int8;
#endif

    Mat q_weight_data;
    Mat q_bias_data;
    Mat k_weight_data;
    Mat k_bias_data;
    Mat v_weight_data;
    Mat v_bias_data;
    Mat out_weight_data;
    Mat out_bias_data;

#if NCNN_INT8
    Mat q_weight_data_int8_scales;
    Mat k_weight_data_int8_scales;
    Mat v_weight_data_int8_scales;
    float out_weight_data_int8_scale;
#endif

#if NCNN_WEIGHT_QUANT
    Mat q_weight_data_quantize_scales;
    Mat k_weight_data_quantize_scales;
    Mat v_weight_data_quantize_scales;
    Mat out_weight_data_quantize_scales;
    Mat q_weight_data_input_scales;
    Mat k_weight_data_input_scales;
    Mat v_weight_data_input_scales;
    Mat out_weight_data_input_scales;
#endif
};

} // namespace ncnn

#endif // LAYER_MULTIHEADATTENTION_H
