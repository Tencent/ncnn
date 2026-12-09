// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GEMM_H
#define LAYER_GEMM_H

#include "layer.h"

namespace ncnn {

class Gemm : public Layer
{
public:
    Gemm();

    virtual int load_param(const ParamDict& pd);

    virtual int load_model(const ModelBin& mb);

    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

protected:
    bool is_weight_int8() const
    {
        return quantize_term >= 900 && quantize_term <= 902;
    }
    int get_weight_block_quantize_params(int& weight_bits, int& block_size, bool& has_input_scale) const;

#if NCNN_WEIGHT_QUANT
    int forward_weight_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
    int forward_wq_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
    int forward_weight_block_quantize(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

    int get_weight_quantize_broadcast_type_C(const std::vector<Mat>& bottom_blobs, Mat& C, int M) const;

    // fp32 weight multipliers for quantize_term 900-902, [K / 32, N] for 900 and [1, N] for 901/902
    int get_weight_int8_descales(Mat& descales) const;
#endif

#if NCNN_INT8
    int forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
#endif

public:
    float alpha;
    float beta;
    int transA;
    int transB;

    int constantA;
    int constantB;
    int constantC;
    int constantM;
    int constantN;
    int constantK;
    int constant_broadcast_type_C;
    int output_N1M;
    int output_elempack;
    int output_elemtype; // 0=auto 1=fp32
    int output_transpose;

    union
    {
        int quantize_term;
        int int8_scale_term;
    };
    int weight_block_quantize;
    int weight_block_quantize_bits;
    int weight_block_quantize_block_size;
    bool weight_block_quantize_has_input_scale;
    int weight_int8_rotation;

    int constant_TILE_M;
    int constant_TILE_N;
    int constant_TILE_K;

    // constant A / B / C
    Mat A_data;
    Mat B_data;
    Mat C_data;

#if NCNN_INT8
    Mat A_data_int8_scales;
    float B_data_int8_scale;
#endif

#if NCNN_WEIGHT_QUANT
    // block quantized constant B, one divisor per block as with the int8 scales
    Mat B_data_quantize_scales;
    // block quantized constant B with input scale, multiplied with A along K
    Mat B_data_input_scales;

    // quantize_term 900-902, these are multipliers as stored by the source format
    // 900 keeps K / 32 little-endian fp16 values per output row as raw bytes [K / 32 * 2, N]
    // 901 and 902 keep one fp32 value per output row [1, N]
    Mat B_data_descales;
#endif
};

} // namespace ncnn

#endif // LAYER_GEMM_H
