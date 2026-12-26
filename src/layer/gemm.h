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
    int resolve_broadcast_type_C(const Mat& C, int M, int N) const;

#if NCNN_WEIGHT_QUANT
    int forward_wq(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

    int create_codebook(Mat& codebook) const;
    Mat scale_C_wq(const Mat& C, Allocator* allocator) const;

    bool is_block_int8() const;
    bool is_k_quant() const;
    bool use_wq_int8(const Option& opt) const;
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

    int constant_TILE_M;
    int constant_TILE_N;
    int constant_TILE_K;
    int weight_rotation; // regular Hadamard group size, 0=none

#if NCNN_WEIGHT_QUANT
    int weight_group_size; // relative scale group for the ConvRot codebook
    int weight_scale_fp32;
    int weight_bits;       // 0=unquantized or legacy int8, 4/6/8=quantized B
    int weight_block_size; // 0=per output channel
    int weight_scale_type; // 0=fp32 divisor 1=fp32 multiplier 2=fp16 multiplier 3=fp32 block multipliers with byte coefficients
    bool weight_has_input_scale;
    bool weight_dynamic_int8;
#endif // NCNN_WEIGHT_QUANT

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

    // 900 and 903 store one little-endian fp16 multiplier per 32 weights
    // 904 and 905 store two or one fp32 multipliers per 256 weights
    // 901, 902, 906 and 907 store one fp32 multiplier per output row
    Mat B_data_descales;
    // k-quant sub-block coefficients or convrot group scales
    Mat B_data_rel_scales;
    Mat B_data_codebook;
#endif
};

#if NCNN_WEIGHT_QUANT
// round codebook levels to nearest even regardless of the current rounding mode
static inline signed char float2int8_rne(float v)
{
    const float a = std::min(fabsf(v), 127.f);
    int q = (int)a;
    if (a > q + 0.5f || (a == q + 0.5f && (q & 1)))
        q++;
    return (signed char)(v < 0.f ? -q : q);
}
#endif // NCNN_WEIGHT_QUANT

} // namespace ncnn

#endif // LAYER_GEMM_H
