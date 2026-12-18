// Copyright 2023 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GEMM_VULKAN_H
#define LAYER_GEMM_VULKAN_H

#include "gemm.h"

namespace ncnn {

class Gemm_vulkan : public Gemm
{
public:
    Gemm_vulkan();

    virtual int load_param(const ParamDict& pd);
    virtual int create_pipeline(const Option& opt);
    virtual int destroy_pipeline(const Option& opt);

    virtual int upload_model(VkTransfer& cmd, const Option& opt);

    using Gemm::forward;
    virtual int forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const;
    virtual int forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;

protected:
    int create_pipeline_bf16_cm2(const Option& opt);
    int forward_bf16_cm2(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;

#if NCNN_WEIGHT_QUANT
    int create_pipeline_wq(const Option& opt);
    int create_pipeline_wq_int8(const Option& opt, bool fuse_convrot_quantize);
    int upload_model_wq(VkTransfer& cmd, const Option& opt);
    int forward_wq(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const;
    int forward_wq_int8(const VkMat& A, const VkMat& C, int M, int broadcast_type_C, VkMat& top_blob, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
    int create_pipeline_int8(const Option& opt);
    int upload_model_int8(VkTransfer& cmd, const Option& opt);
    int forward_int8(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const;
#endif

public:
    Mat A_data_packed;
    Mat B_data_packed;
    Mat C_data_packed;

    VkMat A_data_gpu;
    VkMat B_data_gpu;
    VkMat C_data_gpu;

    Pipeline* pipeline_gemm;
    Pipeline* pipeline_gemm_pack4;
    Pipeline* pipeline_gemm_cm2[2];

#if NCNN_WEIGHT_QUANT
    std::vector<VkMat> B_data_packed_gpu;
    std::vector<VkMat> B_data_descales_gpu;
    VkMat B_data_input_scales_gpu;
    Pipeline* pipeline_gemm_wq;
    Pipeline* pipeline_gemm_wq_cm;
    Pipeline* pipeline_gemm_convrot;
    Pipeline* pipeline_gemm_quantize_A_wq_int8;
    Pipeline* pipeline_gemm_wq_int8;
#endif // NCNN_WEIGHT_QUANT

    // bf16 cooperative matrix emulation
    Mat A_data_bf16_scales;
    Mat B_data_bf16_scales;
    Mat B_data_bf16_fallback;

    VkMat A_data_bf16_scales_gpu;
    VkMat B_data_bf16_scales_gpu;
    VkMat B_data_bf16_fallback_gpu;

    Pipeline* pipeline_gemm_pack_A_bf16s;
    Pipeline* pipeline_gemm_pack_B_bf16s;

    // subgroup
    bool use_subgroup_ops;

    // cooperative matrix
    bool use_cooperative_matrix;
    bool use_bf16_cooperative_matrix_emulation;
    int coopmat_M;
    int coopmat_N;
    int coopmat_K;
    int coopmat_subgroup_size;
    int UNROLL_SG_M;
    int UNROLL_SG_N;
    int UNROLL_SG_K;
    int UNROLL_WG_M;
    int UNROLL_WG_N;

#if NCNN_INT8
    Mat A_data_int8_packed;
    Mat B_data_int8_packed;
    Mat A_data_int8_descales;
    Mat B_data_int8_descale;

    VkMat A_data_int8_descales_gpu;
    VkMat B_data_int8_descale_gpu;

    Pipeline* pipeline_gemm_quantize_A_int8;
    Pipeline* pipeline_gemm_quantize_B_absmax_int8;
    Pipeline* pipeline_gemm_quantize_B_descale_int8;
    Pipeline* pipeline_gemm_quantize_B_int8;
#endif
};

} // namespace ncnn

#endif // LAYER_GEMM_VULKAN_H
