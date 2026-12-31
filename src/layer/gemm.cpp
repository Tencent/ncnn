// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm.h"

#include <limits.h>

#include "cpu.h"

namespace ncnn {

Gemm::Gemm()
{
    one_blob_only = false;
    support_inplace = false;
}

int Gemm::load_param(const ParamDict& pd)
{
    alpha = pd.get(0, 1.f);
    beta = pd.get(1, 1.f);
    transA = pd.get(2, 0);
    transB = pd.get(3, 0);
    constantA = pd.get(4, 0);
    constantB = pd.get(5, 0);
    constantC = pd.get(6, 0);
    constantM = pd.get(7, 0);
    constantN = pd.get(8, 0);
    constantK = pd.get(9, 0);
    constant_broadcast_type_C = pd.get(10, 0);
    output_N1M = pd.get(11, 0);
    output_elempack = pd.get(12, 0);
    output_elemtype = pd.get(13, 0);
    output_transpose = pd.get(14, 0);
    quantize_term = pd.get(18, 0);
    constant_TILE_M = pd.get(20, 0);
    constant_TILE_N = pd.get(21, 0);
    constant_TILE_K = pd.get(22, 0);
    weight_rotation = pd.get(23, 0);

#if NCNN_WEIGHT_QUANT
    const bool has_codebook = quantize_term == 906 || quantize_term == 907;
    weight_group_size = has_codebook ? pd.get(24, 0) : 0;
    weight_scale_fp32 = has_codebook ? pd.get(25, 0) : 0;

    weight_bits = 0;
    weight_block_size = 0;
    weight_scale_type = 0;
    weight_has_input_scale = false;
    weight_dynamic_int8 = false;
#endif // NCNN_WEIGHT_QUANT

    if (output_elempack < 0)
    {
        NCNN_LOGE("Gemm invalid output_elempack %d", output_elempack);
        return -1;
    }

    if (quantize_term == 4 || quantize_term == 5 || quantize_term == 6)
    {
        NCNN_LOGE("Gemm unsupported quantize_term %d", quantize_term);
        return -1;
    }

    if (weight_rotation != 0)
    {
        int group = weight_rotation;
        while (group > 1 && group % 4 == 0)
            group /= 4;
        if ((quantize_term != 901 && quantize_term != 902 && quantize_term != 906 && quantize_term != 907) || weight_rotation < 4 || group != 1 || constantK % weight_rotation != 0)
        {
            NCNN_LOGE("Gemm unsupported rotation group %d for quantize_term=%d K=%d", weight_rotation, quantize_term, constantK);
            return -1;
        }
    }

    if (quantize_term >= 400)
    {
#if NCNN_WEIGHT_QUANT
        if (quantize_term == 900 || quantize_term == 903)
        {
            weight_bits = quantize_term == 900 ? 8 : 4;
            weight_block_size = 32;
            weight_scale_type = 2;
            weight_dynamic_int8 = true;
        }
        else if (quantize_term == 904 || quantize_term == 905)
        {
            weight_bits = quantize_term == 904 ? 4 : 6;
            weight_block_size = quantize_term == 904 ? 32 : 16;
            weight_scale_type = 3;
            weight_dynamic_int8 = true;
        }
        else if (has_codebook)
        {
            if (!weight_rotation || constantK % 16 != 0 || weight_group_size < 4 || constantK % weight_group_size != 0
                    || (16 % weight_group_size != 0 && weight_group_size % 16 != 0) || (weight_scale_fp32 != 0 && weight_scale_fp32 != 1))
            {
                NCNN_LOGE("Gemm invalid codebook parameters K=%d rotation=%d group_size=%d scale_fp32=%d", constantK, weight_rotation, weight_group_size, weight_scale_fp32);
                return -1;
            }

            weight_bits = 4;
            weight_scale_type = 1;
            weight_dynamic_int8 = quantize_term == 906;
        }
        else if (quantize_term == 901 || quantize_term == 902)
        {
            weight_bits = 8;
            weight_scale_type = 1;
            weight_dynamic_int8 = quantize_term == 902;
        }
        else
        {
            weight_bits = quantize_term / 100;
            const int format = quantize_term % 100 / 10;
            const int block = quantize_term % 10;
            if ((weight_bits != 4 && weight_bits != 6 && weight_bits != 8) || format > (weight_bits == 4 ? 3 : 1) || block > 2)
            {
                NCNN_LOGE("Gemm unsupported quantize_term %d", quantize_term);
                return -1;
            }

            weight_block_size = 32 << block;
            weight_has_input_scale = format == 1 || format == 3;
            weight_dynamic_int8 = format >= 2;
        }

        if (constantA != 0 || constantB != 1 || transB != 1 || (output_elemtype != 0 && output_elemtype != 1))
        {
            NCNN_LOGE("Gemm unsupported weight quantization layout");
            return -1;
        }

        if (constantN <= 0 || constantK <= 0)
            return -1;

#if NCNN_VALIDATION
        if ((transA != 0 && transA != 1) || (output_transpose != 0 && output_transpose != 1) || (output_N1M != 0 && output_N1M != 1))
            return -1;
#endif // NCNN_VALIDATION

        if (weight_scale_type != 0 && constantN > INT_MAX / constantK)
            return -1;

        if ((weight_scale_type == 2 || is_k_quant()) && constantK % weight_block_size != 0)
        {
            NCNN_LOGE("Gemm invalid K=%d for quantize_term=%d", constantK, quantize_term);
            return -1;
        }

        if (weight_dynamic_int8 && !weight_block_size && constantK > INT_MAX / (128 * 128))
        {
            NCNN_LOGE("Gemm K exceeds int32 accumulation range for channel-wise int8");
            return -1;
        }

        // only the original block int8 kernels accept packed and half precision input
        if (!is_block_int8())
        {
            support_packing = false;
            support_fp16_storage = false;
            support_bf16_storage = false;
        }
#else
        NCNN_LOGE("please build ncnn with NCNN_WEIGHT_QUANT enabled for weight quantized inference");
        return -1;
#endif // NCNN_WEIGHT_QUANT
    }
    else if (quantize_term)
    {
#if !NCNN_INT8
        NCNN_LOGE("please build ncnn with NCNN_INT8 enabled for int8 inference");
        return -1;
#endif
    }

#if NCNN_VALIDATION
    if (constantA == 1 && (constantM <= 0 || constantK <= 0))
        return -1;

    if (constantB == 1 && (constantN <= 0 || constantK <= 0))
        return -1;

    if (constantC == 1 && (constant_broadcast_type_C < -1 || constant_broadcast_type_C > 4))
    {
        NCNN_LOGE("constant_broadcast_type_C must be -1 or 0~4 when constantC enabled");
        return -1;
    }
#endif // NCNN_VALIDATION

    if (constantA == 0 && constantB == 1 && constantC == 1)
        one_blob_only = true;

    if (constantA == 1 && constantB == 0 && constantC == 1)
        one_blob_only = true;

    if (constantA == 1 && constantB == 1 && constantC == 0)
        one_blob_only = true;

    return 0;
}

int Gemm::load_model(const ModelBin& mb)
{
    if (constantA == 1)
    {
        if (transA == 0)
            A_data = mb.load(constantK, constantM, 0);
        else
            A_data = mb.load(constantM, constantK, 0);
        if (A_data.empty())
            return -100;
    }

    if (constantB == 1)
    {
        if (transB == 0)
            B_data = mb.load(constantN, constantK, 0);
#if NCNN_WEIGHT_QUANT
        else if (weight_scale_type != 0 && weight_bits == 8)
            B_data = mb.load(constantK, constantN, 3);
        else if (weight_bits)
        {
            const int packed_k_bytes = (int)(((uint64_t)constantK * weight_bits + 7) / 8);
            if (constantN > INT_MAX / packed_k_bytes)
                return -100;
            B_data = mb.load(packed_k_bytes, constantN, weight_bits);
        }
#endif // NCNN_WEIGHT_QUANT
        else
            B_data = mb.load(constantK, constantN, 0);
        if (B_data.empty())
            return -100;
    }

    if (constantC == 1 && constant_broadcast_type_C != -1)
    {
        if (constant_broadcast_type_C == 0)
            C_data = mb.load(1, 0);
        if (constant_broadcast_type_C == 1)
            C_data = mb.load(constantM, 0);
        if (constant_broadcast_type_C == 2)
            C_data = mb.load(1, constantM, 0);
        if (constant_broadcast_type_C == 3)
            C_data = mb.load(constantN, constantM, 0);
        if (constant_broadcast_type_C == 4)
            C_data = mb.load(constantN, 1, 0);
        if (C_data.empty())
            return -100;
    }

#if NCNN_WEIGHT_QUANT
    if (weight_scale_type != 0)
    {
        if (weight_scale_type == 2)
            B_data_descales = mb.load(constantK / 32 * 2, constantN, 3);
        else if (is_k_quant())
        {
            const int blocks = (constantK - 1) / 256 + 1;
            B_data_descales = mb.load(quantize_term == 904 ? blocks * 2 : blocks, constantN, 1);
        }
        else
            B_data_descales = mb.load(1, constantN, 1);
        if (B_data_descales.empty())
            return -100;

        if (is_k_quant())
        {
            B_data_rel_scales = mb.load(constantK / 16, constantN, 3);
            if (B_data_rel_scales.empty())
                return -100;
        }
        else if (weight_group_size)
        {
            B_data_rel_scales = mb.load(constantK / weight_group_size, constantN, weight_scale_fp32 ? 1 : 3);
            B_data_codebook = mb.load(16, 1);
            if (B_data_rel_scales.empty() || B_data_codebook.empty())
                return -100;
        }
    }
    else if (weight_bits)
    {
        const int block_count = (constantK - 1) / weight_block_size + 1;

        B_data_quantize_scales = mb.load(block_count, constantN, 1);
        if (B_data_quantize_scales.empty())
            return -100;

        if (weight_has_input_scale)
        {
            B_data_input_scales = mb.load(constantK, 1);
            if (B_data_input_scales.empty())
                return -100;
        }
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    if (quantize_term && quantize_term < 400)
    {
        if (constantA == 1)
        {
            A_data_int8_scales = mb.load(constantM, 1);
        }

        if (constantB == 1)
        {
            B_data_int8_scale = mb.load(1, 1)[0];
        }
    }
#endif // NCNN_INT8

    return 0;
}

static void gemm_transB(const Mat& A, const Mat& BT, const Mat& C, Mat& top_blob, float alpha, float beta, int broadcast_type_C, int output_transpose, const Option& opt)
{
    const int M = A.dims == 3 ? A.c : A.h;
    const int N = BT.dims == 3 ? BT.c : BT.h;
    const int K = A.w; // assert A.w == BT.w

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int i = 0; i < M; i++)
    {
        const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

        const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
        const size_t BT_hstep = BT.dims == 3 ? BT.cstep : (size_t)BT.w;

        const float* ptrA = (const float*)A + i * A_hstep;
        const float* ptrC = C;

        for (int j = 0; j < N; j++)
        {
            const float* ptrBT = (const float*)BT + j * BT_hstep;

            float sum = 0.f;
            if (ptrC)
            {
                if (broadcast_type_C == 0)
                {
                    sum = ptrC[0];
                }
                if (broadcast_type_C == 1)
                {
                    sum = ptrC[i];
                }
                if (broadcast_type_C == 2)
                {
                    sum = ptrC[i];
                }
                if (broadcast_type_C == 3)
                {
                    sum = ptrC[i * N + j];
                }
                if (broadcast_type_C == 4)
                {
                    sum = ptrC[j];
                }

                sum *= beta;
            }

            for (int k = 0; k < K; k++)
            {
                sum += ptrA[k] * ptrBT[k];
            }

            sum *= alpha;

            if (output_transpose)
            {
                top_blob[j * out_hstep + i] = sum;
            }
            else
            {
                top_blob[i * out_hstep + j] = sum;
            }
        }
    }
}

int Gemm::resolve_broadcast_type_C(const Mat& C, int M, int N) const
{
    if (constantC)
        return constant_broadcast_type_C;

    if (C.dims == 1 && C.w * C.elempack == N)
        return 4;
    if (C.dims == 2 && C.w == N && C.h * C.elempack == 1)
        return 4;
    if (C.dims == 2 && C.w == N && C.h * C.elempack == M)
        return 3;
    if (C.dims == 2 && C.w == 1 && C.h * C.elempack == M)
        return 2;
    if (C.dims == 1 && C.w * C.elempack == M)
        return 1;

    return C.dims == 0 ? -1 : 0;
}

int Gemm::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    std::vector<Mat> bottom_blobs(1, bottom_blob);
    std::vector<Mat> top_blobs(1, top_blob);
    int ret = forward(bottom_blobs, top_blobs, opt);
    top_blob = top_blobs[0];
    return ret;
}

int Gemm::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
#if NCNN_WEIGHT_QUANT
    if (weight_bits)
        return forward_wq(bottom_blobs, top_blobs, opt);
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    if (quantize_term)
        return forward_int8(bottom_blobs, top_blobs, opt);
#endif // NCNN_INT8

    const Mat& A0 = constantA ? A_data : bottom_blobs[0];
    const Mat& B0 = constantB ? B_data : constantA ? bottom_blobs[0] : bottom_blobs[1];

    size_t elemsize = A0.elemsize;

    Mat A;
    if (transA == 0)
    {
        A = A0;
    }
    else
    {
        // transpose A to row-major
        A.create((A0.dims == 3 ? A0.c : A0.h), A0.w, elemsize, opt.workspace_allocator);
        if (A.empty())
            return -100;

        const size_t A0_hstep = A0.dims == 3 ? A0.cstep : (size_t)A0.w;

        for (int i = 0; i < A.h; i++)
        {
            float* ptr = A.row(i);
            for (int j = 0; j < A.w; j++)
            {
                ptr[j] = A0[j * A0_hstep + i];
            }
        }
    }

    Mat BT;
    if (transB == 0)
    {
        // transpose B to col-major
        BT.create((B0.dims == 3 ? B0.c : B0.h), B0.w, elemsize, opt.workspace_allocator);
        if (BT.empty())
            return -100;

        const size_t B0_hstep = B0.dims == 3 ? B0.cstep : (size_t)B0.w;

        for (int i = 0; i < BT.h; i++)
        {
            float* ptr = BT.row(i);
            for (int j = 0; j < BT.w; j++)
            {
                ptr[j] = B0[j * B0_hstep + i];
            }
        }
    }
    else
    {
        BT = B0;
    }

    const int M = A.dims == 3 ? A.c : A.h;
    const int N = BT.dims == 3 ? BT.c : BT.h;

    Mat C;
    if (constantC)
    {
        C = C_data;
    }
    else if (constantA && constantB && bottom_blobs.size() == 1)
    {
        C = bottom_blobs[0];
    }
    else if ((constantA || constantB) && bottom_blobs.size() == 2)
    {
        C = bottom_blobs[1];
    }
    else if (bottom_blobs.size() == 3)
    {
        C = bottom_blobs[2];
    }
    const int broadcast_type_C = resolve_broadcast_type_C(C, M, N);

    Mat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N, elemsize, opt.blob_allocator);
        else
            top_blob.create(M, N, elemsize, opt.blob_allocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M, elemsize, opt.blob_allocator);
        else
            top_blob.create(N, M, elemsize, opt.blob_allocator);
    }
    if (top_blob.empty())
        return -100;

    gemm_transB(A, BT, C, top_blob, alpha, beta, broadcast_type_C, output_transpose, opt);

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

#if NCNN_INT8
static void gemm_transB_int8(const Mat& A_int8, const Mat& BT_int8, const Mat& A_int8_scales, float BT_int8_scale, const Mat& C, Mat& top_blob, float alpha, float beta, int broadcast_type_C, int output_transpose, const Option& opt)
{
    const int M = A_int8.h;
    const int N = BT_int8.h;
    const int K = A_int8.w; // assert A_int8.w == BT_int8.w

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int i = 0; i < M; i++)
    {
        const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

        const signed char* ptrA = A_int8.row<const signed char>(i);
        const float* ptrC = C;

        const float descale = 1.f / (A_int8_scales[i] * BT_int8_scale);

        for (int j = 0; j < N; j++)
        {
            const signed char* ptrBT = BT_int8.row<const signed char>(j);

            int sum = 0;
            for (int k = 0; k < K; k++)
            {
                sum += ptrA[k] * ptrBT[k];
#if __mips_loongson_mmi && !__mips_msa
                // workaround gcc mis-vectorization on loongson-mmi
                asm volatile("" ::
                             : "memory");
#endif
            }

            float sum_fp32 = sum * descale;

            if (ptrC)
            {
                float c = 0.f;
                if (broadcast_type_C == 0)
                {
                    c = ptrC[0];
                }
                if (broadcast_type_C == 1)
                {
                    c = ptrC[i];
                }
                if (broadcast_type_C == 2)
                {
                    c = ptrC[i];
                }
                if (broadcast_type_C == 3)
                {
                    c = ptrC[i * N + j];
                }
                if (broadcast_type_C == 4)
                {
                    c = ptrC[j];
                }

                sum_fp32 += c * beta;
            }

            sum_fp32 *= alpha;

            if (output_transpose)
            {
                top_blob[j * out_hstep + i] = sum_fp32;
            }
            else
            {
                top_blob[i * out_hstep + j] = sum_fp32;
            }
        }
    }
}
int Gemm::forward_int8(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& A0 = constantA ? A_data : bottom_blobs[0];
    const Mat& B0 = constantB ? B_data : constantA ? bottom_blobs[0] : bottom_blobs[1];

    Mat A;
    if (transA == 0)
    {
        A = A0;
    }
    else
    {
        // transpose A to row-major
        if (A0.elemsize == 1)
        {
            A.create(A0.h, A0.w, (size_t)1u, 1, opt.workspace_allocator);
            if (A.empty())
                return -100;

            for (int i = 0; i < A.h; i++)
            {
                signed char* ptr = A.row<signed char>(i);
                for (int j = 0; j < A.w; j++)
                {
                    ptr[j] = A0.row<const signed char>(j)[i];
                }
            }
        }
        else
        {
            A.create(A0.dims == 3 ? A0.c : A0.h, A0.w, (size_t)4u, 1, opt.workspace_allocator);
            if (A.empty())
                return -100;

            for (int i = 0; i < A.h; i++)
            {
                float* ptr = A.row(i);
                for (int j = 0; j < A.w; j++)
                {
                    ptr[j] = A0.dims == 3 ? A0.channel(j)[i] : A0.row(j)[i];
                }
            }
        }
    }

    // dynamic quantize A
    Mat A_int8 = A;
    Mat A_int8_scales = A_data_int8_scales;
    if (A_int8.elemsize != 1)
    {
        A_int8.create(A.w, A.dims == 3 ? A.c : A.h, (size_t)1u, 1, opt.workspace_allocator);
        if (A_int8.empty())
            return -100;
        A_int8_scales.create(A_int8.h, (size_t)4u, 1, opt.workspace_allocator);
        if (A_int8_scales.empty())
            return -100;

        for (int i = 0; i < A_int8.h; i++)
        {
            const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
            const float* ptr = (const float*)A + i * A_hstep;

            float absmax = 0.f;
            for (int k = 0; k < A_int8.w; k++)
            {
                absmax = std::max(absmax, (float)fabs(ptr[k]));
            }

            float A_int8_scale = absmax == 0.f ? 1.f : 127.f / absmax;
            A_int8_scales[i] = A_int8_scale;

            signed char* ptrAi = A_int8.row<signed char>(i);

            for (int k = 0; k < A_int8.w; k++)
            {
                ptrAi[k] = float2int8(ptr[k] * A_int8_scale);
            }
        }
    }

    // dynamic quantize B
    Mat B0_int8 = B0;
    float B_int8_scale = B_data_int8_scale;
    if (B0_int8.elemsize != 1)
    {
        B0_int8.create(B0.w, B0.dims == 3 ? B0.c : B0.h, (size_t)1u, 1, opt.workspace_allocator);
        if (B0_int8.empty())
            return -100;

        float absmax = 0.f;
        for (int i = 0; i < B0_int8.h; i++)
        {
            const size_t B_hstep = B0.dims == 3 ? B0.cstep : (size_t)B0.w;
            const float* ptr = (const float*)B0 + i * B_hstep;

            for (int k = 0; k < B0_int8.w; k++)
            {
                absmax = std::max(absmax, (float)fabs(ptr[k]));
            }
        }

        B_int8_scale = absmax == 0.f ? 1.f : 127.f / absmax;

        for (int i = 0; i < B0_int8.h; i++)
        {
            const size_t B_hstep = B0.dims == 3 ? B0.cstep : (size_t)B0.w;
            const float* ptr = (const float*)B0 + i * B_hstep;

            signed char* ptrBi = B0_int8.row<signed char>(i);

            for (int k = 0; k < B0_int8.w; k++)
            {
                ptrBi[k] = float2int8(ptr[k] * B_int8_scale);
            }
        }
    }

    Mat BT_int8;
    if (transB == 0)
    {
        // transpose B to col-major
        BT_int8.create(B0_int8.h, B0_int8.w, (size_t)1u, 1, opt.workspace_allocator);
        if (BT_int8.empty())
            return -100;

        for (int i = 0; i < BT_int8.h; i++)
        {
            signed char* ptr = BT_int8.row<signed char>(i);
            for (int j = 0; j < BT_int8.w; j++)
            {
                ptr[j] = B0_int8.row<const signed char>(j)[i];
            }
        }
    }
    else
    {
        BT_int8 = B0_int8;
    }

    const int M = A_int8.h;
    const int N = BT_int8.h;

    Mat C;
    if (constantC)
    {
        C = C_data;
    }
    else if (constantA && constantB && bottom_blobs.size() == 1)
    {
        C = bottom_blobs[0];
    }
    else if ((constantA || constantB) && bottom_blobs.size() == 2)
    {
        C = bottom_blobs[1];
    }
    else if (bottom_blobs.size() == 3)
    {
        C = bottom_blobs[2];
    }
    const int broadcast_type_C = resolve_broadcast_type_C(C, M, N);

    Mat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N, 4u, opt.blob_allocator);
        else
            top_blob.create(M, N, 4u, opt.blob_allocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M, 4u, opt.blob_allocator);
        else
            top_blob.create(N, M, 4u, opt.blob_allocator);
    }
    if (top_blob.empty())
        return -100;

    gemm_transB_int8(A_int8, BT_int8, A_int8_scales, B_int8_scale, C, top_blob, alpha, beta, broadcast_type_C, output_transpose, opt);

    return 0;
}
#endif // NCNN_INT8

#if NCNN_WEIGHT_QUANT
static void convrot(float* ptr, int K, int group)
{
    // kronecker powers of the normalized regular 4x4 hadamard matrix
    for (int stride = 1; stride < group; stride *= 4)
    {
        for (int k = 0; k < K; k += stride * 4)
        {
            for (int kk = 0; kk < stride; kk++)
            {
                float* v = ptr + k + kk;
                const float a = v[0];
                const float b = v[stride];
                const float c = v[stride * 2];
                const float d = v[stride * 3];
                const float sum = (a + b + c + d) * 0.5f;
                v[0] = sum - d;
                v[stride] = sum - c;
                v[stride * 2] = sum - b;
                v[stride * 3] = sum - a;
            }
        }
    }
}

static void quantize_A_row_int8(const float* ptrA, signed char* outptr, float* descales, int* sums, int K, int block_size)
{
    for (int k = 0; k < K; k += block_size)
    {
        const int kend = std::min(k + block_size, K);
        float absmax = 0.f;
        for (int kk = k; kk < kend; kk++)
            absmax = std::max(absmax, fabsf(ptrA[kk]));

        const float scale = absmax <= 3.7322e-37f ? 0.f : 127.f / absmax;
        for (int kk = k; kk < kend; kk++)
            outptr[kk] = float2int8(ptrA[kk] * scale);

        *descales++ = absmax / 127.f;
    }

    // q4_k shares the activation sums across all output channels
    if (sums)
    {
        for (int k = 0; k < K; k += 32)
        {
            int sum = 0;
            for (int kk = 0; kk < 32; kk++)
                sum += outptr[k + kk];
            *sums++ = sum;
        }
    }
}

static inline float get_C_wq(const float* ptrC, int broadcast_type_C, int i, int j, int N)
{
    if (!ptrC)
        return 0.f;

    if (broadcast_type_C == 0)
        return ptrC[0];
    if (broadcast_type_C == 1 || broadcast_type_C == 2)
        return ptrC[i];
    if (broadcast_type_C == 3)
        return ptrC[(size_t)i * N + j];
    if (broadcast_type_C == 4)
        return ptrC[j];

    return 0.f;
}

// convrot uses finite e4m3 values with exponent 15
static inline float float8_e4m3_to_float32(unsigned char v)
{
    const int e = (v >> 3) & 15;
    const int m = v & 7;
    const float x = e == 0 ? m * (1.f / 512) : (8 + m) * (1 << e) * (1.f / 1024);
    return v & 128 ? -x : x;
}

static inline int unpack_int6(const unsigned char* ptr, int k)
{
    const size_t offset = (size_t)(k / 4) * 3 + k % 4 * 6 / 8;
    const int shift = k % 4 * 6 % 8;
    unsigned int v = ptr[offset];
    if (shift > 2)
        v |= (unsigned int)ptr[offset + 1] << 8;
    const int w = (v >> shift) & 63;
    return (w ^ 32) - 32;
}

static void unpack_B_row_wq(const Mat& B, const Mat& B_rel_scales, const Mat& codebook, signed char* outptr, int j, int K, int weight_bits, int group_size, int quantize_term)
{
    const unsigned char* ptr = B.row<const unsigned char>(j);
    if (group_size)
    {
        for (int k = 0; k < K; k += group_size)
        {
            const int g = k / group_size;
            const float scale = B_rel_scales.elemsize == 1u ? float8_e4m3_to_float32(B_rel_scales.row<const unsigned char>(j)[g]) : B_rel_scales.row(j)[g];
            for (int kk = k; kk < k + group_size; kk++)
            {
                const int q = (ptr[kk / 2] >> (kk % 2 * 4)) & 15;
                outptr[kk] = float2int8_rne(codebook[q] * scale);
            }
        }
    }
    else if (weight_bits == 4)
    {
        for (int k = 0; k < K; k++)
        {
            const int q = (ptr[k / 2] >> (k % 2 * 4)) & 15;
            outptr[k] = quantize_term == 904 ? q : (q ^ 8) - 8;
        }
    }
    else
    {
        for (int k = 0; k < K; k++)
            outptr[k] = unpack_int6(ptr, k);
    }
}

static inline float get_B_descale_wq(const Mat& B_scales, const Mat& B_rel_scales, int weight_scale_type, int quantize_term, int j, int k, int g, float& m)
{
    m = 0.f;
    if (weight_scale_type == 0)
        return 1.f / B_scales.row(j)[g];
    if (weight_scale_type == 1)
        return B_scales[j];
    if (weight_scale_type == 2)
    {
        const unsigned char* ptr = B_scales.row<const unsigned char>(j) + g * 2;
        return float16_to_float32(ptr[0] | (ptr[1] << 8));
    }

    if (quantize_term == 904)
    {
        const float* descales = B_scales.row(j) + k / 256 * 2;
        const unsigned char* scales = B_rel_scales.row<const unsigned char>(j) + g * 2;
        m = descales[1] * scales[1];
        return descales[0] * scales[0];
    }

    return B_scales.row(j)[k / 256] * B_rel_scales.row<const signed char>(j)[g];
}

int Gemm::create_codebook(Mat& codebook) const
{
    if (weight_scale_fp32)
    {
        codebook = B_data_codebook;
        return 0;
    }

    // one table of 16 levels for each fp8 e4m3 scale
    Mat table(16, 256, (size_t)1u);
    if (table.empty())
        return -100;

    for (int g = 0; g < 256; g++)
    {
        const float scale = float8_e4m3_to_float32((unsigned char)g);
        signed char* ptr = table.row<signed char>(g);
        for (int i = 0; i < 16; i++)
            ptr[i] = float2int8_rne(B_data_codebook[i] * scale);
    }

    codebook = table;
    return 0;
}

Mat Gemm::scale_C_wq(const Mat& C, Allocator* allocator) const
{
    Mat C2;
    C2.create_like(C, allocator);
    if (C2.empty())
        return C2;

    // mapped weights may not have trailing padding
    const size_t size = (size_t)C.w * C.h;
    for (size_t i = 0; i < size; i++)
    {
        C2[i] = C[i] * beta;
    }

    return C2;
}

bool Gemm::is_block_int8() const
{
    return weight_bits == 8 && weight_scale_type == 0;
}

bool Gemm::use_wq_int8(const Option& opt) const
{
    return is_block_int8() || (weight_dynamic_int8 && opt.use_int8_inference);
}

bool Gemm::is_k_quant() const
{
    return weight_scale_type == 3;
}

int Gemm::forward_wq(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& A = bottom_blobs[0];
    const int M = transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int N = constantN;

    Mat C = constantC ? C_data : bottom_blobs.size() == 2 ? bottom_blobs[1] : Mat();
    const int broadcast_type_C = resolve_broadcast_type_C(C, M, N);

    const int outw = output_transpose ? M : N;
    const int outh = output_transpose ? N : M;
    const bool repack_output = output_elempack > 1 && outh % output_elempack == 0;
    Allocator* out_allocator = repack_output ? opt.workspace_allocator : opt.blob_allocator;
    Mat& top_blob = top_blobs[0];
    if (output_N1M)
        top_blob.create(outw, 1, outh, (size_t)4u, out_allocator);
    else
        top_blob.create(outw, outh, (size_t)4u, out_allocator);
    if (top_blob.empty())
        return -100;

    const int K = constantK;
    const int block_size = weight_block_size ? weight_block_size : K;
    const int block_size_A = is_k_quant() ? 256 : block_size;
    const bool use_int8 = use_wq_int8(opt);
    const size_t A_hstep = A.dims == 3 ? A.cstep : (size_t)A.w;
    const size_t out_hstep = top_blob.dims == 3 ? top_blob.cstep : (size_t)top_blob.w;

    const bool need_A_rows = transA || weight_has_input_scale || weight_rotation;
    const int nT_A = std::min(M, opt.num_threads);
    const int nT_B = std::min(N, opt.num_threads);

    // batch activation rows for int8 weights to reduce openmp overhead
    const int TILE_M = weight_bits == 8 && (need_A_rows || use_int8) ? std::min(M, std::max(nT_A, 16)) : M;
    Mat A2;
    if (need_A_rows)
    {
        A2.create(K, use_int8 ? nT_A : TILE_M, (size_t)4u, opt.workspace_allocator);
        if (A2.empty())
            return -100;
    }

    Mat A_int8;
    Mat A_descales;
    Mat A_sums;
    if (use_int8)
    {
        A_int8.create(K, TILE_M, (size_t)1u, opt.workspace_allocator);
        A_descales.create((K - 1) / block_size_A + 1, TILE_M, (size_t)4u, opt.workspace_allocator);
        if (A_int8.empty() || A_descales.empty())
            return -100;

        if (quantize_term == 904)
        {
            A_sums.create(K / 32, TILE_M, (size_t)4u, opt.workspace_allocator);
            if (A_sums.empty())
                return -100;
        }
    }

    const Mat& B_scales = weight_scale_type == 0 ? B_data_quantize_scales : B_data_descales;
    Mat B_int8;
    if (weight_bits != 8)
    {
        B_int8.create(K, nT_B, (size_t)1u, opt.workspace_allocator);
        if (B_int8.empty())
            return -100;
    }

    for (int i0 = 0; i0 < M; i0 += TILE_M)
    {
        const int max_ii = std::min(M - i0, TILE_M);
        if (need_A_rows || use_int8)
        {
            #pragma omp parallel for num_threads(nT_A)
            for (int ii = 0; ii < max_ii; ii++)
            {
                const int i = i0 + ii;
                const float* ptrA = (const float*)A + (transA ? i : i * A_hstep);
                if (need_A_rows)
                {
                    float* ptr = A2.row(use_int8 ? get_omp_thread_num() : ii);
                    for (int k = 0; k < K; k++)
                    {
                        float v = ptrA[transA ? k * A_hstep : k];
                        if (weight_has_input_scale)
                            v *= B_data_input_scales[k];
                        ptr[k] = v;
                    }

                    if (weight_rotation)
                        convrot(ptr, K, weight_rotation);

                    ptrA = ptr;
                }

                if (use_int8)
                {
                    int* sums = quantize_term == 904 ? A_sums.row<int>(ii) : 0;
                    quantize_A_row_int8(ptrA, A_int8.row<signed char>(ii), A_descales.row(ii), sums, K, block_size_A);
                }
            }
        }

        #pragma omp parallel for num_threads(nT_B)
        for (int j = 0; j < N; j++)
        {
            const signed char* ptrB = B_data.row<const signed char>(j);
            if (weight_bits != 8)
            {
                signed char* outptr = B_int8.row<signed char>(get_omp_thread_num());
                unpack_B_row_wq(B_data, B_data_rel_scales, B_data_codebook, outptr, j, K, weight_bits, weight_group_size, quantize_term);
                ptrB = outptr;
            }

            for (int ii = 0; ii < max_ii; ii++)
            {
                const int i = i0 + ii;
                float sum = get_C_wq(C, broadcast_type_C, i, j, N) * beta;
                for (int k = 0; k < K; k += block_size)
                {
                    const int g = k / block_size;
                    const int kend = std::min(k + block_size, K);

                    float m;
                    const float d = get_B_descale_wq(B_scales, B_data_rel_scales, weight_scale_type, quantize_term, j, k, g, m);
                    if (use_int8)
                    {
                        const signed char* ptrA = A_int8.row<const signed char>(ii);
                        int dot = 0;
                        for (int kk = k; kk < kend; kk++)
                            dot += ptrA[kk] * ptrB[kk];

                        const int asum = quantize_term == 904 ? A_sums.row<const int>(ii)[g] : 0;
                        sum += (dot * d - asum * m) * A_descales.row(ii)[k / block_size_A];
                    }
                    else
                    {
                        const float* ptrA = need_A_rows ? A2.row(ii) : (const float*)A + i * A_hstep;
                        for (int kk = k; kk < kend; kk++)
                            sum += ptrA[kk] * (ptrB[kk] * d - m);
                    }
                }

                if (output_transpose)
                    top_blob[j * out_hstep + i] = sum * alpha;
                else
                    top_blob[i * out_hstep + j] = sum * alpha;
            }
        }
    }

    if (repack_output)
    {
        Mat top_blob_packed;
        convert_packing(top_blob, top_blob_packed, output_elempack, opt);
        if (top_blob_packed.empty())
            return -100;
        top_blob = top_blob_packed;
    }

    return 0;
}
#endif // NCNN_WEIGHT_QUANT

} // namespace ncnn
