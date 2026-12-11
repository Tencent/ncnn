// Copyright 2023 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_vulkan.h"

#include "layer_shader_type.h"

#include <float.h>
#include <limits.h>
#include <string.h>

namespace ncnn {

// 256 marks a row that cannot be scaled to normal fp16
static void compute_bf16_scales(const Mat& data, Mat& scales, int rows, int K, int trans, const Option& opt)
{
    const float* ptr = data;
    int* scale_ptr = scales;

    // blocks of rows keep the strided layout cache friendly
    const int nn_rows = (rows + 63) / 64;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int ii = 0; ii < nn_rows; ii++)
    {
        const int i0 = ii * 64;
        const int n = std::min(64, rows - i0);

        float absmin[64];
        float absmax[64];
        for (int i = 0; i < n; i++)
        {
            absmin[i] = FLT_MAX;
            absmax[i] = 0.f;
        }

        if (trans)
        {
            for (int k = 0; k < K; k++)
            {
                const float* p = ptr + (size_t)k * rows + i0;
                for (int i = 0; i < n; i++)
                {
                    const float v = fabsf(p[i]);
                    absmin[i] = std::min(absmin[i], v != 0.f ? v : FLT_MAX);
                    absmax[i] = std::max(absmax[i], v);
                }
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                const float* p = ptr + (size_t)(i0 + i) * K;
                float minval = FLT_MAX;
                float maxval = 0.f;
                for (int k = 0; k < K; k++)
                {
                    const float v = fabsf(p[k]);
                    minval = std::min(minval, v != 0.f ? v : FLT_MAX);
                    maxval = std::max(maxval, v);
                }
                absmin[i] = minval;
                absmax[i] = maxval;
            }
        }

        for (int i = 0; i < n; i++)
        {
            // keep the scaled values normal in fp16 and the scale factors normal in fp32
            const int emin = float32_to_bfloat16(absmin[i]) >> 7;
            const int emax = float32_to_bfloat16(absmax[i]) >> 7;
            const int scale = emax == 0 ? 0 : std::max(emax - 127 - 15, -112);
            const bool fits = emax == 0 || emin - 127 - scale >= -14;
            scale_ptr[i0 + i] = fits ? scale : 256;
        }
    }
}

static int64_t gemm_bf16_padded_size(int extent, int tile)
{
    return ((int64_t)extent + tile - 1) / tile * tile;
}

// round fp32 weights to bf16 before packing scaled fp16 tiles
static void pack_bf16s_cm_tiles(const Mat& data, const Mat& scales, Mat& packed, int rows, int K, int trans, int coopmat_R, int coopmat_K, int UNROLL_SG_R, int UNROLL_SG_K, int UNROLL_WG_R, int kmajor, const Option& opt)
{
    const int block_r = coopmat_R * UNROLL_SG_R * UNROLL_WG_R;
    const int kk = (K + coopmat_K - 1) / coopmat_K;
    const int kfull = kk / UNROLL_SG_K * UNROLL_SG_K;

    const float* ptr = data;
    const int* scale_ptr = scales;
    const int nn_groups = packed.h * UNROLL_WG_R * UNROLL_SG_R;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int rg = 0; rg < nn_groups; rg++)
    {
        const int r0 = rg * coopmat_R;

        const int rr = r0 % block_r;
        const int wr = rr / (coopmat_R * UNROLL_SG_R);
        const int zr = rr / coopmat_R % UNROLL_SG_R;

        unsigned short* outptr = packed.row<unsigned short>(r0 / block_r);

        for (int kb = 0; kb < kk; kb++)
        {
            // full UNROLL_SG_K groups first, then single k steps
            const int zk = kb % UNROLL_SG_K;
            const int g = kb < kfull ? (kb - zk) * UNROLL_WG_R + wr * UNROLL_SG_K + zk : kb * UNROLL_WG_R + wr;
            unsigned short* p = outptr + ((size_t)g * UNROLL_SG_R + zr) * coopmat_R * coopmat_K;

            for (int ri = 0; ri < coopmat_R; ri++)
            {
                const int r = r0 + ri;
                const int s = r < rows ? scale_ptr[r] : 256;

                for (int kj = 0; kj < coopmat_K; kj++)
                {
                    const int k = kb * coopmat_K + kj;
                    const size_t index = trans ? (size_t)k * rows + r : (size_t)r * K + k;
                    const unsigned short v = s < 256 && k < K ? float32_to_bfloat16(ptr[index]) : 0;

                    // exact for rows that fit, the exponent lands in [1, 30]
                    unsigned short h = v & 0x8000;
                    if (v & 0x7fff)
                        h |= (unsigned short)((((v >> 7) & 0xff) - 127 - s + 15) << 10) | ((v & 0x7f) << 3);

                    p[kmajor ? kj * coopmat_R + ri : ri * coopmat_K + kj] = h;
                }
            }
        }
    }
}

static void pack_B_bf16_fallback(const Mat& B, const Mat& scales, Mat& fallback, int N, int K, int transB, const Option& opt)
{
    const float* ptr = B;
    const int* scale_ptr = scales;
    const int stride = transB ? 1 : N;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int j = 0; j < N; j++)
    {
        if (scale_ptr[j] < 256)
            continue;

        const float* p = transB ? ptr + (size_t)j * K : ptr + j;
        unsigned short* outptr = fallback.row<unsigned short>(scale_ptr[j] - 256);
        for (int k = 0; k < K; k++)
            outptr[k] = float32_to_bfloat16(p[(size_t)k * stride]);

        if (K & 1)
            outptr[K] = 0;
    }
}

#if NCNN_INT8
static inline signed char float2int8(float v)
{
    int int32 = static_cast<int>(round(v));
    if (int32 > 127) return 127;
    if (int32 < -127) return -127;
    return (signed char)int32;
}
#endif // NCNN_INT8

Gemm_vulkan::Gemm_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_gemm = 0;
    pipeline_gemm_pack4 = 0;
#if NCNN_WEIGHT_QUANT
    weight_slice_rows = 0;
    pipeline_gemm_weight_quantized = 0;
    pipeline_gemm_weight_quantized_cm = 0;
    pipeline_gemm_convrot_rotate = 0;
    pipeline_gemm_quantize_A_wq_int8 = 0;
    pipeline_gemm_wq_int8 = 0;
    use_cooperative_matrix_wq_int8 = false;
    fuse_convrot_quantize = false;
    coopmat_M_wq = 0;
    coopmat_N_wq = 0;
#endif
    pipeline_gemm_pack_A_bf16s = 0;
    pipeline_gemm_pack_B_bf16s = 0;
#if NCNN_INT8
    pipeline_gemm_quantize_A_int8 = 0;
    pipeline_gemm_quantize_B_absmax_int8 = 0;
    pipeline_gemm_quantize_B_descale_int8 = 0;
    pipeline_gemm_quantize_B_int8 = 0;
#endif

    use_subgroup_ops = false;

    use_cooperative_matrix = false;
    use_bf16_cooperative_matrix_emulation = false;
    coopmat_M = 0;
    coopmat_N = 0;
    coopmat_K = 0;
    coopmat_subgroup_size = 0;
    UNROLL_SG_M = 1;
    UNROLL_SG_N = 1;
    UNROLL_SG_K = 1;
    UNROLL_WG_M = 1;
    UNROLL_WG_N = 1;
}

int Gemm_vulkan::load_param(const ParamDict& pd)
{
    int ret = Gemm::load_param(pd);
    if (ret != 0)
        return ret;

#if NCNN_WEIGHT_QUANT
    if (use_weight_quantized_pipeline())
    {
        const bool unsupported_output_pack = output_elempack != 0 && output_elempack != 1 && output_elempack != 4;
        const bool unsupported_rotation = weight_int8_rotation && vkdev
                                          && (size_t)weight_int8_rotation * sizeof(float) > vkdev->info.max_shared_memory_size();
        if (unsupported_output_pack || unsupported_rotation || (vkdev && get_weight_slice_rows() == 0))
        {
            support_vulkan = false;
            support_vulkan_packing = false;
            support_vulkan_any_packing = false;
        }
    }
#endif

    return 0;
}

int Gemm_vulkan::create_pipeline(const Option& opt)
{
#if NCNN_WEIGHT_QUANT
    if (use_weight_quantized_pipeline())
        return create_pipeline_weight_quantized(opt);
#endif

    if (weight_block_quantize)
    {
        NCNN_LOGE("Gemm weight block quantization is not supported by Vulkan");
        return -1;
    }

#if NCNN_INT8
    if (quantize_term)
    {
        return create_pipeline_int8(opt);
    }
#endif

    // const Mat& shape = top_shapes.empty() ? Mat() : top_shapes[0];

    if (constantA)
    {
        A_data_packed = transA ? A_data.reshape(constantM, constantK) : A_data.reshape(constantK, constantM);
    }
    if (constantB)
    {
        B_data_packed = transB ? B_data.reshape(constantK, constantN) : B_data.reshape(constantN, constantK);
    }
    if (constantC)
    {
        C_data_packed = C_data;
    }

    const bool use_bf16 = opt.use_bf16_storage || opt.use_bf16_packed;
    use_cooperative_matrix = vkdev->info.support_cooperative_matrix() && opt.use_cooperative_matrix && !use_bf16 && (opt.use_fp16_storage || opt.use_fp16_packed);

    bool use_bf16_cooperative_matrix = false;
    if (vkdev->info.support_bf16_cooperative_matrix() && opt.use_cooperative_matrix && opt.use_bf16_storage)
    {
        use_cooperative_matrix = true;
        use_bf16_cooperative_matrix = true;
    }

    const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
    const VkPhysicalDeviceLimits& limits = vkdev->info.physicalDeviceProperties().limits;
    use_bf16_cooperative_matrix_emulation = !use_bf16_cooperative_matrix && use_bf16 && opt.use_cooperative_matrix
                                            && vkdev->info.support_cooperative_matrix() && vkdev->info.support_fp16_arithmetic()
                                            && (support_subgroup_ops & VK_SUBGROUP_FEATURE_BASIC_BIT)
                                            && limits.maxPerStageDescriptorStorageBuffers >= 9 && limits.maxDescriptorSetStorageBuffers >= 9;
    if (use_bf16_cooperative_matrix_emulation)
        use_cooperative_matrix = true;

    if (vkdev->info.vendor_id() == 0x5143 && !vkdev->info.support_cooperative_matrix_conversion())
    {
        // retain the shared-memory path blacklist on adreno
        use_cooperative_matrix = false;
    }

    const int subgroup_size = vkdev->info.subgroup_size();
    const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    use_subgroup_ops = opt.use_subgroup_ops && ((support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops);
    if (subgroup_size < 4 || subgroup_size > 128)
    {
        // sanitize wired subgroup_size
        use_subgroup_ops = false;
    }
    if (opt.use_fp16_arithmetic && !opt.use_bf16_storage && !opt.use_bf16_packed && !vkdev->info.queryShaderSubgroupExtendedTypesFeatures().shaderSubgroupExtendedTypes)
    {
        // gemm_sg shuffles fp16 vectors, which requires subgroup extended types
        use_subgroup_ops = false;
    }

    if (vkdev->info.vendor_id() == 0x5143 && !vkdev->info.queryMaintenance4Features().maintenance4)
    {
        // adreno subgroup shuffle workaround requires spirv-1.6 LocalSizeId
        use_subgroup_ops = false;
    }

    const int M = constantM ? constantM : 1024;
    const int N = constantN ? constantN : 1024;
    const int K = constantK ? constantK : 1024;

    Option opt_cm = opt;
    bool use_qcom_cooperative_matrix = false;

    if (use_cooperative_matrix)
    {
        VkComponentTypeKHR coopmat_acctype;
        if (use_bf16_cooperative_matrix)
        {
            vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size, coopmat_acctype);
        }
        else
        {
            const VkComponentTypeKHR acctype = opt.use_fp16_arithmetic && !use_bf16_cooperative_matrix_emulation ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
            vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_FLOAT16_KHR, acctype, VK_SCOPE_SUBGROUP_KHR, coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size, coopmat_acctype);
        }

        // the selected tile may use fp32 accumulation even when fp16 arithmetic was requested
        opt_cm.use_fp16_arithmetic = coopmat_acctype == VK_COMPONENT_TYPE_FLOAT16_KHR;

        use_qcom_cooperative_matrix = vkdev->info.support_cooperative_matrix_conversion();
        const uint32_t qcom_required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT;
        if ((vkdev->info.support_subgroup_ops() & qcom_required_subgroup_ops) != qcom_required_subgroup_ops)
            use_qcom_cooperative_matrix = false;
        if (opt_cm.use_bf16_storage || opt_cm.use_bf16_packed || !opt_cm.use_fp16_storage || !vkdev->info.support_fp16_arithmetic())
            use_qcom_cooperative_matrix = false;

        // qcom conversion assigns a row or column to each subgroup invocation
        if (coopmat_M < 4 || (coopmat_M & (coopmat_M - 1)) || coopmat_M > coopmat_subgroup_size
                || (coopmat_subgroup_size & (coopmat_subgroup_size - 1)) || coopmat_N < 8 || coopmat_N > 64 || (coopmat_N & (coopmat_N - 1))
                || (coopmat_N != coopmat_subgroup_size && coopmat_N * 2 != coopmat_subgroup_size && coopmat_N * 4 != coopmat_subgroup_size)
                || (opt_cm.use_fp16_arithmetic && coopmat_N < 16) || coopmat_K != 16)
            use_qcom_cooperative_matrix = false;

        if (use_qcom_cooperative_matrix)
        {
            const int output_tiles = (M + coopmat_M - 1) / coopmat_M * ((N + coopmat_N - 1) / coopmat_N);
            // small grids with runtime K tails lose to the existing gemm path
            if (output_tiles < 4 || (output_tiles < 16 && K % coopmat_K != 0 && (!constantA || !constantB)))
                use_qcom_cooperative_matrix = false;
        }

        const bool use_khr_cooperative_matrix = vkdev->info.support_VK_KHR_cooperative_matrix();
        if (coopmat_M == 0 || (use_khr_cooperative_matrix && ((coopmat_M != 4 && coopmat_M % 8) || coopmat_N % 8 || coopmat_K % 8))
                || (use_bf16_cooperative_matrix_emulation && (coopmat_M % 4 || coopmat_N % 4 || coopmat_K % 4))
                || (vkdev->info.vendor_id() == 0x5143 && !use_qcom_cooperative_matrix))
        {
            // allow four-row tiles while retaining eight-element N/K tiles
            use_cooperative_matrix = false;
        }
        else
        {
            UNROLL_SG_M = std::min((M + coopmat_M - 1) / coopmat_M, 2);
            UNROLL_SG_N = std::min((N + coopmat_N - 1) / coopmat_N, 2);
            UNROLL_SG_K = std::min((K + coopmat_K - 1) / coopmat_K, 2);

            if (vkdev->info.vendor_id() == 0x5143)
            {
                // adreno gemm register allocation fails with subgroup tile unrolling
                UNROLL_SG_M = 1;
                UNROLL_SG_N = 1;
            }

            UNROLL_WG_M = std::min((M + coopmat_M * UNROLL_SG_M - 1) / (coopmat_M * UNROLL_SG_M), 2);
            UNROLL_WG_N = std::min((N + coopmat_N * UNROLL_SG_N - 1) / (coopmat_N * UNROLL_SG_N), 2);

            // match the shared-memory row strides in gemm_cm
            const int Md4 = coopmat_M / 4;
            const int Nd4 = coopmat_N / 4;
            const int Kd4 = coopmat_K / 4;
            const size_t shared_a = 8 * std::max(coopmat_M * Kd4, coopmat_K * Md4);
            const size_t shared_b = 8 * std::max(coopmat_K * Nd4, coopmat_N * Kd4);
            const size_t shared_o = (use_bf16_cooperative_matrix_emulation ? 4 : 2) * coopmat_M * coopmat_N;
            // the bf16 emulation stages one scale per tile row and column and a workgroup fallback flag
            const size_t shared_s = use_bf16_cooperative_matrix_emulation ? 4 : 0;
            const size_t shared_scale_range = use_bf16_cooperative_matrix_emulation && (support_subgroup_ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ? 16 : 0;

            for (;;)
            {
                const size_t shared_bytes = shared_a * UNROLL_WG_M * UNROLL_SG_M * UNROLL_SG_K
                                            + shared_b * UNROLL_WG_N * UNROLL_SG_N * UNROLL_SG_K
                                            + shared_o * UNROLL_WG_M * UNROLL_WG_N * UNROLL_SG_M * UNROLL_SG_N
                                            + shared_s * (coopmat_M * UNROLL_SG_M * UNROLL_WG_M + coopmat_N * UNROLL_SG_N * UNROLL_WG_N + 1)
                                            + shared_scale_range * UNROLL_WG_M * UNROLL_WG_N;
                const uint32_t invocations = coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N;
                if (shared_bytes <= vkdev->info.max_shared_memory_size() && invocations <= vkdev->info.max_workgroup_invocations()
                        && invocations <= vkdev->info.max_workgroup_size_x() && (uint32_t)(UNROLL_WG_M * UNROLL_WG_N) <= vkdev->info.max_compute_workgroup_subgroups())
                    break;

                // reduce K first to preserve output reuse
                if (UNROLL_SG_K > 1)
                    UNROLL_SG_K = 1;
                else if (UNROLL_WG_N > 1)
                    UNROLL_WG_N = 1;
                else if (UNROLL_WG_M > 1)
                    UNROLL_WG_M = 1;
                else if (UNROLL_SG_N > 1)
                    UNROLL_SG_N = 1;
                else if (UNROLL_SG_M > 1)
                    UNROLL_SG_M = 1;
                else
                {
                    use_cooperative_matrix = false;
                    break;
                }
            }
        }
    }

    int B_fallback_count = 0;
    if (use_cooperative_matrix && use_bf16_cooperative_matrix_emulation)
    {
        const int block_m = coopmat_M * UNROLL_SG_M * UNROLL_WG_M;
        const int block_n = coopmat_N * UNROLL_SG_N * UNROLL_WG_N;
        const int64_t padded_m = gemm_bf16_padded_size(M, block_m);
        const int64_t padded_n = gemm_bf16_padded_size(N, block_n);
        const int64_t padded_k = gemm_bf16_padded_size(K, coopmat_K);

        Mat A_scales;
        Mat B_scales;
        bool fallback = (constantA && padded_m * padded_k > INT_MAX) || (constantB && padded_n * padded_k > INT_MAX);
        if (!fallback && constantA)
        {
            A_scales.create(M, (size_t)4u, 1);
            if (A_scales.empty())
                return -100;

            compute_bf16_scales(A_data, A_scales, M, K, transA, opt);
            const int* scales = A_scales;
            for (int i = 0; i < M; i++)
            {
                if (scales[i] == 256)
                {
                    fallback = true;
                    break;
                }
            }
        }
        if (!fallback && constantB)
        {
            B_scales.create(N, (size_t)4u, 1);
            if (B_scales.empty())
                return -100;

            compute_bf16_scales(B_data, B_scales, N, K, !transB, opt);
            int* scales = B_scales;
            // 256 + index selects the original bf16 column
            for (int j = 0; j < N; j++)
            {
                if (scales[j] == 256)
                    scales[j] = 256 + B_fallback_count++;
            }
            fallback = B_fallback_count == N;
        }

        if (fallback)
        {
            use_cooperative_matrix = false;
        }
        else
        {
            if (constantA)
            {
                A_data_bf16_scales = A_scales;
                A_data_packed.create((int)(block_m * padded_k), (int)(padded_m / block_m), (size_t)2u);
                if (A_data_packed.empty())
                    return -100;

                pack_bf16s_cm_tiles(A_data, A_scales, A_data_packed, M, K, transA, coopmat_M, coopmat_K, UNROLL_SG_M, UNROLL_SG_K, UNROLL_WG_M, 0, opt);
            }
            if (constantB)
            {
                B_data_bf16_scales = B_scales;
                B_data_packed.create((int)(block_n * padded_k), (int)(padded_n / block_n), (size_t)2u);
                if (B_data_packed.empty())
                    return -100;

                pack_bf16s_cm_tiles(B_data, B_scales, B_data_packed, N, K, !transB, coopmat_N, coopmat_K, UNROLL_SG_N, UNROLL_SG_K, UNROLL_WG_N, 1, opt);

                if (B_fallback_count)
                {
                    // packed bf16 loads need an even stride
                    B_data_bf16_fallback.create((int)alignSize((size_t)K, 2), B_fallback_count, (size_t)2u);
                    if (B_data_bf16_fallback.empty())
                        return -100;

                    pack_B_bf16_fallback(B_data, B_scales, B_data_bf16_fallback, N, K, transB, opt);
                }
            }
        }
    }

    if (!use_cooperative_matrix)
        use_bf16_cooperative_matrix_emulation = false;

    if (use_bf16_cooperative_matrix_emulation)
    {
        uint32_t pack_local_size = 128;
        if (constantK > 0)
        {
            const uint32_t pack_subgroup_size = vkdev->info.subgroup_size();
            if (256 <= vkdev->info.max_workgroup_invocations() && 256 <= vkdev->info.max_workgroup_size_x()
                    && 256 / pack_subgroup_size <= vkdev->info.max_compute_workgroup_subgroups())
                pack_local_size = 256;

            const int64_t padded_k = gemm_bf16_padded_size(constantK, coopmat_K);
            const uint32_t min_local_size = std::max(4u, pack_subgroup_size);
            // each invocation packs four depths per iteration
            while (pack_local_size > min_local_size && padded_k <= (pack_local_size / 2) * 4)
                pack_local_size /= 2;
        }

        uint32_t pack_reduce_size = pack_local_size;
        if ((support_subgroup_ops & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) && vkdev->info.support_VK_EXT_subgroup_size_control())
        {
            // spirv 1.6 uses full subgroups when the local size is a multiple of the subgroup size
            if (vkdev->info.queryMaintenance4Features().maintenance4 && pack_local_size % vkdev->info.max_subgroup_size() == 0)
                pack_reduce_size = pack_local_size / vkdev->info.min_subgroup_size();
            else
                pack_reduce_size = std::min(pack_local_size, vkdev->info.max_compute_workgroup_subgroups());
        }

        if (!constantA)
        {
            std::vector<vk_specialization_type> specializations(9);
            specializations[0].i = transA;
            specializations[1].i = 0;
            specializations[2].u32 = coopmat_M;
            specializations[3].u32 = coopmat_K;
            specializations[4].u32 = UNROLL_SG_M;
            specializations[5].u32 = UNROLL_SG_K;
            specializations[6].u32 = UNROLL_WG_M;
            specializations[7].i = pack_local_size;
            specializations[8].u32 = pack_reduce_size;

            pipeline_gemm_pack_A_bf16s = new Pipeline(vkdev);
            pipeline_gemm_pack_A_bf16s->set_local_size_xyz(pack_local_size, 1, 1);
            pipeline_gemm_pack_A_bf16s->create(LayerShaderType::gemm_bf16s_cm_pack, opt_cm, specializations);
        }

        if (!constantB)
        {
            std::vector<vk_specialization_type> specializations(9);
            specializations[0].i = !transB;
            specializations[1].i = 1;
            specializations[2].u32 = coopmat_N;
            specializations[3].u32 = coopmat_K;
            specializations[4].u32 = UNROLL_SG_N;
            specializations[5].u32 = UNROLL_SG_K;
            specializations[6].u32 = UNROLL_WG_N;
            specializations[7].i = pack_local_size;
            specializations[8].u32 = pack_reduce_size;

            pipeline_gemm_pack_B_bf16s = new Pipeline(vkdev);
            pipeline_gemm_pack_B_bf16s->set_local_size_xyz(pack_local_size, 1, 1);
            pipeline_gemm_pack_B_bf16s->create(LayerShaderType::gemm_bf16s_cm_pack, opt_cm, specializations);
        }

        int outh = output_transpose ? constantN : constantM;
        int out_elempack = outh ? (outh % 4 == 0 ? 4 : 1) : 0;

        std::vector<vk_specialization_type> specializations(14 + 9);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = transA;
        specializations[3].i = transB;
        specializations[4].i = constantA;
        specializations[5].i = constantB;
        specializations[6].i = constantC;
        specializations[7].i = constantM;
        specializations[8].i = constantN;
        specializations[9].i = constantK;
        specializations[10].i = constant_broadcast_type_C;
        specializations[11].i = output_transpose;
        specializations[12].i = output_elempack ? output_elempack : out_elempack;
        specializations[13].i = B_fallback_count != 0;

        specializations[14 + 0].u32 = coopmat_M;
        specializations[14 + 1].u32 = coopmat_N;
        specializations[14 + 2].u32 = coopmat_K;
        specializations[14 + 3].u32 = coopmat_subgroup_size;
        specializations[14 + 4].u32 = UNROLL_SG_M;
        specializations[14 + 5].u32 = UNROLL_SG_N;
        specializations[14 + 6].u32 = UNROLL_SG_K;
        specializations[14 + 7].u32 = UNROLL_WG_M;
        specializations[14 + 8].u32 = UNROLL_WG_N;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_subgroup_size(coopmat_subgroup_size);
        pipeline_gemm->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
        pipeline_gemm->create(LayerShaderType::gemm_bf16s_cm, opt_cm, specializations);
    }
    else if (use_cooperative_matrix)
    {
        if (constantA == 1)
        {
            //        +-K-+
            //        M   |
            //        +- -+
            //      SG_UM |
            //     ^  +---+
            //     |  |   |
            //   SG_UK+- -+
            //     |  |   |
            //   ^ v  +---+
            //   |    |   |
            //   |    +- -+
            //   |    |   |
            // WG_UM  +---+
            //   |    |   |
            //   |    +- -+
            //   |    |   |
            //   v    +---+

            //      +-K-+
            //      M   |
            //      +SG_UM
            //      |   |
            //   ^  +---+
            //   |  |   |
            // WG_UM+- -+
            //   |  |   |
            //   v  +---+

            const int blocks_m = (M + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
            const int kk = (K + coopmat_K - 1) / coopmat_K;

            A_data_packed.create(coopmat_M * coopmat_K * UNROLL_SG_M * UNROLL_WG_M * kk, blocks_m);

            if (transA == 0)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int bm = 0; bm < blocks_m; bm++)
                {
                    float* p = A_data_packed.row(bm);

                    int k = 0;
                    for (; k + UNROLL_SG_K - 1 < kk; k += UNROLL_SG_K)
                    {
                        for (int wm = 0; wm < UNROLL_WG_M; wm++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                for (int zm = 0; zm < UNROLL_SG_M; zm++)
                                {
                                    for (int i = 0; i < coopmat_M; i++)
                                    {
                                        for (int j = 0; j < coopmat_K; j++)
                                        {
                                            const int gmi = ((bm * UNROLL_WG_M + wm) * UNROLL_SG_M + zm) * coopmat_M + i;
                                            const int gki = (k + zk) * coopmat_K + j;

                                            if (gmi < M && gki < K)
                                            {
                                                *p++ = A_data[gmi * K + gki];
                                            }
                                            else
                                            {
                                                *p++ = 0.f;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (; k < kk; k++)
                    {
                        for (int wm = 0; wm < UNROLL_WG_M; wm++)
                        {
                            for (int zm = 0; zm < UNROLL_SG_M; zm++)
                            {
                                for (int i = 0; i < coopmat_M; i++)
                                {
                                    for (int j = 0; j < coopmat_K; j++)
                                    {
                                        const int gmi = ((bm * UNROLL_WG_M + wm) * UNROLL_SG_M + zm) * coopmat_M + i;
                                        const int gki = k * coopmat_K + j;

                                        if (gmi < M && gki < K)
                                        {
                                            *p++ = A_data[gmi * K + gki];
                                        }
                                        else
                                        {
                                            *p++ = 0.f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int bm = 0; bm < blocks_m; bm++)
                {
                    float* p = A_data_packed.row(bm);

                    int k = 0;
                    for (; k + UNROLL_SG_K - 1 < kk; k += UNROLL_SG_K)
                    {
                        for (int wm = 0; wm < UNROLL_WG_M; wm++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                for (int zm = 0; zm < UNROLL_SG_M; zm++)
                                {
                                    for (int i = 0; i < coopmat_M; i++)
                                    {
                                        for (int j = 0; j < coopmat_K; j++)
                                        {
                                            const int gmi = ((bm * UNROLL_WG_M + wm) * UNROLL_SG_M + zm) * coopmat_M + i;
                                            const int gki = (k + zk) * coopmat_K + j;

                                            if (gmi < M && gki < K)
                                            {
                                                *p++ = A_data[gki * M + gmi];
                                            }
                                            else
                                            {
                                                *p++ = 0.f;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (; k < kk; k++)
                    {
                        for (int wm = 0; wm < UNROLL_WG_M; wm++)
                        {
                            for (int zm = 0; zm < UNROLL_SG_M; zm++)
                            {
                                for (int i = 0; i < coopmat_M; i++)
                                {
                                    for (int j = 0; j < coopmat_K; j++)
                                    {
                                        const int gmi = ((bm * UNROLL_WG_M + wm) * UNROLL_SG_M + zm) * coopmat_M + i;
                                        const int gki = k * coopmat_K + j;

                                        if (gmi < M && gki < K)
                                        {
                                            *p++ = A_data[gki * M + gmi];
                                        }
                                        else
                                        {
                                            *p++ = 0.f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (constantB == 1)
        {
            //        +-N-+
            //        K   |
            //        +SG_UN
            //        |   |
            //     ^  +---+
            //     |  |   |
            //   SG_UK+- -+
            //     |  |   |
            //   ^ v  +---+
            //   |    |   |
            //   |    +- -+
            //   |    |   |
            // WG_UN  +---+
            //   |    |   |
            //   |    +- -+
            //   |    |   |
            //   v    +---+

            //      +-N-+
            //      K   |
            //      +SG_UN
            //      |   |
            //   ^  +---+
            //   |  |   |
            // WG_UN+- -+
            //   |  |   |
            //   v  +---+

            const int blocks_n = (N + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);
            const int kk = (K + coopmat_K - 1) / coopmat_K;

            B_data_packed.create(coopmat_N * coopmat_K * UNROLL_SG_N * UNROLL_WG_N * kk, blocks_n);

            if (transB == 1)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int bn = 0; bn < blocks_n; bn++)
                {
                    float* p = B_data_packed.row(bn);

                    int k = 0;
                    for (; k + UNROLL_SG_K - 1 < kk; k += UNROLL_SG_K)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_K; i++)
                                    {
                                        for (int j = 0; j < coopmat_N; j++)
                                        {
                                            const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j;
                                            const int gki = (k + zk) * coopmat_K + i;

                                            if (gni < N && gki < K)
                                            {
                                                *p++ = B_data[gni * K + gki];
                                            }
                                            else
                                            {
                                                *p++ = 0.f;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (; k < kk; k++)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zn = 0; zn < UNROLL_SG_N; zn++)
                            {
                                for (int i = 0; i < coopmat_K; i++)
                                {
                                    for (int j = 0; j < coopmat_N; j++)
                                    {
                                        const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j;
                                        const int gki = k * coopmat_K + i;

                                        if (gni < N && gki < K)
                                        {
                                            *p++ = B_data[gni * K + gki];
                                        }
                                        else
                                        {
                                            *p++ = 0.f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int bn = 0; bn < blocks_n; bn++)
                {
                    float* p = B_data_packed.row(bn);

                    int k = 0;
                    for (; k + UNROLL_SG_K - 1 < kk; k += UNROLL_SG_K)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_K; i++)
                                    {
                                        for (int j = 0; j < coopmat_N; j++)
                                        {
                                            const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j;
                                            const int gki = (k + zk) * coopmat_K + i;

                                            if (gni < N && gki < K)
                                            {
                                                *p++ = B_data[gki * N + gni];
                                            }
                                            else
                                            {
                                                *p++ = 0.f;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (; k < kk; k++)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zn = 0; zn < UNROLL_SG_N; zn++)
                            {
                                for (int i = 0; i < coopmat_K; i++)
                                {
                                    for (int j = 0; j < coopmat_N; j++)
                                    {
                                        const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j;
                                        const int gki = k * coopmat_K + i;

                                        if (gni < N && gki < K)
                                        {
                                            *p++ = B_data[gki * N + gni];
                                        }
                                        else
                                        {
                                            *p++ = 0.f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        int outh = output_transpose ? constantN : constantM;
        int out_elempack = outh ? (outh % 4 == 0 ? 4 : 1) : 0;

        std::vector<vk_specialization_type> specializations(18 + 9);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = transA;
        specializations[3].i = transB;
        specializations[4].i = constantA;
        specializations[5].i = constantB;
        specializations[6].i = constantC;
        specializations[7].i = constantM;
        specializations[8].i = constantN;
        specializations[9].i = constantK;
        specializations[10].i = constant_broadcast_type_C;
        specializations[11].i = output_N1M;
        specializations[12].i = output_elempack;
        specializations[13].i = output_elemtype;
        specializations[14].i = output_transpose;
        specializations[15].i = A_data_packed.elempack;
        specializations[16].i = B_data_packed.elempack;
        specializations[17].i = output_elempack ? output_elempack : out_elempack;

        specializations[18 + 0].u32 = coopmat_M;
        specializations[18 + 1].u32 = coopmat_N;
        specializations[18 + 2].u32 = coopmat_K;
        specializations[18 + 3].u32 = coopmat_subgroup_size;
        specializations[18 + 4].u32 = UNROLL_SG_M;
        specializations[18 + 5].u32 = UNROLL_SG_N;
        specializations[18 + 6].u32 = UNROLL_SG_K;
        specializations[18 + 7].u32 = UNROLL_WG_M;
        specializations[18 + 8].u32 = UNROLL_WG_N;

        // specialize dynamic output packing to avoid adreno store layout branches
        const bool use_output_pack_variants = vkdev->info.vendor_id() == 0x5143 && specializations[17].i == 0;
        if (use_output_pack_variants)
            specializations[17].i = 1;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_subgroup_size(coopmat_subgroup_size);
        pipeline_gemm->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
        if (use_qcom_cooperative_matrix)
        {
            specializations.resize(28);
            specializations[27].u32 = opt_cm.use_fp16_arithmetic ? coopmat_N / 2 : coopmat_N;
            pipeline_gemm->create(LayerShaderType::gemm_cm_qcom, opt_cm, specializations);
        }
        else
            pipeline_gemm->create(LayerShaderType::gemm_cm, opt_cm, specializations);

        if (use_output_pack_variants)
        {
            specializations[17].i = 4;

            pipeline_gemm_pack4 = new Pipeline(vkdev);
            pipeline_gemm_pack4->set_subgroup_size(coopmat_subgroup_size);
            pipeline_gemm_pack4->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
            if (use_qcom_cooperative_matrix)
                pipeline_gemm_pack4->create(LayerShaderType::gemm_cm_qcom, opt_cm, specializations);
            else
                pipeline_gemm_pack4->create(LayerShaderType::gemm_cm, opt_cm, specializations);
        }
    }
    else if (opt.use_shader_local_memory)
    {
        std::vector<vk_specialization_type> specializations(15);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = transA;
        specializations[3].i = transB;
        specializations[4].i = constantA;
        specializations[5].i = constantB;
        specializations[6].i = constantC;
        specializations[7].i = constantM;
        specializations[8].i = constantN;
        specializations[9].i = constantK;
        specializations[10].i = constant_broadcast_type_C;
        specializations[11].i = output_N1M;
        specializations[12].i = output_elempack;
        specializations[13].i = output_elemtype;
        specializations[14].i = output_transpose;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_local_size_xyz(8, 8, 1);
        pipeline_gemm->create(LayerShaderType::gemm, opt, specializations);
    }
    else if (use_subgroup_ops)
    {
        if (subgroup_size == 128)
        {
            UNROLL_SG_M = 16;
            UNROLL_SG_N = 8;
            UNROLL_SG_K = 8;
        }
        if (subgroup_size == 64)
        {
            UNROLL_SG_M = 8;
            UNROLL_SG_N = 8;
            UNROLL_SG_K = 8;
        }
        if (subgroup_size == 32)
        {
            UNROLL_SG_M = 8;
            UNROLL_SG_N = 4;
            UNROLL_SG_K = 4;
        }
        if (subgroup_size == 16)
        {
            UNROLL_SG_M = 4;
            UNROLL_SG_N = 4;
            UNROLL_SG_K = 4;
        }
        if (subgroup_size == 8)
        {
            UNROLL_SG_M = 4;
            UNROLL_SG_N = 2;
            UNROLL_SG_K = 2;
        }
        if (subgroup_size == 4)
        {
            UNROLL_SG_M = 2;
            UNROLL_SG_N = 2;
            UNROLL_SG_K = 2;
        }

        std::vector<vk_specialization_type> specializations(18);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = transA;
        specializations[3].i = transB;
        specializations[4].i = constantA;
        specializations[5].i = constantB;
        specializations[6].i = constantC;
        specializations[7].u32 = constantM;
        specializations[8].u32 = constantN;
        specializations[9].u32 = constantK;
        specializations[10].i = constant_broadcast_type_C;
        specializations[11].i = output_N1M;
        specializations[12].i = output_elempack;
        specializations[13].i = output_elemtype;
        specializations[14].i = output_transpose;
        specializations[15].u32 = UNROLL_SG_M;
        specializations[16].u32 = UNROLL_SG_N;
        specializations[17].u32 = UNROLL_SG_K;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_subgroup_size(subgroup_size);
        pipeline_gemm->set_local_size_xyz(subgroup_size, 1, 1);
        pipeline_gemm->create(LayerShaderType::gemm_sg, opt, specializations);
    }
    else
    {
        std::vector<vk_specialization_type> specializations(15);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = transA;
        specializations[3].i = transB;
        specializations[4].i = constantA;
        specializations[5].i = constantB;
        specializations[6].i = constantC;
        specializations[7].i = constantM;
        specializations[8].i = constantN;
        specializations[9].i = constantK;
        specializations[10].i = constant_broadcast_type_C;
        specializations[11].i = output_N1M;
        specializations[12].i = output_elempack;
        specializations[13].i = output_elemtype;
        specializations[14].i = output_transpose;

        Mat local_size_xyz;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_optimal_local_size_xyz(local_size_xyz);
        pipeline_gemm->create(LayerShaderType::gemm, opt, specializations);
    }

    if (opt.lightmode)
    {
        A_data.release();
        B_data.release();
        C_data.release();
    }

    return 0;
}

int Gemm_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_gemm;
    pipeline_gemm = 0;

    delete pipeline_gemm_pack4;
    pipeline_gemm_pack4 = 0;

#if NCNN_WEIGHT_QUANT
    delete pipeline_gemm_weight_quantized;
    pipeline_gemm_weight_quantized = 0;

    delete pipeline_gemm_weight_quantized_cm;
    pipeline_gemm_weight_quantized_cm = 0;

    delete pipeline_gemm_convrot_rotate;
    pipeline_gemm_convrot_rotate = 0;

    delete pipeline_gemm_quantize_A_wq_int8;
    pipeline_gemm_quantize_A_wq_int8 = 0;

    delete pipeline_gemm_wq_int8;
    pipeline_gemm_wq_int8 = 0;
    use_cooperative_matrix_wq_int8 = false;
    fuse_convrot_quantize = false;
    coopmat_M_wq = 0;
    coopmat_N_wq = 0;
    weight_slice_rows = 0;
#endif // NCNN_WEIGHT_QUANT

    delete pipeline_gemm_pack_A_bf16s;
    pipeline_gemm_pack_A_bf16s = 0;

    delete pipeline_gemm_pack_B_bf16s;
    pipeline_gemm_pack_B_bf16s = 0;

#if NCNN_INT8
    delete pipeline_gemm_quantize_A_int8;
    pipeline_gemm_quantize_A_int8 = 0;

    delete pipeline_gemm_quantize_B_absmax_int8;
    pipeline_gemm_quantize_B_absmax_int8 = 0;

    delete pipeline_gemm_quantize_B_descale_int8;
    pipeline_gemm_quantize_B_descale_int8 = 0;

    delete pipeline_gemm_quantize_B_int8;
    pipeline_gemm_quantize_B_int8 = 0;
#endif

    use_subgroup_ops = false;

    use_cooperative_matrix = false;
    use_bf16_cooperative_matrix_emulation = false;
    coopmat_M = 0;
    coopmat_N = 0;
    coopmat_K = 0;
    coopmat_subgroup_size = 0;
    UNROLL_SG_M = 1;
    UNROLL_SG_N = 1;
    UNROLL_SG_K = 1;
    UNROLL_WG_M = 1;
    UNROLL_WG_N = 1;

    return 0;
}

int Gemm_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
#if NCNN_WEIGHT_QUANT
    if (use_weight_quantized_pipeline())
        return upload_model_weight_quantized(cmd, opt);
#endif

    if (weight_block_quantize)
    {
        NCNN_LOGE("Gemm weight block quantization is not supported by Vulkan");
        return -1;
    }

#if NCNN_INT8
    if (quantize_term)
    {
        return upload_model_int8(cmd, opt);
    }
#endif

    // upload integer scale exponents without converting them to 16-bit storage
    Option opt_scale = opt;
    opt_scale.use_fp16_packed = false;
    opt_scale.use_fp16_storage = false;
    opt_scale.use_bf16_packed = false;
    opt_scale.use_bf16_storage = false;

    if (constantA)
    {
        cmd.record_upload(A_data_packed, A_data_gpu, opt);

        A_data_packed.release();

        if (use_bf16_cooperative_matrix_emulation)
        {
            cmd.record_upload(A_data_bf16_scales, A_data_bf16_scales_gpu, opt_scale);

            A_data_bf16_scales.release();
        }
    }

    if (constantB)
    {
        cmd.record_upload(B_data_packed, B_data_gpu, opt);

        B_data_packed.release();

        if (use_bf16_cooperative_matrix_emulation)
        {
            cmd.record_upload(B_data_bf16_scales, B_data_bf16_scales_gpu, opt_scale);

            B_data_bf16_scales.release();

            if (!B_data_bf16_fallback.empty())
            {
                cmd.record_upload(B_data_bf16_fallback, B_data_bf16_fallback_gpu, opt);

                B_data_bf16_fallback.release();
            }
        }
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        cmd.record_upload(C_data_packed, C_data_gpu, opt);

        C_data_packed.release();
    }

    return 0;
}

int Gemm_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
#if NCNN_WEIGHT_QUANT
    if (use_weight_quantized_pipeline())
        return forward_weight_quantized(bottom_blobs, top_blobs, cmd, opt);
#endif

    if (weight_block_quantize)
    {
        NCNN_LOGE("Gemm weight block quantization is not supported by Vulkan");
        return -1;
    }

#if NCNN_INT8
    if (quantize_term)
    {
        return forward_int8(bottom_blobs, top_blobs, cmd, opt);
    }
#endif

    const VkMat& A = constantA ? A_data_gpu : bottom_blobs[0];
    const VkMat& B = constantB ? B_data_gpu : constantA ? bottom_blobs[0] : bottom_blobs[1];

    const int A_elempack = A.elempack;
    const int B_elempack = B.elempack;
    const int M = constantM ? constantM : transA ? A.w : (A.dims == 3 ? A.c * A_elempack : A.h * A_elempack);
    const int K = constantK ? constantK : transA ? (A.dims == 3 ? A.c * A_elempack : A.h * A_elempack) : A.w;
    const int N = constantN ? constantN : transB ? (B.dims == 3 ? B.c * B_elempack : B.h * B_elempack) : B.w;

    VkMat C;
    int broadcast_type_C = -1;
    if (constantC && constant_broadcast_type_C != -1)
    {
        vkdev->convert_packing(C_data_gpu, C, 1, cmd, opt);
        broadcast_type_C = constant_broadcast_type_C;
    }
    else
    {
        VkMat C0;
        if (constantA && constantB)
        {
            C0 = bottom_blobs.size() == 1 ? bottom_blobs[0] : VkMat();
        }
        else if (constantA)
        {
            C0 = bottom_blobs.size() == 2 ? bottom_blobs[1] : VkMat();
        }
        else if (constantB)
        {
            C0 = bottom_blobs.size() == 2 ? bottom_blobs[1] : VkMat();
        }
        else
        {
            C0 = bottom_blobs.size() == 3 ? bottom_blobs[2] : VkMat();
        }

        if (!C0.empty())
        {
            vkdev->convert_packing(C0, C, 1, cmd, opt);

            if (C.dims == 1 && C.w == 1)
            {
                // scalar
                broadcast_type_C = 0;
            }
            if (C.dims == 1 && C.w == M)
            {
                // M
                // auto broadcast from h to w is the ncnn-style convention
                broadcast_type_C = 1;
            }
            if (C.dims == 1 && C.w == N)
            {
                // N
                broadcast_type_C = 4;
            }
            if (C.dims == 2 && C.w == 1 && C.h == M)
            {
                // Mx1
                broadcast_type_C = 2;
            }
            if (C.dims == 2 && C.w == N && C.h == M)
            {
                // MxN
                broadcast_type_C = 3;
            }
            if (C.dims == 2 && C.w == N && C.h == 1)
            {
                // 1xN
                broadcast_type_C = 4;
            }
        }
    }

    size_t elemsize = A.elemsize / A_elempack;

    int out_elempack = 1;
    {
        int outh = output_transpose ? N : M;
        out_elempack = outh % 4 == 0 ? 4 : 1;
        if (output_elempack)
            out_elempack = output_elempack;
    }

    size_t out_elemsize = elemsize * out_elempack;

    VkMat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
        else
            top_blob.create(M, N / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
        else
            top_blob.create(N, M / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    if (top_blob.empty())
        return -100;

    if (use_bf16_cooperative_matrix_emulation)
    {
        const int block_m = coopmat_M * UNROLL_SG_M * UNROLL_WG_M;
        const int block_n = coopmat_N * UNROLL_SG_N * UNROLL_WG_N;
        const int64_t padded_m = gemm_bf16_padded_size(M, block_m);
        const int64_t padded_n = gemm_bf16_padded_size(N, block_n);
        const int64_t padded_k = gemm_bf16_padded_size(K, coopmat_K);
        const int64_t gemm_groups = (padded_m / block_m) * (padded_n / block_n);
        const uint32_t gemm_local_size = pipeline_gemm->local_size_x();
        if (gemm_groups > INT_MAX / gemm_local_size)
            return -1;

        const int A_hstep = A.dims == 3 ? A.cstep : A.dims == 2 ? A.w : transA ? M : K;
        const int B_hstep = B.dims == 3 ? B.cstep : B.dims == 2 ? B.w : transB ? K : N;

        VkMat A_packed = A_data_gpu;
        VkMat A_scales = A_data_bf16_scales_gpu;
        if (!constantA)
        {
            const int64_t packed_size = padded_m * padded_k;
            const int64_t dispatcher_w = padded_m / 4 * pipeline_gemm_pack_A_bf16s->local_size_x();
            if (packed_size > INT_MAX || dispatcher_w > INT_MAX)
                return -1;

            A_packed.create((int)packed_size, (size_t)2u, 1, opt.workspace_vkallocator);
            A_scales.create(M, (size_t)4u, 1, opt.workspace_vkallocator);
            if (A_packed.empty() || A_scales.empty())
                return -100;

            std::vector<VkMat> bindings(4);
            bindings[0] = A;
            bindings[1] = A;
            bindings[2] = A_packed;
            bindings[3] = A_scales;

            std::vector<vk_constant_type> constants(4);
            constants[0].i = M;
            constants[1].i = K;
            constants[2].i = A_hstep;
            constants[3].i = A_elempack;

            // one workgroup scales and packs four rows, including the zero padding
            VkMat dispatcher;
            dispatcher.w = (int)dispatcher_w;
            dispatcher.h = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_gemm_pack_A_bf16s, bindings, constants, dispatcher);
        }

        VkMat B_packed = B_data_gpu;
        VkMat B_scales = B_data_bf16_scales_gpu;
        if (!constantB)
        {
            const int64_t packed_size = padded_n * padded_k;
            const int64_t dispatcher_w = padded_n / 4 * pipeline_gemm_pack_B_bf16s->local_size_x();
            if (packed_size > INT_MAX || dispatcher_w > INT_MAX)
                return -1;

            B_packed.create((int)packed_size, (size_t)2u, 1, opt.workspace_vkallocator);
            B_scales.create(N, (size_t)4u, 1, opt.workspace_vkallocator);
            if (B_packed.empty() || B_scales.empty())
                return -100;

            std::vector<VkMat> bindings(4);
            bindings[0] = B;
            bindings[1] = B;
            bindings[2] = B_packed;
            bindings[3] = B_scales;

            std::vector<vk_constant_type> constants(4);
            constants[0].i = N;
            constants[1].i = K;
            constants[2].i = B_hstep;
            constants[3].i = B_elempack;

            VkMat dispatcher;
            dispatcher.w = (int)dispatcher_w;
            dispatcher.h = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_gemm_pack_B_bf16s, bindings, constants, dispatcher);
        }

        std::vector<VkMat> bindings(9);
        bindings[0] = top_blob;
        bindings[1] = A_packed;
        bindings[2] = B_packed;
        bindings[3] = C;
        bindings[4] = top_blob;
        bindings[5] = A_scales;
        bindings[6] = B_scales;
        bindings[7] = constantA ? VkMat() : A;
        bindings[8] = constantB ? B_data_bf16_fallback_gpu : B;

        std::vector<vk_constant_type> constants(10);
        constants[0].i = M;
        constants[1].i = N;
        constants[2].i = K;
        constants[3].i = broadcast_type_C;
        constants[4].i = A_hstep;
        constants[5].i = B_hstep;
        constants[6].i = A_elempack;
        constants[7].i = B_elempack;
        constants[8].i = top_blob.dims == 3 ? top_blob.cstep : top_blob.w;
        constants[9].i = out_elempack;

        VkMat dispatcher;
        dispatcher.w = (int)(gemm_groups * gemm_local_size);
        dispatcher.h = 1;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_gemm, bindings, constants, dispatcher);
    }
    else if (use_cooperative_matrix)
    {
        std::vector<VkMat> bindings(5);
        bindings[0] = top_blob;
        bindings[1] = A;
        bindings[2] = B;
        bindings[3] = C;
        bindings[4] = top_blob;

        std::vector<vk_constant_type> constants(13);
        constants[0].i = M;
        constants[1].i = N;
        constants[2].i = K;
        constants[3].i = broadcast_type_C;
        constants[4].i = A.dims;
        constants[5].i = A.dims == 3 ? A.cstep : A.dims == 2 ? A.w : transA ? M : K;
        constants[6].i = B.dims;
        constants[7].i = B.dims == 3 ? B.cstep : B.dims == 2 ? B.w : transB ? K : N;
        constants[8].i = top_blob.dims;
        constants[9].i = top_blob.dims == 3 ? top_blob.cstep : top_blob.w;
        constants[10].i = A_elempack;
        constants[11].i = B_elempack;
        constants[12].i = out_elempack;

        const int blocks_x = (M + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
        const int blocks_y = (N + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);

        VkMat dispatcher;
        dispatcher.w = (blocks_x * blocks_y) * (coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N);
        dispatcher.h = 1;
        dispatcher.c = 1;

        const Pipeline* pipeline = out_elempack == 4 && pipeline_gemm_pack4 ? pipeline_gemm_pack4 : pipeline_gemm;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }
    else
    {
        std::vector<VkMat> bindings(5);
        bindings[0] = top_blob;
        bindings[1] = A;
        bindings[2] = B;
        bindings[3] = C;
        bindings[4] = top_blob;

        std::vector<vk_constant_type> constants(13);
        constants[0].i = M;
        constants[1].i = N;
        constants[2].i = K;
        constants[3].i = broadcast_type_C;
        constants[4].i = A.dims;
        constants[5].i = A.dims == 3 ? A.cstep : A.dims == 2 ? A.w : transA ? M : K;
        constants[6].i = B.dims;
        constants[7].i = B.dims == 3 ? B.cstep : B.dims == 2 ? B.w : transB ? K : N;
        constants[8].i = top_blob.dims;
        constants[9].i = top_blob.dims == 3 ? top_blob.cstep : top_blob.w;
        constants[10].i = out_elempack;
        constants[11].i = A_elempack;
        constants[12].i = B_elempack;

        if (opt.use_shader_local_memory)
        {
            VkMat dispatcher;
            dispatcher.w = (N + 3) / 4;
            dispatcher.h = (M + 3) / 4;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_gemm, bindings, constants, dispatcher);
        }
        else if (use_subgroup_ops)
        {
            bindings.resize(7);
            bindings[5] = A;
            bindings[6] = B;

            const int subgroup_size = vkdev->info.subgroup_size();

            const int blocks_x = (M + (UNROLL_SG_M * 4 - 1)) / (UNROLL_SG_M * 4);
            const int blocks_y = (N + (UNROLL_SG_N * 4 - 1)) / (UNROLL_SG_N * 4);

            VkMat dispatcher;
            dispatcher.w = (blocks_x * blocks_y) * subgroup_size;
            dispatcher.h = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_gemm, bindings, constants, dispatcher);
        }
        else
        {
            VkMat dispatcher;
            dispatcher.w = (N + 3) / 4;
            dispatcher.h = (M + 3) / 4;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_gemm, bindings, constants, dispatcher);
        }
    }

    return 0;
}

int Gemm_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    std::vector<VkMat> bottom_blobs(1);
    std::vector<VkMat> top_blobs(1);
    bottom_blobs[0] = bottom_blob;
    int ret = forward(bottom_blobs, top_blobs, cmd, opt);
    top_blob = top_blobs[0];
    return ret;
}

#if NCNN_WEIGHT_QUANT
bool Gemm_vulkan::use_weight_quantized_pipeline() const
{
    return is_weight_int8()
           || (weight_block_quantize && weight_block_quantize_bits != 8 && !weight_block_quantize_has_input_scale);
}

int Gemm_vulkan::get_weight_slice_rows() const
{
    const size_t alignment = std::max((size_t)16u, vkdev->info.buffer_offset_alignment());
    const size_t max_weight_size = vkdev->info.max_storage_buffer_range() / alignment * alignment;
    const int bits = weight_block_quantize_bits;
    // the row size must be available before loading B_data
    const size_t packed_row_size = ((size_t)(constantK / 32) * bits + (constantK % 32 * bits + 31) / 32) * 4;
    int rows = (int)std::min(max_weight_size / packed_row_size, (size_t)constantN);
    if (rows < constantN)
    {
        // keep packed output channels from crossing weight slices
        rows = rows / 8 * 8;
    }
    return rows;
}

static Option get_option_weight_quantized(const Option& opt, int output_elemtype)
{
    Option opt_wq = opt;
    opt_wq.use_fp16_packed = false;
    opt_wq.use_bf16_packed = false;
    opt_wq.use_fp16_arithmetic = false;
    if (opt.use_bf16_packed || opt.use_bf16_storage)
        opt_wq.use_fp16_storage = false;
    if (output_elemtype == 1)
    {
        opt_wq.use_fp16_storage = false;
        opt_wq.use_bf16_storage = false;
    }
    return opt_wq;
}

int Gemm_vulkan::create_pipeline_weight_quantized(const Option& opt)
{
    if (!vkdev)
        return -100;

    weight_slice_rows = get_weight_slice_rows();
    if (weight_slice_rows == 0)
        return -100;

    const Option opt_wq = get_option_weight_quantized(opt, output_elemtype);
    if ((quantize_term == 900 || quantize_term == 902) && opt.use_int8_inference)
    {
        int ret = create_pipeline_wq_int8(opt_wq);
        if (ret != 0)
            return ret;
    }

    if (!pipeline_gemm_wq_int8)
    {
        std::vector<vk_specialization_type> specializations(6);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = weight_int8_rotation ? 0 : transA;
        specializations[3].i = output_transpose;
        specializations[4].i = weight_block_quantize_bits;
        specializations[5].i = (weight_block_quantize || quantize_term == 900) ? weight_block_quantize_block_size : 0;

        pipeline_gemm_weight_quantized = new Pipeline(vkdev);
        pipeline_gemm_weight_quantized->set_local_size_xyz(8, 8, 1);
        Option opt_tile = opt_wq;
        if (pipeline_gemm_weight_quantized->local_size_x() != 8 || pipeline_gemm_weight_quantized->local_size_y() != 8)
            opt_tile.use_shader_local_memory = false;
        int ret = pipeline_gemm_weight_quantized->create(LayerShaderType::gemm_weight_quantized, opt_tile, specializations);
        if (ret != 0)
            return ret;

        ret = create_pipeline_weight_quantized_cm(opt_wq);
        if (ret != 0)
            return ret;
    }

    if (weight_int8_rotation && !fuse_convrot_quantize)
    {
        if ((size_t)weight_int8_rotation * sizeof(float) > vkdev->info.max_shared_memory_size())
            return -100;

        pipeline_gemm_convrot_rotate = new Pipeline(vkdev);
        pipeline_gemm_convrot_rotate->set_local_size_xyz(64, 1, 1);

        std::vector<vk_specialization_type> rotate_specializations(3);
        rotate_specializations[0].i = weight_int8_rotation;
        rotate_specializations[1].i = transA;
        rotate_specializations[2].i = pipeline_gemm_convrot_rotate->local_size_x();

        return pipeline_gemm_convrot_rotate->create(LayerShaderType::gemm_convrot_rotate, opt_wq, rotate_specializations);
    }

    return 0;
}

int Gemm_vulkan::create_pipeline_weight_quantized_cm(const Option& opt)
{
    if (!opt.use_cooperative_matrix || !vkdev->info.support_VK_KHR_cooperative_matrix()
            || vkdev->info.vendor_id() == 0x5143
            || (vkdev->info.type() == 3 && !opt.use_shader_local_memory)
            || (constantM != 0 && constantM < 8))
        return 0;

    const bool use_bf16 = opt.use_bf16_storage;
    if (use_bf16 ? !vkdev->info.support_bf16_cooperative_matrix()
            : !opt.use_fp16_storage || !vkdev->info.support_fp16_arithmetic() || !vkdev->info.support_cooperative_matrix())
        return 0;

    const VkComponentTypeKHR type = use_bf16 ? VK_COMPONENT_TYPE_BFLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;
    const int M = constantM ? constantM : 1024;
    int TM, TN, TK, subgroup_size;
    vkdev->info.get_optimal_cooperative_matrix_mnk(M, constantN, constantK, type, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, TM, TN, TK, subgroup_size);

    if (TM <= 0 || TN <= 0 || TK <= 0 || TN % 8 != 0 || TK % 8 != 0 || subgroup_size <= 0
            || (uint32_t)subgroup_size > vkdev->info.max_workgroup_size_x()
            || (uint32_t)subgroup_size > vkdev->info.max_workgroup_invocations())
        return 0;

    int UNROLL_M = std::min((M - 1) / TM + 1, 2);
    int UNROLL_N = std::min((constantN - 1) / TN + 1, 2);
    const size_t shared_out = (size_t)TM * TN * sizeof(float);
    const size_t max_shared = vkdev->info.max_shared_memory_size();
    if ((size_t)(TM * UNROLL_M + TN * UNROLL_N) * TK * 2 + shared_out > max_shared)
    {
        UNROLL_M = 1;
        UNROLL_N = 1;
        if ((size_t)(TM + TN) * TK * 2 + shared_out > max_shared)
            return 0;
    }

    coopmat_M_wq = TM * UNROLL_M;
    coopmat_N_wq = TN * UNROLL_N;

    std::vector<vk_specialization_type> specializations(12);
    specializations[0].f = alpha;
    specializations[1].f = beta;
    specializations[2].i = weight_int8_rotation ? 0 : transA;
    specializations[3].i = output_transpose;
    specializations[4].i = weight_block_quantize_bits;
    specializations[5].i = (weight_block_quantize || quantize_term == 900) ? weight_block_quantize_block_size : 0;
    specializations[6].i = TM;
    specializations[7].i = TN;
    specializations[8].i = TK;
    specializations[9].i = subgroup_size;
    specializations[10].i = UNROLL_M;
    specializations[11].i = UNROLL_N;

    pipeline_gemm_weight_quantized_cm = new Pipeline(vkdev);
    pipeline_gemm_weight_quantized_cm->set_subgroup_size(subgroup_size);
    pipeline_gemm_weight_quantized_cm->set_local_size_xyz(subgroup_size, 1, 1);
    return pipeline_gemm_weight_quantized_cm->create(LayerShaderType::gemm_weight_quantized_cm, opt, specializations);
}

int Gemm_vulkan::create_pipeline_wq_int8(const Option& opt)
{
    use_cooperative_matrix_wq_int8 = false;
    if (quantize_term == 902 && opt.use_cooperative_matrix && opt.use_int8_arithmetic && vkdev->info.support_int8_cooperative_matrix())
    {
        vkdev->info.get_optimal_cooperative_matrix_mnk(constantM ? constantM : 1024, constantN, constantK, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR, VK_SCOPE_SUBGROUP_KHR, coopmat_M,
                coopmat_N, coopmat_K, coopmat_subgroup_size);
        use_cooperative_matrix_wq_int8 = coopmat_M > 0 && coopmat_N > 0 && coopmat_N % 4 == 0 && coopmat_K > 0 && coopmat_K % 4 == 0 && coopmat_subgroup_size > 0;
    }

    if (use_cooperative_matrix_wq_int8)
    {
        const bool use_khr_cooperative_matrix = vkdev->info.support_VK_KHR_cooperative_matrix();
        const int K4p = use_khr_cooperative_matrix ? (((coopmat_K + 15) / 16) | 1) * 4 : coopmat_K / 4;
        const size_t shared_bytes = sizeof(int) * ((size_t)(coopmat_M + coopmat_N) * K4p + (size_t)coopmat_M * coopmat_N);
        // the NV shader uses the unpadded K stride for its int8 loads
        use_cooperative_matrix_wq_int8 = (use_khr_cooperative_matrix || coopmat_K <= 16 || coopmat_K % 16 == 0)
                                         && shared_bytes <= vkdev->info.max_shared_memory_size() && (uint32_t)coopmat_subgroup_size <= vkdev->info.max_workgroup_invocations()
                                         && (uint32_t)coopmat_subgroup_size <= vkdev->info.max_workgroup_size_x();
    }

    const bool use_integer_dot = vkdev->info.support_VK_KHR_shader_integer_dot_product()
                                 && vkdev->info.queryShaderIntegerDotProductFeatures().shaderIntegerDotProduct
                                 && vkdev->info.queryShaderIntegerDotProductProperties().integerDotProduct4x8BitPackedSignedAccelerated;
    if (quantize_term == 902 && !use_cooperative_matrix_wq_int8 && !use_integer_dot)
        return 0;

    fuse_convrot_quantize = opt.use_shader_local_memory && weight_int8_rotation != 0
                            && ((size_t)constantK + 64) * sizeof(float) <= vkdev->info.max_shared_memory_size();
    std::vector<vk_specialization_type> quantize_specializations(4);
    quantize_specializations[0].i = weight_int8_rotation && !fuse_convrot_quantize ? 0 : transA;
    quantize_specializations[1].i = quantize_term == 900 ? 32 : 0;
    quantize_specializations[2].i = fuse_convrot_quantize ? constantK : 1;
    quantize_specializations[3].i = fuse_convrot_quantize ? weight_int8_rotation : 0;

    pipeline_gemm_quantize_A_wq_int8 = new Pipeline(vkdev);
    pipeline_gemm_quantize_A_wq_int8->set_local_size_xyz(quantize_term == 900 ? 8 : 64, 1, 1);
    int ret = pipeline_gemm_quantize_A_wq_int8->create(LayerShaderType::gemm_quantize_A_wq_int8, opt, quantize_specializations);
    if (ret != 0)
        return ret;

    std::vector<vk_specialization_type> specializations(4);
    specializations[0].f = alpha;
    specializations[1].f = beta;
    specializations[2].i = output_transpose;
    specializations[3].i = quantize_term == 900 ? 32 : 0;

    pipeline_gemm_wq_int8 = new Pipeline(vkdev);

    if (use_cooperative_matrix_wq_int8)
    {
        specializations.resize(7);
        specializations[3].i = coopmat_M;
        specializations[4].i = coopmat_N;
        specializations[5].i = coopmat_K;
        specializations[6].i = coopmat_subgroup_size;

        pipeline_gemm_wq_int8->set_subgroup_size(coopmat_subgroup_size);
        pipeline_gemm_wq_int8->set_local_size_xyz(coopmat_subgroup_size, 1, 1);
        return pipeline_gemm_wq_int8->create(LayerShaderType::gemm_wq_int8_cm, opt, specializations);
    }

    pipeline_gemm_wq_int8->set_local_size_xyz(8, 8, 1);
    Option opt_tile = opt;
    if (pipeline_gemm_wq_int8->local_size_x() != 8 || pipeline_gemm_wq_int8->local_size_y() != 8)
        opt_tile.use_shader_local_memory = false;
    return pipeline_gemm_wq_int8->create(LayerShaderType::gemm_wq_int8, opt_tile, specializations);
}

static bool record_weight_upload(VkTransfer& cmd, const Mat& src, VkMat& dst, size_t max_storage_buffer_range, const Option& opt, bool flatten = true)
{
    if (src.empty())
        return false;

    const uint64_t pending = cmd.pending_upload_total();
    cmd.record_upload(src, dst, opt, flatten);
    if (dst.empty() || dst.buffer_capacity() > max_storage_buffer_range)
        return false;

    if (cmd.pending_upload_total() != pending)
        return true;

    // host and writable disk weights are copied directly without a GPU command
    return dst.data->storage_type != 0 && dst.mapped_ptr() && (dst.data->access_flags & VK_ACCESS_HOST_WRITE_BIT);
}

int Gemm_vulkan::upload_model_weight_quantized(VkTransfer& cmd, const Option& opt)
{
    const size_t max_storage_buffer_range = vkdev->info.max_storage_buffer_range();
    const int packed_bytes = B_data.w;
    const int packed_words = packed_bytes / 4 + (packed_bytes % 4 != 0);
    // block quantized weights store divisors, 900-902 store multipliers
    // Q8_0 keeps two fp16 bytes per multiplier
    const int num_descales = weight_block_quantize ? B_data_quantize_scales.w : quantize_term == 900 ? B_data_descales.w / 2 : B_data_descales.w;
    const int n = (constantN - 1) / weight_slice_rows + 1;
    std::vector<VkMat> B_data_packed_gpu_tmp(n);
    std::vector<VkMat> B_data_descales_gpu_tmp(n);
    VkMat C_data_gpu_tmp;
    uint64_t pending_upload_total = cmd.pending_upload_total();
    int ret = 0;

    const Option opt_fp32 = get_option_weight_quantized(opt, 1);
    for (int i = 0; i < n; i++)
    {
        const int j = i * weight_slice_rows;
        const int max_jj = std::min(weight_slice_rows, constantN - j);
        Mat B_packed;
        if (packed_bytes % 16 == 0)
        {
            B_packed = Mat(packed_words, max_jj, B_data.row<unsigned char>(j), (size_t)4u);
        }
        else
        {
            B_packed.create(packed_words, max_jj, (size_t)4u);
            if (B_packed.empty())
            {
                ret = -100;
                break;
            }

            const size_t row_bytes = (size_t)packed_words * 4;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int jj = 0; jj < max_jj; jj++)
            {
                unsigned char* outptr = B_packed.row<unsigned char>(jj);
                memcpy(outptr, B_data.row<unsigned char>(j + jj), packed_bytes);
                memset(outptr + packed_bytes, 0, row_bytes - packed_bytes);
            }
        }

        // each output row has K-group descales, or a single channel descale
        // Q8_0 stores two fp16 descales per word, other modes store fp32
        Mat B_descales;
        if (quantize_term == 900)
        {
            const int count = num_descales * max_jj;
            B_descales.create((count + 1) / 2, (size_t)4u);
            if (B_descales.empty())
            {
                ret = -100;
                break;
            }

            const unsigned char* ptr = (const unsigned char*)B_data_descales.data + (size_t)j * num_descales * 2;
            unsigned int* outptr = B_descales;
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int g = 0; g < B_descales.w; g++)
            {
                const unsigned char* p = ptr + (size_t)g * 4;
                const unsigned int lo = p[0] | (p[1] << 8);
                const unsigned int hi = g * 2 + 1 < count ? p[2] | (p[3] << 8) : 0;
                outptr[g] = lo | (hi << 16);
            }
        }
        else if (weight_block_quantize)
        {
            B_descales.create(num_descales, max_jj, (size_t)4u);
            if (B_descales.empty())
            {
                ret = -100;
                break;
            }

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int jj = 0; jj < max_jj; jj++)
            {
                const float* ptr = B_data_quantize_scales.row(j + jj);
                float* outptr = B_descales.row(jj);
                for (int g = 0; g < num_descales; g++)
                    outptr[g] = 1.f / ptr[g];
            }
        }
        else
        {
            const size_t count = (size_t)num_descales * max_jj;
            float* ptr = (float*)B_data_descales.data + (size_t)j * num_descales;
            if (count % 4 == 0)
            {
                B_descales = Mat(num_descales, max_jj, ptr, (size_t)4u);
            }
            else
            {
                B_descales.create(num_descales, max_jj, (size_t)4u);
                if (B_descales.empty())
                {
                    ret = -100;
                    break;
                }
                memcpy(B_descales.data, ptr, count * sizeof(float));
                memset((float*)B_descales.data + count, 0, (B_descales.total() - count) * sizeof(float));
            }
        }

        VkMat& B_gpu = B_data_packed_gpu_tmp[i];
        VkMat& B_descales_gpu = B_data_descales_gpu_tmp[i];
        if (!record_weight_upload(cmd, B_packed, B_gpu, max_storage_buffer_range, opt_fp32, false)
                || !record_weight_upload(cmd, B_descales, B_descales_gpu, max_storage_buffer_range, opt_fp32, false))
        {
            ret = -100;
            break;
        }

        // flush staging uploads between slices at the same threshold as Net
        if (i + 1 < n && cmd.pending_upload_total() > 256 * 1024 * 1024)
        {
            ret = cmd.submit_and_wait();
            if (ret != 0)
                vkDeviceWaitIdle(vkdev->vkdevice());
            const int reset_ret = cmd.reset();
            pending_upload_total = cmd.pending_upload_total();
            if (ret == 0)
                ret = reset_ret;
            if (ret != 0)
                break;
        }
    }

    if (ret == 0 && constantC && constant_broadcast_type_C != -1)
    {
        const size_t count = (size_t)C_data.w * C_data.h;
        Mat C_packed = C_data;
        if (C_data.total() > count && C_data.refcount == 0)
        {
            Mat C;
            C.create_like(C_data);
            if (C.empty())
            {
                ret = -100;
            }
            else
            {
                memcpy(C.data, C_data.data, count * C_data.elemsize);
                memset((unsigned char*)C.data + count * C_data.elemsize, 0, (C.total() - count) * C_data.elemsize);
                C_packed = C;
            }
        }
        const Option opt_wq = get_option_weight_quantized(opt, output_elemtype);
        if (ret == 0 && !record_weight_upload(cmd, C_packed, C_data_gpu_tmp, max_storage_buffer_range, opt_wq))
            ret = -100;
    }

    if (ret != 0)
    {
        // keep the temporary destinations alive until all recorded copies finish
        if (cmd.pending_upload_total() != pending_upload_total)
        {
            if (cmd.submit_and_wait() != 0)
                vkDeviceWaitIdle(vkdev->vkdevice());
            cmd.reset();
        }
        return ret;
    }

    B_data_packed_gpu.swap(B_data_packed_gpu_tmp);
    B_data_descales_gpu.swap(B_data_descales_gpu_tmp);
    C_data_gpu = C_data_gpu_tmp;

    if (opt.lightmode)
    {
        B_data.release();
        B_data_quantize_scales.release();
        B_data_descales.release();
        C_data.release();
    }

    return 0;
}

int Gemm_vulkan::forward_weight_quantized(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    if (bottom_blobs.empty() || top_blobs.empty())
        return -1;

    const VkMat& A = bottom_blobs[0];
    if (A.empty() || A.dims > 3 || (A.dims == 3 && A.h != 1))
        return -1;
    const size_t max_storage_buffer_range = vkdev->info.max_storage_buffer_range();
    if (A.buffer_capacity() > max_storage_buffer_range)
        return -100;

    const int A_rows = A.dims == 3 ? A.c * A.elempack : A.dims == 2 ? A.h * A.elempack : 1;
    const int A_cols = A.dims == 1 ? A.w * A.elempack : A.w;
    const int M = transA ? A_cols : A_rows;
    const int N = constantN;
    const int K = constantK;
    const bool fixed_m = constantM && (!weight_block_quantize || (constantC && constant_broadcast_type_C >= 1 && constant_broadcast_type_C <= 3));
    if (M <= 0 || M > INT_MAX / N || M > INT_MAX / K || (fixed_m && M != constantM) || (transA ? A_rows : A_cols) != K)
    {
        NCNN_LOGE("Gemm invalid Vulkan input for quantized weights");
        return -1;
    }

    const Option opt_wq = get_option_weight_quantized(opt, output_elemtype);
    const int cast_type = opt_wq.use_bf16_storage ? 5 : opt_wq.use_fp16_storage ? 2 : 1;
    const size_t elemsize = cast_type == 1 ? 4u : 2u;
    if ((size_t)M * K > max_storage_buffer_range / elemsize)
        return -100;

    const bool use_wq_int8 = pipeline_gemm_wq_int8 != 0;
    const bool rotate_A = weight_int8_rotation != 0;
    Option opt_workspace = opt;
    opt_workspace.blob_vkallocator = opt.workspace_vkallocator;
    const bool use_bf16 = opt.use_bf16_storage || opt.use_bf16_packed;
    VkMat A_cast;
    const int A_elempack = use_wq_int8 || rotate_A || A.dims == 1 ? 1 : A.elempack;
    const int A_cast_type = A.elembits() == 32 ? 1 : A.elembits() == 16 ? (use_bf16 ? 5 : 2) : 4;
    if (A.elempack != A_elempack || A_cast_type != cast_type)
    {
        vkdev->convert_packing(A, A_cast, A_elempack, cast_type, cmd, opt_workspace);
        if (A_cast.empty() || A_cast.buffer_capacity() > max_storage_buffer_range)
            return -100;
    }
    else
    {
        A_cast = A;
    }

    VkMat C;
    int broadcast_type_C = -1;
    if (constantC && constant_broadcast_type_C != -1)
    {
        C = C_data_gpu;
        broadcast_type_C = constant_broadcast_type_C;
    }
    else if (!constantC && bottom_blobs.size() == 2 && !bottom_blobs[1].empty())
    {
        const VkMat& C0 = bottom_blobs[1];
        if (C0.buffer_capacity() > max_storage_buffer_range)
            return -100;

        const int C_cast_type = C0.elembits() == 32 ? 1 : C0.elembits() == 16 ? (use_bf16 ? 5 : 2) : 4;
        if (C0.elempack == 1 && C_cast_type == cast_type)
        {
            C = C0;
        }
        else
        {
            if (C0.total() * C0.elempack > max_storage_buffer_range / elemsize)
                return -100;

            vkdev->convert_packing(C0, C, 1, cast_type, cmd, opt_workspace);
            if (C.empty() || C.buffer_capacity() > max_storage_buffer_range)
                return -100;
        }

        if (C.dims == 1 && C.w == 1)
            broadcast_type_C = 0;
        if (C.dims == 1 && C.w == M)
            broadcast_type_C = 1;
        if (C.dims == 2 && C.w == 1 && C.h == M)
            broadcast_type_C = 2;
        if (C.dims == 2 && C.w == N && C.h == M)
            broadcast_type_C = 3;
        if (C.w == N && (C.dims == 1 || (C.dims == 2 && C.h == 1)))
            broadcast_type_C = 4;
        if (broadcast_type_C == -1 && weight_block_quantize)
            broadcast_type_C = 0;
        if (broadcast_type_C == -1)
        {
            NCNN_LOGE("Gemm unsupported Vulkan bias broadcast for quantized weights");
            return -1;
        }
    }

    const int top_w = output_transpose ? M : N;
    const int top_h = output_transpose ? N : M;
    const int out_elempack = output_elempack == 1 || top_h % 4 != 0 ? 1 : 4;
    if (output_elempack != 0 && output_elempack != 1 && output_elempack != 4)
    {
        NCNN_LOGE("Gemm invalid Vulkan output packing for quantized weights");
        return -1;
    }

    const int shader_out_elempack = use_wq_int8 ? 1 : out_elempack;
    int out_cast_type = cast_type;
    // the graph storage precision applies to pack1 outputs as well
    if (output_elemtype == 0)
    {
        if (opt.use_bf16_storage || opt.use_bf16_packed)
            out_cast_type = 5;
        else if (opt.use_fp16_storage || opt.use_fp16_packed)
            out_cast_type = 2;
    }
    const bool repack_output = out_elempack != shader_out_elempack || out_cast_type != cast_type;
    VkAllocator* out_allocator = repack_output ? opt.workspace_vkallocator : opt.blob_vkallocator;
    const size_t out_elemsize = elemsize * shader_out_elempack;
    if ((size_t)top_w * top_h > max_storage_buffer_range / elemsize)
        return -100;
    VkMat out;
    if (output_N1M)
        out.create(top_w, 1, top_h / shader_out_elempack, out_elemsize, shader_out_elempack, out_allocator);
    else
        out.create(top_w, top_h / shader_out_elempack, out_elemsize, shader_out_elempack, out_allocator);
    if (out.empty() || out.buffer_capacity() > max_storage_buffer_range)
        return -100;

    if (use_wq_int8)
    {
        int ret = gemm_wq_int8(A_cast, C, M, broadcast_type_C, out, cmd, opt);
        if (ret != 0)
            return ret;
    }
    else
    {
        if (rotate_A)
        {
            VkMat A_rotated;
            int ret = rotate_A_convrot(A_cast, A_rotated, M, K, cmd, opt);
            if (ret != 0)
                return ret;
            A_cast = A_rotated;
        }

        const bool use_cm = pipeline_gemm_weight_quantized_cm && M >= coopmat_M_wq;
        const Pipeline* pipeline = use_cm ? pipeline_gemm_weight_quantized_cm : pipeline_gemm_weight_quantized;

        std::vector<VkMat> bindings(use_cm ? 5 : 7);
        bindings[0] = A_cast;
        bindings[3] = C;
        bindings[4] = out;
        if (!use_cm)
        {
            bindings[5] = A_cast;
            bindings[6] = out;
        }

        std::vector<vk_constant_type> constants(11);
        constants[0].i = M;
        constants[1].i = N;
        constants[2].i = K;
        constants[3].i = A_cast.dims == 3 ? (int)A_cast.cstep : A_cast.w;
        constants[4].i = B_data_packed_gpu[0].w;
        constants[5].i = out.dims == 3 ? (int)out.cstep : out.w;
        constants[6].i = broadcast_type_C;
        constants[7].i = A_cast.dims == 1 ? 1 : A_cast.elempack;
        constants[8].i = out.elempack;

        VkMat dispatcher;
        dispatcher.h = use_cm ? (M - 1) / coopmat_M_wq + 1 : (M - 1) / 4 + 1;
        dispatcher.c = 1;
        for (int i = 0; i < (int)B_data_packed_gpu.size(); i++)
        {
            const VkMat& B = B_data_packed_gpu[i];
            bindings[1] = B;
            bindings[2] = B_data_descales_gpu[i];
            constants[9].i = i * weight_slice_rows;
            constants[10].i = B.h;
            dispatcher.w = (B.h - 1) / (use_cm ? coopmat_N_wq : 4) + 1;
            if (use_cm)
            {
                if ((uint32_t)dispatcher.w > INT_MAX / pipeline->local_size_x())
                    return -100;
                dispatcher.w *= pipeline->local_size_x();
            }

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        }
    }

    if (repack_output)
    {
        vkdev->convert_packing(out, top_blobs[0], out_elempack, out_cast_type, cmd, opt_wq);
        return top_blobs[0].empty() ? -100 : 0;
    }

    top_blobs[0] = out;
    return 0;
}

int Gemm_vulkan::rotate_A_convrot(const VkMat& A, VkMat& A_rotated, int M, int K, VkCompute& cmd, const Option& opt) const
{
    const int64_t dispatcher_w = (int64_t)(K / weight_int8_rotation) * pipeline_gemm_convrot_rotate->local_size_x();
    if (dispatcher_w > INT_MAX)
        return -100;

    A_rotated.create(K, M, A.elemsize, 1, opt.workspace_vkallocator);
    if (A_rotated.empty() || A_rotated.buffer_capacity() > vkdev->info.max_storage_buffer_range())
        return -100;

    std::vector<VkMat> bindings(2);
    bindings[0] = A;
    bindings[1] = A_rotated;

    std::vector<vk_constant_type> constants(2);
    constants[0].i = K;
    constants[1].i = A.dims == 3 ? (int)A.cstep : A.w;

    VkMat dispatcher;
    dispatcher.w = (int)dispatcher_w;
    dispatcher.h = M;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_gemm_convrot_rotate, bindings, constants, dispatcher);

    return 0;
}

int Gemm_vulkan::gemm_wq_int8(const VkMat& A, const VkMat& C, int M, int broadcast_type_C, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int K = constantK;
    const int N = constantN;
    const int K4 = B_data_packed_gpu[0].w;
    const int num_descales = quantize_term == 900 ? K / 32 : 1;
    const int64_t dispatcher_w = (int64_t)num_descales * pipeline_gemm_quantize_A_wq_int8->local_size_x();
    if (dispatcher_w > INT_MAX)
        return -100;

    VkMat A_rotated;
    const bool rotate_A = weight_int8_rotation && !fuse_convrot_quantize;
    if (rotate_A)
    {
        int ret = rotate_A_convrot(A, A_rotated, M, K, cmd, opt);
        if (ret != 0)
            return ret;
    }
    const VkMat& A0 = rotate_A ? A_rotated : A;

    VkMat A_int8(K4, M, (size_t)4u, 1, opt.workspace_vkallocator);
    VkMat A_descales(num_descales, M, (size_t)4u, 1, opt.workspace_vkallocator);
    const size_t max_storage_buffer_range = vkdev->info.max_storage_buffer_range();
    if (A_int8.empty() || A_descales.empty() || A_int8.buffer_capacity() > max_storage_buffer_range || A_descales.buffer_capacity() > max_storage_buffer_range)
        return -100;

    {
        std::vector<VkMat> bindings(3);
        bindings[0] = A0;
        bindings[1] = A_int8;
        bindings[2] = A_descales;

        std::vector<vk_constant_type> constants(3);
        constants[0].i = K;
        constants[1].i = K4;
        constants[2].i = A0.dims == 3 ? (int)A0.cstep : A0.w;

        VkMat dispatcher;
        dispatcher.w = (int)dispatcher_w;
        dispatcher.h = M;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_gemm_quantize_A_wq_int8, bindings, constants, dispatcher);
    }

    std::vector<VkMat> bindings(6);
    bindings[0] = A_int8;
    bindings[2] = A_descales;
    bindings[4] = C;
    bindings[5] = top_blob;

    std::vector<vk_constant_type> constants(7);
    constants[0].i = M;
    constants[1].i = N;
    constants[2].i = K4;
    constants[3].i = broadcast_type_C;
    constants[4].i = top_blob.dims == 3 ? (int)top_blob.cstep : top_blob.w;

    const bool use_cm = use_cooperative_matrix_wq_int8;
    const Pipeline* pipeline = pipeline_gemm_wq_int8;
    VkMat dispatcher;
    dispatcher.h = use_cm ? (M - 1) / coopmat_M + 1 : M;
    dispatcher.c = 1;
    for (int i = 0; i < (int)B_data_packed_gpu.size(); i++)
    {
        const VkMat& B = B_data_packed_gpu[i];
        bindings[1] = B;
        bindings[3] = B_data_descales_gpu[i];
        constants[5].i = i * weight_slice_rows;
        constants[6].i = B.h;
        dispatcher.w = (B.h - 1) / (use_cm ? coopmat_N : 4) + 1;
        if (use_cm)
        {
            if ((uint32_t)dispatcher.w > INT_MAX / pipeline->local_size_x())
                return -100;
            dispatcher.w *= pipeline->local_size_x();
        }

        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }

    return 0;
}
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
int Gemm_vulkan::create_pipeline_int8(const Option& opt)
{
    Option opt_int8 = opt;
    bool use_qcom_cooperative_matrix = false;
    opt_int8.use_fp16_arithmetic = false;
    opt_int8.use_int16_packed = false;
    opt_int8.use_int16_storage = false;

    coopmat_M = 0;
    coopmat_N = 0;
    coopmat_K = 0;
    coopmat_subgroup_size = 0;

    use_cooperative_matrix = vkdev->info.support_int8_cooperative_matrix() && opt.use_cooperative_matrix && opt.use_int8_arithmetic;
    if (use_cooperative_matrix)
    {
        int M = constantM ? constantM : 1024;
        int N = constantN ? constantN : 1024;
        int K = constantK ? constantK : 1024;

        vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR, VK_SCOPE_SUBGROUP_KHR, coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size);

        use_qcom_cooperative_matrix = vkdev->info.support_cooperative_matrix_conversion();
        const uint32_t qcom_required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT;
        if ((vkdev->info.support_subgroup_ops() & qcom_required_subgroup_ops) != qcom_required_subgroup_ops)
            use_qcom_cooperative_matrix = false;

        // qcom conversion assigns a row or column to each subgroup invocation
        if (coopmat_M < 4 || (coopmat_M & (coopmat_M - 1)) || coopmat_M > coopmat_subgroup_size
                || (coopmat_subgroup_size & (coopmat_subgroup_size - 1)) || coopmat_N < 8 || coopmat_N > 64 || (coopmat_N & (coopmat_N - 1))
                || (coopmat_N != coopmat_subgroup_size && coopmat_N * 2 != coopmat_subgroup_size && coopmat_N * 4 != coopmat_subgroup_size)
                || coopmat_K != 32)
            use_qcom_cooperative_matrix = false;

        if (coopmat_M == 0 || coopmat_N == 0 || coopmat_K == 0)
        {
            use_cooperative_matrix = false;
        }
        else
        {
            UNROLL_SG_M = std::min((M + coopmat_M - 1) / coopmat_M, 2);
            UNROLL_SG_N = std::min((N + coopmat_N - 1) / coopmat_N, 2);
            UNROLL_SG_K = std::min((K + coopmat_K - 1) / coopmat_K, 2);

            if (vkdev->info.vendor_id() == 0x5143)
            {
                // adreno int8 register allocation fails with subgroup tile unrolling
                UNROLL_SG_M = 1;
                UNROLL_SG_N = 1;
            }

            UNROLL_WG_M = std::min((M + coopmat_M * UNROLL_SG_M - 1) / (coopmat_M * UNROLL_SG_M), 2);
            UNROLL_WG_N = std::min((N + coopmat_N * UNROLL_SG_N - 1) / (coopmat_N * UNROLL_SG_N), 2);

            // match the aligned packed int8 row strides in gemm_int8_cm
            const bool use_khr_cooperative_matrix = vkdev->info.support_VK_KHR_cooperative_matrix();
            const int Kd4p = use_khr_cooperative_matrix ? (((coopmat_K + 15) / 16) | 1) * 4 : coopmat_K / 4;
            const int Nd4p = use_khr_cooperative_matrix ? (((coopmat_N + 15) / 16) | 1) * 4 : coopmat_N / 4;
            const size_t shared_a = 4 * coopmat_M * Kd4p;
            const size_t shared_b = 4 * coopmat_K * Nd4p;
            const size_t shared_o = 4 * coopmat_M * coopmat_N;

            for (;;)
            {
                const size_t shared_bytes = shared_a * UNROLL_WG_M * UNROLL_SG_M * UNROLL_SG_K
                                            + shared_b * UNROLL_WG_N * UNROLL_SG_N * UNROLL_SG_K
                                            + shared_o * UNROLL_WG_M * UNROLL_WG_N * UNROLL_SG_M * UNROLL_SG_N;
                const uint32_t invocations = coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N;
                if (shared_bytes <= vkdev->info.max_shared_memory_size() && invocations <= vkdev->info.max_workgroup_invocations()
                        && invocations <= vkdev->info.max_workgroup_size_x() && (uint32_t)(UNROLL_WG_M * UNROLL_WG_N) <= vkdev->info.max_compute_workgroup_subgroups())
                    break;

                // reduce K first to preserve output reuse
                if (UNROLL_SG_K > 1)
                    UNROLL_SG_K = 1;
                else if (UNROLL_WG_N > 1)
                    UNROLL_WG_N = 1;
                else if (UNROLL_WG_M > 1)
                    UNROLL_WG_M = 1;
                else if (UNROLL_SG_N > 1)
                    UNROLL_SG_N = 1;
                else if (UNROLL_SG_M > 1)
                    UNROLL_SG_M = 1;
                else
                {
                    use_cooperative_matrix = false;
                    break;
                }
            }
        }
    }

    if (constantA)
    {
        if (use_cooperative_matrix)
        {
            const int blocks_m = (constantM + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
            const int M_aligned = blocks_m * coopmat_M * UNROLL_SG_M * UNROLL_WG_M;
            const int M4_aligned = (M_aligned + 3) / 4;

            A_data_int8_descales.create(M4_aligned, (size_t)16u, 4);
            if (A_data_int8_descales.empty())
                return -100;
            memset(A_data_int8_descales.data, 0, A_data_int8_descales.total() * A_data_int8_descales.elemsize);

            if (A_data.elemsize == (size_t)1u)
            {
                for (int i = 0; i < constantM; i++)
                {
                    const float scale = A_data_int8_scales[i];
                    A_data_int8_descales[i] = scale == 0.f ? 0.f : 1.f / scale;
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < constantM; i++)
                {
                    float absmax = 0.f;
                    for (int k = 0; k < constantK; k++)
                    {
                        const float v = transA ? A_data.row(k)[i] : A_data.row(i)[k];
                        absmax = std::max(absmax, v < 0.f ? -v : v);
                    }

                    A_data_int8_descales[i] = absmax == 0.f ? 0.f : absmax * (1.f / 127.f);
                }
            }

            const int kk = (constantK + coopmat_K - 1) / coopmat_K;
            const int kkg = (kk + UNROLL_SG_K - 1) / UNROLL_SG_K;
            const int coopmat_Kd4 = coopmat_K / 4;
            const int coopmat_Kd4p = vkdev->info.support_VK_KHR_cooperative_matrix() ? (((coopmat_Kd4 + 3) / 4) | 1) * 4 : coopmat_Kd4;

            const int A_data_int8_packed_size = coopmat_M * coopmat_Kd4p * UNROLL_SG_K * UNROLL_SG_M * UNROLL_WG_M * kkg;
            A_data_int8_packed.create(A_data_int8_packed_size, blocks_m, (size_t)4u, 4);
            if (A_data_int8_packed.empty())
                return -100;
            A_data_int8_packed.fill(0);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int bm = 0; bm < blocks_m; bm++)
            {
                signed char* p = A_data_int8_packed.row<signed char>(bm);

                for (int kg = 0; kg < kkg; kg++)
                {
                    for (int wm = 0; wm < UNROLL_WG_M; wm++)
                    {
                        for (int zk = 0; zk < UNROLL_SG_K; zk++)
                        {
                            const int kt = kg * UNROLL_SG_K + zk;
                            for (int zm = 0; zm < UNROLL_SG_M; zm++)
                            {
                                for (int i = 0; i < coopmat_M; i++)
                                {
                                    for (int k4 = 0; k4 < coopmat_Kd4; k4++)
                                    {
                                        for (int r = 0; r < 4; r++)
                                        {
                                            const int gmi = ((bm * UNROLL_WG_M + wm) * UNROLL_SG_M + zm) * coopmat_M + i;
                                            const int gki = kt * coopmat_K + k4 * 4 + r;

                                            if (kt < kk && gmi < constantM && gki < constantK)
                                            {
                                                const int offset = ((kg * UNROLL_WG_M + wm) * (UNROLL_SG_K * UNROLL_SG_M * coopmat_M * coopmat_Kd4p) + ((zk * UNROLL_SG_M + zm) * coopmat_M + i) * coopmat_Kd4p + k4) * 4 + r;
                                                if (A_data.elemsize == (size_t)1u)
                                                {
                                                    p[offset] = transA ? A_data.row<const signed char>(gki)[gmi] : A_data.row<const signed char>(gmi)[gki];
                                                }
                                                else
                                                {
                                                    const float v = transA ? A_data.row(gki)[gmi] : A_data.row(gmi)[gki];
                                                    const float descale = A_data_int8_descales[gmi];
                                                    const float scale = descale == 0.f ? 1.f : 1.f / descale;
                                                    p[offset] = float2int8(v * scale);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        else
        {
            const int K4 = (constantK + 3) / 4;
            const int K4p = (int)alignSize((size_t)K4, 2);
            const int M4 = (constantM + 3) / 4;
            const int M4_aligned = (M4 + 7) / 8 * 8;
            A_data_int8_packed.create(K4p, M4_aligned * 4, (size_t)4u, 4);
            if (A_data_int8_packed.empty())
                return -100;
            A_data_int8_packed.fill(0);

            A_data_int8_descales.create(M4_aligned, (size_t)16u, 4);
            if (A_data_int8_descales.empty())
                return -100;
            memset(A_data_int8_descales.data, 0, A_data_int8_descales.total() * A_data_int8_descales.elemsize);

            if (A_data.elemsize == (size_t)1u)
            {
                for (int i = 0; i < constantM; i++)
                {
                    const float scale = A_data_int8_scales[i];
                    A_data_int8_descales[i] = scale == 0.f ? 0.f : 1.f / scale;
                }

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < constantM; i++)
                {
                    signed char* outptr = A_data_int8_packed.row<signed char>(i);

                    const int K4_full = constantK / 4;
                    for (int k4 = 0; k4 < K4_full; k4++)
                    {
                        const int k = k4 * 4;

                        outptr[0] = transA ? A_data.row<const signed char>(k + 0)[i] : A_data.row<const signed char>(i)[k + 0];
                        outptr[1] = transA ? A_data.row<const signed char>(k + 1)[i] : A_data.row<const signed char>(i)[k + 1];
                        outptr[2] = transA ? A_data.row<const signed char>(k + 2)[i] : A_data.row<const signed char>(i)[k + 2];
                        outptr[3] = transA ? A_data.row<const signed char>(k + 3)[i] : A_data.row<const signed char>(i)[k + 3];
                        outptr += 4;
                    }

                    if (K4_full < K4)
                    {
                        const int k = K4_full * 4;
                        for (int r = 0; k + r < constantK; r++)
                        {
                            outptr[r] = transA ? A_data.row<const signed char>(k + r)[i] : A_data.row<const signed char>(i)[k + r];
                        }
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int i = 0; i < constantM; i++)
                {
                    float absmax = 0.f;
                    for (int k = 0; k < constantK; k++)
                    {
                        const float v = transA ? A_data.row(k)[i] : A_data.row(i)[k];
                        absmax = std::max(absmax, v < 0.f ? -v : v);
                    }

                    const float A_int8_scale = absmax == 0.f ? 1.f : 127.f / absmax;
                    A_data_int8_descales[i] = absmax == 0.f ? 0.f : absmax * (1.f / 127.f);

                    signed char* outptr = A_data_int8_packed.row<signed char>(i);

                    const int K4_full = constantK / 4;
                    for (int k4 = 0; k4 < K4_full; k4++)
                    {
                        const int k = k4 * 4;

                        outptr[0] = float2int8((transA ? A_data.row(k + 0)[i] : A_data.row(i)[k + 0]) * A_int8_scale);
                        outptr[1] = float2int8((transA ? A_data.row(k + 1)[i] : A_data.row(i)[k + 1]) * A_int8_scale);
                        outptr[2] = float2int8((transA ? A_data.row(k + 2)[i] : A_data.row(i)[k + 2]) * A_int8_scale);
                        outptr[3] = float2int8((transA ? A_data.row(k + 3)[i] : A_data.row(i)[k + 3]) * A_int8_scale);
                        outptr += 4;
                    }

                    if (K4_full < K4)
                    {
                        const int k = K4_full * 4;
                        for (int r = 0; k + r < constantK; r++)
                        {
                            outptr[r] = float2int8((transA ? A_data.row(k + r)[i] : A_data.row(i)[k + r]) * A_int8_scale);
                        }
                    }
                }
            }
        }
    }

    if (constantB)
    {
        B_data_int8_descale.create(1);
        if (B_data_int8_descale.empty())
            return -100;

        if (use_cooperative_matrix)
        {
            if (B_data.elemsize == (size_t)1u)
            {
                B_data_int8_descale[0] = B_data_int8_scale == 0.f ? 0.f : 1.f / B_data_int8_scale;
            }
            else
            {
                float absmax = 0.f;
                for (int j = 0; j < constantN; j++)
                {
                    for (int k = 0; k < constantK; k++)
                    {
                        const float v = transB ? B_data.row(j)[k] : B_data.row(k)[j];
                        absmax = std::max(absmax, v < 0.f ? -v : v);
                    }
                }

                B_data_int8_descale[0] = absmax == 0.f ? 0.f : absmax * (1.f / 127.f);
            }

            const int blocks_n = (constantN + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);
            const int kk = (constantK + coopmat_K - 1) / coopmat_K;
            const int kkg = (kk + UNROLL_SG_K - 1) / UNROLL_SG_K;
            const int coopmat_Nd4 = coopmat_N / 4;
            const int coopmat_Nd4p = vkdev->info.support_VK_KHR_cooperative_matrix() ? (((coopmat_Nd4 + 3) / 4) | 1) * 4 : coopmat_Nd4;

            const int B_data_int8_packed_size = coopmat_K * coopmat_Nd4p * UNROLL_SG_K * UNROLL_SG_N * UNROLL_WG_N * kkg;
            B_data_int8_packed.create(B_data_int8_packed_size, blocks_n, (size_t)4u, 4);
            if (B_data_int8_packed.empty())
                return -100;
            B_data_int8_packed.fill(0);

            if (use_qcom_cooperative_matrix)
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int bn = 0; bn < blocks_n; bn++)
                {
                    signed char* p = B_data_int8_packed.row<signed char>(bn);

                    for (int kg = 0; kg < kkg; kg++)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                const int kt = kg * UNROLL_SG_K + zk;
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_K; i++)
                                    {
                                        for (int j4 = 0; j4 < coopmat_Nd4; j4++)
                                        {
                                            for (int r = 0; r < 4; r++)
                                            {
                                                const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j4 * 4 + r;
                                                const int gki = kt * coopmat_K + i;

                                                if (kt < kk && gni < constantN && gki < constantK)
                                                {
                                                    const int offset = ((kg * UNROLL_WG_N + wn) * UNROLL_SG_K * UNROLL_SG_N + zk * UNROLL_SG_N + zn) * coopmat_K * coopmat_Nd4p * 4 + (j4 * 4 + r) * coopmat_K + i;
                                                    if (B_data.elemsize == (size_t)1u)
                                                    {
                                                        p[offset] = transB ? B_data.row<const signed char>(gni)[gki] : B_data.row<const signed char>(gki)[gni];
                                                    }
                                                    else
                                                    {
                                                        const float v = transB ? B_data.row(gni)[gki] : B_data.row(gki)[gni];
                                                        const float descale = B_data_int8_descale[0];
                                                        const float scale = descale == 0.f ? 1.f : 1.f / descale;
                                                        p[offset] = float2int8(v * scale);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                #pragma omp parallel for num_threads(opt.num_threads)
                for (int bn = 0; bn < blocks_n; bn++)
                {
                    signed char* p = B_data_int8_packed.row<signed char>(bn);

                    for (int kg = 0; kg < kkg; kg++)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                const int kt = kg * UNROLL_SG_K + zk;
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_K; i++)
                                    {
                                        for (int j4 = 0; j4 < coopmat_Nd4; j4++)
                                        {
                                            for (int r = 0; r < 4; r++)
                                            {
                                                const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j4 * 4 + r;
                                                const int gki = kt * coopmat_K + i;

                                                if (kt < kk && gni < constantN && gki < constantK)
                                                {
                                                    const int offset = ((kg * UNROLL_WG_N + wn) * (UNROLL_SG_K * UNROLL_SG_N * coopmat_K * coopmat_Nd4p) + ((zk * UNROLL_SG_N + zn) * coopmat_K + i) * coopmat_Nd4p + j4) * 4 + r;
                                                    if (B_data.elemsize == (size_t)1u)
                                                    {
                                                        p[offset] = transB ? B_data.row<const signed char>(gni)[gki] : B_data.row<const signed char>(gki)[gni];
                                                    }
                                                    else
                                                    {
                                                        const float v = transB ? B_data.row(gni)[gki] : B_data.row(gki)[gni];
                                                        const float descale = B_data_int8_descale[0];
                                                        const float scale = descale == 0.f ? 1.f : 1.f / descale;
                                                        p[offset] = float2int8(v * scale);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        else
        {
            const int K4 = (constantK + 3) / 4;
            const int K4p = (int)alignSize((size_t)K4, 2);
            const int N4 = (constantN + 3) / 4;
            const int N4_aligned = (N4 + 7) / 8 * 8;
            B_data_int8_packed.create(K4p, N4_aligned * 4, (size_t)4u, 4);
            if (B_data_int8_packed.empty())
                return -100;
            B_data_int8_packed.fill(0);

            if (B_data.elemsize == (size_t)1u)
            {
                B_data_int8_descale[0] = B_data_int8_scale == 0.f ? 0.f : 1.f / B_data_int8_scale;

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int j = 0; j < constantN; j++)
                {
                    signed char* outptr = B_data_int8_packed.row<signed char>(j);

                    const int K4_full = constantK / 4;
                    for (int k4 = 0; k4 < K4_full; k4++)
                    {
                        const int k = k4 * 4;

                        outptr[0] = transB ? B_data.row<const signed char>(j)[k + 0] : B_data.row<const signed char>(k + 0)[j];
                        outptr[1] = transB ? B_data.row<const signed char>(j)[k + 1] : B_data.row<const signed char>(k + 1)[j];
                        outptr[2] = transB ? B_data.row<const signed char>(j)[k + 2] : B_data.row<const signed char>(k + 2)[j];
                        outptr[3] = transB ? B_data.row<const signed char>(j)[k + 3] : B_data.row<const signed char>(k + 3)[j];
                        outptr += 4;
                    }

                    if (K4_full < K4)
                    {
                        const int k = K4_full * 4;
                        for (int r = 0; k + r < constantK; r++)
                        {
                            outptr[r] = transB ? B_data.row<const signed char>(j)[k + r] : B_data.row<const signed char>(k + r)[j];
                        }
                    }
                }
            }
            else
            {
                float absmax = 0.f;
                for (int j = 0; j < constantN; j++)
                {
                    for (int k = 0; k < constantK; k++)
                    {
                        const float v = transB ? B_data.row(j)[k] : B_data.row(k)[j];
                        absmax = std::max(absmax, v < 0.f ? -v : v);
                    }
                }

                const float B_int8_scale = absmax == 0.f ? 1.f : 127.f / absmax;
                B_data_int8_descale[0] = absmax == 0.f ? 0.f : absmax * (1.f / 127.f);

                #pragma omp parallel for num_threads(opt.num_threads)
                for (int j = 0; j < constantN; j++)
                {
                    signed char* outptr = B_data_int8_packed.row<signed char>(j);

                    const int K4_full = constantK / 4;
                    for (int k4 = 0; k4 < K4_full; k4++)
                    {
                        const int k = k4 * 4;

                        outptr[0] = float2int8((transB ? B_data.row(j)[k + 0] : B_data.row(k + 0)[j]) * B_int8_scale);
                        outptr[1] = float2int8((transB ? B_data.row(j)[k + 1] : B_data.row(k + 1)[j]) * B_int8_scale);
                        outptr[2] = float2int8((transB ? B_data.row(j)[k + 2] : B_data.row(k + 2)[j]) * B_int8_scale);
                        outptr[3] = float2int8((transB ? B_data.row(j)[k + 3] : B_data.row(k + 3)[j]) * B_int8_scale);
                        outptr += 4;
                    }

                    if (K4_full < K4)
                    {
                        const int k = K4_full * 4;
                        for (int r = 0; k + r < constantK; r++)
                        {
                            outptr[r] = float2int8((transB ? B_data.row(j)[k + r] : B_data.row(k + r)[j]) * B_int8_scale);
                        }
                    }
                }
            }
        }
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        C_data_packed = C_data;
    }

    if (!constantA)
    {
        pipeline_gemm_quantize_A_int8 = new Pipeline(vkdev);
        pipeline_gemm_quantize_A_int8->set_optimal_local_size_xyz(Mat(64, 1, 1, (void*)0));
        if (use_cooperative_matrix)
        {
            std::vector<vk_specialization_type> specializations(6);
            specializations[0].i = transA;
            specializations[1].i = coopmat_M;
            specializations[2].i = coopmat_K;
            specializations[3].i = UNROLL_SG_M;
            specializations[4].i = UNROLL_SG_K;
            specializations[5].i = UNROLL_WG_M;
            pipeline_gemm_quantize_A_int8->create(LayerShaderType::gemm_quantize_A_int8, opt_int8, specializations);
        }
        else
        {
            std::vector<vk_specialization_type> specializations(1);
            specializations[0].i = transA;
            pipeline_gemm_quantize_A_int8->create(LayerShaderType::gemm_quantize_A_packed_int8, opt_int8, specializations);
        }
    }

    if (!constantB)
    {
        std::vector<vk_specialization_type> specializations_absmax(1);
        specializations_absmax[0].i = transB;

        pipeline_gemm_quantize_B_absmax_int8 = new Pipeline(vkdev);
        pipeline_gemm_quantize_B_absmax_int8->set_local_size_xyz(128, 1, 1);
        pipeline_gemm_quantize_B_absmax_int8->create(LayerShaderType::gemm_quantize_B_absmax_int8, opt_int8, specializations_absmax);

        pipeline_gemm_quantize_B_descale_int8 = new Pipeline(vkdev);
        pipeline_gemm_quantize_B_descale_int8->set_local_size_xyz(128, 1, 1);
        pipeline_gemm_quantize_B_descale_int8->create(LayerShaderType::gemm_quantize_B_descale_int8, opt_int8, std::vector<vk_specialization_type>());

        pipeline_gemm_quantize_B_int8 = new Pipeline(vkdev);
        pipeline_gemm_quantize_B_int8->set_optimal_local_size_xyz(Mat(64, 1, 1, (void*)0));
        if (use_cooperative_matrix)
        {
            std::vector<vk_specialization_type> specializations(6);
            specializations[0].i = transB;
            specializations[1].i = coopmat_N;
            specializations[2].i = coopmat_K;
            specializations[3].i = UNROLL_SG_N;
            specializations[4].i = UNROLL_SG_K;
            specializations[5].i = UNROLL_WG_N;
            pipeline_gemm_quantize_B_int8->create(LayerShaderType::gemm_quantize_B_int8, opt_int8, specializations);
        }
        else
        {
            std::vector<vk_specialization_type> specializations(1);
            specializations[0].i = transB;
            pipeline_gemm_quantize_B_int8->create(LayerShaderType::gemm_quantize_B_packed_int8, opt_int8, specializations);
        }
    }

    if (use_cooperative_matrix)
    {
        int outh = output_transpose ? constantN : constantM;
        int out_elempack = outh ? (outh % 4 == 0 ? 4 : 1) : 0;
        if (output_elempack)
            out_elempack = output_elempack;

        std::vector<vk_specialization_type> specializations(9 + 9);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = constantC;
        specializations[3].i = constant_broadcast_type_C;
        specializations[4].i = output_transpose;
        specializations[5].u32 = constantM;
        specializations[6].u32 = constantN;
        specializations[7].u32 = constantK;
        specializations[8].u32 = out_elempack;

        specializations[9 + 0].u32 = coopmat_M;
        specializations[9 + 1].u32 = coopmat_N;
        specializations[9 + 2].u32 = coopmat_K;
        specializations[9 + 3].u32 = coopmat_subgroup_size;
        specializations[9 + 4].u32 = UNROLL_SG_M;
        specializations[9 + 5].u32 = UNROLL_SG_N;
        specializations[9 + 6].u32 = UNROLL_SG_K;
        specializations[9 + 7].u32 = UNROLL_WG_M;
        specializations[9 + 8].u32 = UNROLL_WG_N;

        // specialize dynamic output packing to avoid adreno store layout branches
        const bool use_output_pack_variants = vkdev->info.vendor_id() == 0x5143 && output_transpose == 0 && out_elempack == 0;
        if (use_output_pack_variants)
            specializations[8].u32 = 1;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_subgroup_size(coopmat_subgroup_size);
        pipeline_gemm->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
        if (use_qcom_cooperative_matrix)
        {
            specializations.resize(19);
            specializations[18].u32 = constantB;
            pipeline_gemm->create(LayerShaderType::gemm_int8_cm_qcom, opt_int8, specializations);
        }
        else
            pipeline_gemm->create(LayerShaderType::gemm_int8_cm, opt_int8, specializations);

        if (use_output_pack_variants)
        {
            specializations[8].u32 = 4;

            pipeline_gemm_pack4 = new Pipeline(vkdev);
            pipeline_gemm_pack4->set_subgroup_size(coopmat_subgroup_size);
            pipeline_gemm_pack4->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
            if (use_qcom_cooperative_matrix)
                pipeline_gemm_pack4->create(LayerShaderType::gemm_int8_cm_qcom, opt_int8, specializations);
            else
                pipeline_gemm_pack4->create(LayerShaderType::gemm_int8_cm, opt_int8, specializations);
        }
    }
    else
    {
        std::vector<vk_specialization_type> specializations(5);
        specializations[0].f = alpha;
        specializations[1].f = beta;
        specializations[2].i = constantC;
        specializations[3].i = constant_broadcast_type_C;
        specializations[4].i = output_transpose;

        pipeline_gemm = new Pipeline(vkdev);
        pipeline_gemm->set_local_size_xyz(8, 8, 1);
        pipeline_gemm->create(LayerShaderType::gemm_int8, opt_int8, specializations);
    }

    if (opt.lightmode)
    {
        A_data.release();
        B_data.release();
        C_data.release();
    }

    return 0;
}

int Gemm_vulkan::upload_model_int8(VkTransfer& cmd, const Option& opt)
{
    Option opt_fp32 = opt;
    opt_fp32.use_fp16_packed = false;
    opt_fp32.use_fp16_storage = false;
    opt_fp32.use_bf16_packed = false;
    opt_fp32.use_bf16_storage = false;

    if (constantA)
    {
        cmd.record_upload(A_data_int8_packed, A_data_gpu, opt);

        A_data_int8_packed.release();

        cmd.record_upload(A_data_int8_descales, A_data_int8_descales_gpu, opt_fp32);

        A_data_int8_descales.release();
        A_data_int8_scales.release();
    }

    if (constantB)
    {
        cmd.record_upload(B_data_int8_packed, B_data_gpu, opt);

        B_data_int8_packed.release();

        cmd.record_upload(B_data_int8_descale, B_data_int8_descale_gpu, opt_fp32);

        B_data_int8_descale.release();
    }

    if (constantC && constant_broadcast_type_C != -1)
    {
        cmd.record_upload(C_data_packed, C_data_gpu, opt);

        C_data_packed.release();
    }

    return 0;
}

int Gemm_vulkan::forward_int8(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    const VkMat& A0 = constantA ? A_data_gpu : bottom_blobs[0];
    const VkMat& B0 = constantB ? B_data_gpu : constantA ? bottom_blobs[0] : bottom_blobs[1];

    VkMat A = A0;
    VkMat B = B0;

    // dynamic int8 input has no scale
    if (!constantA && A.elembits() == 8)
    {
        NCNN_LOGE("Gemm_vulkan int8 dynamic int8 A is not supported without input scale");
        return -1;
    }

    if (!constantB && B.elembits() == 8)
    {
        NCNN_LOGE("Gemm_vulkan int8 dynamic int8 B is not supported without input scale");
        return -1;
    }

    if (!constantA && A.elempack != 1)
    {
        Option opt_pack1 = opt;
        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;

        VkMat A_unpacked;
        vkdev->convert_packing(A, A_unpacked, 1, cmd, opt_pack1);
        A = A_unpacked;
    }

    if (!constantB && B.elempack != 1)
    {
        Option opt_pack1 = opt;
        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;

        VkMat B_unpacked;
        vkdev->convert_packing(B, B_unpacked, 1, cmd, opt_pack1);
        B = B_unpacked;
    }

    const int M = constantM ? constantM : transA ? A.w : (A.dims == 3 ? A.c : A.h);
    const int K = constantK ? constantK : transA ? (A.dims == 3 ? A.c : A.h) : A.w;
    const int N = constantN ? constantN : transB ? (B.dims == 3 ? B.c : B.h) : B.w;

    VkMat C;
    int broadcast_type_C = -1;
    if (constantC && constant_broadcast_type_C != -1)
    {
        C = C_data_gpu;
        broadcast_type_C = constant_broadcast_type_C;
    }
    else
    {
        VkMat C0;
        if (constantA && constantB)
        {
            C0 = bottom_blobs.size() == 1 ? bottom_blobs[0] : VkMat();
        }
        else if (constantA)
        {
            C0 = bottom_blobs.size() == 2 ? bottom_blobs[1] : VkMat();
        }
        else if (constantB)
        {
            C0 = bottom_blobs.size() == 2 ? bottom_blobs[1] : VkMat();
        }
        else
        {
            C0 = bottom_blobs.size() == 3 ? bottom_blobs[2] : VkMat();
        }

        if (!C0.empty())
        {
            C = C0;
            if (C.elempack != 1)
            {
                Option opt_pack1 = opt;
                opt_pack1.blob_vkallocator = opt.workspace_vkallocator;

                VkMat C_unpacked;
                vkdev->convert_packing(C, C_unpacked, 1, cmd, opt_pack1);
                C = C_unpacked;
            }

            if (C.dims == 1 && C.w == 1)
            {
                broadcast_type_C = 0;
            }
            if (C.dims == 1 && C.w == M)
            {
                broadcast_type_C = 1;
            }
            if (C.dims == 1 && C.w == N)
            {
                broadcast_type_C = 4;
            }
            if (C.dims == 2 && C.w == 1 && C.h == M)
            {
                broadcast_type_C = 2;
            }
            if (C.dims == 2 && C.w == N && C.h == M)
            {
                broadcast_type_C = 3;
            }
            if (C.dims == 2 && C.w == N && C.h == 1)
            {
                broadcast_type_C = 4;
            }
        }
    }

    if (!C.empty() && C.elempack != 1)
    {
        Option opt_pack1 = opt;
        opt_pack1.blob_vkallocator = opt.workspace_vkallocator;

        VkMat C_unpacked;
        vkdev->convert_packing(C, C_unpacked, 1, cmd, opt_pack1);
        C = C_unpacked;
    }

    int out_elempack = 1;
    {
        int outh = output_transpose ? N : M;
        out_elempack = outh % 4 == 0 ? 4 : 1;
        if (output_elempack)
            out_elempack = output_elempack;
    }

    size_t elemsize;
    if (opt.use_fp16_storage || opt.use_fp16_packed || opt.use_bf16_storage || opt.use_bf16_packed)
    {
        elemsize = 2u;
    }
    else
    {
        elemsize = 4u;
    }
    size_t out_elemsize = elemsize * out_elempack;

    VkMat A_int8 = A;
    VkMat A_int8_descales = A_data_int8_descales_gpu;
    if (!constantA)
    {
        if (use_cooperative_matrix)
        {
            const int blocks_m = (M + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
            const int kk = (K + coopmat_K - 1) / coopmat_K;
            const int kkg = (kk + UNROLL_SG_K - 1) / UNROLL_SG_K;
            const int coopmat_Kd4 = coopmat_K / 4;
            const int coopmat_Kd4p = vkdev->info.support_VK_KHR_cooperative_matrix() ? (((coopmat_Kd4 + 3) / 4) | 1) * 4 : coopmat_Kd4;
            const int M_aligned = blocks_m * coopmat_M * UNROLL_SG_M * UNROLL_WG_M;
            const int M4_aligned = (M_aligned + 3) / 4;
            const int A_int8_packed_size = coopmat_M * coopmat_Kd4p * UNROLL_SG_K * UNROLL_SG_M * UNROLL_WG_M * kkg;

            A_int8.create(A_int8_packed_size, blocks_m, (size_t)4u, 4, opt.workspace_vkallocator);
            if (A_int8.empty())
                return -100;

            A_int8_descales.create(M4_aligned, (size_t)16u, 4, opt.workspace_vkallocator);
            if (A_int8_descales.empty())
                return -100;

            std::vector<VkMat> bindings(3);
            bindings[0] = A;
            bindings[1] = A_int8;
            bindings[2] = A_int8_descales;

            std::vector<vk_constant_type> constants(3);
            constants[0].i = M;
            constants[1].i = K;
            constants[2].i = A.dims == 3 ? A.cstep : A.dims == 2 ? A.w : transA ? M : K;

            VkMat dispatcher;
            dispatcher.w = M_aligned;
            dispatcher.h = 1;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_gemm_quantize_A_int8, bindings, constants, dispatcher);
        }
        else
        {
            const int K4 = (K + 3) / 4;
            const int K4p = (int)alignSize((size_t)K4, 2);
            const int M4 = (M + 3) / 4;
            const int M4_aligned = (M4 + 7) / 8 * 8;
            A_int8.create(K4p, M4_aligned * 4, (size_t)4u, 4, opt.workspace_vkallocator);
            if (A_int8.empty())
                return -100;

            A_int8_descales.create(M4_aligned, (size_t)16u, 4, opt.workspace_vkallocator);
            if (A_int8_descales.empty())
                return -100;

            std::vector<VkMat> bindings(3);
            bindings[0] = A;
            bindings[1] = A_int8;
            bindings[2] = A_int8_descales;

            std::vector<vk_constant_type> constants(3);
            constants[0].i = M;
            constants[1].i = K;
            constants[2].i = A.dims == 3 ? A.cstep : A.dims == 2 ? A.w : transA ? M : K;

            VkMat dispatcher;
            dispatcher.w = M4_aligned * 4;
            dispatcher.h = 1;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_gemm_quantize_A_int8, bindings, constants, dispatcher);
        }
    }

    VkMat B_int8 = B;
    VkMat B_int8_descale = B_data_int8_descale_gpu;
    if (!constantB)
    {
        const int size = N * K;
        const int blocks = (size + 1023) / 1024;
        const int K4 = (K + 3) / 4;
        const int K4p = (int)alignSize((size_t)K4, 2);
        const int N4 = (N + 3) / 4;
        const int N4_aligned = (N4 + 7) / 8 * 8;

        if (use_cooperative_matrix)
        {
            const int blocks_n = (N + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);
            const int kk = (K + coopmat_K - 1) / coopmat_K;
            const int kkg = (kk + UNROLL_SG_K - 1) / UNROLL_SG_K;
            const int coopmat_Nd4 = coopmat_N / 4;
            const int coopmat_Nd4p = vkdev->info.support_VK_KHR_cooperative_matrix() ? (((coopmat_Nd4 + 3) / 4) | 1) * 4 : coopmat_Nd4;
            const int B_int8_packed_size = coopmat_K * coopmat_Nd4p * UNROLL_SG_K * UNROLL_SG_N * UNROLL_WG_N * kkg;
            B_int8.create(B_int8_packed_size, blocks_n, (size_t)4u, 4, opt.workspace_vkallocator);
        }
        else
        {
            B_int8.create(K4p, N4_aligned * 4, (size_t)4u, 4, opt.workspace_vkallocator);
        }
        if (B_int8.empty())
            return -100;

        B_int8_descale.create(1, (size_t)4u, 1, opt.workspace_vkallocator);
        if (B_int8_descale.empty())
            return -100;

        VkMat B_absmax;
        B_absmax.create(blocks, (size_t)4u, 1, opt.workspace_vkallocator);
        if (B_absmax.empty())
            return -100;

        {
            std::vector<VkMat> bindings(2);
            bindings[0] = B;
            bindings[1] = B_absmax;

            std::vector<vk_constant_type> constants(3);
            constants[0].i = N;
            constants[1].i = K;
            constants[2].i = B.dims == 3 ? B.cstep : B.dims == 2 ? B.w : transB ? K : N;

            VkMat dispatcher;
            dispatcher.w = blocks * 128;
            dispatcher.h = 1;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_gemm_quantize_B_absmax_int8, bindings, constants, dispatcher);
        }

        {
            std::vector<VkMat> bindings(2);
            bindings[0] = B_absmax;
            bindings[1] = B_int8_descale;

            std::vector<vk_constant_type> constants(1);
            constants[0].i = blocks;

            VkMat dispatcher;
            dispatcher.w = 1;
            dispatcher.h = 1;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_gemm_quantize_B_descale_int8, bindings, constants, dispatcher);
        }

        if (use_cooperative_matrix)
        {
            std::vector<VkMat> bindings(3);
            bindings[0] = B;
            bindings[1] = B_int8;
            bindings[2] = B_int8_descale;

            std::vector<vk_constant_type> constants(3);
            constants[0].i = N;
            constants[1].i = K;
            constants[2].i = B.dims == 3 ? B.cstep : B.dims == 2 ? B.w : transB ? K : N;

            VkMat dispatcher;
            dispatcher.w = B_int8.w * B_int8.h;
            dispatcher.h = 1;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_gemm_quantize_B_int8, bindings, constants, dispatcher);
        }
        else
        {
            std::vector<VkMat> bindings(3);
            bindings[0] = B;
            bindings[1] = B_int8;
            bindings[2] = B_int8_descale;

            std::vector<vk_constant_type> constants(3);
            constants[0].i = N;
            constants[1].i = K;
            constants[2].i = B.dims == 3 ? B.cstep : B.dims == 2 ? B.w : transB ? K : N;

            VkMat dispatcher;
            dispatcher.w = N4_aligned * 4 * K4p;
            dispatcher.h = 1;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_gemm_quantize_B_int8, bindings, constants, dispatcher);
        }
    }

    VkMat& top_blob = top_blobs[0];
    if (output_transpose)
    {
        if (output_N1M)
            top_blob.create(M, 1, N / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
        else
            top_blob.create(M, N / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    else
    {
        if (output_N1M)
            top_blob.create(N, 1, M / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
        else
            top_blob.create(N, M / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    }
    if (top_blob.empty())
        return -100;

    if (use_cooperative_matrix)
    {
        std::vector<VkMat> bindings(7);
        bindings[0] = top_blob;
        bindings[1] = A_int8;
        bindings[2] = B_int8;
        bindings[3] = C;
        bindings[4] = top_blob;
        bindings[5] = A_int8_descales;
        bindings[6] = B_int8_descale;

        std::vector<vk_constant_type> constants(6);
        constants[0].u32 = M;
        constants[1].u32 = N;
        constants[2].u32 = K;
        constants[3].i = broadcast_type_C;
        constants[4].u32 = top_blob.dims == 3 ? top_blob.cstep : top_blob.w;
        constants[5].u32 = out_elempack;

        VkMat dispatcher;
        const int blocks_x = (M + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
        const int blocks_y = (N + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);

        dispatcher.w = (blocks_x * blocks_y) * (coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N);
        dispatcher.h = 1;
        dispatcher.c = 1;

        const Pipeline* pipeline = out_elempack == 4 && pipeline_gemm_pack4 ? pipeline_gemm_pack4 : pipeline_gemm;
        cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    }
    else
    {
        std::vector<VkMat> bindings(7);
        bindings[0] = top_blob;
        bindings[1] = A_int8;
        bindings[2] = B_int8;
        bindings[3] = C;
        bindings[4] = top_blob;
        bindings[5] = A_int8_descales;
        bindings[6] = B_int8_descale;

        std::vector<vk_constant_type> constants(6);
        constants[0].i = M;
        constants[1].i = N;
        constants[2].i = K;
        constants[3].i = broadcast_type_C;
        constants[4].i = top_blob.dims == 3 ? top_blob.cstep : top_blob.w;
        constants[5].i = out_elempack;

        VkMat dispatcher;
        dispatcher.w = (N + 3) / 4;
        dispatcher.h = (M + 3) / 4;
        dispatcher.c = 1;

        cmd.record_pipeline(pipeline_gemm, bindings, constants, dispatcher);
    }

    return 0;
}
#endif // NCNN_INT8

} // namespace ncnn
