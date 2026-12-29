// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_vulkan.h"

#include "layer_shader_type.h"
#include "layer_type.h"

#include <limits.h>
#include <stdint.h>

namespace ncnn {

SDPA_vulkan::SDPA_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;

    qk_softmax = 0;
    pipeline_sdpa_qk_cross = 0;
    pipeline_sdpa_qkv_cross = 0;
    pipeline_kvcache_copy = 0;
    pipeline_kvcache_append = 0;

    for (int i = 0; i < 8; i++)
    {
        pipeline_sdpa_fa[i] = 0;
    }
    use_flash_attention = false;
    FA_coopmat_M = 0;
    FA_coopmat_N = 0;
    FA_coopmat_K = 0;
    FA_coopmat_subgroup_size = 0;
    FA_UNROLL_SG_M = 1;
    FA_UNROLL_WG_M = 1;

    use_cooperative_matrix = false;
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

int SDPA_vulkan::load_param(const ParamDict& pd)
{
    int ret = SDPA::load_param(pd);

    if (int8_scale_term)
    {
        support_vulkan = false;
    }

    return ret;
}

int SDPA_vulkan::create_pipeline(const Option& opt)
{
    const bool use_sdpa_splitkv = resolve_vulkan_variant_mode(opt.use_vulkan_tiled_decode, "NCNN_VULKAN_ENABLE_SDPA_SPLITKV", "NCNN_VULKAN_DISABLE_SDPA_SPLITKV");

    Option opt_cm = opt;
    bool use_qcom_cooperative_matrix = false;

    use_cooperative_matrix = vkdev->info.support_cooperative_matrix() && opt.use_cooperative_matrix && (opt.use_fp16_storage || opt.use_fp16_packed);

    bool use_bf16_cooperative_matrix = false;
    if (vkdev->info.support_bf16_cooperative_matrix() && opt.use_cooperative_matrix && opt.use_bf16_storage)
    {
        use_cooperative_matrix = true;
        use_bf16_cooperative_matrix = true;
    }

    // adreno produces incorrect cooperative matrix attention scores with masks
    if (vkdev->info.vendor_id() == 0x5143 && attn_mask && !vkdev->info.support_cooperative_matrix_conversion())
        use_cooperative_matrix = false;

    if (use_cooperative_matrix)
    {
        VkComponentTypeKHR coopmat_acctype;
        int M = 1024;
        int N = 1024;
        int K = 1024;

        if (use_bf16_cooperative_matrix)
        {
            vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size, coopmat_acctype);
        }
        else
        {
            vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_FLOAT16_KHR, opt.use_fp16_arithmetic ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size, coopmat_acctype);
        }

        opt_cm.use_fp16_arithmetic = coopmat_acctype == VK_COMPONENT_TYPE_FLOAT16_KHR;

        use_qcom_cooperative_matrix = vkdev->info.support_cooperative_matrix_conversion();
        const uint32_t qcom_required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT;
        if ((vkdev->info.support_subgroup_ops() & qcom_required_subgroup_ops) != qcom_required_subgroup_ops)
            use_qcom_cooperative_matrix = false;
        if (opt_cm.use_bf16_storage || opt_cm.use_bf16_packed || !vkdev->info.support_fp16_arithmetic())
            use_qcom_cooperative_matrix = false;

        // qcom conversion assigns a row or column to each subgroup invocation
        if (coopmat_M < 4 || (coopmat_M & (coopmat_M - 1)) || coopmat_M > coopmat_subgroup_size
                || (coopmat_subgroup_size & (coopmat_subgroup_size - 1)) || coopmat_N < 8 || coopmat_N > 64 || (coopmat_N & (coopmat_N - 1))
                || (coopmat_N != coopmat_subgroup_size && coopmat_N * 2 != coopmat_subgroup_size && coopmat_N * 4 != coopmat_subgroup_size)
                || (opt_cm.use_fp16_arithmetic && coopmat_N < 16) || coopmat_K != 16)
            use_qcom_cooperative_matrix = false;

        // the shared-memory cross path is faster on adreno
        if (vkdev->info.vendor_id() == 0x5143)
            use_qcom_cooperative_matrix = false;

        if (coopmat_M == 0 || coopmat_N % 8 || coopmat_K % 8
                || (vkdev->info.vendor_id() == 0x5143 && attn_mask && !use_qcom_cooperative_matrix))
        {
            // sdpa_cross_cm packs N and K in groups of eight
            use_cooperative_matrix = false;
        }
        else
        {
            UNROLL_SG_M = std::min((M + coopmat_M - 1) / coopmat_M, 2);
            UNROLL_SG_N = std::min((N + coopmat_N - 1) / coopmat_N, 2);
            UNROLL_SG_K = std::min((K + coopmat_K - 1) / coopmat_K, 2);

            if (vkdev->info.vendor_id() == 0x5143)
            {
                // adreno driver fails with multiple M or N tiles per subgroup
                UNROLL_SG_M = 1;
                UNROLL_SG_N = 1;
            }

            UNROLL_WG_M = std::min((M + coopmat_M * UNROLL_SG_M - 1) / (coopmat_M * UNROLL_SG_M), 2);
            UNROLL_WG_N = std::min((N + coopmat_N * UNROLL_SG_N - 1) / (coopmat_N * UNROLL_SG_N), 2);

            // qk and qkv share the configuration, account for both B layouts
            const size_t shared_a = 16 * coopmat_M * (coopmat_K / 8);
            const size_t shared_b = 16 * std::max(coopmat_K * (coopmat_N / 8), coopmat_N * (coopmat_K / 8));
            const size_t shared_o = 16 * coopmat_M * (coopmat_N / 8);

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

    use_flash_attention = (opt.use_fp16_storage || opt.use_fp16_packed || opt.use_bf16_storage || opt.use_bf16_packed);
    if (use_flash_attention && use_cooperative_matrix)
    {
        const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
        const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        use_flash_attention = ((support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops);
    }

    // keep adreno cooperative flash attention disabled until validated
    if (vkdev->info.vendor_id() == 0x5143 && use_cooperative_matrix)
        use_flash_attention = false;

    if (use_flash_attention)
    {
        if (use_cooperative_matrix)
        {
            int M = 1024;
            int N = 1024;
            int K = 1024;

            if (use_bf16_cooperative_matrix)
            {
                vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_BFLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, FA_coopmat_M, FA_coopmat_N, FA_coopmat_K, FA_coopmat_subgroup_size);
            }
            else
            {
                vkdev->info.get_optimal_cooperative_matrix_mnk(M, N, K, VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, FA_coopmat_M, FA_coopmat_N, FA_coopmat_K, FA_coopmat_subgroup_size);
            }

            bool use_qcom_flash_attention = vkdev->info.support_cooperative_matrix_conversion();
            const uint32_t qcom_required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT;
            if ((vkdev->info.support_subgroup_ops() & qcom_required_subgroup_ops) != qcom_required_subgroup_ops)
                use_qcom_flash_attention = false;
            if (opt.use_bf16_storage || opt.use_bf16_packed || !vkdev->info.support_fp16_arithmetic())
                use_qcom_flash_attention = false;

            // qcom conversion assigns a row or column to each subgroup invocation
            if (FA_coopmat_M < 4 || (FA_coopmat_M & (FA_coopmat_M - 1)) || FA_coopmat_M > FA_coopmat_subgroup_size
                    || (FA_coopmat_subgroup_size & (FA_coopmat_subgroup_size - 1)) || FA_coopmat_N < 8 || FA_coopmat_N > 64 || (FA_coopmat_N & (FA_coopmat_N - 1))
                    || (FA_coopmat_N != FA_coopmat_subgroup_size && FA_coopmat_N * 2 != FA_coopmat_subgroup_size && FA_coopmat_N * 4 != FA_coopmat_subgroup_size)
                    || FA_coopmat_K != 16)
                use_qcom_flash_attention = false;

            if (FA_coopmat_M == 0 || FA_coopmat_N % 8 || FA_coopmat_K % 8 || FA_coopmat_N != FA_coopmat_K || FA_coopmat_subgroup_size < FA_coopmat_N
                    || (vkdev->info.vendor_id() == 0x5143 && !use_qcom_flash_attention))
            {
                // sdpa_fa_cm requires eight-element N/K tiles with N == K
                use_flash_attention = false;
            }
            else
            {
                // fa
                FA_UNROLL_SG_M = 2;

                FA_UNROLL_WG_M = 2;

                int UNROLL_P_N = std::min(4, FA_coopmat_subgroup_size / FA_coopmat_N);
                for (;;)
                {
                    // K and V share storage in sdpa_fa_cm
                    const size_t rows = FA_UNROLL_SG_M * FA_UNROLL_WG_M * FA_coopmat_M;
                    const size_t shared_bytes = 16 * (rows + UNROLL_P_N * FA_coopmat_N) * (FA_coopmat_K / 8)
                                                + 4 * rows * ((UNROLL_P_N + 1) * FA_coopmat_N + 3);
                    const uint32_t invocations = FA_coopmat_subgroup_size * FA_UNROLL_WG_M;
                    if (shared_bytes <= vkdev->info.max_shared_memory_size() && invocations <= vkdev->info.max_workgroup_invocations()
                            && invocations <= vkdev->info.max_workgroup_size_x() && (uint32_t)FA_UNROLL_WG_M <= vkdev->info.max_compute_workgroup_subgroups())
                        break;

                    if (UNROLL_P_N > 1)
                        UNROLL_P_N /= 2;
                    else if (FA_UNROLL_WG_M > 1)
                        FA_UNROLL_WG_M = 1;
                    else if (FA_UNROLL_SG_M > 1)
                        FA_UNROLL_SG_M = 1;
                    else
                    {
                        use_flash_attention = false;
                        break;
                    }
                }

                std::vector<vk_specialization_type> specializations(1 + 8);
                specializations[0].i = attn_mask;

                specializations[1 + 0].u32 = FA_coopmat_M;
                specializations[1 + 1].u32 = FA_coopmat_N;
                specializations[1 + 2].u32 = FA_coopmat_K;
                specializations[1 + 3].u32 = FA_coopmat_subgroup_size;
                specializations[1 + 4].u32 = FA_UNROLL_SG_M;
                specializations[1 + 5].u32 = FA_UNROLL_WG_M;

                for (int i = 0; i < 8 && use_flash_attention; i++)
                {
                    int MAX_OUT_CHUNKS = i + 1;

                    specializations[1 + 6].u32 = MAX_OUT_CHUNKS;
                    specializations[1 + 7].u32 = UNROLL_P_N;

                    pipeline_sdpa_fa[i] = new Pipeline(vkdev);
                    pipeline_sdpa_fa[i]->set_subgroup_size(FA_coopmat_subgroup_size);
                    pipeline_sdpa_fa[i]->set_local_size_xyz(FA_coopmat_subgroup_size * FA_UNROLL_WG_M, 1, 1);
                    if (use_qcom_flash_attention)
                        pipeline_sdpa_fa[i]->create(LayerShaderType::sdpa_fa_cm_qcom, opt, specializations);
                    else
                        pipeline_sdpa_fa[i]->create(LayerShaderType::sdpa_fa_cm, opt, specializations);
                }
            }
        }
        else
        {
            FA_coopmat_M = 4;
            FA_coopmat_N = 32;
            FA_coopmat_K = 32;
            FA_UNROLL_WG_M = 4;
            const int subgroup_size = vkdev->info.subgroup_size();

            // assert FA_coopmat_N == FA_coopmat_K
            // assert local_size % FA_coopmat_M == 0

            // fa
            std::vector<vk_specialization_type> specializations(1 + 6);
            specializations[0].i = attn_mask;

            specializations[1 + 0].u32 = FA_coopmat_M;
            specializations[1 + 1].u32 = FA_coopmat_N;
            specializations[1 + 2].u32 = FA_coopmat_K;
            specializations[1 + 3].u32 = subgroup_size;
            specializations[1 + 4].u32 = FA_UNROLL_WG_M;

            for (int i = 0; i < 8; i++)
            {
                int MAX_OUT_CHUNKS = i + 1;

                specializations[1 + 5].u32 = MAX_OUT_CHUNKS;

                pipeline_sdpa_fa[i] = new Pipeline(vkdev);
                pipeline_sdpa_fa[i]->set_subgroup_size(subgroup_size);
                pipeline_sdpa_fa[i]->set_local_size_xyz(subgroup_size * FA_UNROLL_WG_M, 1, 1);
                pipeline_sdpa_fa[i]->create(LayerShaderType::sdpa_fa, opt, specializations);
            }
        }
    }

    if (use_cooperative_matrix)
    {
        // qk cross
        {
            std::vector<vk_specialization_type> specializations(13 + 9);
            specializations[0].i = attn_mask;
            specializations[1].f = 0.f; // scale
            specializations[2].i = 0;   // M
            specializations[3].i = 0;   // N
            specializations[4].i = 0;   // K
            specializations[5].i = 0;   // B
            specializations[6].i = 1;   // transB
            specializations[7].i = 0;   // attn_mask.dims
            specializations[8].i = 0;   // num_heads_per_group
            specializations[9].i = 0;   // A_cstep
            specializations[10].i = 0;  // B_cstep
            specializations[11].i = 0;  // out_cstep
            specializations[12].i = 0;  // mask_cstep

            specializations[13 + 0].u32 = coopmat_M;
            specializations[13 + 1].u32 = coopmat_N;
            specializations[13 + 2].u32 = coopmat_K;
            specializations[13 + 3].u32 = coopmat_subgroup_size;
            specializations[13 + 4].u32 = UNROLL_SG_M;
            specializations[13 + 5].u32 = UNROLL_SG_N;
            specializations[13 + 6].u32 = UNROLL_SG_K;
            specializations[13 + 7].u32 = UNROLL_WG_M;
            specializations[13 + 8].u32 = UNROLL_WG_N;

            pipeline_sdpa_qk_cross = new Pipeline(vkdev);
            pipeline_sdpa_qk_cross->set_subgroup_size(coopmat_subgroup_size);
            pipeline_sdpa_qk_cross->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
            if (use_qcom_cooperative_matrix)
            {
                specializations.resize(23);
                specializations[22].u32 = opt_cm.use_fp16_arithmetic ? coopmat_N / 2 : coopmat_N;
                pipeline_sdpa_qk_cross->create(LayerShaderType::sdpa_cross_cm_qcom, opt_cm, specializations);
            }
            else
                pipeline_sdpa_qk_cross->create(LayerShaderType::sdpa_cross_cm, opt_cm, specializations);
        }

        // qkv cross
        {
            std::vector<vk_specialization_type> specializations(13 + 9);
            specializations[0].i = 0;   // attn_mask;
            specializations[1].f = 1.f; // scale
            specializations[2].i = 0;   // M
            specializations[3].i = 0;   // N
            specializations[4].i = 0;   // K
            specializations[5].i = 0;   // B
            specializations[6].i = 0;   // transB
            specializations[7].i = 0;   // attn_mask.dims
            specializations[8].i = 0;   // num_heads_per_group
            specializations[9].i = 0;   // A_cstep
            specializations[10].i = 0;  // B_cstep
            specializations[11].i = 0;  // out_cstep
            specializations[12].i = 0;  // mask_cstep

            specializations[13 + 0].u32 = coopmat_M;
            specializations[13 + 1].u32 = coopmat_N;
            specializations[13 + 2].u32 = coopmat_K;
            specializations[13 + 3].u32 = coopmat_subgroup_size;
            specializations[13 + 4].u32 = UNROLL_SG_M;
            specializations[13 + 5].u32 = UNROLL_SG_N;
            specializations[13 + 6].u32 = UNROLL_SG_K;
            specializations[13 + 7].u32 = UNROLL_WG_M;
            specializations[13 + 8].u32 = UNROLL_WG_N;

            pipeline_sdpa_qkv_cross = new Pipeline(vkdev);
            pipeline_sdpa_qkv_cross->set_subgroup_size(coopmat_subgroup_size);
            pipeline_sdpa_qkv_cross->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
            if (use_qcom_cooperative_matrix)
            {
                specializations.resize(23);
                specializations[22].u32 = opt_cm.use_fp16_arithmetic ? coopmat_N / 2 : coopmat_N;
                pipeline_sdpa_qkv_cross->create(LayerShaderType::sdpa_cross_cm_qcom, opt_cm, specializations);
            }
            else
                pipeline_sdpa_qkv_cross->create(LayerShaderType::sdpa_cross_cm, opt_cm, specializations);
        }
    }
    else
    {
        // qk cross
        {
            std::vector<vk_specialization_type> specializations(13);
            specializations[0].i = attn_mask;
            specializations[1].f = 0.f; // scale
            specializations[2].i = 0;   // M
            specializations[3].i = 0;   // N
            specializations[4].i = 0;   // K
            specializations[5].i = 0;   // B
            specializations[6].i = 1;   // transB
            specializations[7].i = 0;   // attn_mask.dims
            specializations[8].i = 0;   // num_heads_per_group
            specializations[9].i = 0;   // A_cstep
            specializations[10].i = 0;  // B_cstep
            specializations[11].i = 0;  // out_cstep
            specializations[12].i = 0;  // mask_cstep

            pipeline_sdpa_qk_cross = new Pipeline(vkdev);
            pipeline_sdpa_qk_cross->set_local_size_xyz(8, 8, 1);
            pipeline_sdpa_qk_cross->create(LayerShaderType::sdpa_cross, opt, specializations);
        }

        // qkv cross
        {
            std::vector<vk_specialization_type> specializations(13);
            specializations[0].i = 0;   // attn_mask;
            specializations[1].f = 1.f; // scale
            specializations[2].i = 0;   // M
            specializations[3].i = 0;   // N
            specializations[4].i = 0;   // K
            specializations[5].i = 0;   // B
            specializations[6].i = 0;   // transB
            specializations[7].i = 0;   // attn_mask.dims
            specializations[8].i = 0;   // num_heads_per_group
            specializations[9].i = 0;   // A_cstep
            specializations[10].i = 0;  // B_cstep
            specializations[11].i = 0;  // out_cstep
            specializations[12].i = 0;  // mask_cstep

            pipeline_sdpa_qkv_cross = new Pipeline(vkdev);
            pipeline_sdpa_qkv_cross->set_local_size_xyz(8, 8, 1);
            pipeline_sdpa_qkv_cross->create(LayerShaderType::sdpa_cross, opt, specializations);
        }
    }

    {
        qk_softmax = ncnn::create_layer_vulkan(ncnn::LayerType::Softmax);
        qk_softmax->vkdev = vkdev;
        ncnn::ParamDict pd;
        pd.set(0, -1);
        pd.set(1, 1);
        qk_softmax->load_param(pd);
        qk_softmax->load_model(ModelBinFromMatArray(0));
        qk_softmax->create_pipeline(opt);
    }

    if (kv_cache)
    {
        std::vector<vk_specialization_type> specializations;
        pipeline_kvcache_copy = new Pipeline(vkdev);
        pipeline_kvcache_copy->set_local_size_xyz(64, 1, 1);
        pipeline_kvcache_copy->create(LayerShaderType::sdpa_kvcache_copy, opt, specializations);

        pipeline_kvcache_append = new Pipeline(vkdev);
        pipeline_kvcache_append->set_local_size_xyz(8, 8, 1);
        pipeline_kvcache_append->create(LayerShaderType::sdpa_kvcache_append, opt, specializations);

        if (use_sdpa_splitkv)
        {
            pipeline_kvcache_append_kv.reset(new Pipeline(vkdev));
            pipeline_kvcache_append_kv->set_local_size_xyz(64, 1, 1);
            if (pipeline_kvcache_append_kv->create(LayerShaderType::sdpa_kvcache_append_kv, opt, specializations) != 0)
                pipeline_kvcache_append_kv.reset();
        }
        else
        {
            pipeline_kvcache_append_kv.reset();
        }
    }

    // split-KV flash decoding for single-token decode (stage 0: partial, stage 1: merge)
    pipeline_sdpa_decode[0].reset();
    pipeline_sdpa_decode[1].reset();
    if (use_sdpa_splitkv && opt.use_subgroup_ops)
    {
        const int subgroup_size = vkdev->info.subgroup_size();
        const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
        const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if (subgroup_size >= 4 && subgroup_size <= 128
                && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops)
        {
            Option opt_sg = opt;
            opt_sg.use_subgroup_ops = true;

            for (int stage = 0; stage < 2; stage++)
            {
                std::unique_ptr<Pipeline> pipeline(new Pipeline(vkdev));
                pipeline->set_subgroup_size(subgroup_size);
                pipeline->set_local_size_xyz(subgroup_size, 1, 1);

                std::vector<vk_specialization_type> specializations(3);
                specializations[0].i = attn_mask;
                specializations[1].i = stage;
                specializations[2].i = (int)pipeline->local_size_x();

                int ret = pipeline->create(LayerShaderType::sdpa_decode, opt_sg, specializations);
                if (ret != 0)
                {
                    pipeline_sdpa_decode[0].reset();
                    pipeline_sdpa_decode[1].reset();
                    break;
                }

                pipeline_sdpa_decode[stage] = std::move(pipeline);
            }
        }
    }

    return 0;
}

int SDPA_vulkan::destroy_pipeline(const Option& opt)
{
    delete pipeline_sdpa_qk_cross;
    pipeline_sdpa_qk_cross = 0;

    delete pipeline_sdpa_qkv_cross;
    pipeline_sdpa_qkv_cross = 0;

    delete pipeline_kvcache_copy;
    pipeline_kvcache_copy = 0;

    delete pipeline_kvcache_append;
    pipeline_kvcache_append = 0;

    pipeline_kvcache_append_kv.reset();

    pipeline_sdpa_decode[0].reset();
    pipeline_sdpa_decode[1].reset();

    for (int i = 0; i < 8; i++)
    {
        delete pipeline_sdpa_fa[i];
        pipeline_sdpa_fa[i] = 0;
    }

    if (qk_softmax)
    {
        qk_softmax->destroy_pipeline(opt);
        delete qk_softmax;
        qk_softmax = 0;
    }

    use_flash_attention = false;
    FA_coopmat_M = 0;
    FA_coopmat_N = 0;
    FA_coopmat_K = 0;
    FA_coopmat_subgroup_size = 0;
    FA_UNROLL_SG_M = 1;
    FA_UNROLL_WG_M = 1;

    use_cooperative_matrix = false;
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

int SDPA_vulkan::create_or_grow_kvcache(const VkMat& cache, VkMat& new_cache, int new_seqlen, int num_kv_head, int head_dim, size_t elemsize, int elempack, VkCompute& cmd, const Option& opt) const
{
    const size_t kv_elemsize = elemsize > 0 ? elemsize : cache.elemsize;
    const bool compatible = !cache.empty() && cache.w == head_dim && cache.c == num_kv_head && (elemsize == 0 || cache.elemsize == elemsize) && cache.elempack == elempack;
    if (compatible && new_seqlen <= cache.h)
    {
        new_cache = cache;
        new_cache.h = new_seqlen;
        return 0;
    }

    VkAllocator* allocator = opt.kvcache_vkallocator ? opt.kvcache_vkallocator : opt.blob_vkallocator;
    const bool reuse_allocator = compatible && cache.allocator == allocator;
    if (opt.kvcache_vkallocator && reuse_allocator)
    {
        const int capacity = (int)(cache.cstep / cache.w);
        if (new_seqlen <= capacity)
        {
            new_cache = cache;
            new_cache.h = new_seqlen;
            return 0;
        }
    }

    int capacity = new_seqlen > 0 ? new_seqlen : 1;
    if (opt.kvcache_vkallocator)
    {
        const int current_capacity = reuse_allocator ? (int)(cache.cstep / cache.w) : 0;
        capacity = kvcache_capacity(current_capacity, new_seqlen, opt.kvcache_max_seqlen_hint);
    }

    VkMat m;
    m.create(head_dim, capacity, num_kv_head, kv_elemsize, elempack, allocator);
    if (m.empty())
        return -100;

    if (compatible && !cache.empty())
    {
        std::vector<VkMat> bindings(2);
        bindings[0] = cache;
        bindings[1] = m;

        std::vector<vk_constant_type> constants(4);
        constants[0].i = cache.w;
        constants[1].i = cache.h;
        constants[2].i = (int)cache.cstep;
        constants[3].i = (int)m.cstep;

        VkMat dispatcher;
        const int full_words = (cache.w * cache.h) / 4;
        dispatcher.w = full_words + 1;
        dispatcher.h = 1;
        dispatcher.c = cache.c;

        cmd.record_pipeline(pipeline_kvcache_copy, bindings, constants, dispatcher);
    }

    m.h = new_seqlen;
    new_cache = m;

    return 0;
}

int SDPA_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
#if NCNN_BATCH
    if (kv_cache && bottom_blobs[0].n > 1)
        return -1;
#endif // NCNN_BATCH

    const VkMat& query = bottom_blobs[0];
    const VkMat& cur_key = bottom_blobs[1];
    const VkMat& cur_value = bottom_blobs[2];
    const VkMat& attn_mask_blob = attn_mask ? bottom_blobs[3] : VkMat();
    const int attn_mask_dims = attn_mask_blob.dims == 3 && attn_mask_blob.c == 1 ? 2 : attn_mask_blob.dims;
    const VkMat& past_key = kv_cache ? bottom_blobs[attn_mask ? 4 : 3] : VkMat();
    const VkMat& past_value = kv_cache ? bottom_blobs[attn_mask ? 5 : 4] : VkMat();

    const int embed_dim = query.w;
    const int src_seqlen = query.h;
    const int num_heads = query.c;
    const int cur_seqlen = cur_key.h;
    const int num_group = cur_key.c;
    const int out_embed_dim = cur_value.w;
    const int past_seqlen = kv_cache ? past_key.h : 0;
    const int dst_seqlen = past_seqlen + cur_seqlen;

    const float _scale = scale == 0.f ? 1.f / sqrt(embed_dim) : scale;

    const size_t elemsize = query.elemsize;

    VkMat key = cur_key;
    VkMat value = cur_value;
    if (kv_cache)
    {
        VkMat& cached_key = top_blobs[1];
        VkMat& cached_value = top_blobs[2];

        int retk = create_or_grow_kvcache(past_key, cached_key, dst_seqlen, num_group, embed_dim, cur_key.elemsize, cur_key.elempack, cmd, opt);
        if (retk != 0)
            return retk;

        int retv = create_or_grow_kvcache(past_value, cached_value, dst_seqlen, num_group, out_embed_dim, cur_value.elemsize, cur_value.elempack, cmd, opt);
        if (retv != 0)
            return retv;

        if (embed_dim % 4 == 0 && out_embed_dim % 4 == 0
                && cur_key.elempack == 1 && cur_value.elempack == 1
                && cur_key.h == cur_value.h && cur_value.c == num_group
                && cached_key.w == embed_dim && cached_value.w == out_embed_dim
                && pipeline_kvcache_append_kv)
        {
            std::vector<VkMat> kv_bindings(4);
            kv_bindings[0] = cur_key;
            kv_bindings[1] = cached_key;
            kv_bindings[2] = cur_value;
            kv_bindings[3] = cached_value;

            std::vector<vk_constant_type> kv_constants(8);
            kv_constants[0].i = embed_dim;
            kv_constants[1].i = out_embed_dim;
            kv_constants[2].i = cur_key.h;
            kv_constants[3].i = (int)cur_key.cstep;
            kv_constants[4].i = (int)cur_value.cstep;
            kv_constants[5].i = (int)cached_key.cstep;
            kv_constants[6].i = (int)cached_value.cstep;
            kv_constants[7].i = past_seqlen;

            VkMat kv_dispatcher;
            kv_dispatcher.w = std::max(embed_dim, out_embed_dim) / 4;
            kv_dispatcher.h = cur_key.h;
            kv_dispatcher.c = num_group;

            cmd.record_pipeline(pipeline_kvcache_append_kv.get(), kv_bindings, kv_constants, kv_dispatcher);
        }
        else
        {
            std::vector<VkMat> key_bindings(2);
            key_bindings[0] = cur_key;
            key_bindings[1] = cached_key;
            std::vector<vk_constant_type> key_constants(6);
            key_constants[0].i = embed_dim;
            key_constants[1].i = cur_key.h;
            key_constants[2].i = cur_key.cstep;
            key_constants[3].i = cached_key.w;
            key_constants[4].i = cached_key.cstep;
            key_constants[5].i = past_seqlen;
            cmd.record_pipeline(pipeline_kvcache_append, key_bindings, key_constants, cur_key);

            std::vector<VkMat> value_bindings(2);
            value_bindings[0] = cur_value;
            value_bindings[1] = cached_value;
            std::vector<vk_constant_type> value_constants(6);
            value_constants[0].i = out_embed_dim;
            value_constants[1].i = cur_value.h;
            value_constants[2].i = cur_value.cstep;
            value_constants[3].i = cached_value.w;
            value_constants[4].i = cached_value.cstep;
            value_constants[5].i = past_seqlen;
            cmd.record_pipeline(pipeline_kvcache_append, value_bindings, value_constants, cur_value);
        }

        key = cached_key;
        value = cached_value;
    }
    const int num_heads_per_group = num_heads / num_group;

    // split-KV flash decoding for single-token decode
    const bool prefer_shader_local_memory = vkdev->info.prefer_shader_local_memory();
    const int subgroup_size = vkdev->info.subgroup_size();
    // on wave64 devices without a shader-local-memory preference, the vec4 per-lane
    // decode layout covers only 4 * subgroup_size elements per wave; require head_dim
    // to fill the subgroup so lanes are not left idle
    const bool decode_head_dim_ok = prefer_shader_local_memory || subgroup_size <= 32 || embed_dim >= 4 * subgroup_size;
    const int min_kv_for_splitk = prefer_shader_local_memory ? 512 : (num_heads >= 16 ? 512 : 4096);

    if (pipeline_sdpa_decode[0] && pipeline_sdpa_decode[1]
            && opt.use_subgroup_ops
            && src_seqlen == 1
            && dst_seqlen >= min_kv_for_splitk
            && decode_head_dim_ok
            && query.elempack == 1 && key.elempack == 1 && value.elempack == 1)
    {
        const int ls = (int)pipeline_sdpa_decode[0]->local_size_x();
        const int q_chunks = (embed_dim + ls * 4 - 1) / (ls * 4);
        const int o_chunks = (out_embed_dim + ls * 4 - 1) / (ls * 4);
        if (q_chunks >= 1 && q_chunks <= 8 && o_chunks >= 1 && o_chunks <= 8
                && num_heads > 0 && num_heads <= INT_MAX / 64)
        {
            const int split_budget = prefer_shader_local_memory ? 512 : 128;
            int target_splits = std::max(1, split_budget / std::max(1, num_heads));
            int max_splits_by_len = dst_seqlen / 64;
            int split_count = std::min(target_splits, max_splits_by_len);
            split_count = std::max(1, std::min(64, split_count));
            const int split_len = (dst_seqlen + split_count - 1) / split_count;

            const int64_t ml_total = (int64_t)num_heads * split_count * 2;
            const int64_t o_total = (int64_t)num_heads * split_count * out_embed_dim;
            if (ml_total <= INT_MAX && o_total <= INT_MAX)
            {
                VkMat partial_ml;
                VkMat partial_o;
                partial_ml.create((int)ml_total, 4u, 1, opt.workspace_vkallocator);
                partial_o.create((int)o_total, 4u, 1, opt.workspace_vkallocator);
                if (partial_ml.empty() || partial_o.empty())
                    return -100;

                VkMat& top_blob = top_blobs[0];
                top_blob.create(out_embed_dim, src_seqlen, num_heads, elemsize, opt.blob_vkallocator);
                if (top_blob.empty())
                    return -100;

                std::vector<VkMat> bindings(7);
                bindings[0] = query;
                bindings[1] = key;
                bindings[2] = value;
                bindings[3] = top_blob;
                bindings[4] = partial_ml;
                bindings[5] = partial_o;
                bindings[6] = attn_mask_blob;

                std::vector<vk_constant_type> constants(14);
                constants[0].f = _scale;
                constants[1].i = dst_seqlen;
                constants[2].i = embed_dim;
                constants[3].i = out_embed_dim;
                constants[4].i = num_heads;
                constants[5].i = attn_mask_dims;
                constants[6].i = num_heads_per_group;
                constants[7].i = (int)query.cstep;
                constants[8].i = (int)key.cstep;
                constants[9].i = (int)value.cstep;
                constants[10].i = (int)top_blob.cstep;
                constants[11].i = (int)attn_mask_blob.cstep;
                constants[12].i = split_len;
                constants[13].i = split_count;

                VkMat dispatcher;
                dispatcher.w = split_count * ls;
                dispatcher.h = 1;
                dispatcher.c = num_heads;
                cmd.record_pipeline(pipeline_sdpa_decode[0].get(), bindings, constants, dispatcher);

                dispatcher.w = ls;
                dispatcher.h = 1;
                dispatcher.c = num_heads;
                cmd.record_pipeline(pipeline_sdpa_decode[1].get(), bindings, constants, dispatcher);
                return 0;
            }
        }
    }

    if (use_flash_attention && embed_dim % 8 == 0 && out_embed_dim % 8 == 0 && out_embed_dim <= FA_coopmat_N * 8)
    {
        VkMat& top_blob = top_blobs[0];
        top_blob.create(out_embed_dim, src_seqlen, num_heads, elemsize, opt.blob_vkallocator);
        if (top_blob.empty())
            return -100;

        if (use_cooperative_matrix)
        {
            std::vector<VkMat> bindings(5);
            bindings[0] = query;
            bindings[1] = key;
            bindings[2] = value;
            bindings[3] = top_blob;
            bindings[4] = attn_mask_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].f = _scale;
            constants[1].i = src_seqlen;
            constants[2].i = dst_seqlen;
            constants[3].i = embed_dim;
            constants[4].i = out_embed_dim;
            constants[5].i = num_heads;
            constants[6].i = attn_mask_dims;
            constants[7].i = num_heads_per_group;
            constants[8].i = query.cstep;
            constants[9].i = key.cstep;
            constants[10].i = value.cstep;
            constants[11].i = top_blob.cstep;
            constants[12].i = attn_mask_blob.cstep;

            const int blocks_x = 1;
            const int blocks_y = (src_seqlen + FA_coopmat_M * FA_UNROLL_SG_M * FA_UNROLL_WG_M - 1) / (FA_coopmat_M * FA_UNROLL_SG_M * FA_UNROLL_WG_M);

            VkMat dispatcher;
            dispatcher.w = (blocks_x * blocks_y) * (FA_coopmat_subgroup_size * FA_UNROLL_WG_M);
            dispatcher.h = 1;
            dispatcher.c = num_heads;

            const int MAX_OUT_CHUNKS = (out_embed_dim + FA_coopmat_N - 1) / FA_coopmat_N;

            const Pipeline* pipeline = pipeline_sdpa_fa[MAX_OUT_CHUNKS - 1];

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        }
        else
        {
            std::vector<VkMat> bindings(5);
            bindings[0] = query;
            bindings[1] = key;
            bindings[2] = value;
            bindings[3] = top_blob;
            bindings[4] = attn_mask_blob;

            std::vector<vk_constant_type> constants(13);
            constants[0].f = _scale;
            constants[1].i = src_seqlen;
            constants[2].i = dst_seqlen;
            constants[3].i = embed_dim;
            constants[4].i = out_embed_dim;
            constants[5].i = num_heads;
            constants[6].i = attn_mask_dims;
            constants[7].i = num_heads_per_group;
            constants[8].i = query.cstep;
            constants[9].i = key.cstep;
            constants[10].i = value.cstep;
            constants[11].i = top_blob.cstep;
            constants[12].i = attn_mask_blob.cstep;

            const int subgroup_size = vkdev->info.subgroup_size();

            const int blocks_x = 1;
            const int blocks_y = (src_seqlen + FA_coopmat_M - 1) / FA_coopmat_M;

            VkMat dispatcher;
            dispatcher.w = (blocks_x * blocks_y) * (subgroup_size * FA_UNROLL_WG_M);
            dispatcher.h = 1;
            dispatcher.c = num_heads;

            const int MAX_OUT_CHUNKS = (out_embed_dim + FA_coopmat_N - 1) / FA_coopmat_N;

            const Pipeline* pipeline = pipeline_sdpa_fa[MAX_OUT_CHUNKS - 1];

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
        }

        return 0;
    }

    VkMat qk_cross(dst_seqlen, src_seqlen, num_heads, elemsize, opt.workspace_vkallocator);
    if (qk_cross.empty())
        return -100;

    // qk_cross;
    {
        int M = src_seqlen;
        int N = dst_seqlen;
        int K = embed_dim;
        int B = num_heads;

        std::vector<VkMat> bindings(4);
        bindings[0] = query;
        bindings[1] = key;
        bindings[2] = qk_cross;
        bindings[3] = attn_mask_blob;

        std::vector<vk_constant_type> constants(11);
        constants[0].f = _scale;
        constants[1].i = M;
        constants[2].i = N;
        constants[3].i = K;
        constants[4].i = B;
        constants[5].i = attn_mask_dims;
        constants[6].i = num_heads_per_group;
        constants[7].i = query.cstep;
        constants[8].i = key.cstep;
        constants[9].i = qk_cross.cstep;
        constants[10].i = attn_mask_blob.cstep;

        if (use_cooperative_matrix)
        {
            const int blocks_x = (M + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
            const int blocks_y = (N + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);

            VkMat dispatcher;
            dispatcher.w = (blocks_x * blocks_y) * (coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N);
            dispatcher.h = 1;
            dispatcher.c = B;

            cmd.record_pipeline(pipeline_sdpa_qk_cross, bindings, constants, dispatcher);
        }
        else
        {
            VkMat dispatcher;
            dispatcher.w = (N + 3) / 4;
            dispatcher.h = (M + 3) / 4;
            dispatcher.c = B;

            cmd.record_pipeline(pipeline_sdpa_qk_cross, bindings, constants, dispatcher);
        }
    }

    qk_softmax->forward_inplace(qk_cross, cmd, opt);

    VkMat& top_blob = top_blobs[0];
    top_blob.create(out_embed_dim, src_seqlen, num_heads, elemsize, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    // qkv_cross;
    {
        int M = src_seqlen;
        int N = out_embed_dim;
        int K = dst_seqlen;
        int B = num_heads;

        std::vector<VkMat> bindings(4);
        bindings[0] = qk_cross;
        bindings[1] = value;
        bindings[2] = top_blob;
        bindings[3] = VkMat();

        std::vector<vk_constant_type> constants(11);
        constants[0].f = 1.f; // scale
        constants[1].i = M;
        constants[2].i = N;
        constants[3].i = K;
        constants[4].i = B;
        constants[5].i = 0; // attn_mask_dims
        constants[6].i = num_heads_per_group;
        constants[7].i = qk_cross.cstep;
        constants[8].i = value.cstep;
        constants[9].i = top_blob.cstep;
        constants[10].i = 0; // mask_cstep

        if (use_cooperative_matrix)
        {
            const int blocks_x = (M + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
            const int blocks_y = (N + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);

            VkMat dispatcher;
            dispatcher.w = (blocks_x * blocks_y) * (coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N);
            dispatcher.h = 1;
            dispatcher.c = B;

            cmd.record_pipeline(pipeline_sdpa_qkv_cross, bindings, constants, dispatcher);
        }
        else
        {
            VkMat dispatcher;
            dispatcher.w = (N + 3) / 4;
            dispatcher.h = (M + 3) / 4;
            dispatcher.c = B;

            cmd.record_pipeline(pipeline_sdpa_qkv_cross, bindings, constants, dispatcher);
        }
    }

    return 0;
}

} // namespace ncnn
