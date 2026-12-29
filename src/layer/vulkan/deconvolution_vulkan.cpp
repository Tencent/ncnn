// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_vulkan.h"

#include "layer_shader_type.h"
#include "layer_type.h"

namespace ncnn {

Deconvolution_vulkan::Deconvolution_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    crop = 0;
    output_crop = 0;
    use_deconv_direct = false;

    pipeline_deconvolution = 0;

    pipeline_deconvolution_gemm = 0;
    pipeline_deconvolution_col2im = 0;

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

int Deconvolution_vulkan::load_param(const ParamDict& pd)
{
    int ret = Deconvolution::load_param(pd);

    if (dynamic_weight)
    {
        support_vulkan = false;
    }

    return ret;
}

int Deconvolution_vulkan::create_pipeline(const Option& opt)
{
    Option opt_cm = opt;
    bool use_qcom_cooperative_matrix = false;

    use_deconv_direct = resolve_vulkan_variant_mode(opt.use_vulkan_fused_ops, "NCNN_VULKAN_ENABLE_DECONV_DIRECT", "NCNN_VULKAN_DISABLE_DECONV_DIRECT");

    const Mat& shape = bottom_shapes.empty() ? Mat() : bottom_shapes[0];
    const Mat& out_shape = top_shapes.empty() ? Mat() : top_shapes[0];

    // the shape before unpadding
    Mat out_shape_bordered;
    if (shape.dims != 0 && out_shape.dims != 0)
    {
        const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
        const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

        int outw = (shape.w - 1) * stride_w + kernel_extent_w + output_pad_right;
        int outh = (shape.h - 1) * stride_h + kernel_extent_h + output_pad_bottom;

        out_shape_bordered = Mat(outw, outh, out_shape.c, (void*)0, out_shape.elemsize, out_shape.elempack);
    }

    const int maxk = kernel_w * kernel_h;
    int num_input = weight_data_size / maxk / num_output;

    int elempack = num_input % 4 == 0 ? 4 : 1;
    int out_elempack = num_output % 4 == 0 ? 4 : 1;

    if (!use_deconv_direct)
    {
        {
            crop = ncnn::create_layer_vulkan(ncnn::LayerType::Crop);
            crop->vkdev = vkdev;

            crop->bottom_shapes.resize(1);
            crop->bottom_shapes[0] = out_shape_bordered;
            crop->top_shapes.resize(1);
            crop->top_shapes[0] = out_shape;

            ncnn::ParamDict pd;
            pd.set(0, pad_left);
            pd.set(1, pad_top);
            pd.set(2, 0);

            crop->load_param(pd);

            crop->create_pipeline(opt);
        }

        {
            output_crop = ncnn::create_layer_vulkan(ncnn::LayerType::Crop);
            output_crop->vkdev = vkdev;

            output_crop->bottom_shapes.resize(1);
            output_crop->bottom_shapes[0] = out_shape_bordered;
            output_crop->top_shapes.resize(1);
            output_crop->top_shapes[0] = out_shape;

            ncnn::ParamDict pd;
            pd.set(0, -233);
            pd.set(1, -233);
            pd.set(2, -233);

            output_crop->load_param(pd);

            output_crop->create_pipeline(opt);
        }
    }

    if (opt.use_sgemm_convolution && num_input >= 8 && maxk * num_output >= 8 && num_output >= 8)
    {
        Mat out_shape_col;
        if (shape.dims != 0 && out_shape.dims != 0)
        {
            out_shape_col = Mat(shape.w * shape.h, 1, maxk * out_shape.c, (void*)0, out_shape.elemsize, out_elempack);
        }

        use_cooperative_matrix = vkdev->info.support_cooperative_matrix() && opt.use_cooperative_matrix && (opt.use_fp16_storage || opt.use_fp16_packed) && !opt.use_bf16_storage && !opt.use_bf16_packed;

        const bool direct_nonoverlap = use_deconv_direct && (dilation_w == 1 && dilation_h == 1
                                                            && kernel_w == stride_w && kernel_h == stride_h
                                                            && output_pad_right == 0 && output_pad_bottom == 0);

        if (use_cooperative_matrix)
        {
            int size = 1024;
            if (shape.dims == 3)
                size = shape.w * shape.h;

            VkComponentTypeKHR coopmat_acctype;
            vkdev->info.get_optimal_cooperative_matrix_mnk(size, maxk * num_output, num_input, VK_COMPONENT_TYPE_FLOAT16_KHR, opt.use_fp16_arithmetic ? VK_COMPONENT_TYPE_FLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size, coopmat_acctype);
            opt_cm.use_fp16_arithmetic = coopmat_acctype == VK_COMPONENT_TYPE_FLOAT16_KHR;

            use_qcom_cooperative_matrix = vkdev->info.support_cooperative_matrix_conversion() && opt_cm.use_subgroup_ops;
            const uint32_t qcom_required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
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

            if (coopmat_M == 0)
            {
                use_cooperative_matrix = false;
            }
            else
            {
                UNROLL_SG_M = std::min((size + coopmat_M - 1) / coopmat_M, 2);
                UNROLL_SG_N = std::min((maxk * num_output + coopmat_N - 1) / coopmat_N, 2);
                UNROLL_SG_K = std::min((num_input + coopmat_K - 1) / coopmat_K, 2);

                if (vkdev->info.vendor_id() == 0x5143)
                {
                    // adreno driver fails with multiple M tiles per subgroup
                    UNROLL_SG_M = 1;
                }

                UNROLL_WG_M = std::min((size + coopmat_M * UNROLL_SG_M - 1) / (coopmat_M * UNROLL_SG_M), 2);
                UNROLL_WG_N = std::min((maxk * num_output + coopmat_N * UNROLL_SG_N - 1) / (coopmat_N * UNROLL_SG_N), 2);

                const size_t shared_a = 2 * coopmat_M * coopmat_K;
                const size_t shared_b = 2 * coopmat_K * coopmat_N;
                const size_t shared_o = 2 * coopmat_M * coopmat_N;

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

        if (use_cooperative_matrix)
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

            const int blocks_n = (maxk * num_output + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);
            // const int blocks_k = (num_input + coopmat_K * UNROLL_SG_K - 1) / (coopmat_K * UNROLL_SG_K);
            const int kk = (num_input + coopmat_K - 1) / coopmat_K;

            Mat weight_data_r2;

            if (out_elempack == 4)
            {
                // from maxk-inch-outch to inch-4*maxk-outch/4
                weight_data_r2.create(num_input * 4 * maxk * (num_output / 4));
                for (int i = 0; i < num_output / 4; i++)
                {
                    for (int j = 0; j < maxk; j++)
                    {
                        for (int ii = 0; ii < 4; ii++)
                        {
                            for (int k = 0; k < num_input; k++)
                            {
                                weight_data_r2[((i * maxk + j) * 4 + ii) * num_input + k] = weight_data[((i * 4 + ii) * num_input + k) * maxk + j];
                            }
                        }
                    }
                }
            }
            else
            {
                // from maxk-inch-outch to inch-maxk-outch
                weight_data_r2.create(num_input * maxk * num_output);
                for (int i = 0; i < num_output; i++)
                {
                    for (int j = 0; j < maxk; j++)
                    {
                        for (int k = 0; k < num_input; k++)
                        {
                            weight_data_r2[(i * maxk + j) * num_input + k] = weight_data[(i * num_input + k) * maxk + j];
                        }
                    }
                }
            }

            weight_data_packed.create(coopmat_N * coopmat_K * UNROLL_SG_N * UNROLL_WG_N * kk, blocks_n);
            if (use_qcom_cooperative_matrix)
            {
                for (int bn = 0; bn < blocks_n; bn++)
                {
                    float* p = weight_data_packed.row(bn);

                    int k = 0;
                    for (; k + UNROLL_SG_K - 1 < kk; k += UNROLL_SG_K)
                    {
                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_N; i++)
                                    {
                                        for (int j = 0; j < coopmat_K; j++)
                                        {
                                            const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + i;
                                            const int gki = (k + zk) * coopmat_K + j;

                                            if (gni < maxk * num_output && gki < num_input)
                                            {
                                                *p++ = weight_data_r2[gni * num_input + gki];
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
                            {
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_N; i++)
                                    {
                                        for (int j = 0; j < coopmat_K; j++)
                                        {
                                            const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + i;
                                            const int gki = k * coopmat_K + j;

                                            if (gni < maxk * num_output && gki < num_input)
                                            {
                                                *p++ = weight_data_r2[gni * num_input + gki];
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
            else
            {
                for (int bn = 0; bn < blocks_n; bn++)
                {
                    float* p = weight_data_packed.row(bn);

                    int k = 0;
                    for (; k + UNROLL_SG_K - 1 < kk; k += UNROLL_SG_K)
                    {
                        // const int ki = k * coopmat_K;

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

                                            if (gni < maxk * num_output && gki < num_input)
                                            {
                                                *p++ = weight_data_r2[gni * num_input + gki];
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
                        // const int ki = k * coopmat_K;

                        for (int wn = 0; wn < UNROLL_WG_N; wn++)
                        {
                            // for (int zk = 0; zk < UNROLL_SG_K; zk++)
                            {
                                for (int zn = 0; zn < UNROLL_SG_N; zn++)
                                {
                                    for (int i = 0; i < coopmat_K; i++)
                                    {
                                        for (int j = 0; j < coopmat_N; j++)
                                        {
                                            const int gni = ((bn * UNROLL_WG_N + wn) * UNROLL_SG_N + zn) * coopmat_N + j;
                                            // const int gki = (k + zk) * coopmat_K + i;
                                            const int gki = k * coopmat_K + i;

                                            if (gni < maxk * num_output && gki < num_input)
                                            {
                                                *p++ = weight_data_r2[gni * num_input + gki];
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

            std::vector<vk_specialization_type> specializations(13 + 3);
            specializations[0].u32 = coopmat_M;
            specializations[1].u32 = coopmat_N;
            specializations[2].u32 = coopmat_K;
            specializations[3].u32 = coopmat_subgroup_size;
            specializations[4].u32 = UNROLL_SG_M;
            specializations[5].u32 = UNROLL_SG_N;
            specializations[6].u32 = UNROLL_SG_K;
            specializations[7].u32 = UNROLL_WG_M;
            specializations[8].u32 = UNROLL_WG_N;
            specializations[9].u32 = num_input;
            specializations[10].u32 = maxk * num_output;
            specializations[11].u32 = elempack;
            specializations[12].u32 = out_elempack;
            specializations[13 + 0].u32 = !use_deconv_direct && shape.dims != 0 ? shape.w * shape.h : 0;
            specializations[13 + 1].u32 = !use_deconv_direct && shape.dims != 0 ? shape.cstep : 0;
            specializations[13 + 2].u32 = !use_deconv_direct && out_shape_col.dims != 0 ? out_shape_col.cstep : 0;

            pipeline_deconvolution_gemm = new Pipeline(vkdev);
            pipeline_deconvolution_gemm->set_subgroup_size(coopmat_subgroup_size);
            pipeline_deconvolution_gemm->set_local_size_xyz(coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 1);
            if (use_qcom_cooperative_matrix)
            {
                specializations.resize(17);
                specializations[16].u32 = opt_cm.use_fp16_arithmetic ? coopmat_N / 2 : coopmat_N;
                pipeline_deconvolution_gemm->create(LayerShaderType::deconvolution_gemm_cm_qcom, opt_cm, specializations);
            }
            else
                pipeline_deconvolution_gemm->create(LayerShaderType::deconvolution_gemm_cm, opt_cm, specializations);
        }
        else
        {
            Mat weight_data_r2 = weight_data.reshape(maxk, num_input, num_output);

            // unified pack4x4 weight layout: always group input channels by 4
            const int num_input_packed = (num_input + 3) / 4 * 4;

            const int outc_pack4_gemm = (num_output + 3) / 4;
            // Always pack 4 output channels per mat4 row: outc_pack4_gemm * maxk rows.
            // Identical to previous layout for out_elempack==4, removes 4x redundant rows for pack1.
            weight_data_packed.create(num_input_packed / 4, outc_pack4_gemm * maxk, (size_t)4 * 4 * 4, 4 * 4);

            for (int q = 0; q < num_output; q += 4)
            {
                for (int k = 0; k < maxk; k++)
                {
                    float* g00 = weight_data_packed.row((q / 4) * maxk + k);

                    for (int p = 0; p < num_input_packed; p += 4)
                    {
                        for (int i = 0; i < 4; i++)
                        {
                            for (int j = 0; j < 4; j++)
                            {
                                if (q + i < num_output && p + j < num_input)
                                {
                                    const float* k00 = weight_data_r2.channel(q + i).row(p + j);
                                    g00[0] = k00[k];
                                }
                                else
                                {
                                    g00[0] = 0.f;
                                }
                                g00++;
                            }
                        }
                    }
                }
            }

            const int c_packed = num_input_packed / 4;
            const int gemm_rows = maxk * ((num_output + 3) / 4);

            std::vector<vk_specialization_type> specializations(10 + 5);
            specializations[0].i = maxk;
            specializations[1].i = elempack;
            specializations[2].i = out_elempack;
            specializations[3 + 0].i = !use_deconv_direct && shape.dims != 0 ? shape.w : 0;
            specializations[3 + 1].i = !use_deconv_direct && shape.dims != 0 ? shape.h : 0;
            specializations[3 + 2].i = c_packed;
            specializations[3 + 3].i = !use_deconv_direct && shape.dims != 0 ? shape.cstep : 0;
            specializations[3 + 4].i = !use_deconv_direct && out_shape_col.dims != 0 ? out_shape_col.cstep : 0;
            specializations[3 + 5].i = !use_deconv_direct && out_shape_col.dims != 0 ? gemm_rows : 0;
            specializations[3 + 6].i = num_input;
            specializations[10].i = bias_term;
            specializations[11].i = activation_type;
            specializations[12].f = activation_params.w >= 1 ? activation_params[0] : 0.f;
            specializations[13].f = activation_params.w == 2 ? activation_params[1] : 0.f;
            specializations[14].i = direct_nonoverlap ? 1 : 0;

            Mat local_size_xyz(8, std::min(4, num_output / out_elempack), 1, (void*)0);
            if (!use_deconv_direct && out_shape_col.dims != 0)
            {
                local_size_xyz.w = std::min(8, out_shape_col.w);
                local_size_xyz.h = std::min(4, out_shape_col.c);
            }

            pipeline_deconvolution_gemm = new Pipeline(vkdev);
            if (opt.use_shader_local_memory)
            {
                pipeline_deconvolution_gemm->set_local_size_xyz(8, 8, 1);
            }
            else
            {
                pipeline_deconvolution_gemm->set_optimal_local_size_xyz(local_size_xyz);
            }
            pipeline_deconvolution_gemm->create(LayerShaderType::deconvolution_gemm_packed, opt, specializations);
        }

        if (use_cooperative_matrix || !direct_nonoverlap)
        {
            std::vector<vk_specialization_type> specializations(11 + 6);
            specializations[0].i = kernel_w;
            specializations[1].i = kernel_h;
            specializations[2].i = dilation_w;
            specializations[3].i = dilation_h;
            specializations[4].i = stride_w;
            specializations[5].i = stride_h;
            specializations[6].i = bias_term;
            specializations[7].i = activation_type;
            specializations[8].f = activation_params.w >= 1 ? activation_params[0] : 0.f;
            specializations[9].f = activation_params.w == 2 ? activation_params[1] : 0.f;
            specializations[10].i = num_output / out_elempack;
            specializations[11 + 0].i = !use_deconv_direct && shape.dims != 0 ? shape.w : 0;
            specializations[11 + 1].i = !use_deconv_direct && shape.dims != 0 ? shape.h : 0;
            specializations[11 + 2].i = !use_deconv_direct && out_shape_col.dims != 0 ? out_shape_col.cstep : 0;
            specializations[11 + 3].i = !use_deconv_direct && out_shape_bordered.dims != 0 ? out_shape_bordered.w : 0;
            specializations[11 + 4].i = !use_deconv_direct && out_shape_bordered.dims != 0 ? out_shape_bordered.h : 0;
            specializations[11 + 5].i = !use_deconv_direct && out_shape_bordered.dims != 0 ? out_shape_bordered.cstep : 0;

            Mat local_size_xyz(8, 8, std::min(4, num_output / out_elempack), (void*)0);
            if (!use_deconv_direct && out_shape_bordered.dims != 0)
            {
                local_size_xyz.w = std::min(8, out_shape_bordered.w);
                local_size_xyz.h = std::min(8, out_shape_bordered.h);
                local_size_xyz.c = std::min(4, out_shape_bordered.c);
            }

            int shader_type_index = -1;
            if (out_elempack == 1) shader_type_index = LayerShaderType::deconvolution_col2im;
            if (out_elempack == 4) shader_type_index = LayerShaderType::deconvolution_pack4_col2im;

            pipeline_deconvolution_col2im = new Pipeline(vkdev);
            pipeline_deconvolution_col2im->set_optimal_local_size_xyz(local_size_xyz);
            pipeline_deconvolution_col2im->create(shader_type_index, opt, specializations);
        }

        if (opt.lightmode)
        {
            weight_data.release();
        }

        return 0;
    }

    Mat weight_data_transposed(weight_data.w);
    {
        float* pt = weight_data_transposed;
        const float* p = weight_data;

        for (int i = 0; i < num_input * num_output; i++)
        {
            for (int k = 0; k < maxk; k++)
            {
                pt[maxk - 1 - k] = p[k];
            }

            p += maxk;
            pt += maxk;
        }
    }

    // unified pack4 weight layout: output channels always packed by 4
    {
        Mat weight_data_r2 = weight_data_transposed.reshape(maxk, num_input, num_output);

        const int num_output_packed = (num_output + 3) / 4 * 4;

        weight_data_packed.create(maxk, num_input / elempack, num_output_packed / 4, (size_t)4 * 4 * elempack, 4 * elempack);

        for (int q = 0; q < num_output_packed; q += 4)
        {
            float* g00 = weight_data_packed.channel(q / 4);

            for (int p = 0; p + (elempack - 1) < num_input; p += elempack)
            {
                for (int k = 0; k < maxk; k++)
                {
                    for (int i = 0; i < 4; i++)
                    {
                        for (int j = 0; j < elempack; j++)
                        {
                            if (q + i < num_output)
                            {
                                const float* k00 = weight_data_r2.channel(q + i).row(p + j);
                                g00[0] = k00[k];
                            }
                            else
                            {
                                g00[0] = 0.f;
                            }
                            g00++;
                        }
                    }
                }
            }
        }
    }

    const int num_output_packed = (num_output + 3) / 4 * 4;
    const int outc_pack4 = num_output_packed / 4;

    std::vector<vk_specialization_type> specializations(12 + 11);
    specializations[0].i = kernel_w;
    specializations[1].i = kernel_h;
    specializations[2].i = dilation_w;
    specializations[3].i = dilation_h;
    specializations[4].i = stride_w;
    specializations[5].i = stride_h;
    specializations[6].i = bias_term;
    specializations[7].i = activation_type;
    specializations[8].f = activation_params.w >= 1 ? activation_params[0] : 0.f;
    specializations[9].f = activation_params.w == 2 ? activation_params[1] : 0.f;
    specializations[10].i = elempack;
    specializations[11].i = out_elempack;
    specializations[12 + 0].i = !use_deconv_direct ? shape.dims : 0;
    specializations[12 + 1].i = !use_deconv_direct ? shape.w : 0;
    specializations[12 + 2].i = !use_deconv_direct ? shape.h : 0;
    specializations[12 + 3].i = !use_deconv_direct ? shape.c : 0;
    specializations[12 + 4].i = !use_deconv_direct ? shape.cstep : 0;
    specializations[12 + 5].i = !use_deconv_direct ? out_shape_bordered.dims : 0;
    specializations[12 + 6].i = !use_deconv_direct ? out_shape_bordered.w : 0;
    specializations[12 + 7].i = !use_deconv_direct ? out_shape_bordered.h : 0;
    specializations[12 + 8].i = !use_deconv_direct && out_shape_bordered.dims != 0 ? outc_pack4 : 0;
    specializations[12 + 9].i = !use_deconv_direct && out_shape_bordered.dims != 0 ? (out_elempack == 4 ? out_shape_bordered.cstep : out_shape_bordered.cstep * 4) : 0;
    specializations[12 + 10].i = num_output;

    Mat local_size_xyz(8, 8, std::min(4, (outc_pack4 + 1) / 2), (void*)0);
    if (!use_deconv_direct && out_shape_bordered.dims != 0)
    {
        local_size_xyz.w = std::min(8, out_shape_bordered.w);
        local_size_xyz.h = std::min(8, out_shape_bordered.h);
        local_size_xyz.c = std::min(4, (outc_pack4 + 1) / 2);
    }

    pipeline_deconvolution = new Pipeline(vkdev);
    pipeline_deconvolution->set_optimal_local_size_xyz(local_size_xyz);
    pipeline_deconvolution->create(LayerShaderType::deconvolution_packed, opt, specializations);

    if (opt.lightmode)
    {
        weight_data.release();
    }

    return 0;
}

int Deconvolution_vulkan::destroy_pipeline(const Option& opt)
{
    if (crop)
    {
        crop->destroy_pipeline(opt);
        delete crop;
        crop = 0;
    }

    if (output_crop)
    {
        output_crop->destroy_pipeline(opt);
        delete output_crop;
        output_crop = 0;
    }

    delete pipeline_deconvolution;
    pipeline_deconvolution = 0;

    delete pipeline_deconvolution_gemm;
    pipeline_deconvolution_gemm = 0;

    delete pipeline_deconvolution_col2im;
    pipeline_deconvolution_col2im = 0;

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

int Deconvolution_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (crop)
    {
        crop->upload_model(cmd, opt);
    }

    if (output_crop)
    {
        output_crop->upload_model(cmd, opt);
    }

    cmd.record_upload(weight_data_packed, weight_data_gpu, opt);

    weight_data_packed.release();

    if (bias_term)
    {
        // pad bias to multiple of 4 for the unified packed shader
        const int num_output_packed = (num_output + 3) / 4 * 4;
        Mat bias_data_packed(num_output_packed, (size_t)4u, 1);
        float* bias_ptr = bias_data_packed;
        for (int i = 0; i < num_output; i++)
        {
            bias_ptr[i] = bias_data[i];
        }
        for (int i = num_output; i < num_output_packed; i++)
        {
            bias_ptr[i] = 0.f;
        }

        cmd.record_upload(bias_data_packed, bias_data_gpu, opt);

        bias_data.release();
    }

    return 0;
}

int Deconvolution_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;
    int elempack = bottom_blob.elempack;

    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    const int outw_full = (w - 1) * stride_w + kernel_extent_w + output_pad_right;
    const int outh_full = (h - 1) * stride_h + kernel_extent_h + output_pad_bottom;

    int crop_x0 = 0;
    int crop_y0 = 0;
    int outw = outw_full;
    int outh = outh_full;
    if (use_deconv_direct)
    {
        // fused crop geometry, matching Deconvolution::cut_padding
        if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
        {
            crop_x0 = pad_left;
            crop_y0 = pad_top;
            outw = outw_full - pad_left - pad_right;
            outh = outh_full - pad_top - pad_bottom;
        }
        else if (output_w > 0 && output_h > 0)
        {
            const int wcut = outw_full - output_w;
            const int hcut = outh_full - output_h;

            if (pad_left == -233 || pad_right == -233 || pad_top == -233 || pad_bottom == -233)
            {
                // onnx padding=SAME_UPPER
                crop_x0 = wcut / 2;
                crop_y0 = hcut / 2;
                outw = output_w;
                outh = output_h;
            }
            else if (pad_left == -234 || pad_right == -234 || pad_top == -234 || pad_bottom == -234)
            {
                // onnx padding=SAME_LOWER
                crop_x0 = wcut - wcut / 2;
                crop_y0 = hcut - hcut / 2;
                outw = output_w;
                outh = output_h;
            }
        }
    }

    int out_elempack = num_output % 4 == 0 ? 4 : 1;
    size_t out_elemsize = elemsize / elempack * out_elempack;

    const int num_input = channels * elempack;
    const int maxk = kernel_w * kernel_h;

    const bool direct_nonoverlap = use_deconv_direct && (dilation_w == 1 && dilation_h == 1
                                                        && kernel_w == stride_w && kernel_h == stride_h
                                                        && output_pad_right == 0 && output_pad_bottom == 0);

    VkMat top_blob_bordered;
    VkMat& out_blob = use_deconv_direct ? top_blob : top_blob_bordered;

    if (opt.use_sgemm_convolution && num_input >= 8 && maxk * num_output >= 8 && num_output >= 8)
    {
        // gemm
        if (!use_cooperative_matrix && direct_nonoverlap)
        {
            // Non-overlapping non-CM GEMM writes directly into top_blob (no col buffer, no col2im pass)
            top_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
            if (top_blob.empty())
                return -100;

            const int num_input_packed = (num_input + 3) / 4 * 4;
            const int gemm_rows = maxk * ((num_output + 3) / 4);

            std::vector<VkMat> bindings(6);
            bindings[0] = bottom_blob;
            bindings[1] = top_blob;
            bindings[2] = bottom_blob;
            bindings[3] = top_blob;
            bindings[4] = weight_data_gpu;
            bindings[5] = bias_data_gpu;

            std::vector<vk_constant_type> constants(15);
            constants[0].i = bottom_blob.w;
            constants[1].i = bottom_blob.h;
            constants[2].i = num_input_packed / 4;
            constants[3].i = bottom_blob.cstep;
            constants[4].i = w * h;
            constants[5].i = gemm_rows;
            constants[6].i = num_input;
            constants[7].i = num_output;
            constants[8].i = outw;
            constants[9].i = outh;
            constants[10].i = top_blob.cstep;
            constants[11].i = crop_x0;
            constants[12].i = crop_y0;
            constants[13].i = kernel_w;
            constants[14].i = kernel_h;

            VkMat dispatcher;
            dispatcher.w = (w * h + 3) / 4;
            dispatcher.h = gemm_rows;
            dispatcher.c = 1;

            cmd.record_pipeline(pipeline_deconvolution_gemm, bindings, constants, dispatcher);
            return 0;
        }

        VkMat top_blob_col;
        {
            top_blob_col.create(w * h, 1, maxk * num_output / out_elempack, out_elemsize, out_elempack, opt.workspace_vkallocator);
            if (top_blob_col.empty())
                return -100;

            if (use_cooperative_matrix)
            {
                const int size = w * h;

                std::vector<VkMat> bindings(3);
                bindings[0] = bottom_blob;
                bindings[1] = top_blob_col;
                bindings[2] = weight_data_gpu;

                std::vector<vk_constant_type> constants(3);
                constants[0].u32 = size;
                constants[1].u32 = bottom_blob.cstep;
                constants[2].u32 = top_blob_col.cstep;

                const int blocks_x = (size + coopmat_M * UNROLL_SG_M * UNROLL_WG_M - 1) / (coopmat_M * UNROLL_SG_M * UNROLL_WG_M);
                const int blocks_y = (maxk * num_output + coopmat_N * UNROLL_SG_N * UNROLL_WG_N - 1) / (coopmat_N * UNROLL_SG_N * UNROLL_WG_N);

                VkMat dispatcher;
                dispatcher.w = (blocks_x * blocks_y) * (coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N);
                dispatcher.h = 1;
                dispatcher.c = 1;

                cmd.record_pipeline(pipeline_deconvolution_gemm, bindings, constants, dispatcher);
            }
            else
            {
                const int num_input_packed = (num_input + 3) / 4 * 4;
                const int gemm_rows = maxk * ((num_output + 3) / 4);
                const int col_cstep = top_blob_col.cstep;

                std::vector<VkMat> bindings(6);
                bindings[0] = bottom_blob;
                bindings[1] = top_blob_col;
                bindings[2] = bottom_blob;
                bindings[3] = top_blob_col;
                bindings[4] = weight_data_gpu;
                bindings[5] = bias_data_gpu;

                std::vector<vk_constant_type> constants(15);
                constants[0].i = bottom_blob.w;
                constants[1].i = bottom_blob.h;
                constants[2].i = num_input_packed / 4;
                constants[3].i = bottom_blob.cstep;
                constants[4].i = col_cstep;
                constants[5].i = gemm_rows;
                constants[6].i = num_input;
                constants[7].i = num_output;
                constants[8].i = outw;
                constants[9].i = outh;
                constants[10].i = outw * outh;
                constants[11].i = crop_x0;
                constants[12].i = crop_y0;
                constants[13].i = kernel_w;
                constants[14].i = kernel_h;

                VkMat dispatcher;
                dispatcher.w = (col_cstep + 3) / 4;
                dispatcher.h = gemm_rows;
                dispatcher.c = 1;

                cmd.record_pipeline(pipeline_deconvolution_gemm, bindings, constants, dispatcher);
            }
        }

        // col2im
        {
            if (!use_deconv_direct && (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0 || (output_w > 0 && output_h > 0)))
            {
                out_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.workspace_vkallocator);
            }
            else
            {
                out_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
            }
            if (out_blob.empty())
                return -100;

            std::vector<VkMat> bindings(3);
            bindings[0] = top_blob_col;
            bindings[1] = out_blob;
            bindings[2] = bias_data_gpu;

            std::vector<vk_constant_type> constants(8);
            constants[0].i = w;
            constants[1].i = h;
            constants[2].i = top_blob_col.cstep;
            constants[3].i = out_blob.w;
            constants[4].i = out_blob.h;
            constants[5].i = out_blob.cstep;
            constants[6].i = crop_x0;
            constants[7].i = crop_y0;

            cmd.record_pipeline(pipeline_deconvolution_col2im, bindings, constants, out_blob);
        }
    }
    else
    {
        // direct
        if (!use_deconv_direct && (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0 || (output_w > 0 && output_h > 0)))
        {
            out_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.workspace_vkallocator);
        }
        else
        {
            out_blob.create(outw, outh, num_output / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
        }
        if (out_blob.empty())
            return -100;

        // for the unified shader, outc and outcstep are in pack4 units
        const int num_output_packed = (num_output + 3) / 4 * 4;
        const int outc_pack4 = num_output_packed / 4;

        std::vector<VkMat> bindings(6);
        bindings[0] = bottom_blob;
        bindings[1] = out_blob;
        bindings[2] = bottom_blob;
        bindings[3] = out_blob;
        bindings[4] = weight_data_gpu;
        bindings[5] = bias_data_gpu;

        std::vector<vk_constant_type> constants(13);
        constants[0].i = bottom_blob.dims;
        constants[1].i = bottom_blob.w;
        constants[2].i = bottom_blob.h;
        constants[3].i = bottom_blob.c;
        constants[4].i = bottom_blob.cstep;
        constants[5].i = out_blob.dims;
        constants[6].i = out_blob.w;
        constants[7].i = out_blob.h;
        constants[8].i = outc_pack4;
        constants[9].i = (out_elempack == 4) ? out_blob.cstep : (out_blob.cstep * 4);
        constants[10].i = num_output;
        constants[11].i = crop_x0;
        constants[12].i = crop_y0;

        VkMat dispatcher;
        dispatcher.w = (outw + 1) / 2;
        dispatcher.h = (outh + 1) / 2;
        dispatcher.c = (outc_pack4 + 1) / 2;

        cmd.record_pipeline(pipeline_deconvolution, bindings, constants, dispatcher);
    }

    if (use_deconv_direct)
    {
        return 0;
    }

    if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
    {
        {
            VkMat reference_blob;
            reference_blob.dims = 2;
            reference_blob.w = top_blob_bordered.w - pad_left - pad_right;
            reference_blob.h = top_blob_bordered.h - pad_top - pad_bottom;
            reference_blob.elempack = 1;

            std::vector<VkMat> crop_bottom_blobs(2);
            crop_bottom_blobs[0] = top_blob_bordered;
            crop_bottom_blobs[1] = reference_blob;
            std::vector<VkMat> crop_top_blobs(1);
            crop->forward(crop_bottom_blobs, crop_top_blobs, cmd, opt);
            top_blob = crop_top_blobs[0];
        }
        if (top_blob.empty())
            return -100;

        outw = top_blob.w;
        outh = top_blob.h;
    }
    else if (output_w > 0 && output_h > 0)
    {
        int wcut = top_blob_bordered.w - output_w;
        int hcut = top_blob_bordered.h - output_h;

        VkMat crop_param_blob(6, (size_t)4u, 1, opt.staging_vkallocator);
        int* crop_params = crop_param_blob.mapped();

        if (pad_left == -233 || pad_right == -233 || pad_top == -233 || pad_bottom == -233)
        {
            // onnx padding=SAME_UPPER
            crop_params[0] = wcut / 2;
            crop_params[1] = hcut / 2;
            crop_params[2] = 0;
            crop_params[3] = top_blob_bordered.w - wcut;
            crop_params[4] = top_blob_bordered.h - hcut;
            crop_params[5] = top_blob_bordered.c * out_elempack;
        }
        else if (pad_left == -234 || pad_right == -234 || pad_top == -234 || pad_bottom == -234)
        {
            // onnx padding=SAME_LOWER
            crop_params[0] = wcut - wcut / 2;
            crop_params[1] = hcut - hcut / 2;
            crop_params[2] = 0;
            crop_params[3] = top_blob_bordered.w - wcut;
            crop_params[4] = top_blob_bordered.h - hcut;
            crop_params[5] = top_blob_bordered.c * out_elempack;
        }

        std::vector<VkMat> crop_inputs(2);
        crop_inputs[0] = top_blob_bordered;
        crop_inputs[1] = crop_param_blob;

        std::vector<VkMat> crop_outputs(1);
        output_crop->forward(crop_inputs, crop_outputs, cmd, opt);
        top_blob = crop_outputs[0];
        if (top_blob.empty())
            return -100;

        outw = top_blob.w;
        outh = top_blob.h;
    }
    else
    {
        top_blob = top_blob_bordered;
    }

    return 0;
}
} // namespace ncnn
