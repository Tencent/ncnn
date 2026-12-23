// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "matmul_vulkan.h"

#include "layer_shader_type.h"

namespace ncnn {

MatMul_vulkan::MatMul_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = false;

    pipeline_matmul = 0;
    pipeline_matmul_small = 0;
    pipeline_matmul_cm = 0;
    coopmat_M = 0;
    coopmat_N = 0;
    coopmat_K = 0;
    coopmat_subgroup_size = 0;
}

int MatMul_vulkan::create_pipeline(const Option& opt)
{
    std::vector<vk_specialization_type> specializations(1);
    specializations[0].i = transB;

    const GpuInfo& info = vkdev->info;
    const bool bf16 = opt.use_bf16_storage && info.support_bf16_storage() && info.support_bf16_cooperative_matrix()
                      && info.queryShaderBfloat16Features().shaderBFloat16CooperativeMatrix;
    const bool fp16 = !opt.use_bf16_storage && !opt.use_bf16_packed && opt.use_fp16_storage && opt.use_fp16_arithmetic
                      && info.support_fp16_storage() && info.support_fp16_arithmetic();

    // Avoid shared-memory cooperative matrices on Adreno until MatMul has a QCOM conversion path.
    if (opt.use_cooperative_matrix && info.support_cooperative_matrix() && (fp16 || bf16) && info.vendor_id() != 0x5143)
    {
        // Dynamic shapes use the same native subgroup tile for full and padded blocks.
        const VkComponentTypeKHR type = bf16 ? VK_COMPONENT_TYPE_BFLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;
        info.get_optimal_cooperative_matrix_mnk(16, 16, 16, type, VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR,
                                               coopmat_M, coopmat_N, coopmat_K, coopmat_subgroup_size);

        const uint32_t lanes = (uint32_t)coopmat_subgroup_size;
        const uint64_t shared_bytes = 2ull * ((uint64_t)coopmat_M + coopmat_N) * coopmat_K + 4ull * coopmat_M * coopmat_N;
        if (lanes > 0 && coopmat_M > 0 && coopmat_N > 0 && coopmat_K > 0 && coopmat_N % 8 == 0 && coopmat_K % 8 == 0
                && lanes >= info.min_subgroup_size() && lanes <= info.max_subgroup_size()
                && lanes <= info.max_workgroup_size_x() && lanes <= info.max_workgroup_invocations()
                && shared_bytes <= info.max_shared_memory_size())
        {
            specializations.resize(5);
            specializations[1].i = coopmat_M;
            specializations[2].i = coopmat_N;
            specializations[3].i = coopmat_K;
            specializations[4].i = coopmat_subgroup_size;

            Option opt_cm = opt;
            opt_cm.use_fp16_arithmetic = fp16;
            pipeline_matmul_cm = new Pipeline(vkdev);
            pipeline_matmul_cm->set_subgroup_size(lanes);
            pipeline_matmul_cm->set_local_size_xyz(coopmat_subgroup_size, 1, 1);
            const int ret = pipeline_matmul_cm->create(LayerShaderType::matmul_cm, opt_cm, specializations);
            if (ret != 0)
                destroy_pipeline(opt);

            return ret;
        }
    }

    Option opt_fp32 = opt;
    opt_fp32.use_fp16_arithmetic = false;

    pipeline_matmul_small = new Pipeline(vkdev);
    pipeline_matmul_small->set_local_size_xyz(64, 1, 1);

    // Both the 8x8 tile and the split-K reduction require exactly 64 invocations.
    // Use one invocation per output if subgroup alignment enlarged the workgroup.
    if (pipeline_matmul_small->local_size_x() != 64)
        opt_fp32.use_shader_local_memory = false;

    int ret = pipeline_matmul_small->create(LayerShaderType::matmul_small, opt_fp32, specializations);
    if (ret == 0 && opt_fp32.use_shader_local_memory)
    {
        pipeline_matmul = new Pipeline(vkdev);
        pipeline_matmul->set_local_size_xyz(8, 8, 1);
        ret = pipeline_matmul->create(LayerShaderType::matmul, opt_fp32, specializations);
    }

    if (ret != 0)
        destroy_pipeline(opt);

    return ret;
}

int MatMul_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_matmul_cm;
    pipeline_matmul_cm = 0;
    delete pipeline_matmul;
    pipeline_matmul = 0;
    delete pipeline_matmul_small;
    pipeline_matmul_small = 0;

    return 0;
}

int MatMul_vulkan::forward(const std::vector<VkMat>& bottom_blobs, std::vector<VkMat>& top_blobs, VkCompute& cmd, const Option& opt) const
{
    if (bottom_blobs.size() != 2 || top_blobs.size() != 1 || (!pipeline_matmul_small && !pipeline_matmul_cm))
        return -1;

    const VkMat& A = bottom_blobs[0];
    const VkMat& B = bottom_blobs[1];
    VkMat& top_blob = top_blobs[0];

    const size_t elemsize = (opt.use_fp16_storage || opt.use_fp16_packed || opt.use_bf16_storage || opt.use_bf16_packed) ? 2u : 4u;
    if (A.empty() || B.empty() || A.dims < 1 || A.dims > 4 || B.dims < 1 || B.dims > 4
            || A.elempack != 1 || B.elempack != 1 || A.elemsize != elemsize || B.elemsize != elemsize)
        return -1;

    const int M = A.dims == 1 ? 1 : A.h;
    const int N = B.dims == 1 ? 1 : transB ? B.h : B.w;
    const int K = A.w;
    if (K != (B.dims == 1 || transB ? B.w : B.h))
        return -1;

    // Right-align the batch axes. A 3D channel is a padded depth slice in 4D.
    const int Ad = A.dims == 3 ? A.c : A.d;
    const int Bd = B.dims == 3 ? B.c : B.d;
    const int Ac = A.dims == 4 ? A.c : 1;
    const int Bc = B.dims == 4 ? B.c : 1;
    if ((Ad != Bd && Ad != 1 && Bd != 1) || (Ac != Bc && Ac != 1 && Bc != 1))
        return -1;

    const int D = std::max(Ad, Bd);
    const int C = std::max(Ac, Bc);
    const int dims = std::max(A.dims, B.dims);
    const bool squeeze = A.dims == 1 || B.dims == 1;
    // Each descriptor covers its full buffer. This bound also keeps the
    // flattened dispatch sizes within int and all shader offsets within uint.
    const size_t max_elements = vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange / elemsize;
    if (M <= 0 || N <= 0 || K <= 0 || D <= 0 || C <= 0 || A.c <= 0 || B.c <= 0
            || A.cstep > max_elements / A.c || B.cstep > max_elements / B.c
            || (uint64_t)M * N > max_elements / D / C)
        return -1;

    const int matrix_size = M * N;
    const int out_channels = dims == 3 && !squeeze ? D : C;
    const size_t out_plane = (size_t)matrix_size * (dims == 3 && !squeeze ? 1 : D);
    if (alignSize(out_plane, (int)(16 / elemsize)) > max_elements / out_channels)
        return -1;

    if (squeeze)
    {
        if (dims <= 2)
            top_blob.create(matrix_size, elemsize, 1, opt.blob_vkallocator);
        else if (dims == 3)
            top_blob.create(matrix_size, D, elemsize, 1, opt.blob_vkallocator);
        else
            top_blob.create(matrix_size, D, C, elemsize, 1, opt.blob_vkallocator);
    }
    else
    {
        if (dims == 2)
            top_blob.create(N, M, elemsize, 1, opt.blob_vkallocator);
        else if (dims == 3)
            top_blob.create(N, M, D, elemsize, 1, opt.blob_vkallocator);
        else
            top_blob.create(N, M, D, C, elemsize, 1, opt.blob_vkallocator);
    }
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(3);
    bindings[0] = A;
    bindings[1] = B;
    bindings[2] = top_blob;

    // A zero batch stride broadcasts that operand without a temporary.
    const bool tiled = pipeline_matmul && M >= 8 && N >= 8 && K >= 8;
    std::vector<vk_constant_type> constants(pipeline_matmul_cm || tiled ? 10 : 11);
    constants[0].i = M;
    constants[1].i = N;
    constants[2].i = K;
    constants[3].i = D;
    constants[4].u32 = Ad == 1 ? 0 : A.dims == 3 ? (uint32_t)A.cstep : (uint32_t)M * K;
    constants[5].u32 = Ac == 1 ? 0 : (uint32_t)A.cstep;
    constants[6].u32 = Bd == 1 ? 0 : B.dims == 3 ? (uint32_t)B.cstep : (uint32_t)N * K;
    constants[7].u32 = Bc == 1 ? 0 : (uint32_t)B.cstep;
    constants[8].u32 = dims == 3 && !squeeze ? (uint32_t)top_blob.cstep : (uint32_t)M * N;
    constants[9].u32 = (uint32_t)top_blob.cstep;

    VkMat dispatcher;
    dispatcher.c = D * C;
    if (pipeline_matmul_cm)
    {
        // One full subgroup per output tile. Keep the tile count in y so it
        // cannot overflow by multiplying a large output width by the subgroup size.
        const int tiles_m = (M - 1) / coopmat_M + 1;
        const int tiles_n = (N - 1) / coopmat_N + 1;
        dispatcher.w = coopmat_subgroup_size;
        dispatcher.h = tiles_m * tiles_n;
        cmd.record_pipeline(pipeline_matmul_cm, bindings, constants, dispatcher);
    }
    else if (tiled)
    {
        dispatcher.w = (N - 1) / 4 + 1;
        dispatcher.h = (M - 1) / 4 + 1;
        cmd.record_pipeline(pipeline_matmul, bindings, constants, dispatcher);
    }
    else
    {
        // Split a long dot product across a workgroup when both K axes are contiguous.
        const bool reduce = pipeline_matmul && K >= 64 && (N == 1 || transB);
        constants[10].i = reduce;
        dispatcher.w = reduce ? 64 : matrix_size;
        dispatcher.h = reduce ? matrix_size : 1;
        cmd.record_pipeline(pipeline_matmul_small, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
