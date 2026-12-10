// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "normalization_tiled.h"

#include "gpu.h"
#include "layer_shader_type.h"

#include <limits.h>

namespace ncnn {

static const int NORMALIZATION_TILE_VALUES_PER_LANE = 8;

int create_normalization_tiled(Pipeline*& pipeline, const VulkanDevice* vkdev, const Option& opt, TiledNormalizationType type, int affine, float eps)
{
    const bool packed_words = !opt.use_bf16_storage
                              && (opt.use_bf16_packed ? !vkdev->info.support_fp16_storage()
                                  : opt.use_fp16_packed && !opt.use_fp16_storage);
    if (packed_words)
        return 0;

    pipeline = new Pipeline(vkdev);
    pipeline->set_local_size_xyz(128, 1, 1);

    std::vector<vk_specialization_type> specializations(4);
    specializations[0].i = type;
    specializations[1].i = affine;
    specializations[2].f = eps;
    specializations[3].i = pipeline->local_size_x();
    return pipeline->create(LayerShaderType::normalization_tiled, opt, specializations);
}

bool record_normalization_tiled(const Pipeline* pipeline, const VulkanDevice* vkdev, VkMat& blob, const VkMat& gamma, const VkMat& beta, int width, int channel_stride, int groups, int rows_per_channel, int channels_per_group, VkCompute& cmd, const Option& opt)
{
    if (!pipeline || blob.empty() || width <= 0 || groups <= 0 || channels_per_group <= 0 || width > INT_MAX / channels_per_group)
        return false;

    const int threads = pipeline->local_size_x();
    const int tile_size = threads * NORMALIZATION_TILE_VALUES_PER_LANE;
    const int values = width * channels_per_group;
    if (width < tile_size && channels_per_group > 1)
        return false;
    const int channel_tiles = (width - 1) / tile_size + 1;
    const int tiles = channel_tiles * channels_per_group;
    const int wave = std::max(2u, vkdev->info.min_subgroup_size());
    // split only when each serial group has enough tiles to fill otherwise idle workgroups
    if (groups >= wave || tiles < wave || (uint32_t)groups > vkdev->info.max_workgroup_count_y()
            || (uint32_t)tiles > vkdev->info.max_workgroup_count_x() || tiles > INT_MAX / threads / groups
            || blob.total() > (size_t)INT_MAX / blob.elempack)
        return false;

    std::vector<VkMat> bindings(5);
    bindings[0] = blob;
    bindings[3].create(groups * tiles, 16u, 4, opt.workspace_vkallocator);
    bindings[4].create(groups, 8u, 2, opt.workspace_vkallocator);
    if (bindings[3].empty() || bindings[4].empty())
        return false;

    std::vector<vk_constant_type> constants(8);
    constants[0].i = width;
    constants[1].i = channel_stride;
    constants[2].i = rows_per_channel;
    constants[3].i = channels_per_group;
    constants[4].i = values;
    constants[5].i = channel_tiles;
    constants[6].i = tiles;
    constants[7].i = 0;

    VkMat dispatcher;
    dispatcher.w = tiles * threads;
    dispatcher.h = groups;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

    constants[7].i = 1;
    dispatcher.w = threads;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

    bindings[1] = gamma;
    bindings[2] = beta;
    constants[7].i = 2;
    dispatcher.w = tiles * threads;
    cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
    return true;
}

} // namespace ncnn
