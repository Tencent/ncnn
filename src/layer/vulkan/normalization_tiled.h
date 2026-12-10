// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_NORMALIZATION_TILED_H
#define NCNN_NORMALIZATION_TILED_H

#include "command.h"
#include "pipeline.h"

namespace ncnn {

enum TiledNormalizationType
{
    TiledLayerNorm = 0,
    TiledRMSNorm = 1,
    TiledInstanceNorm = 2,
    TiledGroupNorm = 3
};

int create_normalization_tiled(Pipeline*& pipeline, const VulkanDevice* vkdev, const Option& opt, TiledNormalizationType type, int affine, float eps);
bool record_normalization_tiled(const Pipeline* pipeline, const VulkanDevice* vkdev, VkMat& blob, const VkMat& gamma, const VkMat& beta, int width, int channel_stride, int groups, int rows_per_channel, int channels_per_group, VkCompute& cmd, const Option& opt);

} // namespace ncnn

#endif // NCNN_NORMALIZATION_TILED_H
