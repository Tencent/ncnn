// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "deepcopy_vulkan.h"

namespace ncnn {

DeepCopy_vulkan::DeepCopy_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;
}

int DeepCopy_vulkan::create_pipeline(const Option& /*opt*/)
{
    return 0;
}

int DeepCopy_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    return 0;
}

int DeepCopy_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    if (bottom_blob.empty())
    {
        top_blob.release();
        return 0;
    }

    cmd.record_clone(bottom_blob, top_blob, opt);
    if (top_blob.empty())
        return -100;

    return 0;
}

} // namespace ncnn
