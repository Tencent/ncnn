// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "option.h"

#include "cpu.h"

#if NCNN_VULKAN
#include "command_reorder.h"
#endif // NCNN_VULKAN

namespace ncnn {

Option::Option()
{
    lightmode = true;
    use_reserved_m0 = false;
    use_subgroup_ops = true;
    use_reserved_0 = false;

    num_threads = get_physical_big_cpu_count();
    blob_allocator = 0;
    workspace_allocator = 0;
    kvcache_allocator = 0;
    kvcache_max_seqlen_hint = 0;

#if NCNN_VULKAN
    blob_vkallocator = 0;
    workspace_vkallocator = 0;
    staging_vkallocator = 0;
    kvcache_vkallocator = 0;
    weight_device_memory_limit = 0;
    weight_host_memory_limit = 0;
    pipeline_cache = 0;
#endif // NCNN_VULKAN

    openmp_blocktime = 20;

    use_winograd_convolution = true;
    use_sgemm_convolution = true;
    use_int8_inference = true;
    use_vulkan_compute = false; // TODO enable me

    use_bf16_storage = false;

    use_fp16_packed = true;
    use_fp16_storage = true;
    use_fp16_arithmetic = true;
    use_int8_packed = true;
    use_int8_storage = true;
    use_int8_arithmetic = true;

    use_packing_layout = true;

    vulkan_device_index = -1;
    use_bf16_packed = false;

    use_tensor_storage = false;
    use_weights_in_disk = false;

    use_weights_in_host_memory = false;

    flush_denormals = 3;
    use_reserved_2f = false;
    use_reserved_3f = false;
    use_mapped_model_loading = false;

    use_local_pool_allocator = true;

    use_shader_local_memory = true;
    use_cooperative_matrix = true;

    use_winograd23_convolution = true;
    use_winograd43_convolution = true;
    use_winograd63_convolution = true;

    use_a53_a55_optimized_kernel = is_current_thread_running_on_a53_a55();

    use_fp16_uniform = true;
    use_int8_uniform = true;

    use_int16_packed = true;
    use_int16_storage = true;
#if NCNN_VULKAN
    use_vulkan_command_reorder = (is_command_reorder_default_enabled_by_env() || is_command_reorder_passthrough_by_env()) && !is_command_reorder_disabled_by_env();
#else
    use_vulkan_command_reorder = false;
#endif // NCNN_VULKAN
}

} // namespace ncnn
