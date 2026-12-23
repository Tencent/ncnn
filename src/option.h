// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_OPTION_H
#define NCNN_OPTION_H

#include "platform.h"

namespace ncnn {

#if NCNN_VULKAN
class VkAllocator;
class PipelineCache;
#endif // NCNN_VULKAN

class Allocator;
class NCNN_EXPORT Option
{
public:
    // default option
    Option();

public:
    // light mode
    // intermediate blob will be recycled when enabled
    // enabled by default
    bool lightmode;

    bool use_reserved_m0;

    // enable subgroup in shader
    bool use_subgroup_ops;

    bool use_reserved_0;

    // thread count
    // default value is the one returned by get_cpu_count()
    int num_threads;

    // blob memory allocator
    Allocator* blob_allocator;

    // workspace memory allocator
    Allocator* workspace_allocator;

    // kv cache memory allocator
    Allocator* kvcache_allocator;

    // maximum kv cache sequence length hint
    int kvcache_max_seqlen_hint;

#if NCNN_VULKAN
    // blob memory allocator
    VkAllocator* blob_vkallocator;

    // workspace memory allocator
    VkAllocator* workspace_vkallocator;

    // staging memory allocator
    VkAllocator* staging_vkallocator;

    // kv cache memory allocator
    VkAllocator* kvcache_vkallocator;

    // disk weight resident limits; both zero disable resident placement
    size_t weight_device_memory_limit;
    size_t weight_host_memory_limit;

    // pipeline cache
    PipelineCache* pipeline_cache;
#endif // NCNN_VULKAN

    // the time openmp threads busy-wait for more work before going to sleep
    // default value is 20ms to keep the cores enabled
    // without too much extra power consumption afterwards
    int openmp_blocktime;

    // enable winograd convolution optimization
    // improve convolution 3x3 stride1 performance, may consume more memory
    // changes should be applied before loading network structure and weight
    // enabled by default
    bool use_winograd_convolution;

    // enable sgemm convolution optimization
    // improve convolution 1x1 stride1 performance, may consume more memory
    // changes should be applied before loading network structure and weight
    // enabled by default
    bool use_sgemm_convolution;

    // enable quantized int8 inference
    // use low-precision int8 path for quantized model
    // changes should be applied before loading network structure and weight
    // enabled by default
    bool use_int8_inference;

    // enable vulkan compute
    bool use_vulkan_compute;

    // enable bf16 data type for storage
    // improve most operator performance on all arm devices, may consume more memory
    bool use_bf16_storage;

    // enable options for gpu inference
    bool use_fp16_packed;
    bool use_fp16_storage;
    bool use_fp16_arithmetic;
    bool use_int8_packed;
    bool use_int8_storage;
    bool use_int8_arithmetic;

    // enable simd-friendly packed memory layout
    // improve all operator performance on all arm devices, will consume more memory
    // changes should be applied before loading network structure and weight
    // enabled by default
    bool use_packing_layout;

    // the vulkan device
    int vulkan_device_index;

    // enable options for gpu inference
    bool use_bf16_packed;

    bool use_tensor_storage;

    bool use_weights_in_disk;
    bool use_weights_in_host_memory;

    // enable DAZ(Denormals-Are-Zero) and FTZ(Flush-To-Zero)
    // default value is 3
    // 0 = DAZ OFF, FTZ OFF
    // 1 = DAZ ON , FTZ OFF
    // 2 = DAZ OFF, FTZ ON
    // 3 = DAZ ON,  FTZ ON
    unsigned char flush_denormals;

    bool use_reserved_2f;
    bool use_reserved_3f;
    bool use_mapped_model_loading;

    bool use_local_pool_allocator;

    // enable local memory optimization for gpu inference
    bool use_shader_local_memory;

    // enable cooperative matrix optimization for gpu inference
    bool use_cooperative_matrix;

    // more fine-grained control of winograd convolution
    bool use_winograd23_convolution;
    bool use_winograd43_convolution;
    bool use_winograd63_convolution;

    // this option is turned on for A53/A55 automatically
    // but you can force this on/off if you wish
    bool use_a53_a55_optimized_kernel;

    // enable options for shared variables in gpu shader
    bool use_fp16_uniform;
    bool use_int8_uniform;

    // enable int16 layout options for vulkan int8 shader intermediate data
    bool use_int16_packed;
    bool use_int16_storage;

    // preferred method for fp32 inputs when use_cooperative_matrix is enabled
    // false = split fp16 (default)
    //         store the leading part and the residual scaled by 2048 in fp16
    //         retain about 22 significant bits of the input within the fp16 range
    //         compute 3 products per tile, omitting the product of the two residuals
    // true  = 3xbf16
    //         round the input and two successive residuals to bf16
    //         retain up to 24 significant bits of the input over nearly the fp32 range
    //         compute the 6 leading products per tile out of 9
    // both methods accumulate in fp32 and may round differently from native fp32
    // if the preferred method is unavailable, try the other method
    // fall back to regular fp32 if neither method is supported
    bool use_fp32_cooperative_matrix_bf16;
};

} // namespace ncnn

#endif // NCNN_OPTION_H
