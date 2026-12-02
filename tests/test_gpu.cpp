// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "allocator.h"
#include "gpu.h"
#include "testutil.h"

#include <stdio.h>
#include <string.h>

static int test_compile_spirv_module(const char* source, int expected, int comp_data_size = -1)
{
    const int source_size = strlen(source);
    char* comp_data = new char[source_size];
    memcpy(comp_data, source, source_size);

    if (comp_data_size == -1)
        comp_data_size = source_size;

    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;

    std::vector<uint32_t> spirv;
    int ret = ncnn::compile_spirv_module(comp_data, comp_data_size, opt, spirv);
    delete[] comp_data;

    if (ret != expected)
    {
        fprintf(stderr, "test_compile_spirv_module failed ret=%d expected=%d comp_data_size=%d source=%s\n", ret, expected, comp_data_size, source);
        return -1;
    }

    return 0;
}

static int test_compile_spirv_module_0()
{
    return 0
           || test_compile_spirv_module("#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}", 0)
           || test_compile_spirv_module("#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}\n", 0)
           || test_compile_spirv_module("#version 450\r\nlayout(local_size_x = 1) in;\r\nvoid main() {}", 0)
           || test_compile_spirv_module("#version 450\rlayout(local_size_x = 1) in;\rvoid main() {}", 0)
           || test_compile_spirv_module("// leading comment\n#version\t450\n \t\r\nlayout(local_size_x = 1) in;\nvoid main() {}", 0)
           || test_compile_spirv_module("#version 450\n", 0)
           || test_compile_spirv_module("#version 450\n \t\r\n", 0)
           || test_compile_spirv_module("#version 450\n   #error outside source", 0, 13);
}

static int test_compile_spirv_module_1()
{
    return 0
           || test_compile_spirv_module("", -1)
           || test_compile_spirv_module("#version", -1)
           || test_compile_spirv_module("#version \t", -1)
           || test_compile_spirv_module("#version +", -1)
           || test_compile_spirv_module("#version nope\n", -1)
           || test_compile_spirv_module("void main() {}", -1)
           || test_compile_spirv_module("x#version 450\n", -1)
           || test_compile_spirv_module("#version 450\n#error test", -1)
           || test_compile_spirv_module("#version 450\n#error test\n", -1);
}

static int test_compile_spirv_module_opt(const char* source, const ncnn::Option& opt)
{
    const int source_size = strlen(source);
    char* comp_data = new char[source_size];
    memcpy(comp_data, source, source_size);

    std::vector<uint32_t> spirv;
    int ret = ncnn::compile_spirv_module(comp_data, source_size, opt, spirv);
    delete[] comp_data;

    if (ret != 0)
    {
        fprintf(stderr, "test_compile_spirv_module_opt failed ret=%d fp16_storage=%d fp16_arithmetic=%d source=%s\n", ret, opt.use_fp16_storage ? 1 : 0, opt.use_fp16_arithmetic ? 1 : 0, source);
        return -1;
    }

    return 0;
}

static int test_compile_spirv_module_2()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    // the helper macros of src/ncnn_glsl_ext.comp must compile in a real shader
    // afp_fma, ncnn_assume, ncnn_expect and the NCNN_USE_ opt-in guards
    const char* source = "#version 450\n"
                         "layout(local_size_x = 1) in;\n"
                         "layout(binding = 0) writeonly buffer buf { float data[]; };\n"
                         "void main()\n"
                         "{\n"
                         "    uint idx = gl_GlobalInvocationID.x;\n"
                         "    ncnn_assume(idx >= 0u);\n"
                         "    ncnn_expect(idx == 0u, false);\n"
                         "    afp v = afp_fma(afp(1.f), afp(2.f), afp(3.f));\n"
                         "#if NCNN_USE_SUBGROUP_PARTITIONED\n"
                         "    v = v + afp(1.f);\n"
                         "#endif\n"
                         "#if NCNN_USE_SPLIT_BARRIER\n"
                         "    v = v + afp(2.f);\n"
                         "#endif\n"
                         "#if NCNN_USE_LONG_VECTOR\n"
                         "    v = v + afp(3.f);\n"
                         "#endif\n"
                         "    data[idx] = float(v);\n"
                         "}\n";

    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;

    if (test_compile_spirv_module_opt(source, opt) != 0)
        return -1;

    if (vkdev->info.support_fp16_arithmetic())
    {
        ncnn::Option opt_fp16 = opt;
        opt_fp16.use_fp16_storage = true;
        opt_fp16.use_fp16_arithmetic = true;

        if (test_compile_spirv_module_opt(source, opt_fp16) != 0)
            return -1;
    }

    return 0;
}

#if defined(NDEBUG) && !(defined(ENABLE_VALIDATION_LAYER) && ENABLE_VALIDATION_LAYER)
static size_t test_least_common_multiple(size_t a, size_t b)
{
    if (a == 0 || b == 0)
        return 0;

    if (a == b)
        return a;

    if (a > b)
        return test_least_common_multiple(b, a);

    size_t lcm = b;
    while (lcm % a != 0)
    {
        lcm += b;
    }

    return lcm;
}
#endif // defined(NDEBUG) && !(defined(ENABLE_VALIDATION_LAYER) && ENABLE_VALIDATION_LAYER)

static int test_robustness2_release_disablement()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

#if defined(NDEBUG) && !(defined(ENABLE_VALIDATION_LAYER) && ENABLE_VALIDATION_LAYER)
    // robustness2 is a debug-only safety net, release builds shall not enable it
    if (vkdev->info.support_VK_KHR_robustness2() != 0 || vkdev->info.support_VK_EXT_robustness2() != 0)
    {
        fprintf(stderr, "test_robustness2_release_disablement extension failed khr=%d ext=%d\n", vkdev->info.support_VK_KHR_robustness2(), vkdev->info.support_VK_EXT_robustness2());
        return -1;
    }

    const VkPhysicalDeviceRobustness2FeaturesKHR& features = vkdev->info.queryRobustness2Features();
    if (features.robustBufferAccess2 != 0 || features.robustImageAccess2 != 0 || features.nullDescriptor != 0)
    {
        fprintf(stderr, "test_robustness2_release_disablement features failed %d %d %d\n", (int)features.robustBufferAccess2, (int)features.robustImageAccess2, (int)features.nullDescriptor);
        return -1;
    }

    const VkPhysicalDeviceRobustness2PropertiesKHR& properties = vkdev->info.queryRobustness2Properties();
    if (properties.robustStorageBufferAccessSizeAlignment != 0)
    {
        fprintf(stderr, "test_robustness2_release_disablement properties failed %lu\n", (unsigned long)properties.robustStorageBufferAccessSizeAlignment);
        return -1;
    }

    // the allocator buffer offset alignment, see VkBlobAllocator / VkWeightAllocator constructor
    size_t expected_align = vkdev->info.buffer_offset_alignment();
    if (vkdev->info.type() == 1)
    {
        // integrated gpu, least common multiple for memory_map_alignment and buffer_offset_alignment and non_coherent_atom_size
        expected_align = test_least_common_multiple(test_least_common_multiple(expected_align, vkdev->info.memory_map_alignment()), vkdev->info.non_coherent_atom_size());
    }

    const size_t expected_offset = ncnn::alignSize(16, (int)expected_align);

    {
        ncnn::VkBlobAllocator blob_alloc(vkdev, 65536);

        ncnn::VkBufferMemory* blob1 = blob_alloc.fastMalloc(16);
        ncnn::VkBufferMemory* blob2 = blob_alloc.fastMalloc(16);
        if (!blob1 || !blob2)
        {
            fprintf(stderr, "test_robustness2_release_disablement blob malloc failed %d %d\n", blob1 ? 1 : 0, blob2 ? 1 : 0);
            if (blob1)
                blob_alloc.fastFree(blob1);
            if (blob2)
                blob_alloc.fastFree(blob2);
            return -1;
        }

        const bool blob_same_buffer = blob1->buffer == blob2->buffer;
        const size_t blob_offset_delta = blob2->offset - blob1->offset;
        blob_alloc.fastFree(blob1);
        blob_alloc.fastFree(blob2);

        if (blob_same_buffer && blob_offset_delta != expected_offset)
        {
            fprintf(stderr, "test_robustness2_release_disablement blob alignment failed expected=%lu got=%lu\n", (unsigned long)expected_offset, (unsigned long)blob_offset_delta);
            return -1;
        }
    }

    {
        ncnn::VkWeightAllocator weight_alloc(vkdev, false, 65536);

        ncnn::VkBufferMemory* weight1 = weight_alloc.fastMalloc(16);
        ncnn::VkBufferMemory* weight2 = weight_alloc.fastMalloc(16);
        if (!weight1 || !weight2)
        {
            fprintf(stderr, "test_robustness2_release_disablement weight malloc failed %d %d\n", weight1 ? 1 : 0, weight2 ? 1 : 0);
            if (weight1)
                weight_alloc.fastFree(weight1);
            if (weight2)
                weight_alloc.fastFree(weight2);
            return -1;
        }

        const bool weight_same_buffer = weight1->buffer == weight2->buffer;
        const size_t weight_offset_delta = weight2->offset - weight1->offset;
        weight_alloc.fastFree(weight1);
        weight_alloc.fastFree(weight2);

        if (weight_same_buffer && weight_offset_delta != expected_offset)
        {
            fprintf(stderr, "test_robustness2_release_disablement weight alignment failed expected=%lu got=%lu\n", (unsigned long)expected_offset, (unsigned long)weight_offset_delta);
            return -1;
        }
    }
#endif // defined(NDEBUG) && !(defined(ENABLE_VALIDATION_LAYER) && ENABLE_VALIDATION_LAYER)

    // the new GpuInfo extension getters shall be callable and self-consistent
    if (vkdev->info.support_VK_KHR_copy_memory_indirect() && vkdev->info.support_VK_NV_copy_memory_indirect())
    {
        fprintf(stderr, "test_robustness2_release_disablement copy memory indirect conflict khr=%d nv=%d\n", vkdev->info.support_VK_KHR_copy_memory_indirect(), vkdev->info.support_VK_NV_copy_memory_indirect());
        return -1;
    }

    if (vkdev->info.support_VK_EXT_shader_subgroup_partitioned() && vkdev->info.support_VK_NV_shader_subgroup_partitioned())
    {
        fprintf(stderr, "test_robustness2_release_disablement subgroup partitioned conflict ext=%d nv=%d\n", vkdev->info.support_VK_EXT_shader_subgroup_partitioned(), vkdev->info.support_VK_NV_shader_subgroup_partitioned());
        return -1;
    }

    const VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR& copy_memory_indirect_features = vkdev->info.queryCopyMemoryIndirectFeatures();
    if (!vkdev->info.support_VK_KHR_copy_memory_indirect() && copy_memory_indirect_features.indirectMemoryCopy)
    {
        fprintf(stderr, "test_robustness2_release_disablement copy memory indirect feature leaked\n");
        return -1;
    }

    const VkPhysicalDeviceCopyMemoryIndirectFeaturesNV& copy_memory_indirect_features_nv = vkdev->info.queryCopyMemoryIndirectFeaturesNV();
    if (!vkdev->info.support_VK_NV_copy_memory_indirect() && copy_memory_indirect_features_nv.indirectCopy)
    {
        fprintf(stderr, "test_robustness2_release_disablement nv copy memory indirect feature leaked\n");
        return -1;
    }

    const VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT& subgroup_partitioned_features = vkdev->info.queryShaderSubgroupPartitionedFeatures();
    if (!vkdev->info.support_VK_EXT_shader_subgroup_partitioned() && subgroup_partitioned_features.shaderSubgroupPartitioned)
    {
        fprintf(stderr, "test_robustness2_release_disablement subgroup partitioned feature leaked\n");
        return -1;
    }

    const VkPhysicalDeviceShaderFmaFeaturesKHR& shader_fma_features = vkdev->info.queryShaderFmaFeatures();
    if (!vkdev->info.support_VK_KHR_shader_fma() && (shader_fma_features.shaderFmaFloat16 || shader_fma_features.shaderFmaFloat32 || shader_fma_features.shaderFmaFloat64))
    {
        fprintf(stderr, "test_robustness2_release_disablement shader fma feature leaked\n");
        return -1;
    }

    const VkPhysicalDeviceShaderSplitBarrierFeaturesEXT& shader_split_barrier_features = vkdev->info.queryShaderSplitBarrierFeatures();
    if (!vkdev->info.support_VK_EXT_shader_split_barrier() && shader_split_barrier_features.shaderSplitBarrier)
    {
        fprintf(stderr, "test_robustness2_release_disablement shader split barrier feature leaked\n");
        return -1;
    }

    const VkPhysicalDeviceShaderLongVectorFeaturesEXT& shader_long_vector_features = vkdev->info.queryShaderLongVectorFeatures();
    if (!vkdev->info.support_VK_EXT_shader_long_vector() && shader_long_vector_features.longVector)
    {
        fprintf(stderr, "test_robustness2_release_disablement shader long vector feature leaked\n");
        return -1;
    }

    // the remaining new getters shall be callable
    const VkPhysicalDeviceSynchronization2FeaturesKHR& synchronization2_features = vkdev->info.querySynchronization2Features();
    const VkPhysicalDeviceShaderExpectAssumeFeaturesKHR& shader_expect_assume_features = vkdev->info.queryShaderExpectAssumeFeatures();
    const VkPhysicalDeviceBufferDeviceAddressFeaturesKHR& buffer_device_address_features = vkdev->info.queryBufferDeviceAddressFeatures();
    const VkPhysicalDeviceCopyMemoryIndirectPropertiesKHR& copy_memory_indirect_properties = vkdev->info.queryCopyMemoryIndirectProperties();
    const VkPhysicalDeviceShaderSplitBarrierPropertiesEXT& shader_split_barrier_properties = vkdev->info.queryShaderSplitBarrierProperties();
    const VkPhysicalDeviceShaderLongVectorPropertiesEXT& shader_long_vector_properties = vkdev->info.queryShaderLongVectorProperties();
    (void)synchronization2_features;
    (void)shader_expect_assume_features;
    (void)buffer_device_address_features;
    (void)copy_memory_indirect_properties;
    (void)shader_split_barrier_properties;
    (void)shader_long_vector_properties;

    return 0;
}

int main()
{
    SRAND(7767517);

    if (ncnn::get_gpu_count() == 0)
        return 0;

    return 0
           || test_compile_spirv_module_0()
           || test_compile_spirv_module_1()
           || test_compile_spirv_module_2()
           || test_robustness2_release_disablement();
}
