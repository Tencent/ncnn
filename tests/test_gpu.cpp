// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gpu.h"
#include "testutil.h"

#include <stdio.h>
#include <string.h>

static int test_compile_spirv_module(const char* source, int expected, int comp_data_size = -1, bool fp16 = false)
{
    const int source_size = strlen(source);
    char* comp_data = new char[source_size];
    memcpy(comp_data, source, source_size);

    if (comp_data_size == -1)
        comp_data_size = source_size;

    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = fp16;
    opt.use_fp16_arithmetic = fp16;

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

static int test_compile_shader_subgroup_partitioned()
{
    const char* source = "#version 450\n"
                         "layout(local_size_x = 1) in;\n"
                         "layout(binding = 0) writeonly buffer buf { float data[]; };\n"
                         "void main()\n"
                         "{\n"
                         "    uint idx = gl_GlobalInvocationID.x;\n"
                         "    afp v = afp(1.f);\n"
                         "#if NCNN_USE_SUBGROUP_PARTITIONED\n"
                         "    v = v + afp(1.f);\n"
                         "#endif\n"
                         "    data[idx] = float(v);\n"
                         "}\n";

    if (test_compile_spirv_module(source, 0) != 0)
        return -1;

    if (ncnn::get_gpu_device()->info.support_fp16_arithmetic())
        return test_compile_spirv_module(source, 0, -1, true);

    return 0;
}

static int test_shader_subgroup_partitioned()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    if (vkdev->info.support_VK_EXT_shader_subgroup_partitioned() && vkdev->info.support_VK_NV_shader_subgroup_partitioned())
    {
        fprintf(stderr, "test_shader_subgroup_partitioned subgroup partitioned conflict ext=%d nv=%d\n", vkdev->info.support_VK_EXT_shader_subgroup_partitioned(), vkdev->info.support_VK_NV_shader_subgroup_partitioned());
        return -1;
    }

    const VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT& subgroup_partitioned_features = vkdev->info.queryShaderSubgroupPartitionedFeatures();
    if (!vkdev->info.support_VK_EXT_shader_subgroup_partitioned() && subgroup_partitioned_features.shaderSubgroupPartitioned)
    {
        fprintf(stderr, "test_shader_subgroup_partitioned subgroup partitioned feature leaked\n");
        return -1;
    }

    return 0;
}

int main()
{
    SRAND(7767517);

    if (ncnn::get_gpu_count() == 0)
        return 0;

    return 0
           || test_shader_subgroup_partitioned()
           || test_compile_spirv_module_0()
           || test_compile_spirv_module_1()
           || test_compile_shader_subgroup_partitioned();
}
