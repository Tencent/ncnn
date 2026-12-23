// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"
#include "gpu.h"
#include "mat.h"
#include "testutil.h"

static int test_command_upload_download(const ncnn::Mat& a)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_allocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = blob_allocator;
    opt.staging_vkallocator = staging_allocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;

    ncnn::Mat c;
    {
        ncnn::VkCompute cmd(vkdev);

        ncnn::VkMat b;
        cmd.record_upload(a, b, opt);
        cmd.record_download(b, c, opt);

        cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (CompareMat(a, c, 0.001) != 0)
    {
        fprintf(stderr, "test_command_upload_download image failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
        return -1;
    }

    return 0;
}

static int test_command_clone(const ncnn::Mat& a)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    ncnn::VkBlobAllocator reuse_allocator(vkdev, 0);

    ncnn::VkAllocator* blob_allocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = blob_allocator;
    opt.staging_vkallocator = staging_allocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;

    ncnn::Option opt_reuse = opt;
    opt_reuse.blob_vkallocator = &reuse_allocator;
    ncnn::Mat new_data = a.clone();
    new_data.fill(7.f);
    ncnn::Mat new_result;
    bool reused = false;

    const bool support_image_storage = vkdev->info.support_image_storage();

    ncnn::Mat d;
    ncnn::Mat e;
    {
        ncnn::VkCompute cmd(vkdev);

        ncnn::VkMat b1;
        ncnn::VkMat b2;
        ncnn::VkImageMat b3;
        ncnn::VkImageMat c1;
        ncnn::VkImageMat c2;
        ncnn::VkMat c3;
        ncnn::VkMat source;
        ncnn::VkMat prime;
        // Leave source transfer-read before recording the old destination's last read.
        cmd.record_clone(new_data, source, opt);
        cmd.record_clone(source, prime, opt);
        cmd.record_clone(a, b1, opt_reuse);
        cmd.record_clone(b1, b2, opt);

        const VkBuffer buffer = b1.buffer();
        const size_t offset = b1.buffer_offset();
        b1.release();
        cmd.record_clone(source, b1, opt_reuse);
        reused = b1.buffer() == buffer && b1.buffer_offset() == offset;

        if (support_image_storage)
        {
            cmd.record_clone(a, c1, opt);
            cmd.record_clone(b2, b3, opt);
            cmd.record_clone(c1, c2, opt);
            cmd.record_clone(b3, d, opt);
            cmd.record_clone(c2, c3, opt);
            cmd.record_clone(c3, e, opt);
        }
        else
        {
            cmd.record_clone(b2, d, opt);
        }

        cmd.record_clone(b1, new_result, opt);
        cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (!reused || CompareMat(a, d, 0.001) != 0 || CompareMat(new_data, new_result, 0.001) != 0)
    {
        fprintf(stderr, "test_command_clone buffer failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
        return -1;
    }

    if (support_image_storage && CompareMat(a, e, 0.001) != 0)
    {
        fprintf(stderr, "test_command_clone image failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
        return -1;
    }

    return 0;
}

static int test_command_transfer(const ncnn::Mat& a)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_allocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = blob_allocator;
    opt.staging_vkallocator = staging_allocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;

    ncnn::Mat c;
    {
        ncnn::VkTransfer cmd1(vkdev);

        ncnn::VkMat b;
        cmd1.record_upload(a, b, opt, false);

        cmd1.submit_and_wait();

        ncnn::VkCompute cmd2(vkdev);

        cmd2.record_download(b, c, opt);

        cmd2.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (CompareMat(a, c, 0.001) != 0)
    {
        fprintf(stderr, "test_command_transfer buffer failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
        return -1;
    }

    return 0;
}

// force staging uploads even on a unified memory device
class NonMappableUploadAllocator : public ncnn::VkBlobAllocator
{
public:
    NonMappableUploadAllocator(const ncnn::VulkanDevice* vkdev, bool _use_device_address)
        : ncnn::VkBlobAllocator(vkdev), use_device_address(_use_device_address)
    {
    }

    using ncnn::VkBlobAllocator::fastMalloc;

    virtual ncnn::VkBufferMemory* fastMalloc(size_t size)
    {
        ncnn::VkBufferMemory* ptr = ncnn::VkBlobAllocator::fastMalloc(size);
        if (ptr)
        {
            ptr->mapped_ptr = 0;
            if (!use_device_address)
                ptr->device_address = 0;
        }
        return ptr;
    }

private:
    bool use_device_address;
};

static int test_command_batched_transfer(bool use_device_address)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    NonMappableUploadAllocator upload_allocator(vkdev, use_device_address);
    ncnn::VkBlobAllocator blob_allocator(vkdev);
    ncnn::VkStagingAllocator staging_allocator(vkdev);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = &upload_allocator;
    opt.staging_vkallocator = &staging_allocator;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    const int count = 6;
    ncnn::Mat a[count] = {RandomMat(32), RandomMat(64), RandomMat(128), RandomMat(16, 8), RandomMat(12, 12), RandomMat(7, 9, 5)};
    ncnn::VkMat b[count];
    ncnn::Mat c[count];

    {
        ncnn::VkTransfer cmd(vkdev);
        for (int i = 0; i < count; i++)
            cmd.record_upload(a[i], b[i], opt, false);

        int ret = cmd.submit_and_wait();
        if (ret != 0)
        {
            fprintf(stderr, "test_command_batched_transfer upload failed ret=%d use_device_address=%d\n", ret, use_device_address);
            return -1;
        }
    }

    opt.blob_vkallocator = &blob_allocator;
    {
        ncnn::VkCompute cmd(vkdev);
        for (int i = 0; i < count; i++)
            cmd.record_download(b[i], c[i], opt);

        int ret = cmd.submit_and_wait();
        if (ret != 0)
        {
            fprintf(stderr, "test_command_batched_transfer download failed ret=%d use_device_address=%d\n", ret, use_device_address);
            return -1;
        }
    }

    for (int i = 0; i < count; i++)
    {
        if (CompareMat(a[i], c[i], 0.001) != 0)
        {
            fprintf(stderr, "test_command_batched_transfer failed use_device_address=%d i=%d a.dims=%d a=(%d %d %d)\n", use_device_address, i, a[i].dims, a[i].w, a[i].h, a[i].c);
            return -1;
        }
    }

    return 0;
}

static int test_command_batched_clone()
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_allocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = blob_allocator;
    opt.staging_vkallocator = staging_allocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;

    // allocate fresh destinations without intervening buffer barriers
    ncnn::VkBlobAllocator clone_allocator(vkdev, 0);
    ncnn::Option opt_clone = opt;
    opt_clone.blob_vkallocator = &clone_allocator;

    const int count = 4;
    ncnn::Mat a[count] = {RandomMat(32), RandomMat(64), RandomMat(16, 8), RandomMat(7, 9, 5)};
    ncnn::Mat e[count];
    int ret;
    {
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat b[count];
        ncnn::VkMat prime[count];
        ncnn::VkMat d[count];

        for (int i = 0; i < count; i++)
            cmd.record_upload(a[i], b[i], opt);

        // put all sources in transfer-read state
        for (int i = 0; i < count; i++)
            cmd.record_clone(b[i], prime[i], opt);

        for (int i = 0; i < count; i++)
            cmd.record_clone(b[i], d[i], opt_clone);

        for (int i = 0; i < count; i++)
            cmd.record_download(d[i], e[i], opt);

        ret = cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (ret != 0)
    {
        fprintf(stderr, "test_command_batched_clone failed ret=%d\n", ret);
        return -1;
    }

    for (int i = 0; i < count; i++)
    {
        if (CompareMat(a[i], e[i], 0.001) != 0)
        {
            fprintf(stderr, "test_command_batched_clone failed i=%d a.dims=%d a=(%d %d %d)\n", i, a[i].dims, a[i].w, a[i].h, a[i].c);
            return -1;
        }
    }

    return 0;
}

static int test_command_clone_buffer_reuse(const ncnn::Mat& a)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    ncnn::VkBlobAllocator reuse_allocator(vkdev, 0);

    ncnn::VkAllocator* blob_allocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = blob_allocator;
    opt.staging_vkallocator = staging_allocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
    if (!vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
    if (!vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;

    ncnn::Option opt_reuse = opt;
    opt_reuse.blob_vkallocator = &reuse_allocator;

    ncnn::Mat new_data = a.clone();
    new_data.fill(7.f);

    const int count = 4;
    ncnn::Mat d;
    ncnn::Mat e;
    ncnn::Mat f;
    bool reused;
    int ret;
    {
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat source;
        ncnn::VkMat new_source;
        ncnn::VkMat prime;
        ncnn::VkMat b[count];
        ncnn::VkMat c[count];

        cmd.record_clone(a, source, opt);
        cmd.record_clone(new_data, new_source, opt);

        // only the reused destination needs a barrier between groups
        cmd.record_clone(new_source, prime, opt);

        for (int i = 0; i < count; i++)
            cmd.record_clone(source, b[i], opt_reuse);

        const VkBuffer buffer = b[0].buffer();
        const size_t offset = b[0].buffer_offset();
        b[0].release();

        for (int i = 0; i < count; i++)
            cmd.record_clone(new_source, c[i], opt_reuse);

        reused = c[0].buffer() == buffer && c[0].buffer_offset() == offset;

        cmd.record_download(b[count - 1], d, opt);
        cmd.record_download(c[0], e, opt);
        cmd.record_download(c[count - 1], f, opt);

        ret = cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (ret != 0 || !reused)
    {
        fprintf(stderr, "test_command_clone_buffer_reuse failed ret=%d reused=%d a.dims=%d a=(%d %d %d)\n", ret, reused, a.dims, a.w, a.h, a.c);
        return -1;
    }

    if (CompareMat(a, d, 0.001) != 0 || CompareMat(new_data, e, 0.001) != 0 || CompareMat(new_data, f, 0.001) != 0)
    {
        fprintf(stderr, "test_command_clone_buffer_reuse failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
        return -1;
    }

    return 0;
}

static int test_command_clone_buffer_to_image(const ncnn::Mat& a)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    if (!vkdev->info.support_image_storage())
        return 0;

    ncnn::VkAllocator* blob_allocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.blob_vkallocator = blob_allocator;
    opt.staging_vkallocator = staging_allocator;

    // copy unaligned fp32 planes one channel at a time
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    ncnn::Mat e[2];
    int ret;
    {
        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat b[2];
        ncnn::VkImageMat c[2];
        ncnn::VkMat d[2];

        for (int i = 0; i < 2; i++)
        {
            cmd.record_clone(a, b[i], opt);
            cmd.record_clone(b[i], c[i], opt);
            cmd.record_clone(c[i], d[i], opt);
            cmd.record_download(d[i], e[i], opt);
        }

        ret = cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (ret != 0 || CompareMat(a, e[0], 0.001) != 0 || CompareMat(a, e[1], 0.001) != 0)
    {
        fprintf(stderr, "test_command_clone_buffer_to_image failed ret=%d a.dims=%d a=(%d %d %d)\n", ret, a.dims, a.w, a.h, a.c);
        return -1;
    }

    return 0;
}

static int test_command_0()
{
    return 0
           || test_command_upload_download(RandomMat(5, 7, 24))
           || test_command_upload_download(RandomMat(7, 9, 12))
           || test_command_upload_download(RandomMat(3, 5, 13))
           || test_command_upload_download(RandomMat(15, 24))
           || test_command_upload_download(RandomMat(19, 12))
           || test_command_upload_download(RandomMat(17, 15))
           || test_command_upload_download(RandomMat(128))
           || test_command_upload_download(RandomMat(124))
           || test_command_upload_download(RandomMat(127));
}

static int test_command_1()
{
    return 0
           || test_command_clone(RandomMat(5, 7, 24))
           || test_command_clone(RandomMat(7, 9, 12))
           || test_command_clone(RandomMat(3, 5, 13))
           || test_command_clone(RandomMat(15, 24))
           || test_command_clone(RandomMat(19, 12))
           || test_command_clone(RandomMat(17, 15))
           || test_command_clone(RandomMat(128))
           || test_command_clone(RandomMat(124))
           || test_command_clone(RandomMat(127))
           || test_command_batched_clone()
           || test_command_clone_buffer_reuse(RandomMat(12, 12))
           || test_command_clone_buffer_to_image(RandomMat(3, 5, 13))
           || test_command_clone_buffer_to_image(RandomMat(5, 3, 8));
}

static int test_command_2()
{
    return 0
           || test_command_transfer(RandomMat(5, 7, 24))
           || test_command_transfer(RandomMat(7, 9, 12))
           || test_command_transfer(RandomMat(3, 5, 13))
           || test_command_transfer(RandomMat(15, 24))
           || test_command_transfer(RandomMat(19, 12))
           || test_command_transfer(RandomMat(17, 15))
           || test_command_transfer(RandomMat(128))
           || test_command_transfer(RandomMat(124))
           || test_command_transfer(RandomMat(127))
           || test_command_batched_transfer(true)
           || test_command_batched_transfer(false);
}

int main()
{
    SRAND(7767517);

    return test_command_0() || test_command_1() || test_command_2();
}
