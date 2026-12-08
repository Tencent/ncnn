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
           || test_command_clone(RandomMat(127));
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
           || test_command_transfer(RandomMat(127));
}

static int test_command_batched_transfer()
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

    // all sizes are 4-byte aligned so the whole upload batch is indirect copy eligible
    std::vector<ncnn::Mat> srcs;
    srcs.push_back(RandomMat(32));
    srcs.push_back(RandomMat(64));
    srcs.push_back(RandomMat(128));
    srcs.push_back(RandomMat(16, 8));
    srcs.push_back(RandomMat(12, 12));
    srcs.push_back(RandomMat(7, 9, 5));

    const int batch_count = (int)srcs.size();

    std::vector<ncnn::VkMat> blobs(srcs.size());
    std::vector<ncnn::Mat> results(srcs.size());

    {
        // one single transfer records all six uploads
        ncnn::VkTransfer cmd1(vkdev);

        for (int i = 0; i < batch_count; i++)
        {
            cmd1.record_upload(srcs[i], blobs[i], opt, false);
        }

        cmd1.submit_and_wait();

        ncnn::VkCompute cmd2(vkdev);

        for (int i = 0; i < batch_count; i++)
        {
            cmd2.record_download(blobs[i], results[i], opt);
        }

        cmd2.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    for (int i = 0; i < batch_count; i++)
    {
        if (CompareMat(srcs[i], results[i], 0.001) != 0)
        {
            fprintf(stderr, "test_command_batched_transfer failed i=%d a.dims=%d a=(%d %d %d)\n", i, srcs[i].dims, srcs[i].w, srcs[i].h, srcs[i].c);
            return -1;
        }
    }

    return 0;
}

static int test_command_batched_transfer_unaligned()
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

    // RandomS8Mat(3) is a 3-byte tensor, its copy size is not a multiple of 4
    // and the whole batch shall fall back to the direct copy path cleanly
    std::vector<ncnn::Mat> srcs;
    srcs.push_back(RandomMat(32));
    srcs.push_back(RandomMat(16, 8));
    srcs.push_back(RandomS8Mat(3));
    srcs.push_back(RandomMat(64));
    srcs.push_back(RandomMat(12, 12));

    const int batch_count = (int)srcs.size();

    std::vector<ncnn::VkMat> blobs(srcs.size());
    std::vector<ncnn::Mat> results(srcs.size());

    {
        ncnn::VkTransfer cmd1(vkdev);

        for (int i = 0; i < batch_count; i++)
        {
            cmd1.record_upload(srcs[i], blobs[i], opt, false);
        }

        cmd1.submit_and_wait();

        ncnn::VkCompute cmd2(vkdev);

        for (int i = 0; i < batch_count; i++)
        {
            cmd2.record_download(blobs[i], results[i], opt);
        }

        cmd2.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    for (int i = 0; i < batch_count; i++)
    {
        if (CompareMat(srcs[i], results[i], 0.001) != 0)
        {
            fprintf(stderr, "test_command_batched_transfer_unaligned failed i=%d a.dims=%d a=(%d %d %d)\n", i, srcs[i].dims, srcs[i].w, srcs[i].h, srcs[i].c);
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

    std::vector<ncnn::Mat> srcs;
    srcs.push_back(RandomMat(32));
    srcs.push_back(RandomMat(64));
    srcs.push_back(RandomMat(128));
    srcs.push_back(RandomMat(16, 8));
    srcs.push_back(RandomMat(12, 12));
    srcs.push_back(RandomMat(7, 9, 5));

    const int batch_count = (int)srcs.size();

    std::vector<ncnn::VkMat> stage(srcs.size());
    std::vector<ncnn::VkMat> first(srcs.size());
    std::vector<ncnn::VkMat> second(srcs.size());
    std::vector<ncnn::Mat> results(srcs.size());

    {
        ncnn::VkCompute cmd(vkdev);

        for (int i = 0; i < batch_count; i++)
        {
            cmd.record_upload(srcs[i], stage[i], opt);
        }

        // first indirect copy batch
        for (int i = 0; i < batch_count; i++)
        {
            cmd.record_clone(stage[i], first[i], opt);
        }

        // second indirect copy batch inside the same command buffer
        for (int i = 0; i < batch_count; i++)
        {
            cmd.record_clone(first[i], second[i], opt);
        }

        for (int i = 0; i < batch_count; i++)
        {
            cmd.record_download(second[i], results[i], opt);
        }

        cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    for (int i = 0; i < batch_count; i++)
    {
        if (CompareMat(srcs[i], results[i], 0.001) != 0)
        {
            fprintf(stderr, "test_command_batched_clone failed i=%d a.dims=%d a=(%d %d %d)\n", i, srcs[i].dims, srcs[i].w, srcs[i].h, srcs[i].c);
            return -1;
        }
    }

    return 0;
}

static int test_command_clone_buffer_reuse()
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

    const ncnn::Mat a = RandomMat(12, 12);

    ncnn::Mat d;
    ncnn::Mat e;
    ncnn::Mat f;
    bool reused = false;

    {
        ncnn::VkCompute cmd(vkdev);

        ncnn::VkMat source;
        ncnn::VkMat b1;
        ncnn::VkMat b2;
        ncnn::VkMat b3;
        ncnn::VkMat b4;
        ncnn::VkMat c1;
        ncnn::VkMat c2;
        ncnn::VkMat c3;
        ncnn::VkMat c4;

        cmd.record_clone(a, source, opt);

        // four consecutive clones with the reuse allocator
        cmd.record_clone(source, b1, opt_reuse);
        cmd.record_clone(source, b2, opt_reuse);
        cmd.record_clone(source, b3, opt_reuse);
        cmd.record_clone(source, b4, opt_reuse);

        const VkBuffer buffer = b1.buffer();
        const size_t offset = b1.buffer_offset();
        b1.release();

        // the freed buffer is immediately reused by another clone in the same command buffer
        cmd.record_clone(source, c1, opt_reuse);
        reused = c1.buffer() == buffer && c1.buffer_offset() == offset;

        // overlapping source and destination ranges make the indirect batch fall back
        cmd.record_clone(source, c2, opt_reuse);
        cmd.record_clone(source, c3, opt_reuse);
        cmd.record_clone(source, c4, opt_reuse);

        cmd.record_download(b4, d, opt);
        cmd.record_download(c1, e, opt);
        cmd.record_download(c4, f, opt);

        cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (!reused || CompareMat(a, d, 0.001) != 0 || CompareMat(a, e, 0.001) != 0 || CompareMat(a, f, 0.001) != 0)
    {
        fprintf(stderr, "test_command_clone_buffer_reuse failed reused=%d a.dims=%d a=(%d %d %d)\n", reused ? 1 : 0, a.dims, a.w, a.h, a.c);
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
    // keep fp32 storage so that dst.elemsize * dst.w * dst.h % 16 != 0
    // and dst.c >= 4, which is the multi-region buffer-to-image copy path
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    ncnn::Mat d;
    ncnn::Mat e;
    {
        ncnn::VkCompute cmd(vkdev);

        ncnn::VkMat b1;
        ncnn::VkImageMat c1;
        ncnn::VkMat f1;
        ncnn::VkMat b2;
        ncnn::VkImageMat c2;
        ncnn::VkMat f2;

        // Mat -> VkMat -> VkImageMat -> VkMat -> Mat
        cmd.record_clone(a, b1, opt);
        cmd.record_clone(b1, c1, opt);
        cmd.record_clone(c1, f1, opt);
        cmd.record_download(f1, d, opt);

        // the same round trip again in the same command buffer
        cmd.record_clone(a, b2, opt);
        cmd.record_clone(b2, c2, opt);
        cmd.record_clone(c2, f2, opt);
        cmd.record_download(f2, e, opt);

        cmd.submit_and_wait();
    }

    vkdev->reclaim_blob_allocator(blob_allocator);
    vkdev->reclaim_staging_allocator(staging_allocator);

    if (CompareMat(a, d, 0.001) != 0 || CompareMat(a, e, 0.001) != 0)
    {
        fprintf(stderr, "test_command_clone_buffer_to_image failed a.dims=%d a=(%d %d %d)\n", a.dims, a.w, a.h, a.c);
        return -1;
    }

    return 0;
}

static int test_command_3()
{
    return 0
           || test_command_batched_transfer()
           || test_command_batched_transfer_unaligned()
           || test_command_batched_clone()
           || test_command_clone_buffer_reuse()
           || test_command_clone_buffer_to_image(RandomMat(3, 5, 13))
           || test_command_clone_buffer_to_image(RandomMat(5, 3, 8));
}

int main()
{
    SRAND(7767517);

    return test_command_0() || test_command_1() || test_command_2() || test_command_3();
}
