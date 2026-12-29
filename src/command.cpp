// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"

#if NCNN_VULKAN

#include "command_reorder.h"
#include "option.h"
#include "pipeline.h"

namespace ncnn {

static inline bool is_deferred_buffer(const VkBufferMemory* memory)
{
    return memory && memory->storage_type != 0;
}

static ByteRange make_reorder_buffer_range(size_t offset, size_t size)
{
    uint64_t begin = (uint64_t)offset;
    uint64_t length = (uint64_t)size;
    uint64_t end = begin > UINT64_MAX - length ? UINT64_MAX : begin + length;
    return ByteRange(begin, end);
}

struct ReorderBufferUpdate
{
    VkBufferMemory* data;
    bool is_write;
    bool is_full_range;
};

struct ReorderBufferUpdateList
{
    ReorderBufferUpdate entries_stack[64];
    std::vector<ReorderBufferUpdate> entries_heap;
    int count;

    ReorderBufferUpdateList()
        : count(0)
    {
    }

    void add(VkBufferMemory* data, bool is_write, bool is_full_range)
    {
        ReorderBufferUpdate* entries = entries_heap.empty() ? entries_stack : entries_heap.data();
        for (int i = 0; i < count; i++)
        {
            if (entries[i].data == data)
            {
                if (is_write)
                    entries[i].is_write = true;
                if (is_full_range)
                    entries[i].is_full_range = true;
                return;
            }
        }

        ReorderBufferUpdate entry;
        entry.data = data;
        entry.is_write = is_write;
        entry.is_full_range = is_full_range;
        if (entries_heap.empty() && count < 64)
        {
            entries_stack[count++] = entry;
            return;
        }

        if (entries_heap.empty())
        {
#if !NCNN_SIMPLESTL
            entries_heap.reserve(128);
#endif
            for (int i = 0; i < count; i++)
                entries_heap.push_back(entries_stack[i]);
        }
        entries_heap.push_back(entry);
        count++;
    }

    const ReorderBufferUpdate& get(int index) const
    {
        return entries_heap.empty() ? entries_stack[index] : entries_heap[index];
    }
};

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
struct ReorderImportAhbInfo
{
    VkPipeline pipeline;
    VkPipelineLayout pipeline_layout;
    VkDescriptorSetLayout descriptorset_layout;
    VkDescriptorUpdateTemplateKHR descriptor_update_template;
    VkSampler sampler;
    uint32_t group_count_x;
    uint32_t group_count_y;
    uint32_t group_count_z;
};
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API

class VkComputeWeightAllocator : public VkBlobAllocator
{
public:
    explicit VkComputeWeightAllocator(const VulkanDevice* _vkdev)
        : VkBlobAllocator(_vkdev)
    {
    }

    using VkBlobAllocator::fastMalloc;

    virtual VkBufferMemory* fastMalloc(size_t size)
    {
        // mapped writes must not share a non-coherent atom with another allocation
        size_t alignment = std::max(vkdev->info.memory_map_alignment(), vkdev->info.non_coherent_atom_size());
        return VkBlobAllocator::fastMalloc(alignSize(size, alignment));
    }
};

struct PendingBufferCopy
{
    VkBuffer src_buffer;
    size_t src_offset;
    VkBuffer dst_buffer;
    size_t dst_offset;
    size_t size;
};

static void append_pending_buffer_copy(std::vector<PendingBufferCopy>& pending_copies, VkBuffer sbuf, size_t soff, VkBuffer dbuf, size_t doff, size_t size)
{
    if (size == 0)
        return;

    // coalesce consecutive contiguous copies sharing (src, dst) buffers
    if (!pending_copies.empty()
        && pending_copies.back().src_buffer == sbuf
        && pending_copies.back().dst_buffer == dbuf
        && pending_copies.back().src_offset + pending_copies.back().size == soff
        && pending_copies.back().dst_offset + pending_copies.back().size == doff)
    {
        pending_copies.back().size += size;
    }
    else
    {
        PendingBufferCopy pc;
        pc.src_buffer = sbuf;
        pc.src_offset = soff;
        pc.dst_buffer = dbuf;
        pc.dst_offset = doff;
        pc.size = size;
        pending_copies.push_back(pc);
    }
}

static void record_batched_buffer_copies(VkCommandBuffer command_buffer, const std::vector<PendingBufferCopy>& pending_copies, std::vector<VkBufferCopy>& regions)
{
    regions.reserve(pending_copies.size());
    size_t i = 0;
    while (i < pending_copies.size())
    {
        const VkBuffer sbuf = pending_copies[i].src_buffer;
        const VkBuffer dbuf = pending_copies[i].dst_buffer;
        size_t src_max_end = 0;
        size_t dst_max_end = 0;
        regions.clear();
        while (i < pending_copies.size() && pending_copies[i].src_buffer == sbuf && pending_copies[i].dst_buffer == dbuf)
        {
            const PendingBufferCopy& pc = pending_copies[i];
            if (pc.src_offset < src_max_end || pc.dst_offset < dst_max_end)
            {
                // VUID-vkCmdCopyBuffer-pRegions-00117: regions inside one copy must not
                // overlap in memory, so split the batch on source or destination overlap
                bool overlaps = regions.size() > 64;
                if (!overlaps)
                {
                    const size_t new_src_begin = pc.src_offset;
                    const size_t new_src_end = pc.src_offset + pc.size;
                    const size_t new_dst_begin = pc.dst_offset;
                    const size_t new_dst_end = pc.dst_offset + pc.size;
                    for (size_t k = 0; k < regions.size(); k++)
                    {
                        if (new_src_begin < regions[k].srcOffset + regions[k].size && regions[k].srcOffset < new_src_end)
                        {
                            overlaps = true;
                            break;
                        }
                        if (new_dst_begin < regions[k].dstOffset + regions[k].size && regions[k].dstOffset < new_dst_end)
                        {
                            overlaps = true;
                            break;
                        }
                    }
                }
                if (overlaps)
                {
                    vkCmdCopyBuffer(command_buffer, sbuf, dbuf, (uint32_t)regions.size(), regions.data());
                    regions.clear();

                    VkMemoryBarrier barrier;
                    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    barrier.pNext = 0;
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, 0, 0, 0);

                    src_max_end = 0;
                    dst_max_end = 0;
                }
            }

            VkBufferCopy region;
            region.srcOffset = pc.src_offset;
            region.dstOffset = pc.dst_offset;
            region.size = pc.size;
            regions.push_back(region);
            src_max_end = std::max(src_max_end, pc.src_offset + pc.size);
            dst_max_end = std::max(dst_max_end, pc.dst_offset + pc.size);
            i++;
        }
        if (!regions.empty())
        {
            vkCmdCopyBuffer(command_buffer, sbuf, dbuf, (uint32_t)regions.size(), regions.data());
        }
    }
}

class VkComputePrivate
{
public:
    struct record;

    VkComputePrivate(const VulkanDevice* _vkdev);
    ~VkComputePrivate();

    int init();

    int begin_command_buffer(VkCommandBuffer command_buffer);
    int end_command_buffer(VkCommandBuffer command_buffer);
    int end_compute_command_buffer();
    int reset_command_buffer(VkCommandBuffer command_buffer);
    int wait_fence(VkFence fence);

    int create_semaphores();
    void destroy_semaphores();
    void clear_image_blocks();
    void clear_descriptorsets();
    void destroy_descriptor_pools();
    VkDescriptorSet allocate_descriptorset(VkDescriptorSetLayout layout, const VkDescriptorPoolSize* req_sizes, uint32_t req_size_count);

    int resolve_weights(const std::vector<VkMat>& weights, std::vector<VkMat>& resolved);

    void add_record(const record& r);
    void flush_records();
    void clear_records(bool all);
    void handle_post_records();

    bool use_reorder() const
    {
        return reorder_mode != VK_CMD_REORDER_LEGACY && !is_command_reorder_disabled_by_env();
    }
    void retain_reorder_image(const VkImageMat& m)
    {
        // keep the backing memory sub-allocation out of allocator budgets until
        // deferred reorder commands complete; command_refcount only defers vkDestroyImage
        if (!m.empty() && m.refcount)
            pending_image_refs.push_back(m);
    }
    VkCommandReorderer& ensure_reorderer();
    void flush_pending_commands();
    void flush_reorder_commands();
    static void update_buffer_state_on_record(VkBufferMemory* data, VkAccessFlags dst_access, VkPipelineStageFlags dst_stage, bool is_write, bool is_full_range = true);

    void flush_pending_barriers();
    void record_buffer_barrier(const VkBufferMemoryBarrier& barrier, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage);
    void record_image_barrier(const VkImageMemoryBarrier& barrier, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage);
    void record_push_constants(VkPipelineLayout pipeline_layout, VkShaderStageFlags stage_flags, uint32_t size, const void* values);
    void record_copy_buffer(VkBuffer src, VkBuffer dst, const VkBufferCopy* regions, uint32_t region_count);
    void record_copy_image(VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, const VkImageCopy* regions, uint32_t region_count);
    void record_copy_buffer_to_image(VkBuffer src, VkImage dst, VkImageLayout layout, const VkBufferImageCopy* regions, uint32_t region_count);
    void record_copy_image_to_buffer(VkImage src, VkImageLayout src_layout, VkBuffer dst, const VkBufferImageCopy* regions, uint32_t region_count);

    const VulkanDevice* vkdev;

    VkCommandPool compute_command_pool;
    VkCommandPool upload_command_pool;

    VkCommandBuffer compute_command_buffer;
    VkCommandBuffer upload_command_buffer;

    VkFence compute_command_fence;
    VkFence upload_command_fence;

    VkSemaphore compute_compute_semaphore;
    VkSemaphore upload_upload_semaphore;
    VkSemaphore compute_upload_semaphore;
    VkSemaphore upload_compute_semaphore;

    bool compute_compute_pending;
    bool upload_upload_pending;
    bool compute_upload_pending;
    bool upload_compute_pending;
    bool executing; // compute submission awaiting completion

    bool compute_has_commands;
    VkPipeline last_bound_pipeline;

    VkAllocator* local_weight_vkallocator;
    VkAllocator* local_staging_vkallocator;
    std::vector<VkMat> weight_staging_buffers;
    std::vector<VkMat> weight_buffers;

    std::vector<VkMat> upload_staging_buffers;
    std::vector<VkMat> download_post_buffers;
    std::vector<Mat> download_post_mats_fp16;
    std::vector<Mat> download_post_mats;

    std::vector<VkImageMemory*> image_blocks_to_destroy;

    // the good-old path for device without VK_KHR_push_descriptor
    // descriptor sets come from reusable pools reset once per submission
    struct descriptor_pool_bucket
    {
        VkDescriptorPool pool;
        uint32_t max_sets;
        uint32_t sets_allocated;
        uint32_t pool_size_count;
        VkDescriptorPoolSize full_sizes[3];
        VkDescriptorPoolSize remaining_sizes[3];
    };
    std::vector<descriptor_pool_bucket> descriptor_pool_buckets;
    std::vector<VkDescriptorSet> descriptorsets;

    struct record
    {
        enum
        {
            TYPE_copy_buffer,
            TYPE_copy_image,
            TYPE_copy_buffer_to_image,
            TYPE_copy_image_to_buffer,
            TYPE_bind_pipeline,
            TYPE_bind_descriptorsets,
            TYPE_push_constants,
            TYPE_dispatch,
            TYPE_memory_barrers,
            TYPE_buffer_barrers,
            TYPE_image_barrers,

#if NCNN_BENCHMARK
            TYPE_write_timestamp,
#endif // NCNN_BENCHMARK

            TYPE_post_download,
            TYPE_post_cast_float16_to_float32,
            TYPE_post_cast_bfloat16_to_float32,
        };

        int type;

        union
        {
            struct
            {
                VkBuffer src;
                VkBuffer dst;
                uint32_t region_count;
                const VkBufferCopy* regions;
            } copy_buffer;
            struct
            {
                VkImage src;
                VkImageLayout src_layout;
                VkImage dst;
                VkImageLayout dst_layout;
                uint32_t region_count;
                const VkImageCopy* regions;
            } copy_image;
            struct
            {
                VkBuffer src;
                VkImage dst;
                VkImageLayout layout;
                uint32_t region_count;
                const VkBufferImageCopy* regions;
            } copy_buffer_to_image;
            struct
            {
                VkImage src;
                VkImageLayout layout;
                VkBuffer dst;
                uint32_t region_count;
                const VkBufferImageCopy* regions;
            } copy_image_to_buffer;

            struct
            {
                VkPipelineBindPoint bind_point;
                VkPipeline pipeline;
#if NCNN_COVERAGE
                VkPipelineLayout pipeline_layout;
#endif
            } bind_pipeline;
            struct
            {
                VkPipelineBindPoint bind_point;
                VkPipelineLayout pipeline_layout;
                uint32_t descriptorset_count;
                uint32_t descriptorset_offset;
            } bind_descriptorsets;
            struct
            {
                VkPipelineLayout pipeline_layout;
                VkShaderStageFlags stage_flags;
                uint32_t size;
                const void* values;
            } push_constants;

            struct
            {
                uint32_t group_count_x;
                uint32_t group_count_y;
                uint32_t group_count_z;
            } dispatch;

            struct
            {
                VkPipelineStageFlags src_stage;
                VkPipelineStageFlags dst_stage;
                uint32_t barrier_count;
                const VkMemoryBarrier* barriers;
            } memory_barrers;
            struct
            {
                VkPipelineStageFlags src_stage;
                VkPipelineStageFlags dst_stage;
                uint32_t barrier_count;
                const VkBufferMemoryBarrier* barriers;
            } buffer_barrers;
            struct
            {
                VkPipelineStageFlags src_stage;
                VkPipelineStageFlags dst_stage;
                uint32_t barrier_count;
                const VkImageMemoryBarrier* barriers;
            } image_barrers;

#if NCNN_BENCHMARK
            struct
            {
                uint32_t query;
            } write_timestamp;
#endif // NCNN_BENCHMARK

            struct
            {
                uint32_t download_post_buffer_mat_offset;
                uint32_t download_post_mat_fp16_offset;
            } post_download;
            struct
            {
                uint32_t download_post_mat_fp16_offset;
                uint32_t download_post_mat_offset;
                int num_threads;
            } post_cast_float16_to_float32;
            struct
            {
                uint32_t download_post_mat_bf16_offset;
                uint32_t download_post_mat_offset;
                int num_threads;
            } post_cast_bfloat16_to_float32;
        };
    };

    std::vector<record> delayed_records;

    // immediate-path barrier coalescing accumulators, flushed before non-barrier commands
    struct barrier_run
    {
        uint32_t offset;
        uint32_t count;
        VkPipelineStageFlags src_stage;
        VkPipelineStageFlags dst_stage;
    };
    std::vector<VkBufferMemoryBarrier> coalesce_buffer_barriers;
    std::vector<barrier_run> coalesce_buffer_barrier_runs;
    std::vector<VkImageMemoryBarrier> coalesce_image_barriers;
    std::vector<barrier_run> coalesce_image_barrier_runs;

    std::vector<PendingBufferCopy> pending_copies;
    std::vector<VkBufferMemoryBarrier> pending_barriers;
    std::vector<VkBufferCopy> pending_copy_regions;

    uint64_t pending_dispatch_total;

    VkCommandReorderer* reorderer;
    VkCommandReorderMode reorder_mode;
    std::vector<VkReorderCmd*> reorder_plan_cmds;
    std::vector<VkReorderLayerPlan> reorder_plan_layers;
    std::vector<VkBarrierBatch> reorder_plan_batches;
    std::vector<VkBufferMemoryBarrier> reorder_plan_buf_barriers;
    std::vector<VkImageMemoryBarrier> reorder_plan_img_barriers;
    std::vector<ImageState> reorder_plan_final_images;
    std::vector<VkImageMat> pending_image_refs;

#if NCNN_BENCHMARK
    uint32_t query_count;
    VkQueryPool query_pool;
#endif // NCNN_BENCHMARK
};

VkComputePrivate::VkComputePrivate(const VulkanDevice* _vkdev)
    : vkdev(_vkdev)
{
    compute_command_pool = 0;
    upload_command_pool = 0;

    compute_command_buffer = 0;
    upload_command_buffer = 0;

    compute_command_fence = 0;
    upload_command_fence = 0;

    compute_compute_semaphore = 0;
    upload_upload_semaphore = 0;
    compute_upload_semaphore = 0;
    upload_compute_semaphore = 0;

    compute_compute_pending = false;
    upload_upload_pending = false;
    compute_upload_pending = false;
    upload_compute_pending = false;
    executing = false;

    compute_has_commands = false;
    last_bound_pipeline = 0;

    local_weight_vkallocator = 0;
    local_staging_vkallocator = 0;

    pending_dispatch_total = 0;

    reorderer = 0;
    if (is_command_reorder_disabled_by_env())
        reorder_mode = VK_CMD_REORDER_LEGACY;
    else if (is_command_reorder_passthrough_by_env())
        reorder_mode = VK_CMD_REORDER_PASSTHROUGH;
    else if (is_command_reorder_default_enabled_by_env())
        reorder_mode = VK_CMD_REORDER_FULL;
    else
        reorder_mode = VK_CMD_REORDER_LEGACY;

#if NCNN_BENCHMARK
    query_count = 0;
    query_pool = 0;
#endif // NCNN_BENCHMARK

    init();
}

VkComputePrivate::~VkComputePrivate()
{
    if (executing)
        wait_fence(compute_command_fence);
    if (upload_upload_pending)
        wait_fence(upload_command_fence);

#if NCNN_BENCHMARK
    if (query_pool)
    {
        // all submitted commands that refer to queryPool must have completed execution
        vkResetCommandBuffer(compute_command_buffer, 0);

        vkDestroyQueryPool(vkdev->vkdevice(), query_pool, 0);
    }
#endif // NCNN_BENCHMARK

    vkFreeCommandBuffers(vkdev->vkdevice(), upload_command_pool, 1, &upload_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), upload_command_pool, 0);

    vkFreeCommandBuffers(vkdev->vkdevice(), compute_command_pool, 1, &compute_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), compute_command_pool, 0);

    vkDestroyFence(vkdev->vkdevice(), compute_command_fence, 0);
    vkDestroyFence(vkdev->vkdevice(), upload_command_fence, 0);

    destroy_semaphores();

    clear_records(true);
    delete reorderer;
    reorderer = 0;
    weight_buffers.clear();
    weight_staging_buffers.clear();
    delete local_weight_vkallocator;
    local_weight_vkallocator = 0;
    if (local_staging_vkallocator)
    {
        vkdev->reclaim_weight_staging_vkallocator(local_staging_vkallocator);
        local_staging_vkallocator = 0;
    }

    clear_image_blocks();
    destroy_descriptor_pools();
}

int VkComputePrivate::init()
{
    local_weight_vkallocator = new VkComputeWeightAllocator(vkdev);
    local_staging_vkallocator = vkdev->acquire_weight_staging_vkallocator();
    if (!local_staging_vkallocator)
        local_staging_vkallocator = new VkWeightStagingAllocator(vkdev);

    // compute_command_pool
    {
        VkCommandPoolCreateInfo commandPoolCreateInfo;
        commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolCreateInfo.pNext = 0;
        commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolCreateInfo.queueFamilyIndex = vkdev->info.compute_queue_family_index();

        VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &compute_command_pool);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateCommandPool failed %d", ret);
            return -1;
        }
    }

    // upload_command_pool
    {
        VkCommandPoolCreateInfo commandPoolCreateInfo;
        commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolCreateInfo.pNext = 0;
        commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolCreateInfo.queueFamilyIndex = vkdev->info.transfer_queue_family_index();

        VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &upload_command_pool);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateCommandPool failed %d", ret);
            return -1;
        }
    }

    // compute_command_buffer
    {
        VkCommandBufferAllocateInfo commandBufferAllocateInfo;
        commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandBufferAllocateInfo.pNext = 0;
        commandBufferAllocateInfo.commandPool = compute_command_pool;
        commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandBufferAllocateInfo.commandBufferCount = 1;

        VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &compute_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
            return -1;
        }
    }

    // upload_command_buffer
    {
        VkCommandBufferAllocateInfo commandBufferAllocateInfo;
        commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandBufferAllocateInfo.pNext = 0;
        commandBufferAllocateInfo.commandPool = upload_command_pool;
        commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandBufferAllocateInfo.commandBufferCount = 1;

        VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &upload_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
            return -1;
        }
    }

    // begin compute command buffer
    {
        begin_command_buffer(compute_command_buffer);
    }

    // compute_command_fence
    {
        VkFenceCreateInfo fenceCreateInfo;
        fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceCreateInfo.pNext = 0;
        fenceCreateInfo.flags = 0;

        VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateFence failed %d", ret);
            return -1;
        }
    }

    // upload_command_fence
    {
        VkFenceCreateInfo fenceCreateInfo;
        fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceCreateInfo.pNext = 0;
        fenceCreateInfo.flags = 0;

        VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &upload_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateFence failed %d", ret);
            return -1;
        }
    }

    if (create_semaphores() != 0)
        return -1;

    return 0;
}

int VkComputePrivate::begin_command_buffer(VkCommandBuffer command_buffer)
{
    if (command_buffer == compute_command_buffer)
    {
        compute_has_commands = false;
        last_bound_pipeline = 0;
        coalesce_buffer_barriers.clear();
        coalesce_buffer_barrier_runs.clear();
        coalesce_image_barriers.clear();
        coalesce_image_barrier_runs.clear();
    }

    VkCommandBufferBeginInfo commandBufferBeginInfo;
    commandBufferBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    commandBufferBeginInfo.pNext = 0;
    commandBufferBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    commandBufferBeginInfo.pInheritanceInfo = 0;

    VkResult ret = vkBeginCommandBuffer(command_buffer, &commandBufferBeginInfo);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkBeginCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::end_command_buffer(VkCommandBuffer command_buffer)
{
    if (command_buffer == compute_command_buffer)
    {
        flush_pending_barriers();
    }

    VkResult ret = vkEndCommandBuffer(command_buffer);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::end_compute_command_buffer()
{
#if NCNN_COVERAGE
    vkdev->record_shader_coverage_barrier(compute_command_buffer);
#endif
    flush_pending_barriers();
    return end_command_buffer(compute_command_buffer);
}

int VkComputePrivate::reset_command_buffer(VkCommandBuffer command_buffer)
{
    if (command_buffer == compute_command_buffer)
    {
        compute_has_commands = false;
        last_bound_pipeline = 0;
        coalesce_buffer_barriers.clear();
        coalesce_buffer_barrier_runs.clear();
        coalesce_image_barriers.clear();
        coalesce_image_barrier_runs.clear();
    }

    VkResult ret = vkResetCommandBuffer(command_buffer, 0);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::wait_fence(VkFence fence)
{
    VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &fence, VK_TRUE, (uint64_t)-1);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkWaitForFences failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::create_semaphores()
{
    VkSemaphore* semaphores[4] = {
        &compute_compute_semaphore,
        &upload_upload_semaphore,
        &compute_upload_semaphore,
        &upload_compute_semaphore};

    VkSemaphoreCreateInfo semaphoreCreateInfo;
    semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphoreCreateInfo.pNext = 0;
    semaphoreCreateInfo.flags = 0;

    for (int i = 0; i < 4; i++)
    {
        if (*semaphores[i])
            continue;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, semaphores[i]);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    return 0;
}

void VkComputePrivate::destroy_semaphores()
{
    vkDestroySemaphore(vkdev->vkdevice(), compute_compute_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), upload_upload_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), compute_upload_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), upload_compute_semaphore, 0);

    compute_compute_semaphore = 0;
    upload_upload_semaphore = 0;
    compute_upload_semaphore = 0;
    upload_compute_semaphore = 0;

    compute_compute_pending = false;
    upload_upload_pending = false;
    compute_upload_pending = false;
    upload_compute_pending = false;
}

void VkComputePrivate::clear_image_blocks()
{
    for (size_t i = 0; i < image_blocks_to_destroy.size(); i++)
    {
        VkImageMemory* ptr = image_blocks_to_destroy[i];

        int old_command_refcount = NCNN_XADD(&ptr->command_refcount, -1);
        if (ptr->refcount == 0 && old_command_refcount == 1)
        {
            // no userspace reference and we are the last command reference
            vkDestroyImageView(vkdev->vkdevice(), ptr->imageview, 0);
            vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);

            delete ptr;
        }
        else
        {
            // reference exists in user code or other command
        }
    }
    image_blocks_to_destroy.clear();
}

void VkComputePrivate::clear_descriptorsets()
{
    if (vkdev->info.support_VK_KHR_push_descriptor())
        return;

    for (size_t i = 0; i < descriptor_pool_buckets.size(); i++)
    {
        descriptor_pool_bucket& b = descriptor_pool_buckets[i];
        if (b.pool)
            vkResetDescriptorPool(vkdev->vkdevice(), b.pool, 0);
        b.sets_allocated = 0;
        for (uint32_t k = 0; k < b.pool_size_count; k++)
            b.remaining_sizes[k] = b.full_sizes[k];
    }
    descriptorsets.clear();
}

void VkComputePrivate::destroy_descriptor_pools()
{
    for (size_t i = 0; i < descriptor_pool_buckets.size(); i++)
    {
        if (descriptor_pool_buckets[i].pool)
            vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pool_buckets[i].pool, 0);
    }
    descriptor_pool_buckets.clear();
    descriptorsets.clear();
}

VkDescriptorSet VkComputePrivate::allocate_descriptorset(VkDescriptorSetLayout layout, const VkDescriptorPoolSize* req_sizes, uint32_t req_size_count)
{
    if (!layout || req_size_count == 0)
        return 0;

    // find a pool bucket with enough remaining budget
    for (size_t bi = 0; bi < descriptor_pool_buckets.size(); bi++)
    {
        descriptor_pool_bucket& b = descriptor_pool_buckets[bi];
        if (b.sets_allocated >= b.max_sets)
            continue;

        bool fits = true;
        for (uint32_t r = 0; r < req_size_count; r++)
        {
            bool found = false;
            for (uint32_t k = 0; k < b.pool_size_count; k++)
            {
                if (b.remaining_sizes[k].type == req_sizes[r].type)
                {
                    found = true;
                    if (b.remaining_sizes[k].descriptorCount < req_sizes[r].descriptorCount)
                        fits = false;
                    break;
                }
            }
            if (!found)
            {
                fits = false;
                break;
            }
        }
        if (!fits)
            continue;

        VkDescriptorSetAllocateInfo ai;
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.pNext = 0;
        ai.descriptorPool = b.pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;

        VkDescriptorSet set = 0;
        VkResult ret = vkAllocateDescriptorSets(vkdev->vkdevice(), &ai, &set);
        if (ret != VK_SUCCESS)
        {
            // stop trying this bucket
            b.sets_allocated = b.max_sets;
            continue;
        }

        b.sets_allocated++;
        for (uint32_t r = 0; r < req_size_count; r++)
        {
            for (uint32_t k = 0; k < b.pool_size_count; k++)
            {
                if (b.remaining_sizes[k].type == req_sizes[r].type)
                {
                    b.remaining_sizes[k].descriptorCount -= req_sizes[r].descriptorCount;
                    break;
                }
            }
        }
        return set;
    }

    // create a new reusable pool covering multiple sets, bounded by device per-stage limits
    uint32_t max_sets = 64;
    VkDescriptorPoolSize sizes[3];
    uint32_t size_count = 0;
    for (uint32_t r = 0; r < req_size_count; r++)
    {
        if (req_sizes[r].descriptorCount == 0)
            continue;
        bool merged = false;
        for (uint32_t k = 0; k < size_count; k++)
        {
            if (sizes[k].type == req_sizes[r].type)
            {
                sizes[k].descriptorCount += req_sizes[r].descriptorCount;
                merged = true;
                break;
            }
        }
        if (!merged && size_count < 3)
        {
            sizes[size_count].type = req_sizes[r].type;
            sizes[size_count].descriptorCount = req_sizes[r].descriptorCount;
            size_count++;
        }
    }
    if (size_count == 0)
        return 0;

    const VkPhysicalDeviceLimits& limits = vkdev->info.physicalDeviceProperties().limits;
    for (uint32_t k = 0; k < size_count; k++)
    {
        uint32_t limit = limits.maxPerStageDescriptorStorageBuffers;
        if (sizes[k].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            limit = limits.maxPerStageDescriptorStorageImages;
        else if (sizes[k].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            limit = limits.maxPerStageDescriptorSamplers;

        uint32_t per_type_max_sets = sizes[k].descriptorCount ? limit / sizes[k].descriptorCount : max_sets;
        if (per_type_max_sets == 0)
            per_type_max_sets = 1;
        if (per_type_max_sets < max_sets)
            max_sets = per_type_max_sets;
    }

    VkDescriptorPoolSize full_sizes[3];
    for (uint32_t k = 0; k < size_count; k++)
    {
        full_sizes[k].type = sizes[k].type;
        full_sizes[k].descriptorCount = sizes[k].descriptorCount * max_sets;
        sizes[k].descriptorCount = full_sizes[k].descriptorCount;
    }

    VkDescriptorPoolCreateInfo poolCreateInfo;
    poolCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolCreateInfo.pNext = 0;
    poolCreateInfo.flags = 0; // whole-pool reset on recycle; no per-set free
    poolCreateInfo.maxSets = max_sets;
    poolCreateInfo.poolSizeCount = size_count;
    poolCreateInfo.pPoolSizes = sizes;

    VkDescriptorPool pool = 0;
    VkResult ret = vkCreateDescriptorPool(vkdev->vkdevice(), &poolCreateInfo, 0, &pool);
    if (ret != VK_SUCCESS || !pool)
    {
        NCNN_LOGE("vkCreateDescriptorPool failed %d", ret);
        return 0;
    }

    descriptor_pool_bucket b;
    b.pool = pool;
    b.max_sets = max_sets;
    b.sets_allocated = 0;
    b.pool_size_count = size_count;
    for (uint32_t k = 0; k < size_count; k++)
    {
        b.full_sizes[k] = full_sizes[k];
        b.remaining_sizes[k] = full_sizes[k];
    }
    descriptor_pool_buckets.push_back(b);

    VkDescriptorSetLayout dsl = layout;
    VkDescriptorSetAllocateInfo ai;
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.pNext = 0;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;

    VkDescriptorSet set = 0;
    ret = vkAllocateDescriptorSets(vkdev->vkdevice(), &ai, &set);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkAllocateDescriptorSets failed %d", ret);
        descriptor_pool_buckets.back().sets_allocated = max_sets;
        return 0;
    }

    descriptor_pool_bucket& nb = descriptor_pool_buckets.back();
    nb.sets_allocated = 1;
    for (uint32_t r = 0; r < req_size_count; r++)
    {
        for (uint32_t k = 0; k < nb.pool_size_count; k++)
        {
            if (nb.remaining_sizes[k].type == req_sizes[r].type)
            {
                nb.remaining_sizes[k].descriptorCount -= req_sizes[r].descriptorCount;
                break;
            }
        }
    }

    return set;
}

void VkComputePrivate::add_record(const record& r)
{
    compute_has_commands = true;
    delayed_records.push_back(r);
}

void VkComputePrivate::flush_pending_barriers()
{
    for (size_t i = 0; i < coalesce_buffer_barrier_runs.size(); i++)
    {
        const barrier_run& run = coalesce_buffer_barrier_runs[i];
        vkCmdPipelineBarrier(compute_command_buffer, run.src_stage, run.dst_stage, 0, 0, 0, run.count, &coalesce_buffer_barriers[run.offset], 0, 0);
    }
    coalesce_buffer_barriers.clear();
    coalesce_buffer_barrier_runs.clear();

    for (size_t i = 0; i < coalesce_image_barrier_runs.size(); i++)
    {
        const barrier_run& run = coalesce_image_barrier_runs[i];
        vkCmdPipelineBarrier(compute_command_buffer, run.src_stage, run.dst_stage, 0, 0, 0, 0, 0, run.count, &coalesce_image_barriers[run.offset]);
    }
    coalesce_image_barriers.clear();
    coalesce_image_barrier_runs.clear();
}

void VkComputePrivate::record_buffer_barrier(const VkBufferMemoryBarrier& barrier, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        uint32_t offset = (uint32_t)coalesce_buffer_barriers.size();
        coalesce_buffer_barriers.push_back(barrier);

        if (!coalesce_buffer_barrier_runs.empty())
        {
            barrier_run& run = coalesce_buffer_barrier_runs.back();
            if (run.src_stage == src_stage && run.dst_stage == dst_stage && run.offset + run.count == offset)
            {
                run.count++;
                return;
            }
        }

        barrier_run run;
        run.offset = offset;
        run.count = 1;
        run.src_stage = src_stage;
        run.dst_stage = dst_stage;
        coalesce_buffer_barrier_runs.push_back(run);
        return;
    }

    VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
    barriers[0] = barrier;

    record r;
    r.type = record::TYPE_buffer_barrers;
    r.buffer_barrers.src_stage = src_stage;
    r.buffer_barrers.dst_stage = dst_stage;
    r.buffer_barrers.barrier_count = 1;
    r.buffer_barrers.barriers = barriers;
    add_record(r);
}

void VkComputePrivate::record_image_barrier(const VkImageMemoryBarrier& barrier, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        uint32_t offset = (uint32_t)coalesce_image_barriers.size();
        coalesce_image_barriers.push_back(barrier);

        if (!coalesce_image_barrier_runs.empty())
        {
            barrier_run& run = coalesce_image_barrier_runs.back();
            if (run.src_stage == src_stage && run.dst_stage == dst_stage && run.offset + run.count == offset)
            {
                run.count++;
                return;
            }
        }

        barrier_run run;
        run.offset = offset;
        run.count = 1;
        run.src_stage = src_stage;
        run.dst_stage = dst_stage;
        coalesce_image_barrier_runs.push_back(run);
        return;
    }

    VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
    barriers[0] = barrier;

    record r;
    r.type = record::TYPE_image_barrers;
    r.image_barrers.src_stage = src_stage;
    r.image_barrers.dst_stage = dst_stage;
    r.image_barrers.barrier_count = 1;
    r.image_barrers.barriers = barriers;
    add_record(r);
}

void VkComputePrivate::record_push_constants(VkPipelineLayout pipeline_layout, VkShaderStageFlags stage_flags, uint32_t size, const void* values)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        flush_pending_barriers();
        vkCmdPushConstants(compute_command_buffer, pipeline_layout, stage_flags, 0, size, values);
        return;
    }

    unsigned char* constant_values = new unsigned char[size];
    memcpy(constant_values, values, size);

    record r;
    r.type = record::TYPE_push_constants;
    r.push_constants.pipeline_layout = pipeline_layout;
    r.push_constants.stage_flags = stage_flags;
    r.push_constants.size = size;
    r.push_constants.values = constant_values;
    add_record(r);
}

void VkComputePrivate::record_copy_buffer(VkBuffer src, VkBuffer dst, const VkBufferCopy* regions, uint32_t region_count)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        flush_pending_barriers();
        vkCmdCopyBuffer(compute_command_buffer, src, dst, region_count, regions);
        return;
    }

    VkBufferCopy* regions_copy = new VkBufferCopy[region_count];
    memcpy(regions_copy, regions, (size_t)region_count * sizeof(VkBufferCopy));

    record r;
    r.type = record::TYPE_copy_buffer;
    r.copy_buffer.src = src;
    r.copy_buffer.dst = dst;
    r.copy_buffer.region_count = region_count;
    r.copy_buffer.regions = regions_copy;
    add_record(r);
}

void VkComputePrivate::record_copy_image(VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, const VkImageCopy* regions, uint32_t region_count)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        flush_pending_barriers();
        vkCmdCopyImage(compute_command_buffer, src, src_layout, dst, dst_layout, region_count, regions);
        return;
    }

    VkImageCopy* regions_copy = new VkImageCopy[region_count];
    memcpy(regions_copy, regions, (size_t)region_count * sizeof(VkImageCopy));

    record r;
    r.type = record::TYPE_copy_image;
    r.copy_image.src = src;
    r.copy_image.src_layout = src_layout;
    r.copy_image.dst = dst;
    r.copy_image.dst_layout = dst_layout;
    r.copy_image.region_count = region_count;
    r.copy_image.regions = regions_copy;
    add_record(r);
}

void VkComputePrivate::record_copy_buffer_to_image(VkBuffer src, VkImage dst, VkImageLayout layout, const VkBufferImageCopy* regions, uint32_t region_count)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        flush_pending_barriers();
        vkCmdCopyBufferToImage(compute_command_buffer, src, dst, layout, region_count, regions);
        return;
    }

    VkBufferImageCopy* regions_copy = new VkBufferImageCopy[region_count];
    memcpy(regions_copy, regions, (size_t)region_count * sizeof(VkBufferImageCopy));

    record r;
    r.type = record::TYPE_copy_buffer_to_image;
    r.copy_buffer_to_image.src = src;
    r.copy_buffer_to_image.dst = dst;
    r.copy_buffer_to_image.layout = layout;
    r.copy_buffer_to_image.region_count = region_count;
    r.copy_buffer_to_image.regions = regions_copy;
    add_record(r);
}

void VkComputePrivate::record_copy_image_to_buffer(VkImage src, VkImageLayout src_layout, VkBuffer dst, const VkBufferImageCopy* regions, uint32_t region_count)
{
    compute_has_commands = true;

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        flush_pending_barriers();
        vkCmdCopyImageToBuffer(compute_command_buffer, src, src_layout, dst, region_count, regions);
        return;
    }

    VkBufferImageCopy* regions_copy = new VkBufferImageCopy[region_count];
    memcpy(regions_copy, regions, (size_t)region_count * sizeof(VkBufferImageCopy));

    record r;
    r.type = record::TYPE_copy_image_to_buffer;
    r.copy_image_to_buffer.src = src;
    r.copy_image_to_buffer.layout = src_layout;
    r.copy_image_to_buffer.dst = dst;
    r.copy_image_to_buffer.region_count = region_count;
    r.copy_image_to_buffer.regions = regions_copy;
    add_record(r);
}

void VkComputePrivate::handle_post_records()
{
    for (size_t i = 0; i < delayed_records.size(); i++)
    {
        const record& r = delayed_records[i];

        switch (r.type)
        {
        case record::TYPE_post_download:
        {
            const VkMat& src = download_post_buffers[r.post_download.download_post_buffer_mat_offset];
            Mat& dst = download_post_mats_fp16[r.post_download.download_post_mat_fp16_offset];

            src.allocator->invalidate(src.data);
            for (int b = 0; b < dst.n; b++)
            {
                const VkMat src_b = src.batch(b);
                Mat dst_b = dst.batch(b);
                memcpy(dst_b.data, src_b.mapped_ptr(), dst_b.total() * dst_b.elemsize);
            }
            break;
        }
        case record::TYPE_post_cast_float16_to_float32:
        {
            const Mat& src = download_post_mats_fp16[r.post_cast_float16_to_float32.download_post_mat_fp16_offset];
            Mat& dst = download_post_mats[r.post_cast_float16_to_float32.download_post_mat_offset];

            Option opt;
            opt.num_threads = r.post_cast_float16_to_float32.num_threads;
            opt.blob_allocator = dst.allocator;
            ncnn::cast_float16_to_float32(src, dst, opt);
            break;
        }
        case record::TYPE_post_cast_bfloat16_to_float32:
        {
            const Mat& src = download_post_mats_fp16[r.post_cast_bfloat16_to_float32.download_post_mat_bf16_offset];
            Mat& dst = download_post_mats[r.post_cast_bfloat16_to_float32.download_post_mat_offset];

            Option opt;
            opt.num_threads = r.post_cast_bfloat16_to_float32.num_threads;
            opt.blob_allocator = dst.allocator;
            ncnn::cast_bfloat16_to_float32(src, dst, opt);
            break;
        }
        default:
            break;
        }
    }
}

int VkComputePrivate::resolve_weights(const std::vector<VkMat>& weights, std::vector<VkMat>& resolved)
{
    // ordinary buffers pass through
    resolved = weights;

    // the preceding upload completes before its command buffer and staging are reused
    if (upload_upload_pending)
    {
        if (wait_fence(upload_command_fence) != 0)
            return -1;
    }
    if (reset_command_buffer(upload_command_buffer) != 0)
        return -1;
    weight_staging_buffers.clear();

    // allocate the whole group before submitting the preceding compute,
    // so that an allocation failure leaves the compute command buffer recording
    // free ranges were released after the compute that read them completed,
    // and the preceding group is still retained, so the two groups cannot overlap
    std::vector<VkMat> staging_buffers(weights.size());
    for (size_t i = 0; i < weights.size(); i++)
    {
        const VkMat& src = weights[i];
        if (!is_deferred_buffer(src.data))
            continue;

        // create dst
        VkMat& dst = resolved[i];
        dst.create_like(src, local_weight_vkallocator);
        if (dst.empty())
            return -100;

        VkMat& dst_staging = staging_buffers[i];
        if (dst.allocator->mappable)
        {
            dst_staging = dst;
        }
        else if (src.data->storage_type >= 2)
        {
            dst_staging.create_like(dst, local_staging_vkallocator);
            if (dst_staging.empty())
                return -100;
        }
        else
        {
            dst_staging = src;
        }
    }

    // submit preceding compute
    {
        // flush deferred records and end the command buffer before clearing records,
        // so pending coalesced barriers are emitted into the command buffer first
        {
            flush_pending_commands();
            end_compute_command_buffer();
            clear_records(false);
        }

        // reset fence
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                // discard the unsubmitted commands and continue recording
                begin_command_buffer(compute_command_buffer);
                return -1;
            }
        }

        // acquire queue and reclaim on return
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of compute queue");
            begin_command_buffer(compute_command_buffer);
            return -1;
        }

        // submit compute
        {
            VkSemaphore waits[3];
            uint32_t wait_count = 0;
            if (compute_compute_pending)
                waits[wait_count++] = compute_compute_semaphore;
            if (upload_compute_pending)
                waits[wait_count++] = upload_compute_semaphore;
            // a group with only mapped host writes has no upload notification
            if (compute_upload_pending)
                waits[wait_count++] = compute_upload_semaphore;
            VkPipelineStageFlags wait_stages[3] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
            VkSemaphore signals[2] = {compute_compute_semaphore, compute_upload_semaphore};

            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = wait_count;
            submitInfo.pWaitSemaphores = waits;
            submitInfo.pWaitDstStageMask = wait_stages;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &compute_command_buffer;
            submitInfo.signalSemaphoreCount = 2;
            submitInfo.pSignalSemaphores = signals;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                begin_command_buffer(compute_command_buffer);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

        executing = true;
        compute_compute_pending = true;
        compute_upload_pending = true;
        upload_compute_pending = false;
    }

    // the allocator mapping capability selects the copy path for the whole group
    bool mappable = local_weight_vkallocator->mappable;

    VkAccessFlags upload_access = 0;
    VkPipelineStageFlags upload_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    uint32_t src_queue_family_index = VK_QUEUE_FAMILY_IGNORED;
    uint32_t dst_queue_family_index = VK_QUEUE_FAMILY_IGNORED;
    if (mappable)
    {
        upload_access = VK_ACCESS_HOST_WRITE_BIT;
        upload_stage = VK_PIPELINE_STAGE_HOST_BIT;
    }
    else if (!vkdev->info.unified_compute_transfer_queue())
    {
        src_queue_family_index = vkdev->info.transfer_queue_family_index();
        dst_queue_family_index = vkdev->info.compute_queue_family_index();
    }

    // record one upload command buffer for the whole group
    if (!mappable)
    {
        begin_command_buffer(upload_command_buffer);
    }

    pending_copies.clear();
    pending_copies.reserve(weights.size());

    std::vector<VkMat> weight_group;
    weight_group.reserve(weights.size());
    for (size_t i = 0; i < weights.size(); i++)
    {
        const VkMat& src = weights[i];
        if (!is_deferred_buffer(src.data))
            continue;

        const VkMat& dst = resolved[i];
        const VkMat& dst_staging = staging_buffers[i];

        size_t size = dst.buffer_capacity();

        // memcpy src to device or staging, overlapping the preceding compute
        if (dst_staging.data != src.data)
        {
            unsigned char* ptr = (unsigned char*)dst_staging.mapped_ptr();
            memcpy(ptr, src.mapped_ptr(), size);
            dst_staging.allocator->flush(dst_staging.data);

            // stash staging
            if (dst_staging.data != dst.data)
            {
                weight_staging_buffers.push_back(dst_staging);
            }
        }

        if (!mappable)
        {
            append_pending_buffer_copy(pending_copies, dst_staging.buffer(), dst_staging.buffer_offset(), dst.buffer(), dst.buffer_offset(), size);
        }

        // mark resolved weight shader-readonly @ compute
        dst.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        weight_group.push_back(dst);
    }

    if (!mappable && !pending_copies.empty())
    {
        pending_barriers.resize(pending_copies.size());

        // batched barrier upload host-write to transfer-read
        for (size_t i = 0; i < pending_copies.size(); i++)
        {
            pending_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            pending_barriers[i].pNext = 0;
            pending_barriers[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            pending_barriers[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pending_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pending_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pending_barriers[i].buffer = pending_copies[i].src_buffer;
            pending_barriers[i].offset = pending_copies[i].src_offset;
            pending_barriers[i].size = pending_copies[i].size;
        }
        vkCmdPipelineBarrier(upload_command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, (uint32_t)pending_barriers.size(), pending_barriers.data(), 0, 0);

        // batched copies grouped by consecutive (src_buffer, dst_buffer) runs
        record_batched_buffer_copies(upload_command_buffer, pending_copies, pending_copy_regions);

        // batched release of uploaded weights from transfer to compute
        if (!vkdev->info.unified_compute_transfer_queue())
        {
            for (size_t j = 0; j < pending_copies.size(); j++)
            {
                pending_barriers[j].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pending_barriers[j].dstAccessMask = 0;
                pending_barriers[j].srcQueueFamilyIndex = src_queue_family_index;
                pending_barriers[j].dstQueueFamilyIndex = dst_queue_family_index;
                pending_barriers[j].buffer = pending_copies[j].dst_buffer;
                pending_barriers[j].offset = pending_copies[j].dst_offset;
                pending_barriers[j].size = pending_copies[j].size;
            }
            vkCmdPipelineBarrier(upload_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, 0, (uint32_t)pending_barriers.size(), pending_barriers.data(), 0, 0);
        }
    }

    // submit recorded uploads
    int upload_ret = 0;
    if (!mappable)
    {
        end_command_buffer(upload_command_buffer);

        // reset fence
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                upload_ret = -1;
            }
        }

        // acquire queue and reclaim on return
        VkQueue upload_queue = 0;
        if (upload_ret == 0)
        {
            upload_queue = vkdev->acquire_queue(vkdev->info.transfer_queue_family_index());
            if (upload_queue == 0)
            {
                NCNN_LOGE("out of weight transfer queue");
                upload_upload_pending = false;
                upload_ret = -1;
            }
        }

        // submit upload
        if (upload_ret == 0)
        {
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSemaphore signals[2] = {upload_upload_semaphore, upload_compute_semaphore};

            VkSubmitInfo submits[2];
            submits[0].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submits[0].pNext = 0;
            submits[0].waitSemaphoreCount = upload_upload_pending ? 1 : 0;
            submits[0].pWaitSemaphores = &upload_upload_semaphore;
            submits[0].pWaitDstStageMask = &wait_stage;
            submits[0].commandBufferCount = 1;
            submits[0].pCommandBuffers = &upload_command_buffer;
            submits[0].signalSemaphoreCount = 0;
            submits[0].pSignalSemaphores = 0;

            // copies may overlap the preceding compute; notify once for the whole
            // group, after that compute has consumed the preceding ready signal
            submits[1] = submits[0];
            submits[1].waitSemaphoreCount = compute_upload_pending ? 1 : 0;
            submits[1].pWaitSemaphores = &compute_upload_semaphore;
            submits[1].commandBufferCount = 0;
            submits[1].pCommandBuffers = 0;
            submits[1].signalSemaphoreCount = 2;
            submits[1].pSignalSemaphores = signals;

            VkResult ret = vkQueueSubmit(upload_queue, 2, submits, upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                upload_upload_pending = false;
                upload_ret = -1;
            }
            else
            {
                upload_upload_pending = true;
                compute_upload_pending = false;
                upload_compute_pending = true;
            }

            vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), upload_queue);
        }
    }

    // wait before releasing the preceding weights and reusing the compute command buffer
    {
        if (wait_fence(compute_command_fence) != 0)
        {
            // retain both groups while submitted work may still be using them
            weight_buffers.insert(weight_buffers.end(), weight_group.begin(), weight_group.end());
            pending_copies.clear();
            return -1;
        }
        executing = false;
    }

    // the preceding group was consumed by the completed compute,
    // and a group whose upload was not submitted has no pending use
    weight_buffers = weight_group;
    if (upload_ret != 0)
    {
        weight_buffers.clear();
        weight_staging_buffers.clear();
    }

    // reset and begin compute command buffer
    {
        reset_command_buffer(compute_command_buffer);
        begin_command_buffer(compute_command_buffer);
    }

    if (upload_ret != 0)
    {
        pending_copies.clear();
        return -1;
    }

    // acquire the uploaded group @ compute
    // same-family GPU uploads are synchronized by the upload semaphore
    // mapped writes and queue-family transfers still need a buffer barrier
    if (mappable || !vkdev->info.unified_compute_transfer_queue())
    {
        const bool use_coalesced = !mappable && !pending_copies.empty();
        const size_t barrier_count = use_coalesced ? pending_copies.size() : weight_group.size();
        VkPipelineStageFlags src_stage = upload_stage;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor() || use_reorder())
        {
            pending_barriers.resize(barrier_count);
            for (size_t i = 0; i < barrier_count; i++)
            {
                pending_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                pending_barriers[i].pNext = 0;
                pending_barriers[i].srcAccessMask = upload_access;
                pending_barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                pending_barriers[i].srcQueueFamilyIndex = src_queue_family_index;
                pending_barriers[i].dstQueueFamilyIndex = dst_queue_family_index;
                if (use_coalesced)
                {
                    pending_barriers[i].buffer = pending_copies[i].dst_buffer;
                    pending_barriers[i].offset = pending_copies[i].dst_offset;
                    pending_barriers[i].size = pending_copies[i].size;
                }
                else
                {
                    pending_barriers[i].buffer = weight_group[i].buffer();
                    pending_barriers[i].offset = weight_group[i].buffer_offset();
                    pending_barriers[i].size = weight_group[i].buffer_capacity();
                }
            }
            vkCmdPipelineBarrier(compute_command_buffer, src_stage, dst_stage, 0, 0, 0, (uint32_t)barrier_count, pending_barriers.data(), 0, 0);
            compute_has_commands = true;
        }
        else
        {
            VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[barrier_count];
            for (size_t i = 0; i < barrier_count; i++)
            {
                barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barriers[i].pNext = 0;
                barriers[i].srcAccessMask = upload_access;
                barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                barriers[i].srcQueueFamilyIndex = src_queue_family_index;
                barriers[i].dstQueueFamilyIndex = dst_queue_family_index;
                if (use_coalesced)
                {
                    barriers[i].buffer = pending_copies[i].dst_buffer;
                    barriers[i].offset = pending_copies[i].dst_offset;
                    barriers[i].size = pending_copies[i].size;
                }
                else
                {
                    barriers[i].buffer = weight_group[i].buffer();
                    barriers[i].offset = weight_group[i].buffer_offset();
                    barriers[i].size = weight_group[i].buffer_capacity();
                }
            }

            record r;
            r.type = record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = (uint32_t)barrier_count;
            r.buffer_barrers.barriers = barriers;
            add_record(r);
        }
    }

    pending_copies.clear();

    return 0;
}

VkCommandReorderer& VkComputePrivate::ensure_reorderer()
{
    if (!reorderer)
        reorderer = new VkCommandReorderer();
    reorderer->set_mode(reorder_mode);
    return *reorderer;
}

void VkComputePrivate::update_buffer_state_on_record(VkBufferMemory* data, VkAccessFlags dst_access, VkPipelineStageFlags dst_stage, bool is_write, bool is_full_range)
{
    if (is_write)
    {
        data->access_flags = dst_access;
        data->stage_flags = dst_stage;
        return;
    }

    // read-only weights may be shared by concurrent compute instances
    if ((data->access_flags & dst_access) == dst_access
        && (data->stage_flags & dst_stage) == dst_stage
        && (data->access_flags & VK_CMD_ALL_WRITE_ACCESS_BITS) == 0)
    {
        return;
    }

    if (!is_full_range && (data->access_flags & VK_CMD_ALL_WRITE_ACCESS_BITS) != 0)
    {
        // preserve write bits on sibling sub-views sharing this VkBufferMemory
        data->access_flags |= dst_access;
        data->stage_flags |= dst_stage;
        return;
    }

    if ((data->access_flags & VK_CMD_ALL_WRITE_ACCESS_BITS) != 0 || data->access_flags == 0)
    {
        data->access_flags = dst_access;
        data->stage_flags = dst_stage;
    }
    else
    {
        data->access_flags |= dst_access;
        data->stage_flags |= dst_stage;
    }
}

void VkComputePrivate::flush_pending_commands()
{
    if (use_reorder())
    {
        flush_reorder_commands();
    }
    if (!vkdev->info.support_VK_KHR_push_descriptor() && !delayed_records.empty())
    {
        flush_records();
    }
}

void VkComputePrivate::flush_reorder_commands()
{
    if (!reorderer || reorderer->empty())
        return;

    const bool stats_enabled = is_command_reorder_stats_enabled_by_env();
    VkCommandReorderStats stats;
    memset(&stats, 0, sizeof(stats));

    reorderer->build_plan(reorder_plan_cmds, reorder_plan_layers, reorder_plan_batches,
                          reorder_plan_buf_barriers, reorder_plan_img_barriers,
                          reorder_plan_final_images, stats_enabled ? &stats : 0);

    last_bound_pipeline = 0;

    for (size_t li = 0; li < reorder_plan_layers.size(); li++)
    {
        const VkReorderLayerPlan& layer = reorder_plan_layers[li];

        for (uint32_t bi = 0; bi < layer.barrier_batch_count; bi++)
        {
            const VkBarrierBatch& batch = reorder_plan_batches[layer.barrier_batch_offset + bi];
            const VkBufferMemoryBarrier* buf_barriers = batch.buffer_count ? &reorder_plan_buf_barriers[batch.buffer_offset] : 0;
            const VkImageMemoryBarrier* img_barriers = batch.image_count ? &reorder_plan_img_barriers[batch.image_offset] : 0;

            vkCmdPipelineBarrier(compute_command_buffer, batch.src_stage, batch.dst_stage, 0, 0, 0, batch.buffer_count, buf_barriers, batch.image_count, img_barriers);
        }

        for (uint32_t ci = 0; ci < layer.cmd_count; ci++)
        {
            VkReorderCmd* cmd = reorder_plan_cmds[layer.cmd_offset + ci];

            switch (cmd->kind)
            {
            case VK_REORDER_CMD_DISPATCH:
            {
                const VkReorderDispatchPayload& dp = cmd->dispatch;
                if (!dp.shader_info)
                    break;

                const ShaderInfo& shader_info = *dp.shader_info;
                const uint32_t total_desc = dp.desc_buffer_count + dp.desc_image_count;
                const int loop_binding_count = std::min((int)total_desc, (int)shader_info.binding_count);

#if NCNN_COVERAGE
                vkCmdBindPipeline(compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, dp.vk_pipeline);
                last_bound_pipeline = dp.vk_pipeline;
                vkdev->bind_shader_coverage(compute_command_buffer, dp.vk_pipeline_layout);
#else
                if (dp.vk_pipeline != last_bound_pipeline)
                {
                    vkCmdBindPipeline(compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, dp.vk_pipeline);
                    last_bound_pipeline = dp.vk_pipeline;
                }
#endif

                if (total_desc > 0)
                {
                    union descriptor_info_storage
                    {
                        VkDescriptorBufferInfo buffer_info[16];
                        VkDescriptorImageInfo image_info[16];
                        unsigned char raw[sizeof(VkDescriptorBufferInfo) * 16 > sizeof(VkDescriptorImageInfo) * 16 ? sizeof(VkDescriptorBufferInfo) * 16 : sizeof(VkDescriptorImageInfo) * 16];
                    } storage;

                    std::vector<unsigned char> descriptorInfos_heap;
                    unsigned char* descriptorInfos_data = storage.raw;
                    if ((int)total_desc > 16)
                    {
                        descriptorInfos_heap.resize(sizeof(VkDescriptorBufferInfo) * dp.desc_buffer_count + sizeof(VkDescriptorImageInfo) * dp.desc_image_count);
                        descriptorInfos_data = descriptorInfos_heap.data();
                    }

                    unsigned char* p_descriptorInfos = descriptorInfos_data;
                    int descriptorBufferInfo_index = 0;
                    int descriptorImageInfo_index = 0;
                    bool descriptor_data_ok = true;
                    for (int i = 0; i < loop_binding_count; i++)
                    {
                        int binding_type = shader_info.binding_types[i];

                        if (binding_type == 1)
                        {
                            if (descriptorBufferInfo_index >= (int)dp.desc_buffer_count)
                            {
                                descriptor_data_ok = false;
                                break;
                            }
                            const VkReorderDescBuffer& db = dp.desc_buffers[descriptorBufferInfo_index++];

                            VkDescriptorBufferInfo descriptorBufferInfo;
                            if (db.is_dummy)
                            {
                                VkMat dummy = vkdev->get_dummy_buffer();
                                descriptorBufferInfo.buffer = dummy.buffer();
                                descriptorBufferInfo.offset = dummy.buffer_offset();
                                descriptorBufferInfo.range = dummy.buffer_capacity();
                            }
                            else
                            {
                                descriptorBufferInfo.buffer = db.buffer;
                                descriptorBufferInfo.offset = db.offset;
                                descriptorBufferInfo.range = db.size;
                            }

                            memcpy(p_descriptorInfos, &descriptorBufferInfo, sizeof(VkDescriptorBufferInfo));
                            p_descriptorInfos += sizeof(VkDescriptorBufferInfo);
                        }
                        else
                        {
                            if (descriptorImageInfo_index >= (int)dp.desc_image_count)
                            {
                                descriptor_data_ok = false;
                                break;
                            }
                            const VkReorderDescImage& di = dp.desc_images[descriptorImageInfo_index++];

                            VkDescriptorImageInfo descriptorImageInfo;
                            descriptorImageInfo.sampler = 0;
                            if (di.is_dummy)
                            {
                                VkImageMat dummy = di.is_readonly_sampler ? vkdev->get_dummy_image_readonly() : vkdev->get_dummy_image();
                                descriptorImageInfo.imageView = dummy.imageview();
                                descriptorImageInfo.imageLayout = di.fallback_layout;
                            }
                            else
                            {
                                descriptorImageInfo.imageView = di.image_view;
                                descriptorImageInfo.imageLayout = di.resolved_layout;
                            }

                            memcpy(p_descriptorInfos, &descriptorImageInfo, sizeof(VkDescriptorImageInfo));
                            p_descriptorInfos += sizeof(VkDescriptorImageInfo);
                        }
                    }

                    if (!descriptor_data_ok)
                        break;

                    if (vkdev->info.support_VK_KHR_push_descriptor())
                    {
                        vkdev->vkCmdPushDescriptorSetWithTemplateKHR(compute_command_buffer, dp.descriptor_update_template, dp.vk_pipeline_layout, 0, descriptorInfos_data);
                    }
                    else
                    {
                        int storage_image_count = 0;
                        int sampler_binding_count = 0;
                        for (int i = 0; i < loop_binding_count; i++)
                        {
                            int binding_type = shader_info.binding_types[i];
                            if (binding_type == 2)
                                storage_image_count++;
                            else if (binding_type == 3)
                                sampler_binding_count++;
                        }

                        VkDescriptorPoolSize poolSizes[3];
                        uint32_t pool_size_count = 0;
                        if (dp.desc_buffer_count > 0)
                        {
                            poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                            poolSizes[pool_size_count].descriptorCount = dp.desc_buffer_count;
                            pool_size_count++;
                        }
                        if (storage_image_count > 0)
                        {
                            poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            poolSizes[pool_size_count].descriptorCount = storage_image_count;
                            pool_size_count++;
                        }
                        if (sampler_binding_count > 0)
                        {
                            poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            poolSizes[pool_size_count].descriptorCount = sampler_binding_count;
                            pool_size_count++;
                        }

                        VkDescriptorSet descriptorset = allocate_descriptorset(dp.descriptorset_layout, poolSizes, pool_size_count);
                        if (!descriptorset)
                            break;
                        descriptorsets.push_back(descriptorset);

                        if (vkdev->info.support_VK_KHR_descriptor_update_template())
                        {
                            vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, dp.descriptor_update_template, descriptorInfos_data);
                        }
                        else
                        {
                            VkWriteDescriptorSet write_stack[16];
                            std::vector<VkWriteDescriptorSet> write_heap;
                            VkWriteDescriptorSet* writeDescriptorSets = write_stack;
                            if (loop_binding_count > 16)
                            {
                                write_heap.resize(loop_binding_count);
                                writeDescriptorSets = write_heap.data();
                            }

                            const unsigned char* p_info = descriptorInfos_data;
                            for (int i = 0; i < loop_binding_count; i++)
                            {
                                int binding_type = shader_info.binding_types[i];

                                writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                writeDescriptorSets[i].pNext = 0;
                                writeDescriptorSets[i].dstSet = descriptorset;
                                writeDescriptorSets[i].dstBinding = i;
                                writeDescriptorSets[i].dstArrayElement = 0;
                                writeDescriptorSets[i].descriptorCount = 1;
                                writeDescriptorSets[i].pTexelBufferView = 0;

                                if (binding_type == 1)
                                {
                                    writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                                    writeDescriptorSets[i].pImageInfo = 0;
                                    writeDescriptorSets[i].pBufferInfo = (const VkDescriptorBufferInfo*)p_info;

                                    p_info += sizeof(VkDescriptorBufferInfo);
                                }
                                else if (binding_type == 2)
                                {
                                    writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                                    writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_info;
                                    writeDescriptorSets[i].pBufferInfo = 0;

                                    p_info += sizeof(VkDescriptorImageInfo);
                                }
                                else // if (binding_type == 3)
                                {
                                    writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                    writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_info;
                                    writeDescriptorSets[i].pBufferInfo = 0;

                                    p_info += sizeof(VkDescriptorImageInfo);
                                }
                            }

                            if (loop_binding_count > 0)
                                vkUpdateDescriptorSets(vkdev->vkdevice(), loop_binding_count, writeDescriptorSets, 0, 0);
                        }

                        vkCmdBindDescriptorSets(compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, dp.vk_pipeline_layout, 0, 1, &descriptorset, 0, 0);
                    }
                }

                {
                    const uint32_t group_count_x = dp.group_count_x;
                    const uint32_t group_count_y = dp.group_count_y;
                    const uint32_t group_count_z = dp.group_count_z;
                    const uint32_t max_group_count_x = dp.max_group_count_x;
                    const uint32_t max_group_count_y = dp.max_group_count_y;
                    const uint32_t max_group_count_z = dp.max_group_count_z;

                    vk_constant_type values_stack[64];
                    std::vector<vk_constant_type> values_heap;
                    vk_constant_type* values = values_stack;
                    const uint32_t value_count = dp.base_constant_count + 6;
                    if (value_count > 64)
                    {
                        values_heap.resize(value_count);
                        values = values_heap.data();
                    }
                    uint32_t constant_size = value_count * sizeof(vk_constant_type);
                    const vk_constant_type* base_constants = (const vk_constant_type*)dp.base_constants;
                    for (uint32_t i = 0; i < dp.base_constant_count; i++)
                        values[i] = base_constants[i];
                    values[dp.base_constant_count + 3].u32 = group_count_x;
                    values[dp.base_constant_count + 4].u32 = group_count_y;
                    values[dp.base_constant_count + 5].u32 = group_count_z;

                    for (uint64_t z = 0; z < group_count_z; z += max_group_count_z)
                    {
                        for (uint64_t y = 0; y < group_count_y; y += max_group_count_y)
                        {
                            for (uint64_t x = 0; x < group_count_x; x += max_group_count_x)
                            {
                                values[dp.base_constant_count + 0].u32 = (uint32_t)x;
                                values[dp.base_constant_count + 1].u32 = (uint32_t)y;
                                values[dp.base_constant_count + 2].u32 = (uint32_t)z;

                                uint32_t gx = (uint32_t)std::min((uint64_t)max_group_count_x, (uint64_t)group_count_x - x);
                                uint32_t gy = (uint32_t)std::min((uint64_t)max_group_count_y, (uint64_t)group_count_y - y);
                                uint32_t gz = (uint32_t)std::min((uint64_t)max_group_count_z, (uint64_t)group_count_z - z);

                                vkCmdPushConstants(compute_command_buffer, dp.vk_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, constant_size, values);
                                vkCmdDispatch(compute_command_buffer, gx, gy, gz);
                            }
                        }
                    }
                }

                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_COPY_BUFFER:
            {
                vkCmdCopyBuffer(compute_command_buffer, cmd->copy_buffer.src, cmd->copy_buffer.dst, cmd->copy_buffer.region_count, cmd->copy_buffer.regions);
                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_COPY_IMAGE:
            {
                vkCmdCopyImage(compute_command_buffer, cmd->copy_image.src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cmd->copy_image.dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cmd->copy_image.region_count, cmd->copy_image.regions);
                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_COPY_BUF_TO_IMG:
            {
                vkCmdCopyBufferToImage(compute_command_buffer, cmd->copy_buf_to_img.src, cmd->copy_buf_to_img.dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cmd->copy_buf_to_img.region_count, cmd->copy_buf_to_img.regions);
                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_COPY_IMG_TO_BUF:
            {
                vkCmdCopyImageToBuffer(compute_command_buffer, cmd->copy_img_to_buf.src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cmd->copy_img_to_buf.dst, cmd->copy_img_to_buf.region_count, cmd->copy_img_to_buf.regions);
                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_HOST_READ_SYNC:
            {
                // host visibility barriers are covered by the layer barrier batches
                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_BARRIER_FENCE:
            {
#if NCNN_BENCHMARK
                if (query_pool)
                {
                    vkCmdWriteTimestamp(compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, cmd->fence.query);
                }
#endif // NCNN_BENCHMARK
                compute_has_commands = true;
                break;
            }
            case VK_REORDER_CMD_IMPORT_AHB:
            {
#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
                const VkReorderImportAhbPayload& ap = cmd->import_ahb;
                const ReorderImportAhbInfo* info = (const ReorderImportAhbInfo*)ap.pipeline;
                if (!info)
                    break;

#if NCNN_COVERAGE
                vkCmdBindPipeline(compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, info->pipeline);
                last_bound_pipeline = info->pipeline;
                vkdev->bind_shader_coverage(compute_command_buffer, info->pipeline_layout);
#else
                if (info->pipeline != last_bound_pipeline)
                {
                    vkCmdBindPipeline(compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, info->pipeline);
                    last_bound_pipeline = info->pipeline;
                }
#endif

                VkDescriptorImageInfo descriptorImageInfo;
                descriptorImageInfo.sampler = info->sampler;
                descriptorImageInfo.imageView = ap.src_image ? ap.src_image->imageview : 0;
                descriptorImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                VkDescriptorBufferInfo descriptorBufferInfo;
                descriptorBufferInfo.buffer = ap.dst_buffer;
                descriptorBufferInfo.offset = ap.dst_offset;
                descriptorBufferInfo.range = ap.dst_size;

                struct ImportAndroidHardwareBufferDescriptorInfo
                {
                    VkDescriptorImageInfo imageInfo;
                    VkDescriptorBufferInfo bufferInfo;
                    VkDescriptorBufferInfo buffer4Info;
                };

                if (vkdev->info.support_VK_KHR_push_descriptor())
                {
                    ImportAndroidHardwareBufferDescriptorInfo dinfo;
                    dinfo.imageInfo = descriptorImageInfo;
                    dinfo.bufferInfo = descriptorBufferInfo;
                    dinfo.buffer4Info = descriptorBufferInfo;

                    vkdev->vkCmdPushDescriptorSetWithTemplateKHR(compute_command_buffer, info->descriptor_update_template, info->pipeline_layout, 0, &dinfo);
                }
                else
                {
                    VkDescriptorPoolSize poolSizes[2];
                    poolSizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    poolSizes[0].descriptorCount = 1;
                    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    poolSizes[1].descriptorCount = 2;

                    VkDescriptorSet descriptorset = allocate_descriptorset(info->descriptorset_layout, poolSizes, 2);
                    if (!descriptorset)
                        break;
                    descriptorsets.push_back(descriptorset);

                    if (vkdev->info.support_VK_KHR_descriptor_update_template())
                    {
                        ImportAndroidHardwareBufferDescriptorInfo dinfo;
                        dinfo.imageInfo = descriptorImageInfo;
                        dinfo.bufferInfo = descriptorBufferInfo;
                        dinfo.buffer4Info = descriptorBufferInfo;

                        vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, info->descriptor_update_template, &dinfo);
                    }
                    else
                    {
                        VkWriteDescriptorSet writeDescriptorSets[3];
                        writeDescriptorSets[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writeDescriptorSets[0].pNext = 0;
                        writeDescriptorSets[0].dstSet = descriptorset;
                        writeDescriptorSets[0].dstBinding = 0;
                        writeDescriptorSets[0].dstArrayElement = 0;
                        writeDescriptorSets[0].descriptorCount = 1;
                        writeDescriptorSets[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        writeDescriptorSets[0].pImageInfo = &descriptorImageInfo;
                        writeDescriptorSets[0].pBufferInfo = 0;
                        writeDescriptorSets[0].pTexelBufferView = 0;
                        writeDescriptorSets[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writeDescriptorSets[1].pNext = 0;
                        writeDescriptorSets[1].dstSet = descriptorset;
                        writeDescriptorSets[1].dstBinding = 1;
                        writeDescriptorSets[1].dstArrayElement = 0;
                        writeDescriptorSets[1].descriptorCount = 1;
                        writeDescriptorSets[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writeDescriptorSets[1].pImageInfo = 0;
                        writeDescriptorSets[1].pBufferInfo = &descriptorBufferInfo;
                        writeDescriptorSets[1].pTexelBufferView = 0;
                        writeDescriptorSets[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writeDescriptorSets[2].pNext = 0;
                        writeDescriptorSets[2].dstSet = descriptorset;
                        writeDescriptorSets[2].dstBinding = 2;
                        writeDescriptorSets[2].dstArrayElement = 0;
                        writeDescriptorSets[2].descriptorCount = 1;
                        writeDescriptorSets[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writeDescriptorSets[2].pImageInfo = 0;
                        writeDescriptorSets[2].pBufferInfo = &descriptorBufferInfo;
                        writeDescriptorSets[2].pTexelBufferView = 0;

                        vkUpdateDescriptorSets(vkdev->vkdevice(), 3, writeDescriptorSets, 0, 0);
                    }

                    vkCmdBindDescriptorSets(compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, info->pipeline_layout, 0, 1, &descriptorset, 0, 0);
                }

                uint32_t values[6] = {0, 0, 0, info->group_count_x, info->group_count_y, info->group_count_z};
                vkCmdPushConstants(compute_command_buffer, info->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(values), values);
                vkCmdDispatch(compute_command_buffer, info->group_count_x, info->group_count_y, info->group_count_z);
                compute_has_commands = true;
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API
                break;
            }
            default:
                break;
            }
        }
    }

    for (size_t i = 0; i < reorder_plan_final_images.size(); i++)
    {
        const ImageState& st = reorder_plan_final_images[i];
        if (!st.image_mem)
            continue;
        st.image_mem->access_flags = st.cur_access;
        st.image_mem->stage_flags = st.cur_stage;
        st.image_mem->image_layout = st.cur_layout;
    }

    if (stats_enabled)
    {
        NCNN_LOGE("vulkan command reorder: cmd_count=%u layer_count=%u barrier_batch_count=%u buffer_barrier_count=%u image_barrier_count=%u war_zero_flush_count=%u dispatch_count=%u copy_count=%u max_layer_width=%u reorder_time_us=%.1f",
                  stats.cmd_count, stats.layer_count, stats.barrier_batch_count, stats.buffer_barrier_count, stats.image_barrier_count, stats.war_zero_flush_count, stats.dispatch_count, stats.copy_count, stats.max_layer_width, stats.reorder_time_us);
    }

    reorderer->reset();
}

void VkComputePrivate::flush_records()
{
    for (size_t i = 0; i < delayed_records.size(); i++)
    {
        const record& r = delayed_records[i];

        switch (r.type)
        {
        case record::TYPE_copy_buffer:
        {
            vkCmdCopyBuffer(compute_command_buffer, r.copy_buffer.src, r.copy_buffer.dst, r.copy_buffer.region_count, r.copy_buffer.regions);
            break;
        }
        case record::TYPE_copy_image:
        {
            vkCmdCopyImage(compute_command_buffer, r.copy_image.src, r.copy_image.src_layout, r.copy_image.dst, r.copy_image.dst_layout, r.copy_image.region_count, r.copy_image.regions);
            break;
        }
        case record::TYPE_copy_buffer_to_image:
        {
            vkCmdCopyBufferToImage(compute_command_buffer, r.copy_buffer_to_image.src, r.copy_buffer_to_image.dst, r.copy_buffer_to_image.layout, r.copy_buffer_to_image.region_count, r.copy_buffer_to_image.regions);
            break;
        }
        case record::TYPE_copy_image_to_buffer:
        {
            vkCmdCopyImageToBuffer(compute_command_buffer, r.copy_image_to_buffer.src, r.copy_image_to_buffer.layout, r.copy_image_to_buffer.dst, r.copy_image_to_buffer.region_count, r.copy_image_to_buffer.regions);
            break;
        }
        case record::TYPE_bind_pipeline:
        {
            vkCmdBindPipeline(compute_command_buffer, r.bind_pipeline.bind_point, r.bind_pipeline.pipeline);
            last_bound_pipeline = r.bind_pipeline.pipeline;
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(compute_command_buffer, r.bind_pipeline.pipeline_layout);
#endif
            break;
        }
        case record::TYPE_bind_descriptorsets:
        {
            vkCmdBindDescriptorSets(compute_command_buffer, r.bind_descriptorsets.bind_point, r.bind_descriptorsets.pipeline_layout, 0, r.bind_descriptorsets.descriptorset_count, &descriptorsets[r.bind_descriptorsets.descriptorset_offset], 0, 0);
            break;
        }
        case record::TYPE_push_constants:
        {
            vkCmdPushConstants(compute_command_buffer, r.push_constants.pipeline_layout, r.push_constants.stage_flags, 0, r.push_constants.size, r.push_constants.values);
            break;
        }
        case record::TYPE_dispatch:
        {
            vkCmdDispatch(compute_command_buffer, r.dispatch.group_count_x, r.dispatch.group_count_y, r.dispatch.group_count_z);
            break;
        }
        case record::TYPE_memory_barrers:
        {
            vkCmdPipelineBarrier(compute_command_buffer, r.memory_barrers.src_stage, r.memory_barrers.dst_stage, 0, r.memory_barrers.barrier_count, r.memory_barrers.barriers, 0, 0, 0, 0);
            break;
        }
        case record::TYPE_buffer_barrers:
        {
            vkCmdPipelineBarrier(compute_command_buffer, r.buffer_barrers.src_stage, r.buffer_barrers.dst_stage, 0, 0, 0, r.buffer_barrers.barrier_count, r.buffer_barrers.barriers, 0, 0);
            break;
        }
        case record::TYPE_image_barrers:
        {
            vkCmdPipelineBarrier(compute_command_buffer, r.image_barrers.src_stage, r.image_barrers.dst_stage, 0, 0, 0, 0, 0, r.image_barrers.barrier_count, r.image_barrers.barriers);
            break;
        }
#if NCNN_BENCHMARK
        case record::TYPE_write_timestamp:
        {
            if (query_pool)
            {
                vkCmdWriteTimestamp(compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, r.write_timestamp.query);
            }
            break;
        }
#endif // NCNN_BENCHMARK
        case record::TYPE_post_download:
        case record::TYPE_post_cast_float16_to_float32:
        case record::TYPE_post_cast_bfloat16_to_float32:
        default:
            break;
        }
    }
}

void VkComputePrivate::clear_records(bool all)
{
    size_t remaining = 0;
    for (size_t i = 0; i < delayed_records.size(); i++)
    {
        const record& r = delayed_records[i];
        switch (r.type)
        {
        case record::TYPE_copy_buffer:
            delete[] r.copy_buffer.regions;
            break;
        case record::TYPE_copy_image:
            delete[] r.copy_image.regions;
            break;
        case record::TYPE_copy_buffer_to_image:
            delete[] r.copy_buffer_to_image.regions;
            break;
        case record::TYPE_copy_image_to_buffer:
            delete[] r.copy_image_to_buffer.regions;
            break;
        case record::TYPE_push_constants:
            delete[] (const unsigned char*)r.push_constants.values;
            break;
        case record::TYPE_memory_barrers:
            delete[] r.memory_barrers.barriers;
            break;
        case record::TYPE_buffer_barrers:
            delete[] r.buffer_barrers.barriers;
            break;
        case record::TYPE_image_barrers:
            delete[] r.image_barrers.barriers;
            break;
        default:
            break;
        }
        if (!all && (r.type == record::TYPE_post_download || r.type == record::TYPE_post_cast_float16_to_float32 || r.type == record::TYPE_post_cast_bfloat16_to_float32))
            delayed_records[remaining++] = r;
    }
    delayed_records.resize(remaining);

    coalesce_buffer_barriers.clear();
    coalesce_buffer_barrier_runs.clear();
    coalesce_image_barriers.clear();
    coalesce_image_barrier_runs.clear();

    if (all && reorderer)
    {
        reorderer->reset();
    }

    if (all)
    {
        // safe to release retained images only after GPU completion (clear_records(false)
        // runs before submit) or when discarding unsubmitted commands
        pending_image_refs.clear();
    }
}

VkCompute::VkCompute(const VulkanDevice* _vkdev)
    : vkdev(_vkdev), d(new VkComputePrivate(_vkdev))
{
}

VkCompute::~VkCompute()
{
    delete d;
}

void VkCompute::record_upload(const Mat& src, VkMat& dst, const Option& opt)
{
    // NCNN_LOGE("record_upload buffer");

    Mat src_fp16;
    if (src.elemsize == src.elempack * 4u)
    {
        // cpu cast to fp16 (discrete gpu)
        if (vkdev->info.type() == 0 && (opt.use_bf16_storage || opt.use_bf16_packed))
        {
            ncnn::cast_float32_to_bfloat16(src, src_fp16, opt);
        }
        else if (vkdev->info.type() == 0 && (opt.use_fp16_storage || opt.use_fp16_packed))
        {
            ncnn::cast_float32_to_float16(src, src_fp16, opt);
        }
        else
        {
            src_fp16 = src;
        }
    }
    else
    {
        src_fp16 = src;
    }

    // vkdev->convert_packing only handles elempack=1/4
    if (src_fp16.elempack > 4)
    {
        Mat src_fp16_pack4;
        ncnn::convert_packing(src_fp16, src_fp16_pack4, 4, opt);
        src_fp16 = src_fp16_pack4;
    }

    // upload
    VkMat dst_staging;
    dst_staging.create_like(src_fp16, opt.staging_vkallocator);
    if (dst_staging.empty())
        return;

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);

    //     NCNN_LOGE("upload_staging_buffer %p  ->   %p +%d ~%d", src_fp16.data, dst_staging.buffer(), dst_staging.buffer_offset(), dst_staging.buffer_capacity());

    // memcpy src to device
    for (int b = 0; b < src_fp16.n; b++)
    {
        const Mat src_b = src_fp16.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    // mark device host-write @ null
    dst_staging.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
    dst_staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;

    // resolve dst_elempack
    int dims = src_fp16.dims;
    int elemcount = 0;
    if (dims == 1) elemcount = src_fp16.elempack * src_fp16.w;
    if (dims == 2) elemcount = src_fp16.elempack * src_fp16.h;
    if (dims == 3 || dims == 4) elemcount = src_fp16.elempack * src_fp16.c;

    int dst_elempack = elemcount % 4 == 0 ? 4 : 1;

    // gpu cast to fp16 on the fly (integrated gpu)
    int cast_type_to = 0;
    if (vkdev->info.type() != 0)
    {
        if (opt.use_bf16_storage || opt.use_bf16_packed)
            cast_type_to = 5;
        else if (opt.use_fp16_storage || opt.use_fp16_packed)
            cast_type_to = 2;
        else
            cast_type_to = 1;
    }
    vkdev->convert_packing(dst_staging, dst, dst_elempack, cast_type_to, *this, opt);
}

void VkCompute::record_download(const VkMat& src, Mat& dst, const Option& opt)
{
    // NCNN_LOGE("record_download buffer");

    // resolve dst_elempack
    int dims = src.dims;
    int elemcount = 0;
    if (dims == 1) elemcount = src.elempack * src.w;
    if (dims == 2) elemcount = src.elempack * src.h;
    if (dims == 3 || dims == 4) elemcount = src.elempack * src.c;

    int dst_elempack = 1;
    if (opt.use_packing_layout)
        dst_elempack = elemcount % 4 == 0 ? 4 : 1;
    else
        dst_elempack = 1;

    // gpu cast to fp32 on the fly (integrated gpu)
    Option opt_staging = opt;
    if (!opt_staging.blob_vkallocator->mappable || !opt_staging.blob_vkallocator->cached)
    {
        // On an integrated gpu the blob allocator prefers DEVICE_LOCAL|HOST_VISIBLE
        // "unified" memory, which is mappable but WRITE-COMBINED, not HOST_CACHED.
        // Uploading to it is fast, but memcpy'ing OUT of it is uncached-read slow --
        // measured 0.33 GB/s against 10.3 GB/s for upload on Radeon 8060S. Route the
        // download through the staging allocator, which requests HOST_CACHED.
        opt_staging.blob_vkallocator = opt.staging_vkallocator;
    }
    int cast_type_to = 0;
    if (vkdev->info.type() != 0)
    {
        cast_type_to = 1;
    }

    if (src.elemsize == src.elempack * 1u)
    {
        cast_type_to = 4;
    }

    VkMat dst_staging;
    vkdev->convert_packing(src, dst_staging, dst_elempack, cast_type_to, *this, opt_staging);

    // barrier device any @ compute to host-read @ compute
    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_HOST_READ_SYNC);
        VkReorderBufferAccess* buffer_access = reorderer.arena().alloc_array<VkReorderBufferAccess>(1);
        VkBufferMemory* data = dst_staging.data;
        buffer_access->buffer = dst_staging.buffer();
        buffer_access->offset = data->offset;
        buffer_access->size = data->capacity;
        buffer_access->init_access = data->access_flags;
        buffer_access->init_stage = data->stage_flags;
        buffer_access->dst_access = VK_ACCESS_HOST_READ_BIT;
        buffer_access->dst_stage = VK_PIPELINE_STAGE_HOST_BIT;
        buffer_access->is_write = false;
        cmd->buffer_accesses = buffer_access;
        cmd->buffer_access_count = 1;

        reorderer.capture_initial_buffer_state(data->buffer, data->offset, data->capacity, data->access_flags, data->stage_flags);
        VkComputePrivate::update_buffer_state_on_record(data, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT, false);

        d->compute_has_commands = true;
    }
    else if (dst_staging.data->access_flags & VK_ACCESS_HOST_WRITE_BIT || dst_staging.data->stage_flags != VK_PIPELINE_STAGE_HOST_BIT)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = dst_staging.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = dst_staging.buffer();
        barrier.offset = dst_staging.data->offset;
        barrier.size = dst_staging.data->capacity;

        VkPipelineStageFlags src_stage = dst_staging.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_HOST_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);
        d->flush_pending_barriers();

        // mark device host-read @ any
        dst_staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
        dst_staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    }

    // create dst
    Mat dst_fp16;
    dst_fp16.create_like(dst_staging, opt.blob_allocator);
    if (dst_fp16.empty())
        return;

    // download
    d->download_post_buffers.push_back(dst_staging);
    d->download_post_mats_fp16.push_back(dst_fp16);

    // post memcpy device to dst
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_post_download;
        r.post_download.download_post_buffer_mat_offset = d->download_post_buffers.size() - 1;
        r.post_download.download_post_mat_fp16_offset = d->download_post_mats_fp16.size() - 1;
        d->delayed_records.push_back(r);
    }

    // cast to fp32 (discrete gpu)
    if (dst_fp16.elemsize == dst_fp16.elempack * 2u)
    {
        if (vkdev->info.type() == 0 && (opt.use_bf16_storage || opt.use_bf16_packed))
        {
            int dims = dst_fp16.dims;
            if (dims == 1)
                dst.create(dst_fp16.w, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 2)
                dst.create(dst_fp16.w, dst_fp16.h, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 3)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 4)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.d, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);

            d->download_post_mats.push_back(dst);

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_post_cast_bfloat16_to_float32;
            r.post_cast_bfloat16_to_float32.download_post_mat_bf16_offset = d->download_post_mats_fp16.size() - 1;
            r.post_cast_bfloat16_to_float32.download_post_mat_offset = d->download_post_mats.size() - 1;
            r.post_cast_bfloat16_to_float32.num_threads = opt.num_threads;
            d->delayed_records.push_back(r);
        }
        else if (vkdev->info.type() == 0 && (opt.use_fp16_storage || opt.use_fp16_packed))
        {
            int dims = dst_fp16.dims;
            if (dims == 1)
                dst.create(dst_fp16.w, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 2)
                dst.create(dst_fp16.w, dst_fp16.h, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 3)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 4)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.d, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);

            d->download_post_mats.push_back(dst);

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_post_cast_float16_to_float32;
            r.post_cast_float16_to_float32.download_post_mat_fp16_offset = d->download_post_mats_fp16.size() - 1;
            r.post_cast_float16_to_float32.download_post_mat_offset = d->download_post_mats.size() - 1;
            r.post_cast_float16_to_float32.num_threads = opt.num_threads;
            d->delayed_records.push_back(r);
        }
        else
        {
            dst = dst_fp16;
        }
    }
    else
    {
        dst = dst_fp16;
    }
}

void VkCompute::record_clone(const Mat& src, VkMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone host to buffer");

    // host to staging
    VkMat dst_staging;
    dst_staging.create_like(src, opt.staging_vkallocator);
    if (dst_staging.empty())
        return;

    // memcpy src to device
    for (int b = 0; b < src.n; b++)
    {
        const Mat src_b = src.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    // mark device host-write @ null
    dst_staging.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
    dst_staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;

    // staging to device
    record_clone(dst_staging, dst, opt);

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
}

void VkCompute::record_clone(const Mat& src, VkImageMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone host to image");

    // host to staging
    VkMat dst_staging;
    Option opt_staging = opt;
    opt_staging.blob_vkallocator = opt.staging_vkallocator;
    record_clone(src, dst_staging, opt_staging);

    // staging to image
    record_clone(dst_staging, dst, opt);

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
}

void VkCompute::record_clone(const VkMat& src, Mat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone buffer to host");

    if (!src.mapped_ptr() || is_deferred_buffer(src.data))
    {
        // device to staging
        VkMat src_staging;
        Option opt_staging = opt;
        opt_staging.blob_vkallocator = opt.staging_vkallocator;
        record_clone(src, src_staging, opt_staging);
        if (src_staging.empty())
        {
            dst.release();
            return;
        }

        // staging to host
        record_clone(src_staging, dst, opt);

        return;
    }

    // create dst
    dst.create_like(src, opt.blob_allocator);
    if (dst.empty())
        return;

    // barrier device any @ compute to host-read @ compute
    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_HOST_READ_SYNC);
        VkReorderBufferAccess* buffer_access = reorderer.arena().alloc_array<VkReorderBufferAccess>(1);
        VkBufferMemory* data = src.data;
        buffer_access->buffer = src.buffer();
        buffer_access->offset = data->offset;
        buffer_access->size = data->capacity;
        buffer_access->init_access = data->access_flags;
        buffer_access->init_stage = data->stage_flags;
        buffer_access->dst_access = VK_ACCESS_HOST_READ_BIT;
        buffer_access->dst_stage = VK_PIPELINE_STAGE_HOST_BIT;
        buffer_access->is_write = false;
        cmd->buffer_accesses = buffer_access;
        cmd->buffer_access_count = 1;

        reorderer.capture_initial_buffer_state(data->buffer, data->offset, data->capacity, data->access_flags, data->stage_flags);
        VkComputePrivate::update_buffer_state_on_record(data, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT, false);

        d->compute_has_commands = true;
    }
    else if (src.data->access_flags & VK_ACCESS_HOST_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_HOST_BIT)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = src.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = src.buffer();
        barrier.offset = src.data->offset;
        barrier.size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_HOST_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);
        d->flush_pending_barriers();

        // mark device host-read @ any
        src.data->access_flags = VK_ACCESS_HOST_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    }

    // stash download post buffer and mat
    d->download_post_buffers.push_back(src);
    d->download_post_mats_fp16.push_back(dst);

    // post memcpy device to dst
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_post_download;
        r.post_download.download_post_buffer_mat_offset = d->download_post_buffers.size() - 1;
        r.post_download.download_post_mat_fp16_offset = d->download_post_mats_fp16.size() - 1;
        d->delayed_records.push_back(r);
    }
}

void VkCompute::record_clone(const VkImageMat& src, Mat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone image to host");

    // image to staging
    VkMat src_staging;
    Option opt_staging = opt;
    opt_staging.blob_vkallocator = opt.staging_vkallocator;
    record_clone(src, src_staging, opt_staging);

    // staging to host
    record_clone(src_staging, dst, opt);
}

void VkCompute::record_clone(const VkMat& _src, VkMat& dst, const Option& opt)
{
    VkMat src = _src;

    if (is_deferred_buffer(_src.data))
    {
        // upload the weight into a temporary buffer
        std::vector<VkMat> weights(1, _src);
        std::vector<VkMat> resolved;
        if (d->resolve_weights(weights, resolved) != 0)
        {
            dst.release();
            return;
        }
        src = resolved[0];
    }

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkCommandArena& arena = reorderer.arena();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_COPY_BUFFER);

        VkBufferCopy region;
        region.srcOffset = src.buffer_offset();
        region.dstOffset = dst.buffer_offset();
        region.size = std::min(src.buffer_capacity(), dst.buffer_capacity());

        VkReorderBufferAccess* buffer_accesses = arena.alloc_array<VkReorderBufferAccess>(2);
        buffer_accesses[0].buffer = src.buffer();
        buffer_accesses[0].offset = region.srcOffset;
        buffer_accesses[0].size = region.size;
        buffer_accesses[0].init_access = src.data->access_flags;
        buffer_accesses[0].init_stage = src.data->stage_flags;
        buffer_accesses[0].dst_access = VK_ACCESS_TRANSFER_READ_BIT;
        buffer_accesses[0].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        buffer_accesses[0].is_write = false;

        buffer_accesses[1].buffer = dst.buffer();
        buffer_accesses[1].offset = region.dstOffset;
        buffer_accesses[1].size = region.size;
        buffer_accesses[1].init_access = dst.data->access_flags;
        buffer_accesses[1].init_stage = dst.data->stage_flags;
        buffer_accesses[1].dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
        buffer_accesses[1].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        buffer_accesses[1].is_write = true;

        cmd->buffer_accesses = buffer_accesses;
        cmd->buffer_access_count = 2;

        VkBufferCopy* region_copy = arena.alloc_array<VkBufferCopy>(1);
        *region_copy = region;
        cmd->copy_buffer.src = src.buffer();
        cmd->copy_buffer.dst = dst.buffer();
        cmd->copy_buffer.regions = region_copy;
        cmd->copy_buffer.region_count = 1;

        const bool src_full_range = (region.srcOffset == src.data->offset && region.size == src.data->capacity);
        reorderer.capture_initial_buffer_state(src.data->buffer, src.data->offset, src.data->capacity, src.data->access_flags, src.data->stage_flags);
        reorderer.capture_initial_buffer_state(dst.data->buffer, dst.data->offset, dst.data->capacity, dst.data->access_flags, dst.data->stage_flags);
        VkComputePrivate::update_buffer_state_on_record(src.data, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, false, src_full_range);
        reorderer.capture_initial_buffer_state(dst.data->buffer, dst.data->offset, dst.data->capacity, dst.data->access_flags, dst.data->stage_flags);
        VkComputePrivate::update_buffer_state_on_record(dst.data, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, true);

        d->compute_has_commands = true;
        return;
    }

    // mark src transfer-read @ transfer
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = src.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = src.buffer();
        barrier.offset = src.data->offset;
        barrier.size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);

        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // mark dst transfer-write @ transfer
    if (dst.data->access_flags)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = dst.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = dst.buffer();
        barrier.offset = dst.data->offset;
        barrier.size = dst.data->capacity;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);
    }

    dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
    dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;

    VkBufferCopy region;
    region.srcOffset = src.buffer_offset();
    region.dstOffset = dst.buffer_offset();
    region.size = std::min(src.buffer_capacity(), dst.buffer_capacity());

    d->record_copy_buffer(src.buffer(), dst.buffer(), &region, 1);
}

void VkCompute::record_clone(const VkImageMat& src, VkImageMat& dst, const Option& opt)
{
    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkCommandArena& arena = reorderer.arena();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_COPY_IMAGE);

        VkReorderImageAccess* image_accesses = arena.alloc_array<VkReorderImageAccess>(2);

        image_accesses[0].image_mem = src.data;
        image_accesses[0].image = src.image();
        image_accesses[0].req_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        image_accesses[0].init_access = src.data->access_flags;
        image_accesses[0].init_stage = src.data->stage_flags;
        image_accesses[0].init_layout = src.data->image_layout;
        image_accesses[0].dst_access = VK_ACCESS_TRANSFER_READ_BIT;
        image_accesses[0].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        image_accesses[0].is_write = false;
        image_accesses[0].discard_old_layout = false;

        image_accesses[1].image_mem = dst.data;
        image_accesses[1].image = dst.image();
        image_accesses[1].req_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        image_accesses[1].init_access = dst.data->access_flags;
        image_accesses[1].init_stage = dst.data->stage_flags;
        image_accesses[1].init_layout = dst.data->image_layout;
        image_accesses[1].dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
        image_accesses[1].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        image_accesses[1].is_write = true;
        image_accesses[1].discard_old_layout = true;

        cmd->image_accesses = image_accesses;
        cmd->image_access_count = 2;

        VkImageCopy region;
        region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.srcSubresource.mipLevel = 0;
        region.srcSubresource.baseArrayLayer = 0;
        region.srcSubresource.layerCount = 1;
        region.srcOffset.x = 0;
        region.srcOffset.y = 0;
        region.srcOffset.z = 0;
        region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.dstSubresource.mipLevel = 0;
        region.dstSubresource.baseArrayLayer = 0;
        region.dstSubresource.layerCount = 1;
        region.dstOffset.x = 0;
        region.dstOffset.y = 0;
        region.dstOffset.z = 0;
        region.extent.width = src.data->width;
        region.extent.height = src.data->height;
        region.extent.depth = src.data->depth;

        VkImageCopy* region_copy = arena.alloc_array<VkImageCopy>(1);
        *region_copy = region;
        cmd->copy_image.src = src.image();
        cmd->copy_image.dst = dst.image();
        cmd->copy_image.regions = region_copy;
        cmd->copy_image.region_count = 1;

        // image and imageview can not be destroyed until command execution ends
        NCNN_XADD(&src.data->command_refcount, 1);
        NCNN_XADD(&dst.data->command_refcount, 1);
        d->image_blocks_to_destroy.push_back(src.data);
        d->image_blocks_to_destroy.push_back(dst.data);
        d->retain_reorder_image(src);
        d->retain_reorder_image(dst);

        d->compute_has_commands = true;
        return;
    }

    // image layout transform any @ any to transfer-src-optimal @ transfer
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->image_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = src.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = src.data->image_layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = src.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_image_barrier(barrier, src_stage, dst_stage);

        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // image layout transform undefined @ any to transfer-dst-optimal @ transfer
    {
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = dst.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = dst.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_image_barrier(barrier, src_stage, dst_stage);

        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    VkImageCopy region;
    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.srcSubresource.mipLevel = 0;
    region.srcSubresource.baseArrayLayer = 0;
    region.srcSubresource.layerCount = 1;
    region.srcOffset.x = 0;
    region.srcOffset.y = 0;
    region.srcOffset.z = 0;
    region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.dstSubresource.mipLevel = 0;
    region.dstSubresource.baseArrayLayer = 0;
    region.dstSubresource.layerCount = 1;
    region.dstOffset.x = 0;
    region.dstOffset.y = 0;
    region.dstOffset.z = 0;
    region.extent.width = src.data->width;
    region.extent.height = src.data->height;
    region.extent.depth = src.data->depth;

    d->record_copy_image(src.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &region, 1);

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&src.data->command_refcount, 1);
    NCNN_XADD(&dst.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(src.data);
    d->image_blocks_to_destroy.push_back(dst.data);
}

void VkCompute::record_clone(const VkMat& _src, VkImageMat& dst, const Option& opt)
{
    VkMat src = _src;

    if (is_deferred_buffer(_src.data))
    {
        // upload the weight into a temporary buffer
        std::vector<VkMat> weights(1, _src);
        std::vector<VkMat> resolved;
        if (d->resolve_weights(weights, resolved) != 0)
        {
            dst.release();
            return;
        }
        src = resolved[0];
    }

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkCommandArena& arena = reorderer.arena();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_COPY_BUF_TO_IMG);

        VkReorderBufferAccess* buffer_access = arena.alloc_array<VkReorderBufferAccess>(1);
        buffer_access->buffer = src.buffer();
        buffer_access->offset = src.buffer_offset();
        buffer_access->size = src.buffer_capacity();
        buffer_access->init_access = src.data->access_flags;
        buffer_access->init_stage = src.data->stage_flags;
        buffer_access->dst_access = VK_ACCESS_TRANSFER_READ_BIT;
        buffer_access->dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        buffer_access->is_write = false;

        VkReorderImageAccess* image_access = arena.alloc_array<VkReorderImageAccess>(1);
        image_access->image_mem = dst.data;
        image_access->image = dst.image();
        image_access->req_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        image_access->init_access = dst.data->access_flags;
        image_access->init_stage = dst.data->stage_flags;
        image_access->init_layout = dst.data->image_layout;
        image_access->dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
        image_access->dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        image_access->is_write = true;
        image_access->discard_old_layout = true;

        cmd->buffer_accesses = buffer_access;
        cmd->buffer_access_count = 1;
        cmd->image_accesses = image_access;
        cmd->image_access_count = 1;

        VkBufferImageCopy regions_stack[16];
        std::vector<VkBufferImageCopy> regions_heap;
        VkBufferImageCopy* regions = regions_stack;

        int region_count = 0;
        if (dst.elemsize * dst.w * dst.h % 16 == 0)
            region_count = 1;
        else
            region_count = dst.c;

        if (region_count > 16)
        {
            regions_heap.resize(region_count);
            regions = regions_heap.data();
        }

        for (int i = 0; i < region_count; i++)
        {
            regions[i].bufferOffset = region_count == 1 ? src.buffer_offset() : src.buffer_offset() + src.cstep * src.elemsize * i;
            regions[i].bufferRowLength = 0;
            regions[i].bufferImageHeight = 0;
            regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            regions[i].imageSubresource.mipLevel = 0;
            regions[i].imageSubresource.baseArrayLayer = 0;
            regions[i].imageSubresource.layerCount = 1;
            regions[i].imageOffset.x = 0;
            regions[i].imageOffset.y = 0;
            regions[i].imageOffset.z = i;
            regions[i].imageExtent.width = dst.data->width;
            regions[i].imageExtent.height = dst.data->height;
            regions[i].imageExtent.depth = region_count == 1 ? dst.data->depth : 1;
        }

        VkBufferImageCopy* region_copy = 0;
        if (region_count > 0)
        {
            region_copy = arena.alloc_array<VkBufferImageCopy>((size_t)region_count);
            memcpy(region_copy, regions, sizeof(VkBufferImageCopy) * (size_t)region_count);
        }
        cmd->copy_buf_to_img.src = src.buffer();
        cmd->copy_buf_to_img.dst = dst.image();
        cmd->copy_buf_to_img.regions = region_copy;
        cmd->copy_buf_to_img.region_count = (uint32_t)region_count;

        const bool src_full_range = (src.buffer_offset() == src.data->offset && src.buffer_capacity() == src.data->capacity);
        reorderer.capture_initial_buffer_state(src.data->buffer, src.data->offset, src.data->capacity, src.data->access_flags, src.data->stage_flags);
        VkComputePrivate::update_buffer_state_on_record(src.data, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, false, src_full_range);

        // image and imageview can not be destroyed until command execution ends
        NCNN_XADD(&dst.data->command_refcount, 1);
        d->image_blocks_to_destroy.push_back(dst.data);
        d->retain_reorder_image(dst);

        d->compute_has_commands = true;
        return;
    }

    // mark src transfer-read @ transfer
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = src.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = src.buffer();
        barrier.offset = src.data->offset;
        barrier.size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);

        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // image layout transform undefined @ any to transfer-dst-optimal @ transfer
    {
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = dst.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = dst.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_image_barrier(barrier, src_stage, dst_stage);

        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    VkBufferImageCopy regions_stack[16];
    std::vector<VkBufferImageCopy> regions_heap;
    VkBufferImageCopy* regions = regions_stack;

    int region_count = 0;
    if (dst.elemsize * dst.w * dst.h % 16 == 0)
        region_count = 1;
    else
        region_count = dst.c;

    if (region_count > 16)
    {
        regions_heap.resize(region_count);
        regions = regions_heap.data();
    }

    for (int i = 0; i < region_count; i++)
    {
        regions[i].bufferOffset = region_count == 1 ? src.buffer_offset() : src.buffer_offset() + src.cstep * src.elemsize * i;
        regions[i].bufferRowLength = 0;
        regions[i].bufferImageHeight = 0;
        regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[i].imageSubresource.mipLevel = 0;
        regions[i].imageSubresource.baseArrayLayer = 0;
        regions[i].imageSubresource.layerCount = 1;
        regions[i].imageOffset.x = 0;
        regions[i].imageOffset.y = 0;
        regions[i].imageOffset.z = i;
        regions[i].imageExtent.width = dst.data->width;
        regions[i].imageExtent.height = dst.data->height;
        regions[i].imageExtent.depth = region_count == 1 ? dst.data->depth : 1;
    }

    d->record_copy_buffer_to_image(src.buffer(), dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions, (uint32_t)region_count);

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&dst.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(dst.data);
}

void VkCompute::record_clone(const VkImageMat& src, VkMat& dst, const Option& opt)
{
    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkCommandArena& arena = reorderer.arena();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_COPY_IMG_TO_BUF);

        VkReorderImageAccess* image_access = arena.alloc_array<VkReorderImageAccess>(1);
        image_access->image_mem = src.data;
        image_access->image = src.image();
        image_access->req_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        image_access->init_access = src.data->access_flags;
        image_access->init_stage = src.data->stage_flags;
        image_access->init_layout = src.data->image_layout;
        image_access->dst_access = VK_ACCESS_TRANSFER_READ_BIT;
        image_access->dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        image_access->is_write = false;
        image_access->discard_old_layout = false;

        VkReorderBufferAccess* buffer_access = arena.alloc_array<VkReorderBufferAccess>(1);
        buffer_access->buffer = dst.buffer();
        buffer_access->offset = dst.buffer_offset();
        buffer_access->size = dst.buffer_capacity();
        buffer_access->init_access = dst.data->access_flags;
        buffer_access->init_stage = dst.data->stage_flags;
        buffer_access->dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
        buffer_access->dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        buffer_access->is_write = true;

        cmd->image_accesses = image_access;
        cmd->image_access_count = 1;
        cmd->buffer_accesses = buffer_access;
        cmd->buffer_access_count = 1;

        VkBufferImageCopy regions_stack[16];
        std::vector<VkBufferImageCopy> regions_heap;
        VkBufferImageCopy* regions = regions_stack;

        int region_count = 0;
        if (src.elemsize * src.w * src.h % 16 == 0)
            region_count = 1;
        else
            region_count = src.c;

        if (region_count > 16)
        {
            regions_heap.resize(region_count);
            regions = regions_heap.data();
        }

        for (int i = 0; i < region_count; i++)
        {
            regions[i].bufferOffset = region_count == 1 ? dst.buffer_offset() : dst.buffer_offset() + dst.cstep * dst.elemsize * i;
            regions[i].bufferRowLength = 0;
            regions[i].bufferImageHeight = 0;
            regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            regions[i].imageSubresource.mipLevel = 0;
            regions[i].imageSubresource.baseArrayLayer = 0;
            regions[i].imageSubresource.layerCount = 1;
            regions[i].imageOffset.x = 0;
            regions[i].imageOffset.y = 0;
            regions[i].imageOffset.z = i;
            regions[i].imageExtent.width = src.data->width;
            regions[i].imageExtent.height = src.data->height;
            regions[i].imageExtent.depth = region_count == 1 ? src.data->depth : 1;
        }

        VkBufferImageCopy* region_copy = 0;
        if (region_count > 0)
        {
            region_copy = arena.alloc_array<VkBufferImageCopy>((size_t)region_count);
            memcpy(region_copy, regions, sizeof(VkBufferImageCopy) * (size_t)region_count);
        }
        cmd->copy_img_to_buf.src = src.image();
        cmd->copy_img_to_buf.dst = dst.buffer();
        cmd->copy_img_to_buf.regions = region_copy;
        cmd->copy_img_to_buf.region_count = (uint32_t)region_count;

        VkComputePrivate::update_buffer_state_on_record(dst.data, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, true);

        // image and imageview can not be destroyed until command execution ends
        NCNN_XADD(&src.data->command_refcount, 1);
        d->image_blocks_to_destroy.push_back(src.data);
        d->retain_reorder_image(src);

        d->compute_has_commands = true;
        return;
    }

    // image layout transform any @ any to transfer-src-optimal @ transfer
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->image_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = src.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = src.data->image_layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = src.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_image_barrier(barrier, src_stage, dst_stage);

        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // mark dst transfer-write @ transfer
    if (dst.data->access_flags)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = dst.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = dst.buffer();
        barrier.offset = dst.data->offset;
        barrier.size = dst.data->capacity;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);
    }

    dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
    dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;

    VkBufferImageCopy regions_stack[16];
    std::vector<VkBufferImageCopy> regions_heap;
    VkBufferImageCopy* regions = regions_stack;

    int region_count = 0;
    if (src.elemsize * src.w * src.h % 16 == 0)
        region_count = 1;
    else
        region_count = src.c;

    if (region_count > 16)
    {
        regions_heap.resize(region_count);
        regions = regions_heap.data();
    }

    for (int i = 0; i < region_count; i++)
    {
        regions[i].bufferOffset = region_count == 1 ? dst.buffer_offset() : dst.buffer_offset() + dst.cstep * dst.elemsize * i;
        regions[i].bufferRowLength = 0;
        regions[i].bufferImageHeight = 0;
        regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[i].imageSubresource.mipLevel = 0;
        regions[i].imageSubresource.baseArrayLayer = 0;
        regions[i].imageSubresource.layerCount = 1;
        regions[i].imageOffset.x = 0;
        regions[i].imageOffset.y = 0;
        regions[i].imageOffset.z = i;
        regions[i].imageExtent.width = src.data->width;
        regions[i].imageExtent.height = src.data->height;
        regions[i].imageExtent.depth = region_count == 1 ? src.data->depth : 1;
    }

    d->record_copy_image_to_buffer(src.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.buffer(), regions, (uint32_t)region_count);

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&src.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(src.data);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher)
{
    record_pipeline(pipeline, bindings, std::vector<VkImageMat>(), constants, dispatcher);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkImageMat>& bindings, const std::vector<vk_constant_type>& constants, const VkImageMat& dispatcher)
{
    record_pipeline(pipeline, std::vector<VkMat>(), bindings, constants, dispatcher);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher)
{
    Mat dispatcher_mat(dispatcher.w, dispatcher.h, dispatcher.d, dispatcher.c, (void*)0);

    record_pipeline(pipeline, buffer_bindings, image_bindings, constants, dispatcher_mat);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const VkImageMat& dispatcher)
{
    Mat dispatcher_mat(dispatcher.w, dispatcher.h, dispatcher.d, dispatcher.c, (void*)0);

    record_pipeline(pipeline, buffer_bindings, image_bindings, constants, dispatcher_mat);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& _buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const Mat& dispatcher)
{
    //     NCNN_LOGE("record_pipeline %p", pipeline);

    bool need_resolve = false;
    for (size_t i = 0; i < _buffer_bindings.size(); i++)
    {
        if (is_deferred_buffer(_buffer_bindings[i].data))
        {
            need_resolve = true;
            break;
        }
    }

    // upload weights in host memory or disk into temporary buffers
    std::vector<VkMat> resolved_buffer_bindings;
    if (need_resolve)
    {
        // skip this dispatch if any weight cannot be uploaded
        if (d->resolve_weights(_buffer_bindings, resolved_buffer_bindings) != 0)
            return;
    }

    const std::vector<VkMat>& buffer_bindings = need_resolve ? resolved_buffer_bindings : _buffer_bindings;

    const int buffer_binding_count = (int)buffer_bindings.size();
    const int image_binding_count = (int)image_bindings.size();
    const int constant_count = (int)constants.size();

    const int binding_count = buffer_binding_count + image_binding_count;
    const ShaderInfo& shader_info = pipeline->shader_info();

    if (binding_count != shader_info.binding_count)
    {
        NCNN_LOGE("binding_count not match, expect %d but got %d + %d", shader_info.binding_count, buffer_binding_count, image_binding_count);
    }

    if (constant_count != shader_info.push_constant_count)
    {
        NCNN_LOGE("push_constant_count not match, expect %d but got %d", shader_info.push_constant_count, constant_count);
    }

    const int loop_binding_count = std::min(binding_count, shader_info.binding_count);

    // emit barriers, deduplicating repeated bindings to the same VkBufferMemory or VkImageMemory
    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkCommandArena& arena = reorderer.arena();

        const uint32_t group_count_x = ((uint64_t)dispatcher.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        const uint32_t group_count_y = ((uint64_t)dispatcher.h * (dispatcher.d ? dispatcher.d : 1) + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        const uint32_t group_count_z = ((uint64_t)dispatcher.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        if (group_count_x == 0 || group_count_y == 0 || group_count_z == 0)
            return;

        const uint32_t max_group_count_x = vkdev->info.max_workgroup_count_x();
        const uint32_t max_group_count_y = vkdev->info.max_workgroup_count_y();
        const uint32_t max_group_count_z = vkdev->info.max_workgroup_count_z();

        struct ReorderWriteRange
        {
            VkBuffer buffer;
            ByteRange range;
        };

        ReorderWriteRange write_ranges[64];
        int write_range_count = 0;
        bool write_set_truncated = false;
        {
            int b_idx = 0;
            for (int i = 0; i < loop_binding_count; i++)
            {
                if (shader_info.binding_types[i] != 1)
                    continue;
                if (b_idx >= buffer_binding_count)
                    break;

                const VkMat& binding = buffer_bindings[b_idx++];
                if (binding.empty())
                    continue;

                bool ro = i < 16 && (shader_info.reserved_0 & (1 << i)) != 0;
                if (ro)
                    continue;

                if (write_range_count < 64)
                {
                    write_ranges[write_range_count].buffer = binding.buffer();
                    write_ranges[write_range_count].range = make_reorder_buffer_range(binding.buffer_offset(), binding.buffer_capacity());
                    write_range_count++;
                }
                else
                {
                    write_set_truncated = true;
                }
            }
        }

        VkReorderDescBuffer* desc_buffers = 0;
        if (buffer_binding_count > 0)
        {
            desc_buffers = arena.alloc_array<VkReorderDescBuffer>((size_t)buffer_binding_count);
            memset(desc_buffers, 0, sizeof(VkReorderDescBuffer) * (size_t)buffer_binding_count);
        }
        VkReorderDescImage* desc_images = 0;
        if (image_binding_count > 0)
        {
            desc_images = arena.alloc_array<VkReorderDescImage>((size_t)image_binding_count);
            memset(desc_images, 0, sizeof(VkReorderDescImage) * (size_t)image_binding_count);
        }

        VkReorderBufferAccess* buffer_accesses = 0;
        if (buffer_binding_count > 0)
            buffer_accesses = arena.alloc_array<VkReorderBufferAccess>((size_t)buffer_binding_count);
        uint32_t buffer_access_count = 0;

        VkReorderImageAccess* image_accesses = 0;
        if (image_binding_count > 0)
            image_accesses = arena.alloc_array<VkReorderImageAccess>((size_t)image_binding_count);
        uint32_t image_access_count = 0;

        ReorderBufferUpdateList buffer_updates;

        int buffer_index = 0;
        int image_index = 0;
        for (int i = 0; i < loop_binding_count; i++)
        {
            int binding_type = shader_info.binding_types[i];

            if (binding_type == 1)
            {
                if (buffer_index >= buffer_binding_count)
                    break;

                const VkMat& binding = buffer_bindings[buffer_index];
                const bool binding_empty = binding.empty();
                if (buffer_index < buffer_binding_count)
                {
                    VkReorderDescBuffer& desc = desc_buffers[buffer_index];
                    if (binding_empty)
                    {
                        desc.buffer = 0;
                        desc.offset = 0;
                        desc.size = 0;
                        desc.is_dummy = true;
                    }
                    else
                    {
                        desc.buffer = binding.buffer();
                        desc.offset = binding.buffer_offset();
                        desc.size = binding.buffer_capacity();
                        desc.is_dummy = false;
                    }
                }
                buffer_index++;

                if (binding_empty)
                    continue;

                const size_t buffer_offset = binding.buffer_offset();
                const size_t buffer_capacity = binding.buffer_capacity();
                const VkBuffer buffer_handle = binding.buffer();
                const ByteRange range = make_reorder_buffer_range(buffer_offset, buffer_capacity);

                bool in_write_set = write_set_truncated;
                if (!in_write_set)
                {
                    for (int k = 0; k < write_range_count; k++)
                    {
                        if (write_ranges[k].buffer == buffer_handle && write_ranges[k].range.collide(range))
                        {
                            in_write_set = true;
                            break;
                        }
                    }
                }

                const bool ro = !in_write_set && i < 16 && (shader_info.reserved_0 & (1 << i)) != 0;
                const bool is_write = !ro;

                VkReorderBufferAccess* existing = 0;
                for (uint32_t k = 0; k < buffer_access_count; k++)
                {
                    if (buffer_accesses[k].buffer == buffer_handle && buffer_accesses[k].offset == buffer_offset && buffer_accesses[k].size == buffer_capacity)
                    {
                        existing = &buffer_accesses[k];
                        break;
                    }
                }
                if (existing)
                {
                    if (is_write && !existing->is_write)
                    {
                        existing->is_write = true;
                        existing->dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                        existing->dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    }
                }
                else if (buffer_access_count < (uint32_t)buffer_binding_count)
                {
                    VkReorderBufferAccess& ba = buffer_accesses[buffer_access_count++];
                    ba.buffer = buffer_handle;
                    ba.offset = buffer_offset;
                    ba.size = buffer_capacity;
                    ba.init_access = binding.data->access_flags;
                    ba.init_stage = binding.data->stage_flags;
                    ba.dst_access = is_write ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : VK_ACCESS_SHADER_READ_BIT;
                    ba.dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    ba.is_write = is_write;
                }

                const bool is_full_range = (buffer_offset == binding.data->offset && buffer_capacity == binding.data->capacity);
                buffer_updates.add(binding.data, is_write, is_full_range);
            }
            else // if (binding_type == 2 || binding_type == 3)
            {
                if (image_index >= image_binding_count)
                    break;

                const VkImageMat& binding = image_bindings[image_index];
                const bool binding_empty = binding.empty();
                if (image_index < image_binding_count)
                {
                    VkReorderDescImage& desc = desc_images[image_index];
                    if (binding_empty)
                    {
                        desc.image_mem = 0;
                        desc.image_view = 0;
                        desc.is_dummy = true;
                        desc.is_readonly_sampler = (binding_type == 3);
                        desc.fallback_layout = (binding_type == 3) ? vkdev->get_dummy_image_readonly().data->image_layout : vkdev->get_dummy_image().data->image_layout;
                        desc.resolved_layout = desc.fallback_layout;
                    }
                    else
                    {
                        desc.image_mem = binding.data;
                        desc.image_view = binding.imageview();
                        desc.is_dummy = false;
                        desc.is_readonly_sampler = false;
                        desc.fallback_layout = binding.data->image_layout;
                        desc.resolved_layout = binding.data->image_layout;
                    }
                }
                image_index++;

                if (binding_empty)
                    continue;

                // image and imageview can not be destroyed until command execution ends
                NCNN_XADD(&binding.data->command_refcount, 1);
                d->image_blocks_to_destroy.push_back(binding.data);
                d->retain_reorder_image(binding);

                const VkImage image_handle = binding.image();
                const bool is_write = (binding_type == 2);
                const VkImageLayout req_layout = is_write ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                const VkAccessFlags dst_access = is_write ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : VK_ACCESS_SHADER_READ_BIT;

                VkReorderImageAccess* existing = 0;
                for (uint32_t k = 0; k < image_access_count; k++)
                {
                    if (image_accesses[k].image == image_handle)
                    {
                        existing = &image_accesses[k];
                        break;
                    }
                }
                if (existing)
                {
                    if (is_write && !existing->is_write)
                    {
                        existing->is_write = true;
                        existing->req_layout = VK_IMAGE_LAYOUT_GENERAL;
                        existing->dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                        existing->dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    }
                }
                else if (image_access_count < (uint32_t)image_binding_count)
                {
                    VkReorderImageAccess& ia = image_accesses[image_access_count++];
                    ia.image_mem = binding.data;
                    ia.image = image_handle;
                    ia.req_layout = req_layout;
                    ia.init_access = binding.data->access_flags;
                    ia.init_stage = binding.data->stage_flags;
                    ia.init_layout = binding.data->image_layout;
                    ia.dst_access = dst_access;
                    ia.dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    ia.is_write = is_write;
                    ia.discard_old_layout = false;
                }
            }
        }

        for (int ui = 0; ui < buffer_updates.count; ui++)
        {
            const ReorderBufferUpdate& u = buffer_updates.get(ui);
            reorderer.capture_initial_buffer_state(u.data->buffer, u.data->offset, u.data->capacity, u.data->access_flags, u.data->stage_flags);
            if (u.is_write)
                VkComputePrivate::update_buffer_state_on_record(u.data, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, u.is_full_range);
            else
                VkComputePrivate::update_buffer_state_on_record(u.data, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, u.is_full_range);
        }

        d->pending_dispatch_total += (uint64_t)group_count_x * group_count_y * group_count_z;

        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_DISPATCH);
        cmd->workgroup_count = (uint64_t)group_count_x * group_count_y * group_count_z;
        cmd->buffer_accesses = buffer_accesses;
        cmd->buffer_access_count = buffer_access_count;
        cmd->image_accesses = image_accesses;
        cmd->image_access_count = image_access_count;

        vk_constant_type* base_constants = 0;
        if (constant_count > 0)
        {
            base_constants = arena.alloc_array<vk_constant_type>((size_t)constant_count);
            memcpy(base_constants, constants.data(), sizeof(vk_constant_type) * (size_t)constant_count);
        }

        ShaderInfo* shader_info_copy = arena.alloc_array<ShaderInfo>(1);
        *shader_info_copy = shader_info;

        cmd->dispatch.vk_pipeline = pipeline->pipeline();
        cmd->dispatch.vk_pipeline_layout = pipeline->pipeline_layout();
        cmd->dispatch.descriptorset_layout = pipeline->descriptorset_layout();
        cmd->dispatch.descriptor_update_template = pipeline->descriptor_update_template();
        cmd->dispatch.shader_info = shader_info_copy;
        cmd->dispatch.desc_buffers = desc_buffers;
        cmd->dispatch.desc_buffer_count = (uint32_t)buffer_binding_count;
        cmd->dispatch.desc_images = desc_images;
        cmd->dispatch.desc_image_count = (uint32_t)image_binding_count;
        cmd->dispatch.base_constants = base_constants;
        cmd->dispatch.base_constant_count = (uint32_t)constant_count;
        cmd->dispatch.group_count_x = group_count_x;
        cmd->dispatch.group_count_y = group_count_y;
        cmd->dispatch.group_count_z = group_count_z;
        cmd->dispatch.max_group_count_x = max_group_count_x;
        cmd->dispatch.max_group_count_y = max_group_count_y;
        cmd->dispatch.max_group_count_z = max_group_count_z;

        d->compute_has_commands = true;
        return;
    }

    // collect buffers written by any non-readonly storage binding in this dispatch;
    // read-only barriers are only safe for memory this dispatch never writes
    VkBufferMemory* write_datas[64];
    int write_data_count = 0;
    bool write_set_truncated = false;
    {
        int b_idx = 0;
        for (int i = 0; i < loop_binding_count; i++)
        {
            if (shader_info.binding_types[i] != 1)
                continue;

            const VkMat& binding = buffer_bindings[b_idx++];
            if (binding.empty())
                continue;

            bool ro = i < 16 && (shader_info.reserved_0 & (1 << i)) != 0;
            if (ro)
                continue;

            bool found = false;
            for (int k = 0; k < write_data_count; k++)
            {
                if (write_datas[k] == binding.data)
                {
                    found = true;
                    break;
                }
            }
            if (!found)
            {
                if (write_data_count < 64)
                    write_datas[write_data_count++] = binding.data;
                else
                    write_set_truncated = true;
            }
        }
    }

    const void* seen_datas[64];
    int seen_data_count = 0;
    int buffer_index = 0;
    int image_index = 0;
    for (int i = 0; i < loop_binding_count; i++)
    {
        int binding_type = shader_info.binding_types[i];

        if (binding_type == 1)
        {
            const VkMat& binding = buffer_bindings[buffer_index];
            buffer_index++;
            // empty bindings use device-owned descriptors without mutable command state
            if (binding.empty())
                continue;

            bool already_barriered = false;
            for (int k = 0; k < seen_data_count; k++)
            {
                if (seen_datas[k] == binding.data)
                {
                    already_barriered = true;
                    break;
                }
            }
            if (already_barriered)
                continue;
            if (seen_data_count < 64)
                seen_datas[seen_data_count++] = binding.data;

            bool in_write_set = write_set_truncated;
            if (!in_write_set)
            {
                for (int k = 0; k < write_data_count; k++)
                {
                    if (write_datas[k] == binding.data)
                    {
                        in_write_set = true;
                        break;
                    }
                }
            }

            bool ro = !in_write_set && i < 16 && (shader_info.reserved_0 & (1 << i)) != 0;
            if (ro)
                barrier_readonly(binding);
            else
                barrier_readwrite(binding);
        }
        else if (binding_type == 2)
        {
            const VkImageMat& binding = image_bindings[image_index];
            image_index++;
            if (binding.empty())
                continue;

            bool already_barriered = false;
            for (int k = 0; k < seen_data_count; k++)
            {
                if (seen_datas[k] == binding.data)
                {
                    already_barriered = true;
                    break;
                }
            }
            if (!already_barriered)
            {
                if (seen_data_count < 64)
                    seen_datas[seen_data_count++] = binding.data;
                barrier_readwrite(binding);
            }

            // image and imageview can not be destroyed until command execution ends
            NCNN_XADD(&binding.data->command_refcount, 1);
            d->image_blocks_to_destroy.push_back(binding.data);
        }
        else // if (binding_type == 3)
        {
            const VkImageMat& binding = image_bindings[image_index];
            image_index++;
            if (binding.empty())
                continue;

            // if the same image used for both storage image and combined image sampler
            // only apply image layout transition to general
            bool image_read_write = false;
            for (int j = 0; j < image_binding_count; j++)
            {
                if (shader_info.binding_types[j] == 2 && binding.data == image_bindings[j].data)
                {
                    // the same image is used as storage image, skip it
                    image_read_write = true;
                    break;
                }
            }
            if (image_read_write)
                continue;

            barrier_readonly(binding);

            // image and imageview can not be destroyed until command execution ends
            NCNN_XADD(&binding.data->command_refcount, 1);
            d->image_blocks_to_destroy.push_back(binding.data);
        }
    }

    // flush coalesced pre-dispatch barriers before pipeline/descriptor binding
    d->flush_pending_barriers();

    // record bind pipeline (skip when already bound on this command buffer)
#if NCNN_COVERAGE
    const bool need_bind_pipeline = true;
#else
    const bool need_bind_pipeline = pipeline->pipeline() != d->last_bound_pipeline;
#endif
    if (need_bind_pipeline)
    {
        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdBindPipeline(d->compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
            d->compute_has_commands = true;
            d->last_bound_pipeline = pipeline->pipeline();
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(d->compute_command_buffer, pipeline->pipeline_layout());
#endif
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_pipeline;
            r.bind_pipeline.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_pipeline.pipeline = pipeline->pipeline();
#if NCNN_COVERAGE
            r.bind_pipeline.pipeline_layout = pipeline->pipeline_layout();
#endif
            d->add_record(r);
            d->last_bound_pipeline = pipeline->pipeline();
        }
    }

    // record update bindings
    if (binding_count > 0)
    {
        union descriptor_info_storage
        {
            VkDescriptorBufferInfo buffer_info[16];
            VkDescriptorImageInfo image_info[16];
            unsigned char raw[sizeof(VkDescriptorBufferInfo) * 16 > sizeof(VkDescriptorImageInfo) * 16 ? sizeof(VkDescriptorBufferInfo) * 16 : sizeof(VkDescriptorImageInfo) * 16];
        } storage;

        std::vector<unsigned char> descriptorInfos_heap;
        unsigned char* descriptorInfos_data = storage.raw;
        if (binding_count > 16)
        {
            descriptorInfos_heap.resize(sizeof(VkDescriptorBufferInfo) * buffer_binding_count + sizeof(VkDescriptorImageInfo) * image_binding_count);
            descriptorInfos_data = descriptorInfos_heap.data();
        }

        unsigned char* p_descriptorInfos = descriptorInfos_data;
        int descriptorBufferInfo_index = 0;
        int descriptorImageInfo_index = 0;
        for (int i = 0; i < loop_binding_count; i++)
        {
            int binding_type = shader_info.binding_types[i];

            if (binding_type == 1)
            {
                const VkMat& binding = buffer_bindings[descriptorBufferInfo_index].empty() ? vkdev->get_dummy_buffer() : buffer_bindings[descriptorBufferInfo_index];
                descriptorBufferInfo_index++;

                VkDescriptorBufferInfo descriptorBufferInfo;
                descriptorBufferInfo.buffer = binding.buffer();
                descriptorBufferInfo.offset = binding.buffer_offset();
                descriptorBufferInfo.range = binding.buffer_capacity();

                memcpy(p_descriptorInfos, &descriptorBufferInfo, sizeof(VkDescriptorBufferInfo));
                p_descriptorInfos += sizeof(VkDescriptorBufferInfo);
            }
            else //if (binding_type == 2 || binding_type == 3)
            {
                const VkImageMat& binding = image_bindings[descriptorImageInfo_index].empty() ? vkdev->get_dummy_image() : image_bindings[descriptorImageInfo_index];
                descriptorImageInfo_index++;

                // we always use immutable nearest sampler set in descroptor layout during pipeline creation
                VkDescriptorImageInfo descriptorImageInfo;
                descriptorImageInfo.sampler = 0;
                descriptorImageInfo.imageView = binding.imageview();
                descriptorImageInfo.imageLayout = binding.data->image_layout;

                memcpy(p_descriptorInfos, &descriptorImageInfo, sizeof(VkDescriptorImageInfo));
                p_descriptorInfos += sizeof(VkDescriptorImageInfo);
            }
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkdev->vkCmdPushDescriptorSetWithTemplateKHR(d->compute_command_buffer, pipeline->descriptor_update_template(), pipeline->pipeline_layout(), 0, descriptorInfos_data);
            d->compute_has_commands = true;
        }
        else
        {
            int storage_image_count = 0;
            int sampler_binding_count = 0;
            for (int i = 0; i < loop_binding_count; i++)
            {
                int binding_type = shader_info.binding_types[i];
                if (binding_type == 2)
                    storage_image_count++;
                else if (binding_type == 3)
                    sampler_binding_count++;
            }

            // VUID-VkDescriptorPoolSize-descriptorCount-00302: each descriptorCount must be > 0.
            VkDescriptorPoolSize poolSizes[3];
            uint32_t pool_size_count = 0;
            if (buffer_binding_count > 0)
            {
                poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                poolSizes[pool_size_count].descriptorCount = buffer_binding_count;
                pool_size_count++;
            }
            if (storage_image_count > 0)
            {
                poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                poolSizes[pool_size_count].descriptorCount = storage_image_count;
                pool_size_count++;
            }
            if (sampler_binding_count > 0)
            {
                poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                poolSizes[pool_size_count].descriptorCount = sampler_binding_count;
                pool_size_count++;
            }

            VkDescriptorSet descriptorset = d->allocate_descriptorset(pipeline->descriptorset_layout(), poolSizes, pool_size_count);
            if (!descriptorset)
                return;
            d->descriptorsets.push_back(descriptorset);

            if (vkdev->info.support_VK_KHR_descriptor_update_template())
            {
                vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, pipeline->descriptor_update_template(), descriptorInfos_data);
            }
            else
            {
                VkWriteDescriptorSet write_stack[16];
                std::vector<VkWriteDescriptorSet> write_heap;
                VkWriteDescriptorSet* writeDescriptorSets = write_stack;
                if (binding_count > 16)
                {
                    write_heap.resize(binding_count);
                    writeDescriptorSets = write_heap.data();
                }

                const unsigned char* p_info = descriptorInfos_data;
                for (int i = 0; i < loop_binding_count; i++)
                {
                    int binding_type = shader_info.binding_types[i];

                    writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writeDescriptorSets[i].pNext = 0;
                    writeDescriptorSets[i].dstSet = descriptorset;
                    writeDescriptorSets[i].dstBinding = i;
                    writeDescriptorSets[i].dstArrayElement = 0;
                    writeDescriptorSets[i].descriptorCount = 1;
                    writeDescriptorSets[i].pTexelBufferView = 0;

                    if (binding_type == 1)
                    {
                        writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writeDescriptorSets[i].pImageInfo = 0;
                        writeDescriptorSets[i].pBufferInfo = (const VkDescriptorBufferInfo*)p_info;

                        p_info += sizeof(VkDescriptorBufferInfo);
                    }
                    else if (binding_type == 2)
                    {
                        writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                        writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_info;
                        writeDescriptorSets[i].pBufferInfo = 0;

                        p_info += sizeof(VkDescriptorImageInfo);
                    }
                    else // if (binding_type == 3)
                    {
                        writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_info;
                        writeDescriptorSets[i].pBufferInfo = 0;

                        p_info += sizeof(VkDescriptorImageInfo);
                    }
                }

                if (loop_binding_count > 0)
                    vkUpdateDescriptorSets(vkdev->vkdevice(), loop_binding_count, writeDescriptorSets, 0, 0);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_descriptorsets;
            r.bind_descriptorsets.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_descriptorsets.pipeline_layout = pipeline->pipeline_layout();
            r.bind_descriptorsets.descriptorset_count = 1;
            r.bind_descriptorsets.descriptorset_offset = d->descriptorsets.size() - 1;
            d->add_record(r);
        }
    }

    // record push constants and dispatch
    {
        uint32_t group_count_x = ((uint64_t)dispatcher.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        uint32_t group_count_y = ((uint64_t)dispatcher.h * (dispatcher.d ? dispatcher.d : 1) + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        uint32_t group_count_z = ((uint64_t)dispatcher.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        uint32_t max_group_count_x = vkdev->info.max_workgroup_count_x();
        uint32_t max_group_count_y = vkdev->info.max_workgroup_count_y();
        uint32_t max_group_count_z = vkdev->info.max_workgroup_count_z();

        vk_constant_type values_stack[64];
        std::vector<vk_constant_type> values_heap;
        vk_constant_type* values = values_stack;
        const uint32_t value_count = (uint32_t)(constant_count + 6);
        if (value_count > 64)
        {
            values_heap.resize(value_count);
            values = values_heap.data();
        }
        uint32_t constant_size = value_count * sizeof(vk_constant_type);
        for (int i = 0; i < constant_count; i++)
            values[i] = constants[i];
        values[constant_count + 3].u32 = group_count_x;
        values[constant_count + 4].u32 = group_count_y;
        values[constant_count + 5].u32 = group_count_z;

        // split the logical grid into disjoint rectangles
        // all dispatches share the same pipeline and descriptors; only the workgroup base changes
        for (uint64_t z = 0; z < group_count_z; z += max_group_count_z)
        {
            for (uint64_t y = 0; y < group_count_y; y += max_group_count_y)
            {
                for (uint64_t x = 0; x < group_count_x; x += max_group_count_x)
                {
                    values[constant_count + 0].u32 = (uint32_t)x;
                    values[constant_count + 1].u32 = (uint32_t)y;
                    values[constant_count + 2].u32 = (uint32_t)z;

                    uint32_t gx = (uint32_t)std::min((uint64_t)max_group_count_x, group_count_x - x);
                    uint32_t gy = (uint32_t)std::min((uint64_t)max_group_count_y, group_count_y - y);
                    uint32_t gz = (uint32_t)std::min((uint64_t)max_group_count_z, group_count_z - z);

                    d->record_push_constants(pipeline->pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, constant_size, values);

                    if (vkdev->info.support_VK_KHR_push_descriptor())
                    {
                        vkCmdDispatch(d->compute_command_buffer, gx, gy, gz);
                        d->compute_has_commands = true;
                    }
                    else
                    {
                        VkComputePrivate::record r;
                        r.type = VkComputePrivate::record::TYPE_dispatch;
                        r.dispatch.group_count_x = gx;
                        r.dispatch.group_count_y = gy;
                        r.dispatch.group_count_z = gz;
                        d->add_record(r);
                    }
                }
            }
        }

        d->pending_dispatch_total += (uint64_t)group_count_x * group_count_y * group_count_z;
    }
}

#if NCNN_BENCHMARK
void VkCompute::record_write_timestamp(uint32_t query)
{
    if (d->use_reorder())
    {
        if (d->query_pool)
        {
            VkCommandReorderer& reorderer = d->ensure_reorderer();
            VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_BARRIER_FENCE);
            cmd->fence.query = query;
            d->compute_has_commands = true;
        }
        return;
    }

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        if (d->query_pool)
        {
            vkCmdWriteTimestamp(d->compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, d->query_pool, query);
            d->compute_has_commands = true;
        }
    }
    else
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_write_timestamp;
        r.write_timestamp.query = query;
        d->add_record(r);
    }
}
#endif // NCNN_BENCHMARK

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
void VkCompute::record_import_android_hardware_buffer(const ImportAndroidHardwareBufferPipeline* pipeline, const VkImageMat& src, const VkMat& dst)
{
    if (d->use_reorder())
    {
        VkCommandReorderer& reorderer = d->ensure_reorderer();
        VkCommandArena& arena = reorderer.arena();
        VkReorderCmd* cmd = reorderer.alloc_cmd(VK_REORDER_CMD_IMPORT_AHB);

        VkReorderImageAccess* image_access = arena.alloc_array<VkReorderImageAccess>(1);
        image_access->image_mem = src.data;
        image_access->image = src.image();
        image_access->req_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        image_access->init_access = src.data->access_flags;
        image_access->init_stage = src.data->stage_flags;
        image_access->init_layout = src.data->image_layout;
        image_access->dst_access = VK_ACCESS_SHADER_READ_BIT;
        image_access->dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        image_access->is_write = false;
        image_access->discard_old_layout = true;

        VkReorderBufferAccess* buffer_access = arena.alloc_array<VkReorderBufferAccess>(1);
        buffer_access->buffer = dst.buffer();
        buffer_access->offset = dst.data->offset;
        buffer_access->size = dst.data->capacity;
        buffer_access->init_access = dst.data->access_flags;
        buffer_access->init_stage = dst.data->stage_flags;
        buffer_access->dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        buffer_access->dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        buffer_access->is_write = true;

        cmd->image_accesses = image_access;
        cmd->image_access_count = 1;
        cmd->buffer_accesses = buffer_access;
        cmd->buffer_access_count = 1;

        reorderer.capture_initial_buffer_state(dst.data->buffer, dst.data->offset, dst.data->capacity, dst.data->access_flags, dst.data->stage_flags);
        VkComputePrivate::update_buffer_state_on_record(dst.data, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true);

        // image and imageview can not be destroyed until command execution ends
        NCNN_XADD(&src.data->command_refcount, 1);
        d->image_blocks_to_destroy.push_back(src.data);
        d->retain_reorder_image(src);

        uint32_t group_count_x = (dst.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        uint32_t group_count_y = (dst.h + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        uint32_t group_count_z = (dst.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        ReorderImportAhbInfo* import_info = arena.alloc_array<ReorderImportAhbInfo>(1);
        import_info->pipeline = pipeline->pipeline();
        import_info->pipeline_layout = pipeline->pipeline_layout();
        import_info->descriptorset_layout = pipeline->descriptorset_layout();
        import_info->descriptor_update_template = pipeline->descriptor_update_template();
        import_info->sampler = pipeline->sampler;
        import_info->group_count_x = group_count_x;
        import_info->group_count_y = group_count_y;
        import_info->group_count_z = group_count_z;

        cmd->import_ahb.pipeline = import_info;
        cmd->import_ahb.src_image = src.data;
        cmd->import_ahb.dst_buffer = dst.buffer();
        cmd->import_ahb.dst_offset = dst.buffer_offset();
        cmd->import_ahb.dst_size = dst.total() * dst.elemsize;
        cmd->workgroup_count = (uint64_t)group_count_x * group_count_y * group_count_z;

        d->compute_has_commands = true;
        return;
    }

    barrier_readwrite(dst);

    // image layout transform undefined @ null to general @ compute
    {
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = src.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        d->record_image_barrier(barrier, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // record bind pipeline
    d->flush_pending_barriers();
    if (pipeline->pipeline() != d->last_bound_pipeline)
    {
        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdBindPipeline(d->compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
            d->compute_has_commands = true;
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(d->compute_command_buffer, pipeline->pipeline_layout());
#endif
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_pipeline;
            r.bind_pipeline.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_pipeline.pipeline = pipeline->pipeline();
#if NCNN_COVERAGE
            r.bind_pipeline.pipeline_layout = pipeline->pipeline_layout();
#endif
            d->add_record(r);
        }
        d->last_bound_pipeline = pipeline->pipeline();
    }

    // record update bindings
    {
        VkDescriptorImageInfo descriptorImageInfo;
        descriptorImageInfo.sampler = pipeline->sampler;
        descriptorImageInfo.imageView = src.imageview();
        descriptorImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkDescriptorBufferInfo descriptorBufferInfo;
        descriptorBufferInfo.buffer = dst.buffer();
        descriptorBufferInfo.offset = dst.buffer_offset();
        descriptorBufferInfo.range = dst.total() * dst.elemsize;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            struct ImportAndroidHardwareBufferDescriptorInfo
            {
                VkDescriptorImageInfo imageInfo;
                VkDescriptorBufferInfo bufferInfo;
                VkDescriptorBufferInfo buffer4Info;
            };

            ImportAndroidHardwareBufferDescriptorInfo info;
            info.imageInfo = descriptorImageInfo;
            info.bufferInfo = descriptorBufferInfo;
            info.buffer4Info = descriptorBufferInfo;

            vkdev->vkCmdPushDescriptorSetWithTemplateKHR(d->compute_command_buffer, pipeline->descriptor_update_template(), pipeline->pipeline_layout(), 0, &info);
            d->compute_has_commands = true;
        }
        else
        {
            // allocate descriptorset from reusable pool buckets
            VkDescriptorPoolSize poolSizes[2];
            poolSizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            poolSizes[0].descriptorCount = 1;
            poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            poolSizes[1].descriptorCount = 2;

            VkDescriptorSet descriptorset = d->allocate_descriptorset(pipeline->descriptorset_layout(), poolSizes, 2);
            if (!descriptorset)
                return;
            d->descriptorsets.push_back(descriptorset);

            if (vkdev->info.support_VK_KHR_descriptor_update_template())
            {
                struct ImportAndroidHardwareBufferDescriptorInfo
                {
                    VkDescriptorImageInfo imageInfo;
                    VkDescriptorBufferInfo bufferInfo;
                    VkDescriptorBufferInfo buffer4Info;
                };

                ImportAndroidHardwareBufferDescriptorInfo info;
                info.imageInfo = descriptorImageInfo;
                info.bufferInfo = descriptorBufferInfo;
                info.buffer4Info = descriptorBufferInfo;

                vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, pipeline->descriptor_update_template(), &info);
            }
            else
            {
                VkWriteDescriptorSet writeDescriptorSets[3];
                writeDescriptorSets[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writeDescriptorSets[0].pNext = 0;
                writeDescriptorSets[0].dstSet = descriptorset;
                writeDescriptorSets[0].dstBinding = 0;
                writeDescriptorSets[0].dstArrayElement = 0;
                writeDescriptorSets[0].descriptorCount = 1;
                writeDescriptorSets[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writeDescriptorSets[0].pImageInfo = &descriptorImageInfo;
                writeDescriptorSets[0].pBufferInfo = 0;
                writeDescriptorSets[0].pTexelBufferView = 0;
                writeDescriptorSets[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writeDescriptorSets[1].pNext = 0;
                writeDescriptorSets[1].dstSet = descriptorset;
                writeDescriptorSets[1].dstBinding = 1;
                writeDescriptorSets[1].dstArrayElement = 0;
                writeDescriptorSets[1].descriptorCount = 1;
                writeDescriptorSets[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writeDescriptorSets[1].pImageInfo = 0;
                writeDescriptorSets[1].pBufferInfo = &descriptorBufferInfo;
                writeDescriptorSets[1].pTexelBufferView = 0;
                writeDescriptorSets[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writeDescriptorSets[2].pNext = 0;
                writeDescriptorSets[2].dstSet = descriptorset;
                writeDescriptorSets[2].dstBinding = 2;
                writeDescriptorSets[2].dstArrayElement = 0;
                writeDescriptorSets[2].descriptorCount = 1;
                writeDescriptorSets[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writeDescriptorSets[2].pImageInfo = 0;
                writeDescriptorSets[2].pBufferInfo = &descriptorBufferInfo;
                writeDescriptorSets[2].pTexelBufferView = 0;

                vkUpdateDescriptorSets(vkdev->vkdevice(), 3, writeDescriptorSets, 0, 0);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_descriptorsets;
            r.bind_descriptorsets.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_descriptorsets.pipeline_layout = pipeline->pipeline_layout();
            r.bind_descriptorsets.descriptorset_count = 1;
            r.bind_descriptorsets.descriptorset_offset = d->descriptorsets.size() - 1;
            d->add_record(r);
        }
    }

    // record dispatch
    {
        uint32_t group_count_x = (dst.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        uint32_t group_count_y = (dst.h + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        uint32_t group_count_z = (dst.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        uint32_t values[6] = {0, 0, 0, group_count_x, group_count_y, group_count_z};

        d->record_push_constants(pipeline->pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, sizeof(values), values);

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdDispatch(d->compute_command_buffer, group_count_x, group_count_y, group_count_z);
            d->compute_has_commands = true;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_dispatch;
            r.dispatch.group_count_x = group_count_x;
            r.dispatch.group_count_y = group_count_y;
            r.dispatch.group_count_z = group_count_z;
            d->add_record(r);
        }
    }
}
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API

int VkCompute::submit_and_wait()
{
    // NCNN_LOGE("submit_and_wait");

    // flush deferred records first; coalesced barriers are flushed by end_compute_command_buffer
    d->flush_pending_commands();

    const bool has_pending_sync = d->executing || d->upload_upload_pending
                                  || d->compute_compute_pending
                                  || d->compute_upload_pending || d->upload_compute_pending;

    if (d->compute_has_commands || has_pending_sync)
    {
        // end command buffer before clearing records, so pending coalesced barriers are emitted first
        d->end_compute_command_buffer();
        d->clear_records(false);

        int ret = 0;

        // reset fence
        {
            VkResult vkret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
            if (vkret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", vkret);
                ret = -1;
            }
        }

        // submit final compute, then drain earlier work even if submission fails
        if (ret == 0)
        {
            VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
            if (compute_queue == 0)
            {
                NCNN_LOGE("out of compute queue");
                ret = -1;
            }
            else
            {
                // submit compute
                {
                    VkSemaphore waits[4];
                    uint32_t wait_count = 0;
                    if (d->compute_compute_pending)
                        waits[wait_count++] = d->compute_compute_semaphore;
                    if (d->upload_compute_pending)
                        waits[wait_count++] = d->upload_compute_semaphore;
                    // a group with only mapped host writes has no upload notification
                    if (d->compute_upload_pending)
                        waits[wait_count++] = d->compute_upload_semaphore;
                    // consume the upload-chain tail so all four handles can survive reset
                    if (d->upload_upload_pending)
                        waits[wait_count++] = d->upload_upload_semaphore;
                    VkPipelineStageFlags wait_stages[4] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

                    VkSubmitInfo submitInfo;
                    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    submitInfo.pNext = 0;
                    submitInfo.waitSemaphoreCount = wait_count;
                    submitInfo.pWaitSemaphores = waits;
                    submitInfo.pWaitDstStageMask = wait_stages;
                    submitInfo.commandBufferCount = 1;
                    submitInfo.pCommandBuffers = &d->compute_command_buffer;
                    submitInfo.signalSemaphoreCount = 0;
                    submitInfo.pSignalSemaphores = 0;

                    VkResult vkret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
                    if (vkret != VK_SUCCESS)
                    {
                        NCNN_LOGE("vkQueueSubmit failed %d", vkret);
                        ret = -1;
                    }
                    else
                    {
                        d->executing = true;
                        d->compute_compute_pending = false;
                        d->compute_upload_pending = false;
                        d->upload_compute_pending = false;
                    }
                }

                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
            }
        }

        // wait
        if (d->executing)
        {
            if (d->wait_fence(d->compute_command_fence) != 0)
                return -1;
            d->executing = false;
        }
        if (d->upload_upload_pending)
        {
            if (d->wait_fence(d->upload_command_fence) != 0)
                return -1;
            d->upload_upload_pending = false;
        }

        // discard unconsumed signals after interrupted submission
        if (d->compute_compute_pending || d->upload_compute_pending || d->compute_upload_pending)
        {
            d->destroy_semaphores();
        }
        if (ret != 0)
            return -1;

        // handle deferred post records
        d->handle_post_records();
    }
    else
    {
        // nothing recorded on compute command buffer and no pending work: skip submit and fence waits
        d->clear_records(false);
        d->handle_post_records();
    }

    d->clear_records(true);
    d->clear_descriptorsets();
    d->weight_buffers.clear();
    d->weight_staging_buffers.clear();

    d->pending_dispatch_total = 0;

    return 0;
}

int VkCompute::reset()
{
    if (d->executing)
    {
        if (d->wait_fence(d->compute_command_fence) != 0)
            return -1;
        d->executing = false;
    }
    if (d->upload_upload_pending)
    {
        if (d->wait_fence(d->upload_command_fence) != 0)
            return -1;
        d->upload_upload_pending = false;
    }

    if (d->compute_compute_pending || d->upload_compute_pending || d->compute_upload_pending || d->upload_upload_pending)
    {
        d->destroy_semaphores();
    }

    // reset command buffers before releasing upload and weight views
    if (d->reset_command_buffer(d->compute_command_buffer) != 0)
        return -1;
    if (d->reset_command_buffer(d->upload_command_buffer) != 0)
        return -1;

    d->upload_staging_buffers.clear();
    d->download_post_buffers.clear();
    d->download_post_mats_fp16.clear();
    d->download_post_mats.clear();

    d->clear_image_blocks();
    d->clear_descriptorsets();

    d->clear_records(true);
    d->weight_buffers.clear();
    d->weight_staging_buffers.clear();

    d->pending_dispatch_total = 0;

    // reset compute command fence
    {
        VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetFences failed %d", ret);
            return -1;
        }
    }

    if (d->create_semaphores() != 0)
        return -1;

    // begin compute command buffer
    {
        d->begin_command_buffer(d->compute_command_buffer);
    }

#if NCNN_BENCHMARK
    if (d->query_pool)
    {
        vkCmdResetQueryPool(d->compute_command_buffer, d->query_pool, 0, d->query_count);
        d->compute_has_commands = true;
    }
#endif // NCNN_BENCHMARK

    return 0;
}

uint64_t VkCompute::pending_dispatch_total() const
{
    return d->pending_dispatch_total;
}

void VkCompute::set_command_reorder(bool enabled)
{
    if (is_command_reorder_disabled_by_env())
    {
        d->reorder_mode = VK_CMD_REORDER_LEGACY;
        return;
    }

    if (d->compute_has_commands || (d->reorderer && !d->reorderer->empty()))
        return;

    if (!enabled)
    {
        d->reorder_mode = VK_CMD_REORDER_LEGACY;
    }
    else if (is_command_reorder_passthrough_by_env())
    {
        d->reorder_mode = VK_CMD_REORDER_PASSTHROUGH;
    }
    else
    {
        d->reorder_mode = VK_CMD_REORDER_FULL;
    }

    if (d->reorderer)
        d->reorderer->set_mode(d->reorder_mode);
}

bool VkCompute::command_reorder_enabled() const
{
    return d->use_reorder();
}

#if NCNN_BENCHMARK
int VkCompute::create_query_pool(uint32_t _query_count)
{
    d->query_count = _query_count;

    VkQueryPoolCreateInfo queryPoolCreateInfo;
    queryPoolCreateInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryPoolCreateInfo.pNext = 0;
    queryPoolCreateInfo.flags = 0;
    queryPoolCreateInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryPoolCreateInfo.queryCount = d->query_count;
    queryPoolCreateInfo.pipelineStatistics = 0;

    VkResult ret = vkCreateQueryPool(vkdev->vkdevice(), &queryPoolCreateInfo, 0, &d->query_pool);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateQueryPool failed %d", ret);
        return -1;
    }

    if (d->query_pool)
    {
        vkCmdResetQueryPool(d->compute_command_buffer, d->query_pool, 0, d->query_count);
        d->compute_has_commands = true;
    }

    return 0;
}

int VkCompute::get_query_pool_results(uint32_t first_query, uint32_t query_count, std::vector<uint64_t>& results)
{
    if (results.size() < first_query + query_count)
    {
        NCNN_LOGE("results not large enough");
        return -1;
    }

    VkResult ret = vkGetQueryPoolResults(vkdev->vkdevice(), d->query_pool, first_query, query_count,
                                         query_count * sizeof(uint64_t), results.data() + first_query, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (ret != VK_SUCCESS && ret != VK_NOT_READY)
    {
        NCNN_LOGE("vkGetQueryPoolResults failed %d", ret);
        return -1;
    }

    return 0;
}
#endif // NCNN_BENCHMARK

void VkCompute::barrier_readwrite(const VkMat& binding)
{
    // Always establish a memory dependency before shader write/readwrite:
    // consecutive writes need WAW ordering and preceding reads need WAR ordering.
    VkBufferMemoryBarrier barrier;
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.pNext = 0;
    barrier.srcAccessMask = binding.data->access_flags;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = binding.buffer();
    barrier.offset = binding.data->offset;
    barrier.size = binding.data->capacity;

    VkPipelineStageFlags src_stage = binding.data->stage_flags;
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

    d->record_buffer_barrier(barrier, src_stage, dst_stage);

    // mark device shader-readwrite @ compute
    binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
}

void VkCompute::barrier_readonly(const VkMat& binding)
{
    // Skip barriers when already shader-read @ compute from a prior read-only barrier in this command context.
    if (binding.data->access_flags != VK_ACCESS_SHADER_READ_BIT || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = binding.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = binding.buffer();
        barrier.offset = binding.data->offset;
        barrier.size = binding.data->capacity;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        d->record_buffer_barrier(barrier, src_stage, dst_stage);

        // mark device shader-read @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

void VkCompute::barrier_readwrite(const VkImageMat& binding)
{
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->image_layout != VK_IMAGE_LAYOUT_GENERAL || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // image layout transform any @ any to shader-readwrite @ compute
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = binding.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.oldLayout = binding.data->image_layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = binding.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        d->record_image_barrier(barrier, src_stage, dst_stage);

        // mark image shader-readwrite @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        binding.data->image_layout = VK_IMAGE_LAYOUT_GENERAL;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

void VkCompute::barrier_readonly(const VkImageMat& binding)
{
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->image_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // image layout transform any @ any to shader-readonly-optimal @ compute
        VkImageMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = binding.data->access_flags;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = binding.data->image_layout;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = binding.image();
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        d->record_image_barrier(barrier, src_stage, dst_stage);

        // mark image shader-readonly-optimal @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
        binding.data->image_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

class VkTransferPrivate
{
public:
    VkTransferPrivate(const VulkanDevice* _vkdev);
    ~VkTransferPrivate();

    int init();
    int begin_command_buffer();
    void flush_pending_copies();
    int end_command_buffer();

    const VulkanDevice* vkdev;

    uint64_t pending_upload_total;
    bool compute_has_work;
    bool upload_has_work;

    VkCommandPool compute_command_pool;
    VkCommandPool transfer_command_pool;

    VkCommandBuffer upload_command_buffer;
    VkCommandBuffer compute_command_buffer;

    VkSemaphore upload_compute_semaphore;

    VkFence upload_command_fence;
    VkFence compute_command_fence;

    std::vector<VkMat> upload_staging_buffers;
    std::vector<PendingBufferCopy> pending_copies;
    std::vector<VkBufferMemoryBarrier> pending_barriers;
    std::vector<VkBufferCopy> pending_copy_regions;
};

VkTransferPrivate::VkTransferPrivate(const VulkanDevice* _vkdev)
    : vkdev(_vkdev)
{
    pending_upload_total = 0;
    compute_has_work = false;
    upload_has_work = false;

    compute_command_pool = 0;
    transfer_command_pool = 0;

    upload_command_buffer = 0;
    compute_command_buffer = 0;

    upload_compute_semaphore = 0;

    upload_command_fence = 0;
    compute_command_fence = 0;

    init();
}

VkTransferPrivate::~VkTransferPrivate()
{
    vkDestroyFence(vkdev->vkdevice(), compute_command_fence, 0);

    vkFreeCommandBuffers(vkdev->vkdevice(), compute_command_pool, 1, &compute_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), compute_command_pool, 0);

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        vkDestroyFence(vkdev->vkdevice(), upload_command_fence, 0);

        vkDestroySemaphore(vkdev->vkdevice(), upload_compute_semaphore, 0);

        vkFreeCommandBuffers(vkdev->vkdevice(), transfer_command_pool, 1, &upload_command_buffer);
        vkDestroyCommandPool(vkdev->vkdevice(), transfer_command_pool, 0);
    }
}

int VkTransferPrivate::init()
{
    // compute_command_pool
    {
        VkCommandPoolCreateInfo commandPoolCreateInfo;
        commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolCreateInfo.pNext = 0;
        commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolCreateInfo.queueFamilyIndex = vkdev->info.compute_queue_family_index();

        VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &compute_command_pool);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateCommandPool failed %d", ret);
            return -1;
        }
    }

    // compute_command_buffer
    {
        VkCommandBufferAllocateInfo commandBufferAllocateInfo;
        commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandBufferAllocateInfo.pNext = 0;
        commandBufferAllocateInfo.commandPool = compute_command_pool;
        commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandBufferAllocateInfo.commandBufferCount = 1;

        VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &compute_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
            return -1;
        }
    }

    // compute_command_fence
    {
        VkFenceCreateInfo fenceCreateInfo;
        fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceCreateInfo.pNext = 0;
        fenceCreateInfo.flags = 0;

        VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateFence failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        // transfer_command_pool
        {
            VkCommandPoolCreateInfo commandPoolCreateInfo;
            commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            commandPoolCreateInfo.pNext = 0;
            commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            commandPoolCreateInfo.queueFamilyIndex = vkdev->info.transfer_queue_family_index();

            VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &transfer_command_pool);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateCommandPool failed %d", ret);
                return -1;
            }
        }

        // upload_command_buffer
        {
            VkCommandBufferAllocateInfo commandBufferAllocateInfo;
            commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            commandBufferAllocateInfo.pNext = 0;
            commandBufferAllocateInfo.commandPool = transfer_command_pool;
            commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            commandBufferAllocateInfo.commandBufferCount = 1;

            VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &upload_command_buffer);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
                return -1;
            }
        }

        // upload_compute_semaphore
        {
            VkSemaphoreCreateInfo semaphoreCreateInfo;
            semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            semaphoreCreateInfo.pNext = 0;
            semaphoreCreateInfo.flags = 0;

            VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &upload_compute_semaphore);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateSemaphore failed %d", ret);
                return -1;
            }
        }

        // upload_command_fence
        {
            VkFenceCreateInfo fenceCreateInfo;
            fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fenceCreateInfo.pNext = 0;
            fenceCreateInfo.flags = 0;

            VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateFence failed %d", ret);
                return -1;
            }
        }
    }

    begin_command_buffer();

    return 0;
}

int VkTransferPrivate::begin_command_buffer()
{
    compute_has_work = false;
    upload_has_work = false;

    {
        VkCommandBufferBeginInfo commandBufferBeginInfo;
        commandBufferBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        commandBufferBeginInfo.pNext = 0;
        commandBufferBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        commandBufferBeginInfo.pInheritanceInfo = 0;

        VkResult ret = vkBeginCommandBuffer(compute_command_buffer, &commandBufferBeginInfo);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkBeginCommandBuffer failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        {
            VkCommandBufferBeginInfo commandBufferBeginInfo;
            commandBufferBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            commandBufferBeginInfo.pNext = 0;
            commandBufferBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            commandBufferBeginInfo.pInheritanceInfo = 0;

            VkResult ret = vkBeginCommandBuffer(upload_command_buffer, &commandBufferBeginInfo);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkBeginCommandBuffer failed %d", ret);
                return -1;
            }
        }
    }

    return 0;
}

void VkTransferPrivate::flush_pending_copies()
{
    if (pending_copies.empty())
        return;

    const bool unified = vkdev->info.unified_compute_transfer_queue();
    VkCommandBuffer command_buffer = unified ? compute_command_buffer : upload_command_buffer;

    compute_has_work = true;
    if (!unified)
        upload_has_work = true;

    pending_barriers.resize(pending_copies.size());

    // batched barrier staging host-write @ null to transfer-read @ queue
    for (size_t i = 0; i < pending_copies.size(); i++)
    {
        pending_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        pending_barriers[i].pNext = 0;
        pending_barriers[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        pending_barriers[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pending_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pending_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pending_barriers[i].buffer = pending_copies[i].src_buffer;
        pending_barriers[i].offset = pending_copies[i].src_offset;
        pending_barriers[i].size = pending_copies[i].size;
    }
    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, (uint32_t)pending_barriers.size(), pending_barriers.data(), 0, 0);

    // batched copies grouped by consecutive (src_buffer, dst_buffer) runs
    record_batched_buffer_copies(command_buffer, pending_copies, pending_copy_regions);

    if (unified)
    {
        // batched barrier device transfer-write @ compute to shader-read @ compute
        for (size_t j = 0; j < pending_copies.size(); j++)
        {
            pending_barriers[j].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pending_barriers[j].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            pending_barriers[j].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pending_barriers[j].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pending_barriers[j].buffer = pending_copies[j].dst_buffer;
            pending_barriers[j].offset = pending_copies[j].dst_offset;
            pending_barriers[j].size = pending_copies[j].size;
        }
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, (uint32_t)pending_barriers.size(), pending_barriers.data(), 0, 0);
    }
    else
    {
        // batched queue ownership transfer: release @ transfer
        const uint32_t src_qf = vkdev->info.transfer_queue_family_index();
        const uint32_t dst_qf = vkdev->info.compute_queue_family_index();
        for (size_t j = 0; j < pending_copies.size(); j++)
        {
            pending_barriers[j].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pending_barriers[j].dstAccessMask = 0;
            pending_barriers[j].srcQueueFamilyIndex = src_qf;
            pending_barriers[j].dstQueueFamilyIndex = dst_qf;
            pending_barriers[j].buffer = pending_copies[j].dst_buffer;
            pending_barriers[j].offset = pending_copies[j].dst_offset;
            pending_barriers[j].size = pending_copies[j].size;
        }
        vkCmdPipelineBarrier(upload_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, 0, (uint32_t)pending_barriers.size(), pending_barriers.data(), 0, 0);

        // batched queue ownership transfer: acquire @ compute
        for (size_t j = 0; j < pending_copies.size(); j++)
        {
            pending_barriers[j].srcAccessMask = 0;
            pending_barriers[j].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        }
        vkCmdPipelineBarrier(compute_command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, (uint32_t)pending_barriers.size(), pending_barriers.data(), 0, 0);
    }

    pending_copies.clear();
}

int VkTransferPrivate::end_command_buffer()
{
    flush_pending_copies();

    {
        VkResult ret = vkEndCommandBuffer(compute_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        {
            VkResult ret = vkEndCommandBuffer(upload_command_buffer);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
                return -1;
            }
        }
    }

    return 0;
}

VkTransfer::VkTransfer(const VulkanDevice* _vkdev)
    : vkdev(_vkdev), d(new VkTransferPrivate(_vkdev))
{
}

VkTransfer::~VkTransfer()
{
    delete d;
}

void VkTransfer::record_upload(const Mat& src, VkMat& dst, const Option& opt, bool flatten)
{
    //     NCNN_LOGE("record_upload src = %d | %d %d %d @ %d", src.dims, src.w, src.h, src.c, src.elempack);

    // NOTE keep the hack here ?
    if (src.elembits() == 32)
    {
        if (opt.use_bf16_storage || opt.use_bf16_packed)
        {
            Mat src_bf16;
            cast_float32_to_bfloat16(src, src_bf16, opt);

            record_upload(src_bf16, dst, opt, flatten);

            return;
        }
        else if (opt.use_fp16_storage || opt.use_fp16_packed)
        {
            Mat src_fp16;
            cast_float32_to_float16(src, src_fp16, opt);

            record_upload(src_fp16, dst, opt, flatten);

            return;
        }
    }

    Mat src_flattened = flatten ? src.reshape(src.w * src.h * src.d * src.c) : src;

    // create dst
    dst.create_like(src_flattened, opt.blob_vkallocator);

    if (dst.empty())
        return;

    if (dst.data->storage_type == 3 && !(dst.data->access_flags & VK_ACCESS_HOST_WRITE_BIT))
    {
        NCNN_LOGE("disk weight is read-only after finalize_weights");
        return;
    }
    if (dst.mapped_ptr())
    {
        // memcpy src_flattened to device
        for (int b = 0; b < src_flattened.n; b++)
        {
            const Mat src_b = src_flattened.batch(b);
            VkMat dst_b = dst.batch(b);
            memcpy(dst_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
        }

        // file mappings are flushed by finalize_weights()
        if (dst.data->storage_type == 3)
            return;

        dst.allocator->flush(dst.data);
        if (dst.data->storage_type == 0)
        {
            // barrier device host-write @ null to shader-read @ compute
            {
                VkBufferMemoryBarrier barrier;
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.pNext = 0;
                barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = dst.buffer();
                barrier.offset = dst.buffer_offset();
                barrier.size = dst.buffer_capacity();

                VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_HOST_BIT;
                VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

                vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, &barrier, 0, 0);
                d->compute_has_work = true;
            }

            d->pending_upload_total += dst.buffer_capacity();
        }
        dst.data->access_flags = dst.data->storage_type == 0 ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_HOST_WRITE_BIT;
        dst.data->stage_flags = dst.data->storage_type == 0 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_HOST_BIT;
        return;
    }

    // create staging
    VkMat dst_staging;
    dst_staging.create_like(src_flattened, opt.staging_vkallocator);
    if (dst_staging.empty())
    {
        dst.release();
        return;
    }

    // memcpy src_flattened to staging
    for (int b = 0; b < src_flattened.n; b++)
    {
        const Mat src_b = src_flattened.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    const size_t copy_size = std::min(dst_staging.buffer_capacity(), dst.buffer_capacity());
    append_pending_buffer_copy(d->pending_copies, dst_staging.buffer(), dst_staging.buffer_offset(), dst.buffer(), dst.buffer_offset(), copy_size);

    dst.data->access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    dst.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
    d->pending_upload_total += dst.buffer_capacity();
}

int VkTransfer::submit_and_wait()
{
    //     NCNN_LOGE("submit_and_wait");

    if (d->pending_copies.empty() && !d->compute_has_work)
    {
        // nothing was recorded: skip submit and fence waits entirely
        return reset();
    }

    // end command buffer
    if (d->end_command_buffer() != 0)
        return -1;

    if (vkdev->info.unified_compute_transfer_queue())
    {
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of compute queue");
            return -1;
        }

        // submit compute
        {
            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 0;
            submitInfo.pWaitSemaphores = 0;
            submitInfo.pWaitDstStageMask = 0;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->compute_command_buffer;
            submitInfo.signalSemaphoreCount = 0;
            submitInfo.pSignalSemaphores = 0;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &d->compute_command_fence, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }
    else if (d->upload_has_work)
    {
        // copies on transfer queue plus queue-family acquire barriers on compute queue
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of compute queue");
            return -1;
        }

        VkQueue transfer_queue = vkdev->acquire_queue(vkdev->info.transfer_queue_family_index());
        if (transfer_queue == 0)
        {
            NCNN_LOGE("out of transfer queue");
            vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
            return -1;
        }

        // submit upload
        {
            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 0;
            submitInfo.pWaitSemaphores = 0;
            submitInfo.pWaitDstStageMask = 0;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->upload_command_buffer;
            submitInfo.signalSemaphoreCount = 1;
            submitInfo.pSignalSemaphores = &d->upload_compute_semaphore;

            VkResult ret = vkQueueSubmit(transfer_queue, 1, &submitInfo, d->upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }
        {
            VkPipelineStageFlags wait_dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 1;
            submitInfo.pWaitSemaphores = &d->upload_compute_semaphore;
            submitInfo.pWaitDstStageMask = &wait_dst_stage;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->compute_command_buffer;
            submitInfo.signalSemaphoreCount = 0;
            submitInfo.pSignalSemaphores = 0;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
        vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

        VkFence fences[2] = {d->upload_command_fence, d->compute_command_fence};

        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 2, fences, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }
    else
    {
        // only mappable host-write barriers on compute queue; skip transfer queue submit and semaphore
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of compute queue");
            return -1;
        }

        {
            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 0;
            submitInfo.pWaitSemaphores = 0;
            submitInfo.pWaitDstStageMask = 0;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->compute_command_buffer;
            submitInfo.signalSemaphoreCount = 0;
            submitInfo.pSignalSemaphores = 0;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &d->compute_command_fence, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }

    d->pending_upload_total = 0;

    return 0;
}

int VkTransfer::reset()
{
    d->pending_copies.clear();
    d->upload_staging_buffers.clear();

    d->pending_upload_total = 0;

    // reset command buffer and fence
    {
        VkResult ret = vkResetCommandBuffer(d->compute_command_buffer, 0);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
            return -1;
        }
    }
    {
        VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetFences failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        {
            VkResult ret = vkResetCommandBuffer(d->upload_command_buffer, 0);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
                return -1;
            }
        }
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &d->upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                return -1;
            }
        }
    }

    d->begin_command_buffer();

    return 0;
}

uint64_t VkTransfer::pending_upload_total() const
{
    return d->pending_upload_total;
}

} // namespace ncnn

#endif // NCNN_VULKAN
