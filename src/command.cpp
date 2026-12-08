// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"

#if NCNN_VULKAN

#include "option.h"
#include "pipeline.h"

namespace ncnn {

static bool is_deferred_buffer(const VkBufferMemory* memory)
{
    return memory && memory->storage_type != 0;
}

// synchronization2 is usable only when both the barrier and the submit entry points are present
static bool use_synchronization2(const VulkanDevice* vkdev)
{
    return vkdev->vkCmdPipelineBarrier2KHR != 0 && vkdev->vkQueueSubmit2KHR != 0 && vkdev->info.querySynchronization2Features().synchronization2;
}

static VkPipelineStageFlags2 translate_stage_mask(VkPipelineStageFlags stage, bool transfer_as_copy)
{
    if (stage == 0)
        return VK_PIPELINE_STAGE_2_NONE;

    VkPipelineStageFlags2 out = 0;

    if (stage & VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
        out |= VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    if (stage & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
        out |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    // ncnn only records copy commands for the transfer stage, never clear/blit/resolve
    if (stage & VK_PIPELINE_STAGE_TRANSFER_BIT)
        out |= transfer_as_copy ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    if (stage & VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
        out |= VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    if (stage & VK_PIPELINE_STAGE_HOST_BIT)
        out |= VK_PIPELINE_STAGE_2_HOST_BIT;
    if (stage & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)
        out |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    // keep any unmapped bit so that an unexpected stage never degrades into a no-op dependency
    const VkPipelineStageFlags mapped = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                        | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                        | VK_PIPELINE_STAGE_TRANSFER_BIT
                                        | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
                                        | VK_PIPELINE_STAGE_HOST_BIT
                                        | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    out |= (VkPipelineStageFlags2)(stage & (VkPipelineStageFlags)~mapped);

    return out;
}

// legacy code sets access bits on top-of-pipe / bottom-of-pipe, which synchronization2 rejects
static VkAccessFlags2 sanitize_access_mask2(VkPipelineStageFlags2 stage, VkAccessFlags access)
{
    if (stage == VK_PIPELINE_STAGE_2_NONE || stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT || stage == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
        return VK_ACCESS_2_NONE;

    // all 32-bit VkAccessFlagBits share bit positions with VkAccessFlagBits2
    return (VkAccessFlags2)access;
}

// the single funnel for every barrier recorded in this file
static void cmd_pipeline_barrier(const VulkanDevice* vkdev, VkCommandBuffer command_buffer,
                                 VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
                                 uint32_t memory_barrier_count, const VkMemoryBarrier* memory_barriers,
                                 uint32_t buffer_memory_barrier_count, const VkBufferMemoryBarrier* buffer_memory_barriers,
                                 uint32_t image_memory_barrier_count, const VkImageMemoryBarrier* image_memory_barriers)
{
    if (use_synchronization2(vkdev))
    {
        const VkPipelineStageFlags2 src_stage = translate_stage_mask(src_stage_mask, true);
        const VkPipelineStageFlags2 dst_stage = translate_stage_mask(dst_stage_mask, true);

        // keep the common single barrier case off the heap
        const uint32_t stack_barrier_count = 8;

        VkMemoryBarrier2KHR memory_barriers_stack[stack_barrier_count];
        VkBufferMemoryBarrier2KHR buffer_barriers_stack[stack_barrier_count];
        VkImageMemoryBarrier2KHR image_barriers_stack[stack_barrier_count];

        std::vector<VkMemoryBarrier2KHR> memory_barriers_heap;
        std::vector<VkBufferMemoryBarrier2KHR> buffer_barriers_heap;
        std::vector<VkImageMemoryBarrier2KHR> image_barriers_heap;

        VkMemoryBarrier2KHR* p_memory_barriers = memory_barriers_stack;
        VkBufferMemoryBarrier2KHR* p_buffer_barriers = buffer_barriers_stack;
        VkImageMemoryBarrier2KHR* p_image_barriers = image_barriers_stack;

        if (memory_barrier_count > stack_barrier_count)
        {
            memory_barriers_heap.resize(memory_barrier_count);
            p_memory_barriers = &memory_barriers_heap[0];
        }
        if (buffer_memory_barrier_count > stack_barrier_count)
        {
            buffer_barriers_heap.resize(buffer_memory_barrier_count);
            p_buffer_barriers = &buffer_barriers_heap[0];
        }
        if (image_memory_barrier_count > stack_barrier_count)
        {
            image_barriers_heap.resize(image_memory_barrier_count);
            p_image_barriers = &image_barriers_heap[0];
        }

        for (uint32_t i = 0; i < memory_barrier_count; i++)
        {
            const VkMemoryBarrier& barrier = memory_barriers[i];

            p_memory_barriers[i].sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR;
            p_memory_barriers[i].pNext = 0;
            p_memory_barriers[i].srcStageMask = src_stage;
            p_memory_barriers[i].srcAccessMask = sanitize_access_mask2(src_stage, barrier.srcAccessMask);
            p_memory_barriers[i].dstStageMask = dst_stage;
            p_memory_barriers[i].dstAccessMask = sanitize_access_mask2(dst_stage, barrier.dstAccessMask);
        }

        for (uint32_t i = 0; i < buffer_memory_barrier_count; i++)
        {
            const VkBufferMemoryBarrier& barrier = buffer_memory_barriers[i];

            p_buffer_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR;
            p_buffer_barriers[i].pNext = 0;
            p_buffer_barriers[i].srcStageMask = src_stage;
            p_buffer_barriers[i].srcAccessMask = sanitize_access_mask2(src_stage, barrier.srcAccessMask);
            p_buffer_barriers[i].dstStageMask = dst_stage;
            p_buffer_barriers[i].dstAccessMask = sanitize_access_mask2(dst_stage, barrier.dstAccessMask);
            p_buffer_barriers[i].srcQueueFamilyIndex = barrier.srcQueueFamilyIndex;
            p_buffer_barriers[i].dstQueueFamilyIndex = barrier.dstQueueFamilyIndex;
            p_buffer_barriers[i].buffer = barrier.buffer;
            p_buffer_barriers[i].offset = barrier.offset;
            p_buffer_barriers[i].size = barrier.size;
        }

        for (uint32_t i = 0; i < image_memory_barrier_count; i++)
        {
            const VkImageMemoryBarrier& barrier = image_memory_barriers[i];

            p_image_barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR;
            p_image_barriers[i].pNext = 0;
            p_image_barriers[i].srcStageMask = src_stage;
            p_image_barriers[i].srcAccessMask = sanitize_access_mask2(src_stage, barrier.srcAccessMask);
            p_image_barriers[i].dstStageMask = dst_stage;
            p_image_barriers[i].dstAccessMask = sanitize_access_mask2(dst_stage, barrier.dstAccessMask);
            p_image_barriers[i].oldLayout = barrier.oldLayout;
            p_image_barriers[i].newLayout = barrier.newLayout;
            p_image_barriers[i].srcQueueFamilyIndex = barrier.srcQueueFamilyIndex;
            p_image_barriers[i].dstQueueFamilyIndex = barrier.dstQueueFamilyIndex;
            p_image_barriers[i].image = barrier.image;
            p_image_barriers[i].subresourceRange = barrier.subresourceRange;
        }

        VkDependencyInfoKHR dependency_info;
        dependency_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR;
        dependency_info.pNext = 0;
        dependency_info.dependencyFlags = 0;
        dependency_info.memoryBarrierCount = memory_barrier_count;
        dependency_info.pMemoryBarriers = memory_barrier_count ? p_memory_barriers : 0;
        dependency_info.bufferMemoryBarrierCount = buffer_memory_barrier_count;
        dependency_info.pBufferMemoryBarriers = buffer_memory_barrier_count ? p_buffer_barriers : 0;
        dependency_info.imageMemoryBarrierCount = image_memory_barrier_count;
        dependency_info.pImageMemoryBarriers = image_memory_barrier_count ? p_image_barriers : 0;

        vkdev->vkCmdPipelineBarrier2KHR(command_buffer, &dependency_info);
        return;
    }

    if (src_stage_mask == 0)
        src_stage_mask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (dst_stage_mask == 0)
        dst_stage_mask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

    vkCmdPipelineBarrier(command_buffer, src_stage_mask, dst_stage_mask, 0, memory_barrier_count, memory_barriers, buffer_memory_barrier_count, buffer_memory_barriers, image_memory_barrier_count, image_memory_barriers);
}

// the single funnel for every queue submission recorded in this file
static VkResult queue_submit(const VulkanDevice* vkdev, VkQueue queue, uint32_t submit_count, const VkSubmitInfo* submits, VkFence fence)
{
    if (vkdev->vkQueueSubmit2KHR && vkdev->info.querySynchronization2Features().synchronization2)
    {
        uint32_t wait_semaphore_total = 0;
        uint32_t command_buffer_total = 0;
        uint32_t signal_semaphore_total = 0;
        for (uint32_t i = 0; i < submit_count; i++)
        {
            wait_semaphore_total += submits[i].waitSemaphoreCount;
            command_buffer_total += submits[i].commandBufferCount;
            signal_semaphore_total += submits[i].signalSemaphoreCount;
        }

        // flat storage reserved up front so that the pointers stay valid
        std::vector<VkSemaphoreSubmitInfoKHR> wait_infos;
        std::vector<VkCommandBufferSubmitInfoKHR> cmd_infos;
        std::vector<VkSemaphoreSubmitInfoKHR> signal_infos;
        wait_infos.reserve(wait_semaphore_total);
        cmd_infos.reserve(command_buffer_total);
        signal_infos.reserve(signal_semaphore_total);

        std::vector<VkSubmitInfo2KHR> submit_infos2(submit_count);

        for (uint32_t i = 0; i < submit_count; i++)
        {
            const VkSubmitInfo& submit = submits[i];

            const uint32_t wait_offset = (uint32_t)wait_infos.size();
            for (uint32_t j = 0; j < submit.waitSemaphoreCount; j++)
            {
                VkPipelineStageFlags2 stage_mask = translate_stage_mask(submit.pWaitDstStageMask ? submit.pWaitDstStageMask[j] : 0, false);
                if (stage_mask == VK_PIPELINE_STAGE_2_NONE)
                    stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

                VkSemaphoreSubmitInfoKHR wait_info;
                wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO_KHR;
                wait_info.pNext = 0;
                wait_info.semaphore = submit.pWaitSemaphores[j];
                wait_info.value = 0;
                wait_info.stageMask = stage_mask;
                wait_info.deviceIndex = 0;
                wait_infos.push_back(wait_info);
            }

            const uint32_t command_buffer_offset = (uint32_t)cmd_infos.size();
            for (uint32_t j = 0; j < submit.commandBufferCount; j++)
            {
                VkCommandBufferSubmitInfoKHR command_buffer_info;
                command_buffer_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO_KHR;
                command_buffer_info.pNext = 0;
                command_buffer_info.commandBuffer = submit.pCommandBuffers[j];
                command_buffer_info.deviceMask = 0;
                cmd_infos.push_back(command_buffer_info);
            }

            const uint32_t signal_offset = (uint32_t)signal_infos.size();
            for (uint32_t j = 0; j < submit.signalSemaphoreCount; j++)
            {
                VkSemaphoreSubmitInfoKHR signal_info;
                signal_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO_KHR;
                signal_info.pNext = 0;
                signal_info.semaphore = submit.pSignalSemaphores[j];
                signal_info.value = 0;
                signal_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                signal_info.deviceIndex = 0;
                signal_infos.push_back(signal_info);
            }

            submit_infos2[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2_KHR;
            submit_infos2[i].pNext = 0;
            submit_infos2[i].flags = 0;
            submit_infos2[i].waitSemaphoreInfoCount = submit.waitSemaphoreCount;
            submit_infos2[i].pWaitSemaphoreInfos = submit.waitSemaphoreCount ? &wait_infos[wait_offset] : 0;
            submit_infos2[i].commandBufferInfoCount = submit.commandBufferCount;
            submit_infos2[i].pCommandBufferInfos = submit.commandBufferCount ? &cmd_infos[command_buffer_offset] : 0;
            submit_infos2[i].signalSemaphoreInfoCount = submit.signalSemaphoreCount;
            submit_infos2[i].pSignalSemaphoreInfos = submit.signalSemaphoreCount ? &signal_infos[signal_offset] : 0;
        }

        return vkdev->vkQueueSubmit2KHR(queue, submit_count, submit_count ? &submit_infos2[0] : 0, fence);
    }

    return vkQueueSubmit(queue, submit_count, submits, fence);
}

static VkDeviceAddress get_buffer_device_address(const VulkanDevice* vkdev, VkBuffer buffer, size_t offset)
{
    if (!vkdev->vkGetBufferDeviceAddressKHR || !vkdev->info.queryBufferDeviceAddressFeatures().bufferDeviceAddress || !buffer)
        return 0;

    VkBufferDeviceAddressInfoKHR info;
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO_KHR;
    info.pNext = 0;
    info.buffer = buffer;

    const VkDeviceAddress base = vkdev->vkGetBufferDeviceAddressKHR(vkdev->vkdevice(), &info);
    if (base == 0 || (uint64_t)offset > (uint64_t)-1 - (uint64_t)base)
        return 0;

    return base + (VkDeviceAddress)offset;
}

static VkQueueFlags query_queue_family_flags(const VulkanDevice* vkdev, uint32_t queue_family_index)
{
    uint32_t queue_family_property_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vkdev->info.physicalDevice(), &queue_family_property_count, 0);
    if (queue_family_property_count == 0 || queue_family_index >= queue_family_property_count)
        return 0;

    std::vector<VkQueueFamilyProperties> queue_family_properties(queue_family_property_count);
    vkGetPhysicalDeviceQueueFamilyProperties(vkdev->info.physicalDevice(), &queue_family_property_count, &queue_family_properties[0]);

    return queue_family_properties[queue_family_index].queueFlags;
}

static bool ranges_overlap(uint64_t a, uint64_t size_a, uint64_t b, uint64_t size_b)
{
    return a < b + size_b && b < a + size_a;
}

// host visible staging storage for indirect copy command arrays
class IndirectCopyBufferPool
{
public:
    struct Chunk
    {
        VkBuffer buffer;
        VkDeviceMemory memory;
        void* mapped_ptr;
        VkDeviceAddress device_address;
        size_t capacity;
        bool coherent;
    };

    IndirectCopyBufferPool()
    {
        cursor = 0;
        clear_chunk(active);
    }

    void clear_chunk(Chunk& chunk)
    {
        chunk.buffer = 0;
        chunk.memory = 0;
        chunk.mapped_ptr = 0;
        chunk.device_address = 0;
        chunk.capacity = 0;
        chunk.coherent = true;
    }

    void destroy_chunk(const VulkanDevice* vkdev, Chunk& chunk)
    {
        if (chunk.buffer == 0 && chunk.memory == 0)
        {
            clear_chunk(chunk);
            return;
        }

        if (chunk.mapped_ptr)
        {
            vkUnmapMemory(vkdev->vkdevice(), chunk.memory);
        }
        if (chunk.buffer)
        {
            vkDestroyBuffer(vkdev->vkdevice(), chunk.buffer, 0);
        }
        if (chunk.memory)
        {
            vkFreeMemory(vkdev->vkdevice(), chunk.memory, 0);
        }

        clear_chunk(chunk);
    }

    bool allocate_bytes(const VulkanDevice* vkdev, size_t bytes, size_t alignment, VkBuffer& out_buffer, size_t& out_offset, VkDeviceAddress& out_address, void*& out_ptr, bool& out_coherent, VkDeviceMemory& out_memory)
    {
        if (bytes == 0)
            return false;

        if (alignment < 4)
            alignment = 4;

        const size_t aligned_cursor = alignSize(cursor, (int)alignment);

        if (active.buffer == 0 || aligned_cursor + bytes > active.capacity)
        {
            // the previous chunk may still be read by a submitted command
            if (active.buffer != 0)
            {
                retired.push_back(active);
                clear_chunk(active);
            }

            Chunk chunk;
            clear_chunk(chunk);
            chunk.capacity = std::max((size_t)4096, alignSize(bytes, 4096));

            VkBufferCreateInfo bufferCreateInfo;
            bufferCreateInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferCreateInfo.pNext = 0;
            bufferCreateInfo.flags = 0;
            bufferCreateInfo.size = chunk.capacity;
            bufferCreateInfo.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            bufferCreateInfo.queueFamilyIndexCount = 0;
            bufferCreateInfo.pQueueFamilyIndices = 0;

            VkResult ret = vkCreateBuffer(vkdev->vkdevice(), &bufferCreateInfo, 0, &chunk.buffer);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateBuffer failed %d", ret);
                return false;
            }

            VkMemoryRequirements memoryRequirements;
            vkGetBufferMemoryRequirements(vkdev->vkdevice(), chunk.buffer, &memoryRequirements);

            uint32_t memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (memory_type_index == (uint32_t)-1)
                memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0, 0);
            if (memory_type_index == (uint32_t)-1)
            {
                NCNN_LOGE("no host visible memory type for the indirect copy buffer");
                destroy_chunk(vkdev, chunk);
                return false;
            }

            VkMemoryAllocateFlagsInfoKHR memoryAllocateFlagsInfo;
            memoryAllocateFlagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO_KHR;
            memoryAllocateFlagsInfo.pNext = 0;
            memoryAllocateFlagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT_KHR;
            memoryAllocateFlagsInfo.deviceMask = 0;

            VkMemoryAllocateInfo memoryAllocateInfo;
            memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            memoryAllocateInfo.pNext = &memoryAllocateFlagsInfo;
            memoryAllocateInfo.allocationSize = memoryRequirements.size;
            memoryAllocateInfo.memoryTypeIndex = memory_type_index;

            ret = vkAllocateMemory(vkdev->vkdevice(), &memoryAllocateInfo, 0, &chunk.memory);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkAllocateMemory failed %d", ret);
                destroy_chunk(vkdev, chunk);
                return false;
            }

            ret = vkBindBufferMemory(vkdev->vkdevice(), chunk.buffer, chunk.memory, 0);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkBindBufferMemory failed %d", ret);
                destroy_chunk(vkdev, chunk);
                return false;
            }

            ret = vkMapMemory(vkdev->vkdevice(), chunk.memory, 0, VK_WHOLE_SIZE, 0, &chunk.mapped_ptr);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkMapMemory failed %d", ret);
                chunk.mapped_ptr = 0;
                destroy_chunk(vkdev, chunk);
                return false;
            }

            chunk.coherent = vkdev->is_coherent(memory_type_index);
            chunk.device_address = get_buffer_device_address(vkdev, chunk.buffer, 0);
            if (chunk.device_address == 0 || chunk.device_address % 4 != 0)
            {
                destroy_chunk(vkdev, chunk);
                return false;
            }

            active = chunk;
            cursor = 0;
        }

        const size_t offset = alignSize(cursor, (int)alignment);
        if (offset + bytes > active.capacity)
            return false;

        cursor = offset + bytes;

        out_buffer = active.buffer;
        out_offset = offset;
        out_address = active.device_address + (VkDeviceAddress)offset;
        out_ptr = (unsigned char*)active.mapped_ptr + offset;
        out_coherent = active.coherent;
        out_memory = active.memory;

        return true;
    }

    void flush_range(const VulkanDevice* vkdev, VkDeviceMemory memory, size_t offset, size_t size, size_t capacity, bool coherent) const
    {
        if (coherent || memory == 0 || size == 0)
            return;

        const size_t atom = vkdev->info.non_coherent_atom_size();
        if (atom == 0)
            return;

        VkMappedMemoryRange mappedMemoryRange;
        mappedMemoryRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mappedMemoryRange.pNext = 0;
        mappedMemoryRange.memory = memory;
        mappedMemoryRange.offset = offset / atom * atom;
        if (alignSize(offset + size, (int)atom) >= capacity)
            mappedMemoryRange.size = VK_WHOLE_SIZE;
        else
            mappedMemoryRange.size = alignSize(offset + size, (int)atom) - mappedMemoryRange.offset;

        VkResult ret = vkFlushMappedMemoryRanges(vkdev->vkdevice(), 1, &mappedMemoryRange);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkFlushMappedMemoryRanges failed %d", ret);
        }
    }

    void reset(const VulkanDevice* vkdev)
    {
        cursor = 0;

        for (size_t i = 0; i < retired.size(); i++)
        {
            destroy_chunk(vkdev, retired[i]);
        }
        retired.clear();
    }

    void destroy(const VulkanDevice* vkdev)
    {
        reset(vkdev);
        destroy_chunk(vkdev, active);
    }

    Chunk active;
    std::vector<Chunk> retired;
    size_t cursor;
};

// synchronize the host written command array with the indirect copy stage reading it
static void cmd_indirect_copy_descriptor_barrier(const VulkanDevice* vkdev, VkCommandBuffer command_buffer, VkBuffer buffer, size_t offset, size_t size, bool is_khr)
{
    if (vkdev->vkCmdPipelineBarrier2KHR && vkdev->info.querySynchronization2Features().synchronization2)
    {
        VkBufferMemoryBarrier2KHR bufferMemoryBarrier2;
        bufferMemoryBarrier2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR;
        bufferMemoryBarrier2.pNext = 0;
        bufferMemoryBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        bufferMemoryBarrier2.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
        // validation forbids indirect command read on all-transfer, all-commands covers the nv path
        bufferMemoryBarrier2.dstStageMask = is_khr ? VK_PIPELINE_STAGE_2_COPY_INDIRECT_BIT_KHR : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        bufferMemoryBarrier2.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
        bufferMemoryBarrier2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bufferMemoryBarrier2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bufferMemoryBarrier2.buffer = buffer;
        bufferMemoryBarrier2.offset = offset;
        bufferMemoryBarrier2.size = size;

        VkDependencyInfoKHR dependencyInfo;
        dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR;
        dependencyInfo.pNext = 0;
        dependencyInfo.dependencyFlags = 0;
        dependencyInfo.memoryBarrierCount = 0;
        dependencyInfo.pMemoryBarriers = 0;
        dependencyInfo.bufferMemoryBarrierCount = 1;
        dependencyInfo.pBufferMemoryBarriers = &bufferMemoryBarrier2;
        dependencyInfo.imageMemoryBarrierCount = 0;
        dependencyInfo.pImageMemoryBarriers = 0;

        vkdev->vkCmdPipelineBarrier2KHR(command_buffer, &dependencyInfo);
        return;
    }

    VkBufferMemoryBarrier barrier;
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.pNext = 0;
    barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer;
    barrier.offset = offset;
    barrier.size = size;

    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 1, &barrier, 0, 0);
}

struct IndirectBufferCopyItem
{
    VkBuffer src;
    size_t src_offset;
    VkBuffer dst;
    size_t dst_offset;
    size_t size;
};

// batching small copies through the indirect path only pays off above a few copies
#define NCNN_INDIRECT_COPY_BATCH_THRESHOLD 4

static bool try_record_indirect_buffer_copies(const VulkanDevice* vkdev, VkCommandBuffer command_buffer, VkQueueFlags queue_flags, IndirectCopyBufferPool& pool, const std::vector<IndirectBufferCopyItem>& items)
{
    if (items.size() < NCNN_INDIRECT_COPY_BATCH_THRESHOLD)
        return false;

    const bool use_khr = vkdev->vkCmdCopyMemoryIndirectKHR != 0 && vkdev->info.support_VK_KHR_copy_memory_indirect() && vkdev->info.queryCopyMemoryIndirectFeatures().indirectMemoryCopy;
    const bool use_nv = !use_khr && vkdev->vkCmdCopyMemoryIndirectNV != 0 && vkdev->info.support_VK_NV_copy_memory_indirect() && vkdev->info.queryCopyMemoryIndirectFeaturesNV().indirectCopy;
    if (!use_khr && !use_nv)
        return false;

    // VUID-vkCmdCopyMemoryIndirectKHR-commandBuffer-10936
    if ((queue_flags & vkdev->info.queryCopyMemoryIndirectProperties().supportedQueues) == 0)
        return false;

    const size_t command_count = items.size();
    std::vector<VkCopyMemoryIndirectCommandKHR> commands(command_count);

    for (size_t i = 0; i < command_count; i++)
    {
        const IndirectBufferCopyItem& item = items[i];
        if (item.size == 0 || item.size % 4 != 0)
            return false;

        const VkDeviceAddress src_address = get_buffer_device_address(vkdev, item.src, item.src_offset);
        const VkDeviceAddress dst_address = get_buffer_device_address(vkdev, item.dst, item.dst_offset);
        if (src_address == 0 || dst_address == 0)
            return false;
        if (src_address % 4 != 0 || dst_address % 4 != 0)
            return false;
        if ((uint64_t)src_address > (uint64_t)-1 - (uint64_t)item.size)
            return false;
        if ((uint64_t)dst_address > (uint64_t)-1 - (uint64_t)item.size)
            return false;

        commands[i].srcAddress = src_address;
        commands[i].dstAddress = dst_address;
        commands[i].size = (VkDeviceSize)item.size;
    }

    // VUID-VkCopyMemoryIndirectInfoKHR-copyAddressRange-10945
    for (size_t i = 0; i < command_count; i++)
    {
        for (size_t j = 0; j < command_count; j++)
        {
            if (ranges_overlap(commands[i].srcAddress, commands[i].size, commands[j].dstAddress, commands[j].size))
                return false;
            if (i < j && ranges_overlap(commands[i].dstAddress, commands[i].size, commands[j].dstAddress, commands[j].size))
                return false;
        }
    }

    const size_t commands_size = command_count * sizeof(VkCopyMemoryIndirectCommandKHR);

    VkBuffer descriptor_buffer;
    size_t descriptor_offset;
    VkDeviceAddress descriptor_address;
    void* descriptor_ptr;
    bool descriptor_coherent;
    VkDeviceMemory descriptor_memory;
    if (!pool.allocate_bytes(vkdev, commands_size, 16, descriptor_buffer, descriptor_offset, descriptor_address, descriptor_ptr, descriptor_coherent, descriptor_memory))
        return false;

    if ((uint64_t)descriptor_address % 4 != 0)
        return false;

    memcpy(descriptor_ptr, &commands[0], commands_size);
    pool.flush_range(vkdev, descriptor_memory, descriptor_offset, commands_size, pool.active.capacity, descriptor_coherent);

    cmd_indirect_copy_descriptor_barrier(vkdev, command_buffer, descriptor_buffer, descriptor_offset, commands_size, use_khr);

    if (use_khr)
    {
        VkCopyMemoryIndirectInfoKHR info;
        info.sType = VK_STRUCTURE_TYPE_COPY_MEMORY_INDIRECT_INFO_KHR;
        info.pNext = 0;
        info.srcCopyFlags = 0;
        info.dstCopyFlags = 0;
        info.copyCount = (uint32_t)command_count;
        info.copyAddressRange.address = descriptor_address;
        info.copyAddressRange.size = (VkDeviceSize)commands_size;
        info.copyAddressRange.stride = (VkDeviceSize)sizeof(VkCopyMemoryIndirectCommandKHR);

        vkdev->vkCmdCopyMemoryIndirectKHR(command_buffer, &info);
    }
    else
    {
        vkdev->vkCmdCopyMemoryIndirectNV(command_buffer, descriptor_address, (uint32_t)command_count, (uint32_t)sizeof(VkCopyMemoryIndirectCommandNV));
    }

    return true;
}

static bool try_record_indirect_buffer_to_image_copy(const VulkanDevice* vkdev, VkCommandBuffer command_buffer, VkQueueFlags queue_flags, IndirectCopyBufferPool& pool, VkBuffer src_buffer, VkImage dst_image, VkFormat dst_format, size_t dst_elemsize, uint32_t dst_depth, VkImageLayout dst_layout, uint32_t region_count, const VkBufferImageCopy* regions)
{
    if (region_count < NCNN_INDIRECT_COPY_BATCH_THRESHOLD)
        return false;

    if (vkdev->vkCmdCopyMemoryToImageIndirectKHR == 0 || !vkdev->info.support_VK_KHR_copy_memory_indirect() || !vkdev->info.queryCopyMemoryIndirectFeatures().indirectMemoryToImageCopy)
        return false;

    if ((queue_flags & vkdev->info.queryCopyMemoryIndirectProperties().supportedQueues) == 0)
        return false;

    if (vkGetPhysicalDeviceFormatProperties2KHR == 0)
        return false;

    // VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR lives in the 64bit feature set
    VkFormatProperties3KHR formatProperties3;
    memset(&formatProperties3, 0, sizeof(formatProperties3));
    formatProperties3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3_KHR;
    formatProperties3.pNext = 0;

    VkFormatProperties2KHR formatProperties2;
    memset(&formatProperties2, 0, sizeof(formatProperties2));
    formatProperties2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2_KHR;
    formatProperties2.pNext = &formatProperties3;

    vkGetPhysicalDeviceFormatProperties2KHR(vkdev->info.physicalDevice(), dst_format, &formatProperties2);

    const VkFormatFeatureFlags2 required_format_features = VK_FORMAT_FEATURE_2_COPY_IMAGE_INDIRECT_DST_BIT_KHR | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT_KHR;
    if ((formatProperties3.optimalTilingFeatures & required_format_features) != required_format_features)
        return false;

    const VkDeviceAddress src_base = get_buffer_device_address(vkdev, src_buffer, 0);
    if (src_base == 0)
        return false;

    const size_t src_align = dst_elemsize > 4 ? dst_elemsize : (size_t)4;

    std::vector<VkCopyMemoryToImageIndirectCommandKHR> commands(region_count);
    std::vector<VkImageSubresourceLayers> subresources(region_count);

    for (uint32_t i = 0; i < region_count; i++)
    {
        const VkBufferImageCopy& region = regions[i];
        if ((uint64_t)region.bufferOffset > (uint64_t)-1 - (uint64_t)src_base)
            return false;

        const VkDeviceAddress src_address = src_base + region.bufferOffset;
        if (src_address % src_align != 0)
            return false;

        if (region.imageOffset.z < 0 || region.imageExtent.depth == 0 || (uint32_t)region.imageOffset.z + region.imageExtent.depth > dst_depth)
            return false;

        // VkImageMat allocates VK_IMAGE_TYPE_3D images, where vkCmdCopyMemoryToImageIndirectKHR
        // requires the starting slice and slice count in imageSubresource.baseArrayLayer/layerCount
        VkImageSubresourceLayers subresource = region.imageSubresource;
        subresource.baseArrayLayer = (uint32_t)region.imageOffset.z;
        subresource.layerCount = region.imageExtent.depth;

        commands[i].srcAddress = src_address;
        commands[i].bufferRowLength = region.bufferRowLength;
        commands[i].bufferImageHeight = region.bufferImageHeight;
        commands[i].imageSubresource = subresource;
        commands[i].imageOffset = region.imageOffset;
        commands[i].imageExtent = region.imageExtent;

        subresources[i] = subresource;
    }

    const size_t commands_size = (size_t)region_count * sizeof(VkCopyMemoryToImageIndirectCommandKHR);

    VkBuffer descriptor_buffer;
    size_t descriptor_offset;
    VkDeviceAddress descriptor_address;
    void* descriptor_ptr;
    bool descriptor_coherent;
    VkDeviceMemory descriptor_memory;
    if (!pool.allocate_bytes(vkdev, commands_size, 16, descriptor_buffer, descriptor_offset, descriptor_address, descriptor_ptr, descriptor_coherent, descriptor_memory))
        return false;

    if ((uint64_t)descriptor_address % 4 != 0)
        return false;

    memcpy(descriptor_ptr, &commands[0], commands_size);
    pool.flush_range(vkdev, descriptor_memory, descriptor_offset, commands_size, pool.active.capacity, descriptor_coherent);

    cmd_indirect_copy_descriptor_barrier(vkdev, command_buffer, descriptor_buffer, descriptor_offset, commands_size, true);

    VkCopyMemoryToImageIndirectInfoKHR info;
    info.sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INDIRECT_INFO_KHR;
    info.pNext = 0;
    info.srcCopyFlags = 0;
    info.copyCount = region_count;
    info.copyAddressRange.address = descriptor_address;
    info.copyAddressRange.size = (VkDeviceSize)commands_size;
    info.copyAddressRange.stride = (VkDeviceSize)sizeof(VkCopyMemoryToImageIndirectCommandKHR);
    info.dstImage = dst_image;
    info.dstImageLayout = dst_layout;
    info.pImageSubresources = &subresources[0];

    vkdev->vkCmdCopyMemoryToImageIndirectKHR(command_buffer, &info);

    // ensure all indirect 3D image slice writes complete before subsequent copy or shader reads
    {
        VkMemoryBarrier memoryBarrier;
        memoryBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memoryBarrier.pNext = 0;
        memoryBarrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        memoryBarrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        cmd_pipeline_barrier(vkdev, command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 1, &memoryBarrier, 0, 0, 0, 0);
    }

    return true;
}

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
        const size_t alignment = std::max(vkdev->info.memory_map_alignment(), vkdev->info.non_coherent_atom_size());
        return VkBlobAllocator::fastMalloc(alignSize(size, alignment));
    }
};

class VkComputePrivate
{
public:
    VkComputePrivate(const VulkanDevice* _vkdev);
    ~VkComputePrivate();

    int init();

    int begin_compute_command_buffer();
    int end_compute_command_buffer();
    int reset_compute_command_buffer();
    int wait_compute_command_buffer();

    int begin_upload_command_buffer();
    int end_upload_command_buffer();
    int reset_upload_command_buffer();
    int wait_upload_command_buffer();

    int resolve_weights(const std::vector<VkMat>& weights, std::vector<VkMat>& resolved);

    void flush_records();
    void clear_records(bool all);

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

    VkAllocator* local_weight_vkallocator;
    VkAllocator* local_staging_vkallocator;
    std::vector<VkMat> weight_staging_buffers;
    std::vector<VkMat> weight_buffers;

    std::vector<VkMat> upload_staging_buffers;
    std::vector<VkMat> download_post_buffers;
    std::vector<Mat> download_post_mats_fp16;
    std::vector<Mat> download_post_mats;

    std::vector<VkImageMemory*> image_blocks_to_destroy;

    // indirect copy command array storage, one pool per command buffer
    IndirectCopyBufferPool compute_indirect_copy_pool;
    IndirectCopyBufferPool upload_indirect_copy_pool;
    VkQueueFlags compute_queue_flags;
    VkQueueFlags transfer_queue_flags;

    // the good-old path for device without VK_KHR_push_descriptor
    std::vector<VkDescriptorPool> descriptor_pools;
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
                VkFormat format;
                size_t elemsize;
                uint32_t depth;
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

    uint64_t pending_dispatch_total;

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

    local_weight_vkallocator = 0;
    local_staging_vkallocator = 0;

    pending_dispatch_total = 0;

    compute_queue_flags = 0;
    transfer_queue_flags = 0;

#if NCNN_BENCHMARK
    query_count = 0;
    query_pool = 0;
#endif // NCNN_BENCHMARK

    init();
}

VkComputePrivate::~VkComputePrivate()
{
    if (executing)
        wait_compute_command_buffer();
    if (upload_upload_pending)
        wait_upload_command_buffer();
    compute_indirect_copy_pool.destroy(vkdev);
    upload_indirect_copy_pool.destroy(vkdev);
    vkDestroySemaphore(vkdev->vkdevice(), compute_compute_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), upload_upload_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), compute_upload_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), upload_compute_semaphore, 0);
    vkFreeCommandBuffers(vkdev->vkdevice(), upload_command_pool, 1, &upload_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), upload_command_pool, 0);
    clear_records(true);
    weight_buffers.clear();
    weight_staging_buffers.clear();
    delete local_weight_vkallocator;
    delete local_staging_vkallocator;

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

    if (!vkdev->info.support_VK_KHR_push_descriptor())
    {
        for (size_t i = 0; i < descriptorsets.size(); i++)
        {
            vkFreeDescriptorSets(vkdev->vkdevice(), descriptor_pools[i], 1, &descriptorsets[i]);
            vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pools[i], 0);
        }
    }

#if NCNN_BENCHMARK
    if (query_pool)
    {
        // all submitted commands that refer to queryPool must have completed execution
        vkResetCommandBuffer(compute_command_buffer, 0);

        vkDestroyQueryPool(vkdev->vkdevice(), query_pool, 0);
    }
#endif // NCNN_BENCHMARK

    vkDestroyFence(vkdev->vkdevice(), compute_command_fence, 0);
    vkDestroyFence(vkdev->vkdevice(), upload_command_fence, 0);

    vkFreeCommandBuffers(vkdev->vkdevice(), compute_command_pool, 1, &compute_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), compute_command_pool, 0);
}

int VkComputePrivate::init()
{
    local_weight_vkallocator = new VkComputeWeightAllocator(vkdev);
    local_staging_vkallocator = new VkWeightStagingAllocator(vkdev);

    compute_queue_flags = query_queue_family_flags(vkdev, vkdev->info.compute_queue_family_index());
    transfer_queue_flags = query_queue_family_flags(vkdev, vkdev->info.transfer_queue_family_index());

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
        begin_compute_command_buffer();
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

    // compute_compute_semaphore
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &compute_compute_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    // upload_upload_semaphore
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &upload_upload_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    // compute_upload_semaphore
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &compute_upload_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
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

    return 0;
}

int VkComputePrivate::begin_compute_command_buffer()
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

    return 0;
}

int VkComputePrivate::end_compute_command_buffer()
{
#if NCNN_COVERAGE
    vkdev->record_shader_coverage_barrier(compute_command_buffer);
#endif
    VkResult ret = vkEndCommandBuffer(compute_command_buffer);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::reset_compute_command_buffer()
{
    VkResult ret = vkResetCommandBuffer(compute_command_buffer, 0);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::wait_compute_command_buffer()
{
    VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &compute_command_fence, VK_TRUE, (uint64_t)-1);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkWaitForFences failed %d", ret);
        return -1;
    }
    return 0;
}

int VkComputePrivate::begin_upload_command_buffer()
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

    return 0;
}

int VkComputePrivate::end_upload_command_buffer()
{
    VkResult ret = vkEndCommandBuffer(upload_command_buffer);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::reset_upload_command_buffer()
{
    VkResult ret = vkResetCommandBuffer(upload_command_buffer, 0);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::wait_upload_command_buffer()
{
    VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &upload_command_fence, VK_TRUE, (uint64_t)-1);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkWaitForFences failed %d", ret);
        return -1;
    }
    return 0;
}

int VkComputePrivate::resolve_weights(const std::vector<VkMat>& weights, std::vector<VkMat>& resolved)
{
    // ordinary buffers pass through
    resolved = weights;

    // the preceding upload completes before its command buffer and staging are reused
    if (upload_upload_pending)
    {
        int ret = wait_upload_command_buffer();
        if (ret != 0)
            return -1;
        upload_indirect_copy_pool.reset(vkdev);
    }
    {
        int ret = reset_upload_command_buffer();
        if (ret != 0)
            return -1;
    }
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
        // flush deferred records
        {
            if (!vkdev->info.support_VK_KHR_push_descriptor())
            {
                flush_records();
            }
            clear_records(false);
        }

        // end command buffer
        {
            end_compute_command_buffer();
        }

        // reset fence
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                // discard the unsubmitted commands and continue recording
                begin_compute_command_buffer();
                return -1;
            }
        }

        // acquire queue and reclaim on return
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of weight compute queue");
            begin_compute_command_buffer();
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
            const VkPipelineStageFlags wait_stages[3] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
            const VkSemaphore signals[2] = {compute_compute_semaphore, compute_upload_semaphore};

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

            VkResult ret = queue_submit(vkdev, compute_queue, 1, &submitInfo, compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                begin_compute_command_buffer();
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
    const bool mappable = local_weight_vkallocator->mappable;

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
        begin_upload_command_buffer();
    }

    // the whole weight group is emitted as batched barriers and copies
    std::vector<VkBufferMemoryBarrier> upload_pre_barriers;
    std::vector<VkBufferMemoryBarrier> upload_release_barriers;
    std::vector<IndirectBufferCopyItem> upload_copy_items;
    VkPipelineStageFlags upload_pre_src_stage = 0;
    // host imported weight buffers are created without the device address usage bit
    bool upload_copy_indirect_eligible = true;

    std::vector<VkMat> weight_group;
    for (size_t i = 0; i < weights.size(); i++)
    {
        const VkMat& src = weights[i];
        if (!is_deferred_buffer(src.data))
            continue;

        const VkMat& dst = resolved[i];
        const VkMat& dst_staging = staging_buffers[i];

        const size_t size = dst.buffer_capacity();

        // memcpy src to device or staging, overlapping the preceding compute
        if (dst_staging.data != src.data)
        {
            unsigned char* ptr = (unsigned char*)dst_staging.mapped_ptr();
            memcpy(ptr, src.mapped_ptr(), size);
            memset(ptr + size, 0, alignSize(size, 4) - size);
            dst_staging.allocator->flush(dst_staging.data);

            // stash staging
            if (dst_staging.data != dst.data)
            {
                weight_staging_buffers.push_back(dst_staging);
            }
        }

        if (!mappable)
        {
            // barrier upload host-write to transfer-read
            {
                VkBufferMemoryBarrier barrier;
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.pNext = 0;
                barrier.srcAccessMask = dst_staging.data->mapped_ptr ? VK_ACCESS_HOST_WRITE_BIT : VK_ACCESS_MEMORY_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = dst_staging.buffer();
                barrier.offset = dst_staging.buffer_offset();
                barrier.size = size;

                upload_pre_src_stage |= dst_staging.data->mapped_ptr ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                upload_pre_barriers.push_back(barrier);
            }

            // overwrite the tensor range after its older compute has finished;
            // the upload queue acquires reused storage without preserving old contents
            {
                IndirectBufferCopyItem item;
                item.src = dst_staging.buffer();
                item.src_offset = dst_staging.buffer_offset();
                item.dst = dst.buffer();
                item.dst_offset = dst.buffer_offset();
                item.size = size;
                upload_copy_items.push_back(item);

                if (dst_staging.data == src.data)
                    upload_copy_indirect_eligible = false;
            }

            // release uploaded weights from transfer to compute
            if (!vkdev->info.unified_compute_transfer_queue())
            {
                VkBufferMemoryBarrier barrier;
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.pNext = 0;
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = 0;
                barrier.srcQueueFamilyIndex = src_queue_family_index;
                barrier.dstQueueFamilyIndex = dst_queue_family_index;
                barrier.buffer = dst.buffer();
                barrier.offset = dst.buffer_offset();
                barrier.size = size;

                upload_release_barriers.push_back(barrier);
            }
        }

        // mark resolved weight shader-readonly @ compute
        dst.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        weight_group.push_back(dst);
    }

    // record the whole batch with one dependency chain before the copies
    if (!mappable && !upload_copy_items.empty())
    {
        if (!upload_pre_barriers.empty())
        {
            cmd_pipeline_barrier(vkdev, upload_command_buffer, upload_pre_src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, (uint32_t)upload_pre_barriers.size(), &upload_pre_barriers[0], 0, 0);
        }

        if (!upload_copy_indirect_eligible || !try_record_indirect_buffer_copies(vkdev, upload_command_buffer, transfer_queue_flags, upload_indirect_copy_pool, upload_copy_items))
        {
            for (size_t i = 0; i < upload_copy_items.size(); i++)
            {
                VkBufferCopy region;
                region.srcOffset = upload_copy_items[i].src_offset;
                region.dstOffset = upload_copy_items[i].dst_offset;
                region.size = upload_copy_items[i].size;

                vkCmdCopyBuffer(upload_command_buffer, upload_copy_items[i].src, upload_copy_items[i].dst, 1, &region);
            }
        }

        if (!upload_release_barriers.empty())
        {
            cmd_pipeline_barrier(vkdev, upload_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, (uint32_t)upload_release_barriers.size(), &upload_release_barriers[0], 0, 0);
        }
    }

    // submit recorded uploads
    int upload_ret = 0;
    if (!mappable)
    {
        end_upload_command_buffer();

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
            const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            const VkSemaphore signals[2] = {upload_upload_semaphore, upload_compute_semaphore};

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

            VkResult ret = queue_submit(vkdev, upload_queue, 2, submits, upload_command_fence);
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
        int ret = wait_compute_command_buffer();
        if (ret != 0)
        {
            // retain both groups while submitted work may still be using them
            weight_buffers.insert(weight_buffers.end(), weight_group.begin(), weight_group.end());
            return -1;
        }
        executing = false;
        compute_indirect_copy_pool.reset(vkdev);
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
        reset_compute_command_buffer();
        begin_compute_command_buffer();
    }

    if (upload_ret != 0)
        return -1;

    // acquire the uploaded group @ compute
    // same-family GPU uploads are synchronized by the upload semaphore
    // mapped writes and queue-family transfers still need a buffer barrier
    if (mappable || !vkdev->info.unified_compute_transfer_queue())
    {
        const int weight_count = (int)weight_group.size();

        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[weight_count];
        for (int i = 0; i < weight_count; i++)
        {
            const VkMat& weight = weight_group[i];

            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].pNext = 0;
            barriers[i].srcAccessMask = upload_access;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            barriers[i].srcQueueFamilyIndex = src_queue_family_index;
            barriers[i].dstQueueFamilyIndex = dst_queue_family_index;
            barriers[i].buffer = weight.buffer();
            barriers[i].offset = weight.buffer_offset();
            barriers[i].size = weight.buffer_capacity();
        }

        VkPipelineStageFlags src_stage = upload_stage;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

        record r;
        r.type = record::TYPE_buffer_barrers;
        r.buffer_barrers.src_stage = src_stage;
        r.buffer_barrers.dst_stage = dst_stage;
        r.buffer_barrers.barrier_count = weight_count;
        r.buffer_barrers.barriers = barriers;
        delayed_records.push_back(r);
    }

    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        flush_records();
        clear_records(false);
    }

    return 0;
}

void VkComputePrivate::flush_records()
{
    for (size_t i = 0; i < delayed_records.size(); i++)
    {
        const record& r = delayed_records[i];

        switch (r.type)
        {
        case VkComputePrivate::record::TYPE_copy_buffer:
        {
            // coalesce consecutive buffer copies into one indirect batch
            size_t run_end = i + 1;
            size_t item_count = r.copy_buffer.region_count;
            while (run_end < delayed_records.size() && delayed_records[run_end].type == VkComputePrivate::record::TYPE_copy_buffer)
            {
                item_count += delayed_records[run_end].copy_buffer.region_count;
                run_end++;
            }

            if (item_count >= NCNN_INDIRECT_COPY_BATCH_THRESHOLD)
            {
                std::vector<IndirectBufferCopyItem> items;
                items.reserve(item_count);

                for (size_t j = i; j < run_end; j++)
                {
                    const record& run_record = delayed_records[j];
                    for (uint32_t k = 0; k < run_record.copy_buffer.region_count; k++)
                    {
                        IndirectBufferCopyItem item;
                        item.src = run_record.copy_buffer.src;
                        item.src_offset = run_record.copy_buffer.regions[k].srcOffset;
                        item.dst = run_record.copy_buffer.dst;
                        item.dst_offset = run_record.copy_buffer.regions[k].dstOffset;
                        item.size = run_record.copy_buffer.regions[k].size;
                        items.push_back(item);
                    }
                }

                if (try_record_indirect_buffer_copies(vkdev, compute_command_buffer, compute_queue_flags, compute_indirect_copy_pool, items))
                {
                    i = run_end - 1;
                    break;
                }
            }

            vkCmdCopyBuffer(compute_command_buffer, r.copy_buffer.src, r.copy_buffer.dst, r.copy_buffer.region_count, r.copy_buffer.regions);
            break;
        }
        case VkComputePrivate::record::TYPE_copy_image:
        {
            vkCmdCopyImage(compute_command_buffer, r.copy_image.src, r.copy_image.src_layout, r.copy_image.dst, r.copy_image.dst_layout, r.copy_image.region_count, r.copy_image.regions);
            break;
        }
        case VkComputePrivate::record::TYPE_copy_buffer_to_image:
        {
            if (!try_record_indirect_buffer_to_image_copy(vkdev, compute_command_buffer, compute_queue_flags, compute_indirect_copy_pool, r.copy_buffer_to_image.src, r.copy_buffer_to_image.dst, r.copy_buffer_to_image.format, r.copy_buffer_to_image.elemsize, r.copy_buffer_to_image.depth, r.copy_buffer_to_image.layout, r.copy_buffer_to_image.region_count, r.copy_buffer_to_image.regions))
            {
                vkCmdCopyBufferToImage(compute_command_buffer, r.copy_buffer_to_image.src, r.copy_buffer_to_image.dst, r.copy_buffer_to_image.layout, r.copy_buffer_to_image.region_count, r.copy_buffer_to_image.regions);
            }
            break;
        }
        case VkComputePrivate::record::TYPE_copy_image_to_buffer:
        {
            vkCmdCopyImageToBuffer(compute_command_buffer, r.copy_image_to_buffer.src, r.copy_image_to_buffer.layout, r.copy_image_to_buffer.dst, r.copy_image_to_buffer.region_count, r.copy_image_to_buffer.regions);
            break;
        }
        case VkComputePrivate::record::TYPE_bind_pipeline:
        {
            vkCmdBindPipeline(compute_command_buffer, r.bind_pipeline.bind_point, r.bind_pipeline.pipeline);
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(compute_command_buffer, r.bind_pipeline.pipeline_layout);
#endif
            break;
        }
        case VkComputePrivate::record::TYPE_bind_descriptorsets:
        {
            vkCmdBindDescriptorSets(compute_command_buffer, r.bind_descriptorsets.bind_point, r.bind_descriptorsets.pipeline_layout, 0, r.bind_descriptorsets.descriptorset_count, &descriptorsets[r.bind_descriptorsets.descriptorset_offset], 0, 0);
            break;
        }
        case VkComputePrivate::record::TYPE_push_constants:
        {
            vkCmdPushConstants(compute_command_buffer, r.push_constants.pipeline_layout, r.push_constants.stage_flags, 0, r.push_constants.size, r.push_constants.values);
            break;
        }
        case VkComputePrivate::record::TYPE_dispatch:
        {
            vkCmdDispatch(compute_command_buffer, r.dispatch.group_count_x, r.dispatch.group_count_y, r.dispatch.group_count_z);
            break;
        }
        case VkComputePrivate::record::TYPE_memory_barrers:
        {
            cmd_pipeline_barrier(vkdev, compute_command_buffer, r.memory_barrers.src_stage, r.memory_barrers.dst_stage, r.memory_barrers.barrier_count, r.memory_barrers.barriers, 0, 0, 0, 0);
            break;
        }
        case VkComputePrivate::record::TYPE_buffer_barrers:
        {
            cmd_pipeline_barrier(vkdev, compute_command_buffer, r.buffer_barrers.src_stage, r.buffer_barrers.dst_stage, 0, 0, r.buffer_barrers.barrier_count, r.buffer_barrers.barriers, 0, 0);
            break;
        }
        case VkComputePrivate::record::TYPE_image_barrers:
        {
            cmd_pipeline_barrier(vkdev, compute_command_buffer, r.image_barrers.src_stage, r.image_barrers.dst_stage, 0, 0, 0, 0, r.image_barrers.barrier_count, r.image_barrers.barriers);
            break;
        }
#if NCNN_BENCHMARK
        case VkComputePrivate::record::TYPE_write_timestamp:
        {
            if (query_pool)
            {
                vkCmdWriteTimestamp(compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, r.write_timestamp.query);
            }
            break;
        }
#endif // NCNN_BENCHMARK
        case VkComputePrivate::record::TYPE_post_download:
        case VkComputePrivate::record::TYPE_post_cast_float16_to_float32:
        case VkComputePrivate::record::TYPE_post_cast_bfloat16_to_float32:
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
            delete[](const unsigned char*) r.push_constants.values;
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
        if (!all && r.type >= record::TYPE_post_download)
            delayed_records[remaining++] = r;
    }
    delayed_records.resize(remaining);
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
    if (dst_staging.data->access_flags & VK_ACCESS_HOST_WRITE_BIT || dst_staging.data->stage_flags != VK_PIPELINE_STAGE_HOST_BIT)
    {
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = dst_staging.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = dst_staging.buffer();
        barriers[0].offset = dst_staging.data->offset;
        barriers[0].size = dst_staging.data->capacity;

        VkPipelineStageFlags src_stage = dst_staging.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_HOST_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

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
    if (src.data->access_flags & VK_ACCESS_HOST_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_HOST_BIT)
    {
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = src.buffer();
        barriers[0].offset = src.data->offset;
        barriers[0].size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_HOST_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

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

    //     NCNN_LOGE("record_clone buffer to buffer");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        // barrier device any @ compute to transfer-read @ compute
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = src.buffer();
        barriers[0].offset = src.data->offset;
        barriers[0].size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device transfer-read @ transfer
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    {
        // barrier device any @ any to transfer-write @ compute
        if (dst.data->access_flags)
        {
            VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
            barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[0].pNext = 0;
            barriers[0].srcAccessMask = dst.data->access_flags;
            barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].buffer = dst.buffer();
            barriers[0].offset = dst.data->offset;
            barriers[0].size = dst.data->capacity;

            VkPipelineStageFlags src_stage = dst.data->stage_flags;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

            if (vkdev->info.support_VK_KHR_push_descriptor())
            {
                cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
                delete[] barriers;
            }
            else
            {
                VkComputePrivate::record r;
                r.type = VkComputePrivate::record::TYPE_buffer_barrers;
                r.buffer_barrers.src_stage = src_stage;
                r.buffer_barrers.dst_stage = dst_stage;
                r.buffer_barrers.barrier_count = 1;
                r.buffer_barrers.barriers = barriers;
                d->delayed_records.push_back(r);
            }
        }

        // mark device transfer-write @ transfer
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record device to staging
    {
        VkBufferCopy* regions = new VkBufferCopy[1];
        regions[0].srcOffset = src.buffer_offset();
        regions[0].dstOffset = dst.buffer_offset();
        regions[0].size = std::min(src.buffer_capacity(), dst.buffer_capacity());

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyBuffer(d->compute_command_buffer, src.buffer(), dst.buffer(), 1, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_buffer;
            r.copy_buffer.src = src.buffer();
            r.copy_buffer.dst = dst.buffer();
            r.copy_buffer.region_count = 1;
            r.copy_buffer.regions = regions;
            d->delayed_records.push_back(r);
        }
    }
}

void VkCompute::record_clone(const VkImageMat& src, VkImageMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone image to image");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    // image layout transform any @ any to transfer-src-optimal @ compute
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->image_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].oldLayout = src.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = src.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-src-optimal @ compute
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // image layout transform undefined @ any to transfer-dst-optimal @ compute
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = dst.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = dst.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-dst-optimal @ compute
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record device to staging
    {
        VkImageCopy* regions = new VkImageCopy[1];
        regions[0].srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[0].srcSubresource.mipLevel = 0;
        regions[0].srcSubresource.baseArrayLayer = 0;
        regions[0].srcSubresource.layerCount = 1;
        regions[0].srcOffset.x = 0;
        regions[0].srcOffset.y = 0;
        regions[0].srcOffset.z = 0;
        regions[0].dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[0].dstSubresource.mipLevel = 0;
        regions[0].dstSubresource.baseArrayLayer = 0;
        regions[0].dstSubresource.layerCount = 1;
        regions[0].dstOffset.x = 0;
        regions[0].dstOffset.y = 0;
        regions[0].dstOffset.z = 0;
        regions[0].extent.width = src.data->width;
        regions[0].extent.height = src.data->height;
        regions[0].extent.depth = src.data->depth;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyImage(d->compute_command_buffer, src.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_image;
            r.copy_image.src = src.image();
            r.copy_image.src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            r.copy_image.dst = dst.image();
            r.copy_image.dst_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            r.copy_image.region_count = 1;
            r.copy_image.regions = regions;
            d->delayed_records.push_back(r);
        }
    }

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

    //     NCNN_LOGE("record_clone buffer to image");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    // barrier device any @ any to transfer-read @ compute
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = src.buffer();
        barriers[0].offset = src.data->offset;
        barriers[0].size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device transfer-read @ compute
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // image layout transform undefined @ any to transfer-dst-optimal @ compute
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = dst.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = dst.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-dst-optimal @ compute
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record device to image
    {
        int region_count;
        VkBufferImageCopy* regions;
        if (dst.elemsize * dst.w * dst.h % 16 == 0)
        {
            region_count = 1;
            regions = new VkBufferImageCopy[1];
            regions[0].bufferOffset = src.buffer_offset();
            regions[0].bufferRowLength = 0;
            regions[0].bufferImageHeight = 0;
            regions[0].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            regions[0].imageSubresource.mipLevel = 0;
            regions[0].imageSubresource.baseArrayLayer = 0;
            regions[0].imageSubresource.layerCount = 1;
            regions[0].imageOffset.x = 0;
            regions[0].imageOffset.y = 0;
            regions[0].imageOffset.z = 0;
            regions[0].imageExtent.width = dst.data->width;
            regions[0].imageExtent.height = dst.data->height;
            regions[0].imageExtent.depth = dst.data->depth;
        }
        else
        {
            region_count = dst.c;
            regions = new VkBufferImageCopy[region_count];
            for (int i = 0; i < region_count; i++)
            {
                regions[i].bufferOffset = src.buffer_offset() + src.cstep * src.elemsize * i;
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
                regions[i].imageExtent.depth = 1;
            }
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            if (!try_record_indirect_buffer_to_image_copy(vkdev, d->compute_command_buffer, d->compute_queue_flags, d->compute_indirect_copy_pool, src.buffer(), dst.image(), dst.data->format, dst.elemsize, (uint32_t)dst.data->depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region_count, regions))
            {
                vkCmdCopyBufferToImage(d->compute_command_buffer, src.buffer(), dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region_count, regions);
            }
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_buffer_to_image;
            r.copy_buffer_to_image.src = src.buffer();
            r.copy_buffer_to_image.dst = dst.image();
            r.copy_buffer_to_image.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            r.copy_buffer_to_image.format = dst.data->format;
            r.copy_buffer_to_image.elemsize = dst.elemsize;
            r.copy_buffer_to_image.depth = (uint32_t)dst.data->depth;
            r.copy_buffer_to_image.region_count = region_count;
            r.copy_buffer_to_image.regions = regions;
            d->delayed_records.push_back(r);
        }
    }

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&dst.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(dst.data);
}

void VkCompute::record_clone(const VkImageMat& src, VkMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone image to buffer");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    // image layout transform any @ any to transfer-src-optimal @ compute
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->image_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].oldLayout = src.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = src.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-src-optimal @ compute
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    {
        // barrier device any @ any to transfer-write @ compute
        if (dst.data->access_flags)
        {
            VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
            barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[0].pNext = 0;
            barriers[0].srcAccessMask = dst.data->access_flags;
            barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].buffer = dst.buffer();
            barriers[0].offset = dst.data->offset;
            barriers[0].size = dst.data->capacity;

            VkPipelineStageFlags src_stage = dst.data->stage_flags;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

            if (vkdev->info.support_VK_KHR_push_descriptor())
            {
                cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
                delete[] barriers;
            }
            else
            {
                VkComputePrivate::record r;
                r.type = VkComputePrivate::record::TYPE_buffer_barrers;
                r.buffer_barrers.src_stage = src_stage;
                r.buffer_barrers.dst_stage = dst_stage;
                r.buffer_barrers.barrier_count = 1;
                r.buffer_barrers.barriers = barriers;
                d->delayed_records.push_back(r);
            }
        }

        // mark device transfer-write @ transfer
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record image to device
    {
        int region_count;
        VkBufferImageCopy* regions;
        if (src.elemsize * src.w * src.h % 16 == 0)
        {
            region_count = 1;
            regions = new VkBufferImageCopy[1];
            regions[0].bufferOffset = dst.buffer_offset();
            regions[0].bufferRowLength = 0;
            regions[0].bufferImageHeight = 0;
            regions[0].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            regions[0].imageSubresource.mipLevel = 0;
            regions[0].imageSubresource.baseArrayLayer = 0;
            regions[0].imageSubresource.layerCount = 1;
            regions[0].imageOffset.x = 0;
            regions[0].imageOffset.y = 0;
            regions[0].imageOffset.z = 0;
            regions[0].imageExtent.width = src.data->width;
            regions[0].imageExtent.height = src.data->height;
            regions[0].imageExtent.depth = src.data->depth;
        }
        else
        {
            region_count = src.c;
            regions = new VkBufferImageCopy[region_count];
            for (int i = 0; i < region_count; i++)
            {
                regions[i].bufferOffset = dst.buffer_offset() + dst.cstep * dst.elemsize * i;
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
                regions[i].imageExtent.depth = 1;
            }
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyImageToBuffer(d->compute_command_buffer, src.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.buffer(), region_count, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_image_to_buffer;
            r.copy_image_to_buffer.src = src.image();
            r.copy_image_to_buffer.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            r.copy_image_to_buffer.dst = dst.buffer();
            r.copy_image_to_buffer.region_count = region_count;
            r.copy_image_to_buffer.regions = regions;
            d->delayed_records.push_back(r);
        }
    }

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

    int buffer_index = 0;
    int image_index = 0;
    for (int i = 0; i < binding_count; i++)
    {
        int binding_type = shader_info.binding_types[i];

        if (binding_type == 1)
        {
            const VkMat& binding = buffer_bindings[buffer_index];
            buffer_index++;
            // empty bindings use device-owned descriptors without mutable command state
            if (binding.empty())
                continue;

            //             NCNN_LOGE("binding #%d buffer = %d %d %d %d @ %lu %d = %p +%ld ~%ld", i, binding.dims, binding.w, binding.h, binding.c, binding.elemsize, binding.elempack, binding.buffer(), binding.buffer_offset(), binding.buffer_capacity());

            barrier_readwrite(binding);
        }
        else if (binding_type == 2)
        {
            const VkImageMat& binding = image_bindings[image_index];
            image_index++;
            if (binding.empty())
                continue;

            //             NCNN_LOGE("binding #%d image = %d %d %d %d @ %lu %d = %p +%ld ~%ld %p", i, binding.dims, binding.w, binding.h, binding.c, binding.elemsize, binding.elempack, binding.image(), binding.data->bind_offset, binding.data->bind_capacity, binding.imageview());

            barrier_readwrite(binding);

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

            //             NCNN_LOGE("binding #%d sampler = %d %d %d %d @ %lu %d = %p +%ld ~%ld %p", i, binding.dims, binding.w, binding.h, binding.c, binding.elemsize, binding.elempack, binding.image(), binding.data->bind_offset, binding.data->bind_capacity, binding.imageview());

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

    // record bind pipeline
    {
        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdBindPipeline(d->compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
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
            d->delayed_records.push_back(r);
        }
    }

    // record update bindings
    if (binding_count > 0)
    {
        std::vector<unsigned char> descriptorInfos;
        {
            descriptorInfos.resize(sizeof(VkDescriptorBufferInfo) * buffer_binding_count + sizeof(VkDescriptorImageInfo) * image_binding_count);

            unsigned char* p_descriptorInfos = descriptorInfos.data();
            int descriptorBufferInfo_index = 0;
            int descriptorImageInfo_index = 0;
            for (int i = 0; i < binding_count; i++)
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
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkdev->vkCmdPushDescriptorSetWithTemplateKHR(d->compute_command_buffer, pipeline->descriptor_update_template(), pipeline->pipeline_layout(), 0, descriptorInfos.data());
        }
        else
        {
            // create new descriptor_pool and descriptorset
            VkDescriptorPool descriptor_pool;
            {
                int image_binding_count = 0;
                int sampler_binding_count = 0;
                for (int i = 0; i < binding_count; i++)
                {
                    int binding_type = shader_info.binding_types[i];

                    if (binding_type == 2)
                        image_binding_count++;
                    else if (binding_type == 3)
                        sampler_binding_count++;
                }

                // VUID-VkDescriptorPoolSize-descriptorCount-00302: each
                // descriptorCount must be > 0. Skip unused descriptor types
                // (common on buffer-only compute shaders; Mesa v3dv asserts).
                // See https://github.com/Tencent/ncnn/issues/6951
                VkDescriptorPoolSize poolSizes[3];
                uint32_t pool_size_count = 0;
                if (buffer_binding_count > 0)
                {
                    poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    poolSizes[pool_size_count].descriptorCount = buffer_binding_count;
                    pool_size_count++;
                }
                if (image_binding_count > 0)
                {
                    poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    poolSizes[pool_size_count].descriptorCount = image_binding_count;
                    pool_size_count++;
                }
                if (sampler_binding_count > 0)
                {
                    poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    poolSizes[pool_size_count].descriptorCount = sampler_binding_count;
                    pool_size_count++;
                }

                VkDescriptorPoolCreateInfo descriptorPoolCreateInfo;
                descriptorPoolCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                descriptorPoolCreateInfo.pNext = 0;
                descriptorPoolCreateInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                descriptorPoolCreateInfo.maxSets = 1;
                descriptorPoolCreateInfo.poolSizeCount = pool_size_count;
                descriptorPoolCreateInfo.pPoolSizes = poolSizes;

                VkResult ret = vkCreateDescriptorPool(vkdev->vkdevice(), &descriptorPoolCreateInfo, 0, &descriptor_pool);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkCreateDescriptorPool failed %d", ret);
                    return;
                }
            }

            VkDescriptorSet descriptorset;
            {
                VkDescriptorSetLayout descriptorset_layout = pipeline->descriptorset_layout();

                VkDescriptorSetAllocateInfo descriptorSetAllocateInfo;
                descriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                descriptorSetAllocateInfo.pNext = 0;
                descriptorSetAllocateInfo.descriptorPool = descriptor_pool;
                descriptorSetAllocateInfo.descriptorSetCount = 1;
                descriptorSetAllocateInfo.pSetLayouts = &descriptorset_layout;

                VkResult ret = vkAllocateDescriptorSets(vkdev->vkdevice(), &descriptorSetAllocateInfo, &descriptorset);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkAllocateDescriptorSets failed %d", ret);
                    vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pool, 0);
                    return;
                }
            }
            d->descriptor_pools.push_back(descriptor_pool);
            d->descriptorsets.push_back(descriptorset);

            if (vkdev->info.support_VK_KHR_descriptor_update_template())
            {
                vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, pipeline->descriptor_update_template(), descriptorInfos.data());
            }
            else
            {
                std::vector<VkWriteDescriptorSet> writeDescriptorSets(binding_count);
                {
                    const unsigned char* p_descriptorInfos = descriptorInfos.data();
                    for (int i = 0; i < binding_count; i++)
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
                            writeDescriptorSets[i].pBufferInfo = (const VkDescriptorBufferInfo*)p_descriptorInfos;

                            p_descriptorInfos += sizeof(VkDescriptorBufferInfo);
                        }
                        else if (binding_type == 2)
                        {
                            writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_descriptorInfos;
                            writeDescriptorSets[i].pBufferInfo = 0;

                            p_descriptorInfos += sizeof(VkDescriptorImageInfo);
                        }
                        else // if (binding_type == 3)
                        {
                            writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_descriptorInfos;
                            writeDescriptorSets[i].pBufferInfo = 0;

                            p_descriptorInfos += sizeof(VkDescriptorImageInfo);
                        }
                    }
                }

                vkUpdateDescriptorSets(vkdev->vkdevice(), binding_count, writeDescriptorSets.data(), 0, 0);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_descriptorsets;
            r.bind_descriptorsets.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_descriptorsets.pipeline_layout = pipeline->pipeline_layout();
            r.bind_descriptorsets.descriptorset_count = 1;
            r.bind_descriptorsets.descriptorset_offset = d->descriptorsets.size() - 1;
            d->delayed_records.push_back(r);
        }
    }

    // record push constants and dispatch
    {
        const uint32_t group_count_x = ((uint64_t)dispatcher.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        const uint32_t group_count_y = ((uint64_t)dispatcher.h * (dispatcher.d ? dispatcher.d : 1) + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        const uint32_t group_count_z = ((uint64_t)dispatcher.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        const uint32_t max_group_count_x = vkdev->info.max_workgroup_count_x();
        const uint32_t max_group_count_y = vkdev->info.max_workgroup_count_y();
        const uint32_t max_group_count_z = vkdev->info.max_workgroup_count_z();

        std::vector<vk_constant_type> values(constant_count + 6);
        const uint32_t constant_size = values.size() * sizeof(vk_constant_type);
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

                    const uint32_t gx = (uint32_t)std::min((uint64_t)max_group_count_x, group_count_x - x);
                    const uint32_t gy = (uint32_t)std::min((uint64_t)max_group_count_y, group_count_y - y);
                    const uint32_t gz = (uint32_t)std::min((uint64_t)max_group_count_z, group_count_z - z);

                    if (vkdev->info.support_VK_KHR_push_descriptor())
                    {
                        vkCmdPushConstants(d->compute_command_buffer, pipeline->pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, constant_size, values.data());
                        vkCmdDispatch(d->compute_command_buffer, gx, gy, gz);
                    }
                    else
                    {
                        {
                            unsigned char* constant_values = new unsigned char[constant_size];
                            memcpy(constant_values, values.data(), constant_size);
                            VkComputePrivate::record r;
                            r.type = VkComputePrivate::record::TYPE_push_constants;
                            r.push_constants.pipeline_layout = pipeline->pipeline_layout();
                            r.push_constants.stage_flags = VK_SHADER_STAGE_COMPUTE_BIT;
                            r.push_constants.size = constant_size;
                            r.push_constants.values = constant_values;
                            d->delayed_records.push_back(r);
                        }

                        VkComputePrivate::record r;
                        r.type = VkComputePrivate::record::TYPE_dispatch;
                        r.dispatch.group_count_x = gx;
                        r.dispatch.group_count_y = gy;
                        r.dispatch.group_count_z = gz;
                        d->delayed_records.push_back(r);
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
    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        if (d->query_pool)
            vkCmdWriteTimestamp(d->compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, d->query_pool, query);
    }
    else
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_write_timestamp;
        r.write_timestamp.query = query;
        d->delayed_records.push_back(r);
    }
}
#endif // NCNN_BENCHMARK

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
void VkCompute::record_import_android_hardware_buffer(const ImportAndroidHardwareBufferPipeline* pipeline, const VkImageMat& src, const VkMat& dst)
{
    barrier_readwrite(dst);

    // image layout transform undefined @ null to general @ compute
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = 0;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = src.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }
    }

    // record bind pipeline
    {
        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdBindPipeline(d->compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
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
            d->delayed_records.push_back(r);
        }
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
        }
        else
        {
            // create new descriptor_pool and descriptorset
            VkDescriptorPool descriptor_pool;
            {
                VkDescriptorPoolSize poolSizes[2];
                poolSizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                poolSizes[0].descriptorCount = 1;
                poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                poolSizes[1].descriptorCount = 2;

                VkDescriptorPoolCreateInfo descriptorPoolCreateInfo;
                descriptorPoolCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                descriptorPoolCreateInfo.pNext = 0;
                descriptorPoolCreateInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                descriptorPoolCreateInfo.maxSets = 1;
                descriptorPoolCreateInfo.poolSizeCount = 2;
                descriptorPoolCreateInfo.pPoolSizes = poolSizes;

                VkResult ret = vkCreateDescriptorPool(vkdev->vkdevice(), &descriptorPoolCreateInfo, 0, &descriptor_pool);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkCreateDescriptorPool failed %d", ret);
                    return;
                }
            }

            VkDescriptorSet descriptorset;
            {
                VkDescriptorSetLayout descriptorset_layout = pipeline->descriptorset_layout();

                VkDescriptorSetAllocateInfo descriptorSetAllocateInfo;
                descriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                descriptorSetAllocateInfo.pNext = 0;
                descriptorSetAllocateInfo.descriptorPool = descriptor_pool;
                descriptorSetAllocateInfo.descriptorSetCount = 1;
                descriptorSetAllocateInfo.pSetLayouts = &descriptorset_layout;

                VkResult ret = vkAllocateDescriptorSets(vkdev->vkdevice(), &descriptorSetAllocateInfo, &descriptorset);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkAllocateDescriptorSets failed %d", ret);
                    vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pool, 0);
                    return;
                }
            }
            d->descriptor_pools.push_back(descriptor_pool);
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
            d->delayed_records.push_back(r);
        }
    }

    // record dispatch
    {
        uint32_t group_count_x = (dst.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        uint32_t group_count_y = (dst.h + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        uint32_t group_count_z = (dst.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        uint32_t values[6] = {0, 0, 0, group_count_x, group_count_y, group_count_z};

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPushConstants(d->compute_command_buffer, pipeline->pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(values), values);
            vkCmdDispatch(d->compute_command_buffer, group_count_x, group_count_y, group_count_z);
        }
        else
        {
            {
                unsigned char* constant_values = new unsigned char[sizeof(values)];
                memcpy(constant_values, values, sizeof(values));

                VkComputePrivate::record r;
                r.type = VkComputePrivate::record::TYPE_push_constants;
                r.push_constants.pipeline_layout = pipeline->pipeline_layout();
                r.push_constants.stage_flags = VK_SHADER_STAGE_COMPUTE_BIT;
                r.push_constants.size = sizeof(values);
                r.push_constants.values = constant_values;
                d->delayed_records.push_back(r);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_dispatch;
            r.dispatch.group_count_x = group_count_x;
            r.dispatch.group_count_y = group_count_y;
            r.dispatch.group_count_z = group_count_z;
            d->delayed_records.push_back(r);
        }
    }
}
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API

int VkCompute::submit_and_wait()
{
    //     NCNN_LOGE("submit_and_wait");

    int ret = 0;
    // flush deferred records and end command buffer
    {
        if (!vkdev->info.support_VK_KHR_push_descriptor())
        {
            d->flush_records();
        }
        d->clear_records(false);

        d->end_compute_command_buffer();
    }

    // reset fence
    {
        ret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetFences failed %d", ret);
        }
    }

    // submit final compute, then drain earlier work even if submission fails
    if (ret == 0)
    {
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of weight compute queue");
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
                const VkPipelineStageFlags wait_stages[4] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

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

                ret = queue_submit(vkdev, compute_queue, 1, &submitInfo, d->compute_command_fence);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkQueueSubmit failed %d", ret);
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
        int ret = d->wait_compute_command_buffer();
        if (ret != 0)
            return -1;
        d->executing = false;
        d->compute_indirect_copy_pool.reset(vkdev);
    }
    if (d->upload_upload_pending)
    {
        int ret = d->wait_upload_command_buffer();
        if (ret != 0)
            return -1;
        d->upload_upload_pending = false;
        d->upload_indirect_copy_pool.reset(vkdev);
    }

    // discard unconsumed signals after interrupted submission
    if (d->compute_compute_pending)
    {
        vkDestroySemaphore(vkdev->vkdevice(), d->compute_compute_semaphore, 0);
        vkDestroySemaphore(vkdev->vkdevice(), d->upload_upload_semaphore, 0);
        vkDestroySemaphore(vkdev->vkdevice(), d->compute_upload_semaphore, 0);
        vkDestroySemaphore(vkdev->vkdevice(), d->upload_compute_semaphore, 0);
        d->compute_compute_semaphore = 0;
        d->upload_upload_semaphore = 0;
        d->compute_upload_semaphore = 0;
        d->upload_compute_semaphore = 0;
        d->compute_compute_pending = false;
        d->upload_upload_pending = false;
        d->compute_upload_pending = false;
        d->upload_compute_pending = false;
    }
    if (ret != 0)
        return -1;

    // handle deferred post records
    for (size_t i = 0; i < d->delayed_records.size(); i++)
    {
        const VkComputePrivate::record& r = d->delayed_records[i];

        switch (r.type)
        {
        case VkComputePrivate::record::TYPE_post_download:
        {
            const VkMat& src = d->download_post_buffers[r.post_download.download_post_buffer_mat_offset];
            Mat& dst = d->download_post_mats_fp16[r.post_download.download_post_mat_fp16_offset];

            // NCNN_LOGE("post_download  %p +%d ~%d  -> %p", src.buffer(), src.buffer_offset(), src.buffer_capacity(), dst.data);

            src.allocator->invalidate(src.data);
            for (int b = 0; b < dst.n; b++)
            {
                const VkMat src_b = src.batch(b);
                Mat dst_b = dst.batch(b);
                memcpy(dst_b.data, src_b.mapped_ptr(), dst_b.total() * dst_b.elemsize);
            }
            break;
        }
        case VkComputePrivate::record::TYPE_post_cast_float16_to_float32:
        {
            // NCNN_LOGE("post_cast_float16_to_float32");

            const Mat& src = d->download_post_mats_fp16[r.post_cast_float16_to_float32.download_post_mat_fp16_offset];
            Mat& dst = d->download_post_mats[r.post_cast_float16_to_float32.download_post_mat_offset];

            Option opt;
            opt.num_threads = r.post_cast_float16_to_float32.num_threads;
            opt.blob_allocator = dst.allocator;
            ncnn::cast_float16_to_float32(src, dst, opt);
            break;
        }
        case VkComputePrivate::record::TYPE_post_cast_bfloat16_to_float32:
        {
            // NCNN_LOGE("post_cast_bfloat16_to_float32");

            const Mat& src = d->download_post_mats_fp16[r.post_cast_bfloat16_to_float32.download_post_mat_bf16_offset];
            Mat& dst = d->download_post_mats[r.post_cast_bfloat16_to_float32.download_post_mat_offset];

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

    d->clear_records(true);
    d->weight_buffers.clear();
    d->weight_staging_buffers.clear();

    d->pending_dispatch_total = 0;

    return 0;
}

int VkCompute::reset()
{
    if (d->executing)
    {
        int ret = d->wait_compute_command_buffer();
        if (ret != 0)
            return -1;
        d->executing = false;
        d->compute_indirect_copy_pool.reset(vkdev);
    }
    if (d->upload_upload_pending)
    {
        int ret = d->wait_upload_command_buffer();
        if (ret != 0)
            return -1;
        d->upload_upload_pending = false;
        d->upload_indirect_copy_pool.reset(vkdev);
    }

    if (d->compute_compute_pending)
    {
        vkDestroySemaphore(vkdev->vkdevice(), d->compute_compute_semaphore, 0);
        vkDestroySemaphore(vkdev->vkdevice(), d->upload_upload_semaphore, 0);
        vkDestroySemaphore(vkdev->vkdevice(), d->compute_upload_semaphore, 0);
        vkDestroySemaphore(vkdev->vkdevice(), d->upload_compute_semaphore, 0);
        d->compute_compute_semaphore = 0;
        d->upload_upload_semaphore = 0;
        d->compute_upload_semaphore = 0;
        d->upload_compute_semaphore = 0;
        d->compute_compute_pending = false;
        d->upload_upload_pending = false;
        d->compute_upload_pending = false;
        d->upload_compute_pending = false;
    }

    // reset command buffers before releasing upload and weight views
    if (d->reset_compute_command_buffer() != 0)
        return -1;
    if (d->reset_upload_command_buffer() != 0)
        return -1;

    d->upload_staging_buffers.clear();
    d->download_post_buffers.clear();
    d->download_post_mats_fp16.clear();
    d->download_post_mats.clear();

    for (size_t i = 0; i < d->image_blocks_to_destroy.size(); i++)
    {
        VkImageMemory* ptr = d->image_blocks_to_destroy[i];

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
    d->image_blocks_to_destroy.clear();

    if (!vkdev->info.support_VK_KHR_push_descriptor())
    {
        for (size_t i = 0; i < d->descriptorsets.size(); i++)
        {
            vkFreeDescriptorSets(vkdev->vkdevice(), d->descriptor_pools[i], 1, &d->descriptorsets[i]);
            vkDestroyDescriptorPool(vkdev->vkdevice(), d->descriptor_pools[i], 0);
        }
        d->descriptor_pools.clear();
        d->descriptorsets.clear();
    }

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

    // compute_compute_semaphore
    if (!d->compute_compute_semaphore)
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &d->compute_compute_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    // upload_upload_semaphore
    if (!d->upload_upload_semaphore)
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &d->upload_upload_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    // compute_upload_semaphore
    if (!d->compute_upload_semaphore)
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &d->compute_upload_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    // upload_compute_semaphore
    if (!d->upload_compute_semaphore)
    {
        VkSemaphoreCreateInfo semaphoreCreateInfo;
        semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semaphoreCreateInfo.pNext = 0;
        semaphoreCreateInfo.flags = 0;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &d->upload_compute_semaphore);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    // begin compute command buffer
    {
        d->begin_compute_command_buffer();
    }

#if NCNN_BENCHMARK
    if (d->query_pool)
    {
        vkCmdResetQueryPool(d->compute_command_buffer, d->query_pool, 0, d->query_count);
    }
#endif // NCNN_BENCHMARK

    return 0;
}

uint64_t VkCompute::pending_dispatch_total() const
{
    return d->pending_dispatch_total;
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
        vkCmdResetQueryPool(d->compute_command_buffer, d->query_pool, 0, d->query_count);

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
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // barrier device any @ compute/null to shader-readwrite @ compute
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = binding.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = binding.buffer();
        barriers[0].offset = binding.data->offset;
        barriers[0].size = binding.data->capacity;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device shader-readwrite @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

void VkCompute::barrier_readwrite(const VkImageMat& binding)
{
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->image_layout != VK_IMAGE_LAYOUT_GENERAL || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // image layout transform any @ any to shader-write @ compute
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = binding.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barriers[0].oldLayout = binding.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = binding.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image shader-write @ compute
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
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = binding.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barriers[0].oldLayout = binding.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = binding.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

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
    int end_command_buffer();

    const VulkanDevice* vkdev;

    uint64_t pending_upload_total;

    // staging to device copies are deferred and emitted as one batch on submit
    struct PendingTransferCopy
    {
        VkBuffer src;
        size_t src_offset;
        size_t src_capacity;
        VkBuffer dst;
        size_t dst_offset;
        size_t dst_capacity;
        size_t copy_size;
    };

    std::vector<PendingTransferCopy> pending_copies;
    IndirectCopyBufferPool indirect_copy_pool;
    VkQueueFlags compute_queue_flags;
    VkQueueFlags transfer_queue_flags;

    VkCommandPool compute_command_pool;
    VkCommandPool transfer_command_pool;

    VkCommandBuffer upload_command_buffer;
    VkCommandBuffer compute_command_buffer;

    VkSemaphore upload_compute_semaphore;

    VkFence upload_command_fence;
    VkFence compute_command_fence;

    std::vector<VkMat> upload_staging_buffers;
};

VkTransferPrivate::VkTransferPrivate(const VulkanDevice* _vkdev)
    : vkdev(_vkdev)
{
    pending_upload_total = 0;

    compute_queue_flags = 0;
    transfer_queue_flags = 0;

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
    indirect_copy_pool.destroy(vkdev);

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
    compute_queue_flags = query_queue_family_flags(vkdev, vkdev->info.compute_queue_family_index());
    transfer_queue_flags = query_queue_family_flags(vkdev, vkdev->info.transfer_queue_family_index());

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

int VkTransferPrivate::end_command_buffer()
{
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

                cmd_pipeline_barrier(vkdev, d->compute_command_buffer, src_stage, dst_stage, 0, 0, 1, &barrier, 0, 0);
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
        return;

    // memcpy src_flattened to staging
    for (int b = 0; b < src_flattened.n; b++)
    {
        const Mat src_b = src_flattened.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    // the staging to device copies are batched on submit
    {
        VkTransferPrivate::PendingTransferCopy pending_copy;
        pending_copy.src = dst_staging.buffer();
        pending_copy.src_offset = dst_staging.buffer_offset();
        pending_copy.src_capacity = dst_staging.buffer_capacity();
        pending_copy.dst = dst.buffer();
        pending_copy.dst_offset = dst.buffer_offset();
        pending_copy.dst_capacity = dst.buffer_capacity();
        pending_copy.copy_size = std::min(dst_staging.buffer_capacity(), dst.buffer_capacity());
        d->pending_copies.push_back(pending_copy);
    }

    dst.data->access_flags = dst.data->storage_type == 0 ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_HOST_WRITE_BIT;
    dst.data->stage_flags = dst.data->storage_type == 0 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_HOST_BIT;

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
    d->pending_upload_total += dst.buffer_capacity();
}

int VkTransfer::submit_and_wait()
{
    //     NCNN_LOGE("submit_and_wait");

    // emit the deferred staging to device copies as one batch
    if (!d->pending_copies.empty())
    {
        const bool unified = vkdev->info.unified_compute_transfer_queue();
        VkCommandBuffer upload_cmd = unified ? d->compute_command_buffer : d->upload_command_buffer;
        const VkQueueFlags upload_queue_flags = unified ? d->compute_queue_flags : d->transfer_queue_flags;

        std::vector<VkBufferMemoryBarrier> pre_barriers(d->pending_copies.size());
        std::vector<IndirectBufferCopyItem> copy_items(d->pending_copies.size());
        for (size_t i = 0; i < d->pending_copies.size(); i++)
        {
            const VkTransferPrivate::PendingTransferCopy& pending_copy = d->pending_copies[i];

            // barrier staging host-write @ null to transfer-read @ queue
            pre_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            pre_barriers[i].pNext = 0;
            pre_barriers[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            pre_barriers[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pre_barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_barriers[i].buffer = pending_copy.src;
            pre_barriers[i].offset = pending_copy.src_offset;
            pre_barriers[i].size = pending_copy.src_capacity;

            copy_items[i].src = pending_copy.src;
            copy_items[i].src_offset = pending_copy.src_offset;
            copy_items[i].dst = pending_copy.dst;
            copy_items[i].dst_offset = pending_copy.dst_offset;
            copy_items[i].size = pending_copy.copy_size;
        }

        cmd_pipeline_barrier(vkdev, upload_cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, (uint32_t)pre_barriers.size(), &pre_barriers[0], 0, 0);

        if (!try_record_indirect_buffer_copies(vkdev, upload_cmd, upload_queue_flags, d->indirect_copy_pool, copy_items))
        {
            for (size_t i = 0; i < copy_items.size(); i++)
            {
                VkBufferCopy region;
                region.srcOffset = copy_items[i].src_offset;
                region.dstOffset = copy_items[i].dst_offset;
                region.size = copy_items[i].size;

                vkCmdCopyBuffer(upload_cmd, copy_items[i].src, copy_items[i].dst, 1, &region);
            }
        }

        std::vector<VkBufferMemoryBarrier> post_barriers(d->pending_copies.size());
        for (size_t i = 0; i < d->pending_copies.size(); i++)
        {
            const VkTransferPrivate::PendingTransferCopy& pending_copy = d->pending_copies[i];

            post_barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            post_barriers[i].pNext = 0;
            post_barriers[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            post_barriers[i].dstAccessMask = unified ? VK_ACCESS_SHADER_READ_BIT : 0;
            post_barriers[i].srcQueueFamilyIndex = unified ? VK_QUEUE_FAMILY_IGNORED : vkdev->info.transfer_queue_family_index();
            post_barriers[i].dstQueueFamilyIndex = unified ? VK_QUEUE_FAMILY_IGNORED : vkdev->info.compute_queue_family_index();
            post_barriers[i].buffer = pending_copy.dst;
            post_barriers[i].offset = pending_copy.dst_offset;
            post_barriers[i].size = pending_copy.dst_capacity;
        }

        if (unified)
        {
            // barrier device transfer-write @ compute to shader-read @ compute
            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, (uint32_t)post_barriers.size(), &post_barriers[0], 0, 0);
        }
        else
        {
            // queue ownership transfer transfer-write @ transfer to shader-read @ compute
            cmd_pipeline_barrier(vkdev, d->upload_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, (uint32_t)post_barriers.size(), &post_barriers[0], 0, 0);

            std::vector<VkBufferMemoryBarrier> acquire_barriers(d->pending_copies.size());
            for (size_t i = 0; i < d->pending_copies.size(); i++)
            {
                acquire_barriers[i] = post_barriers[i];
                acquire_barriers[i].srcAccessMask = 0;
                acquire_barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            }

            cmd_pipeline_barrier(vkdev, d->compute_command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, (uint32_t)acquire_barriers.size(), &acquire_barriers[0], 0, 0);
        }

        d->pending_copies.clear();
    }

    // end command buffer
    {
        d->end_command_buffer();
    }

    VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
    if (compute_queue == 0)
    {
        NCNN_LOGE("out of compute queue");
        return -1;
    }

    if (vkdev->info.unified_compute_transfer_queue())
    {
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

            VkResult ret = queue_submit(vkdev, compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }
    }
    else
    {
        VkQueue transfer_queue = vkdev->acquire_queue(vkdev->info.transfer_queue_family_index());
        if (transfer_queue == 0)
        {
            NCNN_LOGE("out of transfer queue");
            vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
            return -1;
        }

        // submit upload compute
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

            VkResult ret = queue_submit(vkdev, transfer_queue, 1, &submitInfo, d->upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }
        {
            VkPipelineStageFlags wait_dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; // FIXME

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

            VkResult ret = queue_submit(vkdev, compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
    }

    vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

    // wait
    if (vkdev->info.unified_compute_transfer_queue())
    {
        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &d->compute_command_fence, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }
    else
    {
        VkFence fences[2] = {d->upload_command_fence, d->compute_command_fence};

        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 2, fences, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }

    d->pending_upload_total = 0;

    d->indirect_copy_pool.reset(vkdev);

    return 0;
}

int VkTransfer::reset()
{
    d->upload_staging_buffers.clear();
    d->pending_copies.clear();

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

    d->indirect_copy_pool.reset(vkdev);

    d->begin_command_buffer();

    return 0;
}

uint64_t VkTransfer::pending_upload_total() const
{
    return d->pending_upload_total;
}

} // namespace ncnn

#endif // NCNN_VULKAN
