// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "command_reorder.h"

#if NCNN_VULKAN

#include <string.h>

#include "allocator.h"
#include "benchmark.h"

namespace ncnn {

static bool env_flag_enabled(const char* name)
{
#if NCNN_STDIO
    const char* value = getenv(name);
    if (!value || value[0] == '\0')
        return false;
    return !(value[0] == '0' && value[1] == '\0');
#else
    (void)name;
    return false;
#endif // NCNN_STDIO
}

bool is_command_reorder_disabled_by_env()
{
    static const bool value = env_flag_enabled("NCNN_VULKAN_DISABLE_COMMAND_REORDER");
    return value;
}

bool is_command_reorder_passthrough_by_env()
{
    static const bool value = env_flag_enabled("NCNN_VULKAN_REORDER_PASSTHROUGH");
    return value;
}

bool is_command_reorder_default_enabled_by_env()
{
    static const bool value = env_flag_enabled("NCNN_VULKAN_ENABLE_COMMAND_REORDER");
    return value;
}

bool is_command_reorder_stats_enabled_by_env()
{
    static const bool value = env_flag_enabled("NCNN_VULKAN_REORDER_STATS");
    return value;
}

VkCommandArena::VkCommandArena()
    : chunks(), chunk_sizes(), default_chunk_size(65536), chunk_index(0), cursor(0)
{
}

VkCommandArena::~VkCommandArena()
{
    clear_memory();
}

void VkCommandArena::reset()
{
    chunk_index = 0;
    cursor = 0;
}

void VkCommandArena::clear_memory()
{
    for (size_t i = 0; i < chunks.size(); i++)
        delete[] chunks[i];
    chunks.clear();
    chunk_sizes.clear();
    chunk_index = 0;
    cursor = 0;
}

static inline size_t normalize_arena_align(size_t align)
{
    if (align <= 1)
        return 1;
    if ((align & (align - 1)) == 0)
        return align;

    size_t p = 1;
    while (p < align && p <= ((size_t)-1) / 2)
        p <<= 1;
    return p;
}

void* VkCommandArena::alloc_bytes(size_t size, size_t align)
{
    if (size == 0)
        return 0;
    align = normalize_arena_align(align);

    while (chunk_index < chunks.size())
    {
        uint8_t* base = chunks[chunk_index];
        size_t chunk_size = chunk_sizes[chunk_index];
        uintptr_t cur_addr = (uintptr_t)(base + cursor);
        uintptr_t aligned_addr = (cur_addr + (uintptr_t)(align - 1)) & ~(uintptr_t)(align - 1);
        size_t aligned_cursor = (size_t)(aligned_addr - (uintptr_t)base);
        if (aligned_cursor <= chunk_size && size <= chunk_size - aligned_cursor)
        {
            cursor = aligned_cursor + size;
            return (void*)aligned_addr;
        }
        chunk_index++;
        cursor = 0;
    }

    size_t new_chunk_size = size + align - 1;
    if (new_chunk_size < default_chunk_size)
        new_chunk_size = default_chunk_size;

    uint8_t* new_chunk = new uint8_t[new_chunk_size];
    chunks.push_back(new_chunk);
    chunk_sizes.push_back(new_chunk_size);
    chunk_index = chunks.size() - 1;

    uintptr_t base_addr = (uintptr_t)new_chunk;
    uintptr_t aligned_addr = (base_addr + (uintptr_t)(align - 1)) & ~(uintptr_t)(align - 1);
    cursor = (size_t)(aligned_addr - base_addr) + size;
    return (void*)aligned_addr;
}

static inline void expand_bbox(ByteRange& bbox, const ByteRange& r)
{
    if (r.empty())
        return;
    if (bbox.empty())
    {
        bbox = r;
        return;
    }
    if (r.min < bbox.min)
        bbox.min = r.min;
    if (r.max > bbox.max)
        bbox.max = r.max;
}

void BufferTrackNode::reset()
{
    max_view = AccessLayerView();
    read_bbox = ByteRange();
    write_bbox = ByteRange();
    views.clear();
}

int32_t BufferTrackNode::get_max_write_layer(const ByteRange& r) const
{
    if (r.empty() || max_view.write_layer < 0 || !write_bbox.collide(r))
        return -1;

    if (views.size() == 1)
        return views[0].range.collide(r) ? views[0].value.write_layer : -1;

    const uint32_t n = views.size();
    uint32_t i = views.find_first_collide(r);
    const int32_t max_w = max_view.write_layer;
    int32_t result = -1;
    while (i < n && views[i].range.min < r.max)
    {
        if (views[i].range.collide(r))
        {
            int32_t w = views[i].value.write_layer;
            if (w > result)
            {
                result = w;
                if (result == max_w)
                    break;
            }
        }
        i++;
    }
    return result;
}

int32_t BufferTrackNode::get_max_read_layer(const ByteRange& r) const
{
    if (r.empty() || max_view.read_layer < 0 || !read_bbox.collide(r))
        return -1;

    if (views.size() == 1)
        return views[0].range.collide(r) ? views[0].value.read_layer : -1;

    const uint32_t n = views.size();
    uint32_t i = views.find_first_collide(r);
    const int32_t max_r = max_view.read_layer;
    int32_t result = -1;
    while (i < n && views[i].range.min < r.max)
    {
        if (views[i].range.collide(r))
        {
            int32_t rd = views[i].value.read_layer;
            if (rd > result)
            {
                result = rd;
                if (result == max_r)
                    break;
            }
        }
        i++;
    }
    return result;
}

static inline void append_access_entry(SmallRangeVec<AccessLayerView>& out, const ByteRange& range, const AccessLayerView& value)
{
    if (range.empty())
        return;
    if (!out.empty())
    {
        SmallRangeVec<AccessLayerView>::Entry& back = out[out.size() - 1];
        if (back.range.max == range.min && back.value == value)
        {
            back.range.max = range.max;
            return;
        }
    }
    out.push_back(SmallRangeVec<AccessLayerView>::Entry(range, value));
}

void BufferTrackNode::record_access(const ByteRange& r, int32_t layer, bool is_write)
{
    if (r.empty())
        return;

    if (is_write)
    {
        expand_bbox(write_bbox, r);
        if (layer > max_view.write_layer)
            max_view.write_layer = layer;
    }
    else
    {
        expand_bbox(read_bbox, r);
        if (layer > max_view.read_layer)
            max_view.read_layer = layer;
    }

    if (views.size() == 1 && views[0].range == r)
    {
        AccessLayerView& v = views[0].value;
        if (is_write)
        {
            if (layer > v.write_layer)
                v.write_layer = layer;
            v.read_layer = -1;
        }
        else
        {
            if (layer > v.read_layer)
                v.read_layer = layer;
        }
        return;
    }

    const uint32_t n = views.size();
    uint32_t lo = views.find_first_collide(r);
    uint32_t hi = lo;
    while (hi < n && views[hi].range.min < r.max)
        hi++;

    const AccessLayerView new_value = is_write ? AccessLayerView(-1, layer) : AccessLayerView(layer, -1);
    SmallRangeVec<AccessLayerView> replacement;

    if (lo == hi)
    {
        append_access_entry(replacement, r, new_value);
    }
    else
    {
        uint64_t pos = r.min;
        for (uint32_t i = lo; i < hi; i++)
        {
            const ByteRange& vr = views[i].range;
            const AccessLayerView& old_val = views[i].value;

            if (i == lo && vr.min < r.min)
            {
                append_access_entry(replacement, ByteRange(vr.min, r.min), old_val);
            }

            uint64_t seg_min = vr.min > r.min ? vr.min : r.min;
            uint64_t seg_max = vr.max < r.max ? vr.max : r.max;

            if (seg_min > pos)
            {
                append_access_entry(replacement, ByteRange(pos, seg_min), new_value);
            }

            if (seg_min < seg_max)
            {
                AccessLayerView merged = old_val;
                if (is_write)
                {
                    if (layer > merged.write_layer)
                        merged.write_layer = layer;
                    merged.read_layer = -1;
                }
                else
                {
                    if (layer > merged.read_layer)
                        merged.read_layer = layer;
                }
                append_access_entry(replacement, ByteRange(seg_min, seg_max), merged);
                pos = seg_max;
            }

            if (i == hi - 1 && vr.max > r.max)
            {
                append_access_entry(replacement, ByteRange(r.max, vr.max), old_val);
            }
        }

        if (pos < r.max)
        {
            append_access_entry(replacement, ByteRange(pos, r.max), new_value);
        }
    }

    if (!replacement.empty())
    {
        if (lo > 0 && views[lo - 1].range.max == replacement[0].range.min && views[lo - 1].value == replacement[0].value)
        {
            replacement[0].range.min = views[lo - 1].range.min;
            lo--;
        }
        if (hi < n && views[hi].range.min == replacement[replacement.size() - 1].range.max && views[hi].value == replacement[replacement.size() - 1].value)
        {
            replacement[replacement.size() - 1].range.max = views[hi].range.max;
            hi++;
        }
    }

    views.replace_range(lo, hi, replacement.data(), replacement.size());
}

void ImageTrackNode::reset()
{
    read_layer = -1;
    write_layer = -1;
    last_read_layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

static inline void emit_buffer_barrier(std::vector<VkBufferBarrierEmission>& out_barriers,
                                       VkBuffer buffer,
                                       const ByteRange& sub,
                                       VkAccessFlags src_access,
                                       VkAccessFlags dst_access,
                                       VkPipelineStageFlags src_stage,
                                       VkPipelineStageFlags dst_stage)
{
    VkBufferBarrierEmission em;
    em.barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    em.barrier.pNext = 0;
    em.barrier.srcAccessMask = src_access;
    em.barrier.dstAccessMask = dst_access;
    em.barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    em.barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    em.barrier.buffer = buffer;
    em.barrier.offset = sub.min;
    em.barrier.size = (sub.max == UINT64_MAX) ? VK_WHOLE_SIZE : (sub.max - sub.min);
    em.src_stage = src_stage;
    em.dst_stage = dst_stage;
    out_barriers.push_back(em);
}

static void transition_buffer_state_subrange(BufferStateValue& s,
                                             const ByteRange& sub,
                                             VkAccessFlags dst_access,
                                             VkPipelineStageFlags dst_stage,
                                             bool is_write,
                                             std::vector<VkBufferBarrierEmission>& out_barriers,
                                             uint64_t& war_zero_flush_count,
                                             VkBuffer buffer)
{
    const bool has_write = (s.write_stage != 0 && s.write_stage != VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    const bool has_read = (s.read_stage != 0 && s.read_stage != VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);

    if (!is_write)
    {
        const bool covered = ((s.read_access & dst_access) == dst_access)
                             && ((s.read_stage & dst_stage) == dst_stage);
        if (covered)
            return;

        if (has_write)
        {
            emit_buffer_barrier(out_barriers, buffer, sub, s.write_access, dst_access, s.write_stage, dst_stage);
            s.write_made_available = true;
        }
        s.read_access |= dst_access;
        s.read_stage |= dst_stage;
        return;
    }

    if (!has_write && !has_read)
    {
        // fresh unused memory, no barrier needed
    }
    else if (!has_write && has_read)
    {
        // pure WAR, no cache flush needed
        emit_buffer_barrier(out_barriers, buffer, sub, 0, dst_access, s.read_stage, dst_stage);
        war_zero_flush_count++;
    }
    else if (has_write && !has_read)
    {
        // pure WAW
        emit_buffer_barrier(out_barriers, buffer, sub, s.write_access, dst_access, s.write_stage, dst_stage);
    }
    else
    {
        // has_write && has_read
        if (s.write_made_available)
        {
            emit_buffer_barrier(out_barriers, buffer, sub, 0, dst_access, s.read_stage, dst_stage);
            war_zero_flush_count++;
        }
        else
        {
            emit_buffer_barrier(out_barriers, buffer, sub, s.write_access, dst_access, s.write_stage | s.read_stage, dst_stage);
        }
    }

    s.write_access = dst_access;
    s.write_stage = dst_stage;
    s.read_access = 0;
    s.read_stage = 0;
    s.write_made_available = false;
}

static inline void append_buffer_state_entry(SmallRangeVec<BufferStateValue>& out, const ByteRange& range, const BufferStateValue& value)
{
    if (range.empty())
        return;
    if (!out.empty())
    {
        SmallRangeVec<BufferStateValue>::Entry& back = out[out.size() - 1];
        if (back.range.max == range.min && back.value == value)
        {
            back.range.max = range.max;
            return;
        }
    }
    out.push_back(SmallRangeVec<BufferStateValue>::Entry(range, value));
}

void BufferStateNode::reset()
{
    views.clear();
}

static inline BufferStateValue make_buffer_state_value(VkAccessFlags init_access, VkPipelineStageFlags init_stage)
{
    BufferStateValue init_state;
    if ((init_access & VK_CMD_ALL_WRITE_ACCESS_BITS) != 0)
    {
        init_state.write_access = init_access;
        init_state.write_stage = init_stage;
    }
    else if (init_access != 0 || (init_stage != 0 && init_stage != VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT))
    {
        init_state.read_access = init_access;
        init_state.read_stage = init_stage;
    }
    return init_state;
}

void BufferStateNode::seed_initial(const ByteRange& r,
                                   VkAccessFlags init_access,
                                   VkPipelineStageFlags init_stage)
{
    if (r.empty())
        return;

    const BufferStateValue init_state = make_buffer_state_value(init_access, init_stage);

    const uint32_t n = views.size();
    uint32_t lo = views.find_first_collide(r);
    uint32_t hi = lo;
    while (hi < n && views[hi].range.min < r.max)
        hi++;

    SmallRangeVec<BufferStateValue> replacement;

    if (lo == hi)
    {
        append_buffer_state_entry(replacement, r, init_state);
    }
    else
    {
        uint64_t pos = r.min;
        for (uint32_t i = lo; i < hi; i++)
        {
            const ByteRange& vr = views[i].range;
            const BufferStateValue& vs = views[i].value;

            if (vr.min > pos)
            {
                append_buffer_state_entry(replacement, ByteRange(pos, vr.min), init_state);
            }

            append_buffer_state_entry(replacement, vr, vs);
            if (vr.max > pos)
                pos = vr.max;
        }

        if (pos < r.max)
        {
            append_buffer_state_entry(replacement, ByteRange(pos, r.max), init_state);
        }
    }

    if (!replacement.empty())
    {
        if (lo > 0 && views[lo - 1].range.max == replacement[0].range.min && views[lo - 1].value == replacement[0].value)
        {
            replacement[0].range.min = views[lo - 1].range.min;
            lo--;
        }
        if (hi < n && views[hi].range.min == replacement[replacement.size() - 1].range.max && views[hi].value == replacement[replacement.size() - 1].value)
        {
            replacement[replacement.size() - 1].range.max = views[hi].range.max;
            hi++;
        }
    }

    views.replace_range(lo, hi, replacement.data(), replacement.size());
}

void BufferStateNode::transition(const ByteRange& r,
                                 VkAccessFlags init_access,
                                 VkPipelineStageFlags init_stage,
                                 VkAccessFlags dst_access,
                                 VkPipelineStageFlags dst_stage,
                                 bool is_write,
                                 std::vector<VkBufferBarrierEmission>& out_barriers,
                                 uint64_t& war_zero_flush_count,
                                 VkBuffer buffer)
{
    if (r.empty())
        return;

    const BufferStateValue init_state = make_buffer_state_value(init_access, init_stage);

    const uint32_t n = views.size();
    uint32_t lo = views.find_first_collide(r);
    uint32_t hi = lo;
    while (hi < n && views[hi].range.min < r.max)
        hi++;

    SmallRangeVec<BufferStateValue> replacement;

    if (lo == hi)
    {
        BufferStateValue s = init_state;
        transition_buffer_state_subrange(s, r, dst_access, dst_stage, is_write, out_barriers, war_zero_flush_count, buffer);
        append_buffer_state_entry(replacement, r, s);
    }
    else
    {
        uint64_t pos = r.min;
        for (uint32_t i = lo; i < hi; i++)
        {
            const ByteRange& vr = views[i].range;
            const BufferStateValue& vs = views[i].value;

            if (i == lo && vr.min < r.min)
            {
                append_buffer_state_entry(replacement, ByteRange(vr.min, r.min), vs);
            }

            uint64_t seg_min = vr.min > r.min ? vr.min : r.min;
            uint64_t seg_max = vr.max < r.max ? vr.max : r.max;

            if (seg_min > pos)
            {
                ByteRange gap(pos, seg_min);
                BufferStateValue gs = init_state;
                transition_buffer_state_subrange(gs, gap, dst_access, dst_stage, is_write, out_barriers, war_zero_flush_count, buffer);
                append_buffer_state_entry(replacement, gap, gs);
            }

            if (seg_min < seg_max)
            {
                ByteRange seg(seg_min, seg_max);
                BufferStateValue s = vs;
                transition_buffer_state_subrange(s, seg, dst_access, dst_stage, is_write, out_barriers, war_zero_flush_count, buffer);
                append_buffer_state_entry(replacement, seg, s);
                pos = seg_max;
            }

            if (i == hi - 1 && vr.max > r.max)
            {
                append_buffer_state_entry(replacement, ByteRange(r.max, vr.max), vs);
            }
        }

        if (pos < r.max)
        {
            ByteRange gap(pos, r.max);
            BufferStateValue gs = init_state;
            transition_buffer_state_subrange(gs, gap, dst_access, dst_stage, is_write, out_barriers, war_zero_flush_count, buffer);
            append_buffer_state_entry(replacement, gap, gs);
        }
    }

    if (!replacement.empty())
    {
        if (lo > 0 && views[lo - 1].range.max == replacement[0].range.min && views[lo - 1].value == replacement[0].value)
        {
            replacement[0].range.min = views[lo - 1].range.min;
            lo--;
        }
        if (hi < n && views[hi].range.min == replacement[replacement.size() - 1].range.max && views[hi].value == replacement[replacement.size() - 1].value)
        {
            replacement[replacement.size() - 1].range.max = views[hi].range.max;
            hi++;
        }
    }

    views.replace_range(lo, hi, replacement.data(), replacement.size());
}

static inline bool is_copy_cmd_kind(VkReorderCmdKind kind)
{
    return kind == VK_REORDER_CMD_COPY_BUFFER
           || kind == VK_REORDER_CMD_COPY_IMAGE
           || kind == VK_REORDER_CMD_COPY_BUF_TO_IMG
           || kind == VK_REORDER_CMD_COPY_IMG_TO_BUF;
}

static inline int reorder_cmd_category(VkReorderCmdKind kind)
{
    if (is_copy_cmd_kind(kind))
        return 0;
    if (kind == VK_REORDER_CMD_DISPATCH)
        return 1;
    if (kind == VK_REORDER_CMD_HOST_READ_SYNC || kind == VK_REORDER_CMD_IMPORT_AHB)
        return 2;
    return 3;
}

static bool reorder_cmd_compare(const VkReorderCmd* a, const VkReorderCmd* b)
{
    const int ca = reorder_cmd_category(a->kind);
    const int cb = reorder_cmd_category(b->kind);
    if (ca != cb)
        return ca < cb;

    if (ca == 1)
    {
        const uint64_t pa = vk_handle_to_u64(a->dispatch.vk_pipeline);
        const uint64_t pb = vk_handle_to_u64(b->dispatch.vk_pipeline);
        if (pa != pb)
            return pa < pb;

        const uint64_t la = vk_handle_to_u64(a->dispatch.vk_pipeline_layout);
        const uint64_t lb = vk_handle_to_u64(b->dispatch.vk_pipeline_layout);
        if (la != lb)
            return la < lb;
    }

    return a->submit_order < b->submit_order;
}

static void stable_sort_cmds(std::vector<VkReorderCmd*>& cmds)
{
    const size_t n = cmds.size();
    if (n <= 1)
        return;

    // fast path: insertion sort for small layers
    if (n <= 32)
    {
        for (size_t i = 1; i < n; i++)
        {
            VkReorderCmd* key = cmds[i];
            size_t j = i;
            while (j > 0 && reorder_cmd_compare(key, cmds[j - 1]))
            {
                cmds[j] = cmds[j - 1];
                j--;
            }
            cmds[j] = key;
        }
        return;
    }

    // bottom-up stable merge sort for larger layers
    std::vector<VkReorderCmd*> tmp(n);
    for (size_t width = 1; width < n; width <<= 1)
    {
        for (size_t left = 0; left < n; left += (width << 1))
        {
            size_t mid = left + width;
            if (mid > n)
                mid = n;
            size_t right = left + (width << 1);
            if (right > n)
                right = n;

            size_t i = left;
            size_t j = mid;
            size_t k = left;
            while (i < mid && j < right)
            {
                if (reorder_cmd_compare(cmds[j], cmds[i]))
                    tmp[k++] = cmds[j++];
                else
                    tmp[k++] = cmds[i++];
            }
            while (i < mid)
                tmp[k++] = cmds[i++];
            while (j < right)
                tmp[k++] = cmds[j++];
            for (size_t p = left; p < right; p++)
                cmds[p] = tmp[p];
        }
    }
}

struct VkImageBarrierEmission
{
    VkImageMemoryBarrier barrier;
    VkPipelineStageFlags src_stage;
    VkPipelineStageFlags dst_stage;
};

struct StagePair
{
    VkPipelineStageFlags src;
    VkPipelineStageFlags dst;
};

static inline ByteRange make_clamped_buffer_range(uint64_t offset, uint64_t size)
{
    if (offset > UINT64_MAX - size)
        return ByteRange(offset, UINT64_MAX);
    return ByteRange(offset, offset + size);
}

struct MergedCmdBufferAccess
{
    VkAccessFlags init_access;
    VkPipelineStageFlags init_stage;
    VkAccessFlags dst_access;
    VkPipelineStageFlags dst_stage;
    bool is_write;

    MergedCmdBufferAccess()
        : init_access(0), init_stage(0), dst_access(0), dst_stage(0), is_write(false)
    {
    }

    bool operator==(const MergedCmdBufferAccess& rhs) const
    {
        return init_access == rhs.init_access
               && init_stage == rhs.init_stage
               && dst_access == rhs.dst_access
               && dst_stage == rhs.dst_stage
               && is_write == rhs.is_write;
    }
};

static inline VkPipelineStageFlags merge_init_stage(VkPipelineStageFlags a, VkPipelineStageFlags b)
{
    if (a == 0 || a == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
        return b;
    if (b == 0 || b == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
        return a;
    return a | b;
}

static inline void append_merged_access(SmallRangeVec<MergedCmdBufferAccess>& out,
                                        const ByteRange& range,
                                        const MergedCmdBufferAccess& value)
{
    if (range.empty())
        return;
    if (!out.empty())
    {
        SmallRangeVec<MergedCmdBufferAccess>::Entry& back = out[out.size() - 1];
        if (back.range.max == range.min && back.value == value)
        {
            back.range.max = range.max;
            return;
        }
    }
    out.push_back(SmallRangeVec<MergedCmdBufferAccess>::Entry(range, value));
}

static void merge_cmd_buffer_access(SmallRangeVec<MergedCmdBufferAccess>& views,
                                    const ByteRange& r,
                                    const VkReorderBufferAccess& ba)
{
    if (r.empty())
        return;

    MergedCmdBufferAccess incoming;
    incoming.init_access = ba.init_access;
    incoming.init_stage = ba.init_stage;
    incoming.dst_access = ba.dst_access;
    incoming.dst_stage = ba.dst_stage;
    incoming.is_write = ba.is_write;

    const uint32_t n = views.size();
    uint32_t lo = views.find_first_collide(r);
    uint32_t hi = lo;
    while (hi < n && views[hi].range.min < r.max)
        hi++;

    SmallRangeVec<MergedCmdBufferAccess> replacement;
    if (lo == hi)
    {
        append_merged_access(replacement, r, incoming);
    }
    else
    {
        uint64_t cursor = r.min;
        for (uint32_t i = lo; i < hi; i++)
        {
            const SmallRangeVec<MergedCmdBufferAccess>::Entry& e = views[i];
            if (e.range.min < r.min)
                append_merged_access(replacement, ByteRange(e.range.min, r.min), e.value);
            if (cursor < e.range.min)
                append_merged_access(replacement, ByteRange(cursor, e.range.min), incoming);

            const uint64_t ov_min = (e.range.min > r.min) ? e.range.min : r.min;
            const uint64_t ov_max = (e.range.max < r.max) ? e.range.max : r.max;
            if (ov_min < ov_max)
            {
                MergedCmdBufferAccess combined;
                combined.init_access = e.value.init_access | incoming.init_access;
                combined.init_stage = merge_init_stage(e.value.init_stage, incoming.init_stage);
                combined.dst_access = e.value.dst_access | incoming.dst_access;
                combined.dst_stage = e.value.dst_stage | incoming.dst_stage;
                combined.is_write = e.value.is_write || incoming.is_write;
                append_merged_access(replacement, ByteRange(ov_min, ov_max), combined);
                cursor = ov_max;
            }
            if (e.range.max > r.max)
                append_merged_access(replacement, ByteRange(r.max, e.range.max), e.value);
        }
        if (cursor < r.max)
            append_merged_access(replacement, ByteRange(cursor, r.max), incoming);
    }

    views.replace_range(lo, hi, replacement.data(), replacement.size());
}

static bool cmd_has_overlapping_write_access(const VkReorderCmd* cmd)
{
    if (!cmd->buffer_accesses || cmd->buffer_access_count <= 1)
        return false;
    for (uint32_t i = 0; i < cmd->buffer_access_count; i++)
    {
        const VkReorderBufferAccess& a = cmd->buffer_accesses[i];
        if (!a.is_write || a.size == 0 || a.buffer == 0)
            continue;
        const ByteRange ra = make_clamped_buffer_range(a.offset, a.size);
        for (uint32_t j = 0; j < cmd->buffer_access_count; j++)
        {
            if (i == j)
                continue;
            const VkReorderBufferAccess& b = cmd->buffer_accesses[j];
            if (b.size == 0 || b.buffer != a.buffer)
                continue;
            const ByteRange rb = make_clamped_buffer_range(b.offset, b.size);
            if (ra.collide(rb))
                return true;
        }
    }
    return false;
}

static void add_or_merge_stage_pair(std::vector<StagePair>& layer_pairs, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
    const bool is_host = ((src_stage | dst_stage) & VK_PIPELINE_STAGE_HOST_BIT) != 0;
    for (size_t pi = 0; pi < layer_pairs.size(); pi++)
    {
        const bool pair_is_host = ((layer_pairs[pi].src | layer_pairs[pi].dst) & VK_PIPELINE_STAGE_HOST_BIT) != 0;
        if (pair_is_host == is_host && layer_pairs[pi].dst == dst_stage && (!is_host || layer_pairs[pi].src == src_stage))
        {
            layer_pairs[pi].src |= src_stage;
            return;
        }
    }
    StagePair sp;
    sp.src = src_stage;
    sp.dst = dst_stage;
    layer_pairs.push_back(sp);
}

static void transition_image_state(ImageState& state,
                                   const VkReorderImageAccess& ia,
                                   std::vector<VkImageBarrierEmission>& out_barriers,
                                   uint64_t& war_zero_flush_count)
{
    if (ia.image == 0)
        return;

    if (!state.initialized)
    {
        state.image_mem = ia.image_mem;
        state.image = ia.image;
        state.cur_access = ia.init_access;
        state.cur_stage = ia.init_stage;
        state.cur_layout = ia.init_layout;
        state.initialized = true;
    }
    else if (ia.image_mem)
    {
        state.image_mem = ia.image_mem;
    }

    const VkImageLayout old_layout = ia.discard_old_layout ? VK_IMAGE_LAYOUT_UNDEFINED : state.cur_layout;
    const bool has_write_state = (state.cur_access & VK_CMD_ALL_WRITE_ACCESS_BITS) != 0;
    const bool covered = ((state.cur_access & ia.dst_access) == ia.dst_access)
                         && ((state.cur_stage & ia.dst_stage) == ia.dst_stage);

    const bool need_barrier = ia.is_write
                              || has_write_state
                              || state.cur_layout != ia.req_layout
                              || old_layout != ia.req_layout
                              || !covered;
    if (!need_barrier)
        return;

    const bool fresh_state = (state.cur_access == 0
                              && (state.cur_stage == 0 || state.cur_stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT));
    const bool pure_war_same_layout = !has_write_state && ia.is_write && old_layout == ia.req_layout;

    VkAccessFlags src_access = 0;
    if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED || fresh_state || pure_war_same_layout)
    {
        src_access = 0;
    }
    else
    {
        src_access = has_write_state ? state.cur_access : 0;
    }

    VkPipelineStageFlags src_stage = (state.cur_stage == 0)
                                         ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                         : state.cur_stage;

    if (ia.is_write && !has_write_state && old_layout != VK_IMAGE_LAYOUT_UNDEFINED && !fresh_state)
        war_zero_flush_count++;

    VkImageBarrierEmission em;
    em.barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    em.barrier.pNext = 0;
    em.barrier.srcAccessMask = src_access;
    em.barrier.dstAccessMask = ia.dst_access;
    em.barrier.oldLayout = old_layout;
    em.barrier.newLayout = ia.req_layout;
    em.barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    em.barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    em.barrier.image = ia.image;
    em.barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    em.barrier.subresourceRange.baseMipLevel = 0;
    em.barrier.subresourceRange.levelCount = 1;
    em.barrier.subresourceRange.baseArrayLayer = 0;
    em.barrier.subresourceRange.layerCount = 1;
    em.src_stage = src_stage;
    em.dst_stage = ia.dst_stage;
    out_barriers.push_back(em);

    state.cur_access = ia.dst_access;
    state.cur_stage = ia.dst_stage;
    state.cur_layout = ia.req_layout;
}

VkCommandReorderer::VkCommandReorderer()
    : mode_(VK_CMD_REORDER_FULL), max_layer_workgroups_(2000000ULL), next_submit_order_(0)
{
}

VkCommandReorderer::~VkCommandReorderer()
{
}

void VkCommandReorderer::reset()
{
    arena_.reset();
    commands_.clear();
    for (size_t i = 0; i < layers_.size(); i++)
    {
        layers_[i].cmds.clear();
        layers_[i].workgroups = 0;
    }
    layers_.clear();
    buf_track_.clear();
    img_track_.clear();
    buf_init_state_.clear();
    buf_state_.clear();
    img_state_.clear();
    next_submit_order_ = 0;
}

void VkCommandReorderer::set_mode(VkCommandReorderMode mode)
{
    mode_ = mode;
}

VkCommandReorderMode VkCommandReorderer::mode() const
{
    return mode_;
}

void VkCommandReorderer::set_max_layer_workgroups(uint64_t max_wg)
{
    max_layer_workgroups_ = max_wg;
}

bool VkCommandReorderer::empty() const
{
    return commands_.empty();
}

VkCommandArena& VkCommandReorderer::arena()
{
    return arena_;
}

VkReorderCmd* VkCommandReorderer::alloc_cmd(VkReorderCmdKind kind)
{
    VkReorderCmd* cmd = arena_.alloc_array<VkReorderCmd>(1);
    cmd->kind = kind;
    cmd->layer = 0;
    cmd->submit_order = next_submit_order_++;
    cmd->workgroup_count = 0;
    cmd->buffer_accesses = 0;
    cmd->buffer_access_count = 0;
    cmd->image_accesses = 0;
    cmd->image_access_count = 0;

    switch (kind)
    {
    case VK_REORDER_CMD_DISPATCH:
        cmd->dispatch.vk_pipeline = 0;
        cmd->dispatch.vk_pipeline_layout = 0;
        cmd->dispatch.descriptorset_layout = 0;
        cmd->dispatch.descriptor_update_template = 0;
        cmd->dispatch.shader_info = 0;
        cmd->dispatch.desc_buffers = 0;
        cmd->dispatch.desc_buffer_count = 0;
        cmd->dispatch.desc_images = 0;
        cmd->dispatch.desc_image_count = 0;
        cmd->dispatch.base_constants = 0;
        cmd->dispatch.base_constant_count = 0;
        cmd->dispatch.group_count_x = 0;
        cmd->dispatch.group_count_y = 0;
        cmd->dispatch.group_count_z = 0;
        cmd->dispatch.max_group_count_x = 0;
        cmd->dispatch.max_group_count_y = 0;
        cmd->dispatch.max_group_count_z = 0;
        break;
    case VK_REORDER_CMD_COPY_BUFFER:
        cmd->copy_buffer.src = 0;
        cmd->copy_buffer.dst = 0;
        cmd->copy_buffer.regions = 0;
        cmd->copy_buffer.region_count = 0;
        break;
    case VK_REORDER_CMD_COPY_IMAGE:
        cmd->copy_image.src = 0;
        cmd->copy_image.dst = 0;
        cmd->copy_image.regions = 0;
        cmd->copy_image.region_count = 0;
        break;
    case VK_REORDER_CMD_COPY_BUF_TO_IMG:
        cmd->copy_buf_to_img.src = 0;
        cmd->copy_buf_to_img.dst = 0;
        cmd->copy_buf_to_img.regions = 0;
        cmd->copy_buf_to_img.region_count = 0;
        break;
    case VK_REORDER_CMD_COPY_IMG_TO_BUF:
        cmd->copy_img_to_buf.src = 0;
        cmd->copy_img_to_buf.dst = 0;
        cmd->copy_img_to_buf.regions = 0;
        cmd->copy_img_to_buf.region_count = 0;
        break;
    case VK_REORDER_CMD_IMPORT_AHB:
        cmd->import_ahb.pipeline = 0;
        cmd->import_ahb.src_image = 0;
        cmd->import_ahb.dst_buffer = 0;
        cmd->import_ahb.dst_offset = 0;
        cmd->import_ahb.dst_size = 0;
        break;
    case VK_REORDER_CMD_BARRIER_FENCE:
        cmd->fence.query = 0;
        break;
    case VK_REORDER_CMD_HOST_READ_SYNC:
    default:
        break;
    }

    commands_.push_back(cmd);
    return cmd;
}

void VkCommandReorderer::capture_initial_buffer_state(VkBuffer buffer,
                                                      uint64_t offset,
                                                      uint64_t size,
                                                      VkAccessFlags init_access,
                                                      VkPipelineStageFlags init_stage)
{
    if (buffer == 0 || size == 0)
        return;

    const ByteRange r = make_clamped_buffer_range(offset, size);
    BufferStateNode& node = buf_init_state_.get_or_create(vk_handle_to_u64(buffer));
    node.seed_initial(r, init_access, init_stage);
}

void VkCommandReorderer::build_plan(std::vector<VkReorderCmd*>& out_cmds,
                                    std::vector<VkReorderLayerPlan>& out_layers,
                                    std::vector<VkBarrierBatch>& out_batches,
                                    std::vector<VkBufferMemoryBarrier>& out_buf_barriers,
                                    std::vector<VkImageMemoryBarrier>& out_img_barriers,
                                    std::vector<ImageState>& out_final_image_states,
                                    VkCommandReorderStats* out_stats)
{
    const double t_begin_ms = out_stats ? get_current_time() : 0.0;

    out_cmds.clear();
    out_layers.clear();
    out_batches.clear();
    out_buf_barriers.clear();
    out_img_barriers.clear();
    out_final_image_states.clear();

#if !NCNN_SIMPLESTL
    out_cmds.reserve(commands_.size());
#endif

    buf_track_.clear();
    img_track_.clear();
    for (size_t i = 0; i < layers_.size(); i++)
    {
        layers_[i].cmds.clear();
        layers_[i].workgroups = 0;
    }
    layers_.clear();

    int32_t min_fence_layer = 0;
    int32_t max_layer = -1;

    // Step 1: two-pass hazard resolution scheduling
    for (size_t idx = 0; idx < commands_.size(); idx++)
    {
        VkReorderCmd* cmd = commands_[idx];
        int32_t target_layer = 0;

        if (mode_ == VK_CMD_REORDER_PASSTHROUGH)
        {
            target_layer = (int32_t)idx;
        }
        else if (cmd->kind == VK_REORDER_CMD_BARRIER_FENCE)
        {
            target_layer = max_layer + 1;
            min_fence_layer = target_layer + 1;
        }
        else
        {
            int32_t target = min_fence_layer;

            // Pass 1: read-only hazard query
            if (cmd->buffer_accesses)
            {
                for (uint32_t ai = 0; ai < cmd->buffer_access_count; ai++)
                {
                    const VkReorderBufferAccess& ba = cmd->buffer_accesses[ai];
                    if (ba.size == 0 || ba.buffer == 0)
                        continue;
                    if (ba.offset > UINT64_MAX - ba.size)
                    {
                        if (max_layer + 1 > target)
                            target = max_layer + 1;
                        continue;
                    }
                    ByteRange r(ba.offset, ba.offset + ba.size);
                    const BufferTrackNode* node = buf_track_.find(vk_handle_to_u64(ba.buffer));
                    if (node)
                    {
                        int32_t wl = node->get_max_write_layer(r) + 1;
                        if (wl > target)
                            target = wl;
                        if (ba.is_write)
                        {
                            int32_t rl = node->get_max_read_layer(r) + 1;
                            if (rl > target)
                                target = rl;
                        }
                    }
                }
            }

            if (cmd->image_accesses)
            {
                for (uint32_t ai = 0; ai < cmd->image_access_count; ai++)
                {
                    const VkReorderImageAccess& ia = cmd->image_accesses[ai];
                    if (ia.image == 0)
                        continue;
                    const ImageTrackNode* node = img_track_.find(vk_handle_to_u64(ia.image));
                    if (node)
                    {
                        const bool exclusive = ia.is_write || ia.discard_old_layout;
                        if (exclusive)
                        {
                            int32_t dep = node->write_layer > node->read_layer ? node->write_layer : node->read_layer;
                            if (dep + 1 > target)
                                target = dep + 1;
                        }
                        else
                        {
                            if (node->read_layer > node->write_layer && node->last_read_layout != ia.req_layout)
                            {
                                if (node->read_layer + 1 > target)
                                    target = node->read_layer + 1;
                            }
                            else
                            {
                                if (node->write_layer + 1 > target)
                                    target = node->write_layer + 1;
                            }
                        }
                    }
                }
            }

            if (cmd->kind == VK_REORDER_CMD_DISPATCH && cmd->workgroup_count > 0 && max_layer_workgroups_ > 0)
            {
                while (target >= 0 && (size_t)target < layers_.size())
                {
                    uint64_t bucket_wg = layers_[(size_t)target].workgroups;
                    if (bucket_wg == 0)
                        break;
                    if (bucket_wg <= max_layer_workgroups_ && cmd->workgroup_count <= max_layer_workgroups_ - bucket_wg)
                        break;
                    target++;
                }
            }

            target_layer = target;

            // Pass 2a: commit buffer accesses (all reads first, then all writes)
            if (cmd->buffer_accesses)
            {
                for (int pass = 0; pass < 2; pass++)
                {
                    const bool want_write = (pass == 1);
                    for (uint32_t ai = 0; ai < cmd->buffer_access_count; ai++)
                    {
                        const VkReorderBufferAccess& ba = cmd->buffer_accesses[ai];
                        if (ba.is_write != want_write)
                            continue;
                        if (ba.size == 0 || ba.buffer == 0)
                            continue;
                        ByteRange r;
                        if (ba.offset > UINT64_MAX - ba.size)
                            r = ByteRange(ba.offset, UINT64_MAX);
                        else
                            r = ByteRange(ba.offset, ba.offset + ba.size);
                        BufferTrackNode& node = buf_track_.get_or_create(vk_handle_to_u64(ba.buffer));
                        node.record_access(r, target_layer, want_write);
                    }
                }
            }

            // Pass 2b: commit image accesses
            if (cmd->image_accesses)
            {
                for (uint32_t ai = 0; ai < cmd->image_access_count; ai++)
                {
                    const VkReorderImageAccess& ia = cmd->image_accesses[ai];
                    if (ia.image == 0)
                        continue;
                    ImageTrackNode& node = img_track_.get_or_create(vk_handle_to_u64(ia.image));
                    const bool exclusive = ia.is_write || ia.discard_old_layout;
                    if (exclusive)
                    {
                        node.write_layer = target_layer;
                        node.last_read_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                    }
                    else
                    {
                        if (node.read_layer > node.write_layer && node.last_read_layout != ia.req_layout)
                        {
                            node.write_layer = target_layer - 1;
                        }
                        if (target_layer > node.read_layer)
                            node.read_layer = target_layer;
                        node.last_read_layout = ia.req_layout;
                    }
                }
            }
        }

        if ((int32_t)layers_.size() <= target_layer)
            layers_.resize((size_t)target_layer + 1);

        cmd->layer = (uint32_t)target_layer;
        layers_[(size_t)target_layer].cmds.push_back(cmd);
        layers_[(size_t)target_layer].workgroups += cmd->workgroup_count;
        if (target_layer > max_layer)
            max_layer = target_layer;
    }

    // Step 2: per-layer barrier emission & layer-internal secondary clustering
    buf_state_.clear();
    img_state_.clear();
    for (uint32_t i = 0; i < buf_init_state_.capacity_; i++)
    {
        if (buf_init_state_.slots_[i].gen == buf_init_state_.gen_)
        {
            buf_state_.get_or_create(buf_init_state_.slots_[i].key) = buf_init_state_.slots_[i].value;
        }
    }
    for (size_t idx = 0; idx < commands_.size(); idx++)
    {
        const VkReorderCmd* cmd = commands_[idx];
        if (cmd->kind == VK_REORDER_CMD_BARRIER_FENCE || !cmd->buffer_accesses)
            continue;
        for (uint32_t ai = 0; ai < cmd->buffer_access_count; ai++)
        {
            const VkReorderBufferAccess& ba = cmd->buffer_accesses[ai];
            if (ba.size == 0 || ba.buffer == 0)
                continue;
            const ByteRange r = make_clamped_buffer_range(ba.offset, ba.size);
            BufferStateNode& state_node = buf_state_.get_or_create(vk_handle_to_u64(ba.buffer));
            state_node.seed_initial(r, ba.init_access, ba.init_stage);
        }
    }
    uint64_t war_zero_flush_count = 0;

    std::vector<VkBufferBarrierEmission> layer_buf_barriers;
    std::vector<VkImageBarrierEmission> layer_img_barriers;
    std::vector<StagePair> layer_pairs;

    uint32_t max_layer_width = 0;

    for (size_t layer_index = 0; layer_index < layers_.size(); layer_index++)
    {
        std::vector<VkReorderCmd*>& layer_cmds = layers_[layer_index].cmds;
        if (layer_cmds.empty())
            continue;

        const uint32_t layer_batch_offset = (uint32_t)out_batches.size();
        layer_buf_barriers.clear();
        layer_img_barriers.clear();
        layer_pairs.clear();

        for (size_t ci = 0; ci < layer_cmds.size(); ci++)
        {
            VkReorderCmd* cmd = layer_cmds[ci];
            if (cmd->kind == VK_REORDER_CMD_BARRIER_FENCE)
                continue;

            // transition buffer accesses; if a single command has overlapping accesses
            // involving a write on the same buffer, merge them first to avoid spurious
            // intra-command self-barriers and preserve pre-layer WAW/RAW dependencies
            if (cmd->buffer_accesses)
            {
                if (!cmd_has_overlapping_write_access(cmd))
                {
                    for (uint32_t ai = 0; ai < cmd->buffer_access_count; ai++)
                    {
                        const VkReorderBufferAccess& ba = cmd->buffer_accesses[ai];
                        if (ba.size == 0 || ba.buffer == 0)
                            continue;
                        const ByteRange r = make_clamped_buffer_range(ba.offset, ba.size);
                        BufferStateNode& state_node = buf_state_.get_or_create(vk_handle_to_u64(ba.buffer));
                        state_node.transition(r, ba.init_access, ba.init_stage, ba.dst_access, ba.dst_stage, ba.is_write,
                                              layer_buf_barriers, war_zero_flush_count, ba.buffer);
                    }
                }
                else
                {
                    for (uint32_t ai = 0; ai < cmd->buffer_access_count; ai++)
                    {
                        const VkReorderBufferAccess& first = cmd->buffer_accesses[ai];
                        if (first.size == 0 || first.buffer == 0)
                            continue;
                        bool seen = false;
                        for (uint32_t prev = 0; prev < ai; prev++)
                        {
                            if (cmd->buffer_accesses[prev].buffer == first.buffer && cmd->buffer_accesses[prev].size != 0)
                            {
                                seen = true;
                                break;
                            }
                        }
                        if (seen)
                            continue;

                        SmallRangeVec<MergedCmdBufferAccess> merged;
                        for (uint32_t bi = ai; bi < cmd->buffer_access_count; bi++)
                        {
                            const VkReorderBufferAccess& ba = cmd->buffer_accesses[bi];
                            if (ba.size == 0 || ba.buffer != first.buffer)
                                continue;
                            merge_cmd_buffer_access(merged, make_clamped_buffer_range(ba.offset, ba.size), ba);
                        }

                        BufferStateNode& state_node = buf_state_.get_or_create(vk_handle_to_u64(first.buffer));
                        for (uint32_t mi = 0; mi < merged.size(); mi++)
                        {
                            const SmallRangeVec<MergedCmdBufferAccess>::Entry& e = merged[mi];
                            state_node.transition(e.range, e.value.init_access, e.value.init_stage,
                                                  e.value.dst_access, e.value.dst_stage, e.value.is_write,
                                                  layer_buf_barriers, war_zero_flush_count, first.buffer);
                        }
                    }
                }
            }

            if (cmd->image_accesses)
            {
                for (uint32_t ai = 0; ai < cmd->image_access_count; ai++)
                {
                    const VkReorderImageAccess& ia = cmd->image_accesses[ai];
                    if (ia.image == 0)
                        continue;
                    ImageState& image_state = img_state_.get_or_create(vk_handle_to_u64(ia.image));
                    transition_image_state(image_state, ia, layer_img_barriers, war_zero_flush_count);
                }
            }
        }

        // Resolve descriptor image layouts for this layer after its state transitions
        for (size_t ci = 0; ci < layer_cmds.size(); ci++)
        {
            VkReorderCmd* cmd = layer_cmds[ci];
            if (cmd->kind != VK_REORDER_CMD_DISPATCH)
                continue;
            if (!cmd->dispatch.desc_images)
                continue;
            for (uint32_t di = 0; di < cmd->dispatch.desc_image_count; di++)
            {
                VkReorderDescImage& desc = cmd->dispatch.desc_images[di];
                if (desc.is_dummy || desc.image_mem == 0)
                {
                    desc.resolved_layout = desc.fallback_layout;
                    continue;
                }
                const uint64_t image_key = vk_handle_to_u64(desc.image_mem->image);
                const ImageState* st = img_state_.find(image_key);
                desc.resolved_layout = st ? st->cur_layout : desc.fallback_layout;
            }
        }

        // Bucket barriers: isolate HOST_BIT stages; merge device-only barriers sharing dst_stage
        for (size_t bi = 0; bi < layer_buf_barriers.size(); bi++)
            add_or_merge_stage_pair(layer_pairs, layer_buf_barriers[bi].src_stage, layer_buf_barriers[bi].dst_stage);
        for (size_t bi = 0; bi < layer_img_barriers.size(); bi++)
            add_or_merge_stage_pair(layer_pairs, layer_img_barriers[bi].src_stage, layer_img_barriers[bi].dst_stage);

        for (size_t pi = 0; pi < layer_pairs.size(); pi++)
        {
            const StagePair& sp = layer_pairs[pi];
            const bool pair_is_host = ((sp.src | sp.dst) & VK_PIPELINE_STAGE_HOST_BIT) != 0;

            const uint32_t buf_offset = (uint32_t)out_buf_barriers.size();
            for (size_t bi = 0; bi < layer_buf_barriers.size(); bi++)
            {
                const VkBufferBarrierEmission& em = layer_buf_barriers[bi];
                const bool em_is_host = ((em.src_stage | em.dst_stage) & VK_PIPELINE_STAGE_HOST_BIT) != 0;
                if (em_is_host == pair_is_host && em.dst_stage == sp.dst && (!pair_is_host || em.src_stage == sp.src))
                    out_buf_barriers.push_back(em.barrier);
            }
            const uint32_t buf_count = (uint32_t)out_buf_barriers.size() - buf_offset;

            const uint32_t img_offset = (uint32_t)out_img_barriers.size();
            for (size_t bi = 0; bi < layer_img_barriers.size(); bi++)
            {
                const VkImageBarrierEmission& em = layer_img_barriers[bi];
                const bool em_is_host = ((em.src_stage | em.dst_stage) & VK_PIPELINE_STAGE_HOST_BIT) != 0;
                if (em_is_host == pair_is_host && em.dst_stage == sp.dst && (!pair_is_host || em.src_stage == sp.src))
                    out_img_barriers.push_back(em.barrier);
            }
            const uint32_t img_count = (uint32_t)out_img_barriers.size() - img_offset;

            if (buf_count > 0 || img_count > 0)
            {
                VkBarrierBatch batch;
                batch.src_stage = sp.src;
                batch.dst_stage = sp.dst;
                batch.buffer_offset = buf_offset;
                batch.buffer_count = buf_count;
                batch.image_offset = img_offset;
                batch.image_count = img_count;
                out_batches.push_back(batch);
            }
        }

        if (mode_ == VK_CMD_REORDER_FULL && layer_cmds.size() > 1)
        {
            stable_sort_cmds(layer_cmds);
        }

        VkReorderLayerPlan layer_plan;
        layer_plan.cmd_offset = (uint32_t)out_cmds.size();
        layer_plan.cmd_count = (uint32_t)layer_cmds.size();
        layer_plan.barrier_batch_offset = layer_batch_offset;
        layer_plan.barrier_batch_count = (uint32_t)out_batches.size() - layer_batch_offset;
        out_layers.push_back(layer_plan);

        for (size_t ci = 0; ci < layer_cmds.size(); ci++)
            out_cmds.push_back(layer_cmds[ci]);

        if (layer_plan.cmd_count > max_layer_width)
            max_layer_width = layer_plan.cmd_count;
    }

    for (uint32_t i = 0; i < img_state_.capacity_; i++)
    {
        if (img_state_.slots_[i].gen == img_state_.gen_)
            out_final_image_states.push_back(img_state_.slots_[i].value);
    }

    if (out_stats)
    {
        uint32_t dispatch_count = 0;
        uint32_t copy_count = 0;
        for (size_t i = 0; i < out_cmds.size(); i++)
        {
            const VkReorderCmdKind kind = out_cmds[i]->kind;
            if (kind == VK_REORDER_CMD_DISPATCH)
                dispatch_count++;
            else if (is_copy_cmd_kind(kind))
                copy_count++;
        }

        out_stats->cmd_count = (uint32_t)out_cmds.size();
        out_stats->layer_count = (uint32_t)out_layers.size();
        out_stats->barrier_batch_count = (uint32_t)out_batches.size();
        out_stats->buffer_barrier_count = (uint32_t)out_buf_barriers.size();
        out_stats->image_barrier_count = (uint32_t)out_img_barriers.size();
        out_stats->war_zero_flush_count = (uint32_t)(war_zero_flush_count > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : war_zero_flush_count);
        out_stats->dispatch_count = dispatch_count;
        out_stats->copy_count = copy_count;
        out_stats->max_layer_width = max_layer_width;
        const double t_end_ms = get_current_time();
        out_stats->reorder_time_us = (t_end_ms - t_begin_ms) * 1000.0;
    }
}

} // namespace ncnn

#endif // NCNN_VULKAN
