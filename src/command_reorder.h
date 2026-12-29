// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_COMMAND_REORDER_H
#define NCNN_COMMAND_REORDER_H

#include "platform.h"

#if NCNN_VULKAN

#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace ncnn {

class ShaderInfo;
class VkImageMemory;

enum VkCommandReorderMode
{
    VK_CMD_REORDER_LEGACY = 0,
    VK_CMD_REORDER_PASSTHROUGH = 1,
    VK_CMD_REORDER_FULL = 2
};

NCNN_EXPORT bool is_command_reorder_disabled_by_env();
NCNN_EXPORT bool is_command_reorder_passthrough_by_env();
NCNN_EXPORT bool is_command_reorder_default_enabled_by_env();
NCNN_EXPORT bool is_command_reorder_stats_enabled_by_env();

template<typename T>
inline uint64_t vk_handle_to_u64(T h)
{
    uint64_t v = 0;
    memcpy(&v, &h, sizeof(h));
    return v;
}

class NCNN_EXPORT VkCommandArena
{
public:
    VkCommandArena();
    ~VkCommandArena();

    void reset();
    void clear_memory();

    void* alloc_bytes(size_t size, size_t align = 8);

    template<typename T>
    T* alloc_array(size_t count)
    {
        if (count == 0)
            return 0;
        size_t align = (sizeof(T) % 16 == 0) ? 16 : 8;
        return (T*)alloc_bytes(count * sizeof(T), align);
    }

public:
    std::vector<uint8_t*> chunks;
    std::vector<size_t> chunk_sizes;
    size_t default_chunk_size;
    size_t chunk_index;
    size_t cursor;

private:
    VkCommandArena(const VkCommandArena&);
    VkCommandArena& operator=(const VkCommandArena&);
};

struct ByteRange
{
    uint64_t min;
    uint64_t max;

    ByteRange()
        : min(0), max(0)
    {
    }
    ByteRange(uint64_t _min, uint64_t _max)
        : min(_min), max(_max)
    {
    }

    bool empty() const
    {
        return min >= max;
    }
    bool collide(const ByteRange& r) const
    {
        return min < r.max && r.min < max;
    }
    bool contains(const ByteRange& r) const
    {
        return min <= r.min && r.max <= max;
    }
    bool operator==(const ByteRange& r) const
    {
        return min == r.min && max == r.max;
    }
    bool operator!=(const ByteRange& r) const
    {
        return !(*this == r);
    }
};

struct AccessLayerView
{
    int32_t read_layer;
    int32_t write_layer;

    AccessLayerView()
        : read_layer(-1), write_layer(-1)
    {
    }
    AccessLayerView(int32_t r, int32_t w)
        : read_layer(r), write_layer(w)
    {
    }

    bool operator==(const AccessLayerView& other) const
    {
        return read_layer == other.read_layer && write_layer == other.write_layer;
    }
    bool operator!=(const AccessLayerView& other) const
    {
        return !(*this == other);
    }
};

template<typename Value>
class SmallRangeVec
{
public:
    struct Entry
    {
        ByteRange range;
        Value value;

        Entry()
            : range(), value()
        {
        }
        Entry(const ByteRange& r, const Value& v)
            : range(r), value(v)
        {
        }
    };

    SmallRangeVec()
        : heap_buf(0), count_(0), capacity_(2)
    {
    }

    ~SmallRangeVec()
    {
        delete[] heap_buf;
    }

    SmallRangeVec(const SmallRangeVec& other)
        : heap_buf(0), count_(0), capacity_(2)
    {
        if (other.count_ > 2)
        {
            heap_buf = new Entry[other.count_];
            capacity_ = other.count_;
        }
        const Entry* src = other.data();
        Entry* dst = data();
        for (uint32_t i = 0; i < other.count_; i++)
            dst[i] = src[i];
        count_ = other.count_;
    }

    SmallRangeVec& operator=(const SmallRangeVec& other)
    {
        if (this == &other)
            return *this;

        if (other.count_ > capacity_)
        {
            Entry* new_heap = new Entry[other.count_];
            const Entry* src = other.data();
            for (uint32_t i = 0; i < other.count_; i++)
                new_heap[i] = src[i];
            delete[] heap_buf;
            heap_buf = new_heap;
            capacity_ = other.count_;
            count_ = other.count_;
            return *this;
        }

        const Entry* src = other.data();
        Entry* dst = data();
        for (uint32_t i = 0; i < other.count_; i++)
            dst[i] = src[i];
        for (uint32_t i = other.count_; i < count_; i++)
            dst[i] = Entry();
        count_ = other.count_;
        return *this;
    }

    void swap(SmallRangeVec& other)
    {
        if (this == &other)
            return;

        for (uint32_t i = 0; i < 2; i++)
        {
            Entry tmp = inline_buf[i];
            inline_buf[i] = other.inline_buf[i];
            other.inline_buf[i] = tmp;
        }
        Entry* tmp_heap = heap_buf;
        heap_buf = other.heap_buf;
        other.heap_buf = tmp_heap;

        uint32_t tmp_count = count_;
        count_ = other.count_;
        other.count_ = tmp_count;

        uint32_t tmp_cap = capacity_;
        capacity_ = other.capacity_;
        other.capacity_ = tmp_cap;
    }

    uint32_t size() const
    {
        return count_;
    }
    bool empty() const
    {
        return count_ == 0;
    }

    void clear()
    {
        Entry* p = data();
        for (uint32_t i = 0; i < count_; i++)
            p[i] = Entry();
        count_ = 0;
    }

    void reserve(uint32_t new_capacity)
    {
        if (new_capacity <= capacity_)
            return;

        Entry* new_heap = new Entry[new_capacity];
        Entry* cur = data();
        for (uint32_t i = 0; i < count_; i++)
            new_heap[i] = cur[i];

        delete[] heap_buf;
        heap_buf = new_heap;
        capacity_ = new_capacity;
    }

    Entry& operator[](uint32_t idx)
    {
        return data()[idx];
    }
    const Entry& operator[](uint32_t idx) const
    {
        return data()[idx];
    }

    Entry* begin()
    {
        return data();
    }
    Entry* end()
    {
        return data() + count_;
    }
    const Entry* begin() const
    {
        return data();
    }
    const Entry* end() const
    {
        return data() + count_;
    }

    void insert(uint32_t idx, const Entry& e)
    {
        if (idx > count_)
            idx = count_;
        if (count_ == capacity_)
        {
            uint32_t new_capacity = capacity_ < 4 ? 4 : capacity_ * 2;
            reserve(new_capacity);
        }

        Entry* p = data();
        for (uint32_t i = count_; i > idx; i--)
            p[i] = p[i - 1];
        p[idx] = e;
        count_++;
    }

    void push_back(const Entry& e)
    {
        insert(count_, e);
    }

    void erase(uint32_t idx, uint32_t n = 1)
    {
        if (idx >= count_ || n == 0)
            return;
        if (n > count_ - idx)
            n = count_ - idx;

        Entry* p = data();
        for (uint32_t i = idx; i + n < count_; i++)
            p[i] = p[i + n];
        for (uint32_t i = count_ - n; i < count_; i++)
            p[i] = Entry();
        count_ -= n;
    }

    void replace_range(uint32_t lo, uint32_t hi, const Entry* items, uint32_t item_count)
    {
        if (lo > count_)
            lo = count_;
        if (hi > count_)
            hi = count_;
        if (lo > hi)
            lo = hi;

        uint32_t old_seg = hi - lo;
        uint32_t new_count = count_ - old_seg + item_count;
        if (new_count > capacity_)
            reserve(new_count);

        Entry* p = data();
        if (item_count > old_seg)
        {
            uint32_t delta = item_count - old_seg;
            for (uint32_t i = count_; i > hi; i--)
                p[i - 1 + delta] = p[i - 1];
        }
        else if (item_count < old_seg)
        {
            uint32_t delta = old_seg - item_count;
            for (uint32_t i = hi; i < count_; i++)
                p[i - delta] = p[i];
            for (uint32_t i = new_count; i < count_; i++)
                p[i] = Entry();
        }

        for (uint32_t i = 0; i < item_count; i++)
            p[lo + i] = items[i];
        count_ = new_count;
    }

    uint32_t find_first_collide(const ByteRange& r) const
    {
        uint32_t lo = 0;
        uint32_t hi = count_;
        while (lo < hi)
        {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (data()[mid].range.max <= r.min)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    Entry* data()
    {
        return heap_buf ? heap_buf : inline_buf;
    }
    const Entry* data() const
    {
        return heap_buf ? heap_buf : inline_buf;
    }

public:
    Entry inline_buf[2];
    Entry* heap_buf;
    uint32_t count_;
    uint32_t capacity_;
};

struct BufferTrackNode;
struct BufferStateNode;

template<typename T>
inline void reorder_swap_value(T& a, T& b)
{
    T tmp = a;
    a = b;
    b = tmp;
}

inline void reorder_swap_value(BufferTrackNode& a, BufferTrackNode& b);
inline void reorder_swap_value(BufferStateNode& a, BufferStateNode& b);

template<typename T>
inline void reorder_reset_value(T& a)
{
    a = T();
}

inline void reorder_reset_value(BufferTrackNode& a);
inline void reorder_reset_value(BufferStateNode& a);

template<typename T>
class FlatHandleMap
{
public:
    struct Slot
    {
        uint64_t key;
        uint32_t gen;
        T value;

        Slot()
            : key(0), gen(0), value()
        {
        }
    };

    FlatHandleMap()
        : slots_(new Slot[64]), capacity_(64), count_(0), gen_(1)
    {
    }

    ~FlatHandleMap()
    {
        delete[] slots_;
    }

    T* find(uint64_t key)
    {
        if (count_ == 0)
            return 0;
        uint32_t mask = capacity_ - 1;
        uint32_t idx = (uint32_t)(mix_key(key) & mask);
        while (slots_[idx].gen == gen_)
        {
            if (slots_[idx].key == key)
                return &slots_[idx].value;
            idx = (idx + 1) & mask;
        }
        return 0;
    }

    const T* find(uint64_t key) const
    {
        if (count_ == 0)
            return 0;
        uint32_t mask = capacity_ - 1;
        uint32_t idx = (uint32_t)(mix_key(key) & mask);
        while (slots_[idx].gen == gen_)
        {
            if (slots_[idx].key == key)
                return &slots_[idx].value;
            idx = (idx + 1) & mask;
        }
        return 0;
    }

    T& get_or_create(uint64_t key)
    {
        uint32_t mask = capacity_ - 1;
        uint32_t idx = (uint32_t)(mix_key(key) & mask);
        while (slots_[idx].gen == gen_)
        {
            if (slots_[idx].key == key)
                return slots_[idx].value;
            idx = (idx + 1) & mask;
        }

        if ((uint64_t)(count_ + 1) * 10 > (uint64_t)capacity_ * 7)
        {
            rehash(capacity_ * 2);
            mask = capacity_ - 1;
            idx = (uint32_t)(mix_key(key) & mask);
            while (slots_[idx].gen == gen_)
            {
                if (slots_[idx].key == key)
                    return slots_[idx].value;
                idx = (idx + 1) & mask;
            }
        }

        Slot& s = slots_[idx];
        s.key = key;
        s.gen = gen_;
        reorder_reset_value(s.value);
        count_++;
        return s.value;
    }

    void clear()
    {
        count_ = 0;
        gen_++;
        if (gen_ == 0)
        {
            for (uint32_t i = 0; i < capacity_; i++)
                slots_[i].gen = 0;
            gen_ = 1;
        }
    }

    template<typename Fn>
    void for_each_live(Fn& fn)
    {
        for (uint32_t i = 0; i < capacity_; i++)
        {
            if (slots_[i].gen == gen_)
                fn(slots_[i].key, slots_[i].value);
        }
    }

    template<typename Fn>
    void for_each_live(Fn& fn) const
    {
        for (uint32_t i = 0; i < capacity_; i++)
        {
            if (slots_[i].gen == gen_)
                fn(slots_[i].key, slots_[i].value);
        }
    }

    void rehash(uint32_t new_capacity)
    {
        Slot* new_slots = new Slot[new_capacity];
        uint32_t new_mask = new_capacity - 1;
        for (uint32_t i = 0; i < capacity_; i++)
        {
            if (slots_[i].gen != gen_)
                continue;
            uint32_t idx = (uint32_t)(mix_key(slots_[i].key) & new_mask);
            while (new_slots[idx].gen == gen_)
                idx = (idx + 1) & new_mask;
            new_slots[idx].key = slots_[i].key;
            new_slots[idx].gen = gen_;
            reorder_swap_value(new_slots[idx].value, slots_[i].value);
        }
        delete[] slots_;
        slots_ = new_slots;
        capacity_ = new_capacity;
    }

    static uint64_t mix_key(uint64_t k)
    {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebULL;
        k ^= k >> 31;
        return k;
    }

public:
    Slot* slots_;
    uint32_t capacity_;
    uint32_t count_;
    uint32_t gen_;

private:
    FlatHandleMap(const FlatHandleMap&);
    FlatHandleMap& operator=(const FlatHandleMap&);
};

struct NCNN_EXPORT BufferTrackNode
{
    AccessLayerView max_view;
    ByteRange read_bbox;
    ByteRange write_bbox;
    SmallRangeVec<AccessLayerView> views;

    BufferTrackNode()
        : max_view(), read_bbox(), write_bbox(), views()
    {
    }

    void reset();

    void swap(BufferTrackNode& other)
    {
        AccessLayerView tmp_view = max_view;
        max_view = other.max_view;
        other.max_view = tmp_view;

        ByteRange tmp_r = read_bbox;
        read_bbox = other.read_bbox;
        other.read_bbox = tmp_r;

        ByteRange tmp_w = write_bbox;
        write_bbox = other.write_bbox;
        other.write_bbox = tmp_w;

        views.swap(other.views);
    }

    int32_t get_max_write_layer(const ByteRange& r) const;
    int32_t get_max_read_layer(const ByteRange& r) const;

    void record_access(const ByteRange& r, int32_t layer, bool is_write);
};

struct NCNN_EXPORT ImageTrackNode
{
    int32_t read_layer;
    int32_t write_layer;
    VkImageLayout last_read_layout;

    ImageTrackNode()
        : read_layer(-1), write_layer(-1), last_read_layout(VK_IMAGE_LAYOUT_UNDEFINED)
    {
    }

    void reset();
};

static const VkAccessFlags VK_CMD_ALL_WRITE_ACCESS_BITS = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

struct BufferStateValue
{
    VkAccessFlags write_access;
    VkPipelineStageFlags write_stage;
    VkAccessFlags read_access;
    VkPipelineStageFlags read_stage;
    bool write_made_available;

    BufferStateValue()
        : write_access(0), write_stage(0), read_access(0), read_stage(0), write_made_available(false)
    {
    }

    bool operator==(const BufferStateValue& other) const
    {
        return write_access == other.write_access
               && write_stage == other.write_stage
               && read_access == other.read_access
               && read_stage == other.read_stage
               && write_made_available == other.write_made_available;
    }

    bool operator!=(const BufferStateValue& other) const
    {
        return !(*this == other);
    }
};

struct VkBufferBarrierEmission
{
    VkBufferMemoryBarrier barrier;
    VkPipelineStageFlags src_stage;
    VkPipelineStageFlags dst_stage;
};

struct NCNN_EXPORT BufferStateNode
{
    SmallRangeVec<BufferStateValue> views;

    BufferStateNode()
        : views()
    {
    }

    void reset();

    void swap(BufferStateNode& other)
    {
        views.swap(other.views);
    }

    void seed_initial(const ByteRange& r,
                      VkAccessFlags init_access,
                      VkPipelineStageFlags init_stage);

    void transition(const ByteRange& r,
                    VkAccessFlags init_access,
                    VkPipelineStageFlags init_stage,
                    VkAccessFlags dst_access,
                    VkPipelineStageFlags dst_stage,
                    bool is_write,
                    std::vector<VkBufferBarrierEmission>& out_barriers,
                    uint64_t& war_zero_flush_count,
                    VkBuffer buffer);
};

inline void reorder_swap_value(BufferTrackNode& a, BufferTrackNode& b)
{
    a.swap(b);
}

inline void reorder_swap_value(BufferStateNode& a, BufferStateNode& b)
{
    a.swap(b);
}

inline void reorder_reset_value(BufferTrackNode& a)
{
    a.reset();
}

inline void reorder_reset_value(BufferStateNode& a)
{
    a.reset();
}

struct ImageState
{
    VkImageMemory* image_mem;
    VkImage image;
    VkAccessFlags cur_access;
    VkPipelineStageFlags cur_stage;
    VkImageLayout cur_layout;
    bool initialized;

    ImageState()
        : image_mem(0), image(0), cur_access(0), cur_stage(0), cur_layout(VK_IMAGE_LAYOUT_UNDEFINED), initialized(false)
    {
    }
};

enum VkReorderCmdKind
{
    VK_REORDER_CMD_DISPATCH = 0,
    VK_REORDER_CMD_COPY_BUFFER = 1,
    VK_REORDER_CMD_COPY_IMAGE = 2,
    VK_REORDER_CMD_COPY_BUF_TO_IMG = 3,
    VK_REORDER_CMD_COPY_IMG_TO_BUF = 4,
    VK_REORDER_CMD_HOST_READ_SYNC = 5,
    VK_REORDER_CMD_IMPORT_AHB = 6,
    VK_REORDER_CMD_BARRIER_FENCE = 7
};

struct VkReorderBufferAccess
{
    VkBuffer buffer;
    uint64_t offset;
    uint64_t size;
    VkAccessFlags init_access;
    VkPipelineStageFlags init_stage;
    VkAccessFlags dst_access;
    VkPipelineStageFlags dst_stage;
    bool is_write;
};

struct VkReorderImageAccess
{
    VkImageMemory* image_mem;
    VkImage image;
    VkImageLayout req_layout;
    VkAccessFlags init_access;
    VkPipelineStageFlags init_stage;
    VkImageLayout init_layout;
    VkAccessFlags dst_access;
    VkPipelineStageFlags dst_stage;
    bool is_write;
    bool discard_old_layout;
};

struct VkReorderDescBuffer
{
    VkBuffer buffer;
    uint64_t offset;
    uint64_t size;
    bool is_dummy;
};

struct VkReorderDescImage
{
    VkImageMemory* image_mem;
    VkImageView image_view;
    VkImageLayout fallback_layout;
    bool is_dummy;
    bool is_readonly_sampler;
    VkImageLayout resolved_layout;
};

struct VkReorderDispatchPayload
{
    VkPipeline vk_pipeline;
    VkPipelineLayout vk_pipeline_layout;
    VkDescriptorSetLayout descriptorset_layout;
    VkDescriptorUpdateTemplateKHR descriptor_update_template;
    const ShaderInfo* shader_info;
    VkReorderDescBuffer* desc_buffers;
    uint32_t desc_buffer_count;
    VkReorderDescImage* desc_images;
    uint32_t desc_image_count;
    const void* base_constants;
    uint32_t base_constant_count;
    uint32_t group_count_x;
    uint32_t group_count_y;
    uint32_t group_count_z;
    uint32_t max_group_count_x;
    uint32_t max_group_count_y;
    uint32_t max_group_count_z;
};

struct VkReorderCopyBufferPayload
{
    VkBuffer src;
    VkBuffer dst;
    const VkBufferCopy* regions;
    uint32_t region_count;
};

struct VkReorderCopyImagePayload
{
    VkImage src;
    VkImage dst;
    const VkImageCopy* regions;
    uint32_t region_count;
};

struct VkReorderCopyBufToImgPayload
{
    VkBuffer src;
    VkImage dst;
    const VkBufferImageCopy* regions;
    uint32_t region_count;
};

struct VkReorderCopyImgToBufPayload
{
    VkImage src;
    VkBuffer dst;
    const VkBufferImageCopy* regions;
    uint32_t region_count;
};

struct VkReorderImportAhbPayload
{
    const void* pipeline;
    VkImageMemory* src_image;
    VkBuffer dst_buffer;
    uint64_t dst_offset;
    uint64_t dst_size;
};

struct VkReorderFencePayload
{
    uint32_t query;
};

struct VkReorderCmd
{
    VkReorderCmdKind kind;
    uint32_t layer;
    uint32_t submit_order;
    uint64_t workgroup_count;
    VkReorderBufferAccess* buffer_accesses;
    uint32_t buffer_access_count;
    VkReorderImageAccess* image_accesses;
    uint32_t image_access_count;

    union
    {
        VkReorderDispatchPayload dispatch;
        VkReorderCopyBufferPayload copy_buffer;
        VkReorderCopyImagePayload copy_image;
        VkReorderCopyBufToImgPayload copy_buf_to_img;
        VkReorderCopyImgToBufPayload copy_img_to_buf;
        VkReorderImportAhbPayload import_ahb;
        VkReorderFencePayload fence;
    };
};

struct VkCommandReorderStats
{
    uint32_t cmd_count;
    uint32_t layer_count;
    uint32_t barrier_batch_count;
    uint32_t buffer_barrier_count;
    uint32_t image_barrier_count;
    uint32_t war_zero_flush_count;
    uint32_t dispatch_count;
    uint32_t copy_count;
    uint32_t max_layer_width;
    double reorder_time_us;
};

struct VkBarrierBatch
{
    VkPipelineStageFlags src_stage;
    VkPipelineStageFlags dst_stage;
    uint32_t buffer_offset;
    uint32_t buffer_count;
    uint32_t image_offset;
    uint32_t image_count;
};

struct VkReorderLayerPlan
{
    uint32_t cmd_offset;
    uint32_t cmd_count;
    uint32_t barrier_batch_offset;
    uint32_t barrier_batch_count;
};

class NCNN_EXPORT VkCommandReorderer
{
public:
    VkCommandReorderer();
    ~VkCommandReorderer();

    void reset();

    void set_mode(VkCommandReorderMode mode);
    VkCommandReorderMode mode() const;

    void set_max_layer_workgroups(uint64_t max_wg);

    bool empty() const;

    VkCommandArena& arena();

    VkReorderCmd* alloc_cmd(VkReorderCmdKind kind);

    void capture_initial_buffer_state(VkBuffer buffer,
                                      uint64_t offset,
                                      uint64_t size,
                                      VkAccessFlags init_access,
                                      VkPipelineStageFlags init_stage);

    void build_plan(std::vector<VkReorderCmd*>& out_cmds,
                    std::vector<VkReorderLayerPlan>& out_layers,
                    std::vector<VkBarrierBatch>& out_batches,
                    std::vector<VkBufferMemoryBarrier>& out_buf_barriers,
                    std::vector<VkImageMemoryBarrier>& out_img_barriers,
                    std::vector<ImageState>& out_final_image_states,
                    VkCommandReorderStats* out_stats = 0);

private:
    struct LayerBucket
    {
        std::vector<VkReorderCmd*> cmds;
        uint64_t workgroups;

        LayerBucket()
            : workgroups(0)
        {
        }
    };

    VkCommandReorderMode mode_;
    uint64_t max_layer_workgroups_;
    uint32_t next_submit_order_;
    VkCommandArena arena_;
    std::vector<VkReorderCmd*> commands_;
    std::vector<LayerBucket> layers_;
    FlatHandleMap<BufferTrackNode> buf_track_;
    FlatHandleMap<ImageTrackNode> img_track_;
    FlatHandleMap<BufferStateNode> buf_init_state_;
    FlatHandleMap<BufferStateNode> buf_state_;
    FlatHandleMap<ImageState> img_state_;

private:
    VkCommandReorderer(const VkCommandReorderer&);
    VkCommandReorderer& operator=(const VkCommandReorderer&);
};

} // namespace ncnn

#endif // NCNN_VULKAN

#endif // NCNN_COMMAND_REORDER_H
