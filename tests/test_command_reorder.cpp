// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "../src/allocator.h"
#include "../src/command_reorder.h"

#include <stdio.h>
#include <string.h>

#include <vector>

#if !NCNN_VULKAN
int main()
{
    return 0;
}
#else

#define TEST_ASSERT(cond)                                                   \
    do                                                                      \
    {                                                                       \
        if (!(cond))                                                        \
        {                                                                   \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return -1;                                                      \
        }                                                                   \
    } while (0)

template<typename T>
static T handle_from_u64(uint64_t v)
{
    T h;
    memset(&h, 0, sizeof(h));
    const size_t n = sizeof(h) < sizeof(v) ? sizeof(h) : sizeof(v);
    memcpy(&h, &v, n);
    return h;
}

static bool is_aligned(const void* ptr, size_t align)
{
    return ((uintptr_t)ptr & (align - 1)) == 0;
}

struct Plan
{
    std::vector<ncnn::VkReorderCmd*> cmds;
    std::vector<ncnn::VkReorderLayerPlan> layers;
    std::vector<ncnn::VkBarrierBatch> batches;
    std::vector<VkBufferMemoryBarrier> buf_barriers;
    std::vector<VkImageMemoryBarrier> img_barriers;
    std::vector<ncnn::ImageState> final_images;
    ncnn::VkCommandReorderStats stats;

    Plan()
        : cmds(), layers(), batches(), buf_barriers(), img_barriers(), final_images(), stats()
    {
    }

    void build(ncnn::VkCommandReorderer& r)
    {
        r.build_plan(cmds, layers, batches, buf_barriers, img_barriers, final_images, &stats);
    }

    int position_of(uint32_t submit_order) const
    {
        for (size_t i = 0; i < cmds.size(); i++)
        {
            if (cmds[i]->submit_order == submit_order)
                return (int)i;
        }
        return -1;
    }
};

static ncnn::VkReorderCmd* alloc_dispatch(ncnn::VkCommandReorderer& r, uint64_t pipeline_handle = 0, uint64_t layout_handle = 0, uint64_t workgroups = 0)
{
    ncnn::VkReorderCmd* cmd = r.alloc_cmd(ncnn::VK_REORDER_CMD_DISPATCH);
    cmd->workgroup_count = workgroups;
    cmd->dispatch.vk_pipeline = handle_from_u64<VkPipeline>(pipeline_handle);
    cmd->dispatch.vk_pipeline_layout = handle_from_u64<VkPipelineLayout>(layout_handle);
    return cmd;
}

static ncnn::VkReorderCmd* alloc_buffer_cmd(ncnn::VkCommandReorderer& r, ncnn::VkReorderCmdKind kind, uint64_t workgroups = 0)
{
    ncnn::VkReorderCmd* cmd = r.alloc_cmd(kind);
    cmd->workgroup_count = workgroups;
    return cmd;
}

static void set_buffer_access(ncnn::VkCommandReorderer& r,
                              ncnn::VkReorderCmd* cmd,
                              uint64_t buffer_u64,
                              uint64_t offset,
                              uint64_t size,
                              bool is_write,
                              VkAccessFlags dst_access,
                              VkPipelineStageFlags dst_stage,
                              VkAccessFlags init_access = 0,
                              VkPipelineStageFlags init_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
{
    ncnn::VkReorderBufferAccess* ba = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(1);
    memset(ba, 0, sizeof(*ba));
    ba->buffer = handle_from_u64<VkBuffer>(buffer_u64);
    ba->offset = offset;
    ba->size = size;
    ba->init_access = init_access;
    ba->init_stage = init_stage;
    ba->dst_access = dst_access;
    ba->dst_stage = dst_stage;
    ba->is_write = is_write;
    cmd->buffer_accesses = ba;
    cmd->buffer_access_count = 1;
}

static void set_image_access(ncnn::VkCommandReorderer& r,
                             ncnn::VkReorderCmd* cmd,
                             ncnn::VkImageMemory* image_mem,
                             uint64_t image_u64,
                             VkImageLayout req_layout,
                             bool is_write,
                             VkAccessFlags dst_access,
                             VkPipelineStageFlags dst_stage,
                             VkAccessFlags init_access = 0,
                             VkPipelineStageFlags init_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VkImageLayout init_layout = VK_IMAGE_LAYOUT_UNDEFINED,
                             bool discard_old_layout = false)
{
    ncnn::VkReorderImageAccess* ia = r.arena().alloc_array<ncnn::VkReorderImageAccess>(1);
    memset(ia, 0, sizeof(*ia));
    ia->image_mem = image_mem;
    ia->image = handle_from_u64<VkImage>(image_u64);
    ia->req_layout = req_layout;
    ia->init_access = init_access;
    ia->init_stage = init_stage;
    ia->init_layout = init_layout;
    ia->dst_access = dst_access;
    ia->dst_stage = dst_stage;
    ia->is_write = is_write;
    ia->discard_old_layout = discard_old_layout;
    cmd->image_accesses = ia;
    cmd->image_access_count = 1;
}

// -----------------------------------------------------------------------------
// VkCommandArena
// -----------------------------------------------------------------------------

static int test_command_arena()
{
    ncnn::VkCommandArena arena;

    TEST_ASSERT(arena.chunks.empty());
    TEST_ASSERT(arena.chunk_sizes.empty());
    TEST_ASSERT(arena.default_chunk_size == 65536);
    TEST_ASSERT(arena.chunk_index == 0);
    TEST_ASSERT(arena.cursor == 0);

    // zero-size allocation must not touch the arena
    TEST_ASSERT(arena.alloc_bytes(0, 8) == 0);
    TEST_ASSERT(arena.alloc_array<uint32_t>(0) == 0);
    TEST_ASSERT(arena.chunks.empty());
    TEST_ASSERT(arena.cursor == 0);

    // alignment
    void* p0 = arena.alloc_bytes(1, 8);
    TEST_ASSERT(p0 != 0);
    TEST_ASSERT(is_aligned(p0, 8));
    TEST_ASSERT(arena.chunks.size() == 1);

    void* p1 = arena.alloc_bytes(1, 8);
    TEST_ASSERT(p1 != 0);
    TEST_ASSERT(is_aligned(p1, 8));
    TEST_ASSERT((uint8_t*)p1 - (uint8_t*)p0 >= 1);
    TEST_ASSERT((uint8_t*)p1 - (uint8_t*)p0 == 8);

    void* p2 = arena.alloc_bytes(3, 64);
    TEST_ASSERT(p2 != 0);
    TEST_ASSERT(is_aligned(p2, 64));
    TEST_ASSERT((uint8_t*)p2 >= (uint8_t*)p1 + 1);

    void* p3 = arena.alloc_bytes(5, 16);
    TEST_ASSERT(p3 != 0);
    TEST_ASSERT(is_aligned(p3, 16));
    TEST_ASSERT((uint8_t*)p3 >= (uint8_t*)p2 + 3);

    // non-power-of-two alignment rounds up to next power of two (12 -> 16)
    void* p4 = arena.alloc_bytes(7, 12);
    TEST_ASSERT(p4 != 0);
    TEST_ASSERT(is_aligned(p4, 16));
    TEST_ASSERT((uint8_t*)p4 >= (uint8_t*)p3 + 5);

    uint64_t* arr = arena.alloc_array<uint64_t>(3);
    TEST_ASSERT(arr != 0);
    TEST_ASSERT(is_aligned(arr, 8));
    TEST_ASSERT((uint8_t*)arr >= (uint8_t*)p4 + 7);
    TEST_ASSERT(arena.chunks.size() == 1);

    // reset reuses previously allocated chunks
    const size_t chunk_count = arena.chunks.size();
    arena.reset();
    TEST_ASSERT(arena.chunk_index == 0);
    TEST_ASSERT(arena.cursor == 0);
    TEST_ASSERT(arena.chunks.size() == chunk_count);

    void* q0 = arena.alloc_bytes(1, 8);
    void* q1 = arena.alloc_bytes(1, 8);
    void* q2 = arena.alloc_bytes(3, 64);
    TEST_ASSERT(q0 == p0);
    TEST_ASSERT(q1 == p1);
    TEST_ASSERT(q2 == p2);
    TEST_ASSERT(arena.chunks.size() == chunk_count);

    // fresh chunk honours high alignment (> max_align_t)
    {
        ncnn::VkCommandArena high_align;
        void* h0 = high_align.alloc_bytes(16, 64);
        TEST_ASSERT(h0 != 0);
        TEST_ASSERT(is_aligned(h0, 64));
        void* h1 = high_align.alloc_bytes(16, 128);
        TEST_ASSERT(h1 != 0);
        TEST_ASSERT(is_aligned(h1, 128));
        TEST_ASSERT((uint8_t*)h1 >= (uint8_t*)h0 + 16);
    }

    // multi-chunk growth
    arena.reset();
    void* big = arena.alloc_bytes(arena.default_chunk_size - 64, 8);
    TEST_ASSERT(big == p0);
    TEST_ASSERT(arena.chunks.size() == 1);

    void* chunk1 = arena.alloc_bytes(128, 8);
    TEST_ASSERT(chunk1 != 0);
    TEST_ASSERT(is_aligned(chunk1, 8));
    TEST_ASSERT(arena.chunks.size() == 2);
    TEST_ASSERT(arena.chunk_index == 1);
    TEST_ASSERT((uint8_t*)chunk1 >= arena.chunks[1]);
    TEST_ASSERT(arena.chunk_sizes[1] >= 128);

    // reset with multi-chunk still reuses the first chunk first
    arena.reset();
    void* r0 = arena.alloc_bytes(16, 8);
    TEST_ASSERT(r0 == big);
    void* r1 = arena.alloc_bytes(16, 8);
    TEST_ASSERT((uint8_t*)r1 == (uint8_t*)r0 + 16);

    // large single allocation bigger than the default chunk size
    ncnn::VkCommandArena large;
    const size_t large_size = large.default_chunk_size * 2 + 123;
    void* lp = large.alloc_bytes(large_size, 16);
    TEST_ASSERT(lp != 0);
    TEST_ASSERT(is_aligned(lp, 16));
    TEST_ASSERT(large.chunks.size() == 1);
    TEST_ASSERT(large.chunk_sizes[0] >= large_size);
    TEST_ASSERT((uint8_t*)lp >= large.chunks[0]);

    // force another chunk after the large allocation is exhausted
    void* lp3 = large.alloc_bytes(64, 8);
    TEST_ASSERT(lp3 != 0);
    TEST_ASSERT(is_aligned(lp3, 8));
    TEST_ASSERT(large.chunks.size() == 2);
    TEST_ASSERT((uint8_t*)lp3 >= large.chunks[1]);

    // clear_memory releases all chunks
    large.clear_memory();
    TEST_ASSERT(large.chunks.empty());
    TEST_ASSERT(large.chunk_sizes.empty());
    TEST_ASSERT(large.chunk_index == 0);
    TEST_ASSERT(large.cursor == 0);

    void* np = large.alloc_bytes(32, 8);
    TEST_ASSERT(np != 0);
    TEST_ASSERT(large.chunks.size() == 1);
    TEST_ASSERT(large.chunk_sizes[0] == large.default_chunk_size);

    return 0;
}

// -----------------------------------------------------------------------------
// SmallRangeVec
// -----------------------------------------------------------------------------

static int test_small_range_vec()
{
    typedef ncnn::SmallRangeVec<int> Vec;
    typedef Vec::Entry Entry;

    Vec v;
    TEST_ASSERT(v.empty());
    TEST_ASSERT(v.size() == 0);
    TEST_ASSERT(v.capacity_ == 2);
    TEST_ASSERT(v.heap_buf == 0);
    TEST_ASSERT(v.data() == v.inline_buf);

    v.push_back(Entry(ncnn::ByteRange(0, 10), 10));
    v.push_back(Entry(ncnn::ByteRange(10, 20), 20));
    TEST_ASSERT(v.size() == 2);
    TEST_ASSERT(v.heap_buf == 0);
    TEST_ASSERT(v.capacity_ == 2);

    // grow past inline capacity
    v.push_back(Entry(ncnn::ByteRange(20, 30), 30));
    TEST_ASSERT(v.size() == 3);
    TEST_ASSERT(v.heap_buf != 0);
    TEST_ASSERT(v.capacity_ >= 4);
    TEST_ASSERT(v.data() == v.heap_buf);
    for (uint32_t i = 0; i < 3; i++)
    {
        TEST_ASSERT(v[i].range.min == i * 10);
        TEST_ASSERT(v[i].range.max == (i + 1) * 10);
        TEST_ASSERT(v[i].value == (int)((i + 1) * 10));
    }

    v.push_back(Entry(ncnn::ByteRange(30, 40), 40));
    v.push_back(Entry(ncnn::ByteRange(40, 50), 50));
    TEST_ASSERT(v.size() == 5);
    TEST_ASSERT(v.capacity_ >= 5);

    // insert at middle / front / end
    v.insert(2, Entry(ncnn::ByteRange(25, 26), 26));
    TEST_ASSERT(v.size() == 6);
    TEST_ASSERT(v[1].value == 20);
    TEST_ASSERT(v[2].value == 26);
    TEST_ASSERT(v[3].value == 30);
    TEST_ASSERT(v[4].value == 40);
    TEST_ASSERT(v[5].value == 50);

    v.insert(0, Entry(ncnn::ByteRange(1, 2), 1));
    TEST_ASSERT(v.size() == 7);
    TEST_ASSERT(v[0].value == 1);
    TEST_ASSERT(v[1].value == 10);

    v.insert(100, Entry(ncnn::ByteRange(99, 100), 99));
    TEST_ASSERT(v.size() == 8);
    TEST_ASSERT(v[7].value == 99);

    // erase single and range
    v.erase(0);
    TEST_ASSERT(v.size() == 7);
    TEST_ASSERT(v[0].value == 10);

    v.erase(2, 2);
    TEST_ASSERT(v.size() == 5);
    TEST_ASSERT(v[0].value == 10);
    TEST_ASSERT(v[1].value == 20);
    TEST_ASSERT(v[2].value == 40);
    TEST_ASSERT(v[3].value == 50);
    TEST_ASSERT(v[4].value == 99);

    v.erase(100);
    TEST_ASSERT(v.size() == 5);
    v.erase(3, 100);
    TEST_ASSERT(v.size() == 3);
    TEST_ASSERT(v[0].value == 10);
    TEST_ASSERT(v[1].value == 20);
    TEST_ASSERT(v[2].value == 40);

    // replace_range grow / shrink / empty / append
    {
        Vec r;
        r.push_back(Entry(ncnn::ByteRange(0, 10), 1));
        r.push_back(Entry(ncnn::ByteRange(10, 20), 2));
        r.push_back(Entry(ncnn::ByteRange(20, 30), 3));
        r.push_back(Entry(ncnn::ByteRange(30, 40), 4));

        Entry grow[3] = {
            Entry(ncnn::ByteRange(11, 12), 20),
            Entry(ncnn::ByteRange(12, 13), 21),
            Entry(ncnn::ByteRange(13, 14), 22)};
        r.replace_range(1, 2, grow, 3);
        TEST_ASSERT(r.size() == 6);
        const int grow_values[6] = {1, 20, 21, 22, 3, 4};
        for (uint32_t i = 0; i < 6; i++)
            TEST_ASSERT(r[i].value == grow_values[i]);

        Entry shrink[1] = {Entry(ncnn::ByteRange(100, 101), 77)};
        r.replace_range(1, 4, shrink, 1);
        TEST_ASSERT(r.size() == 4);
        const int shrink_values[4] = {1, 77, 3, 4};
        for (uint32_t i = 0; i < 4; i++)
            TEST_ASSERT(r[i].value == shrink_values[i]);

        r.replace_range(1, 3, 0, 0);
        TEST_ASSERT(r.size() == 2);
        TEST_ASSERT(r[0].value == 1);
        TEST_ASSERT(r[1].value == 4);

        Entry append[2] = {Entry(ncnn::ByteRange(500, 600), 8), Entry(ncnn::ByteRange(600, 700), 9)};
        r.replace_range(2, 2, append, 2);
        TEST_ASSERT(r.size() == 4);
        TEST_ASSERT(r[2].value == 8);
        TEST_ASSERT(r[3].value == 9);

        // out-of-range bounds are clamped
        r.replace_range(10, 20, append, 0);
        TEST_ASSERT(r.size() == 4);
        r.replace_range(4, 4, append, 1);
        TEST_ASSERT(r.size() == 5);
        TEST_ASSERT(r[4].value == 8);

        // shrink clears the tail entries
        r.replace_range(0, 5, 0, 0);
        TEST_ASSERT(r.empty());
    }

    // find_first_collide
    {
        Vec f;
        f.push_back(Entry(ncnn::ByteRange(0, 10), 0));
        f.push_back(Entry(ncnn::ByteRange(20, 30), 1));
        f.push_back(Entry(ncnn::ByteRange(40, 50), 2));

        TEST_ASSERT(f.find_first_collide(ncnn::ByteRange(5, 6)) == 0);
        TEST_ASSERT(f.find_first_collide(ncnn::ByteRange(10, 20)) == 1);
        TEST_ASSERT(f.find_first_collide(ncnn::ByteRange(25, 45)) == 1);
        TEST_ASSERT(f.find_first_collide(ncnn::ByteRange(50, 60)) == 3);
        TEST_ASSERT(f.find_first_collide(ncnn::ByteRange(0, 100)) == 0);
        TEST_ASSERT(f.find_first_collide(ncnn::ByteRange(19, 21)) == 1);
    }

    // copy and swap inline
    {
        Vec a;
        a.push_back(Entry(ncnn::ByteRange(0, 4), 11));
        a.push_back(Entry(ncnn::ByteRange(4, 8), 22));
        TEST_ASSERT(a.heap_buf == 0);

        Vec b(a);
        TEST_ASSERT(b.size() == 2);
        TEST_ASSERT(b.heap_buf == 0);
        TEST_ASSERT(b[0].value == 11);
        TEST_ASSERT(b[1].value == 22);

        Vec c;
        c.push_back(Entry(ncnn::ByteRange(8, 12), 33));
        c.swap(b);
        TEST_ASSERT(c.size() == 2);
        TEST_ASSERT(c[0].value == 11);
        TEST_ASSERT(c[1].value == 22);
        TEST_ASSERT(b.size() == 1);
        TEST_ASSERT(b[0].value == 33);
    }

    // copy and swap heap
    {
        Vec a;
        for (int i = 0; i < 5; i++)
            a.push_back(Entry(ncnn::ByteRange(i * 4, i * 4 + 4), i + 1));
        TEST_ASSERT(a.heap_buf != 0);
        Entry* old_ptr = a.data();

        Vec b;
        b.swap(a);
        TEST_ASSERT(b.size() == 5);
        TEST_ASSERT(b.heap_buf != 0);
        TEST_ASSERT(b.data() == old_ptr);
        for (int i = 0; i < 5; i++)
            TEST_ASSERT(b[i].value == i + 1);
        TEST_ASSERT(a.size() == 0);
        TEST_ASSERT(a.heap_buf == 0);
        TEST_ASSERT(a.capacity_ == 2);

        Vec c;
        c.push_back(Entry(ncnn::ByteRange(100, 104), 100));
        c.push_back(Entry(ncnn::ByteRange(104, 108), 101));
        c.push_back(Entry(ncnn::ByteRange(108, 112), 102));
        TEST_ASSERT(c.heap_buf != 0);

        c = b;
        TEST_ASSERT(c.size() == 5);
        TEST_ASSERT(c.data() != old_ptr);
        for (int i = 0; i < 5; i++)
            TEST_ASSERT(c[i].value == i + 1);

        // clear resets values
        c.clear();
        TEST_ASSERT(c.empty());
        TEST_ASSERT(c[0].value == 0);
        TEST_ASSERT(c[0].range == ncnn::ByteRange());
    }

    return 0;
}

// -----------------------------------------------------------------------------
// FlatHandleMap
// -----------------------------------------------------------------------------

static int test_flat_handle_map()
{
    // basic insert / find
    {
        ncnn::FlatHandleMap<int> map;
        TEST_ASSERT(map.capacity_ == 64);
        TEST_ASSERT(map.count_ == 0);
        TEST_ASSERT(map.gen_ == 1);
        TEST_ASSERT(map.slots_ != 0);
        TEST_ASSERT(map.find(123) == 0);

        int& v = map.get_or_create(100);
        v = 7;
        TEST_ASSERT(map.count_ == 1);
        int* p = map.find(100);
        TEST_ASSERT(p != 0);
        TEST_ASSERT(*p == 7);
        TEST_ASSERT(map.find(101) == 0);

        // get_or_create returns the existing slot and keeps the value
        int& v2 = map.get_or_create(100);
        TEST_ASSERT(&v2 == p);
        TEST_ASSERT(v2 == 7);
        TEST_ASSERT(map.count_ == 1);

        const ncnn::FlatHandleMap<int>& cmap = map;
        TEST_ASSERT(cmap.find(100) != 0);
        TEST_ASSERT(*cmap.find(100) == 7);
        TEST_ASSERT(cmap.find(999) == 0);
    }

    // rehash over load factor 0.7, including colliding keys
    {
        ncnn::FlatHandleMap<int> map;
        const int count = 200;
        for (int i = 0; i < count; i++)
        {
            // mix sequential keys and keys sharing low bits
            uint64_t key = (i % 2 == 0) ? (uint64_t)i : (((uint64_t)(i + 1000)) << 8) + 0x40;
            map.get_or_create(key) = i * 3 + 1;
        }
        TEST_ASSERT(map.count_ == (uint32_t)count);
        TEST_ASSERT(map.capacity_ > 64);
        TEST_ASSERT(map.capacity_ >= 256);

        for (int i = 0; i < count; i++)
        {
            uint64_t key = (i % 2 == 0) ? (uint64_t)i : (((uint64_t)(i + 1000)) << 8) + 0x40;
            int* p = map.find(key);
            TEST_ASSERT(p != 0);
            TEST_ASSERT(*p == i * 3 + 1);
        }
        TEST_ASSERT(map.find(0xdeadbeefULL) == 0);

        // generation counter O(1) clear keeps the slot array
        const uint32_t old_gen = map.gen_;
        const uint32_t old_capacity = map.capacity_;
        ncnn::FlatHandleMap<int>::Slot* old_slots = map.slots_;
        map.clear();
        TEST_ASSERT(map.count_ == 0);
        TEST_ASSERT(map.gen_ == old_gen + 1);
        TEST_ASSERT(map.capacity_ == old_capacity);
        TEST_ASSERT(map.slots_ == old_slots);
        TEST_ASSERT(map.find(0) == 0);
        TEST_ASSERT(map.find(1) == 0);

        // old keys are re-created as default values
        int& nv = map.get_or_create(0);
        TEST_ASSERT(nv == 0);
        TEST_ASSERT(map.count_ == 1);
        TEST_ASSERT(map.find(0) != 0);
        TEST_ASSERT(map.find(1) == 0);
    }

    // for_each_live
    {
        struct SumCollector
        {
            int live_count;
            int sum;

            SumCollector()
                : live_count(0), sum(0)
            {
            }

            void operator()(uint64_t /*key*/, int value)
            {
                live_count++;
                sum += value;
            }
        };

        ncnn::FlatHandleMap<int> map;
        map.get_or_create(1) = 10;
        map.get_or_create(2) = 20;
        map.get_or_create(3) = 30;

        SumCollector c1;
        map.for_each_live(c1);
        TEST_ASSERT(c1.live_count == 3);
        TEST_ASSERT(c1.sum == 60);

        SumCollector c2;
        const ncnn::FlatHandleMap<int>& cmap = map;
        cmap.for_each_live(c2);
        TEST_ASSERT(c2.live_count == 3);
        TEST_ASSERT(c2.sum == 60);
    }

    // move-only values (BufferTrackNode)
    {
        ncnn::FlatHandleMap<ncnn::BufferTrackNode> map;
        const int count = 120;
        for (int i = 0; i < count; i++)
        {
            ncnn::BufferTrackNode& node = map.get_or_create((uint64_t)i + 1);
            node.record_access(ncnn::ByteRange(0, 64), i % 7, true);
        }
        TEST_ASSERT(map.count_ == (uint32_t)count);
        TEST_ASSERT(map.capacity_ > 64);

        for (int i = 0; i < count; i++)
        {
            const ncnn::BufferTrackNode* node = map.find((uint64_t)i + 1);
            TEST_ASSERT(node != 0);
            TEST_ASSERT(node->get_max_write_layer(ncnn::ByteRange(16, 32)) == i % 7);
            TEST_ASSERT(node->get_max_read_layer(ncnn::ByteRange(16, 32)) == -1);
        }
    }

    // generation wraparound
    {
        ncnn::FlatHandleMap<int> map;
        map.get_or_create(1) = 11;
        map.get_or_create(2) = 22;
        map.get_or_create(3) = 33;

        // simulate a generation counter about to wrap
        map.gen_ = 0xFFFFFFFFu;
        map.clear();
        TEST_ASSERT(map.gen_ == 1);
        TEST_ASSERT(map.count_ == 0);
        TEST_ASSERT(map.find(1) == 0);
        TEST_ASSERT(map.find(2) == 0);
        TEST_ASSERT(map.find(3) == 0);

        for (uint32_t i = 0; i < map.capacity_; i++)
            TEST_ASSERT(map.slots_[i].gen == 0);

        int& v1 = map.get_or_create(1);
        TEST_ASSERT(v1 == 0);
        v1 = 111;
        TEST_ASSERT(map.count_ == 1);
        TEST_ASSERT(map.find(1) != 0);
        TEST_ASSERT(*map.find(1) == 111);
        TEST_ASSERT(map.find(2) == 0);
        TEST_ASSERT(map.find(3) == 0);

        map.get_or_create(2) = 222;
        TEST_ASSERT(map.count_ == 2);
        TEST_ASSERT(*map.find(1) == 111);
        TEST_ASSERT(*map.find(2) == 222);
    }

    return 0;
}

// -----------------------------------------------------------------------------
// BufferTrackNode
// -----------------------------------------------------------------------------

static int test_buffer_track_node()
{
    // disjoint adjacent ranges do not collide and coalesce
    {
        ncnn::BufferTrackNode node;
        TEST_ASSERT(node.max_view == ncnn::AccessLayerView(-1, -1));
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 64)) == -1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(0, 64)) == -1);

        node.record_access(ncnn::ByteRange(0, 64), 0, true);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 64));
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 0));
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 64)) == 0);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(64, 128)) == -1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 32)) == 0);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(64, 64)) == -1);

        // adjacent concurrent write at layer 0 must not collide
        node.record_access(ncnn::ByteRange(64, 128), 0, true);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 128));
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 0));
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 128)) == 0);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(64, 128)) == 0);

        // write [0,128) at layer 1 hits the single-range fast path
        node.record_access(ncnn::ByteRange(0, 128), 1, true);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 128));
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 1));
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 64)) == 1);
        node.reset();
        TEST_ASSERT(node.views.empty());
        TEST_ASSERT(node.max_view == ncnn::AccessLayerView(-1, -1));
    }

    // partial overlap
    {
        ncnn::BufferTrackNode node;
        node.record_access(ncnn::ByteRange(0, 64), 0, true);
        node.record_access(ncnn::ByteRange(32, 96), 1, true);
        TEST_ASSERT(node.views.size() == 2);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 32));
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 0));
        TEST_ASSERT(node.views[1].range == ncnn::ByteRange(32, 96));
        TEST_ASSERT(node.views[1].value == ncnn::AccessLayerView(-1, 1));

        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 32)) == 0);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(32, 64)) == 1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(16, 40)) == 1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(64, 96)) == 1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(96, 128)) == -1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 96)) == 1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(0, 96)) == -1);
    }

    // containment, exact split preserving tails, gap filling
    {
        ncnn::BufferTrackNode node;
        node.record_access(ncnn::ByteRange(0, 100), 1, true);
        node.record_access(ncnn::ByteRange(40, 60), 3, true);
        TEST_ASSERT(node.views.size() == 3);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 40));
        TEST_ASSERT(node.views[1].range == ncnn::ByteRange(40, 60));
        TEST_ASSERT(node.views[2].range == ncnn::ByteRange(60, 100));

        node.record_access(ncnn::ByteRange(20, 30), 2, true);
        TEST_ASSERT(node.views.size() == 5);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 20));
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 1));
        TEST_ASSERT(node.views[1].range == ncnn::ByteRange(20, 30));
        TEST_ASSERT(node.views[1].value == ncnn::AccessLayerView(-1, 2));
        TEST_ASSERT(node.views[2].range == ncnn::ByteRange(30, 40));
        TEST_ASSERT(node.views[2].value == ncnn::AccessLayerView(-1, 1));
        TEST_ASSERT(node.views[3].range == ncnn::ByteRange(40, 60));
        TEST_ASSERT(node.views[3].value == ncnn::AccessLayerView(-1, 3));
        TEST_ASSERT(node.views[4].range == ncnn::ByteRange(60, 100));
        TEST_ASSERT(node.views[4].value == ncnn::AccessLayerView(-1, 1));

        // write spanning two existing ranges and coalescing
        node.record_access(ncnn::ByteRange(50, 70), 3, true);
        TEST_ASSERT(node.views.size() == 5);
        TEST_ASSERT(node.views[3].range == ncnn::ByteRange(40, 70));
        TEST_ASSERT(node.views[3].value == ncnn::AccessLayerView(-1, 3));
        TEST_ASSERT(node.views[4].range == ncnn::ByteRange(70, 100));
        TEST_ASSERT(node.views[4].value == ncnn::AccessLayerView(-1, 1));

        // partial read preserves tails and write layers
        node.record_access(ncnn::ByteRange(25, 35), 4, false);
        TEST_ASSERT(node.views.size() == 7);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 20));
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 1));
        TEST_ASSERT(node.views[1].range == ncnn::ByteRange(20, 25));
        TEST_ASSERT(node.views[1].value == ncnn::AccessLayerView(-1, 2));
        TEST_ASSERT(node.views[2].range == ncnn::ByteRange(25, 30));
        TEST_ASSERT(node.views[2].value == ncnn::AccessLayerView(4, 2));
        TEST_ASSERT(node.views[3].range == ncnn::ByteRange(30, 35));
        TEST_ASSERT(node.views[3].value == ncnn::AccessLayerView(4, 1));
        TEST_ASSERT(node.views[4].range == ncnn::ByteRange(35, 40));
        TEST_ASSERT(node.views[4].value == ncnn::AccessLayerView(-1, 1));
        TEST_ASSERT(node.views[5].range == ncnn::ByteRange(40, 70));
        TEST_ASSERT(node.views[5].value == ncnn::AccessLayerView(-1, 3));
        TEST_ASSERT(node.views[6].range == ncnn::ByteRange(70, 100));
        TEST_ASSERT(node.views[6].value == ncnn::AccessLayerView(-1, 1));

        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 20)) == 1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(20, 25)) == 2);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(25, 30)) == 2);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(30, 35)) == 1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(35, 40)) == 1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 100)) == 3);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(25, 35)) == 2);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(50, 60)) == 3);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(100, 200)) == -1);

        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(25, 30)) == 4);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(30, 35)) == 4);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(25, 35)) == 4);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(0, 25)) == -1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(0, 100)) == 4);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(35, 40)) == -1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(100, 200)) == -1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange()) == -1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange()) == -1);
    }

    // single-range fast path updates in place
    {
        ncnn::BufferTrackNode node;
        node.record_access(ncnn::ByteRange(0, 64), 0, true);
        node.record_access(ncnn::ByteRange(0, 64), 1, true);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 1));
        node.record_access(ncnn::ByteRange(0, 64), 2, false);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(2, 1));
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(0, 64)) == 2);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 64)) == 1);
        // a write resets the read layer on the fast path
        node.record_access(ncnn::ByteRange(0, 64), 3, true);
        TEST_ASSERT(node.views[0].value == ncnn::AccessLayerView(-1, 3));
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(0, 64)) == -1);
    }

    // bbox pruning
    {
        ncnn::BufferTrackNode node;
        node.record_access(ncnn::ByteRange(1000, 2000), 5, true);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 64)) == -1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(2000, 3000)) == -1);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(1500, 1600)) == 5);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(1500, 1600)) == -1);

        node.record_access(ncnn::ByteRange(0, 100), 1, false);
        TEST_ASSERT(node.get_max_write_layer(ncnn::ByteRange(0, 100)) == -1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(50, 60)) == 1);
        TEST_ASSERT(node.get_max_read_layer(ncnn::ByteRange(500, 600)) == -1);
    }

    return 0;
}

// -----------------------------------------------------------------------------
// VkCommandReorderer scheduling
// -----------------------------------------------------------------------------

static int test_reorder_scheduling_buffers()
{
    const uint64_t BUF_A = 0x10001000ULL;
    const uint64_t BUF_B = 0x10002000ULL;

    // concurrent readers share a layer, writer uses max(read_layers) + 1
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        TEST_ASSERT(r.empty());
        TEST_ASSERT(r.mode() == ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2b = alloc_dispatch(r);
        set_buffer_access(r, c2b, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c3 = alloc_dispatch(r);
        set_buffer_access(r, c3, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c4 = alloc_dispatch(r);
        // force a second dependency so the reader of BUF_A lands in layer 2
        {
            ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
            memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
            accesses[0].buffer = handle_from_u64<VkBuffer>(BUF_A);
            accesses[0].size = 64;
            accesses[0].dst_access = VK_ACCESS_SHADER_READ_BIT;
            accesses[0].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            accesses[0].is_write = false;
            accesses[1].buffer = handle_from_u64<VkBuffer>(BUF_B);
            accesses[1].size = 64;
            accesses[1].dst_access = VK_ACCESS_SHADER_READ_BIT;
            accesses[1].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            accesses[1].is_write = false;
            c4->buffer_accesses = accesses;
            c4->buffer_access_count = 2;
        }
        ncnn::VkReorderCmd* c5 = alloc_dispatch(r);
        set_buffer_access(r, c5, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        TEST_ASSERT(!r.empty());
        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 0);
        TEST_ASSERT(c2->layer == 1);
        TEST_ASSERT(c2b->layer == 1);
        TEST_ASSERT(c3->layer == 1);
        TEST_ASSERT(c4->layer == 2);
        TEST_ASSERT(c5->layer == 3);

        TEST_ASSERT(plan.stats.cmd_count == 7);
        TEST_ASSERT(plan.stats.layer_count == 4);
        TEST_ASSERT(plan.stats.max_layer_width == 3);
        TEST_ASSERT(plan.cmds.size() == 7);
        TEST_ASSERT(plan.layers.size() == 4);

        // reset keeps configuration and arena chunks
        const size_t chunks_before = r.arena().chunks.size();
        r.reset();
        TEST_ASSERT(r.empty());
        TEST_ASSERT(r.mode() == ncnn::VK_CMD_REORDER_FULL);
        TEST_ASSERT(r.arena().chunks.size() == chunks_before);
        ncnn::VkReorderCmd* nc = alloc_dispatch(r);
        TEST_ASSERT(nc->submit_order == 0);
    }

    // RAW / WAR / WAW across disjoint, overlapping, contained, adjacent ranges
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        // disjoint sub-ranges of the same VkBuffer run in parallel in layer 0
        ncnn::VkReorderCmd* w0 = alloc_dispatch(r);
        set_buffer_access(r, w0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* w1 = alloc_dispatch(r);
        set_buffer_access(r, w1, BUF_A, 64, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        // the write of [64,128) must not collide with [0,64)
        TEST_ASSERT(w0->layer == 0);

        ncnn::VkReorderCmd* rd0 = alloc_dispatch(r);
        set_buffer_access(r, rd0, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* rd1 = alloc_dispatch(r);
        set_buffer_access(r, rd1, BUF_A, 64, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* w2 = alloc_dispatch(r);
        set_buffer_access(r, w2, BUF_A, 32, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(w0->layer == 0);
        TEST_ASSERT(w1->layer == 0);
        TEST_ASSERT(rd0->layer == 1);
        TEST_ASSERT(rd1->layer == 1);
        // [32,96) overlaps both concurrent readers at layer 1 and both writers at layer 0
        TEST_ASSERT(w2->layer == 2);

        TEST_ASSERT(plan.stats.cmd_count == 5);
        TEST_ASSERT(plan.stats.layer_count == 3);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
    }

    // partial overlap / contained / adjacent sub-range dependencies
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        const uint64_t B = BUF_B;

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, B, 32, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, B, 64, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c3 = alloc_dispatch(r);
        set_buffer_access(r, c3, B, 16, 32, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c4 = alloc_dispatch(r);
        set_buffer_access(r, c4, B, 48, 32, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c5 = alloc_dispatch(r);
        set_buffer_access(r, c5, B, 0, 128, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        // read [32,96) overlaps write [0,64) -> RAW layer 1
        TEST_ASSERT(c1->layer == 1);
        // read [64,128) is disjoint from write [0,64) -> layer 0
        TEST_ASSERT(c2->layer == 0);
        // write [16,48) waits for write [0,64)@0 (WAW) and read [32,96)@1 (WAR) -> layer 2
        TEST_ASSERT(c3->layer == 2);
        // write [48,80) waits for read [32,96)@1 (WAR) and write [0,64)@0 (WAW) -> layer 2
        TEST_ASSERT(c4->layer == 2);
        // in-place alias / overlap is fine: [16,48) and [48,80) are adjacent disjoint at layer 2
        TEST_ASSERT(c5->layer == 3);

        TEST_ASSERT(plan.stats.layer_count == 4);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
    }

    // exact match RAW / WAR / WAW chains
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* a0 = alloc_dispatch(r);
        set_buffer_access(r, a0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* a1 = alloc_dispatch(r);
        set_buffer_access(r, a1, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* a2 = alloc_dispatch(r);
        set_buffer_access(r, a2, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* a3 = alloc_dispatch(r);
        set_buffer_access(r, a3, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        // WAR-only on a fresh buffer: read first then write
        ncnn::VkReorderCmd* b0 = alloc_dispatch(r);
        set_buffer_access(r, b0, BUF_B, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* b1 = alloc_dispatch(r);
        set_buffer_access(r, b1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(a0->layer == 0);
        TEST_ASSERT(a1->layer == 1);
        TEST_ASSERT(a2->layer == 2);
        TEST_ASSERT(a3->layer == 3);
        TEST_ASSERT(b0->layer == 0);
        TEST_ASSERT(b1->layer == 1);

        TEST_ASSERT(plan.stats.layer_count == 4);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
    }

    return 0;
}

static int test_reorder_scheduling_inplace_and_batch()
{
    // same command reading and writing the same buffer range does not self-block
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* d0 = alloc_dispatch(r);
        {
            ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
            memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
            accesses[0].buffer = handle_from_u64<VkBuffer>(0x20001000ULL);
            accesses[0].size = 64;
            accesses[0].dst_access = VK_ACCESS_SHADER_READ_BIT;
            accesses[0].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            accesses[0].is_write = false;
            accesses[1].buffer = handle_from_u64<VkBuffer>(0x20001000ULL);
            accesses[1].size = 64;
            accesses[1].dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            accesses[1].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            accesses[1].is_write = true;
            d0->buffer_accesses = accesses;
            d0->buffer_access_count = 2;
        }
        ncnn::VkReorderCmd* d1 = alloc_dispatch(r);
        set_buffer_access(r, d1, 0x20001000ULL, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d2 = alloc_dispatch(r);
        set_buffer_access(r, d2, 0x20001000ULL, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(d0->layer == 0);
        TEST_ASSERT(d1->layer == 1);
        TEST_ASSERT(d2->layer == 2);
        TEST_ASSERT(plan.stats.layer_count == 3);
    }

    // partially overlapping read and write in one command after a prior write
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        const uint64_t B = 0x20002000ULL;

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        {
            ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
            memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
            accesses[0].buffer = handle_from_u64<VkBuffer>(B);
            accesses[0].size = 64;
            accesses[0].dst_access = VK_ACCESS_SHADER_READ_BIT;
            accesses[0].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            accesses[0].is_write = false;
            accesses[1].buffer = handle_from_u64<VkBuffer>(B);
            accesses[1].offset = 32;
            accesses[1].size = 64;
            accesses[1].dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            accesses[1].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            accesses[1].is_write = true;
            c1->buffer_accesses = accesses;
            c1->buffer_access_count = 2;
        }

        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, B, 32, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        // read [0,64) waits for write c0@0 -> layer 1; write [32,96) sees only prior state (c0@0) -> layer 1
        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        // subsequent reader sees the in-command write at layer 1
        TEST_ASSERT(c2->layer == 2);
        TEST_ASSERT(plan.stats.layer_count == 3);
    }

    // disjoint batch sub-ranges of the same VkBuffer run in parallel
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        const uint64_t B = 0x20003000ULL;
        const uint64_t slice = 4096;

        ncnn::VkReorderCmd* writers[4];
        ncnn::VkReorderCmd* readers[4];
        for (int b = 0; b < 4; b++)
        {
            writers[b] = alloc_dispatch(r);
            set_buffer_access(r, writers[b], B, slice * b, slice, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        for (int b = 0; b < 4; b++)
        {
            readers[b] = alloc_dispatch(r);
            set_buffer_access(r, readers[b], B, slice * b, slice, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

        Plan plan;
        plan.build(r);

        for (int b = 0; b < 4; b++)
        {
            TEST_ASSERT(writers[b]->layer == 0);
            TEST_ASSERT(readers[b]->layer == 1);
        }
        TEST_ASSERT(plan.stats.layer_count == 2);
        TEST_ASSERT(plan.stats.max_layer_width == 4);
    }

    return 0;
}

static int test_reorder_scheduling_images()
{
    ncnn::VkImageMemory img_mem;
    memset(&img_mem, 0, sizeof(img_mem));
    const uint64_t IMG = 0x30001000ULL;
    img_mem.image = handle_from_u64<VkImage>(IMG);

    // same-layout concurrent reads share a layer, different-layout reads separate layers
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_image_access(r, c0, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_image_access(r, c1, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_image_access(r, c2, &img_mem, IMG, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        ncnn::VkReorderCmd* c3 = alloc_dispatch(r);
        set_image_access(r, c3, &img_mem, IMG, VK_IMAGE_LAYOUT_GENERAL, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c4 = alloc_dispatch(r);
        set_image_access(r, c4, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 0);
        // different read layout forces a new layer
        TEST_ASSERT(c2->layer == 1);
        // subsequent write waits for all prior readers
        TEST_ASSERT(c3->layer == 2);
        // subsequent read waits for the write
        TEST_ASSERT(c4->layer == 3);

        TEST_ASSERT(plan.stats.layer_count == 4);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
    }

    // alternating read layouts serialize, write waits for both
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* w0 = alloc_dispatch(r);
        set_image_access(r, w0, &img_mem, IMG, VK_IMAGE_LAYOUT_GENERAL, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* r1 = alloc_dispatch(r);
        set_image_access(r, r1, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* r2 = alloc_dispatch(r);
        set_image_access(r, r2, &img_mem, IMG, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        ncnn::VkReorderCmd* r3 = alloc_dispatch(r);
        set_image_access(r, r3, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* w1 = alloc_dispatch(r);
        set_image_access(r, w1, &img_mem, IMG, VK_IMAGE_LAYOUT_GENERAL, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(w0->layer == 0);
        TEST_ASSERT(r1->layer == 1);
        TEST_ASSERT(r2->layer == 2);
        TEST_ASSERT(r3->layer == 3);
        TEST_ASSERT(w1->layer == 4);
        TEST_ASSERT(plan.stats.layer_count == 5);
    }

    // dummy / null image accesses are skipped by the scheduler
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_image_access(r, c0, &img_mem, 0, VK_IMAGE_LAYOUT_GENERAL, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_image_access(r, c1, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_image_access(r, c2, &img_mem, 0, VK_IMAGE_LAYOUT_GENERAL, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 0);
        TEST_ASSERT(c2->layer == 0);
        TEST_ASSERT(plan.final_images.size() == 1);
    }

    return 0;
}

static int test_reorder_scheduling_fence_and_limits()
{
    const uint64_t BUF_A = 0x40001000ULL;
    const uint64_t BUF_B = 0x40002000ULL;
    const uint64_t BUF_C = 0x40003000ULL;

    // barrier fence isolates segments, reordering still happens inside each segment
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c3 = r.alloc_cmd(ncnn::VK_REORDER_CMD_BARRIER_FENCE);
        c3->fence.query = 1;
        ncnn::VkReorderCmd* c4 = alloc_dispatch(r);
        set_buffer_access(r, c4, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c5 = alloc_dispatch(r);
        set_buffer_access(r, c5, BUF_C, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c6 = alloc_dispatch(r);
        set_buffer_access(r, c6, BUF_C, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c7 = r.alloc_cmd(ncnn::VK_REORDER_CMD_BARRIER_FENCE);
        c7->fence.query = 2;
        ncnn::VkReorderCmd* c8 = alloc_dispatch(r);
        set_buffer_access(r, c8, BUF_B, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 0);
        TEST_ASSERT(c2->layer == 1);
        TEST_ASSERT(c3->layer == 2);
        // commands after the fence start at layer >= 3; c4 only depends on old BUF_A@0
        // and c5 writes fresh BUF_C, so both can share layer 3
        TEST_ASSERT(c4->layer == 3);
        TEST_ASSERT(c5->layer == 3);
        TEST_ASSERT(c6->layer == 4);
        TEST_ASSERT(c7->layer == 5);
        TEST_ASSERT(c8->layer == 6);

        TEST_ASSERT(plan.stats.layer_count == 7);
        TEST_ASSERT(plan.stats.cmd_count == 9);
        TEST_ASSERT(plan.stats.max_layer_width == 2);

        // commands before fence in output order stay before fence, after stay after
        const int pos_fence1 = plan.position_of(c3->submit_order);
        const int pos_fence2 = plan.position_of(c7->submit_order);
        TEST_ASSERT(pos_fence1 > plan.position_of(c0->submit_order));
        TEST_ASSERT(pos_fence1 > plan.position_of(c1->submit_order));
        TEST_ASSERT(pos_fence1 > plan.position_of(c2->submit_order));
        TEST_ASSERT(pos_fence1 < plan.position_of(c4->submit_order));
        TEST_ASSERT(pos_fence1 < plan.position_of(c5->submit_order));
        TEST_ASSERT(pos_fence1 < plan.position_of(c6->submit_order));
        TEST_ASSERT(pos_fence2 > pos_fence1);
        TEST_ASSERT(pos_fence2 < plan.position_of(c8->submit_order));

        // fence layer contains exactly the fence command
        TEST_ASSERT(plan.layers.size() == 7);
        TEST_ASSERT(plan.layers[2].cmd_count == 1);
        TEST_ASSERT(plan.cmds[plan.layers[2].cmd_offset]->kind == ncnn::VK_REORDER_CMD_BARRIER_FENCE);
        TEST_ASSERT(plan.layers[5].cmd_count == 1);
        TEST_ASSERT(plan.cmds[plan.layers[5].cmd_offset]->kind == ncnn::VK_REORDER_CMD_BARRIER_FENCE);
    }

    // max_layer_workgroups caps workgroups per layer and spills excess dispatches
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        r.set_max_layer_workgroups(100);

        ncnn::VkReorderCmd* d0 = alloc_dispatch(r, 0, 0, 60);
        set_buffer_access(r, d0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d1 = alloc_dispatch(r, 0, 0, 60);
        set_buffer_access(r, d1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d2 = alloc_dispatch(r, 0, 0, 40);
        set_buffer_access(r, d2, 0x40004000ULL, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d3 = alloc_dispatch(r, 0, 0, 1);
        set_buffer_access(r, d3, 0x40005000ULL, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d4 = alloc_dispatch(r, 0, 0, 39);
        set_buffer_access(r, d4, 0x40006000ULL, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d5 = alloc_dispatch(r, 0, 0, 1);
        set_buffer_access(r, d5, 0x40007000ULL, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(d0->layer == 0);
        TEST_ASSERT(d1->layer == 1);
        TEST_ASSERT(d2->layer == 0);
        TEST_ASSERT(d3->layer == 1);
        TEST_ASSERT(d4->layer == 1);
        TEST_ASSERT(d5->layer == 2);

        TEST_ASSERT(plan.stats.layer_count == 3);
        TEST_ASSERT(plan.stats.max_layer_width == 3);
    }

    // oversized single dispatch is allowed on its own layer, and cap 0 disables capping
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        r.set_max_layer_workgroups(10);

        ncnn::VkReorderCmd* d0 = alloc_dispatch(r, 0, 0, 150);
        set_buffer_access(r, d0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d1 = alloc_dispatch(r, 0, 0, 1);
        set_buffer_access(r, d1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);
        TEST_ASSERT(d0->layer == 0);
        TEST_ASSERT(d1->layer == 1);
    }
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        r.set_max_layer_workgroups(0);

        ncnn::VkReorderCmd* d0 = alloc_dispatch(r, 0, 0, 1000000000ULL);
        set_buffer_access(r, d0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d1 = alloc_dispatch(r, 0, 0, 1000000000ULL);
        set_buffer_access(r, d1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);
        TEST_ASSERT(d0->layer == 0);
        TEST_ASSERT(d1->layer == 0);
        TEST_ASSERT(plan.stats.layer_count == 1);
    }

    return 0;
}

static int test_reorder_scheduling_passthrough_and_clustering()
{
    const uint64_t BUF_BASE = 0x50000000ULL;

    // PASSTHROUGH mode: every command gets its own sequential layer
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_PASSTHROUGH);

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_BASE + 0, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_BASE + 0, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = r.alloc_cmd(ncnn::VK_REORDER_CMD_BARRIER_FENCE);
        ncnn::VkReorderCmd* c3 = alloc_dispatch(r);
        set_buffer_access(r, c3, BUF_BASE + 64, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(c2->layer == 2);
        TEST_ASSERT(c3->layer == 3);
        TEST_ASSERT(plan.stats.layer_count == 4);
        TEST_ASSERT(plan.stats.max_layer_width == 1);
        TEST_ASSERT(plan.layers.size() == 4);
        for (size_t i = 0; i < 4; i++)
        {
            TEST_ASSERT(plan.layers[i].cmd_count == 1);
            TEST_ASSERT(plan.cmds[i]->submit_order == (uint32_t)i);
        }

        // barrier emission still applies in passthrough mode
        TEST_ASSERT(plan.stats.buffer_barrier_count == 1);
        TEST_ASSERT(plan.buf_barriers.size() == 1);
        TEST_ASSERT(plan.buf_barriers[0].srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
        TEST_ASSERT(plan.buf_barriers[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(plan.layers[1].barrier_batch_count == 1);
    }

    // layer-internal secondary clustering in FULL mode only
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        const uint64_t P1 = 0x100;
        const uint64_t P2 = 0x200;
        const uint64_t L1 = 0x10;
        const uint64_t L2 = 0x20;

        ncnn::VkReorderCmd* d_p2a = alloc_dispatch(r, P2, L1);
        set_buffer_access(r, d_p2a, BUF_BASE + 1 * 64, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d_p1_l2 = alloc_dispatch(r, P1, L2);
        set_buffer_access(r, d_p1_l2, BUF_BASE + 2 * 64, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* copy1 = alloc_buffer_cmd(r, ncnn::VK_REORDER_CMD_COPY_BUFFER);
        {
            ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
            memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
            accesses[0].buffer = handle_from_u64<VkBuffer>(BUF_BASE + 10 * 64);
            accesses[0].size = 64;
            accesses[0].dst_access = VK_ACCESS_TRANSFER_READ_BIT;
            accesses[0].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            accesses[0].is_write = false;
            accesses[1].buffer = handle_from_u64<VkBuffer>(BUF_BASE + 11 * 64);
            accesses[1].size = 64;
            accesses[1].dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
            accesses[1].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            accesses[1].is_write = true;
            copy1->buffer_accesses = accesses;
            copy1->buffer_access_count = 2;
        }
        ncnn::VkReorderCmd* copy2 = alloc_buffer_cmd(r, ncnn::VK_REORDER_CMD_COPY_BUFFER);
        {
            ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
            memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
            accesses[0].buffer = handle_from_u64<VkBuffer>(BUF_BASE + 12 * 64);
            accesses[0].size = 64;
            accesses[0].dst_access = VK_ACCESS_TRANSFER_READ_BIT;
            accesses[0].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            accesses[0].is_write = false;
            accesses[1].buffer = handle_from_u64<VkBuffer>(BUF_BASE + 13 * 64);
            accesses[1].size = 64;
            accesses[1].dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
            accesses[1].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            accesses[1].is_write = true;
            copy2->buffer_accesses = accesses;
            copy2->buffer_access_count = 2;
        }
        ncnn::VkReorderCmd* d_p1_l1 = alloc_dispatch(r, P1, L1);
        set_buffer_access(r, d_p1_l1, BUF_BASE + 3 * 64, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* d_p2b = alloc_dispatch(r, P2, L1);
        set_buffer_access(r, d_p2b, BUF_BASE + 4 * 64, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* host = alloc_buffer_cmd(r, ncnn::VK_REORDER_CMD_HOST_READ_SYNC);
        set_buffer_access(r, host, BUF_BASE + 5 * 64, 0, 64, false, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);

        Plan plan;
        plan.build(r);

        for (size_t i = 0; i < plan.cmds.size(); i++)
            TEST_ASSERT(plan.cmds[i]->layer == 0);
        TEST_ASSERT(plan.stats.layer_count == 1);
        TEST_ASSERT(plan.stats.max_layer_width == 7);

        // copy commands first, stable by submit order
        TEST_ASSERT(plan.cmds[0] == copy1);
        TEST_ASSERT(plan.cmds[1] == copy2);
        // then dispatches clustered by (vk_pipeline, vk_pipeline_layout)
        TEST_ASSERT(plan.cmds[2] == d_p1_l1);
        TEST_ASSERT(plan.cmds[3] == d_p1_l2);
        TEST_ASSERT(plan.cmds[4] == d_p2a);
        TEST_ASSERT(plan.cmds[5] == d_p2b);
        // host read sync last
        TEST_ASSERT(plan.cmds[6] == host);

        // in passthrough mode the same commands stay in submission order
        r.set_mode(ncnn::VK_CMD_REORDER_PASSTHROUGH);
        Plan pt_plan;
        pt_plan.build(r);
        TEST_ASSERT(pt_plan.stats.layer_count == 7);
        TEST_ASSERT(pt_plan.layers.size() == 7);
        TEST_ASSERT(pt_plan.cmds[0] == d_p2a);
        TEST_ASSERT(pt_plan.cmds[1] == d_p1_l2);
        TEST_ASSERT(pt_plan.cmds[2] == copy1);
        TEST_ASSERT(pt_plan.cmds[3] == copy2);
        TEST_ASSERT(pt_plan.cmds[4] == d_p1_l1);
        TEST_ASSERT(pt_plan.cmds[5] == d_p2b);
        TEST_ASSERT(pt_plan.cmds[6] == host);
        for (size_t i = 0; i < 7; i++)
            TEST_ASSERT(pt_plan.cmds[i]->layer == (uint32_t)i);
    }

    return 0;
}

// -----------------------------------------------------------------------------
// BufferStateNode & barrier emission
// -----------------------------------------------------------------------------

static uint64_t buf_handle_value(VkBuffer b)
{
    return ncnn::vk_handle_to_u64(b);
}

static int test_buffer_state_node()
{
    const VkBuffer buffer = handle_from_u64<VkBuffer>(0x60001000ULL);
    const uint64_t buffer_u64 = buf_handle_value(buffer);
    const ncnn::ByteRange R(0, 64);

    // fresh buffer: no barrier on first read or write
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.empty());
        TEST_ASSERT(war == 0);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].range == R);
        TEST_ASSERT(node.views[0].value.write_access == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(node.views[0].value.write_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(node.views[0].value.read_access == 0);
        TEST_ASSERT(node.views[0].value.read_stage == 0);
        TEST_ASSERT(node.views[0].value.write_made_available == false);
    }
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.empty());
        TEST_ASSERT(war == 0);
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].value.read_access == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(node.views[0].value.read_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(node.views[0].value.write_access == 0);
    }

    // W -> R -> W: write barrier then pure WAR with zero src access
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 0);
        TEST_ASSERT(war == 0);

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        TEST_ASSERT(war == 0);
        {
            const ncnn::VkBufferBarrierEmission& em = barriers[0];
            TEST_ASSERT(em.barrier.buffer == buffer);
            TEST_ASSERT(em.barrier.offset == 0);
            TEST_ASSERT(em.barrier.size == 64);
            TEST_ASSERT(em.barrier.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
            TEST_ASSERT(em.barrier.dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
            TEST_ASSERT(em.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            TEST_ASSERT(em.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        TEST_ASSERT(node.views[0].value.write_made_available == true);
        TEST_ASSERT(node.views[0].value.read_access == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(node.views[0].value.read_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 2);
        TEST_ASSERT(war == 1);
        {
            const ncnn::VkBufferBarrierEmission& em = barriers[1];
            TEST_ASSERT(em.barrier.buffer == buffer);
            TEST_ASSERT(em.barrier.offset == 0);
            TEST_ASSERT(em.barrier.size == 64);
            TEST_ASSERT(em.barrier.srcAccessMask == 0);
            TEST_ASSERT(em.barrier.dstAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
            TEST_ASSERT(em.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            TEST_ASSERT(em.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        TEST_ASSERT(node.views[0].value.read_access == 0);
        TEST_ASSERT(node.views[0].value.read_stage == 0);
        TEST_ASSERT(node.views[0].value.write_made_available == false);
    }

    // multiple readers in the same layer emit only one barrier
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        TEST_ASSERT(war == 0);
    }

    // multi-read-stage tracking
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 0);

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        TEST_ASSERT(barriers[0].barrier.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[0].barrier.dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(barriers[0].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(barriers[0].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 2);
        TEST_ASSERT(barriers[1].barrier.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[1].barrier.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT);
        TEST_ASSERT(barriers[1].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(barriers[1].dst_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);

        TEST_ASSERT(node.views[0].value.read_access == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT));
        TEST_ASSERT(node.views[0].value.read_stage == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT));

        node.transition(R, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 3);
        TEST_ASSERT(war == 1);
        TEST_ASSERT(barriers[2].barrier.srcAccessMask == 0);
        TEST_ASSERT(barriers[2].barrier.dstAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[2].src_stage == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT));
        TEST_ASSERT(barriers[2].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // sub-range state splitting and coalescing back
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;

        node.transition(ncnn::ByteRange(0, 128), 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.empty());
        TEST_ASSERT(node.views.size() == 1);

        node.transition(ncnn::ByteRange(32, 96), 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        TEST_ASSERT(barriers[0].barrier.offset == 32);
        TEST_ASSERT(barriers[0].barrier.size == 64);
        TEST_ASSERT(barriers[0].barrier.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[0].barrier.dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(node.views.size() == 3);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 32));
        TEST_ASSERT(node.views[1].range == ncnn::ByteRange(32, 96));
        TEST_ASSERT(node.views[2].range == ncnn::ByteRange(96, 128));
        TEST_ASSERT(node.views[0].value.write_made_available == false);
        TEST_ASSERT(node.views[1].value.write_made_available == true);
        TEST_ASSERT(node.views[1].value.read_access == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(node.views[2].value.write_made_available == false);

        node.transition(ncnn::ByteRange(32, 96), 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 2);
        TEST_ASSERT(war == 1);
        TEST_ASSERT(barriers[1].barrier.offset == 32);
        TEST_ASSERT(barriers[1].barrier.size == 64);
        TEST_ASSERT(barriers[1].barrier.srcAccessMask == 0);
        // the subrange is coalesced back with both tails
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].range == ncnn::ByteRange(0, 128));
        TEST_ASSERT(node.views[0].value.write_access == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(node.views[0].value.read_access == 0);
        TEST_ASSERT(node.views[0].value.write_made_available == false);
    }

    // cross-batch init state handling
    {
        // already in the requested read state: no barrier
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(R, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.empty());
        TEST_ASSERT(node.views.size() == 1);
        TEST_ASSERT(node.views[0].value.read_access == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(node.views[0].value.read_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    {
        // pending write from a previous batch: RAW barrier
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(R, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, false, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        TEST_ASSERT(barriers[0].barrier.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[0].barrier.dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(barriers[0].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(barriers[0].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(war == 0);
    }
    {
        // pending write from a previous batch: WAW barrier on write
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(R, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.size() == 1);
        TEST_ASSERT(barriers[0].barrier.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[0].barrier.dstAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(barriers[0].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(barriers[0].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    {
        // zero access / zero stage is also fresh
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(R, 0, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.empty());
        TEST_ASSERT(war == 0);
    }

    // empty range is a no-op
    {
        ncnn::BufferStateNode node;
        std::vector<ncnn::VkBufferBarrierEmission> barriers;
        uint64_t war = 0;
        node.transition(ncnn::ByteRange(16, 16), 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true, barriers, war, buffer);
        TEST_ASSERT(barriers.empty());
        TEST_ASSERT(node.views.empty());
    }

    (void)buffer_u64;
    return 0;
}

static int test_reorder_barrier_emission_and_stats()
{
    const uint64_t BUF_A = 0x70001000ULL;
    const uint64_t BUF_B = 0x70002000ULL;

    // fresh buffer emits no barrier for first write
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);
        TEST_ASSERT(plan.stats.layer_count == 1);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 0);
        TEST_ASSERT(plan.stats.image_barrier_count == 0);
        TEST_ASSERT(plan.stats.barrier_batch_count == 0);
        TEST_ASSERT(plan.stats.war_zero_flush_count == 0);
        TEST_ASSERT(plan.buf_barriers.empty());
        TEST_ASSERT(plan.batches.empty());
    }

    // fresh buffer emits no barrier for first read
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);
        TEST_ASSERT(plan.stats.layer_count == 1);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 0);
        TEST_ASSERT(plan.batches.empty());
    }

    // W -> R -> W produces a visibility barrier followed by a pure WAR
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(c2->layer == 2);
        TEST_ASSERT(plan.stats.cmd_count == 3);
        TEST_ASSERT(plan.stats.layer_count == 3);
        TEST_ASSERT(plan.stats.barrier_batch_count == 2);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 2);
        TEST_ASSERT(plan.stats.image_barrier_count == 0);
        TEST_ASSERT(plan.stats.war_zero_flush_count == 1);
        TEST_ASSERT(plan.stats.dispatch_count == 3);
        TEST_ASSERT(plan.stats.copy_count == 0);
        TEST_ASSERT(plan.stats.max_layer_width == 1);
        TEST_ASSERT(plan.stats.reorder_time_us >= 0.0);

        TEST_ASSERT(plan.buf_barriers.size() == 2);
        TEST_ASSERT(plan.buf_barriers[0].srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
        TEST_ASSERT(plan.buf_barriers[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(plan.buf_barriers[1].srcAccessMask == 0);
        TEST_ASSERT(plan.buf_barriers[1].dstAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
        TEST_ASSERT(plan.batches.size() == 2);
        TEST_ASSERT(plan.batches[0].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[0].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[1].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[1].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    // multiple readers in the same layer are deduplicated
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(c2->layer == 1);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 1);
        TEST_ASSERT(plan.stats.barrier_batch_count == 1);
        TEST_ASSERT(plan.stats.war_zero_flush_count == 0);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
        TEST_ASSERT(plan.batches[0].buffer_count == 1);
        TEST_ASSERT(plan.batches[0].buffer_offset + plan.batches[0].buffer_count <= plan.buf_barriers.size());
    }

    // multi-read-stage tracking through the full planner
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, BUF_A, 0, 64, false, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        ncnn::VkReorderCmd* c3 = alloc_dispatch(r);
        set_buffer_access(r, c3, BUF_A, 0, 64, true, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(c2->layer == 1);
        TEST_ASSERT(c3->layer == 2);
        TEST_ASSERT(plan.stats.layer_count == 3);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 3);
        TEST_ASSERT(plan.stats.barrier_batch_count == 3);
        TEST_ASSERT(plan.stats.war_zero_flush_count == 1);

        // layer 1 emits two barriers with different dst stages, both seeing W0
        TEST_ASSERT(plan.buf_barriers.size() == 3);
        TEST_ASSERT(plan.buf_barriers[0].srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(plan.buf_barriers[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(plan.buf_barriers[1].srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(plan.buf_barriers[1].dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT);
        // layer 2 emits a pure WAR that waits on both read stages
        TEST_ASSERT(plan.buf_barriers[2].srcAccessMask == 0);
        TEST_ASSERT(plan.buf_barriers[2].dstAccessMask == VK_ACCESS_SHADER_WRITE_BIT);

        bool found_compute = false;
        bool found_transfer = false;
        bool found_combined_src = false;
        for (size_t i = 0; i < plan.batches.size(); i++)
        {
            const ncnn::VkBarrierBatch& b = plan.batches[i];
            if (b.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && b.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                found_compute = true;
            if (b.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && b.dst_stage == VK_PIPELINE_STAGE_TRANSFER_BIT)
                found_transfer = true;
            if (b.src_stage == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) && b.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                found_combined_src = true;
        }
        TEST_ASSERT(found_compute);
        TEST_ASSERT(found_transfer);
        TEST_ASSERT(found_combined_src);
    }

    // host read sync must never merge with device-only stages
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_buffer_access(r, c0, BUF_A, 0, 64, true, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_buffer_access(r, c1, BUF_B, 0, 64, true, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_buffer_access(r, c2, BUF_A, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ncnn::VkReorderCmd* c3 = alloc_buffer_cmd(r, ncnn::VK_REORDER_CMD_HOST_READ_SYNC);
        set_buffer_access(r, c3, BUF_B, 0, 64, false, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c2->layer == 1);
        TEST_ASSERT(c3->layer == 1);
        TEST_ASSERT(plan.stats.layer_count == 2);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
        TEST_ASSERT(plan.stats.barrier_batch_count == 2);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 2);
        TEST_ASSERT(plan.stats.dispatch_count == 3);
        TEST_ASSERT(plan.batches.size() == 2);

        // layer 0 has no barriers, layer 1 has two separate batches
        TEST_ASSERT(plan.layers[0].barrier_batch_count == 0);
        TEST_ASSERT(plan.layers[1].barrier_batch_count == 2);

        bool host_batch_ok = false;
        bool device_batch_ok = false;
        for (size_t i = 0; i < plan.batches.size(); i++)
        {
            const ncnn::VkBarrierBatch& b = plan.batches[i];
            if (b.dst_stage == VK_PIPELINE_STAGE_HOST_BIT)
            {
                // host stage must be isolated in its own batch
                TEST_ASSERT(b.dst_stage == VK_PIPELINE_STAGE_HOST_BIT);
                TEST_ASSERT(b.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                TEST_ASSERT(b.image_count == 0);
                TEST_ASSERT(b.buffer_count == 1);
                const VkBufferMemoryBarrier& mb = plan.buf_barriers[b.buffer_offset];
                TEST_ASSERT(buf_handle_value(mb.buffer) == BUF_B);
                TEST_ASSERT(mb.dstAccessMask == VK_ACCESS_HOST_READ_BIT);
                TEST_ASSERT(mb.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
                host_batch_ok = true;
            }
            else
            {
                TEST_ASSERT((b.dst_stage & VK_PIPELINE_STAGE_HOST_BIT) == 0);
                TEST_ASSERT(b.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                TEST_ASSERT(b.buffer_count == 1);
                device_batch_ok = true;
            }
        }
        TEST_ASSERT(host_batch_ok);
        TEST_ASSERT(device_batch_ok);
    }

    // image barriers, resolved desc layouts, final image state
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        ncnn::VkImageMemory img_mem;
        memset(&img_mem, 0, sizeof(img_mem));
        const uint64_t IMG = 0x7000A000ULL;
        img_mem.image = handle_from_u64<VkImage>(IMG);

        ncnn::VkReorderDescImage desc0[1];
        ncnn::VkReorderDescImage desc1[1];
        ncnn::VkReorderDescImage desc2[1];
        ncnn::VkReorderDescImage desc3[1];
        memset(desc0, 0, sizeof(desc0));
        memset(desc1, 0, sizeof(desc1));
        memset(desc2, 0, sizeof(desc2));
        memset(desc3, 0, sizeof(desc3));
        for (int i = 0; i < 4; i++)
        {
            ncnn::VkReorderDescImage* d = (i == 0) ? desc0 : (i == 1) ? desc1
                                                         : (i == 2)   ? desc2
                                                                      : desc3;
            d[0].image_mem = &img_mem;
            d[0].image_view = handle_from_u64<VkImageView>(0x7000B000ULL + (uint64_t)i);
            d[0].is_dummy = false;
            d[0].is_readonly_sampler = false;
        }
        desc0[0].fallback_layout = VK_IMAGE_LAYOUT_GENERAL;
        desc1[0].fallback_layout = VK_IMAGE_LAYOUT_GENERAL;
        desc2[0].fallback_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        desc3[0].fallback_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        set_image_access(r, c0, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        c0->dispatch.desc_images = desc0;
        c0->dispatch.desc_image_count = 1;

        ncnn::VkReorderCmd* c1 = alloc_dispatch(r);
        set_image_access(r, c1, &img_mem, IMG, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        c1->dispatch.desc_images = desc1;
        c1->dispatch.desc_image_count = 1;

        ncnn::VkReorderCmd* c2 = alloc_dispatch(r);
        set_image_access(r, c2, &img_mem, IMG, VK_IMAGE_LAYOUT_GENERAL, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        c2->dispatch.desc_images = desc2;
        c2->dispatch.desc_image_count = 1;

        ncnn::VkReorderCmd* c3 = alloc_dispatch(r);
        set_image_access(r, c3, &img_mem, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        c3->dispatch.desc_images = desc3;
        c3->dispatch.desc_image_count = 1;

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(c2->layer == 2);
        TEST_ASSERT(c3->layer == 3);

        // resolved layout reflects the layer-local state, not a later layer nor fallback
        TEST_ASSERT(desc0[0].resolved_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TEST_ASSERT(desc1[0].resolved_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        TEST_ASSERT(desc2[0].resolved_layout == VK_IMAGE_LAYOUT_GENERAL);
        TEST_ASSERT(desc3[0].resolved_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        TEST_ASSERT(plan.stats.cmd_count == 4);
        TEST_ASSERT(plan.stats.layer_count == 4);
        TEST_ASSERT(plan.stats.image_barrier_count == 4);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 0);
        TEST_ASSERT(plan.stats.barrier_batch_count == 4);
        TEST_ASSERT(plan.stats.war_zero_flush_count == 1);
        TEST_ASSERT(plan.stats.dispatch_count == 4);
        TEST_ASSERT(plan.stats.copy_count == 0);
        TEST_ASSERT(plan.stats.max_layer_width == 1);

        TEST_ASSERT(plan.img_barriers.size() == 4);
        const VkImage BImg = handle_from_u64<VkImage>(IMG);
        for (int i = 0; i < 4; i++)
        {
            TEST_ASSERT(plan.img_barriers[i].image == BImg);
            TEST_ASSERT(plan.img_barriers[i].subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT);
            TEST_ASSERT(plan.img_barriers[i].subresourceRange.levelCount == 1);
            TEST_ASSERT(plan.img_barriers[i].subresourceRange.layerCount == 1);
        }
        TEST_ASSERT(plan.img_barriers[0].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
        TEST_ASSERT(plan.img_barriers[0].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TEST_ASSERT(plan.img_barriers[0].srcAccessMask == 0);
        TEST_ASSERT(plan.img_barriers[1].oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TEST_ASSERT(plan.img_barriers[1].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        TEST_ASSERT(plan.img_barriers[1].srcAccessMask == 0);
        TEST_ASSERT(plan.img_barriers[2].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        TEST_ASSERT(plan.img_barriers[2].newLayout == VK_IMAGE_LAYOUT_GENERAL);
        TEST_ASSERT(plan.img_barriers[2].srcAccessMask == 0);
        TEST_ASSERT(plan.img_barriers[3].oldLayout == VK_IMAGE_LAYOUT_GENERAL);
        TEST_ASSERT(plan.img_barriers[3].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TEST_ASSERT(plan.img_barriers[3].srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));

        TEST_ASSERT(plan.batches.size() == 4);
        TEST_ASSERT(plan.batches[0].src_stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        TEST_ASSERT(plan.batches[0].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[1].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[1].dst_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);
        TEST_ASSERT(plan.batches[2].src_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);
        TEST_ASSERT(plan.batches[2].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[3].src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.batches[3].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        for (int i = 0; i < 4; i++)
        {
            TEST_ASSERT(plan.batches[i].buffer_count == 0);
            TEST_ASSERT(plan.batches[i].image_count == 1);
        }

        TEST_ASSERT(plan.final_images.size() == 1);
        const ncnn::ImageState& st = plan.final_images[0];
        TEST_ASSERT(st.initialized);
        TEST_ASSERT(st.image == BImg);
        TEST_ASSERT(st.image_mem == &img_mem);
        TEST_ASSERT(st.cur_access == VK_ACCESS_SHADER_READ_BIT);
        TEST_ASSERT(st.cur_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(st.cur_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // dummy descriptor image resolves to its fallback layout
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);
        ncnn::VkReorderDescImage desc[1];
        memset(desc, 0, sizeof(desc));
        desc[0].image_mem = 0;
        desc[0].image_view = 0;
        desc[0].is_dummy = true;
        desc[0].fallback_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r);
        c0->dispatch.desc_images = desc;
        c0->dispatch.desc_image_count = 1;

        Plan plan;
        plan.build(r);
        TEST_ASSERT(desc[0].resolved_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        TEST_ASSERT(plan.stats.layer_count == 1);
    }

    // combined stats scenario: copy + dispatch + fence + host sync
    {
        ncnn::VkCommandReorderer r;
        r.set_mode(ncnn::VK_CMD_REORDER_FULL);

        // c0: copy BUF_A -> BUF_B (layer 0, no barriers)
        ncnn::VkReorderCmd* c0 = alloc_buffer_cmd(r, ncnn::VK_REORDER_CMD_COPY_BUFFER);
        {
            ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
            memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
            accesses[0].buffer = handle_from_u64<VkBuffer>(BUF_A);
            accesses[0].size = 64;
            accesses[0].dst_access = VK_ACCESS_TRANSFER_READ_BIT;
            accesses[0].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            accesses[0].is_write = false;
            accesses[1].buffer = handle_from_u64<VkBuffer>(BUF_B);
            accesses[1].size = 64;
            accesses[1].dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
            accesses[1].dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            accesses[1].is_write = true;
            c0->buffer_accesses = accesses;
            c0->buffer_access_count = 2;
        }
        // c1: dispatch write BUF_C (layer 0)
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r, 0x100, 0x10, 11);
        set_buffer_access(r, c1, 0x70003000ULL, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        // c2: dispatch read BUF_B (layer 1, barrier TRANSFER -> COMPUTE)
        ncnn::VkReorderCmd* c2 = alloc_dispatch(r, 0x100, 0x10, 7);
        set_buffer_access(r, c2, BUF_B, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        // c2b: dispatch read BUF_C (layer 1, barrier COMPUTE -> COMPUTE)
        ncnn::VkReorderCmd* c2b = alloc_dispatch(r, 0x200, 0x20, 3);
        set_buffer_access(r, c2b, 0x70003000ULL, 0, 64, false, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        // c3: fence
        ncnn::VkReorderCmd* c3 = r.alloc_cmd(ncnn::VK_REORDER_CMD_BARRIER_FENCE);
        // c4: dispatch write BUF_D (layer 3)
        ncnn::VkReorderCmd* c4 = alloc_dispatch(r, 0x100, 0x10, 5);
        const uint64_t BUF_D = 0x70004000ULL;
        set_buffer_access(r, c4, BUF_D, 0, 64, true, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        // c5: host read sync on BUF_D (layer 4)
        ncnn::VkReorderCmd* c5 = alloc_buffer_cmd(r, ncnn::VK_REORDER_CMD_HOST_READ_SYNC);
        set_buffer_access(r, c5, BUF_D, 0, 64, false, VK_ACCESS_HOST_READ_BIT, VK_PIPELINE_STAGE_HOST_BIT);

        Plan plan;
        plan.build(r);

        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 0);
        TEST_ASSERT(c2->layer == 1);
        TEST_ASSERT(c2b->layer == 1);
        TEST_ASSERT(c3->layer == 2);
        TEST_ASSERT(c4->layer == 3);
        TEST_ASSERT(c5->layer == 4);

        TEST_ASSERT(plan.stats.cmd_count == 7);
        TEST_ASSERT(plan.stats.layer_count == 5);
        TEST_ASSERT(plan.stats.dispatch_count == 4);
        TEST_ASSERT(plan.stats.copy_count == 1);
        // Layer 1 merges device-only TRANSFER->COMPUTE and COMPUTE->COMPUTE into 1 batch;
        // Layer 4 keeps COMPUTE->HOST isolated in its own batch.
        TEST_ASSERT(plan.stats.barrier_batch_count == 2);
        TEST_ASSERT(plan.stats.buffer_barrier_count == 3);
        TEST_ASSERT(plan.stats.image_barrier_count == 0);
        TEST_ASSERT(plan.stats.war_zero_flush_count == 0);
        TEST_ASSERT(plan.stats.max_layer_width == 2);
        TEST_ASSERT(plan.stats.reorder_time_us >= 0.0);

        TEST_ASSERT(plan.layers.size() == 5);
        TEST_ASSERT(plan.layers[0].cmd_count == 2);
        TEST_ASSERT(plan.layers[1].cmd_count == 2);
        TEST_ASSERT(plan.layers[1].barrier_batch_count == 1);
        TEST_ASSERT(plan.batches[plan.layers[1].barrier_batch_offset].src_stage == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT));
        TEST_ASSERT(plan.batches[plan.layers[1].barrier_batch_offset].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(plan.layers[2].cmd_count == 1);
        TEST_ASSERT(plan.layers[3].cmd_count == 1);
        TEST_ASSERT(plan.layers[4].cmd_count == 1);
        TEST_ASSERT(plan.layers[4].barrier_batch_count == 1);
        TEST_ASSERT(plan.batches[plan.layers[4].barrier_batch_offset].dst_stage == VK_PIPELINE_STAGE_HOST_BIT);
        TEST_ASSERT(plan.cmds[plan.layers[2].cmd_offset]->kind == ncnn::VK_REORDER_CMD_BARRIER_FENCE);

        uint32_t cmd_offset = 0;
        uint32_t batch_offset = 0;
        for (size_t i = 0; i < plan.layers.size(); i++)
        {
            const ncnn::VkReorderLayerPlan& lp = plan.layers[i];
            TEST_ASSERT(lp.cmd_offset == cmd_offset);
            cmd_offset += lp.cmd_count;
            TEST_ASSERT(lp.barrier_batch_offset == batch_offset);
            batch_offset += lp.barrier_batch_count;
        }
        TEST_ASSERT(cmd_offset == plan.cmds.size());
        TEST_ASSERT(batch_offset == plan.batches.size());

        // barrier offsets are contiguous within the flattened arrays
        uint32_t expected_buf_offset = 0;
        uint32_t expected_img_offset = 0;
        for (size_t i = 0; i < plan.batches.size(); i++)
        {
            const ncnn::VkBarrierBatch& b = plan.batches[i];
            TEST_ASSERT(b.buffer_offset == expected_buf_offset);
            expected_buf_offset += b.buffer_count;
            TEST_ASSERT(b.image_offset == expected_img_offset);
            expected_img_offset += b.image_count;
        }
        TEST_ASSERT(expected_buf_offset == plan.buf_barriers.size());
        TEST_ASSERT(expected_img_offset == plan.img_barriers.size());
    }

    return 0;
}

static int test_reorder_edge_cases()
{
    // 1. VK_WHOLE_SIZE / offset+size overflow must emit a VK_WHOLE_SIZE barrier in Step 2
    {
        const uint64_t BUF = 0x90010000ULL;
        ncnn::VkCommandReorderer r;
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r, 10, 1);
        set_buffer_access(r, c0, BUF, 64, VK_WHOLE_SIZE, true,
                          VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        ncnn::VkReorderCmd* c1 = alloc_dispatch(r, 10, 1);
        set_buffer_access(r, c1, BUF, 64, VK_WHOLE_SIZE, false,
                          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan p;
        p.build(r);

        TEST_ASSERT(p.layers.size() == 2);
        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(p.buf_barriers.size() == 1);
        TEST_ASSERT(p.buf_barriers[0].offset == 64);
        TEST_ASSERT(p.buf_barriers[0].size == VK_WHOLE_SIZE);
        TEST_ASSERT(p.buf_barriers[0].srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT);
        TEST_ASSERT(p.buf_barriers[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
    }

    // 2. Single command with [WRITE, READ] overlapping ranges must still leave state written
    //    so a subsequent reader receives a RAW barrier
    {
        const uint64_t BUF = 0x90020000ULL;
        ncnn::VkCommandReorderer r;
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r, 20, 1);
        ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
        memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
        accesses[0].buffer = handle_from_u64<VkBuffer>(BUF);
        accesses[0].offset = 0;
        accesses[0].size = 128;
        accesses[0].init_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        accesses[0].dst_access = VK_ACCESS_SHADER_WRITE_BIT;
        accesses[0].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        accesses[0].is_write = true;

        accesses[1].buffer = handle_from_u64<VkBuffer>(BUF);
        accesses[1].offset = 0;
        accesses[1].size = 128;
        accesses[1].init_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        accesses[1].dst_access = VK_ACCESS_SHADER_READ_BIT;
        accesses[1].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        accesses[1].is_write = false;

        c0->buffer_accesses = accesses;
        c0->buffer_access_count = 2;

        ncnn::VkReorderCmd* c1 = alloc_dispatch(r, 20, 1);
        set_buffer_access(r, c1, BUF, 0, 128, false,
                          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan p;
        p.build(r);

        TEST_ASSERT(p.layers.size() == 2);
        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
        TEST_ASSERT(p.layers[0].barrier_batch_count == 0);
        TEST_ASSERT(p.layers[1].barrier_batch_count == 1);
        TEST_ASSERT(p.buf_barriers.size() == 1);
        TEST_ASSERT((p.buf_barriers[0].srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) != 0);
        TEST_ASSERT(p.buf_barriers[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
    }

    // 2b. Single command with [READ, WRITE] overlapping ranges after TRANSFER_WRITE
    //     must emit a single TRANSFER_WRITE -> SHADER_READ|SHADER_WRITE barrier in layer 0
    {
        const uint64_t BUF = 0x90025000ULL;
        ncnn::VkCommandReorderer r;
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r, 21, 1);
        ncnn::VkReorderBufferAccess* accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
        memset(accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
        accesses[0].buffer = handle_from_u64<VkBuffer>(BUF);
        accesses[0].offset = 0;
        accesses[0].size = 128;
        accesses[0].init_access = VK_ACCESS_TRANSFER_WRITE_BIT;
        accesses[0].init_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        accesses[0].dst_access = VK_ACCESS_SHADER_READ_BIT;
        accesses[0].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        accesses[0].is_write = false;

        accesses[1].buffer = handle_from_u64<VkBuffer>(BUF);
        accesses[1].offset = 0;
        accesses[1].size = 128;
        accesses[1].init_access = VK_ACCESS_TRANSFER_WRITE_BIT;
        accesses[1].init_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        accesses[1].dst_access = VK_ACCESS_SHADER_WRITE_BIT;
        accesses[1].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        accesses[1].is_write = true;

        c0->buffer_accesses = accesses;
        c0->buffer_access_count = 2;

        Plan p;
        p.build(r);

        TEST_ASSERT(p.layers.size() == 1);
        TEST_ASSERT(p.layers[0].barrier_batch_count == 1);
        TEST_ASSERT(p.buf_barriers.size() == 1);
        TEST_ASSERT(p.batches[0].src_stage == VK_PIPELINE_STAGE_TRANSFER_BIT);
        TEST_ASSERT(p.batches[0].dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        TEST_ASSERT(p.buf_barriers[0].srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
        TEST_ASSERT(p.buf_barriers[0].dstAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
    }

    // 3. Image access with discard_old_layout=true must not share a layer with a concurrent reader
    {
        const uint64_t IMG = 0x90030000ULL;
        ncnn::VkCommandReorderer r;

        ncnn::VkReorderCmd* c0 = alloc_dispatch(r, 30, 1);
        set_image_access(r, c0, 0, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);

        ncnn::VkReorderCmd* c1 = alloc_dispatch(r, 30, 1);
        set_image_access(r, c1, 0, IMG, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);

        Plan p;
        p.build(r);

        TEST_ASSERT(p.layers.size() == 2);
        TEST_ASSERT(c0->layer == 0);
        TEST_ASSERT(c1->layer == 1);
    }

    // 4. P1 regression: readers reordered across layers must still initialize from pre-batch write state
    {
        const uint64_t BUF_A = 0x90040000ULL;
        const uint64_t BUF_B = 0x90041000ULL;
        ncnn::VkCommandReorderer r;

        // prev writes A in layer 0
        ncnn::VkReorderCmd* c_prev = alloc_dispatch(r, 40, 1);
        set_buffer_access(r, c_prev, BUF_A, 0, 256, true,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);

        // c0 reads A (depends on c_prev -> layer 1) and reads B (initially shader-written)
        ncnn::VkReorderCmd* c0 = alloc_dispatch(r, 41, 2);
        c0->buffer_accesses = r.arena().alloc_array<ncnn::VkReorderBufferAccess>(2);
        c0->buffer_access_count = 2;
        memset(c0->buffer_accesses, 0, sizeof(ncnn::VkReorderBufferAccess) * 2);
        c0->buffer_accesses[0].buffer = handle_from_u64<VkBuffer>(BUF_A);
        c0->buffer_accesses[0].offset = 0;
        c0->buffer_accesses[0].size = 256;
        c0->buffer_accesses[0].init_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        c0->buffer_accesses[0].init_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        c0->buffer_accesses[0].dst_access = VK_ACCESS_SHADER_READ_BIT;
        c0->buffer_accesses[0].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        c0->buffer_accesses[0].is_write = false;
        c0->buffer_accesses[1].buffer = handle_from_u64<VkBuffer>(BUF_B);
        c0->buffer_accesses[1].offset = 0;
        c0->buffer_accesses[1].size = 256;
        c0->buffer_accesses[1].init_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        c0->buffer_accesses[1].init_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        c0->buffer_accesses[1].dst_access = VK_ACCESS_SHADER_READ_BIT;
        c0->buffer_accesses[1].dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        c0->buffer_accesses[1].is_write = false;

        // c1 reads B only (moves to layer 0) and simulates live-mutated read-only init_access
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r, 42, 1);
        set_buffer_access(r, c1, BUF_B, 0, 256, false,
                          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan p;
        p.build(r);

        TEST_ASSERT(p.layers.size() == 2);
        TEST_ASSERT(c1->layer == 0);
        TEST_ASSERT(c0->layer == 1);

        int buf_b_layer0_raw = 0;
        for (uint32_t bi = 0; bi < p.layers[0].barrier_batch_count; bi++)
        {
            const ncnn::VkBarrierBatch& batch = p.batches[p.layers[0].barrier_batch_offset + bi];
            for (uint32_t k = 0; k < batch.buffer_count; k++)
            {
                const VkBufferMemoryBarrier& bm = p.buf_barriers[batch.buffer_offset + k];
                if (ncnn::vk_handle_to_u64(bm.buffer) == BUF_B)
                {
                    TEST_ASSERT(bm.srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
                    TEST_ASSERT(bm.dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
                    TEST_ASSERT(batch.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    TEST_ASSERT(batch.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    buf_b_layer0_raw++;
                }
            }
        }
        TEST_ASSERT(buf_b_layer0_raw == 1);

        int buf_b_layer1_barriers = 0;
        for (uint32_t bi = 0; bi < p.layers[1].barrier_batch_count; bi++)
        {
            const ncnn::VkBarrierBatch& batch = p.batches[p.layers[1].barrier_batch_offset + bi];
            for (uint32_t k = 0; k < batch.buffer_count; k++)
            {
                if (ncnn::vk_handle_to_u64(p.buf_barriers[batch.buffer_offset + k].buffer) == BUF_B)
                    buf_b_layer1_barriers++;
            }
        }
        TEST_ASSERT(buf_b_layer1_barriers == 0);
    }

    // 5. P1 regression: capture_initial_buffer_state protects disjoint sub-range reads after write mutation
    {
        const uint64_t BUF = 0x90050000ULL;
        ncnn::VkCommandReorderer r;

        r.capture_initial_buffer_state((VkBuffer)(uintptr_t)BUF, 0, 256,
                                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        // c0 writes [0, 128) in TRANSFER stage (simulating full-object write mutating live VkBufferMemory)
        ncnn::VkReorderCmd* c0 = r.alloc_cmd(ncnn::VK_REORDER_CMD_COPY_BUFFER);
        set_buffer_access(r, c0, BUF, 0, 128, true,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        // c1 reads disjoint [128, 256) with polluted init_access=TRANSFER_WRITE@TRANSFER
        ncnn::VkReorderCmd* c1 = alloc_dispatch(r, 50, 1);
        set_buffer_access(r, c1, BUF, 128, 128, false,
                          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        Plan p;
        p.build(r);

        TEST_ASSERT(p.layers.size() == 1);
        int sub_hi_found = 0;
        for (uint32_t bi = 0; bi < p.layers[0].barrier_batch_count; bi++)
        {
            const ncnn::VkBarrierBatch& batch = p.batches[p.layers[0].barrier_batch_offset + bi];
            for (uint32_t k = 0; k < batch.buffer_count; k++)
            {
                const VkBufferMemoryBarrier& bm = p.buf_barriers[batch.buffer_offset + k];
                if (ncnn::vk_handle_to_u64(bm.buffer) == BUF && bm.offset == 128 && bm.size == 128)
                {
                    TEST_ASSERT(bm.srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT));
                    TEST_ASSERT(batch.src_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    TEST_ASSERT(batch.dst_stage == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    sub_hi_found++;
                }
            }
        }
        TEST_ASSERT(sub_hi_found == 1);

        // Also verify initially clean (0, 0) range is preserved against polluted later init_access
        r.reset();
        r.capture_initial_buffer_state((VkBuffer)(uintptr_t)BUF, 0, 256, 0, 0);

        ncnn::VkReorderCmd* w0 = alloc_dispatch(r, 51, 1);
        set_buffer_access(r, w0, BUF, 0, 128, true,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 0);

        ncnn::VkReorderCmd* r1 = alloc_dispatch(r, 52, 1);
        set_buffer_access(r, r1, BUF, 128, 128, false,
                          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        Plan p2;
        p2.build(r);

        TEST_ASSERT(p2.layers.size() == 1);
        TEST_ASSERT(p2.buf_barriers.empty());
    }

    return 0;
}

int main()
{
    struct TestCase
    {
        const char* name;
        int (*fn)();
    };

    const TestCase tests[] = {
        {"command_arena", test_command_arena},
        {"small_range_vec", test_small_range_vec},
        {"flat_handle_map", test_flat_handle_map},
        {"buffer_track_node", test_buffer_track_node},
        {"reorder_scheduling_buffers", test_reorder_scheduling_buffers},
        {"reorder_scheduling_inplace_and_batch", test_reorder_scheduling_inplace_and_batch},
        {"reorder_scheduling_images", test_reorder_scheduling_images},
        {"reorder_scheduling_fence_and_limits", test_reorder_scheduling_fence_and_limits},
        {"reorder_scheduling_passthrough_and_clustering", test_reorder_scheduling_passthrough_and_clustering},
        {"buffer_state_node", test_buffer_state_node},
        {"reorder_barrier_emission_and_stats", test_reorder_barrier_emission_and_stats},
        {"reorder_edge_cases", test_reorder_edge_cases},
    };

    const int test_count = (int)(sizeof(tests) / sizeof(tests[0]));
    int failed = 0;

    for (int i = 0; i < test_count; i++)
    {
        int ret = tests[i].fn();
        if (ret == 0)
        {
            printf("PASS %s\n", tests[i].name);
        }
        else
        {
            fprintf(stderr, "FAIL %s\n", tests[i].name);
            failed++;
        }
    }

    printf("command_reorder offline tests: %d/%d passed\n", test_count - failed, test_count);
    return failed == 0 ? 0 : 1;
}

#endif // NCNN_VULKAN
