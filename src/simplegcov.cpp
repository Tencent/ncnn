// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "platform.h"

#if NCNN_COVERAGE && NCNN_SIMPLEGCOV

#include "simplegcov.h"

#include <stdio.h>
#include <stdlib.h>

static void dump(const void* data, unsigned size, void* arg)
{
    if (fwrite(data, 1, size, (FILE*)arg) != size)
        abort();
}

#if __clang__
static FILE* gcda = 0;

void llvm_gcov_init(llvm_gcov_callback writeout, llvm_gcov_callback)
{
    if (atexit(writeout))
        abort();
}

void llvm_gcda_start_file(const char* orig_filename, uint32_t version, uint32_t checksum)
{
    gcda = fopen(orig_filename, "wb");
    if (!gcda)
        abort();

    const uint32_t header[] = {0x67636461, version, checksum};
    dump(header, sizeof(header), gcda);
}

void llvm_gcda_emit_function(uint32_t ident, uint32_t func_checksum, uint32_t cfg_checksum)
{
    const uint32_t function[] = {0x01000000, 3, ident, func_checksum, cfg_checksum};
    dump(function, sizeof(function), gcda);
}

void llvm_gcda_emit_arcs(uint32_t num_counters, uint64_t* counters)
{
    const uint32_t arcs[] = {0x01a10000, num_counters * 2};
    dump(arcs, sizeof(arcs), gcda);
    dump(counters, num_counters * sizeof(uint64_t), gcda);
}

void llvm_gcda_summary_info()
{
}

void llvm_gcda_end_file()
{
    if (fclose(gcda))
        abort();

    gcda = 0;
}
#elif __GNUC__
extern "C" {
#include <gcov.h>
}

struct gcov_node
{
    const gcov_info* info;
    gcov_node* next;
};

static gcov_node* head = 0;

void __gcov_init(gcov_info* info)
{
    gcov_node* node = (gcov_node*)malloc(sizeof(gcov_node));
    if (!node)
        abort();

    node->info = info;
    node->next = head;
    head = node;
}

static void filename(const char* name, void* arg)
{
    __gcov_filename_to_gcfn(name, dump, arg);
}

static void* allocate(unsigned size, void*)
{
    return malloc(size);
}

void __gcov_exit()
{
    // gcc calls this once per translation unit
    if (!head)
        return;

    FILE* fp = fopen("coverage.gcfn", "wb");
    if (!fp)
        abort();

    while (head)
    {
        gcov_node* node = head;
        head = node->next;
        __gcov_info_to_gcda(node->info, filename, dump, allocate, fp);
        free(node);
    }

    if (fclose(fp))
        abort();
}
#endif // __clang__

#endif // NCNN_COVERAGE && NCNN_SIMPLEGCOV
