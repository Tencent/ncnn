// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "platform.h"

#if NCNN_SIMPLEGCOV

#include "simplegcov.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE* gcda = 0;

static void dump(const void* data, size_t size)
{
    if (fwrite(data, 1, size, gcda) != size)
        abort();
}

// llvm counts words, gcc 12 and later count bytes
#if __clang__
static const uint32_t gcda_word = 1;
#else
static const uint32_t gcda_word = 4;
#endif

static void write_function(uint32_t ident, uint32_t func_checksum, uint32_t cfg_checksum)
{
    const uint32_t function[] = {0x01000000, 3 * gcda_word, ident, func_checksum, cfg_checksum};
    dump(function, sizeof(function));
}

static void write_arcs(uint32_t num_counters, const uint64_t* counters)
{
    uint32_t length = num_counters * 2 * gcda_word;
#if !__clang__
    // gcc encodes all-zero counters as a negative record length
    uint32_t i = 0;
    for (; i < num_counters; i++)
    {
        if (counters[i] != 0)
            break;
    }
    if (i == num_counters)
    {
        length = 0u - length;
        num_counters = 0;
    }
#endif
    const uint32_t arcs[] = {0x01a10000, length};
    dump(arcs, sizeof(arcs));
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    // gcda stores the low word first
    for (uint32_t i = 0; i < num_counters; i++)
    {
        const uint32_t value[] = {(uint32_t)counters[i], (uint32_t)(counters[i] >> 32)};
        dump(value, sizeof(value));
    }
#else
    if (num_counters)
        dump(counters, num_counters * sizeof(uint64_t));
#endif
}

#if __clang__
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
    dump(header, sizeof(header));
}

void llvm_gcda_emit_function(uint32_t ident, uint32_t func_checksum, uint32_t cfg_checksum)
{
    write_function(ident, func_checksum, cfg_checksum);
}

void llvm_gcda_emit_arcs(uint32_t num_counters, uint64_t* counters)
{
    write_arcs(num_counters, counters);
}

void llvm_gcda_summary_info()
{
}

void llvm_gcda_end_file()
{
    const uint32_t end[] = {0, 0};
    dump(end, sizeof(end));

    if (fclose(gcda))
        abort();

    gcda = 0;
}
#elif __GNUC__
// -fprofile-arcs emits one counter array per function
struct gcov_ctr_info
{
    uint32_t num;
    const uint64_t* values;
};

struct gcov_fn_info
{
    const gcov_info* key;
    uint32_t ident;
    uint32_t lineno_checksum;
    uint32_t cfg_checksum;
    gcov_ctr_info arcs;
};

struct gcov_info
{
    uint32_t version;
    gcov_info* next;
    uint32_t stamp;
    uint32_t checksum;
    const char* filename;
    // gcc 14 added condition coverage and gcc 15 added path coverage
#if __GNUC__ >= 15
    void (*merge[10])(int64_t*, unsigned);
#elif __GNUC__ == 14
    void (*merge[9])(int64_t*, unsigned);
#elif __GNUC__ == 13
    void (*merge[8])(int64_t*, unsigned);
#else
#error simplegcov requires gcc 13 or later for gcov-tool merge-stream
#endif
    uint32_t n_functions;
    const gcov_fn_info* const* functions;
};

static gcov_info* head = 0;

void __gcov_init(gcov_info* info)
{
    info->next = head;
    head = info;
}

void __gcov_merge_add(int64_t*, unsigned)
{
    // gcov-tool merges the streams on the host
}

void __gcov_exit()
{
    // gcc calls this once per translation unit
    if (!head)
        return;

    gcda = fopen("coverage.gcfn", "wb");
    if (!gcda)
        abort();

    while (head)
    {
        const gcov_info* info = head;
        head = info->next;

        const uint32_t len = (uint32_t)strlen(info->filename) + 1;
        const uint32_t gcfn[] = {0x6763666e, info->version, len};
        dump(gcfn, sizeof(gcfn));
        dump(info->filename, len);

        const uint32_t header[] = {0x67636461, info->version, info->stamp, info->checksum};
        dump(header, sizeof(header));

        for (uint32_t i = 0; i < info->n_functions; i++)
        {
            const gcov_fn_info* fn = info->functions[i];
            if (!fn || fn->key != info)
            {
                // keep the slot for a function discarded by the linker
                const uint32_t empty[] = {0x01000000, 0};
                dump(empty, sizeof(empty));
                continue;
            }

            write_function(fn->ident, fn->lineno_checksum, fn->cfg_checksum);
            write_arcs(fn->arcs.num, fn->arcs.values);
        }

        const uint32_t end = 0;
        dump(&end, sizeof(end));
    }

    if (fclose(gcda))
        abort();

    gcda = 0;
}
#else
#error simplegcov requires clang or gcc
#endif // __clang__

#endif // NCNN_SIMPLEGCOV
