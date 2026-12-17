// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <gcov.h>
#include <stdio.h>
#include <stdlib.h>

extern const struct gcov_info* const __start_gcov_info[];
extern const struct gcov_info* const __stop_gcov_info[];

static void dump(const void* data, unsigned size, void* arg)
{
    fwrite(data, 1, size, (FILE*)arg);
}

static void filename(const char* name, void* arg)
{
    __gcov_filename_to_gcfn(name, dump, arg);
}

static void* allocate(unsigned size, void* arg)
{
    return malloc(size);
}

__attribute__((destructor)) static void dump_coverage(void)
{
    FILE* fp = fopen("coverage.gcfn", "wb");
    if (!fp)
        abort();

    for (const struct gcov_info* const* p = __start_gcov_info; p != __stop_gcov_info; p++)
        __gcov_info_to_gcda(*p, filename, dump, allocate, fp);

    if (fclose(fp))
        abort();
}
