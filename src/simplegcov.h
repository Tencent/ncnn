// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SIMPLEGCOV_H
#define NCNN_SIMPLEGCOV_H

#include "platform.h"

#if NCNN_SIMPLEGCOV

#include <stdint.h>

// keep the output of each run separate and merge the counters on the host

#ifdef __cplusplus
extern "C" {
#endif

#if __clang__
// llvm writes one gcda file per translation unit at exit
typedef void (*llvm_gcov_callback)(void);

NCNN_EXPORT void llvm_gcov_init(llvm_gcov_callback writeout, llvm_gcov_callback reset);

NCNN_EXPORT void llvm_gcda_start_file(const char* orig_filename, uint32_t version, uint32_t checksum);

NCNN_EXPORT void llvm_gcda_emit_function(uint32_t ident, uint32_t func_checksum, uint32_t cfg_checksum);

NCNN_EXPORT void llvm_gcda_emit_arcs(uint32_t num_counters, uint64_t* counters);

NCNN_EXPORT void llvm_gcda_summary_info(void);

NCNN_EXPORT void llvm_gcda_end_file(void);
#elif __GNUC__
// gcc writes coverage.gcfn for gcov-tool merge-stream
struct gcov_info;

NCNN_EXPORT void __gcov_init(struct gcov_info* info);
NCNN_EXPORT void __gcov_exit(void);
NCNN_EXPORT void __gcov_merge_add(int64_t* counters, unsigned num);
#endif

#ifdef __cplusplus
}
#endif

#endif // NCNN_SIMPLEGCOV

#endif // NCNN_SIMPLEGCOV_H
