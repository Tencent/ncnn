// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PNNX_FILEIO_H
#define PNNX_FILEIO_H

#include <stdint.h>
#include <stdio.h>
#include <limits>

namespace pnnx {

static inline int64_t file_tell(FILE* fp)
{
#ifdef _WIN32
    return _ftelli64(fp);
#else
    return ftello(fp);
#endif
}

static inline bool file_seek(FILE* fp, uint64_t offset, int origin)
{
#ifdef _WIN32
    if (offset > (uint64_t)std::numeric_limits<int64_t>::max())
        return false;
    return _fseeki64(fp, (int64_t)offset, origin) == 0;
#else
    if (offset > (uint64_t)std::numeric_limits<off_t>::max())
        return false;
    return fseeko(fp, (off_t)offset, origin) == 0;
#endif
}

static inline bool get_remaining_file_size(FILE* fp, size_t& size)
{
    const int64_t pos = file_tell(fp);
    if (pos < 0 || !file_seek(fp, 0, SEEK_END))
        return false;

    const int64_t end = file_tell(fp);
    if (!file_seek(fp, pos, SEEK_SET) || end < pos || (uint64_t)(end - pos) > std::numeric_limits<size_t>::max())
        return false;

    size = (size_t)(end - pos);
    return true;
}

} // namespace pnnx

#endif // PNNX_FILEIO_H
