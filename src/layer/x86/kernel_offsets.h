// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LAYER_X86_KERNEL_OFFSETS_H
#define NCNN_LAYER_X86_KERNEL_OFFSETS_H

namespace {

// Keep the allocation local to each ISA. A shared vector<int> constructor
// can be selected from an AVX object even for a baseline caller.
class KernelOffsets
{
public:
    explicit KernelOffsets(int size)
        : data(new int[size])
    {
    }

    ~KernelOffsets()
    {
        delete[] data;
    }

    int* const data;

private:
    KernelOffsets(const KernelOffsets&);
    KernelOffsets& operator=(const KernelOffsets&);
};

} // namespace

#endif // NCNN_LAYER_X86_KERNEL_OFFSETS_H
