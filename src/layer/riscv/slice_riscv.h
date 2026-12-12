// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_SLICE_RISCV_H
#define LAYER_SLICE_RISCV_H

#include "slice.h"

namespace ncnn {

class Slice_riscv : public Slice
{
public:
    Slice_riscv();

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;
};

} // namespace ncnn

#endif // LAYER_SLICE_RISCV_H
