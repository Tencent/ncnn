// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_PIXELSHUFFLE_RISCV_H
#define LAYER_PIXELSHUFFLE_RISCV_H

#include "pixelshuffle.h"

namespace ncnn {

class PixelShuffle_riscv : public PixelShuffle
{
public:
    PixelShuffle_riscv();

    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;

protected:
    int forward_bf16s_fp16s(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
};

} // namespace ncnn

#endif // LAYER_PIXELSHUFFLE_RISCV_H
