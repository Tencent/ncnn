// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_REORG_RISCV_H
#define LAYER_REORG_RISCV_H

#include "reorg.h"

namespace ncnn {

class Reorg_riscv : public Reorg
{
public:
    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;
};

} // namespace ncnn

#endif // LAYER_REORG_RISCV_H
