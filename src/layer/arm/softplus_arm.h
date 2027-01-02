// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_SOFTPLUS_ARM_H
#define LAYER_SOFTPLUS_ARM_H

#include "softplus.h"

namespace ncnn {

class Softplus_arm : public Softplus
{
public:
    Softplus_arm();

    virtual int forward_inplace(Mat& bottom_top_blob, const Option& opt) const;

protected:
#if NCNN_ARM82 || (__ARM_FEATURE_MVE & 2)
    int forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const;
#endif
#if NCNN_BF16
    int forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const;
#endif
};

} // namespace ncnn

#endif // LAYER_SOFTPLUS_ARM_H
