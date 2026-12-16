// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_DROPOUT_ARM_H
#define LAYER_DROPOUT_ARM_H

#include "dropout.h"

namespace ncnn {

class Dropout_arm : public Dropout
{
public:
    Dropout_arm();

    virtual int forward_inplace(Mat& bottom_top_blob, const Option& opt) const;

protected:
#if (__ARM_FEATURE_MVE & 2)
    int forward_inplace_fp16s(Mat& bottom_top_blob, const Option& opt) const;
    int forward_inplace_fp16sa(Mat& bottom_top_blob, const Option& opt) const;
#endif
#if NCNN_BF16 && (__ARM_FEATURE_MVE & 2)
    int forward_inplace_bf16s(Mat& bottom_top_blob, const Option& opt) const;
#endif
};

} // namespace ncnn

#endif // LAYER_DROPOUT_ARM_H
