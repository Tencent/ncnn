// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GRU_X86_H
#define LAYER_GRU_X86_H

#include "gru.h"

namespace ncnn {

class GRU_x86 : public GRU
{
public:
    GRU_x86();

    virtual int create_pipeline(const Option& opt);

    virtual int forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const;

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

public:
    Mat weight_xc_data_packed;
    Mat bias_c_data_packed;
    Mat weight_hc_data_packed;
};

} // namespace ncnn

#endif // LAYER_GRU_X86_H
