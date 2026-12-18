// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_MATMUL_H
#define LAYER_MATMUL_H

#include "layer.h"

namespace ncnn {

#if NCNN_VALIDATION
static inline int check_matmul_inputs(const Mat& A, const Mat& B, int transB)
{
    // check that the reduction dimension (K) agrees between A and B
    const int KB = B.dims == 1 ? B.w : (transB ? B.w : B.h);
    if (A.w != KB)
        return -1;

    // check that batch dimensions are broadcast-compatible
    const int Adims = A.dims;
    const int Bdims = B.dims;
    const int maxdims = Adims > Bdims ? Adims : Bdims;

    if (maxdims == 3)
    {
        const int Ac = Adims == 3 ? A.c : 1;
        const int Bc = Bdims == 3 ? B.c : 1;
        if (Ac != 1 && Bc != 1 && Ac != Bc)
            return -1;
    }

    if (maxdims == 4)
    {
        const int Ad = Adims == 4 ? A.d : (Adims == 3 ? A.c : 1);
        const int Ac = Adims == 4 ? A.c : 1;
        const int Bd = Bdims == 4 ? B.d : (Bdims == 3 ? B.c : 1);
        const int Bc = Bdims == 4 ? B.c : 1;

        if (Ad != 1 && Bd != 1 && Ad != Bd)
            return -1;
        if (Ac != 1 && Bc != 1 && Ac != Bc)
            return -1;
    }

    return 0;
}
#endif // NCNN_VALIDATION

class MatMul : public Layer
{
public:
    MatMul();

    virtual int load_param(const ParamDict& pd);

    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

public:
    int transB;
};

} // namespace ncnn

#endif // LAYER_MATMUL_H
