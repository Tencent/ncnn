// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_POWER_RVV_H
#define NCNN_POWER_RVV_H

#include <math.h>
#include "rvv_mathfun.h"
#if __riscv_zvfh
#include "rvv_mathfun_fp16s.h"
#endif

namespace ncnn {

template<typename V, typename T>
static inline V power_rvv(V x, T power, size_t vl)
{
    if (power == (T)1.f)
        return x;
    if (power == (T)2.f)
        return __riscv_vfmul(x, x, vl);
    if (power == (T)0.f)
        return __riscv_vfmv_v_tu(x, (T)1.f, vl);

    // log_ps needs a positive argument. Handle zero separately, including negative powers.
    V ax = __riscv_vfmerge(__riscv_vfabs(x, vl), (T)1.f, __riscv_vmfeq(x, (T)0.f, vl), vl);
    V y = exp_ps(__riscv_vfmul(log_ps(ax, vl), power, vl), vl);
    y = __riscv_vfmerge(y, (T)(power > 0.f ? 0.f : INFINITY), __riscv_vmfeq(x, (T)0.f, vl), vl);

    // Negative bases have a real result only for integer powers. Odd powers keep the sign.
    if (power != floorf(power))
        return __riscv_vfmerge(y, (T)NAN, __riscv_vmflt(x, (T)0.f, vl), vl);
    if (power * 0.5f != floorf(power * 0.5f))
        return __riscv_vfsgnj(y, x, vl);

    return y;
}

} // namespace ncnn

#endif // NCNN_POWER_RVV_H
