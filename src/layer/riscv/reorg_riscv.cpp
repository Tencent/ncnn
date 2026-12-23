// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "reorg_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

namespace ncnn {

int Reorg_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
#if __riscv_vector
    // Keep short rows on the generic path.
    if (stride == 2 && bottom_blob.w / 2 > 32)
    {
        const int outw = bottom_blob.w / 2;
        const int outh = bottom_blob.h / 2;
        const int channels = bottom_blob.c;

        top_blob.create(outw, outh, channels * 4, bottom_blob.elemsize, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        const int rows = outh * 2;
        const int step = mode == 0 ? 1 : channels;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (size_t i = 0; i < (size_t)channels * rows; i++)
        {
            int q = i / rows;
            int y = i % rows;
            int p = (mode == 0 ? q * 4 : q) + (y % 2) * 2 * step;

            // Read even and odd columns while the input row is hot.
            const float* ptr = bottom_blob.channel(q).row(y);
            for (int k = 0; k < 2; k++)
            {
                float* outptr = top_blob.channel(p + k * step).row(y / 2);
                int j = 0;
                while (j < outw)
                {
                    size_t vl = __riscv_vsetvl_e32m4(outw - j);
                    vfloat32m4_t _p = __riscv_vlse32_v_f32m4(ptr + j * 2 + k, 2 * sizeof(float), vl);
                    __riscv_vse32_v_f32m4(outptr + j, _p, vl);

                    j += vl;
                }
            }
        }

        return 0;
    }
#endif // __riscv_vector

    return Reorg::forward(bottom_blob, top_blob, opt);
}

} // namespace ncnn
