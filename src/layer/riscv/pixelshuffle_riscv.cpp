// SPDX-License-Identifier: BSD-3-Clause

#include "pixelshuffle_riscv.h"

#if __riscv_vector
#include <riscv_vector.h>
#endif // __riscv_vector

namespace ncnn {

int PixelShuffle_riscv::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
#if __riscv_vector
    if (upscale_factor == 2 && bottom_blob.dims == 3 && bottom_blob.elempack == 1 && bottom_blob.elemsize == 4u)
    {
        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int outc = bottom_blob.c / 4;

        top_blob.create(w * 2, h * 2, outc, bottom_blob.elemsize, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

        // Each output row interleaves two channels, adjacent in mode 0 and outc apart in mode 1.
        const int step = mode == 0 ? 1 : outc;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = 0; p < outc; p++)
        {
            Mat out = top_blob.channel(p);
            for (int sh = 0; sh < 2; sh++)
            {
                const int q = (mode == 0 ? p * 4 : p) + sh * 2 * step;
                const float* ptr0 = bottom_blob.channel(q);
                const float* ptr1 = bottom_blob.channel(q + step);

                for (int i = 0; i < h; i++)
                {
                    float* outptr = out.row(i * 2 + sh);
                    int n = w;
                    while (n > 0)
                    {
                        size_t vl = __riscv_vsetvl_e32m2(n);
                        vfloat32m2_t _p0 = __riscv_vle32_v_f32m2(ptr0, vl);
                        vfloat32m2_t _p1 = __riscv_vle32_v_f32m2(ptr1, vl);
                        __riscv_vsseg2e32_v_f32m2x2(outptr, __riscv_vcreate_v_f32m2x2(_p0, _p1), vl);

                        ptr0 += vl;
                        ptr1 += vl;
                        outptr += vl * 2;
                        n -= vl;
                    }
                }
            }
        }

        return 0;
    }
#endif // __riscv_vector

    return PixelShuffle::forward(bottom_blob, top_blob, opt);
}

} // namespace ncnn
