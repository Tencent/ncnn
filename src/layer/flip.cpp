// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "flip.h"

namespace ncnn {

Flip::Flip()
{
    one_blob_only = true;
}

int Flip::load_param(const ParamDict& pd)
{
    axes = pd.get(0, Mat());

#if NCNN_VALIDATION
    {
        const int axes_type = pd.type(0);
        if (axes_type != 0 && axes_type != 4 && axes_type != 5)
            return -1;

        if ((axes.dims != 0 || axes.w != 0 || axes.data) && (axes.dims != 1 || axes.w < 0 || axes.elempack != 1 || axes.elemsize != 4u || (axes.w > 0 && !axes.data)))
            return -1;
    }

    if (axes.w > 4)
        return -1;

    const int* axes_ptr = axes;
    for (int i = 0; i < axes.w; i++)
    {
        if (axes_ptr[i] < -4 || axes_ptr[i] > 3)
            return -1;
    }
#endif // NCNN_VALIDATION

    return 0;
}

int Flip::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    if (axes.empty())
    {
        top_blob = bottom_blob;
        return 0;
    }

    const int dims = bottom_blob.dims;
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int d = bottom_blob.d;
    const int channels = bottom_blob.c;

    int axes_flag[4] = {0};
    bool flip_w = false;
    bool flip_h = false;
    bool flip_d = false;
    bool flip_c = false;
    {
        const int* axes_ptr = axes;
        for (int i = 0; i < axes.w; i++)
        {
            int axis = axes_ptr[i];
            // handle negative axis
            if (axis < 0)
                axis += dims;
            axes_flag[axis] = 1;
        }

        if (dims == 1)
        {
            flip_w = true;
        }
        else if (dims == 2)
        {
            if (axes_flag[0] == 1) flip_h = true;
            if (axes_flag[1] == 1) flip_w = true;
        }
        else if (dims == 3)
        {
            if (axes_flag[0] == 1) flip_c = true;
            if (axes_flag[1] == 1) flip_h = true;
            if (axes_flag[2] == 1) flip_w = true;
        }
        else if (dims == 4)
        {
            if (axes_flag[0] == 1) flip_c = true;
            if (axes_flag[1] == 1) flip_d = true;
            if (axes_flag[2] == 1) flip_h = true;
            if (axes_flag[3] == 1) flip_w = true;
        }
    }

    top_blob.create_like(bottom_blob, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // Flipping both spatial axes reverses the entire plane.
    const int rows = flip_h == flip_w ? 1 : h;
    const size_t size = flip_h == flip_w ? (size_t)w * h : w;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        const Mat src = bottom_blob.channel(flip_c ? channels - 1 - q : q);
        Mat dst = top_blob.channel(q);

        for (int z = 0; z < d; z++)
        {
            const Mat src_plane = src.depth(flip_d ? d - 1 - z : z);
            Mat dst_plane = dst.depth(z);

            for (int i = 0; i < rows; i++)
            {
                const float* ptr = src_plane.row(flip_h ? rows - 1 - i : i);
                float* outptr = dst_plane.row(i);

                if (flip_w)
                {
                    ptr += size;
                    for (size_t j = 0; j < size; j++)
                    {
                        *outptr++ = *--ptr;
                    }
                }
                else
                {
                    memcpy(outptr, ptr, size * sizeof(float));
                }
            }
        }
    }

    return 0;
}

} // namespace ncnn
