// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "permute.h"

namespace ncnn {

Permute::Permute()
{
    one_blob_only = true;
    support_inplace = false;
}

int Permute::load_param(const ParamDict& pd)
{
    order_type = pd.get(0, 0);

#if NCNN_VALIDATION
    if (order_type < 0 || order_type > 23)
        return -1;
#endif // NCNN_VALIDATION

    return 0;
}

static const int permute_axes_2d[2][2] = {
    {0, 1},
    {1, 0}
};

static const int permute_axes_3d[6][3] = {
    {0, 1, 3},
    {1, 0, 3},
    {0, 3, 1},
    {3, 0, 1},
    {1, 3, 0},
    {3, 1, 0}
};

static const int permute_axes_4d[24][4] = {
    {0, 1, 2, 3},
    {1, 0, 2, 3},
    {0, 2, 1, 3},
    {2, 0, 1, 3},
    {1, 2, 0, 3},
    {2, 1, 0, 3},
    {0, 1, 3, 2},
    {1, 0, 3, 2},
    {0, 3, 1, 2},
    {3, 0, 1, 2},
    {1, 3, 0, 2},
    {3, 1, 0, 2},
    {0, 2, 3, 1},
    {2, 0, 3, 1},
    {0, 3, 2, 1},
    {3, 0, 2, 1},
    {2, 3, 0, 1},
    {3, 2, 0, 1},
    {1, 2, 3, 0},
    {2, 1, 3, 0},
    {1, 3, 2, 0},
    {3, 1, 2, 0},
    {2, 3, 1, 0},
    {3, 2, 1, 0}
};

Mat Permute::get_permuted_shape(const Mat& bottom_shape) const
{
    const int dims = bottom_shape.dims;
    if (dims == 1)
        return bottom_shape;

    const int shape[4] = {bottom_shape.w, bottom_shape.h, bottom_shape.d, bottom_shape.c};

    if (dims == 2)
    {
        if (order_type < 0 || order_type > 1)
            return Mat();

        const int* axes = permute_axes_2d[order_type];
        return Mat(shape[axes[0]], shape[axes[1]], (void*)0, bottom_shape.elemsize, bottom_shape.elempack, bottom_shape.n);
    }

    if (dims == 3)
    {
        if (order_type < 0 || order_type > 5)
            return Mat();

        const int* axes = permute_axes_3d[order_type];
        return Mat(shape[axes[0]], shape[axes[1]], shape[axes[2]], (void*)0, bottom_shape.elemsize, bottom_shape.elempack, bottom_shape.n);
    }

    if (dims == 4)
    {
        if (order_type < 0 || order_type > 23)
            return Mat();

        const int* axes = permute_axes_4d[order_type];
        return Mat(shape[axes[0]], shape[axes[1]], shape[axes[2]], shape[axes[3]], (void*)0, bottom_shape.elemsize, bottom_shape.elempack, bottom_shape.n);
    }

    return Mat();
}

int Permute::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;
    int d = bottom_blob.d;
    int channels = bottom_blob.c;
    size_t elemsize = bottom_blob.elemsize;

    int dims = bottom_blob.dims;

    if (dims == 1 || order_type == 0)
    {
        top_blob = bottom_blob;
        return 0;
    }

    Mat out_shape = get_permuted_shape(bottom_blob.shape());
    if (out_shape.dims == 0)
        return -1;

    out_shape.elemsize = elemsize;
    top_blob.create_like(out_shape, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    if (dims == 2)
    {
        // order_type
        // 0 = w h
        // 1 = h w

        if (order_type == 1)
        {
            float* outptr = top_blob;

            for (int i = 0; i < w; i++)
            {
                for (int j = 0; j < h; j++)
                {
                    *outptr++ = bottom_blob.row(j)[i];
                }
            }
        }
    }

    if (dims == 3)
    {
        // order_type
        // 0 = w h c
        // 1 = h w c
        // 2 = w c h
        // 3 = c w h
        // 4 = h c w
        // 5 = c h w

        if (order_type == 1)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat m = bottom_blob.channel(q);
                float* outptr = top_blob.channel(q);

                for (int i = 0; i < w; i++)
                {
                    for (int j = 0; j < h; j++)
                    {
                        *outptr++ = m.row(j)[i];
                    }
                }
            }
        }
        if (order_type == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int i = 0; i < channels; i++)
                {
                    const float* ptr = bottom_blob.channel(i).row(q);

                    for (int j = 0; j < w; j++)
                    {
                        *outptr++ = ptr[j];
                    }
                }
            }
        }
        if (order_type == 3)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int i = 0; i < w; i++)
                {
                    for (int j = 0; j < channels; j++)
                    {
                        *outptr++ = bottom_blob.channel(j).row(q)[i];
                    }
                }
            }
        }
        if (order_type == 4)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int i = 0; i < channels; i++)
                {
                    const Mat m = bottom_blob.channel(i);

                    for (int j = 0; j < h; j++)
                    {
                        *outptr++ = m.row(j)[q];
                    }
                }
            }
        }
        if (order_type == 5)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int i = 0; i < h; i++)
                {
                    for (int j = 0; j < channels; j++)
                    {
                        *outptr++ = bottom_blob.channel(j).row(i)[q];
                    }
                }
            }
        }
    }

    if (dims == 4)
    {
        // order_type
        // 0 = w h d c
        // 1 = h w d c
        // 2 = w d h c
        // 3 = d w h c
        // 4 = h d w c
        // 5 = d h w c
        // 6 = w h c d
        // 7 = h w c d
        // 8 = w c h d
        // 9 = c w h d
        //10 = h c w d
        //11 = c h w d
        //12 = w d c h
        //13 = d w c h
        //14 = w c d h
        //15 = c w d h
        //16 = d c w h
        //17 = c d w h
        //18 = h d c w
        //19 = d h c w
        //20 = h c d w
        //21 = c h d w
        //22 = d c h w
        //23 = c d h w

        if (order_type == 1)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < d; z++)
                {
                    const Mat m = bottom_blob.channel(q).depth(z);

                    for (int i = 0; i < w; i++)
                    {
                        for (int j = 0; j < h; j++)
                        {
                            *outptr++ = m.row(j)[i];
                        }
                    }
                }
            }
        }
        if (order_type == 2)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < h; z++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        const float* ptr = bottom_blob.channel(q).depth(i).row(z);

                        for (int j = 0; j < w; j++)
                        {
                            *outptr++ = ptr[j];
                        }
                    }
                }
            }
        }
        if (order_type == 3)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat m = bottom_blob.channel(q);
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < h; z++)
                {
                    for (int i = 0; i < w; i++)
                    {
                        for (int j = 0; j < d; j++)
                        {
                            *outptr++ = m.depth(j).row(z)[i];
                        }
                    }
                }
            }
        }
        if (order_type == 4)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < w; z++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        const Mat m = bottom_blob.channel(q).depth(i);

                        for (int j = 0; j < h; j++)
                        {
                            *outptr++ = m.row(j)[z];
                        }
                    }
                }
            }
        }
        if (order_type == 5)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                const Mat m = bottom_blob.channel(q);
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < w; z++)
                {
                    for (int i = 0; i < h; i++)
                    {
                        for (int j = 0; j < d; j++)
                        {
                            *outptr++ = m.depth(j).row(i)[z];
                        }
                    }
                }
            }
        }
        if (order_type == 6)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < d; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < channels; z++)
                {
                    for (int i = 0; i < h; i++)
                    {
                        const float* ptr = bottom_blob.channel(z).depth(q).row(i);

                        for (int j = 0; j < w; j++)
                        {
                            *outptr++ = ptr[j];
                        }
                    }
                }
            }
        }
        if (order_type == 7)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < d; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < channels; z++)
                {
                    const Mat m = bottom_blob.channel(z).depth(q);

                    for (int i = 0; i < w; i++)
                    {
                        for (int j = 0; j < h; j++)
                        {
                            *outptr++ = m.row(j)[i];
                        }
                    }
                }
            }
        }
        if (order_type == 8)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < d; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < h; z++)
                {
                    for (int i = 0; i < channels; i++)
                    {
                        const float* ptr = bottom_blob.channel(i).depth(q).row(z);

                        for (int j = 0; j < w; j++)
                        {
                            *outptr++ = ptr[j];
                        }
                    }
                }
            }
        }
        if (order_type == 9)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < d; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < h; z++)
                {
                    for (int i = 0; i < w; i++)
                    {
                        for (int j = 0; j < channels; j++)
                        {
                            *outptr++ = bottom_blob.channel(j).depth(q).row(z)[i];
                        }
                    }
                }
            }
        }
        if (order_type == 10)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < d; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < w; z++)
                {
                    for (int i = 0; i < channels; i++)
                    {
                        const Mat m = bottom_blob.channel(i).depth(q);

                        for (int j = 0; j < h; j++)
                        {
                            *outptr++ = m.row(j)[z];
                        }
                    }
                }
            }
        }
        if (order_type == 11)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < d; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < w; z++)
                {
                    for (int i = 0; i < h; i++)
                    {
                        for (int j = 0; j < channels; j++)
                        {
                            *outptr++ = bottom_blob.channel(j).depth(q).row(i)[z];
                        }
                    }
                }
            }
        }
        if (order_type == 12)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < channels; z++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        const float* ptr = bottom_blob.channel(z).depth(i).row(q);

                        for (int j = 0; j < w; j++)
                        {
                            *outptr++ = ptr[j];
                        }
                    }
                }
            }
        }
        if (order_type == 13)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < channels; z++)
                {
                    const Mat m = bottom_blob.channel(z);

                    for (int i = 0; i < w; i++)
                    {
                        for (int j = 0; j < d; j++)
                        {
                            *outptr++ = m.depth(j).row(q)[i];
                        }
                    }
                }
            }
        }
        if (order_type == 14)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < d; z++)
                {
                    for (int i = 0; i < channels; i++)
                    {
                        const float* ptr = bottom_blob.channel(i).depth(z).row(q);

                        for (int j = 0; j < w; j++)
                        {
                            *outptr++ = ptr[j];
                        }
                    }
                }
            }
        }
        if (order_type == 15)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < d; z++)
                {
                    for (int i = 0; i < w; i++)
                    {
                        for (int j = 0; j < channels; j++)
                        {
                            *outptr++ = bottom_blob.channel(j).depth(z).row(q)[i];
                        }
                    }
                }
            }
        }
        if (order_type == 16)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < w; z++)
                {
                    for (int i = 0; i < channels; i++)
                    {
                        const Mat m = bottom_blob.channel(i);

                        for (int j = 0; j < d; j++)
                        {
                            *outptr++ = m.depth(j).row(q)[z];
                        }
                    }
                }
            }
        }
        if (order_type == 17)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < h; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < w; z++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        for (int j = 0; j < channels; j++)
                        {
                            *outptr++ = bottom_blob.channel(j).depth(i).row(q)[z];
                        }
                    }
                }
            }
        }
        if (order_type == 18)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < channels; z++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        const Mat m = bottom_blob.channel(z).depth(i);

                        for (int j = 0; j < h; j++)
                        {
                            *outptr++ = m.row(j)[q];
                        }
                    }
                }
            }
        }
        if (order_type == 19)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < channels; z++)
                {
                    for (int i = 0; i < h; i++)
                    {
                        const Mat m = bottom_blob.channel(z);

                        for (int j = 0; j < d; j++)
                        {
                            *outptr++ = m.depth(j).row(i)[q];
                        }
                    }
                }
            }
        }
        if (order_type == 20)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < d; z++)
                {
                    for (int i = 0; i < channels; i++)
                    {
                        const Mat m = bottom_blob.channel(i).depth(z);

                        for (int j = 0; j < h; j++)
                        {
                            *outptr++ = m.row(j)[q];
                        }
                    }
                }
            }
        }
        if (order_type == 21)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < d; z++)
                {
                    for (int i = 0; i < h; i++)
                    {
                        for (int j = 0; j < channels; j++)
                        {
                            *outptr++ = bottom_blob.channel(j).depth(z).row(i)[q];
                        }
                    }
                }
            }
        }
        if (order_type == 22)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < h; z++)
                {
                    for (int i = 0; i < channels; i++)
                    {
                        const Mat m = bottom_blob.channel(i);

                        for (int j = 0; j < d; j++)
                        {
                            *outptr++ = m.depth(j).row(z)[q];
                        }
                    }
                }
            }
        }
        if (order_type == 23)
        {
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < w; q++)
            {
                float* outptr = top_blob.channel(q);

                for (int z = 0; z < h; z++)
                {
                    for (int i = 0; i < d; i++)
                    {
                        for (int j = 0; j < channels; j++)
                        {
                            *outptr++ = bottom_blob.channel(j).depth(i).row(z)[q];
                        }
                    }
                }
            }
        }
    }

    return 0;
}

} // namespace ncnn
