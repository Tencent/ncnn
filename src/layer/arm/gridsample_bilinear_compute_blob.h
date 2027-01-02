// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

template<GridSample::PaddingMode padding_mode, bool align_corner>
static void gridsample_2d_bilinear_compute_blob(const Mat& src, const Mat& grid, Mat& offset_value, int permute_fusion, const Option& opt)
{
    const int channels = permute_fusion == 0 ? offset_value.h : 1;
    const int size = permute_fusion == 0 ? offset_value.w : offset_value.w * offset_value.h;
    const int chunk_size = gridsample_chunk_size(channels, size, opt.num_threads);
    const int nn_chunks = (size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, size);

        float* offset_value_ptr = (float*)offset_value.data + ((size_t)q * size + i0) * 6;

        if (permute_fusion == 0)
        {
            const float* gridptr = (const float*)grid.channel(q) + (size_t)i0 * 2;

            int i = i0;
#if __ARM_NEON
            for (; i + 3 < i1; i += 4)
            {
                float32x4x2_t _xy = vld2q_f32(gridptr);
                float32x4_t _sample_x = gridsample_unnormalize_neon(src.w, _xy.val[0], align_corner);
                float32x4_t _sample_y = gridsample_unnormalize_neon(src.h, _xy.val[1], align_corner);
                _sample_x = compute_coord_neon(_sample_x, src.w, padding_mode, align_corner);
                _sample_y = compute_coord_neon(_sample_y, src.h, padding_mode, align_corner);

                gridsample_store_2d_bilinear_neon(offset_value_ptr, _sample_x, _sample_y, src.w, src.h, src.elempack);

                gridptr += 8;
                offset_value_ptr += 24;
            }
#endif // __ARM_NEON
            for (; i < i1; i++)
            {
                float sample_x = gridsample_unnormalize(src.w, gridptr[0], align_corner);
                float sample_y = gridsample_unnormalize(src.h, gridptr[1], align_corner);
                sample_x = compute_coord(sample_x, src.w, padding_mode, align_corner);
                sample_y = compute_coord(sample_y, src.h, padding_mode, align_corner);

                gridsample_store_2d_bilinear(offset_value_ptr, sample_x, sample_y, src.w, src.h, src.elempack);

                gridptr += 2;
                offset_value_ptr += 6;
            }
        }
        else
        {
            const float* gridptr_x = (const float*)grid.channel(0) + i0;
            const float* gridptr_y = (const float*)grid.channel(1) + i0;

            int i = i0;
#if __ARM_NEON
            for (; i + 3 < i1; i += 4)
            {
                float32x4_t _sample_x = gridsample_unnormalize_neon(src.w, vld1q_f32(gridptr_x), align_corner);
                float32x4_t _sample_y = gridsample_unnormalize_neon(src.h, vld1q_f32(gridptr_y), align_corner);
                _sample_x = compute_coord_neon(_sample_x, src.w, padding_mode, align_corner);
                _sample_y = compute_coord_neon(_sample_y, src.h, padding_mode, align_corner);

                gridsample_store_2d_bilinear_neon(offset_value_ptr, _sample_x, _sample_y, src.w, src.h, src.elempack);

                gridptr_x += 4;
                gridptr_y += 4;
                offset_value_ptr += 24;
            }
#endif // __ARM_NEON
            for (; i < i1; i++)
            {
                float sample_x = gridsample_unnormalize(src.w, *gridptr_x, align_corner);
                float sample_y = gridsample_unnormalize(src.h, *gridptr_y, align_corner);
                sample_x = compute_coord(sample_x, src.w, padding_mode, align_corner);
                sample_y = compute_coord(sample_y, src.h, padding_mode, align_corner);

                gridsample_store_2d_bilinear(offset_value_ptr, sample_x, sample_y, src.w, src.h, src.elempack);

                gridptr_x++;
                gridptr_y++;
                offset_value_ptr += 6;
            }
        }
    }
}

template<GridSample::PaddingMode padding_mode, bool align_corner>
static void gridsample_3d_bilinear_compute_blob(const Mat& src, const Mat& grid, Mat& offset_value, int permute_fusion, const Option& opt)
{
    const int channels = permute_fusion == 0 ? offset_value.d : 1;
    const int size = permute_fusion == 0 ? offset_value.w * offset_value.h : offset_value.w * offset_value.h * offset_value.d;
    const int chunk_size = gridsample_chunk_size(channels, size, opt.num_threads);
    const int nn_chunks = (size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, size);

        float* offset_value_ptr = (float*)offset_value.data + ((size_t)q * size + i0) * 11;

        if (permute_fusion == 0)
        {
            const float* gridptr = (const float*)grid.channel(q) + (size_t)i0 * 3;

            int i = i0;
#if __ARM_NEON
            for (; i + 3 < i1; i += 4)
            {
                float32x4x3_t _xyz = vld3q_f32(gridptr);
                float32x4_t _sample_x = gridsample_unnormalize_neon(src.w, _xyz.val[0], align_corner);
                float32x4_t _sample_y = gridsample_unnormalize_neon(src.h, _xyz.val[1], align_corner);
                float32x4_t _sample_z = gridsample_unnormalize_neon(src.d, _xyz.val[2], align_corner);
                _sample_x = compute_coord_neon(_sample_x, src.w, padding_mode, align_corner);
                _sample_y = compute_coord_neon(_sample_y, src.h, padding_mode, align_corner);
                _sample_z = compute_coord_neon(_sample_z, src.d, padding_mode, align_corner);

                gridsample_store_3d_bilinear_neon(offset_value_ptr, _sample_x, _sample_y, _sample_z, src.w, src.h, src.d, src.elempack);

                gridptr += 12;
                offset_value_ptr += 44;
            }
#endif // __ARM_NEON
            for (; i < i1; i++)
            {
                float sample_x = gridsample_unnormalize(src.w, gridptr[0], align_corner);
                float sample_y = gridsample_unnormalize(src.h, gridptr[1], align_corner);
                float sample_z = gridsample_unnormalize(src.d, gridptr[2], align_corner);
                sample_x = compute_coord(sample_x, src.w, padding_mode, align_corner);
                sample_y = compute_coord(sample_y, src.h, padding_mode, align_corner);
                sample_z = compute_coord(sample_z, src.d, padding_mode, align_corner);

                gridsample_store_3d_bilinear(offset_value_ptr, sample_x, sample_y, sample_z, src.w, src.h, src.d, src.elempack);

                gridptr += 3;
                offset_value_ptr += 11;
            }
        }
        else
        {
            const float* gridptr_x = (const float*)grid.channel(0) + i0;
            const float* gridptr_y = (const float*)grid.channel(1) + i0;
            const float* gridptr_z = (const float*)grid.channel(2) + i0;

            int i = i0;
#if __ARM_NEON
            for (; i + 3 < i1; i += 4)
            {
                float32x4_t _sample_x = gridsample_unnormalize_neon(src.w, vld1q_f32(gridptr_x), align_corner);
                float32x4_t _sample_y = gridsample_unnormalize_neon(src.h, vld1q_f32(gridptr_y), align_corner);
                float32x4_t _sample_z = gridsample_unnormalize_neon(src.d, vld1q_f32(gridptr_z), align_corner);
                _sample_x = compute_coord_neon(_sample_x, src.w, padding_mode, align_corner);
                _sample_y = compute_coord_neon(_sample_y, src.h, padding_mode, align_corner);
                _sample_z = compute_coord_neon(_sample_z, src.d, padding_mode, align_corner);

                gridsample_store_3d_bilinear_neon(offset_value_ptr, _sample_x, _sample_y, _sample_z, src.w, src.h, src.d, src.elempack);

                gridptr_x += 4;
                gridptr_y += 4;
                gridptr_z += 4;
                offset_value_ptr += 44;
            }
#endif // __ARM_NEON
            for (; i < i1; i++)
            {
                float sample_x = gridsample_unnormalize(src.w, *gridptr_x, align_corner);
                float sample_y = gridsample_unnormalize(src.h, *gridptr_y, align_corner);
                float sample_z = gridsample_unnormalize(src.d, *gridptr_z, align_corner);
                sample_x = compute_coord(sample_x, src.w, padding_mode, align_corner);
                sample_y = compute_coord(sample_y, src.h, padding_mode, align_corner);
                sample_z = compute_coord(sample_z, src.d, padding_mode, align_corner);

                gridsample_store_3d_bilinear(offset_value_ptr, sample_x, sample_y, sample_z, src.w, src.h, src.d, src.elempack);

                gridptr_x++;
                gridptr_y++;
                gridptr_z++;
                offset_value_ptr += 11;
            }
        }
    }
}
