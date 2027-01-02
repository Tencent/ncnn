// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gridsample_arm.h"

#if __ARM_NEON
#include <arm_neon.h>
#include "neon_mathfun.h"
#endif // __ARM_NEON

#include "arm_usability.h"
#include "cpu.h"

namespace ncnn {

#include "gridsample_compute_blob.h"
#include "gridsample_bilinear_compute_blob.h"
#include "gridsample_bicubic_compute_blob.h"
#include "gridsample_nearest_compute_blob.h"

#include "gridsample_apply_interpolation.h"

GridSample_arm::GridSample_arm()
{
#if __ARM_NEON
    support_packing = true;
#endif // __ARM_NEON

#if __ARM_FEATURE_SVE
    if (cpu_arm_sve_vlenb() != 16)
        support_packing = false;
#endif // __ARM_FEATURE_SVE
}

template<GridSample::PaddingMode padding_mode, bool align_corner>
static void gridsample_compute_blob(const Mat& src, const Mat& grid, Mat& offset_value, int sample_type, int permute_fusion, const Option& opt)
{
    if (sample_type == GridSample::Interpolation_BILINEAR)
    {
        if (src.dims == 3)
            gridsample_2d_bilinear_compute_blob<padding_mode, align_corner>(src, grid, offset_value, permute_fusion, opt);
        else
            gridsample_3d_bilinear_compute_blob<padding_mode, align_corner>(src, grid, offset_value, permute_fusion, opt);
    }
    else if (sample_type == GridSample::Interpolation_NEAREST)
    {
        if (src.dims == 3)
            gridsample_2d_nearest_compute_blob<padding_mode, align_corner>(src, grid, offset_value, permute_fusion, opt);
        else
            gridsample_3d_nearest_compute_blob<padding_mode, align_corner>(src, grid, offset_value, permute_fusion, opt);
    }
    else // if (sample_type == GridSample::Interpolation_BICUBIC)
    {
        gridsample_2d_bicubic_compute_blob<padding_mode, align_corner>(src, grid, offset_value, permute_fusion, opt);
    }
}

int GridSample_arm::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    const Mat& bottom_blob = bottom_blobs[0];
    const Mat& grid = bottom_blobs[1];
    Mat& top_blob = top_blobs[0];
    int elempack = bottom_blob.elempack;

    int channels = bottom_blob.c;
    int dims = bottom_blob.dims;
    size_t elemsize = bottom_blob.elemsize;

    if (dims != 3 && dims != 4)
        return -100;

    if (dims == 4 && sample_type == GridSample::Interpolation_BICUBIC)
    {
        NCNN_LOGE("unsupported bicubic when dims == 4");
        return -100;
    }

    Mat grid_p1;
    if (grid.elempack != 1)
    {
        Option opt_pack = opt;
        opt_pack.blob_allocator = opt.workspace_allocator;
        convert_packing(grid, grid_p1, 1, opt_pack);
        if (grid_p1.empty())
            return -100;
    }
    else
    {
        grid_p1 = grid;
    }

    int outw = grid_p1.w;
    int outh = grid_p1.h;
    int outd = grid_p1.d;
    if (permute_fusion == 0)
    {
        outw = grid_p1.h;
        outh = dims == 3 ? grid_p1.c : grid_p1.d;
        outd = grid_p1.c;
    }

    if (dims == 3)
        top_blob.create(outw, outh, channels, elemsize, elempack, opt.blob_allocator);
    else
        top_blob.create(outw, outh, outd, channels, elemsize, elempack, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // bilinear: 4 offsets + 2 weights, or 8 offsets + 3 weights for 3d
    // bicubic: 4 offsets and 4 coefficients per axis
    // nearest: 1 offset
    int offset_value_pack = 1;
    if (sample_type == Interpolation_BILINEAR)
        offset_value_pack = dims == 3 ? 6 : 11;
    if (sample_type == Interpolation_BICUBIC)
        offset_value_pack = 16;

    Mat offset_value_blob;
    if (dims == 3)
        offset_value_blob.create(outw, outh, offset_value_pack * sizeof(float), offset_value_pack, opt.workspace_allocator);
    else
        offset_value_blob.create(outw, outh, outd, 1, offset_value_pack * sizeof(float), offset_value_pack, opt.workspace_allocator);
    if (offset_value_blob.empty())
        return -100;

    if (padding_mode == Padding_ZEROS)
    {
        if (align_corner == 0)
            gridsample_compute_blob<Padding_ZEROS, false>(bottom_blob, grid_p1, offset_value_blob, sample_type, permute_fusion, opt);
        else
            gridsample_compute_blob<Padding_ZEROS, true>(bottom_blob, grid_p1, offset_value_blob, sample_type, permute_fusion, opt);
    }
    else if (padding_mode == Padding_BORDER)
    {
        if (align_corner == 0)
            gridsample_compute_blob<Padding_BORDER, false>(bottom_blob, grid_p1, offset_value_blob, sample_type, permute_fusion, opt);
        else
            gridsample_compute_blob<Padding_BORDER, true>(bottom_blob, grid_p1, offset_value_blob, sample_type, permute_fusion, opt);
    }
    else // if (padding_mode == Padding_REFLECTION)
    {
        if (align_corner == 0)
            gridsample_compute_blob<Padding_REFLECTION, false>(bottom_blob, grid_p1, offset_value_blob, sample_type, permute_fusion, opt);
        else
            gridsample_compute_blob<Padding_REFLECTION, true>(bottom_blob, grid_p1, offset_value_blob, sample_type, permute_fusion, opt);
    }

#if __ARM_NEON
    if (elempack == 4)
    {
        if (sample_type == GridSample::Interpolation_BILINEAR)
        {
            if (dims == 3)
                gridsample_2d_bilinear_apply_interpolation_pack4_neon(bottom_blob, top_blob, offset_value_blob, opt);
            else
                gridsample_3d_bilinear_apply_interpolation_pack4_neon(bottom_blob, top_blob, offset_value_blob, opt);
        }
        else if (sample_type == GridSample::Interpolation_NEAREST)
        {
            gridsample_nearest_apply_interpolation_pack4_neon(bottom_blob, top_blob, offset_value_blob, opt);
        }
        else // if (sample_type == GridSample::Interpolation_BICUBIC)
        {
            gridsample_bicubic_apply_interpolation_pack4_neon(bottom_blob, top_blob, offset_value_blob, opt);
        }

        return 0;
    }
#endif // __ARM_NEON

    if (sample_type == GridSample::Interpolation_BILINEAR)
    {
        if (dims == 3)
            gridsample_2d_bilinear_apply_interpolation(bottom_blob, top_blob, offset_value_blob, opt);
        else
            gridsample_3d_bilinear_apply_interpolation(bottom_blob, top_blob, offset_value_blob, opt);
    }
    else if (sample_type == GridSample::Interpolation_NEAREST)
    {
        gridsample_nearest_apply_interpolation(bottom_blob, top_blob, offset_value_blob, opt);
    }
    else // if (sample_type == GridSample::Interpolation_BICUBIC)
    {
        gridsample_bicubic_apply_interpolation(bottom_blob, top_blob, offset_value_blob, opt);
    }

    return 0;
}

} // namespace ncnn
