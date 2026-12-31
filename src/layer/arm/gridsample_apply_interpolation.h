// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static float gridsample_load(const float* ptr, int offset)
{
    return offset >= 0 ? ptr[offset] : 0.f;
}

#if __ARM_NEON
static float32x4_t gridsample_load_pack4_neon(const float* ptr, int offset)
{
    return offset >= 0 ? vld1q_f32(ptr + offset) : vdupq_n_f32(0.f);
}

static float32x4_t gridsample_set4_neon(float v0, float v1, float v2, float v3)
{
    float32x4_t _v = vdupq_n_f32(v0);
    _v = vsetq_lane_f32(v1, _v, 1);
    _v = vsetq_lane_f32(v2, _v, 2);
    _v = vsetq_lane_f32(v3, _v, 3);
    return _v;
}

static float32x4_t gridsample_gather_neon(const float* ptr, const int* offsets, int stride)
{
    float v0 = gridsample_load(ptr, offsets[0]);
    float v1 = gridsample_load(ptr, offsets[stride]);
    float v2 = gridsample_load(ptr, offsets[stride * 2]);
    float v3 = gridsample_load(ptr, offsets[stride * 3]);
    return gridsample_set4_neon(v0, v1, v2, v3);
}

static float32x4_t gridsample_lerp_neon(float32x4_t _a, float32x4_t _b, float32x4_t _t)
{
    float32x4_t _s = vabdq_f32(vdupq_n_f32(1.f), _t);
#if __ARM_FEATURE_FMA
    return vfmaq_f32(vmulq_f32(_a, _s), _b, _t);
#else
    return vmlaq_f32(vmulq_f32(_a, _s), _b, _t);
#endif
}

static void gridsample_2d_bilinear_apply_interpolation_pack4_neon(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = (float*)dst.channel(q) + (size_t)i0 * 4;
        const float* offset_value_ptr = (const float*)offset_value.data + (size_t)i0 * 6;

        for (int i = i0; i < i1; i++)
        {
            const int* offset_ptr = (const int*)offset_value_ptr;
            const float* value_ptr = offset_value_ptr + 4;

            float32x4_t _v00 = gridsample_load_pack4_neon(srcptr, offset_ptr[0]);
            float32x4_t _v01 = gridsample_load_pack4_neon(srcptr, offset_ptr[1]);
            float32x4_t _v10 = gridsample_load_pack4_neon(srcptr, offset_ptr[2]);
            float32x4_t _v11 = gridsample_load_pack4_neon(srcptr, offset_ptr[3]);

            float32x4_t _alpha = vdupq_n_f32(value_ptr[0]);
            float32x4_t _beta = vdupq_n_f32(value_ptr[1]);
            float32x4_t _v0 = gridsample_lerp_neon(_v00, _v01, _alpha);
            float32x4_t _v1 = gridsample_lerp_neon(_v10, _v11, _alpha);
            float32x4_t _v = gridsample_lerp_neon(_v0, _v1, _beta);

            vst1q_f32(dstptr, _v);

            dstptr += 4;
            offset_value_ptr += 6;
        }
    }
}

static void gridsample_3d_bilinear_apply_interpolation_pack4_neon(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h * dst.d;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = (float*)dst.channel(q) + (size_t)i0 * 4;
        const float* offset_value_ptr = (const float*)offset_value.data + (size_t)i0 * 11;

        for (int i = i0; i < i1; i++)
        {
            const int* offset_ptr = (const int*)offset_value_ptr;
            const float* value_ptr = offset_value_ptr + 8;

            float32x4_t _v000 = gridsample_load_pack4_neon(srcptr, offset_ptr[0]);
            float32x4_t _v001 = gridsample_load_pack4_neon(srcptr, offset_ptr[1]);
            float32x4_t _v010 = gridsample_load_pack4_neon(srcptr, offset_ptr[2]);
            float32x4_t _v011 = gridsample_load_pack4_neon(srcptr, offset_ptr[3]);
            float32x4_t _v100 = gridsample_load_pack4_neon(srcptr, offset_ptr[4]);
            float32x4_t _v101 = gridsample_load_pack4_neon(srcptr, offset_ptr[5]);
            float32x4_t _v110 = gridsample_load_pack4_neon(srcptr, offset_ptr[6]);
            float32x4_t _v111 = gridsample_load_pack4_neon(srcptr, offset_ptr[7]);

            float32x4_t _alpha = vdupq_n_f32(value_ptr[0]);
            float32x4_t _beta = vdupq_n_f32(value_ptr[1]);
            float32x4_t _gamma = vdupq_n_f32(value_ptr[2]);

            float32x4_t _v00 = gridsample_lerp_neon(_v000, _v001, _alpha);
            float32x4_t _v01 = gridsample_lerp_neon(_v010, _v011, _alpha);
            float32x4_t _v10 = gridsample_lerp_neon(_v100, _v101, _alpha);
            float32x4_t _v11 = gridsample_lerp_neon(_v110, _v111, _alpha);
            float32x4_t _v0 = gridsample_lerp_neon(_v00, _v01, _beta);
            float32x4_t _v1 = gridsample_lerp_neon(_v10, _v11, _beta);
            float32x4_t _v = gridsample_lerp_neon(_v0, _v1, _gamma);

            vst1q_f32(dstptr, _v);

            dstptr += 4;
            offset_value_ptr += 11;
        }
    }
}

static void gridsample_nearest_apply_interpolation_pack4_neon(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h * dst.d;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = (float*)dst.channel(q) + (size_t)i0 * 4;
        const int* offset_ptr = (const int*)offset_value.data + i0;

        for (int i = i0; i < i1; i++)
        {
            vst1q_f32(dstptr, gridsample_load_pack4_neon(srcptr, offset_ptr[0]));

            offset_ptr++;
            dstptr += 4;
        }
    }
}

static void gridsample_bicubic_apply_interpolation_pack4_neon(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = (float*)dst.channel(q) + (size_t)i0 * 4;
        const float* offset_value_ptr = (const float*)offset_value.data + (size_t)i0 * 16;

        for (int i = i0; i < i1; i++)
        {
            const int* xofs = (const int*)offset_value_ptr;
            const int* yofs = (const int*)offset_value_ptr + 8;
            float32x4_t _a = vld1q_f32(offset_value_ptr + 4);
            float32x4_t _b = vld1q_f32(offset_value_ptr + 12);

            float32x4_t _rows[4];
            for (int j = 0; j < 4; j++)
            {
                if (yofs[j] < 0)
                {
                    _rows[j] = vdupq_n_f32(0.f);
                    continue;
                }

                const float* ptr = srcptr + yofs[j];
                float32x4_t _v0 = gridsample_load_pack4_neon(ptr, xofs[0]);
                float32x4_t _v1 = gridsample_load_pack4_neon(ptr, xofs[1]);
                float32x4_t _v2 = gridsample_load_pack4_neon(ptr, xofs[2]);
                float32x4_t _v3 = gridsample_load_pack4_neon(ptr, xofs[3]);

                _rows[j] = vmulq_lane_f32(_v0, vget_low_f32(_a), 0);
                _rows[j] = vmlaq_lane_f32(_rows[j], _v1, vget_low_f32(_a), 1);
                _rows[j] = vmlaq_lane_f32(_rows[j], _v2, vget_high_f32(_a), 0);
                _rows[j] = vmlaq_lane_f32(_rows[j], _v3, vget_high_f32(_a), 1);
            }

            float32x4_t _v = vmulq_lane_f32(_rows[0], vget_low_f32(_b), 0);
            _v = vmlaq_lane_f32(_v, _rows[1], vget_low_f32(_b), 1);
            _v = vmlaq_lane_f32(_v, _rows[2], vget_high_f32(_b), 0);
            _v = vmlaq_lane_f32(_v, _rows[3], vget_high_f32(_b), 1);
            vst1q_f32(dstptr, _v);

            dstptr += 4;
            offset_value_ptr += 16;
        }
    }
}
#endif // __ARM_NEON

static void gridsample_2d_bilinear_apply_interpolation(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = dst.channel(q);
        const float* offset_value_ptr = (const float*)offset_value.data + (size_t)i0 * 6;

        int i = i0;
#if __ARM_NEON
        for (; i + 3 < i1; i += 4)
        {
            const int* offset_ptr = (const int*)offset_value_ptr;
            float32x4_t _alpha = gridsample_set4_neon(offset_value_ptr[4], offset_value_ptr[10], offset_value_ptr[16], offset_value_ptr[22]);
            float32x4_t _beta = gridsample_set4_neon(offset_value_ptr[5], offset_value_ptr[11], offset_value_ptr[17], offset_value_ptr[23]);

            float32x4_t _v00 = gridsample_gather_neon(srcptr, offset_ptr + 0, 6);
            float32x4_t _v01 = gridsample_gather_neon(srcptr, offset_ptr + 1, 6);
            float32x4_t _v10 = gridsample_gather_neon(srcptr, offset_ptr + 2, 6);
            float32x4_t _v11 = gridsample_gather_neon(srcptr, offset_ptr + 3, 6);

            float32x4_t _v0 = gridsample_lerp_neon(_v00, _v01, _alpha);
            float32x4_t _v1 = gridsample_lerp_neon(_v10, _v11, _alpha);
            vst1q_f32(dstptr + i, gridsample_lerp_neon(_v0, _v1, _beta));

            offset_value_ptr += 24;
        }
#endif // __ARM_NEON
        for (; i < i1; i++)
        {
            const int* offset_ptr = (const int*)offset_value_ptr;
            const float alpha = offset_value_ptr[4];
            const float beta = offset_value_ptr[5];

            float v00 = gridsample_load(srcptr, offset_ptr[0]);
            float v01 = gridsample_load(srcptr, offset_ptr[1]);
            float v10 = gridsample_load(srcptr, offset_ptr[2]);
            float v11 = gridsample_load(srcptr, offset_ptr[3]);

            float v0 = v00 * (1.f - alpha) + v01 * alpha;
            float v1 = v10 * (1.f - alpha) + v11 * alpha;

            dstptr[i] = v0 * (1.f - beta) + v1 * beta;

            offset_value_ptr += 6;
        }
    }
}

static void gridsample_3d_bilinear_apply_interpolation(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h * dst.d;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = dst.channel(q);
        const float* offset_value_ptr = (const float*)offset_value.data + (size_t)i0 * 11;

        int i = i0;
#if __ARM_NEON
        for (; i + 3 < i1; i += 4)
        {
            const int* offset_ptr = (const int*)offset_value_ptr;
            float32x4_t _alpha = gridsample_set4_neon(offset_value_ptr[8], offset_value_ptr[19], offset_value_ptr[30], offset_value_ptr[41]);
            float32x4_t _beta = gridsample_set4_neon(offset_value_ptr[9], offset_value_ptr[20], offset_value_ptr[31], offset_value_ptr[42]);
            float32x4_t _gamma = gridsample_set4_neon(offset_value_ptr[10], offset_value_ptr[21], offset_value_ptr[32], offset_value_ptr[43]);

            float32x4_t _v000 = gridsample_gather_neon(srcptr, offset_ptr + 0, 11);
            float32x4_t _v001 = gridsample_gather_neon(srcptr, offset_ptr + 1, 11);
            float32x4_t _v010 = gridsample_gather_neon(srcptr, offset_ptr + 2, 11);
            float32x4_t _v011 = gridsample_gather_neon(srcptr, offset_ptr + 3, 11);
            float32x4_t _v100 = gridsample_gather_neon(srcptr, offset_ptr + 4, 11);
            float32x4_t _v101 = gridsample_gather_neon(srcptr, offset_ptr + 5, 11);
            float32x4_t _v110 = gridsample_gather_neon(srcptr, offset_ptr + 6, 11);
            float32x4_t _v111 = gridsample_gather_neon(srcptr, offset_ptr + 7, 11);

            float32x4_t _v00 = gridsample_lerp_neon(_v000, _v001, _alpha);
            float32x4_t _v01 = gridsample_lerp_neon(_v010, _v011, _alpha);
            float32x4_t _v10 = gridsample_lerp_neon(_v100, _v101, _alpha);
            float32x4_t _v11 = gridsample_lerp_neon(_v110, _v111, _alpha);
            float32x4_t _v0 = gridsample_lerp_neon(_v00, _v01, _beta);
            float32x4_t _v1 = gridsample_lerp_neon(_v10, _v11, _beta);
            vst1q_f32(dstptr + i, gridsample_lerp_neon(_v0, _v1, _gamma));

            offset_value_ptr += 44;
        }
#endif // __ARM_NEON
        for (; i < i1; i++)
        {
            const int* offset_ptr = (const int*)offset_value_ptr;
            const float alpha = offset_value_ptr[8];
            const float beta = offset_value_ptr[9];
            const float gamma = offset_value_ptr[10];

            float v000 = gridsample_load(srcptr, offset_ptr[0]);
            float v001 = gridsample_load(srcptr, offset_ptr[1]);
            float v010 = gridsample_load(srcptr, offset_ptr[2]);
            float v011 = gridsample_load(srcptr, offset_ptr[3]);
            float v100 = gridsample_load(srcptr, offset_ptr[4]);
            float v101 = gridsample_load(srcptr, offset_ptr[5]);
            float v110 = gridsample_load(srcptr, offset_ptr[6]);
            float v111 = gridsample_load(srcptr, offset_ptr[7]);

            float v00 = v000 * (1.f - alpha) + v001 * alpha;
            float v01 = v010 * (1.f - alpha) + v011 * alpha;
            float v10 = v100 * (1.f - alpha) + v101 * alpha;
            float v11 = v110 * (1.f - alpha) + v111 * alpha;
            float v0 = v00 * (1.f - beta) + v01 * beta;
            float v1 = v10 * (1.f - beta) + v11 * beta;

            dstptr[i] = v0 * (1.f - gamma) + v1 * gamma;

            offset_value_ptr += 11;
        }
    }
}

static void gridsample_nearest_apply_interpolation(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h * dst.d;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = dst.channel(q);
        const int* offset_ptr = (const int*)offset_value.data;

        int i = i0;
#if __ARM_NEON
        for (; i + 3 < i1; i += 4)
        {
            vst1q_f32(dstptr + i, gridsample_gather_neon(srcptr, offset_ptr + i, 1));
        }
#endif // __ARM_NEON
        for (; i < i1; i++)
        {
            dstptr[i] = gridsample_load(srcptr, offset_ptr[i]);
        }
    }
}

static void gridsample_bicubic_apply_interpolation(const Mat& src, Mat& dst, const Mat& offset_value, const Option& opt)
{
    const int channels = dst.c;
    const int grid_size = dst.w * dst.h;
    const int chunk_size = gridsample_chunk_size(channels, grid_size, opt.num_threads);
    const int nn_chunks = (grid_size + chunk_size - 1) / chunk_size;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int qi = 0; qi < channels * nn_chunks; qi++)
    {
        const int q = qi / nn_chunks;
        const int i0 = qi % nn_chunks * chunk_size;
        const int i1 = std::min(i0 + chunk_size, grid_size);

        const float* srcptr = src.channel(q);
        float* dstptr = dst.channel(q);
        const float* offset_value_ptr = (const float*)offset_value.data + (size_t)i0 * 16;

        for (int i = i0; i < i1; i++)
        {
            const int* xofs = (const int*)offset_value_ptr;
            const int* yofs = (const int*)offset_value_ptr + 8;
            const float* a = offset_value_ptr + 4;
            const float* b = offset_value_ptr + 12;

#if __ARM_NEON
            float32x4_t _rows[4];
            for (int j = 0; j < 4; j++)
            {
                if (yofs[j] < 0)
                {
                    _rows[j] = vdupq_n_f32(0.f);
                    continue;
                }

                const float* ptr = srcptr + yofs[j];
                if (xofs[0] >= 0 && xofs[3] == xofs[0] + 3)
                    _rows[j] = vld1q_f32(ptr + xofs[0]);
                else
                    _rows[j] = gridsample_gather_neon(ptr, xofs, 1);
            }

            float32x4_t _b = vld1q_f32(b);
            float32x4_t _v = vmulq_lane_f32(_rows[0], vget_low_f32(_b), 0);
            _v = vmlaq_lane_f32(_v, _rows[1], vget_low_f32(_b), 1);
            _v = vmlaq_lane_f32(_v, _rows[2], vget_high_f32(_b), 0);
            _v = vmlaq_lane_f32(_v, _rows[3], vget_high_f32(_b), 1);
            _v = vmulq_f32(_v, vld1q_f32(a));
#if __aarch64__
            dstptr[i] = vaddvq_f32(_v);
#else
            float32x2_t _s = vadd_f32(vget_low_f32(_v), vget_high_f32(_v));
            dstptr[i] = vget_lane_f32(vpadd_f32(_s, _s), 0);
#endif
#else
            float rows[4];
            for (int j = 0; j < 4; j++)
            {
                if (yofs[j] < 0)
                {
                    rows[j] = 0.f;
                    continue;
                }

                const float* ptr = srcptr + yofs[j];
                float v0 = gridsample_load(ptr, xofs[0]);
                float v1 = gridsample_load(ptr, xofs[1]);
                float v2 = gridsample_load(ptr, xofs[2]);
                float v3 = gridsample_load(ptr, xofs[3]);
                rows[j] = v0 * a[0] + v1 * a[1] + v2 * a[2] + v3 * a[3];
            }

            dstptr[i] = rows[0] * b[0] + rows[1] * b[1] + rows[2] * b[2] + rows[3] * b[3];
#endif // __ARM_NEON

            offset_value_ptr += 16;
        }
    }
}
