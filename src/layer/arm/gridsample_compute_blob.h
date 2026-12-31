// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// split the spatial work on four-point boundaries when there are few channels
static int gridsample_chunk_size(int channels, int grid_size, int num_threads)
{
    if (channels >= num_threads)
        return grid_size;

    const int nn_chunks = std::max(1, std::min((num_threads + channels - 1) / channels, grid_size / 256));
    return (int)alignSize((size_t)((grid_size + nn_chunks - 1) / nn_chunks), 4);
}

#if __ARM_NEON
static float32x4_t gridsample_unnormalize_neon(int w, float32x4_t _coordx, int align_corner)
{
    if (align_corner)
    {
#if __ARM_FEATURE_FMA && !__aarch64__ && defined(__FAST_MATH__) && !defined(__clang__)
        // armv7 gcc folds the generic grid transform into a multiply-add
        float32x4_t _scale = vdupq_n_f32((w - 1) * 0.5f);
        return vmlaq_f32(_scale, _coordx, _scale);
#else
        float32x4_t _x = vmulq_n_f32(vaddq_f32(_coordx, vdupq_n_f32(1.f)), 0.5f);
        return vmulq_n_f32(_x, (float)(w - 1));
#endif
    }

    float32x4_t _x = vaddq_f32(_coordx, vdupq_n_f32(1.f));
#if __ARM_FEATURE_FMA && (!__aarch64__ || !defined(__clang__) || !defined(__FAST_MATH__))
    return vfmaq_f32(vdupq_n_f32(-0.5f), _x, vdupq_n_f32(w * 0.5f));
#else
    return vsubq_f32(vmulq_n_f32(_x, w * 0.5f), vdupq_n_f32(0.5f));
#endif
}

static float gridsample_unnormalize(int w, float coordx, int align_corner)
{
    return vgetq_lane_f32(gridsample_unnormalize_neon(w, vdupq_n_f32(coordx), align_corner), 0);
}

static float32x4_t compute_coord_neon(float32x4_t _sx, int w, int padding_mode, int align_corner)
{
    if (padding_mode == GridSample::Padding_BORDER)
    {
        _sx = vminq_f32(vdupq_n_f32((float)(w - 1)), vmaxq_f32(_sx, vdupq_n_f32(0.f)));
    }
    else if (padding_mode == GridSample::Padding_REFLECTION)
    {
        if (align_corner)
        {
            float32x4_t _high = vdupq_n_f32((float)(w - 1));
            _sx = vabsq_f32(_sx);
            _sx = vsubq_f32(_high, vabdq_f32(_sx, _high));
        }
        else
        {
            float32x4_t _half = vdupq_n_f32(0.5f);
            float32x4_t _length = vdupq_n_f32((float)w);
            _sx = vabdq_f32(_sx, vdupq_n_f32(-0.5f));
            _sx = vsubq_f32(vsubq_f32(_length, vabdq_f32(_sx, _length)), _half);
            _sx = vminq_f32(vdupq_n_f32((float)(w - 1)), vmaxq_f32(_sx, vdupq_n_f32(0.f)));
        }
    }

    return _sx;
}

static float compute_coord(float sx, int w, int padding_mode, int align_corner)
{
    return vgetq_lane_f32(compute_coord_neon(vdupq_n_f32(sx), w, padding_mode, align_corner), 0);
}
#else
static float gridsample_unnormalize(int w, float coordx, int align_corner)
{
    return align_corner ? (coordx + 1.f) * 0.5f * (w - 1) : (coordx + 1.f) * (w * 0.5f) - 0.5f;
}

static float border_coord(float x, float border)
{
    if (x < 0.f)
        return 0.f;
    if (x > border)
        return border;
    return x;
}

static float reflect_coord(float x, int high)
{
    x = fabsf(x);
    x = high - fabsf(x - high);
    return x;
}

static float compute_coord(float sx, int w, int padding_mode, int align_corner)
{
    if (padding_mode == GridSample::Padding_BORDER)
    {
        sx = border_coord(sx, w - 1);
    }
    else if (padding_mode == GridSample::Padding_REFLECTION)
    {
        if (align_corner)
        {
            sx = reflect_coord(sx, w - 1);
        }
        else
        {
            sx = reflect_coord(sx + 0.5f, w) - 0.5f;
            sx = border_coord(sx, w - 1);
        }
    }

    return sx;
}
#endif // __ARM_NEON

static bool in_bounds(int x, int y, int w, int h)
{
    return x >= 0 && y >= 0 && x < w && y < h;
}

static bool in_bounds(int x, int y, int z, int w, int h, int d)
{
    return x >= 0 && y >= 0 && z >= 0 && x < w && y < h && z < d;
}

static void gridsample_store_2d_bilinear(float* offset_value_ptr, float sample_x, float sample_y, int w, int h, int elempack)
{
    int x0 = (int)floorf(sample_x);
    int y0 = (int)floorf(sample_y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    int* offset_ptr = (int*)offset_value_ptr;
    offset_ptr[0] = in_bounds(x0, y0, w, h) ? (x0 + y0 * w) * elempack : -1;
    offset_ptr[1] = in_bounds(x1, y0, w, h) ? (x1 + y0 * w) * elempack : -1;
    offset_ptr[2] = in_bounds(x0, y1, w, h) ? (x0 + y1 * w) * elempack : -1;
    offset_ptr[3] = in_bounds(x1, y1, w, h) ? (x1 + y1 * w) * elempack : -1;

    offset_value_ptr[4] = sample_x - x0;
    offset_value_ptr[5] = sample_y - y0;
}

static void gridsample_store_2d_nearest(int* offset_ptr, float sample_x, float sample_y, int w, int h, int elempack)
{
    int x0 = (int)floorf(sample_x + 0.5f);
    int y0 = (int)floorf(sample_y + 0.5f);

    offset_ptr[0] = in_bounds(x0, y0, w, h) ? (x0 + y0 * w) * elempack : -1;
}

static void gridsample_store_3d_bilinear(float* offset_value_ptr, float sample_x, float sample_y, float sample_z, int w, int h, int d, int elempack)
{
    int x0 = (int)floorf(sample_x);
    int y0 = (int)floorf(sample_y);
    int z0 = (int)floorf(sample_z);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    int z1 = z0 + 1;

    int* offset_ptr = (int*)offset_value_ptr;
    offset_ptr[0] = in_bounds(x0, y0, z0, w, h, d) ? (x0 + y0 * w + z0 * w * h) * elempack : -1;
    offset_ptr[1] = in_bounds(x1, y0, z0, w, h, d) ? (x1 + y0 * w + z0 * w * h) * elempack : -1;
    offset_ptr[2] = in_bounds(x0, y1, z0, w, h, d) ? (x0 + y1 * w + z0 * w * h) * elempack : -1;
    offset_ptr[3] = in_bounds(x1, y1, z0, w, h, d) ? (x1 + y1 * w + z0 * w * h) * elempack : -1;
    offset_ptr[4] = in_bounds(x0, y0, z1, w, h, d) ? (x0 + y0 * w + z1 * w * h) * elempack : -1;
    offset_ptr[5] = in_bounds(x1, y0, z1, w, h, d) ? (x1 + y0 * w + z1 * w * h) * elempack : -1;
    offset_ptr[6] = in_bounds(x0, y1, z1, w, h, d) ? (x0 + y1 * w + z1 * w * h) * elempack : -1;
    offset_ptr[7] = in_bounds(x1, y1, z1, w, h, d) ? (x1 + y1 * w + z1 * w * h) * elempack : -1;

    offset_value_ptr[8] = sample_x - x0;
    offset_value_ptr[9] = sample_y - y0;
    offset_value_ptr[10] = sample_z - z0;
}

static void gridsample_store_3d_nearest(int* offset_ptr, float sample_x, float sample_y, float sample_z, int w, int h, int d, int elempack)
{
    int x0 = (int)floorf(sample_x + 0.5f);
    int y0 = (int)floorf(sample_y + 0.5f);
    int z0 = (int)floorf(sample_z + 0.5f);

    offset_ptr[0] = in_bounds(x0, y0, z0, w, h, d) ? (x0 + y0 * w + z0 * w * h) * elempack : -1;
}

static void gridsample_bicubic_coeffs(float* offset_value_ptr, float sample, int size, int stride, int padding_mode, int align_corner)
{
    const int x = (int)floorf(sample);
    int* offset_ptr = (int*)offset_value_ptr;
    for (int i = 0; i < 4; i++)
    {
        int xi = (int)compute_coord((float)(x + i - 1), size, padding_mode, align_corner);
        offset_ptr[i] = (unsigned int)xi < (unsigned int)size ? xi * stride : -1;
    }

    const float A = -0.75f;
    const float t = sample - x;
    const float s = 1.f - t;
    const float tt = t * t;
    const float ss = s * s;
    float* coeffs = offset_value_ptr + 4;
    coeffs[0] = A * t * ss;
    coeffs[1] = ((A + 2.f) * t - (A + 3.f)) * tt + 1.f;
    coeffs[2] = ((A + 2.f) * s - (A + 3.f)) * ss + 1.f;
    coeffs[3] = A * s * tt;
}

#if __ARM_NEON
static uint32x4_t gridsample_nearest_neon(float32x4_t _x)
{
    _x = vaddq_f32(_x, vdupq_n_f32(0.5f));
#if __aarch64__
    return vreinterpretq_u32_s32(vcvtmq_s32_f32(_x));
#else
    int32x4_t _i = vcvtq_s32_f32(_x);
    uint32x4_t _mask = vcltq_f32(_x, vcvtq_f32_s32(_i));
    return vaddq_u32(vreinterpretq_u32_s32(_i), _mask);
#endif
}

// unsigned indices handle both bounds in one comparison, invalid offsets become -1
static void gridsample_store_2d_bilinear_neon(float* offset_value_ptr, float32x4_t _sample_x, float32x4_t _sample_y, int w, int h, int elempack)
{
    float32x4_t _x0f = floor_ps(_sample_x);
    float32x4_t _y0f = floor_ps(_sample_y);
    uint32x4_t _x0 = vreinterpretq_u32_s32(vcvtq_s32_f32(_x0f));
    uint32x4_t _y0 = vreinterpretq_u32_s32(vcvtq_s32_f32(_y0f));
    uint32x4_t _x1 = vaddq_u32(_x0, vdupq_n_u32(1));
    uint32x4_t _y1 = vaddq_u32(_y0, vdupq_n_u32(1));

    uint32x4_t _x0_in_range = vcltq_u32(_x0, vdupq_n_u32(w));
    uint32x4_t _x1_in_range = vcltq_u32(_x1, vdupq_n_u32(w));
    uint32x4_t _y0_in_range = vcltq_u32(_y0, vdupq_n_u32(h));
    uint32x4_t _y1_in_range = vcltq_u32(_y1, vdupq_n_u32(h));

    uint32x4_t _nw_offset = vmulq_n_u32(vmlaq_n_u32(_x0, _y0, w), elempack);
    uint32x4_t _ne_offset = vaddq_u32(_nw_offset, vdupq_n_u32(elempack));
    uint32x4_t _sw_offset = vaddq_u32(_nw_offset, vdupq_n_u32(w * elempack));
    uint32x4_t _se_offset = vaddq_u32(_sw_offset, vdupq_n_u32(elempack));

    _nw_offset = vornq_u32(_nw_offset, vandq_u32(_x0_in_range, _y0_in_range));
    _ne_offset = vornq_u32(_ne_offset, vandq_u32(_x1_in_range, _y0_in_range));
    _sw_offset = vornq_u32(_sw_offset, vandq_u32(_x0_in_range, _y1_in_range));
    _se_offset = vornq_u32(_se_offset, vandq_u32(_x1_in_range, _y1_in_range));

    // transpose so that the four offsets of one output point are contiguous
    float32x4_t _offset0 = vreinterpretq_f32_u32(_nw_offset);
    float32x4_t _offset1 = vreinterpretq_f32_u32(_ne_offset);
    float32x4_t _offset2 = vreinterpretq_f32_u32(_sw_offset);
    float32x4_t _offset3 = vreinterpretq_f32_u32(_se_offset);
    transpose4x4_ps(_offset0, _offset1, _offset2, _offset3);

    float32x4_t _alpha = vsubq_f32(_sample_x, _x0f);
    float32x4_t _beta = vsubq_f32(_sample_y, _y0f);
    float32x4x2_t _alpha_beta = vzipq_f32(_alpha, _beta);

    vst1q_s32((int*)offset_value_ptr, vreinterpretq_s32_f32(_offset0));
    vst1_f32(offset_value_ptr + 4, vget_low_f32(_alpha_beta.val[0]));
    vst1q_s32((int*)offset_value_ptr + 6, vreinterpretq_s32_f32(_offset1));
    vst1_f32(offset_value_ptr + 10, vget_high_f32(_alpha_beta.val[0]));
    vst1q_s32((int*)offset_value_ptr + 12, vreinterpretq_s32_f32(_offset2));
    vst1_f32(offset_value_ptr + 16, vget_low_f32(_alpha_beta.val[1]));
    vst1q_s32((int*)offset_value_ptr + 18, vreinterpretq_s32_f32(_offset3));
    vst1_f32(offset_value_ptr + 22, vget_high_f32(_alpha_beta.val[1]));
}

static void gridsample_store_2d_nearest_neon(int* offset_ptr, float32x4_t _sample_x, float32x4_t _sample_y, int w, int h, int elempack)
{
    uint32x4_t _x = gridsample_nearest_neon(_sample_x);
    uint32x4_t _y = gridsample_nearest_neon(_sample_y);

    uint32x4_t _x_in_range = vcltq_u32(_x, vdupq_n_u32(w));
    uint32x4_t _y_in_range = vcltq_u32(_y, vdupq_n_u32(h));
    uint32x4_t _in_range = vandq_u32(_x_in_range, _y_in_range);

    uint32x4_t _offset = vmlaq_n_u32(_x, _y, w);
    _offset = vmulq_n_u32(_offset, elempack);
    _offset = vornq_u32(_offset, _in_range);

    vst1q_s32(offset_ptr, vreinterpretq_s32_u32(_offset));
}

static void gridsample_store_3d_bilinear_neon(float* offset_value_ptr, float32x4_t _sample_x, float32x4_t _sample_y, float32x4_t _sample_z, int w, int h, int d, int elempack)
{
    float32x4_t _x0f = floor_ps(_sample_x);
    float32x4_t _y0f = floor_ps(_sample_y);
    float32x4_t _z0f = floor_ps(_sample_z);
    uint32x4_t _x0 = vreinterpretq_u32_s32(vcvtq_s32_f32(_x0f));
    uint32x4_t _y0 = vreinterpretq_u32_s32(vcvtq_s32_f32(_y0f));
    uint32x4_t _z0 = vreinterpretq_u32_s32(vcvtq_s32_f32(_z0f));
    uint32x4_t _x1 = vaddq_u32(_x0, vdupq_n_u32(1));
    uint32x4_t _y1 = vaddq_u32(_y0, vdupq_n_u32(1));
    uint32x4_t _z1 = vaddq_u32(_z0, vdupq_n_u32(1));

    uint32x4_t _x0_in_range = vcltq_u32(_x0, vdupq_n_u32(w));
    uint32x4_t _x1_in_range = vcltq_u32(_x1, vdupq_n_u32(w));
    uint32x4_t _y0_in_range = vcltq_u32(_y0, vdupq_n_u32(h));
    uint32x4_t _y1_in_range = vcltq_u32(_y1, vdupq_n_u32(h));
    uint32x4_t _z0_in_range = vcltq_u32(_z0, vdupq_n_u32(d));
    uint32x4_t _z1_in_range = vcltq_u32(_z1, vdupq_n_u32(d));

    uint32x4_t _offset0 = vmulq_n_u32(vmlaq_n_u32(vmlaq_n_u32(_x0, _y0, w), _z0, w * h), elempack);
    uint32x4_t _offset1 = vaddq_u32(_offset0, vdupq_n_u32(elempack));
    uint32x4_t _offset2 = vaddq_u32(_offset0, vdupq_n_u32(w * elempack));
    uint32x4_t _offset3 = vaddq_u32(_offset2, vdupq_n_u32(elempack));
    uint32x4_t _offset4 = vaddq_u32(_offset0, vdupq_n_u32(w * h * elempack));
    uint32x4_t _offset5 = vaddq_u32(_offset4, vdupq_n_u32(elempack));
    uint32x4_t _offset6 = vaddq_u32(_offset4, vdupq_n_u32(w * elempack));
    uint32x4_t _offset7 = vaddq_u32(_offset6, vdupq_n_u32(elempack));

    uint32x4_t _xy00_in_range = vandq_u32(_x0_in_range, _y0_in_range);
    uint32x4_t _xy01_in_range = vandq_u32(_x1_in_range, _y0_in_range);
    uint32x4_t _xy10_in_range = vandq_u32(_x0_in_range, _y1_in_range);
    uint32x4_t _xy11_in_range = vandq_u32(_x1_in_range, _y1_in_range);

    _offset0 = vornq_u32(_offset0, vandq_u32(_xy00_in_range, _z0_in_range));
    _offset1 = vornq_u32(_offset1, vandq_u32(_xy01_in_range, _z0_in_range));
    _offset2 = vornq_u32(_offset2, vandq_u32(_xy10_in_range, _z0_in_range));
    _offset3 = vornq_u32(_offset3, vandq_u32(_xy11_in_range, _z0_in_range));
    _offset4 = vornq_u32(_offset4, vandq_u32(_xy00_in_range, _z1_in_range));
    _offset5 = vornq_u32(_offset5, vandq_u32(_xy01_in_range, _z1_in_range));
    _offset6 = vornq_u32(_offset6, vandq_u32(_xy10_in_range, _z1_in_range));
    _offset7 = vornq_u32(_offset7, vandq_u32(_xy11_in_range, _z1_in_range));

    // transpose so that the eight offsets of one output point are contiguous
    float32x4_t _r0 = vreinterpretq_f32_u32(_offset0);
    float32x4_t _r1 = vreinterpretq_f32_u32(_offset1);
    float32x4_t _r2 = vreinterpretq_f32_u32(_offset2);
    float32x4_t _r3 = vreinterpretq_f32_u32(_offset3);
    float32x4_t _r4 = vreinterpretq_f32_u32(_offset4);
    float32x4_t _r5 = vreinterpretq_f32_u32(_offset5);
    float32x4_t _r6 = vreinterpretq_f32_u32(_offset6);
    float32x4_t _r7 = vreinterpretq_f32_u32(_offset7);
    transpose4x4_ps(_r0, _r1, _r2, _r3);
    transpose4x4_ps(_r4, _r5, _r6, _r7);

    vst1q_s32((int*)offset_value_ptr, vreinterpretq_s32_f32(_r0));
    vst1q_s32((int*)offset_value_ptr + 4, vreinterpretq_s32_f32(_r4));
    vst1q_s32((int*)offset_value_ptr + 11, vreinterpretq_s32_f32(_r1));
    vst1q_s32((int*)offset_value_ptr + 15, vreinterpretq_s32_f32(_r5));
    vst1q_s32((int*)offset_value_ptr + 22, vreinterpretq_s32_f32(_r2));
    vst1q_s32((int*)offset_value_ptr + 26, vreinterpretq_s32_f32(_r6));
    vst1q_s32((int*)offset_value_ptr + 33, vreinterpretq_s32_f32(_r3));
    vst1q_s32((int*)offset_value_ptr + 37, vreinterpretq_s32_f32(_r7));

    float32x4x3_t _abc;
    _abc.val[0] = vsubq_f32(_sample_x, _x0f);
    _abc.val[1] = vsubq_f32(_sample_y, _y0f);
    _abc.val[2] = vsubq_f32(_sample_z, _z0f);
    vst3q_lane_f32(offset_value_ptr + 8, _abc, 0);
    vst3q_lane_f32(offset_value_ptr + 19, _abc, 1);
    vst3q_lane_f32(offset_value_ptr + 30, _abc, 2);
    vst3q_lane_f32(offset_value_ptr + 41, _abc, 3);
}

static void gridsample_store_3d_nearest_neon(int* offset_ptr, float32x4_t _sample_x, float32x4_t _sample_y, float32x4_t _sample_z, int w, int h, int d, int elempack)
{
    uint32x4_t _x = gridsample_nearest_neon(_sample_x);
    uint32x4_t _y = gridsample_nearest_neon(_sample_y);
    uint32x4_t _z = gridsample_nearest_neon(_sample_z);

    uint32x4_t _x_in_range = vcltq_u32(_x, vdupq_n_u32(w));
    uint32x4_t _y_in_range = vcltq_u32(_y, vdupq_n_u32(h));
    uint32x4_t _z_in_range = vcltq_u32(_z, vdupq_n_u32(d));
    uint32x4_t _in_range = vandq_u32(vandq_u32(_x_in_range, _y_in_range), _z_in_range);

    uint32x4_t _offset = vmlaq_n_u32(_x, _y, w);
    _offset = vmlaq_n_u32(_offset, _z, w * h);
    _offset = vmulq_n_u32(_offset, elempack);
    _offset = vornq_u32(_offset, _in_range);

    vst1q_s32(offset_ptr, vreinterpretq_s32_u32(_offset));
}

static void gridsample_bicubic_coeffs_neon(float* offset_value_ptr, float32x4_t _sample, int size, int stride, int padding_mode, int align_corner)
{
    float32x4_t _x = floor_ps(_sample);
    float32x4_t _offsets[4];
    for (int i = 0; i < 4; i++)
    {
        float32x4_t _xi = compute_coord_neon(vaddq_f32(_x, vdupq_n_f32((float)(i - 1))), size, padding_mode, align_corner);
        uint32x4_t _index = vreinterpretq_u32_s32(vcvtq_s32_f32(_xi));
        uint32x4_t _mask = vcltq_u32(_index, vdupq_n_u32(size));
        uint32x4_t _offset = vmulq_n_u32(_index, stride);
        _offsets[i] = vreinterpretq_f32_u32(vornq_u32(_offset, _mask));
    }

    const float A = -0.75f;
    float32x4_t _one = vdupq_n_f32(1.f);
    float32x4_t _t = vsubq_f32(_sample, _x);
    float32x4_t _s = vsubq_f32(_one, _t);
    float32x4_t _tt = vmulq_f32(_t, _t);
    float32x4_t _ss = vmulq_f32(_s, _s);
    float32x4_t _c0 = vmulq_f32(vmulq_n_f32(_t, A), _ss);
    float32x4_t _c1 = vmlaq_f32(_one, vmlaq_n_f32(vdupq_n_f32(-A - 3.f), _t, A + 2.f), _tt);
    float32x4_t _c2 = vmlaq_f32(_one, vmlaq_n_f32(vdupq_n_f32(-A - 3.f), _s, A + 2.f), _ss);
    float32x4_t _c3 = vmulq_f32(vmulq_n_f32(_s, A), _tt);

    transpose4x4_ps(_offsets[0], _offsets[1], _offsets[2], _offsets[3]);
    transpose4x4_ps(_c0, _c1, _c2, _c3);

    vst1q_f32(offset_value_ptr, _offsets[0]);
    vst1q_f32(offset_value_ptr + 4, _c0);
    vst1q_f32(offset_value_ptr + 16, _offsets[1]);
    vst1q_f32(offset_value_ptr + 20, _c1);
    vst1q_f32(offset_value_ptr + 32, _offsets[2]);
    vst1q_f32(offset_value_ptr + 36, _c2);
    vst1q_f32(offset_value_ptr + 48, _offsets[3]);
    vst1q_f32(offset_value_ptr + 52, _c3);
}
#endif // __ARM_NEON
