// Copyright 2027 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static int deconvolution_transform_kernel_bf16s(const Mat& kernel, Mat& kernel_tm, int num_input, int num_output, int kernel_w, int kernel_h, int elempack, int out_elempack)
{
    const int maxk = kernel_w * kernel_h;

    // kw-kh-inch-outch to pb-pa-kw-kh-inch/pa-outch/pb
    kernel_tm.create(maxk, num_input / elempack, num_output / out_elempack, (size_t)2u * elempack * out_elempack, elempack * out_elempack);
    if (kernel_tm.empty())
        return -100;

    for (int q = 0; q < num_output; q += out_elempack)
    {
        unsigned short* g00 = kernel_tm.channel(q / out_elempack);

        for (int p = 0; p < num_input; p += elempack)
        {
            const float* kptr = (const float*)kernel + (q * num_input + p) * maxk;
            for (int k = maxk - 1; k >= 0; k--)
            {
                for (int i = 0; i < elempack; i++)
                {
                    for (int j = 0; j < out_elempack; j++)
                        *g00++ = float32_to_bfloat16(kptr[(j * num_input + i) * maxk + k]);
                }
            }
        }
    }

    return 0;
}

static void deconvolution_bf16s(const Mat& bottom_blob, Mat& top_blob_bordered, const Mat& weight_data_tm, const Mat& bias_data, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int num_output, int bias_term, int activation_type, const Mat& activation_params, const Option& opt)
{
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;
    const int elempack = bottom_blob.elempack;
    const int outw = top_blob_bordered.w;
    const int outh = top_blob_bordered.h;
    const int out_elempack = top_blob_bordered.elempack;
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;
    const int maxk = kernel_w * kernel_h;

#if __ARM_NEON
    if (elempack == 4 && out_elempack == 4)
    {
        {
            // num_output
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < num_output / out_elempack; p++)
            {
                unsigned short* outptr = top_blob_bordered.channel(p);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        float32x4_t _sum = vdupq_n_f32(0.f);

                        if (bias_term)
                        {
                            _sum = vld1q_f32(((const float*)bias_data) + p * 4);
                        }

                        const unsigned short* kptr = weight_data_tm.channel(p);

                        // channels
                        for (int q = 0; q < channels; q++)
                        {
                            const Mat m = bottom_blob.channel(q);

                            for (int y = 0; y < kernel_h; y++)
                            {
                                int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                                if (sys < 0 || sys % stride_h != 0)
                                    continue;

                                int sy = sys / stride_h;
                                if (sy >= h)
                                    continue;

                                for (int x = 0; x < kernel_w; x++)
                                {
                                    int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                    if (sxs < 0 || sxs % stride_w != 0)
                                        continue;

                                    int sx = sxs / stride_w;
                                    if (sx >= w)
                                        continue;

                                    const unsigned short* sptr = m.row<const unsigned short>(sy) + sx * 4;

                                    float32x4_t _val = bfloat2float(vld1_u16(sptr));

                                    int k = y * kernel_w + x;

                                    float32x4_t _w0 = bfloat2float(vld1_u16(kptr + k * 16));
                                    float32x4_t _w1 = bfloat2float(vld1_u16(kptr + k * 16 + 4));
                                    float32x4_t _w2 = bfloat2float(vld1_u16(kptr + k * 16 + 8));
                                    float32x4_t _w3 = bfloat2float(vld1_u16(kptr + k * 16 + 12));

#if __aarch64__
                                    _sum = vmlaq_laneq_f32(_sum, _w0, _val, 0);
                                    _sum = vmlaq_laneq_f32(_sum, _w1, _val, 1);
                                    _sum = vmlaq_laneq_f32(_sum, _w2, _val, 2);
                                    _sum = vmlaq_laneq_f32(_sum, _w3, _val, 3);
#else
                                    _sum = vmlaq_lane_f32(_sum, _w0, vget_low_f32(_val), 0);
                                    _sum = vmlaq_lane_f32(_sum, _w1, vget_low_f32(_val), 1);
                                    _sum = vmlaq_lane_f32(_sum, _w2, vget_high_f32(_val), 0);
                                    _sum = vmlaq_lane_f32(_sum, _w3, vget_high_f32(_val), 1);
#endif
                                }
                            }

                            kptr += maxk * 16;
                        }

                        _sum = activation_ps(_sum, activation_type, activation_params);

                        vst1_u16(outptr + j * 4, float2bfloat(_sum));
                    }

                    outptr += outw * 4;
                }
            }
        }
    }

    if (elempack == 1 && out_elempack == 4)
    {
        {
            // num_output
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < num_output / out_elempack; p++)
            {
                unsigned short* outptr = top_blob_bordered.channel(p);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        float32x4_t _sum = vdupq_n_f32(0.f);

                        if (bias_term)
                        {
                            _sum = vld1q_f32(((const float*)bias_data) + p * 4);
                        }

                        const unsigned short* kptr = weight_data_tm.channel(p);

                        // channels
                        for (int q = 0; q < channels; q++)
                        {
                            const Mat m = bottom_blob.channel(q);

                            for (int y = 0; y < kernel_h; y++)
                            {
                                int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                                if (sys < 0 || sys % stride_h != 0)
                                    continue;

                                int sy = sys / stride_h;
                                if (sy >= h)
                                    continue;

                                const unsigned short* sptr = m.row<const unsigned short>(sy);

                                for (int x = 0; x < kernel_w; x++)
                                {
                                    int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                    if (sxs < 0 || sxs % stride_w != 0)
                                        continue;

                                    int sx = sxs / stride_w;
                                    if (sx >= w)
                                        continue;

                                    float32x4_t _val = vdupq_n_f32(bfloat16_to_float32(sptr[sx]));

                                    int k = y * kernel_w + x;

                                    float32x4_t _w = bfloat2float(vld1_u16(kptr + k * 4));

                                    _sum = vmlaq_f32(_sum, _val, _w);
                                }
                            }

                            kptr += maxk * 4;
                        }

                        _sum = activation_ps(_sum, activation_type, activation_params);

                        vst1_u16(outptr + j * 4, float2bfloat(_sum));
                    }

                    outptr += outw * 4;
                }
            }
        }
    }

    if (elempack == 4 && out_elempack == 1)
    {
        {
            // num_output
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < num_output / out_elempack; p++)
            {
                unsigned short* outptr = top_blob_bordered.channel(p);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        float sum = 0.f;

                        if (bias_term)
                        {
                            sum = bias_data[p];
                        }

                        const unsigned short* kptr = weight_data_tm.channel(p);

                        // channels
                        for (int q = 0; q < channels; q++)
                        {
                            const Mat m = bottom_blob.channel(q);

                            for (int y = 0; y < kernel_h; y++)
                            {
                                int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                                if (sys < 0 || sys % stride_h != 0)
                                    continue;

                                int sy = sys / stride_h;
                                if (sy >= h)
                                    continue;

                                for (int x = 0; x < kernel_w; x++)
                                {
                                    int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                    if (sxs < 0 || sxs % stride_w != 0)
                                        continue;

                                    int sx = sxs / stride_w;
                                    if (sx >= w)
                                        continue;

                                    const unsigned short* sptr = m.row<const unsigned short>(sy) + sx * 4;

                                    float32x4_t _val = bfloat2float(vld1_u16(sptr));

                                    int k = y * kernel_w + x;

                                    float32x4_t _w = bfloat2float(vld1_u16(kptr + k * 4));

                                    float32x4_t _s4 = vmulq_f32(_val, _w);
#if __aarch64__
                                    sum += vaddvq_f32(_s4); // dot
#else
                                    float32x2_t _ss = vadd_f32(vget_low_f32(_s4), vget_high_f32(_s4));
                                    _ss = vpadd_f32(_ss, _ss);
                                    sum += vget_lane_f32(_ss, 0);
#endif
                                }
                            }

                            kptr += maxk * 4;
                        }

                        sum = activation_ss(sum, activation_type, activation_params);

                        outptr[j] = float32_to_bfloat16(sum);
                    }

                    outptr += outw;
                }
            }
        }
    }
#endif // __ARM_NEON

    if (elempack == 1 && out_elempack == 1)
    {
        {
            // num_output
            #pragma omp parallel for num_threads(opt.num_threads)
            for (int p = 0; p < num_output; p++)
            {
                unsigned short* outptr = top_blob_bordered.channel(p);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        float sum = 0.f;

                        if (bias_term)
                        {
                            sum = bias_data[p];
                        }

                        const unsigned short* kptr = weight_data_tm.channel(p);

                        // channels
                        for (int q = 0; q < channels; q++)
                        {
                            const Mat m = bottom_blob.channel(q);

                            for (int y = 0; y < kernel_h; y++)
                            {
                                int sys = (i + y * dilation_h - (kernel_extent_h - 1));
                                if (sys < 0 || sys % stride_h != 0)
                                    continue;

                                int sy = sys / stride_h;
                                if (sy >= h)
                                    continue;

                                const unsigned short* sptr = m.row<const unsigned short>(sy);

                                for (int x = 0; x < kernel_w; x++)
                                {
                                    int sxs = (j + x * dilation_w - (kernel_extent_w - 1));
                                    if (sxs < 0 || sxs % stride_w != 0)
                                        continue;

                                    int sx = sxs / stride_w;
                                    if (sx >= w)
                                        continue;

                                    float val = bfloat16_to_float32(sptr[sx]);

                                    int k = y * kernel_w + x;

                                    float w = bfloat16_to_float32(kptr[k]);

                                    sum += val * w;
                                }
                            }

                            kptr += maxk;
                        }

                        sum = activation_ss(sum, activation_type, activation_params);

                        outptr[j] = float32_to_bfloat16(sum);
                    }

                    outptr += outw;
                }
            }
        }
    }
}

static void deconvolution_col2im_nonoverlap_bf16s(const Mat& top_col2im, Mat& top_blob_bordered, const Mat& bias_data, int w, int h, int y, int rows, int kernel_w, int kernel_h, const Option& opt)
{
    const int outw = top_blob_bordered.w;
    const int out_channels = top_blob_bordered.c;
    const int out_elempack = top_blob_bordered.elempack;
    const int maxk = kernel_w * kernel_h;

    // interleave kernel planes
    const int plane_size = top_col2im.w * out_elempack;
    const int output_pad_right = outw - w * kernel_w;
    const int output_pad_bottom = top_blob_bordered.h - h * kernel_h;
    const int nT = std::min(opt.num_threads, out_channels * rows);
    const int h_tiles = (nT + out_channels - 1) / out_channels;

#if __ARM_NEON
    if (out_elempack == 4)
    {
        #pragma omp parallel for num_threads(nT)
        for (int task = 0; task < out_channels * h_tiles; task++)
        {
            const int p = task / h_tiles;
            const int tile = task % h_tiles;
            const int begin = rows * tile / h_tiles;
            const int end = rows * (tile + 1) / h_tiles;
            const unsigned short* src = top_col2im.row<const unsigned short>(p * maxk) + begin * w * 4;
            Mat outm = top_blob_bordered.channel(p);

            for (int u = 0; u < kernel_h; u++)
            {
                const unsigned short* sptr = src + u * kernel_w * plane_size;
                if (kernel_w == 2)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
                        for (; j + 1 < w; j += 2)
                        {
                            uint16x8_t _v0 = vld1q_u16(sptr);
                            uint16x8_t _v1 = vld1q_u16(sptr + plane_size);
                            vst1q_u16(outptr, vcombine_u16(vget_low_u16(_v0), vget_low_u16(_v1)));
                            vst1q_u16(outptr + 8, vcombine_u16(vget_high_u16(_v0), vget_high_u16(_v1)));
                            sptr += 8;
                            outptr += 16;
                        }
                        for (; j < w; j++)
                        {
                            vst1q_u16(outptr, vcombine_u16(vld1_u16(sptr), vld1_u16(sptr + plane_size)));
                            sptr += 4;
                            outptr += 8;
                        }
                    }
                }
                else if (kernel_w == 3)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
                        for (; j + 1 < w; j += 2)
                        {
                            uint16x8_t _v0 = vld1q_u16(sptr);
                            uint16x8_t _v1 = vld1q_u16(sptr + plane_size);
                            uint16x8_t _v2 = vld1q_u16(sptr + plane_size * 2);
                            vst1q_u16(outptr, vcombine_u16(vget_low_u16(_v0), vget_low_u16(_v1)));
                            vst1q_u16(outptr + 8, vcombine_u16(vget_low_u16(_v2), vget_high_u16(_v0)));
                            vst1q_u16(outptr + 16, vcombine_u16(vget_high_u16(_v1), vget_high_u16(_v2)));
                            sptr += 8;
                            outptr += 24;
                        }
                        for (; j < w; j++)
                        {
                            vst1q_u16(outptr, vcombine_u16(vld1_u16(sptr), vld1_u16(sptr + plane_size)));
                            vst1_u16(outptr + 8, vld1_u16(sptr + plane_size * 2));
                            sptr += 4;
                            outptr += 12;
                        }
                    }
                }
                else if (kernel_w == 4)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
                        for (; j + 1 < w; j += 2)
                        {
                            uint16x8_t _v0 = vld1q_u16(sptr);
                            uint16x8_t _v1 = vld1q_u16(sptr + plane_size);
                            uint16x8_t _v2 = vld1q_u16(sptr + plane_size * 2);
                            uint16x8_t _v3 = vld1q_u16(sptr + plane_size * 3);
                            vst1q_u16(outptr, vcombine_u16(vget_low_u16(_v0), vget_low_u16(_v1)));
                            vst1q_u16(outptr + 8, vcombine_u16(vget_low_u16(_v2), vget_low_u16(_v3)));
                            vst1q_u16(outptr + 16, vcombine_u16(vget_high_u16(_v0), vget_high_u16(_v1)));
                            vst1q_u16(outptr + 24, vcombine_u16(vget_high_u16(_v2), vget_high_u16(_v3)));
                            sptr += 8;
                            outptr += 32;
                        }
                        for (; j < w; j++)
                        {
                            vst1q_u16(outptr, vcombine_u16(vld1_u16(sptr), vld1_u16(sptr + plane_size)));
                            vst1q_u16(outptr + 8, vcombine_u16(vld1_u16(sptr + plane_size * 2), vld1_u16(sptr + plane_size * 3)));
                            sptr += 4;
                            outptr += 16;
                        }
                    }
                }
                else
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        for (int j = 0; j < w; j++)
                        {
                            for (int v = 0; v < kernel_w; v++)
                            {
                                vst1_u16(outptr, vld1_u16(sptr + v * plane_size));
                                outptr += 4;
                            }
                            sptr += 4;
                        }
                    }
                }
            }

            if (output_pad_right == 0 && output_pad_bottom == 0)
                continue;

            const uint16x4_t _bias = bias_data.empty() ? vdup_n_u16(0) : float2bfloat(vld1q_f32((const float*)bias_data + p * 4));
            if (output_pad_right > 0)
            {
                for (int i = (y + begin) * kernel_h; i < (y + end) * kernel_h; i++)
                    outm.range(i * outw + w * kernel_w, output_pad_right).fill(_bias);
            }
            if (y + end == h && output_pad_bottom > 0)
                outm.row_range(h * kernel_h, output_pad_bottom).fill(_bias);
        }
    }
#endif // __ARM_NEON

    if (out_elempack == 1)
    {
        #pragma omp parallel for num_threads(nT)
        for (int task = 0; task < out_channels * h_tiles; task++)
        {
            const int p = task / h_tiles;
            const int tile = task % h_tiles;
            const int begin = rows * tile / h_tiles;
            const int end = rows * (tile + 1) / h_tiles;
            const unsigned short* src = top_col2im.row<const unsigned short>(p * maxk) + begin * w;
            Mat outm = top_blob_bordered.channel(p);

            for (int u = 0; u < kernel_h; u++)
            {
                const unsigned short* sptr = src + u * kernel_w * plane_size;
#if __ARM_NEON
                if (kernel_w == 2)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
                        for (; j + 7 < w; j += 8)
                        {
                            uint16x8x2_t _v;
                            _v.val[0] = vld1q_u16(sptr);
                            _v.val[1] = vld1q_u16(sptr + plane_size);
                            vst2q_u16(outptr, _v);
                            sptr += 8;
                            outptr += 16;
                        }
                        for (; j < w; j++)
                        {
                            outptr[0] = sptr[0];
                            outptr[1] = sptr[plane_size];
                            sptr++;
                            outptr += 2;
                        }
                    }
                }
                else if (kernel_w == 3)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
                        for (; j + 7 < w; j += 8)
                        {
                            uint16x8x3_t _v;
                            _v.val[0] = vld1q_u16(sptr);
                            _v.val[1] = vld1q_u16(sptr + plane_size);
                            _v.val[2] = vld1q_u16(sptr + plane_size * 2);
                            vst3q_u16(outptr, _v);
                            sptr += 8;
                            outptr += 24;
                        }
                        for (; j < w; j++)
                        {
                            outptr[0] = sptr[0];
                            outptr[1] = sptr[plane_size];
                            outptr[2] = sptr[plane_size * 2];
                            sptr++;
                            outptr += 3;
                        }
                    }
                }
                else if (kernel_w == 4)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
                        for (; j + 7 < w; j += 8)
                        {
                            uint16x8x4_t _v;
                            _v.val[0] = vld1q_u16(sptr);
                            _v.val[1] = vld1q_u16(sptr + plane_size);
                            _v.val[2] = vld1q_u16(sptr + plane_size * 2);
                            _v.val[3] = vld1q_u16(sptr + plane_size * 3);
                            vst4q_u16(outptr, _v);
                            sptr += 8;
                            outptr += 32;
                        }
                        for (; j < w; j++)
                        {
                            outptr[0] = sptr[0];
                            outptr[1] = sptr[plane_size];
                            outptr[2] = sptr[plane_size * 2];
                            outptr[3] = sptr[plane_size * 3];
                            sptr++;
                            outptr += 4;
                        }
                    }
                }
                else
#endif // __ARM_NEON
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        for (int j = 0; j < w; j++)
                        {
                            for (int v = 0; v < kernel_w; v++)
                                *outptr++ = sptr[v * plane_size];
                            sptr++;
                        }
                    }
                }
            }

            if (output_pad_right == 0 && output_pad_bottom == 0)
                continue;

            const unsigned short bias = bias_data.empty() ? 0 : float32_to_bfloat16(bias_data[p]);
            if (output_pad_right > 0)
            {
                for (int i = (y + begin) * kernel_h; i < (y + end) * kernel_h; i++)
                    outm.range(i * outw + w * kernel_w, output_pad_right).fill<unsigned short>(bias);
            }
            if (y + end == h && output_pad_bottom > 0)
                outm.row_range(h * kernel_h, output_pad_bottom).fill<unsigned short>(bias);
        }
    }
}

#if __ARM_NEON
static inline void deconvolution_col2im_pack4_bf16s(const float* sptr, float* outptr, int w, int plane_size, int kernel_w, int dilation_w, int stride_w)
{
    int v = 0;
    if (stride_w == 2 && dilation_w == 1)
    {
        // adjacent kernel columns contribute to even and odd pixels
        for (; v + 1 < kernel_w; v += 2)
        {
            const float* sptr0 = sptr + v * plane_size;
            const float* sptr1 = sptr0 + plane_size;
            float* ptr = outptr + v * 4;

            int j = 0;
            for (; j + 1 < w; j += 2)
            {
                float32x4_t _v0 = vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr0));
                float32x4_t _v1 = vaddq_f32(vld1q_f32(ptr + 4), vld1q_f32(sptr1));
                float32x4_t _v2 = vaddq_f32(vld1q_f32(ptr + 8), vld1q_f32(sptr0 + 4));
                float32x4_t _v3 = vaddq_f32(vld1q_f32(ptr + 12), vld1q_f32(sptr1 + 4));
                vst1q_f32(ptr, _v0);
                vst1q_f32(ptr + 4, _v1);
                vst1q_f32(ptr + 8, _v2);
                vst1q_f32(ptr + 12, _v3);
                ptr += 16;
                sptr0 += 8;
                sptr1 += 8;
            }
            for (; j < w; j++)
            {
                vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr0)));
                vst1q_f32(ptr + 4, vaddq_f32(vld1q_f32(ptr + 4), vld1q_f32(sptr1)));
                ptr += 8;
                sptr0 += 4;
                sptr1 += 4;
            }
        }
    }

    for (; v < kernel_w; v++)
    {
        const float* sptr0 = sptr + v * plane_size;
        float* ptr = outptr + v * dilation_w * 4;

        int j = 0;
        if (stride_w == 1)
        {
            for (; j + 3 < w; j += 4)
            {
                float32x4_t _v0 = vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr0));
                float32x4_t _v1 = vaddq_f32(vld1q_f32(ptr + 4), vld1q_f32(sptr0 + 4));
                float32x4_t _v2 = vaddq_f32(vld1q_f32(ptr + 8), vld1q_f32(sptr0 + 8));
                float32x4_t _v3 = vaddq_f32(vld1q_f32(ptr + 12), vld1q_f32(sptr0 + 12));
                vst1q_f32(ptr, _v0);
                vst1q_f32(ptr + 4, _v1);
                vst1q_f32(ptr + 8, _v2);
                vst1q_f32(ptr + 12, _v3);
                ptr += 16;
                sptr0 += 16;
            }
        }
        for (; j < w; j++)
        {
            vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr0)));
            ptr += stride_w * 4;
            sptr0 += 4;
        }
    }
}
#endif // __ARM_NEON

static inline void deconvolution_col2im_pack1_bf16s(const float* sptr, float* outptr, int w, int plane_size, int kernel_w, int dilation_w, int stride_w)
{
    int v = 0;
#if __ARM_NEON
    if (stride_w == 2 && dilation_w == 1)
    {
        for (; v + 1 < kernel_w; v += 2)
        {
            const float* sptr0 = sptr + v * plane_size;
            const float* sptr1 = sptr0 + plane_size;
            float* ptr = outptr + v;

            int j = 0;
            for (; j + 3 < w; j += 4)
            {
                float32x4x2_t _v = vld2q_f32(ptr);
                _v.val[0] = vaddq_f32(_v.val[0], vld1q_f32(sptr0));
                _v.val[1] = vaddq_f32(_v.val[1], vld1q_f32(sptr1));
                vst2q_f32(ptr, _v);
                ptr += 8;
                sptr0 += 4;
                sptr1 += 4;
            }
            for (; j < w; j++)
            {
                ptr[0] += *sptr0++;
                ptr[1] += *sptr1++;
                ptr += 2;
            }
        }
    }
#endif // __ARM_NEON

    for (; v < kernel_w; v++)
    {
        const float* sptr0 = sptr + v * plane_size;
        float* ptr = outptr + v * dilation_w;

        int j = 0;
#if __ARM_NEON
        if (stride_w == 1)
        {
            for (; j + 3 < w; j += 4)
            {
                vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr0)));
                ptr += 4;
                sptr0 += 4;
            }
        }
        else if (stride_w == 2)
        {
            // the last odd lane may lie beyond the row
            for (; j + 4 < w; j += 4)
            {
                float32x4x2_t _v = vld2q_f32(ptr);
                _v.val[0] = vaddq_f32(_v.val[0], vld1q_f32(sptr0));
                vst2q_f32(ptr, _v);
                ptr += 8;
                sptr0 += 4;
            }
        }
#endif // __ARM_NEON
        for (; j < w; j++)
        {
            ptr[0] += *sptr0++;
            ptr += stride_w;
        }
    }
}

static void deconvolution_col2im_bf16s(const Mat& top_col2im, Mat& top_blob_bordered, const Mat& bias_data, Mat& topT, int w, int rows, int out_y, int out_h, int overlap, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int activation_type, const Mat& activation_params, int nT)
{
    const int outw = top_blob_bordered.w;
    const int out_channels = top_blob_bordered.c;
    const int out_elempack = top_blob_bordered.elempack;
    const int maxk = kernel_w * kernel_h;
    const int plane_size = top_col2im.w * out_elempack;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;
    const int h_tiles = (nT + out_channels - 1) / out_channels;
    const int size = outw * out_elempack;

    #pragma omp parallel for num_threads(nT)
    for (int task = 0; task < out_channels * h_tiles; task++)
    {
        const int p = task / h_tiles;
        const int tile = task % h_tiles;
        const float* src = top_col2im.row(p * maxk);
        Mat outm = top_blob_bordered.channel(p);

        Mat tmp;
        int begin;
        int end;
        int step;
        int r = 0;
        if (overlap == 0)
        {
            tmp = topT.channel(get_omp_thread_num());
            begin = out_h * tile / h_tiles;
            end = out_h * (tile + 1) / h_tiles;
            step = 1;
        }
        else
        {
            // interleave rows in the shared ring
            tmp = topT.channel(p);
            begin = tile;
            end = std::min(out_h + overlap, top_blob_bordered.h - out_y);
            step = h_tiles;
            r = (out_y + tile) % tmp.h;
        }

        const float bias = out_elempack == 1 && !bias_data.empty() ? bias_data[p] : 0.f;
#if __ARM_NEON
        const float32x4_t _bias = out_elempack == 4 && !bias_data.empty() ? vld1q_f32((const float*)bias_data + p * 4) : vdupq_n_f32(bias);
#endif // __ARM_NEON

        for (int i = begin; i < end; i += step)
        {
            float* row = tmp.row(r);
            if (overlap)
            {
                r += h_tiles;
                if (r >= tmp.h)
                    r -= tmp.h;
            }

            if (out_y == 0 || i >= overlap)
            {
                int j = 0;
#if __ARM_NEON
                for (; j + 3 < size; j += 4)
                    vst1q_f32(row + j, _bias);
#endif // __ARM_NEON
                for (; j < size; j++)
                    row[j] = bias;
            }

            // i = sy * stride_h + u * dilation_h
            int sy = i;
            if (stride_h == 2)
                sy = i / 2;
            else if (stride_h != 1)
                sy = i / stride_h;
            sy = std::min(sy, rows - 1);
            for (int dy = i - sy * stride_h; dy < kernel_extent_h && sy >= 0; dy += stride_h, sy--)
            {
                int u = dy;
                if (dilation_h != 1)
                {
                    u = dy / dilation_h;
                    if (u * dilation_h != dy)
                        continue;
                }

                const float* sptr = src + u * kernel_w * plane_size + sy * w * out_elempack;
#if __ARM_NEON
                if (out_elempack == 4)
                    deconvolution_col2im_pack4_bf16s(sptr, row, w, plane_size, kernel_w, dilation_w, stride_w);
#endif // __ARM_NEON
                if (out_elempack == 1)
                    deconvolution_col2im_pack1_bf16s(sptr, row, w, plane_size, kernel_w, dilation_w, stride_w);
            }

            if (i >= out_h)
                continue;

            const float* ptr = row;
            unsigned short* outptr = outm.row<unsigned short>(out_y + i);
            int j = 0;
#if __ARM_NEON
            for (; j + 7 < size; j += 8)
            {
                float32x4_t _v0 = vld1q_f32(ptr);
                float32x4_t _v1 = vld1q_f32(ptr + 4);
                if (activation_type)
                {
                    _v0 = activation_ps(_v0, activation_type, activation_params);
                    _v1 = activation_ps(_v1, activation_type, activation_params);
                }
                vst1q_u16(outptr, vcombine_u16(float2bfloat(_v0), float2bfloat(_v1)));
                ptr += 8;
                outptr += 8;
            }
            for (; j + 3 < size; j += 4)
            {
                float32x4_t _v = activation_ps(vld1q_f32(ptr), activation_type, activation_params);
                vst1_u16(outptr, float2bfloat(_v));
                ptr += 4;
                outptr += 4;
            }
#endif // __ARM_NEON
            for (; j < size; j++)
            {
                *outptr++ = float32_to_bfloat16(activation_ss(*ptr++, activation_type, activation_params));
            }
        }
    }
}
