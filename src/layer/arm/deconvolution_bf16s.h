// Copyright 2027 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static void deconvolution_transform_kernel_sgemm_bf16s(const Mat& kernel, Mat& kernel_tm, const Mat& bias_data, Mat& bias_data_tm, int num_input, int num_output, int maxk, int out_elempack)
{
    // maxk-inch-outch to pa-maxk-outch/pa-inch
#if __ARM_NEON
    if (out_elempack == 4)
    {
        for (int p = 0; p < num_input; p++)
        {
            float* g00 = kernel_tm.row(p);
            for (int q = 0; q < num_output; q += 4)
            {
                const float* k0 = (const float*)kernel + (q * num_input + p) * maxk;
                const float* k1 = k0 + num_input * maxk;
                const float* k2 = k1 + num_input * maxk;
                const float* k3 = k2 + num_input * maxk;

                int k = 0;
                for (; k + 3 < maxk; k += 4)
                {
                    float32x4x4_t _w;
                    _w.val[0] = vld1q_f32(k0);
                    _w.val[1] = vld1q_f32(k1);
                    _w.val[2] = vld1q_f32(k2);
                    _w.val[3] = vld1q_f32(k3);
                    vst4q_f32(g00, _w);
                    k0 += 4;
                    k1 += 4;
                    k2 += 4;
                    k3 += 4;
                    g00 += 16;
                }
                for (; k < maxk; k++)
                {
                    g00[0] = *k0++;
                    g00[1] = *k1++;
                    g00[2] = *k2++;
                    g00[3] = *k3++;
                    g00 += 4;
                }
            }
        }

        if (!bias_data_tm.empty())
        {
            float* ptr = bias_data_tm;
            for (int q = 0; q < num_output; q += 4)
            {
                float32x4_t _bias = vld1q_f32((const float*)bias_data + q);
                for (int k = 0; k < maxk; k++)
                {
                    vst1q_f32(ptr, _bias);
                    ptr += 4;
                }
            }
        }
    }
#endif // __ARM_NEON

    if (out_elempack == 1)
    {
        for (int p = 0; p < num_input; p++)
        {
            float* g00 = kernel_tm.row(p);
            for (int q = 0; q < num_output; q++)
            {
                const float* kptr = (const float*)kernel + (q * num_input + p) * maxk;
                memcpy(g00, kptr, maxk * sizeof(float));
                g00 += maxk;
            }
        }

        if (!bias_data_tm.empty())
        {
            for (int q = 0; q < num_output; q++)
                bias_data_tm.range(q * maxk, maxk).fill(bias_data[q]);
        }
    }
}

static void deconvolution_col2im_nonoverlap_bf16s(const Mat& top_col2im, Mat& top_blob_bordered, const Mat& bias_data, int w, int y, int rows, int kernel_w, int kernel_h, int output_pad_bottom, const Option& opt)
{
    const int outw = top_blob_bordered.w;
    const int out_channels = top_blob_bordered.c;
    const int out_elempack = top_blob_bordered.elempack;
    const int maxk = kernel_w * kernel_h;

    // interleave the bf16 planes, gemm has already added the bias
    const int plane_size = w * rows * out_elempack;
    const int h_tiles = std::min(rows, (opt.num_threads + out_channels - 1) / out_channels);

#if __ARM_NEON
    if (out_elempack == 4)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int task = 0; task < out_channels * h_tiles; task++)
        {
            const int p = task / h_tiles;
            const int tile = task % h_tiles;
            const int begin = rows * tile / h_tiles;
            const int end = rows * (tile + 1) / h_tiles;
            const unsigned short* src = top_col2im.row<const unsigned short>(p * maxk);
            Mat outm = top_blob_bordered.channel(p);
            const uint16x4_t _bias = bias_data.empty() ? vdup_n_u16(0) : float2bfloat(vld1q_f32((const float*)bias_data + p * 4));
            for (int i = begin; i < end; i++)
            {
                for (int u = 0; u < kernel_h; u++)
                {
                    const unsigned short* sptr = src + u * kernel_w * plane_size + i * w * 4;
                    unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                    if (kernel_w == 2)
                    {
                        for (int j = 0; j < w; j++)
                        {
                            vst1q_u16(outptr, vcombine_u16(vld1_u16(sptr), vld1_u16(sptr + plane_size)));
                            sptr += 4;
                            outptr += 8;
                        }
                    }
                    else
                    {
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
                    for (int j = w * kernel_w; j < outw; j++)
                    {
                        vst1_u16(outptr, _bias);
                        outptr += 4;
                    }
                }
            }
            if (end == rows && output_pad_bottom > 0)
                outm.row_range(top_blob_bordered.h - output_pad_bottom, output_pad_bottom).fill(_bias);
        }
    }
#endif // __ARM_NEON

    if (out_elempack == 1)
    {
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int task = 0; task < out_channels * h_tiles; task++)
        {
            const int p = task / h_tiles;
            const int tile = task % h_tiles;
            const int begin = rows * tile / h_tiles;
            const int end = rows * (tile + 1) / h_tiles;
            const unsigned short* src = top_col2im.row<const unsigned short>(p * maxk);
            Mat outm = top_blob_bordered.channel(p);
            const unsigned short bias = bias_data.empty() ? 0 : float32_to_bfloat16(bias_data[p]);
            for (int i = begin; i < end; i++)
            {
                for (int u = 0; u < kernel_h; u++)
                {
                    const unsigned short* sptr = src + u * kernel_w * plane_size + i * w;
                    unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                    if (kernel_w == 2)
                    {
                        int j = 0;
#if __ARM_NEON
                        for (; j + 7 < w; j += 8)
                        {
                            uint16x8x2_t _v;
                            _v.val[0] = vld1q_u16(sptr + j);
                            _v.val[1] = vld1q_u16(sptr + plane_size + j);
                            vst2q_u16(outptr + j * 2, _v);
                        }
#endif // __ARM_NEON
                        for (; j < w; j++)
                        {
                            outptr[j * 2] = sptr[j];
                            outptr[j * 2 + 1] = sptr[plane_size + j];
                        }
                    }
                    else
                    {
                        for (int j = 0; j < w; j++)
                        {
                            for (int v = 0; v < kernel_w; v++)
                                outptr[j * kernel_w + v] = sptr[v * plane_size + j];
                        }
                    }
                    for (int j = w * kernel_w; j < outw; j++)
                        outptr[j] = bias;
                }
            }
            if (end == rows && output_pad_bottom > 0)
                outm.row_range(top_blob_bordered.h - output_pad_bottom, output_pad_bottom).fill<unsigned short>(bias);
        }
    }
}

static void deconvolution_col2im_bf16s(const Mat& top_col2im, Mat& top_blob_bordered, const Mat& bias_data, Mat& workspace, int w, int out_y, int out_h, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, int nT)
{
    const int h = top_col2im.w / w;
    const int outw = top_blob_bordered.w;
    const int out_channels = top_blob_bordered.c;
    const int out_elempack = top_blob_bordered.elempack;
    const int maxk = kernel_w * kernel_h;
    const int step = stride_w * out_elempack;
    const int row_start = out_y % workspace.h;

    // accumulate one kernel height in fp32 and recycle each row after writing it
#if __ARM_NEON
    if (out_elempack == 4)
    {
        #pragma omp parallel for num_threads(nT)
        for (int p = 0; p < out_channels; p++)
        {
            Mat outm = workspace.channel(workspace.c == out_channels ? p : get_omp_thread_num());
            const float32x4_t _bias = bias_data.empty() ? vdupq_n_f32(0.f) : vld1q_f32((const float*)bias_data + p * 4);
            if (out_y == 0)
                outm.fill(_bias);

            unsigned short* outptr = top_blob_bordered.channel(p).row<unsigned short>(out_y);
            int r = row_start;
            for (int i = 0; i < h; i++)
            {
                for (int u = 0; u < kernel_h; u++)
                {
                    int sy = r + u * dilation_h;
                    if (sy >= outm.h)
                        sy -= outm.h;

                    for (int v = 0; v < kernel_w; v++)
                    {
                        const float* sptr = top_col2im.row(p * maxk + u * kernel_w + v) + i * w * 4;
                        float* ptr = outm.row(sy) + v * dilation_w * 4;

                        int j = 0;
                        for (; j + 3 < w; j += 4)
                        {
                            float32x4_t _v0 = vld1q_f32(ptr);
                            float32x4_t _v1 = vld1q_f32(ptr + step);
                            float32x4_t _v2 = vld1q_f32(ptr + step * 2);
                            float32x4_t _v3 = vld1q_f32(ptr + step * 3);
                            vst1q_f32(ptr, vaddq_f32(_v0, vld1q_f32(sptr)));
                            vst1q_f32(ptr + step, vaddq_f32(_v1, vld1q_f32(sptr + 4)));
                            vst1q_f32(ptr + step * 2, vaddq_f32(_v2, vld1q_f32(sptr + 8)));
                            vst1q_f32(ptr + step * 3, vaddq_f32(_v3, vld1q_f32(sptr + 12)));
                            ptr += step * 4;
                            sptr += 16;
                        }
                        for (; j < w; j++)
                        {
                            vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr)));
                            ptr += step;
                            sptr += 4;
                        }
                    }
                }

                // the last input row also flushes the kernel tail and output padding
                const int rows = i + 1 == h ? out_h - i * stride_h : stride_h;
                for (int t = 0; t < rows; t++)
                {
                    float* ptr = outm.row(r);
                    int j = 0;
                    for (; j + 1 < outw; j += 2)
                    {
                        uint16x4_t _v0 = float2bfloat(vld1q_f32(ptr));
                        uint16x4_t _v1 = float2bfloat(vld1q_f32(ptr + 4));
                        vst1q_u16(outptr, vcombine_u16(_v0, _v1));
                        vst1q_f32(ptr, _bias);
                        vst1q_f32(ptr + 4, _bias);
                        ptr += 8;
                        outptr += 8;
                    }
                    for (; j < outw; j++)
                    {
                        vst1_u16(outptr, float2bfloat(vld1q_f32(ptr)));
                        vst1q_f32(ptr, _bias);
                        ptr += 4;
                        outptr += 4;
                    }

                    if (++r == outm.h)
                        r = 0;
                }
            }
        }
    }
#endif // __ARM_NEON

    if (out_elempack == 1)
    {
        #pragma omp parallel for num_threads(nT)
        for (int p = 0; p < out_channels; p++)
        {
            Mat outm = workspace.channel(workspace.c == out_channels ? p : get_omp_thread_num());
            const float bias = bias_data.empty() ? 0.f : bias_data[p];
#if __ARM_NEON
            const float32x4_t _bias = vdupq_n_f32(bias);
#endif // __ARM_NEON
            if (out_y == 0)
                outm.fill(bias);

            unsigned short* outptr = top_blob_bordered.channel(p).row<unsigned short>(out_y);
            int r = row_start;
            for (int i = 0; i < h; i++)
            {
                for (int u = 0; u < kernel_h; u++)
                {
                    int sy = r + u * dilation_h;
                    if (sy >= outm.h)
                        sy -= outm.h;

                    for (int v = 0; v < kernel_w; v++)
                    {
                        const float* sptr = top_col2im.row(p * maxk + u * kernel_w + v) + i * w;
                        float* ptr = outm.row(sy) + v * dilation_w;

                        int j = 0;
#if __ARM_NEON
                        if (step == 1)
                        {
                            for (; j + 3 < w; j += 4)
                            {
                                vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr)));
                                ptr += 4;
                                sptr += 4;
                            }
                        }
#endif // __ARM_NEON
                        for (; j < w; j++)
                        {
                            ptr[0] += sptr[0];
                            ptr += step;
                            sptr++;
                        }
                    }
                }

                // the last input row also flushes the kernel tail and output padding
                const int rows = i + 1 == h ? out_h - i * stride_h : stride_h;
                for (int t = 0; t < rows; t++)
                {
                    float* ptr = outm.row(r);
                    int j = 0;
#if __ARM_NEON
                    for (; j + 7 < outw; j += 8)
                    {
                        uint16x4_t _v0 = float2bfloat(vld1q_f32(ptr + j));
                        uint16x4_t _v1 = float2bfloat(vld1q_f32(ptr + j + 4));
                        vst1q_u16(outptr + j, vcombine_u16(_v0, _v1));
                        vst1q_f32(ptr + j, _bias);
                        vst1q_f32(ptr + j + 4, _bias);
                    }
                    for (; j + 3 < outw; j += 4)
                    {
                        vst1_u16(outptr + j, float2bfloat(vld1q_f32(ptr + j)));
                        vst1q_f32(ptr + j, _bias);
                    }
#endif // __ARM_NEON
                    for (; j < outw; j++)
                    {
                        outptr[j] = float32_to_bfloat16(ptr[j]);
                        ptr[j] = bias;
                    }
                    outptr += outw;

                    if (++r == outm.h)
                        r = 0;
                }
            }
        }
    }
}
