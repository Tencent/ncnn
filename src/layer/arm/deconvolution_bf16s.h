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

static void deconvolution_col2im_nonoverlap_bf16s(const Mat& top_col2im, Mat& top_blob_bordered, const Mat& bias_data, int w, int h, int y, int kernel_w, int kernel_h, const Option& opt)
{
    const int rows = top_col2im.w / w;
    const int outw = top_blob_bordered.w;
    const int out_channels = top_blob_bordered.c;
    const int out_elempack = top_blob_bordered.elempack;
    const int maxk = kernel_w * kernel_h;

    // interleave the bf16 planes, gemm has already added the bias
    const int plane_size = top_col2im.w * out_elempack;
    const int output_pad_right = outw - w * kernel_w;
    const int output_pad_bottom = top_blob_bordered.h - h * kernel_h;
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
                        for (int j = 0; j < w; j++)
                        {
                            vst1q_u16(outptr, vcombine_u16(vld1_u16(sptr), vld1_u16(sptr + plane_size)));
                            sptr += 4;
                            outptr += 8;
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
        #pragma omp parallel for num_threads(opt.num_threads)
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
                if (kernel_w == 2)
                {
                    for (int i = begin; i < end; i++)
                    {
                        unsigned short* outptr = outm.row<unsigned short>((y + i) * kernel_h + u);
                        int j = 0;
#if __ARM_NEON
                        for (; j + 7 < w; j += 8)
                        {
                            uint16x8x2_t _v;
                            _v.val[0] = vld1q_u16(sptr);
                            _v.val[1] = vld1q_u16(sptr + plane_size);
                            vst2q_u16(outptr, _v);
                            sptr += 8;
                            outptr += 16;
                        }
#endif // __ARM_NEON
                        for (; j < w; j++)
                        {
                            outptr[0] = sptr[0];
                            outptr[1] = sptr[plane_size];
                            sptr++;
                            outptr += 2;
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
                                *outptr++ = sptr[v * plane_size];
                            sptr++;
                        }
                    }
                }
            }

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

static int deconvolution_col2im_bf16s(const Mat& top_col2im, Mat& top_blob_bordered, const Mat& bias_data, Mat& workspace, int w, int h, int y, int kernel_w, int kernel_h, int dilation_w, int dilation_h, int stride_w, int stride_h, const Option& opt)
{
    const int rows = top_col2im.w / w;
    const int out_y = y * stride_h;
    const int last_rows = y + rows == h ? top_blob_bordered.h - (h - 1) * stride_h : stride_h;
    const int outw = top_blob_bordered.w;
    const int out_channels = top_blob_bordered.c;
    const int out_elempack = top_blob_bordered.elempack;
    const int maxk = kernel_w * kernel_h;
    const int gap = (top_col2im.w - w) * out_elempack;
    const int nT = std::min(opt.num_threads, out_channels);

    // keep unfinished rows per output channel across gemm calls
    const bool tiled = rows < h;
    if (y == 0)
    {
        const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;
        workspace.create(outw, kernel_extent_h, tiled ? out_channels : nT, (size_t)4u * out_elempack, out_elempack, opt.workspace_allocator);
        if (workspace.empty())
            return -100;
    }

    // recycle each fp32 row after writing it
    const int row_start = out_y % workspace.h;

#if __ARM_NEON
    if (out_elempack == 4)
    {
        const int step = stride_w * 4;

        #pragma omp parallel for num_threads(nT)
        for (int p = 0; p < out_channels; p++)
        {
            Mat outm = workspace.channel(tiled ? p : get_omp_thread_num());
            const float32x4_t _bias = bias_data.empty() ? vdupq_n_f32(0.f) : vld1q_f32((const float*)bias_data + p * 4);
            if (y == 0)
                outm.fill(_bias);

            unsigned short* outptr = top_blob_bordered.channel(p).row<unsigned short>(out_y);
            const float* src = top_col2im.row(p * maxk);
            int r = row_start;
            for (int i = 0; i < rows; i++)
            {
                const float* sptr = src + i * w * 4;
                for (int u = 0; u < kernel_h; u++)
                {
                    int sy = r + u * dilation_h;
                    if (sy >= outm.h)
                        sy -= outm.h;

                    float* outptr0 = outm.row(sy);
                    for (int v = 0; v < kernel_w; v++)
                    {
                        float* ptr = outptr0 + v * dilation_w * 4;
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
                        sptr += gap;
                    }
                }

                // flush the kernel tail and output padding after the last input row
                const int n = i + 1 == rows ? last_rows : stride_h;
                for (int t = 0; t < n; t++)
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
            Mat outm = workspace.channel(tiled ? p : get_omp_thread_num());
            const float bias = bias_data.empty() ? 0.f : bias_data[p];
#if __ARM_NEON
            const float32x4_t _bias = vdupq_n_f32(bias);
#endif // __ARM_NEON
            if (y == 0)
                outm.fill(bias);

            unsigned short* outptr = top_blob_bordered.channel(p).row<unsigned short>(out_y);
            const float* src = top_col2im.row(p * maxk);
            int r = row_start;
            for (int i = 0; i < rows; i++)
            {
                const float* sptr = src + i * w;
                for (int u = 0; u < kernel_h; u++)
                {
                    int sy = r + u * dilation_h;
                    if (sy >= outm.h)
                        sy -= outm.h;

                    float* outptr0 = outm.row(sy);
#if __ARM_NEON
                    if (stride_w == 1)
                    {
                        for (int v = 0; v < kernel_w; v++)
                        {
                            float* ptr = outptr0 + v * dilation_w;
                            int j = 0;
                            for (; j + 3 < w; j += 4)
                            {
                                vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(sptr)));
                                ptr += 4;
                                sptr += 4;
                            }
                            for (; j < w; j++)
                                *ptr++ += *sptr++;
                            sptr += gap;
                        }
                    }
                    else if (stride_w == 2)
                    {
                        for (int v = 0; v < kernel_w; v++)
                        {
                            float* ptr = outptr0 + v * dilation_w;
                            int j = 0;
                            // keep the interleaved store inside the output row
                            for (; j + 4 < w; j += 4)
                            {
                                float32x4x2_t _v = vld2q_f32(ptr);
                                _v.val[0] = vaddq_f32(_v.val[0], vld1q_f32(sptr));
                                vst2q_f32(ptr, _v);
                                ptr += 8;
                                sptr += 4;
                            }
                            for (; j < w; j++)
                            {
                                ptr[0] += *sptr++;
                                ptr += 2;
                            }
                            sptr += gap;
                        }
                    }
                    else
#endif // __ARM_NEON
                    {
                        for (int v = 0; v < kernel_w; v++)
                        {
                            float* ptr = outptr0 + v * dilation_w;
                            for (int j = 0; j < w; j++)
                            {
                                ptr[0] += *sptr++;
                                ptr += stride_w;
                            }
                            sptr += gap;
                        }
                    }
                }

                // flush the kernel tail and output padding after the last input row
                const int n = i + 1 == rows ? last_rows : stride_h;
                for (int t = 0; t < n; t++)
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

    return 0;
}
