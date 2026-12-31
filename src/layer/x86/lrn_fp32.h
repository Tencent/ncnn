// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
int lrn_fp32_fma(Mat& bottom_top_blob, int region_type, int local_size, float alpha, float beta, float bias, const Option& opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
int lrn_fp32_fma4(Mat& bottom_top_blob, int region_type, int local_size, float alpha, float beta, float bias, const Option& opt);
#endif

static int lrn_fp32(Mat& bottom_top_blob, int region_type, int local_size, float alpha, float beta, float bias, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma())
        return lrn_fp32_fma(bottom_top_blob, region_type, local_size, alpha, beta, bias, opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__FMA__ && !__FMA4__
    if (ncnn::cpu_support_x86_fma4())
        return lrn_fp32_fma4(bottom_top_blob, region_type, local_size, alpha, beta, bias, opt);
#endif

    int w = bottom_top_blob.w;
    int h = bottom_top_blob.h;
    int d = bottom_top_blob.d;
    int channels = bottom_top_blob.c;
    int dims = bottom_top_blob.dims;
    size_t elemsize = bottom_top_blob.elemsize;
    int size = dims == 4 ? w * h * d : w * h;

    // squared values with local_size padding
    Mat square_blob;
    if (dims == 4)
        square_blob.create(w, h, d, channels, elemsize, opt.workspace_allocator);
    else
        square_blob.create(w, h, channels, elemsize, opt.workspace_allocator);
    if (square_blob.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        const float* ptr = bottom_top_blob.channel(q);
        float* outptr = square_blob.channel(q);

        int i = 0;
#if __AVX__
        for (; i + 7 < size; i += 8)
        {
            __m256 _p = _mm256_loadu_ps(ptr);
            __m256 _outp = _mm256_mul_ps(_p, _p);
            _mm256_storeu_ps(outptr, _outp);

            ptr += 8;
            outptr += 8;
        }
#endif // __AVX__
        for (; i < size; i++)
        {
            *outptr = *ptr * *ptr;

            ptr++;
            outptr++;
        }
    }

    if (region_type == LRN::NormRegion_ACROSS_CHANNELS)
    {
        Mat square_sum;
        if (dims == 4)
            square_sum.create(w, h, d, channels, elemsize, opt.workspace_allocator);
        else
            square_sum.create(w, h, channels, elemsize, opt.workspace_allocator);
        if (square_sum.empty())
            return -100;
        square_sum.fill(0.f);

        const float alpha_div_size = alpha / local_size;

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            // square sum
            for (int p = q - local_size / 2; p <= q + (local_size - 1) / 2; p++)
            {
                if (p < 0 || p >= channels)
                    continue;

                const float* sptr = square_blob.channel(p);
                float* ssptr = square_sum.channel(q);

                int i = 0;
#if __AVX__
                for (; i + 7 < size; i += 8)
                {
                    __m256 _sp = _mm256_loadu_ps(sptr);
                    __m256 _ssp = _mm256_loadu_ps(ssptr);
                    _ssp = _mm256_add_ps(_ssp, _sp);
                    _mm256_storeu_ps(ssptr, _ssp);

                    sptr += 8;
                    ssptr += 8;
                }
#endif // __AVX__
                for (; i < size; i++)
                {
                    *ssptr += *sptr;
                    sptr++;
                    ssptr++;
                }
            }

            float* ptr = bottom_top_blob.channel(q);
            float* ssptr = square_sum.channel(q);

            int i = 0;
#if __AVX__
            __m256 _bias = _mm256_set1_ps(bias);
            __m256 _ads = _mm256_set1_ps(alpha_div_size);
            __m256 _mb = _mm256_set1_ps(-beta);
            for (; i + 7 < size; i += 8)
            {
                __m256 _p = _mm256_loadu_ps(ptr);
                __m256 _ssp = _mm256_loadu_ps(ssptr);
                _ssp = _mm256_mul_ps(_ssp, _ads);
                _ssp = _mm256_add_ps(_ssp, _bias);
                _ssp = pow256_ps(_ssp, _mb);
                _p = _mm256_mul_ps(_p, _ssp);
                _mm256_storeu_ps(ptr, _p);

                ssptr += 8;
                ptr += 8;
            }
#endif // __AVX__
            for (; i < size; i++)
            {
                *ptr = *ptr * powf(bias + alpha_div_size * *ssptr, -beta);

                ssptr++;
                ptr++;
            }
        }
    }
    else if (region_type == LRN::NormRegion_WITHIN_CHANNEL)
    {
        int outw = w;
        int outh = h;
        int outd = d;

        Mat square_blob_bordered = square_blob;
        int pad = local_size / 2;
        if (pad > 0)
        {
            Option opt_b = opt;
            opt_b.blob_allocator = opt.workspace_allocator;
            opt_b.use_packing_layout = false;
            if (dims == 4)
                copy_make_border_3d(square_blob, square_blob_bordered, pad, local_size - pad - 1, pad, local_size - pad - 1, pad, local_size - pad - 1, BORDER_CONSTANT, 0.f, opt_b);
            else
                copy_make_border(square_blob, square_blob_bordered, pad, local_size - pad - 1, pad, local_size - pad - 1, BORDER_CONSTANT, 0.f, opt_b);
            if (square_blob_bordered.empty())
                return -100;

            w = square_blob_bordered.w;
            h = square_blob_bordered.h;
            d = square_blob_bordered.d;
        }

        if (dims == 4)
        {
            const int maxk = local_size * local_size * local_size;

            const float alpha_div_size = alpha / maxk;

            // norm window offsets
            std::vector<int> _space_ofs(maxk);
            int* space_ofs = &_space_ofs[0];
            {
                int p1 = 0;
                for (int k = 0; k < local_size; k++)
                {
                    for (int i = 0; i < local_size; i++)
                    {
                        for (int j = 0; j < local_size; j++)
                        {
                            space_ofs[p1] = k * w * h + i * w + j;
                            p1++;
                        }
                    }
                }
            }

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                float* ptr = bottom_top_blob.channel(q);
                const float* mptr = square_blob_bordered.channel(q);

                for (int z = 0; z < outd; z++)
                {
                    for (int i = 0; i < outh; i++)
                    {
                        for (int j = 0; j < outw; j++)
                        {
                            const float* sptr = mptr + (z * h + i) * w + j;

                            float ss = 0.f;
                            for (int k = 0; k < maxk; k++)
                            {
                                ss += sptr[space_ofs[k]];
                            }

                            float* outptr = ptr + (z * outh + i) * outw + j;
                            *outptr = *outptr * powf(bias + alpha_div_size * ss, -beta);
                        }
                    }
                }
            }
        }
        else
        {
            const int maxk = local_size * local_size;

            const float alpha_div_size = alpha / maxk;

            // norm window offsets
            std::vector<int> _space_ofs(maxk);
            int* space_ofs = &_space_ofs[0];
            {
                int p1 = 0;
                int p2 = 0;
                int gap = w - local_size;
                for (int i = 0; i < local_size; i++)
                {
                    for (int j = 0; j < local_size; j++)
                    {
                        space_ofs[p1] = p2;
                        p1++;
                        p2++;
                    }
                    p2 += gap;
                }
            }

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int q = 0; q < channels; q++)
            {
                float* ptr = bottom_top_blob.channel(q);
                const Mat m = square_blob_bordered.channel(q);

                for (int i = 0; i < outh; i++)
                {
                    for (int j = 0; j < outw; j++)
                    {
                        const float* sptr = m.row(i) + j;

                        float ss = 0.f;

                        for (int k = 0; k < maxk; k++)
                        {
                            float val = sptr[space_ofs[k]];
                            ss += val;
                        }

                        ptr[j] = ptr[j] * powf(bias + alpha_div_size * ss, -beta);
                    }

                    ptr += outw;
                }
            }
        }
    }

    return 0;
}
