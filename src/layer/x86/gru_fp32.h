// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__FMA__ && !__FMA4__ && !__AVX512F__
int gru_fp32_avx2(const Mat& bottom_blob, Mat& top_blob, int reverse, const Mat& weight_xc, const Mat& bias_c, const Mat& weight_hc, Mat& hidden_state, const Option& opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__AVX2__ && !__FMA__ && !__FMA4__ && !__AVX512F__
int gru_fp32_fma(const Mat& bottom_blob, Mat& top_blob, int reverse, const Mat& weight_xc, const Mat& bias_c, const Mat& weight_hc, Mat& hidden_state, const Option& opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__AVX2__ && !__FMA__ && !__FMA4__ && !__AVX512F__
int gru_fp32_fma4(const Mat& bottom_blob, Mat& top_blob, int reverse, const Mat& weight_xc, const Mat& bias_c, const Mat& weight_hc, Mat& hidden_state, const Option& opt);
#endif

static int gru_fp32(const Mat& bottom_blob, Mat& top_blob, int reverse, const Mat& weight_xc, const Mat& bias_c, const Mat& weight_hc, Mat& hidden_state, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && !__FMA__ && !__FMA4__ && !__AVX512F__
    if (ncnn::cpu_support_x86_avx2())
        return gru_fp32_avx2(bottom_blob, top_blob, reverse, weight_xc, bias_c, weight_hc, hidden_state, opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA && __AVX__ && !__AVX2__ && !__FMA__ && !__FMA4__ && !__AVX512F__
    if (ncnn::cpu_support_x86_fma())
        return gru_fp32_fma(bottom_blob, top_blob, reverse, weight_xc, bias_c, weight_hc, hidden_state, opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_FMA4 && __AVX__ && !__AVX2__ && !__FMA__ && !__FMA4__ && !__AVX512F__
    if (ncnn::cpu_support_x86_fma4())
        return gru_fp32_fma4(bottom_blob, top_blob, reverse, weight_xc, bias_c, weight_hc, hidden_state, opt);
#endif

    const int size = bottom_blob.w;
    const int T = bottom_blob.h;
    const int num_output = top_blob.w;

    if (T <= 0)
        return 0;

#if __AVX512F__
    const int B = 16;
#elif __AVX__
    const int B = 8;
#elif __SSE2__
    const int B = 4;
#else
    const int B = 1;
#endif
    const int num_blocks = (num_output + B - 1) / B;
    const int padded_output = num_blocks * B;

    // Single allocation for ping-pong padded hidden buffers allows unmasked
    // full-width SIMD loads/stores even when num_output is not a multiple of B.
    Mat h_buf(padded_output, 2, 4u, opt.workspace_allocator);
    if (h_buf.empty())
        return -100;

    float* h_cur = h_buf.row(0);
    float* h_next = h_buf.row(1);
    memcpy(h_cur, (const float*)hidden_state, (size_t)num_output * sizeof(float));
    for (int i = num_output; i < padded_output; i++)
    {
        h_cur[i] = 0.f;
    }

    // Fast path for single-frame streaming (T == 1): fuse W_xc * x and W_hc * h
    // directly in registers without allocating or writing an x_gates buffer.
    if (T == 1)
    {
        const float* x = bottom_blob.row(0);

        #pragma omp parallel for num_threads(opt.num_threads)
        for (int blk = 0; blk < num_blocks; blk++)
        {
            const float* b = bias_c.row(blk);
            const float* wxc = weight_xc.row(blk);
            const float* whc = weight_hc.row(blk);
            const int q = blk * B;

#if __AVX512F__
            __m512 _r0 = _mm512_loadu_ps(b);
            __m512 _u0 = _mm512_loadu_ps(b + 16);
            __m512 _nx0 = _mm512_loadu_ps(b + 32);
            __m512 _nh0 = _mm512_loadu_ps(b + 48);

            __m512 _r1 = _mm512_setzero_ps();
            __m512 _u1 = _mm512_setzero_ps();
            __m512 _nx1 = _mm512_setzero_ps();
            __m512 _r2 = _mm512_setzero_ps();
            __m512 _u2 = _mm512_setzero_ps();
            __m512 _nx2 = _mm512_setzero_ps();
            __m512 _r3 = _mm512_setzero_ps();
            __m512 _u3 = _mm512_setzero_ps();
            __m512 _nx3 = _mm512_setzero_ps();

            int i = 0;
            for (; i + 3 < size; i += 4)
            {
                __m512 _x0 = _mm512_set1_ps(x[i]);
                __m512 _x1 = _mm512_set1_ps(x[i + 1]);
                __m512 _x2 = _mm512_set1_ps(x[i + 2]);
                __m512 _x3 = _mm512_set1_ps(x[i + 3]);

                _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc), _x0, _r0);
                _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 16), _x0, _u0);
                _nx0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 32), _x0, _nx0);

                _r1 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 48), _x1, _r1);
                _u1 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 64), _x1, _u1);
                _nx1 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 80), _x1, _nx1);

                _r2 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 96), _x2, _r2);
                _u2 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 112), _x2, _u2);
                _nx2 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 128), _x2, _nx2);

                _r3 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 144), _x3, _r3);
                _u3 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 160), _x3, _u3);
                _nx3 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 176), _x3, _nx3);

                wxc += 192;
            }
            for (; i < size; i++)
            {
                __m512 _x0 = _mm512_set1_ps(x[i]);
                _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc), _x0, _r0);
                _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 16), _x0, _u0);
                _nx0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 32), _x0, _nx0);
                wxc += 48;
            }

            __m512 _nx = _mm512_add_ps(_mm512_add_ps(_nx0, _nx1), _mm512_add_ps(_nx2, _nx3));
            __m512 _nh1 = _mm512_setzero_ps();
            __m512 _nh2 = _mm512_setzero_ps();
            __m512 _nh3 = _mm512_setzero_ps();

            int j = 0;
            for (; j + 3 < num_output; j += 4)
            {
                __m512 _h0 = _mm512_set1_ps(h_cur[j]);
                __m512 _h1 = _mm512_set1_ps(h_cur[j + 1]);
                __m512 _h2 = _mm512_set1_ps(h_cur[j + 2]);
                __m512 _h3 = _mm512_set1_ps(h_cur[j + 3]);

                _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc), _h0, _r0);
                _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 16), _h0, _u0);
                _nh0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 32), _h0, _nh0);

                _r1 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 48), _h1, _r1);
                _u1 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 64), _h1, _u1);
                _nh1 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 80), _h1, _nh1);

                _r2 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 96), _h2, _r2);
                _u2 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 112), _h2, _u2);
                _nh2 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 128), _h2, _nh2);

                _r3 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 144), _h3, _r3);
                _u3 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 160), _h3, _u3);
                _nh3 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 176), _h3, _nh3);

                whc += 192;
            }
            for (; j < num_output; j++)
            {
                __m512 _h0 = _mm512_set1_ps(h_cur[j]);
                _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc), _h0, _r0);
                _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 16), _h0, _u0);
                _nh0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 32), _h0, _nh0);
                whc += 48;
            }

            __m512 _r = sigmoid_avx512(_mm512_add_ps(_mm512_add_ps(_r0, _r1), _mm512_add_ps(_r2, _r3)));
            __m512 _u = sigmoid_avx512(_mm512_add_ps(_mm512_add_ps(_u0, _u1), _mm512_add_ps(_u2, _u3)));
            __m512 _nh = _mm512_add_ps(_mm512_add_ps(_nh0, _nh1), _mm512_add_ps(_nh2, _nh3));
            __m512 _n = tanh512_ps(_mm512_fmadd_ps(_r, _nh, _nx));
            __m512 _h_prev = _mm512_loadu_ps(h_cur + q);
            __m512 _h_new = _mm512_fmadd_ps(_u, _mm512_sub_ps(_h_prev, _n), _n);
            _mm512_storeu_ps(h_next + q, _h_new);
#elif __AVX__
            __m256 _r0 = _mm256_loadu_ps(b);
            __m256 _u0 = _mm256_loadu_ps(b + 8);
            __m256 _nx0 = _mm256_loadu_ps(b + 16);

            __m256 _r1 = _mm256_setzero_ps();
            __m256 _u1 = _mm256_setzero_ps();
            __m256 _nx1 = _mm256_setzero_ps();
            __m256 _r2 = _mm256_setzero_ps();
            __m256 _u2 = _mm256_setzero_ps();
            __m256 _nx2 = _mm256_setzero_ps();
            __m256 _r3 = _mm256_setzero_ps();
            __m256 _u3 = _mm256_setzero_ps();
            __m256 _nx3 = _mm256_setzero_ps();

            int i = 0;
            for (; i + 3 < size; i += 4)
            {
                __m256 _x0 = _mm256_set1_ps(x[i]);
                _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc), _x0, _r0);
                _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 8), _x0, _u0);
                _nx0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 16), _x0, _nx0);

                __m256 _x1 = _mm256_set1_ps(x[i + 1]);
                _r1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 24), _x1, _r1);
                _u1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 32), _x1, _u1);
                _nx1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 40), _x1, _nx1);

                __m256 _x2 = _mm256_set1_ps(x[i + 2]);
                _r2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 48), _x2, _r2);
                _u2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 56), _x2, _u2);
                _nx2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 64), _x2, _nx2);

                __m256 _x3 = _mm256_set1_ps(x[i + 3]);
                _r3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 72), _x3, _r3);
                _u3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 80), _x3, _u3);
                _nx3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 88), _x3, _nx3);

                wxc += 96;
            }
            for (; i < size; i++)
            {
                __m256 _x0 = _mm256_set1_ps(x[i]);
                _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc), _x0, _r0);
                _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 8), _x0, _u0);
                _nx0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 16), _x0, _nx0);
                wxc += 24;
            }

            __m256 _nx = _mm256_add_ps(_mm256_add_ps(_nx0, _nx1), _mm256_add_ps(_nx2, _nx3));
            __m256 _nh0 = _mm256_loadu_ps(b + 24);
            __m256 _nh1 = _mm256_setzero_ps();
            __m256 _nh2 = _mm256_setzero_ps();
            __m256 _nh3 = _mm256_setzero_ps();

            int j = 0;
            for (; j + 3 < num_output; j += 4)
            {
                __m256 _h0 = _mm256_set1_ps(h_cur[j]);
                _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc), _h0, _r0);
                _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 8), _h0, _u0);
                _nh0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 16), _h0, _nh0);

                __m256 _h1 = _mm256_set1_ps(h_cur[j + 1]);
                _r1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 24), _h1, _r1);
                _u1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 32), _h1, _u1);
                _nh1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 40), _h1, _nh1);

                __m256 _h2 = _mm256_set1_ps(h_cur[j + 2]);
                _r2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 48), _h2, _r2);
                _u2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 56), _h2, _u2);
                _nh2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 64), _h2, _nh2);

                __m256 _h3 = _mm256_set1_ps(h_cur[j + 3]);
                _r3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 72), _h3, _r3);
                _u3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 80), _h3, _u3);
                _nh3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 88), _h3, _nh3);

                whc += 96;
            }
            for (; j < num_output; j++)
            {
                __m256 _h0 = _mm256_set1_ps(h_cur[j]);
                _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc), _h0, _r0);
                _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 8), _h0, _u0);
                _nh0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 16), _h0, _nh0);
                whc += 24;
            }

            __m256 _r = sigmoid_avx(_mm256_add_ps(_mm256_add_ps(_r0, _r1), _mm256_add_ps(_r2, _r3)));
            __m256 _u = sigmoid_avx(_mm256_add_ps(_mm256_add_ps(_u0, _u1), _mm256_add_ps(_u2, _u3)));
            __m256 _nh = _mm256_add_ps(_mm256_add_ps(_nh0, _nh1), _mm256_add_ps(_nh2, _nh3));
            __m256 _n = tanh256_ps(_mm256_comp_fmadd_ps(_r, _nh, _nx));
            __m256 _h_prev = _mm256_loadu_ps(h_cur + q);
            __m256 _h_new = _mm256_comp_fmadd_ps(_u, _mm256_sub_ps(_h_prev, _n), _n);
            _mm256_storeu_ps(h_next + q, _h_new);
#elif __SSE2__
            __m128 _r0 = _mm_loadu_ps(b);
            __m128 _u0 = _mm_loadu_ps(b + 4);
            __m128 _nx0 = _mm_loadu_ps(b + 8);
            __m128 _nh0 = _mm_loadu_ps(b + 12);

            __m128 _r1 = _mm_setzero_ps();
            __m128 _u1 = _mm_setzero_ps();
            __m128 _nx1 = _mm_setzero_ps();

            int i = 0;
            for (; i + 1 < size; i += 2)
            {
                __m128 _x0 = _mm_set1_ps(x[i]);
                __m128 _x1 = _mm_set1_ps(x[i + 1]);

                _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc), _x0, _r0);
                _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 4), _x0, _u0);
                _nx0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 8), _x0, _nx0);

                _r1 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 12), _x1, _r1);
                _u1 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 16), _x1, _u1);
                _nx1 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 20), _x1, _nx1);

                wxc += 24;
            }
            for (; i < size; i++)
            {
                __m128 _x0 = _mm_set1_ps(x[i]);
                _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc), _x0, _r0);
                _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 4), _x0, _u0);
                _nx0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 8), _x0, _nx0);
                wxc += 12;
            }

            __m128 _nx = _mm_add_ps(_nx0, _nx1);
            __m128 _nh1 = _mm_setzero_ps();

            int j = 0;
            for (; j + 1 < num_output; j += 2)
            {
                __m128 _h0 = _mm_set1_ps(h_cur[j]);
                __m128 _h1 = _mm_set1_ps(h_cur[j + 1]);

                _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc), _h0, _r0);
                _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 4), _h0, _u0);
                _nh0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 8), _h0, _nh0);

                _r1 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 12), _h1, _r1);
                _u1 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 16), _h1, _u1);
                _nh1 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 20), _h1, _nh1);

                whc += 24;
            }
            for (; j < num_output; j++)
            {
                __m128 _h0 = _mm_set1_ps(h_cur[j]);
                _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc), _h0, _r0);
                _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 4), _h0, _u0);
                _nh0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 8), _h0, _nh0);
                whc += 12;
            }

            __m128 _r = sigmoid_sse(_mm_add_ps(_r0, _r1));
            __m128 _u = sigmoid_sse(_mm_add_ps(_u0, _u1));
            __m128 _nh = _mm_add_ps(_nh0, _nh1);
            __m128 _n = tanh_ps(_mm_comp_fmadd_ps(_r, _nh, _nx));
            __m128 _h_prev = _mm_loadu_ps(h_cur + q);
            __m128 _h_new = _mm_comp_fmadd_ps(_u, _mm_sub_ps(_h_prev, _n), _n);
            _mm_storeu_ps(h_next + q, _h_new);
#else
            float R = b[0];
            float U = b[1];
            float Nx = b[2];
            float Nh = b[3];

            for (int i = 0; i < size; i++)
            {
                float xi = x[i];
                R += wxc[0] * xi;
                U += wxc[1] * xi;
                Nx += wxc[2] * xi;
                wxc += 3;
            }
            for (int j = 0; j < num_output; j++)
            {
                float hj = h_cur[j];
                R += whc[0] * hj;
                U += whc[1] * hj;
                Nh += whc[2] * hj;
                whc += 3;
            }

            R = 1.f / (1.f + expf(-R));
            U = 1.f / (1.f + expf(-U));
            float N = tanhf(Nx + R * Nh);
            h_next[q] = N + U * (h_cur[q] - N);
#endif
        }

        memcpy((float*)hidden_state, h_next, (size_t)num_output * sizeof(float));
        memcpy(top_blob.row(0), h_next, (size_t)num_output * sizeof(float));
        return 0;
    }

    // Sequence path (T > 1): bound x_gates workspace <= 96 KB so it stays L2-hot
    // and avoids large-allocation mmap/munmap page faults in default allocators.
    const int gate_stride = 3 * B;
    const int row_bytes = num_blocks * gate_stride * (int)sizeof(float);
    int T_TILE = (96 * 1024) / row_bytes;
    T_TILE = (T_TILE / 4) * 4;
    if (T_TILE < 4)
        T_TILE = 4;
    if (T_TILE > 64)
        T_TILE = 64;
    const int tile_cap = T < T_TILE ? T : T_TILE;

    Mat x_gates(num_blocks * gate_stride, tile_cap, 4u, opt.workspace_allocator);
    if (x_gates.empty())
        return -100;

    for (int t_start = 0; t_start < T; t_start += T_TILE)
    {
        const int t_len = T - t_start < T_TILE ? T - t_start : T_TILE;

        // Phase 1: Batched input projection x_gates[tt] = bias_{R,U,WN} + W_xc * x_{ti}
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int blk = 0; blk < num_blocks; blk++)
        {
            const float* b = bias_c.row(blk);
            const float* wxc_row = weight_xc.row(blk);
            const int g_off = blk * gate_stride;

#if __AVX512F__
            int tt = 0;
            for (; tt + 7 < t_len; tt += 8)
            {
                const int ti0 = reverse ? (T - 1 - (t_start + tt + 0)) : (t_start + tt + 0);
                const int ti1 = reverse ? (T - 1 - (t_start + tt + 1)) : (t_start + tt + 1);
                const int ti2 = reverse ? (T - 1 - (t_start + tt + 2)) : (t_start + tt + 2);
                const int ti3 = reverse ? (T - 1 - (t_start + tt + 3)) : (t_start + tt + 3);
                const int ti4 = reverse ? (T - 1 - (t_start + tt + 4)) : (t_start + tt + 4);
                const int ti5 = reverse ? (T - 1 - (t_start + tt + 5)) : (t_start + tt + 5);
                const int ti6 = reverse ? (T - 1 - (t_start + tt + 6)) : (t_start + tt + 6);
                const int ti7 = reverse ? (T - 1 - (t_start + tt + 7)) : (t_start + tt + 7);

                const float* x0 = bottom_blob.row(ti0);
                const float* x1 = bottom_blob.row(ti1);
                const float* x2 = bottom_blob.row(ti2);
                const float* x3 = bottom_blob.row(ti3);
                const float* x4 = bottom_blob.row(ti4);
                const float* x5 = bottom_blob.row(ti5);
                const float* x6 = bottom_blob.row(ti6);
                const float* x7 = bottom_blob.row(ti7);

                __m512 _r0 = _mm512_loadu_ps(b), _u0 = _mm512_loadu_ps(b + 16), _n0 = _mm512_loadu_ps(b + 32);
                __m512 _r1 = _r0, _u1 = _u0, _n1 = _n0;
                __m512 _r2 = _r0, _u2 = _u0, _n2 = _n0;
                __m512 _r3 = _r0, _u3 = _u0, _n3 = _n0;
                __m512 _r4 = _r0, _u4 = _u0, _n4 = _n0;
                __m512 _r5 = _r0, _u5 = _u0, _n5 = _n0;
                __m512 _r6 = _r0, _u6 = _u0, _n6 = _n0;
                __m512 _r7 = _r0, _u7 = _u0, _n7 = _n0;

                const float* wxc = wxc_row;
                for (int i = 0; i < size; i++)
                {
                    __m512 _w = _mm512_loadu_ps(wxc);
                    _r0 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x0[i]), _r0);
                    _r1 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x1[i]), _r1);
                    _r2 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x2[i]), _r2);
                    _r3 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x3[i]), _r3);
                    _r4 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x4[i]), _r4);
                    _r5 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x5[i]), _r5);
                    _r6 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x6[i]), _r6);
                    _r7 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x7[i]), _r7);

                    _w = _mm512_loadu_ps(wxc + 16);
                    _u0 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x0[i]), _u0);
                    _u1 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x1[i]), _u1);
                    _u2 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x2[i]), _u2);
                    _u3 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x3[i]), _u3);
                    _u4 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x4[i]), _u4);
                    _u5 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x5[i]), _u5);
                    _u6 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x6[i]), _u6);
                    _u7 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x7[i]), _u7);

                    _w = _mm512_loadu_ps(wxc + 32);
                    _n0 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x0[i]), _n0);
                    _n1 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x1[i]), _n1);
                    _n2 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x2[i]), _n2);
                    _n3 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x3[i]), _n3);
                    _n4 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x4[i]), _n4);
                    _n5 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x5[i]), _n5);
                    _n6 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x6[i]), _n6);
                    _n7 = _mm512_fmadd_ps(_w, _mm512_set1_ps(x7[i]), _n7);

                    wxc += 48;
                }

                float* g0 = x_gates.row(tt + 0) + g_off;
                _mm512_storeu_ps(g0, _r0);
                _mm512_storeu_ps(g0 + 16, _u0);
                _mm512_storeu_ps(g0 + 32, _n0);

                float* g1 = x_gates.row(tt + 1) + g_off;
                _mm512_storeu_ps(g1, _r1);
                _mm512_storeu_ps(g1 + 16, _u1);
                _mm512_storeu_ps(g1 + 32, _n1);

                float* g2 = x_gates.row(tt + 2) + g_off;
                _mm512_storeu_ps(g2, _r2);
                _mm512_storeu_ps(g2 + 16, _u2);
                _mm512_storeu_ps(g2 + 32, _n2);

                float* g3 = x_gates.row(tt + 3) + g_off;
                _mm512_storeu_ps(g3, _r3);
                _mm512_storeu_ps(g3 + 16, _u3);
                _mm512_storeu_ps(g3 + 32, _n3);

                float* g4 = x_gates.row(tt + 4) + g_off;
                _mm512_storeu_ps(g4, _r4);
                _mm512_storeu_ps(g4 + 16, _u4);
                _mm512_storeu_ps(g4 + 32, _n4);

                float* g5 = x_gates.row(tt + 5) + g_off;
                _mm512_storeu_ps(g5, _r5);
                _mm512_storeu_ps(g5 + 16, _u5);
                _mm512_storeu_ps(g5 + 32, _n5);

                float* g6 = x_gates.row(tt + 6) + g_off;
                _mm512_storeu_ps(g6, _r6);
                _mm512_storeu_ps(g6 + 16, _u6);
                _mm512_storeu_ps(g6 + 32, _n6);

                float* g7 = x_gates.row(tt + 7) + g_off;
                _mm512_storeu_ps(g7, _r7);
                _mm512_storeu_ps(g7 + 16, _u7);
                _mm512_storeu_ps(g7 + 32, _n7);
            }
            for (; tt + 3 < t_len; tt += 4)
            {
                const int ti0 = reverse ? (T - 1 - (t_start + tt + 0)) : (t_start + tt + 0);
                const int ti1 = reverse ? (T - 1 - (t_start + tt + 1)) : (t_start + tt + 1);
                const int ti2 = reverse ? (T - 1 - (t_start + tt + 2)) : (t_start + tt + 2);
                const int ti3 = reverse ? (T - 1 - (t_start + tt + 3)) : (t_start + tt + 3);

                const float* x0 = bottom_blob.row(ti0);
                const float* x1 = bottom_blob.row(ti1);
                const float* x2 = bottom_blob.row(ti2);
                const float* x3 = bottom_blob.row(ti3);

                __m512 _r0 = _mm512_loadu_ps(b), _u0 = _mm512_loadu_ps(b + 16), _n0 = _mm512_loadu_ps(b + 32);
                __m512 _r1 = _r0, _u1 = _u0, _n1 = _n0;
                __m512 _r2 = _r0, _u2 = _u0, _n2 = _n0;
                __m512 _r3 = _r0, _u3 = _u0, _n3 = _n0;

                const float* wxc = wxc_row;
                for (int i = 0; i < size; i++)
                {
                    __m512 _wr = _mm512_loadu_ps(wxc);
                    __m512 _wu = _mm512_loadu_ps(wxc + 16);
                    __m512 _wn = _mm512_loadu_ps(wxc + 32);

                    __m512 _vx0 = _mm512_set1_ps(x0[i]);
                    _r0 = _mm512_fmadd_ps(_wr, _vx0, _r0);
                    _u0 = _mm512_fmadd_ps(_wu, _vx0, _u0);
                    _n0 = _mm512_fmadd_ps(_wn, _vx0, _n0);

                    __m512 _vx1 = _mm512_set1_ps(x1[i]);
                    _r1 = _mm512_fmadd_ps(_wr, _vx1, _r1);
                    _u1 = _mm512_fmadd_ps(_wu, _vx1, _u1);
                    _n1 = _mm512_fmadd_ps(_wn, _vx1, _n1);

                    __m512 _vx2 = _mm512_set1_ps(x2[i]);
                    _r2 = _mm512_fmadd_ps(_wr, _vx2, _r2);
                    _u2 = _mm512_fmadd_ps(_wu, _vx2, _u2);
                    _n2 = _mm512_fmadd_ps(_wn, _vx2, _n2);

                    __m512 _vx3 = _mm512_set1_ps(x3[i]);
                    _r3 = _mm512_fmadd_ps(_wr, _vx3, _r3);
                    _u3 = _mm512_fmadd_ps(_wu, _vx3, _u3);
                    _n3 = _mm512_fmadd_ps(_wn, _vx3, _n3);

                    wxc += 48;
                }

                float* g0 = x_gates.row(tt + 0) + g_off;
                _mm512_storeu_ps(g0, _r0);
                _mm512_storeu_ps(g0 + 16, _u0);
                _mm512_storeu_ps(g0 + 32, _n0);

                float* g1 = x_gates.row(tt + 1) + g_off;
                _mm512_storeu_ps(g1, _r1);
                _mm512_storeu_ps(g1 + 16, _u1);
                _mm512_storeu_ps(g1 + 32, _n1);

                float* g2 = x_gates.row(tt + 2) + g_off;
                _mm512_storeu_ps(g2, _r2);
                _mm512_storeu_ps(g2 + 16, _u2);
                _mm512_storeu_ps(g2 + 32, _n2);

                float* g3 = x_gates.row(tt + 3) + g_off;
                _mm512_storeu_ps(g3, _r3);
                _mm512_storeu_ps(g3 + 16, _u3);
                _mm512_storeu_ps(g3 + 32, _n3);
            }
            for (; tt < t_len; tt++)
            {
                const int ti = reverse ? (T - 1 - (t_start + tt)) : (t_start + tt);
                const float* x0 = bottom_blob.row(ti);

                __m512 _r0 = _mm512_loadu_ps(b), _u0 = _mm512_loadu_ps(b + 16), _n0 = _mm512_loadu_ps(b + 32);
                __m512 _r1 = _mm512_setzero_ps(), _u1 = _mm512_setzero_ps(), _n1 = _mm512_setzero_ps();
                __m512 _r2 = _mm512_setzero_ps(), _u2 = _mm512_setzero_ps(), _n2 = _mm512_setzero_ps();
                __m512 _r3 = _mm512_setzero_ps(), _u3 = _mm512_setzero_ps(), _n3 = _mm512_setzero_ps();

                const float* wxc = wxc_row;
                int i = 0;
                for (; i + 3 < size; i += 4)
                {
                    __m512 _vx0 = _mm512_set1_ps(x0[i]);
                    __m512 _vx1 = _mm512_set1_ps(x0[i + 1]);
                    __m512 _vx2 = _mm512_set1_ps(x0[i + 2]);
                    __m512 _vx3 = _mm512_set1_ps(x0[i + 3]);

                    _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc), _vx0, _r0);
                    _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 16), _vx0, _u0);
                    _n0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 32), _vx0, _n0);

                    _r1 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 48), _vx1, _r1);
                    _u1 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 64), _vx1, _u1);
                    _n1 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 80), _vx1, _n1);

                    _r2 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 96), _vx2, _r2);
                    _u2 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 112), _vx2, _u2);
                    _n2 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 128), _vx2, _n2);

                    _r3 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 144), _vx3, _r3);
                    _u3 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 160), _vx3, _u3);
                    _n3 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 176), _vx3, _n3);

                    wxc += 192;
                }
                for (; i < size; i++)
                {
                    __m512 _vx0 = _mm512_set1_ps(x0[i]);
                    _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc), _vx0, _r0);
                    _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 16), _vx0, _u0);
                    _n0 = _mm512_fmadd_ps(_mm512_loadu_ps(wxc + 32), _vx0, _n0);
                    wxc += 48;
                }

                float* g0 = x_gates.row(tt) + g_off;
                _mm512_storeu_ps(g0, _mm512_add_ps(_mm512_add_ps(_r0, _r1), _mm512_add_ps(_r2, _r3)));
                _mm512_storeu_ps(g0 + 16, _mm512_add_ps(_mm512_add_ps(_u0, _u1), _mm512_add_ps(_u2, _u3)));
                _mm512_storeu_ps(g0 + 32, _mm512_add_ps(_mm512_add_ps(_n0, _n1), _mm512_add_ps(_n2, _n3)));
            }
#elif __AVX__
            int tt = 0;
            for (; tt + 3 < t_len; tt += 4)
            {
                const int ti0 = reverse ? (T - 1 - (t_start + tt + 0)) : (t_start + tt + 0);
                const int ti1 = reverse ? (T - 1 - (t_start + tt + 1)) : (t_start + tt + 1);
                const int ti2 = reverse ? (T - 1 - (t_start + tt + 2)) : (t_start + tt + 2);
                const int ti3 = reverse ? (T - 1 - (t_start + tt + 3)) : (t_start + tt + 3);

                const float* x0 = bottom_blob.row(ti0);
                const float* x1 = bottom_blob.row(ti1);
                const float* x2 = bottom_blob.row(ti2);
                const float* x3 = bottom_blob.row(ti3);

                __m256 _r0 = _mm256_loadu_ps(b), _u0 = _mm256_loadu_ps(b + 8), _n0 = _mm256_loadu_ps(b + 16);
                __m256 _r1 = _r0, _u1 = _u0, _n1 = _n0;
                __m256 _r2 = _r0, _u2 = _u0, _n2 = _n0;
                __m256 _r3 = _r0, _u3 = _u0, _n3 = _n0;

                const float* wxc = wxc_row;
                for (int i = 0; i < size; i++)
                {
                    __m256 _w = _mm256_loadu_ps(wxc);
                    _r0 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x0[i]), _r0);
                    _r1 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x1[i]), _r1);
                    _r2 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x2[i]), _r2);
                    _r3 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x3[i]), _r3);

                    _w = _mm256_loadu_ps(wxc + 8);
                    _u0 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x0[i]), _u0);
                    _u1 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x1[i]), _u1);
                    _u2 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x2[i]), _u2);
                    _u3 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x3[i]), _u3);

                    _w = _mm256_loadu_ps(wxc + 16);
                    _n0 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x0[i]), _n0);
                    _n1 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x1[i]), _n1);
                    _n2 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x2[i]), _n2);
                    _n3 = _mm256_comp_fmadd_ps(_w, _mm256_set1_ps(x3[i]), _n3);

                    wxc += 24;
                }

                float* g0 = x_gates.row(tt + 0) + g_off;
                _mm256_storeu_ps(g0, _r0);
                _mm256_storeu_ps(g0 + 8, _u0);
                _mm256_storeu_ps(g0 + 16, _n0);

                float* g1 = x_gates.row(tt + 1) + g_off;
                _mm256_storeu_ps(g1, _r1);
                _mm256_storeu_ps(g1 + 8, _u1);
                _mm256_storeu_ps(g1 + 16, _n1);

                float* g2 = x_gates.row(tt + 2) + g_off;
                _mm256_storeu_ps(g2, _r2);
                _mm256_storeu_ps(g2 + 8, _u2);
                _mm256_storeu_ps(g2 + 16, _n2);

                float* g3 = x_gates.row(tt + 3) + g_off;
                _mm256_storeu_ps(g3, _r3);
                _mm256_storeu_ps(g3 + 8, _u3);
                _mm256_storeu_ps(g3 + 16, _n3);
            }
            for (; tt < t_len; tt++)
            {
                const int ti = reverse ? (T - 1 - (t_start + tt)) : (t_start + tt);
                const float* x0 = bottom_blob.row(ti);

                __m256 _r0 = _mm256_loadu_ps(b), _u0 = _mm256_loadu_ps(b + 8), _n0 = _mm256_loadu_ps(b + 16);
                __m256 _r1 = _mm256_setzero_ps(), _u1 = _mm256_setzero_ps(), _n1 = _mm256_setzero_ps();

                const float* wxc = wxc_row;
                int i = 0;
                for (; i + 1 < size; i += 2)
                {
                    __m256 _vx0 = _mm256_set1_ps(x0[i]);
                    __m256 _vx1 = _mm256_set1_ps(x0[i + 1]);

                    _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc), _vx0, _r0);
                    _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 8), _vx0, _u0);
                    _n0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 16), _vx0, _n0);

                    _r1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 24), _vx1, _r1);
                    _u1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 32), _vx1, _u1);
                    _n1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 40), _vx1, _n1);

                    wxc += 48;
                }
                for (; i < size; i++)
                {
                    __m256 _vx0 = _mm256_set1_ps(x0[i]);
                    _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc), _vx0, _r0);
                    _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 8), _vx0, _u0);
                    _n0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(wxc + 16), _vx0, _n0);
                    wxc += 24;
                }

                float* g0 = x_gates.row(tt) + g_off;
                _mm256_storeu_ps(g0, _mm256_add_ps(_r0, _r1));
                _mm256_storeu_ps(g0 + 8, _mm256_add_ps(_u0, _u1));
                _mm256_storeu_ps(g0 + 16, _mm256_add_ps(_n0, _n1));
            }
#elif __SSE2__
            int tt = 0;
            for (; tt + 1 < t_len; tt += 2)
            {
                const int ti0 = reverse ? (T - 1 - (t_start + tt + 0)) : (t_start + tt + 0);
                const int ti1 = reverse ? (T - 1 - (t_start + tt + 1)) : (t_start + tt + 1);

                const float* x0 = bottom_blob.row(ti0);
                const float* x1 = bottom_blob.row(ti1);

                __m128 _r0 = _mm_loadu_ps(b), _u0 = _mm_loadu_ps(b + 4), _n0 = _mm_loadu_ps(b + 8);
                __m128 _r1 = _r0, _u1 = _u0, _n1 = _n0;

                const float* wxc = wxc_row;
                for (int i = 0; i < size; i++)
                {
                    __m128 _w = _mm_loadu_ps(wxc);
                    _r0 = _mm_comp_fmadd_ps(_w, _mm_set1_ps(x0[i]), _r0);
                    _r1 = _mm_comp_fmadd_ps(_w, _mm_set1_ps(x1[i]), _r1);

                    _w = _mm_loadu_ps(wxc + 4);
                    _u0 = _mm_comp_fmadd_ps(_w, _mm_set1_ps(x0[i]), _u0);
                    _u1 = _mm_comp_fmadd_ps(_w, _mm_set1_ps(x1[i]), _u1);

                    _w = _mm_loadu_ps(wxc + 8);
                    _n0 = _mm_comp_fmadd_ps(_w, _mm_set1_ps(x0[i]), _n0);
                    _n1 = _mm_comp_fmadd_ps(_w, _mm_set1_ps(x1[i]), _n1);

                    wxc += 12;
                }

                float* g0 = x_gates.row(tt + 0) + g_off;
                _mm_storeu_ps(g0, _r0);
                _mm_storeu_ps(g0 + 4, _u0);
                _mm_storeu_ps(g0 + 8, _n0);

                float* g1 = x_gates.row(tt + 1) + g_off;
                _mm_storeu_ps(g1, _r1);
                _mm_storeu_ps(g1 + 4, _u1);
                _mm_storeu_ps(g1 + 8, _n1);
            }
            for (; tt < t_len; tt++)
            {
                const int ti = reverse ? (T - 1 - (t_start + tt)) : (t_start + tt);
                const float* x0 = bottom_blob.row(ti);

                __m128 _r0 = _mm_loadu_ps(b), _u0 = _mm_loadu_ps(b + 4), _n0 = _mm_loadu_ps(b + 8);
                const float* wxc = wxc_row;
                for (int i = 0; i < size; i++)
                {
                    __m128 _vx0 = _mm_set1_ps(x0[i]);
                    _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc), _vx0, _r0);
                    _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 4), _vx0, _u0);
                    _n0 = _mm_comp_fmadd_ps(_mm_loadu_ps(wxc + 8), _vx0, _n0);
                    wxc += 12;
                }

                float* g0 = x_gates.row(tt) + g_off;
                _mm_storeu_ps(g0, _r0);
                _mm_storeu_ps(g0 + 4, _u0);
                _mm_storeu_ps(g0 + 8, _n0);
            }
#else
            const float br = b[0];
            const float bu = b[1];
            const float bwn = b[2];
            for (int tt = 0; tt < t_len; tt++)
            {
                const int ti = reverse ? (T - 1 - (t_start + tt)) : (t_start + tt);
                const float* x0 = bottom_blob.row(ti);
                const float* wxc = wxc_row;

                float R = br;
                float U = bu;
                float N = bwn;
                for (int i = 0; i < size; i++)
                {
                    float xi = x0[i];
                    R += wxc[0] * xi;
                    U += wxc[1] * xi;
                    N += wxc[2] * xi;
                    wxc += 3;
                }

                float* g0 = x_gates.row(tt) + g_off;
                g0[0] = R;
                g0[1] = U;
                g0[2] = N;
            }
#endif
        }

        // Phase 2: Sequential recurrent loop over tile timesteps
        for (int tt = 0; tt < t_len; tt++)
        {
            const int ti = reverse ? (T - 1 - (t_start + tt)) : (t_start + tt);
            const float* g_row = x_gates.row(tt);

            #pragma omp parallel for num_threads(opt.num_threads)
            for (int blk = 0; blk < num_blocks; blk++)
            {
                const float* g = g_row + blk * gate_stride;
                const float* b = bias_c.row(blk);
                const float* whc = weight_hc.row(blk);
                const int q = blk * B;

#if __AVX512F__
                __m512 _r0 = _mm512_loadu_ps(g);
                __m512 _u0 = _mm512_loadu_ps(g + 16);
                __m512 _nh0 = _mm512_loadu_ps(b + 48);

                __m512 _r1 = _mm512_setzero_ps();
                __m512 _u1 = _mm512_setzero_ps();
                __m512 _nh1 = _mm512_setzero_ps();
                __m512 _r2 = _mm512_setzero_ps();
                __m512 _u2 = _mm512_setzero_ps();
                __m512 _nh2 = _mm512_setzero_ps();
                __m512 _r3 = _mm512_setzero_ps();
                __m512 _u3 = _mm512_setzero_ps();
                __m512 _nh3 = _mm512_setzero_ps();

                int j = 0;
                for (; j + 3 < num_output; j += 4)
                {
                    __m512 _h0 = _mm512_set1_ps(h_cur[j]);
                    __m512 _h1 = _mm512_set1_ps(h_cur[j + 1]);
                    __m512 _h2 = _mm512_set1_ps(h_cur[j + 2]);
                    __m512 _h3 = _mm512_set1_ps(h_cur[j + 3]);

                    _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc), _h0, _r0);
                    _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 16), _h0, _u0);
                    _nh0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 32), _h0, _nh0);

                    _r1 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 48), _h1, _r1);
                    _u1 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 64), _h1, _u1);
                    _nh1 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 80), _h1, _nh1);

                    _r2 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 96), _h2, _r2);
                    _u2 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 112), _h2, _u2);
                    _nh2 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 128), _h2, _nh2);

                    _r3 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 144), _h3, _r3);
                    _u3 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 160), _h3, _u3);
                    _nh3 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 176), _h3, _nh3);

                    whc += 192;
                }
                for (; j < num_output; j++)
                {
                    __m512 _h0 = _mm512_set1_ps(h_cur[j]);
                    _r0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc), _h0, _r0);
                    _u0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 16), _h0, _u0);
                    _nh0 = _mm512_fmadd_ps(_mm512_loadu_ps(whc + 32), _h0, _nh0);
                    whc += 48;
                }

                __m512 _nx = _mm512_loadu_ps(g + 32);
                __m512 _r = sigmoid_avx512(_mm512_add_ps(_mm512_add_ps(_r0, _r1), _mm512_add_ps(_r2, _r3)));
                __m512 _u = sigmoid_avx512(_mm512_add_ps(_mm512_add_ps(_u0, _u1), _mm512_add_ps(_u2, _u3)));
                __m512 _nh = _mm512_add_ps(_mm512_add_ps(_nh0, _nh1), _mm512_add_ps(_nh2, _nh3));
                __m512 _n = tanh512_ps(_mm512_fmadd_ps(_r, _nh, _nx));
                __m512 _h_prev = _mm512_loadu_ps(h_cur + q);
                __m512 _h_new = _mm512_fmadd_ps(_u, _mm512_sub_ps(_h_prev, _n), _n);
                _mm512_storeu_ps(h_next + q, _h_new);
#elif __AVX__
                __m256 _r0 = _mm256_loadu_ps(g);
                __m256 _u0 = _mm256_loadu_ps(g + 8);
                __m256 _nh0 = _mm256_loadu_ps(b + 24);

                __m256 _r1 = _mm256_setzero_ps();
                __m256 _u1 = _mm256_setzero_ps();
                __m256 _nh1 = _mm256_setzero_ps();
                __m256 _r2 = _mm256_setzero_ps();
                __m256 _u2 = _mm256_setzero_ps();
                __m256 _nh2 = _mm256_setzero_ps();
                __m256 _r3 = _mm256_setzero_ps();
                __m256 _u3 = _mm256_setzero_ps();
                __m256 _nh3 = _mm256_setzero_ps();

                int j = 0;
                for (; j + 3 < num_output; j += 4)
                {
                    __m256 _h0 = _mm256_set1_ps(h_cur[j]);
                    _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc), _h0, _r0);
                    _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 8), _h0, _u0);
                    _nh0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 16), _h0, _nh0);

                    __m256 _h1 = _mm256_set1_ps(h_cur[j + 1]);
                    _r1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 24), _h1, _r1);
                    _u1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 32), _h1, _u1);
                    _nh1 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 40), _h1, _nh1);

                    __m256 _h2 = _mm256_set1_ps(h_cur[j + 2]);
                    _r2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 48), _h2, _r2);
                    _u2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 56), _h2, _u2);
                    _nh2 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 64), _h2, _nh2);

                    __m256 _h3 = _mm256_set1_ps(h_cur[j + 3]);
                    _r3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 72), _h3, _r3);
                    _u3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 80), _h3, _u3);
                    _nh3 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 88), _h3, _nh3);

                    whc += 96;
                }
                for (; j < num_output; j++)
                {
                    __m256 _h0 = _mm256_set1_ps(h_cur[j]);
                    _r0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc), _h0, _r0);
                    _u0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 8), _h0, _u0);
                    _nh0 = _mm256_comp_fmadd_ps(_mm256_loadu_ps(whc + 16), _h0, _nh0);
                    whc += 24;
                }

                __m256 _nx = _mm256_loadu_ps(g + 16);
                __m256 _r = sigmoid_avx(_mm256_add_ps(_mm256_add_ps(_r0, _r1), _mm256_add_ps(_r2, _r3)));
                __m256 _u = sigmoid_avx(_mm256_add_ps(_mm256_add_ps(_u0, _u1), _mm256_add_ps(_u2, _u3)));
                __m256 _nh = _mm256_add_ps(_mm256_add_ps(_nh0, _nh1), _mm256_add_ps(_nh2, _nh3));
                __m256 _n = tanh256_ps(_mm256_comp_fmadd_ps(_r, _nh, _nx));
                __m256 _h_prev = _mm256_loadu_ps(h_cur + q);
                __m256 _h_new = _mm256_comp_fmadd_ps(_u, _mm256_sub_ps(_h_prev, _n), _n);
                _mm256_storeu_ps(h_next + q, _h_new);
#elif __SSE2__
                __m128 _r0 = _mm_loadu_ps(g);
                __m128 _u0 = _mm_loadu_ps(g + 4);
                __m128 _nh0 = _mm_loadu_ps(b + 12);

                __m128 _r1 = _mm_setzero_ps();
                __m128 _u1 = _mm_setzero_ps();
                __m128 _nh1 = _mm_setzero_ps();

                int j = 0;
                for (; j + 1 < num_output; j += 2)
                {
                    __m128 _h0 = _mm_set1_ps(h_cur[j]);
                    __m128 _h1 = _mm_set1_ps(h_cur[j + 1]);

                    _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc), _h0, _r0);
                    _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 4), _h0, _u0);
                    _nh0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 8), _h0, _nh0);

                    _r1 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 12), _h1, _r1);
                    _u1 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 16), _h1, _u1);
                    _nh1 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 20), _h1, _nh1);

                    whc += 24;
                }
                for (; j < num_output; j++)
                {
                    __m128 _h0 = _mm_set1_ps(h_cur[j]);
                    _r0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc), _h0, _r0);
                    _u0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 4), _h0, _u0);
                    _nh0 = _mm_comp_fmadd_ps(_mm_loadu_ps(whc + 8), _h0, _nh0);
                    whc += 12;
                }

                __m128 _nx = _mm_loadu_ps(g + 8);
                __m128 _r = sigmoid_sse(_mm_add_ps(_r0, _r1));
                __m128 _u = sigmoid_sse(_mm_add_ps(_u0, _u1));
                __m128 _nh = _mm_add_ps(_nh0, _nh1);
                __m128 _n = tanh_ps(_mm_comp_fmadd_ps(_r, _nh, _nx));
                __m128 _h_prev = _mm_loadu_ps(h_cur + q);
                __m128 _h_new = _mm_comp_fmadd_ps(_u, _mm_sub_ps(_h_prev, _n), _n);
                _mm_storeu_ps(h_next + q, _h_new);
#else
                float R = g[0];
                float U = g[1];
                float Nx = g[2];
                float Nh = b[3];

                for (int j = 0; j < num_output; j++)
                {
                    float hj = h_cur[j];
                    R += whc[0] * hj;
                    U += whc[1] * hj;
                    Nh += whc[2] * hj;
                    whc += 3;
                }

                R = 1.f / (1.f + expf(-R));
                U = 1.f / (1.f + expf(-U));
                float N = tanhf(Nx + R * Nh);
                h_next[q] = N + U * (h_cur[q] - N);
#endif
            }

            memcpy(top_blob.row(ti), h_next, (size_t)num_output * sizeof(float));
            float* tmp = h_cur;
            h_cur = h_next;
            h_next = tmp;
        }
    }

    memcpy((float*)hidden_state, h_cur, (size_t)num_output * sizeof(float));
    return 0;
}
