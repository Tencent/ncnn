// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "gru_x86.h"

#include <math.h>
#include <string.h>

#include "x86_activation.h"
#include "x86_usability.h"

#include "cpu.h"

namespace ncnn {

#include "gru_fp32.h"

GRU_x86::GRU_x86()
{
    one_blob_only = false;
    support_inplace = false;
}

int GRU_x86::create_pipeline(const Option& opt)
{
    // Pack weights and biases into contiguous SIMD output blocks of width B:
    // B=16 for AVX-512, B=8 for AVX/FMA/AVX2, B=4 for SSE2, B=1 for scalar.
    // Within each block, input/hidden step k stores [R(B), U(B), N(B)].
    const int num_directions = direction == 2 ? 2 : 1;
    const int size = weight_data_size / num_directions / num_output / 3;

#if __AVX512F__
    const int B = 16;
#elif __AVX__
    const int B = 8;
#elif __SSE2__
    const int B = 4;
#else
    const int B = 1;
#endif

    // Keep the original weights when padding would at least triple their size
    // and the packed input weights would span at least 96 KiB per real output.
    const int input_threshold = 96 * 1024 / (3 * B * sizeof(float));
    if (int8_scale_term || (num_output <= B / 3 && size >= input_threshold * num_output))
    {
        weight_xc_data_packed.release();
        bias_c_data_packed.release();
        weight_hc_data_packed.release();
        return 0;
    }

    const int num_blocks = (num_output + B - 1) / B;

    weight_xc_data_packed.create(size * 3 * B, num_blocks, num_directions);
    if (weight_xc_data_packed.empty())
        return -100;
    bias_c_data_packed.create(4 * B, num_blocks, num_directions);
    if (bias_c_data_packed.empty())
        return -100;
    weight_hc_data_packed.create(num_output * 3 * B, num_blocks, num_directions);
    if (weight_hc_data_packed.empty())
        return -100;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int dr = 0; dr < num_directions; dr++)
    {
        const Mat weight_xc = weight_xc_data.channel(dr);
        const Mat bias_c = bias_c_data.channel(dr);
        const Mat weight_hc = weight_hc_data.channel(dr);

        Mat weight_xc_packed_dr = weight_xc_data_packed.channel(dr);
        Mat bias_c_packed_dr = bias_c_data_packed.channel(dr);
        Mat weight_hc_packed_dr = weight_hc_data_packed.channel(dr);

        const float* bias_c_R = bias_c.row(0);
        const float* bias_c_U = bias_c.row(1);
        const float* bias_c_WN = bias_c.row(2);
        const float* bias_c_BN = bias_c.row(3);

        for (int blk = 0; blk < num_blocks; blk++)
        {
            const int q = blk * B;
            const int lanes = num_output - q < B ? num_output - q : B;

            float* b_dst = bias_c_packed_dr.row(blk);
            for (int l = 0; l < lanes; l++)
            {
                b_dst[l] = bias_c_R[q + l];
                b_dst[B + l] = bias_c_U[q + l];
                b_dst[2 * B + l] = bias_c_WN[q + l];
                b_dst[3 * B + l] = bias_c_BN[q + l];
            }
            for (int l = lanes; l < B; l++)
            {
                b_dst[l] = 0.f;
                b_dst[B + l] = 0.f;
                b_dst[2 * B + l] = 0.f;
                b_dst[3 * B + l] = 0.f;
            }

            const float* wxc_R[16];
            const float* wxc_U[16];
            const float* wxc_N[16];
            const float* whc_R[16];
            const float* whc_U[16];
            const float* whc_N[16];
            for (int l = 0; l < lanes; l++)
            {
                wxc_R[l] = weight_xc.row(num_output * 0 + q + l);
                wxc_U[l] = weight_xc.row(num_output * 1 + q + l);
                wxc_N[l] = weight_xc.row(num_output * 2 + q + l);

                whc_R[l] = weight_hc.row(num_output * 0 + q + l);
                whc_U[l] = weight_hc.row(num_output * 1 + q + l);
                whc_N[l] = weight_hc.row(num_output * 2 + q + l);
            }

            float* wxc_dst = weight_xc_packed_dr.row(blk);
            for (int i = 0; i < size; i++)
            {
                for (int l = 0; l < lanes; l++)
                {
                    wxc_dst[l] = wxc_R[l][i];
                    wxc_dst[B + l] = wxc_U[l][i];
                    wxc_dst[2 * B + l] = wxc_N[l][i];
                }
                for (int l = lanes; l < B; l++)
                {
                    wxc_dst[l] = 0.f;
                    wxc_dst[B + l] = 0.f;
                    wxc_dst[2 * B + l] = 0.f;
                }
                wxc_dst += 3 * B;
            }

            float* whc_dst = weight_hc_packed_dr.row(blk);
            for (int j = 0; j < num_output; j++)
            {
                for (int l = 0; l < lanes; l++)
                {
                    whc_dst[l] = whc_R[l][j];
                    whc_dst[B + l] = whc_U[l][j];
                    whc_dst[2 * B + l] = whc_N[l][j];
                }
                for (int l = lanes; l < B; l++)
                {
                    whc_dst[l] = 0.f;
                    whc_dst[B + l] = 0.f;
                    whc_dst[2 * B + l] = 0.f;
                }
                whc_dst += 3 * B;
            }
        }
    }

    if (opt.lightmode)
    {
        weight_xc_data.release();
        bias_c_data.release();
        weight_hc_data.release();
    }

    return 0;
}

int GRU_x86::forward(const Mat& bottom_blob, Mat& top_blob, const Option& opt) const
{
    if (weight_xc_data_packed.empty())
    {
        return GRU::forward(bottom_blob, top_blob, opt);
    }

    int T = bottom_blob.h;
    int num_directions = direction == 2 ? 2 : 1;

    // initial hidden state
    Mat hidden(num_output, 4u, opt.workspace_allocator);
    if (hidden.empty())
        return -100;
    hidden.fill(0.f);

    top_blob.create(num_output * num_directions, T, 4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // Uni directional
    if (direction == 0 || direction == 1)
    {
        int ret = gru_fp32(bottom_blob, top_blob, direction, weight_xc_data_packed.channel(0), bias_c_data_packed.channel(0), weight_hc_data_packed.channel(0), hidden, opt);
        if (ret != 0)
            return ret;
    }

    if (direction == 2)
    {
        Mat top_blob_forward(num_output, T, 4u, opt.workspace_allocator);
        if (top_blob_forward.empty())
            return -100;

        Mat top_blob_reverse(num_output, T, 4u, opt.workspace_allocator);
        if (top_blob_reverse.empty())
            return -100;

        int ret = gru_fp32(bottom_blob, top_blob_forward, 0, weight_xc_data_packed.channel(0), bias_c_data_packed.channel(0), weight_hc_data_packed.channel(0), hidden, opt);
        if (ret != 0)
            return ret;

        hidden.fill(0.f);

        ret = gru_fp32(bottom_blob, top_blob_reverse, 1, weight_xc_data_packed.channel(1), bias_c_data_packed.channel(1), weight_hc_data_packed.channel(1), hidden, opt);
        if (ret != 0)
            return ret;

        // concat w
        for (int i = 0; i < T; i++)
        {
            const float* pf = top_blob_forward.row(i);
            const float* pr = top_blob_reverse.row(i);
            float* ptr = top_blob.row(i);

            memcpy(ptr, pf, (size_t)num_output * sizeof(float));
            memcpy(ptr + num_output, pr, (size_t)num_output * sizeof(float));
        }
    }

    return 0;
}

int GRU_x86::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    if (weight_xc_data_packed.empty())
    {
        return GRU::forward(bottom_blobs, top_blobs, opt);
    }

    const Mat& bottom_blob = bottom_blobs[0];
    int T = bottom_blob.h;
    int num_directions = direction == 2 ? 2 : 1;

    Mat hidden;
    Allocator* hidden_allocator = top_blobs.size() == 2 ? opt.blob_allocator : opt.workspace_allocator;
    if (bottom_blobs.size() == 2)
    {
        hidden = bottom_blobs[1].clone(hidden_allocator);
        if (hidden.empty())
            return -100;
    }
    else
    {
        hidden.create(num_output, num_directions, 4u, hidden_allocator);
        if (hidden.empty())
            return -100;
        hidden.fill(0.f);
    }

    Mat& top_blob = top_blobs[0];
    top_blob.create(num_output * num_directions, T, 4u, opt.blob_allocator);
    if (top_blob.empty())
        return -100;

    // Uni directional
    if (direction == 0 || direction == 1)
    {
        int ret = gru_fp32(bottom_blob, top_blob, direction, weight_xc_data_packed.channel(0), bias_c_data_packed.channel(0), weight_hc_data_packed.channel(0), hidden, opt);
        if (ret != 0)
            return ret;
    }

    if (direction == 2)
    {
        Mat top_blob_forward(num_output, T, 4u, opt.workspace_allocator);
        if (top_blob_forward.empty())
            return -100;

        Mat top_blob_reverse(num_output, T, 4u, opt.workspace_allocator);
        if (top_blob_reverse.empty())
            return -100;

        Mat hidden0 = hidden.row_range(0, 1);
        int ret = gru_fp32(bottom_blob, top_blob_forward, 0, weight_xc_data_packed.channel(0), bias_c_data_packed.channel(0), weight_hc_data_packed.channel(0), hidden0, opt);
        if (ret != 0)
            return ret;

        Mat hidden1 = hidden.row_range(1, 1);
        ret = gru_fp32(bottom_blob, top_blob_reverse, 1, weight_xc_data_packed.channel(1), bias_c_data_packed.channel(1), weight_hc_data_packed.channel(1), hidden1, opt);
        if (ret != 0)
            return ret;

        // concat w
        for (int i = 0; i < T; i++)
        {
            const float* pf = top_blob_forward.row(i);
            const float* pr = top_blob_reverse.row(i);
            float* ptr = top_blob.row(i);

            memcpy(ptr, pf, (size_t)num_output * sizeof(float));
            memcpy(ptr + num_output, pr, (size_t)num_output * sizeof(float));
        }
    }

    if (top_blobs.size() == 2)
    {
        top_blobs[1] = hidden;
    }

    return 0;
}

} // namespace ncnn
