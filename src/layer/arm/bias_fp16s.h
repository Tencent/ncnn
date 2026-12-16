// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static int bias_fp16s(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const float bias = bias_data[q];
        for (int i = 0; i < size; i += 4)
        {
            mve_pred16_t _mask = vctp32q(size - i);
            float32x4_t _p = load_fp16(ptr + i);
            _p = vaddq_n_f32(_p, bias);
            store_fp16(ptr + i, _p, _mask);
        }
    }

    return 0;
}

static int bias_fp16sa(Mat& bottom_top_blob, const Mat& bias_data, const Option& opt)
{
    int channels = bottom_top_blob.c;
    int size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; q++)
    {
        __fp16* ptr = bottom_top_blob.channel(q);
        const __fp16 bias = bias_data[q];
        for (int i = 0; i < size; i += 8)
        {
            mve_pred16_t _mask = vctp16q(size - i);
            float16x8_t _p = vld1q_f16(ptr + i);
            _p = vaddq_n_f16(_p, bias);
            vst1q_p_f16(ptr + i, _p, _mask);
        }
    }

    return 0;
}
