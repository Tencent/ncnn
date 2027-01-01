// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static int convolution1d_im2col_gemm_bf16s(const Mat& bottom_blob, Mat& top_blob, const Mat& AT, const Mat& bias, int kernel_w, int dilation_w, int stride_w, int activation_type, const Mat& activation_params, int nT, const Option& opt)
{
    // rows are contiguous with no padding between channels
    Mat bottom_blob_3d(bottom_blob.w, 1, bottom_blob.h, bottom_blob.data, bottom_blob.elemsize, bottom_blob.elempack);
    bottom_blob_3d.cstep = bottom_blob.w;
    Mat top_blob_3d(top_blob.w, 1, top_blob.h, top_blob.data, top_blob.elemsize, top_blob.elempack);
    top_blob_3d.cstep = top_blob.w;

    int ret = convolution_im2col_gemm_bf16s(bottom_blob_3d, top_blob_3d, AT, bias, kernel_w, 1, dilation_w, 1, stride_w, 1, nT, opt);
    if (ret != 0)
        return ret;

    if (activation_type)
    {
        const int size = top_blob.w * top_blob.elempack;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int p = 0; p < top_blob.h; p++)
        {
            unsigned short* ptr = top_blob.row<unsigned short>(p);

            int i = 0;
#if __ARM_NEON
            for (; i + 3 < size; i += 4)
            {
                float32x4_t _v = bfloat2float(vld1_u16(ptr));
                _v = activation_ps(_v, activation_type, activation_params);
                vst1_u16(ptr, float2bfloat(_v));
                ptr += 4;
            }
#endif // __ARM_NEON
            for (; i < size; i++)
            {
                float v = bfloat16_to_float32(*ptr);
                *ptr++ = float32_to_bfloat16(activation_ss(v, activation_type, activation_params));
            }
        }
    }

    return 0;
}
