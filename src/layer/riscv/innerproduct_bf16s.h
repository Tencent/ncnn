// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin && !__riscv_xtheadvector
void innerproduct_transform_kernel_bf16s_zvfbfmin(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, const Option& opt);
void innerproduct_bf16s_zvfbfmin(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int num_input, int activation_type, const Mat& activation_params, const Option& opt);
#endif
#if NCNN_RUNTIME_CPU && NCNN_ZVFBFWMA && __riscv_vector && !__riscv_zvfbfmin && !__riscv_xtheadvector
void innerproduct_bf16s_zvfbfwma(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int num_input, int activation_type, const Mat& activation_params, const Option& opt);
#endif

#if __riscv_vector
static inline vfloat32m2_t vfmacc_bf16s(vfloat32m2_t _sum, const unsigned short* ptr, vuint16m1_t _p, size_t vl)
{
#if __riscv_zvfbfwma
    return __riscv_vfwmaccbf16_vf_f32m2(_sum, *(const __bf16*)ptr, __riscv_vreinterpret_v_u16m1_bf16m1(_p), vl);
#else
    return __riscv_vfmacc_vf_f32m2(_sum, bfloat16_to_float32(*ptr), bfloat2float_rvv(_p, vl), vl);
#endif
}

static void innerproduct_packn_bf16s(const unsigned short* m, unsigned short* outptr, const unsigned short* kptr, const float* bias, int num_input, int packn, int activation_type, const Mat& activation_params)
{
    const size_t vl = __riscv_vsetvl_e16m1(packn);

    vfloat32m2_t _sum0 = bias ? __riscv_vle32_v_f32m2(bias, vl) : __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t _sum1 = __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t _sum2 = __riscv_vfmv_v_f_f32m2(0.f, vl);
    vfloat32m2_t _sum3 = __riscv_vfmv_v_f_f32m2(0.f, vl);

    int i = 0;
    for (; i + 3 < num_input; i += 4)
    {
        _sum0 = vfmacc_bf16s(_sum0, m, __riscv_vle16_v_u16m1(kptr, vl), vl);
        _sum1 = vfmacc_bf16s(_sum1, m + 1, __riscv_vle16_v_u16m1(kptr + packn, vl), vl);
        _sum2 = vfmacc_bf16s(_sum2, m + 2, __riscv_vle16_v_u16m1(kptr + packn * 2, vl), vl);
        _sum3 = vfmacc_bf16s(_sum3, m + 3, __riscv_vle16_v_u16m1(kptr + packn * 3, vl), vl);
        m += 4;
        kptr += packn * 4;
    }
    _sum0 = __riscv_vfadd_vv_f32m2(_sum0, _sum1, vl);
    _sum2 = __riscv_vfadd_vv_f32m2(_sum2, _sum3, vl);
    _sum0 = __riscv_vfadd_vv_f32m2(_sum0, _sum2, vl);

    for (; i < num_input; i++)
    {
        _sum0 = vfmacc_bf16s(_sum0, m, __riscv_vle16_v_u16m1(kptr, vl), vl);
        m += 1;
        kptr += packn;
    }

    _sum0 = activation_ps(_sum0, activation_type, activation_params, vl);
    __riscv_vse16_v_u16m1(outptr, float2bfloat_rvv(_sum0, vl), vl);
}

static void innerproduct_pack1_bf16s(const unsigned short* m, unsigned short* outptr, const unsigned short* kptr, const float* bias, int num_input, int num_output, int activation_type, const Mat& activation_params)
{
    const int vlmax = __riscv_vsetvlmax_e16m1();
    const size_t vl_reduce = std::min(vlmax, num_input);
    int num_input_vector = num_input;
#if __riscv_xtheadvector
    // xtheadvector does not support tail undisturbed policy
    if (num_input > vlmax)
        num_input_vector = num_input / vlmax * vlmax;
#endif

    if (num_output == 4)
    {
        const unsigned short* kptr0 = kptr;
        const unsigned short* kptr1 = kptr + num_input;
        const unsigned short* kptr2 = kptr + num_input * 2;
        const unsigned short* kptr3 = kptr + num_input * 3;

        vfloat32m2_t _sum0 = __riscv_vfmv_v_f_f32m2(0.f, vlmax);
        vfloat32m2_t _sum1 = __riscv_vfmv_v_f_f32m2(0.f, vlmax);
        vfloat32m2_t _sum2 = __riscv_vfmv_v_f_f32m2(0.f, vlmax);
        vfloat32m2_t _sum3 = __riscv_vfmv_v_f_f32m2(0.f, vlmax);

        int n = num_input_vector;
        while (n > 0)
        {
            const size_t vl = __riscv_vsetvl_e16m1(n);
#if __riscv_zvfbfwma
            vbfloat16m1_t _val = __riscv_vle16_v_bf16m1((const __bf16*)m, vl);
            _sum0 = __riscv_vfwmaccbf16_vv_f32m2_tu(_sum0, _val, __riscv_vle16_v_bf16m1((const __bf16*)kptr0, vl), vl);
            _sum1 = __riscv_vfwmaccbf16_vv_f32m2_tu(_sum1, _val, __riscv_vle16_v_bf16m1((const __bf16*)kptr1, vl), vl);
            _sum2 = __riscv_vfwmaccbf16_vv_f32m2_tu(_sum2, _val, __riscv_vle16_v_bf16m1((const __bf16*)kptr2, vl), vl);
            _sum3 = __riscv_vfwmaccbf16_vv_f32m2_tu(_sum3, _val, __riscv_vle16_v_bf16m1((const __bf16*)kptr3, vl), vl);
#else
            vfloat32m2_t _val = bfloat2float_rvv(__riscv_vle16_v_u16m1(m, vl), vl);
            _sum0 = __riscv_vfmacc_vv_f32m2_tu(_sum0, _val, bfloat2float_rvv(__riscv_vle16_v_u16m1(kptr0, vl), vl), vl);
            _sum1 = __riscv_vfmacc_vv_f32m2_tu(_sum1, _val, bfloat2float_rvv(__riscv_vle16_v_u16m1(kptr1, vl), vl), vl);
            _sum2 = __riscv_vfmacc_vv_f32m2_tu(_sum2, _val, bfloat2float_rvv(__riscv_vle16_v_u16m1(kptr2, vl), vl), vl);
            _sum3 = __riscv_vfmacc_vv_f32m2_tu(_sum3, _val, bfloat2float_rvv(__riscv_vle16_v_u16m1(kptr3, vl), vl), vl);
#endif
            m += vl;
            kptr0 += vl;
            kptr1 += vl;
            kptr2 += vl;
            kptr3 += vl;
            n -= vl;
        }

        vfloat32m1_t _zero = __riscv_vfmv_s_f_f32m1(0.f, vl_reduce);
        float sum0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(_sum0, _zero, vl_reduce));
        float sum1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(_sum1, _zero, vl_reduce));
        float sum2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(_sum2, _zero, vl_reduce));
        float sum3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(_sum3, _zero, vl_reduce));
        for (int i = num_input_vector; i < num_input; i++)
        {
            const float val = bfloat16_to_float32(*m++);
            sum0 += val * bfloat16_to_float32(*kptr0++);
            sum1 += val * bfloat16_to_float32(*kptr1++);
            sum2 += val * bfloat16_to_float32(*kptr2++);
            sum3 += val * bfloat16_to_float32(*kptr3++);
        }

        outptr[0] = float32_to_bfloat16(activation_ss(sum0 + (bias ? bias[0] : 0.f), activation_type, activation_params));
        outptr[1] = float32_to_bfloat16(activation_ss(sum1 + (bias ? bias[1] : 0.f), activation_type, activation_params));
        outptr[2] = float32_to_bfloat16(activation_ss(sum2 + (bias ? bias[2] : 0.f), activation_type, activation_params));
        outptr[3] = float32_to_bfloat16(activation_ss(sum3 + (bias ? bias[3] : 0.f), activation_type, activation_params));
        return;
    }

    for (int p = 0; p < num_output; p++)
    {
        const unsigned short* sptr = m;
        const unsigned short* wptr = kptr + p * num_input;
        vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(0.f, vlmax);
        int n = num_input_vector;
        while (n > 0)
        {
            const size_t vl = __riscv_vsetvl_e16m1(n);
#if __riscv_zvfbfwma
            vbfloat16m1_t _val = __riscv_vle16_v_bf16m1((const __bf16*)sptr, vl);
            vbfloat16m1_t _w = __riscv_vle16_v_bf16m1((const __bf16*)wptr, vl);
            _sum = __riscv_vfwmaccbf16_vv_f32m2_tu(_sum, _val, _w, vl);
#else
            vfloat32m2_t _val = bfloat2float_rvv(__riscv_vle16_v_u16m1(sptr, vl), vl);
            vfloat32m2_t _w = bfloat2float_rvv(__riscv_vle16_v_u16m1(wptr, vl), vl);
            _sum = __riscv_vfmacc_vv_f32m2_tu(_sum, _val, _w, vl);
#endif
            sptr += vl;
            wptr += vl;
            n -= vl;
        }
        vfloat32m1_t _bias = __riscv_vfmv_s_f_f32m1(bias ? bias[p] : 0.f, vl_reduce);
        float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(_sum, _bias, vl_reduce));
        for (int i = num_input_vector; i < num_input; i++)
            sum += bfloat16_to_float32(*sptr++) * bfloat16_to_float32(*wptr++);

        outptr[p] = float32_to_bfloat16(activation_ss(sum, activation_type, activation_params));
    }
}

static void innerproduct_gemm_packn_bf16s(const unsigned short* m, unsigned short* outptr, const unsigned short* kptr, const float* bias, int num_input, int num_output, int elempack, int weight_elempack, int activation_type, const Mat& activation_params, size_t vl)
{
    const int kstep = weight_elempack == 1 ? num_input : 1;

    if (num_output == 4)
    {
        const unsigned short* kptr0 = kptr;
        const unsigned short* kptr1 = kptr + kstep;
        const unsigned short* kptr2 = kptr + kstep * 2;
        const unsigned short* kptr3 = kptr + kstep * 3;
        vfloat32m2_t _sum0 = __riscv_vfmv_v_f_f32m2(bias ? bias[0] : 0.f, vl);
        vfloat32m2_t _sum1 = __riscv_vfmv_v_f_f32m2(bias ? bias[1] : 0.f, vl);
        vfloat32m2_t _sum2 = __riscv_vfmv_v_f_f32m2(bias ? bias[2] : 0.f, vl);
        vfloat32m2_t _sum3 = __riscv_vfmv_v_f_f32m2(bias ? bias[3] : 0.f, vl);

        for (int i = 0; i < num_input; i++)
        {
#if __riscv_zvfbfwma
            vbfloat16m1_t _val = __riscv_vle16_v_bf16m1((const __bf16*)m, vl);
            _sum0 = __riscv_vfwmaccbf16_vf_f32m2(_sum0, *(const __bf16*)kptr0, _val, vl);
            _sum1 = __riscv_vfwmaccbf16_vf_f32m2(_sum1, *(const __bf16*)kptr1, _val, vl);
            _sum2 = __riscv_vfwmaccbf16_vf_f32m2(_sum2, *(const __bf16*)kptr2, _val, vl);
            _sum3 = __riscv_vfwmaccbf16_vf_f32m2(_sum3, *(const __bf16*)kptr3, _val, vl);
#else
            vfloat32m2_t _val = bfloat2float_rvv(__riscv_vle16_v_u16m1(m, vl), vl);
            _sum0 = __riscv_vfmacc_vf_f32m2(_sum0, bfloat16_to_float32(*kptr0), _val, vl);
            _sum1 = __riscv_vfmacc_vf_f32m2(_sum1, bfloat16_to_float32(*kptr1), _val, vl);
            _sum2 = __riscv_vfmacc_vf_f32m2(_sum2, bfloat16_to_float32(*kptr2), _val, vl);
            _sum3 = __riscv_vfmacc_vf_f32m2(_sum3, bfloat16_to_float32(*kptr3), _val, vl);
#endif
            m += elempack;
            kptr0 += weight_elempack;
            kptr1 += weight_elempack;
            kptr2 += weight_elempack;
            kptr3 += weight_elempack;
        }

        _sum0 = activation_ps(_sum0, activation_type, activation_params, vl);
        _sum1 = activation_ps(_sum1, activation_type, activation_params, vl);
        _sum2 = activation_ps(_sum2, activation_type, activation_params, vl);
        _sum3 = activation_ps(_sum3, activation_type, activation_params, vl);
        __riscv_vse16_v_u16m1(outptr, float2bfloat_rvv(_sum0, vl), vl);
        __riscv_vse16_v_u16m1(outptr + elempack, float2bfloat_rvv(_sum1, vl), vl);
        __riscv_vse16_v_u16m1(outptr + elempack * 2, float2bfloat_rvv(_sum2, vl), vl);
        __riscv_vse16_v_u16m1(outptr + elempack * 3, float2bfloat_rvv(_sum3, vl), vl);
        return;
    }

    for (int p = 0; p < num_output; p++)
    {
        const unsigned short* sptr = m;
        const unsigned short* wptr = kptr + p * kstep;
        vfloat32m2_t _sum = __riscv_vfmv_v_f_f32m2(bias ? bias[p] : 0.f, vl);
        for (int i = 0; i < num_input; i++)
        {
            _sum = vfmacc_bf16s(_sum, wptr, __riscv_vle16_v_u16m1(sptr, vl), vl);
            sptr += elempack;
            wptr += weight_elempack;
        }
        _sum = activation_ps(_sum, activation_type, activation_params, vl);
        __riscv_vse16_v_u16m1(outptr + p * elempack, float2bfloat_rvv(_sum, vl), vl);
    }
}
#endif // __riscv_vector

static void innerproduct_bf16s(const Mat& bottom_blob, Mat& top_blob, const Mat& weight_data_tm, const Mat& bias_data, int num_input, int activation_type, const Mat& activation_params, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ZVFBFWMA && __riscv_vector && !__riscv_zvfbfmin && !__riscv_xtheadvector
    if (cpu_support_riscv_zvfbfwma())
    {
        innerproduct_bf16s_zvfbfwma(bottom_blob, top_blob, weight_data_tm, bias_data, num_input, activation_type, activation_params, opt);
        return;
    }
#endif
#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin && !__riscv_xtheadvector
    if (cpu_support_riscv_zvfbfmin())
    {
        innerproduct_bf16s_zvfbfmin(bottom_blob, top_blob, weight_data_tm, bias_data, num_input, activation_type, activation_params, opt);
        return;
    }
#endif

    const bool gemm = bottom_blob.dims == 2;
    const int h = top_blob.h;
    const int num_output = gemm ? top_blob.w : top_blob.w * top_blob.elempack;
    const int elempack = gemm ? bottom_blob.elempack : 1;
    const int weight_elempack = weight_data_tm.elempack;
    const float* bias_data_ptr = bias_data;

    int num_output_tile = 1;
#if __riscv_vector
    num_output_tile = 4;
    if (weight_elempack > 1)
    {
        num_output_tile = elempack == 1 ? weight_elempack : std::min(weight_elempack, 4);
    }
#endif
    const int nn_num_output = (num_output - 1) / num_output_tile + 1;
    const size_t total_jp = (size_t)h * nn_num_output;

    #pragma omp parallel for num_threads(opt.num_threads)
    for (size_t jp = 0; jp < total_jp; jp++)
    {
        const int j = jp / nn_num_output;
        const int p = (jp % nn_num_output) * num_output_tile;
        const unsigned short* m = bottom_blob.row<const unsigned short>(j);
        unsigned short* outptr = top_blob.row<unsigned short>(j) + (size_t)p * elempack;
        const unsigned short* kptr = weight_data_tm.row<const unsigned short>(p / weight_elempack) + p % weight_elempack;
        const float* bias = bias_data_ptr ? bias_data_ptr + p : 0;
#if __riscv_vector
#if __riscv_xtheadvector && !(NCNN_ZVFBFMIN && __riscv_zvfbfmin)
        unsigned long old_fxcr = csrr_fxcr();
        old_fxcr = csrrw_fxcr((old_fxcr | (1ul << 31)) & ~(7ul << 24));
#endif
        const int max_p = std::min(num_output_tile, num_output - p);
        if (elempack > 1)
        {
            int n = elempack;
            while (n > 0)
            {
                const size_t vl = __riscv_vsetvl_e16m1(n);
                innerproduct_gemm_packn_bf16s(m, outptr, kptr, bias, num_input, max_p, elempack, weight_elempack, activation_type, activation_params, vl);

                m += vl;
                outptr += vl;
                n -= vl;
            }
        }
        else if (weight_elempack > 1)
            innerproduct_packn_bf16s(m, outptr, kptr, bias, num_input, weight_elempack, activation_type, activation_params);
        else
            innerproduct_pack1_bf16s(m, outptr, kptr, bias, num_input, max_p, activation_type, activation_params);
#if __riscv_xtheadvector && !(NCNN_ZVFBFMIN && __riscv_zvfbfmin)
        csrrw_fxcr(old_fxcr | (csrr_fxcr() & 0x3f));
#endif
#else
        float sum = bias ? *bias : 0.f;
        for (int i = 0; i < num_input; i++)
            sum += bfloat16_to_float32(m[i]) * bfloat16_to_float32(kptr[i]);

        *outptr = float32_to_bfloat16(activation_ss(sum, activation_type, activation_params));
#endif
    }
}

static inline void innerproduct_transform_kernel_bf16s(const Mat& weight_data, Mat& weight_data_tm, int num_input, int num_output, const Option& opt)
{
#if NCNN_RUNTIME_CPU && NCNN_ZVFBFMIN && __riscv_vector && !__riscv_zvfbfmin && !__riscv_xtheadvector
    if (cpu_support_riscv_zvfbfmin())
    {
        innerproduct_transform_kernel_bf16s_zvfbfmin(weight_data, weight_data_tm, num_input, num_output, opt);
        return;
    }
#endif

    const Mat weight_data_r2 = weight_data.reshape(num_input, num_output);

#if __riscv_vector
    const int packn = csrr_vlenb() / 2;
    if (opt.use_packing_layout && num_output % packn == 0)
    {
        weight_data_tm.create(num_input, num_output / packn, (size_t)2u * packn, packn);
        if (weight_data_tm.empty())
            return;

        const size_t vl = __riscv_vsetvl_e16m1(packn);
#if __riscv_xtheadvector && !(NCNN_ZVFBFMIN && __riscv_zvfbfmin)
        unsigned long old_fxcr = csrr_fxcr();
        old_fxcr = csrrw_fxcr((old_fxcr | (1ul << 31)) & ~(7ul << 24));
#endif
        // src = inch-outch
        // dst = pb-inch-outch/pb
        for (int q = 0; q < num_output; q += packn)
        {
            const float* k0 = weight_data_r2.row(q);
            unsigned short* g0 = weight_data_tm.row<unsigned short>(q / packn);

            for (int p = 0; p < num_input; p++)
            {
                vfloat32m2_t _w = __riscv_vlse32_v_f32m2(k0, (size_t)num_input * sizeof(float), vl);
                __riscv_vse16_v_u16m1(g0, float2bfloat_rvv(_w, vl), vl);
                k0++;
                g0 += packn;
            }
        }
#if __riscv_xtheadvector && !(NCNN_ZVFBFMIN && __riscv_zvfbfmin)
        csrrw_fxcr(old_fxcr | (csrr_fxcr() & 0x3f));
#endif
        return;
    }
#endif // __riscv_vector

    cast_float32_to_bfloat16(weight_data_r2, weight_data_tm, opt);
}
