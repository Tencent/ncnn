// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "inversespectrogram_vulkan.h"

#include "layer_shader_type.h"

#include <algorithm>
#include <limits.h>
#include <math.h>

namespace ncnn {

InverseSpectrogram_vulkan::InverseSpectrogram_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_inversespectrogram = 0;
    pipeline_inversespectrogram_overlapadd = 0;
}

int InverseSpectrogram_vulkan::create_pipeline(const Option& opt)
{
    int fft_stages = 0;
    if ((n_fft & (n_fft - 1)) == 0 && (uint32_t)n_fft <= vkdev->info.max_shared_memory_size() / 8)
    {
        for (int n = n_fft; n > 1; n >>= 1)
            fft_stages++;
    }

    {
        pipeline_inversespectrogram = new Pipeline(vkdev);
        pipeline_inversespectrogram->set_local_size_xyz(std::min(n_fft, 128), 1, 1);

        std::vector<vk_specialization_type> specializations(3);
        specializations[0].i = n_fft;
        specializations[1].i = fft_stages;
        specializations[2].i = pipeline_inversespectrogram->local_size_x();
        int ret = pipeline_inversespectrogram->create(LayerShaderType::inversespectrogram, opt, specializations);
        if (ret != 0)
            return ret;
    }

    {
        std::vector<vk_specialization_type> specializations(4);
        specializations[0].i = n_fft;
        specializations[1].i = hoplen;
        specializations[2].i = returns;
        specializations[3].i = center == 1 ? n_fft / 2 : 0;

        pipeline_inversespectrogram_overlapadd = new Pipeline(vkdev);
        pipeline_inversespectrogram_overlapadd->set_optimal_local_size_xyz(64, 1, 1);
        return pipeline_inversespectrogram_overlapadd->create(LayerShaderType::inversespectrogram_overlapadd, opt, specializations);
    }
}

int InverseSpectrogram_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_inversespectrogram;
    pipeline_inversespectrogram = 0;

    delete pipeline_inversespectrogram_overlapadd;
    pipeline_inversespectrogram_overlapadd = 0;

    return 0;
}

int InverseSpectrogram_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (n_fft <= 0 || (uint32_t)n_fft > vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange / 8)
        return -100;

    float norm = 1.f;
    if (normalized == 1)
        norm = sqrtf((float)n_fft);
    if (normalized == 2)
        norm = window_data[n_fft];

    // One period of inverse roots of unity, shared by all frames.
    Mat twiddle(2, n_fft);
    Mat window(2, n_fft);
    if (twiddle.empty() || window.empty())
        return -100;

    for (int i = 0; i < n_fft; i++)
    {
        const double angle = 2 * 3.14159265358979323846 * i / n_fft;
        twiddle.row(i)[0] = (float)cos(angle);
        twiddle.row(i)[1] = (float)sin(angle);
        window.row(i)[0] = window_data[i] * norm / n_fft;
        window.row(i)[1] = window_data[i] * window_data[i];
    }

    // Small window coefficients and their squares can underflow in fp16.
    Option opt_fp32 = opt;
    opt_fp32.use_fp16_storage = false;
    opt_fp32.use_fp16_packed = false;
    opt_fp32.use_bf16_storage = false;
    opt_fp32.use_bf16_packed = false;

    cmd.record_upload(twiddle, twiddle_data_gpu, opt_fp32);
    cmd.record_upload(window, window_data_gpu, opt_fp32);
    if (twiddle_data_gpu.empty() || window_data_gpu.empty())
        return -100;

    return 0;
}

int InverseSpectrogram_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int frames = bottom_blob.h;
    const int elempack = bottom_blob.elempack;
    const int freqs = bottom_blob.c * elempack;
    if (bottom_blob.dims != 3 || bottom_blob.w != 2 || (elempack != 1 && elempack != 4) || (freqs != n_fft && freqs != n_fft / 2 + 1))
        return -1;

    const int pad = center == 1 ? n_fft / 2 : 0;
    if (frames <= 0 || hoplen <= 0 || frames > (INT_MAX - n_fft) / hoplen + 1)
        return -1;

    const int outsize = (frames - 1) * hoplen + n_fft - pad * 2;
    const int out_elempack = outsize % 4 == 0 ? 4 : 1;
    const size_t scalar_size = bottom_blob.elemsize / elempack;
    const size_t out_elemsize = scalar_size * out_elempack;

    const size_t max_buffer_size = vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange;
    if ((size_t)frames > max_buffer_size / 8 / n_fft || (size_t)outsize > max_buffer_size / (returns == 0 ? 2 : 1) / scalar_size)
        return -100;

    if (returns == 0)
        top_blob.create(2, outsize / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    else
        top_blob.create(outsize / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    VkMat signal(n_fft, frames, (size_t)8u, 2, opt.workspace_vkallocator);
    if (signal.empty())
        return -100;

    {
        std::vector<VkMat> bindings(4);
        bindings[0] = bottom_blob;
        bindings[1] = bottom_blob;
        bindings[2] = twiddle_data_gpu;
        bindings[3] = signal;

        std::vector<vk_constant_type> constants(3);
        constants[0].i = freqs;
        constants[1].i = (int)bottom_blob.cstep;
        constants[2].i = elempack;

        VkMat dispatcher;
        dispatcher.w = pipeline_inversespectrogram->local_size_x();
        dispatcher.h = frames;
        dispatcher.c = 1;

        cmd.record_pipeline(pipeline_inversespectrogram, bindings, constants, dispatcher);
    }

    {
        std::vector<VkMat> bindings(4);
        bindings[0] = signal;
        bindings[1] = window_data_gpu;
        bindings[2] = top_blob;
        bindings[3] = top_blob;

        std::vector<vk_constant_type> constants(3);
        constants[0].i = frames;
        constants[1].i = outsize;
        constants[2].i = out_elempack;

        VkMat dispatcher;
        dispatcher.w = outsize / out_elempack;
        dispatcher.h = 1;
        dispatcher.c = 1;

        cmd.record_pipeline(pipeline_inversespectrogram_overlapadd, bindings, constants, dispatcher);
    }

    return 0;
}

} // namespace ncnn
