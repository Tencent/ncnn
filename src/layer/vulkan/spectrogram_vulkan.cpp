// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "spectrogram_vulkan.h"

#include "layer_shader_type.h"

#include <algorithm>
#include <math.h>

namespace ncnn {

Spectrogram_vulkan::Spectrogram_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;
    support_vulkan_any_packing = true;

    pipeline_spectrogram = 0;
}

int Spectrogram_vulkan::create_pipeline(const Option& opt)
{
    int fft_stages = 0;
    if ((n_fft & (n_fft - 1)) == 0 && (size_t)n_fft <= vkdev->info.max_shared_memory_size() / (2 * sizeof(float)))
    {
        for (int n = n_fft; n > 1; n >>= 1)
            fft_stages++;
    }

    const int freqs = onesided ? n_fft / 2 + 1 : n_fft;

    pipeline_spectrogram = new Pipeline(vkdev);
    pipeline_spectrogram->set_local_size_xyz(std::min(n_fft, 128), 1, 1);

    std::vector<vk_specialization_type> specializations(8);
    specializations[0].i = n_fft;
    specializations[1].i = hoplen;
    specializations[2].i = power;
    specializations[3].i = freqs;
    specializations[4].i = center == 1 ? n_fft / 2 : 0;
    specializations[5].i = pad_type;
    specializations[6].i = fft_stages;
    specializations[7].i = pipeline_spectrogram->local_size_x();
    return pipeline_spectrogram->create(LayerShaderType::spectrogram, opt, specializations);
}

int Spectrogram_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    delete pipeline_spectrogram;
    pipeline_spectrogram = 0;

    return 0;
}

int Spectrogram_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    // One period of the complex roots and the normalized window, all in fp32.
    if ((size_t)n_fft > vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange / 16)
        return -100;

    float norm = 1.f;
    if (normalized == 1)
        norm = 1.f / sqrtf((float)n_fft);
    if (normalized == 2)
        norm = window_data[n_fft];

    Mat twiddle_data(n_fft, (size_t)16u, 4);
    if (twiddle_data.empty())
        return -100;

    float* ptr = twiddle_data;
    for (int k = 0; k < n_fft; k++)
    {
        const double angle = 2 * 3.14159265358979323846 * k / n_fft;
        ptr[0] = (float)cos(angle);
        ptr[1] = (float)-sin(angle);
        ptr[2] = window_data[k] * norm;
        ptr[3] = 0.f;
        ptr += 4;
    }

    Option opt_fp32 = opt;
    opt_fp32.use_fp16_packed = false;
    opt_fp32.use_fp16_storage = false;
    opt_fp32.use_bf16_packed = false;
    opt_fp32.use_bf16_storage = false;
    cmd.record_upload(twiddle_data, twiddle_data_gpu, opt_fp32);
    if (twiddle_data_gpu.empty())
        return -100;

    if (opt.lightmode)
        window_data.release();

    return 0;
}

int Spectrogram_vulkan::forward(const VkMat& bottom_blob, VkMat& top_blob, VkCompute& cmd, const Option& opt) const
{
    const int size = bottom_blob.w * bottom_blob.elempack;
    const int padding = center == 1 ? n_fft / 2 : 0;
    const int span = size - n_fft + padding * 2;
    if (span < 0)
        return -1;

    const int frames = span / hoplen + 1;
    const int freqs = onesided ? n_fft / 2 + 1 : n_fft;
    const int out_elempack = freqs % 4 == 0 ? 4 : 1;
    const size_t out_elemsize = bottom_blob.elemsize / bottom_blob.elempack * out_elempack;

    if (power == 0)
        top_blob.create(2, frames, freqs / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    else
        top_blob.create(frames, freqs / out_elempack, out_elemsize, out_elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<VkMat> bindings(4);
    bindings[0] = bottom_blob;
    bindings[out_elempack == 4 ? 2 : 1] = top_blob;
    bindings[3] = twiddle_data_gpu;

    std::vector<vk_constant_type> constants(3);
    constants[0].i = size;
    constants[1].i = frames;
    constants[2].i = (int)top_blob.cstep;

    // One workgroup per frame. Split long signals across both grid dimensions.
    VkMat dispatcher;
    dispatcher.w = pipeline_spectrogram->local_size_x();
    dispatcher.h = std::min(frames, 65535);
    dispatcher.c = (frames - 1) / dispatcher.h + 1;
    cmd.record_pipeline(pipeline_spectrogram, bindings, constants, dispatcher);

    return 0;
}

} // namespace ncnn
