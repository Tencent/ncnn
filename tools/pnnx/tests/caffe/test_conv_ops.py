# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch
import torch.nn.functional as F

from common import blob, encode_weights, input_layer, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)
    proto = input_layer(x.shape)
    a = []

    # training snapshots can contain multiple data layers with the same name
    weights = layer('data', 'Data', [], []) * 2
    for i, (kind, groups, weight_type) in enumerate([
        ('Convolution', 1, 'Convolution'),
        ('Convolution', 2, 'Convolution'),
        ('ConvolutionDepthwise', 4, 'ConvolutionDepthwise'),
        ('DepthwiseConvolution', 4, 'DepthwiseConvolution'),
        ('ConvolutionDepthwise', 4, 'Convolution')]):
        name = 'conv%d' % i
        w = torch.rand(4, 4 // groups, 3, 3) - .5
        b = torch.rand(4) - .5
        params = 'convolution_param { num_output: 4 kernel_size: 3 pad: 1 group: %d }' % groups
        proto += layer(name, kind, ['data'], [name], params)
        proto += layer('relu%d' % i, 'ReLU', [name], [name])
        proto += layer('cat%d' % i, 'Concat', [name, 'data'], ['cat%d' % i], 'concat_param { axis: 1 }')
        weights += layer(name, weight_type, [], [], blob(w) + blob(b))
        a.append(torch.cat([F.conv2d(x, w, b, padding=1, groups=groups).relu(), x], 1))

    w = torch.rand(6, 4, 2, 3) - .5
    proto += layer('rect', 'Convolution', ['data'], ['rect'],
                   'convolution_param { num_output: 6 kernel_h: 2 kernel_w: 3 stride_h: 2 stride_w: 1 '
                   'pad_h: 1 pad_w: 2 dilation: 2 bias_term: false }')
    weights += layer('rect', 'Convolution', [], [], blob(w))
    a.append(F.conv2d(x, w, stride=(2, 1), padding=(1, 2), dilation=2))

    for groups in (1, 2, 4):
        channels = 4 if groups == 4 else 6
        for stride in (1, 2):
            name = 'deconv%d_%d' % (groups, stride)
            w = torch.rand(4, channels // groups, 3, 3) - .5
            b = torch.rand(channels) - .5
            params = 'convolution_param { num_output: %d kernel_size: 3 group: %d %s }' % (
                channels, groups, 'stride: 2 pad: 1' if stride == 2 else '')
            proto += layer(name, 'Deconvolution', ['data'], [name], params)
            weights += layer(name, 'Deconvolution', [], [], blob(w) + blob(b))
            a.append(F.conv_transpose2d(x, w, b, stride=stride, padding=stride - 1, groups=groups))

    for groups in (1, 2):
        for stride, pad, dilation in [(2, 1, 1), (2, 1, 2), (1, 0, 1)]:
            name = 'deconv_rect%d_%d_%d' % (groups, stride, dilation)
            w = torch.rand(4, 6 // groups, 2, 3) - .5
            params = ('convolution_param { num_output: 6 kernel_h: 2 kernel_w: 3 stride_h: %d stride_w: 1 '
                      'pad_h: %d pad_w: 1 bias_term: false group: %d dilation: %d }' % (stride, pad, groups, dilation))
            proto += layer(name, 'Deconvolution', ['data'], [name], params)
            weights += layer(name, 'Deconvolution', [], [], blob(w))
            a.append(F.conv_transpose2d(x, w, stride=(stride, 1), padding=(pad, 1), groups=groups, dilation=dilation))

    weights = encode_weights(weights)
    save_caffe("test_caffe_conv_ops", proto, weights)
    subprocess.run([pnnx, "test_caffe_conv_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_conv_ops_pnnx
    b = test_caffe_conv_ops_pnnx.test_inference()

    import test_caffe_conv_ops_ncnn
    c = test_caffe_conv_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    save_caffe("test_caffe_conv_ops_fp16", proto, weights)
    subprocess.run([pnnx, "test_caffe_conv_ops_fp16.prototxt", "fp16=1"], check=True)

    import test_caffe_conv_ops_fp16_ncnn
    c = test_caffe_conv_ops_fp16_ncnn.test_inference()
    if len(a) != len(c):
        return False
    for a0, c0 in zip(a, c):
        if a0.shape != c0.shape or not torch.allclose(a0, c0, 1e-2, 1e-3):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
