# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch
import torch.nn.functional as F

from common import blob, encode_weights, inputs, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    values = [torch.rand(1, 4, 7, 8), torch.rand(1, 4), torch.rand(1, 4, 7)]
    proto = inputs([v.shape for v in values])
    proto += layer('signed', 'Power', ['data0'], ['x'], 'power_param { scale: 2 shift: -1 }')
    x = values[0] * 2 - 1
    weights = ''
    a = []

    for shared in (False, True):
        name = 'prelu%d' % shared
        slope = torch.rand(1 if shared else 4)
        proto += layer(name, 'PReLU', ['x'], [name], 'prelu_param { channel_shared: %s }' % str(shared).lower())
        weights += layer(name, 'PReLU', [], [], blob(slope))
        a.append(F.prelu(x, slope))

    for i, v in enumerate(values):
        shape = (1, -1) + (1,) * (v.ndim - 2)
        scale = torch.tensor([-1.5, 0., .25, 2.])
        bias = torch.tensor([.5, -.75, 1., -.25])
        name = 'affine%d' % i
        bottom = ['data%d' % i]
        proto += layer(name, 'BN', bottom, [name])
        weights += layer(name, 'BN', [], [], blob(scale) + blob(bias))
        a.append(v * scale.reshape(shape) + bias.reshape(shape))

        for across in (False, True) if i == 0 else (True,):
            dims = tuple(range(1, v.ndim)) if across else (1,)
            scales = [torch.rand(4), torch.rand(1)] if i == 0 else [torch.tensor([-.75]), torch.tensor([1.25])]
            for j, scale in enumerate(scales):
                name = 'norm%d_%d_%d' % (i, across, j)
                params = 'norm_param { across_spatial: %s channel_shared: %s eps: 0.001 }' % (
                    str(across).lower(), str(scale.numel() == 1).lower())
                proto += layer(name, 'Normalize', bottom, [name], params)
                weights += layer(name, 'Normalize', [], [], blob(scale))
                a.append(v / torch.sqrt(v.square().sum(dims, keepdim=True) + .001) * scale.reshape(shape))

            dims = tuple(range(1 if across else 2, v.ndim))
            for variance in (False, True):
                name = 'mvn%d_%d_%d' % (i, across, variance)
                params = 'mvn_param { across_channels: %s normalize_variance: %s eps: 0.001 }' % (
                    str(across).lower(), str(variance).lower())
                proto += layer(name, 'MVN', bottom, [name], params)
                y = v - v.mean(dims, keepdim=True)
                if variance:
                    y /= v.var(dims, unbiased=False, keepdim=True).sqrt() + .001
                a.append(y)

    mean, var = torch.rand(4), torch.rand(4) + .5
    scale, bias = torch.rand(4), torch.rand(4)
    for i, (factor, conv) in enumerate([(0., False), (2., False), (2., True)]):
        bottom = 'x'
        y = x
        if conv:
            w = torch.rand(4, 4, 3, 3) - .5
            b = torch.rand(4) - .5
            proto += layer('conv', 'Convolution', ['x'], ['conv'], 'convolution_param { num_output: 4 kernel_size: 3 pad: 1 }')
            weights += layer('conv', 'Convolution', [], [], blob(w) + blob(b))
            bottom = 'conv'
            y = F.conv2d(x, w, b, padding=1)
        bn = 'bn%d' % i
        name = 'scale%d' % i
        proto += layer(bn, 'BatchNorm', [bottom], [bn], 'batch_norm_param { eps: 0.001 }')
        proto += layer(name, 'Scale', [bn], [name], 'scale_param { axis: 1 num_axes: 1 bias_term: true }')
        weights += layer(bn, 'BatchNorm', [], [], blob(mean) + blob(var) + blob(torch.tensor([factor])))
        weights += layer(name, 'Scale', [], [], blob(scale) + blob(bias))
        m = 1. / factor if factor else 0.
        a.append(F.batch_norm(y, mean * m, var * m, scale, bias, eps=.001))

    weights = encode_weights(weights)
    save_caffe("test_caffe_normalize_ops", proto, weights)
    subprocess.run([pnnx, "test_caffe_normalize_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_normalize_ops_pnnx
    b = test_caffe_normalize_ops_pnnx.test_inference()

    import test_caffe_normalize_ops_ncnn
    c = test_caffe_normalize_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    save_caffe("test_caffe_normalize_ops_fp16", proto, weights)
    subprocess.run([pnnx, "test_caffe_normalize_ops_fp16.prototxt", "fp16=1"], check=True)

    import test_caffe_normalize_ops_fp16_ncnn
    c = test_caffe_normalize_ops_fp16_ncnn.test_inference()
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
