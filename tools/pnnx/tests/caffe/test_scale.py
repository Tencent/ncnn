# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import torch

from common import blob, encode_weights, inputs, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    x = torch.rand(1, 4, 7, 8)
    y = torch.rand(1, 4)
    z = torch.rand(1, 4, 7)
    channel = torch.rand(4)
    spatial = torch.rand(7, 8)
    proto = inputs([x.shape, y.shape, z.shape, channel.shape, spatial.shape])
    weights = ''
    a = []

    for i, (axis, w) in enumerate([(0, torch.tensor(.7)), (2, torch.rand(7, 8))]):
        name = 'scale%d' % i
        params = 'scale_param { axis: %d num_axes: %d bias_term: false }' % (axis, w.ndim)
        proto += layer(name, 'Scale', ['data0'], [name], params)
        weights += layer(name, 'Scale', [], [], blob(w))
        a.append(x * w)

    for i, value in enumerate((x, y, z)):
        for bias in (False, True):
            name = 'channel%d_%d' % (i, bias)
            w = torch.rand(4)
            b = torch.rand(4) - .5
            params = 'scale_param { bias_term: true }' if bias else ''
            proto += layer(name, 'Scale', ['data%d' % i], [name], params)
            weights += layer(name, 'Scale', [], [], blob(w) + (blob(b) if bias else ''))
            shape = (1, 4) + (1,) * (value.ndim - 2)
            a.append(value * w.reshape(shape) + (b.reshape(shape) if bias else 0))

    proto += layer('dynamic', 'Scale', ['data0', 'data3'], ['dynamic'], 'scale_param { axis: 1 bias_term: false }')
    a.append(x * channel.reshape(1, 4, 1, 1))

    for dynamic in (False, True):
        for bias in (False, True):
            name = 'spatial%d_%d' % (dynamic, bias)
            w = spatial if dynamic else torch.rand(7, 8)
            b = torch.rand(7, 8) - .5
            bottom = ['data0', 'data4'] if dynamic else ['data0']
            params = 'scale_param { axis: -2 num_axes: -1 bias_term: %s }' % str(bias).lower()
            proto += layer(name, 'Scale', bottom, [name], params)
            blobs = ('' if dynamic else blob(w)) + (blob(b) if bias else '')
            if blobs:
                weights += layer(name, 'Scale', [], [], blobs)
            a.append(x * w + b if bias else x * w)

    weights = encode_weights(weights)
    save_caffe("test_caffe_scale", proto, weights)
    subprocess.run([pnnx, "test_caffe_scale.prototxt", "fp16=0"], check=True)

    import test_caffe_scale_pnnx
    b = test_caffe_scale_pnnx.test_inference()

    import test_caffe_scale_ncnn
    c = test_caffe_scale_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    save_caffe("test_caffe_scale_fp16", proto, weights)
    subprocess.run([pnnx, "test_caffe_scale_fp16.prototxt", "fp16=1"], check=True)

    import test_caffe_scale_fp16_ncnn
    c = test_caffe_scale_fp16_ncnn.test_inference()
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
