# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from common import input_layer, inputs, layer, pnnx, save_caffe

def reference(x, within, size, alpha, beta, k):
    # only across-channel normalization uses k
    # https://github.com/BVLC/caffe/blob/master/src/caffe/layers/lrn_layer.cpp
    value = x.numpy()
    squared = np.square(value)
    result = np.empty_like(value)
    pad = size // 2
    for n in range(value.shape[0]):
        for c in range(value.shape[1]):
            for h in range(value.shape[2]):
                for w in range(value.shape[3]):
                    if within:
                        window = squared[n, c, max(0, h - pad):h + pad + 1, max(0, w - pad):w + pad + 1]
                        denominator = 1. + alpha * float(window.sum()) / (size * size)
                    else:
                        window = squared[n, max(0, c - pad):c + pad + 1, h, w]
                        denominator = k + alpha * float(window.sum()) / size
                    result[n, c, h, w] = value[n, c, h, w] * denominator ** (-beta)
    return torch.from_numpy(result)

def test():
    torch.manual_seed(0)
    shapes = [(1, 3, 2, 4), (1, 1, 1, 1)]
    proto = inputs(shapes)
    a = []
    values = [torch.rand(shape) * 3 - 1.2 for shape in shapes]
    for i, x in enumerate(values):
        proto += layer('signed%d' % i, 'Power', ['data%d' % i], ['x%d' % i], 'power_param { scale: 3 shift: -1.2 }')
        for within in (False, True):
            region = 'WITHIN_CHANNEL' if within else 'ACROSS_CHANNELS'
            for size in (1, 3, 5):
                for case, (alpha, beta, k) in enumerate(((.3, .75, 1.), (1., .5, 2.5), (0., 1.2, 3.))):
                    name = '%s_c%d_size%d_case%d' % (region, x.shape[1], size, case)
                    params = 'lrn_param { norm_region: %s local_size: %d alpha: %s beta: %s k: %s }' % (region, size, alpha, beta, k)
                    proto += layer(name, 'LRN', ['x%d' % i], [name], params)
                    a.append(reference(x, within, size, alpha, beta, k))

    proto += layer('default', 'LRN', ['x0'], ['default'], 'lrn_param { local_size: 3 alpha: 0.2 beta: 0.75 }')
    a.append(F.local_response_norm(values[0], 3, alpha=.2, beta=.75, k=1.))

    save_caffe("test_caffe_lrn", proto)
    subprocess.run([pnnx, "test_caffe_lrn.prototxt", "fp16=0"], check=True)

    import test_caffe_lrn_pnnx
    b = test_caffe_lrn_pnnx.test_inference()

    import test_caffe_lrn_ncnn
    c = test_caffe_lrn_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    for region in ('WITHIN_CHANNEL', 'ACROSS_CHANNELS'):
        proto = input_layer((1, 3, 2, 4)) + layer('lrn', 'LRN', ['data'], ['out'],
            'lrn_param { norm_region: %s local_size: 2 }' % region)
        save_caffe('even', proto)
        result = subprocess.run([pnnx, 'even.prototxt'], capture_output=True, text=True)
        if result.returncode == 0 or 'LRN' not in result.stderr:
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
