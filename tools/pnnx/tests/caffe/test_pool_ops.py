# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import math
import subprocess

import torch
import torch.nn.functional as F

from common import inputs, layer, pnnx, save_caffe

def caffe_pool(x, average, kernel=3, stride=2, pad=1):
    # only declared padding contributes to the average divisor
    height, width = x.shape[-2:]
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (pad, pad) if isinstance(pad, int) else pad
    oh = math.ceil((height + 2 * ph - kh) / sh) + 1
    ow = math.ceil((width + 2 * pw - kw) / sw) + 1
    if (ph or pw) and (oh - 1) * sh >= height + ph:
        oh -= 1
    if (ph or pw) and (ow - 1) * sw >= width + pw:
        ow -= 1
    result = torch.empty(*x.shape[:2], oh, ow)
    for h in range(oh):
        for w in range(ow):
            hs, ws = h * sh - ph, w * sw - pw
            he, we = min(hs + kh, height + ph), min(ws + kw, width + pw)
            divisor = (he - hs) * (we - ws)
            window = x[..., max(hs, 0):min(he, height), max(ws, 0):min(we, width)]
            if not average and window.numel() == 0:
                result[..., h, w] = -torch.finfo(x.dtype).max
            else:
                result[..., h, w] = window.sum((-2, -1)) / divisor if average else window.amax((-2, -1))
    return result

def test():
    torch.manual_seed(0)
    shapes = [(1, 4, 7, 8), (1, 4, 8, 7), (1, 4, 5, 6), (1, 4, 8, 8),
              (1, 1, 4, 4), (1, 2, 4, 5), (1, 2, 5, 4)]
    proto = inputs(shapes)
    values = []
    for i, shape in enumerate(shapes):
        proto += layer('signed%d' % i, 'Power', ['data%d' % i], ['x%d' % i], 'power_param { scale: 2 shift: -1 }')
        values.append(torch.rand(shape) * 2 - 1)
    x = values[0]
    a = []

    for method in ('MAX', 'AVE'):
        average = method == 'AVE'
        pool = F.avg_pool2d if average else F.max_pool2d
        for mode in ('CEIL', 'FLOOR'):
            name = method + mode
            params = 'pooling_param { pool: %s kernel_size: 3 stride: 2 round_mode: %s }' % (method, mode)
            proto += layer(name, 'Pooling', ['x0'], [name], params)
            a.append(pool(x, 3, 2, ceil_mode=mode == 'CEIL'))

        name = 'global' + method
        proto += layer(name, 'Pooling', ['x0'], [name], 'pooling_param { pool: %s global_pooling: true }' % method)
        a.append(pool(x, x.shape[2:]))

        for i in (0, 1):
            name = 'pad%s%d' % (method, i)
            params = 'pooling_param { pool: %s kernel_size: 3 stride: 2 pad: 1 }' % method
            proto += layer(name, 'Pooling', ['x%d' % i], [name], params)
            a.append(caffe_pool(values[i], average))

        for i, stride in [(0, 2), (3, 5)]:
            name = 'rect%s%d' % (method, i)
            params = ('pooling_param { pool: %s kernel_h: 2 kernel_w: 3 stride_h: %d stride_w: 3 '
                      'pad_h: 0 pad_w: 1 }' % (method, stride))
            proto += layer(name, 'Pooling', ['x%d' % i], [name], params)
            a.append(caffe_pool(values[i], average, (2, 3), (stride, 3), (0, 1)))

    proto += layer('pad', 'Pooling', ['x2'], ['pad'], 'pooling_param { pool: MAX kernel_size: 3 stride: 2 pad: 2 }')
    a.append(caffe_pool(values[2], False, pad=2))

    # caffe keeps empty trailing windows when stride exceeds kernel size
    for i in (4, 5, 6):
        for flatten in (False, True):
            name = 'tail%d_%d' % (i, flatten)
            proto += layer(name, 'Pooling', ['x%d' % i], [name], 'pooling_param { pool: MAX kernel_size: 1 stride: 2 }')
            y = caffe_pool(values[i], False, 1, 2, 0)
            if flatten:
                proto += layer('flat%d' % i, 'Flatten', [name], ['flat%d' % i])
                y = y.flatten(1)
            a.append(y)

    save_caffe("test_caffe_pool_ops", proto)
    subprocess.run([pnnx, "test_caffe_pool_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_pool_ops_pnnx
    b = test_caffe_pool_ops_pnnx.test_inference()

    import test_caffe_pool_ops_ncnn
    c = test_caffe_pool_ops_ncnn.test_inference()

    if len(a) != len(b) or len(a) != len(c):
        return False
    for a0, b0, c0 in zip(a, b, c):
        if a0.shape != b0.shape or a0.shape != c0.shape:
            return False
        if not torch.allclose(a0, b0, 1e-4, 1e-5) or not torch.allclose(a0, c0, 1e-4, 1e-5):
            return False

    return True

if __name__ == "__main__":
    if test():
        exit(0)
    else:
        exit(1)
