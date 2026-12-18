# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import math
import subprocess

import torch
import torch.nn.functional as F

from common import inputs, layer, pnnx, save_caffe

def test():
    torch.manual_seed(0)
    first = torch.rand(1, 4, 6, 8)
    second = torch.rand(1, 4, 6, 8)
    proto = inputs([first.shape, second.shape])
    proto += layer('signed', 'Power', ['data0'], ['x'], 'power_param { scale: 2 shift: -1 }')
    proto += layer('positive', 'Power', ['data1'], ['positive'], 'power_param { shift: 0.25 }')
    x = first * 2 - 1
    positive = second + .25
    a = []

    for kind in ('Exp', 'Log'):
        value = x if kind == 'Exp' else positive
        bottom = ['x'] if kind == 'Exp' else ['positive']
        for base in (-1., .5, 2.):
            for scale, shift in ((1., 0.), (.5, .75)):
                name = kind + str(len(a))
                params = '%s_param { base: %s scale: %s shift: %s }' % (kind.lower(), base, scale, shift)
                proto += layer(name, kind, bottom, [name], params)
                y = value * scale + shift
                if kind == 'Exp':
                    a.append(y.exp() if base == -1 else base ** y)
                else:
                    a.append(y.log() if base == -1 else y.log() / math.log(base))

    for power in (0, 1, 2, 3, 4, 5, -1, -2, -3, .5, 1.5, -.5):
        integer = int(power) == power
        bottom = 'x' if integer else 'positive'
        value = x if integer else positive
        for scale, shift in ((1., 0.), (.5, 1.), (-.5, .25), (0., -2.)):
            if not integer and scale <= 0:
                continue
            name = 'power%d' % len(a)
            params = 'power_param { power: %s scale: %s shift: %s }' % (power, scale, shift)
            proto += layer(name, 'Power', [bottom], [name], params)
            a.append((value * scale + shift).pow(power))

    proto += layer('relu', 'ReLU', ['x'], ['relu'])
    proto += layer('negative', 'Power', ['x'], ['negative'], 'power_param { scale: -1 }')
    for i, (coeff, total, product, maximum) in enumerate([
        ('coeff: -0.5', x * -.5, x, x),
        ('coeff: 0.25 coeff: 1.5', x * .25 + x.relu() * 1.5, x * x.relu(), torch.maximum(x, x.relu())),
        ('coeff: 0.25 coeff: -0.5 coeff: 1.5', x * .25 - x.relu() * .5 - x * 1.5, x * x.relu() * (-x), x.abs())]):
        bottom = ['x', 'relu', 'negative'][:i + 1]
        for op, ref in [('SUM', total), ('PROD', product), ('MAX', maximum)]:
            name = op + str(i)
            params = 'eltwise_param { operation: %s %s }' % (op, coeff if op == 'SUM' else '')
            proto += layer(name, 'Eltwise', bottom, [name], params)
            a.append(ref)

    proto += layer('weighted', 'Eltwise', ['data0', 'data1'], ['weighted'],
                   'eltwise_param { operation: SUM coeff: 0.25 coeff: 0.75 }')
    proto += layer('exp', 'Exp', ['weighted'], ['exponential'],
                   'exp_param { base: 2 scale: 0.5 shift: 0.25 }')
    proto += layer('log', 'Log', ['exponential'], ['logarithm'],
                   'log_param { base: 2 scale: 0.5 shift: 1 }')
    proto += layer('pool', 'Pooling', ['logarithm'], ['pooled'],
                   'pooling_param { pool: AVE kernel_size: 2 stride: 2 }')
    proto += layer('flatten', 'Flatten', ['pooled'], ['flat'], 'flatten_param { axis: 1 }')
    weighted = first * .25 + second * .75
    exponential = torch.pow(2., weighted * .5 + .25)
    logarithm = torch.log2(exponential * .5 + 1.)
    a.append(F.avg_pool2d(logarithm, 2, 2).flatten(1))

    proto += layer('exp_first', 'Exp', ['data0'], ['stage'], 'exp_param { base: 2 scale: 0.5 }')
    proto += layer('exp_second', 'Exp', ['stage'], ['stage'], 'exp_param { base: 0.5 scale: 0.25 shift: 0.1 }')
    proto += layer('log_first', 'Log', ['stage'], ['logged'], 'log_param { scale: 0.5 shift: 1 }')
    proto += layer('log_second', 'Log', ['logged'], ['logged'], 'log_param { base: 2 shift: 1 }')
    proto += layer('square', 'Power', ['logged'], ['powered'], 'power_param { power: 2 scale: 0.5 shift: 1 }')
    proto += layer('cube', 'Power', ['powered'], ['powered'], 'power_param { power: 3 scale: 0.25 shift: 0.5 }')
    proto += layer('merge', 'Eltwise', ['powered', 'stage'], ['out'],
                   'eltwise_param { operation: SUM coeff: 0.25 coeff: 0.75 }')
    stage = torch.pow(.5, torch.pow(2., first * .5) * .25 + .1)
    logged = torch.log2(torch.log(stage * .5 + 1.) + 1.)
    powered = ((logged * .5 + 1.).square() * .25 + .5).pow(3)
    a.append(powered * .25 + stage * .75)

    save_caffe("test_caffe_math_ops", proto)
    subprocess.run([pnnx, "test_caffe_math_ops.prototxt", "fp16=0"], check=True)

    import test_caffe_math_ops_pnnx
    b = test_caffe_math_ops_pnnx.test_inference()

    import test_caffe_math_ops_ncnn
    c = test_caffe_math_ops_ncnn.test_inference()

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
